package runtime

import (
	"fmt"
	"os"
	goruntime "runtime"
	"testing"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kvcache"
)

// TestCUDAOperatorProfile profiles exact per-operator GPU latency via CUDA hardware events
// across B=1, B=8 Tree Verify, B=32/64 Concurrent Decode, and B=512 Prefill.
// Guarded by GO_INFER_PROFILE=1 so normal test runs stay fast.
func TestCUDAOperatorProfile(t *testing.T) {
	if os.Getenv("GO_INFER_PROFILE") == "" {
		t.Skip("set GO_INFER_PROFILE=1 to run per-operator CUDA event profiler")
	}
	if !driver.Available() {
		t.Skip("no NVIDIA CUDA GPU available")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer gf.Close()

	e, err := Load(gf, Options{MaxSeqLen: 4096, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("CUDA Load: %v", err)
	}
	defer e.Close()
	if err := e.ensureKVCapacity(4096); err != nil {
		t.Fatalf("ensureKVCapacity: %v", err)
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)

	evS, err := driver.EventCreate(0)
	if err != nil {
		t.Fatalf("EventCreate: %v", err)
	}
	defer driver.EventDestroy(evS)
	evE, err := driver.EventCreate(0)
	if err != nil {
		t.Fatalf("EventCreate: %v", err)
	}
	defer driver.EventDestroy(evE)

	timeOp := func(reps int, fn func()) float64 {
		// Warmup
		for w := 0; w < 3; w++ {
			fn()
		}
		_ = driver.StreamSynchronize(e.stream)
		samples := make([]float32, 0, reps)
		for r := 0; r < reps; r++ {
			_ = driver.EventRecord(evS, e.stream)
			fn()
			_ = driver.EventRecord(evE, e.stream)
			_ = driver.EventSynchronize(evE)
			if ms, err := driver.EventElapsedTime(evS, evE); err == nil {
				samples = append(samples, ms)
			}
		}
		return float64(medianF32(samples))
	}

	dim := uint32(e.Spec.Dim)
	qDim := uint32(e.qDim)
	kvDim := uint32(e.kvDim)
	hidden := uint32(e.Spec.HiddenDim)
	nHeads := uint32(e.Spec.NHeads)
	nKV := uint32(e.Spec.NKVHeads)
	hd := uint32(e.Spec.HeadDim)
	rdim := uint32(e.Spec.RotDim)
	eps := e.Spec.RMSNormEps
	neox := uint32(0)
	if e.Spec.RopeNeoX {
		neox = 1
	}
	nLayers := len(e.layers)
	cl := &e.layers[0]
	vocab := uint32(e.Spec.VocabSize)

	fmt.Printf("\n=== CUDA Per-Operator Profile [%s sm_%d | %d SMs | L=%d D=%d H=%d Q=%d KV=%d V=%d] ===\n",
		e.Info.Name, e.Info.SMVersion(), e.Info.MultiProcessorCount, nLayers, dim, hidden, qDim, kvDim, vocab)
	fmt.Printf("TunePlan: B1Graph=%v B1Dp4a=(qkv=%v wo=%v gu=%v w2=%v) W4LM=%v DecoupledMIPS=%v DualGU8=%v QKV16=%d GU16=%d WoR16=%v W2R16=%v | QKVR32=%v GU32=%d WoR32=%v(%d) W2R32=%v(%d) | QKV64=%d GU64=%d WoSK64=%d(stm=%v) W2SK64=%d(stm=%v) | Attn=(S:%v/%v M:%v/%v L:%v/%v) | Prefill128=%v PQKV=%v PGU128=%v PFusedEpi=%v(%d/%d)\n",
		e.tunePlan.UseB1W4A8Graph, e.tunePlan.UseB1Dp4aQKV, e.tunePlan.UseB1Dp4aWo, e.tunePlan.UseB1Dp4aDualGU, e.tunePlan.UseB1Dp4aW2,
		e.tunePlan.UseFusedW4LMHead, e.tunePlan.UseDecoupledMIPS, e.tunePlan.UseDualGateUp8,
		e.tunePlan.QKV16Mode, e.tunePlan.GateUp16Mode, e.tunePlan.UseWoReg16, e.tunePlan.UseW2Reg16,
		e.tunePlan.UseQKVReg32, e.tunePlan.GateUp32Mode, e.tunePlan.UseWoReg32, e.tunePlan.WoSplitK32, e.tunePlan.UseW2Reg32, e.tunePlan.W2SplitK32,
		e.tunePlan.QKV64Mode, e.tunePlan.GateUp64Mode, e.tunePlan.WoSplitK64, e.tunePlan.UseWoStreamK64, e.tunePlan.W2SplitK64, e.tunePlan.UseW2StreamK64,
		e.tunePlan.UseTCAttnDecSmall, e.tunePlan.UseW4AttnDecSmall, e.tunePlan.UseTCAttnDec, e.tunePlan.UseW4AttnDec, e.tunePlan.UseTCAttnDec64, e.tunePlan.UseW4AttnDec64, e.tunePlan.UsePrefill128, e.tunePlan.UsePrefillQKV, e.tunePlan.UsePrefillGateUp128,
		e.tunePlan.UsePrefillFusedEpi, e.tunePlan.WoPrefillSplitK, e.tunePlan.W2PrefillSplitK)

	// Helper: prepare dummy activations & KV at seqLen=64
	hCtrl := e.hCtrl.Int32s()
	hCtrl[0] = 100
	hCtrl[1] = 63
	hCtrl[2] = 64
	hCtrl[3] = 56
	_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
	hToks := e.hToks.Int32s()
	hPos := e.hPosArr.Int32s()
	hSlot := e.hSlotArr.Int32s()
	hSeq := e.hSeqLens.Int32s()
	hMask := e.hTreeMask.Int32s()
	for i := 0; i < MaxPrefillBatch; i++ {
		hToks[i] = int32(100 + i)
	}
	for i := 0; i < MaxBatchDecode; i++ {
		hPos[i] = int32(56 + (i % 8))
		hSlot[i] = int32(56 + (i % 8))
		hSeq[i] = 64
		hMask[i] = int32((1 << uint((i%8)+1)) - 1)
	}
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(MaxPrefillBatch*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dPosArr, e.hPosArr.Ptr, uint64(MaxBatchDecode*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dSlotArr, e.hSlotArr.Ptr, uint64(MaxBatchDecode*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dSeqLens, e.hSeqLens.Ptr, uint64(MaxBatchDecode*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dTreeMask, e.hTreeMask.Ptr, uint64(MaxBatchDecode*4), e.stream)
	e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, uint32(MaxPrefillBatch))
	_ = driver.StreamSynchronize(e.stream)

	profileBatch := func(label string, B int, seqCap int, groupK uint32, isTree bool) {
		uB := uint32(B)
		e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
		_ = driver.StreamSynchronize(e.stream)

		normMs := timeOp(15, func() {
			if uB == 1 && !isTree {
				e.launchRMSNormI8B1(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps)
			} else {
				e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			}
		})
		qkvMs := timeOp(15, func() {
			if uB == 1 && !isTree && e.tunePlan.UseB1Dp4aQKV {
				e.launchMatVecW4A8B1QKV(cl, e.dXFP16, e.dXScale)
			} else if uB <= 8 {
				e.launchMatVecW4A8QKVReg8(cl, e.dXFP16, e.dXScale, uB)
			} else if uB <= 16 {
				if e.tunePlan.QKV16Mode == 1 {
					e.launchMatVecW4A8QKV16(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.QKV16Mode == 2 {
					e.launchMatVecI8SlimForceTC(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
					e.launchMatVecI8SlimForceTC(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
					e.launchMatVecI8SlimForceTC(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
				} else {
					e.launchMatVecW4A8QKVReg16(cl, e.dXFP16, e.dXScale, uB)
				}
			} else if uB <= 32 && e.tunePlan.UseQKVReg32 {
				e.launchMatVecW4A8QKVReg32(cl, e.dXFP16, e.dXScale, uB)
			} else if uB > 32 && e.tunePlan.QKV64Mode == 1 {
				e.launchMatVecW4A8QKVReg64(cl, e.dXFP16, e.dXScale, uB)
			} else if uB > 32 && e.tunePlan.QKV64Mode == 2 {
				e.launchMatVecI8SlimForceTC(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
				e.launchMatVecI8SlimForceTC(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
				e.launchMatVecI8SlimForceTC(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
			} else {
				e.launchMatVecW4A8QKV64(cl, e.dXFP16, e.dXScale, uB)
			}
		})
		var posP, slotP, seqP, maskP driver.DevicePtr
		if isTree {
			posP, slotP, seqP, maskP = e.dPosArr, e.dSlotArr, e.dSeqLens, e.dTreeMask
		}
		ropeMs := timeOp(15, func() {
			e.launchFusedQKNormRoPEKVMultiSeqTree(cl, 0, e.dRopeCos, e.dRopeSin, 0, posP, slotP, nHeads, nKV, hd, rdim, uint32(seqCap), 0, groupK, neox, eps, uB)
		})
		attnMs := timeOp(15, func() {
			if uB == 1 && !isTree {
				e.launchAttnDecode(0, e.layerKVDType[0], e.dQ, e.dKCache[0], e.dVCache[0], e.dAttnOut, e.dCtrl+8, nHeads, nKV, hd, uint32(seqCap), 0, e.Spec.AttnScale, 0)
			} else {
				e.launchAttnDecodeMultiSeqTree(0, 0, seqP, maskP, nHeads, nKV, hd, uint32(seqCap), 0, groupK, e.Spec.AttnScale, uB)
			}
		})
		qAttnMs := timeOp(15, func() { e.launchQuantF32ToI8(e.dAttnOut, e.dXFP16, e.dXScale, qDim, uB) })
		woMs := timeOp(15, func() {
			if uB == 1 && !isTree && e.tunePlan.UseB1Dp4aWo {
				e.launchMatVecW4A8B1(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, 1)
			} else if uB <= 8 {
				e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			} else if uB <= 16 {
				if e.tunePlan.UseWoReg16 {
					e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				} else {
					e.launchMatVecI8SlimForceTC(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				}
			} else if uB <= 32 {
				if e.tunePlan.UseWoReg32 {
					e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				} else {
					e.launchMatVecI8SlimForceTC(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, e.tunePlan.WoSplitK32)
					e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, e.tunePlan.WoSplitK32, eps)
				}
			} else if e.tunePlan.UseWoStreamK64 {
				e.launchMatVecW4A8StreamK(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1)
			} else {
				e.launchMatVecI8SlimForceTC(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, e.tunePlan.WoSplitK64)
				e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, e.tunePlan.WoSplitK64, eps)
			}
		})
		usedDualGU := false
		guMs := timeOp(15, func() {
			if uB == 1 && !isTree && e.tunePlan.UseB1Dp4aDualGU {
				e.launchMatVecW4A8B1DualGU(cl, e.dXFP16, e.dXScale)
				usedDualGU = true
			} else if uB <= 8 {
				if e.tunePlan.UseDualGateUp8 {
					e.launchMatVecW4A8DualGateUpSwiGLU8(cl, e.dXFP16, e.dXScale, uB)
					usedDualGU = true
				} else {
					e.launchMatVecW4A8GateUpReg8(cl, e.dXFP16, e.dXScale, uB)
				}
			} else if uB <= 16 {
				if e.tunePlan.GateUp16Mode == 3 {
					e.launchMatVecW4A8DualGateUpSwiGLU16(cl, e.dXFP16, e.dXScale, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp16Mode == 1 {
					e.launchMatVecW4A8GateUp16(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.GateUp16Mode == 2 {
					e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
					e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
				} else {
					e.launchMatVecW4A8GateUpReg16(cl, e.dXFP16, e.dXScale, uB)
				}
			} else if uB <= 32 {
				if e.tunePlan.GateUp32Mode == 3 {
					e.launchMatVecW4A8DualGateUpSwiGLU32(cl, e.dXFP16, e.dXScale, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp32Mode == 1 {
					e.launchMatVecW4A8GateUpReg32(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.GateUp32Mode == 2 {
					e.launchMatVecW4A8GateUp64(cl, e.dXFP16, e.dXScale, uB)
				} else {
					e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
					e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
				}
			} else {
				if e.tunePlan.GateUp64Mode == 4 {
					e.launchMatVecW4A8FlashFFN64(cl, e.dXFP16, e.dXScale, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp64Mode == 3 {
					e.launchMatVecW4A8DualGateUpSwiGLU64(cl, e.dXFP16, e.dXScale, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp64Mode == 1 {
					e.launchMatVecW4A8GateUp64(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.GateUp64Mode == 2 {
					e.launchMatVecW4A8GateUpReg64(cl, e.dXFP16, e.dXScale, uB)
				} else {
					e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
					e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
				}
			}
		})
		swiMs := timeOp(15, func() {
			if usedDualGU {
				e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
			} else {
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
			}
		})
		w2Ms := timeOp(15, func() {
			if uB == 1 && !isTree && e.tunePlan.UseB1Dp4aW2 {
				e.launchMatVecW4A8B1(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, 1)
			} else if uB <= 8 {
				e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			} else if uB <= 16 {
				if e.tunePlan.UseW2Reg16 {
					e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				} else {
					e.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				}
			} else if uB <= 32 {
				if e.tunePlan.UseW2Reg32 {
					e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				} else {
					e.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, e.tunePlan.W2SplitK32)
					e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, e.tunePlan.W2SplitK32, eps)
				}
			} else if e.tunePlan.UseW2StreamK64 {
				e.launchMatVecW4A8StreamK(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1)
			} else {
				e.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, e.tunePlan.W2SplitK64)
				e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, e.tunePlan.W2SplitK64, eps)
			}
		})
		lmMs := timeOp(15, func() {
			if uB == 1 && !isTree && e.tunePlan.UseFusedW4LMHead {
				e.launchLMHeadW4ArgMax(e.lmHead, dim, eps, false)
			} else if uB == 1 && !isTree && e.useMIPSLM {
				e.launchLMHeadMIPS(dim, eps)
			} else if uB > 32 {
				e.launchMatVecI8SlimForceTC(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, uB, 3, 1)
				e.launchArgMaxBatchF16(e.dLogits, e.dArgMax, vocab, uB)
			} else {
				e.launchMatVecI8Slim(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, uB, 3, 1)
				e.launchArgMaxBatchF16(e.dLogits, e.dArgMax, vocab, uB)
			}
		})

		layerMs := normMs*2 + qkvMs + ropeMs + attnMs + qAttnMs + woMs + guMs + swiMs + w2Ms
		totMs := layerMs*float64(nLayers) + lmMs
		fmt.Printf("\n[%s] Est Total=%.2f ms (%.1f tok/s) | 1-Layer=%.3f ms x %d = %.2f ms | LM+ArgMax=%.3f ms (%.1f%%)\n",
			label, totMs, float64(B)*1000.0/totMs, layerMs, nLayers, layerMs*float64(nLayers), lmMs, lmMs*100/totMs)
		fmt.Printf("  Per-Layer (x%d -> total ms, %%): Norm2=%.2f(%.1f%%) QKV=%.2f(%.1f%%) RoPEKV=%.2f(%.1f%%) Attn=%.2f(%.1f%%) QAttn=%.2f(%.1f%%) Wo=%.2f(%.1f%%) GateUp=%.2f(%.1f%%) SwiGLU=%.2f(%.1f%%) W2=%.2f(%.1f%%)\n",
			nLayers,
			normMs*2*float64(nLayers), normMs*2*float64(nLayers)*100/totMs,
			qkvMs*float64(nLayers), qkvMs*float64(nLayers)*100/totMs,
			ropeMs*float64(nLayers), ropeMs*float64(nLayers)*100/totMs,
			attnMs*float64(nLayers), attnMs*float64(nLayers)*100/totMs,
			qAttnMs*float64(nLayers), qAttnMs*float64(nLayers)*100/totMs,
			woMs*float64(nLayers), woMs*float64(nLayers)*100/totMs,
			guMs*float64(nLayers), guMs*float64(nLayers)*100/totMs,
			swiMs*float64(nLayers), swiMs*float64(nLayers)*100/totMs,
			w2Ms*float64(nLayers), w2Ms*float64(nLayers)*100/totMs)
	}

	profileBatch("B=1 Exact", 1, 4096, 1, false)
	profileBatch("B=8 TreeVerify", 8, 4096, 8, true)
	profileBatch("B=12 TreeVerify", 12, 4096, 12, true)
	profileBatch("B=16 TreeVerify", 16, 4096, 16, true)
	profileBatch("B=32 MultiSeq", 32, 128, 1, false)
	profileBatch("B=64 MultiSeq", 64, 64, 1, false)

	// Prefill B=512 per-operator profile
	{
		uB := uint32(512)
		e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
		_ = driver.StreamSynchronize(e.stream)
		normMs := timeOp(8, func() { e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB) })
		qkvMs := timeOp(8, func() {
			if e.tunePlan.UsePrefillQKV && e.tunePlan.UsePrefill128 {
				e.launchMatVecW4A8QKV128(cl, e.dXFP16, e.dXScale, uB)
			} else if e.tunePlan.UsePrefillQKV {
				e.launchMatVecW4A8QKV64(cl, e.dXFP16, e.dXScale, uB)
			} else {
				e.launchMatVecI8Cached(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
				e.launchMatVecI8Cached(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
				e.launchMatVecI8Cached(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
			}
		})
		ropeMs := timeOp(8, func() {
			e.launchFusedQKNormRoPEKVF16(cl, 0, e.dRopeCos, e.dRopeSin, 0, nHeads, nKV, hd, rdim, 4096, neox, eps, uB)
		})
		attnMs := timeOp(8, func() {
			e.launchAttnPrefill(0, e.layerKVDType[0], e.dQ, e.dKCache[0], e.dVCache[0], e.dAttnOut,
				0, nHeads, nKV, hd, 4096, 0, e.Spec.AttnScale, 0, uB, false)
		})
		qAttnMs := timeOp(8, func() { e.launchQuantF32ToI8(e.dAttnOut, e.dXFP16, e.dXScale, qDim, uB) })
		woMs := timeOp(8, func() {
			if e.tunePlan.UsePrefillFusedEpi {
				e.launchMatVecI8Cached(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, e.tunePlan.WoPrefillSplitK)
				e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, e.tunePlan.WoPrefillSplitK, eps)
			} else {
				e.launchMatVecI8Cached(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			}
		})
		guMs := timeOp(8, func() {
			if e.tunePlan.UsePrefillFlashFFN {
				e.launchMatVecW4A8FlashFFN64(cl, e.dXFP16, e.dXScale, uB)
			} else if e.tunePlan.UsePrefill128 && e.tunePlan.UsePrefillGateUp128 {
				e.launchMatVecW4A8GateUp128(cl, e.dXFP16, e.dXScale, uB)
			} else if !e.tunePlan.UsePrefill128 && e.tunePlan.UsePrefillGateUp64 {
				e.launchMatVecW4A8GateUp64(cl, e.dXFP16, e.dXScale, uB)
			} else {
				e.launchMatVecI8Cached(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
				e.launchMatVecI8Cached(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
			}
		})
		swiMs := timeOp(8, func() {
			if e.tunePlan.UsePrefillFlashFFN {
				e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
			} else {
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
			}
		})
		w2Ms := timeOp(8, func() {
			if e.tunePlan.UsePrefillFusedEpi {
				e.launchMatVecI8Cached(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, e.tunePlan.W2PrefillSplitK)
				e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, e.tunePlan.W2PrefillSplitK, eps)
			} else {
				e.launchMatVecI8Cached(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			}
		})
		layerMs := qkvMs + ropeMs + attnMs + qAttnMs + woMs + guMs + swiMs + w2Ms
		if !e.tunePlan.UsePrefillFusedEpi {
			layerMs += normMs * 2
		}
		totMs := layerMs * float64(nLayers)
		fmt.Printf("\n[Prefill B=512] Est Total=%.2f ms (%.1f tok/s) | 1-Layer=%.3f ms x %d\n",
			totMs, 512000.0/totMs, layerMs, nLayers)
		fmt.Printf("  Per-Layer (x%d -> total ms, %%): QKV=%.2f(%.1f%%) RoPEKV=%.2f(%.1f%%) Attn=%.2f(%.1f%%) QAttn=%.2f(%.1f%%) Wo=%.2f(%.1f%%) GateUp=%.2f(%.1f%%) SwiGLU=%.2f(%.1f%%) W2=%.2f(%.1f%%)\n",
			nLayers,
			qkvMs*float64(nLayers), qkvMs*float64(nLayers)*100/totMs,
			ropeMs*float64(nLayers), ropeMs*float64(nLayers)*100/totMs,
			attnMs*float64(nLayers), attnMs*float64(nLayers)*100/totMs,
			qAttnMs*float64(nLayers), qAttnMs*float64(nLayers)*100/totMs,
			woMs*float64(nLayers), woMs*float64(nLayers)*100/totMs,
			guMs*float64(nLayers), guMs*float64(nLayers)*100/totMs,
			swiMs*float64(nLayers), swiMs*float64(nLayers)*100/totMs,
			w2Ms*float64(nLayers), w2Ms*float64(nLayers)*100/totMs)
	}
}
