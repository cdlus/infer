package runtime

import (
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/npu/qnn"
)

type kvExportTask struct {
	e        *Engine
	cpuEng   *engine.Engine
	startPos int
	count    int
	direct   bool
}

type kvStoreTask struct {
	e        *Engine
	sh       *compiledShard
	startPos int
	count    int
}

type kvShiftTask struct {
	e    *Engine
	sink int
	drop int
	keep int
	cosD [256]float32
	sinD [256]float32
}

// runKVShiftWorker performs exact StreamingLLM (ICLR 2024) rolling sink-window eviction
// across layers in parallel with strictly 0 heap allocations:
//   - Keeps attention sinks [0..sink) untouched
//   - Shifts Values [sink+drop..sink+drop+keep) -> [sink..sink+keep)
//   - Shifts Keys [sink+drop..sink+drop+keep) -> [sink..sink+keep) AND applies exact
//     inverse RoPE rotation R(-drop) so every retained key carries contiguous physical
//     position angles [sink..sink+keep-1] with zero RoPE discontinuity or ContextLen overflow!
//   - Re-scatters shifted [sink..sink+keep) into all active zero-copy NPU shard KV buffers.
func runKVShiftWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	t := (*kvShiftTask)(arg)
	e := t.e
	nLayers := e.Spec.NLayers
	startL := (workerID * nLayers) / numWorkers
	endL := ((workerID + 1) * nLayers) / numWorkers
	if startL >= endL {
		return
	}
	sink := t.sink
	drop := t.drop
	keep := t.keep
	nKV := e.Spec.NKVHeads
	hD := e.Spec.HeadDim
	half := hD / 2
	rowB := e.kvRowB
	dstOff := sink * rowB
	srcOff := (sink + drop) * rowB
	nBytes := keep * rowB
	cosD := t.cosD[:half]
	sinD := t.sinD[:half]

	for l := startL; l < endL; l++ {
		if keep > 0 {
			// Values have no RoPE: direct contiguous memmove.
			rowV := e.kvRowV[l]
			copy(rowV[dstOff:dstOff+nBytes], rowV[srcOff:srcOff+nBytes])

			// Keys: shift left by drop rows AND rotate by R(-drop):
			//   k0' = k0*cos(drop*f) + k1*sin(drop*f)
			//   k1' = k1*cos(drop*f) - k0*sin(drop*f)
			// On NPU, K is always stored in half-split order [h][0..half-1]=even, [h][half..hD-1]=odd.
			rowK := e.kvRowK[l]
			if e.kvIsU16 {
				// Symmetric U16 scale cancels identically in orthogonal 2D rotation!
				for i := 0; i < keep; i++ {
					sRow := rowK[srcOff+i*rowB : srcOff+(i+1)*rowB]
					dRow := rowK[dstOff+i*rowB : dstOff+(i+1)*rowB]
					for h := 0; h < nKV; h++ {
						hb := h * hD * 2
						s0 := sRow[hb : hb+half*2]
						s1 := sRow[hb+half*2 : hb+hD*2]
						d0 := dRow[hb : hb+half*2]
						d1 := dRow[hb+half*2 : hb+hD*2]
						for j := 0; j < half; j++ {
							k0 := float32(int32(uint32(s0[j*2])|(uint32(s0[j*2+1])<<8)) - 32768)
							k1 := float32(int32(uint32(s1[j*2])|(uint32(s1[j*2+1])<<8)) - 32768)
							c := cosD[j]
							s := sinD[j]
							r0 := k0*c + k1*s + 32768.5
							r1 := k1*c - k0*s + 32768.5
							var q0, q1 int32
							if r0 <= 0 {
								q0 = 0
							} else if r0 >= 65535 {
								q0 = 65535
							} else {
								q0 = int32(r0)
							}
							if r1 <= 0 {
								q1 = 0
							} else if r1 >= 65535 {
								q1 = 65535
							} else {
								q1 = int32(r1)
							}
							d0[j*2] = byte(q0)
							d0[j*2+1] = byte(q0 >> 8)
							d1[j*2] = byte(q1)
							d1[j*2+1] = byte(q1 >> 8)
						}
					}
				}
			} else {
				for i := 0; i < keep; i++ {
					sRow := rowK[srcOff+i*rowB : srcOff+(i+1)*rowB]
					dRow := rowK[dstOff+i*rowB : dstOff+(i+1)*rowB]
					for h := 0; h < nKV; h++ {
						hb := h * hD * 2
						s0 := sRow[hb : hb+half*2]
						s1 := sRow[hb+half*2 : hb+hD*2]
						d0 := dRow[hb : hb+half*2]
						d1 := dRow[hb+half*2 : hb+hD*2]
						for j := 0; j < half; j++ {
							k0 := kernel.F16ToF32(uint16(s0[j*2]) | uint16(s0[j*2+1])<<8)
							k1 := kernel.F16ToF32(uint16(s1[j*2]) | uint16(s1[j*2+1])<<8)
							c := cosD[j]
							s := sinD[j]
							u0 := kernel.F32ToF16(k0*c + k1*s)
							u1 := kernel.F32ToF16(k1*c - k0*s)
							d0[j*2] = byte(u0)
							d0[j*2+1] = byte(u0 >> 8)
							d1[j*2] = byte(u1)
							d1[j*2+1] = byte(u1 >> 8)
						}
					}
				}
			}

			kSlice := rowK[dstOff : dstOff+nBytes]
			vSlice := rowV[dstOff : dstOff+nBytes]
			if len(e.warmShards) > 0 {
				e.scatterToShards(e.warmShards, e.WarmPast, l, sink, keep, kSlice, vSlice)
			}
			if len(e.decodeShards) > 0 {
				e.scatterToShards(e.decodeShards, e.DecodePast, l, sink, keep, kSlice, vSlice)
			}
			if len(e.verifyShards) > 0 {
				e.scatterToShards(e.verifyShards, e.DecodePast, l, sink, keep, kSlice, vSlice)
			}
		}
	}
}

func runKVStoreWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	t := (*kvStoreTask)(arg)
	e := t.e
	sh := t.sh
	nLocal := sh.meta.EndLayer - sh.meta.StartLayer
	startI := (workerID * nLocal) / numWorkers
	endI := ((workerID + 1) * nLocal) / numWorkers
	if startI >= endI {
		return
	}
	for localL := startI; localL < endI; localL++ {
		layer := sh.meta.StartLayer + localL
		kOut := sh.plan.OutputBuf(1 + 2*localL)
		vOut := sh.plan.OutputBuf(2 + 2*localL)
		e.storeLayerKV(layer, t.startPos, t.count, kOut, vOut)
	}
}

func runKVExportWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	t := (*kvExportTask)(arg)
	e := t.e
	cpuEng := t.cpuEng
	startPos := t.startPos
	count := t.count
	direct := t.direct
	nLayers := e.Spec.NLayers
	startL := (workerID * nLayers) / numWorkers
	endL := ((workerID + 1) * nLayers) / numWorkers
	if startL >= endL {
		return
	}
	nKV := e.Spec.NKVHeads
	hD := e.Spec.HeadDim
	half := hD / 2
	if cpuEng.KV.Cfg.DType == kvcache.DTypeF16 {
		nBytes := count * e.kvRowB
		srcOff := startPos * e.kvRowB
		for l := startL; l < endL; l++ {
			dstK, dstV := cpuEng.KV.RawLayerBytes(l, startPos, count)
			var srcK, srcV []byte
			if direct {
				dk, dv := e.prefillDirectKV(l)
				srcK = dk[:nBytes]
				srcV = dv[:nBytes]
			} else {
				srcK = e.kvRowK[l][srcOff : srcOff+nBytes]
				srcV = e.kvRowV[l][srcOff : srcOff+nBytes]
			}
			if !e.kvIsU16 {
				if e.Spec.RopeNeoX {
					copy(dstK, srcK)
				} else {
					unpermuteHalfSplitToInterleavedF16(dstK, srcK, count, nKV, hD)
				}
				copy(dstV, srcV)
			} else {
				sk, sv := e.kvScaleK[l], e.kvScaleV[l]
				if e.Spec.RopeNeoX {
					dequantU16ToF16(dstK, srcK, sk)
				} else {
					dequantU16UnpermuteToF16(dstK, srcK, sk, count, nKV, hD)
				}
				dequantU16ToF16(dstV, srcV, sv)
			}
		}
		return
	}
	kvDim := nKV * hD
	var kTmp [4096]float32
	var vTmp [4096]float32
	kVec := kTmp[:kvDim]
	vVec := vTmp[:kvDim]
	for l := startL; l < endL; l++ {
		sk, sv := e.kvScaleK[l], e.kvScaleV[l]
		var directK, directV []byte
		if direct {
			directK, directV = e.prefillDirectKV(l)
		}
		for i := 0; i < count; i++ {
			pos := startPos + i
			var ks, vs []byte
			if direct {
				off := i * e.kvRowB
				ks = directK[off : off+e.kvRowB]
				vs = directV[off : off+e.kvRowB]
			} else {
				off := pos * e.kvRowB
				ks = e.kvRowK[l][off : off+e.kvRowB]
				vs = e.kvRowV[l][off : off+e.kvRowB]
			}
			if !e.kvIsU16 {
				if e.Spec.RopeNeoX {
					for d := 0; d < kvDim; d++ {
						kVec[d] = kernel.F16ToF32(binary.LittleEndian.Uint16(ks[d*2:]))
					}
				} else {
					for h := 0; h < nKV; h++ {
						hb := h * hD
						for j := 0; j < half; j++ {
							kVec[hb+2*j] = kernel.F16ToF32(binary.LittleEndian.Uint16(ks[(hb+j)*2:]))
							kVec[hb+2*j+1] = kernel.F16ToF32(binary.LittleEndian.Uint16(ks[(hb+half+j)*2:]))
						}
					}
				}
				for d := 0; d < kvDim; d++ {
					vVec[d] = kernel.F16ToF32(binary.LittleEndian.Uint16(vs[d*2:]))
				}
			} else {
				if e.Spec.RopeNeoX {
					for d := 0; d < kvDim; d++ {
						q := int32(uint32(ks[d*2])|(uint32(ks[d*2+1])<<8)) - 32768
						kVec[d] = float32(q) * sk
					}
				} else {
					for h := 0; h < nKV; h++ {
						hb := h * hD
						for j := 0; j < half; j++ {
							qe := int32(uint32(ks[(hb+j)*2])|(uint32(ks[(hb+j)*2+1])<<8)) - 32768
							qo := int32(uint32(ks[(hb+half+j)*2])|(uint32(ks[(hb+half+j)*2+1])<<8)) - 32768
							kVec[hb+2*j] = float32(qe) * sk
							kVec[hb+2*j+1] = float32(qo) * sk
						}
					}
				}
				for d := 0; d < kvDim; d++ {
					q := int32(uint32(vs[d*2])|(uint32(vs[d*2+1])<<8)) - 32768
					vVec[d] = float32(q) * sv
				}
			}
			cpuEng.KV.StoreKV(l, pos, kVec, vVec)
		}
	}
}

func (e *Engine) prefillDirectKV(layer int) (kBuf, vBuf []byte) {
	for _, sh := range e.prefillShards {
		if layer >= sh.meta.StartLayer && layer < sh.meta.EndLayer {
			localL := layer - sh.meta.StartLayer
			return sh.plan.OutputBuf(1 + 2*localL), sh.plan.OutputBuf(2 + 2*localL)
		}
	}
	return nil, nil
}

func (e *Engine) flushDirectPrefillKV() {
	if !e.directPrefillValid {
		return
	}
	n := e.directPrefillN
	e.directPrefillValid = false
	e.directPrefillN = 0
	if n <= 0 {
		return
	}
	for _, sh := range e.prefillShards {
		e.storeShardKV(sh, 0, n)
	}
}

func (e *Engine) storeShardKV(sh *compiledShard, startPos, count int) {
	nLocal := sh.meta.EndLayer - sh.meta.StartLayer
	if e.lmPool != nil && count >= 16 && nLocal >= 4 {
		e.kvStoreTask = kvStoreTask{e: e, sh: sh, startPos: startPos, count: count}
		e.lmPool.Run(e.lmThreads, runKVStoreWorker, unsafe.Pointer(&e.kvStoreTask))
		return
	}
	for localL := 0; localL < nLocal; localL++ {
		layer := sh.meta.StartLayer + localL
		kOut := sh.plan.OutputBuf(1 + 2*localL)
		vOut := sh.plan.OutputBuf(2 + 2*localL)
		e.storeLayerKV(layer, startPos, count, kOut, vOut)
	}
}

// scatterKVRowToHeadF16 copies count tokens of [count, nKV, hD] FP16 bytes into a head-major
// QNN input buffer [1, nKV, pastCap, hD] starting at slot startPos (0 allocs).
func scatterKVRowToHeadF16(dstHead []byte, pastCap int, srcRow []byte, startPos, count, nKV, hD int) {
	headBytes := hD * 2
	rowBytes := nKV * headBytes
	headStride := pastCap * headBytes
	if startPos+count > pastCap {
		count = pastCap - startPos
	}
	if count <= 0 {
		return
	}
	for t := 0; t < count; t++ {
		sBase := t * rowBytes
		p := startPos + t
		for h := 0; h < nKV; h++ {
			dOff := h*headStride + p*headBytes
			sOff := sBase + h*headBytes
			copy(dstHead[dOff:dOff+headBytes], srcRow[sOff:sOff+headBytes])
		}
	}
}

// scatterKVRowU16ToHeadU8 quantizes count tokens of [count, nKV, hD] symmetric U16 bytes
// directly into a head-major U8 (INT8 KV) QNN buffer [1, nKV, pastCap, hD] with ZERO floats
// and 0 allocs! Since QuantSymmetricU16 (scale = 2*max/65535, off=-32768) and
// QuantSymmetricU8 (scale = 2*max/255, off=-128) have exact ratio 65535/255 = 257,
// (q16 + 256) / 257 matches QNN's rounded Convert(U16 -> U8) across all 65,536 values!
func scatterKVRowU16ToHeadU8(dstHead []byte, pastCap int, srcRowU16 []byte, startPos, count, nKV, hD int) {
	rowBytes := nKV * hD * 2
	headStride := pastCap * hD
	if startPos+count > pastCap {
		count = pastCap - startPos
	}
	if count <= 0 {
		return
	}
	for t := 0; t < count; t++ {
		sBase := t * rowBytes
		p := startPos + t
		for h := 0; h < nKV; h++ {
			dst := dstHead[h*headStride+p*hD : h*headStride+p*hD+hD]
			src := srcRowU16[sBase+h*hD*2 : sBase+(h+1)*hD*2]
			i := 0
			for ; i+4 <= hD; i += 4 {
				q0 := uint32(src[i*2]) | uint32(src[i*2+1])<<8
				q1 := uint32(src[i*2+2]) | uint32(src[i*2+3])<<8
				q2 := uint32(src[i*2+4]) | uint32(src[i*2+5])<<8
				q3 := uint32(src[i*2+6]) | uint32(src[i*2+7])<<8
				dst[i] = byte((q0 + 256) / 257)
				dst[i+1] = byte((q1 + 256) / 257)
				dst[i+2] = byte((q2 + 256) / 257)
				dst[i+3] = byte((q3 + 256) / 257)
			}
			for ; i < hD; i++ {
				q := uint32(src[i*2]) | uint32(src[i*2+1])<<8
				dst[i] = byte((q + 256) / 257)
			}
		}
	}
}

func (e *Engine) scatterToShards(shards []*compiledShard, pastCap, layer, startPos, count int, kSrc, vSrc []byte) {
	if len(shards) == 0 || pastCap <= 0 || startPos >= pastCap {
		return
	}
	nKV := e.Spec.NKVHeads
	hD := e.Spec.HeadDim
	for _, sh := range shards {
		if layer >= sh.meta.StartLayer && layer < sh.meta.EndLayer {
			localL := layer - sh.meta.StartLayer
			inIdx := 4 + 2*localL
			if sh.meta.Inputs[inIdx].DataType == qnn.DataTypeUFixed8 {
				scatterKVRowU16ToHeadU8(sh.plan.InputBuf(inIdx), pastCap, kSrc, startPos, count, nKV, hD)
				scatterKVRowU16ToHeadU8(sh.plan.InputBuf(inIdx+1), pastCap, vSrc, startPos, count, nKV, hD)
			} else {
				scatterKVRowToHeadF16(sh.plan.InputBuf(inIdx), pastCap, kSrc, startPos, count, nKV, hD)
				scatterKVRowToHeadF16(sh.plan.InputBuf(inIdx+1), pastCap, vSrc, startPos, count, nKV, hD)
			}
			return
		}
	}
}

// storeLayerKV writes [count, kvDim] K/V output from NPU into e.kvRowK/V[layer] AND
// scatters directly into any active zero-copy decode/warm-prefill shard KV inputs (0 allocs).
func (e *Engine) storeLayerKV(layer, startPos, count int, kSrc, vSrc []byte) {
	nBytes := count * e.kvRowB
	dstOff := startPos * e.kvRowB
	copy(e.kvRowK[layer][dstOff:dstOff+nBytes], kSrc[:nBytes])
	copy(e.kvRowV[layer][dstOff:dstOff+nBytes], vSrc[:nBytes])

	if len(e.warmShards) > 0 {
		e.scatterToShards(e.warmShards, e.WarmPast, layer, startPos, count, kSrc, vSrc)
	}
	if len(e.decodeShards) > 0 {
		e.scatterToShards(e.decodeShards, e.DecodePast, layer, startPos, count, kSrc, vSrc)
	}
	if len(e.verifyShards) > 0 {
		e.scatterToShards(e.verifyShards, e.DecodePast, layer, startPos, count, kSrc, vSrc)
	}
}

func unpermuteHalfSplitToInterleavedF16(dst, src []byte, count, nKV, hD int) {
	half := hD / 2
	headB := hD * 2
	rowB := nKV * headB
	for t := 0; t < count; t++ {
		tOff := t * rowB
		for h := 0; h < nKV; h++ {
			base := tOff + h*headB
			sEven := src[base : base+half*2]
			sOdd := src[base+half*2 : base+headB]
			d := dst[base : base+headB]
			for i := 0; i < half; i++ {
				d[4*i] = sEven[2*i]
				d[4*i+1] = sEven[2*i+1]
				d[4*i+2] = sOdd[2*i]
				d[4*i+3] = sOdd[2*i+1]
			}
		}
	}
}

func permuteInterleavedToHalfSplitF16(dst, src []byte, count, nKV, hD int) {
	half := hD / 2
	headB := hD * 2
	rowB := nKV * headB
	for t := 0; t < count; t++ {
		tOff := t * rowB
		for h := 0; h < nKV; h++ {
			base := tOff + h*headB
			s := src[base : base+headB]
			dEven := dst[base : base+half*2]
			dOdd := dst[base+half*2 : base+headB]
			for i := 0; i < half; i++ {
				dEven[2*i] = s[4*i]
				dEven[2*i+1] = s[4*i+1]
				dOdd[2*i] = s[4*i+2]
				dOdd[2*i+1] = s[4*i+3]
			}
		}
	}
}

func dequantU16ToF16(dst, src []byte, scale float32) {
	kernel.DequantU16ToF16(dst, src, scale)
}

func dequantU16UnpermuteToF16(dst, src []byte, scale float32, count, nKV, hD int) {
	half := hD / 2
	halfB := half * 2
	headB := hD * 2
	rowB := nKV * headB
	for t := 0; t < count; t++ {
		tOff := t * rowB
		for h := 0; h < nKV; h++ {
			base := tOff + h*headB
			kernel.DequantU16InterleaveToF16(
				dst[base:base+headB],
				src[base:base+halfB],
				src[base+halfB:base+headB],
				scale,
				half,
			)
		}
	}
}

func quantF16ToU16(dst, src []byte, invScale float32) {
	n := len(src) / 2
	for i := 0; i < n; i++ {
		v := kernel.F16ToF32(binary.LittleEndian.Uint16(src[i*2:]))
		q := int32(math.Round(float64(v*invScale))) + 32768
		if q < 0 {
			q = 0
		} else if q > 65535 {
			q = 65535
		}
		binary.LittleEndian.PutUint16(dst[i*2:], uint16(q))
	}
}

func quantF16PermuteToU16(dst, src []byte, invScale float32, count, nKV, hD int) {
	half := hD / 2
	headB := hD * 2
	rowB := nKV * headB
	for t := 0; t < count; t++ {
		tOff := t * rowB
		for h := 0; h < nKV; h++ {
			base := tOff + h*headB
			for i := 0; i < half; i++ {
				ve := kernel.F16ToF32(binary.LittleEndian.Uint16(src[base+4*i:]))
				vo := kernel.F16ToF32(binary.LittleEndian.Uint16(src[base+4*i+2:]))
				qe := int32(math.Round(float64(ve*invScale))) + 32768
				qo := int32(math.Round(float64(vo*invScale))) + 32768
				if qe < 0 {
					qe = 0
				} else if qe > 65535 {
					qe = 65535
				}
				if qo < 0 {
					qo = 0
				} else if qo > 65535 {
					qo = 65535
				}
				binary.LittleEndian.PutUint16(dst[base+2*i:], uint16(qe))
				binary.LittleEndian.PutUint16(dst[base+(half+i)*2:], uint16(qo))
			}
		}
	}
}

// ExportStateToCPU transfers NPU KV cache slots [startPos .. startPos+count) directly
// into the CPU engine's kvcache.Cache with 0 allocations!
func (e *Engine) ExportStateToCPU(cpuEng *engine.Engine, startPos, count int) error {
	if cpuEng == nil || cpuEng.KV == nil {
		return fmt.Errorf("npu/runtime: nil CPU engine for KV handoff")
	}
	if count <= 0 {
		return nil
	}
	if e.Spec.NLayers != cpuEng.KV.Cfg.NLayers {
		return fmt.Errorf("npu/runtime: KV handoff layer mismatch (npu=%d cpu=%d)", e.Spec.NLayers, cpuEng.KV.Cfg.NLayers)
	}
	if startPos < 0 || startPos+count > e.MaxSeqLen || startPos+count > cpuEng.KV.Cfg.MaxSeqLen {
		return fmt.Errorf("npu/runtime: KV handoff range [%d..%d) out of bounds (npuMax=%d cpuMax=%d)",
			startPos, startPos+count, e.MaxSeqLen, cpuEng.KV.Cfg.MaxSeqLen)
	}

	useDirect := e.directPrefillValid && startPos == 0 && count <= e.directPrefillN
	e.kvExpTask = kvExportTask{
		e:        e,
		cpuEng:   cpuEng,
		startPos: startPos,
		count:    count,
		direct:   useDirect,
	}
	if e.lmPool != nil && count >= 16 && e.Spec.NLayers >= 4 {
		e.lmPool.Run(e.kvThreads, runKVExportWorker, unsafe.Pointer(&e.kvExpTask))
	} else {
		runKVExportWorker(0, 1, unsafe.Pointer(&e.kvExpTask))
	}

	endPos := startPos + count
	cpuEng.KV.SyncMeta(e.kvTokens[:endPos], endPos)
	return nil
}

// ImportStateFromCPU imports CPU KV cache slots [startPos .. startPos+count) back into the
// NPU KV buffers for seamless multi-turn NPU prefill after CPU decode (0 allocs!).
func (e *Engine) ImportStateFromCPU(cpuEng *engine.Engine, startPos, count int) error {
	if cpuEng == nil || cpuEng.KV == nil {
		return fmt.Errorf("npu/runtime: nil CPU engine for KV import")
	}
	if count <= 0 {
		return nil
	}
	if cpuEng.KV.Cfg.DType != kvcache.DTypeF16 {
		return fmt.Errorf("npu/runtime: ImportStateFromCPU requires F16 CPU KV cache (got %s)", cpuEng.KV.Cfg.DType)
	}
	if startPos < 0 || startPos+count > e.MaxSeqLen || startPos+count > cpuEng.KV.Cfg.MaxSeqLen {
		return fmt.Errorf("npu/runtime: KV import range [%d..%d) out of bounds", startPos, startPos+count)
	}
	e.flushDirectPrefillKV()
	nKV := e.Spec.NKVHeads
	hD := e.Spec.HeadDim
	nBytes := count * e.kvRowB
	dstOff := startPos * e.kvRowB
	for l := 0; l < e.Spec.NLayers; l++ {
		srcK, srcV := cpuEng.KV.RawLayerBytes(l, startPos, count)
		dstK := e.kvRowK[l][dstOff : dstOff+nBytes]
		dstV := e.kvRowV[l][dstOff : dstOff+nBytes]
		if !e.kvIsU16 {
			if e.Spec.RopeNeoX {
				copy(dstK, srcK)
			} else {
				permuteInterleavedToHalfSplitF16(dstK, srcK, count, nKV, hD)
			}
			copy(dstV, srcV)
		} else {
			if e.Spec.RopeNeoX {
				quantF16ToU16(dstK, srcK, e.kvInvK[l])
			} else {
				quantF16PermuteToU16(dstK, srcK, e.kvInvK[l], count, nKV, hD)
			}
			quantF16ToU16(dstV, srcV, e.kvInvV[l])
		}
		if len(e.warmShards) > 0 {
			e.scatterToShards(e.warmShards, e.WarmPast, l, startPos, count, dstK, dstV)
		}
		if len(e.decodeShards) > 0 {
			e.scatterToShards(e.decodeShards, e.DecodePast, l, startPos, count, dstK, dstV)
		}
		if len(e.verifyShards) > 0 {
			e.scatterToShards(e.verifyShards, e.DecodePast, l, startPos, count, dstK, dstV)
		}
	}
	toks := cpuEng.KV.Tokens()
	endPos := startPos + count
	for i := startPos; i < endPos && i < len(toks); i++ {
		e.kvTokens[i] = toks[i]
	}
	if endPos > e.kvSeqLen {
		e.kvSeqLen = endPos
	}
	e.kvStats.SeqLen = e.kvSeqLen
	e.kvStats.BytesUsed = e.Spec.NLayers * e.kvSeqLen * e.kvRowB * 2
	return nil
}
