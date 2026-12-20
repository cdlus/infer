package runtime

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"path/filepath"
	goruntime "runtime"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/gpuprobe"
	"github.com/cdlus/infer/internal/gpu/spirv"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/patch"
	"github.com/cdlus/infer/internal/suffix"
)

// Load opens a GGUF model, probes GPU hardware & model shapes empirically, uploads weights to GPU,
// synthesizes & compiles only the winning SPIR-V pipelines, and prepares a zero-alloc GPU Engine.
func Load(gf *gguf.File, opts Options) (*Engine, error) {
	if !vk.Available() {
		return nil, fmt.Errorf("gpu/runtime: Vulkan compute unavailable on this system")
	}
	ctx, err := vk.Init()
	if err != nil {
		return nil, err
	}

	e, err := loadWithContext(ctx, gf, opts)
	if err != nil {
		ctx.Close()
		return nil, err
	}
	return e, nil
}

func loadWithContext(ctx *vk.Context, gf *gguf.File, opts Options) (*Engine, error) {
	// 1. Parse full GGUF architecture spec (Llama, SmolLM2, Mistral, Qwen2/3, Gemma 1/2/3, Phi-3/4, Sparse MoE!)
	spec, err := gguf.ParseArchSpec(gf)
	if err != nil {
		return nil, fmt.Errorf("gpu/runtime: %w", err)
	}
	dim := spec.Dim
	nLayers := spec.NLayers
	nHeads := spec.NHeads
	nKVHeads := spec.NKVHeads
	headDim := spec.HeadDim
	rotDim := spec.RotDim
	hiddenDim := spec.HiddenDim
	maxHidden := hiddenDim
	if spec.ExpertHiddenDim > maxHidden {
		maxHidden = spec.ExpertHiddenDim
	}
	if spec.SharedExpertHiddenDim > maxHidden {
		maxHidden = spec.SharedExpertHiddenDim
	}

	maxSeq := opts.MaxSeqLen
	if maxSeq <= 0 || maxSeq > spec.ContextLen {
		maxSeq = spec.ContextLen
	}
	if maxSeq > 4096 && opts.MaxSeqLen <= 0 {
		maxSeq = 4096
	}
	sinkTokens := opts.SinkTokens
	if sinkTokens <= 0 && maxSeq >= 16 {
		sinkTokens = 4
	}
	if sinkTokens >= maxSeq/2 {
		sinkTokens = maxSeq / 4
	}

	actKind := spirv.ActSiLU
	if spec.UseGeGLU {
		actKind = spirv.ActGeLU
	}

	embTI, ok := gf.Tensors["token_embd.weight"]
	if !ok {
		return nil, fmt.Errorf("gpu/runtime: missing token_embd.weight")
	}
	vocabSize := embTI.Rows()
	if _, ok := gf.Tensors["output_norm.weight"]; !ok {
		return nil, fmt.Errorf("gpu/runtime: missing output_norm.weight")
	}
	_, hasOut := gf.Tensors["output.weight"]

	// 2. Hardware Shape Probe on this GPU & Resolve Composable Model Patch
	activePatch := opts.Patch
	if activePatch == nil {
		activePatch = patch.Default()
	}
	activePatch.Normalize()

	var gpuHash string
	if opts.CacheDir != "" {
		_ = os.MkdirAll(opts.CacheDir, 0o755)
		sum := sha256.Sum256([]byte(fmt.Sprintf("%s|%d|%d|%v|%v|%d",
			ctx.Info.Name, ctx.Info.VendorID, ctx.Info.SubgroupSize, ctx.Info.HasIntegerDotProduct, ctx.Info.HasFloat16, ctx.Info.MaxSharedMemBytes)))
		gpuHash = hex.EncodeToString(sum[:8])
	}

	hwProf := opts.GPUProfile
	if hwProf == nil && opts.CacheDir != "" {
		hwCachePath := filepath.Join(opts.CacheDir, "gpuhw_"+gpuHash+".json")
		if cached, err := gpuprobe.LoadGPUProfileJSON(hwCachePath); err == nil && cached.DeviceName == ctx.Info.Name {
			hwProf = cached
		}
	}
	if hwProf == nil {
		hwProf, err = gpuprobe.ProbeGPUHardware(ctx)
		if err != nil {
			return nil, err
		}
		if opts.CacheDir != "" {
			_ = hwProf.SaveJSON(filepath.Join(opts.CacheDir, "gpuhw_"+gpuHash+".json"))
		}
	}

	// planRepack computes the destination type, mode, rowBytes, and exact byte length WITHOUT
	// touching or allocating any weight data (Pass 1 = pure metadata arithmetic, 0 RAM spike!).
	planRepack := func(srcType gguf.GGMLType, rawLen, rows, cols int, allowRepack bool) (gguf.GGMLType, string, uint32, uint64) {
		srcRB := uint32(srcType.RowBytes(cols))
		if !allowRepack || !hwProf.HasDP4A || rows <= 0 || cols <= 0 {
			return srcType, "", srcRB, uint64(rawLen)
		}
		bs := srcType.BlockSize()
		if bs == 0 || cols%bs != 0 || rawLen < rows*int(srcRB) {
			return srcType, "", srcRB, uint64(rawLen)
		}
		_, mode := activePatch.ShouldRepackWeight(srcType)
		switch mode {
		case "iq4_to_q8":
			if srcType == gguf.TypeIQ4_NL || srcType == gguf.TypeIQ4_XS {
				rb := uint32(gguf.TypeQ8_0_SOA16.RowBytes(cols))
				return gguf.TypeQ8_0_SOA16, "iq4_to_q8", rb, uint64(rows) * uint64(rb)
			}
		case "soa16":
			if dt, ok := gguf.CanRepackSOA16(srcType); ok {
				rb := uint32(dt.RowBytes(cols))
				return dt, "soa16", rb, uint64(rows) * uint64(rb)
			}
		}
		return srcType, "", srcRB, uint64(rawLen)
	}

	// 3. Pass 1: Plan all model weight layouts into ONE contiguous GPU bufW partitioned into
	//    <= MaxStorageBufferRange aligned SSBO descriptor windows (supports multi-GB models on 128 MiB SSBO GPUs like Adreno!).
	maxWin := uint64(ctx.Info.MaxStorageBufferRange)
	if maxWin == 0 || maxWin > (1<<30) {
		maxWin = 1 << 30 // Cap single window at 1 GiB so uint32 relative offsets never overflow
	}
	winAlign := ctx.Info.MinStorageBufAlign
	if winAlign < 256 {
		winAlign = 256
	}
	alignUp64 := func(v, a uint64) uint64 { return (v + a - 1) &^ (a - 1) }

	type uploadJob struct {
		srcType gguf.GGMLType
		src     []byte // slice header only; streamed via OS ReadAt in Pass 2 (0 mmap Working Set faults!)
		dstType gguf.GGMLType
		mode    string
		rows    int
		cols    int
		byteOff uint64
		dstLen  uint64
	}
	var uploads []uploadJob
	type uploadedLoc struct {
		winIdx   int
		byteOff  uint32
		rowBytes uint32
		typ      gguf.GGMLType
	}
	uploaded := make(map[string]uploadedLoc, len(gf.Tensors))
	type shardedEntry struct {
		shards []tensorShard
		typ    gguf.GGMLType
	}
	shardedCache := make(map[string]shardedEntry, 4)

	weightWins := []weightWindow{{Offset: 0}}
	curWin := 0
	var weightCursor uint64

	startNewWindow := func() {
		used := weightCursor - weightWins[curWin].Offset
		if used == 0 {
			return
		}
		weightWins[curWin].Range = alignUp64(used, 64)
		weightCursor = alignUp64(weightCursor, winAlign)
		weightWins = append(weightWins, weightWindow{Offset: weightCursor})
		curWin = len(weightWins) - 1
	}

	ensureWindowFits := func(bytes uint64) {
		used := weightCursor - weightWins[curWin].Offset
		need := alignUp64(bytes, 64)
		if used > 0 && used+need > maxWin {
			startNewWindow()
		}
	}

	registerTensor := func(name string, required bool) (gpuTensor, error) {
		ti, exists := gf.Tensors[name]
		if !exists {
			if required {
				return gpuTensor{}, fmt.Errorf("gpu/runtime: missing required tensor %s", name)
			}
			return gpuTensor{}, nil
		}
		k := ti.Cols()
		n := ti.Rows()
		loc, already := uploaded[name]
		if !already {
			// Support stacked 3D MoE tensors (Dims = [K, N, nExperts]) by repacking totalRows = len(Data)/srcRB!
			isMatrix := len(ti.Dims) >= 2
			srcRB := ti.Type.RowBytes(k)
			totalRows := n
			if isMatrix && srcRB > 0 && len(ti.Data) >= n*srcRB && len(ti.Data)%srcRB == 0 {
				totalRows = len(ti.Data) / srcRB
			}
			dstType, mode, rb, dstLen := planRepack(ti.Type, len(ti.Data), totalRows, k, isMatrix)
			ensureWindowFits(dstLen)
			loc = uploadedLoc{
				winIdx:   curWin,
				byteOff:  uint32(weightCursor - weightWins[curWin].Offset),
				rowBytes: rb,
				typ:      dstType,
			}
			uploaded[name] = loc
			uploads = append(uploads, uploadJob{
				srcType: ti.Type, src: ti.Data, dstType: dstType, mode: mode,
				rows: totalRows, cols: k, byteOff: weightCursor, dstLen: dstLen,
			})
			weightCursor = alignUp64(weightCursor+dstLen, 64)
		}
		return gpuTensor{
			WinIdx:      loc.winIdx,
			ByteOff:     loc.byteOff,
			RowBytes:    loc.rowBytes,
			ExpertBytes: uint32(n) * loc.rowBytes,
			N:           n,
			K:           k,
			Type:        loc.typ,
			Present:     true,
		}, nil
	}

	registerShardedTensor := func(name string) ([]tensorShard, gguf.GGMLType, int, error) {
		ti, exists := gf.Tensors[name]
		if !exists {
			return nil, 0, 0, fmt.Errorf("gpu/runtime: missing required tensor %s", name)
		}
		if cached, ok := shardedCache[name]; ok {
			return cached.shards, cached.typ, ti.Cols(), nil
		}
		totalRows := uint32(ti.Rows())
		k := ti.Cols()
		srcRB := uint32(ti.Type.RowBytes(k))
		dstType, mode, dstRB, totalDstBytes := planRepack(ti.Type, int(uint64(totalRows)*uint64(srcRB)), int(totalRows), k, true)
		var shards []tensorShard
		if alignUp64(totalDstBytes, 64) <= maxWin {
			ensureWindowFits(totalDstBytes)
			off := uint32(weightCursor - weightWins[curWin].Offset)
			uploads = append(uploads, uploadJob{
				srcType: ti.Type, src: ti.Data[:uint64(totalRows)*uint64(srcRB)], dstType: dstType, mode: mode,
				rows: int(totalRows), cols: k, byteOff: weightCursor, dstLen: totalDstBytes,
			})
			shards = append(shards, tensorShard{
				WinIdx: curWin, ByteOff: off, RowStart: 0, Rows: totalRows, RowBytes: dstRB,
			})
			weightCursor = alignUp64(weightCursor+totalDstBytes, 64)
		} else {
			// Split rows across <= maxWin windows (rounded to multiple of 64 rows for clean WG tiles!)
			rowsPerShard := uint32((maxWin - 4096) / uint64(dstRB))
			if rowsPerShard >= 64 {
				rowsPerShard &^= 63
			}
			if rowsPerShard == 0 {
				rowsPerShard = 1
			}
			for r := uint32(0); r < totalRows; r += rowsPerShard {
				cnt := rowsPerShard
				if r+cnt > totalRows {
					cnt = totalRows - r
				}
				srcOff := uint64(r) * uint64(srcRB)
				srcSz := uint64(cnt) * uint64(srcRB)
				dstSz := uint64(cnt) * uint64(dstRB)
				ensureWindowFits(dstSz)
				off := uint32(weightCursor - weightWins[curWin].Offset)
				uploads = append(uploads, uploadJob{
					srcType: ti.Type, src: ti.Data[srcOff : srcOff+srcSz], dstType: dstType, mode: mode,
					rows: int(cnt), cols: k, byteOff: weightCursor, dstLen: dstSz,
				})
				shards = append(shards, tensorShard{
					WinIdx: curWin, ByteOff: off, RowStart: r, Rows: cnt, RowBytes: dstRB,
				})
				weightCursor = alignUp64(weightCursor+dstSz, 64)
			}
		}
		shardedCache[name] = shardedEntry{shards: shards, typ: dstType}
		return shards, dstType, k, nil
	}

	registerSlice := func(s gguf.TensorSlice) (gpuTensor, error) {
		base, err := registerTensor(s.BaseName, true)
		if err != nil {
			return gpuTensor{}, err
		}
		extraOff := uint32(s.ExtraByteOff)
		if base.Type != s.Type && s.RowBytes > 0 {
			rowStart := s.ExtraByteOff / s.RowBytes
			extraOff = uint32(rowStart) * base.RowBytes
		}
		return gpuTensor{
			WinIdx:   base.WinIdx,
			ByteOff:  base.ByteOff + extraOff,
			RowBytes: base.RowBytes,
			N:        s.Rows,
			K:        s.Cols,
			Type:     base.Type,
			Present:  true,
		}, nil
	}

	// registerExpertPack uploads legacy per-expert tensors contiguously with uniform expertBytes stride!
	registerExpertPack := func(prefix, stem string, count int) (gpuTensor, error) {
		var first *gguf.TensorInfo
		var dstType gguf.GGMLType
		var mode string
		var dstRB, expBytes uint32
		expSrcs := make([][]byte, count)
		for ex := 0; ex < count; ex++ {
			name := fmt.Sprintf("%s%s.%d.weight", prefix, stem, ex)
			ti, ok := gf.Tensors[name]
			if !ok {
				return gpuTensor{}, fmt.Errorf("gpu/runtime: missing MoE expert tensor %s", name)
			}
			srcExpBytes := ti.Rows() * ti.Type.RowBytes(ti.Cols())
			expSrcs[ex] = ti.Data[:srcExpBytes]
			if ex == 0 {
				first = ti
				dt, md, rb, dLen := planRepack(ti.Type, srcExpBytes, ti.Rows(), ti.Cols(), true)
				dstType = dt
				mode = md
				dstRB = rb
				expBytes = uint32(dLen)
			}
		}
		totalBytes := uint64(count) * uint64(expBytes)
		ensureWindowFits(totalBytes)
		winIdx := curWin
		baseRelOff := uint32(weightCursor - weightWins[curWin].Offset)
		baseAbsOff := weightCursor
		for ex := 0; ex < count; ex++ {
			uploads = append(uploads, uploadJob{
				srcType: first.Type, src: expSrcs[ex], dstType: dstType, mode: mode,
				rows: first.Rows(), cols: first.Cols(),
				byteOff: baseAbsOff + uint64(ex)*uint64(expBytes), dstLen: uint64(expBytes),
			})
		}
		weightCursor = alignUp64(baseAbsOff+totalBytes, 64)
		return gpuTensor{
			WinIdx:      winIdx,
			ByteOff:     baseRelOff,
			RowBytes:    dstRB,
			ExpertBytes: expBytes,
			N:           first.Rows(),
			K:           first.Cols(),
			Type:        dstType,
			Present:     true,
		}, nil
	}

	embShards, embType, _, err := registerShardedTensor("token_embd.weight")
	if err != nil {
		return nil, err
	}
	outNormT, err := registerTensor("output_norm.weight", true)
	if err != nil {
		return nil, err
	}
	lmName := "token_embd.weight"
	if hasOut {
		lmName = "output.weight"
	}
	lmHeadShards, lmHeadType, lmHeadK, err := registerShardedTensor(lmName)
	if err != nil {
		return nil, err
	}

	qDim := nHeads * headDim
	kvDim := nKVHeads * headDim

	layers := make([]gpuLayer, nLayers)
	var probeRefs []gpuprobe.TensorRef
	var probeWinIdxs []int
	var l0QIdx, l0KIdx, l0VIdx, l0GIdx, l0UIdx = -1, -1, -1, -1, -1
	addRef := func(role, name string, t gpuTensor) int {
		idx := len(probeRefs)
		probeRefs = append(probeRefs, gpuprobe.TensorRef{
			Role:     role,
			Name:     name,
			ByteOff:  t.ByteOff,
			RowBytes: t.RowBytes,
			N:        t.N,
			K:        t.K,
			Type:     t.Type,
		})
		probeWinIdxs = append(probeWinIdxs, t.WinIdx)
		return idx
	}

	kvIdx := 0
	convIdx := 0
	for l := 0; l < nLayers; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		// Keep all tensors of layer l inside a single SSBO window whenever the layer fits <= maxWin!
		var layerEst uint64
		for _, ti := range gf.TensorList {
			if strings.HasPrefix(ti.Name, p) {
				sz := uint64(len(ti.Data))
				if activePatch.RepackIQ4ToQ8 && (ti.Type == gguf.TypeIQ4_NL || ti.Type == gguf.TypeIQ4_XS) {
					sz = sz*2 + 4096
				}
				layerEst += alignUp64(sz, 64)
			}
		}
		if layerEst+4096 <= maxWin {
			ensureWindowFits(layerEst + 4096)
		}

		var lay gpuLayer
		lay.winIdx = curWin
		lay.slidingWindow = uint32(spec.LayerSlidingWindow(l))
		lay.useSWARoPE = spec.LayerUsesSWARoPE(l)

		if lay.attnNorm, err = registerTensor(p+"attn_norm.weight", true); err != nil {
			return nil, err
		}
		if lay.ffnNorm, err = registerTensor(p+"ffn_norm.weight", true); err != nil {
			return nil, err
		}
		lay.qNorm, _ = registerTensor(p+"attn_q_norm.weight", false)
		lay.kNorm, _ = registerTensor(p+"attn_k_norm.weight", false)
		lay.postAttnNorm, _ = registerTensor(p+"post_attention_norm.weight", false)
		if pfn := gguf.ResolvePostFFNNorm(gf, l); pfn != nil {
			lay.postFFNNorm, _ = registerTensor(pfn.Name, false)
		}

		if l < len(spec.LayerIsConv) && spec.LayerIsConv[l] {
			lay.isConv = true
			lay.convLayerIdx = convIdx
			convIdx++
			if lay.convIn, err = registerTensor(p+"shortconv.in_proj.weight", true); err != nil {
				return nil, err
			}
			if lay.convW, err = registerTensor(p+"shortconv.conv.weight", true); err != nil {
				return nil, err
			}
			if lay.convOut, err = registerTensor(p+"shortconv.out_proj.weight", true); err != nil {
				return nil, err
			}
			addRef("conv_in", p+"shortconv.in_proj.weight", lay.convIn)
			addRef("conv_out", p+"shortconv.out_proj.weight", lay.convOut)
		} else {
			lay.kvLayerIdx = kvIdx
			kvIdx++
			// Q, K, V (+ Phi-3/4 fused attn_qkv zero-copy slicing!)
			sq, sk, sv, sqB, skB, svB, err := gguf.ResolveQKV(gf, l, qDim, kvDim)
			if err != nil {
				return nil, fmt.Errorf("gpu/runtime: %w", err)
			}
			if lay.q, err = registerSlice(sq); err != nil {
				return nil, err
			}
			if lay.k, err = registerSlice(sk); err != nil {
				return nil, err
			}
			if lay.v, err = registerSlice(sv); err != nil {
				return nil, err
			}
			if sqB != nil {
				lay.qBias, _ = registerSlice(*sqB)
			}
			if skB != nil {
				lay.kBias, _ = registerSlice(*skB)
			}
			if svB != nil {
				lay.vBias, _ = registerSlice(*svB)
			}
			lay.attnGate, _ = registerTensor(p+"attn_gate.weight", false)
			if lay.attnO, err = registerTensor(p+"attn_output.weight", true); err != nil {
				return nil, err
			}

			qi := addRef("attn_q", p+"attn_q.weight", lay.q)
			ki := addRef("attn_k", p+"attn_k.weight", lay.k)
			vi := addRef("attn_v", p+"attn_v.weight", lay.v)
			if lay.attnGate.Present {
				addRef("attn_gate", p+"attn_gate.weight", lay.attnGate)
			}
			addRef("attn_o", p+"attn_output.weight", lay.attnO)
			if l0QIdx < 0 {
				l0QIdx, l0KIdx, l0VIdx = qi, ki, vi
			}
		}

		// Sparse MoE vs Dense FFN (+ Phi-3/4 fused ffn_up slicing!)
		if _, hasRouter := gf.Tensors[p+"ffn_gate_inp.weight"]; hasRouter && spec.IsMoE() {
			lay.isMoE = true
			if lay.moeRouter, err = registerTensor(p+"ffn_gate_inp.weight", true); err != nil {
				return nil, err
			}
			if _, stacked := gf.Tensors[p+"ffn_gate_exps.weight"]; stacked {
				if lay.moeGate, err = registerTensor(p+"ffn_gate_exps.weight", true); err != nil {
					return nil, err
				}
				if lay.moeUp, err = registerTensor(p+"ffn_up_exps.weight", true); err != nil {
					return nil, err
				}
				if lay.moeDown, err = registerTensor(p+"ffn_down_exps.weight", true); err != nil {
					return nil, err
				}
			} else {
				if lay.moeGate, err = registerExpertPack(p, "ffn_gate", spec.ExpertCount); err != nil {
					return nil, err
				}
				if lay.moeUp, err = registerExpertPack(p, "ffn_up", spec.ExpertCount); err != nil {
					return nil, err
				}
				if lay.moeDown, err = registerExpertPack(p, "ffn_down", spec.ExpertCount); err != nil {
					return nil, err
				}
			}
			addRef("moe_router", p+"ffn_gate_inp.weight", lay.moeRouter)
			gi := addRef("ffn_gate", p+"ffn_gate_exps.weight", lay.moeGate)
			ui := addRef("ffn_up", p+"ffn_up_exps.weight", lay.moeUp)
			addRef("ffn_down", p+"ffn_down_exps.weight", lay.moeDown)
			if l0GIdx < 0 {
				l0GIdx, l0UIdx = gi, ui
			}
			if _, hasSh := gf.Tensors[p+"ffn_gate_shexp.weight"]; hasSh {
				lay.hasSharedExp = true
				if lay.shGate, err = registerTensor(p+"ffn_gate_shexp.weight", true); err != nil {
					return nil, err
				}
				if lay.shUp, err = registerTensor(p+"ffn_up_shexp.weight", true); err != nil {
					return nil, err
				}
				if lay.shDown, err = registerTensor(p+"ffn_down_shexp.weight", true); err != nil {
					return nil, err
				}
				lay.shGateInp, _ = registerTensor(p+"ffn_gate_inp_shexp.weight", false)
				addRef("ffn_gate", p+"ffn_gate_shexp.weight", lay.shGate)
				addRef("ffn_up", p+"ffn_up_shexp.weight", lay.shUp)
				addRef("ffn_down", p+"ffn_down_shexp.weight", lay.shDown)
			}
		} else {
			sg, su, err := gguf.ResolveFFNGateUp(gf, l, hiddenDim)
			if err != nil {
				return nil, fmt.Errorf("gpu/runtime: %w", err)
			}
			if lay.ffnGate, err = registerSlice(sg); err != nil {
				return nil, err
			}
			if lay.ffnUp, err = registerSlice(su); err != nil {
				return nil, err
			}
			if lay.ffnDown, err = registerTensor(p+"ffn_down.weight", true); err != nil {
				return nil, err
			}
			gi := addRef("ffn_gate", p+"ffn_gate.weight", lay.ffnGate)
			ui := addRef("ffn_up", p+"ffn_up.weight", lay.ffnUp)
			addRef("ffn_down", p+"ffn_down.weight", lay.ffnDown)
			if l0GIdx < 0 {
				l0GIdx, l0UIdx = gi, ui
			}
		}
		layers[l] = lay
	}

	// Probe LMHead using its first shard (exact same row width & memory regime, strictly <= maxWin!)
	lm0 := lmHeadShards[0]
	addRef("lm_head", lmName, gpuTensor{
		WinIdx: lm0.WinIdx, ByteOff: lm0.ByteOff, RowBytes: lm0.RowBytes,
		N: int(lm0.Rows), K: lmHeadK, Type: lmHeadType, Present: true,
	})

	// Finalize the last SSBO weight window & populate finalized WinOffset/WinRange on probeRefs!
	lastUsed := alignUp64(weightCursor-weightWins[curWin].Offset, 64)
	if lastUsed == 0 {
		lastUsed = 64
	}
	weightWins[curWin].Range = lastUsed
	for i := range probeRefs {
		w := weightWins[probeWinIdxs[i]]
		probeRefs[i].WinOffset = w.Offset
		probeRefs[i].WinRange = w.Range
	}

	// Pass 2: Allocate single contiguous GPU weight arena & stream-repack directly into bufW.Mapped
	// across CPU cores via OS ReadAt (ZERO full-model Go heap copies, ZERO CPU mmap Working Set faults!).
	bufWSize := alignUp64(weightCursor, 64) + 64
	bufW, err := ctx.AllocBuffer(bufWSize, true)
	if err != nil {
		return nil, fmt.Errorf("gpu/runtime: alloc weight buffer (%.1f MiB): %w", float64(bufWSize)/(1<<20), err)
	}
	if len(uploads) > 0 {
		workers := goruntime.GOMAXPROCS(0)
		if workers > 12 {
			workers = 12
		}
		if workers > len(uploads) {
			workers = len(uploads)
		}
		if workers < 1 {
			workers = 1
		}
		var wg sync.WaitGroup
		var nextUp atomic.Int64
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			go func() {
				defer wg.Done()
				scratch := make([]byte, 2<<20)
				for {
					idx := int(nextUp.Add(1) - 1)
					if idx >= len(uploads) {
						return
					}
					up := &uploads[idx]
					dst := bufW.Mapped[up.byteOff : up.byteOff+up.dstLen]
					if up.mode == "" {
						if !gf.ReadSliceBypassingMmap(up.src[:up.dstLen], dst) {
							copy(dst, up.src[:up.dstLen])
						}
					} else {
						gguf.StreamUploadGPUInto(gf, up.srcType, up.src, up.dstType, dst, up.rows, up.cols, up.mode, scratch)
					}
				}
			}()
		}
		wg.Wait()
	}

	// 4. Build layer execution schedule (+ dedicated per-repeat KV slices for LayerLoop!) & layout bufAct!
	rotHalf := rotDim / 2
	baseKVLayers := kvIdx
	if baseKVLayers <= 0 {
		baseKVLayers = spec.NumAttnLayers
	}
	if baseKVLayers <= 0 {
		baseKVLayers = nLayers
	}
	var fullSchedule []layerStep
	var draftLoopSchedule []layerStep
	if activePatch.LayerLoop.Enabled && nLayers > 0 {
		s := activePatch.LayerLoop.StartLayer
		end := activePatch.LayerLoop.EndLayer
		if s < 0 {
			s = 0
		}
		if end >= nLayers {
			end = nLayers - 1
		}
		if end < s {
			end = s
		}
		reps := activePatch.LayerLoop.Repeats
		if reps < 2 {
			reps = 2
		}
		dReps := activePatch.LayerLoop.DraftRepeats
		if dReps < 1 || dReps >= reps {
			dReps = 1
		}
		for l := 0; l < s; l++ {
			st := layerStep{layerIdx: l, kvIdx: layers[l].kvLayerIdx}
			fullSchedule = append(fullSchedule, st)
			draftLoopSchedule = append(draftLoopSchedule, st)
		}
		nextKV := baseKVLayers
		for rep := 0; rep < reps; rep++ {
			for l := s; l <= end; l++ {
				kIdx := layers[l].kvLayerIdx
				if rep > 0 && !layers[l].isConv {
					kIdx = nextKV
					nextKV++
				}
				st := layerStep{layerIdx: l, kvIdx: kIdx}
				fullSchedule = append(fullSchedule, st)
				if rep < dReps {
					draftLoopSchedule = append(draftLoopSchedule, st)
				}
			}
		}
		for l := end + 1; l < nLayers; l++ {
			st := layerStep{layerIdx: l, kvIdx: layers[l].kvLayerIdx}
			fullSchedule = append(fullSchedule, st)
			draftLoopSchedule = append(draftLoopSchedule, st)
		}
		kvIdx = nextKV
	} else {
		fullSchedule = make([]layerStep, nLayers)
		for l := 0; l < nLayers; l++ {
			fullSchedule[l] = layerStep{layerIdx: l, kvIdx: layers[l].kvLayerIdx}
		}
	}
	kvLayers := kvIdx
	if kvLayers <= 0 {
		kvLayers = baseKVLayers
	}
	numConv := spec.NumConvLayers
	dConv := 0
	if numConv > 0 && spec.ShortConvLCache > 1 {
		dConv = spec.ShortConvLCache - 1
	}
	convStateFloats := numConv * dConv * dim

	xb2Dim := qDim
	if dim > xb2Dim {
		xb2Dim = dim
	}
	maxK := dim
	if maxHidden > maxK {
		maxK = maxHidden
	}
	if qDim > maxK {
		maxK = qDim
	}
	xQ8Words := ((maxK + 31) / 32) * spirv.Q8ActBlockWords
	hbQ8Words := ((maxHidden + 31) / 32) * spirv.Q8ActBlockWords
	bQ8DimMax := dim
	if qDim > bQ8DimMax {
		bQ8DimMax = qDim
	}
	bQ8Stride := uint32(((bQ8DimMax + 31) / 32) * spirv.Q8ActBlockWords)
	bHbQ8Stride := uint32(hbQ8Words)

	align16 := func(v uint32) uint32 { return (v + 15) &^ 15 }
	cur := uint32(0)
	allocWords := func(n int) uint32 {
		if n < 0 {
			n = 0
		}
		off := cur
		cur = align16(cur + uint32(n))
		return off
	}

	dynOff := allocWords(16)
	xOff := allocWords(dim)
	xbOff := allocWords(dim)
	xb2Off := allocWords(xb2Dim)
	xb3Off := allocWords(dim)
	qOff := allocWords(qDim)
	kOff := allocWords(kvDim)
	vOff := allocWords(kvDim)
	hbOff := allocWords(maxHidden)
	hb2Off := allocWords(maxHidden)
	var bcxOff, convStateOff, attnGateOff uint32
	convBatchCap := 1
	if numConv > 0 {
		bcxOff = allocWords(3 * dim)
		// Allocate up to 32 parallel ShortConv sequence states (fills tileM=32 2D GEMM 100%!)
		if uint64(convStateFloats)*32*4 <= 24<<20 {
			convBatchCap = 32
		} else if uint64(convStateFloats)*16*4 <= 24<<20 {
			convBatchCap = 16
		}
		convStateOff = allocWords(convBatchCap * convStateFloats)
	}
	if spec.HasAttnGate {
		attnGateOff = allocWords(nHeads)
	}
	// O(1) FlashAttention-2 Split-K scratch (replaces O(nHeads * maxSeq) att buffer!)
	splitScratchOff := allocWords(nHeads * SplitKNumSplits * (headDim + 2))
	// Multi-token logits slab (up to 32 tokens <= 16 MiB) for 2D Batched LMHead & Speculative Verification!
	logitsBatchCap := 32
	for logitsBatchCap > 1 && uint64(vocabSize)*uint64(logitsBatchCap)*4 > 16<<20 {
		logitsBatchCap >>= 1
	}
	logitsAlloc := vocabSize * logitsBatchCap
	if qDim+2*kvDim > logitsAlloc {
		logitsAlloc = qDim + 2*kvDim
	}
	if maxHidden > logitsAlloc {
		logitsAlloc = maxHidden
	}
	if numConv > 0 && 3*dim > logitsAlloc {
		logitsAlloc = 3 * dim
	}
	logitsOff := allocWords(logitsAlloc)
	argmaxValOff := allocWords(int(spirv.ArgMaxNumGroups))
	argmaxIdxOff := allocWords(int(spirv.ArgMaxNumGroups))
	gpuOutToksOff := allocWords(MaxPrefillBatch)
	xQ8WordOff := allocWords(xQ8Words)
	hbQ8WordOff := allocWords(hbQ8Words)

	var moeLogitsOff, moeIdxOff, moeWeightOff uint32
	if spec.IsMoE() {
		moeLogitsOff = allocWords(MaxPrefillBatch * spec.ExpertCount)
		moeIdxOff = allocWords(MaxPrefillBatch * spec.ExpertUsedCount)
		moeWeightOff = allocWords(MaxPrefillBatch * spec.ExpertUsedCount)
	}

	// Pre-allocated Tiled GPU GEMM Prefill slab (MaxPrefillBatch = 64 tokens, 0 runtime allocs!)
	bTokIDsOff := allocWords(MaxPrefillBatch)
	bXOff := allocWords(MaxPrefillBatch * dim)
	bXbOff := allocWords(MaxPrefillBatch * dim)
	bXb2Off := allocWords(MaxPrefillBatch * xb2Dim)
	var bXb3Off, bBcxOff, bAttnGateOff uint32
	if spec.HasPostNorm {
		bXb3Off = allocWords(MaxPrefillBatch * dim)
	}
	if numConv > 0 {
		bBcxOff = allocWords(MaxPrefillBatch * 3 * dim)
	}
	if spec.HasAttnGate {
		bAttnGateOff = allocWords(MaxPrefillBatch * nHeads)
	}
	bQOff := allocWords(MaxPrefillBatch * qDim)
	bKOff := allocWords(MaxPrefillBatch * kvDim)
	bVOff := allocWords(MaxPrefillBatch * kvDim)
	bHbOff := allocWords(MaxPrefillBatch * maxHidden)
	bQ8Off := allocWords(MaxPrefillBatch * int(bQ8Stride))
	bHbQ8Off := allocWords(MaxPrefillBatch * int(bHbQ8Stride))

	// Auto-cap maxSeq if bufAct would exceed hardware MaxStorageBufferRange (e.g. 128 MiB on Adreno)!
	// Compute uniform kvRowWords wide enough for any per-layer KV precision overrides (e.g. F16 sinks + Q8_0 body).
	kvRowWords := uint32(opts.KVDType.RowWords(kvDim))
	needF16KV := false
	for l := range layers {
		if !layers[l].isConv {
			dt := activePatch.LayerKVDType(layers[l].kvLayerIdx, kvLayers, opts.KVDType)
			layers[l].kvDType = dt
			if w := uint32(dt.RowWords(kvDim)); w > kvRowWords {
				kvRowWords = w
			}
			if dt == kvcache.DTypeF16 && opts.KVDType != kvcache.DTypeF16 {
				needF16KV = true
			}
		}
	}
	hasSWARoPE := spec.RopeFreqBaseSWA > 0
	ropeTables := 1
	if hasSWARoPE {
		ropeTables = 2
	}
	wordsPerSeqTok := uint64(rotHalf*2*ropeTables + kvLayers*2*int(kvRowWords))
	fixedActBytes := uint64(cur+256) * 4
	if fixedActBytes+uint64(maxSeq)*wordsPerSeqTok*4 > maxWin && wordsPerSeqTok > 0 {
		avail := int((maxWin - fixedActBytes) / (wordsPerSeqTok * 4))
		if avail >= 64 {
			avail &^= 63
		}
		if avail < 64 {
			avail = 64
		}
		if avail < maxSeq {
			maxSeq = avail
			if sinkTokens >= maxSeq/2 {
				sinkTokens = maxSeq / 4
			}
		}
	}

	ropeCosOff := allocWords(maxSeq * rotHalf)
	ropeSinOff := allocWords(maxSeq * rotHalf)
	var ropeCosSWAOff, ropeSinSWAOff uint32
	if hasSWARoPE {
		ropeCosSWAOff = allocWords(maxSeq * rotHalf)
		ropeSinSWAOff = allocWords(maxSeq * rotHalf)
	}

	kvWordsPerCache := kvLayers * maxSeq * int(kvRowWords)
	kCacheOff := allocWords(kvWordsPerCache)
	vCacheOff := allocWords(kvWordsPerCache)

	actBytes := uint64(cur) * 4
	bufActRange := alignUp64(actBytes, 64)
	if bufActRange > maxWin {
		bufActRange = maxWin
	}
	bufAct, err := ctx.AllocBuffer(actBytes+64, true)
	if err != nil {
		ctx.FreeBuffer(bufW)
		return nil, fmt.Errorf("gpu/runtime: alloc activation+KV buffer (%.1f MiB): %w", float64(actBytes)/(1<<20), err)
	}
	actF32 := unsafe.Slice((*float32)(unsafe.Pointer(&bufAct.Mapped[0])), int(cur))
	actU32 := unsafe.Slice((*uint32)(unsafe.Pointer(&bufAct.Mapped[0])), int(cur))
	if convStateFloats > 0 {
		clear(actF32[convStateOff : convStateOff+uint32(convBatchCap*convStateFloats)])
	}

	// Precompute RoPE cos/sin tables directly into GPU unified memory ONCE!
	// Applies optional ModelPatch YaRN / NTK / Linear RoPE context extension if enabled;
	// otherwise applies standard RoPE + optional rope_freqs.weight partial-RoPE divisors (Llama-3 / LFM3).
	if activePatch.RoPE.Enabled {
		cosT, sinT, attnF := activePatch.BuildRoPETables(maxSeq, rotDim, spec.RopeFreqBase, spec.ContextLen)
		copy(actF32[ropeCosOff:], cosT)
		copy(actF32[ropeSinOff:], sinT)
		spec.AttnScale *= attnF
	} else {
		factors := spec.RopeFreqFactors
		for pos := 0; pos < maxSeq; pos++ {
			off := pos * rotHalf
			for i := 0; i < rotHalf; i++ {
				freq := 1.0 / math.Pow(float64(spec.RopeFreqBase), float64(2*i)/float64(rotDim))
				if i < len(factors) && factors[i] != 0 {
					freq /= float64(factors[i])
				}
				val := float64(pos) * freq
				actF32[int(ropeCosOff)+off+i] = float32(math.Cos(val))
				actF32[int(ropeSinOff)+off+i] = float32(math.Sin(val))
			}
		}
	}
	if hasSWARoPE {
		for pos := 0; pos < maxSeq; pos++ {
			off := pos * rotHalf
			for i := 0; i < rotHalf; i++ {
				freq := 1.0 / math.Pow(float64(spec.RopeFreqBaseSWA), float64(2*i)/float64(rotDim))
				val := float64(pos) * freq
				actF32[int(ropeCosSWAOff)+off+i] = float32(math.Cos(val))
				actF32[int(ropeSinSWAOff)+off+i] = float32(math.Sin(val))
			}
		}
	}
	for i := 0; i < maxK && i < dim; i++ {
		actF32[int(xbOff)+i] = 0.01
	}

	// 5. Empirical GPU x Model Co-Design Shape Probing on ACTUAL uploaded weights!
	var l0Q, l0K, l0V, l0G, l0U *gpuprobe.TensorRef
	if l0QIdx >= 0 && l0KIdx >= 0 && l0VIdx >= 0 {
		l0Q = &probeRefs[l0QIdx]
		l0K = &probeRefs[l0KIdx]
		l0V = &probeRefs[l0VIdx]
	}
	if l0GIdx >= 0 && l0UIdx >= 0 {
		l0G = &probeRefs[l0GIdx]
		l0U = &probeRefs[l0UIdx]
	}
	mp := opts.ModelProfile
	var mpCachePath string
	if mp == nil && opts.CacheDir != "" && gf.Path != "" {
		absP, _ := filepath.Abs(gf.Path)
		msum := sha256.Sum256([]byte(fmt.Sprintf("%s|%s|%d|%d|%s",
			gpuHash, absP, gf.FileSize, gf.ModTimeUnix, activePatch.Summary())))
		mpCachePath = filepath.Join(opts.CacheDir, "gpump_"+hex.EncodeToString(msum[:8])+".json")
		if cached, err := gpuprobe.LoadGPUModelProfileJSON(mpCachePath); err == nil && len(cached.Shapes) > 0 {
			mp = cached
		}
	}
	if mp == nil {
		mp, err = gpuprobe.ProbeGPUModel(ctx, hwProf, probeRefs, bufW, bufAct,
			xbOff, xQ8WordOff, logitsOff, l0Q, l0K, l0V, l0G, l0U)
		if err != nil {
			ctx.FreeBuffer(bufAct)
			ctx.FreeBuffer(bufW)
			return nil, err
		}
		if mpCachePath != "" {
			_ = mp.SaveJSON(mpCachePath)
		}
	}

	ctx.ResetDescriptorPool()

	cpuArenaBytes := vocabSize*16 + maxSeq*8 + 16384
	cpuArena := arena.New(cpuArenaBytes)

	e := &Engine{
		Ctx:              ctx,
		GPUProfile:       hwProf,
		ModelProfile:     mp,
		Patch:            activePatch,
		Sampler:          engine.NewSampler(cpuArena, vocabSize, opts.Seed),
		CPU:              ArenaRef{Arena: cpuArena},
		Spec:             spec,
		Arch:             spec.Arch,
		Dim:              dim,
		HiddenDim:        hiddenDim,
		MaxHiddenDim:     maxHidden,
		NLayers:          nLayers,
		NHeads:           nHeads,
		NKVHeads:         nKVHeads,
		HeadDim:          headDim,
		RotDim:           rotDim,
		KVDim:            kvDim,
		KVRowWords:       kvRowWords,
		VocabSize:        vocabSize,
		MaxSeqLen:        maxSeq,
		RMSNormEps:       spec.RMSNormEps,
		RopeFreqBase:     spec.RopeFreqBase,
		RopeNeoX:         spec.RopeNeoX,
		ActKind:          actKind,
		KVDType:          opts.KVDType,
		SinkTokens:       sinkTokens,
		bufW:             bufW,
		weightWins:       weightWins,
		bufAct:           bufAct,
		bufActRange:      bufActRange,
		kvLayers:         kvLayers,
		convStateFloats:  convStateFloats,
		convBatchCap:     convBatchCap,
		logitsBatchCap:   logitsBatchCap,
		actF32:           actF32,
		actU32:           actU32,
		logits:           actF32[logitsOff : logitsOff+uint32(vocabSize)],
		logitsAll:        actF32[logitsOff : logitsOff+uint32(vocabSize*logitsBatchCap)],
		dynOff:           dynOff,
		xOff:             xOff,
		xbOff:            xbOff,
		xb2Off:           xb2Off,
		xb3Off:           xb3Off,
		qOff:             qOff,
		kOff:             kOff,
		vOff:             vOff,
		hbOff:            hbOff,
		hb2Off:           hb2Off,
		bcxOff:           bcxOff,
		convStateOff:     convStateOff,
		attnGateOff:      attnGateOff,
		splitScratchOff:  splitScratchOff,
		logitsOff:        logitsOff,
		argmaxValOff:     argmaxValOff,
		argmaxIdxOff:     argmaxIdxOff,
		gpuOutToksOff:    gpuOutToksOff,
		xQ8WordOff:       xQ8WordOff,
		hbQ8WordOff:      hbQ8WordOff,
		moeLogitsOff:     moeLogitsOff,
		moeIdxOff:        moeIdxOff,
		moeWeightOff:     moeWeightOff,
		ropeCosOff:       ropeCosOff,
		ropeSinOff:       ropeSinOff,
		ropeCosSWAOff:    ropeCosSWAOff,
		ropeSinSWAOff:    ropeSinSWAOff,
		kCacheOff:        kCacheOff,
		vCacheOff:        vCacheOff,
		bTokIDsOff:       bTokIDsOff,
		bXOff:            bXOff,
		bXbOff:           bXbOff,
		bXb2Off:          bXb2Off,
		bXb3Off:          bXb3Off,
		bQOff:            bQOff,
		bKOff:            bKOff,
		bVOff:            bVOff,
		bHbOff:           bHbOff,
		bBcxOff:          bBcxOff,
		bAttnGateOff:     bAttnGateOff,
		bQ8Off:           bQ8Off,
		bHbQ8Off:         bHbQ8Off,
		bQ8Stride:        bQ8Stride,
		bHbQ8Strd:        bHbQ8Stride,
		embShards:        embShards,
		embType:          embType,
		outputNorm:       outNormT,
		lmHeadShards:     lmHeadShards,
		lmHeadType:       lmHeadType,
		layers:           layers,
		pipeCache:        make(map[pipeCacheKey]*gpuPipeline),
		kvTokens:         arena.AllocSlice[int](cpuArena, maxSeq),
		epsBits:          math.Float32bits(spec.RMSNormEps),
		scaleBits:        math.Float32bits(spec.AttnScale),
		softCapBits:      math.Float32bits(spec.AttnSoftCap),
		finalSoftCapBits: math.Float32bits(spec.FinalSoftCap),
		embedScaleBits:   math.Float32bits(spec.EmbedScale),
		moeScaleBits:     math.Float32bits(spec.MoEWeightScale),
	}
	e.kvStats.MaxSeqLen = maxSeq
	e.kvStats.BytesTotal = kvLayers * maxSeq * int(kvRowWords) * 4 * 2
	e.fullSchedule = fullSchedule
	e.draftLoopSchedule = draftLoopSchedule
	e.suffixSpec = suffix.NewDualSpeculator()
	e.skipMask = activePatch.BuildSkipMask(nLayers)
	if convStateFloats > 0 {
		e.convSnapBuf = make([]float32, convStateFloats)
	}

	// 6. Compile core fixed pipelines once (ALL 15 GGUF embedding formats native on GPU!)
	if e.embedPipe, err = e.compilePipe(spirv.EmitEmbedLookupWithScale(embType, spec.EmbedScale), 3, 32, spirv.WaveConfig{}, false); err != nil {
		e.Close()
		return nil, err
	}
	if e.embedBatchedPipe, err = e.compilePipe(spirv.EmitEmbedLookupBatched(embType), 3, 32, spirv.WaveConfig{}, false); err != nil {
		e.Close()
		return nil, err
	}
	if e.rmsNormPipe, err = e.compilePipe(spirv.EmitRMSNorm(64), 2, 20, spirv.WaveConfig{}, false); err != nil {
		e.Close()
		return nil, err
	}
	e.quantBPG = spirv.QuantQ8BlocksPerWG(hwProf.SubgroupSize)
	if hwProf.HasDP4A {
		if e.quantQ8Pipe, err = e.compilePipe(spirv.EmitQuantizeQ8_0(hwProf.SubgroupSize), 3, 16, spirv.WaveConfig{}, true); err != nil {
			e.Close()
			return nil, err
		}
		if hwProf.SubgroupSize >= 32 && ctx.Info.SubgroupArithmetic && hwProf.SubgroupShuffle {
			if e.rmsNormQuantPipe, err = e.compilePipe(spirv.EmitRMSNormQuantQ8_0(hwProf.SubgroupSize), 3, 24, spirv.WaveConfig{}, true); err != nil {
				e.Close()
				return nil, err
			}
			if e.rmsNormQuantBatchedPipe, err = e.compilePipe(spirv.EmitRMSNormQuantBatched(hwProf.SubgroupSize), 3, 32, spirv.WaveConfig{}, true); err != nil {
				e.Close()
				return nil, err
			}
			if e.quantQ8BatchedPipe, err = e.compilePipe(spirv.EmitQuantizeQ8_0Batched(hwProf.SubgroupSize), 3, 24, spirv.WaveConfig{}, true); err != nil {
				e.Close()
				return nil, err
			}
		}
	}
	if spec.HasPostNorm {
		if e.postNormResPipe, err = e.compilePipe(spirv.EmitPostNormAddResidual(hwProf.SubgroupSize), 2, 24, spirv.WaveConfig{}, false); err != nil {
			e.Close()
			return nil, err
		}
	}
	if spec.FinalSoftCap > 0 {
		if e.softCapLogitsPipe, err = e.compilePipe(spirv.EmitSoftCapLogits(), 2, 16, spirv.WaveConfig{}, false); err != nil {
			e.Close()
			return nil, err
		}
	}
	if spec.IsMoE() {
		if e.moeTopKRouterPipe, err = e.compilePipe(spirv.EmitMoETopKRouter(spec.MoENormWeights), 3, 24, spirv.WaveConfig{}, false); err != nil {
			e.Close()
			return nil, err
		}
		if spec.HasSharedExpertGate {
			if e.shExpGateAccumPipe, err = e.compilePipe(spirv.EmitSharedExpertGateAccum(hwProf.SubgroupSize), 2, 24, spirv.WaveConfig{}, false); err != nil {
				e.Close()
				return nil, err
			}
		}
	}

	if spec.NumConvLayers > 0 && spec.ShortConvLCache > 1 {
		if e.shortConvStepPipe, err = e.compilePipe(spirv.EmitShortConvStep(uint32(spec.ShortConvLCache)), 2, 24, spirv.WaveConfig{}, false); err != nil {
			e.Close()
			return nil, err
		}
		if e.shortConvBatchedPipe, err = e.compilePipe(spirv.EmitShortConvBatched(uint32(spec.ShortConvLCache)), 2, 24, spirv.WaveConfig{}, false); err != nil {
			e.Close()
			return nil, err
		}
	}
	if spec.HasAttnGate {
		if e.applyHeadGatePipe, err = e.compilePipe(spirv.EmitApplyHeadGate(), 2, 24, spirv.WaveConfig{}, false); err != nil {
			e.Close()
			return nil, err
		}
	}

	// Streaming Online FlashAttention-2 + Unified QK-Norm/RoPE/KV-Store (F32 / F16 / Q8_0 + Mixed Per-Layer KV!)
	useSub64 := hwProf.SubgroupSize >= 64 && ctx.Info.SubgroupArithmetic
	compileKVPipes := func(dt kvcache.DType) (*kvPipeSet, error) {
		ks := &kvPipeSet{}
		if ks.ropeKV, err = e.compilePipe(spirv.EmitRoPEQKNormStoreKV(spec.RopeNeoX, dt, spec.HasQKNorm, useSub64), 3, 80, spirv.WaveConfig{}, dt == kvcache.DTypeQ8_0 || dt == kvcache.DTypeTurbo4); err != nil {
			return nil, err
		}
		if ks.flashAttn, err = e.compilePipe(spirv.EmitFlashAttention2(dt, 64, useSub64, false, false), 3, 72, spirv.WaveConfig{}, false); err != nil {
			return nil, err
		}
		if ks.flashAttnSplit, err = e.compilePipe(spirv.EmitFlashAttention2(dt, 64, useSub64, false, true), 3, 72, spirv.WaveConfig{}, false); err != nil {
			return nil, err
		}
		if hwProf.HasDP4A && hwProf.SubgroupSize >= 32 && hwProf.SubgroupShuffle && headDim%32 == 0 && headDim <= 256 {
			if ks.flashAttnQuant, err = e.compilePipe(spirv.EmitFlashAttention2(dt, 64, useSub64, true, false), 3, 72, spirv.WaveConfig{}, true); err != nil {
				return nil, err
			}
		}
		return ks, nil
	}
	if e.kvDefaultPipes, err = compileKVPipes(opts.KVDType); err != nil {
		e.Close()
		return nil, err
	}
	e.ropeKVPipe = e.kvDefaultPipes.ropeKV
	e.flashAttnPipe = e.kvDefaultPipes.flashAttn
	e.flashAttnSplitPipe = e.kvDefaultPipes.flashAttnSplit
	e.flashAttnQuantPipe = e.kvDefaultPipes.flashAttnQuant
	if needF16KV {
		if e.kvF16Pipes, err = compileKVPipes(kvcache.DTypeF16); err != nil {
			e.Close()
			return nil, err
		}
	}
	for l := range e.layers {
		if !e.layers[l].isConv {
			if e.layers[l].kvDType == kvcache.DTypeF16 && e.kvF16Pipes != nil {
				e.layers[l].kvPipes = e.kvF16Pipes
			} else {
				e.layers[l].kvPipes = e.kvDefaultPipes
			}
		}
	}
	if e.flashAttnReducePipe, err = e.compilePipe(spirv.EmitFlashAttnReduce(64, useSub64, false), 3, 28, spirv.WaveConfig{}, false); err != nil {
		e.Close()
		return nil, err
	}
	if hwProf.HasDP4A && hwProf.SubgroupSize >= 32 && hwProf.SubgroupShuffle && headDim%32 == 0 && headDim <= 256 {
		if e.flashAttnReduceQuantPipe, err = e.compilePipe(spirv.EmitFlashAttnReduce(64, useSub64, true), 3, 28, spirv.WaveConfig{}, true); err != nil {
			e.Close()
			return nil, err
		}
	}
	if e.mulPipe, err = e.compilePipe(spirv.EmitMulF32(), 2, 12, spirv.WaveConfig{}, false); err != nil {
		e.Close()
		return nil, err
	}

	// 7. Compile & bind winning co-designed SPIR-V pipelines for every layer & LMHead (Decode + Tiled Prefill)!
	for l := 0; l < nLayers; l++ {
		lay := &e.layers[l]
		if lay.isConv {
			inPlan, _ := mp.PlanFor("conv_in", lay.convIn.N, lay.convIn.K, lay.convIn.Type)
			outPlan, _ := mp.PlanFor("conv_out", lay.convOut.N, lay.convOut.K, lay.convOut.Type)
			if lay.convInPipe, err = e.getOrCompileMatVec(lay.convIn.Type, inPlan.BestConfig, compose.EpiNone); err != nil {
				e.Close()
				return nil, err
			}
			lay.convInNeedQ8 = lay.convInPipe.useDP4A
			if lay.convInTiledPipe, err = e.getOrCompileMatMulTiled(lay.convIn.Type, inPlan.BestConfig, compose.EpiNone); err != nil {
				e.Close()
				return nil, err
			}
			lay.convInTiledNeedQ8 = lay.convInTiledPipe.useDP4A

			cOutEpi := compose.EpiAddResidual
			if lay.postAttnNorm.Present {
				cOutEpi = compose.EpiNone
			}
			if lay.convOutPipe, err = e.getOrCompileMatVec(lay.convOut.Type, outPlan.BestConfig, cOutEpi); err != nil {
				e.Close()
				return nil, err
			}
			lay.convOutNeedQ8 = lay.convOutPipe.useDP4A
			if lay.convOutTiledPipe, err = e.getOrCompileMatMulTiled(lay.convOut.Type, outPlan.BestConfig, cOutEpi); err != nil {
				e.Close()
				return nil, err
			}
			lay.convOutTiledNeedQ8 = lay.convOutTiledPipe.useDP4A
		} else {
			hasBias := lay.qBias.Present || lay.kBias.Present || lay.vBias.Present
			sameQKVWin := lay.q.WinIdx == lay.k.WinIdx && lay.k.WinIdx == lay.v.WinIdx
			qPlan, _ := mp.PlanFor("attn_q", lay.q.N, lay.q.K, lay.q.Type)
			kPlan, _ := mp.PlanFor("attn_k", lay.k.N, lay.k.K, lay.k.Type)
			vPlan, _ := mp.PlanFor("attn_v", lay.v.N, lay.v.K, lay.v.Type)
			oPlan, _ := mp.PlanFor("attn_o", lay.attnO.N, lay.attnO.K, lay.attnO.Type)

			qEpi, kEpi, vEpi := compose.EpiNone, compose.EpiNone, compose.EpiNone
			if lay.qBias.Present {
				qEpi = compose.EpiAddBias
			}
			if lay.kBias.Present {
				kEpi = compose.EpiAddBias
			}
			if lay.vBias.Present {
				vEpi = compose.EpiAddBias
			}

			// Decode QKV
			if mp.QKVFusion.UseFused && !hasBias && sameQKVWin {
				cfg := mp.QKVConfig
				if cfg.UseDP4A && !(spirv.SupportsDP4A(lay.q.Type) && spirv.SupportsDP4A(lay.k.Type) && spirv.SupportsDP4A(lay.v.Type)) {
					cfg.UseDP4A = false
				}
				if lay.qkvPipe, err = e.getOrCompileQKV(lay.q.Type, lay.k.Type, lay.v.Type, cfg); err != nil {
					e.Close()
					return nil, err
				}
				lay.useFusedQKV = true
				lay.qkvNeedQ8 = lay.qkvPipe.useDP4A
			} else {
				if lay.qPipe, err = e.getOrCompileMatVec(lay.q.Type, qPlan.BestConfig, qEpi); err != nil {
					e.Close()
					return nil, err
				}
				if lay.kPipe, err = e.getOrCompileMatVec(lay.k.Type, kPlan.BestConfig, kEpi); err != nil {
					e.Close()
					return nil, err
				}
				if lay.vPipe, err = e.getOrCompileMatVec(lay.v.Type, vPlan.BestConfig, vEpi); err != nil {
					e.Close()
					return nil, err
				}
				lay.qkvNeedQ8 = lay.qPipe.useDP4A || lay.kPipe.useDP4A || lay.vPipe.useDP4A
			}

			// Tiled Prefill Q, K, V
			if lay.qTiledPipe, err = e.getOrCompileMatMulTiled(lay.q.Type, qPlan.BestConfig, qEpi); err != nil {
				e.Close()
				return nil, err
			}
			if lay.kTiledPipe, err = e.getOrCompileMatMulTiled(lay.k.Type, kPlan.BestConfig, kEpi); err != nil {
				e.Close()
				return nil, err
			}
			if lay.vTiledPipe, err = e.getOrCompileMatMulTiled(lay.v.Type, vPlan.BestConfig, vEpi); err != nil {
				e.Close()
				return nil, err
			}
			lay.qkvTiledNeedQ8 = lay.qTiledPipe.useDP4A || lay.kTiledPipe.useDP4A || lay.vTiledPipe.useDP4A

			// Optional LFM3 Headwise Attention Output Gate
			if lay.attnGate.Present {
				agPlan, _ := mp.PlanFor("attn_gate", lay.attnGate.N, lay.attnGate.K, lay.attnGate.Type)
				if lay.attnGatePipe, err = e.getOrCompileMatVec(lay.attnGate.Type, agPlan.BestConfig, compose.EpiNone); err != nil {
					e.Close()
					return nil, err
				}
				lay.attnGateNeedQ8 = lay.attnGatePipe.useDP4A
				lay.qkvNeedQ8 = lay.qkvNeedQ8 || lay.attnGateNeedQ8
				if lay.attnGateTiledPipe, err = e.getOrCompileMatMulTiled(lay.attnGate.Type, agPlan.BestConfig, compose.EpiNone); err != nil {
					e.Close()
					return nil, err
				}
				lay.qkvTiledNeedQ8 = lay.qkvTiledNeedQ8 || lay.attnGateTiledPipe.useDP4A
			}

			// AttnO (vertically composed with + Residual unless PostAttnNorm runs first!)
			oEpi := compose.EpiAddResidual
			if lay.postAttnNorm.Present {
				oEpi = compose.EpiNone
			}
			if lay.attnOPipe, err = e.getOrCompileMatVec(lay.attnO.Type, oPlan.BestConfig, oEpi); err != nil {
				e.Close()
				return nil, err
			}
			lay.attnONeedQ8 = lay.attnOPipe.useDP4A
			if lay.attnOTiledPipe, err = e.getOrCompileMatMulTiled(lay.attnO.Type, oPlan.BestConfig, oEpi); err != nil {
				e.Close()
				return nil, err
			}
			lay.attnOTiledNeedQ8 = lay.attnOTiledPipe.useDP4A
		}

		// FFN: Sparse MoE OR Dense SwiGLU/GeGLU
		if lay.isMoE {
			rPlan, _ := mp.PlanFor("moe_router", lay.moeRouter.N, lay.moeRouter.K, lay.moeRouter.Type)
			gPlan, _ := mp.PlanFor("ffn_gate", lay.moeGate.N, lay.moeGate.K, lay.moeGate.Type)
			dPlan, _ := mp.PlanFor("ffn_down", lay.moeDown.N, lay.moeDown.K, lay.moeDown.Type)

			if lay.moeRouterPipe, err = e.getOrCompileMatVec(lay.moeRouter.Type, rPlan.BestConfig, compose.EpiNone); err != nil {
				e.Close()
				return nil, err
			}
			lay.moeRouterNeedQ8 = lay.moeRouterPipe.useDP4A
			if lay.moeRouterTiledPipe, err = e.getOrCompileMatMulTiled(lay.moeRouter.Type, rPlan.BestConfig, compose.EpiNone); err != nil {
				e.Close()
				return nil, err
			}
			lay.moeRouterTiledNeedQ8 = lay.moeRouterTiledPipe.useDP4A

			expCfg := gPlan.BestConfig
			if expCfg.UseDP4A && !(spirv.SupportsDP4A(lay.moeGate.Type) && spirv.SupportsDP4A(lay.moeUp.Type)) {
				expCfg.UseDP4A = false
			}
			if lay.moeGateUpPipe, err = e.getOrCompileMoEGateUpAct(lay.moeGate.Type, lay.moeUp.Type, actKind, expCfg); err != nil {
				e.Close()
				return nil, err
			}
			lay.moeNeedQ8 = lay.moeGateUpPipe.useDP4A
			if lay.moeDownPipe, err = e.getOrCompileMoEDownAccum(lay.moeDown.Type, dPlan.BestConfig); err != nil {
				e.Close()
				return nil, err
			}
			lay.moeDownNeedQ8 = lay.moeDownPipe.useDP4A

			if lay.hasSharedExp {
				sgPlan, _ := mp.PlanFor("ffn_gate", lay.shGate.N, lay.shGate.K, lay.shGate.Type)
				sdPlan, _ := mp.PlanFor("ffn_down", lay.shDown.N, lay.shDown.K, lay.shDown.Type)
				shCfg := sgPlan.BestConfig
				if shCfg.UseDP4A && !(spirv.SupportsDP4A(lay.shGate.Type) && spirv.SupportsDP4A(lay.shUp.Type)) {
					shCfg.UseDP4A = false
				}
				if lay.shGateUpPipe, err = e.getOrCompileSwiGLU(lay.shGate.Type, lay.shUp.Type, actKind, shCfg); err != nil {
					e.Close()
					return nil, err
				}
				lay.shNeedQ8 = lay.shGateUpPipe.useDP4A
				shDownEpi := compose.EpiAddResidual
				if lay.shGateInp.Present {
					shDownEpi = compose.EpiNone
				}
				if lay.shDownPipe, err = e.getOrCompileMatVec(lay.shDown.Type, sdPlan.BestConfig, shDownEpi); err != nil {
					e.Close()
					return nil, err
				}
				lay.shDownNeedQ8 = lay.shDownPipe.useDP4A
			}
		} else {
			gPlan, _ := mp.PlanFor("ffn_gate", lay.ffnGate.N, lay.ffnGate.K, lay.ffnGate.Type)
			uPlan, _ := mp.PlanFor("ffn_up", lay.ffnUp.N, lay.ffnUp.K, lay.ffnUp.Type)
			dPlan, _ := mp.PlanFor("ffn_down", lay.ffnDown.N, lay.ffnDown.K, lay.ffnDown.Type)

			dEpi := compose.EpiAddResidual
			if lay.postFFNNorm.Present {
				dEpi = compose.EpiNone
			}
			if lay.ffnDownPipe, err = e.getOrCompileMatVec(lay.ffnDown.Type, dPlan.BestConfig, dEpi); err != nil {
				e.Close()
				return nil, err
			}
			lay.ffnDownNeedQ8 = lay.ffnDownPipe.useDP4A
			if lay.ffnDownTiledPipe, err = e.getOrCompileMatMulTiled(lay.ffnDown.Type, dPlan.BestConfig, dEpi); err != nil {
				e.Close()
				return nil, err
			}
			lay.ffnDownTiledNeedQ8 = lay.ffnDownTiledPipe.useDP4A

			// Decode Gate + Up + (SiLU|GeLU) (+ optional Q8_0 output quantization!)
			useFusedFFN := (mp.SwiGLUFusion.UseFused || spec.UseGeGLU) && lay.ffnGate.WinIdx == lay.ffnUp.WinIdx
			if useFusedFFN {
				cfg := mp.SwiGLUConfig
				if cfg.ThreadsPerRow == 0 {
					cfg = gPlan.BestConfig
				}
				if cfg.UseDP4A && !(spirv.SupportsDP4A(lay.ffnGate.Type) && spirv.SupportsDP4A(lay.ffnUp.Type)) {
					cfg.UseDP4A = false
				}
				if mp.SwiGLUQuantOut && lay.ffnDownNeedQ8 && hwProf.SubgroupSize >= 32 && hwProf.SubgroupShuffle && hiddenDim%32 == 0 {
					if lay.swigluPipe, err = e.getOrCompileSwiGLUQuant(lay.ffnGate.Type, lay.ffnUp.Type, actKind, cfg); err != nil {
						e.Close()
						return nil, err
					}
					lay.useFusedSwiGLU = true
					lay.swigluQuantOut = true
					lay.ffnNeedQ8 = lay.swigluPipe.useDP4A
				} else {
					if lay.swigluPipe, err = e.getOrCompileSwiGLU(lay.ffnGate.Type, lay.ffnUp.Type, actKind, cfg); err != nil {
						e.Close()
						return nil, err
					}
					lay.useFusedSwiGLU = true
					lay.ffnNeedQ8 = lay.swigluPipe.useDP4A
				}
			} else {
				if lay.gatePipe, err = e.getOrCompileMatVec(lay.ffnGate.Type, gPlan.BestConfig, compose.EpiSiLU); err != nil {
					e.Close()
					return nil, err
				}
				if lay.upPipe, err = e.getOrCompileMatVec(lay.ffnUp.Type, uPlan.BestConfig, compose.EpiNone); err != nil {
					e.Close()
					return nil, err
				}
				lay.ffnNeedQ8 = lay.gatePipe.useDP4A || lay.upPipe.useDP4A
			}

			// Tiled / 2D-SLM Prefill Gate + Up + (SiLU|GeLU)!
			// When both Gate & Up support 2D GEMM, use 2-pass 2D GEMM (Gate+Act -> bHb, Up*bHb -> bHb):
			// runs at 900-1,300 GOPS (1.5x-2x faster than 1D BM=4!) with ZERO extra activation memory!
			if hwProf.HasDP4A && gPlan.BestConfig.UseDP4A && uPlan.BestConfig.UseDP4A &&
				spirv.SupportsMatMul2DSLM(lay.ffnGate.Type) && spirv.SupportsMatMul2DSLM(lay.ffnUp.Type) {
				gateEpi := compose.EpiSiLU
				if actKind == spirv.ActGeLU {
					gateEpi = compose.EpiGeLU
				}
				if lay.ffnGate2DPipe, err = e.getOrCompileMatMulTiled(lay.ffnGate.Type, gPlan.BestConfig, gateEpi); err != nil {
					e.Close()
					return nil, err
				}
				if lay.ffnUp2DPipe, err = e.getOrCompileMatMulTiled(lay.ffnUp.Type, uPlan.BestConfig, compose.EpiMulResidual); err != nil {
					e.Close()
					return nil, err
				}
				lay.ffnTiledNeedQ8 = true
			} else {
				if lay.ffnGateUpTiledPipe, err = e.getOrCompileGateUpActTiled(lay.ffnGate.Type, lay.ffnUp.Type, actKind, gPlan.BestConfig); err != nil {
					e.Close()
					return nil, err
				}
				lay.ffnTiledNeedQ8 = lay.ffnGateUpTiledPipe.useDP4A
			}
		}
	}

	// LMHead (single-token MatVec + 2D GEMM for Batched Decode & Speculative Verification!)
	lmPlan, _ := mp.PlanFor("lm_head", int(lmHeadShards[0].Rows), lmHeadK, lmHeadType)
	if e.lmHeadPipe, err = e.getOrCompileMatVec(lmHeadType, lmPlan.BestConfig, compose.EpiNone); err != nil {
		e.Close()
		return nil, err
	}
	e.lmNeedQ8 = e.lmHeadPipe.useDP4A
	if hwProf.HasDP4A && lmPlan.BestConfig.UseDP4A && spirv.SupportsMatMul2DSLM(lmHeadType) {
		lmTileM := uint32(logitsBatchCap)
		if lmTileM > 32 {
			lmTileM = 32
		}
		if lmTileM < 8 {
			lmTileM = 8
		}
		if e.lmHead2DPipe, err = e.getOrCompileMatMul2D(lmHeadType, lmTileM, compose.EpiNone); err != nil {
			e.Close()
			return nil, err
		}
	}

	// GPU-Resident Subgroup ArgMax pipelines (0 MB CPU logit readback, autonomous GPU burst decode!)
	argMaxSub := uint32(0)
	if hwProf.SubgroupSize >= 64 && hwProf.SubgroupShuffle {
		argMaxSub = 64
	}
	if e.argMaxStage1Pipe, err = e.compilePipe(spirv.EmitArgMaxStage1(argMaxSub), 3, 24, spirv.WaveConfig{}, false); err != nil {
		e.Close()
		return nil, err
	}
	if e.argMaxStage2Pipe, err = e.compilePipe(spirv.EmitArgMaxStage2(argMaxSub), 3, 24, spirv.WaveConfig{}, false); err != nil {
		e.Close()
		return nil, err
	}

	// Pre-warm per-window descriptor sets for ALL decode & prefill pipelines so runtime has 0 allocs & 0 Vulkan DS calls!
	if err := e.prewarmWindowDescriptors(); err != nil {
		e.Close()
		return nil, err
	}

	// 8. Pre-record reusable decode command buffers ONCE!
	//    - decodeCmd / decodeSplitCmd           : single-token forward returning full logits
	//    - decodeArgMaxCmd / decodeArgMaxSplit  : single-token forward + GPU ArgMax (4-byte readback!)
	//    - decodeBurstCmd / decodeBurstSplitCmd : 8 autonomous GPU decode steps in ONE Vulkan submit!
	if e.decodeCmd, err = ctx.AllocCommandBuffer(); err != nil {
		e.Close()
		return nil, err
	}
	ctx.BeginCmd(e.decodeCmd, true)
	e.recordToken(e.decodeCmd, 0, 0, true, true, false)
	ctx.EndCmd(e.decodeCmd)

	if e.decodeSplitCmd, err = ctx.AllocCommandBuffer(); err != nil {
		e.Close()
		return nil, err
	}
	ctx.BeginCmd(e.decodeSplitCmd, true)
	e.recordToken(e.decodeSplitCmd, 0, 0, true, true, true)
	ctx.EndCmd(e.decodeSplitCmd)

	if e.decodeArgMaxCmd, err = ctx.AllocCommandBuffer(); err != nil {
		e.Close()
		return nil, err
	}
	ctx.BeginCmd(e.decodeArgMaxCmd, true)
	e.recordToken(e.decodeArgMaxCmd, 0, 0, true, true, false)
	e.recordArgMaxGPU(e.decodeArgMaxCmd, e.logitsOff, e.gpuOutToksOff, 0xFFFFFFFF)
	ctx.EndCmd(e.decodeArgMaxCmd)

	if e.decodeArgMaxSplitCmd, err = ctx.AllocCommandBuffer(); err != nil {
		e.Close()
		return nil, err
	}
	ctx.BeginCmd(e.decodeArgMaxSplitCmd, true)
	e.recordToken(e.decodeArgMaxSplitCmd, 0, 0, true, true, true)
	e.recordArgMaxGPU(e.decodeArgMaxSplitCmd, e.logitsOff, e.gpuOutToksOff, 0xFFFFFFFF)
	ctx.EndCmd(e.decodeArgMaxSplitCmd)

	if e.decodeBurstCmd, err = ctx.AllocCommandBuffer(); err != nil {
		e.Close()
		return nil, err
	}
	ctx.BeginCmd(e.decodeBurstCmd, true)
	for s := 0; s < DecodeBurstSize; s++ {
		e.recordToken(e.decodeBurstCmd, 0, 0, true, true, false)
		e.recordArgMaxGPU(e.decodeBurstCmd, e.logitsOff, e.gpuOutToksOff+uint32(s), e.dynOff)
	}
	ctx.EndCmd(e.decodeBurstCmd)

	if e.decodeBurstSplitCmd, err = ctx.AllocCommandBuffer(); err != nil {
		e.Close()
		return nil, err
	}
	ctx.BeginCmd(e.decodeBurstSplitCmd, true)
	for s := 0; s < DecodeBurstSize; s++ {
		e.recordToken(e.decodeBurstSplitCmd, 0, 0, true, true, true)
		e.recordArgMaxGPU(e.decodeBurstSplitCmd, e.logitsOff, e.gpuOutToksOff+uint32(s), e.dynOff)
	}
	ctx.EndCmd(e.decodeBurstSplitCmd)

	if e.draftBurstCmd, err = ctx.AllocCommandBuffer(); err != nil {
		e.Close()
		return nil, err
	}
	if activePatch.LayerLoop.Enabled && len(e.draftLoopSchedule) > 0 {
		e.recordDraftBurst(e.draftLoopSchedule, activePatch.Speculate.DraftK, "loop")
	} else if activePatch.LayerSkip.Enabled && len(activePatch.LayerSkip.SkipLayers) > 0 {
		e.ConfigureLayerSkipDraft(activePatch.LayerSkip.SkipLayers, activePatch.LayerSkip.DraftK)
	}

	return e, nil
}
