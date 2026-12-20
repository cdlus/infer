package runtime

import (
	"fmt"

	"github.com/cdlus/infer/internal/engine"
)

// ExportStateToCPU transfers GPU KV cache slots [startPos .. startPos+count) AND ShortConv
// recurrent state directly from Vulkan unified memory (bufAct.Mapped) into the CPU engine's
// cacheable L2-hot kvcache.Cache — bit-for-bit identical across F32, F16, and Q8_0 KV dtypes!
// Strictly 0 Go heap allocations!
func (e *Engine) ExportStateToCPU(cpuEng *engine.Engine, startPos, count int) error {
	if cpuEng == nil || cpuEng.KV == nil {
		return fmt.Errorf("gpu/runtime: nil CPU engine for KV handoff")
	}
	if count <= 0 {
		return nil
	}
	if e.KVDType != cpuEng.KV.Cfg.DType {
		return fmt.Errorf("gpu/runtime: KV handoff dtype mismatch (gpu=%s cpu=%s)", e.KVDType, cpuEng.KV.Cfg.DType)
	}
	if e.kvLayers != cpuEng.KV.Cfg.NLayers {
		return fmt.Errorf("gpu/runtime: KV handoff layer mismatch (gpu=%d cpu=%d)", e.kvLayers, cpuEng.KV.Cfg.NLayers)
	}
	gpuRowBytes := int(e.KVRowWords) * 4
	cpuRowBytes := cpuEng.KV.RowBytes()
	if gpuRowBytes != cpuRowBytes {
		return fmt.Errorf("gpu/runtime: KV handoff rowBytes mismatch (gpu=%d cpu=%d)", gpuRowBytes, cpuRowBytes)
	}
	if startPos < 0 || startPos+count > e.MaxSeqLen || startPos+count > cpuEng.KV.Cfg.MaxSeqLen {
		return fmt.Errorf("gpu/runtime: KV handoff range [%d..%d) out of bounds (gpuMax=%d cpuMax=%d)",
			startPos, startPos+count, e.MaxSeqLen, cpuEng.KV.Cfg.MaxSeqLen)
	}

	kBaseByte := int(e.kCacheOff) * 4
	vBaseByte := int(e.vCacheOff) * 4
	gpuLayerBytes := e.MaxSeqLen * gpuRowBytes
	nBytes := count * gpuRowBytes
	slotOff := startPos * gpuRowBytes

	for l := 0; l < e.kvLayers; l++ {
		dstK, dstV := cpuEng.KV.RawLayerBytes(l, startPos, count)
		srcOff := l*gpuLayerBytes + slotOff
		copy(dstK, e.bufAct.Mapped[kBaseByte+srcOff:kBaseByte+srcOff+nBytes])
		copy(dstV, e.bufAct.Mapped[vBaseByte+srcOff:vBaseByte+srcOff+nBytes])
	}

	// Copy ShortConv recurrent state for Tri-Hybrid models (LFM2 / LFM3)!
	if e.convStateFloats > 0 {
		if dstConv := cpuEng.ConvStateSlice(); len(dstConv) >= e.convStateFloats {
			copy(dstConv[:e.convStateFloats], e.actF32[e.convStateOff:e.convStateOff+uint32(e.convStateFloats)])
		}
	}

	endPos := startPos + count
	cpuEng.KV.SyncMeta(e.kvTokens[:endPos], endPos)
	return nil
}

// ImportStateFromCPU transfers CPU KV cache slots [startPos .. startPos+count) AND ShortConv
// state directly into GPU unified memory (bufAct.Mapped) for seamless multi-turn GPU prefill
// after CPU decode. Strictly 0 Go heap allocations!
func (e *Engine) ImportStateFromCPU(cpuEng *engine.Engine, startPos, count int) error {
	if cpuEng == nil || cpuEng.KV == nil {
		return fmt.Errorf("gpu/runtime: nil CPU engine for KV import")
	}
	if count <= 0 {
		return nil
	}
	if e.KVDType != cpuEng.KV.Cfg.DType || e.kvLayers != cpuEng.KV.Cfg.NLayers {
		return fmt.Errorf("gpu/runtime: KV import geometry mismatch")
	}
	gpuRowBytes := int(e.KVRowWords) * 4
	if gpuRowBytes != cpuEng.KV.RowBytes() {
		return fmt.Errorf("gpu/runtime: KV import rowBytes mismatch")
	}
	if startPos < 0 || startPos+count > e.MaxSeqLen || startPos+count > cpuEng.KV.Cfg.MaxSeqLen {
		return fmt.Errorf("gpu/runtime: KV import range out of bounds")
	}

	kBaseByte := int(e.kCacheOff) * 4
	vBaseByte := int(e.vCacheOff) * 4
	gpuLayerBytes := e.MaxSeqLen * gpuRowBytes
	nBytes := count * gpuRowBytes
	slotOff := startPos * gpuRowBytes

	for l := 0; l < e.kvLayers; l++ {
		srcK, srcV := cpuEng.KV.RawLayerBytes(l, startPos, count)
		dstOff := l*gpuLayerBytes + slotOff
		copy(e.bufAct.Mapped[kBaseByte+dstOff:kBaseByte+dstOff+nBytes], srcK)
		copy(e.bufAct.Mapped[vBaseByte+dstOff:vBaseByte+dstOff+nBytes], srcV)
	}

	if e.convStateFloats > 0 {
		if srcConv := cpuEng.ConvStateSlice(); len(srcConv) >= e.convStateFloats {
			copy(e.actF32[e.convStateOff:e.convStateOff+uint32(e.convStateFloats)], srcConv[:e.convStateFloats])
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
	e.kvStats.BytesUsed = e.kvLayers * e.kvSeqLen * gpuRowBytes * 2
	return nil
}
