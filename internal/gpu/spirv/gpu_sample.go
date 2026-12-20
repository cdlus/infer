package spirv

import "math"

// =========================================================================
// GPU-Resident Subgroup ArgMax & Autonomous Multi-Token State Advancement!
// Eliminates per-token 1 MB CPU logit readbacks & WDDM fence round-trips!
//
// Stage 1: EmitArgMaxStage1(subgroupSize)
//   WG=(64, 1, 1), Dispatch=(numGroups, 1, 1) (e.g. numGroups=256 -> 16,384 threads).
//   Push Constants (6 x uint32 = 24 bytes):
//     [0] logitsOff     (f32 offset of logits[0] in bufAct)
//     [1] vocabSize     (number of logits)
//     [2] scratchValOff (f32 offset for numGroups partial max values)
//     [3] scratchIdxOff (u32 offset for numGroups partial max indices)
//     [4] totalThreads  (numGroups * 64)
//     [5] unused
//
// Stage 2: EmitArgMaxStage2(subgroupSize)
//   WG=(64, 1, 1), Dispatch=(1, 1, 1).
//   Push Constants (6 x uint32 = 24 bytes):
//     [0] scratchValOff (f32 offset of partial max values)
//     [1] scratchIdxOff (u32 offset of partial max indices)
//     [2] numGroups     (number of partial pairs to reduce, <= 256)
//     [3] outTokOff     (u32 offset in bufActU32 where winning token ID is written)
//     [4] dynOff        (u32 offset of dyn[0..2] to advance on GPU, or 0xFFFFFFFF to skip)
//     [5] unused
// =========================================================================

// ArgMaxNumGroups is the number of parallel workgroups used by Stage 1 ArgMax (16,384 threads).
const ArgMaxNumGroups uint32 = 256

// emitArgMaxReduce64 reduces (bestVal, bestIdx) across 64 threads in a (64,1,1) workgroup
// with exact deterministic tie-breaking (smaller index wins on equal max value).
func emitArgMaxReduce64(b *Builder, subgroupSize, lane, bestVal, bestIdx uint32) (uint32, uint32) {
	if subgroupSize >= 64 {
		v := bestVal
		idx := bestIdx
		for mask := uint32(32); mask >= 1; mask >>= 1 {
			m := b.ConstU32(mask)
			ov := b.SubgroupShuffleXor(v, m)
			oi := b.SubgroupShuffleXorU32(idx, m)
			better := b.LogicalOr(b.FGt(ov, v), b.LogicalAnd(b.FEq(ov, v), b.ULt(oi, idx)))
			v = b.Select(b.TypeF32, better, ov, v)
			idx = b.Select(b.TypeU32, better, oi, idx)
		}
		return v, idx
	}

	sVal := b.AddSharedF32(64)
	sIdx := b.AddSharedU32(64)
	b.StoreSharedF32(sVal, lane, bestVal)
	b.StoreSharedU32(sIdx, lane, bestIdx)
	b.BarrierWorkgroup()

	for stride := uint32(32); stride >= 1; stride >>= 1 {
		b.If(b.ULt(lane, b.ConstU32(stride)), func() {
			other := b.IAddU32(lane, b.ConstU32(stride))
			vA := b.LoadSharedF32(sVal, lane)
			iA := b.LoadSharedU32(sIdx, lane)
			vB := b.LoadSharedF32(sVal, other)
			iB := b.LoadSharedU32(sIdx, other)
			better := b.LogicalOr(b.FGt(vB, vA), b.LogicalAnd(b.FEq(vB, vA), b.ULt(iB, iA)))
			b.StoreSharedF32(sVal, lane, b.Select(b.TypeF32, better, vB, vA))
			b.StoreSharedU32(sIdx, lane, b.Select(b.TypeU32, better, iB, iA))
		})
		b.BarrierWorkgroup()
	}
	return b.LoadSharedF32(sVal, b.ConstU32(0)), b.LoadSharedU32(sIdx, b.ConstU32(0))
}

func EmitArgMaxStage1(subgroupSize uint32) []uint32 {
	b := NewBuilder(64, 1, false)
	_ = b.AddStorageBufferU32(0) // binding 0 (standard layout)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(6)

	wgID := b.ExtractU32(b.WorkgroupID(), 0)
	lane := b.ExtractU32(b.LocalInvocationID(), 0)
	gid := b.IAddU32(b.ShlU32(wgID, b.ConstU32(6)), lane)

	logitsOff := b.LoadPushU32(0)
	vocabSize := b.LoadPushU32(1)
	scratchValOff := b.LoadPushU32(2)
	scratchIdxOff := b.LoadPushU32(3)
	totalThreads := b.LoadPushU32(4)

	bestVal := b.LocalVarF32(b.ConstF32(-math.MaxFloat32))
	bestIdx := b.LocalVarU32(b.ConstU32(0xFFFFFFFF))

	b.ForU32(gid, vocabSize, totalThreads, func(i uint32) {
		v := b.LoadBufF32(bufActF32, b.IAddU32(logitsOff, i))
		curV := b.LoadVar(b.TypeF32, bestVal)
		// Walking i strictly increasing -> strict v > curV matches sequential Go ArgMax!
		better := b.FGt(v, curV)
		b.StoreVar(bestVal, b.Select(b.TypeF32, better, v, curV))
		b.StoreVar(bestIdx, b.Select(b.TypeU32, better, i, b.LoadVar(b.TypeU32, bestIdx)))
	})

	redV, redI := emitArgMaxReduce64(b, subgroupSize, lane, b.LoadVar(b.TypeF32, bestVal), b.LoadVar(b.TypeU32, bestIdx))
	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		b.StoreBufF32(bufActF32, b.IAddU32(scratchValOff, wgID), redV)
		b.StoreBufU32(bufActU32, b.IAddU32(scratchIdxOff, wgID), redI)
	})

	return b.Build()
}

func EmitArgMaxStage2(subgroupSize uint32) []uint32 {
	b := NewBuilder(64, 1, false)
	_ = b.AddStorageBufferU32(0) // binding 0 (standard layout)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(6)

	lane := b.ExtractU32(b.LocalInvocationID(), 0)
	scratchValOff := b.LoadPushU32(0)
	scratchIdxOff := b.LoadPushU32(1)
	numGroups := b.LoadPushU32(2)
	outTokOff := b.LoadPushU32(3)
	dynOff := b.LoadPushU32(4)

	bestVal := b.LocalVarF32(b.ConstF32(-math.MaxFloat32))
	bestIdx := b.LocalVarU32(b.ConstU32(0xFFFFFFFF))

	b.ForU32(lane, numGroups, b.ConstU32(64), func(g uint32) {
		v := b.LoadBufF32(bufActF32, b.IAddU32(scratchValOff, g))
		idx := b.LoadBufU32(bufActU32, b.IAddU32(scratchIdxOff, g))
		curV := b.LoadVar(b.TypeF32, bestVal)
		curI := b.LoadVar(b.TypeU32, bestIdx)
		better := b.LogicalOr(b.FGt(v, curV), b.LogicalAnd(b.FEq(v, curV), b.ULt(idx, curI)))
		b.StoreVar(bestVal, b.Select(b.TypeF32, better, v, curV))
		b.StoreVar(bestIdx, b.Select(b.TypeU32, better, idx, curI))
	})

	_, rawWinTok := emitArgMaxReduce64(b, subgroupSize, lane, b.LoadVar(b.TypeF32, bestVal), b.LoadVar(b.TypeU32, bestIdx))
	winTok := b.Select(b.TypeU32, b.IEq(rawWinTok, b.ConstU32(0xFFFFFFFF)), b.ConstU32(0), rawWinTok)
	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		b.StoreBufU32(bufActU32, outTokOff, winTok)
		b.If(b.INe(dynOff, b.ConstU32(0xFFFFFFFF)), func() {
			b.StoreBufU32(bufActU32, dynOff, winTok)
			posOff := b.IAddU32(dynOff, b.ConstU32(1))
			seqOff := b.IAddU32(dynOff, b.ConstU32(2))
			b.StoreBufU32(bufActU32, posOff, b.IAddU32(b.LoadBufU32(bufActU32, posOff), b.ConstU32(1)))
			b.StoreBufU32(bufActU32, seqOff, b.IAddU32(b.LoadBufU32(bufActU32, seqOff), b.ConstU32(1)))
		})
	})

	return b.Build()
}
