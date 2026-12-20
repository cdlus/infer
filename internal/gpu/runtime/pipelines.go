package runtime

import (
	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/gpuprobe"
	"github.com/cdlus/infer/internal/gpu/spirv"
	"github.com/cdlus/infer/internal/gpu/vk"
)

func (e *Engine) compilePipe(code []uint32, bindings, pushBytes uint32, cfg spirv.WaveConfig, useDP4A bool) (*gpuPipeline, error) {
	ck, err := e.Ctx.CreateComputeKernel(code, bindings, pushBytes)
	if err != nil {
		return nil, err
	}
	w0 := e.weightWins[0]
	bufInfos := [3]vk.DescriptorBufferInfo{
		{Buffer: e.bufW.Buffer, Offset: w0.Offset, Range: w0.Range},
		{Buffer: e.bufAct.Buffer, Offset: 0, Range: e.bufActRange},
		{Buffer: e.bufAct.Buffer, Offset: 0, Range: e.bufActRange},
	}
	ds, err := e.Ctx.AllocDescriptorSet(ck.SetLayout, bufInfos[:bindings])
	if err != nil {
		e.Ctx.DestroyComputeKernel(ck)
		return nil, err
	}
	dsByWin := make([]vk.DescriptorSet, len(e.weightWins))
	dsByWin[0] = ds
	p := &gpuPipeline{kernel: ck, ds: ds, dsByWin: dsByWin, bindings: bindings, cfg: cfg, useDP4A: useDP4A}
	e.allPipes = append(e.allPipes, p)
	return p, nil
}

func (e *Engine) ensureWinDS(p *gpuPipeline, winIdx int) error {
	if p == nil || winIdx <= 0 || winIdx >= len(e.weightWins) || p.dsByWin[winIdx] != 0 {
		return nil
	}
	w := e.weightWins[winIdx]
	bufInfos := [3]vk.DescriptorBufferInfo{
		{Buffer: e.bufW.Buffer, Offset: w.Offset, Range: w.Range},
		{Buffer: e.bufAct.Buffer, Offset: 0, Range: e.bufActRange},
		{Buffer: e.bufAct.Buffer, Offset: 0, Range: e.bufActRange},
	}
	ds, err := e.Ctx.AllocDescriptorSet(p.kernel.SetLayout, bufInfos[:p.bindings])
	if err != nil {
		return err
	}
	p.dsByWin[winIdx] = ds
	return nil
}

func (e *Engine) dsForWin(p *gpuPipeline, winIdx int) vk.DescriptorSet {
	if winIdx > 0 && winIdx < len(p.dsByWin) && p.dsByWin[winIdx] != 0 {
		return p.dsByWin[winIdx]
	}
	return p.ds
}

func (e *Engine) prewarmWindowDescriptors() error {
	warm := func(p *gpuPipeline, winIdx int) error {
		if err := e.ensureWinDS(p, winIdx); err != nil {
			return err
		}
		if p != nil && p.small2D != nil {
			return e.ensureWinDS(p.small2D, winIdx)
		}
		return nil
	}
	for _, sh := range e.embShards {
		if err := warm(e.embedPipe, sh.WinIdx); err != nil {
			return err
		}
		if err := warm(e.embedBatchedPipe, sh.WinIdx); err != nil {
			return err
		}
	}
	for _, sh := range e.lmHeadShards {
		if err := warm(e.lmHeadPipe, sh.WinIdx); err != nil {
			return err
		}
		if e.lmHead2DPipe != nil {
			if err := warm(e.lmHead2DPipe, sh.WinIdx); err != nil {
				return err
			}
		}
	}
	if err := warm(e.rmsNormPipe, e.outputNorm.WinIdx); err != nil {
		return err
	}
	if err := warm(e.rmsNormQuantPipe, e.outputNorm.WinIdx); err != nil {
		return err
	}
	if e.rmsNormQuantBatchedPipe != nil {
		if err := warm(e.rmsNormQuantBatchedPipe, e.outputNorm.WinIdx); err != nil {
			return err
		}
	}
	for l := range e.layers {
		lay := &e.layers[l]
		for _, normW := range []int{lay.attnNorm.WinIdx, lay.ffnNorm.WinIdx} {
			if err := warm(e.rmsNormPipe, normW); err != nil {
				return err
			}
			if err := warm(e.rmsNormQuantPipe, normW); err != nil {
				return err
			}
			if err := warm(e.rmsNormQuantBatchedPipe, normW); err != nil {
				return err
			}
		}
		if lay.postAttnNorm.Present {
			if err := warm(e.postNormResPipe, lay.postAttnNorm.WinIdx); err != nil {
				return err
			}
		}
		if lay.postFFNNorm.Present {
			if err := warm(e.postNormResPipe, lay.postFFNNorm.WinIdx); err != nil {
				return err
			}
		}
		if lay.isConv {
			if err := warm(lay.convInPipe, lay.convIn.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.convInTiledPipe, lay.convIn.WinIdx); err != nil {
				return err
			}
			if err := warm(e.shortConvStepPipe, lay.convW.WinIdx); err != nil {
				return err
			}
			if err := warm(e.shortConvBatchedPipe, lay.convW.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.convOutPipe, lay.convOut.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.convOutTiledPipe, lay.convOut.WinIdx); err != nil {
				return err
			}
		} else {
			if err := warm(lay.kvPipes.ropeKV, lay.winIdx); err != nil {
				return err
			}
			if lay.qNorm.Present {
				if err := warm(lay.kvPipes.ropeKV, lay.qNorm.WinIdx); err != nil {
					return err
				}
			}
			if lay.useFusedQKV {
				if err := warm(lay.qkvPipe, lay.q.WinIdx); err != nil {
					return err
				}
			} else {
				if err := warm(lay.qPipe, lay.q.WinIdx); err != nil {
					return err
				}
				if err := warm(lay.kPipe, lay.k.WinIdx); err != nil {
					return err
				}
				if err := warm(lay.vPipe, lay.v.WinIdx); err != nil {
					return err
				}
			}
			if err := warm(lay.qTiledPipe, lay.q.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.kTiledPipe, lay.k.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.vTiledPipe, lay.v.WinIdx); err != nil {
				return err
			}
			if lay.attnGate.Present {
				if err := warm(lay.attnGatePipe, lay.attnGate.WinIdx); err != nil {
					return err
				}
				if err := warm(lay.attnGateTiledPipe, lay.attnGate.WinIdx); err != nil {
					return err
				}
			}
			if err := warm(lay.attnOPipe, lay.attnO.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.attnOTiledPipe, lay.attnO.WinIdx); err != nil {
				return err
			}
		}
		if lay.isMoE {
			if err := warm(lay.moeRouterPipe, lay.moeRouter.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.moeRouterTiledPipe, lay.moeRouter.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.moeGateUpPipe, lay.moeGate.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.moeDownPipe, lay.moeDown.WinIdx); err != nil {
				return err
			}
			if lay.hasSharedExp {
				if err := warm(lay.shGateUpPipe, lay.shGate.WinIdx); err != nil {
					return err
				}
				if err := warm(lay.shDownPipe, lay.shDown.WinIdx); err != nil {
					return err
				}
				if lay.shGateInp.Present {
					if err := warm(e.shExpGateAccumPipe, lay.shGateInp.WinIdx); err != nil {
						return err
					}
				}
			}
		} else {
			if lay.useFusedSwiGLU {
				if err := warm(lay.swigluPipe, lay.ffnGate.WinIdx); err != nil {
					return err
				}
			} else {
				if err := warm(lay.gatePipe, lay.ffnGate.WinIdx); err != nil {
					return err
				}
				if err := warm(lay.upPipe, lay.ffnUp.WinIdx); err != nil {
					return err
				}
			}
			if lay.ffnGate2DPipe != nil {
				if err := warm(lay.ffnGate2DPipe, lay.ffnGate.WinIdx); err != nil {
					return err
				}
				if err := warm(lay.ffnUp2DPipe, lay.ffnUp.WinIdx); err != nil {
					return err
				}
			} else if lay.ffnGateUpTiledPipe != nil {
				if err := warm(lay.ffnGateUpTiledPipe, lay.ffnGate.WinIdx); err != nil {
					return err
				}
			}
			if err := warm(lay.ffnDownPipe, lay.ffnDown.WinIdx); err != nil {
				return err
			}
			if err := warm(lay.ffnDownTiledPipe, lay.ffnDown.WinIdx); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *Engine) getOrCompileMatVec(wt gguf.GGMLType, cfg spirv.WaveConfig, epi compose.EpilogueFlags) (*gpuPipeline, error) {
	if cfg.UseDP4A && !spirv.SupportsDP4A(wt) {
		cfg.UseDP4A = false
	}
	key := pipeCacheKey{op: opMatVec, t0: wt, epi: epi, cfg: cfg}
	if p, ok := e.pipeCache[key]; ok {
		return p, nil
	}
	bindings := uint32(2)
	if cfg.UseDP4A {
		bindings = 3
	}
	p, err := e.compilePipe(spirv.EmitMatVec(wt, cfg, epi), bindings, 32, cfg, cfg.UseDP4A)
	if err != nil {
		return nil, err
	}
	e.pipeCache[key] = p
	return p, nil
}

func (e *Engine) getOrCompileQKV(qt, kt, vt gguf.GGMLType, cfg spirv.WaveConfig) (*gpuPipeline, error) {
	cfg.RowsPerThread = 0
	if cfg.UseDP4A && !(spirv.SupportsDP4A(qt) && spirv.SupportsDP4A(kt) && spirv.SupportsDP4A(vt)) {
		cfg.UseDP4A = false
	}
	key := pipeCacheKey{op: opQKV, t0: qt, t1: kt, t2: vt, cfg: cfg}
	if p, ok := e.pipeCache[key]; ok {
		return p, nil
	}
	bindings := uint32(2)
	if cfg.UseDP4A {
		bindings = 3
	}
	p, err := e.compilePipe(spirv.EmitHorizontalQKV(qt, kt, vt, cfg), bindings, 56, cfg, cfg.UseDP4A)
	if err != nil {
		return nil, err
	}
	e.pipeCache[key] = p
	return p, nil
}

func (e *Engine) getOrCompileSwiGLU(gt, ut gguf.GGMLType, act spirv.ActivationKind, cfg spirv.WaveConfig) (*gpuPipeline, error) {
	cfg.RowsPerThread = 0
	if cfg.UseDP4A && !(spirv.SupportsDP4A(gt) && spirv.SupportsDP4A(ut)) {
		cfg.UseDP4A = false
	}
	key := pipeCacheKey{op: opSwiGLU, t0: gt, t1: ut, act: act, cfg: cfg}
	if p, ok := e.pipeCache[key]; ok {
		return p, nil
	}
	bindings := uint32(2)
	if cfg.UseDP4A {
		bindings = 3
	}
	p, err := e.compilePipe(spirv.EmitFusedGateUpAct(gt, ut, act, cfg), bindings, 32, cfg, cfg.UseDP4A)
	if err != nil {
		return nil, err
	}
	e.pipeCache[key] = p
	return p, nil
}

func (e *Engine) getOrCompileSwiGLUQuant(gt, ut gguf.GGMLType, act spirv.ActivationKind, cfg spirv.WaveConfig) (*gpuPipeline, error) {
	cfg.RowsPerThread = 0
	if cfg.UseDP4A && !(spirv.SupportsDP4A(gt) && spirv.SupportsDP4A(ut)) {
		cfg.UseDP4A = false
	}
	key := pipeCacheKey{op: opSwiGLUQuant, t0: gt, t1: ut, act: act, cfg: cfg}
	if p, ok := e.pipeCache[key]; ok {
		return p, nil
	}
	p, err := e.compilePipe(spirv.EmitFusedGateUpActQuant(gt, ut, act, cfg), 3, 32, cfg, cfg.UseDP4A)
	if err != nil {
		return nil, err
	}
	e.pipeCache[key] = p
	return p, nil
}

func (e *Engine) getOrCompileMoEGateUpAct(gt, ut gguf.GGMLType, act spirv.ActivationKind, cfg spirv.WaveConfig) (*gpuPipeline, error) {
	cfg.RowsPerThread = 0
	if cfg.UseDP4A && !(spirv.SupportsDP4A(gt) && spirv.SupportsDP4A(ut)) {
		cfg.UseDP4A = false
	}
	key := pipeCacheKey{op: opMoEGateUpAct, t0: gt, t1: ut, act: act, cfg: cfg}
	if p, ok := e.pipeCache[key]; ok {
		return p, nil
	}
	p, err := e.compilePipe(spirv.EmitMoEExpertGateUpAct(gt, ut, act, cfg), 3, 48, cfg, cfg.UseDP4A)
	if err != nil {
		return nil, err
	}
	e.pipeCache[key] = p
	return p, nil
}

func (e *Engine) getOrCompileMoEDownAccum(dt gguf.GGMLType, cfg spirv.WaveConfig) (*gpuPipeline, error) {
	cfg.RowsPerThread = 0
	if cfg.UseDP4A && !spirv.SupportsDP4A(dt) {
		cfg.UseDP4A = false
	}
	key := pipeCacheKey{op: opMoEDownAccum, t0: dt, cfg: cfg}
	if p, ok := e.pipeCache[key]; ok {
		return p, nil
	}
	p, err := e.compilePipe(spirv.EmitMoEExpertDownAccum(dt, cfg), 3, 40, cfg, cfg.UseDP4A)
	if err != nil {
		return nil, err
	}
	e.pipeCache[key] = p
	return p, nil
}

func tiledWaveConfig(hw *gpuprobe.GPUProfile, base spirv.WaveConfig, wt gguf.GGMLType) (spirv.WaveConfig, int) {
	sub := hw.SubgroupSize
	if sub == 0 {
		sub = 32
	}
	rowsPerWG := uint32(4)
	tpr := sub / rowsPerWG
	if tpr < 8 {
		tpr = 8
		rowsPerWG = sub / tpr
		if rowsPerWG < 1 {
			rowsPerWG = 1
		}
	}
	useDP4A := hw.HasDP4A && spirv.SupportsDP4A(wt) && base.UseDP4A
	cfg := spirv.WaveConfig{
		ThreadsPerRow:  tpr,
		RowsPerWG:      rowsPerWG,
		SubgroupSize:   sub,
		UseSubgroupOps: hw.SubgroupShuffle && tpr <= sub,
		UseDP4A:        useDP4A,
	}
	bm := 4
	if useDP4A {
		switch wt {
		case gguf.TypeQ8_0, gguf.TypeQ5_0, gguf.TypeQ5_1, gguf.TypeQ4_0, gguf.TypeIQ4_NL, gguf.TypeIQ4_XS,
			gguf.TypeQ8_0_SOA16, gguf.TypeQ5_0_SOA16, gguf.TypeQ4_0_SOA16, gguf.TypeIQ4_NL_SOA16, gguf.TypeIQ4_XS_SOA16:
			bm = 8
		}
	}
	return cfg, bm
}

func (e *Engine) getOrCompileMatMul2D(wt gguf.GGMLType, tileM uint32, epi compose.EpilogueFlags) (*gpuPipeline, error) {
	// Q8_0 / Q8_0_SOA16 champion: Zero-SLM Coalesced-K 8x4 OpUDotAccSat (1,260-1,300+ GOPS on Adreno X1-85!)
	if (wt == gguf.TypeQ8_0 || wt == gguf.TypeQ8_0_SOA16) && e.GPUProfile.SubgroupSize >= 8 && e.GPUProfile.SubgroupShuffle {
		key := pipeCacheKey{op: opMatMulCoalK8x4, t0: wt, epi: epi, bm: 8}
		if p, ok := e.pipeCache[key]; ok {
			return p, nil
		}
		var spv []uint32
		if wt == gguf.TypeQ8_0_SOA16 {
			spv = spirv.EmitMatMulCoalK8x4Q8SOA16(epi)
		} else {
			spv = spirv.EmitMatMulCoalK8x4Q8(epi)
		}
		p, err := e.compilePipe(spv, 3, 48, spirv.WaveConfig{UseDP4A: true}, true)
		if err != nil {
			return nil, err
		}
		p.bm = 8
		p.tileN = 32
		p.is2D = true
		e.pipeCache[key] = p
		return p, nil
	}
	// All 9 DP4A quant formats: 128-bit uvec4 SLM + OpSDotAccSat 2D GEMM!
	key := pipeCacheKey{op: opMatMul2D, t0: wt, epi: epi, bm: uint8(tileM)}
	if p, ok := e.pipeCache[key]; ok {
		return p, nil
	}
	p, err := e.compilePipe(spirv.EmitMatMul2DSLM(wt, tileM, epi), 3, 48, spirv.WaveConfig{UseDP4A: true}, true)
	if err != nil {
		return nil, err
	}
	p.bm = int(tileM)
	p.tileN = 32
	if tileM == 64 {
		p.tileN = 64
	}
	p.is2D = true
	if tileM == 32 {
		if sp, err := e.getOrCompileMatMul2D(wt, 8, epi); err == nil {
			p.small2D = sp
		}
	}
	e.pipeCache[key] = p
	return p, nil
}

func (e *Engine) getOrCompileMatMulTiled(wt gguf.GGMLType, base spirv.WaveConfig, epi compose.EpilogueFlags) (*gpuPipeline, error) {
	if e.GPUProfile.HasDP4A && base.UseDP4A && spirv.SupportsMatMul2DSLM(wt) {
		return e.getOrCompileMatMul2D(wt, 32, epi)
	}
	cfg, bm := tiledWaveConfig(e.GPUProfile, base, wt)
	key := pipeCacheKey{op: opMatMulTiled, t0: wt, epi: epi, bm: uint8(bm), cfg: cfg}
	if p, ok := e.pipeCache[key]; ok {
		return p, nil
	}
	bindings := uint32(2)
	if cfg.UseDP4A {
		bindings = 3
	}
	p, err := e.compilePipe(spirv.EmitMatMulTiled(wt, cfg, epi, bm), bindings, 48, cfg, cfg.UseDP4A)
	if err != nil {
		return nil, err
	}
	p.bm = bm
	e.pipeCache[key] = p
	return p, nil
}

func (e *Engine) getOrCompileGateUpActTiled(gt, ut gguf.GGMLType, act spirv.ActivationKind, base spirv.WaveConfig) (*gpuPipeline, error) {
	cfg, bm := tiledWaveConfig(e.GPUProfile, base, gt)
	if cfg.UseDP4A && !spirv.SupportsDP4A(ut) {
		cfg.UseDP4A = false
		bm = 4
	}
	if ut != gt && bm > 4 {
		bm = 4
	}
	key := pipeCacheKey{op: opGateUpActTiled, t0: gt, t1: ut, act: act, bm: uint8(bm), cfg: cfg}
	if p, ok := e.pipeCache[key]; ok {
		return p, nil
	}
	bindings := uint32(2)
	if cfg.UseDP4A {
		bindings = 3
	}
	p, err := e.compilePipe(spirv.EmitFusedGateUpActTiled(gt, ut, act, cfg, bm), bindings, 48, cfg, cfg.UseDP4A)
	if err != nil {
		return nil, err
	}
	p.bm = bm
	e.pipeCache[key] = p
	return p, nil
}
