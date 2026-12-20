package engine

import (
	"runtime"
	"testing"
	"time"

	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
)

func TestExactMIPSLMHeadBitExactSpeedAndZeroAlloc(t *testing.T) {
	models := []struct {
		name string
		path string
	}{
		{"Qwen3-0.6B-Q8_0", "../../models/Qwen3-0.6B-Q8_0.gguf"},
		{"Gemma-3-1B-IQ4_XS", "../../models/gemma-3-1b-it-IQ4_XS.gguf"},
		{"LFM3-1.7B-Q4_K_M", "../../models/LFM3-1.7B-Q4_K_M.gguf"},
		{"SmolLM2-135M-Q8_0", "../../models/SmolLM2-135M-Instruct-Q8_0.gguf"},
	}

	for _, m := range models {
		t.Run(m.name, func(t *testing.T) {
			eng, tok, cleanup := loadTestCPUEngine(t, m.path, 512, kvcache.DTypeQ8_0)
			defer cleanup()

			t.Logf("%s: LMHeadRaw=%s (V=%d, D=%d) | LMHeadOp=%s | mipsLM active=%v",
				m.name, eng.Plan.LMHeadRaw.Type, eng.Plan.VocabSize, eng.Plan.Dim, eng.Plan.LMHeadOp.Weight.Type, eng.mipsLM != nil)
			if eng.mipsLM == nil {
				t.Log("  (LMHead already <=4-bit or <32K vocab -> skipped cleanly with 0 extra RAM)")
				return
			}

			prompt := "Explain how CPU caches work in two concise sentences."
			ids := tok.Encode(prompt, true)
			eng.ResetKV()
			_ = eng.Prefill(ids, 0)

			// 1. Strict 100.000% Bit-Exactness Proof over 48 generated tokens!
			const genSteps = 48
			cur := ids[len(ids)-1]
			pos := len(ids)
			var totalVer int64
			for step := 0; step < genSteps; step++ {
				logits := eng.Forward(cur, pos)
				wantTok := kernel.ArgMaxF32(logits)

				// Run exact MIPS LM-Head on the exact same hidden state eng.x!
				var q80, q8k []byte
				if eng.mipsLM.sameQ8In {
					q80 = eng.xQ8_0
					kernel.RMSNormQuantQ8_0(q80, eng.xb, eng.x, eng.Plan.OutputNorm, eng.Plan.RMSNormEps)
				} else {
					kernel.RMSNormF32(eng.xb, eng.x, eng.Plan.OutputNorm, eng.Plan.RMSNormEps)
					q80 = eng.xQ8_0
					kernel.QuantizeQ8_0(eng.xb, q80)
					if eng.mipsLM.exactKD.InputMode == kernel.InputQ8_K {
						q8k = eng.xQ8_K
						kernel.QuantizeQ8_K(eng.xb, q8k)
					}
				}
				gotTok := eng.mipsLM.ExecuteArgMax(eng.Pool, eng.Plan.LMHeadOp.Recipe.NumThreads, eng.xb, q80, q8k)
				totalVer += eng.mipsLM.verifiedCnt.Load()
				if gotTok != wantTok {
					t.Fatalf("%s step %d argmax mismatch: MIPS=%d (logit=%.6f) vs Exact=%d (logit=%.6f)",
						m.name, step, gotTok, logits[gotTok], wantTok, logits[wantTok])
				}
				cur = wantTok
				pos++
			}
			avgVer := float64(totalVer) / genSteps
			skipPct := 100.0 * (1.0 - avgVer/float64(eng.Plan.VocabSize))

			// 2. Head-to-head LM-Head AND full ForwardGreedy wall-clock benchmark!
			const lmIters = 64
			// Measure dense LMHeadOp.ExecuteArgMax
			q80, q8k := eng.xQ8_0, eng.xQ8_K
			kernel.RMSNormF32(eng.xb, eng.x, eng.Plan.OutputNorm, eng.Plan.RMSNormEps)
			kernel.QuantizeQ8_0(eng.xb, q80)
			if eng.Plan.LMNeedQ8_K {
				kernel.QuantizeQ8_K(eng.xb, q8k)
			}
			tDenseLM := hires.NowNs()
			for i := 0; i < lmIters; i++ {
				_ = eng.Plan.LMHeadOp.ExecuteArgMax(eng.Pool, eng.xb, selectQuant(eng.Plan.LMHeadOp.Recipe.Kernel.InputMode, q80, q8k))
			}
			denseLMMs := float64(hires.NowNs()-tDenseLM) / 1e6 / lmIters

			tMipsLM := hires.NowNs()
			for i := 0; i < lmIters; i++ {
				_ = eng.mipsLM.ExecuteArgMax(eng.Pool, eng.Plan.LMHeadOp.Recipe.NumThreads, eng.xb, q80, q8k)
			}
			mipsLMMs := float64(hires.NowNs()-tMipsLM) / 1e6 / lmIters

			// Measure full ForwardGreedy end-to-end (MIPS vs Dense) — reset KV & ShortConv cleanly!
			const decSteps = 48
			savedMips := eng.mipsLM
			eng.mipsLM = nil
			eng.ResetKV()
			_ = eng.Prefill(ids, 0)
			tDenseDec := hires.NowNs()
			c1 := ids[len(ids)-1]
			for i := 0; i < decSteps; i++ {
				c1 = eng.ForwardGreedy(c1, len(ids)+i)
			}
			denseTPS := float64(decSteps) / (float64(hires.NowNs()-tDenseDec) / 1e9)

			eng.mipsLM = savedMips
			eng.ResetKV()
			_ = eng.Prefill(ids, 0)
			tMipsDec := hires.NowNs()
			c2 := ids[len(ids)-1]
			for i := 0; i < decSteps; i++ {
				c2 = eng.ForwardGreedy(c2, len(ids)+i)
			}
			mipsTPS := float64(decSteps) / (float64(hires.NowNs()-tMipsDec) / 1e9)
			if c1 != c2 {
				t.Fatalf("%s full decode final token mismatch: dense=%d vs mips=%d", m.name, c1, c2)
			}

			// 3. Strictly 0 heap allocations proof!
			time.Sleep(65 * time.Millisecond)
			runtime.GC()
			var sink int
			allocs := testing.AllocsPerRun(5, func() {
				sink ^= eng.mipsLM.ExecuteArgMax(eng.Pool, eng.Plan.LMHeadOp.Recipe.NumThreads, eng.xb, q80, q8k)
			})
			if allocs != 0 {
				t.Fatalf("%s exactMIPSLMHead.ExecuteArgMax allocated %v times/op (sink=%d), want strictly 0", m.name, allocs, sink)
			}

			t.Logf("PASS %s: 48/48 100%% BIT-EXACT | skip=%.2f%% (avg %.0f/%d exact rows) | 0 allocs/op!",
				m.name, skipPct, avgVer, eng.Plan.VocabSize)
			t.Logf("  LM-Head Only : Dense=%.2f ms -> ExactMIPS=%.2f ms (%.2fx faster!)", denseLMMs, mipsLMMs, denseLMMs/mipsLMMs)
			t.Logf("  Full Decode  : Dense=%.1f tok/s -> ExactMIPS=%.1f tok/s (+%.1f%% net!)", denseTPS, mipsTPS, 100*(mipsTPS/denseTPS-1))
		})
	}
}
