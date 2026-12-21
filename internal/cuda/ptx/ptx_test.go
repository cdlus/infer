package ptx

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestBuildModuleStructural(t *testing.T) {
	src := BuildModule(75)
	if !strings.Contains(src, ".version 7.8") {
		t.Fatalf("missing .version 7.8 header")
	}
	if !strings.Contains(src, ".target sm_75") {
		t.Fatalf("missing .target sm_75 header")
	}
	if !strings.Contains(src, ".address_size 64") {
		t.Fatalf("missing .address_size 64 header")
	}

	// Verify balanced braces across the entire module.
	depth := 0
	for i, ch := range src {
		if ch == '{' {
			depth++
		} else if ch == '}' {
			depth--
			if depth < 0 {
				t.Fatalf("unbalanced '}' at byte %d", i)
			}
		}
	}
	if depth != 0 {
		t.Fatalf("unbalanced '{': remaining depth %d", depth)
	}

	// Verify every required kernel entry point is emitted exactly once.
	for _, name := range AllKernelNames {
		sig := ".visible .entry " + name + "("
		cnt := strings.Count(src, sig)
		if cnt != 1 {
			t.Errorf("kernel %q count = %d, want 1", name, cnt)
		}
	}

	// Guard against illegal PTX `[symbol + %reg]` addressing and double predicates.
	for _, bad := range []string{"[smem + %", "[c_iq4nl_lut + %", "[s_q + %", "[s_o + %", "[s_m + %", "[s_l + %", "@%p0 @%p1"} {
		if strings.Contains(src, bad) {
			t.Errorf("found illegal PTX pattern %q", bad)
		}
	}

	t.Logf("Synthesized %d PTX kernels (%d bytes)", len(AllKernelNames), len(src))
}

func TestBuildTrainModuleStructural(t *testing.T) {
	src := BuildTrainModule(75)
	for _, name := range AllTrainKernelNames {
		sig := ".visible .entry " + name + "("
		if cnt := strings.Count(src, sig); cnt != 1 {
			t.Errorf("train kernel %q count = %d, want 1", name, cnt)
		}
	}
	t.Logf("Synthesized %d training PTX kernels (%d bytes)", len(AllTrainKernelNames), len(src))
}

func TestAllPTXZeroSpills(t *testing.T) {
	ptxas, err := exec.LookPath("ptxas")
	if err != nil {
		t.Skip("ptxas not in PATH")
	}
	check := func(label string, build func(int) string, nKernels int) {
		for _, sm := range []int{75, 80, 89} {
			tmp := filepath.Join(t.TempDir(), fmt.Sprintf("%s_sm%d.ptx", label, sm))
			if err := os.WriteFile(tmp, []byte(build(sm)), 0644); err != nil {
				t.Fatal(err)
			}
			cmd := exec.Command(ptxas, "-v", fmt.Sprintf("-arch=sm_%d", sm), "-o", tmp+".cubin", tmp)
			raw, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("%s ptxas sm_%d failed: %v\n%s", label, sm, err, string(raw))
			}
			for _, line := range strings.Split(string(raw), "\n") {
				if strings.Contains(line, "spill stores") && !strings.Contains(line, "0 bytes spill stores, 0 bytes spill loads") {
					t.Errorf("%s sm_%d SPILL: %s", label, sm, strings.TrimSpace(line))
				}
			}
			t.Logf("%s sm_%d: 0 spills across %d kernels", label, sm, nKernels)
		}
	}
	check("inference", BuildModule, len(AllKernelNames))
	check("training", BuildTrainModule, len(AllTrainKernelNames))
}
