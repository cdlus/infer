package ptx

import (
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
