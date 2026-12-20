package npuprobe

import (
	"path/filepath"
	"testing"

	"github.com/cdlus/infer/internal/npu/qnn"
)

func TestProbeLiveNPU(t *testing.T) {
	if !qnn.Available() {
		t.Skip("QNN HTP NPU unavailable on this host")
	}
	sess, err := qnn.Open(qnn.PowerBurst)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer sess.Close()

	prof, err := Probe(sess, Options{Quick: true})
	if err != nil {
		t.Fatalf("Probe: %v", err)
	}
	t.Log("\n" + prof.Summary())

	if prof.PeakFP16TOPS <= 0 {
		t.Errorf("expected positive PeakFP16TOPS, got %f", prof.PeakFP16TOPS)
	}
	if prof.PeakA16W8ConvTOPS <= 0 {
		t.Errorf("expected positive PeakA16W8ConvTOPS, got %f", prof.PeakA16W8ConvTOPS)
	}
	if !prof.UseConv1x1ForQuant {
		t.Errorf("expected Hexagon v73 to empirically discover Conv1x1 faster than MatMul for A16W8")
	}

	// Verify JSON round-trip cache
	tmp := filepath.Join(t.TempDir(), "npu_profile.json")
	if err := prof.SaveJSON(tmp); err != nil {
		t.Fatalf("SaveJSON: %v", err)
	}
	loaded, err := LoadJSON(tmp)
	if err != nil {
		t.Fatalf("LoadJSON: %v", err)
	}
	if loaded.Platform.HexagonArch != prof.Platform.HexagonArch || loaded.PeakFP16TOPS != prof.PeakFP16TOPS {
		t.Fatalf("loaded profile mismatch: %+v vs %+v", loaded, prof)
	}
}
