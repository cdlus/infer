package opencl

import "testing"

func TestQualcommAdrenoOpenCLAndMLOps(t *testing.T) {
	if !Available() {
		t.Skip("OpenCL GPU not available")
	}
	ctx, err := Init()
	if err != nil {
		t.Fatalf("opencl.Init: %v", err)
	}
	defer ctx.Close()

	rep, err := ctx.RunBenchmarkSuite()
	if err != nil {
		t.Fatalf("RunBenchmarkSuite: %v", err)
	}
	t.Log("\n" + rep.String())

	if rep.StreamBWGBs <= 0 || rep.PeakFP16GFLOPS <= 0 {
		t.Fatalf("expected non-zero GPU benchmark readings, got BW=%.1f FP16=%.1f", rep.StreamBWGBs, rep.PeakFP16GFLOPS)
	}
	if !rep.Contiguous256MiBOK {
		t.Fatalf("expected >128 MiB contiguous OpenCL buffer allocation to succeed")
	}
}
