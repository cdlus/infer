package hwprobe

import (
	"testing"

	"github.com/cdlus/infer/internal/pool"
)

func TestHardwareShapeProbe(t *testing.T) {
	p := pool.New(0)
	defer p.Close()

	prof := Probe(p, Options{Quick: true})
	t.Log("\n" + prof.Summary())

	if prof.L1SizeBytes <= 0 || prof.L2SizeBytes <= 0 {
		t.Fatalf("invalid cache sizes: L1=%d L2=%d", prof.L1SizeBytes, prof.L2SizeBytes)
	}
	if prof.DRAMMultiGBs <= 0 || prof.PeakF32GFLOPS <= 0 {
		t.Fatalf("invalid roofline metrics: BW=%v GFLOPS=%v", prof.DRAMMultiGBs, prof.PeakF32GFLOPS)
	}
	if prof.BestQ8_0Kernel == "" {
		t.Fatalf("expected winning Q8_0 kernel")
	}

	t.Log("Bandwidth working-set sweep:")
	for _, pt := range prof.BandwidthSweep {
		t.Logf("  %6d KiB : 1T=%6.1f GB/s | %2dT=%6.1f GB/s", pt.Bytes>>10, pt.SingleGBs, pt.MultiThreads, pt.MultiGBs)
	}
	t.Log("Thread scaling sweep (32 MiB DRAM):")
	for _, pt := range prof.ThreadSweep {
		t.Logf("  %2dT : %6.1f GB/s | barrier=%6.0f ns", pt.Threads, pt.BandwidthGBs, pt.BarrierNs)
	}
	t.Log("Micro-kernel tile shape tournament (1024x512):")
	for _, r := range prof.TileSweep {
		t.Logf("  %-22s %-5s NR=%d backend=%-15s %6.2f GFLOP/s (%5.1f GB/s)",
			r.KernelName, r.WeightType, r.NR, r.Backend, r.GFLOPS, r.BandwidthGBs)
	}
}
