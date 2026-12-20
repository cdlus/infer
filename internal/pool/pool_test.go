package pool

import (
	"testing"
	"unsafe"
)

type sumArg struct {
	data    []int64
	partial [64]int64
}

func sumWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	a := (*sumArg)(arg)
	n := len(a.data)
	start := (workerID * n) / numWorkers
	end := ((workerID + 1) * n) / numWorkers
	var s int64
	for i := start; i < end; i++ {
		s += a.data[i]
	}
	a.partial[workerID] = s
}

func dynWorker(workerID, start, end int, arg unsafe.Pointer) {
	a := (*sumArg)(arg)
	var s int64
	for i := start; i < end; i++ {
		s += a.data[i]
	}
	a.partial[workerID] += s
}

func TestPoolCorrectnessAndZeroAlloc(t *testing.T) {
	p := New(4)
	defer p.Close()

	arg := &sumArg{
		data: make([]int64, 4096),
	}
	var want int64
	for i := range arg.data {
		arg.data[i] = int64(i + 1)
		want += int64(i + 1)
	}

	// Test static Run.
	p.Run(4, sumWorker, unsafe.Pointer(arg))
	var got int64
	for i := 0; i < 4; i++ {
		got += arg.partial[i]
	}
	if got != want {
		t.Fatalf("static Run sum = %d, want %d", got, want)
	}

	// Test dynamic stealing.
	for i := range arg.partial {
		arg.partial[i] = 0
	}
	p.ParallelForDynamic(4, len(arg.data), 64, dynWorker, unsafe.Pointer(arg))
	got = 0
	for i := 0; i < 4; i++ {
		got += arg.partial[i]
	}
	if got != want {
		t.Fatalf("ParallelForDynamic sum = %d, want %d", got, want)
	}

	// Verify strictly 0 allocations per dispatch!
	allocsStatic := testing.AllocsPerRun(200, func() {
		p.Run(4, sumWorker, unsafe.Pointer(arg))
	})
	if allocsStatic != 0 {
		t.Fatalf("Run allocated %v times/op, want 0", allocsStatic)
	}

	allocsDyn := testing.AllocsPerRun(200, func() {
		p.ParallelForDynamic(4, len(arg.data), 128, dynWorker, unsafe.Pointer(arg))
	})
	if allocsDyn != 0 {
		t.Fatalf("ParallelForDynamic allocated %v times/op, want 0", allocsDyn)
	}
}

func TestPoolParkWakeStress(t *testing.T) {
	p := New(8)
	defer p.Close()
	// Zero idle timeout forces constant park/wake transitions to stress-test race freedom!
	p.SetIdleTimeout(0)

	arg := &sumArg{data: make([]int64, 512)}
	var want int64
	for i := range arg.data {
		arg.data[i] = int64(i + 1)
		want += int64(i + 1)
	}
	threads := []int{1, 2, 4, 8, 3, 6, 2, 8, 4}
	for iter := 0; iter < 5000; iter++ {
		nt := threads[iter%len(threads)]
		for i := 0; i < nt; i++ {
			arg.partial[i] = 0
		}
		p.Run(nt, sumWorker, unsafe.Pointer(arg))
		var got int64
		for i := 0; i < nt; i++ {
			got += arg.partial[i]
		}
		if got != want {
			t.Fatalf("iter %d (nt=%d): got %d, want %d", iter, nt, got, want)
		}
	}
}
