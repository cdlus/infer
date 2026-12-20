package pool

import (
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

// TaskFunc is executed concurrently by workerID in [0, numWorkers).
// Passing a top-level function value plus a pre-allocated arg pointer avoids
// closure allocations completely (0 B/op, 0 allocs/op).
type TaskFunc func(workerID, numWorkers int, arg unsafe.Pointer)

// RangeFunc processes a half-open range [start, end) on workerID.
type RangeFunc func(workerID, start, end int, arg unsafe.Pointer)

// WorkerScratchSize is the number of float32 scratch elements per tile slot per worker.
const WorkerScratchSize = 64

// WorkerScratch holds two cache-line-isolated L1 tile buffers per worker so composed
// operators (e.g. vertical epilogues and fused Gate+Up+SwiGLU) never escape stack arrays
// across indirect micro-kernel function calls (strictly 0 heap allocations).
type WorkerScratch struct {
	A [WorkerScratchSize]float32
	B [WorkerScratchSize]float32
}

type cachePad [64]byte

const (
	slotSpinning int32  = 0
	slotParked   int32  = 1
	genShutdown  uint64 = ^uint64(0)
)

// workerSlot isolates each worker's parking state and completion signal on separate
// 64-byte cache lines so:
//   - Hot workers wake simultaneously from a SINGLE shared dispatch cache line (1 broadcast!)
//   - Workers complete with a single release store (slot.done.Store) with ZERO RMW contention!
type workerSlot struct {
	state atomic.Int32
	wake  chan struct{}
	_pad0 [48]byte

	done  atomic.Uint64
	_pad1 [56]byte
}

// Pool is a zero-allocation, sub-microsecond worker pool using a single-cacheline
// broadcast dispatch counter, cache-line-isolated completion counters, and wall-clock idle parking.
type Pool struct {
	maxWorkers int
	scratch    []WorkerScratch
	slots      []workerSlot

	// Shared read-only job description written before publishing dispatch.
	activeWorkers int
	fn            TaskFunc
	arg           unsafe.Pointer

	// Single cache-line broadcast: (gen << 16) | uint64(numWorkers), or genShutdown.
	// All spinning workers poll this one MESI-Shared cache line so Run() wakes N workers
	// in ONE store instead of N sequential cross-cluster cache-line invalidations!
	_padDisp0   cachePad
	dispatch    atomic.Uint64
	genSeq      uint64 // coordinator-only monotonic generation counter
	_padDisp1   cachePad
	parkedCount atomic.Int32
	_padDisp2   cachePad

	// Dynamic range-stealing state (used by ParallelForDynamic).
	dynFn    RangeFunc
	dynArg   unsafe.Pointer
	dynTotal int
	dynChunk int
	_pad0    cachePad
	dynNext  atomic.Int64
	_pad1    cachePad

	closed atomic.Bool
	_pad2  cachePad

	// inFlight is 1 while Run() is waiting for participating workers to complete a batch.
	// Finished workers observing inFlight==1 yield their OS thread after a short spin so
	// any preempted or core-parked sibling worker runs in microseconds instead of waiting
	// for an OS timer quantum (15.6ms-62ms on Windows).
	inFlight atomic.Int32
	_pad3    cachePad

	// Idle duration before a hot worker parks to 0% CPU.
	// Checked only every 8192 spins so time.Now() has ~0% overhead on the hot path
	// while guaranteeing workers NEVER park mid-token between Transformer layers!
	idleTimeoutNs atomic.Int64
	wg            sync.WaitGroup
}

// New creates a Pool with up to maxWorkers total threads (including the caller).
// If maxWorkers <= 0, runtime.GOMAXPROCS(0) is used.
func New(maxWorkers int) *Pool {
	if maxWorkers <= 0 {
		maxWorkers = runtime.GOMAXPROCS(0)
	}
	if maxWorkers < 1 {
		maxWorkers = 1
	}
	p := &Pool{
		maxWorkers: maxWorkers,
		scratch:    make([]WorkerScratch, maxWorkers),
		slots:      make([]workerSlot, maxWorkers),
	}
	// Stay hot for 50ms after last dispatch (covers CPU layer loops and brief OS hiccups
	// with 0 kernel wakes and 0 sudog allocations), then park cleanly to 0% idle CPU.
	p.idleTimeoutNs.Store(int64(50 * time.Millisecond))

	for id := 1; id < maxWorkers; id++ {
		p.slots[id].wake = make(chan struct{}, 1)
		p.wg.Add(1)
		go p.workerLoop(id)
	}
	return p
}

// MaxWorkers returns the maximum concurrency supported by this pool.
func (p *Pool) MaxWorkers() int {
	return p.maxWorkers
}

// Scratch returns the cache-line-isolated L1 tile scratchpad for workerID.
// Performs 0 heap allocations.
func (p *Pool) Scratch(workerID int) *WorkerScratch {
	return &p.scratch[workerID]
}

// SetIdleTimeout configures how long a worker stays hot spinning before parking.
func (p *Pool) SetIdleTimeout(d time.Duration) {
	p.idleTimeoutNs.Store(int64(d))
}

func (p *Pool) workerLoop(id int) {
	defer p.wg.Done()
	slot := &p.slots[id]
	seenGen := uint64(0)
	everRan := false

	// Start parked so unused workers (e.g., cores beyond plan.MaxThreads) burn 0% CPU!
	for {
		var idleStart time.Time
		hasStart := false
		spins := 0
		for {
			// Ultra-lean hot spin loop: polls ONE shared read-only dispatch cache line!
			disp := p.dispatch.Load()
			if disp == genShutdown {
				return
			}
			curGen := disp >> 16
			if curGen != seenGen {
				seenGen = curGen
				if id < int(disp&0xFFFF) {
					everRan = true
					break
				}
				// Dispatch was for fewer workers than id; keep waiting/parking silently.
			}
			spins++
			// Check wall-clock idle timeout infrequently (every 8192 ISB pauses, ~150 us)
			// OR quickly on first startup before ever receiving work (!everRan).
			shouldPark := !everRan && spins >= 64
			if !shouldPark && spins&8191 == 0 {
				if p.closed.Load() {
					return
				}
				timeout := p.idleTimeoutNs.Load()
				if timeout <= 0 {
					shouldPark = true
				} else if !hasStart {
					idleStart = time.Now()
					hasStart = true
				} else if time.Since(idleStart).Nanoseconds() >= timeout {
					shouldPark = true
				}
			}
			if shouldPark {
				slot.state.Store(slotParked)
				p.parkedCount.Add(1) // seq-cst fence before re-checking dispatch (zero lost wakeups!)
				disp2 := p.dispatch.Load()
				if disp2 == genShutdown {
					if slot.state.Swap(slotSpinning) == slotParked {
						p.parkedCount.Add(-1)
					}
					return
				}
				curGen2 := disp2 >> 16
				if curGen2 != seenGen && id < int(disp2&0xFFFF) {
					if slot.state.Swap(slotSpinning) == slotParked {
						p.parkedCount.Add(-1)
					}
					seenGen = curGen2
					everRan = true
					break
				}
				if p.closed.Load() {
					if slot.state.Swap(slotSpinning) == slotParked {
						p.parkedCount.Add(-1)
					}
					return
				}
				<-slot.wake
				if slot.state.Swap(slotSpinning) == slotParked {
					p.parkedCount.Add(-1)
				}
				spins = 0
				hasStart = false
				continue
			}
			// If another sibling worker is still finishing a long/preempted batch (~300 us+),
			// yield our OS thread directly via SwitchToThread without acquiring Go's global sched.lock!
			if spins >= 16384 && spins&1023 == 0 && p.inFlight.Load() != 0 {
				osYield()
			} else {
				cpuPause()
			}
		}

		p.fn(id, p.activeWorkers, p.arg)
		// Single release store on this worker's own cache line — zero atomic RMW contention!
		slot.done.Store(seenGen)
	}
}

// Run executes fn across numWorkers concurrent workers (clamped to [1, MaxWorkers]).
// Performs strictly 0 heap allocations and avoids Go scheduler lock contention.
func (p *Pool) Run(numWorkers int, fn TaskFunc, arg unsafe.Pointer) {
	if numWorkers <= 1 || p.maxWorkers <= 1 || runtime.GOMAXPROCS(0) <= 1 {
		fn(0, 1, arg)
		return
	}
	if numWorkers > p.maxWorkers {
		numWorkers = p.maxWorkers
	}

	p.activeWorkers = numWorkers
	p.fn = fn
	p.arg = arg
	p.inFlight.Store(1)

	// Single-cacheline broadcast wakes all hot workers [1..numWorkers-1] in ONE atomic store!
	nextGen := p.genSeq + 1
	p.genSeq = nextGen
	p.dispatch.Store((nextGen << 16) | uint64(numWorkers))

	// Fast path: when parkedCount == 0 (always true during hot decode!), skip scanning worker slots!
	if p.parkedCount.Load() > 0 {
		for id := 1; id < numWorkers; id++ {
			slot := &p.slots[id]
			if slot.state.Load() == slotParked && slot.state.Swap(slotSpinning) == slotParked {
				p.parkedCount.Add(-1)
				select {
				case slot.wake <- struct{}{}:
				default:
				}
			}
		}
	}

	// Coordinator runs worker 0 directly.
	fn(0, numWorkers, arg)

	// Wait on each participating worker's isolated done cache line.
	for id := 1; id < numWorkers; id++ {
		slot := &p.slots[id]
		spins := 0
		for slot.done.Load() != nextGen {
			cpuPause()
			spins++
			if spins >= 16384 && spins&1023 == 0 {
				osYield()
			}
		}
	}
	p.inFlight.Store(0)
}

func runDynamicWorker(workerID, _ int, arg unsafe.Pointer) {
	p := (*Pool)(arg)
	total := p.dynTotal
	chunk := p.dynChunk
	fn := p.dynFn
	uarg := p.dynArg
	for {
		start := int(p.dynNext.Add(int64(chunk))) - chunk
		if start >= total {
			return
		}
		end := start + chunk
		if end > total {
			end = total
		}
		fn(workerID, start, end, uarg)
	}
}

// ParallelForDynamic distributes [0, total) in chunks of size chunk across numWorkers
// using atomic work-stealing. Performs 0 heap allocations.
func (p *Pool) ParallelForDynamic(numWorkers, total, chunk int, fn RangeFunc, arg unsafe.Pointer) {
	if total <= 0 {
		return
	}
	if chunk <= 0 {
		chunk = 1
	}
	if numWorkers <= 1 || p.maxWorkers <= 1 || total <= chunk || runtime.GOMAXPROCS(0) <= 1 {
		fn(0, 0, total, arg)
		return
	}
	if numWorkers > p.maxWorkers {
		numWorkers = p.maxWorkers
	}
	maxUseful := (total + chunk - 1) / chunk
	if numWorkers > maxUseful {
		numWorkers = maxUseful
	}

	p.dynFn = fn
	p.dynArg = arg
	p.dynTotal = total
	p.dynChunk = chunk
	p.dynNext.Store(0)

	p.Run(numWorkers, runDynamicWorker, unsafe.Pointer(p))
}

// Close shuts down all worker goroutines cleanly.
func (p *Pool) Close() {
	if p.closed.Swap(true) {
		return
	}
	p.dispatch.Store(genShutdown)
	for id := 1; id < p.maxWorkers; id++ {
		select {
		case p.slots[id].wake <- struct{}{}:
		default:
		}
	}
	p.wg.Wait()
}
