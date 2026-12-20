package arena

import (
	"fmt"
	"unsafe"
)

// CacheLineSize is 64 bytes on modern ARM64 (Apple/Oryon/Neoverse) and x86-64 CPUs.
const CacheLineSize = 64

// Arena is a pre-allocated, 64-byte cache-line aligned contiguous slab allocator.
// All inference tensors, scratch buffers, KV caches, and worker payloads are carved
// out of an Arena once at initialization time so runtime inference performs 0 heap allocations.
type Arena struct {
	raw    []byte
	base   uintptr
	data   []byte
	offset uintptr
	peak   uintptr
}

// New creates an Arena with at least capacityBytes usable aligned bytes.
// This is called only during engine/session setup, never on the inference hot path.
func New(capacityBytes int) *Arena {
	if capacityBytes < CacheLineSize {
		capacityBytes = CacheLineSize
	}
	// Over-allocate by CacheLineSize so we can align the base pointer to a 64-byte boundary.
	raw := make([]byte, capacityBytes+CacheLineSize)
	rawPtr := uintptr(unsafe.Pointer(&raw[0]))
	pad := (CacheLineSize - (rawPtr & (CacheLineSize - 1))) & (CacheLineSize - 1)
	aligned := raw[pad : pad+uintptr(capacityBytes)]
	return &Arena{
		raw:  raw,
		base: uintptr(unsafe.Pointer(&aligned[0])),
		data: aligned,
	}
}

// AllocBytes carves n bytes aligned to align (must be power of two; defaults to CacheLineSize).
func (a *Arena) AllocBytes(n int, align uintptr) []byte {
	if align == 0 {
		align = CacheLineSize
	}
	mask := align - 1
	start := (a.offset + mask) &^ mask
	end := start + uintptr(n)
	if end > uintptr(len(a.data)) {
		panic(fmt.Sprintf("arena: out of memory (requested %d bytes at offset %d, capacity %d)", n, start, len(a.data)))
	}
	a.offset = end
	if end > a.peak {
		a.peak = end
	}
	return a.data[start:end:end]
}

// AllocFloat32 carves a 64-byte aligned []float32 of length n with 0 heap allocations.
func (a *Arena) AllocFloat32(n int) []float32 {
	if n == 0 {
		return nil
	}
	b := a.AllocBytes(n*4, CacheLineSize)
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), n)
}

// AllocUint16 carves a 64-byte aligned []uint16 of length n (e.g., FP16 KV cache) with 0 heap allocations.
func (a *Arena) AllocUint16(n int) []uint16 {
	if n == 0 {
		return nil
	}
	b := a.AllocBytes(n*2, CacheLineSize)
	return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n)
}

// AllocInt32 carves a 64-byte aligned []int32 of length n with 0 heap allocations.
func (a *Arena) AllocInt32(n int) []int32 {
	if n == 0 {
		return nil
	}
	b := a.AllocBytes(n*4, CacheLineSize)
	return unsafe.Slice((*int32)(unsafe.Pointer(&b[0])), n)
}

// AllocInt carves a 64-byte aligned []int of length n with 0 heap allocations.
func (a *Arena) AllocInt(n int) []int {
	if n == 0 {
		return nil
	}
	elemSize := int(unsafe.Sizeof(int(0)))
	b := a.AllocBytes(n*elemSize, CacheLineSize)
	return unsafe.Slice((*int)(unsafe.Pointer(&b[0])), n)
}

// AllocSlice carves a 64-byte aligned slice of any plain value type T (no pointers) with 0 heap allocations.
func AllocSlice[T any](a *Arena, n int) []T {
	if n == 0 {
		return nil
	}
	var zero T
	elemSize := int(unsafe.Sizeof(zero))
	b := a.AllocBytes(n*elemSize, CacheLineSize)
	return unsafe.Slice((*T)(unsafe.Pointer(&b[0])), n)
}

// Mark returns a checkpoint offset that can later be restored with Restore
// for zero-allocation scoped scratch buffers.
func (a *Arena) Mark() uintptr {
	return a.offset
}

// Restore resets the arena bump pointer back to a previous Mark.
func (a *Arena) Restore(mark uintptr) {
	a.offset = mark
}

// Reset zeroes the bump pointer without releasing backing memory.
func (a *Arena) Reset() {
	a.offset = 0
}

// Used returns currently allocated bytes.
func (a *Arena) Used() int {
	return int(a.offset)
}

// Peak returns peak allocated bytes.
func (a *Arena) Peak() int {
	return int(a.peak)
}

// Capacity returns total usable bytes in the arena.
func (a *Arena) Capacity() int {
	return len(a.data)
}

// BaseAddr returns the 64-byte aligned base pointer address (useful for verification).
func (a *Arena) BaseAddr() uintptr {
	return a.base
}
