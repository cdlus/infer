package arena

import (
	"testing"
	"unsafe"
)

func TestArenaAlignmentAndZeroAlloc(t *testing.T) {
	a := New(1 << 20)
	if a.BaseAddr()%CacheLineSize != 0 {
		t.Fatalf("base addr 0x%x not 64-byte aligned", a.BaseAddr())
	}

	allocs := testing.AllocsPerRun(1000, func() {
		mark := a.Mark()
		f := a.AllocFloat32(257)
		u := a.AllocUint16(129)
		b := a.AllocBytes(33, 64)
		if uintptr(unsafe.Pointer(&f[0]))%CacheLineSize != 0 {
			t.Fatalf("float32 slice not aligned")
		}
		if uintptr(unsafe.Pointer(&u[0]))%CacheLineSize != 0 {
			t.Fatalf("uint16 slice not aligned")
		}
		if uintptr(unsafe.Pointer(&b[0]))%CacheLineSize != 0 {
			t.Fatalf("byte slice not aligned")
		}
		f[0] = 1.5
		u[0] = 42
		b[0] = 7
		a.Restore(mark)
	})
	if allocs != 0 {
		t.Fatalf("expected 0 allocs/run, got %v", allocs)
	}
}
