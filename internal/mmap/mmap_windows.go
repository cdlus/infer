//go:build windows

package mmap

import (
	"fmt"
	"os"
	"syscall"
	"unsafe"
)

// File represents a read-only memory-mapped file backed directly by OS virtual memory.
// Reading tensor weights from Data performs 0 heap allocations and avoids extra copies.
type File struct {
	file        *os.File
	handle      syscall.Handle
	addr        uintptr
	path        string
	size        int64
	modTimeUnix int64
	Data        []byte
}

// Open maps the file at path read-only into the process address space.
func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("mmap open %s: %w", path, err)
	}

	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("mmap stat %s: %w", path, err)
	}
	size := fi.Size()
	if size == 0 {
		f.Close()
		return nil, fmt.Errorf("mmap %s: empty file", path)
	}

	low := uint32(size)
	high := uint32(size >> 32)
	h, err := syscall.CreateFileMapping(syscall.Handle(f.Fd()), nil, syscall.PAGE_READONLY, high, low, nil)
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("CreateFileMapping %s: %w", path, err)
	}

	addr, err := syscall.MapViewOfFile(h, syscall.FILE_MAP_READ, 0, 0, uintptr(size))
	if err != nil {
		syscall.CloseHandle(h)
		f.Close()
		return nil, fmt.Errorf("MapViewOfFile %s: %w", path, err)
	}

	type sliceHeader struct {
		Data uintptr
		Len  int
		Cap  int
	}
	sh := sliceHeader{Data: addr, Len: int(size), Cap: int(size)}
	data := *(*[]byte)(unsafe.Pointer(&sh))
	return &File{
		file:        f,
		handle:      h,
		addr:        addr,
		path:        path,
		size:        size,
		modTimeUnix: fi.ModTime().UnixNano(),
		Data:        data,
	}, nil
}

// ReadAt reads directly from the underlying OS file handle without faulting pages into the mmap Working Set.
func (m *File) ReadAt(p []byte, off int64) (int, error) {
	if m.file == nil {
		return 0, os.ErrClosed
	}
	return m.file.ReadAt(p, off)
}

func (m *File) Path() string       { return m.path }
func (m *File) Size() int64        { return m.size }
func (m *File) ModTimeUnix() int64 { return m.modTimeUnix }

// Close unmaps the file and closes OS handles.
func (m *File) Close() error {
	var firstErr error
	if m.addr != 0 {
		if err := syscall.UnmapViewOfFile(m.addr); err != nil && firstErr == nil {
			firstErr = err
		}
		m.addr = 0
		m.Data = nil
	}
	if m.handle != 0 {
		if err := syscall.CloseHandle(m.handle); err != nil && firstErr == nil {
			firstErr = err
		}
		m.handle = 0
	}
	if m.file != nil {
		if err := m.file.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.file = nil
	}
	return firstErr
}
