//go:build !windows

package mmap

import (
	"fmt"
	"os"
	"syscall"
)

// File represents a read-only memory-mapped file backed directly by OS virtual memory.
type File struct {
	file        *os.File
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
	data, err := syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("syscall.Mmap %s: %w", path, err)
	}
	return &File{
		file:        f,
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

// Close unmaps the file and closes the descriptor.
func (m *File) Close() error {
	var firstErr error
	if m.Data != nil {
		if err := syscall.Munmap(m.Data); err != nil && firstErr == nil {
			firstErr = err
		}
		m.Data = nil
	}
	if m.file != nil {
		if err := m.file.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.file = nil
	}
	return firstErr
}
