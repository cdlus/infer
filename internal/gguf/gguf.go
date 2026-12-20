package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"

	"github.com/cdlus/infer/internal/mmap"
)

const (
	MagicGGUF = 0x46554747 // "GGUF" little-endian
)

// GGMLType matches ggml_type enum values in GGUF files.
type GGMLType uint32

const (
	TypeF32  GGMLType = 0
	TypeF16  GGMLType = 1
	TypeQ4_0 GGMLType = 2
	TypeQ4_1 GGMLType = 3
	TypeQ5_0 GGMLType = 6
	TypeQ5_1 GGMLType = 7
	TypeQ8_0 GGMLType = 8
	TypeQ8_1 GGMLType = 9
	TypeQ2_K GGMLType = 10
	TypeQ3_K GGMLType = 11
	TypeQ4_K GGMLType = 12
	TypeQ5_K GGMLType = 13
	TypeQ6_K   GGMLType = 14
	TypeQ8_K   GGMLType = 15
	TypeIQ4_NL GGMLType = 20
	TypeIQ4_XS GGMLType = 23
	TypeBF16   GGMLType = 30

	// Virtual GPU-repacked 16-byte-aligned Row-SOA16 weight layouts (load-time patch, 0% accuracy loss).
	// Each row packs all 16B-aligned quant payloads first (for native 128-bit uvec4 loads),
	// followed by contiguous block scales/metadata padded to a 16-byte boundary.
	TypeQ4_0_SOA16   GGMLType = 102
	TypeQ5_0_SOA16   GGMLType = 106
	TypeQ8_0_SOA16   GGMLType = 108
	TypeQ6_K_SOA16   GGMLType = 114
	TypeIQ4_NL_SOA16 GGMLType = 120
	TypeIQ4_XS_SOA16 GGMLType = 123

	// Virtual CPU-repacked KleidiAI-style NR=4 interleaved weight layouts (load-time, 0% accuracy loss).
	// Packs 4 consecutive rows' quantization blocks into a single sequential cache-line stream
	// with pre-unpacked scales/mins for single-stream ARM64 SDOT & SMMLA 4x4 execution.
	TypeQ8_0_I4   GGMLType = 130
	TypeIQ4_NL_I4 GGMLType = 131
	TypeIQ4_XS_I4 GGMLType = 132
	TypeQ4_K_I4   GGMLType = 133
	TypeQ6_K_I4   GGMLType = 134
	TypeQ4_0_I4   GGMLType = 135
	TypeQ5_0_I4   GGMLType = 136
	TypeQ8_0_I8   GGMLType = 137 // Single-stream NR=8 interleaved Q8_0 (272B/blk: 16B fp16 d0..7 + 256B qs0..7)
)

func (t GGMLType) String() string {
	switch t {
	case TypeF32:
		return "F32"
	case TypeF16:
		return "F16"
	case TypeQ4_0:
		return "Q4_0"
	case TypeQ4_1:
		return "Q4_1"
	case TypeQ5_0:
		return "Q5_0"
	case TypeQ5_1:
		return "Q5_1"
	case TypeQ8_0:
		return "Q8_0"
	case TypeQ8_1:
		return "Q8_1"
	case TypeQ2_K:
		return "Q2_K"
	case TypeQ3_K:
		return "Q3_K"
	case TypeQ4_K:
		return "Q4_K"
	case TypeQ5_K:
		return "Q5_K"
	case TypeQ6_K:
		return "Q6_K"
	case TypeQ8_K:
		return "Q8_K"
	case TypeIQ4_NL:
		return "IQ4_NL"
	case TypeIQ4_XS:
		return "IQ4_XS"
	case TypeBF16:
		return "BF16"
	case TypeQ4_0_SOA16:
		return "Q4_0_SOA16"
	case TypeQ5_0_SOA16:
		return "Q5_0_SOA16"
	case TypeQ8_0_SOA16:
		return "Q8_0_SOA16"
	case TypeQ6_K_SOA16:
		return "Q6_K_SOA16"
	case TypeIQ4_NL_SOA16:
		return "IQ4_NL_SOA16"
	case TypeIQ4_XS_SOA16:
		return "IQ4_XS_SOA16"
	case TypeQ8_0_I4:
		return "Q8_0_I4"
	case TypeIQ4_NL_I4:
		return "IQ4_NL_I4"
	case TypeIQ4_XS_I4:
		return "IQ4_XS_I4"
	case TypeQ4_K_I4:
		return "Q4_K_I4"
	case TypeQ6_K_I4:
		return "Q6_K_I4"
	case TypeQ4_0_I4:
		return "Q4_0_I4"
	case TypeQ5_0_I4:
		return "Q5_0_I4"
	case TypeQ8_0_I8:
		return "Q8_0_I8"
	default:
		return fmt.Sprintf("GGMLType(%d)", uint32(t))
	}
}

// BlockSize returns the number of scalar weights encoded per quantization block.
func (t GGMLType) BlockSize() int {
	switch t {
	case TypeF32, TypeF16, TypeBF16:
		return 1
	case TypeQ4_0, TypeQ4_1, TypeQ5_0, TypeQ5_1, TypeQ8_0, TypeQ8_1, TypeIQ4_NL,
		TypeQ4_0_SOA16, TypeQ5_0_SOA16, TypeQ8_0_SOA16, TypeIQ4_NL_SOA16,
		TypeQ8_0_I4, TypeQ8_0_I8, TypeIQ4_NL_I4, TypeQ4_0_I4, TypeQ5_0_I4:
		return 32
	case TypeQ2_K, TypeQ3_K, TypeQ4_K, TypeQ5_K, TypeQ6_K, TypeQ8_K, TypeIQ4_XS,
		TypeQ6_K_SOA16, TypeIQ4_XS_SOA16,
		TypeIQ4_XS_I4, TypeQ4_K_I4, TypeQ6_K_I4:
		return 256
	default:
		return 0
	}
}

// TypeSize returns the byte size of one quantization block.
func (t GGMLType) TypeSize() int {
	switch t {
	case TypeF32:
		return 4
	case TypeF16, TypeBF16:
		return 2
	case TypeQ4_0:
		return 18
	case TypeQ4_1:
		return 20
	case TypeQ5_0:
		return 22
	case TypeQ5_1:
		return 24
	case TypeQ8_0:
		return 34
	case TypeQ8_1:
		return 36
	case TypeQ2_K:
		return 84
	case TypeQ3_K:
		return 110
	case TypeQ4_K:
		return 144
	case TypeQ5_K:
		return 176
	case TypeQ6_K:
		return 210
	case TypeQ8_K:
		return 292
	case TypeIQ4_NL, TypeIQ4_NL_SOA16:
		return 18
	case TypeIQ4_XS, TypeIQ4_XS_SOA16:
		return 136
	case TypeQ4_0_SOA16:
		return 18
	case TypeQ5_0_SOA16:
		return 22
	case TypeQ8_0_SOA16:
		return 34
	case TypeQ6_K_SOA16, TypeQ6_K_I4:
		return 210
	case TypeQ8_0_I4, TypeQ8_0_I8:
		return 34
	case TypeIQ4_NL_I4:
		return 18
	case TypeIQ4_XS_I4:
		return 138
	case TypeQ4_K_I4:
		return 156
	case TypeQ4_0_I4:
		return 18
	case TypeQ5_0_I4:
		return 22
	default:
		return 0
	}
}

// RowBytes returns the byte stride of a row with k elements.
func (t GGMLType) RowBytes(k int) int {
	bs := t.BlockSize()
	if bs == 0 {
		return 0
	}
	raw := (k / bs) * t.TypeSize()
	if IsSOA16(t) {
		return (raw + 15) &^ 15
	}
	return raw
}

// ValueType matches GGUF metadata value type IDs.
type ValueType uint32

const (
	ValUint8   ValueType = 0
	ValInt8    ValueType = 1
	ValUint16  ValueType = 2
	ValInt16   ValueType = 3
	ValUint32  ValueType = 4
	ValInt32   ValueType = 5
	ValFloat32 ValueType = 6
	ValBool    ValueType = 7
	ValString  ValueType = 8
	ValArray   ValueType = 9
	ValUint64  ValueType = 10
	ValInt64   ValueType = 11
	ValFloat64 ValueType = 12
)

// TensorInfo describes a tensor mapped directly inside the GGUF file.
type TensorInfo struct {
	Name   string
	Dims   []uint64 // GGUF order: Dims[0] is fastest-varying (K / columns), Dims[1] is rows (N)
	Type   GGMLType
	Offset uint64
	Data   []byte // Zero-copy view into mmap buffer
}

// NumElements returns the total number of elements in the tensor.
func (ti *TensorInfo) NumElements() int {
	if len(ti.Dims) == 0 {
		return 0
	}
	n := uint64(1)
	for _, d := range ti.Dims {
		n *= d
	}
	return int(n)
}

// Rows returns the outer matrix dimension (N) or Dims[0] for 1D vectors.
func (ti *TensorInfo) Rows() int {
	if len(ti.Dims) == 1 {
		return int(ti.Dims[0])
	}
	if len(ti.Dims) >= 2 {
		return int(ti.Dims[1])
	}
	return 0
}

// Cols returns the inner contiguous dimension (K = Dims[0]).
func (ti *TensorInfo) Cols() int {
	if len(ti.Dims) >= 1 {
		return int(ti.Dims[0])
	}
	return 0
}

// Float32Slice returns a zero-copy []float32 view for TypeF32 tensors.
func (ti *TensorInfo) Float32Slice() ([]float32, error) {
	if ti.Type != TypeF32 {
		return nil, fmt.Errorf("tensor %s is %s, not F32", ti.Name, ti.Type)
	}
	n := ti.NumElements()
	if len(ti.Data) < n*4 {
		return nil, fmt.Errorf("tensor %s data truncated (%d < %d)", ti.Name, len(ti.Data), n*4)
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&ti.Data[0])), n), nil
}

// File holds a parsed, memory-mapped GGUF model.
type File struct {
	mapped      *mmap.File
	Path        string
	FileSize    int64
	ModTimeUnix int64
	Version     uint32
	Alignment   uint64
	DataOffset  uint64
	Metadata    map[string]any
	Tensors     map[string]*TensorInfo
	TensorList  []*TensorInfo
}

// Open mmaps and parses a GGUF v2/v3 file.
func Open(path string) (*File, error) {
	m, err := mmap.Open(path)
	if err != nil {
		return nil, err
	}
	f, err := Parse(m.Data)
	if err != nil {
		m.Close()
		return nil, err
	}
	f.mapped = m
	f.Path = m.Path()
	f.FileSize = m.Size()
	f.ModTimeUnix = m.ModTimeUnix()
	return f, nil
}

// ReadSliceBypassingMmap reads bytes corresponding to a sub-slice `src` of the mapped file
// directly via OS file ReadAt into `dst` so original unrepacked tensor pages never fault
// into the process mmap Working Set. Returns true if read directly from the OS file handle.
func (f *File) ReadSliceBypassingMmap(src, dst []byte) bool {
	if f == nil || f.mapped == nil || len(src) == 0 || len(dst) < len(src) || len(f.mapped.Data) == 0 {
		return false
	}
	base := uintptr(unsafe.Pointer(&f.mapped.Data[0]))
	end := base + uintptr(len(f.mapped.Data))
	ptr := uintptr(unsafe.Pointer(&src[0]))
	if ptr < base || ptr+uintptr(len(src)) > end {
		return false
	}
	off := int64(ptr - base)
	total := 0
	for total < len(src) {
		n, err := f.mapped.ReadAt(dst[total:len(src)], off+int64(total))
		total += n
		if err != nil {
			if total == len(src) {
				return true
			}
			return false
		}
		if n == 0 {
			return false
		}
	}
	return true
}

// Close releases the underlying mmap.
func (f *File) Close() error {
	if f.mapped != nil {
		err := f.mapped.Close()
		f.mapped = nil
		return err
	}
	return nil
}

type reader struct {
	buf []byte
	pos uint64
}

func (r *reader) readBytes(n uint64) ([]byte, error) {
	if r.pos+n > uint64(len(r.buf)) {
		return nil, fmt.Errorf("gguf: unexpected EOF at offset %d (need %d bytes)", r.pos, n)
	}
	out := r.buf[r.pos : r.pos+n]
	r.pos += n
	return out, nil
}

func (r *reader) u8() (uint8, error) {
	b, err := r.readBytes(1)
	if err != nil {
		return 0, err
	}
	return b[0], nil
}

func (r *reader) u16() (uint16, error) {
	b, err := r.readBytes(2)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint16(b), nil
}

func (r *reader) u32() (uint32, error) {
	b, err := r.readBytes(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (r *reader) u64() (uint64, error) {
	b, err := r.readBytes(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

func (r *reader) str() (string, error) {
	n, err := r.u64()
	if err != nil {
		return "", err
	}
	b, err := r.readBytes(n)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func (r *reader) readValue(vt ValueType) (any, error) {
	switch vt {
	case ValUint8:
		return r.u8()
	case ValInt8:
		v, err := r.u8()
		return int8(v), err
	case ValUint16:
		return r.u16()
	case ValInt16:
		v, err := r.u16()
		return int16(v), err
	case ValUint32:
		return r.u32()
	case ValInt32:
		v, err := r.u32()
		return int32(v), err
	case ValFloat32:
		v, err := r.u32()
		return math.Float32frombits(v), err
	case ValBool:
		v, err := r.u8()
		return v != 0, err
	case ValString:
		return r.str()
	case ValUint64:
		return r.u64()
	case ValInt64:
		v, err := r.u64()
		return int64(v), err
	case ValFloat64:
		v, err := r.u64()
		return math.Float64frombits(v), err
	case ValArray:
		elemTypeRaw, err := r.u32()
		if err != nil {
			return nil, err
		}
		elemType := ValueType(elemTypeRaw)
		count, err := r.u64()
		if err != nil {
			return nil, err
		}
		switch elemType {
		case ValString:
			arr := make([]string, count)
			for i := uint64(0); i < count; i++ {
				s, err := r.str()
				if err != nil {
					return nil, err
				}
				arr[i] = s
			}
			return arr, nil
		case ValFloat32:
			arr := make([]float32, count)
			for i := uint64(0); i < count; i++ {
				v, err := r.u32()
				if err != nil {
					return nil, err
				}
				arr[i] = math.Float32frombits(v)
			}
			return arr, nil
		case ValInt32:
			arr := make([]int32, count)
			for i := uint64(0); i < count; i++ {
				v, err := r.u32()
				if err != nil {
					return nil, err
				}
				arr[i] = int32(v)
			}
			return arr, nil
		case ValUint32:
			arr := make([]uint32, count)
			for i := uint64(0); i < count; i++ {
				v, err := r.u32()
				if err != nil {
					return nil, err
				}
				arr[i] = v
			}
			return arr, nil
		default:
			arr := make([]any, count)
			for i := uint64(0); i < count; i++ {
				v, err := r.readValue(elemType)
				if err != nil {
					return nil, err
				}
				arr[i] = v
			}
			return arr, nil
		}
	default:
		return nil, fmt.Errorf("gguf: unsupported value type %d", vt)
	}
}

// Parse parses a GGUF binary slice without copying tensor payloads.
func Parse(data []byte) (*File, error) {
	r := &reader{buf: data}
	magic, err := r.u32()
	if err != nil {
		return nil, err
	}
	if magic != MagicGGUF {
		return nil, fmt.Errorf("gguf: bad magic 0x%08x (expected 0x%08x)", magic, MagicGGUF)
	}

	version, err := r.u32()
	if err != nil {
		return nil, err
	}
	if version < 2 || version > 3 {
		return nil, fmt.Errorf("gguf: unsupported version %d", version)
	}

	tensorCount, err := r.u64()
	if err != nil {
		return nil, err
	}
	kvCount, err := r.u64()
	if err != nil {
		return nil, err
	}

	meta := make(map[string]any, kvCount)
	for i := uint64(0); i < kvCount; i++ {
		key, err := r.str()
		if err != nil {
			return nil, fmt.Errorf("gguf: metadata key %d: %w", i, err)
		}
		vtRaw, err := r.u32()
		if err != nil {
			return nil, fmt.Errorf("gguf: metadata type for %s: %w", key, err)
		}
		val, err := r.readValue(ValueType(vtRaw))
		if err != nil {
			return nil, fmt.Errorf("gguf: metadata value for %s: %w", key, err)
		}
		meta[key] = val
	}

	alignment := uint64(32)
	if a, ok := meta["general.alignment"]; ok {
		switch v := a.(type) {
		case uint32:
			alignment = uint64(v)
		case uint64:
			alignment = v
		case int32:
			alignment = uint64(v)
		}
	}

	tensors := make(map[string]*TensorInfo, tensorCount)
	tensorList := make([]*TensorInfo, 0, tensorCount)

	for i := uint64(0); i < tensorCount; i++ {
		name, err := r.str()
		if err != nil {
			return nil, fmt.Errorf("gguf: tensor %d name: %w", i, err)
		}
		nDims, err := r.u32()
		if err != nil {
			return nil, fmt.Errorf("gguf: tensor %s ndims: %w", name, err)
		}
		dims := make([]uint64, nDims)
		for d := uint32(0); d < nDims; d++ {
			dim, err := r.u64()
			if err != nil {
				return nil, fmt.Errorf("gguf: tensor %s dim %d: %w", name, d, err)
			}
			dims[d] = dim
		}
		tRaw, err := r.u32()
		if err != nil {
			return nil, fmt.Errorf("gguf: tensor %s type: %w", name, err)
		}
		offset, err := r.u64()
		if err != nil {
			return nil, fmt.Errorf("gguf: tensor %s offset: %w", name, err)
		}
		ti := &TensorInfo{
			Name:   name,
			Dims:   dims,
			Type:   GGMLType(tRaw),
			Offset: offset,
		}
		tensors[name] = ti
		tensorList = append(tensorList, ti)
	}

	// Align to data section boundary.
	dataOffset := r.pos
	if rem := dataOffset % alignment; rem != 0 {
		dataOffset += alignment - rem
	}

	// Attach zero-copy data slices to every tensor.
	for _, ti := range tensorList {
		bs := ti.Type.BlockSize()
		ts := ti.Type.TypeSize()
		if bs == 0 || ts == 0 {
			return nil, fmt.Errorf("gguf: tensor %s uses unsupported ggml type %s", ti.Name, ti.Type)
		}
		nElem := ti.NumElements()
		if nElem%bs != 0 {
			return nil, fmt.Errorf("gguf: tensor %s elem count %d not divisible by block size %d", ti.Name, nElem, bs)
		}
		byteLen := uint64(nElem/bs) * uint64(ts)
		start := dataOffset + ti.Offset
		end := start + byteLen
		if end > uint64(len(data)) {
			return nil, fmt.Errorf("gguf: tensor %s out of bounds [%d:%d] > %d", ti.Name, start, end, len(data))
		}
		ti.Data = data[start:end:end]
	}

	return &File{
		Version:    version,
		Alignment:  alignment,
		DataOffset: dataOffset,
		Metadata:   meta,
		Tensors:    tensors,
		TensorList: tensorList,
	}, nil
}

// GetString returns a string metadata field if present.
func (f *File) GetString(key string) (string, bool) {
	v, ok := f.Metadata[key]
	if !ok {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

// GetInt returns an integer metadata field (coercing uint32/int32/uint64/int64).
func (f *File) GetInt(key string) (int, bool) {
	v, ok := f.Metadata[key]
	if !ok {
		return 0, false
	}
	switch x := v.(type) {
	case uint32:
		return int(x), true
	case int32:
		return int(x), true
	case uint64:
		return int(x), true
	case int64:
		return int(x), true
	case uint16:
		return int(x), true
	case int16:
		return int(x), true
	case uint8:
		return int(x), true
	case int8:
		return int(x), true
	default:
		return 0, false
	}
}

// GetFloat32 returns a float32 metadata field (coercing float64 if needed).
func (f *File) GetFloat32(key string) (float32, bool) {
	v, ok := f.Metadata[key]
	if !ok {
		return 0, false
	}
	switch x := v.(type) {
	case float32:
		return x, true
	case float64:
		return float32(x), true
	default:
		return 0, false
	}
}

// GetBool returns a bool metadata field if present.
func (f *File) GetBool(key string) (bool, bool) {
	v, ok := f.Metadata[key]
	if !ok {
		return false, false
	}
	b, ok := v.(bool)
	return b, ok
}

// GetStringArray returns a []string metadata field if present.
func (f *File) GetStringArray(key string) ([]string, bool) {
	v, ok := f.Metadata[key]
	if !ok {
		return nil, false
	}
	a, ok := v.([]string)
	return a, ok
}

// GetFloat32Array returns a []float32 metadata field if present.
func (f *File) GetFloat32Array(key string) ([]float32, bool) {
	v, ok := f.Metadata[key]
	if !ok {
		return nil, false
	}
	a, ok := v.([]float32)
	return a, ok
}

// GetInt32Array returns a []int32 metadata field if present.
func (f *File) GetInt32Array(key string) ([]int32, bool) {
	v, ok := f.Metadata[key]
	if !ok {
		return nil, false
	}
	a, ok := v.([]int32)
	return a, ok
}

// GetIntArray returns an integer array metadata field (coercing []uint32, []int32, or []any).
func (f *File) GetIntArray(key string) ([]int, bool) {
	v, ok := f.Metadata[key]
	if !ok {
		return nil, false
	}
	switch a := v.(type) {
	case []uint32:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, true
	case []int32:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, true
	case []any:
		out := make([]int, len(a))
		for i, x := range a {
			switch u := x.(type) {
			case uint32:
				out[i] = int(u)
			case int32:
				out[i] = int(u)
			case uint64:
				out[i] = int(u)
			case int64:
				out[i] = int(u)
			default:
				return nil, false
			}
		}
		return out, true
	default:
		return nil, false
	}
}

// GetBoolArray returns a []bool metadata field (coercing []bool or []any).
func (f *File) GetBoolArray(key string) ([]bool, bool) {
	v, ok := f.Metadata[key]
	if !ok {
		return nil, false
	}
	switch a := v.(type) {
	case []bool:
		return a, true
	case []any:
		out := make([]bool, len(a))
		for i, x := range a {
			b, ok := x.(bool)
			if !ok {
				return nil, false
			}
			out[i] = b
		}
		return out, true
	default:
		return nil, false
	}
}
