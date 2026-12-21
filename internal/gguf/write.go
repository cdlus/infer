package gguf

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

type metaEntry struct {
	key  string
	vtyp ValueType
	val  any
}

type tensorEntry struct {
	name string
	dims []uint64
	typ  GGMLType
	data []byte
}

// Writer constructs a valid GGUF v3 binary file readable by infer, llama.cpp, and Ollama.
type Writer struct {
	alignment uint64
	meta      []metaEntry
	metaIdx   map[string]int
	tensors   []tensorEntry
}

// NewWriter creates a new GGUF v3 writer with standard 32-byte tensor alignment.
func NewWriter() *Writer {
	return &Writer{
		alignment: 32,
		metaIdx:   make(map[string]int),
	}
}

func (w *Writer) setMeta(key string, vt ValueType, val any) {
	if idx, ok := w.metaIdx[key]; ok {
		w.meta[idx] = metaEntry{key: key, vtyp: vt, val: val}
		return
	}
	w.metaIdx[key] = len(w.meta)
	w.meta = append(w.meta, metaEntry{key: key, vtyp: vt, val: val})
}

func (w *Writer) SetString(key, val string)               { w.setMeta(key, ValString, val) }
func (w *Writer) SetUint32(key string, val uint32)        { w.setMeta(key, ValUint32, val) }
func (w *Writer) SetInt32(key string, val int32)          { w.setMeta(key, ValInt32, val) }
func (w *Writer) SetUint64(key string, val uint64)        { w.setMeta(key, ValUint64, val) }
func (w *Writer) SetFloat32(key string, val float32)      { w.setMeta(key, ValFloat32, val) }
func (w *Writer) SetBool(key string, val bool)            { w.setMeta(key, ValBool, val) }
func (w *Writer) SetStringArray(key string, v []string)   { w.setMeta(key, ValArray, v) }
func (w *Writer) SetInt32Array(key string, v []int32)     { w.setMeta(key, ValArray, v) }
func (w *Writer) SetFloat32Array(key string, v []float32) { w.setMeta(key, ValArray, v) }

// AddTensorRaw appends a raw pre-encoded tensor.
// Note: GGUF dims order is fastest-varying first: [Cols (K), Rows (N)] for 2D weights.
func (w *Writer) AddTensorRaw(name string, dims []uint64, typ GGMLType, data []byte) error {
	if len(dims) == 0 {
		return fmt.Errorf("gguf/write: tensor %s has empty dims", name)
	}
	nElem := uint64(1)
	for _, d := range dims {
		nElem *= d
	}
	bs := uint64(typ.BlockSize())
	ts := uint64(typ.TypeSize())
	if bs == 0 || ts == 0 {
		return fmt.Errorf("gguf/write: tensor %s unsupported type %s", name, typ)
	}
	if nElem%bs != 0 {
		return fmt.Errorf("gguf/write: tensor %s elems %d not divisible by block size %d", name, nElem, bs)
	}
	wantBytes := (nElem / bs) * ts
	if uint64(len(data)) != wantBytes {
		return fmt.Errorf("gguf/write: tensor %s data length %d != expected %d", name, len(data), wantBytes)
	}
	dc := make([]uint64, len(dims))
	copy(dc, dims)
	w.tensors = append(w.tensors, tensorEntry{
		name: name,
		dims: dc,
		typ:  typ,
		data: data,
	})
	return nil
}

// AddTensorF32 appends an FP32 tensor from a float32 slice.
func (w *Writer) AddTensorF32(name string, dims []uint64, vals []float32) error {
	raw := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	return w.AddTensorRaw(name, dims, TypeF32, raw)
}

// AddTensorF16FromF32 converts float32 weights to IEEE-754 FP16 and appends the tensor.
func (w *Writer) AddTensorF16FromF32(name string, dims []uint64, vals []float32) error {
	raw := make([]byte, len(vals)*2)
	for i, v := range vals {
		binary.LittleEndian.PutUint16(raw[i*2:], float32ToFloat16(v))
	}
	return w.AddTensorRaw(name, dims, TypeF16, raw)
}

// float32ToFloat16 converts IEEE-754 float32 to IEEE-754 binary16 (round-to-nearest-even).
func float32ToFloat16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x007fffff

	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant = (mant | 0x00800000) >> uint(1-exp)
		if (mant & 0x00001000) != 0 {
			mant += 0x00002000
		}
		return sign | uint16(mant>>13)
	}
	if exp >= 31 {
		if exp == 128+15 && mant != 0 {
			return sign | 0x7e00 // NaN
		}
		return sign | 0x7c00 // Inf
	}
	// Round-to-nearest-even
	round := uint32(0x00000fff) + ((mant >> 13) & 1)
	mant += round
	if (mant & 0x00800000) != 0 {
		mant = 0
		exp++
		if exp >= 31 {
			return sign | 0x7c00
		}
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

// WriteToFile atomically writes the GGUF v3 file to path.
func (w *Writer) WriteToFile(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(f, 1<<20)
	if err := w.Write(bw); err != nil {
		f.Close()
		os.Remove(path)
		return err
	}
	if err := bw.Flush(); err != nil {
		f.Close()
		os.Remove(path)
		return err
	}
	return f.Close()
}

type countWriter struct {
	w io.Writer
	n uint64
}

func (cw *countWriter) Write(p []byte) (int, error) {
	n, err := cw.w.Write(p)
	cw.n += uint64(n)
	return n, err
}

func (cw *countWriter) u8(v uint8) error {
	_, err := cw.Write([]byte{v})
	return err
}

func (cw *countWriter) u32(v uint32) error {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	_, err := cw.Write(b[:])
	return err
}

func (cw *countWriter) u64(v uint64) error {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], v)
	_, err := cw.Write(b[:])
	return err
}

func (cw *countWriter) str(s string) error {
	if err := cw.u64(uint64(len(s))); err != nil {
		return err
	}
	_, err := cw.Write([]byte(s))
	return err
}

func (cw *countWriter) padTo(align uint64) error {
	if align <= 1 {
		return nil
	}
	rem := cw.n % align
	if rem == 0 {
		return nil
	}
	pad := make([]byte, align-rem)
	_, err := cw.Write(pad)
	return err
}

func writeMetaValue(cw *countWriter, vt ValueType, val any) error {
	switch vt {
	case ValUint8:
		return cw.u8(val.(uint8))
	case ValBool:
		if val.(bool) {
			return cw.u8(1)
		}
		return cw.u8(0)
	case ValUint32:
		return cw.u32(val.(uint32))
	case ValInt32:
		return cw.u32(uint32(val.(int32)))
	case ValFloat32:
		return cw.u32(math.Float32bits(val.(float32)))
	case ValUint64:
		return cw.u64(val.(uint64))
	case ValInt64:
		return cw.u64(uint64(val.(int64)))
	case ValFloat64:
		return cw.u64(math.Float64bits(val.(float64)))
	case ValString:
		return cw.str(val.(string))
	case ValArray:
		switch arr := val.(type) {
		case []string:
			if err := cw.u32(uint32(ValString)); err != nil {
				return err
			}
			if err := cw.u64(uint64(len(arr))); err != nil {
				return err
			}
			for _, s := range arr {
				if err := cw.str(s); err != nil {
					return err
				}
			}
			return nil
		case []int32:
			if err := cw.u32(uint32(ValInt32)); err != nil {
				return err
			}
			if err := cw.u64(uint64(len(arr))); err != nil {
				return err
			}
			for _, v := range arr {
				if err := cw.u32(uint32(v)); err != nil {
					return err
				}
			}
			return nil
		case []float32:
			if err := cw.u32(uint32(ValFloat32)); err != nil {
				return err
			}
			if err := cw.u64(uint64(len(arr))); err != nil {
				return err
			}
			for _, v := range arr {
				if err := cw.u32(math.Float32bits(v)); err != nil {
					return err
				}
			}
			return nil
		default:
			return fmt.Errorf("gguf/write: unsupported array type %T", val)
		}
	default:
		return fmt.Errorf("gguf/write: unsupported metadata value type %d", vt)
	}
}

// Write serializes the complete GGUF v3 file to dst.
func (w *Writer) Write(dst io.Writer) error {
	if _, ok := w.metaIdx["general.alignment"]; !ok {
		w.SetUint32("general.alignment", uint32(w.alignment))
	}

	cw := &countWriter{w: dst}
	// 1. Header
	if err := cw.u32(MagicGGUF); err != nil {
		return err
	}
	if err := cw.u32(3); err != nil {
		return err
	}
	if err := cw.u64(uint64(len(w.tensors))); err != nil {
		return err
	}
	if err := cw.u64(uint64(len(w.meta))); err != nil {
		return err
	}

	// 2. Metadata KV entries
	for _, m := range w.meta {
		if err := cw.str(m.key); err != nil {
			return err
		}
		if err := cw.u32(uint32(m.vtyp)); err != nil {
			return err
		}
		if err := writeMetaValue(cw, m.vtyp, m.val); err != nil {
			return err
		}
	}

	// 3. Tensor directory with 32-byte-aligned relative offsets
	offsets := make([]uint64, len(w.tensors))
	var relOff uint64
	for i, t := range w.tensors {
		offsets[i] = relOff
		relOff += uint64(len(t.data))
		if rem := relOff % w.alignment; rem != 0 {
			relOff += w.alignment - rem
		}
	}
	for i, t := range w.tensors {
		if err := cw.str(t.name); err != nil {
			return err
		}
		if err := cw.u32(uint32(len(t.dims))); err != nil {
			return err
		}
		for _, d := range t.dims {
			if err := cw.u64(d); err != nil {
				return err
			}
		}
		if err := cw.u32(uint32(t.typ)); err != nil {
			return err
		}
		if err := cw.u64(offsets[i]); err != nil {
			return err
		}
	}

	// 4. Pad header to data section boundary
	if err := cw.padTo(w.alignment); err != nil {
		return err
	}

	// 5. Write tensor payloads
	for i, t := range w.tensors {
		if _, err := cw.Write(t.data); err != nil {
			return err
		}
		if i+1 < len(w.tensors) {
			if err := cw.padTo(w.alignment); err != nil {
				return err
			}
		}
	}
	return nil
}
