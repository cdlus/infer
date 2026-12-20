//go:build !arm64

package kernel

func dequantU16ToF16Fast(dst, src []byte, scale float32) {
	n := len(src) / 2
	for i := 0; i < n; i++ {
		q := int32(uint32(src[i*2])|(uint32(src[i*2+1])<<8)) - 32768
		h := F32ToF16(float32(q) * scale)
		dst[i*2] = byte(h)
		dst[i*2+1] = byte(h >> 8)
	}
}

func dequantU16InterleaveToF16Fast(dst, srcEven, srcOdd []byte, scale float32, halfLen int) {
	for i := 0; i < halfLen; i++ {
		qe := int32(uint32(srcEven[i*2])|(uint32(srcEven[i*2+1])<<8)) - 32768
		qo := int32(uint32(srcOdd[i*2])|(uint32(srcOdd[i*2+1])<<8)) - 32768
		he := F32ToF16(float32(qe) * scale)
		ho := F32ToF16(float32(qo) * scale)
		dst[i*4] = byte(he)
		dst[i*4+1] = byte(he >> 8)
		dst[i*4+2] = byte(ho)
		dst[i*4+3] = byte(ho >> 8)
	}
}
