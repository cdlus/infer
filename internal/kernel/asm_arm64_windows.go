//go:build arm64 && windows

package kernel

import (
	"syscall"
	"unsafe"
)

var (
	modKernel32                   = syscall.NewLazyDLL("kernel32.dll")
	procIsProcessorFeaturePresent = modKernel32.NewProc("IsProcessorFeaturePresent")
	modAdvapi32                   = syscall.NewLazyDLL("advapi32.dll")
	procRegGetValueW              = modAdvapi32.NewProc("RegGetValueW")
)

const (
	pfARMNeonInstructionsAvailable     = 19
	pfARMV82DPInstructionsAvailable    = 43 // ARMv8.2 DotProd (SDOT / UDOT)
	pfARMV82I8MMInstructionsAvailable  = 66 // ARMv8.6 Int8 Matrix Multiply (SMMLA / USMMLA / USDOT)
	pfARMV82FP16InstructionsAvailable  = 67 // ARMv8.2 FP16 NEON arithmetic (FEAT_FP16)
	pfARMV86BF16InstructionsAvailable  = 68 // ARMv8.6 BFloat16 (BFDOT / BFMMLA / BFCVTN)
	hkeyLocalMachine                   = uintptr(0x80000002)
	rrfRTRegQword                      = uintptr(0x00000040)
)

func readWinCPRegU64(valName string) (uint64, bool) {
	if procRegGetValueW.Find() != nil {
		return 0, false
	}
	subKey, err := syscall.UTF16PtrFromString(`HARDWARE\DESCRIPTION\System\CentralProcessor\0`)
	if err != nil {
		return 0, false
	}
	name, err := syscall.UTF16PtrFromString(valName)
	if err != nil {
		return 0, false
	}
	var out uint64
	cb := uint32(8)
	r, _, _ := procRegGetValueW.Call(
		hkeyLocalMachine,
		uintptr(unsafe.Pointer(subKey)),
		uintptr(unsafe.Pointer(name)),
		rrfRTRegQword,
		0,
		uintptr(unsafe.Pointer(&out)),
		uintptr(unsafe.Pointer(&cb)),
	)
	return out, r == 0 && cb == 8
}

func detectARM64Features() (hasNEON, hasDP, hasI8MM, hasBF16, hasFP16, hasFHM, hasFCMA bool) {
	hasNEON = true // Mandatory on AArch64
	if procIsProcessorFeaturePresent.Find() == nil {
		r, _, _ := procIsProcessorFeaturePresent.Call(uintptr(pfARMV82DPInstructionsAvailable))
		hasDP = r != 0
		r2, _, _ := procIsProcessorFeaturePresent.Call(uintptr(pfARMV82I8MMInstructionsAvailable))
		hasI8MM = r2 != 0
		r3, _, _ := procIsProcessorFeaturePresent.Call(uintptr(pfARMV82FP16InstructionsAvailable))
		hasFP16 = r3 != 0
		r4, _, _ := procIsProcessorFeaturePresent.Call(uintptr(pfARMV86BF16InstructionsAvailable))
		hasBF16 = r4 != 0
	}
	// Query exact hardware ID_AA64ISAR0_EL1 (CP 4030) and ID_AA64ISAR1_EL1 (CP 4031)
	// mirrored by Windows ARM64 kernel into HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0.
	if isar0, ok := readWinCPRegU64("CP 4030"); ok {
		if (isar0>>48)&0xF >= 1 {
			hasFHM = true
		}
		if (isar0>>44)&0xF >= 1 {
			hasDP = true
		}
	}
	if isar1, ok := readWinCPRegU64("CP 4031"); ok {
		if (isar1>>16)&0xF >= 1 {
			hasFCMA = true
		}
	}
	return hasNEON, hasDP, hasI8MM, hasBF16, hasFP16, hasFHM, hasFCMA
}
