//go:build windows

package qnn

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"syscall"
	"unsafe"
)

// --- Raw QNN C ABI Structures (verified against Qualcomm QAIRT QnnTypes.h / QnnInterface.h) ---

type rawVersion struct{ Major, Minor, Patch uint32 }
type rawApiVersion struct{ Core, Backend rawVersion }

type rawInterfaceV2 struct {
	PropertyHasCapability         uintptr // 0
	BackendCreate                 uintptr // 1
	BackendSetConfig              uintptr // 2
	BackendGetApiVersion          uintptr // 3
	BackendGetBuildId             uintptr // 4
	BackendRegisterOpPackage      uintptr // 5
	BackendGetSupportedOperations uintptr // 6
	BackendValidateOpConfig       uintptr // 7
	BackendFree                   uintptr // 8
	ContextCreate                 uintptr // 9
	ContextSetConfig              uintptr // 10
	ContextGetBinarySize          uintptr // 11
	ContextGetBinary              uintptr // 12
	ContextCreateFromBinary       uintptr // 13
	ContextFree                   uintptr // 14
	GraphCreate                   uintptr // 15
	GraphCreateSubgraph           uintptr // 16
	GraphSetConfig                uintptr // 17
	GraphAddNode                  uintptr // 18
	GraphFinalize                 uintptr // 19
	GraphRetrieve                 uintptr // 20
	GraphExecute                  uintptr // 21
	GraphExecuteAsync             uintptr // 22
	TensorCreateContextTensor     uintptr // 23
	TensorCreateGraphTensor       uintptr // 24
	LogCreate                     uintptr // 25
	LogSetLogLevel                uintptr // 26
	LogFree                       uintptr // 27
	ProfileCreate                 uintptr // 28
	ProfileSetConfig              uintptr // 29
	ProfileGetEvents              uintptr // 30
	ProfileGetSubEvents           uintptr // 31
	ProfileGetEventData           uintptr // 32
	ProfileGetExtendedEventData   uintptr // 33
	ProfileFree                   uintptr // 34
	MemRegister                   uintptr // 35
	MemDeRegister                 uintptr // 36
	DeviceGetPlatformInfo         uintptr // 37
	DeviceFreePlatformInfo        uintptr // 38
	DeviceGetInfrastructure       uintptr // 39
	DeviceCreate                  uintptr // 40
	DeviceSetConfig               uintptr // 41
	DeviceGetInfo                 uintptr // 42
	DeviceFree                    uintptr // 43
}

type rawInterface struct {
	BackendID    uint32
	_            uint32
	ProviderName unsafe.Pointer
	ApiVersion   rawApiVersion
	V2           rawInterfaceV2
}

type rawAxisScaleOffset struct {
	Axis            int32
	NumScaleOffsets uint32
	ScaleOffset     *ScaleOffset
}

type rawBwAxisScaleOffset struct {
	Bitwidth    uint32
	Axis        int32
	NumElements uint32
	_           uint32
	Scales      *float32
	Offsets     *int32
}

type rawQuantizeParams struct {
	EncodingDefinition   uint32
	QuantizationEncoding uint32
	Union                [32]byte
}

type rawClientBuffer struct {
	Data     uintptr
	DataSize uint32
	_        uint32
}

// rawTensor matches Qnn_Tensor_t (exact 144 bytes on 64-bit Windows ARM64/x64).
type rawTensor struct {
	Version        uint32
	_              uint32
	ID             uint32
	_              uint32
	Name           *byte
	Type           uint32
	DataFormat     uint32
	DataType       uint32
	_              uint32
	QuantizeParams rawQuantizeParams
	Rank           uint32
	_              uint32
	Dimensions     *uint32
	MemType        uint32
	_              uint32
	ClientBuf      rawClientBuffer
	V2Pad          [24]byte
}

// rawParam matches Qnn_Param_t (160 bytes).
type rawParam struct {
	ParamType uint32
	_         uint32
	Name      *byte
	Union     [144]byte
}

// rawOpConfig matches Qnn_OpConfig_t (80 bytes; passed by pointer on AAPCS64/Win64).
type rawOpConfig struct {
	Version       uint32
	_             uint32
	Name          *byte
	PackageName   *byte
	TypeName      *byte
	NumOfParams   uint32
	_             uint32
	Params        *rawParam
	NumOfInputs   uint32
	_             uint32
	InputTensors  *rawTensor
	NumOfOutputs  uint32
	_             uint32
	OutputTensors *rawTensor
}

type rawGraphConfig struct {
	Option uint32
	_      uint32
	Val    uintptr
}

type rawHtpGraphCustomConfig struct {
	Option uint32
	_      uint32
	Union  [48]byte
}

type rawHtpPerfInfra struct {
	CreatePowerConfigID  uintptr
	DestroyPowerConfigID uintptr
	SetPowerConfig       uintptr
	SetMemoryConfig      uintptr
}

type rawHtpDeviceInfra struct {
	InfraType uint32
	_         uint32
	PerfInfra rawHtpPerfInfra
}

type rawDcvsV3 struct {
	ContextID               uint32
	SetDcvsEnable           uint32
	DcvsEnable              uint32
	PowerMode               uint32
	SetSleepLatency         uint32
	SleepLatency            uint32
	SetSleepDisable         uint32
	SleepDisable            uint32
	SetBusParams            uint32
	BusVoltageCornerMin     uint32
	BusVoltageCornerTarget  uint32
	BusVoltageCornerMax     uint32
	SetCoreParams           uint32
	CoreVoltageCornerMin    uint32
	CoreVoltageCornerTarget uint32
	CoreVoltageCornerMax    uint32
}

// rawPowerConfig matches QnnHtpPerfInfrastructure_PowerConfig_t (exact 68 bytes).
type rawPowerConfig struct {
	Option uint32
	Union  [64]byte
}

// rawMemShape matches Qnn_MemShape_t (24 bytes on 64-bit).
type rawMemShape struct {
	NumDim      uint32
	_           uint32
	DimSize     *uint32
	ShapeConfig *byte
}

// rawMemDescriptor matches Qnn_MemDescriptor_t (48 bytes on 64-bit).
type rawMemDescriptor struct {
	MemShape rawMemShape
	DataType uint32
	MemType  uint32 // 1=ION, 2=CUSTOM, 3=DMA_BUF
	Union    [16]byte
}

// rawMemHtpSharedBuf matches QnnHtpMem_SharedBufferConfig_t (16 bytes).
type rawMemHtpSharedBuf struct {
	FD     int32
	_      uint32
	Offset uint64
}

// rawMemHtpDescriptor matches QnnMemHtp_Descriptor_t (32 bytes).
type rawMemHtpDescriptor struct {
	Type   uint32 // 1 = QNN_HTP_MEM_SHARED_BUFFER
	_      uint32
	Size   uint64
	Config rawMemHtpSharedBuf
}

// --- Process-wide DLL & Callback Cache ---

var (
	loaderOnce    sync.Once
	loadedDLL     *syscall.LazyDLL
	loadedDLLPath string
	loadedIface   *rawInterface
	loadedErr     error
	quietLogCB    uintptr
	qnnOpPkgCstr  = cstrBytes("qti.aisw")

	rpcmemOnce  sync.Once
	rpcmemOK    bool
	rpcmemAlloc *syscall.LazyProc
	rpcmemToFD  *syscall.LazyProc
	rpcmemFree  *syscall.LazyProc
)

func initRPCMem() {
	rpcmemOnce.Do(func() {
		sysRoot := os.Getenv("SystemRoot")
		if sysRoot == "" {
			sysRoot = `C:\Windows`
		}
		var candidates []string
		repo := filepath.Join(sysRoot, "System32", "DriverStore", "FileRepository")
		if matches, err := filepath.Glob(filepath.Join(repo, "qcnspmcdm*", "libcdsprpc.dll")); err == nil {
			candidates = append(candidates, matches...)
		}
		candidates = append(candidates, "libcdsprpc.dll")
		for _, path := range candidates {
			dll := syscall.NewLazyDLL(path)
			if err := dll.Load(); err != nil {
				continue
			}
			pInit := dll.NewProc("rpcmem_init")
			pAlloc := dll.NewProc("rpcmem_alloc")
			pToFd := dll.NewProc("rpcmem_to_fd")
			pFree := dll.NewProc("rpcmem_free")
			if pInit.Find() != nil || pAlloc.Find() != nil || pToFd.Find() != nil || pFree.Find() != nil {
				continue
			}
			_, _, _ = pInit.Call()
			rpcmemAlloc = pAlloc
			rpcmemToFD = pToFd
			rpcmemFree = pFree
			rpcmemOK = true
			return
		}
	})
}

// RPCMemAvailable reports whether Qualcomm FastRPC shared memory (libcdsprpc.dll)
// is available for zero-copy NPU tensor execution.
func RPCMemAvailable() bool {
	initRPCMem()
	return rpcmemOK
}

func initDLL() {
	loaderOnce.Do(func() {
		quietLogCB = syscall.NewCallback(func(fmtPtr, level, ts, args uintptr) uintptr {
			return 0
		})
		addDriverStoreDirs()

		candidates := discoverQnnHtpDLLs()
		var lastErr error
		for _, path := range candidates {
			if path == "" {
				continue
			}
			// Add DLL's own directory to search path for companion stub/prepare DLLs
			if dir := filepath.Dir(path); dir != "" && dir != "." {
				addDLLDir(dir)
			}
			dll := syscall.NewLazyDLL(path)
			if err := dll.Load(); err != nil {
				lastErr = err
				continue
			}
			proc := dll.NewProc("QnnInterface_getProviders")
			if err := proc.Find(); err != nil {
				lastErr = err
				continue
			}
			var listPtr **rawInterface
			var num uint32
			rc, _, _ := proc.Call(uintptr(unsafe.Pointer(&listPtr)), uintptr(unsafe.Pointer(&num)))
			if rc != 0 || num == 0 || listPtr == nil {
				lastErr = &Error{Op: "QnnInterface_getProviders", Code: errCode(rc)}
				continue
			}
			iface := *listPtr
			if iface == nil || iface.V2.BackendCreate == 0 {
				lastErr = fmt.Errorf("qnn: invalid provider interface from %s", path)
				continue
			}
			loadedDLL = dll
			loadedDLLPath = path
			loadedIface = iface
			return
		}
		if lastErr == nil {
			lastErr = fmt.Errorf("qnn: QnnHtp.dll not found on this Windows host")
		}
		loadedErr = lastErr
	})
}

func addDLLDir(dir string) {
	k32 := syscall.NewLazyDLL("kernel32.dll")
	proc := k32.NewProc("AddDllDirectory")
	if proc.Find() != nil {
		return
	}
	if p, err := syscall.UTF16PtrFromString(dir); err == nil {
		_, _, _ = proc.Call(uintptr(unsafe.Pointer(p)))
	}
}

func addDriverStoreDirs() {
	sysRoot := os.Getenv("SystemRoot")
	if sysRoot == "" {
		sysRoot = `C:\Windows`
	}
	repo := filepath.Join(sysRoot, "System32", "DriverStore", "FileRepository")
	if matches, err := filepath.Glob(filepath.Join(repo, "qcnspmcdm*")); err == nil {
		for _, m := range matches {
			addDLLDir(m)
			htpDir := filepath.Join(m, "HTP")
			if st, err := os.Stat(htpDir); err == nil && st.IsDir() {
				addDLLDir(htpDir)
			}
		}
	}
	if matches, err := filepath.Glob(filepath.Join(repo, "elevocapo*")); err == nil {
		for _, m := range matches {
			addDLLDir(m)
		}
	}
	elevoc := filepath.Join(sysRoot, "System32", "ElevocInstallDriver")
	if st, err := os.Stat(elevoc); err == nil && st.IsDir() {
		addDLLDir(elevoc)
	}
}

func discoverQnnHtpDLLs() []string {
	var out []string
	if env := os.Getenv("QNN_HTP_DLL"); env != "" {
		out = append(out, env)
	}
	if sdk := os.Getenv("QNN_SDK_ROOT"); sdk != "" {
		out = append(out,
			filepath.Join(sdk, "lib", "aarch64-windows-msvc", "QnnHtp.dll"),
			filepath.Join(sdk, "lib", "arm64x-windows-msvc", "QnnHtp.dll"),
			filepath.Join(sdk, "lib", "x86_64-windows-msvc", "QnnHtp.dll"),
		)
	}
	sysRoot := os.Getenv("SystemRoot")
	if sysRoot == "" {
		sysRoot = `C:\Windows`
	}
	// Standard Qualcomm / OEM Snapdragon X Elite Windows ARM64 locations
	direct := filepath.Join(sysRoot, "System32", "ElevocInstallDriver", "QnnHtp.dll")
	if _, err := os.Stat(direct); err == nil {
		out = append(out, direct)
	}
	repo := filepath.Join(sysRoot, "System32", "DriverStore", "FileRepository")
	for _, pat := range []string{
		filepath.Join(repo, "qcnspmcdm*", "HTP", "QnnHtp.dll"),
		filepath.Join(repo, "qcnspmcdm*", "QnnHtp.dll"),
		filepath.Join(repo, "elevocapo*", "QnnHtp.dll"),
	} {
		if matches, err := filepath.Glob(pat); err == nil {
			out = append(out, matches...)
		}
	}
	out = append(out, "QnnHtp.dll")
	return out
}

func cstrBytes(s string) []byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return b
}

func readCStr(p unsafe.Pointer) string {
	if p == nil {
		return ""
	}
	var b []byte
	for i := uintptr(0); i < 512; i++ {
		c := *(*byte)(unsafe.Add(p, i))
		if c == 0 {
			break
		}
		b = append(b, c)
	}
	return string(b)
}

func errCode(r uintptr) uint16 { return uint16(r & 0xFFFF) }

// Available reports whether a Qualcomm Hexagon NPU with QNN HTP is accessible on this host.
func Available() bool {
	initDLL()
	return loadedIface != nil
}

// Session represents an open QNN HTP backend + Hexagon NPU device + power vote.
type Session struct {
	iface   *rawInterface
	logger  uintptr
	backend uintptr
	device  uintptr
	perf    *rawHtpPerfInfra
	powerID uint32
	info    PlatformInfo
	power   PowerMode
	mu      sync.Mutex
	closed  bool
}

// Open initializes the Qualcomm QNN HTP backend, opens the Hexagon NPU device,
// queries on-chip platform info (VTCM, Hexagon arch, DLBC, SignedPD), and sets
// the requested power mode.
func Open(mode PowerMode) (*Session, error) {
	initDLL()
	if loadedErr != nil {
		return nil, loadedErr
	}
	if mode == "" {
		mode = PowerBurst
	}
	iface := loadedIface
	s := &Session{
		iface: iface,
		power: mode,
	}

	// 1. Quiet logger (QNN_LOG_LEVEL_ERROR=1 with no-op callback)
	if iface.V2.LogCreate != 0 {
		var logger uintptr
		rc, _, _ := syscall.SyscallN(iface.V2.LogCreate, quietLogCB, 1, uintptr(unsafe.Pointer(&logger)))
		if rc == 0 {
			s.logger = logger
		}
	}

	// 2. BackendCreate
	rc, _, _ := syscall.SyscallN(iface.V2.BackendCreate, s.logger, 0, uintptr(unsafe.Pointer(&s.backend)))
	if rc != 0 {
		s.Close()
		return nil, &Error{Op: "BackendCreate", Code: errCode(rc)}
	}

	// 3. Collect PlatformInfo
	s.info = PlatformInfo{
		ProviderName: readCStr(iface.ProviderName),
		DLLPath:      loadedDLLPath,
		CoreAPI:      fmt.Sprintf("%d.%d.%d", iface.ApiVersion.Core.Major, iface.ApiVersion.Core.Minor, iface.ApiVersion.Core.Patch),
		BackendAPI:   fmt.Sprintf("%d.%d.%d", iface.ApiVersion.Backend.Major, iface.ApiVersion.Backend.Minor, iface.ApiVersion.Backend.Patch),
	}
	if iface.V2.BackendGetBuildId != 0 {
		var buildPtr unsafe.Pointer
		if rc, _, _ := syscall.SyscallN(iface.V2.BackendGetBuildId, uintptr(unsafe.Pointer(&buildPtr))); rc == 0 {
			s.info.BuildID = readCStr(buildPtr)
		}
	}
	if iface.V2.DeviceGetPlatformInfo != 0 {
		var platPtr unsafe.Pointer
		if rc, _, _ := syscall.SyscallN(iface.V2.DeviceGetPlatformInfo, s.logger, uintptr(unsafe.Pointer(&platPtr))); rc == 0 && platPtr != nil {
			numDevs := *(*uint32)(unsafe.Add(platPtr, 8))
			hwDevsPtr := *(*unsafe.Pointer)(unsafe.Add(platPtr, 16))
			if numDevs > 0 && hwDevsPtr != nil {
				s.info.NumCores = *(*uint32)(unsafe.Add(hwDevsPtr, 16))
				extPtr := *(*unsafe.Pointer)(unsafe.Add(hwDevsPtr, 32))
				if extPtr != nil {
					s.info.VTCMSizeMB = *(*uint64)(unsafe.Add(extPtr, 8))
					s.info.SoCModel = *(*uint32)(unsafe.Add(extPtr, 16))
					s.info.SignedPD = *(*uint8)(unsafe.Add(extPtr, 20)) != 0
					s.info.DLBC = *(*uint8)(unsafe.Add(extPtr, 21)) != 0
					s.info.HexagonArch = *(*uint32)(unsafe.Add(extPtr, 24))
				}
			}
			if iface.V2.DeviceFreePlatformInfo != 0 {
				_, _, _ = syscall.SyscallN(iface.V2.DeviceFreePlatformInfo, s.logger, uintptr(platPtr))
			}
		}
	}

	// 4. DeviceCreate
	if iface.V2.DeviceCreate != 0 {
		rc, _, _ = syscall.SyscallN(iface.V2.DeviceCreate, s.logger, 0, uintptr(unsafe.Pointer(&s.device)))
		if rc != 0 {
			s.Close()
			return nil, &Error{Op: "DeviceCreate", Code: errCode(rc)}
		}
	}

	// 5. PerfInfrastructure & Power Mode Vote
	if iface.V2.DeviceGetInfrastructure != 0 {
		var devInfra *rawHtpDeviceInfra
		if rc, _, _ := syscall.SyscallN(iface.V2.DeviceGetInfrastructure, uintptr(unsafe.Pointer(&devInfra))); rc == 0 && devInfra != nil {
			if devInfra.PerfInfra.CreatePowerConfigID != 0 && devInfra.PerfInfra.SetPowerConfig != 0 {
				s.perf = &devInfra.PerfInfra
				var pid uint32
				if rc, _, _ := syscall.SyscallN(s.perf.CreatePowerConfigID, 0, 0, uintptr(unsafe.Pointer(&pid))); rc == 0 {
					s.powerID = pid
					_ = s.SetPowerMode(mode)
				}
			}
		}
	}

	return s, nil
}

// PlatformInfo returns the discovered Hexagon NPU platform info.
func (s *Session) PlatformInfo() PlatformInfo { return s.info }

// PowerMode returns the active power mode.
func (s *Session) PowerMode() PowerMode { return s.power }

// SetPowerMode votes Hexagon HTP DCVS voltage corners and FastRPC polling behavior.
func (s *Session) SetPowerMode(mode PowerMode) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return fmt.Errorf("qnn: session closed")
	}
	s.power = mode
	if s.perf == nil || s.powerID == 0 {
		return nil
	}
	var dcvs, rpcPoll, rpcLat, hmxTo rawPowerConfig
	dcvs.Option = 1    // DCVS_V3
	rpcLat.Option = 2  // RPC_CONTROL_LATENCY
	rpcPoll.Option = 3 // RPC_POLLING_TIME
	hmxTo.Option = 4   // HMX_TIMEOUT_INTERVAL_US

	v := rawDcvsV3{
		ContextID:       s.powerID,
		SetDcvsEnable:   1,
		SetSleepLatency: 1,
		SetSleepDisable: 1,
		SetBusParams:    1,
		SetCoreParams:   1,
	}
	switch mode {
	case PowerBurst:
		v.DcvsEnable = 0
		v.PowerMode = 0x10 // PERFORMANCE_MODE
		v.SleepLatency = 40
		v.SleepDisable = 1
		v.BusVoltageCornerMin = 0x80    // TURBO
		v.BusVoltageCornerTarget = 0x90 // TURBO_PLUS
		v.BusVoltageCornerMax = 0xA0    // MAX
		v.CoreVoltageCornerMin = 0x80
		v.CoreVoltageCornerTarget = 0x90
		v.CoreVoltageCornerMax = 0xA0
		*(*uint32)(unsafe.Pointer(&rpcPoll.Union[0])) = 9999
		*(*uint32)(unsafe.Pointer(&rpcLat.Union[0])) = 100
		*(*uint32)(unsafe.Pointer(&hmxTo.Union[0])) = 1000000
	case PowerBalanced:
		v.DcvsEnable = 1
		v.PowerMode = 0x1 // ADJUST_UP_DOWN
		v.SleepLatency = 1000
		v.SleepDisable = 0
		v.BusVoltageCornerMin = 0x40
		v.BusVoltageCornerTarget = 0x60 // NOM
		v.BusVoltageCornerMax = 0x80
		v.CoreVoltageCornerMin = 0x40
		v.CoreVoltageCornerTarget = 0x60
		v.CoreVoltageCornerMax = 0x80
		*(*uint32)(unsafe.Pointer(&rpcPoll.Union[0])) = 1000
		*(*uint32)(unsafe.Pointer(&rpcLat.Union[0])) = 1000
		*(*uint32)(unsafe.Pointer(&hmxTo.Union[0])) = 50000
	case PowerSaver:
		v.DcvsEnable = 1
		v.PowerMode = 0x4 // POWER_SAVER_MODE
		v.SleepLatency = 2000
		v.SleepDisable = 0
		v.BusVoltageCornerMin = 0x30    // SVS2
		v.BusVoltageCornerTarget = 0x40 // SVS
		v.BusVoltageCornerMax = 0x40    // SVS
		v.CoreVoltageCornerMin = 0x30
		v.CoreVoltageCornerTarget = 0x40
		v.CoreVoltageCornerMax = 0x40
		*(*uint32)(unsafe.Pointer(&rpcPoll.Union[0])) = 0
		*(*uint32)(unsafe.Pointer(&rpcLat.Union[0])) = 2000
		*(*uint32)(unsafe.Pointer(&hmxTo.Union[0])) = 10000
	default:
		return fmt.Errorf("qnn: unknown power mode %q", mode)
	}
	*(*rawDcvsV3)(unsafe.Pointer(&dcvs.Union[0])) = v
	cfgs := [5]uintptr{
		uintptr(unsafe.Pointer(&dcvs)),
		uintptr(unsafe.Pointer(&rpcPoll)),
		uintptr(unsafe.Pointer(&rpcLat)),
		uintptr(unsafe.Pointer(&hmxTo)),
		0,
	}
	rc, _, _ := syscall.SyscallN(s.perf.SetPowerConfig, uintptr(s.powerID), uintptr(unsafe.Pointer(&cfgs[0])))
	runtime.KeepAlive(dcvs)
	runtime.KeepAlive(rpcPoll)
	runtime.KeepAlive(rpcLat)
	runtime.KeepAlive(hmxTo)
	runtime.KeepAlive(cfgs)
	if rc != 0 {
		return &Error{Op: "SetPowerConfig", Code: errCode(rc)}
	}
	return nil
}

// Close releases power votes, device, backend, and logger handles cleanly.
func (s *Session) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.closed = true
	if s.perf != nil && s.powerID != 0 && s.perf.DestroyPowerConfigID != 0 {
		_, _, _ = syscall.SyscallN(s.perf.DestroyPowerConfigID, uintptr(s.powerID))
		s.powerID = 0
	}
	if s.device != 0 && s.iface.V2.DeviceFree != 0 {
		_, _, _ = syscall.SyscallN(s.iface.V2.DeviceFree, s.device)
		s.device = 0
	}
	if s.backend != 0 && s.iface.V2.BackendFree != 0 {
		_, _, _ = syscall.SyscallN(s.iface.V2.BackendFree, s.backend)
		s.backend = 0
	}
	if s.logger != 0 && s.iface.V2.LogFree != 0 {
		_, _, _ = syscall.SyscallN(s.iface.V2.LogFree, s.logger)
		s.logger = 0
	}
}

// --- QNN Context ---

// Context holds one or more QNN graphs on the Hexagon NPU and supports binary serialization.
type Context struct {
	sess   *Session
	handle uintptr
	mu     sync.Mutex
	plans  []*ExecPlan
	closed bool
}

// NewContext creates an empty QNN context ready for building graphs.
func (s *Session) NewContext() (*Context, error) {
	var ctx uintptr
	rc, _, _ := syscall.SyscallN(s.iface.V2.ContextCreate, s.backend, s.device, 0, uintptr(unsafe.Pointer(&ctx)))
	if rc != 0 {
		return nil, &Error{Op: "ContextCreate", Code: errCode(rc)}
	}
	return &Context{sess: s, handle: ctx}, nil
}

// LoadContextBinary deserializes a previously finalized QNN context binary directly onto the NPU.
func (s *Session) LoadContextBinary(bin []byte) (*Context, error) {
	if len(bin) == 0 {
		return nil, fmt.Errorf("qnn: empty context binary")
	}
	var ctx uintptr
	rc, _, _ := syscall.SyscallN(s.iface.V2.ContextCreateFromBinary,
		s.backend, s.device, 0,
		uintptr(unsafe.Pointer(&bin[0])), uintptr(len(bin)),
		uintptr(unsafe.Pointer(&ctx)), 0)
	runtime.KeepAlive(bin)
	if rc != 0 {
		return nil, &Error{Op: "ContextCreateFromBinary", Code: errCode(rc)}
	}
	return &Context{sess: s, handle: ctx}, nil
}

// GetBinary serializes all finalized graphs in this context into a portable HTP cache binary.
func (c *Context) GetBinary() ([]byte, error) {
	if c.closed || c.handle == 0 {
		return nil, fmt.Errorf("qnn: context closed")
	}
	var sz uint64
	rc, _, _ := syscall.SyscallN(c.sess.iface.V2.ContextGetBinarySize, c.handle, uintptr(unsafe.Pointer(&sz)))
	if rc != 0 {
		return nil, &Error{Op: "ContextGetBinarySize", Code: errCode(rc)}
	}
	if sz == 0 {
		return nil, fmt.Errorf("qnn: context binary size is 0")
	}
	buf := make([]byte, sz)
	var written uint64
	rc, _, _ = syscall.SyscallN(c.sess.iface.V2.ContextGetBinary,
		c.handle, uintptr(unsafe.Pointer(&buf[0])), uintptr(sz), uintptr(unsafe.Pointer(&written)))
	if rc != 0 {
		return nil, &Error{Op: "ContextGetBinary", Code: errCode(rc)}
	}
	return buf[:written], nil
}

// RetrieveGraph fetches a named graph handle from a deserialized context binary.
func (c *Context) RetrieveGraph(name string) (*Graph, error) {
	if c.closed || c.handle == 0 {
		return nil, fmt.Errorf("qnn: context closed")
	}
	nb := cstrBytes(name)
	var gh uintptr
	rc, _, _ := syscall.SyscallN(c.sess.iface.V2.GraphRetrieve, c.handle, uintptr(unsafe.Pointer(&nb[0])), uintptr(unsafe.Pointer(&gh)))
	runtime.KeepAlive(nb)
	if rc != 0 {
		return nil, &Error{Op: "GraphRetrieve(" + name + ")", Code: errCode(rc)}
	}
	return &Graph{ctx: c, name: name, handle: gh, finalized: true}, nil
}

// Close frees any registered zero-copy memory handles, the QNN context, and all graphs belonging to it.
func (c *Context) Close() {
	c.mu.Lock()
	if c.closed || c.handle == 0 {
		c.mu.Unlock()
		return
	}
	plans := c.plans
	c.plans = nil
	c.mu.Unlock()

	// Deregister all QnnMem handles and free rpcmem BEFORE QnnContext_free!
	for _, p := range plans {
		p.Close()
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.handle == 0 {
		return
	}
	c.closed = true
	_, _, _ = syscall.SyscallN(c.sess.iface.V2.ContextFree, c.handle, 0)
	c.handle = 0
}

// --- QNN Graph & Tensor ---

// Tensor is a handle to a registered QNN graph tensor.
type Tensor struct {
	meta TensorMeta
	raw  rawTensor
}

// Meta returns the serializable metadata (including backend-assigned ID) for this tensor.
func (t Tensor) Meta() TensorMeta { return t.meta }

// Graph represents a QNN HTP computation graph inside a Context.
type Graph struct {
	ctx       *Context
	name      string
	handle    uintptr
	finalized bool
	nextID    int
}

// NewGraph creates a new QNN HTP graph configured with precision, VTCM, and optimization level.
func (c *Context) NewGraph(name string, cfg GraphConfig) (*Graph, error) {
	if c.closed || c.handle == 0 {
		return nil, fmt.Errorf("qnn: context closed")
	}
	if cfg.OptLevel <= 0 {
		cfg.OptLevel = 2.0
	}
	vtcm := cfg.VTCMSizeMB
	if vtcm == 0 {
		vtcm = uint32(c.sess.info.VTCMSizeMB)
		if vtcm == 0 {
			vtcm = 8
		}
	}

	var customCfgs [10]rawHtpGraphCustomConfig
	var graphCfgs [10]rawGraphConfig
	var cfgPtrs [11]uintptr
	idx := 0

	addCustom := func(c rawHtpGraphCustomConfig) {
		customCfgs[idx] = c
		graphCfgs[idx] = rawGraphConfig{Option: 0, Val: uintptr(unsafe.Pointer(&customCfgs[idx]))}
		cfgPtrs[idx] = uintptr(unsafe.Pointer(&graphCfgs[idx]))
		idx++
	}

	// 1. Finalize optimization level (opt=3)
	var optCfg rawHtpGraphCustomConfig
	optCfg.Option = 1 // OPTIMIZATION
	*(*uint32)(unsafe.Pointer(&optCfg.Union[0])) = 3 // FINALIZE_OPTIMIZATION_FLAG
	*(*float32)(unsafe.Pointer(&optCfg.Union[4])) = cfg.OptLevel
	addCustom(optCfg)

	// 2. VTCM budget (cfg=3)
	var vtcmCfg rawHtpGraphCustomConfig
	vtcmCfg.Option = 3 // VTCM_SIZE_IN_MB
	*(*uint32)(unsafe.Pointer(&vtcmCfg.Union[0])) = vtcm
	addCustom(vtcmCfg)

	// 3. Precision (cfg=2)
	if cfg.Precision == PrecisionFloat16 {
		var precCfg rawHtpGraphCustomConfig
		precCfg.Option = 2 // PRECISION
		*(*uint32)(unsafe.Pointer(&precCfg.Union[0])) = cfg.Precision
		addCustom(precCfg)
	}

	// 4. Optional empirically verified HTP v73 graph optimizations
	if cfg.EnableDLBC && c.sess.info.DLBC {
		var dlbcCfg rawHtpGraphCustomConfig
		dlbcCfg.Option = 1 // OPTIMIZATION
		*(*uint32)(unsafe.Pointer(&dlbcCfg.Union[0])) = 4 // ENABLE_DLBC
		*(*float32)(unsafe.Pointer(&dlbcCfg.Union[4])) = 1.0
		addCustom(dlbcCfg)
	}
	if cfg.NumHVXThreads > 0 {
		var hvxCfg rawHtpGraphCustomConfig
		hvxCfg.Option = 6 // NUM_HVX_THREADS
		*(*uint64)(unsafe.Pointer(&hvxCfg.Union[0])) = uint64(cfg.NumHVXThreads)
		addCustom(hvxCfg)
	}
	if cfg.WeightsPacking {
		var wpCfg rawHtpGraphCustomConfig
		wpCfg.Option = 12 // WEIGHTS_PACKING
		wpCfg.Union[0] = 1
		addCustom(wpCfg)
	}
	if cfg.AssumeSameQuant {
		var sqCfg rawHtpGraphCustomConfig
		sqCfg.Option = 13 // ASSUME_SAME_QUANT
		sqCfg.Union[0] = 1
		addCustom(sqCfg)
	}
	if cfg.ShareIOBuffer {
		var ioCfg rawHtpGraphCustomConfig
		ioCfg.Option = 14 // SHARE_IO_BUFFER
		ioCfg.Union[0] = 1
		addCustom(ioCfg)
	}
	if cfg.AdvancedActFusion {
		var afCfg rawHtpGraphCustomConfig
		afCfg.Option = 15 // ADVANCED_ACTIVATION_FUSION
		afCfg.Union[0] = 1
		addCustom(afCfg)
	}
	cfgPtrs[idx] = 0

	nb := cstrBytes(name)
	var gh uintptr
	rc, _, _ := syscall.SyscallN(c.sess.iface.V2.GraphCreate,
		c.handle, uintptr(unsafe.Pointer(&nb[0])), uintptr(unsafe.Pointer(&cfgPtrs[0])), uintptr(unsafe.Pointer(&gh)))
	runtime.KeepAlive(nb)
	runtime.KeepAlive(customCfgs)
	runtime.KeepAlive(graphCfgs)
	runtime.KeepAlive(cfgPtrs)
	if rc != 0 {
		return nil, &Error{Op: "GraphCreate(" + name + ")", Code: errCode(rc)}
	}
	return &Graph{ctx: c, name: name, handle: gh}, nil
}

func fillRawQuant(qp QuantParams) rawQuantizeParams {
	switch qp.Encoding {
	case QuantScaleOffset:
		r := rawQuantizeParams{EncodingDefinition: DefDefined, QuantizationEncoding: QuantScaleOffset}
		*(*ScaleOffset)(unsafe.Pointer(&r.Union[0])) = ScaleOffset{Scale: qp.Scale, Offset: qp.Offset}
		return r
	case QuantAxisScaleOffset:
		r := rawQuantizeParams{EncodingDefinition: DefDefined, QuantizationEncoding: QuantAxisScaleOffset}
		var ptr *ScaleOffset
		if len(qp.AxisScales) > 0 {
			ptr = &qp.AxisScales[0]
		}
		*(*rawAxisScaleOffset)(unsafe.Pointer(&r.Union[0])) = rawAxisScaleOffset{
			Axis:            qp.Axis,
			NumScaleOffsets: uint32(len(qp.AxisScales)),
			ScaleOffset:     ptr,
		}
		return r
	case QuantBwAxisScaleOffset:
		r := rawQuantizeParams{EncodingDefinition: DefDefined, QuantizationEncoding: QuantBwAxisScaleOffset}
		var sp *float32
		var op *int32
		if len(qp.BwScales) > 0 {
			sp = &qp.BwScales[0]
		}
		if len(qp.BwOffsets) > 0 {
			op = &qp.BwOffsets[0]
		}
		*(*rawBwAxisScaleOffset)(unsafe.Pointer(&r.Union[0])) = rawBwAxisScaleOffset{
			Bitwidth:    qp.Bitwidth,
			Axis:        qp.Axis,
			NumElements: uint32(len(qp.BwScales)),
			Scales:      sp,
			Offsets:     op,
		}
		return r
	default:
		return rawQuantizeParams{EncodingDefinition: DefUndefined, QuantizationEncoding: QuantUndefined}
	}
}

// AddTensor registers a QNN tensor in this graph. For TensorStatic tensors,
// staticData is copied by the QNN backend during this call and may be freed immediately after.
func (g *Graph) AddTensor(name string, ttype uint32, dtype uint32, qp QuantParams, dims []uint32, staticData []byte) (Tensor, error) {
	if g.finalized {
		return Tensor{}, fmt.Errorf("qnn: cannot add tensor to finalized graph %q", g.name)
	}
	nb := cstrBytes(name)
	dCopy := make([]uint32, len(dims))
	copy(dCopy, dims)
	var dimPtr *uint32
	if len(dCopy) > 0 {
		dimPtr = &dCopy[0]
	}
	rt := rawTensor{
		Version:        1,
		Name:           &nb[0],
		Type:           ttype,
		DataFormat:     0, // FLAT_BUFFER
		DataType:       dtype,
		QuantizeParams: fillRawQuant(qp),
		Rank:           uint32(len(dCopy)),
		Dimensions:     dimPtr,
		MemType:        0, // RAW
	}
	if len(staticData) > 0 {
		rt.ClientBuf = rawClientBuffer{
			Data:     uintptr(unsafe.Pointer(&staticData[0])),
			DataSize: uint32(len(staticData)),
		}
	}
	rc, _, _ := syscall.SyscallN(g.ctx.sess.iface.V2.TensorCreateGraphTensor, g.handle, uintptr(unsafe.Pointer(&rt)))
	runtime.KeepAlive(nb)
	runtime.KeepAlive(dCopy)
	runtime.KeepAlive(qp.AxisScales)
	runtime.KeepAlive(qp.BwScales)
	runtime.KeepAlive(qp.BwOffsets)
	runtime.KeepAlive(staticData)
	if rc != 0 {
		return Tensor{}, &Error{Op: "TensorCreateGraphTensor(" + name + ")", Code: errCode(rc)}
	}
	// Clear temporary pointers in cached rawTensor — subsequent references use rt.ID!
	rt.Name = nil
	rt.Dimensions = nil
	rt.ClientBuf = rawClientBuffer{}

	meta := TensorMeta{
		ID:       rt.ID,
		Name:     name,
		Type:     ttype,
		DataType: dtype,
		Dims:     dCopy,
		QuantEnc: qp.Encoding,
	}
	if qp.Encoding == QuantScaleOffset {
		meta.Scale = qp.Scale
		meta.Offset = qp.Offset
	}
	return Tensor{meta: meta, raw: rt}, nil
}

// AddNode adds a QNN qti.aisw operation node to this graph.
// Tensor parameters in params are automatically registered as STATIC graph tensors.
func (g *Graph) AddNode(name string, opType string, params []ParamDesc, inputs []Tensor, outputs []Tensor) error {
	if g.finalized {
		return fmt.Errorf("qnn: cannot add node to finalized graph %q", g.name)
	}
	nameB := cstrBytes(name)
	typeB := cstrBytes(opType)

	var rawIns []rawTensor
	if len(inputs) > 0 {
		rawIns = make([]rawTensor, len(inputs))
		for i, t := range inputs {
			rawIns[i] = t.raw
		}
	}
	var rawOuts []rawTensor
	if len(outputs) > 0 {
		rawOuts = make([]rawTensor, len(outputs))
		for i, t := range outputs {
			rawOuts[i] = t.raw
		}
	}

	var rawParams []rawParam
	var paramNames [][]byte
	if len(params) > 0 {
		rawParams = make([]rawParam, len(params))
		paramNames = make([][]byte, len(params))
		for i, p := range params {
			pn := cstrBytes(p.Name)
			paramNames[i] = pn
			rawParams[i].Name = &pn[0]
			if p.IsTensor {
				rawParams[i].ParamType = 1 // TENSOR
				buf := make([]byte, len(p.TensorU32)*4)
				for j, v := range p.TensorU32 {
					*(*uint32)(unsafe.Pointer(&buf[j*4])) = v
				}
				g.nextID++
				ptName := fmt.Sprintf("__p_%s_%d", name, g.nextID)
				pt, err := g.AddTensor(ptName, TensorStatic, DataTypeUint32, QuantNone(), p.TensorDims, buf)
				if err != nil {
					return err
				}
				*(*rawTensor)(unsafe.Pointer(&rawParams[i].Union[0])) = pt.raw
			} else {
				rawParams[i].ParamType = 0 // SCALAR
				*(*uint32)(unsafe.Pointer(&rawParams[i].Union[0])) = p.ScalarType
				switch p.ScalarType {
				case DataTypeBool8:
					if p.BoolVal {
						*(*uint8)(unsafe.Pointer(&rawParams[i].Union[8])) = 1
					}
				case DataTypeUint32:
					*(*uint32)(unsafe.Pointer(&rawParams[i].Union[8])) = p.U32Val
				case DataTypeFloat32:
					*(*float32)(unsafe.Pointer(&rawParams[i].Union[8])) = p.F32Val
				}
			}
		}
	}

	op := rawOpConfig{
		Version:      1,
		Name:         &nameB[0],
		PackageName:  &qnnOpPkgCstr[0],
		TypeName:     &typeB[0],
		NumOfParams:  uint32(len(rawParams)),
		NumOfInputs:  uint32(len(rawIns)),
		NumOfOutputs: uint32(len(rawOuts)),
	}
	if len(rawParams) > 0 {
		op.Params = &rawParams[0]
	}
	if len(rawIns) > 0 {
		op.InputTensors = &rawIns[0]
	}
	if len(rawOuts) > 0 {
		op.OutputTensors = &rawOuts[0]
	}

	rc, _, _ := syscall.SyscallN(g.ctx.sess.iface.V2.GraphAddNode, g.handle, uintptr(unsafe.Pointer(&op)))
	runtime.KeepAlive(nameB)
	runtime.KeepAlive(typeB)
	runtime.KeepAlive(rawParams)
	runtime.KeepAlive(paramNames)
	runtime.KeepAlive(rawIns)
	runtime.KeepAlive(rawOuts)
	runtime.KeepAlive(op)
	if rc != 0 {
		return &Error{Op: "GraphAddNode(" + opType + ":" + name + ")", Code: errCode(rc)}
	}
	return nil
}

// Finalize compiles, optimizes, VTCM-allocates, and prepares the graph for Hexagon NPU execution.
func (g *Graph) Finalize() error {
	if g.finalized {
		return nil
	}
	rc, _, _ := syscall.SyscallN(g.ctx.sess.iface.V2.GraphFinalize, g.handle, 0, 0)
	if rc != 0 {
		return &Error{Op: "GraphFinalize(" + g.name + ")", Code: errCode(rc)}
	}
	g.finalized = true
	return nil
}

// --- Zero-Allocation Execution Plan ---

// ExecPlan binds preallocated QNN input/output tensor descriptors and backing buffers
// so repeated GraphExecute calls on the Hexagon NPU perform strictly 0 Go heap allocations.
type ExecPlan struct {
	graph      *Graph
	execFn     uintptr
	inputs     []rawTensor
	outputs    []rawTensor
	inDims     [][]uint32
	outDims    [][]uint32
	inBufs     [][]byte
	outBufs    [][]byte
	inMetas    []TensorMeta
	outMetas   []TensorMeta

	// Optional zero-copy FastRPC shared memory backing (QNN_TENSORMEMTYPE_MEMHANDLE)
	zcMu       sync.Mutex
	zcBase     unsafe.Pointer
	zcBaseRaw  uintptr
	zcHandles  []uintptr
	zeroCopy   bool
}

// NewExecPlan builds a zero-allocation execution plan from tensor metadata (works for
// both freshly finalized graphs and graphs retrieved from a cached context binary!).
func NewExecPlan(g *Graph, inMetas []TensorMeta, outMetas []TensorMeta) *ExecPlan {
	p := &ExecPlan{
		graph:    g,
		execFn:   g.ctx.sess.iface.V2.GraphExecute,
		inputs:   make([]rawTensor, len(inMetas)),
		outputs:  make([]rawTensor, len(outMetas)),
		inDims:   make([][]uint32, len(inMetas)),
		outDims:  make([][]uint32, len(outMetas)),
		inBufs:   make([][]byte, len(inMetas)),
		outBufs:  make([][]byte, len(outMetas)),
		inMetas:  append([]TensorMeta(nil), inMetas...),
		outMetas: append([]TensorMeta(nil), outMetas...),
	}
	for i, m := range inMetas {
		d := append([]uint32(nil), m.Dims...)
		p.inDims[i] = d
		buf := make([]byte, m.ByteSize())
		p.inBufs[i] = buf
		p.inputs[i] = metaToRawTensor(m, d, buf)
	}
	for i, m := range outMetas {
		d := append([]uint32(nil), m.Dims...)
		p.outDims[i] = d
		buf := make([]byte, m.ByteSize())
		p.outBufs[i] = buf
		p.outputs[i] = metaToRawTensor(m, d, buf)
	}
	return p
}

func metaToRawTensor(m TensorMeta, dims []uint32, buf []byte) rawTensor {
	qp := rawQuantizeParams{EncodingDefinition: DefUndefined, QuantizationEncoding: QuantUndefined}
	if m.QuantEnc == QuantScaleOffset {
		qp = rawQuantizeParams{EncodingDefinition: DefDefined, QuantizationEncoding: QuantScaleOffset}
		*(*ScaleOffset)(unsafe.Pointer(&qp.Union[0])) = ScaleOffset{Scale: m.Scale, Offset: m.Offset}
	}
	var dimPtr *uint32
	if len(dims) > 0 {
		dimPtr = &dims[0]
	}
	var dataPtr uintptr
	if len(buf) > 0 {
		dataPtr = uintptr(unsafe.Pointer(&buf[0]))
	}
	return rawTensor{
		Version:        1,
		ID:             m.ID,
		Type:           m.Type,
		DataFormat:     0,
		DataType:       m.DataType,
		QuantizeParams: qp,
		Rank:           uint32(len(dims)),
		Dimensions:     dimPtr,
		MemType:        0,
		ClientBuf: rawClientBuffer{
			Data:     dataPtr,
			DataSize: uint32(len(buf)),
		},
	}
}

// EnableZeroCopy allocates a single 4 KiB-aligned Qualcomm FastRPC shared memory
// slab via libcdsprpc.dll and registers every input/output tensor with QnnMem_register
// (QNN_HTP_MEM_SHARED_BUFFER). On success, InputBuf/OutputBuf point directly into
// shared CPU-DSP physical memory and GraphExecute skips FastRPC buffer copying.
// Falls back cleanly to RAW memory (returning false) if unavailable or unsupported.
func (p *ExecPlan) EnableZeroCopy() bool {
	p.zcMu.Lock()
	defer p.zcMu.Unlock()
	if p.zeroCopy {
		return true
	}
	if p.graph == nil || p.graph.ctx == nil || p.graph.ctx.closed {
		return false
	}
	sess := p.graph.ctx.sess
	if sess.iface.V2.MemRegister == 0 || sess.iface.V2.MemDeRegister == 0 || !RPCMemAvailable() {
		return false
	}
	nIn := len(p.inMetas)
	nOut := len(p.outMetas)
	totalTensors := nIn + nOut
	if totalTensors == 0 {
		return false
	}

	const align = uint64(4096)
	offsets := make([]uint64, totalTensors)
	sizes := make([]uint64, totalTensors)
	var curOff uint64
	for i, m := range p.inMetas {
		sz := uint64(m.ByteSize())
		if sz == 0 {
			sz = 64
		}
		offsets[i] = curOff
		sizes[i] = sz
		curOff = (curOff + sz + align - 1) &^ (align - 1)
	}
	for i, m := range p.outMetas {
		sz := uint64(m.ByteSize())
		if sz == 0 {
			sz = 64
		}
		offsets[nIn+i] = curOff
		sizes[nIn+i] = sz
		curOff = (curOff + sz + align - 1) &^ (align - 1)
	}
	totalBytes := curOff

	// RPCMEM_HEAP_ID_SYSTEM = 25, RPCMEM_DEFAULT_FLAGS = 1
	rawPtr, _, _ := rpcmemAlloc.Call(25, 1, uintptr(totalBytes))
	if rawPtr == 0 {
		return false
	}
	fdRaw, _, _ := rpcmemToFD.Call(rawPtr)
	fd := int32(fdRaw)
	if fd < 0 {
		_, _, _ = rpcmemFree.Call(rawPtr)
		return false
	}
	basePtr := *(*unsafe.Pointer)(unsafe.Pointer(&rawPtr))
	// Zero-initialize the shared buffer so padding/unused slots start clean
	clear(unsafe.Slice((*byte)(basePtr), int(totalBytes)))

	htpDescs := make([]rawMemHtpDescriptor, totalTensors)
	memDescs := make([]rawMemDescriptor, totalTensors)
	for i := 0; i < nIn; i++ {
		htpDescs[i] = rawMemHtpDescriptor{
			Type:   1, // QNN_HTP_MEM_SHARED_BUFFER
			Size:   totalBytes,
			Config: rawMemHtpSharedBuf{FD: fd, Offset: offsets[i]},
		}
		var dPtr *uint32
		if len(p.inDims[i]) > 0 {
			dPtr = &p.inDims[i][0]
		}
		memDescs[i] = rawMemDescriptor{
			MemShape: rawMemShape{NumDim: uint32(len(p.inDims[i])), DimSize: dPtr},
			DataType: p.inMetas[i].DataType,
			MemType:  2, // QNN_MEM_TYPE_CUSTOM
		}
		*(*uintptr)(unsafe.Pointer(&memDescs[i].Union[0])) = uintptr(unsafe.Pointer(&htpDescs[i]))
	}
	for i := 0; i < nOut; i++ {
		idx := nIn + i
		htpDescs[idx] = rawMemHtpDescriptor{
			Type:   1, // QNN_HTP_MEM_SHARED_BUFFER
			Size:   totalBytes,
			Config: rawMemHtpSharedBuf{FD: fd, Offset: offsets[idx]},
		}
		var dPtr *uint32
		if len(p.outDims[i]) > 0 {
			dPtr = &p.outDims[i][0]
		}
		memDescs[idx] = rawMemDescriptor{
			MemShape: rawMemShape{NumDim: uint32(len(p.outDims[i])), DimSize: dPtr},
			DataType: p.outMetas[i].DataType,
			MemType:  2, // QNN_MEM_TYPE_CUSTOM
		}
		*(*uintptr)(unsafe.Pointer(&memDescs[idx].Union[0])) = uintptr(unsafe.Pointer(&htpDescs[idx]))
	}

	handles := make([]uintptr, totalTensors)
	rc, _, _ := syscall.SyscallN(sess.iface.V2.MemRegister,
		p.graph.ctx.handle,
		uintptr(unsafe.Pointer(&memDescs[0])),
		uintptr(totalTensors),
		uintptr(unsafe.Pointer(&handles[0])),
	)
	runtime.KeepAlive(htpDescs)
	runtime.KeepAlive(memDescs)
	runtime.KeepAlive(p.inDims)
	runtime.KeepAlive(p.outDims)
	if rc != 0 {
		_, _, _ = rpcmemFree.Call(rawPtr)
		return false
	}

	// Copy any existing contents and rebind every tensor to QNN_TENSORMEMTYPE_MEMHANDLE (1)!
	for i := 0; i < nIn; i++ {
		sz := int(p.inMetas[i].ByteSize())
		sl := unsafe.Slice((*byte)(unsafe.Add(basePtr, uintptr(offsets[i]))), sz)
		if len(p.inBufs[i]) == sz {
			copy(sl, p.inBufs[i])
		}
		p.inBufs[i] = sl
		p.inputs[i].MemType = 1 // QNN_TENSORMEMTYPE_MEMHANDLE
		p.inputs[i].ClientBuf.Data = handles[i]
		p.inputs[i].ClientBuf.DataSize = 0
	}
	for i := 0; i < nOut; i++ {
		sz := int(p.outMetas[i].ByteSize())
		sl := unsafe.Slice((*byte)(unsafe.Add(basePtr, uintptr(offsets[nIn+i]))), sz)
		p.outBufs[i] = sl
		p.outputs[i].MemType = 1 // QNN_TENSORMEMTYPE_MEMHANDLE
		p.outputs[i].ClientBuf.Data = handles[nIn+i]
		p.outputs[i].ClientBuf.DataSize = 0
	}

	p.zcBase = basePtr
	p.zcBaseRaw = rawPtr
	p.zcHandles = handles
	p.zeroCopy = true

	// Register plan with parent Context so Context.Close() always tears down handles cleanly first!
	ctx := p.graph.ctx
	ctx.mu.Lock()
	ctx.plans = append(ctx.plans, p)
	ctx.mu.Unlock()
	return true
}

// IsZeroCopy reports whether this ExecPlan uses zero-copy FastRPC shared memory.
func (p *ExecPlan) IsZeroCopy() bool { return p.zeroCopy }

// Close deregisters zero-copy QNN memory handles and frees the underlying FastRPC
// shared memory buffer (safe to call multiple times).
func (p *ExecPlan) Close() {
	p.zcMu.Lock()
	defer p.zcMu.Unlock()
	if !p.zeroCopy {
		return
	}
	p.zeroCopy = false
	if len(p.zcHandles) > 0 && p.graph != nil && p.graph.ctx != nil && !p.graph.ctx.closed {
		sess := p.graph.ctx.sess
		if sess != nil && sess.iface != nil && sess.iface.V2.MemDeRegister != 0 {
			_, _, _ = syscall.SyscallN(sess.iface.V2.MemDeRegister,
				uintptr(unsafe.Pointer(&p.zcHandles[0])),
				uintptr(len(p.zcHandles)),
			)
		}
	}
	p.zcHandles = nil
	if p.zcBaseRaw != 0 && rpcmemFree != nil {
		_, _, _ = rpcmemFree.Call(p.zcBaseRaw)
		p.zcBaseRaw = 0
		p.zcBase = nil
	}
	for i := range p.inBufs {
		p.inBufs[i] = nil
	}
	for i := range p.outBufs {
		p.outBufs[i] = nil
	}
}

// InputBuf returns the preallocated backing byte slice for input tensor i.
func (p *ExecPlan) InputBuf(i int) []byte { return p.inBufs[i] }

// OutputBuf returns the preallocated backing byte slice for output tensor i.
func (p *ExecPlan) OutputBuf(i int) []byte { return p.outBufs[i] }

// NumInputs returns the number of bound input tensors.
func (p *ExecPlan) NumInputs() int { return len(p.inputs) }

// NumOutputs returns the number of bound output tensors.
func (p *ExecPlan) NumOutputs() int { return len(p.outputs) }

// SetInputBuffer rebinds input tensor i to an external caller-owned slice (0 allocs).
func (p *ExecPlan) SetInputBuffer(i int, buf []byte) {
	p.inBufs[i] = buf
	if len(buf) > 0 {
		p.inputs[i].ClientBuf.Data = uintptr(unsafe.Pointer(&buf[0]))
		p.inputs[i].ClientBuf.DataSize = uint32(len(buf))
	} else {
		p.inputs[i].ClientBuf.Data = 0
		p.inputs[i].ClientBuf.DataSize = 0
	}
}

// SetOutputBuffer rebinds output tensor i to an external caller-owned slice (0 allocs).
func (p *ExecPlan) SetOutputBuffer(i int, buf []byte) {
	p.outBufs[i] = buf
	if len(buf) > 0 {
		p.outputs[i].ClientBuf.Data = uintptr(unsafe.Pointer(&buf[0]))
		p.outputs[i].ClientBuf.DataSize = uint32(len(buf))
	} else {
		p.outputs[i].ClientBuf.Data = 0
		p.outputs[i].ClientBuf.DataSize = 0
	}
}

// Run executes the finalized QNN graph synchronously on the Hexagon NPU with 0 allocations.
func (p *ExecPlan) Run() error {
	var inPtr, outPtr uintptr
	if len(p.inputs) > 0 {
		inPtr = uintptr(unsafe.Pointer(&p.inputs[0]))
	}
	if len(p.outputs) > 0 {
		outPtr = uintptr(unsafe.Pointer(&p.outputs[0]))
	}
	rc, _, _ := syscall.SyscallN(p.execFn,
		p.graph.handle,
		inPtr, uintptr(len(p.inputs)),
		outPtr, uintptr(len(p.outputs)),
		0, 0)
	runtime.KeepAlive(p)
	if rc != 0 {
		return &Error{Op: "GraphExecute(" + p.graph.name + ")", Code: errCode(rc)}
	}
	return nil
}
