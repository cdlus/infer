package spirv

import "math"

// SPIR-V magic, version, opcodes, capabilities, storage classes, and decorations (Khronos SPIR-V 1.6 spec).
const (
	MagicNumber uint32 = 0x07230203
	Version1_3  uint32 = 0x00010300 // Vulkan 1.1+ compatible (supports Subgroups!)
	Version1_6  uint32 = 0x00010600 // Vulkan 1.3+ compatible (supports core OpSDot DP4A!)

	// Capabilities
	CapShader                       uint32 = 1
	CapGroupNonUniform              uint32 = 61
	CapGroupNonUniformArithmetic    uint32 = 64
	CapGroupNonUniformShuffle       uint32 = 65
	CapDotProduct                   uint32 = 5019
	CapDotProductInput4x8BitPacked  uint32 = 5021

	// Addressing & Memory Model
	AddrModelLogical uint32 = 0
	MemModelGLSL450  uint32 = 1

	// Execution Model & Mode
	ExecModelGLCompute uint32 = 5
	ExecModeLocalSize  uint32 = 17

	// Storage Classes
	StorageClassInput         uint32 = 1
	StorageClassWorkgroup     uint32 = 4
	StorageClassFunction      uint32 = 7
	StorageClassPushConstant  uint32 = 9
	StorageClassStorageBuffer uint32 = 12

	// Decorations
	DecBlock         uint32 = 2
	DecArrayStride   uint32 = 6
	DecBuiltIn       uint32 = 11
	DecBinding       uint32 = 33
	DecDescriptorSet uint32 = 34
	DecOffset        uint32 = 35

	// BuiltIns
	BuiltInWorkgroupId        uint32 = 26
	BuiltInLocalInvocationId  uint32 = 27
	BuiltInGlobalInvocationId uint32 = 28
	BuiltInLocalInvocationIdx uint32 = 29

	// Scopes & Memory Semantics
	ScopeWorkgroup uint32 = 2
	ScopeSubgroup  uint32 = 3
	MemSemAcquireReleaseWorkgroup uint32 = 0x108 // AcquireRelease (0x8) | WorkgroupMemory (0x100)

	// Group Operations
	GroupOpReduce uint32 = 0

	// GLSL.std.450 Extended Instructions
	GLSLFAbs           uint32 = 4
	GLSLSqrt           uint32 = 31
	GLSLInverseSqrt    uint32 = 32
	GLSLExp            uint32 = 27
	GLSLFMin           uint32 = 37
	GLSLFMax           uint32 = 40
	GLSLFma            uint32 = 50
	GLSLPackHalf2x16   uint32 = 58
	GLSLUnpackHalf2x16 uint32 = 62

	// SPIR-V Opcodes
	OpExtInstImport              uint32 = 11
	OpExtInst                    uint32 = 12
	OpMemoryModel                uint32 = 14
	OpEntryPoint                 uint32 = 15
	OpExecutionMode              uint32 = 16
	OpCapability                 uint32 = 17
	OpTypeVoid                   uint32 = 19
	OpTypeBool                   uint32 = 20
	OpTypeInt                    uint32 = 21
	OpTypeFloat                  uint32 = 22
	OpTypeVector                 uint32 = 23
	OpTypeArray                  uint32 = 28
	OpTypeRuntimeArray           uint32 = 29
	OpTypeStruct                 uint32 = 30
	OpTypePointer                uint32 = 32
	OpTypeFunction               uint32 = 33
	OpConstant                   uint32 = 43
	OpFunction                   uint32 = 54
	OpFunctionEnd                uint32 = 56
	OpVariable                   uint32 = 59
	OpLoad                       uint32 = 61
	OpStore                      uint32 = 62
	OpAccessChain                uint32 = 65
	OpDecorate                   uint32 = 71
	OpMemberDecorate             uint32 = 72
	OpCompositeExtract           uint32 = 81
	OpCompositeConstruct         uint32 = 80
	OpConvertFToS                uint32 = 110
	OpConvertSToF                uint32 = 111
	OpConvertUToF                uint32 = 112
	OpBitcast                    uint32 = 124
	OpFNegate                    uint32 = 127
	OpIAdd                       uint32 = 128
	OpFAdd                       uint32 = 129
	OpISub                       uint32 = 130
	OpFSub                       uint32 = 131
	OpIMul                       uint32 = 132
	OpFMul                       uint32 = 133
	OpUDiv                       uint32 = 134
	OpFDiv                       uint32 = 136
	OpUMod                       uint32 = 137
	OpLogicalOr                  uint32 = 166
	OpLogicalAnd                 uint32 = 167
	OpSelect                     uint32 = 169
	OpIEqual                     uint32 = 170
	OpINotEqual                  uint32 = 171
	OpUGreaterThan               uint32 = 172
	OpULessThan                  uint32 = 176
	OpULessThanEqual             uint32 = 178
	OpFOrdEqual                  uint32 = 180
	OpFOrdGreaterThan            uint32 = 186
	OpFOrdGreaterThanEqual       uint32 = 190
	OpFOrdLessThan               uint32 = 184
	OpShiftRightLogical          uint32 = 194
	OpShiftRightArithmetic       uint32 = 195
	OpShiftLeftLogical           uint32 = 196
	OpBitwiseOr                  uint32 = 197
	OpBitwiseXor                 uint32 = 198
	OpBitwiseAnd                 uint32 = 199
	OpBitFieldInsert             uint32 = 201
	OpBitFieldSExtract           uint32 = 202
	OpBitFieldUExtract           uint32 = 203
	OpControlBarrier             uint32 = 224
	OpLoopMerge                  uint32 = 246
	OpSelectionMerge             uint32 = 247
	OpLabel                      uint32 = 248
	OpBranch                     uint32 = 249
	OpBranchConditional          uint32 = 250
	OpReturn                     uint32 = 253
	OpGroupNonUniformShuffle     uint32 = 345
	OpGroupNonUniformShuffleXor  uint32 = 346
	OpGroupNonUniformFAdd        uint32 = 350
	OpGroupNonUniformFMax        uint32 = 358
	OpSDot                       uint32 = 4450
	OpSDotAccSat                 uint32 = 4453
	OpUDotAccSat                 uint32 = 4454
)

// Builder constructs a complete, spec-compliant SPIR-V compute module directly in Go memory
// with zero external shader compiler dependencies.
type Builder struct {
	version uint32
	nextID  uint32
	wgX     uint32
	wgY     uint32

	caps        []uint32
	capSet      map[uint32]bool
	decorations []uint32
	types       []uint32
	globals     []uint32
	ifaceVars   []uint32
	localVars   []uint32
	body        []uint32

	// Pre-declared common type and builtin IDs
	ExtGLSL     uint32
	MainID      uint32
	TypeVoid    uint32
	TypeBool    uint32
	TypeU32     uint32
	TypeI32     uint32
	TypeF32     uint32
	TypeVec2F32 uint32
	TypeVec3U32 uint32
	TypeVec4U32 uint32
	TypeFnVoid  uint32

	PtrFuncU32  uint32
	PtrFuncI32  uint32
	PtrFuncF32  uint32
	PtrInputV3U uint32
	PtrInputU32 uint32
	PtrSBU32    uint32
	PtrSBF32    uint32
	PtrSBUVec4  uint32
	PtrPCU32    uint32
	PtrWGF32    uint32
	PtrWGU32    uint32
	PtrWGUVec4  uint32

	RuntimeArrU32   uint32
	RuntimeArrF32   uint32
	RuntimeArrUVec4 uint32
	StructBufU32    uint32
	StructBufF32    uint32
	StructBufUVec4  uint32
	PtrStructU32    uint32
	PtrStructF32    uint32
	PtrStructUVec4  uint32

	// Constant caches to prevent duplicate OpConstant declarations
	constU32 map[uint32]uint32
	constI32 map[int32]uint32
	constF32 map[uint32]uint32

	// Builtin input variables (lazily added to interface)
	varGlobalID uint32
	varLocalID  uint32
	varWGID     uint32
	varLocalIdx uint32

	// Push constant block
	pushVar    uint32
	pushCount  uint32
}

// NewBuilder creates a SPIR-V compute module builder for local workgroup size (wgX, wgY, 1).
func NewBuilder(wgX, wgY uint32, useSPIRV16 bool) *Builder {
	ver := Version1_3
	if useSPIRV16 {
		ver = Version1_6
	}
	b := &Builder{
		version:  ver,
		nextID:   1,
		wgX:      wgX,
		wgY:      wgY,
		capSet:   make(map[uint32]bool),
		constU32: make(map[uint32]uint32),
		constI32: make(map[int32]uint32),
		constF32: make(map[uint32]uint32),
	}
	b.RequireCap(CapShader)
	b.ExtGLSL = b.AllocID()
	b.MainID = b.AllocID()

	// Core primitive types
	b.TypeVoid = b.AllocID()
	b.emitTo(&b.types, OpTypeVoid, b.TypeVoid)

	b.TypeBool = b.AllocID()
	b.emitTo(&b.types, OpTypeBool, b.TypeBool)

	b.TypeU32 = b.AllocID()
	b.emitTo(&b.types, OpTypeInt, b.TypeU32, 32, 0)

	b.TypeI32 = b.AllocID()
	b.emitTo(&b.types, OpTypeInt, b.TypeI32, 32, 1)

	b.TypeF32 = b.AllocID()
	b.emitTo(&b.types, OpTypeFloat, b.TypeF32, 32)

	b.TypeVec2F32 = b.AllocID()
	b.emitTo(&b.types, OpTypeVector, b.TypeVec2F32, b.TypeF32, 2)

	b.TypeVec3U32 = b.AllocID()
	b.emitTo(&b.types, OpTypeVector, b.TypeVec3U32, b.TypeU32, 3)

	b.TypeFnVoid = b.AllocID()
	b.emitTo(&b.types, OpTypeFunction, b.TypeFnVoid, b.TypeVoid)

	// Common pointer types
	b.PtrFuncU32 = b.typePointer(StorageClassFunction, b.TypeU32)
	b.PtrFuncI32 = b.typePointer(StorageClassFunction, b.TypeI32)
	b.PtrFuncF32 = b.typePointer(StorageClassFunction, b.TypeF32)
	b.PtrInputV3U = b.typePointer(StorageClassInput, b.TypeVec3U32)
	b.PtrInputU32 = b.typePointer(StorageClassInput, b.TypeU32)
	b.PtrSBU32 = b.typePointer(StorageClassStorageBuffer, b.TypeU32)
	b.PtrSBF32 = b.typePointer(StorageClassStorageBuffer, b.TypeF32)
	b.PtrPCU32 = b.typePointer(StorageClassPushConstant, b.TypeU32)
	b.PtrWGF32 = b.typePointer(StorageClassWorkgroup, b.TypeF32)
	b.PtrWGU32 = b.typePointer(StorageClassWorkgroup, b.TypeU32)

	// Storage buffer struct types for uint32[] and float32[]
	b.RuntimeArrU32 = b.AllocID()
	b.emitTo(&b.types, OpTypeRuntimeArray, b.RuntimeArrU32, b.TypeU32)
	b.decorate(b.RuntimeArrU32, DecArrayStride, 4)

	b.StructBufU32 = b.AllocID()
	b.emitTo(&b.types, OpTypeStruct, b.StructBufU32, b.RuntimeArrU32)
	b.decorate(b.StructBufU32, DecBlock)
	b.memberDecorate(b.StructBufU32, 0, DecOffset, 0)
	b.PtrStructU32 = b.typePointer(StorageClassStorageBuffer, b.StructBufU32)

	b.RuntimeArrF32 = b.AllocID()
	b.emitTo(&b.types, OpTypeRuntimeArray, b.RuntimeArrF32, b.TypeF32)
	b.decorate(b.RuntimeArrF32, DecArrayStride, 4)

	b.StructBufF32 = b.AllocID()
	b.emitTo(&b.types, OpTypeStruct, b.StructBufF32, b.RuntimeArrF32)
	b.decorate(b.StructBufF32, DecBlock)
	b.memberDecorate(b.StructBufF32, 0, DecOffset, 0)
	b.PtrStructF32 = b.typePointer(StorageClassStorageBuffer, b.StructBufF32)

	return b
}

func (b *Builder) AllocID() uint32 {
	id := b.nextID
	b.nextID++
	return id
}

func (b *Builder) RequireCap(cap uint32) {
	if !b.capSet[cap] {
		b.capSet[cap] = true
		b.emitTo(&b.caps, OpCapability, cap)
	}
}

func (b *Builder) emitTo(dst *[]uint32, op uint32, words ...uint32) {
	n := uint32(len(words) + 1)
	*dst = append(*dst, (n<<16)|op)
	*dst = append(*dst, words...)
}

func (b *Builder) emit(op uint32, words ...uint32) {
	b.emitTo(&b.body, op, words...)
}

func (b *Builder) decorate(target, dec uint32, args ...uint32) {
	w := append([]uint32{target, dec}, args...)
	b.emitTo(&b.decorations, OpDecorate, w...)
}

func (b *Builder) memberDecorate(structID, member, dec uint32, args ...uint32) {
	w := append([]uint32{structID, member, dec}, args...)
	b.emitTo(&b.decorations, OpMemberDecorate, w...)
}

func (b *Builder) typePointer(storageClass, elemType uint32) uint32 {
	id := b.AllocID()
	b.emitTo(&b.types, OpTypePointer, id, storageClass, elemType)
	return id
}

// Constants
func (b *Builder) ConstU32(v uint32) uint32 {
	if id, ok := b.constU32[v]; ok {
		return id
	}
	id := b.AllocID()
	b.emitTo(&b.types, OpConstant, b.TypeU32, id, v)
	b.constU32[v] = id
	return id
}

func (b *Builder) ConstI32(v int32) uint32 {
	if id, ok := b.constI32[v]; ok {
		return id
	}
	id := b.AllocID()
	b.emitTo(&b.types, OpConstant, b.TypeI32, id, uint32(v))
	b.constI32[v] = id
	return id
}

func (b *Builder) ConstF32(v float32) uint32 {
	bits := math.Float32bits(v)
	if id, ok := b.constF32[bits]; ok {
		return id
	}
	id := b.AllocID()
	b.emitTo(&b.types, OpConstant, b.TypeF32, id, bits)
	b.constF32[bits] = id
	return id
}

// Storage buffers & push constants & shared memory

func (b *Builder) AddStorageBufferU32(binding uint32) uint32 {
	id := b.AllocID()
	b.emitTo(&b.globals, OpVariable, b.PtrStructU32, id, StorageClassStorageBuffer)
	b.decorate(id, DecDescriptorSet, 0)
	b.decorate(id, DecBinding, binding)
	if b.version >= Version1_6 {
		b.ifaceVars = append(b.ifaceVars, id)
	}
	return id
}

func (b *Builder) AddStorageBufferF32(binding uint32) uint32 {
	id := b.AllocID()
	b.emitTo(&b.globals, OpVariable, b.PtrStructF32, id, StorageClassStorageBuffer)
	b.decorate(id, DecDescriptorSet, 0)
	b.decorate(id, DecBinding, binding)
	if b.version >= Version1_6 {
		b.ifaceVars = append(b.ifaceVars, id)
	}
	return id
}

func (b *Builder) ensureVec4U32() {
	if b.TypeVec4U32 == 0 {
		b.TypeVec4U32 = b.AllocID()
		b.emitTo(&b.types, OpTypeVector, b.TypeVec4U32, b.TypeU32, 4)
		b.PtrSBUVec4 = b.typePointer(StorageClassStorageBuffer, b.TypeVec4U32)
		b.PtrWGUVec4 = b.typePointer(StorageClassWorkgroup, b.TypeVec4U32)
	}
}

// AddStorageBufferUVec4 declares a 128-bit uvec4[] storage buffer (16-byte aligned coalesced loads!).
func (b *Builder) AddStorageBufferUVec4(binding uint32) uint32 {
	b.ensureVec4U32()
	if b.RuntimeArrUVec4 == 0 {
		b.RuntimeArrUVec4 = b.AllocID()
		b.emitTo(&b.types, OpTypeRuntimeArray, b.RuntimeArrUVec4, b.TypeVec4U32)
		b.decorate(b.RuntimeArrUVec4, DecArrayStride, 16)
		b.StructBufUVec4 = b.AllocID()
		b.emitTo(&b.types, OpTypeStruct, b.StructBufUVec4, b.RuntimeArrUVec4)
		b.decorate(b.StructBufUVec4, DecBlock)
		b.memberDecorate(b.StructBufUVec4, 0, DecOffset, 0)
		b.PtrStructUVec4 = b.typePointer(StorageClassStorageBuffer, b.StructBufUVec4)
	}
	id := b.AllocID()
	b.emitTo(&b.globals, OpVariable, b.PtrStructUVec4, id, StorageClassStorageBuffer)
	b.decorate(id, DecDescriptorSet, 0)
	b.decorate(id, DecBinding, binding)
	if b.version >= Version1_6 {
		b.ifaceVars = append(b.ifaceVars, id)
	}
	return id
}

// AddPushConstantsU32 declares a push-constant block containing `count` uint32 fields.
func (b *Builder) AddPushConstantsU32(count uint32) uint32 {
	b.pushCount = count
	st := b.AllocID()
	members := make([]uint32, 0, count+1)
	members = append(members, st)
	for i := uint32(0); i < count; i++ {
		members = append(members, b.TypeU32)
		b.memberDecorate(st, i, DecOffset, i*4)
	}
	b.emitTo(&b.types, OpTypeStruct, members...)
	b.decorate(st, DecBlock)
	ptrSt := b.typePointer(StorageClassPushConstant, st)
	v := b.AllocID()
	b.emitTo(&b.globals, OpVariable, ptrSt, v, StorageClassPushConstant)
	if b.version >= Version1_6 {
		b.ifaceVars = append(b.ifaceVars, v)
	}
	b.pushVar = v
	return v
}

// AddSharedF32 declares a workgroup shared-memory float32[length] array.
func (b *Builder) AddSharedF32(length uint32) uint32 {
	lenID := b.ConstU32(length)
	arrTy := b.AllocID()
	b.emitTo(&b.types, OpTypeArray, arrTy, b.TypeF32, lenID)
	ptrArr := b.typePointer(StorageClassWorkgroup, arrTy)
	v := b.AllocID()
	b.emitTo(&b.globals, OpVariable, ptrArr, v, StorageClassWorkgroup)
	if b.version >= Version1_6 {
		b.ifaceVars = append(b.ifaceVars, v)
	}
	return v
}

// AddSharedU32 declares a workgroup shared-memory uint32[length] array (for SLM LUTs & 2D GEMM tiles!).
func (b *Builder) AddSharedU32(length uint32) uint32 {
	lenID := b.ConstU32(length)
	arrTy := b.AllocID()
	b.emitTo(&b.types, OpTypeArray, arrTy, b.TypeU32, lenID)
	ptrArr := b.typePointer(StorageClassWorkgroup, arrTy)
	v := b.AllocID()
	b.emitTo(&b.globals, OpVariable, ptrArr, v, StorageClassWorkgroup)
	if b.version >= Version1_6 {
		b.ifaceVars = append(b.ifaceVars, v)
	}
	return v
}

// AddSharedUVec4 declares a workgroup shared-memory uvec4[length] array (128-bit lds.4 / sts.4!).
func (b *Builder) AddSharedUVec4(length uint32) uint32 {
	b.ensureVec4U32()
	lenID := b.ConstU32(length)
	arrTy := b.AllocID()
	b.emitTo(&b.types, OpTypeArray, arrTy, b.TypeVec4U32, lenID)
	ptrArr := b.typePointer(StorageClassWorkgroup, arrTy)
	v := b.AllocID()
	b.emitTo(&b.globals, OpVariable, ptrArr, v, StorageClassWorkgroup)
	if b.version >= Version1_6 {
		b.ifaceVars = append(b.ifaceVars, v)
	}
	return v
}

// Built-in invocation IDs
func (b *Builder) GlobalInvocationID() uint32 {
	if b.varGlobalID == 0 {
		b.varGlobalID = b.AllocID()
		b.emitTo(&b.globals, OpVariable, b.PtrInputV3U, b.varGlobalID, StorageClassInput)
		b.decorate(b.varGlobalID, DecBuiltIn, BuiltInGlobalInvocationId)
		b.ifaceVars = append(b.ifaceVars, b.varGlobalID)
	}
	id := b.AllocID()
	b.emit(OpLoad, b.TypeVec3U32, id, b.varGlobalID)
	return id
}

func (b *Builder) WorkgroupID() uint32 {
	if b.varWGID == 0 {
		b.varWGID = b.AllocID()
		b.emitTo(&b.globals, OpVariable, b.PtrInputV3U, b.varWGID, StorageClassInput)
		b.decorate(b.varWGID, DecBuiltIn, BuiltInWorkgroupId)
		b.ifaceVars = append(b.ifaceVars, b.varWGID)
	}
	id := b.AllocID()
	b.emit(OpLoad, b.TypeVec3U32, id, b.varWGID)
	return id
}

func (b *Builder) LocalInvocationID() uint32 {
	if b.varLocalID == 0 {
		b.varLocalID = b.AllocID()
		b.emitTo(&b.globals, OpVariable, b.PtrInputV3U, b.varLocalID, StorageClassInput)
		b.decorate(b.varLocalID, DecBuiltIn, BuiltInLocalInvocationId)
		b.ifaceVars = append(b.ifaceVars, b.varLocalID)
	}
	id := b.AllocID()
	b.emit(OpLoad, b.TypeVec3U32, id, b.varLocalID)
	return id
}

func (b *Builder) LocalInvocationIndex() uint32 {
	if b.varLocalIdx == 0 {
		b.varLocalIdx = b.AllocID()
		b.emitTo(&b.globals, OpVariable, b.PtrInputU32, b.varLocalIdx, StorageClassInput)
		b.decorate(b.varLocalIdx, DecBuiltIn, BuiltInLocalInvocationIdx)
		b.ifaceVars = append(b.ifaceVars, b.varLocalIdx)
	}
	id := b.AllocID()
	b.emit(OpLoad, b.TypeU32, id, b.varLocalIdx)
	return id
}

func (b *Builder) ExtractU32(vec3 uint32, comp uint32) uint32 {
	id := b.AllocID()
	b.emit(OpCompositeExtract, b.TypeU32, id, vec3, comp)
	return id
}

func (b *Builder) ExtractF32(vec2 uint32, comp uint32) uint32 {
	id := b.AllocID()
	b.emit(OpCompositeExtract, b.TypeF32, id, vec2, comp)
	return id
}

// Local mutable function variables (placed cleanly in entry block!)
func (b *Builder) LocalVarU32(initVal uint32) uint32 {
	v := b.AllocID()
	b.emitTo(&b.localVars, OpVariable, b.PtrFuncU32, v, StorageClassFunction)
	b.StoreVar(v, initVal)
	return v
}

func (b *Builder) LocalVarI32(initVal uint32) uint32 {
	v := b.AllocID()
	b.emitTo(&b.localVars, OpVariable, b.PtrFuncI32, v, StorageClassFunction)
	b.StoreVar(v, initVal)
	return v
}

func (b *Builder) LocalVarF32(initVal uint32) uint32 {
	v := b.AllocID()
	b.emitTo(&b.localVars, OpVariable, b.PtrFuncF32, v, StorageClassFunction)
	b.StoreVar(v, initVal)
	return v
}

func (b *Builder) LoadVar(ty, v uint32) uint32 {
	id := b.AllocID()
	b.emit(OpLoad, ty, id, v)
	return id
}

func (b *Builder) StoreVar(v, val uint32) {
	b.emit(OpStore, v, val)
}

// Push constant loads
func (b *Builder) LoadPushU32(memberIdx uint32) uint32 {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrPCU32, ptr, b.pushVar, b.ConstU32(memberIdx))
	val := b.AllocID()
	b.emit(OpLoad, b.TypeU32, val, ptr)
	return val
}

func (b *Builder) LoadPushF32(memberIdx uint32) uint32 {
	return b.Bitcast(b.TypeF32, b.LoadPushU32(memberIdx))
}

// Storage Buffer & Shared Memory Loads/Stores
func (b *Builder) LoadBufU32(buf, idx uint32) uint32 {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrSBU32, ptr, buf, b.ConstU32(0), idx)
	val := b.AllocID()
	b.emit(OpLoad, b.TypeU32, val, ptr)
	return val
}

func (b *Builder) StoreBufU32(buf, idx, val uint32) {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrSBU32, ptr, buf, b.ConstU32(0), idx)
	b.emit(OpStore, ptr, val)
}

func (b *Builder) LoadBufF32(buf, idx uint32) uint32 {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrSBF32, ptr, buf, b.ConstU32(0), idx)
	val := b.AllocID()
	b.emit(OpLoad, b.TypeF32, val, ptr)
	return val
}

func (b *Builder) StoreBufF32(buf, idx, val uint32) {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrSBF32, ptr, buf, b.ConstU32(0), idx)
	b.emit(OpStore, ptr, val)
}

func (b *Builder) LoadSharedF32(arr, idx uint32) uint32 {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrWGF32, ptr, arr, idx)
	val := b.AllocID()
	b.emit(OpLoad, b.TypeF32, val, ptr)
	return val
}

func (b *Builder) StoreSharedF32(arr, idx, val uint32) {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrWGF32, ptr, arr, idx)
	b.emit(OpStore, ptr, val)
}

func (b *Builder) LoadSharedU32(arr, idx uint32) uint32 {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrWGU32, ptr, arr, idx)
	val := b.AllocID()
	b.emit(OpLoad, b.TypeU32, val, ptr)
	return val
}

func (b *Builder) StoreSharedU32(arr, idx, val uint32) {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrWGU32, ptr, arr, idx)
	b.emit(OpStore, ptr, val)
}

func (b *Builder) ConstructUVec4(x, y, z, w uint32) uint32 {
	b.ensureVec4U32()
	id := b.AllocID()
	b.emit(OpCompositeConstruct, b.TypeVec4U32, id, x, y, z, w)
	return id
}

func (b *Builder) LoadSharedUVec4(arr, idx uint32) uint32 {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrWGUVec4, ptr, arr, idx)
	val := b.AllocID()
	b.emit(OpLoad, b.TypeVec4U32, val, ptr)
	return val
}

func (b *Builder) StoreSharedUVec4(arr, idx, val uint32) {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrWGUVec4, ptr, arr, idx)
	b.emit(OpStore, ptr, val)
}

func (b *Builder) LoadBufUVec4(buf, idx uint32) uint32 {
	ptr := b.AllocID()
	b.emit(OpAccessChain, b.PtrSBUVec4, ptr, buf, b.ConstU32(0), idx)
	val := b.AllocID()
	b.emit(OpLoad, b.TypeVec4U32, val, ptr)
	return val
}

func (b *Builder) BarrierWorkgroup() {
	b.emit(OpControlBarrier, b.ConstU32(ScopeWorkgroup), b.ConstU32(ScopeWorkgroup), b.ConstU32(MemSemAcquireReleaseWorkgroup))
}

// Arithmetic, Bitwise, Conversions & GLSL.std.450 Math
func (b *Builder) binOp(op, ty, x, y uint32) uint32 {
	id := b.AllocID()
	b.emit(op, ty, id, x, y)
	return id
}

func (b *Builder) IAddU32(x, y uint32) uint32 { return b.binOp(OpIAdd, b.TypeU32, x, y) }
func (b *Builder) ISubU32(x, y uint32) uint32 { return b.binOp(OpISub, b.TypeU32, x, y) }
func (b *Builder) IMulU32(x, y uint32) uint32 { return b.binOp(OpIMul, b.TypeU32, x, y) }
func (b *Builder) UDiv(x, y uint32) uint32    { return b.binOp(OpUDiv, b.TypeU32, x, y) }
func (b *Builder) UMod(x, y uint32) uint32    { return b.binOp(OpUMod, b.TypeU32, x, y) }
func (b *Builder) IAddI32(x, y uint32) uint32 { return b.binOp(OpIAdd, b.TypeI32, x, y) }
func (b *Builder) ISubI32(x, y uint32) uint32 { return b.binOp(OpISub, b.TypeI32, x, y) }
func (b *Builder) IMulI32(x, y uint32) uint32 { return b.binOp(OpIMul, b.TypeI32, x, y) }
func (b *Builder) ShlU32(x, s uint32) uint32  { return b.binOp(OpShiftLeftLogical, b.TypeU32, x, s) }
func (b *Builder) ShrU32(x, s uint32) uint32  { return b.binOp(OpShiftRightLogical, b.TypeU32, x, s) }
func (b *Builder) AndU32(x, y uint32) uint32  { return b.binOp(OpBitwiseAnd, b.TypeU32, x, y) }
func (b *Builder) OrU32(x, y uint32) uint32   { return b.binOp(OpBitwiseOr, b.TypeU32, x, y) }
func (b *Builder) XorU32(x, y uint32) uint32  { return b.binOp(OpBitwiseXor, b.TypeU32, x, y) }

func (b *Builder) FAdd(x, y uint32) uint32 { return b.binOp(OpFAdd, b.TypeF32, x, y) }
func (b *Builder) FSub(x, y uint32) uint32 { return b.binOp(OpFSub, b.TypeF32, x, y) }
func (b *Builder) FMul(x, y uint32) uint32 { return b.binOp(OpFMul, b.TypeF32, x, y) }
func (b *Builder) FDiv(x, y uint32) uint32 { return b.binOp(OpFDiv, b.TypeF32, x, y) }
func (b *Builder) FNeg(x uint32) uint32 {
	id := b.AllocID()
	b.emit(OpFNegate, b.TypeF32, id, x)
	return id
}

func (b *Builder) Bitcast(dstTy, val uint32) uint32 {
	id := b.AllocID()
	b.emit(OpBitcast, dstTy, id, val)
	return id
}

func (b *Builder) SToF(x uint32) uint32 {
	id := b.AllocID()
	b.emit(OpConvertSToF, b.TypeF32, id, x)
	return id
}

func (b *Builder) UToF(x uint32) uint32 {
	id := b.AllocID()
	b.emit(OpConvertUToF, b.TypeF32, id, x)
	return id
}

func (b *Builder) FToS(x uint32) uint32 {
	id := b.AllocID()
	b.emit(OpConvertFToS, b.TypeI32, id, x)
	return id
}

// SExtractI32 extracts `count` bits starting at `offset` from uint32 `base` and sign-extends to int32!
func (b *Builder) SExtractI32(base, offset, count uint32) uint32 {
	asI32 := b.Bitcast(b.TypeI32, base)
	id := b.AllocID()
	b.emit(OpBitFieldSExtract, b.TypeI32, id, asI32, offset, count)
	return id
}

func (b *Builder) UExtractU32(base, offset, count uint32) uint32 {
	id := b.AllocID()
	b.emit(OpBitFieldUExtract, b.TypeU32, id, base, offset, count)
	return id
}

func (b *Builder) BitFieldInsert(base, insert, offset, count uint32) uint32 {
	id := b.AllocID()
	b.emit(OpBitFieldInsert, b.TypeU32, id, base, insert, offset, count)
	return id
}

// SDot4x8 emits a single hardware GPU DP4A instruction (OpSDot PackedVectorFormat4x8Bit)!
// Computes int32(sum_{i=0..3} int8(a[i]) * int8(b[i])). Requires SPIR-V 1.6 / Vulkan 1.3+.
func (b *Builder) SDot4x8(u32A, u32B uint32) uint32 {
	b.RequireCap(CapDotProduct)
	b.RequireCap(CapDotProductInput4x8BitPacked)
	id := b.AllocID()
	b.emit(OpSDot, b.TypeI32, id, u32A, u32B, 0) // 0 = PackedVectorFormat4x8Bit
	return id
}

// SDotAcc4x8 emits a fused signed hardware GPU DP4A-accumulate instruction (OpSDotAccSat)!
func (b *Builder) SDotAcc4x8(u32A, u32B, accI32 uint32) uint32 {
	b.RequireCap(CapDotProduct)
	b.RequireCap(CapDotProductInput4x8BitPacked)
	id := b.AllocID()
	b.emit(OpSDotAccSat, b.TypeI32, id, u32A, u32B, accI32, 0) // 0 = PackedVectorFormat4x8Bit
	return id
}

// UDotAcc4x8 emits a fused unsigned hardware GPU DP4A-accumulate instruction (OpUDotAccSat)!
// On Qualcomm Adreno X1-85 this runs at FULL 2x rate (~4.94 TOPS vs 2.40 TOPS for signed OpSDot)!
func (b *Builder) UDotAcc4x8(u32A, u32B, accU32 uint32) uint32 {
	b.RequireCap(CapDotProduct)
	b.RequireCap(CapDotProductInput4x8BitPacked)
	id := b.AllocID()
	b.emit(OpUDotAccSat, b.TypeU32, id, u32A, u32B, accU32, 0) // 0 = PackedVectorFormat4x8Bit
	return id
}

func (b *Builder) extInst(ty, inst uint32, args ...uint32) uint32 {
	id := b.AllocID()
	w := append([]uint32{ty, id, b.ExtGLSL, inst}, args...)
	b.emit(OpExtInst, w...)
	return id
}

func (b *Builder) Fma(a, x, c uint32) uint32 { return b.extInst(b.TypeF32, GLSLFma, a, x, c) }
func (b *Builder) Exp(x uint32) uint32       { return b.extInst(b.TypeF32, GLSLExp, x) }
func (b *Builder) Sqrt(x uint32) uint32      { return b.extInst(b.TypeF32, GLSLSqrt, x) }
func (b *Builder) InvSqrt(x uint32) uint32   { return b.extInst(b.TypeF32, GLSLInverseSqrt, x) }
func (b *Builder) FAbs(x uint32) uint32      { return b.extInst(b.TypeF32, GLSLFAbs, x) }
func (b *Builder) FMax(x, y uint32) uint32   { return b.extInst(b.TypeF32, GLSLFMax, x, y) }
func (b *Builder) FMin(x, y uint32) uint32   { return b.extInst(b.TypeF32, GLSLFMin, x, y) }

// UnpackHalf2x16 unpacks low 16 bits into vec2.x and high 16 bits into vec2.y (hardware FP16 decode!).
func (b *Builder) UnpackHalf2x16(u32Val uint32) uint32 {
	return b.extInst(b.TypeVec2F32, GLSLUnpackHalf2x16, u32Val)
}

func (b *Builder) UnpackHalfLo(u32Val uint32) uint32 {
	return b.ExtractF32(b.UnpackHalf2x16(u32Val), 0)
}

func (b *Builder) PackHalf2x16(fLo, fHi uint32) uint32 {
	v2 := b.AllocID()
	b.emit(OpCompositeConstruct, b.TypeVec2F32, v2, fLo, fHi)
	return b.extInst(b.TypeU32, GLSLPackHalf2x16, v2)
}

// Subgroup / Warp-level hardware primitives
func (b *Builder) SubgroupFAdd(val uint32) uint32 {
	b.RequireCap(CapGroupNonUniform)
	b.RequireCap(CapGroupNonUniformArithmetic)
	id := b.AllocID()
	b.emit(OpGroupNonUniformFAdd, b.TypeF32, id, b.ConstU32(ScopeSubgroup), GroupOpReduce, val)
	return id
}

func (b *Builder) SubgroupFMax(val uint32) uint32 {
	b.RequireCap(CapGroupNonUniform)
	b.RequireCap(CapGroupNonUniformArithmetic)
	id := b.AllocID()
	b.emit(OpGroupNonUniformFMax, b.TypeF32, id, b.ConstU32(ScopeSubgroup), GroupOpReduce, val)
	return id
}

func (b *Builder) SubgroupShuffleXor(val, laneMask uint32) uint32 {
	b.RequireCap(CapGroupNonUniform)
	b.RequireCap(CapGroupNonUniformShuffle)
	id := b.AllocID()
	b.emit(OpGroupNonUniformShuffleXor, b.TypeF32, id, b.ConstU32(ScopeSubgroup), val, laneMask)
	return id
}

func (b *Builder) SubgroupShuffleXorU32(val, laneMask uint32) uint32 {
	b.RequireCap(CapGroupNonUniform)
	b.RequireCap(CapGroupNonUniformShuffle)
	id := b.AllocID()
	b.emit(OpGroupNonUniformShuffleXor, b.TypeU32, id, b.ConstU32(ScopeSubgroup), val, laneMask)
	return id
}

func (b *Builder) SubgroupShuffleXorI32(val, laneMask uint32) uint32 {
	b.RequireCap(CapGroupNonUniform)
	b.RequireCap(CapGroupNonUniformShuffle)
	id := b.AllocID()
	b.emit(OpGroupNonUniformShuffleXor, b.TypeI32, id, b.ConstU32(ScopeSubgroup), val, laneMask)
	return id
}

func (b *Builder) SubgroupShuffle(val, laneID uint32) uint32 {
	b.RequireCap(CapGroupNonUniform)
	b.RequireCap(CapGroupNonUniformShuffle)
	id := b.AllocID()
	b.emit(OpGroupNonUniformShuffle, b.TypeF32, id, b.ConstU32(ScopeSubgroup), val, laneID)
	return id
}

func (b *Builder) SubgroupShuffleU32(val, laneID uint32) uint32 {
	b.RequireCap(CapGroupNonUniform)
	b.RequireCap(CapGroupNonUniformShuffle)
	id := b.AllocID()
	b.emit(OpGroupNonUniformShuffle, b.TypeU32, id, b.ConstU32(ScopeSubgroup), val, laneID)
	return id
}

// Comparisons & Select
func (b *Builder) ULt(x, y uint32) uint32    { return b.binOp(OpULessThan, b.TypeBool, x, y) }
func (b *Builder) ULe(x, y uint32) uint32    { return b.binOp(OpULessThanEqual, b.TypeBool, x, y) }
func (b *Builder) UGt(x, y uint32) uint32    { return b.binOp(OpUGreaterThan, b.TypeBool, x, y) }
func (b *Builder) IEq(x, y uint32) uint32    { return b.binOp(OpIEqual, b.TypeBool, x, y) }
func (b *Builder) INe(x, y uint32) uint32    { return b.binOp(OpINotEqual, b.TypeBool, x, y) }
func (b *Builder) FGt(x, y uint32) uint32    { return b.binOp(OpFOrdGreaterThan, b.TypeBool, x, y) }
func (b *Builder) FGe(x, y uint32) uint32    { return b.binOp(OpFOrdGreaterThanEqual, b.TypeBool, x, y) }
func (b *Builder) FLt(x, y uint32) uint32    { return b.binOp(OpFOrdLessThan, b.TypeBool, x, y) }
func (b *Builder) LogicalAnd(x, y uint32) uint32 { return b.binOp(OpLogicalAnd, b.TypeBool, x, y) }
func (b *Builder) LogicalOr(x, y uint32) uint32  { return b.binOp(OpLogicalOr, b.TypeBool, x, y) }
func (b *Builder) FEq(x, y uint32) uint32        { return b.binOp(OpFOrdEqual, b.TypeBool, x, y) }
func (b *Builder) Select(ty, cond, tVal, fVal uint32) uint32 {
	id := b.AllocID()
	b.emit(OpSelect, ty, id, cond, tVal, fVal)
	return id
}

// Structured Control Flow (automatically emits SPIR-V OpSelectionMerge / OpLoopMerge!)

func (b *Builder) If(cond uint32, thenFn func()) {
	lThen := b.AllocID()
	lMerge := b.AllocID()
	b.emit(OpSelectionMerge, lMerge, 0)
	b.emit(OpBranchConditional, cond, lThen, lMerge)
	b.emit(OpLabel, lThen)
	thenFn()
	b.emit(OpBranch, lMerge)
	b.emit(OpLabel, lMerge)
}

func (b *Builder) IfElse(cond uint32, thenFn, elseFn func()) {
	lThen := b.AllocID()
	lElse := b.AllocID()
	lMerge := b.AllocID()
	b.emit(OpSelectionMerge, lMerge, 0)
	b.emit(OpBranchConditional, cond, lThen, lElse)
	b.emit(OpLabel, lThen)
	thenFn()
	b.emit(OpBranch, lMerge)
	b.emit(OpLabel, lElse)
	elseFn()
	b.emit(OpBranch, lMerge)
	b.emit(OpLabel, lMerge)
}

// ForU32 emits a structured loop `for i := start; i < end; i += step { bodyFn(i) }`.
func (b *Builder) ForU32(start, end, step uint32, bodyFn func(iVal uint32)) {
	iVar := b.LocalVarU32(start)
	lHead := b.AllocID()
	lBody := b.AllocID()
	lCont := b.AllocID()
	lMerge := b.AllocID()

	b.emit(OpBranch, lHead)
	b.emit(OpLabel, lHead)
	cur := b.LoadVar(b.TypeU32, iVar)
	cond := b.ULt(cur, end)
	b.emit(OpLoopMerge, lMerge, lCont, 0)
	b.emit(OpBranchConditional, cond, lBody, lMerge)

	b.emit(OpLabel, lBody)
	bodyFn(cur)
	b.emit(OpBranch, lCont)

	b.emit(OpLabel, lCont)
	next := b.IAddU32(b.LoadVar(b.TypeU32, iVar), step)
	b.StoreVar(iVar, next)
	b.emit(OpBranch, lHead)

	b.emit(OpLabel, lMerge)
}

// Build assembles the final SPIR-V binary word slice ready for vkCreateShaderModule.
func (b *Builder) Build() []uint32 {
	out := make([]uint32, 0, 128+len(b.types)+len(b.globals)+len(b.body))

	// 1. SPIR-V Header
	out = append(out, MagicNumber, b.version, 0, b.nextID, 0)

	// 2. Capabilities
	out = append(out, b.caps...)

	// 3. Extended instruction import ("GLSL.std.450")
	extWords := append([]uint32{b.ExtGLSL}, encodeLiteralString("GLSL.std.450")...)
	b.emitTo(&out, OpExtInstImport, extWords...)

	// 4. Memory model
	b.emitTo(&out, OpMemoryModel, AddrModelLogical, MemModelGLSL450)

	// 5. Entry point ("main") + interface variables
	ep := []uint32{ExecModelGLCompute, b.MainID}
	ep = append(ep, encodeLiteralString("main")...)
	ep = append(ep, b.ifaceVars...)
	b.emitTo(&out, OpEntryPoint, ep...)

	// 6. Execution mode: LocalSize(wgX, wgY, 1)
	b.emitTo(&out, OpExecutionMode, b.MainID, ExecModeLocalSize, b.wgX, b.wgY, 1)

	// 7. Decorations
	out = append(out, b.decorations...)

	// 8. Types, Constants & Global Variables
	out = append(out, b.types...)
	out = append(out, b.globals...)

	// 9. Function %main
	b.emitTo(&out, OpFunction, b.TypeVoid, b.MainID, 0, b.TypeFnVoid)
	entryLabel := b.AllocID()
	out[3] = b.nextID // Update bound after allocating entryLabel
	b.emitTo(&out, OpLabel, entryLabel)
	out = append(out, b.localVars...)
	out = append(out, b.body...)
	b.emitTo(&out, OpReturn)
	b.emitTo(&out, OpFunctionEnd)

	return out
}

func encodeLiteralString(s string) []uint32 {
	raw := append([]byte(s), 0)
	for len(raw)%4 != 0 {
		raw = append(raw, 0)
	}
	words := make([]uint32, len(raw)/4)
	for i := range words {
		words[i] = uint32(raw[i*4]) |
			(uint32(raw[i*4+1]) << 8) |
			(uint32(raw[i*4+2]) << 16) |
			(uint32(raw[i*4+3]) << 24)
	}
	return words
}
