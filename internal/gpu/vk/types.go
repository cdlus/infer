package vk

// Core Vulkan 1.0–1.4 opaque handle types (all 64-bit on 64-bit hosts).
type (
	Instance            uintptr
	PhysicalDevice      uintptr
	Device              uintptr
	Queue               uintptr
	DeviceMemory        uint64
	Buffer              uint64
	ShaderModule        uint64
	DescriptorSetLayout uint64
	PipelineLayout      uint64
	Pipeline            uint64
	DescriptorPool      uint64
	DescriptorSet       uint64
	CommandPool         uint64
	CommandBuffer       uintptr
	Fence               uint64
	QueryPool           uint64
	Result              int32
)

const (
	Success        Result = 0
	NotReady       Result = 1
	Timeout        Result = 2
	ErrorOutOfHost Result = -1
	ErrorOutOfDev  Result = -2
	ErrorInitFail  Result = -3
)

// Vulkan StructureType constants.
const (
	STypeApplicationInfo                       uint32 = 0
	STypeInstanceCreateInfo                    uint32 = 1
	STypeDeviceQueueCreateInfo                 uint32 = 2
	STypeDeviceCreateInfo                      uint32 = 3
	STypeSubmitInfo                            uint32 = 4
	STypeMemoryAllocateInfo                    uint32 = 5
	STypeFenceCreateInfo                       uint32 = 8
	STypeQueryPoolCreateInfo                   uint32 = 11
	STypeBufferCreateInfo                      uint32 = 12
	STypeShaderModuleCreateInfo                uint32 = 16
	STypePipelineShaderStageCreateInfo         uint32 = 18
	STypeComputePipelineCreateInfo             uint32 = 29
	STypePipelineLayoutCreateInfo              uint32 = 30
	STypeDescriptorSetLayoutCreateInfo         uint32 = 32
	STypeDescriptorPoolCreateInfo              uint32 = 33
	STypeDescriptorSetAllocateInfo             uint32 = 34
	STypeWriteDescriptorSet                    uint32 = 35
	STypeCommandPoolCreateInfo                 uint32 = 39
	STypeCommandBufferAllocateInfo             uint32 = 40
	STypeCommandBufferBeginInfo                uint32 = 42
	STypeMemoryBarrier                         uint32 = 46
	STypePhysicalDeviceVulkan12Features        uint32 = 51
	STypePhysicalDeviceVulkan13Features        uint32 = 53
	STypePhysicalDeviceFeatures2               uint32 = 1000059000
	STypePhysicalDeviceProperties2             uint32 = 1000059001
	STypePhysicalDeviceSubgroupProperties      uint32 = 1000094000
)

// Queue, Memory, Buffer, Shader, Pipeline, and Barrier bitflags.
const (
	QueueGraphicsBit uint32 = 0x00000001
	QueueComputeBit  uint32 = 0x00000002
	QueueTransferBit uint32 = 0x00000004

	MemoryPropertyDeviceLocalBit  uint32 = 0x00000001
	MemoryPropertyHostVisibleBit  uint32 = 0x00000002
	MemoryPropertyHostCoherentBit uint32 = 0x00000004
	MemoryPropertyHostCachedBit   uint32 = 0x00000008

	BufferUsageTransferSrcBit   uint32 = 0x00000001
	BufferUsageTransferDstBit   uint32 = 0x00000002
	BufferUsageStorageBufferBit uint32 = 0x00000020

	SharingModeExclusive uint32 = 0

	ShaderStageComputeBit uint32 = 0x00000020

	DescriptorTypeStorageBuffer uint32 = 7

	PipelineBindPointCompute uint32 = 1

	CommandPoolCreateResetCommandBufferBit uint32 = 0x00000002
	CommandBufferLevelPrimary              uint32 = 0
	CommandBufferUsageOneTimeSubmitBit     uint32 = 0x00000001
	CommandBufferUsageSimultaneousUseBit   uint32 = 0x00000004

	PipelineStageComputeShaderBit uint32 = 0x00000800
	PipelineStageTransferBit      uint32 = 0x00001000
	PipelineStageBottomOfPipeBit  uint32 = 0x00002000

	AccessShaderReadBit    uint32 = 0x00000020
	AccessShaderWriteBit   uint32 = 0x00000040
	AccessTransferReadBit  uint32 = 0x00000800
	AccessTransferWriteBit uint32 = 0x00001000

	QueryTypeTimestamp       uint32 = 2
	QueryResult64Bit         uint32 = 0x00000001
	QueryResultWaitBit       uint32 = 0x00000002

	PhysicalDeviceTypeIntegratedGPU uint32 = 1
	PhysicalDeviceTypeDiscreteGPU   uint32 = 2
	PhysicalDeviceTypeCPU           uint32 = 4

	SubgroupFeatureBasicBit      uint32 = 0x00000001
	SubgroupFeatureArithmeticBit uint32 = 0x00000004
	SubgroupFeatureShuffleBit    uint32 = 0x00000010

	WholeSize uint64 = ^uint64(0)
)

func MakeAPIVersion(variant, major, minor, patch uint32) uint32 {
	return (variant << 29) | (major << 22) | (minor << 12) | patch
}

// Exact 64-bit ABI Vulkan C struct layouts.

type ApplicationInfo struct {
	SType              uint32
	_                  uint32
	PNext              uintptr
	PApplicationName   *byte
	ApplicationVersion uint32
	_                  uint32
	PEngineName        *byte
	EngineVersion      uint32
	ApiVersion         uint32
}

type InstanceCreateInfo struct {
	SType                   uint32
	_                       uint32
	PNext                   uintptr
	Flags                   uint32
	_                       uint32
	PApplicationInfo        *ApplicationInfo
	EnabledLayerCount       uint32
	_                       uint32
	PpEnabledLayerNames     uintptr
	EnabledExtensionCount   uint32
	_                       uint32
	PpEnabledExtensionNames uintptr
}

// PhysicalDeviceLimits mirrors VkPhysicalDeviceLimits (504 bytes) with exact C ABI layout.
type PhysicalDeviceLimits struct {
	MaxImageDimension1D                             uint32
	MaxImageDimension2D                             uint32
	MaxImageDimension3D                             uint32
	MaxImageDimensionCube                           uint32
	MaxImageArrayLayers                             uint32
	MaxTexelBufferElements                          uint32
	MaxUniformBufferRange                           uint32
	MaxStorageBufferRange                           uint32
	MaxPushConstantsSize                            uint32
	MaxMemoryAllocationCount                        uint32
	MaxSamplerAllocationCount                       uint32
	_pad0                                           uint32
	BufferImageGranularity                          uint64
	SparseAddressSpaceSize                          uint64
	MaxBoundDescriptorSets                          uint32
	MaxPerStageDescriptorSamplers                   uint32
	MaxPerStageDescriptorUniformBuffers             uint32
	MaxPerStageDescriptorStorageBuffers             uint32
	MaxPerStageDescriptorSampledImages              uint32
	MaxPerStageDescriptorStorageImages              uint32
	MaxPerStageDescriptorInputAttachments           uint32
	MaxPerStageResources                            uint32
	MaxDescriptorSetSamplers                        uint32
	MaxDescriptorSetUniformBuffers                  uint32
	MaxDescriptorSetUniformBuffersDynamic           uint32
	MaxDescriptorSetStorageBuffers                  uint32
	MaxDescriptorSetStorageBuffersDynamic           uint32
	MaxDescriptorSetSampledImages                   uint32
	MaxDescriptorSetStorageImages                   uint32
	MaxDescriptorSetInputAttachments                uint32
	MaxVertexInputAttributes                        uint32
	MaxVertexInputBindings                          uint32
	MaxVertexInputAttributeOffset                   uint32
	MaxVertexInputBindingStride                     uint32
	MaxVertexOutputComponents                       uint32
	MaxTessellationGenerationLevel                  uint32
	MaxTessellationPatchSize                        uint32
	MaxTessellationControlPerVertexInputComponents  uint32
	MaxTessellationControlPerVertexOutputComponents uint32
	MaxTessellationControlPerPatchOutputComponents  uint32
	MaxTessellationControlTotalOutputComponents     uint32
	MaxTessellationEvaluationInputComponents        uint32
	MaxTessellationEvaluationOutputComponents       uint32
	MaxGeometryShaderInvocations                    uint32
	MaxGeometryInputComponents                      uint32
	MaxGeometryOutputComponents                     uint32
	MaxGeometryOutputVertices                       uint32
	MaxGeometryTotalOutputComponents                uint32
	MaxFragmentInputComponents                      uint32
	MaxFragmentOutputAttachments                    uint32
	MaxFragmentDualSrcAttachments                   uint32
	MaxFragmentCombinedOutputResources              uint32
	MaxComputeSharedMemorySize                      uint32
	MaxComputeWorkGroupCount                        [3]uint32
	MaxComputeWorkGroupInvocations                  uint32
	MaxComputeWorkGroupSize                         [3]uint32
	SubPixelPrecisionBits                           uint32
	SubTexelPrecisionBits                           uint32
	MipmapPrecisionBits                             uint32
	MaxDrawIndexedIndexValue                        uint32
	MaxDrawIndirectCount                            uint32
	MaxSamplerLodBias                               float32
	MaxSamplerAnisotropy                            float32
	MaxViewports                                    uint32
	MaxViewportDimensions                           [2]uint32
	ViewportBoundsRange                             [2]float32
	ViewportSubPixelBits                            uint32
	_pad1                                           uint32
	MinMemoryMapAlignment                           uintptr
	MinTexelBufferOffsetAlignment                   uint64
	MinUniformBufferOffsetAlignment                 uint64
	MinStorageBufferOffsetAlignment                 uint64
	MinTexelOffset                                  int32
	MaxTexelOffset                                  uint32
	MinTexelGatherOffset                            int32
	MaxTexelGatherOffset                            uint32
	MinInterpolationOffset                          float32
	MaxInterpolationOffset                          float32
	SubPixelInterpolationOffsetBits                 uint32
	MaxFramebufferWidth                             uint32
	MaxFramebufferHeight                            uint32
	MaxFramebufferLayers                            uint32
	FramebufferColorSampleCounts                    uint32
	FramebufferDepthSampleCounts                    uint32
	FramebufferStencilSampleCounts                  uint32
	FramebufferNoAttachmentsSampleCounts            uint32
	MaxColorAttachments                             uint32
	SampledImageColorSampleCounts                   uint32
	SampledImageIntegerSampleCounts                 uint32
	SampledImageDepthSampleCounts                   uint32
	SampledImageStencilSampleCounts                 uint32
	StorageImageSampleCounts                        uint32
	MaxSampleMaskWords                              uint32
	TimestampComputeAndGraphics                     uint32
	TimestampPeriod                                 float32
	MaxClipDistances                                uint32
	MaxCullDistances                                uint32
	MaxCombinedClipAndCullDistances                 uint32
	DiscreteQueuePriorities                         uint32
	PointSizeRange                                  [2]float32
	LineWidthRange                                  [2]float32
	PointSizeGranularity                            float32
	LineWidthGranularity                            float32
	StrictLines                                     uint32
	StandardSampleLocations                         uint32
	OptimalBufferCopyOffsetAlignment                uint64
	OptimalBufferCopyRowPitchAlignment              uint64
	NonCoherentAtomSize                             uint64
}

// PhysicalDeviceProperties holds the exact 824-byte VkPhysicalDeviceProperties struct.
type PhysicalDeviceProperties struct {
	ApiVersion        uint32
	DriverVersion     uint32
	VendorID          uint32
	DeviceID          uint32
	DeviceType        uint32
	DeviceName        [256]byte
	PipelineCacheUUID [16]byte
	_pad0             uint32
	Limits            PhysicalDeviceLimits
	SparseRaw         [24]byte
}

func (p *PhysicalDeviceProperties) MaxPushConstantsSize() uint32 {
	return p.Limits.MaxPushConstantsSize
}

func (p *PhysicalDeviceProperties) MaxComputeSharedMemorySize() uint32 {
	return p.Limits.MaxComputeSharedMemorySize
}

func (p *PhysicalDeviceProperties) MaxComputeWorkGroupInvocations() uint32 {
	return p.Limits.MaxComputeWorkGroupInvocations
}

func (p *PhysicalDeviceProperties) MaxComputeWorkGroupSize() [3]uint32 {
	return p.Limits.MaxComputeWorkGroupSize
}

func (p *PhysicalDeviceProperties) MinStorageBufferOffsetAlignment() uint64 {
	return p.Limits.MinStorageBufferOffsetAlignment
}

func (p *PhysicalDeviceProperties) TimestampPeriod() float32 {
	return p.Limits.TimestampPeriod
}

type PhysicalDeviceProperties2 struct {
	SType      uint32
	_          uint32
	PNext      uintptr
	Properties PhysicalDeviceProperties
}

type PhysicalDeviceSubgroupProperties struct {
	SType                     uint32
	_                         uint32
	PNext                     uintptr
	SubgroupSize              uint32
	SupportedStages           uint32
	SupportedOperations       uint32
	QuadOperationsInAllStages uint32
}

type PhysicalDeviceVulkan12Features struct {
	SType                                              uint32
	_                                                  uint32
	PNext                                              uintptr
	SamplerMirrorClampToEdge                           uint32
	DrawIndirectCount                                  uint32
	StorageBuffer8BitAccess                            uint32
	UniformAndStorageBuffer8BitAccess                  uint32
	StoragePushConstant8                               uint32
	ShaderBufferInt64Atomics                           uint32
	ShaderSharedInt64Atomics                           uint32
	ShaderFloat16                                      uint32
	ShaderInt8                                         uint32
	DescriptorIndexing                                 uint32
	ShaderInputAttachmentArrayDynamicIndexing          uint32
	ShaderUniformTexelBufferArrayDynamicIndexing       uint32
	ShaderStorageTexelBufferArrayDynamicIndexing       uint32
	ShaderUniformBufferArrayNonUniformIndexing         uint32
	ShaderSampledImageArrayNonUniformIndexing          uint32
	ShaderStorageBufferArrayNonUniformIndexing         uint32
	ShaderStorageImageArrayNonUniformIndexing          uint32
	ShaderInputAttachmentArrayNonUniformIndexing       uint32
	ShaderUniformTexelBufferArrayNonUniformIndexing    uint32
	ShaderStorageTexelBufferArrayNonUniformIndexing    uint32
	DescriptorBindingUniformBufferUpdateAfterBind      uint32
	DescriptorBindingSampledImageUpdateAfterBind       uint32
	DescriptorBindingStorageImageUpdateAfterBind       uint32
	DescriptorBindingStorageBufferUpdateAfterBind      uint32
	DescriptorBindingUniformTexelBufferUpdateAfterBind uint32
	DescriptorBindingStorageTexelBufferUpdateAfterBind uint32
	DescriptorBindingUpdateUnusedWhilePending          uint32
	DescriptorBindingPartiallyBound                    uint32
	DescriptorBindingVariableDescriptorCount           uint32
	RuntimeDescriptorArray                             uint32
	SamplerFilterMinmax                                uint32
	ScalarBlockLayout                                  uint32
	ImagelessFramebuffer                               uint32
	UniformBufferStandardLayout                        uint32
	ShaderSubgroupExtendedTypes                        uint32
	SeparateDepthStencilLayouts                        uint32
	HostQueryReset                                     uint32
	TimelineSemaphore                                  uint32
	BufferDeviceAddress                                uint32
	BufferDeviceAddressCaptureReplay                   uint32
	BufferDeviceAddressMultiDevice                     uint32
	VulkanMemoryModel                                  uint32
	VulkanMemoryModelDeviceScope                       uint32
	VulkanMemoryModelAvailabilityVisibilityChains      uint32
	ShaderOutputViewportIndex                          uint32
	ShaderOutputLayer                                  uint32
	SubgroupBroadcastDynamicId                         uint32
}

type PhysicalDeviceVulkan13Features struct {
	SType                                              uint32
	_                                                  uint32
	PNext                                              uintptr
	RobustImageAccess                                  uint32
	InlineUniformBlock                                 uint32
	DescriptorBindingInlineUniformBlockUpdateAfterBind uint32
	PipelineCreationCacheControl                       uint32
	PrivateData                                        uint32
	ShaderDemoteToHelperInvocation                     uint32
	ShaderTerminateInvocation                          uint32
	SubgroupSizeControl                                uint32
	ComputeFullSubgroups                               uint32
	Synchronization2                                   uint32
	TextureCompressionASTC_HDR                         uint32
	ShaderZeroInitializeWorkgroupMemory                uint32
	DynamicRendering                                   uint32
	ShaderIntegerDotProduct                            uint32
	Maintenance4                                       uint32
}

type PhysicalDeviceFeatures2 struct {
	SType    uint32
	_        uint32
	PNext    uintptr
	Features [55]uint32 // VkPhysicalDeviceFeatures (55 VkBool32 fields)
}

type QueueFamilyProperties struct {
	QueueFlags                  uint32
	QueueCount                  uint32
	TimestampValidBits          uint32
	MinImageTransferGranularity [3]uint32
}

type MemoryType struct {
	PropertyFlags uint32
	HeapIndex     uint32
}

type MemoryHeap struct {
	Size  uint64
	Flags uint32
	_     uint32
}

type PhysicalDeviceMemoryProperties struct {
	MemoryTypeCount uint32
	MemoryTypes     [32]MemoryType
	MemoryHeapCount uint32
	MemoryHeaps     [16]MemoryHeap
}

type DeviceQueueCreateInfo struct {
	SType            uint32
	_                uint32
	PNext            uintptr
	Flags            uint32
	QueueFamilyIndex uint32
	QueueCount       uint32
	_                uint32
	PQueuePriorities *float32
}

type DeviceCreateInfo struct {
	SType                   uint32
	_                       uint32
	PNext                   uintptr
	Flags                   uint32
	QueueCreateInfoCount    uint32
	PQueueCreateInfos       *DeviceQueueCreateInfo
	EnabledLayerCount       uint32
	_                       uint32
	PpEnabledLayerNames     uintptr
	EnabledExtensionCount   uint32
	_                       uint32
	PpEnabledExtensionNames uintptr
	PEnabledFeatures        uintptr
}

type BufferCreateInfo struct {
	SType                 uint32
	_                     uint32
	PNext                 uintptr
	Flags                 uint32
	_                     uint32
	Size                  uint64
	Usage                 uint32
	SharingMode           uint32
	QueueFamilyIndexCount uint32
	_                     uint32
	PQueueFamilyIndices   *uint32
}

type MemoryRequirements struct {
	Size           uint64
	Alignment      uint64
	MemoryTypeBits uint32
	_              uint32
}

type MemoryAllocateInfo struct {
	SType           uint32
	_               uint32
	PNext           uintptr
	AllocationSize  uint64
	MemoryTypeIndex uint32
	_               uint32
}

type ShaderModuleCreateInfo struct {
	SType    uint32
	_        uint32
	PNext    uintptr
	Flags    uint32
	_        uint32
	CodeSize uintptr
	PCode    *uint32
}

type DescriptorSetLayoutBinding struct {
	Binding            uint32
	DescriptorType     uint32
	DescriptorCount    uint32
	StageFlags         uint32
	PImmutableSamplers uintptr
}

type DescriptorSetLayoutCreateInfo struct {
	SType        uint32
	_            uint32
	PNext        uintptr
	Flags        uint32
	BindingCount uint32
	PBindings    *DescriptorSetLayoutBinding
}

type PushConstantRange struct {
	StageFlags uint32
	Offset     uint32
	Size       uint32
}

type PipelineLayoutCreateInfo struct {
	SType                  uint32
	_                      uint32
	PNext                  uintptr
	Flags                  uint32
	SetLayoutCount         uint32
	PSetLayouts            *DescriptorSetLayout
	PushConstantRangeCount uint32
	_                      uint32
	PPushConstantRanges    *PushConstantRange
}

type PipelineShaderStageCreateInfo struct {
	SType               uint32
	_                   uint32
	PNext               uintptr
	Flags               uint32
	Stage               uint32
	Module              ShaderModule
	PName               *byte
	PSpecializationInfo uintptr
}

type ComputePipelineCreateInfo struct {
	SType              uint32
	_                  uint32
	PNext              uintptr
	Flags              uint32
	_                  uint32
	Stage              PipelineShaderStageCreateInfo
	Layout             PipelineLayout
	BasePipelineHandle Pipeline
	BasePipelineIndex  int32
	_                  uint32
}

type DescriptorPoolSize struct {
	Type            uint32
	DescriptorCount uint32
}

type DescriptorPoolCreateInfo struct {
	SType         uint32
	_             uint32
	PNext         uintptr
	Flags         uint32
	MaxSets       uint32
	PoolSizeCount uint32
	_             uint32
	PPoolSizes    *DescriptorPoolSize
}

type DescriptorSetAllocateInfo struct {
	SType              uint32
	_                  uint32
	PNext              uintptr
	DescriptorPool     DescriptorPool
	DescriptorSetCount uint32
	_                  uint32
	PSetLayouts        *DescriptorSetLayout
}

type DescriptorBufferInfo struct {
	Buffer Buffer
	Offset uint64
	Range  uint64
}

type WriteDescriptorSet struct {
	SType            uint32
	_                uint32
	PNext            uintptr
	DstSet           DescriptorSet
	DstBinding       uint32
	DstArrayElement  uint32
	DescriptorCount  uint32
	DescriptorType   uint32
	PImageInfo       uintptr
	PBufferInfo      *DescriptorBufferInfo
	PTexelBufferView uintptr
}

type CommandPoolCreateInfo struct {
	SType            uint32
	_                uint32
	PNext            uintptr
	Flags            uint32
	QueueFamilyIndex uint32
}

type CommandBufferAllocateInfo struct {
	SType              uint32
	_                  uint32
	PNext              uintptr
	CommandPool        CommandPool
	Level              uint32
	CommandBufferCount uint32
}

type CommandBufferBeginInfo struct {
	SType            uint32
	_                uint32
	PNext            uintptr
	Flags            uint32
	_                uint32
	PInheritanceInfo uintptr
}

type MemoryBarrier struct {
	SType         uint32
	_             uint32
	PNext         uintptr
	SrcAccessMask uint32
	DstAccessMask uint32
}

type SubmitInfo struct {
	SType                uint32
	_                    uint32
	PNext                uintptr
	WaitSemaphoreCount   uint32
	_                    uint32
	PWaitSemaphores      uintptr
	PWaitDstStageMask    uintptr
	CommandBufferCount   uint32
	_                    uint32
	PCommandBuffers      *CommandBuffer
	SignalSemaphoreCount uint32
	_                    uint32
	PSignalSemaphores    uintptr
}

type FenceCreateInfo struct {
	SType uint32
	_     uint32
	PNext uintptr
	Flags uint32
	_     uint32
}

type QueryPoolCreateInfo struct {
	SType              uint32
	_                  uint32
	PNext              uintptr
	Flags              uint32
	QueryType          uint32
	QueryCount         uint32
	PipelineStatistics uint32
}

type BufferCopy struct {
	SrcOffset uint64
	DstOffset uint64
	Size      uint64
}
