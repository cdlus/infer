//go:build windows

package vk

import (
	"fmt"
	"strings"
	"unsafe"
)

// GPUInfo summarizes the hardware capabilities queried directly from the physical GPU.
type GPUInfo struct {
	Name                 string
	VendorID             uint32
	DeviceType           uint32
	APIVersion           uint32
	SubgroupSize         uint32
	SubgroupArithmetic   bool
	SubgroupShuffle      bool
	MaxWorkGroupInvoc    uint32
	MaxSharedMemBytes    uint32
	MaxPushConstantBytes  uint32
	MaxStorageBufferRange uint32
	MinStorageBufAlign    uint64
	TimestampPeriodNs    float32
	HasIntegerDotProduct bool
	HasFloat16           bool
	HasInt8              bool
	UnifiedMemory        bool
	DeviceLocalHeapBytes uint64
}

// BufferAlloc represents a GPU storage buffer with optional persistent CPU mapping
// (zero-copy on unified-memory GPUs like Adreno X1-85 / Apple / AMD APU / Intel iGPU).
type BufferAlloc struct {
	Buffer  Buffer
	Memory  DeviceMemory
	Size    uint64
	Mapped  []byte // non-nil when HOST_VISIBLE
	HostPtr uintptr
	IsLocal bool
}

// ComputeKernel is a compiled GPU compute pipeline ready for zero-allocation dispatch.
type ComputeKernel struct {
	Module       ShaderModule
	SetLayout    DescriptorSetLayout
	PipeLayout   PipelineLayout
	Pipeline     Pipeline
	PushBytes    uint32
	BindingCount uint32
}

// Context holds an active Vulkan 1.4 compute-only GPU session (zero graphics pipelines!).
type Context struct {
	Instance    Instance
	PhysDev     PhysicalDevice
	Device      Device
	Queue       Queue
	QueueFamily uint32
	Info        GPUInfo
	MemProps    PhysicalDeviceMemoryProperties
	CmdPool     CommandPool
	DescPool    DescriptorPool
	Fence       Fence
	QueryPool   QueryPool
	p           deviceProcs

	// Pre-allocated command buffer and barrier structs so runtime execution allocates 0 bytes!
	DefaultCmd    CommandBuffer
	submitCmd     CommandBuffer
	computeBar    MemoryBarrier
	submitInfo    SubmitInfo
	beginOneTime  CommandBufferBeginInfo
	beginReuse    CommandBufferBeginInfo
}

var (
	cStrAppName = [16]byte{'g', 'o', '-', 'i', 'n', 'f', 'e', 'r', 0}
	cStrMain    = [8]byte{'m', 'a', 'i', 'n', 0}
)

// Init initializes a compute-only Vulkan context on the fastest native GPU available.
func Init() (*Context, error) {
	if !Available() {
		return nil, fmt.Errorf("vk: vulkan-1.dll not available")
	}

	appInfo := ApplicationInfo{
		SType:            STypeApplicationInfo,
		PApplicationName: &cStrAppName[0],
		PEngineName:      &cStrAppName[0],
		ApiVersion:       MakeAPIVersion(0, 1, 3, 0),
	}
	instCI := InstanceCreateInfo{
		SType:            STypeInstanceCreateInfo,
		PApplicationInfo: &appInfo,
	}
	var inst Instance
	if res := Result(call(procCreateInstance.Addr(), uintptr(unsafe.Pointer(&instCI)), 0, uintptr(unsafe.Pointer(&inst)))); res != Success {
		// Fallback to Vulkan 1.1 if driver is older than 1.3
		appInfo.ApiVersion = MakeAPIVersion(0, 1, 1, 0)
		if res = Result(call(procCreateInstance.Addr(), uintptr(unsafe.Pointer(&instCI)), 0, uintptr(unsafe.Pointer(&inst)))); res != Success {
			return nil, fmt.Errorf("vkCreateInstance failed: %d", res)
		}
	}

	// Enumerate physical devices
	var devCount uint32
	call(procEnumeratePhysicalDevs.Addr(), uintptr(inst), uintptr(unsafe.Pointer(&devCount)), 0)
	if devCount == 0 {
		call(procDestroyInstance.Addr(), uintptr(inst), 0)
		return nil, fmt.Errorf("vk: no Vulkan physical devices found")
	}
	physDevs := make([]PhysicalDevice, devCount)
	if res := Result(call(procEnumeratePhysicalDevs.Addr(), uintptr(inst), uintptr(unsafe.Pointer(&devCount)), uintptr(unsafe.Pointer(&physDevs[0])))); res != Success {
		call(procDestroyInstance.Addr(), uintptr(inst), 0)
		return nil, fmt.Errorf("vkEnumeratePhysicalDevices failed: %d", res)
	}

	// Score devices: prefer native DISCRETE_GPU > native INTEGRATED_GPU (non-Dozen) > Dozen > CPU
	bestIdx := -1
	bestScore := -1
	var bestInfo GPUInfo
	var bestMemProps PhysicalDeviceMemoryProperties
	var bestQueueFam uint32
	var bestV12 PhysicalDeviceVulkan12Features
	var bestV13 PhysicalDeviceVulkan13Features

	for idx, pd := range physDevs {
		var subProps PhysicalDeviceSubgroupProperties
		subProps.SType = STypePhysicalDeviceSubgroupProperties
		var props2 PhysicalDeviceProperties2
		props2.SType = STypePhysicalDeviceProperties2
		props2.PNext = uintptr(unsafe.Pointer(&subProps))

		if procGetPhysicalDevProps2.Find() == nil {
			call(procGetPhysicalDevProps2.Addr(), uintptr(pd), uintptr(unsafe.Pointer(&props2)))
		} else {
			call(procGetPhysicalDevProps.Addr(), uintptr(pd), uintptr(unsafe.Pointer(&props2.Properties)))
		}
		pr := &props2.Properties
		name := cString(pr.DeviceName[:])

		// Find best compute queue family (prefer dedicated async compute queue without graphics bit!)
		var qCount uint32
		call(procGetPhysicalDevQueueFam.Addr(), uintptr(pd), uintptr(unsafe.Pointer(&qCount)), 0)
		if qCount == 0 {
			continue
		}
		qFams := make([]QueueFamilyProperties, qCount)
		call(procGetPhysicalDevQueueFam.Addr(), uintptr(pd), uintptr(unsafe.Pointer(&qCount)), uintptr(unsafe.Pointer(&qFams[0])))

		qIdx := -1
		for qi, qf := range qFams {
			if qf.QueueFlags&QueueComputeBit != 0 {
				if qIdx < 0 || (qf.QueueFlags&QueueGraphicsBit == 0) {
					qIdx = qi
					if qf.QueueFlags&QueueGraphicsBit == 0 {
						break // Dedicated pure compute queue!
					}
				}
			}
		}
		if qIdx < 0 {
			continue
		}

		// Query Vulkan 1.2 & 1.3 compute features
		var v13 PhysicalDeviceVulkan13Features
		v13.SType = STypePhysicalDeviceVulkan13Features
		var v12 PhysicalDeviceVulkan12Features
		v12.SType = STypePhysicalDeviceVulkan12Features
		v12.PNext = uintptr(unsafe.Pointer(&v13))
		var feats2 PhysicalDeviceFeatures2
		feats2.SType = STypePhysicalDeviceFeatures2
		if pr.ApiVersion >= MakeAPIVersion(0, 1, 2, 0) && procGetPhysicalDevFeats2.Find() == nil {
			if pr.ApiVersion >= MakeAPIVersion(0, 1, 3, 0) {
				feats2.PNext = uintptr(unsafe.Pointer(&v12))
			} else {
				v12.PNext = 0
				feats2.PNext = uintptr(unsafe.Pointer(&v12))
			}
			call(procGetPhysicalDevFeats2.Addr(), uintptr(pd), uintptr(unsafe.Pointer(&feats2)))
		}

		var memProps PhysicalDeviceMemoryProperties
		call(procGetPhysicalDevMemProps.Addr(), uintptr(pd), uintptr(unsafe.Pointer(&memProps)))

		unified := false
		var devLocalBytes uint64
		for i := uint32(0); i < memProps.MemoryTypeCount; i++ {
			fl := memProps.MemoryTypes[i].PropertyFlags
			if fl&(MemoryPropertyDeviceLocalBit|MemoryPropertyHostVisibleBit|MemoryPropertyHostCoherentBit) ==
				(MemoryPropertyDeviceLocalBit|MemoryPropertyHostVisibleBit|MemoryPropertyHostCoherentBit) {
				unified = true
			}
		}
		for i := uint32(0); i < memProps.MemoryHeapCount; i++ {
			if memProps.MemoryHeaps[i].Flags&1 != 0 && memProps.MemoryHeaps[i].Size > devLocalBytes {
				devLocalBytes = memProps.MemoryHeaps[i].Size
			}
		}

		score := 0
		switch pr.DeviceType {
		case PhysicalDeviceTypeDiscreteGPU:
			score += 1000
		case PhysicalDeviceTypeIntegratedGPU:
			score += 500
		case PhysicalDeviceTypeCPU:
			score += 10
		}
		// Strongly prefer native vendor Vulkan ICD over Microsoft Direct3D12 (Dozen) translation layer!
		if strings.Contains(strings.ToLower(name), "direct3d12") || strings.Contains(strings.ToLower(name), "dozen") {
			score -= 300
		}
		if v13.ShaderIntegerDotProduct != 0 {
			score += 100
		}
		if pr.ApiVersion >= MakeAPIVersion(0, 1, 3, 0) {
			score += 50
		}

		if score > bestScore {
			bestScore = score
			bestIdx = idx
			bestQueueFam = uint32(qIdx)
			bestMemProps = memProps
			bestV12 = v12
			bestV13 = v13
			subSz := subProps.SubgroupSize
			if subSz == 0 {
				subSz = 32
			}
			align := pr.MinStorageBufferOffsetAlignment()
			if align == 0 {
				align = 64
			}
			bestInfo = GPUInfo{
				Name:                 name,
				VendorID:             pr.VendorID,
				DeviceType:           pr.DeviceType,
				APIVersion:           pr.ApiVersion,
				SubgroupSize:         subSz,
				SubgroupArithmetic:   subProps.SupportedOperations&SubgroupFeatureArithmeticBit != 0,
				SubgroupShuffle:      subProps.SupportedOperations&SubgroupFeatureShuffleBit != 0,
				MaxWorkGroupInvoc:    pr.MaxComputeWorkGroupInvocations(),
				MaxSharedMemBytes:    pr.MaxComputeSharedMemorySize(),
				MaxPushConstantBytes:  pr.MaxPushConstantsSize(),
				MaxStorageBufferRange: pr.Limits.MaxStorageBufferRange,
				MinStorageBufAlign:    align,
				TimestampPeriodNs:    pr.TimestampPeriod(),
				HasIntegerDotProduct: v13.ShaderIntegerDotProduct != 0,
				HasFloat16:           v12.ShaderFloat16 != 0,
				HasInt8:              v12.ShaderInt8 != 0,
				UnifiedMemory:        unified,
				DeviceLocalHeapBytes: devLocalBytes,
			}
		}
	}

	if bestIdx < 0 {
		call(procDestroyInstance.Addr(), uintptr(inst), 0)
		return nil, fmt.Errorf("vk: no compute-capable GPU found")
	}
	physDev := physDevs[bestIdx]

	// Create logical compute device enabling Vulkan 1.2/1.3 compute features supported by this GPU.
	prio := float32(1.0)
	qCI := DeviceQueueCreateInfo{
		SType:            STypeDeviceQueueCreateInfo,
		QueueFamilyIndex: bestQueueFam,
		QueueCount:       1,
		PQueuePriorities: &prio,
	}
	devCI := DeviceCreateInfo{
		SType:                STypeDeviceCreateInfo,
		QueueCreateInfoCount: 1,
		PQueueCreateInfos:    &qCI,
	}

	// Chain enabled Vulkan 1.2 / 1.3 feature structs (ONLY enable features the GPU reported!)
	var en13 PhysicalDeviceVulkan13Features
	var en12 PhysicalDeviceVulkan12Features
	if bestInfo.APIVersion >= MakeAPIVersion(0, 1, 3, 0) {
		en13.SType = STypePhysicalDeviceVulkan13Features
		en13.ShaderIntegerDotProduct = bestV13.ShaderIntegerDotProduct
		en12.SType = STypePhysicalDeviceVulkan12Features
		en12.PNext = uintptr(unsafe.Pointer(&en13))
		en12.ShaderFloat16 = bestV12.ShaderFloat16
		en12.ShaderInt8 = bestV12.ShaderInt8
		en12.StorageBuffer8BitAccess = bestV12.StorageBuffer8BitAccess
		devCI.PNext = uintptr(unsafe.Pointer(&en12))
	} else if bestInfo.APIVersion >= MakeAPIVersion(0, 1, 2, 0) {
		en12.SType = STypePhysicalDeviceVulkan12Features
		en12.ShaderFloat16 = bestV12.ShaderFloat16
		en12.ShaderInt8 = bestV12.ShaderInt8
		en12.StorageBuffer8BitAccess = bestV12.StorageBuffer8BitAccess
		devCI.PNext = uintptr(unsafe.Pointer(&en12))
	}

	var dev Device
	if res := Result(call(procCreateDevice.Addr(), uintptr(physDev), uintptr(unsafe.Pointer(&devCI)), 0, uintptr(unsafe.Pointer(&dev)))); res != Success {
		call(procDestroyInstance.Addr(), uintptr(inst), 0)
		return nil, fmt.Errorf("vkCreateDevice(%s) failed: %d", bestInfo.Name, res)
	}

	procs, err := loadAllDeviceProcs(dev)
	if err != nil {
		call(procDestroyInstance.Addr(), uintptr(inst), 0)
		return nil, err
	}

	var queue Queue
	call(procs.getDeviceQueue, uintptr(dev), uintptr(bestQueueFam), 0, uintptr(unsafe.Pointer(&queue)))

	// Create command pool (resettable command buffers)
	cpCI := CommandPoolCreateInfo{
		SType:            STypeCommandPoolCreateInfo,
		Flags:            CommandPoolCreateResetCommandBufferBit,
		QueueFamilyIndex: bestQueueFam,
	}
	var cmdPool CommandPool
	if res := Result(call(procs.createCommandPool, uintptr(dev), uintptr(unsafe.Pointer(&cpCI)), 0, uintptr(unsafe.Pointer(&cmdPool)))); res != Success {
		return nil, fmt.Errorf("vkCreateCommandPool failed: %d", res)
	}

	// Allocate default primary command buffer
	cbAI := CommandBufferAllocateInfo{
		SType:              STypeCommandBufferAllocateInfo,
		CommandPool:        cmdPool,
		Level:              CommandBufferLevelPrimary,
		CommandBufferCount: 1,
	}
	var defaultCmd CommandBuffer
	if res := Result(call(procs.allocateCommandBuffers, uintptr(dev), uintptr(unsafe.Pointer(&cbAI)), uintptr(unsafe.Pointer(&defaultCmd)))); res != Success {
		return nil, fmt.Errorf("vkAllocateCommandBuffers failed: %d", res)
	}

	// Create generous descriptor pool for compute storage buffers (supports multi-window >128 MiB models!)
	dpSize := DescriptorPoolSize{
		Type:            DescriptorTypeStorageBuffer,
		DescriptorCount: 8192,
	}
	dpCI := DescriptorPoolCreateInfo{
		SType:         STypeDescriptorPoolCreateInfo,
		MaxSets:       2048,
		PoolSizeCount: 1,
		PPoolSizes:    &dpSize,
	}
	var descPool DescriptorPool
	if res := Result(call(procs.createDescriptorPool, uintptr(dev), uintptr(unsafe.Pointer(&dpCI)), 0, uintptr(unsafe.Pointer(&descPool)))); res != Success {
		return nil, fmt.Errorf("vkCreateDescriptorPool failed: %d", res)
	}

	// Create reusable submission fence
	fCI := FenceCreateInfo{SType: STypeFenceCreateInfo}
	var fence Fence
	if res := Result(call(procs.createFence, uintptr(dev), uintptr(unsafe.Pointer(&fCI)), 0, uintptr(unsafe.Pointer(&fence)))); res != Success {
		return nil, fmt.Errorf("vkCreateFence failed: %d", res)
	}

	// Create hardware GPU timestamp query pool (64 timestamps for exact GPU profiling!)
	qpCI := QueryPoolCreateInfo{
		SType:      STypeQueryPoolCreateInfo,
		QueryType:  QueryTypeTimestamp,
		QueryCount: 64,
	}
	var qPool QueryPool
	if res := Result(call(procs.createQueryPool, uintptr(dev), uintptr(unsafe.Pointer(&qpCI)), 0, uintptr(unsafe.Pointer(&qPool)))); res != Success {
		qPool = 0 // Optional if timestamps unsupported
	}

	ctx := &Context{
		Instance:    inst,
		PhysDev:     physDev,
		Device:      dev,
		Queue:       queue,
		QueueFamily: bestQueueFam,
		Info:        bestInfo,
		MemProps:    bestMemProps,
		CmdPool:     cmdPool,
		DescPool:    descPool,
		Fence:       fence,
		QueryPool:   qPool,
		p:           procs,
		DefaultCmd:  defaultCmd,
		computeBar: MemoryBarrier{
			SType:         STypeMemoryBarrier,
			SrcAccessMask: AccessShaderWriteBit,
			DstAccessMask: AccessShaderReadBit | AccessShaderWriteBit,
		},
		beginOneTime: CommandBufferBeginInfo{
			SType: STypeCommandBufferBeginInfo,
			Flags: CommandBufferUsageOneTimeSubmitBit,
		},
		beginReuse: CommandBufferBeginInfo{
			SType: STypeCommandBufferBeginInfo,
			Flags: CommandBufferUsageSimultaneousUseBit,
		},
	}
	ctx.submitInfo = SubmitInfo{
		SType:              STypeSubmitInfo,
		CommandBufferCount: 1,
		PCommandBuffers:    &ctx.submitCmd,
	}
	return ctx, nil
}

// Close releases all core Vulkan resources.
func (c *Context) Close() {
	if c.Device != 0 {
		call(c.p.queueWaitIdle, uintptr(c.Queue))
		if c.QueryPool != 0 {
			call(c.p.destroyQueryPool, uintptr(c.Device), uintptr(c.QueryPool), 0)
		}
		if c.Fence != 0 {
			call(c.p.destroyFence, uintptr(c.Device), uintptr(c.Fence), 0)
		}
		if c.DescPool != 0 {
			call(c.p.destroyDescriptorPool, uintptr(c.Device), uintptr(c.DescPool), 0)
		}
		if c.CmdPool != 0 {
			call(c.p.destroyCommandPool, uintptr(c.Device), uintptr(c.CmdPool), 0)
		}
		call(c.p.destroyDevice, uintptr(c.Device), 0)
		c.Device = 0
	}
	if c.Instance != 0 {
		call(procDestroyInstance.Addr(), uintptr(c.Instance), 0)
		c.Instance = 0
	}
}

// AllocBuffer allocates a GPU storage buffer. If hostVisible is true, prefers
// DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (zero-copy unified memory on Adreno/APUs!)
// and maps it persistently so runtime reads/writes do 0 allocations.
func (c *Context) AllocBuffer(size uint64, hostVisible bool) (*BufferAlloc, error) {
	if size < 64 {
		size = 64
	}
	// Align size up to 64 bytes
	size = (size + 63) &^ 63

	bCI := BufferCreateInfo{
		SType:       STypeBufferCreateInfo,
		Size:        size,
		Usage:       BufferUsageStorageBufferBit | BufferUsageTransferSrcBit | BufferUsageTransferDstBit,
		SharingMode: SharingModeExclusive,
	}
	var buf Buffer
	if res := Result(call(c.p.createBuffer, uintptr(c.Device), uintptr(unsafe.Pointer(&bCI)), 0, uintptr(unsafe.Pointer(&buf)))); res != Success {
		return nil, fmt.Errorf("vkCreateBuffer(%d) failed: %d", size, res)
	}

	var req MemoryRequirements
	call(c.p.getBufferMemoryRequirements, uintptr(c.Device), uintptr(buf), uintptr(unsafe.Pointer(&req)))

	memIdx, isLocal := c.findMemoryType(req.MemoryTypeBits, hostVisible)
	if memIdx < 0 {
		call(c.p.destroyBuffer, uintptr(c.Device), uintptr(buf), 0)
		return nil, fmt.Errorf("vk: no suitable memory type (bits=0x%x hostVisible=%v)", req.MemoryTypeBits, hostVisible)
	}

	ai := MemoryAllocateInfo{
		SType:           STypeMemoryAllocateInfo,
		AllocationSize:  req.Size,
		MemoryTypeIndex: uint32(memIdx),
	}
	var mem DeviceMemory
	if res := Result(call(c.p.allocateMemory, uintptr(c.Device), uintptr(unsafe.Pointer(&ai)), 0, uintptr(unsafe.Pointer(&mem)))); res != Success {
		call(c.p.destroyBuffer, uintptr(c.Device), uintptr(buf), 0)
		return nil, fmt.Errorf("vkAllocateMemory(%d) failed: %d", req.Size, res)
	}
	if res := Result(call(c.p.bindBufferMemory, uintptr(c.Device), uintptr(buf), uintptr(mem), 0)); res != Success {
		call(c.p.freeMemory, uintptr(c.Device), uintptr(mem), 0)
		call(c.p.destroyBuffer, uintptr(c.Device), uintptr(buf), 0)
		return nil, fmt.Errorf("vkBindBufferMemory failed: %d", res)
	}

	ba := &BufferAlloc{
		Buffer:  buf,
		Memory:  mem,
		Size:    size,
		IsLocal: isLocal,
	}

	if hostVisible {
		var ptr uintptr
		if res := Result(call(c.p.mapMemory, uintptr(c.Device), uintptr(mem), 0, uintptr(size), 0, uintptr(unsafe.Pointer(&ptr)))); res != Success {
			c.FreeBuffer(ba)
			return nil, fmt.Errorf("vkMapMemory failed: %d", res)
		}
		type sliceHeader struct {
			Data uintptr
			Len  int
			Cap  int
		}
		sh := sliceHeader{Data: ptr, Len: int(size), Cap: int(size)}
		ba.HostPtr = ptr
		ba.Mapped = *(*[]byte)(unsafe.Pointer(&sh))
	}
	return ba, nil
}

// FreeBuffer unmaps and frees a GPU buffer.
func (c *Context) FreeBuffer(b *BufferAlloc) {
	if b == nil {
		return
	}
	if b.HostPtr != 0 {
		call(c.p.unmapMemory, uintptr(c.Device), uintptr(b.Memory))
		b.HostPtr = 0
		b.Mapped = nil
	}
	if b.Buffer != 0 {
		call(c.p.destroyBuffer, uintptr(c.Device), uintptr(b.Buffer), 0)
		b.Buffer = 0
	}
	if b.Memory != 0 {
		call(c.p.freeMemory, uintptr(c.Device), uintptr(b.Memory), 0)
		b.Memory = 0
	}
}

func (c *Context) findMemoryType(typeBits uint32, hostVisible bool) (int, bool) {
	// Preference order for hostVisible:
	//   1) DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (best on unified memory GPUs!)
	//   2) DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
	//   3) HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
	//   4) HOST_VISIBLE | HOST_COHERENT
	var prefs []uint32
	if hostVisible {
		prefs = []uint32{
			MemoryPropertyDeviceLocalBit | MemoryPropertyHostVisibleBit | MemoryPropertyHostCoherentBit | MemoryPropertyHostCachedBit,
			MemoryPropertyDeviceLocalBit | MemoryPropertyHostVisibleBit | MemoryPropertyHostCoherentBit,
			MemoryPropertyHostVisibleBit | MemoryPropertyHostCoherentBit | MemoryPropertyHostCachedBit,
			MemoryPropertyHostVisibleBit | MemoryPropertyHostCoherentBit,
		}
	} else {
		prefs = []uint32{
			MemoryPropertyDeviceLocalBit,
			MemoryPropertyHostVisibleBit | MemoryPropertyHostCoherentBit,
		}
	}
	for _, want := range prefs {
		for i := uint32(0); i < c.MemProps.MemoryTypeCount; i++ {
			if (typeBits&(1<<i)) != 0 && (c.MemProps.MemoryTypes[i].PropertyFlags&want) == want {
				return int(i), (c.MemProps.MemoryTypes[i].PropertyFlags & MemoryPropertyDeviceLocalBit) != 0
			}
		}
	}
	return -1, false
}

// CreateComputeKernel compiles raw SPIR-V bytecode ([]uint32) into a GPU ComputePipeline.
func (c *Context) CreateComputeKernel(spirvCode []uint32, bindingCount, pushConstantBytes uint32) (*ComputeKernel, error) {
	if len(spirvCode) == 0 {
		return nil, fmt.Errorf("vk: empty SPIR-V bytecode")
	}
	smCI := ShaderModuleCreateInfo{
		SType:    STypeShaderModuleCreateInfo,
		CodeSize: uintptr(len(spirvCode) * 4),
		PCode:    &spirvCode[0],
	}
	var mod ShaderModule
	if res := Result(call(c.p.createShaderModule, uintptr(c.Device), uintptr(unsafe.Pointer(&smCI)), 0, uintptr(unsafe.Pointer(&mod)))); res != Success {
		return nil, fmt.Errorf("vkCreateShaderModule failed: %d", res)
	}

	bindings := make([]DescriptorSetLayoutBinding, bindingCount)
	for i := uint32(0); i < bindingCount; i++ {
		bindings[i] = DescriptorSetLayoutBinding{
			Binding:         i,
			DescriptorType:  DescriptorTypeStorageBuffer,
			DescriptorCount: 1,
			StageFlags:      ShaderStageComputeBit,
		}
	}
	dslCI := DescriptorSetLayoutCreateInfo{
		SType:        STypeDescriptorSetLayoutCreateInfo,
		BindingCount: bindingCount,
	}
	if bindingCount > 0 {
		dslCI.PBindings = &bindings[0]
	}
	var dsl DescriptorSetLayout
	if res := Result(call(c.p.createDescriptorSetLayout, uintptr(c.Device), uintptr(unsafe.Pointer(&dslCI)), 0, uintptr(unsafe.Pointer(&dsl)))); res != Success {
		call(c.p.destroyShaderModule, uintptr(c.Device), uintptr(mod), 0)
		return nil, fmt.Errorf("vkCreateDescriptorSetLayout failed: %d", res)
	}

	plCI := PipelineLayoutCreateInfo{
		SType:          STypePipelineLayoutCreateInfo,
		SetLayoutCount: 1,
		PSetLayouts:    &dsl,
	}
	var pcr PushConstantRange
	if pushConstantBytes > 0 {
		pcr = PushConstantRange{
			StageFlags: ShaderStageComputeBit,
			Offset:     0,
			Size:       pushConstantBytes,
		}
		plCI.PushConstantRangeCount = 1
		plCI.PPushConstantRanges = &pcr
	}
	var pl PipelineLayout
	if res := Result(call(c.p.createPipelineLayout, uintptr(c.Device), uintptr(unsafe.Pointer(&plCI)), 0, uintptr(unsafe.Pointer(&pl)))); res != Success {
		call(c.p.destroyDescriptorSetLayout, uintptr(c.Device), uintptr(dsl), 0)
		call(c.p.destroyShaderModule, uintptr(c.Device), uintptr(mod), 0)
		return nil, fmt.Errorf("vkCreatePipelineLayout failed: %d", res)
	}

	cpCI := ComputePipelineCreateInfo{
		SType: STypeComputePipelineCreateInfo,
		Stage: PipelineShaderStageCreateInfo{
			SType:  STypePipelineShaderStageCreateInfo,
			Stage:  ShaderStageComputeBit,
			Module: mod,
			PName:  &cStrMain[0],
		},
		Layout:            pl,
		BasePipelineIndex: -1,
	}
	var pipe Pipeline
	if res := Result(call(c.p.createComputePipelines, uintptr(c.Device), 0, 1, uintptr(unsafe.Pointer(&cpCI)), 0, uintptr(unsafe.Pointer(&pipe)))); res != Success {
		call(c.p.destroyPipelineLayout, uintptr(c.Device), uintptr(pl), 0)
		call(c.p.destroyDescriptorSetLayout, uintptr(c.Device), uintptr(dsl), 0)
		call(c.p.destroyShaderModule, uintptr(c.Device), uintptr(mod), 0)
		return nil, fmt.Errorf("vkCreateComputePipelines failed: %d", res)
	}

	return &ComputeKernel{
		Module:       mod,
		SetLayout:    dsl,
		PipeLayout:   pl,
		Pipeline:     pipe,
		PushBytes:    pushConstantBytes,
		BindingCount: bindingCount,
	}, nil
}

// DestroyComputeKernel frees pipeline, layout, and shader module.
func (c *Context) DestroyComputeKernel(k *ComputeKernel) {
	if k == nil {
		return
	}
	if k.Pipeline != 0 {
		call(c.p.destroyPipeline, uintptr(c.Device), uintptr(k.Pipeline), 0)
	}
	if k.PipeLayout != 0 {
		call(c.p.destroyPipelineLayout, uintptr(c.Device), uintptr(k.PipeLayout), 0)
	}
	if k.SetLayout != 0 {
		call(c.p.destroyDescriptorSetLayout, uintptr(c.Device), uintptr(k.SetLayout), 0)
	}
	if k.Module != 0 {
		call(c.p.destroyShaderModule, uintptr(c.Device), uintptr(k.Module), 0)
	}
}

// AllocDescriptorSet allocates and binds storage buffer slices into a DescriptorSet (init-time only!).
func (c *Context) AllocDescriptorSet(layout DescriptorSetLayout, buffers []DescriptorBufferInfo) (DescriptorSet, error) {
	ai := DescriptorSetAllocateInfo{
		SType:              STypeDescriptorSetAllocateInfo,
		DescriptorPool:     c.DescPool,
		DescriptorSetCount: 1,
		PSetLayouts:        &layout,
	}
	var ds DescriptorSet
	if res := Result(call(c.p.allocateDescriptorSets, uintptr(c.Device), uintptr(unsafe.Pointer(&ai)), uintptr(unsafe.Pointer(&ds)))); res != Success {
		return 0, fmt.Errorf("vkAllocateDescriptorSets failed: %d", res)
	}

	writes := make([]WriteDescriptorSet, len(buffers))
	for i := range buffers {
		writes[i] = WriteDescriptorSet{
			SType:           STypeWriteDescriptorSet,
			DstSet:          ds,
			DstBinding:      uint32(i),
			DescriptorCount: 1,
			DescriptorType:  DescriptorTypeStorageBuffer,
			PBufferInfo:     &buffers[i],
		}
	}
	if len(writes) > 0 {
		call(c.p.updateDescriptorSets, uintptr(c.Device), uintptr(len(writes)), uintptr(unsafe.Pointer(&writes[0])), 0, 0)
	}
	return ds, nil
}

// ResetDescriptorPool frees all descriptor sets allocated from DescPool at once
// (e.g. after startup hardware/model probing before compiling steady-state pipelines).
func (c *Context) ResetDescriptorPool() {
	if c.DescPool != 0 && c.p.resetDescriptorPool != 0 {
		call(c.p.resetDescriptorPool, uintptr(c.Device), uintptr(c.DescPool), 0)
	}
}

// AllocCommandBuffer allocates an additional primary CommandBuffer (e.g. for pre-recorded token execution).
func (c *Context) AllocCommandBuffer() (CommandBuffer, error) {
	ai := CommandBufferAllocateInfo{
		SType:              STypeCommandBufferAllocateInfo,
		CommandPool:        c.CmdPool,
		Level:              CommandBufferLevelPrimary,
		CommandBufferCount: 1,
	}
	var cb CommandBuffer
	if res := Result(call(c.p.allocateCommandBuffers, uintptr(c.Device), uintptr(unsafe.Pointer(&ai)), uintptr(unsafe.Pointer(&cb)))); res != Success {
		return 0, fmt.Errorf("vkAllocateCommandBuffers failed: %d", res)
	}
	return cb, nil
}

// =========================================================================
// Zero-Allocation Hot-Path Command Buffer Recording & Submission Methods
// =========================================================================

func (c *Context) BeginCmd(cb CommandBuffer, reusable bool) {
	call(c.p.resetCommandBuffer, uintptr(cb), 0)
	bi := &c.beginOneTime
	if reusable {
		bi = &c.beginReuse
	}
	call(c.p.beginCommandBuffer, uintptr(cb), uintptr(unsafe.Pointer(bi)))
}

func (c *Context) EndCmd(cb CommandBuffer) {
	call(c.p.endCommandBuffer, uintptr(cb))
}

func (c *Context) CmdBindCompute(cb CommandBuffer, k *ComputeKernel, ds DescriptorSet) {
	call(c.p.cmdBindPipeline, uintptr(cb), uintptr(PipelineBindPointCompute), uintptr(k.Pipeline))
	call(c.p.cmdBindDescriptorSets, uintptr(cb), uintptr(PipelineBindPointCompute), uintptr(k.PipeLayout),
		0, 1, uintptr(unsafe.Pointer(&ds)), 0, 0)
}

func (c *Context) CmdPushConstants(cb CommandBuffer, layout PipelineLayout, size uint32, data unsafe.Pointer) {
	call(c.p.cmdPushConstants, uintptr(cb), uintptr(layout), uintptr(ShaderStageComputeBit), 0, uintptr(size), uintptr(data))
}

func (c *Context) CmdDispatch(cb CommandBuffer, gx, gy, gz uint32) {
	call(c.p.cmdDispatch, uintptr(cb), uintptr(gx), uintptr(gy), uintptr(gz))
}

func (c *Context) CmdComputeBarrier(cb CommandBuffer) {
	call(c.p.cmdPipelineBarrier,
		uintptr(cb),
		uintptr(PipelineStageComputeShaderBit),
		uintptr(PipelineStageComputeShaderBit),
		0,
		1, uintptr(unsafe.Pointer(&c.computeBar)),
		0, 0,
		0, 0,
	)
}

func (c *Context) CmdCopyBuffer(cb CommandBuffer, src, dst Buffer, region *BufferCopy) {
	call(c.p.cmdCopyBuffer, uintptr(cb), uintptr(src), uintptr(dst), 1, uintptr(unsafe.Pointer(region)))
}

func (c *Context) CmdResetTimestamps(cb CommandBuffer, first, count uint32) {
	if c.QueryPool != 0 {
		call(c.p.cmdResetQueryPool, uintptr(cb), uintptr(c.QueryPool), uintptr(first), uintptr(count))
	}
}

func (c *Context) CmdWriteTimestamp(cb CommandBuffer, query uint32) {
	if c.QueryPool != 0 {
		call(c.p.cmdWriteTimestamp, uintptr(cb), uintptr(PipelineStageComputeShaderBit), uintptr(c.QueryPool), uintptr(query))
	}
}

// ReadTimestampsNs reads `count` hardware GPU timestamps and returns elapsed nanoseconds (ts[1]-ts[0]).
// Performs 0 heap allocations when caller passes pre-allocated dst[count].
func (c *Context) ReadTimestamps(first, count uint32, dst []uint64) bool {
	if c.QueryPool == 0 || len(dst) < int(count) {
		return false
	}
	res := Result(call(c.p.getQueryPoolResults,
		uintptr(c.Device),
		uintptr(c.QueryPool),
		uintptr(first),
		uintptr(count),
		uintptr(count*8),
		uintptr(unsafe.Pointer(&dst[0])),
		8,
		uintptr(QueryResult64Bit|QueryResultWaitBit),
	))
	return res == Success
}

// SubmitAndWait submits cb to the compute queue and waits on the reusable fence.
// Strictly 0 heap allocations!
func (c *Context) SubmitAndWait(cb CommandBuffer) Result {
	call(c.p.resetFences, uintptr(c.Device), 1, uintptr(unsafe.Pointer(&c.Fence)))
	c.submitCmd = cb
	if res := Result(call(c.p.queueSubmit, uintptr(c.Queue), 1, uintptr(unsafe.Pointer(&c.submitInfo)), uintptr(c.Fence))); res != Success {
		return res
	}
	return Result(call(c.p.waitForFences, uintptr(c.Device), 1, uintptr(unsafe.Pointer(&c.Fence)), 1, ^uintptr(0)))
}

func cString(b []byte) string {
	for i, c := range b {
		if c == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}
