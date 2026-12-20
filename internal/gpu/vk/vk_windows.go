//go:build windows

package vk

import (
	"fmt"
	"syscall"
	"unsafe"
)

var (
	vkDLL                       = syscall.NewLazyDLL("vulkan-1.dll")
	procGetInstanceProcAddr     = vkDLL.NewProc("vkGetInstanceProcAddr")
	procGetDeviceProcAddr       = vkDLL.NewProc("vkGetDeviceProcAddr")
	procCreateInstance          = vkDLL.NewProc("vkCreateInstance")
	procDestroyInstance         = vkDLL.NewProc("vkDestroyInstance")
	procEnumeratePhysicalDevs   = vkDLL.NewProc("vkEnumeratePhysicalDevices")
	procGetPhysicalDevProps     = vkDLL.NewProc("vkGetPhysicalDeviceProperties")
	procGetPhysicalDevProps2    = vkDLL.NewProc("vkGetPhysicalDeviceProperties2")
	procGetPhysicalDevFeats2    = vkDLL.NewProc("vkGetPhysicalDeviceFeatures2")
	procGetPhysicalDevQueueFam  = vkDLL.NewProc("vkGetPhysicalDeviceQueueFamilyProperties")
	procGetPhysicalDevMemProps  = vkDLL.NewProc("vkGetPhysicalDeviceMemoryProperties")
	procCreateDevice            = vkDLL.NewProc("vkCreateDevice")
)

// Available reports whether the Vulkan compute ICD loader is present on this system.
func Available() bool {
	return vkDLL.Load() == nil && procCreateInstance.Find() == nil
}

// deviceProcs caches direct ICD function pointers obtained via vkGetDeviceProcAddr
// so runtime compute dispatches bypass loader dispatch overhead with 0 allocations.
type deviceProcs struct {
	destroyDevice               uintptr
	getDeviceQueue              uintptr
	createBuffer                uintptr
	destroyBuffer               uintptr
	getBufferMemoryRequirements uintptr
	allocateMemory              uintptr
	freeMemory                  uintptr
	bindBufferMemory            uintptr
	mapMemory                   uintptr
	unmapMemory                 uintptr
	createShaderModule          uintptr
	destroyShaderModule         uintptr
	createDescriptorSetLayout   uintptr
	destroyDescriptorSetLayout  uintptr
	createPipelineLayout        uintptr
	destroyPipelineLayout       uintptr
	createComputePipelines      uintptr
	destroyPipeline             uintptr
	createDescriptorPool        uintptr
	destroyDescriptorPool       uintptr
	resetDescriptorPool         uintptr
	allocateDescriptorSets      uintptr
	updateDescriptorSets        uintptr
	createCommandPool           uintptr
	destroyCommandPool          uintptr
	allocateCommandBuffers      uintptr
	resetCommandBuffer          uintptr
	beginCommandBuffer          uintptr
	endCommandBuffer            uintptr
	cmdBindPipeline             uintptr
	cmdBindDescriptorSets       uintptr
	cmdPushConstants            uintptr
	cmdDispatch                 uintptr
	cmdPipelineBarrier          uintptr
	cmdCopyBuffer               uintptr
	cmdResetQueryPool           uintptr
	cmdWriteTimestamp           uintptr
	createQueryPool             uintptr
	destroyQueryPool            uintptr
	getQueryPoolResults         uintptr
	createFence                 uintptr
	destroyFence                uintptr
	resetFences                 uintptr
	waitForFences               uintptr
	queueSubmit                 uintptr
	queueWaitIdle               uintptr
}

func loadDeviceProc(dev Device, name string) (uintptr, error) {
	b := append([]byte(name), 0)
	r, _, _ := procGetDeviceProcAddr.Call(uintptr(dev), uintptr(unsafe.Pointer(&b[0])))
	if r == 0 {
		return 0, fmt.Errorf("vkGetDeviceProcAddr(%s) returned nil", name)
	}
	return r, nil
}

func loadAllDeviceProcs(dev Device) (deviceProcs, error) {
	var p deviceProcs
	entries := []struct {
		name string
		dst  *uintptr
	}{
		{"vkDestroyDevice", &p.destroyDevice},
		{"vkGetDeviceQueue", &p.getDeviceQueue},
		{"vkCreateBuffer", &p.createBuffer},
		{"vkDestroyBuffer", &p.destroyBuffer},
		{"vkGetBufferMemoryRequirements", &p.getBufferMemoryRequirements},
		{"vkAllocateMemory", &p.allocateMemory},
		{"vkFreeMemory", &p.freeMemory},
		{"vkBindBufferMemory", &p.bindBufferMemory},
		{"vkMapMemory", &p.mapMemory},
		{"vkUnmapMemory", &p.unmapMemory},
		{"vkCreateShaderModule", &p.createShaderModule},
		{"vkDestroyShaderModule", &p.destroyShaderModule},
		{"vkCreateDescriptorSetLayout", &p.createDescriptorSetLayout},
		{"vkDestroyDescriptorSetLayout", &p.destroyDescriptorSetLayout},
		{"vkCreatePipelineLayout", &p.createPipelineLayout},
		{"vkDestroyPipelineLayout", &p.destroyPipelineLayout},
		{"vkCreateComputePipelines", &p.createComputePipelines},
		{"vkDestroyPipeline", &p.destroyPipeline},
		{"vkCreateDescriptorPool", &p.createDescriptorPool},
		{"vkDestroyDescriptorPool", &p.destroyDescriptorPool},
		{"vkResetDescriptorPool", &p.resetDescriptorPool},
		{"vkAllocateDescriptorSets", &p.allocateDescriptorSets},
		{"vkUpdateDescriptorSets", &p.updateDescriptorSets},
		{"vkCreateCommandPool", &p.createCommandPool},
		{"vkDestroyCommandPool", &p.destroyCommandPool},
		{"vkAllocateCommandBuffers", &p.allocateCommandBuffers},
		{"vkResetCommandBuffer", &p.resetCommandBuffer},
		{"vkBeginCommandBuffer", &p.beginCommandBuffer},
		{"vkEndCommandBuffer", &p.endCommandBuffer},
		{"vkCmdBindPipeline", &p.cmdBindPipeline},
		{"vkCmdBindDescriptorSets", &p.cmdBindDescriptorSets},
		{"vkCmdPushConstants", &p.cmdPushConstants},
		{"vkCmdDispatch", &p.cmdDispatch},
		{"vkCmdPipelineBarrier", &p.cmdPipelineBarrier},
		{"vkCmdCopyBuffer", &p.cmdCopyBuffer},
		{"vkCmdResetQueryPool", &p.cmdResetQueryPool},
		{"vkCmdWriteTimestamp", &p.cmdWriteTimestamp},
		{"vkCreateQueryPool", &p.createQueryPool},
		{"vkDestroyQueryPool", &p.destroyQueryPool},
		{"vkGetQueryPoolResults", &p.getQueryPoolResults},
		{"vkCreateFence", &p.createFence},
		{"vkDestroyFence", &p.destroyFence},
		{"vkResetFences", &p.resetFences},
		{"vkWaitForFences", &p.waitForFences},
		{"vkQueueSubmit", &p.queueSubmit},
		{"vkQueueWaitIdle", &p.queueWaitIdle},
	}
	for _, e := range entries {
		ptr, err := loadDeviceProc(dev, e.name)
		if err != nil {
			return p, err
		}
		*e.dst = ptr
	}
	return p, nil
}

// Low-level syscall wrappers (all 0 heap allocations).
func call(fn uintptr, args ...uintptr) uintptr {
	r, _, _ := syscall.SyscallN(fn, args...)
	return r
}
