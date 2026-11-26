#pragma once

// Minimal Vulkan type declarations so standalone CPU-only builds of real_lab.exe
// can compile engine/src/physical_bridge.cpp without requiring the Vulkan SDK.
// No Vulkan runtime functions are ever called by real_lab.exe.

#include <cstdint>

#ifndef VK_NULL_HANDLE
#define VK_NULL_HANDLE nullptr
#endif

typedef uint64_t VkDeviceSize;
typedef uint32_t VkFlags;
typedef uint64_t VkFlags64;

typedef VkFlags   VkBufferUsageFlags;
typedef VkFlags   VkImageUsageFlags;
typedef VkFlags   VkMemoryPropertyFlags;
typedef VkFlags   VkCommandPoolCreateFlags;
typedef VkFlags64 VkPipelineStageFlags2;
typedef VkFlags64 VkAccessFlags2;

#define REAL_LAB_DEFINE_VK_HANDLE(name) typedef struct name##_T* name

REAL_LAB_DEFINE_VK_HANDLE(VkInstance);
REAL_LAB_DEFINE_VK_HANDLE(VkPhysicalDevice);
REAL_LAB_DEFINE_VK_HANDLE(VkDevice);
REAL_LAB_DEFINE_VK_HANDLE(VkQueue);
REAL_LAB_DEFINE_VK_HANDLE(VkCommandBuffer);
REAL_LAB_DEFINE_VK_HANDLE(VkBuffer);
REAL_LAB_DEFINE_VK_HANDLE(VkDeviceMemory);
REAL_LAB_DEFINE_VK_HANDLE(VkImage);
REAL_LAB_DEFINE_VK_HANDLE(VkImageView);
REAL_LAB_DEFINE_VK_HANDLE(VkSampler);
REAL_LAB_DEFINE_VK_HANDLE(VkShaderModule);
REAL_LAB_DEFINE_VK_HANDLE(VkDescriptorSetLayout);
REAL_LAB_DEFINE_VK_HANDLE(VkDescriptorPool);
REAL_LAB_DEFINE_VK_HANDLE(VkDescriptorSet);
REAL_LAB_DEFINE_VK_HANDLE(VkPipelineLayout);
REAL_LAB_DEFINE_VK_HANDLE(VkPipeline);
REAL_LAB_DEFINE_VK_HANDLE(VkFence);
REAL_LAB_DEFINE_VK_HANDLE(VkCommandPool);
REAL_LAB_DEFINE_VK_HANDLE(VkQueryPool);
REAL_LAB_DEFINE_VK_HANDLE(VkDebugUtilsMessengerEXT);

#undef REAL_LAB_DEFINE_VK_HANDLE

enum VkPhysicalDeviceType {
    VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU = 4,
};

enum VkFormat {
    VK_FORMAT_UNDEFINED = 0,
    VK_FORMAT_R16G16B16A16_SFLOAT = 97,
};

enum VkImageUsageFlagBits {
    VK_IMAGE_USAGE_TRANSFER_DST_BIT = 0x00000002,
    VK_IMAGE_USAGE_SAMPLED_BIT      = 0x00000004,
};

enum VkImageViewType {
    VK_IMAGE_VIEW_TYPE_2D = 1,
};

enum VkImageLayout {
    VK_IMAGE_LAYOUT_UNDEFINED = 0,
};

enum VkCommandPoolCreateFlagBits {
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002,
};

struct VkDrawIndexedIndirectCommand {
    uint32_t indexCount;
    uint32_t instanceCount;
    uint32_t firstIndex;
    int32_t  vertexOffset;
    uint32_t firstInstance;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    uint32_t memoryHeapCount;
};

struct VkSamplerCreateInfo {
    uint32_t sType;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
};

struct VkDescriptorPoolSize {
    uint32_t descriptorCount;
};

struct VkPushConstantRange {
    uint32_t size;
};

struct VkSpecializationInfo {
    uint32_t mapEntryCount;
};
