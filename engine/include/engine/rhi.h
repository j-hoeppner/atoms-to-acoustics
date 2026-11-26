#pragma once

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace engine::rhi {

// ============================================================================
// Device Creation & Queried Capability Reports
// ============================================================================

struct ContextDesc {
    std::string app_name = "alchemist_3d";
    int32_t gpu_index = -1;           // < 0: auto-select (discrete preferred); >= 0: strict index
    bool enable_validation = false;   // Request VK_LAYER_KHRONOS_validation + VK_EXT_debug_utils
    bool require_validation = false;  // If true, fail if validation layer is not installed
    bool verbose = false;
};

struct DeviceCapabilities {
    std::string device_name;
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint32_t api_version = 0;
    uint32_t driver_version = 0;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint64_t device_local_vram_bytes = 0;
    uint32_t compute_queue_family = UINT32_MAX;
    uint32_t subgroup_size = 0;
    bool subgroup_arithmetic = false;
    bool synchronization2 = false;
    bool maintenance4 = false;
    bool shader_float16 = false;
    bool storage_buffer_16bit = false;
    bool storage_buffer_8bit = false;
    bool shader_int8 = false;
    bool timeline_semaphore = false;
    bool buffer_float32_atomic_add = false;
    bool shared_float32_atomic_add = false;
    bool validation_requested = false;
    bool validation_active = false;
};

struct PhysicalDeviceSummary {
    uint32_t index = 0;
    std::string name;
    VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint32_t api_version = 0;
    uint64_t vram_bytes = 0;
    bool eligible = false;
    std::string reason;
};

// ============================================================================
// Forward Declarations & RAII Resource Wrappers
// ============================================================================

class Context;

struct BufferDesc {
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0;
    bool host_visible = false;
    bool prefer_cached = false;  // Prefer HOST_CACHED for fast GPU->CPU readback
};

class Buffer {
public:
    Buffer() = default;
    Buffer(const Context& ctx, const BufferDesc& desc);
    ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    void reset() noexcept;

    bool valid() const noexcept { return buffer_ != VK_NULL_HANDLE; }
    VkBuffer handle() const noexcept { return buffer_; }
    VkDeviceMemory memory() const noexcept { return memory_; }
    VkDeviceSize size() const noexcept { return size_; }
    void* mapped() const noexcept { return mapped_; }
    bool isHostVisible() const noexcept { return mapped_ != nullptr; }
    bool isHostCoherent() const noexcept { return host_coherent_; }

    void upload(const void* data, VkDeviceSize bytes, VkDeviceSize offset = 0) const;
    void readback(void* dst, VkDeviceSize bytes, VkDeviceSize offset = 0) const;

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
    void* mapped_ = nullptr;
    bool host_coherent_ = false;
};

struct ImageDesc {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t layers = 1;
    VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
};

class Image {
public:
    Image() = default;
    Image(const Context& ctx, const ImageDesc& desc);
    ~Image();

    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    Image(Image&& other) noexcept;
    Image& operator=(Image&& other) noexcept;

    void reset() noexcept;

    bool valid() const noexcept { return image_ != VK_NULL_HANDLE; }
    VkImage handle() const noexcept { return image_; }
    VkImageView view() const noexcept { return view_; }
    VkFormat format() const noexcept { return format_; }
    uint32_t width() const noexcept { return width_; }
    uint32_t height() const noexcept { return height_; }
    uint32_t layers() const noexcept { return layers_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkImage image_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkImageView view_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t layers_ = 0;
};

class Sampler {
public:
    Sampler() = default;
    Sampler(const Context& ctx, const VkSamplerCreateInfo& ci);
    ~Sampler();

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;
    Sampler(Sampler&& other) noexcept;
    Sampler& operator=(Sampler&& other) noexcept;

    void reset() noexcept;
    VkSampler handle() const noexcept { return sampler_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
};

class ShaderModule {
public:
    ShaderModule() = default;
    ShaderModule(const Context& ctx, std::span<const uint32_t> spirv_words);
    static ShaderModule fromFile(const Context& ctx, const std::filesystem::path& spv_path);
    ~ShaderModule();

    ShaderModule(const ShaderModule&) = delete;
    ShaderModule& operator=(const ShaderModule&) = delete;
    ShaderModule(ShaderModule&& other) noexcept;
    ShaderModule& operator=(ShaderModule&& other) noexcept;

    void reset() noexcept;
    VkShaderModule handle() const noexcept { return module_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkShaderModule module_ = VK_NULL_HANDLE;
};

class DescriptorSetLayout {
public:
    DescriptorSetLayout() = default;
    DescriptorSetLayout(const Context& ctx, std::span<const VkDescriptorSetLayoutBinding> bindings);
    ~DescriptorSetLayout();

    DescriptorSetLayout(const DescriptorSetLayout&) = delete;
    DescriptorSetLayout& operator=(const DescriptorSetLayout&) = delete;
    DescriptorSetLayout(DescriptorSetLayout&& other) noexcept;
    DescriptorSetLayout& operator=(DescriptorSetLayout&& other) noexcept;

    void reset() noexcept;
    VkDescriptorSetLayout handle() const noexcept { return layout_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
};

class DescriptorPool {
public:
    DescriptorPool() = default;
    DescriptorPool(const Context& ctx, uint32_t max_sets, std::span<const VkDescriptorPoolSize> pool_sizes);
    ~DescriptorPool();

    DescriptorPool(const DescriptorPool&) = delete;
    DescriptorPool& operator=(const DescriptorPool&) = delete;
    DescriptorPool(DescriptorPool&& other) noexcept;
    DescriptorPool& operator=(DescriptorPool&& other) noexcept;

    void reset() noexcept;
    VkDescriptorSet allocate(VkDescriptorSetLayout layout) const;
    VkDescriptorPool handle() const noexcept { return pool_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
};

class PipelineLayout {
public:
    PipelineLayout() = default;
    PipelineLayout(const Context& ctx,
                   std::span<const VkDescriptorSetLayout> set_layouts,
                   std::span<const VkPushConstantRange> push_constants = {});
    ~PipelineLayout();

    PipelineLayout(const PipelineLayout&) = delete;
    PipelineLayout& operator=(const PipelineLayout&) = delete;
    PipelineLayout(PipelineLayout&& other) noexcept;
    PipelineLayout& operator=(PipelineLayout&& other) noexcept;

    void reset() noexcept;
    VkPipelineLayout handle() const noexcept { return layout_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
};

class ComputePipeline {
public:
    ComputePipeline() = default;
    ComputePipeline(const Context& ctx,
                    VkPipelineLayout layout,
                    VkShaderModule shader,
                    const char* entry_point = "main",
                    const VkSpecializationInfo* spec_info = nullptr);
    ~ComputePipeline();

    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;
    ComputePipeline(ComputePipeline&& other) noexcept;
    ComputePipeline& operator=(ComputePipeline&& other) noexcept;

    void reset() noexcept;
    VkPipeline handle() const noexcept { return pipeline_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
};

class Fence {
public:
    Fence() = default;
    Fence(const Context& ctx, bool signaled = false);
    ~Fence();

    Fence(const Fence&) = delete;
    Fence& operator=(const Fence&) = delete;
    Fence(Fence&& other) noexcept;
    Fence& operator=(Fence&& other) noexcept;

    void reset() noexcept;
    void wait(uint64_t timeout_ns = UINT64_MAX) const;
    void resetSignaled() const;
    bool isSignaled() const;
    VkFence handle() const noexcept { return fence_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
};

class CommandPool {
public:
    CommandPool() = default;
    CommandPool(const Context& ctx, VkCommandPoolCreateFlags flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
    ~CommandPool();

    CommandPool(const CommandPool&) = delete;
    CommandPool& operator=(const CommandPool&) = delete;
    CommandPool(CommandPool&& other) noexcept;
    CommandPool& operator=(CommandPool&& other) noexcept;

    void reset() noexcept;
    VkCommandBuffer allocatePrimary() const;
    VkCommandPool handle() const noexcept { return pool_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
};

// ============================================================================
// Per-Frame Ring Readback & Shot Helpers
// ============================================================================

class ReadbackRing {
public:
    ReadbackRing() = default;
    ReadbackRing(const Context& ctx, uint32_t slot_count, VkDeviceSize bytes_per_slot);
    ~ReadbackRing();

    ReadbackRing(const ReadbackRing&) = delete;
    ReadbackRing& operator=(const ReadbackRing&) = delete;
    ReadbackRing(ReadbackRing&& other) noexcept = default;
    ReadbackRing& operator=(ReadbackRing&& other) noexcept = default;

    uint32_t slotCount() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    VkDeviceSize slotCapacity() const noexcept { return bytes_per_slot_; }

    // Begin recording a ring slot (waits on that slot's fence if still in flight, resets command buffer).
    VkCommandBuffer beginSlot(uint32_t slot);

    // Record a Sync2-protected GPU->staging copy into this ring slot.
    void recordCopyFrom(uint32_t slot, VkBuffer src_buffer, VkDeviceSize bytes, VkDeviceSize src_offset = 0);

    // End command buffer and submit to the compute queue, signaling the slot's fence.
    void submitSlot(uint32_t slot);

    // Wait for a submitted slot to finish and copy readback bytes into dst.
    void waitAndRead(uint32_t slot, void* dst, VkDeviceSize bytes) const;

    // Non-blocking poll: true if the slot's submitted work has completed.
    bool isSlotComplete(uint32_t slot) const;

    // Wait for all in-flight slots.
    void waitAll() const;

    // Save the completed contents of a slot to a raw binary snapshot file.
    void saveSlotSnapshot(uint32_t slot, VkDeviceSize bytes, const std::filesystem::path& out_path) const;

private:
    struct Slot {
        Buffer staging;
        Fence fence;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        bool in_flight = false;
    };

    const Context* ctx_ = nullptr;
    CommandPool pool_;
    VkDeviceSize bytes_per_slot_ = 0;
    std::vector<Slot> slots_;
};

// ============================================================================
// Headless Vulkan 1.3 Compute Context
// ============================================================================

class Context {
public:
    explicit Context(const ContextDesc& desc = {});
    ~Context();

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&& other) noexcept;
    Context& operator=(Context&& other) noexcept;

    void reset() noexcept;

    VkInstance instance() const noexcept { return instance_; }
    VkPhysicalDevice physicalDevice() const noexcept { return physical_device_; }
    VkDevice device() const noexcept { return device_; }
    VkQueue computeQueue() const noexcept { return compute_queue_; }
    uint32_t computeQueueFamily() const noexcept { return caps_.compute_queue_family; }
    const DeviceCapabilities& capabilities() const noexcept { return caps_; }
    const std::vector<PhysicalDeviceSummary>& enumeratedDevices() const noexcept { return devices_; }
    const VkPhysicalDeviceMemoryProperties& memoryProperties() const noexcept { return mem_props_; }

    uint32_t findMemoryType(uint32_t type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = 0) const;

    // Synchronously records, submits, and waits on a one-shot compute/transfer command buffer.
    void submitAndWait(const std::function<void(VkCommandBuffer)>& record_fn) const;

    // Wait for all submitted work on the compute queue to complete.
    void waitIdle() const;

    // Validation diagnostics accumulated via VK_EXT_debug_utils (0 if clean or disabled).
    uint32_t validationErrorCount() const noexcept;
    uint32_t validationWarningCount() const noexcept;

private:
    struct ValidationState {
        std::atomic<uint32_t> errors{0};
        std::atomic<uint32_t> warnings{0};
    };

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    VkCommandPool immediate_pool_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    DeviceCapabilities caps_{};
    std::vector<PhysicalDeviceSummary> devices_;
    std::unique_ptr<ValidationState> validation_state_;
};

// ============================================================================
// Vulkan 1.3 Synchronization2 Barrier Helpers
// ============================================================================

void memoryBarrier(VkCommandBuffer cmd,
                   VkPipelineStageFlags2 src_stage,
                   VkAccessFlags2 src_access,
                   VkPipelineStageFlags2 dst_stage,
                   VkAccessFlags2 dst_access);

void bufferBarrier(VkCommandBuffer cmd,
                   VkBuffer buffer,
                   VkDeviceSize offset,
                   VkDeviceSize size,
                   VkPipelineStageFlags2 src_stage,
                   VkAccessFlags2 src_access,
                   VkPipelineStageFlags2 dst_stage,
                   VkAccessFlags2 dst_access);

void imageBarrier(VkCommandBuffer cmd,
                  VkImage image,
                  VkImageLayout old_layout,
                  VkImageLayout new_layout,
                  VkPipelineStageFlags2 src_stage,
                  VkAccessFlags2 src_access,
                  VkPipelineStageFlags2 dst_stage,
                  VkAccessFlags2 dst_access,
                  uint32_t layer_count = 1);

void barrierTransferWriteToCompute(VkCommandBuffer cmd);
void barrierComputeToCompute(VkCommandBuffer cmd);
void barrierComputeToTransferRead(VkCommandBuffer cmd);
void barrierTransferWriteToHost(VkCommandBuffer cmd);

// Helper for human-readable Vulkan device type & version strings.
const char* deviceTypeName(VkPhysicalDeviceType type);
std::string formatApiVersion(uint32_t version);

} // namespace engine::rhi
