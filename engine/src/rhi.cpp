#include "engine/rhi.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace engine::rhi {

namespace {

void checkVk(VkResult res, const char* expr) {
    if (res != VK_SUCCESS) {
        std::ostringstream oss;
        oss << "Vulkan call failed: " << expr << " (VkResult=" << static_cast<int>(res) << ")";
        throw std::runtime_error(oss.str());
    }
}

bool hasInstanceLayer(const char* name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceLayerProperties(&count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkLayerProperties> layers(count);
    vkEnumerateInstanceLayerProperties(&count, layers.data());
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, name) == 0) return true;
    }
    return false;
}

bool hasInstanceExtension(const char* name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateInstanceExtensionProperties(nullptr, &count, exts.data());
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

bool hasDeviceExtension(VkPhysicalDevice pd, const char* name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, exts.data());
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

uint64_t deviceLocalVramBytes(VkPhysicalDevice pd) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint64_t total = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            total += mp.memoryHeaps[i].size;
        }
    }
    return total;
}

uint32_t selectComputeQueueFamily(VkPhysicalDevice pd) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, nullptr);
    if (count == 0) return UINT32_MAX;
    std::vector<VkQueueFamilyProperties> qf(count);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, qf.data());

    // Prefer unified compute + transfer + graphics family (simplifies future interoperability),
    // then any compute + transfer family, then any compute family.
    uint32_t best = UINT32_MAX;
    int best_score = -1;
    for (uint32_t i = 0; i < count; ++i) {
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0 || qf[i].queueCount == 0) continue;
        int score = 1;
        if ((qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0) score += 2;
        if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) score += 4;
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best;
}

struct QueriedDeviceInfo {
    DeviceCapabilities caps{};
    bool has_atomic_float_ext = false;
    bool eligible = false;
    std::string ineligible_reason;
    int64_t score = 0;
};

QueriedDeviceInfo queryDeviceInfo(VkPhysicalDevice pd) {
    QueriedDeviceInfo info{};

    VkPhysicalDeviceSubgroupProperties subgroup_props{};
    subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup_props;
    vkGetPhysicalDeviceProperties2(pd, &props2);

    const VkPhysicalDeviceProperties& p = props2.properties;
    info.caps.device_name = p.deviceName;
    info.caps.device_type = p.deviceType;
    info.caps.api_version = p.apiVersion;
    info.caps.driver_version = p.driverVersion;
    info.caps.vendor_id = p.vendorID;
    info.caps.device_id = p.deviceID;
    info.caps.device_local_vram_bytes = deviceLocalVramBytes(pd);
    info.caps.subgroup_size = subgroup_props.subgroupSize;
    info.caps.subgroup_arithmetic = (subgroup_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;

    if (p.apiVersion < VK_API_VERSION_1_3) {
        info.ineligible_reason = "Vulkan API version < 1.3 (" + formatApiVersion(p.apiVersion) + ")";
        return info;
    }

    info.caps.compute_queue_family = selectComputeQueueFamily(pd);
    if (info.caps.compute_queue_family == UINT32_MAX) {
        info.ineligible_reason = "no compute-capable queue family";
        return info;
    }

    info.has_atomic_float_ext = hasDeviceExtension(pd, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);

    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af_feat{};
    af_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;

    VkPhysicalDeviceVulkan11Features f11{};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    if (info.has_atomic_float_ext) f11.pNext = &af_feat;

    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.pNext = &f11;

    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13.pNext = &f12;

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f13;

    vkGetPhysicalDeviceFeatures2(pd, &f2);

    info.caps.synchronization2 = (f13.synchronization2 == VK_TRUE);
    info.caps.maintenance4 = (f13.maintenance4 == VK_TRUE);
    info.caps.shader_float16 = (f12.shaderFloat16 == VK_TRUE);
    info.caps.storage_buffer_8bit = (f12.storageBuffer8BitAccess == VK_TRUE);
    info.caps.shader_int8 = (f12.shaderInt8 == VK_TRUE);
    info.caps.timeline_semaphore = (f12.timelineSemaphore == VK_TRUE);
    info.caps.storage_buffer_16bit = (f11.storageBuffer16BitAccess == VK_TRUE);
    if (info.has_atomic_float_ext) {
        info.caps.buffer_float32_atomic_add = (af_feat.shaderBufferFloat32AtomicAdd == VK_TRUE);
        info.caps.shared_float32_atomic_add = (af_feat.shaderSharedFloat32AtomicAdd == VK_TRUE);
    }

    if (!info.caps.synchronization2) {
        info.ineligible_reason = "synchronization2 feature not supported";
        return info;
    }

    info.eligible = true;

    int64_t score = 0;
    switch (p.deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: score += 100000; break;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: score += 10000; break;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: score += 1000; break;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: score += 100; break;
    default: score += 10; break;
    }
    if (info.caps.buffer_float32_atomic_add) score += 2000;
    if (info.caps.shared_float32_atomic_add) score += 500;
    if (info.caps.shader_float16) score += 250;
    // Small VRAM tie-breaker in MiB (capped so discrete GPU always wins).
    const int64_t vram_mib = static_cast<int64_t>(info.caps.device_local_vram_bytes / (1024ull * 1024ull));
    score += std::min<int64_t>(vram_mib / 16, 4000);
    info.score = score;
    return info;
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugMessengerCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* user_data) {
    auto* state = static_cast<std::atomic<uint32_t>*>(user_data);
    const char* msg = (data && data->pMessage) ? data->pMessage : "(null)";
    const bool is_validation = (type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) != 0;
    // user_data points to Context::ValidationState (two adjacent std::atomic<uint32_t>: errors, warnings).
    // Only count VALIDATION messages as application validation errors so broken third-party host
    // implicit layers (e.g. Overwolf/OBS overlays emitted as GENERAL loader messages) do not
    // cause false negatives while still logging them clearly.
    if (is_validation) {
        if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
            if (state) state[0].fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[vk-validation ERROR] %s\n", msg);
        } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
            if (state) state[1].fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[vk-validation WARN]  %s\n", msg);
        }
    } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        std::fprintf(stderr, "[vk-loader] %s\n", msg);
    }
    return VK_FALSE;
}

} // namespace

// ============================================================================
// Utility Functions
// ============================================================================

const char* deviceTypeName(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "Discrete GPU";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "Integrated GPU";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "Virtual GPU";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "CPU";
    default: return "Other";
    }
}

std::string formatApiVersion(uint32_t version) {
    std::ostringstream oss;
    oss << VK_API_VERSION_MAJOR(version) << "."
        << VK_API_VERSION_MINOR(version) << "."
        << VK_API_VERSION_PATCH(version);
    return oss.str();
}

// ============================================================================
// Context
// ============================================================================

Context::Context(const ContextDesc& desc)
    : validation_state_(std::make_unique<ValidationState>()) {
    static_assert(sizeof(ValidationState) == 2 * sizeof(std::atomic<uint32_t>));

    uint32_t loader_version = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion(&loader_version) != VK_SUCCESS || loader_version < VK_API_VERSION_1_3) {
        throw std::runtime_error("Vulkan loader does not support Vulkan 1.3 (found " + formatApiVersion(loader_version) + ")");
    }

    caps_.validation_requested = desc.enable_validation;

    std::vector<const char*> instance_layers;
    std::vector<const char*> instance_exts;

    bool enable_debug_utils = false;
    if (desc.enable_validation) {
        const bool has_layer = hasInstanceLayer("VK_LAYER_KHRONOS_validation");
        const bool has_ext = hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        if (has_layer && has_ext) {
            instance_layers.push_back("VK_LAYER_KHRONOS_validation");
            instance_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            enable_debug_utils = true;
            caps_.validation_active = true;
        } else if (desc.require_validation) {
            throw std::runtime_error("Requested Vulkan validation layer (VK_LAYER_KHRONOS_validation + VK_EXT_debug_utils), but it is not installed");
        } else {
            std::fprintf(stderr, "[rhi] Note: VK_LAYER_KHRONOS_validation not available on this host; running without validation layer.\n");
        }
    }

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = desc.app_name.c_str();
    app_info.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.pEngineName = "alchemist_3d";
    app_info.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_3;

    VkDebugUtilsMessengerCreateInfoEXT dbg_ci{};
    dbg_ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    dbg_ci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    dbg_ci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    dbg_ci.pfnUserCallback = debugMessengerCallback;
    dbg_ci.pUserData = &validation_state_->errors;

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;
    inst_ci.enabledLayerCount = static_cast<uint32_t>(instance_layers.size());
    inst_ci.ppEnabledLayerNames = instance_layers.data();
    inst_ci.enabledExtensionCount = static_cast<uint32_t>(instance_exts.size());
    inst_ci.ppEnabledExtensionNames = instance_exts.data();
    if (enable_debug_utils) {
        inst_ci.pNext = &dbg_ci;
    }

    try {
        checkVk(vkCreateInstance(&inst_ci, nullptr, &instance_), "vkCreateInstance");

        if (enable_debug_utils) {
            auto create_fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
            if (create_fn) {
                checkVk(create_fn(instance_, &dbg_ci, nullptr, &messenger_), "vkCreateDebugUtilsMessengerEXT");
            }
        }

        uint32_t pd_count = 0;
        checkVk(vkEnumeratePhysicalDevices(instance_, &pd_count, nullptr), "vkEnumeratePhysicalDevices(count)");
        if (pd_count == 0) {
            throw std::runtime_error("No Vulkan physical devices found");
        }
        std::vector<VkPhysicalDevice> pds(pd_count);
        checkVk(vkEnumeratePhysicalDevices(instance_, &pd_count, pds.data()), "vkEnumeratePhysicalDevices");

        std::vector<QueriedDeviceInfo> queried(pd_count);
        devices_.reserve(pd_count);
        for (uint32_t i = 0; i < pd_count; ++i) {
            queried[i] = queryDeviceInfo(pds[i]);
            PhysicalDeviceSummary sum{};
            sum.index = i;
            sum.name = queried[i].caps.device_name;
            sum.type = queried[i].caps.device_type;
            sum.api_version = queried[i].caps.api_version;
            sum.vram_bytes = queried[i].caps.device_local_vram_bytes;
            sum.eligible = queried[i].eligible;
            sum.reason = queried[i].ineligible_reason;
            devices_.push_back(std::move(sum));
        }

        int32_t selected = -1;
        if (desc.gpu_index >= 0) {
            if (static_cast<uint32_t>(desc.gpu_index) >= pd_count) {
                std::ostringstream oss;
                oss << "Requested --gpu=" << desc.gpu_index << " is out of range (found " << pd_count << " Vulkan device(s))";
                throw std::runtime_error(oss.str());
            }
            if (!queried[desc.gpu_index].eligible) {
                std::ostringstream oss;
                oss << "Requested --gpu=" << desc.gpu_index << " (" << queried[desc.gpu_index].caps.device_name
                    << ") is not eligible: " << queried[desc.gpu_index].ineligible_reason;
                throw std::runtime_error(oss.str());
            }
            selected = desc.gpu_index;
        } else {
            int64_t best_score = -1;
            for (uint32_t i = 0; i < pd_count; ++i) {
                if (queried[i].eligible && queried[i].score > best_score) {
                    best_score = queried[i].score;
                    selected = static_cast<int32_t>(i);
                }
            }
            if (selected < 0) {
                throw std::runtime_error("No eligible Vulkan 1.3 compute GPU found");
            }
        }

        physical_device_ = pds[selected];
        vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props_);

        const bool val_req = caps_.validation_requested;
        const bool val_act = caps_.validation_active;
        caps_ = queried[selected].caps;
        caps_.validation_requested = val_req;
        caps_.validation_active = val_act;

        // Build explicit feature enable chain strictly from queried support.
        std::vector<const char*> dev_exts;

        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT enable_af{};
        enable_af.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
        const bool use_atomic_float_ext = queried[selected].has_atomic_float_ext &&
                                          (caps_.buffer_float32_atomic_add || caps_.shared_float32_atomic_add);
        if (use_atomic_float_ext) {
            dev_exts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
            enable_af.shaderBufferFloat32AtomicAdd = caps_.buffer_float32_atomic_add ? VK_TRUE : VK_FALSE;
            enable_af.shaderSharedFloat32AtomicAdd = caps_.shared_float32_atomic_add ? VK_TRUE : VK_FALSE;
        }

        VkPhysicalDeviceVulkan11Features enable_f11{};
        enable_f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        enable_f11.storageBuffer16BitAccess = caps_.storage_buffer_16bit ? VK_TRUE : VK_FALSE;
        if (use_atomic_float_ext) enable_f11.pNext = &enable_af;

        VkPhysicalDeviceVulkan12Features enable_f12{};
        enable_f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        enable_f12.shaderFloat16 = caps_.shader_float16 ? VK_TRUE : VK_FALSE;
        enable_f12.storageBuffer8BitAccess = caps_.storage_buffer_8bit ? VK_TRUE : VK_FALSE;
        enable_f12.shaderInt8 = caps_.shader_int8 ? VK_TRUE : VK_FALSE;
        enable_f12.timelineSemaphore = caps_.timeline_semaphore ? VK_TRUE : VK_FALSE;
        enable_f12.pNext = &enable_f11;

        VkPhysicalDeviceVulkan13Features enable_f13{};
        enable_f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        enable_f13.synchronization2 = VK_TRUE;
        enable_f13.maintenance4 = caps_.maintenance4 ? VK_TRUE : VK_FALSE;
        enable_f13.pNext = &enable_f12;

        VkPhysicalDeviceFeatures2 enable_f2{};
        enable_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        enable_f2.pNext = &enable_f13;

        float queue_priority = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = caps_.compute_queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &queue_priority;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &enable_f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.data();

        checkVk(vkCreateDevice(physical_device_, &dci, nullptr, &device_), "vkCreateDevice");
        vkGetDeviceQueue(device_, caps_.compute_queue_family, 0, &compute_queue_);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = caps_.compute_queue_family;
        checkVk(vkCreateCommandPool(device_, &cpci, nullptr, &immediate_pool_), "vkCreateCommandPool(immediate)");
    } catch (...) {
        reset();
        throw;
    }
}

Context::~Context() {
    reset();
}

Context::Context(Context&& other) noexcept
    : instance_(std::exchange(other.instance_, VK_NULL_HANDLE)),
      messenger_(std::exchange(other.messenger_, VK_NULL_HANDLE)),
      physical_device_(std::exchange(other.physical_device_, VK_NULL_HANDLE)),
      device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      compute_queue_(std::exchange(other.compute_queue_, VK_NULL_HANDLE)),
      immediate_pool_(std::exchange(other.immediate_pool_, VK_NULL_HANDLE)),
      mem_props_(other.mem_props_),
      caps_(std::move(other.caps_)),
      devices_(std::move(other.devices_)),
      validation_state_(std::move(other.validation_state_)) {}

Context& Context::operator=(Context&& other) noexcept {
    if (this != &other) {
        reset();
        instance_ = std::exchange(other.instance_, VK_NULL_HANDLE);
        messenger_ = std::exchange(other.messenger_, VK_NULL_HANDLE);
        physical_device_ = std::exchange(other.physical_device_, VK_NULL_HANDLE);
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        compute_queue_ = std::exchange(other.compute_queue_, VK_NULL_HANDLE);
        immediate_pool_ = std::exchange(other.immediate_pool_, VK_NULL_HANDLE);
        mem_props_ = other.mem_props_;
        caps_ = std::move(other.caps_);
        devices_ = std::move(other.devices_);
        validation_state_ = std::move(other.validation_state_);
    }
    return *this;
}

void Context::reset() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (immediate_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, immediate_pool_, nullptr);
            immediate_pool_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
        compute_queue_ = VK_NULL_HANDLE;
    }
    if (messenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        auto destroy_fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroy_fn) {
            destroy_fn(instance_, messenger_, nullptr);
        }
        messenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    physical_device_ = VK_NULL_HANDLE;
}

uint32_t Context::findMemoryType(uint32_t type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const {
    if (preferred != 0) {
        const VkMemoryPropertyFlags combined = required | preferred;
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if (((type_bits & (1u << i)) != 0) &&
                ((mem_props_.memoryTypes[i].propertyFlags & combined) == combined)) {
                return i;
            }
        }
    }
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if (((type_bits & (1u << i)) != 0) &&
            ((mem_props_.memoryTypes[i].propertyFlags & required) == required)) {
            return i;
        }
    }
    throw std::runtime_error("Failed to find compatible Vulkan memory type");
}

void Context::submitAndWait(const std::function<void(VkCommandBuffer)>& record_fn) const {
    VkCommandBufferAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool = immediate_pool_;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    checkVk(vkAllocateCommandBuffers(device_, &alloc, &cmd), "vkAllocateCommandBuffers(immediate)");

    Fence fence(*this, false);
    try {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        checkVk(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");

        record_fn(cmd);

        checkVk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

        VkCommandBufferSubmitInfo cbsi{};
        cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbsi.commandBuffer = cmd;

        VkSubmitInfo2 si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbsi;

        checkVk(vkQueueSubmit2(compute_queue_, 1, &si, fence.handle()), "vkQueueSubmit2(immediate)");
        fence.wait();
    } catch (...) {
        vkFreeCommandBuffers(device_, immediate_pool_, 1, &cmd);
        throw;
    }
    vkFreeCommandBuffers(device_, immediate_pool_, 1, &cmd);
}

void Context::waitIdle() const {
    if (device_ != VK_NULL_HANDLE) {
        checkVk(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle");
    }
}

uint32_t Context::validationErrorCount() const noexcept {
    return validation_state_ ? validation_state_->errors.load(std::memory_order_relaxed) : 0u;
}

uint32_t Context::validationWarningCount() const noexcept {
    return validation_state_ ? validation_state_->warnings.load(std::memory_order_relaxed) : 0u;
}

// ============================================================================
// Buffer
// ============================================================================

Buffer::Buffer(const Context& ctx, const BufferDesc& desc)
    : device_(ctx.device()), size_(desc.size) {
    if (desc.size == 0) {
        throw std::runtime_error("Buffer size must be > 0");
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = desc.size;
    bci.usage = desc.usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    try {
        checkVk(vkCreateBuffer(device_, &bci, nullptr, &buffer_), "vkCreateBuffer");

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buffer_, &req);

        VkMemoryPropertyFlags required = desc.host_visible
            ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VkMemoryPropertyFlags preferred = 0;
        if (desc.host_visible) {
            preferred = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (desc.prefer_cached) {
                preferred |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            }
        }

        const uint32_t mem_idx = ctx.findMemoryType(req.memoryTypeBits, required, preferred);
        host_coherent_ = (ctx.memoryProperties().memoryTypes[mem_idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_idx;

        checkVk(vkAllocateMemory(device_, &mai, nullptr, &memory_), "vkAllocateMemory(Buffer)");
        checkVk(vkBindBufferMemory(device_, buffer_, memory_, 0), "vkBindBufferMemory");

        if (desc.host_visible) {
            checkVk(vkMapMemory(device_, memory_, 0, VK_WHOLE_SIZE, 0, &mapped_), "vkMapMemory");
        }
    } catch (...) {
        reset();
        throw;
    }
}

Buffer::~Buffer() {
    reset();
}

Buffer::Buffer(Buffer&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      buffer_(std::exchange(other.buffer_, VK_NULL_HANDLE)),
      memory_(std::exchange(other.memory_, VK_NULL_HANDLE)),
      size_(std::exchange(other.size_, 0)),
      mapped_(std::exchange(other.mapped_, nullptr)),
      host_coherent_(std::exchange(other.host_coherent_, false)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
        memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
        size_ = std::exchange(other.size_, 0);
        mapped_ = std::exchange(other.mapped_, nullptr);
        host_coherent_ = std::exchange(other.host_coherent_, false);
    }
    return *this;
}

void Buffer::reset() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (mapped_ != nullptr && memory_ != VK_NULL_HANDLE) {
            vkUnmapMemory(device_, memory_);
            mapped_ = nullptr;
        }
        if (buffer_ != VK_NULL_HANDLE) {
            vkDestroyBuffer(device_, buffer_, nullptr);
            buffer_ = VK_NULL_HANDLE;
        }
        if (memory_ != VK_NULL_HANDLE) {
            vkFreeMemory(device_, memory_, nullptr);
            memory_ = VK_NULL_HANDLE;
        }
    }
    device_ = VK_NULL_HANDLE;
    size_ = 0;
    host_coherent_ = false;
}

void Buffer::upload(const void* data, VkDeviceSize bytes, VkDeviceSize offset) const {
    if (!mapped_) throw std::runtime_error("Cannot upload directly to non-host-visible buffer");
    if (offset + bytes > size_) throw std::runtime_error("Buffer upload out of bounds");
    std::memcpy(static_cast<uint8_t*>(mapped_) + offset, data, static_cast<size_t>(bytes));
    if (!host_coherent_) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory_;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        checkVk(vkFlushMappedMemoryRanges(device_, 1, &range), "vkFlushMappedMemoryRanges");
    }
}

void Buffer::readback(void* dst, VkDeviceSize bytes, VkDeviceSize offset) const {
    if (!mapped_) throw std::runtime_error("Cannot readback directly from non-host-visible buffer");
    if (offset + bytes > size_) throw std::runtime_error("Buffer readback out of bounds");
    if (!host_coherent_) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory_;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        checkVk(vkInvalidateMappedMemoryRanges(device_, 1, &range), "vkInvalidateMappedMemoryRanges");
    }
    std::memcpy(dst, static_cast<const uint8_t*>(mapped_) + offset, static_cast<size_t>(bytes));
}

// ============================================================================
// Image
// ============================================================================

Image::Image(const Context& ctx, const ImageDesc& desc)
    : device_(ctx.device()),
      format_(desc.format),
      width_(desc.width),
      height_(desc.height),
      layers_(desc.layers) {
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = desc.format;
    ici.extent = {desc.width, desc.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = desc.layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = desc.usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    try {
        checkVk(vkCreateImage(device_, &ici, nullptr, &image_), "vkCreateImage");

        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device_, image_, &req);

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = ctx.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        checkVk(vkAllocateMemory(device_, &mai, nullptr, &memory_), "vkAllocateMemory(Image)");
        checkVk(vkBindImageMemory(device_, image_, memory_, 0), "vkBindImageMemory");

        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = image_;
        ivci.viewType = (desc.layers > 1 && desc.view_type == VK_IMAGE_VIEW_TYPE_2D)
            ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
            : desc.view_type;
        ivci.format = desc.format;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, desc.layers};
        checkVk(vkCreateImageView(device_, &ivci, nullptr, &view_), "vkCreateImageView");
    } catch (...) {
        reset();
        throw;
    }
}

Image::~Image() {
    reset();
}

Image::Image(Image&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      image_(std::exchange(other.image_, VK_NULL_HANDLE)),
      memory_(std::exchange(other.memory_, VK_NULL_HANDLE)),
      view_(std::exchange(other.view_, VK_NULL_HANDLE)),
      format_(std::exchange(other.format_, VK_FORMAT_UNDEFINED)),
      width_(std::exchange(other.width_, 0)),
      height_(std::exchange(other.height_, 0)),
      layers_(std::exchange(other.layers_, 0)) {}

Image& Image::operator=(Image&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        image_ = std::exchange(other.image_, VK_NULL_HANDLE);
        memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
        view_ = std::exchange(other.view_, VK_NULL_HANDLE);
        format_ = std::exchange(other.format_, VK_FORMAT_UNDEFINED);
        width_ = std::exchange(other.width_, 0);
        height_ = std::exchange(other.height_, 0);
        layers_ = std::exchange(other.layers_, 0);
    }
    return *this;
}

void Image::reset() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (view_ != VK_NULL_HANDLE) {
            vkDestroyImageView(device_, view_, nullptr);
            view_ = VK_NULL_HANDLE;
        }
        if (image_ != VK_NULL_HANDLE) {
            vkDestroyImage(device_, image_, nullptr);
            image_ = VK_NULL_HANDLE;
        }
        if (memory_ != VK_NULL_HANDLE) {
            vkFreeMemory(device_, memory_, nullptr);
            memory_ = VK_NULL_HANDLE;
        }
    }
    device_ = VK_NULL_HANDLE;
    format_ = VK_FORMAT_UNDEFINED;
    width_ = height_ = layers_ = 0;
}

// ============================================================================
// Sampler
// ============================================================================

Sampler::Sampler(const Context& ctx, const VkSamplerCreateInfo& ci)
    : device_(ctx.device()) {
    checkVk(vkCreateSampler(device_, &ci, nullptr, &sampler_), "vkCreateSampler");
}

Sampler::~Sampler() { reset(); }

Sampler::Sampler(Sampler&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      sampler_(std::exchange(other.sampler_, VK_NULL_HANDLE)) {}

Sampler& Sampler::operator=(Sampler&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        sampler_ = std::exchange(other.sampler_, VK_NULL_HANDLE);
    }
    return *this;
}

void Sampler::reset() noexcept {
    if (device_ != VK_NULL_HANDLE && sampler_ != VK_NULL_HANDLE) {
        vkDestroySampler(device_, sampler_, nullptr);
    }
    sampler_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

// ============================================================================
// ShaderModule
// ============================================================================

ShaderModule::ShaderModule(const Context& ctx, std::span<const uint32_t> spirv_words)
    : device_(ctx.device()) {
    if (spirv_words.empty()) {
        throw std::runtime_error("ShaderModule SPIR-V payload is empty");
    }
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = spirv_words.size_bytes();
    ci.pCode = spirv_words.data();
    checkVk(vkCreateShaderModule(device_, &ci, nullptr, &module_), "vkCreateShaderModule");
}

ShaderModule ShaderModule::fromFile(const Context& ctx, const std::filesystem::path& spv_path) {
    std::ifstream in(spv_path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Failed to open SPIR-V shader: " + spv_path.string());
    }
    const std::streamsize byte_size = in.tellg();
    if (byte_size <= 0 || (byte_size % 4) != 0) {
        throw std::runtime_error("Invalid SPIR-V file size: " + spv_path.string());
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(byte_size) / 4u);
    if (!in.read(reinterpret_cast<char*>(words.data()), byte_size)) {
        throw std::runtime_error("Failed to read SPIR-V shader: " + spv_path.string());
    }
    return ShaderModule(ctx, words);
}

ShaderModule::~ShaderModule() { reset(); }

ShaderModule::ShaderModule(ShaderModule&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      module_(std::exchange(other.module_, VK_NULL_HANDLE)) {}

ShaderModule& ShaderModule::operator=(ShaderModule&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        module_ = std::exchange(other.module_, VK_NULL_HANDLE);
    }
    return *this;
}

void ShaderModule::reset() noexcept {
    if (device_ != VK_NULL_HANDLE && module_ != VK_NULL_HANDLE) {
        vkDestroyShaderModule(device_, module_, nullptr);
    }
    module_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

// ============================================================================
// DescriptorSetLayout, DescriptorPool, PipelineLayout, ComputePipeline
// ============================================================================

DescriptorSetLayout::DescriptorSetLayout(const Context& ctx, std::span<const VkDescriptorSetLayoutBinding> bindings)
    : device_(ctx.device()) {
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings = bindings.data();
    checkVk(vkCreateDescriptorSetLayout(device_, &ci, nullptr, &layout_), "vkCreateDescriptorSetLayout");
}

DescriptorSetLayout::~DescriptorSetLayout() { reset(); }

DescriptorSetLayout::DescriptorSetLayout(DescriptorSetLayout&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      layout_(std::exchange(other.layout_, VK_NULL_HANDLE)) {}

DescriptorSetLayout& DescriptorSetLayout::operator=(DescriptorSetLayout&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
    }
    return *this;
}

void DescriptorSetLayout::reset() noexcept {
    if (device_ != VK_NULL_HANDLE && layout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, layout_, nullptr);
    }
    layout_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

DescriptorPool::DescriptorPool(const Context& ctx, uint32_t max_sets, std::span<const VkDescriptorPoolSize> pool_sizes)
    : device_(ctx.device()) {
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets = max_sets;
    ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    ci.pPoolSizes = pool_sizes.data();
    checkVk(vkCreateDescriptorPool(device_, &ci, nullptr, &pool_), "vkCreateDescriptorPool");
}

DescriptorPool::~DescriptorPool() { reset(); }

DescriptorPool::DescriptorPool(DescriptorPool&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      pool_(std::exchange(other.pool_, VK_NULL_HANDLE)) {}

DescriptorPool& DescriptorPool::operator=(DescriptorPool&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
    }
    return *this;
}

void DescriptorPool::reset() noexcept {
    if (device_ != VK_NULL_HANDLE && pool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, pool_, nullptr);
    }
    pool_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

VkDescriptorSet DescriptorPool::allocate(VkDescriptorSetLayout layout) const {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    checkVk(vkAllocateDescriptorSets(device_, &ai, &set), "vkAllocateDescriptorSets");
    return set;
}

PipelineLayout::PipelineLayout(const Context& ctx,
                               std::span<const VkDescriptorSetLayout> set_layouts,
                               std::span<const VkPushConstantRange> push_constants)
    : device_(ctx.device()) {
    VkPipelineLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ci.setLayoutCount = static_cast<uint32_t>(set_layouts.size());
    ci.pSetLayouts = set_layouts.data();
    ci.pushConstantRangeCount = static_cast<uint32_t>(push_constants.size());
    ci.pPushConstantRanges = push_constants.data();
    checkVk(vkCreatePipelineLayout(device_, &ci, nullptr, &layout_), "vkCreatePipelineLayout");
}

PipelineLayout::~PipelineLayout() { reset(); }

PipelineLayout::PipelineLayout(PipelineLayout&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      layout_(std::exchange(other.layout_, VK_NULL_HANDLE)) {}

PipelineLayout& PipelineLayout::operator=(PipelineLayout&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
    }
    return *this;
}

void PipelineLayout::reset() noexcept {
    if (device_ != VK_NULL_HANDLE && layout_ != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device_, layout_, nullptr);
    }
    layout_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

ComputePipeline::ComputePipeline(const Context& ctx,
                                 VkPipelineLayout layout,
                                 VkShaderModule shader,
                                 const char* entry_point,
                                 const VkSpecializationInfo* spec_info)
    : device_(ctx.device()) {
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = shader;
    ci.stage.pName = entry_point;
    ci.stage.pSpecializationInfo = spec_info;
    ci.layout = layout;
    checkVk(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline_), "vkCreateComputePipelines");
}

ComputePipeline::~ComputePipeline() { reset(); }

ComputePipeline::ComputePipeline(ComputePipeline&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE)) {}

ComputePipeline& ComputePipeline::operator=(ComputePipeline&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
    }
    return *this;
}

void ComputePipeline::reset() noexcept {
    if (device_ != VK_NULL_HANDLE && pipeline_ != VK_NULL_HANDLE) {
        vkDestroyPipeline(device_, pipeline_, nullptr);
    }
    pipeline_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

// ============================================================================
// Fence & CommandPool
// ============================================================================

Fence::Fence(const Context& ctx, bool signaled)
    : device_(ctx.device()) {
    VkFenceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    ci.flags = signaled ? VK_FENCE_CREATE_SIGNALED_BIT : 0;
    checkVk(vkCreateFence(device_, &ci, nullptr, &fence_), "vkCreateFence");
}

Fence::~Fence() { reset(); }

Fence::Fence(Fence&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      fence_(std::exchange(other.fence_, VK_NULL_HANDLE)) {}

Fence& Fence::operator=(Fence&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        fence_ = std::exchange(other.fence_, VK_NULL_HANDLE);
    }
    return *this;
}

void Fence::reset() noexcept {
    if (device_ != VK_NULL_HANDLE && fence_ != VK_NULL_HANDLE) {
        vkDestroyFence(device_, fence_, nullptr);
    }
    fence_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

void Fence::wait(uint64_t timeout_ns) const {
    checkVk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, timeout_ns), "vkWaitForFences");
}

void Fence::resetSignaled() const {
    checkVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
}

bool Fence::isSignaled() const {
    VkResult res = vkGetFenceStatus(device_, fence_);
    if (res == VK_SUCCESS) return true;
    if (res == VK_NOT_READY) return false;
    checkVk(res, "vkGetFenceStatus");
    return false;
}

CommandPool::CommandPool(const Context& ctx, VkCommandPoolCreateFlags flags)
    : device_(ctx.device()) {
    VkCommandPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    ci.flags = flags;
    ci.queueFamilyIndex = ctx.computeQueueFamily();
    checkVk(vkCreateCommandPool(device_, &ci, nullptr, &pool_), "vkCreateCommandPool");
}

CommandPool::~CommandPool() { reset(); }

CommandPool::CommandPool(CommandPool&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      pool_(std::exchange(other.pool_, VK_NULL_HANDLE)) {}

CommandPool& CommandPool::operator=(CommandPool&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
    }
    return *this;
}

void CommandPool::reset() noexcept {
    if (device_ != VK_NULL_HANDLE && pool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, pool_, nullptr);
    }
    pool_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

VkCommandBuffer CommandPool::allocatePrimary() const {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    checkVk(vkAllocateCommandBuffers(device_, &ai, &cmd), "vkAllocateCommandBuffers");
    return cmd;
}

// ============================================================================
// ReadbackRing
// ============================================================================

ReadbackRing::ReadbackRing(const Context& ctx, uint32_t slot_count, VkDeviceSize bytes_per_slot)
    : ctx_(&ctx),
      pool_(ctx, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT),
      bytes_per_slot_(bytes_per_slot) {
    if (slot_count == 0 || bytes_per_slot == 0) {
        throw std::runtime_error("ReadbackRing requires slot_count > 0 and bytes_per_slot > 0");
    }
    slots_.reserve(slot_count);
    for (uint32_t i = 0; i < slot_count; ++i) {
        Slot s;
        s.staging = Buffer(ctx, BufferDesc{
            .size = bytes_per_slot,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .host_visible = true,
            .prefer_cached = true,
        });
        s.fence = Fence(ctx, false);
        s.cmd = pool_.allocatePrimary();
        s.in_flight = false;
        slots_.push_back(std::move(s));
    }
}

ReadbackRing::~ReadbackRing() {
    if (ctx_ != nullptr && ctx_->device() != VK_NULL_HANDLE) {
        for (const auto& s : slots_) {
            VkFence f = s.fence.handle();
            if (s.in_flight && f != VK_NULL_HANDLE) {
                vkWaitForFences(ctx_->device(), 1, &f, VK_TRUE, UINT64_MAX);
            }
        }
    }
}

VkCommandBuffer ReadbackRing::beginSlot(uint32_t slot) {
    if (slot >= slots_.size()) throw std::runtime_error("ReadbackRing slot index out of bounds");
    Slot& s = slots_[slot];
    if (s.in_flight) {
        s.fence.wait();
        s.in_flight = false;
    }
    s.fence.resetSignaled();
    checkVk(vkResetCommandBuffer(s.cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checkVk(vkBeginCommandBuffer(s.cmd, &bi), "vkBeginCommandBuffer(ring)");
    return s.cmd;
}

void ReadbackRing::recordCopyFrom(uint32_t slot, VkBuffer src_buffer, VkDeviceSize bytes, VkDeviceSize src_offset) {
    if (slot >= slots_.size()) throw std::runtime_error("ReadbackRing slot index out of bounds");
    if (bytes > bytes_per_slot_) throw std::runtime_error("ReadbackRing copy exceeds slot capacity");
    Slot& s = slots_[slot];

    barrierComputeToTransferRead(s.cmd);
    VkBufferCopy region{};
    region.srcOffset = src_offset;
    region.dstOffset = 0;
    region.size = bytes;
    vkCmdCopyBuffer(s.cmd, src_buffer, s.staging.handle(), 1, &region);
    barrierTransferWriteToHost(s.cmd);
}

void ReadbackRing::submitSlot(uint32_t slot) {
    if (slot >= slots_.size()) throw std::runtime_error("ReadbackRing slot index out of bounds");
    Slot& s = slots_[slot];
    checkVk(vkEndCommandBuffer(s.cmd), "vkEndCommandBuffer(ring)");

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = s.cmd;

    VkSubmitInfo2 si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;

    checkVk(vkQueueSubmit2(ctx_->computeQueue(), 1, &si, s.fence.handle()), "vkQueueSubmit2(ring)");
    s.in_flight = true;
}

void ReadbackRing::waitAndRead(uint32_t slot, void* dst, VkDeviceSize bytes) const {
    if (slot >= slots_.size()) throw std::runtime_error("ReadbackRing slot index out of bounds");
    if (bytes > bytes_per_slot_) throw std::runtime_error("ReadbackRing read exceeds slot capacity");
    const Slot& s = slots_[slot];
    if (s.in_flight) {
        s.fence.wait();
    }
    s.staging.readback(dst, bytes, 0);
}

bool ReadbackRing::isSlotComplete(uint32_t slot) const {
    if (slot >= slots_.size()) throw std::runtime_error("ReadbackRing slot index out of bounds");
    const Slot& s = slots_[slot];
    if (!s.in_flight) return true;
    return s.fence.isSignaled();
}

void ReadbackRing::waitAll() const {
    for (const auto& s : slots_) {
        if (s.in_flight) {
            s.fence.wait();
        }
    }
}

void ReadbackRing::saveSlotSnapshot(uint32_t slot, VkDeviceSize bytes, const std::filesystem::path& out_path) const {
    std::vector<uint8_t> tmp(static_cast<size_t>(bytes));
    waitAndRead(slot, tmp.data(), bytes);
    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open snapshot output: " + out_path.string());
    out.write(reinterpret_cast<const char*>(tmp.data()), static_cast<std::streamsize>(bytes));
    if (!out) throw std::runtime_error("Failed to write snapshot output: " + out_path.string());
}

// ============================================================================
// Synchronization2 Barrier Helpers
// ============================================================================

void memoryBarrier(VkCommandBuffer cmd,
                   VkPipelineStageFlags2 src_stage,
                   VkAccessFlags2 src_access,
                   VkPipelineStageFlags2 dst_stage,
                   VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = src_stage;
    mb.srcAccessMask = src_access;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void bufferBarrier(VkCommandBuffer cmd,
                   VkBuffer buffer,
                   VkDeviceSize offset,
                   VkDeviceSize size,
                   VkPipelineStageFlags2 src_stage,
                   VkAccessFlags2 src_access,
                   VkPipelineStageFlags2 dst_stage,
                   VkAccessFlags2 dst_access) {
    VkBufferMemoryBarrier2 bb{};
    bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    bb.srcStageMask = src_stage;
    bb.srcAccessMask = src_access;
    bb.dstStageMask = dst_stage;
    bb.dstAccessMask = dst_access;
    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = buffer;
    bb.offset = offset;
    bb.size = size;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.bufferMemoryBarrierCount = 1;
    dep.pBufferMemoryBarriers = &bb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void imageBarrier(VkCommandBuffer cmd,
                  VkImage image,
                  VkImageLayout old_layout,
                  VkImageLayout new_layout,
                  VkPipelineStageFlags2 src_stage,
                  VkAccessFlags2 src_access,
                  VkPipelineStageFlags2 dst_stage,
                  VkAccessFlags2 dst_access,
                  uint32_t layer_count) {
    VkImageMemoryBarrier2 ib{};
    ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    ib.srcStageMask = src_stage;
    ib.srcAccessMask = src_access;
    ib.dstStageMask = dst_stage;
    ib.dstAccessMask = dst_access;
    ib.oldLayout = old_layout;
    ib.newLayout = new_layout;
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = image;
    ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layer_count};

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &ib;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void barrierTransferWriteToCompute(VkCommandBuffer cmd) {
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT);
}

void barrierComputeToCompute(VkCommandBuffer cmd) {
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

void barrierComputeToTransferRead(VkCommandBuffer cmd) {
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_TRANSFER_READ_BIT);
}

void barrierTransferWriteToHost(VkCommandBuffer cmd) {
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_HOST_BIT,
                  VK_ACCESS_2_HOST_READ_BIT);
}

} // namespace engine::rhi
