#include "engine/surface_nets.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace engine {

namespace {

constexpr uint32_t kSnPassClear         = 0u;
constexpr uint32_t kSnPassSplat         = 1u;
constexpr uint32_t kSnPassVertices      = 2u;
constexpr uint32_t kSnPassQuads         = 3u;
constexpr uint32_t kSnPassSmoothCompute = 4u;
constexpr uint32_t kSnPassSmoothApply   = 5u;

void barrierComputeToComputeAndIndirect(VkCommandBuffer cmd) {
    rhi::memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}

std::filesystem::path resolveSurfaceNetsShaderDir(const std::filesystem::path& requested) {
    if (!requested.empty() && std::filesystem::exists(requested / "surface_nets.comp.spv")) {
        return requested;
    }
    const std::filesystem::path candidates[] = {
        "shaders",
        "build/shaders",
        "build/Release/shaders",
        "build/Debug/shaders",
        "build_mesh/shaders",
        "build_mesh/Release/shaders",
        "../shaders",
    };
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c / "surface_nets.comp.spv")) {
            return c;
        }
    }
    throw std::runtime_error(
        "SurfaceNetsExtractor: failed to locate surface_nets.comp.spv. "
        "Set SurfaceNetsConfig::shader_dir explicitly.");
}

} // namespace

// ============================================================================
// Construction & Teardown
// ============================================================================

SurfaceNetsExtractor::SurfaceNetsExtractor(const rhi::Context& ctx,
                                           VkDescriptorSetLayout sim_set_layout,
                                           const SurfaceNetsConfig& config)
    : ctx_(&ctx),
      cfg_(config) {
    if (sim_set_layout == VK_NULL_HANDLE) {
        throw std::runtime_error("SurfaceNetsExtractor requires a valid SimEngine descriptor set layout");
    }
    if (cfg_.max_bricks == 0u || cfg_.max_bricks > kMaxBricks3D) {
        cfg_.max_bricks = kMaxBricks3D;
    }
    if (cfg_.max_vertices == 0u) {
        cfg_.max_vertices = 65536u;
    }
    if (cfg_.max_indices < 6u) {
        cfg_.max_indices = 6u * cfg_.max_vertices;
    }
    // Round max_indices down to a multiple of 6 (each quad emits 6 indices = 2 triangles)
    cfg_.max_indices = (cfg_.max_indices / 6u) * 6u;

    const std::filesystem::path shader_dir = resolveSurfaceNetsShaderDir(cfg_.shader_dir);
    createResources(sim_set_layout, shader_dir);
}

SurfaceNetsExtractor::~SurfaceNetsExtractor() {
    if (ctx_ != nullptr && ctx_->device() != VK_NULL_HANDLE) {
        ctx_->waitIdle();
        if (timestamp_pool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(ctx_->device(), timestamp_pool_, nullptr);
            timestamp_pool_ = VK_NULL_HANDLE;
        }
    }
}

void SurfaceNetsExtractor::createResources(VkDescriptorSetLayout sim_set_layout,
                                           const std::filesystem::path& shader_dir) {
    using namespace rhi;

    const VkDeviceSize max_nodes = static_cast<VkDeviceSize>(cfg_.max_bricks) * kBrickNodes;
    const VkDeviceSize max_verts = static_cast<VkDeviceSize>(cfg_.max_vertices);
    const VkDeviceSize max_idxs  = static_cast<VkDeviceSize>(cfg_.max_indices);

    constexpr VkBufferUsageFlags kStorageRw =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    // Set 1 Binding 0: ParamsUbo
    params_ubo_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(ParamsUbo),
        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = false,
    });
    params_staging_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(ParamsUbo),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .host_visible = true,
        .prefer_cached = false,
    });

    // Set 1 Bindings 1..6: Per-brick-node density/attribute fields + dual cell/vertex maps
    sn_node0_buf_      = Buffer(*ctx_, BufferDesc{max_nodes * 16ull,              kStorageRw, false});
    sn_node1_buf_      = Buffer(*ctx_, BufferDesc{max_nodes * 16ull,              kStorageRw, false});
    sn_node2_buf_      = Buffer(*ctx_, BufferDesc{max_nodes * 16ull,              kStorageRw, false});
    sn_node3_buf_      = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(float),      kStorageRw, false});
    cell_to_vert_buf_  = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(uint32_t),   kStorageRw, false});
    vert_cell_ref_buf_ = Buffer(*ctx_, BufferDesc{max_verts * sizeof(uint32_t),   kStorageRw, false});

    // Set 1 Bindings 7..11: Output vertex/index/indirect buffers + counters + smoothing scratch
    vertex_buf_ = Buffer(*ctx_, BufferDesc{
        .size = max_verts * sizeof(SurfaceVertex),
        .usage = kStorageRw | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        .host_visible = false,
    });
    index_buf_ = Buffer(*ctx_, BufferDesc{
        .size = max_idxs * sizeof(uint32_t),
        .usage = kStorageRw | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        .host_visible = false,
    });
    indirect_draw_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(VkDrawIndexedIndirectCommand),
        .usage = kStorageRw | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        .host_visible = false,
    });
    sn_counters_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(SnCountersGpu),
        .usage = kStorageRw | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        .host_visible = false,
    });
    smooth_scratch_buf_ = Buffer(*ctx_, BufferDesc{
        .size = max_verts * 16ull,
        .usage = kStorageRw,
        .host_visible = false,
    });

    // Small persistent host-visible readback buffers
    counters_readback_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(SnCountersGpu),
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = true,
        .prefer_cached = true,
    });
    indirect_readback_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(VkDrawIndexedIndirectCommand),
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = true,
        .prefer_cached = true,
    });

    // Zero initial indirect & counter state
    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, sn_counters_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, indirect_draw_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        barrierTransferWriteToCompute(cmd);
    });

    // Set 1 Descriptor Layout (12 bindings: 1 UBO + 11 SSBOs)
    std::array<VkDescriptorSetLayoutBinding, 12> bindings{};
    for (uint32_t i = 0; i < 12u; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].descriptorType = (i == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    sn_set_layout_ = DescriptorSetLayout(*ctx_, bindings);

    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 11u},
    };
    desc_pool_ = DescriptorPool(*ctx_, 1u, pool_sizes);
    sn_desc_set_ = desc_pool_.allocate(sn_set_layout_.handle());

    const Buffer* bufs[12] = {
        &params_ubo_buf_,
        &sn_node0_buf_,
        &sn_node1_buf_,
        &sn_node2_buf_,
        &sn_node3_buf_,
        &cell_to_vert_buf_,
        &vert_cell_ref_buf_,
        &vertex_buf_,
        &index_buf_,
        &indirect_draw_buf_,
        &sn_counters_buf_,
        &smooth_scratch_buf_,
    };
    std::array<VkDescriptorBufferInfo, 12> infos{};
    std::array<VkWriteDescriptorSet, 12> writes{};
    for (uint32_t i = 0; i < 12u; ++i) {
        infos[i] = {bufs[i]->handle(), 0u, bufs[i]->size()};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = sn_desc_set_;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = (i == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);

    // Pipeline layout: Set 0 = SimEngine layout, Set 1 = Surface Nets layout, Push3D (16 B)
    const VkDescriptorSetLayout set_layouts[2] = {sim_set_layout, sn_set_layout_.handle()};
    const VkPushConstantRange pc_range[1] = {
        {VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(Push3D)},
    };
    pipe_layout_ = PipelineLayout(*ctx_, set_layouts, pc_range);

    const ShaderModule mod = ShaderModule::fromFile(*ctx_, shader_dir / "surface_nets.comp.spv");
    pipeline_ = ComputePipeline(*ctx_, pipe_layout_.handle(), mod.handle());

    // Query GPU timestamp support for accurate hardware GPU timing (ms)
    VkPhysicalDeviceProperties pd_props{};
    vkGetPhysicalDeviceProperties(ctx_->physicalDevice(), &pd_props);
    uint32_t qf_count = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx_->physicalDevice(), &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx_->physicalDevice(), &qf_count, qf_props.data());

    const uint32_t qf = ctx_->computeQueueFamily();
    if (qf < qf_count && qf_props[qf].timestampValidBits > 0u && pd_props.limits.timestampPeriod > 0.0f) {
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2u;
        if (vkCreateQueryPool(ctx_->device(), &qpci, nullptr, &timestamp_pool_) == VK_SUCCESS) {
            timestamp_period_ns_ = static_cast<double>(pd_props.limits.timestampPeriod);
            timestamps_supported_ = true;
        }
    }
}

void SurfaceNetsExtractor::uploadParams(const SurfaceNetsExtractParams& params) {
    ParamsUbo ubo{};
    ubo.target_body_id   = params.target_body_id;
    ubo.max_vertices     = cfg_.max_vertices;
    ubo.max_indices      = cfg_.max_indices;
    ubo.max_bricks       = cfg_.max_bricks;
    ubo.phi_iso          = params.phi_iso;
    ubo.crack_threshold  = params.crack_damage_threshold;
    ubo.crack_carve_gain = params.crack_carve_gain;
    ubo.density_scale    = params.density_scale;
    ubo.flags            = 0u;
    params_staging_buf_.upload(&ubo, sizeof(ParamsUbo));
}

// ============================================================================
// Multi-Pass GPU Surface Nets Execution
// ============================================================================

void SurfaceNetsExtractor::recordExtract(VkCommandBuffer cmd,
                                         const SimEngine& sim,
                                         const SurfaceNetsExtractParams& params,
                                         bool record_timestamps) {
    if (sim.maxBricks() > cfg_.max_bricks) {
        std::ostringstream oss;
        oss << "SurfaceNetsExtractor: SimEngine maxBricks (" << sim.maxBricks()
            << ") exceeds extractor max_bricks (" << cfg_.max_bricks << ")";
        throw std::runtime_error(oss.str());
    }

    uploadParams(params);

    const bool use_ts = record_timestamps && timestamps_supported_ && (timestamp_pool_ != VK_NULL_HANDLE);
    if (use_ts) {
        vkCmdResetQueryPool(cmd, timestamp_pool_, 0u, 2u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, timestamp_pool_, 0u);
    }

    // Upload params UBO + reset counters & indirect draw command (safe even if activeBrickCount == 0)
    VkBufferCopy ubo_copy{0u, 0u, sizeof(ParamsUbo)};
    vkCmdCopyBuffer(cmd, params_staging_buf_.handle(), params_ubo_buf_.handle(), 1u, &ubo_copy);

    vkCmdFillBuffer(cmd, sn_counters_buf_.handle(), 0u, sizeof(SnCountersGpu), 0u);

    VkDrawIndexedIndirectCommand init_draw{};
    init_draw.indexCount = 0u;
    init_draw.instanceCount = 1u;
    init_draw.firstIndex = 0u;
    init_draw.vertexOffset = 0;
    init_draw.firstInstance = 0u;
    vkCmdUpdateBuffer(cmd, indirect_draw_buf_.handle(), 0u, sizeof(init_draw), &init_draw);

    rhi::barrierTransferWriteToCompute(cmd);

    // Bind Surface Nets pipeline + Set 0 (SimEngine live GPU buffers) + Set 1 (Surface Nets scratch/output)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.handle());
    const VkDescriptorSet sets[2] = {sim.simDescriptorSet(), sn_desc_set_};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_.handle(), 0u, 2u, sets, 0u, nullptr);

    const VkBuffer sim_counters = sim.countersBuffer();

    // Pass 0a: Indirect active-brick clear
    Push3D pc{kSnPassClear, params.target_body_id, 0u, 0u};
    vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
    rhi::barrierComputeToCompute(cmd);

    // Pass 0b: Indirect per-body particle density + attribute splat (with crack-normal suppression)
    pc.pass_mode = kSnPassSplat;
    vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, g2p2g_dispatch_args));
    rhi::barrierComputeToCompute(cmd);

    // Pass 1: Dual vertex placement at zero-crossing edge centroid + attribute interpolation + smooth normal
    pc.pass_mode = kSnPassVertices;
    vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
    rhi::barrierComputeToCompute(cmd);

    // Pass 2: Quad/triangle emission via brickNeighbors[brick*27] + indirect draw args
    pc.pass_mode = kSnPassQuads;
    vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
    barrierComputeToComputeAndIndirect(cmd);

    // Pass 3 (Optional): Volume-preserving Taubin (lambda / mu) Laplacian smoothing on dual vertices
    if (params.smooth_iterations > 0u) {
        const uint32_t total_steps = params.smooth_iterations * 2u;
        for (uint32_t s = 0u; s < total_steps; ++s) {
            const float w = ((s & 1u) == 0u) ? params.smooth_lambda : params.smooth_mu;
            const bool is_final = (s + 1u == total_steps);

            pc.pass_mode = kSnPassSmoothCompute;
            pc.flags = 0u;
            pc.aux = std::bit_cast<uint32_t>(w);
            vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatchIndirect(cmd, sn_counters_buf_.handle(), offsetof(SnCountersGpu, smooth_dispatch_args));
            rhi::barrierComputeToCompute(cmd);

            pc.pass_mode = kSnPassSmoothApply;
            pc.flags = is_final ? 1u : 0u; // Refresh smooth outward normals on final apply
            pc.aux = 0u;
            vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatchIndirect(cmd, sn_counters_buf_.handle(), offsetof(SnCountersGpu, smooth_dispatch_args));
            rhi::barrierComputeToCompute(cmd);
        }
    }

    if (use_ts) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, timestamp_pool_, 1u);
    }
}

SurfaceNetsStats SurfaceNetsExtractor::extract(const SimEngine& sim,
                                               const SurfaceNetsExtractParams& params) {
    const auto t0 = std::chrono::steady_clock::now();

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        recordExtract(cmd, sim, params, /*record_timestamps=*/true);

        rhi::barrierComputeToTransferRead(cmd);
        VkBufferCopy c_cnt{0u, 0u, sizeof(SnCountersGpu)};
        vkCmdCopyBuffer(cmd, sn_counters_buf_.handle(), counters_readback_buf_.handle(), 1u, &c_cnt);
        VkBufferCopy c_ind{0u, 0u, sizeof(VkDrawIndexedIndirectCommand)};
        vkCmdCopyBuffer(cmd, indirect_draw_buf_.handle(), indirect_readback_buf_.handle(), 1u, &c_ind);
        rhi::barrierTransferWriteToHost(cmd);
    });

    const auto t1 = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    SnCountersGpu gpu_cnt{};
    counters_readback_buf_.readback(&gpu_cnt, sizeof(SnCountersGpu));

    VkDrawIndexedIndirectCommand ind{};
    indirect_readback_buf_.readback(&ind, sizeof(VkDrawIndexedIndirectCommand));

    double gpu_ms = wall_ms;
    if (timestamps_supported_ && timestamp_pool_ != VK_NULL_HANDLE) {
        uint64_t ts[2] = {0u, 0u};
        const VkResult qr = vkGetQueryPoolResults(
            ctx_->device(),
            timestamp_pool_,
            0u,
            2u,
            sizeof(ts),
            ts,
            sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (qr == VK_SUCCESS && ts[1] >= ts[0]) {
            gpu_ms = static_cast<double>(ts[1] - ts[0]) * timestamp_period_ns_ * 1e-6;
        }
    }

    const Counters3D sim_c = sim.readCounters();

    SurfaceNetsStats stats{};
    stats.vertex_count   = std::min(gpu_cnt.vert_count, cfg_.max_vertices);
    stats.index_count    = std::min(ind.indexCount, cfg_.max_indices);
    stats.triangle_count = stats.index_count / 3u;
    stats.active_bricks  = sim_c.active_brick_count;
    stats.vert_overflow  = gpu_cnt.vert_overflow;
    stats.index_overflow = gpu_cnt.index_overflow;
    stats.gpu_time_ms    = gpu_ms;
    stats.wall_time_ms   = wall_ms;
    last_stats_ = stats;
    return stats;
}

SurfaceMeshCpu SurfaceNetsExtractor::downloadMesh() const {
    SurfaceMeshCpu out{};
    out.stats = last_stats_;

    // Read current indirect command
    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        rhi::barrierComputeToTransferRead(cmd);
        VkBufferCopy c_ind{0u, 0u, sizeof(VkDrawIndexedIndirectCommand)};
        vkCmdCopyBuffer(cmd, indirect_draw_buf_.handle(), indirect_readback_buf_.handle(), 1u, &c_ind);
        VkBufferCopy c_cnt{0u, 0u, sizeof(SnCountersGpu)};
        vkCmdCopyBuffer(cmd, sn_counters_buf_.handle(), counters_readback_buf_.handle(), 1u, &c_cnt);
        rhi::barrierTransferWriteToHost(cmd);
    });

    SnCountersGpu gpu_cnt{};
    counters_readback_buf_.readback(&gpu_cnt, sizeof(SnCountersGpu));
    indirect_readback_buf_.readback(&out.indirect_cmd, sizeof(VkDrawIndexedIndirectCommand));

    const uint32_t v_count = std::min(gpu_cnt.vert_count, cfg_.max_vertices);
    const uint32_t i_count = std::min(out.indirect_cmd.indexCount, cfg_.max_indices);
    out.stats.vertex_count   = v_count;
    out.stats.index_count    = i_count;
    out.stats.triangle_count = i_count / 3u;
    out.stats.vert_overflow  = gpu_cnt.vert_overflow;
    out.stats.index_overflow = gpu_cnt.index_overflow;

    out.vertices.resize(v_count);
    out.indices.resize(i_count);
    if (v_count == 0u && i_count == 0u) {
        return out;
    }

    const VkDeviceSize v_bytes = static_cast<VkDeviceSize>(v_count) * sizeof(SurfaceVertex);
    const VkDeviceSize i_bytes = static_cast<VkDeviceSize>(i_count) * sizeof(uint32_t);

    rhi::Buffer stage(*ctx_, rhi::BufferDesc{
        .size = std::max<VkDeviceSize>(v_bytes + i_bytes, 16ull),
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = true,
        .prefer_cached = true,
    });

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        rhi::barrierComputeToTransferRead(cmd);
        if (v_bytes > 0u) {
            VkBufferCopy cv{0u, 0u, v_bytes};
            vkCmdCopyBuffer(cmd, vertex_buf_.handle(), stage.handle(), 1u, &cv);
        }
        if (i_bytes > 0u) {
            VkBufferCopy ci{0u, v_bytes, i_bytes};
            vkCmdCopyBuffer(cmd, index_buf_.handle(), stage.handle(), 1u, &ci);
        }
        rhi::barrierTransferWriteToHost(cmd);
    });

    if (v_bytes > 0u) {
        stage.readback(out.vertices.data(), v_bytes, 0u);
    }
    if (i_bytes > 0u) {
        stage.readback(out.indices.data(), i_bytes, v_bytes);
    }
    return out;
}

} // namespace engine
