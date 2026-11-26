#include "engine/sim.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace engine {

namespace {

constexpr uint32_t kAllocPassClear          = 0u;
constexpr uint32_t kAllocPassInsertParts    = 1u;
constexpr uint32_t kAllocPassExpandHalo     = 2u;
constexpr uint32_t kAllocPassBuildNeighbors = 3u;

constexpr uint32_t kSortPassBuildKeys       = 0u;
constexpr uint32_t kSortPassBuildRuns       = 1u;
constexpr uint32_t kSortPassFinalizeArgs    = 2u;

constexpr uint32_t kGridPassSolveAndClear   = 0u;
constexpr uint32_t kGridPassSolveNeighbor   = 1u;
constexpr uint32_t kGridPassClearGaccOnly   = 2u;

constexpr uint32_t kRadixPassHistogram      = 0u;
constexpr uint32_t kRadixPassScanTiles      = 1u;
constexpr uint32_t kRadixPassScanGlobal     = 2u;
constexpr uint32_t kRadixPassScatter        = 3u;

constexpr uint32_t kWgParticles             = 256u;
constexpr uint32_t kRadixBins               = 16u;
constexpr uint32_t kMlpTotalWordsMin        = 380u;

uint32_t ceilDiv(uint32_t n, uint32_t d) {
    return (n + d - 1u) / d;
}

void barrierComputeToComputeAndIndirect(VkCommandBuffer cmd) {
    rhi::memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}

std::filesystem::path resolveShaderDir(const std::filesystem::path& requested) {
    if (!requested.empty() && std::filesystem::exists(requested / "g2p2g.comp.spv")) {
        return requested;
    }
    const std::filesystem::path candidates[] = {
        "shaders",
        "build/shaders",
        "build/Release/shaders",
        "build/Debug/shaders",
        "../shaders",
    };
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c / "g2p2g.comp.spv")) {
            return c;
        }
    }
    throw std::runtime_error(
        "SimEngine: failed to locate compiled SPIR-V shaders (g2p2g.comp.spv). "
        "Set SimConfig::shader_dir explicitly.");
}

} // namespace

// ============================================================================
// Construction & Teardown
// ============================================================================

SimEngine::SimEngine(const rhi::Context& ctx,
                     const SimConfig& config,
                     std::span<const MaterialCard> materials)
    : ctx_(&ctx),
      cfg_(config),
      materials_(materials.begin(), materials.end()) {
    if (materials_.empty()) {
        throw std::runtime_error("SimEngine requires at least one MaterialCard");
    }
    if (cfg_.dx <= 0.0 || !std::isfinite(cfg_.dx)) {
        throw std::runtime_error("SimConfig::dx must be finite and > 0");
    }
    if (cfg_.grid_nx < 4u || cfg_.grid_ny < 4u || cfg_.grid_nz < 4u) {
        throw std::runtime_error("SimConfig grid dimensions must each be >= 4");
    }
    if (cfg_.max_particles == 0u) {
        throw std::runtime_error("SimConfig::max_particles must be > 0");
    }
    if (cfg_.max_bricks == 0u || cfg_.max_bricks > kMaxBricks3D) {
        cfg_.max_bricks = kMaxBricks3D;
    }
    if (cfg_.particles_per_cell <= 0.0f) {
        cfg_.particles_per_cell = cfg_.slab_2d ? 4.0f : 8.0f;
    }

    max_card_cp_ = 0.0;
    for (const auto& m : materials_) {
        max_card_cp_ = std::max(max_card_cp_, m.c_p);
    }
    body_wave_.fill(static_cast<float>(materials_[0].c_p));

    const std::filesystem::path shader_dir = resolveShaderDir(cfg_.shader_dir);
    createBuffersAndMaterials(materials_);
    createPipelines(shader_dir);
    writeDescriptorSets();
}

SimEngine::~SimEngine() {
    if (ctx_ != nullptr && ctx_->device() != VK_NULL_HANDLE) {
        ctx_->waitIdle();
    }
}

void SimEngine::createBuffersAndMaterials(std::span<const MaterialCard> materials) {
    using namespace rhi;
    const VkDeviceSize max_p = cfg_.max_particles;
    const VkDeviceSize max_nodes = static_cast<VkDeviceSize>(cfg_.max_bricks) * kBrickNodes;
    const VkDeviceSize max_runs = std::max<VkDeviceSize>(max_p, static_cast<VkDeviceSize>(cfg_.max_bricks) * 4ull);
    const uint32_t max_tiles = std::max<uint32_t>(ceilDiv(cfg_.max_particles, kWgParticles), 1u);

    constexpr VkBufferUsageFlags kStorageRw =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    // Binding 0: FrameUbo3D
    ubo_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(FrameUbo3D),
        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = false,
    });
    ubo_staging_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(FrameUbo3D),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .host_visible = true,
        .prefer_cached = false,
    });

    // Build GPU material table + packed LUT layers + packed MLP words
    std::vector<MaterialGpu3D> gpu_mats;
    gpu_mats.reserve(materials.size());

    uint32_t lut_w = 0u;
    uint32_t lut_h = 0u;
    uint32_t total_lut_layers = 0u;
    std::vector<uint16_t> lut_pixels;

    std::vector<uint32_t> mlp_words;

    for (const auto& card : materials) {
        uint32_t lut_layer_off = 0u;
        if (card.has_lut) {
            if (!has_thermo_lut_) {
                has_thermo_lut_ = true;
                active_lut_header_ = card.lut_header;
                lut_w = card.lut_header.width;
                lut_h = card.lut_header.height;
            } else if (card.lut_header.width != lut_w || card.lut_header.height != lut_h) {
                throw std::runtime_error("SimEngine: all LUT-bearing cards must share identical ALUT width/height");
            }
            lut_layer_off = total_lut_layers;
            total_lut_layers += card.lut_header.layers;
            lut_pixels.insert(lut_pixels.end(), card.lut_half_data.begin(), card.lut_half_data.end());
        }

        uint32_t mlp_word_off = 0u;
        if (card.has_mlp) {
            mlp_word_off = static_cast<uint32_t>(mlp_words.size());
            const uint32_t* hdr_u32 = reinterpret_cast<const uint32_t*>(&card.mlp_header);
            mlp_words.insert(mlp_words.end(), hdr_u32, hdr_u32 + sizeof(MlpHeader) / sizeof(uint32_t));
            const uint32_t* norm_u32 = reinterpret_cast<const uint32_t*>(&card.mlp_norm);
            mlp_words.insert(mlp_words.end(), norm_u32, norm_u32 + sizeof(MlpNormStats) / sizeof(uint32_t));
            const size_t n_halves = card.mlp_weight_half_data.size();
            for (size_t i = 0; i < n_halves; i += 2) {
                const uint32_t lo = card.mlp_weight_half_data[i];
                const uint32_t hi = (i + 1 < n_halves) ? card.mlp_weight_half_data[i + 1] : 0u;
                mlp_words.push_back(lo | (hi << 16u));
            }
        }

        gpu_mats.push_back(card.toGpu(lut_layer_off, mlp_word_off));
    }

    if (mlp_words.size() < kMlpTotalWordsMin) {
        mlp_words.resize(kMlpTotalWordsMin, 0u);
    }

    if (!has_thermo_lut_) {
        lut_w = 2u;
        lut_h = 2u;
        total_lut_layers = 3u;
        lut_pixels.assign(static_cast<size_t>(lut_w) * lut_h * total_lut_layers * 4u, 0u);
    }

    // Binding 1: Materials3D
    const VkDeviceSize mats_bytes = gpu_mats.size() * sizeof(MaterialGpu3D);
    materials_buf_ = Buffer(*ctx_, BufferDesc{
        .size = mats_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = false,
    });
    Buffer mats_stage(*ctx_, BufferDesc{
        .size = mats_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .host_visible = true,
    });
    mats_stage.upload(gpu_mats.data(), mats_bytes);

    // Binding 23: KineticsMlp_Buf
    const VkDeviceSize mlp_bytes = mlp_words.size() * sizeof(uint32_t);
    mlp_words_buf_ = Buffer(*ctx_, BufferDesc{
        .size = mlp_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = false,
    });
    Buffer mlp_stage(*ctx_, BufferDesc{
        .size = mlp_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .host_visible = true,
    });
    mlp_stage.upload(mlp_words.data(), mlp_bytes);

    // Binding 24: Thermo LUT 2D Array RGBA16F + Linear Clamp-to-Edge Sampler
    thermo_lut_img_ = Image(*ctx_, ImageDesc{
        .width = lut_w,
        .height = lut_h,
        .layers = total_lut_layers,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
    });
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    thermo_lut_sampler_ = Sampler(*ctx_, sci);

    const VkDeviceSize lut_bytes = lut_pixels.size() * sizeof(uint16_t);
    Buffer lut_stage(*ctx_, BufferDesc{
        .size = lut_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .host_visible = true,
    });
    lut_stage.upload(lut_pixels.data(), lut_bytes);

    // Bindings 2..11: Locked 136 B Particle SoA + 16 B x0_crack
    px_m_buf_     = Buffer(*ctx_, BufferDesc{max_p * 16ull, kStorageRw, false});
    pv_h_buf_     = Buffer(*ctx_, BufferDesc{max_p * 16ull, kStorageRw, false});
    ph0_buf_      = Buffer(*ctx_, BufferDesc{max_p * 16ull, kStorageRw, false});
    ph1_buf_      = Buffer(*ctx_, BufferDesc{max_p * 16ull, kStorageRw, false});
    ph2_s_buf_    = Buffer(*ctx_, BufferDesc{max_p * 16ull, kStorageRw, false});
    pz_buf_       = Buffer(*ctx_, BufferDesc{max_p * 16ull, kStorageRw, false});
    pc0_buf_      = Buffer(*ctx_, BufferDesc{max_p * 16ull, kStorageRw, false});
    pc1_buf_      = Buffer(*ctx_, BufferDesc{max_p * 16ull, kStorageRw, false});
    pc2_f_buf_    = Buffer(*ctx_, BufferDesc{max_p * 8ull,  kStorageRw, false});
    x0_crack_buf_ = Buffer(*ctx_, BufferDesc{max_p * 16ull, kStorageRw, false});

    // Bindings 12..15: Sparse-Brick Grid Buffers
    gacc_buf_     = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(GNode3D), kStorageRw, false});
    gvel_buf_     = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(GVel3D),  kStorageRw, false});
    gthermal_buf_ = Buffer(*ctx_, BufferDesc{max_nodes * 16ull,           kStorageRw, false});
    gj_buf_       = Buffer(*ctx_, BufferDesc{max_nodes * 16ull,           kStorageRw, false});

    // Bindings 16..22: Hash Table, Active Bricks, Neighbors, Sort, Runs, Counters
    brick_hash_buf_      = Buffer(*ctx_, BufferDesc{static_cast<VkDeviceSize>(kBrickHashSlots) * 8ull, kStorageRw, false});
    active_bricks_buf_   = Buffer(*ctx_, BufferDesc{static_cast<VkDeviceSize>(cfg_.max_bricks) * sizeof(BrickMeta), kStorageRw, false});
    brick_neighbors_buf_ = Buffer(*ctx_, BufferDesc{static_cast<VkDeviceSize>(cfg_.max_bricks) * kBrickNeighbors * sizeof(uint32_t), kStorageRw, false});
    sort_keys_buf_       = Buffer(*ctx_, BufferDesc{max_p * sizeof(uint32_t), kStorageRw, false});
    sort_indices_buf_    = Buffer(*ctx_, BufferDesc{max_p * sizeof(uint32_t), kStorageRw, false});
    brick_runs_buf_      = Buffer(*ctx_, BufferDesc{max_runs * sizeof(BrickRun), kStorageRw, false});
    counters_buf_        = Buffer(*ctx_, BufferDesc{
        .size = sizeof(Counters3D),
        .usage = kStorageRw | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        .host_visible = false,
    });
    counters_readback_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(Counters3D),
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = true,
        .prefer_cached = true,
    });

    // Binding 25: Stress Trace Buffer
    trace_buf_ = Buffer(*ctx_, BufferDesc{static_cast<VkDeviceSize>(kTraceLength) * sizeof(TraceSample), kStorageRw, false});

    // GPU Radix Sort scratch buffers
    sort_keys_alt_buf_    = Buffer(*ctx_, BufferDesc{max_p * sizeof(uint32_t), kStorageRw, false});
    sort_indices_alt_buf_ = Buffer(*ctx_, BufferDesc{max_p * sizeof(uint32_t), kStorageRw, false});
    sort_tile_hist_buf_   = Buffer(*ctx_, BufferDesc{static_cast<VkDeviceSize>(kRadixBins) * max_tiles * sizeof(uint32_t), kStorageRw, false});
    sort_globals_buf_     = Buffer(*ctx_, BufferDesc{32ull * sizeof(uint32_t), kStorageRw, false});

    // Upload materials, MLP, LUT image, and zero initial grid/counters/trace in one batch
    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        VkBufferCopy c_mat{0, 0, mats_bytes};
        vkCmdCopyBuffer(cmd, mats_stage.handle(), materials_buf_.handle(), 1, &c_mat);

        VkBufferCopy c_mlp{0, 0, mlp_bytes};
        vkCmdCopyBuffer(cmd, mlp_stage.handle(), mlp_words_buf_.handle(), 1, &c_mlp);

        imageBarrier(cmd, thermo_lut_img_.handle(),
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     total_lut_layers);

        VkBufferImageCopy region{};
        region.bufferOffset = 0;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, total_lut_layers};
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {lut_w, lut_h, 1};
        vkCmdCopyBufferToImage(cmd, lut_stage.handle(), thermo_lut_img_.handle(),
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        imageBarrier(cmd, thermo_lut_img_.handle(),
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     total_lut_layers);

        vkCmdFillBuffer(cmd, gacc_buf_.handle(), 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, gvel_buf_.handle(), 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, gthermal_buf_.handle(), 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, gj_buf_.handle(), 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, counters_buf_.handle(), 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, trace_buf_.handle(), 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, sort_globals_buf_.handle(), 0, VK_WHOLE_SIZE, 0u);
        barrierTransferWriteToCompute(cmd);
    });
}

void SimEngine::createPipelines(const std::filesystem::path& shader_dir) {
    using namespace rhi;

    // Unified 26-binding Set 0 layout matching common_3d.glsl
    std::array<VkDescriptorSetLayoutBinding, 26> sim_bindings{};
    for (uint32_t i = 0; i < 26u; ++i) {
        sim_bindings[i].binding = i;
        sim_bindings[i].descriptorCount = 1u;
        sim_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        if (i == 0u) {
            sim_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        } else if (i == 24u) {
            sim_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        } else {
            sim_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
    }
    sim_set_layout_ = DescriptorSetLayout(*ctx_, sim_bindings);

    // 6-binding layout for radix_sort.comp
    std::array<VkDescriptorSetLayoutBinding, 6> sort_bindings{};
    for (uint32_t i = 0; i < 6u; ++i) {
        sort_bindings[i].binding = i;
        sort_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sort_bindings[i].descriptorCount = 1u;
        sort_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    sort_set_layout_ = DescriptorSetLayout(*ctx_, sort_bindings);

    const VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 30u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u},
    };
    desc_pool_ = DescriptorPool(*ctx_, 2u, pool_sizes);
    sim_desc_set_ = desc_pool_.allocate(sim_set_layout_.handle());
    sort_desc_set_ = desc_pool_.allocate(sort_set_layout_.handle());

    const VkDescriptorSetLayout sim_layouts[1] = {sim_set_layout_.handle()};
    const VkPushConstantRange sim_pc[1] = {
        {VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(Push3D)},
    };
    sim_pipe_layout_ = PipelineLayout(*ctx_, sim_layouts, sim_pc);

    const VkDescriptorSetLayout sort_layouts[1] = {sort_set_layout_.handle()};
    const VkPushConstantRange sort_pc[1] = {
        {VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(RadixPush)},
    };
    sort_pipe_layout_ = PipelineLayout(*ctx_, sort_layouts, sort_pc);

    // Load SPIR-V modules
    const ShaderModule mod_brick = ShaderModule::fromFile(*ctx_, shader_dir / "brick_alloc.comp.spv");
    const ShaderModule mod_sort  = ShaderModule::fromFile(*ctx_, shader_dir / "sort_keys.comp.spv");
    const ShaderModule mod_radix = ShaderModule::fromFile(*ctx_, shader_dir / "radix_sort.comp.spv");
    const ShaderModule mod_g2p2g = ShaderModule::fromFile(*ctx_, shader_dir / "g2p2g.comp.spv");
    const ShaderModule mod_grid  = ShaderModule::fromFile(*ctx_, shader_dir / "grid.comp.spv");
    const ShaderModule mod_stats = ShaderModule::fromFile(*ctx_, shader_dir / "stats.comp.spv");

    // Compile BOTH SLAB_2D=0 (full 3D) and SLAB_2D=1 (thin-slab plane strain) specializations
    for (uint32_t s = 0u; s < 2u; ++s) {
        const VkSpecializationMapEntry entry{0u, 0u, sizeof(uint32_t)};
        const VkSpecializationInfo spec{1u, &entry, sizeof(uint32_t), &s};
        pipe_brick_alloc_[s] = ComputePipeline(*ctx_, sim_pipe_layout_.handle(), mod_brick.handle(), "main", &spec);
        pipe_g2p2g_[s]       = ComputePipeline(*ctx_, sim_pipe_layout_.handle(), mod_g2p2g.handle(), "main", &spec);
        pipe_grid_[s]        = ComputePipeline(*ctx_, sim_pipe_layout_.handle(), mod_grid.handle(),  "main", &spec);
        pipe_stats_[s]       = ComputePipeline(*ctx_, sim_pipe_layout_.handle(), mod_stats.handle(), "main", &spec);
    }

    pipe_sort_keys_  = ComputePipeline(*ctx_, sim_pipe_layout_.handle(), mod_sort.handle());
    pipe_radix_sort_ = ComputePipeline(*ctx_, sort_pipe_layout_.handle(), mod_radix.handle());
}

void SimEngine::writeDescriptorSets() {
    const rhi::Buffer* buf_map[26] = {
        &ubo_buf_,             // 0
        &materials_buf_,       // 1
        &px_m_buf_,            // 2
        &pv_h_buf_,            // 3
        &ph0_buf_,             // 4
        &ph1_buf_,             // 5
        &ph2_s_buf_,           // 6
        &pz_buf_,              // 7
        &pc0_buf_,             // 8
        &pc1_buf_,             // 9
        &pc2_f_buf_,           // 10
        &x0_crack_buf_,        // 11
        &gacc_buf_,            // 12
        &gvel_buf_,            // 13
        &gthermal_buf_,        // 14
        &gj_buf_,              // 15
        &brick_hash_buf_,      // 16
        &active_bricks_buf_,   // 17
        &brick_neighbors_buf_, // 18
        &sort_keys_buf_,       // 19
        &sort_indices_buf_,    // 20
        &brick_runs_buf_,      // 21
        &counters_buf_,        // 22
        &mlp_words_buf_,       // 23
        nullptr,               // 24 (thermoLut combined image sampler)
        &trace_buf_,           // 25
    };

    std::array<VkDescriptorBufferInfo, 26> buf_infos{};
    VkDescriptorImageInfo img_info{};
    img_info.sampler = thermo_lut_sampler_.handle();
    img_info.imageView = thermo_lut_img_.view();
    img_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    std::array<VkWriteDescriptorSet, 26> sim_writes{};
    for (uint32_t i = 0; i < 26u; ++i) {
        sim_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        sim_writes[i].dstSet = sim_desc_set_;
        sim_writes[i].dstBinding = i;
        sim_writes[i].descriptorCount = 1u;
        if (i == 0u) {
            buf_infos[i] = {buf_map[i]->handle(), 0u, buf_map[i]->size()};
            sim_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            sim_writes[i].pBufferInfo = &buf_infos[i];
        } else if (i == 24u) {
            sim_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            sim_writes[i].pImageInfo = &img_info;
        } else {
            buf_infos[i] = {buf_map[i]->handle(), 0u, buf_map[i]->size()};
            sim_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            sim_writes[i].pBufferInfo = &buf_infos[i];
        }
    }
    vkUpdateDescriptorSets(ctx_->device(), static_cast<uint32_t>(sim_writes.size()), sim_writes.data(), 0u, nullptr);

    const rhi::Buffer* sort_bufs[6] = {
        &sort_keys_buf_,
        &sort_indices_buf_,
        &sort_keys_alt_buf_,
        &sort_indices_alt_buf_,
        &sort_tile_hist_buf_,
        &sort_globals_buf_,
    };
    std::array<VkDescriptorBufferInfo, 6> sort_infos{};
    std::array<VkWriteDescriptorSet, 6> sort_writes{};
    for (uint32_t i = 0; i < 6u; ++i) {
        sort_infos[i] = {sort_bufs[i]->handle(), 0u, sort_bufs[i]->size()};
        sort_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        sort_writes[i].dstSet = sort_desc_set_;
        sort_writes[i].dstBinding = i;
        sort_writes[i].descriptorCount = 1u;
        sort_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sort_writes[i].pBufferInfo = &sort_infos[i];
    }
    vkUpdateDescriptorSets(ctx_->device(), static_cast<uint32_t>(sort_writes.size()), sort_writes.data(), 0u, nullptr);
}

// ============================================================================
// Upload / Download / Config / State Helpers
// ============================================================================

void SimEngine::setBodyWaveSpeed(uint32_t body_id, float c_p_m_s) {
    if (body_id < kMaxBodies3D) {
        body_wave_[body_id] = c_p_m_s;
    }
}

float SimEngine::bodyWaveSpeed(uint32_t body_id) const noexcept {
    if (body_id < kMaxBodies3D) {
        return body_wave_[body_id];
    }
    return 0.0f;
}

void SimEngine::setConfig(const SimConfig& config) {
    // Preserve allocated capacities
    const uint32_t max_p = cfg_.max_particles;
    const uint32_t max_b = cfg_.max_bricks;
    const bool slab_changed = (config.slab_2d != cfg_.slab_2d);
    const bool domain_changed = (config.grid_nx != cfg_.grid_nx ||
                                 config.grid_ny != cfg_.grid_ny ||
                                 config.grid_nz != cfg_.grid_nz);
    cfg_ = config;
    cfg_.max_particles = max_p;
    cfg_.max_bricks = max_b;
    if (cfg_.particles_per_cell <= 0.0f) {
        cfg_.particles_per_cell = cfg_.slab_2d ? 4.0f : 8.0f;
    }
    if (slab_changed || domain_changed) {
        bricks_dirty_ = true;
    }
}

void SimEngine::uploadParticles(std::span<const ParticleSoA> particles,
                                std::span<const ParticleRestCrack> x0_crack) {
    using namespace rhi;
    if (particles.size() > cfg_.max_particles) {
        throw std::runtime_error("SimEngine::uploadParticles count exceeds max_particles");
    }

    particle_count_ = static_cast<uint32_t>(particles.size());
    substep_ = 0u;
    brick_rebuilds_ = 0u;
    sim_time_ = 0.0;
    accum_max_disp_ = 0.0;
    bricks_dirty_ = true;
    grid_pending_ = false;
    vmax_ = 0.0;

    if (particle_count_ == 0u) {
        return;
    }

    // De-interleave ParticleSoA into coalesced SoA staging arrays & seed Frame-1 vmax + bodyWave[1024]
    std::vector<UVec4> px_m(particle_count_);
    std::vector<Vec4>  pv_h(particle_count_);
    std::vector<Vec4>  ph0(particle_count_);
    std::vector<Vec4>  ph1(particle_count_);
    std::vector<Vec4>  ph2_s(particle_count_);
    std::vector<UVec4> pz(particle_count_);
    std::vector<Vec4>  pc0(particle_count_);
    std::vector<Vec4>  pc1(particle_count_);
    std::vector<UVec2> pc2_f(particle_count_);
    std::vector<ParticleRestCrack> x0(particle_count_);

    for (uint32_t i = 0; i < particle_count_; ++i) {
        const auto& p = particles[i];
        std::memcpy(&px_m[i],  p.px_m,  16);
        std::memcpy(&pv_h[i],  p.pv_h,  16);
        std::memcpy(&ph0[i],   p.ph0,   16);
        std::memcpy(&ph1[i],   p.ph1,   16);
        std::memcpy(&ph2_s[i], p.ph2_s, 16);
        std::memcpy(&pz[i],    p.pz,    16);
        std::memcpy(&pc0[i],   p.pc0,   16);
        std::memcpy(&pc1[i],   p.pc1,   16);
        std::memcpy(&pc2_f[i], p.pc2_f, 8);

        if (i < x0_crack.size()) {
            x0[i] = x0_crack[i];
        } else {
            x0[i].x0[0] = static_cast<float>(decodeFixedPos3D(p.px_m[0], cfg_.dx));
            x0[i].x0[1] = static_cast<float>(decodeFixedPos3D(p.px_m[1], cfg_.dx));
            x0[i].x0[2] = static_cast<float>(decodeFixedPos3D(p.px_m[2], cfg_.dx));
            x0[i].crack_oct24_flags8 = 0u;
        }

        const double vx = p.pv_h[0];
        const double vy = p.pv_h[1];
        const double vz = cfg_.slab_2d ? 0.0 : static_cast<double>(p.pv_h[2]);
        const double spd = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (spd > vmax_) vmax_ = spd;

        const uint32_t mat_id = unpackMatId(p.px_m[3]);
        const uint32_t raw_body = unpackBodyId(p.px_m[3]);
        const uint32_t body_id = cfg_.single_field ? 1u : std::max(raw_body, 1u);
        if (mat_id < materials_.size() && body_id < kMaxBodies3D) {
            body_wave_[body_id] = static_cast<float>(materials_[mat_id].c_p);
        }
    }

    const VkDeviceSize b16 = static_cast<VkDeviceSize>(particle_count_) * 16ull;
    const VkDeviceSize b8  = static_cast<VkDeviceSize>(particle_count_) * 8ull;
    const VkDeviceSize total_stage = 9ull * b16 + b8 + sizeof(Counters3D);

    Buffer stage(*ctx_, BufferDesc{
        .size = total_stage,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .host_visible = true,
    });

    VkDeviceSize off = 0;
    const VkDeviceSize off_px_m  = off; stage.upload(px_m.data(),  b16, off); off += b16;
    const VkDeviceSize off_pv_h  = off; stage.upload(pv_h.data(),  b16, off); off += b16;
    const VkDeviceSize off_ph0   = off; stage.upload(ph0.data(),   b16, off); off += b16;
    const VkDeviceSize off_ph1   = off; stage.upload(ph1.data(),   b16, off); off += b16;
    const VkDeviceSize off_ph2_s = off; stage.upload(ph2_s.data(), b16, off); off += b16;
    const VkDeviceSize off_pz    = off; stage.upload(pz.data(),    b16, off); off += b16;
    const VkDeviceSize off_pc0   = off; stage.upload(pc0.data(),   b16, off); off += b16;
    const VkDeviceSize off_pc1   = off; stage.upload(pc1.data(),   b16, off); off += b16;
    const VkDeviceSize off_pc2_f = off; stage.upload(pc2_f.data(), b8,  off); off += b8;
    const VkDeviceSize off_x0    = off; stage.upload(x0.data(),    b16, off); off += b16;

    Counters3D init_counters{};
    init_counters.particle_count = particle_count_;
    init_counters.arrival = 0xFFFFFFFFu;
    init_counters.max_speed_bits = std::bit_cast<uint32_t>(static_cast<float>(vmax_));
    const VkDeviceSize off_cnt = off;
    stage.upload(&init_counters, sizeof(Counters3D), off);

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        auto copyBuf = [&](VkDeviceSize src_off, VkBuffer dst, VkDeviceSize sz) {
            VkBufferCopy c{src_off, 0u, sz};
            vkCmdCopyBuffer(cmd, stage.handle(), dst, 1u, &c);
        };
        copyBuf(off_px_m,  px_m_buf_.handle(),     b16);
        copyBuf(off_pv_h,  pv_h_buf_.handle(),     b16);
        copyBuf(off_ph0,   ph0_buf_.handle(),      b16);
        copyBuf(off_ph1,   ph1_buf_.handle(),      b16);
        copyBuf(off_ph2_s, ph2_s_buf_.handle(),    b16);
        copyBuf(off_pz,    pz_buf_.handle(),       b16);
        copyBuf(off_pc0,   pc0_buf_.handle(),      b16);
        copyBuf(off_pc1,   pc1_buf_.handle(),      b16);
        copyBuf(off_pc2_f, pc2_f_buf_.handle(),    b8);
        copyBuf(off_x0,    x0_crack_buf_.handle(), b16);
        copyBuf(off_cnt,   counters_buf_.handle(), sizeof(Counters3D));

        vkCmdFillBuffer(cmd, gacc_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, gvel_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, gthermal_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, gj_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, trace_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        barrierTransferWriteToCompute(cmd);
    });
}

void SimEngine::appendParticles(std::span<const ParticleSoA> new_particles,
                                std::span<const ParticleRestCrack> new_x0_crack) {
    using namespace rhi;
    if (new_particles.empty()) return;
    if (particle_count_ + new_particles.size() > cfg_.max_particles) {
        throw std::runtime_error("SimEngine::appendParticles count exceeds max_particles");
    }

    flushPendingG2P();

    const uint32_t old_count = particle_count_;
    const uint32_t add_count = static_cast<uint32_t>(new_particles.size());
    particle_count_ = old_count + add_count;
    bricks_dirty_ = true;

    std::vector<UVec4> px_m(add_count);
    std::vector<Vec4>  pv_h(add_count);
    std::vector<Vec4>  ph0(add_count);
    std::vector<Vec4>  ph1(add_count);
    std::vector<Vec4>  ph2_s(add_count);
    std::vector<UVec4> pz(add_count);
    std::vector<Vec4>  pc0(add_count);
    std::vector<Vec4>  pc1(add_count);
    std::vector<UVec2> pc2_f(add_count);
    std::vector<ParticleRestCrack> x0(add_count);

    for (uint32_t i = 0; i < add_count; ++i) {
        const auto& p = new_particles[i];
        std::memcpy(&px_m[i],  p.px_m,  16);
        std::memcpy(&pv_h[i],  p.pv_h,  16);
        std::memcpy(&ph0[i],   p.ph0,   16);
        std::memcpy(&ph1[i],   p.ph1,   16);
        std::memcpy(&ph2_s[i], p.ph2_s, 16);
        std::memcpy(&pz[i],    p.pz,    16);
        std::memcpy(&pc0[i],   p.pc0,   16);
        std::memcpy(&pc1[i],   p.pc1,   16);
        std::memcpy(&pc2_f[i], p.pc2_f, 8);

        if (i < new_x0_crack.size()) {
            x0[i] = new_x0_crack[i];
        } else {
            x0[i].x0[0] = static_cast<float>(decodeFixedPos3D(p.px_m[0], cfg_.dx));
            x0[i].x0[1] = static_cast<float>(decodeFixedPos3D(p.px_m[1], cfg_.dx));
            x0[i].x0[2] = static_cast<float>(decodeFixedPos3D(p.px_m[2], cfg_.dx));
            x0[i].crack_oct24_flags8 = 0u;
        }

        const double vx = p.pv_h[0];
        const double vy = p.pv_h[1];
        const double vz = cfg_.slab_2d ? 0.0 : static_cast<double>(p.pv_h[2]);
        const double spd = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (spd > vmax_) vmax_ = spd;

        const uint32_t mat_id = unpackMatId(p.px_m[3]);
        const uint32_t raw_body = unpackBodyId(p.px_m[3]);
        const uint32_t body_id = cfg_.single_field ? 1u : std::max(raw_body, 1u);
        if (mat_id < materials_.size() && body_id < kMaxBodies3D) {
            body_wave_[body_id] = static_cast<float>(materials_[mat_id].c_p);
        }
    }

    const VkDeviceSize dst_off16 = static_cast<VkDeviceSize>(old_count) * 16ull;
    const VkDeviceSize dst_off8  = static_cast<VkDeviceSize>(old_count) * 8ull;
    const VkDeviceSize b16 = static_cast<VkDeviceSize>(add_count) * 16ull;
    const VkDeviceSize b8  = static_cast<VkDeviceSize>(add_count) * 8ull;
    const VkDeviceSize total_stage = 9ull * b16 + b8 + sizeof(uint32_t);

    Buffer stage(*ctx_, BufferDesc{
        .size = total_stage,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .host_visible = true,
    });

    VkDeviceSize off = 0;
    const VkDeviceSize off_px_m  = off; stage.upload(px_m.data(),  b16, off); off += b16;
    const VkDeviceSize off_pv_h  = off; stage.upload(pv_h.data(),  b16, off); off += b16;
    const VkDeviceSize off_ph0   = off; stage.upload(ph0.data(),   b16, off); off += b16;
    const VkDeviceSize off_ph1   = off; stage.upload(ph1.data(),   b16, off); off += b16;
    const VkDeviceSize off_ph2_s = off; stage.upload(ph2_s.data(), b16, off); off += b16;
    const VkDeviceSize off_pz    = off; stage.upload(pz.data(),    b16, off); off += b16;
    const VkDeviceSize off_pc0   = off; stage.upload(pc0.data(),   b16, off); off += b16;
    const VkDeviceSize off_pc1   = off; stage.upload(pc1.data(),   b16, off); off += b16;
    const VkDeviceSize off_pc2_f = off; stage.upload(pc2_f.data(), b8,  off); off += b8;
    const VkDeviceSize off_x0    = off; stage.upload(x0.data(),    b16, off); off += b16;
    const VkDeviceSize off_pcnt  = off; stage.upload(&particle_count_, sizeof(uint32_t), off);

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        auto copyBuf = [&](VkDeviceSize src_off, VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize sz) {
            VkBufferCopy c{src_off, dst_off, sz};
            vkCmdCopyBuffer(cmd, stage.handle(), dst, 1u, &c);
        };
        copyBuf(off_px_m,  px_m_buf_.handle(),     dst_off16, b16);
        copyBuf(off_pv_h,  pv_h_buf_.handle(),     dst_off16, b16);
        copyBuf(off_ph0,   ph0_buf_.handle(),      dst_off16, b16);
        copyBuf(off_ph1,   ph1_buf_.handle(),      dst_off16, b16);
        copyBuf(off_ph2_s, ph2_s_buf_.handle(),    dst_off16, b16);
        copyBuf(off_pz,    pz_buf_.handle(),       dst_off16, b16);
        copyBuf(off_pc0,   pc0_buf_.handle(),      dst_off16, b16);
        copyBuf(off_pc1,   pc1_buf_.handle(),      dst_off16, b16);
        copyBuf(off_pc2_f, pc2_f_buf_.handle(),    dst_off8,  b8);
        copyBuf(off_x0,    x0_crack_buf_.handle(), dst_off16, b16);
        copyBuf(off_pcnt,  counters_buf_.handle(), offsetof(Counters3D, particle_count), sizeof(uint32_t));
        barrierTransferWriteToCompute(cmd);
    });
}

void SimEngine::fillFrameUbo(double dt) {
    const float dx = static_cast<float>(cfg_.dx);
    const float gx = cfg_.gravity[0];
    const float gy = cfg_.gravity[1];
    const float gz = cfg_.slab_2d ? 0.0f : cfg_.gravity[2];
    const float gmag = std::sqrt(gx * gx + gy * gy + gz * gz);

    ubo_host_.grid        = {dx, 1.0f / dx, gmag, cfg_.wall_friction};
    ubo_host_.step        = {static_cast<float>(dt), cfg_.grid_speed_limit, cfg_.probe_x, cfg_.probe_speed_thresh};
    ubo_host_.domain      = {cfg_.grid_nx, cfg_.grid_ny, cfg_.grid_nz, particle_count_};
    ubo_host_.counts      = {cfg_.max_bricks, 0u, substep_, cfg_.flags};
    ubo_host_.visc        = {cfg_.bulk_visc_quad, cfg_.bulk_visc_lin, cfg_.stress_band_y0, cfg_.stress_band_y1};
    ubo_host_.contact     = {cfg_.ambient_T_K, cfg_.single_field ? 1.0f : 0.0f, cfg_.kinetics_dt, cfg_.thermal_substeps};
    ubo_host_.region      = {cfg_.region_y0, cfg_.region_y1, cfg_.region_z0, cfg_.region_z1};
    ubo_host_.gravity_dir = {gx, gy, gz, cfg_.particles_per_cell};

    if (has_thermo_lut_) {
        ubo_host_.lut_bounds0 = {
            active_lut_header_.t_min,
            active_lut_header_.t_max,
            active_lut_header_.x_min,
            active_lut_header_.x_max,
        };
        ubo_host_.lut_bounds1 = {
            active_lut_header_.h_min,
            active_lut_header_.h_max,
            std::bit_cast<float>(active_lut_header_.flags),
            0.0f,
        };
    } else {
        ubo_host_.lut_bounds0 = {200.0f, 2200.0f, 0.0f, 1.0f};
        ubo_host_.lut_bounds1 = {0.0f, 1.0f, 0.0f, 0.0f};
    }

    for (uint32_t i = 0; i < kMaxBodies3D / 4u; ++i) {
        ubo_host_.body_wave[i] = {
            body_wave_[i * 4u + 0u],
            body_wave_[i * 4u + 1u],
            body_wave_[i * 4u + 2u],
            body_wave_[i * 4u + 3u],
        };
    }

    ubo_staging_buf_.upload(&ubo_host_, sizeof(FrameUbo3D));
}

bool SimEngine::useNeighborGridSolve() const noexcept {
    const bool thermal = (cfg_.flags & kSimFlagEnableThermal) != 0u;
    return thermal || !cfg_.single_field;
}

// ============================================================================
// Command Buffer Recording Helpers
// ============================================================================

void SimEngine::recordUpdateUbo(VkCommandBuffer cmd) {
    VkBufferCopy c{0u, 0u, sizeof(FrameUbo3D)};
    vkCmdCopyBuffer(cmd, ubo_staging_buf_.handle(), ubo_buf_.handle(), 1u, &c);
    rhi::barrierTransferWriteToCompute(cmd);
}

void SimEngine::recordRadixSort(VkCommandBuffer cmd) {
    if (particle_count_ <= 1u) return;

    const uint32_t num_tiles = ceilDiv(particle_count_, kWgParticles);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_radix_sort_.handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sort_pipe_layout_.handle(), 0u, 1u, &sort_desc_set_, 0u, nullptr);

    // 8 passes x 4 bits = 32 bits; even pass count returns result to (sort_keys_buf_, sort_indices_buf_)
    for (uint32_t pass = 0u; pass < 8u; ++pass) {
        const uint32_t shift = pass * 4u;
        const uint32_t ping_pong = pass & 1u;

        RadixPush pc{kRadixPassHistogram, particle_count_, shift, ping_pong};
        vkCmdPushConstants(cmd, sort_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, num_tiles, 1u, 1u);
        rhi::barrierComputeToCompute(cmd);

        pc.pass_mode = kRadixPassScanTiles;
        vkCmdPushConstants(cmd, sort_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, kRadixBins, 1u, 1u);
        rhi::barrierComputeToCompute(cmd);

        pc.pass_mode = kRadixPassScanGlobal;
        vkCmdPushConstants(cmd, sort_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        rhi::barrierComputeToCompute(cmd);

        pc.pass_mode = kRadixPassScatter;
        vkCmdPushConstants(cmd, sort_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, num_tiles, 1u, 1u);
        rhi::barrierComputeToCompute(cmd);
    }
}

void SimEngine::recordRebuildBricksAndSort(VkCommandBuffer cmd) {
    const uint32_t s = slabIdx();
    const uint32_t part_wgs = ceilDiv(particle_count_, kWgParticles);
    const uint32_t hash_wgs = ceilDiv(kBrickHashSlots, kWgParticles);
    const uint32_t max_brick_wgs = ceilDiv(cfg_.max_bricks, kWgParticles);

    // 1. Brick allocation (4 passes)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_brick_alloc_[s].handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim_pipe_layout_.handle(), 0u, 1u, &sim_desc_set_, 0u, nullptr);

    Push3D pc{kAllocPassClear, substep_, 0u, 0u};
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, hash_wgs, 1u, 1u);
    rhi::barrierComputeToCompute(cmd);

    pc.pass_mode = kAllocPassInsertParts;
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, part_wgs, 1u, 1u);
    barrierComputeToComputeAndIndirect(cmd);

    pc.pass_mode = kAllocPassExpandHalo;
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, counters_buf_.handle(), offsetof(Counters3D, halo_dispatch_args));
    rhi::barrierComputeToCompute(cmd);

    pc.pass_mode = kAllocPassBuildNeighbors;
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, max_brick_wgs, 1u, 1u);
    barrierComputeToComputeAndIndirect(cmd);

    // 2. Build 32-bit sort keys
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_sort_keys_.handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim_pipe_layout_.handle(), 0u, 1u, &sim_desc_set_, 0u, nullptr);
    pc.pass_mode = kSortPassBuildKeys;
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, part_wgs, 1u, 1u);
    rhi::barrierComputeToCompute(cmd);

    // 3. Pure GPU 8-pass 4-bit LSD radix sort (zero CPU readback!)
    recordRadixSort(cmd);

    // 4. Build contiguous (brick_id, body_id) BrickRuns & finalize indirect dispatch args
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_sort_keys_.handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim_pipe_layout_.handle(), 0u, 1u, &sim_desc_set_, 0u, nullptr);
    pc.pass_mode = kSortPassBuildRuns;
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, part_wgs, 1u, 1u);
    rhi::barrierComputeToCompute(cmd);

    pc.pass_mode = kSortPassFinalizeArgs;
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, 1u, 1u, 1u);
    barrierComputeToComputeAndIndirect(cmd);
}

void SimEngine::recordClearActiveGrid(VkCommandBuffer cmd, bool clear_gvel) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_grid_[slabIdx()].handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim_pipe_layout_.handle(), 0u, 1u, &sim_desc_set_, 0u, nullptr);
    const Push3D pc{kGridPassClearGaccOnly, substep_, clear_gvel ? 1u : 0u, 0u};
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, counters_buf_.handle(), offsetof(Counters3D, grid_dispatch_args));
}

void SimEngine::recordG2P2G(VkCommandBuffer cmd, uint32_t substep_idx, uint32_t push_flags) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_g2p2g_[slabIdx()].handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim_pipe_layout_.handle(), 0u, 1u, &sim_desc_set_, 0u, nullptr);
    const Push3D pc{0u, substep_idx, push_flags, 0u};
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, counters_buf_.handle(), offsetof(Counters3D, g2p2g_dispatch_args));
}

void SimEngine::recordGridSolve(VkCommandBuffer cmd, uint32_t substep_idx) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_grid_[slabIdx()].handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim_pipe_layout_.handle(), 0u, 1u, &sim_desc_set_, 0u, nullptr);

    if (useNeighborGridSolve()) {
        Push3D pc{kGridPassSolveNeighbor, substep_idx, 0u, 0u};
        vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatchIndirect(cmd, counters_buf_.handle(), offsetof(Counters3D, grid_dispatch_args));
        rhi::barrierComputeToCompute(cmd);

        pc.pass_mode = kGridPassClearGaccOnly;
        pc.flags = 0u;
        vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatchIndirect(cmd, counters_buf_.handle(), offsetof(Counters3D, grid_dispatch_args));
    } else {
        const Push3D pc{kGridPassSolveAndClear, substep_idx, 0u, 0u};
        vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatchIndirect(cmd, counters_buf_.handle(), offsetof(Counters3D, grid_dispatch_args));
    }
}

void SimEngine::recordStats(VkCommandBuffer cmd) {
    // Reset per-snapshot reduction fields while preserving brick/arrival/peak counters
    vkCmdFillBuffer(cmd, counters_buf_.handle(), offsetof(Counters3D, max_speed_bits), sizeof(uint32_t), 0u);
    vkCmdFillBuffer(cmd, counters_buf_.handle(), offsetof(Counters3D, max_plastic_bits), sizeof(uint32_t), 0u);
    vkCmdFillBuffer(cmd, counters_buf_.handle(), offsetof(Counters3D, failed_count), 5u * sizeof(uint32_t), 0u);
    vkCmdFillBuffer(cmd, counters_buf_.handle(), offsetof(Counters3D, stats), 8u * sizeof(float), 0u);
    rhi::barrierTransferWriteToCompute(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_stats_[slabIdx()].handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim_pipe_layout_.handle(), 0u, 1u, &sim_desc_set_, 0u, nullptr);
    const Push3D pc{0u, substep_, 0u, 0u};
    vkCmdPushConstants(cmd, sim_pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, ceilDiv(particle_count_, kWgParticles), 1u, 1u);
}

// ============================================================================
// Stepping & Readback API
// ============================================================================

StepTiming SimEngine::stepSubsteps(uint32_t num_substeps, double dt, uint32_t max_batch_per_submit) {
    StepTiming timing{};
    if (particle_count_ == 0u || num_substeps == 0u) return timing;
    if (dt <= 0.0 || !std::isfinite(dt)) {
        throw std::runtime_error("SimEngine::stepSubsteps requires finite dt > 0");
    }
    if (max_batch_per_submit == 0u) max_batch_per_submit = 1u;

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t rebuilds_start = brick_rebuilds_;

    uint32_t remaining = num_substeps;
    while (remaining > 0u) {
        // Hard 7x7x7 SMEM halo limit is 0.50*dx from brick edge; rebuild at 0.35*dx
        // to guarantee zero dropped stencil nodes even under sudden impact acceleration.
        // When cfg_.always_rebuild is set, rebuild & sort every single substep cleanly.
        const bool need_rebuild = cfg_.always_rebuild || bricks_dirty_ || (accum_max_disp_ >= 0.35 * cfg_.dx);

        uint32_t batch = cfg_.always_rebuild ? 1u : std::min(remaining, max_batch_per_submit);
        if (!cfg_.always_rebuild) {
            if (!need_rebuild && vmax_ > 0.0) {
                const double disp_budget = std::max(0.35 * cfg_.dx - accum_max_disp_, 0.0);
                const double est_steps = std::floor(disp_budget / std::max(vmax_ * dt, 1e-18));
                const uint32_t safe_steps = static_cast<uint32_t>(
                    std::clamp(est_steps, 1.0, static_cast<double>(max_batch_per_submit)));
                batch = std::min(batch, safe_steps);
            } else if (need_rebuild && vmax_ > 0.0) {
                const double est_steps = std::floor((0.30 * cfg_.dx) / std::max(vmax_ * dt, 1e-18));
                const uint32_t safe_steps = static_cast<uint32_t>(
                    std::clamp(est_steps, 1.0, static_cast<double>(max_batch_per_submit)));
                batch = std::min(batch, safe_steps);
            }
        }

        fillFrameUbo(dt);

        ctx_->submitAndWait([&](VkCommandBuffer cmd) {
            recordUpdateUbo(cmd);

            vkCmdFillBuffer(cmd, counters_buf_.handle(), offsetof(Counters3D, max_disp_bits), sizeof(uint32_t), 0u);
            rhi::barrierTransferWriteToCompute(cmd);

            if (need_rebuild) {
                if (grid_pending_) {
                    // Close out pending G2P on old brick indices before rebuilding hash/bricks
                    recordG2P2G(cmd, substep_, /*SKIP_P2G=*/2u);
                    rhi::barrierComputeToCompute(cmd);
                    grid_pending_ = false;
                }
                recordRebuildBricksAndSort(cmd);
                recordClearActiveGrid(cmd, /*clear_gvel=*/true);
                rhi::barrierComputeToCompute(cmd);
                bricks_dirty_ = false;
                accum_max_disp_ = 0.0;
                ++brick_rebuilds_;
            }

            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t g2p2g_flags = grid_pending_ ? 0u : 1u; // 1u = SKIP_G2P bootstrap
                recordG2P2G(cmd, substep_, g2p2g_flags);
                rhi::barrierComputeToCompute(cmd);

                recordGridSolve(cmd, substep_);
                rhi::barrierComputeToCompute(cmd);

                grid_pending_ = true;
                ++substep_;
                sim_time_ += dt;
            }

            rhi::barrierComputeToTransferRead(cmd);
            VkBufferCopy copy{0u, 0u, sizeof(Counters3D)};
            vkCmdCopyBuffer(cmd, counters_buf_.handle(), counters_readback_buf_.handle(), 1u, &copy);
            rhi::barrierTransferWriteToHost(cmd);
        });

        Counters3D c{};
        counters_readback_buf_.readback(&c, sizeof(Counters3D));
        if (c.brick_overflow != 0u) {
            std::ostringstream oss;
            oss << "SimEngine brick hash/pool overflow (" << c.brick_overflow
                << " overflows, active=" << c.active_brick_count
                << ", max_bricks=" << cfg_.max_bricks << ")";
            throw std::runtime_error(oss.str());
        }

        const float max_disp = std::bit_cast<float>(c.max_disp_bits);
        if (std::isfinite(max_disp) && max_disp > 0.0f) {
            accum_max_disp_ += static_cast<double>(batch) * static_cast<double>(max_disp);
            vmax_ = static_cast<double>(max_disp) / dt;
        }

        remaining -= batch;
    }

    const auto t1 = std::chrono::steady_clock::now();
    timing.substeps_executed = num_substeps;
    timing.brick_rebuilds = brick_rebuilds_ - rebuilds_start;
    timing.wall_seconds = std::chrono::duration<double>(t1 - t0).count();
    timing.us_per_substep = (timing.wall_seconds * 1e6) / static_cast<double>(num_substeps);
    return timing;
}

void SimEngine::flushPendingG2P() {
    if (!grid_pending_ || particle_count_ == 0u) return;

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        recordG2P2G(cmd, substep_, /*SKIP_P2G=*/2u);
        rhi::barrierComputeToCompute(cmd);
    });
    grid_pending_ = false;
}

void SimEngine::rebuildBricksAndSort() {
    if (particle_count_ == 0u) return;
    flushPendingG2P();
    fillFrameUbo(ubo_host_.step.x > 0.0f ? static_cast<double>(ubo_host_.step.x) : 1e-6);

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        recordUpdateUbo(cmd);
        recordRebuildBricksAndSort(cmd);
        recordClearActiveGrid(cmd, /*clear_gvel=*/true);
        rhi::barrierComputeToCompute(cmd);
    });
    bricks_dirty_ = false;
    accum_max_disp_ = 0.0;
    ++brick_rebuilds_;
}

Counters3D SimEngine::computeStatsAndReadCounters() {
    if (particle_count_ == 0u) return Counters3D{};
    flushPendingG2P();
    fillFrameUbo(ubo_host_.step.x > 0.0f ? static_cast<double>(ubo_host_.step.x) : 1e-6);

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        recordUpdateUbo(cmd);
        recordStats(cmd);
        rhi::barrierComputeToTransferRead(cmd);
        VkBufferCopy copy{0u, 0u, sizeof(Counters3D)};
        vkCmdCopyBuffer(cmd, counters_buf_.handle(), counters_readback_buf_.handle(), 1u, &copy);
        rhi::barrierTransferWriteToHost(cmd);
    });

    Counters3D c{};
    counters_readback_buf_.readback(&c, sizeof(Counters3D));
    const float vmax_stats = std::bit_cast<float>(c.max_speed_bits);
    if (std::isfinite(vmax_stats) && vmax_stats >= 0.0f) {
        vmax_ = static_cast<double>(vmax_stats);
    }
    return c;
}

Counters3D SimEngine::readCounters() const {
    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        rhi::barrierComputeToTransferRead(cmd);
        VkBufferCopy copy{0u, 0u, sizeof(Counters3D)};
        vkCmdCopyBuffer(cmd, counters_buf_.handle(), counters_readback_buf_.handle(), 1u, &copy);
        rhi::barrierTransferWriteToHost(cmd);
    });
    Counters3D c{};
    counters_readback_buf_.readback(&c, sizeof(Counters3D));
    return c;
}

void SimEngine::downloadParticles(std::vector<ParticleSoA>& out) {
    out.resize(particle_count_);
    if (particle_count_ == 0u) return;

    flushPendingG2P();

    const VkDeviceSize b16 = static_cast<VkDeviceSize>(particle_count_) * 16ull;
    const VkDeviceSize b8  = static_cast<VkDeviceSize>(particle_count_) * 8ull;
    const VkDeviceSize total_bytes = 8ull * b16 + b8;

    rhi::Buffer stage(*ctx_, rhi::BufferDesc{
        .size = total_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = true,
        .prefer_cached = true,
    });

    const VkDeviceSize off_px_m  = 0ull;
    const VkDeviceSize off_pv_h  = 1ull * b16;
    const VkDeviceSize off_ph0   = 2ull * b16;
    const VkDeviceSize off_ph1   = 3ull * b16;
    const VkDeviceSize off_ph2_s = 4ull * b16;
    const VkDeviceSize off_pz    = 5ull * b16;
    const VkDeviceSize off_pc0   = 6ull * b16;
    const VkDeviceSize off_pc1   = 7ull * b16;
    const VkDeviceSize off_pc2_f = 8ull * b16;

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        rhi::barrierComputeToTransferRead(cmd);
        auto copyBuf = [&](VkBuffer src, VkDeviceSize dst_off, VkDeviceSize sz) {
            VkBufferCopy c{0u, dst_off, sz};
            vkCmdCopyBuffer(cmd, src, stage.handle(), 1u, &c);
        };
        copyBuf(px_m_buf_.handle(),  off_px_m,  b16);
        copyBuf(pv_h_buf_.handle(),  off_pv_h,  b16);
        copyBuf(ph0_buf_.handle(),   off_ph0,   b16);
        copyBuf(ph1_buf_.handle(),   off_ph1,   b16);
        copyBuf(ph2_s_buf_.handle(), off_ph2_s, b16);
        copyBuf(pz_buf_.handle(),    off_pz,    b16);
        copyBuf(pc0_buf_.handle(),   off_pc0,   b16);
        copyBuf(pc1_buf_.handle(),   off_pc1,   b16);
        copyBuf(pc2_f_buf_.handle(), off_pc2_f, b8);
        rhi::barrierTransferWriteToHost(cmd);
    });

    std::vector<uint8_t> raw(static_cast<size_t>(total_bytes));
    stage.readback(raw.data(), total_bytes);

    for (uint32_t i = 0; i < particle_count_; ++i) {
        auto& p = out[i];
        std::memcpy(p.px_m,  raw.data() + off_px_m  + i * 16ull, 16);
        std::memcpy(p.pv_h,  raw.data() + off_pv_h  + i * 16ull, 16);
        std::memcpy(p.ph0,   raw.data() + off_ph0   + i * 16ull, 16);
        std::memcpy(p.ph1,   raw.data() + off_ph1   + i * 16ull, 16);
        std::memcpy(p.ph2_s, raw.data() + off_ph2_s + i * 16ull, 16);
        std::memcpy(p.pz,    raw.data() + off_pz    + i * 16ull, 16);
        std::memcpy(p.pc0,   raw.data() + off_pc0   + i * 16ull, 16);
        std::memcpy(p.pc1,   raw.data() + off_pc1   + i * 16ull, 16);
        std::memcpy(p.pc2_f, raw.data() + off_pc2_f + i * 8ull,  8);
    }
}

std::vector<TraceSample> SimEngine::readTrace(uint32_t count) const {
    const uint32_t n = std::min(count, kTraceLength);
    std::vector<TraceSample> out(n);
    if (n == 0u) return out;

    const VkDeviceSize bytes = static_cast<VkDeviceSize>(n) * sizeof(TraceSample);
    rhi::Buffer stage(*ctx_, rhi::BufferDesc{
        .size = bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = true,
        .prefer_cached = true,
    });

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        rhi::barrierComputeToTransferRead(cmd);
        VkBufferCopy c{0u, 0u, bytes};
        vkCmdCopyBuffer(cmd, trace_buf_.handle(), stage.handle(), 1u, &c);
        rhi::barrierTransferWriteToHost(cmd);
    });
    stage.readback(out.data(), bytes);
    return out;
}

void SimEngine::packMicroState(uint32_t out_pz[4],
                               float x_alloy,
                               float f1,
                               float f2,
                               float f3,
                               float ln_d_um,
                               float ln_rho_disl,
                               float T_cached_K,
                               float oxide_nm) {
    auto pack2 = [](float a, float b) -> uint32_t {
        return static_cast<uint32_t>(floatToHalf(a)) | (static_cast<uint32_t>(floatToHalf(b)) << 16u);
    };
    out_pz[0] = pack2(x_alloy, f1);
    out_pz[1] = pack2(f2, f3);
    out_pz[2] = pack2(ln_d_um, ln_rho_disl);
    out_pz[3] = pack2(T_cached_K, oxide_nm);
}

void SimEngine::unpackMicroState(const uint32_t in_pz[4],
                                 float& x_alloy,
                                 float& f1,
                                 float& f2,
                                 float& f3,
                                 float& ln_d_um,
                                 float& ln_rho_disl,
                                 float& T_cached_K,
                                 float& oxide_nm) {
    auto unpackLo = [](uint32_t u) -> float { return halfToFloat(static_cast<uint16_t>(u & 0xFFFFu)); };
    auto unpackHi = [](uint32_t u) -> float { return halfToFloat(static_cast<uint16_t>((u >> 16u) & 0xFFFFu)); };
    x_alloy     = unpackLo(in_pz[0]);
    f1          = unpackHi(in_pz[0]);
    f2          = unpackLo(in_pz[1]);
    f3          = unpackHi(in_pz[1]);
    ln_d_um     = unpackLo(in_pz[2]);
    ln_rho_disl = unpackHi(in_pz[2]);
    T_cached_K  = unpackLo(in_pz[3]);
    oxide_nm    = unpackHi(in_pz[3]);
}

} // namespace engine
