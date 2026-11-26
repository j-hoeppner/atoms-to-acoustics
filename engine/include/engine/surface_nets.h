#pragma once

#include "engine/rhi.h"
#include "engine/sim.h"
#include "engine/sim_shared.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace engine {

// ============================================================================
// Locked 64 B GPU Surface Nets Vertex Layout (std430 / Vertex Buffer Ready)
// ============================================================================
// Matches SurfaceVertex in engine/shaders/surface_nets.comp byte-for-byte:
//   vec4 pos_fiber   : xyz = world pos [m],     w = fiber_s [0..1]
//   vec4 normal_dmg  : xyz = unit outward nrm,  w = damage_D [0..1]
//   vec4 attr0       : (T_K [K], f_mart, f_pearl, oxide_nm [nm])
//   vec4 attr1       : (X0.x [m], X0.y [m], X0.z [m], f_aust)
struct alignas(16) SurfaceVertex {
    float pos[3];     // offset  0: world position [m]
    float fiber_s;    // offset 12: forging fiber strength s [0..1]
    float normal[3];  // offset 16: smooth unit outward normal
    float damage_D;   // offset 28: surface damage D [0..1]
    float attr0[4];   // offset 32: (T_K, f_mart, f_pearl, oxide_nm)
    float attr1[4];   // offset 48: (X0.x, X0.y, X0.z, f_aust)
};
static_assert(sizeof(SurfaceVertex) == 64, "SurfaceVertex must be exactly 64 bytes");
static_assert(alignof(SurfaceVertex) == 16, "SurfaceVertex must be 16-byte aligned");
static_assert(offsetof(SurfaceVertex, pos) == 0);
static_assert(offsetof(SurfaceVertex, fiber_s) == 12);
static_assert(offsetof(SurfaceVertex, normal) == 16);
static_assert(offsetof(SurfaceVertex, damage_D) == 28);
static_assert(offsetof(SurfaceVertex, attr0) == 32);
static_assert(offsetof(SurfaceVertex, attr1) == 48);

// ============================================================================
// Configuration, Extraction Parameters & Telemetry
// ============================================================================

struct SurfaceNetsConfig {
    uint32_t max_bricks   = kMaxBricks3D; // Must be >= SimEngine::maxBricks()
    uint32_t max_vertices = 524288u;      // Dual vertex buffer capacity
    uint32_t max_indices  = 3145728u;     // Triangle index buffer capacity (rounded down to multiple of 6)
    std::filesystem::path shader_dir;     // Directory containing surface_nets.comp.spv (optional auto-detect)
};

struct SurfaceNetsExtractParams {
    uint32_t target_body_id         = 0u;     // 0 = all bodies; >0 = single target body_id
    float    phi_iso                = 0.5f;   // Iso-surface occupancy threshold
    float    crack_damage_threshold = 0.65f;  // Suppress density when particle damage_D > threshold
    float    crack_carve_gain       = 0.85f;  // Anisotropic crack-plane carving gain along x0_crack normal
    float    density_scale          = 1.0f;   // Scale factor applied to particle occupancy
    uint32_t smooth_iterations      = 2u;     // Taubin (lambda/mu) smoothing pairs (0 = unsmoothed dual mesh)
    float    smooth_lambda          = 0.33f;  // Positive smoothing weight
    float    smooth_mu              = -0.34f; // Volume-preserving negative inflation weight
};

struct SurfaceNetsStats {
    uint32_t vertex_count   = 0u;
    uint32_t index_count    = 0u;
    uint32_t triangle_count = 0u;
    uint32_t active_bricks  = 0u;
    uint32_t vert_overflow  = 0u;
    uint32_t index_overflow = 0u;
    double   gpu_time_ms    = 0.0;
    double   wall_time_ms   = 0.0;
};

struct SurfaceMeshCpu {
    std::vector<SurfaceVertex>   vertices;
    std::vector<uint32_t>        indices;
    VkDrawIndexedIndirectCommand indirect_cmd{};
    SurfaceNetsStats             stats{};
};

// ============================================================================
// Per-Body GPU Surface Nets Extractor on SimEngine's 4x4x4 Sparse Brick Grid
// ============================================================================
class SurfaceNetsExtractor {
public:
    SurfaceNetsExtractor(const rhi::Context& ctx,
                         VkDescriptorSetLayout sim_set_layout,
                         const SurfaceNetsConfig& config = {});
    ~SurfaceNetsExtractor();

    SurfaceNetsExtractor(const SurfaceNetsExtractor&) = delete;
    SurfaceNetsExtractor& operator=(const SurfaceNetsExtractor&) = delete;

    // Record the full multi-pass GPU Surface Nets extraction into an external command buffer
    // (zero CPU readbacks; produces GPU-ready vertex, index, and VkDrawIndexedIndirectCommand buffers).
    // Note: Caller must ensure SimEngine bricks are built (e.g., via stepSubsteps or rebuildBricksAndSort).
    void recordExtract(VkCommandBuffer cmd,
                       const SimEngine& sim,
                       const SurfaceNetsExtractParams& params = {},
                       bool record_timestamps = false);

    // Execute extraction synchronously on the compute queue and read back counters + GPU timing.
    SurfaceNetsStats extract(const SimEngine& sim,
                             const SurfaceNetsExtractParams& params = {});

    // Download the last extracted mesh (vertices, indices, indirect command, stats) to CPU.
    SurfaceMeshCpu downloadMesh() const;

    // Direct GPU buffer handles for zero-copy indirect rendering.
    VkBuffer vertexBuffer() const noexcept { return vertex_buf_.handle(); }
    VkBuffer indexBuffer() const noexcept { return index_buf_.handle(); }
    VkBuffer indirectDrawBuffer() const noexcept { return indirect_draw_buf_.handle(); }
    const SurfaceNetsConfig& config() const noexcept { return cfg_; }

private:
    struct alignas(16) ParamsUbo {
        uint32_t target_body_id = 0u;
        uint32_t max_vertices = 0u;
        uint32_t max_indices = 0u;
        uint32_t max_bricks = 0u;

        float    phi_iso = 0.5f;
        float    crack_threshold = 0.65f;
        float    crack_carve_gain = 0.85f;
        float    density_scale = 1.0f;

        uint32_t flags = 0u;
        uint32_t pad0 = 0u;
        uint32_t pad1 = 0u;
        uint32_t pad2 = 0u;
    };
    static_assert(sizeof(ParamsUbo) == 48);

    struct alignas(16) SnCountersGpu {
        uint32_t vert_count = 0u;
        uint32_t index_count = 0u;
        uint32_t vert_overflow = 0u;
        uint32_t index_overflow = 0u;
        UVec4    smooth_dispatch_args{};
    };
    static_assert(sizeof(SnCountersGpu) == 32);

    struct Push3D {
        uint32_t pass_mode = 0u;
        uint32_t substep = 0u;
        uint32_t flags = 0u;
        uint32_t aux = 0u;
    };
    static_assert(sizeof(Push3D) == 16);

    void createResources(VkDescriptorSetLayout sim_set_layout, const std::filesystem::path& shader_dir);
    void uploadParams(const SurfaceNetsExtractParams& params);

    const rhi::Context* ctx_ = nullptr;
    SurfaceNetsConfig cfg_{};

    // Set 1 descriptors & compute pipeline (Set 0 is SimEngine::simSetLayout())
    rhi::DescriptorSetLayout sn_set_layout_;
    rhi::DescriptorPool      desc_pool_;
    VkDescriptorSet          sn_desc_set_ = VK_NULL_HANDLE;
    rhi::PipelineLayout      pipe_layout_;
    rhi::ComputePipeline     pipeline_;

    // GPU Scratch & Output Buffers (Set 1, Bindings 0..10)
    rhi::Buffer params_ubo_buf_;        // 0: ParamsUbo (uniform)
    rhi::Buffer sn_node0_buf_;          // 1: vec4[max_nodes] (phi, attrW, crackSup, dmgW)
    rhi::Buffer sn_node1_buf_;          // 2: vec4[max_nodes] (T_K*w, f_mart*w, f_pearl*w, oxide_nm*w)
    rhi::Buffer sn_node2_buf_;          // 3: vec4[max_nodes] (X0.x*w, X0.y*w, X0.z*w, fiber_s*w)
    rhi::Buffer sn_node3_buf_;          // 4: float[max_nodes] (f_aust*w)
    rhi::Buffer cell_to_vert_buf_;      // 5: uint[max_nodes]
    rhi::Buffer vert_cell_ref_buf_;     // 6: uint[max_vertices] ((brickIdx << 6) | lid)
    rhi::Buffer vertex_buf_;            // 7: SurfaceVertex[max_vertices] (VERTEX | STORAGE | TRANSFER_SRC)
    rhi::Buffer index_buf_;             // 8: uint[max_indices] (INDEX | STORAGE | TRANSFER_SRC)
    rhi::Buffer indirect_draw_buf_;     // 9: VkDrawIndexedIndirectCommand (INDIRECT | STORAGE | TRANSFER_SRC | DST)
    rhi::Buffer sn_counters_buf_;       // 10: SnCountersGpu (INDIRECT | STORAGE | TRANSFER_SRC | DST)
    rhi::Buffer smooth_scratch_buf_;    // 11: vec4[max_vertices] (smoothed xyz + w)

    // Persistent host-visible staging buffers
    rhi::Buffer params_staging_buf_;
    rhi::Buffer counters_readback_buf_;
    rhi::Buffer indirect_readback_buf_;

    // Hardware GPU timestamp query pool (2 queries: start & end)
    VkQueryPool timestamp_pool_ = VK_NULL_HANDLE;
    double      timestamp_period_ns_ = 0.0;
    bool        timestamps_supported_ = false;
    SurfaceNetsStats last_stats_{};
};

} // namespace engine
