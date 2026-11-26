#pragma once

#include "engine/card.h"
#include "engine/rhi.h"
#include "engine/sim_shared.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace engine {

// Frame flags matching common_3d.glsl (U.counts.w)
inline constexpr uint32_t kSimFlagTrackPeakStress = 1u << 0u;
inline constexpr uint32_t kSimFlagEnableThermal   = 1u << 1u;
inline constexpr uint32_t kSimFlagEnableKinetics  = 1u << 2u;
inline constexpr uint32_t kSimFlagEnableFbar      = 1u << 3u;
inline constexpr uint32_t kSimFlagPeriodicXY        = 1u << 4u;
inline constexpr uint32_t kSimFlagUseThermoLut      = 1u << 5u;
inline constexpr uint32_t kSimFlagLeidenfrostQuench = 1u << 6u;
inline constexpr uint32_t kSimFlagJohnsonCook       = 1u << 7u;

// Particle regime flags matching common_3d.glsl (px_m.w [18..23])
inline constexpr uint32_t kRegimeFailed        = 1u << 0u;
inline constexpr uint32_t kRegimeMelted        = 1u << 1u;
inline constexpr uint32_t kRegimeRigid         = 1u << 2u;
inline constexpr uint32_t kRegimeSurface       = 1u << 3u;
inline constexpr uint32_t kRegimeKineticsDirty = 1u << 4u;
inline constexpr uint32_t kRegimeCracked       = 1u << 5u;

inline constexpr uint32_t kTraceLength = 65536u;
inline constexpr uint32_t kMaxBricks3D = 16384u;

struct SimConfig {
    uint32_t grid_nx = 64u;
    uint32_t grid_ny = 64u;
    uint32_t grid_nz = 64u;
    double   dx = 0.002;                  // Cell spacing [m]
    uint32_t max_particles = 65536u;      // Allocated particle capacity (up to 524,288+)
    uint32_t max_bricks = kMaxBricks3D;   // Allocated sparse brick capacity (<= 16384)
    bool     slab_2d = false;             // false = full 3D (SLAB_2D=0), true = thin-slab plane strain (SLAB_2D=1)
    float    particles_per_cell = 0.0f;   // 0 = auto (4.0 for slab_2d, 8.0 for 3D)

    float    gravity[3] = {0.0f, 0.0f, 0.0f};
    float    wall_friction = 0.0f;
    float    grid_speed_limit = 0.0f;     // 0 = unlimited
    float    bulk_visc_quad = 1.5f;
    float    bulk_visc_lin = 0.06f;
    float    ambient_T_K = 293.15f;
    bool     single_field = true;
    bool     always_rebuild = false;      // true = rebuild bricks & radix sort every substep
    float    kinetics_dt = 0.0f;
    float    thermal_substeps = 1.0f;
    uint32_t flags = 0u;

    // Optional probe / diagnostic windows (metres / m/s)
    float    probe_x = 0.0f;
    float    probe_speed_thresh = 0.0f;
    float    stress_band_y0 = 0.0f;
    float    stress_band_y1 = 0.0f;
    float    region_y0 = 0.0f;
    float    region_y1 = 0.0f;
    float    region_z0 = 0.0f;
    float    region_z1 = 0.0f;

    std::filesystem::path shader_dir;
};

struct TraceSample {
    float sum_stress = 0.0f;
    float count = 0.0f;
};
static_assert(sizeof(TraceSample) == 8);

struct StepTiming {
    uint32_t substeps_executed = 0u;
    uint32_t brick_rebuilds = 0u;
    double   wall_seconds = 0.0;
    double   us_per_substep = 0.0;
};

// ============================================================================
// Live 3D Sparse-Brick Explicit MPM Vulkan 1.3 Compute Runtime
// ============================================================================
class SimEngine {
public:
    SimEngine(const rhi::Context& ctx,
              const SimConfig& config,
              std::span<const MaterialCard> materials);
    ~SimEngine();

    SimEngine(const SimEngine&) = delete;
    SimEngine& operator=(const SimEngine&) = delete;

    // Upload initial particle SoA state (and optional render-only x0_crack).
    // Seeds Frame-1 vmax and persistent bodyWave[1024] immediately (zero readback lag).
    void uploadParticles(std::span<const ParticleSoA> particles,
                         std::span<const ParticleRestCrack> x0_crack = {});

    // Append newly emitted particles (e.g., per-substep jet slab emission) without
    // resetting simTime, substep count, or persistent bodyWave[1024] entries.
    void appendParticles(std::span<const ParticleSoA> new_particles,
                         std::span<const ParticleRestCrack> new_x0_crack = {});

    // Explicitly override / query persistent body wave speed c_p [m/s] for body_id in [0..1023].
    void setBodyWaveSpeed(uint32_t body_id, float c_p_m_s);
    float bodyWaveSpeed(uint32_t body_id) const noexcept;

    // Update mutable simulation config parameters (flags, probes, bands, visc, contact, slab_2d).
    void setConfig(const SimConfig& config);
    const SimConfig& config() const noexcept { return cfg_; }

    // Advance exactly `num_substeps` fixed substeps of size `dt` [s].
    // Handles step-0 bootstrap, displacement-triggered brick rebuild + GPU radix sort
    // (when accumulated max displacement > 0.5 * dx), and exact simTime accumulation.
    StepTiming stepSubsteps(uint32_t num_substeps, double dt, uint32_t max_batch_per_submit = 64u);

    // Close out any pending G2P gather so particle buffers are synchronized at exact simTime().
    void flushPendingG2P();

    // Force an immediate brick allocation + GPU radix sort + run build.
    void rebuildBricksAndSort();

    // Run stats.comp reduction and read back Counters3D (synchronizes pending G2P first).
    Counters3D computeStatsAndReadCounters();

    // Read current Counters3D without running stats.comp.
    Counters3D readCounters() const;

    // Download all active particles into `out` (synchronizes pending G2P first).
    void downloadParticles(std::vector<ParticleSoA>& out);

    // Download stress trace entries trace[0 .. count-1].
    std::vector<TraceSample> readTrace(uint32_t count) const;

    // State accessors
    double   simTime() const noexcept { return sim_time_; }
    uint32_t substepCount() const noexcept { return substep_; }
    uint32_t particleCount() const noexcept { return particle_count_; }
    uint32_t brickRebuildCount() const noexcept { return brick_rebuilds_; }
    double   currentVmax() const noexcept { return vmax_; }
    double   maxCardWaveSpeed() const noexcept { return max_card_cp_; }
    bool     hasThermoLut() const noexcept { return has_thermo_lut_; }

    // Read-only GPU resource views for downstream compute/render passes (e.g. Surface Nets)
    VkDescriptorSetLayout simSetLayout() const noexcept { return sim_set_layout_.handle(); }
    VkDescriptorSet       simDescriptorSet() const noexcept { return sim_desc_set_; }
    VkBuffer              countersBuffer() const noexcept { return counters_buf_.handle(); }
    VkBuffer              activeBricksBuffer() const noexcept { return active_bricks_buf_.handle(); }
    VkBuffer              brickNeighborsBuffer() const noexcept { return brick_neighbors_buf_.handle(); }
    VkBuffer              brickHashBuffer() const noexcept { return brick_hash_buf_.handle(); }
    VkBuffer              gaccBuffer() const noexcept { return gacc_buf_.handle(); }
    uint32_t              maxBricks() const noexcept { return cfg_.max_bricks; }

    // Helper: pack 8xFP16 microstructure fields into ParticleSoA::pz
    static void packMicroState(uint32_t out_pz[4],
                               float x_alloy,
                               float f1,
                               float f2,
                               float f3,
                               float ln_d_um,
                               float ln_rho_disl,
                               float T_cached_K,
                               float oxide_nm);

    // Helper: unpack 8xFP16 microstructure fields from ParticleSoA::pz
    static void unpackMicroState(const uint32_t in_pz[4],
                                 float& x_alloy,
                                 float& f1,
                                 float& f2,
                                 float& f3,
                                 float& ln_d_um,
                                 float& ln_rho_disl,
                                 float& T_cached_K,
                                 float& oxide_nm);

private:
    struct Push3D {
        uint32_t pass_mode = 0u;
        uint32_t substep = 0u;
        uint32_t flags = 0u;
        uint32_t aux = 0u;
    };
    static_assert(sizeof(Push3D) == 16);

    struct RadixPush {
        uint32_t pass_mode = 0u;
        uint32_t count = 0u;
        uint32_t shift = 0u;
        uint32_t ping_pong = 0u;
    };
    static_assert(sizeof(RadixPush) == 16);

    void createPipelines(const std::filesystem::path& shader_dir);
    void createBuffersAndMaterials(std::span<const MaterialCard> materials);
    void writeDescriptorSets();

    void fillFrameUbo(double dt);
    void recordUpdateUbo(VkCommandBuffer cmd);
    void recordRebuildBricksAndSort(VkCommandBuffer cmd);
    void recordRadixSort(VkCommandBuffer cmd);
    void recordClearActiveGrid(VkCommandBuffer cmd, bool clear_gvel);
    void recordG2P2G(VkCommandBuffer cmd, uint32_t substep_idx, uint32_t push_flags);
    void recordGridSolve(VkCommandBuffer cmd, uint32_t substep_idx);
    void recordStats(VkCommandBuffer cmd);

    uint32_t slabIdx() const noexcept { return cfg_.slab_2d ? 1u : 0u; }
    bool useNeighborGridSolve() const noexcept;

    const rhi::Context* ctx_ = nullptr;
    SimConfig cfg_{};
    std::vector<MaterialCard> materials_;

    // Frame UBO shadow & persistent per-body wave speeds
    FrameUbo3D ubo_host_{};
    std::array<float, kMaxBodies3D> body_wave_{};
    bool has_thermo_lut_ = false;
    LutHeader active_lut_header_{};
    double max_card_cp_ = 0.0;

    // Live simulation tracking
    uint32_t particle_count_ = 0u;
    uint32_t substep_ = 0u;
    uint32_t brick_rebuilds_ = 0u;
    double   sim_time_ = 0.0;
    double   vmax_ = 0.0;
    double   accum_max_disp_ = 0.0;
    bool     bricks_dirty_ = true;
    bool     grid_pending_ = false;

    // Vulkan descriptors & pipelines (Set 0 = 26 bindings; Sort Set = 6 bindings)
    rhi::DescriptorSetLayout sim_set_layout_;
    rhi::DescriptorSetLayout sort_set_layout_;
    rhi::DescriptorPool      desc_pool_;
    VkDescriptorSet          sim_desc_set_ = VK_NULL_HANDLE;
    VkDescriptorSet          sort_desc_set_ = VK_NULL_HANDLE;
    rhi::PipelineLayout      sim_pipe_layout_;
    rhi::PipelineLayout      sort_pipe_layout_;

    // Specialized [0 = 3D (SLAB_2D=0), 1 = Thin-Slab (SLAB_2D=1)] compute pipelines
    rhi::ComputePipeline pipe_brick_alloc_[2];
    rhi::ComputePipeline pipe_g2p2g_[2];
    rhi::ComputePipeline pipe_grid_[2];
    rhi::ComputePipeline pipe_stats_[2];
    rhi::ComputePipeline pipe_sort_keys_;
    rhi::ComputePipeline pipe_radix_sort_;

    // GPU Resources (Bindings 0..25)
    rhi::Buffer  ubo_buf_;             // 0: FrameUbo3D (device-local, updated via staging/vkCmdUpdateBuffer)
    rhi::Buffer  materials_buf_;       // 1: MaterialGpu3D[]
    rhi::Buffer  px_m_buf_;            // 2: uvec4[max_particles]
    rhi::Buffer  pv_h_buf_;            // 3: vec4[max_particles]
    rhi::Buffer  ph0_buf_;             // 4: vec4[max_particles]
    rhi::Buffer  ph1_buf_;             // 5: vec4[max_particles]
    rhi::Buffer  ph2_s_buf_;           // 6: vec4[max_particles]
    rhi::Buffer  pz_buf_;              // 7: uvec4[max_particles]
    rhi::Buffer  pc0_buf_;             // 8: vec4[max_particles]
    rhi::Buffer  pc1_buf_;             // 9: vec4[max_particles]
    rhi::Buffer  pc2_f_buf_;           // 10: uvec2[max_particles]
    rhi::Buffer  x0_crack_buf_;        // 11: vec4[max_particles]
    rhi::Buffer  gacc_buf_;            // 12: GNode3D[max_bricks * 64]
    rhi::Buffer  gvel_buf_;            // 13: GVel3D[max_bricks * 64]
    rhi::Buffer  gthermal_buf_;        // 14: vec4[max_bricks * 64]
    rhi::Buffer  gj_buf_;              // 15: vec4[max_bricks * 64]
    rhi::Buffer  brick_hash_buf_;      // 16: uvec2[65536]
    rhi::Buffer  active_bricks_buf_;   // 17: uvec4[max_bricks]
    rhi::Buffer  brick_neighbors_buf_; // 18: uint[max_bricks * 27]
    rhi::Buffer  sort_keys_buf_;       // 19: uint[max_particles]
    rhi::Buffer  sort_indices_buf_;    // 20: uint[max_particles]
    rhi::Buffer  brick_runs_buf_;      // 21: BrickRun[max_runs]
    rhi::Buffer  counters_buf_;        // 22: Counters3D (SSBO + Indirect + Transfer)
    rhi::Buffer  mlp_words_buf_;       // 23: uint[]
    rhi::Image   thermo_lut_img_;      // 24: RGBA16F 2D array texture
    rhi::Sampler thermo_lut_sampler_;  // 24: Linear clamp-to-edge sampler
    rhi::Buffer  trace_buf_;           // 25: vec2[65536]

    // Dedicated GPU radix sort scratch buffers (zero CPU readback)
    rhi::Buffer  sort_keys_alt_buf_;
    rhi::Buffer  sort_indices_alt_buf_;
    rhi::Buffer  sort_tile_hist_buf_;
    rhi::Buffer  sort_globals_buf_;

    // Small persistent host-visible staging buffers for fast UBO & Counters readback
    rhi::Buffer  ubo_staging_buf_;
    rhi::Buffer  counters_readback_buf_;
};

} // namespace engine
