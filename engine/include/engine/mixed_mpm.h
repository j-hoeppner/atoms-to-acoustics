#pragma once

#include "engine/card.h"
#include "engine/rhi.h"
#include "engine/sim.h"
#include "engine/sim_shared.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace engine {

// ============================================================================
// PART A: 3D Sparse-Brick Mach-Adaptive Incompressible Pressure Projection
// ============================================================================

enum class ProjectorSolverMode : uint32_t {
    JacobiPcg   = 0u, // Parameter-free Jacobi-PCG on active bricks (default)
    RedBlackSor = 1u, // Red-Black SOR on active bricks
};

struct MachProjectorConfig {
    uint32_t max_bricks = kMaxBricks3D; // Must be >= SimEngine::maxBricks()
    std::filesystem::path shader_dir;   // Directory containing project_3d.comp.spv
};

struct MachProjectorParams {
    double dt = 1e-4;                                    // Projection timestep [s]
    float  rho0 = 998.2f;                                // Reference fluid density [kg/m^3]
    float  c_sound = 1477.3f;                            // Fluid sound speed [m/s] (water ~1477 m/s)
    float  mach_threshold = 0.1f;                        // Ma < 0.1 -> incompressible; Ma >= 0.1 -> compressible Tait
    float  fluid_mass_fraction = 0.05f;                  // Node classified fluid if mass > frac * rho0 * dx^3
    uint32_t max_iterations = 28u;                       // Solver iterations (16-32 typical for Jacobi-PCG)
    ProjectorSolverMode solver_mode = ProjectorSolverMode::JacobiPcg;
    float  sor_omega = 1.65f;                            // SOR relaxation weight (RedBlackSor mode only)
    bool   splat_mass_from_particles = true;             // Splat exact fluid mass from SimEngine particles
    bool   use_gacc_mass = false;                        // Read mass from live gacc[] (when not yet cleared)
    bool   use_gvel_tag_fallback = true;                 // Fallback to gvel.tag0 != 0 when mass buffers are zero
    bool   warm_start = false;                           // Preserve previous phi[] initial guess (SOR mode)
};

struct MachProjectorStats {
    double   max_div_before = 0.0;       // max |div v| before projection [1/s]
    double   max_div_after = 0.0;        // max |div v*| after projection [1/s]
    double   l2_div_before = 0.0;        // RMS(div v) before projection [1/s]
    double   l2_div_after = 0.0;         // RMS(div v*) after projection [1/s]
    double   div_reduction_ratio = 0.0;  // max_div_before / max(max_div_after, 1e-12)
    double   pcg_rel_residual = 0.0;     // ||r_k||_2 / ||r_0||_2 from Poisson solver
    double   max_mach = 0.0;             // Max Mach number across active bricks
    double   max_pressure_pa = 0.0;      // Peak physical pressure |p| [Pa]
    uint32_t incomp_bricks = 0u;         // Active bricks projected (Ma < mach_threshold)
    uint32_t comp_bricks = 0u;           // Active bricks skipped (Ma >= mach_threshold)
    uint32_t incomp_nodes = 0u;          // Incompressible fluid nodes solved
    uint32_t iterations = 0u;            // Solver iterations executed
    double   gpu_time_ms = 0.0;          // Hardware Vulkan timestamp GPU duration [ms]
    double   wall_time_ms = 0.0;         // Host wall duration [ms]
};

// GPU Mach-Adaptive 3D Sparse-Brick Pressure Projector bound directly to SimEngine buffers.
class MachAdaptiveProjector {
public:
    MachAdaptiveProjector(const rhi::Context& ctx,
                          VkDescriptorSetLayout sim_set_layout,
                          const MachProjectorConfig& config = {});
    ~MachAdaptiveProjector();

    MachAdaptiveProjector(const MachAdaptiveProjector&) = delete;
    MachAdaptiveProjector& operator=(const MachAdaptiveProjector&) = delete;

    // Record the full multi-pass Mach-adaptive pressure projection into an external command buffer.
    void recordProject(VkCommandBuffer cmd,
                       const SimEngine& sim,
                       const MachProjectorParams& params = {},
                       bool record_timestamps = false);

    // Execute projection synchronously on the compute queue and return divergence + GPU timing stats.
    MachProjectorStats project(const SimEngine& sim,
                               const MachProjectorParams& params = {});

    // Reset fluid volume deformation H = 0 ONLY for particles in incompressible bricks (Ma < threshold),
    // keeping compressible high-Mach shock particles (Ma >= threshold) and solids completely untouched.
    void resetIncompressibleFluidH(const SimEngine& sim, float mach_threshold = 0.1f);

    // Execute one complete Mach-adaptive projected MPM substep on SimEngine:
    //   stepSubsteps(1, dt) -> project(sim, params) -> flushPendingG2P() -> resetIncompressibleFluidH()
    MachProjectorStats stepProjectedSubstep(SimEngine& sim,
                                            double dt,
                                            const MachProjectorParams& params = {});

    // Read back physical pressure p [Pa] for every active brick node (size = active_bricks * 64).
    std::vector<float> downloadPressurePa(const SimEngine& sim, const MachProjectorParams& params) const;

    // Read back per-brick max Mach number Ma for all active bricks.
    std::vector<float> downloadBrickMach(const SimEngine& sim) const;

    const MachProjectorConfig& config() const noexcept { return cfg_; }

private:
    struct alignas(16) ProjParamsUbo {
        float    dt = 1e-4f;
        float    inv_dt = 1e4f;
        float    dx = 0.002f;
        float    inv_dx = 500.0f;

        float    rho0 = 998.2f;
        float    c_sound = 1477.3f;
        float    mach_threshold = 0.1f;
        float    fluid_mass_thresh = 0.0f;

        float    omega_sor = 1.65f;
        uint32_t max_bricks = kMaxBricks3D;
        uint32_t flags = 0u;
        uint32_t pad0 = 0u;
    };
    static_assert(sizeof(ProjParamsUbo) == 48);

    struct alignas(16) ProjStatsGpu {
        float    rz[2] = {0.0f, 0.0f};
        float    dAp[2] = {0.0f, 0.0f};

        float    r0_norm2 = 0.0f;
        float    rk_norm2 = 0.0f;
        float    sum_div2_before = 0.0f;
        float    sum_div2_after = 0.0f;

        uint32_t max_div_before_bits = 0u;
        uint32_t max_div_after_bits = 0u;
        uint32_t max_mach_bits = 0u;
        uint32_t max_pressure_bits = 0u;

        uint32_t incomp_brick_count = 0u;
        uint32_t comp_brick_count = 0u;
        uint32_t incomp_node_count = 0u;
        uint32_t pad0 = 0u;
    };
    static_assert(sizeof(ProjStatsGpu) == 64);

    struct Push3D {
        uint32_t pass_mode = 0u;
        uint32_t substep = 0u;
        uint32_t flags = 0u;
        uint32_t aux = 0u;
    };
    static_assert(sizeof(Push3D) == 16);

    void createResources(VkDescriptorSetLayout sim_set_layout, const std::filesystem::path& shader_dir);
    void uploadParams(const SimEngine& sim, const MachProjectorParams& params);

    const rhi::Context* ctx_ = nullptr;
    MachProjectorConfig cfg_{};

    rhi::DescriptorSetLayout proj_set_layout_;
    rhi::DescriptorPool      desc_pool_;
    VkDescriptorSet          proj_desc_set_ = VK_NULL_HANDLE;
    rhi::PipelineLayout      pipe_layout_;
    rhi::ComputePipeline     pipeline_;

    // Set 1 Buffers (Bindings 0..11)
    rhi::Buffer params_ubo_buf_;     // 0
    rhi::Buffer proj_mass_buf_;      // 1
    rhi::Buffer proj_rigid_buf_;     // 2
    rhi::Buffer node_type_buf_;      // 3
    rhi::Buffer phi_buf_;            // 4
    rhi::Buffer rhs_diag_buf_;       // 5
    rhi::Buffer pcg_r_buf_;          // 6
    rhi::Buffer pcg_z_buf_;          // 7
    rhi::Buffer pcg_d_buf_;          // 8
    rhi::Buffer pcg_q_buf_;          // 9
    rhi::Buffer brick_mach_buf_;     // 10
    rhi::Buffer stats_buf_;          // 11
    rhi::Buffer coarse_meta_buf_;    // 12: vec4[max_bricks] (diagInv_c, r_c, c_sol, 0)
    rhi::Buffer coarse_off_buf_;     // 13: float[max_bricks * 6] (Galerkin face couplings)

    // Host-visible staging & readback
    rhi::Buffer params_staging_buf_;
    rhi::Buffer stats_readback_buf_;

    // Hardware Vulkan GPU timestamp query pool
    VkQueryPool timestamp_pool_ = VK_NULL_HANDLE;
    double      timestamp_period_ns_ = 0.0;
    bool        timestamps_supported_ = false;
};

// ============================================================================
// PART B: Daviet-2026-Inspired Mixed Primal-Dual Stiff Elastoplasticity Solver
// ============================================================================
// Solves stiff GPa elastoplastic solids (100-211 GPa) at 10x-50x explicit CFL dt
// using:
//   - Split compliance/stress dual variables: C_compliance = E^{-1} (Mandel 6-space)
//   - Compact 8-node (2x2x2) stencil with selective reduced volumetric integration (SRI)
//     for zero volumetric/shear locking on 3D dynamic bending & impact
//   - Exact J2 von Mises radial return + consistent elastoplastic compliance tangent
//   - FP64-accumulated residual & Krylov dot-product stabilization (eliminating the
//     FP32 conditioning wall at E = 100-211 GPa and large CFL multiples!)
//   - Simultaneous 2-way rigid-body impulse coupling (exact Newton's 3rd law momentum
//     conservation, unilateral separation/rebound, Coulomb friction)

struct MixedParticle3D {
    std::array<double, 3> x = {0.0, 0.0, 0.0};     // World position [m]
    std::array<double, 3> v = {0.0, 0.0, 0.0};     // Velocity [m/s]
    std::array<double, 9> C = {};                  // 3x3 APIC affine velocity gradient [1/s] (row-major)
    std::array<double, 9> F = {                    // 3x3 Deformation gradient (row-major, init I)
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    // Dual stress state in Mandel 6-vector: [sxx, syy, szz, sqrt(2)*sxy, sqrt(2)*syz, sqrt(2)*szx] [Pa]
    std::array<double, 6> sigma = {};
    // Elastic strain state in Mandel 6-vector: [exx, eyy, ezz, sqrt(2)*exy, sqrt(2)*eyz, sqrt(2)*ezx]
    std::array<double, 6> eps_e = {};

    double eq_plastic = 0.0;       // Accumulated equivalent plastic strain
    double vol0 = 0.0;             // Rest volume [m^3]
    double mass = 0.0;             // Particle mass [kg]

    // Material parameters (populated directly from MaterialCard)
    double rho0 = 7850.0;          // Density [kg/m^3]
    double E = 210.04e9;           // Young's modulus [Pa]
    double nu = 0.29;              // Poisson's ratio
    double bulk_K = 166.7e9;       // Bulk modulus [Pa]
    double shear_mu = 81.41e9;     // Shear modulus [Pa]
    double yield_stress = 550.0e6; // J2 initial yield stress [Pa]
    double hardening_H = 1.8e9;    // Isotropic linear hardening modulus [Pa]

    bool   pinned = false;         // True for clamped Dirichlet support particles

    static MixedParticle3D fromCard(const MaterialCard& card,
                                    double px, double py, double pz,
                                    double vol0_m3,
                                    bool is_pinned = false);
};

struct RigidBody3D {
    std::array<double, 3> pos = {0.0, 0.0, 0.0};           // Center of mass [m]
    std::array<double, 4> quat = {1.0, 0.0, 0.0, 0.0};     // Unit orientation quaternion [w, x, y, z]
    std::array<double, 3> vel = {0.0, 0.0, 0.0};           // Linear velocity [m/s]
    std::array<double, 3> omega = {0.0, 0.0, 0.0};         // Angular velocity [rad/s]
    std::array<double, 3> half_extents = {0.01, 0.01, 0.01}; // Box half-extents [m]
    double radius = 0.01;                                  // Sphere radius [m] (when is_sphere == true)
    double mass = 1.0;                                     // Mass [kg]
    double inv_mass = 1.0;                                 // 1 / mass (0 if static)
    std::array<double, 3> inertia = {1e-4, 1e-4, 1e-4};    // Principal moments of inertia [kg*m^2]
    std::array<double, 3> inv_inertia = {1e4, 1e4, 1e4};   // Inverse principal inertia (0 if static)
    double friction = 0.15;                                // Coulomb contact friction coefficient
    bool   is_sphere = false;                              // false = AABB box, true = sphere
    bool   is_static = false;                              // true = infinite mass immobile obstacle

    static RigidBody3D makeBox(const std::array<double, 3>& center,
                               const std::array<double, 3>& half_ext,
                               double density_kg_m3,
                               const std::array<double, 3>& init_vel = {0.0, 0.0, 0.0},
                               double friction_mu = 0.15,
                               bool static_body = false);

    static RigidBody3D makeSphere(const std::array<double, 3>& center,
                                  double rad,
                                  double density_kg_m3,
                                  const std::array<double, 3>& init_vel = {0.0, 0.0, 0.0},
                                  double friction_mu = 0.15,
                                  bool static_body = false);
};

struct MixedSolverConfig {
    uint32_t grid_nx = 48u;
    uint32_t grid_ny = 32u;
    uint32_t grid_nz = 32u;
    double   dx = 0.004;                         // Grid cell spacing [m]
    std::array<double, 3> gravity = {0.0, 0.0, 0.0};

    uint32_t max_newton_iters = 5u;              // Outer primal-dual Newton / return-map iterations
    uint32_t max_krylov_iters = 250u;            // Max 3x3 block-Jacobi PCG iterations per Newton step
    double   krylov_tol = 1e-7;                  // Relative preconditioned Krylov residual tolerance
    double   newton_tol = 1e-5;                  // Relative primal-dual momentum residual tolerance
    bool     use_fp64_krylov = true;             // FP64-accumulated residual & Krylov dot-product stabilization
    bool     enable_sri_volumetric = true;       // Selective reduced volumetric integration (zero bending locking)
    double   contact_penalty_scale = 2.0;        // Implicit contact stiffness multiplier (in units of E*dx)
    double   contact_margin_dx = 0.25;           // Contact detection skin [cells]
    double   rayleigh_damping = 0.0;             // Optional stiffness-proportional damping beta_K [s]
};

struct MixedEnergyReport {
    double kinetic_solid_J = 0.0;
    double elastic_solid_J = 0.0;
    double kinetic_rigid_J = 0.0;
    double plastic_work_J = 0.0;
    double total_mechanical_J = 0.0;             // kinetic_solid + elastic_solid + kinetic_rigid
    double total_with_plastic_J = 0.0;           // total_mechanical + cumulative plastic work
    std::array<double, 3> total_momentum = {0.0, 0.0, 0.0};
};

struct MixedStepStats {
    uint32_t newton_iters = 0u;
    uint32_t total_krylov_iters = 0u;
    double   final_krylov_rel_res = 0.0;
    double   primal_residual = 0.0;
    double   dual_compliance_residual = 0.0;     // ||C_comp * (sigma_trial - sigma)||_2
    double   max_eq_plastic = 0.0;
    double   max_von_mises_pa = 0.0;
    uint32_t active_nodes = 0u;
    uint32_t contact_nodes = 0u;
    double   rigid_impulse_ns = 0.0;
    bool     has_nan = false;
    double   wall_ms = 0.0;
    MixedEnergyReport energy{};
};

class MixedStiffSolver3D {
public:
    explicit MixedStiffSolver3D(const MixedSolverConfig& config);

    void setParticles(std::vector<MixedParticle3D> particles);
    void clearRigidBodies();
    uint32_t addRigidBody(const RigidBody3D& rb);

    // Advance one large timestep via Daviet-2026-inspired Mixed Primal-Dual Stiff Elastoplasticity
    // (split compliance C_comp = E^-1, compact 8-node stencil, FP64-accumulated Krylov, 2-way rigid coupling).
    MixedStepStats stepMixed(double dt);

    // Advance one small CFL-limited timestep via Mode A explicit SI MPM (exact apples-to-apples reference).
    MixedStepStats stepExplicitReference(double dt);

    // Compute current energies (kinetic, elastic, rigid, cumulative plastic work) & linear momentum.
    MixedEnergyReport computeEnergy() const;

    // Accessors
    const MixedSolverConfig& config() const noexcept { return cfg_; }
    MixedSolverConfig& mutableConfig() noexcept { return cfg_; }
    const std::vector<MixedParticle3D>& particles() const noexcept { return particles_; }
    const std::vector<RigidBody3D>& rigidBodies() const noexcept { return rigids_; }
    double   simTime() const noexcept { return sim_time_; }
    uint32_t stepCount() const noexcept { return step_count_; }
    double   cumulativePlasticWork() const noexcept { return cumulative_plastic_work_; }

    // Explicit acoustic CFL timestep dt_cfl = cfl_number * dx / c_p for the stiffest particle.
    double computeExplicitCflDt(double cfl_number = 0.4) const;

private:
    struct ActiveNode {
        uint32_t cell_key = 0u;
        int32_t  ix = 0, iy = 0, iz = 0;
        double   mass = 0.0;
        double   x[3]      = {0.0, 0.0, 0.0}; // Current spatial position [m]
        double   v[3]      = {0.0, 0.0, 0.0}; // Persistent nodal velocity [m/s]
        double   v_star[3] = {0.0, 0.0, 0.0}; // Predictor velocity v^n + dt*g
        double   v_cur[3]  = {0.0, 0.0, 0.0}; // Current Newton iterate v^{n+1}
        bool     pinned = false;
    };

    struct ActiveCell {
        int32_t  cx = 0, cy = 0, cz = 0;
        uint32_t nodes[8] = {};
        uint32_t p_start = 0u;
        uint32_t p_count = 0u;
    };

    struct ContactConstraint {
        uint32_t node_idx = 0u;
        uint32_t rigid_idx = 0u;
        double   normal[3] = {0.0, 0.0, 0.0};
        double   lever[3] = {0.0, 0.0, 0.0};
        double   phi = 0.0;      // Signed distance (< 0 = penetrating)
        double   k_n = 0.0;      // Implicit normal penalty stiffness [N/m]
        double   k_t = 0.0;      // Implicit tangential friction stiffness [N/m]
        double   mu_f = 0.0;     // Coulomb friction coefficient
        bool     active = false;
    };

    // Exact J2 radial return in Mandel 6-space + analytical compliance C_comp_ep and stiffness C_ep
    static void j2ReturnAndCompliance(const std::array<double, 6>& eps_trial,
                                      double eq_p_old,
                                      double bulk_K,
                                      double shear_mu,
                                      double yield_stress,
                                      double hardening_H,
                                      std::array<double, 6>& out_sigma,
                                      std::array<double, 6>& out_eps_e,
                                      double& out_eq_p,
                                      double& out_dwp,
                                      double out_C_ep[6][6],
                                      double out_C_comp_ep[6][6]);

    void buildReferenceGridAndCsr();
    void prepareStepPredictors(double dt);
    void detectRigidContacts(double dt);

    MixedSolverConfig cfg_{};
    std::vector<MixedParticle3D> particles_;
    std::vector<RigidBody3D> rigids_;

    // Persistent Total-Lagrangian compact 8-node grid & prebuilt 3x3 block CSR pattern
    std::vector<ActiveNode>        nodes_;
    std::vector<ActiveCell>        cells_;
    std::vector<uint32_t>          cell_particles_;
    std::vector<uint32_t>          p_cell_index_;
    std::vector<std::array<double, 8>> p_weights_;
    std::vector<std::array<std::array<double, 3>, 8>> p_grads_;
    std::vector<uint32_t>          csr_row_ptr_;
    std::vector<uint32_t>          csr_col_idx_;
    std::vector<uint32_t>          csr_diag_slot_;
    std::vector<std::array<std::array<uint32_t, 8>, 8>> cell_csr_slots_;
    std::vector<ContactConstraint> contacts_;

    double   sim_time_ = 0.0;
    uint32_t step_count_ = 0u;
    double   cumulative_plastic_work_ = 0.0;
};

} // namespace engine
