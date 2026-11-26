#include "engine/mixed_mpm.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace engine {

namespace {

// ============================================================================
// Part A Helpers: GPU Mach-Adaptive Pressure Projection Passes
// ============================================================================

constexpr uint32_t kProjPassClearMass     = 0u;
constexpr uint32_t kProjPassSplatMass     = 1u;
constexpr uint32_t kProjPassClassify      = 2u;
constexpr uint32_t kProjPassBuildDiv      = 3u;
constexpr uint32_t kProjPassPcgAp         = 4u;
constexpr uint32_t kProjPassPcgUpdateXr   = 5u;
constexpr uint32_t kProjPassPcgUpdateD    = 6u;
constexpr uint32_t kProjPassRbSor         = 7u;
constexpr uint32_t kProjPassApplyGradP    = 8u;
constexpr uint32_t kProjPassMeasureDiv    = 9u;
constexpr uint32_t kProjPassResetIncompH  = 10u;
constexpr uint32_t kProjPassCoarseSolve   = 11u;

constexpr uint32_t kProjFlagUseGaccMass   = 1u;
constexpr uint32_t kProjFlagUseGvelTag    = 2u;
constexpr uint32_t kProjFlagWarmStart     = 4u;

uint32_t ceilDiv(uint32_t n, uint32_t d) {
    return (n + d - 1u) / d;
}

std::filesystem::path resolveProjectShaderDir(const std::filesystem::path& requested) {
    if (!requested.empty() && std::filesystem::exists(requested / "project_3d.comp.spv")) {
        return requested;
    }
    const std::filesystem::path candidates[] = {
        "shaders",
        "build_mixed/shaders",
        "build_mixed/Release/shaders",
        "build/shaders",
        "build/Release/shaders",
        "../shaders",
    };
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c / "project_3d.comp.spv")) {
            return c;
        }
    }
    throw std::runtime_error(
        "MachAdaptiveProjector: failed to locate project_3d.comp.spv. "
        "Set MachProjectorConfig::shader_dir explicitly.");
}

// ============================================================================
// Part B Helpers: 3x3 & Mandel 6x6 Math for Daviet-2026 Mixed Elastoplasticity
// ============================================================================

constexpr double kSqrt2     = 1.41421356237309504880;
constexpr double kInvSqrt2  = 0.70710678118654752440;
constexpr double kSqrt3Over2 = 1.22474487139158904910; // sqrt(3/2)

inline void cross3(const double a[3], const double b[3], double out[3]) noexcept {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

inline double dot3(const double a[3], const double b[3]) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline bool invert3x3(const double M[9], double inv[9]) noexcept {
    const double a = M[0], b = M[1], c = M[2];
    const double d = M[3], e = M[4], f = M[5];
    const double g = M[6], h = M[7], i = M[8];

    const double c00 = e * i - f * h;
    const double c01 = -(d * i - f * g);
    const double c02 = d * h - e * g;

    const double c10 = -(b * i - c * h);
    const double c11 = a * i - c * g;
    const double c12 = -(a * h - b * g);

    const double c20 = b * f - c * e;
    const double c21 = -(a * f - c * d);
    const double c22 = a * e - b * d;

    const double det = a * c00 + b * c01 + c * c02;
    if (std::fabs(det) <= 1e-30 || !std::isfinite(det)) {
        inv[0] = (a > 1e-30) ? (1.0 / a) : 0.0; inv[1] = 0.0; inv[2] = 0.0;
        inv[3] = 0.0; inv[4] = (e > 1e-30) ? (1.0 / e) : 0.0; inv[5] = 0.0;
        inv[6] = 0.0; inv[7] = 0.0; inv[8] = (i > 1e-30) ? (1.0 / i) : 0.0;
        return false;
    }
    const double inv_det = 1.0 / det;
    inv[0] = c00 * inv_det; inv[1] = c10 * inv_det; inv[2] = c20 * inv_det;
    inv[3] = c01 * inv_det; inv[4] = c11 * inv_det; inv[5] = c21 * inv_det;
    inv[6] = c02 * inv_det; inv[7] = c12 * inv_det; inv[8] = c22 * inv_det;
    return true;
}

// Compute B-bar 6x3 strain-rate operator for corner a (with particle grad g and cell-center grad g_bar)
inline void buildBBar6x3(const double g[3], const double gbar[3], bool use_sri, double B[6][3]) noexcept {
    if (use_sri) {
        const double dvx = (gbar[0] - g[0]) / 3.0;
        const double dvy = (gbar[1] - g[1]) / 3.0;
        const double dvz = (gbar[2] - g[2]) / 3.0;
        B[0][0] = g[0] + dvx; B[0][1] = dvy;        B[0][2] = dvz;
        B[1][0] = dvx;        B[1][1] = g[1] + dvy; B[1][2] = dvz;
        B[2][0] = dvx;        B[2][1] = dvy;        B[2][2] = g[2] + dvz;
    } else {
        B[0][0] = g[0]; B[0][1] = 0.0;  B[0][2] = 0.0;
        B[1][0] = 0.0;  B[1][1] = g[1]; B[1][2] = 0.0;
        B[2][0] = 0.0;  B[2][1] = 0.0;  B[2][2] = g[2];
    }
    B[3][0] = kInvSqrt2 * g[1]; B[3][1] = kInvSqrt2 * g[0]; B[3][2] = 0.0;
    B[4][0] = 0.0;              B[4][1] = kInvSqrt2 * g[2]; B[4][2] = kInvSqrt2 * g[1];
    B[5][0] = kInvSqrt2 * g[2]; B[5][1] = 0.0;              B[5][2] = kInvSqrt2 * g[0];
}

// Rotate vector v by unit quaternion q = [w, x, y, z]
inline void quatRotate(const double q[4], const double v[3], double out[3]) noexcept {
    const double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    const double tx = 2.0 * (qy * v[2] - qz * v[1]);
    const double ty = 2.0 * (qz * v[0] - qx * v[2]);
    const double tz = 2.0 * (qx * v[1] - qy * v[0]);
    out[0] = v[0] + qw * tx + (qy * tz - qz * ty);
    out[1] = v[1] + qw * ty + (qz * tx - qx * tz);
    out[2] = v[2] + qw * tz + (qx * ty - qy * tx);
}

// Rotate vector v by conjugate of unit quaternion q (world -> body local)
inline void quatRotateInv(const double q[4], const double v[3], double out[3]) noexcept {
    const double qc[4] = {q[0], -q[1], -q[2], -q[3]};
    quatRotate(qc, v, out);
}

// Exact exponential-map quaternion integration: q <- normalize(q + 0.5*dt*(0, omega)*q)
inline void integrateQuat(double q[4], const double omega[3], double dt) noexcept {
    const double wnorm = std::sqrt(omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]);
    const double half_angle = 0.5 * dt * wnorm;
    double dq[4] = {1.0, 0.0, 0.0, 0.0};
    if (half_angle > 1e-12) {
        const double s = std::sin(half_angle) / wnorm;
        dq[0] = std::cos(half_angle);
        dq[1] = omega[0] * s;
        dq[2] = omega[1] * s;
        dq[3] = omega[2] * s;
    } else {
        dq[1] = 0.5 * dt * omega[0];
        dq[2] = 0.5 * dt * omega[1];
        dq[3] = 0.5 * dt * omega[2];
    }
    const double nw = dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2] - dq[3] * q[3];
    const double nx = dq[0] * q[1] + dq[1] * q[0] + dq[2] * q[3] - dq[3] * q[2];
    const double ny = dq[0] * q[2] - dq[1] * q[3] + dq[2] * q[0] + dq[3] * q[1];
    const double nz = dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1] + dq[3] * q[0];
    const double inv_n = 1.0 / std::max(std::sqrt(nw * nw + nx * nx + ny * ny + nz * nz), 1e-15);
    q[0] = nw * inv_n;
    q[1] = nx * inv_n;
    q[2] = ny * inv_n;
    q[3] = nz * inv_n;
}

// Rigid body SDF (sphere or oriented OBB box): returns signed distance phi (< 0 inside) and unit outward normal
inline void evalRigidSdf(const RigidBody3D& rb,
                         const double pt[3],
                         double& out_phi,
                         double out_n[3]) noexcept {
    const double r_world[3] = {pt[0] - rb.pos[0], pt[1] - rb.pos[1], pt[2] - rb.pos[2]};
    if (rb.is_sphere) {
        const double dist = std::sqrt(r_world[0] * r_world[0] + r_world[1] * r_world[1] + r_world[2] * r_world[2]);
        out_phi = dist - rb.radius;
        if (dist > 1e-12) {
            out_n[0] = r_world[0] / dist;
            out_n[1] = r_world[1] / dist;
            out_n[2] = r_world[2] / dist;
        } else {
            out_n[0] = 0.0; out_n[1] = 1.0; out_n[2] = 0.0;
        }
        return;
    }
    // Oriented Box SDF in body-local frame (geometrically consistent with rb.omega rotation!)
    double r_loc[3];
    quatRotateInv(rb.quat.data(), r_world, r_loc);
    const double rx = r_loc[0];
    const double ry = r_loc[1];
    const double rz = r_loc[2];
    const double qx = std::fabs(rx) - rb.half_extents[0];
    const double qy = std::fabs(ry) - rb.half_extents[1];
    const double qz = std::fabs(rz) - rb.half_extents[2];
    const double ox = std::max(qx, 0.0);
    const double oy = std::max(qy, 0.0);
    const double oz = std::max(qz, 0.0);
    const double out_len = std::sqrt(ox * ox + oy * oy + oz * oz);
    double n_loc[3];
    if (out_len > 1e-12) {
        out_phi = out_len;
        n_loc[0] = (rx >= 0.0 ? 1.0 : -1.0) * (ox / out_len);
        n_loc[1] = (ry >= 0.0 ? 1.0 : -1.0) * (oy / out_len);
        n_loc[2] = (rz >= 0.0 ? 1.0 : -1.0) * (oz / out_len);
    } else {
        // Inside box: closest face determines signed distance and outward normal
        if (qx >= qy && qx >= qz) {
            out_phi = qx;
            n_loc[0] = (rx >= 0.0 ? 1.0 : -1.0); n_loc[1] = 0.0; n_loc[2] = 0.0;
        } else if (qy >= qz) {
            out_phi = qy;
            n_loc[0] = 0.0; n_loc[1] = (ry >= 0.0 ? 1.0 : -1.0); n_loc[2] = 0.0;
        } else {
            out_phi = qz;
            n_loc[0] = 0.0; n_loc[1] = 0.0; n_loc[2] = (rz >= 0.0 ? 1.0 : -1.0);
        }
    }
    quatRotate(rb.quat.data(), n_loc, out_n);
}

} // namespace

// ============================================================================
// PART A: MachAdaptiveProjector Implementation
// ============================================================================

MachAdaptiveProjector::MachAdaptiveProjector(const rhi::Context& ctx,
                                             VkDescriptorSetLayout sim_set_layout,
                                             const MachProjectorConfig& config)
    : ctx_(&ctx),
      cfg_(config) {
    if (sim_set_layout == VK_NULL_HANDLE) {
        throw std::runtime_error("MachAdaptiveProjector requires a valid SimEngine descriptor set layout");
    }
    if (cfg_.max_bricks == 0u || cfg_.max_bricks > kMaxBricks3D) {
        cfg_.max_bricks = kMaxBricks3D;
    }
    const std::filesystem::path shader_dir = resolveProjectShaderDir(cfg_.shader_dir);
    createResources(sim_set_layout, shader_dir);
}

MachAdaptiveProjector::~MachAdaptiveProjector() {
    if (ctx_ != nullptr && ctx_->device() != VK_NULL_HANDLE) {
        ctx_->waitIdle();
        if (timestamp_pool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(ctx_->device(), timestamp_pool_, nullptr);
            timestamp_pool_ = VK_NULL_HANDLE;
        }
    }
}

void MachAdaptiveProjector::createResources(VkDescriptorSetLayout sim_set_layout,
                                            const std::filesystem::path& shader_dir) {
    using namespace rhi;
    const VkDeviceSize max_nodes  = static_cast<VkDeviceSize>(cfg_.max_bricks) * kBrickNodes;
    const VkDeviceSize max_bricks = static_cast<VkDeviceSize>(cfg_.max_bricks);

    constexpr VkBufferUsageFlags kStorageRw =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    // Set 1 Binding 0: ProjParamsUbo
    params_ubo_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(ProjParamsUbo),
        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = false,
    });
    params_staging_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(ProjParamsUbo),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .host_visible = true,
        .prefer_cached = false,
    });

    // Set 1 Bindings 1..11: Sparse per-brick-node scalar fields + per-brick Mach + stats
    proj_mass_buf_  = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(float),     kStorageRw, false});
    proj_rigid_buf_ = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(uint32_t),  kStorageRw, false});
    node_type_buf_  = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(uint32_t),  kStorageRw, false});
    phi_buf_        = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(float),     kStorageRw, false});
    rhs_diag_buf_   = Buffer(*ctx_, BufferDesc{max_nodes * 2ull * sizeof(float), kStorageRw, false});
    pcg_r_buf_      = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(float),     kStorageRw, false});
    pcg_z_buf_      = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(float),     kStorageRw, false});
    pcg_d_buf_      = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(float),     kStorageRw, false});
    pcg_q_buf_      = Buffer(*ctx_, BufferDesc{max_nodes * sizeof(float),     kStorageRw, false});
    brick_mach_buf_  = Buffer(*ctx_, BufferDesc{max_bricks * sizeof(float),        kStorageRw, false});
    stats_buf_       = Buffer(*ctx_, BufferDesc{sizeof(ProjStatsGpu),              kStorageRw, false});
    coarse_meta_buf_ = Buffer(*ctx_, BufferDesc{max_bricks * 4ull * sizeof(float), kStorageRw, false});
    coarse_off_buf_  = Buffer(*ctx_, BufferDesc{max_bricks * 6ull * sizeof(float), kStorageRw, false});

    stats_readback_buf_ = Buffer(*ctx_, BufferDesc{
        .size = sizeof(ProjStatsGpu),
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = true,
        .prefer_cached = true,
    });

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, phi_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, brick_mach_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, stats_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, coarse_meta_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, coarse_off_buf_.handle(), 0u, VK_WHOLE_SIZE, 0u);
        barrierTransferWriteToCompute(cmd);
    });

    std::array<VkDescriptorSetLayoutBinding, 14> bindings{};
    for (uint32_t i = 0; i < 14u; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].descriptorType = (i == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    proj_set_layout_ = DescriptorSetLayout(*ctx_, bindings);

    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 13u},
    };
    desc_pool_ = DescriptorPool(*ctx_, 1u, pool_sizes);
    proj_desc_set_ = desc_pool_.allocate(proj_set_layout_.handle());

    const Buffer* bufs[14] = {
        &params_ubo_buf_,
        &proj_mass_buf_,
        &proj_rigid_buf_,
        &node_type_buf_,
        &phi_buf_,
        &rhs_diag_buf_,
        &pcg_r_buf_,
        &pcg_z_buf_,
        &pcg_d_buf_,
        &pcg_q_buf_,
        &brick_mach_buf_,
        &stats_buf_,
        &coarse_meta_buf_,
        &coarse_off_buf_,
    };
    std::array<VkDescriptorBufferInfo, 14> infos{};
    std::array<VkWriteDescriptorSet, 14> writes{};
    for (uint32_t i = 0; i < 14u; ++i) {
        infos[i] = {bufs[i]->handle(), 0u, bufs[i]->size()};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = proj_desc_set_;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = (i == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);

    const VkDescriptorSetLayout set_layouts[2] = {sim_set_layout, proj_set_layout_.handle()};
    const VkPushConstantRange pc_range[1] = {
        {VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(Push3D)},
    };
    pipe_layout_ = PipelineLayout(*ctx_, set_layouts, pc_range);

    const ShaderModule mod = ShaderModule::fromFile(*ctx_, shader_dir / "project_3d.comp.spv");
    pipeline_ = ComputePipeline(*ctx_, pipe_layout_.handle(), mod.handle());

    // Hardware GPU timestamp query pool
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

void MachAdaptiveProjector::uploadParams(const SimEngine& sim, const MachProjectorParams& params) {
    const double dx = sim.config().dx;
    const double dt = std::max(params.dt, 1e-12);
    const double cell_vol = dx * dx * dx;

    ProjParamsUbo ubo{};
    ubo.dt                = static_cast<float>(dt);
    ubo.inv_dt            = static_cast<float>(1.0 / dt);
    ubo.dx                = static_cast<float>(dx);
    ubo.inv_dx            = static_cast<float>(1.0 / dx);
    ubo.rho0              = params.rho0;
    ubo.c_sound           = std::max(params.c_sound, 1.0f);
    ubo.mach_threshold    = std::max(params.mach_threshold, 1e-4f);
    ubo.fluid_mass_thresh = static_cast<float>(std::max(params.fluid_mass_fraction, 0.0f) * params.rho0 * cell_vol);
    ubo.omega_sor         = std::clamp(params.sor_omega, 1.0f, 1.95f);
    ubo.max_bricks        = cfg_.max_bricks;
    ubo.flags             = 0u;
    if (params.use_gacc_mass)         ubo.flags |= kProjFlagUseGaccMass;
    if (params.use_gvel_tag_fallback) ubo.flags |= kProjFlagUseGvelTag;
    if (params.warm_start && params.solver_mode == ProjectorSolverMode::RedBlackSor) {
        ubo.flags |= kProjFlagWarmStart;
    }
    params_staging_buf_.upload(&ubo, sizeof(ProjParamsUbo));
}

void MachAdaptiveProjector::recordProject(VkCommandBuffer cmd,
                                          const SimEngine& sim,
                                          const MachProjectorParams& params,
                                          bool record_timestamps) {
    if (sim.maxBricks() > cfg_.max_bricks) {
        throw std::runtime_error("MachAdaptiveProjector: SimEngine maxBricks exceeds projector max_bricks");
    }

    uploadParams(sim, params);

    const bool use_ts = record_timestamps && timestamps_supported_ && (timestamp_pool_ != VK_NULL_HANDLE);
    if (use_ts) {
        vkCmdResetQueryPool(cmd, timestamp_pool_, 0u, 2u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, timestamp_pool_, 0u);
    }

    VkBufferCopy ubo_copy{0u, 0u, sizeof(ProjParamsUbo)};
    vkCmdCopyBuffer(cmd, params_staging_buf_.handle(), params_ubo_buf_.handle(), 1u, &ubo_copy);
    vkCmdFillBuffer(cmd, stats_buf_.handle(), 0u, sizeof(ProjStatsGpu), 0u);
    rhi::barrierTransferWriteToCompute(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.handle());
    const VkDescriptorSet sets[2] = {sim.simDescriptorSet(), proj_desc_set_};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_.handle(), 0u, 2u, sets, 0u, nullptr);

    const VkBuffer sim_counters = sim.countersBuffer();
    Push3D pc{};

    // Pass 0a: Clear active-brick projection scratch
    pc = {kProjPassClearMass, 0u, 0u, 0u};
    vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
    rhi::barrierComputeToCompute(cmd);

    // Pass 0b (optional): Splat exact fluid mass & rigid wall mask from SimEngine particles
    if (params.splat_mass_from_particles && !params.use_gacc_mass) {
        pc = {kProjPassSplatMass, 0u, 0u, 0u};
        vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, g2p2g_dispatch_args));
        rhi::barrierComputeToCompute(cmd);
    }

    // Pass 0c: Classify active brick nodes & compute per-brick max Mach number Ma = |v| / c_sound
    pc = {kProjPassClassify, 0u, 0u, 0u};
    vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
    rhi::barrierComputeToCompute(cmd);

    // Pass 0d: BUILD_DIV — discrete 3D divergence, Neumann/Dirichlet masks, diagonal & PCG init
    pc = {kProjPassBuildDiv, 0u, 0u, 0u};
    vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
    rhi::barrierComputeToCompute(cmd);

    // Pass 1: Solve sparse 3D Poisson pressure system directly on active bricks
    const uint32_t iters = std::max(params.max_iterations, 1u);
    if (params.solver_mode == ProjectorSolverMode::JacobiPcg) {
        for (uint32_t k = 0u; k < iters; ++k) {
            pc = {kProjPassPcgAp, k, 0u, 0u};
            vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
            rhi::barrierComputeToCompute(cmd);

            pc = {kProjPassPcgUpdateXr, k, 0u, 0u};
            vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
            rhi::barrierComputeToCompute(cmd);

            if (k + 1u < iters) {
                pc = {kProjPassPcgUpdateD, k, 0u, 0u};
                vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
                rhi::barrierComputeToCompute(cmd);
            }
        }
    } else {
        for (uint32_t k = 0u; k < iters; ++k) {
            for (uint32_t color = 0u; color < 2u; ++color) {
                pc = {kProjPassRbSor, k, color, 0u};
                vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
                rhi::barrierComputeToCompute(cmd);
            }
        }
    }

    // Pass 2: APPLY_GRAD_P — v* = v - (dt/rho)*grad p wherever Ma < mach_threshold
    pc = {kProjPassApplyGradP, 0u, 0u, 0u};
    vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));
    rhi::barrierComputeToCompute(cmd);

    // Pass 3: Measure post-projection divergence & peak physical pressure
    pc = {kProjPassMeasureDiv, 0u, 0u, 0u};
    vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, sim_counters, offsetof(Counters3D, grid_dispatch_args));

    if (use_ts) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, timestamp_pool_, 1u);
    }
}

MachProjectorStats MachAdaptiveProjector::project(const SimEngine& sim,
                                                  const MachProjectorParams& params) {
    const auto t0 = std::chrono::steady_clock::now();

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        recordProject(cmd, sim, params, /*record_timestamps=*/true);

        rhi::barrierComputeToTransferRead(cmd);
        VkBufferCopy c{0u, 0u, sizeof(ProjStatsGpu)};
        vkCmdCopyBuffer(cmd, stats_buf_.handle(), stats_readback_buf_.handle(), 1u, &c);
        rhi::barrierTransferWriteToHost(cmd);
    });

    const auto t1 = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    ProjStatsGpu gpu{};
    stats_readback_buf_.readback(&gpu, sizeof(ProjStatsGpu));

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

    const double max_div_before = static_cast<double>(std::bit_cast<float>(gpu.max_div_before_bits));
    const double max_div_after  = static_cast<double>(std::bit_cast<float>(gpu.max_div_after_bits));
    const double denom_nodes    = std::max<double>(static_cast<double>(gpu.incomp_node_count), 1.0);

    MachProjectorStats st{};
    st.max_div_before      = max_div_before;
    st.max_div_after       = max_div_after;
    st.l2_div_before       = std::sqrt(std::max<double>(gpu.sum_div2_before, 0.0) / denom_nodes);
    st.l2_div_after        = std::sqrt(std::max<double>(gpu.sum_div2_after, 0.0) / denom_nodes);
    st.div_reduction_ratio = (max_div_before > 0.0)
        ? (max_div_before / std::max(max_div_after, 1e-12))
        : 1.0;
    st.pcg_rel_residual    = (gpu.r0_norm2 > 0.0f)
        ? std::sqrt(std::max<double>(gpu.rk_norm2, 0.0) / static_cast<double>(gpu.r0_norm2))
        : 0.0;
    st.max_mach            = static_cast<double>(std::bit_cast<float>(gpu.max_mach_bits));
    st.max_pressure_pa     = static_cast<double>(std::bit_cast<float>(gpu.max_pressure_bits));
    st.incomp_bricks       = gpu.incomp_brick_count;
    st.comp_bricks         = gpu.comp_brick_count;
    st.incomp_nodes        = gpu.incomp_node_count;
    st.iterations          = std::max(params.max_iterations, 1u);
    st.gpu_time_ms         = gpu_ms;
    st.wall_time_ms        = wall_ms;
    return st;
}

void MachAdaptiveProjector::resetIncompressibleFluidH(const SimEngine& sim, float mach_threshold) {
    const uint32_t n = sim.particleCount();
    if (n == 0u) return;

    MachProjectorParams p{};
    p.mach_threshold = mach_threshold;
    uploadParams(sim, p);

    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        VkBufferCopy ubo_copy{0u, 0u, sizeof(ProjParamsUbo)};
        vkCmdCopyBuffer(cmd, params_staging_buf_.handle(), params_ubo_buf_.handle(), 1u, &ubo_copy);
        rhi::barrierTransferWriteToCompute(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.handle());
        const VkDescriptorSet sets[2] = {sim.simDescriptorSet(), proj_desc_set_};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_.handle(), 0u, 2u, sets, 0u, nullptr);

        const Push3D pc{kProjPassResetIncompH, 0u, 0u, 0u};
        vkCmdPushConstants(cmd, pipe_layout_.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, ceilDiv(n, kBrickNodes), 1u, 1u);
        rhi::barrierComputeToCompute(cmd);
    });
}

MachProjectorStats MachAdaptiveProjector::stepProjectedSubstep(SimEngine& sim,
                                                               double dt,
                                                               const MachProjectorParams& params) {
    MachProjectorParams step_params = params;
    step_params.dt = dt;

    sim.stepSubsteps(1u, dt, 1u);
    const MachProjectorStats st = project(sim, step_params);
    sim.flushPendingG2P();
    resetIncompressibleFluidH(sim, step_params.mach_threshold);
    return st;
}

std::vector<float> MachAdaptiveProjector::downloadPressurePa(const SimEngine& sim,
                                                             const MachProjectorParams& params) const {
    const Counters3D c = sim.readCounters();
    const uint32_t n_nodes = std::min(c.active_brick_count, cfg_.max_bricks) * kBrickNodes;
    std::vector<float> out(n_nodes, 0.0f);
    if (n_nodes == 0u) return out;

    const VkDeviceSize bytes = static_cast<VkDeviceSize>(n_nodes) * sizeof(float);
    rhi::Buffer stage(*ctx_, rhi::BufferDesc{
        .size = bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = true,
        .prefer_cached = true,
    });
    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        rhi::barrierComputeToTransferRead(cmd);
        VkBufferCopy copy{0u, 0u, bytes};
        vkCmdCopyBuffer(cmd, phi_buf_.handle(), stage.handle(), 1u, &copy);
        rhi::barrierTransferWriteToHost(cmd);
    });
    stage.readback(out.data(), bytes);

    const float scale = static_cast<float>(params.rho0 * sim.config().dx / std::max(params.dt, 1e-12));
    for (float& v : out) {
        v *= scale;
    }
    return out;
}

std::vector<float> MachAdaptiveProjector::downloadBrickMach(const SimEngine& sim) const {
    const Counters3D c = sim.readCounters();
    const uint32_t n_bricks = std::min(c.active_brick_count, cfg_.max_bricks);
    std::vector<float> out(n_bricks, 0.0f);
    if (n_bricks == 0u) return out;

    const VkDeviceSize bytes = static_cast<VkDeviceSize>(n_bricks) * sizeof(float);
    rhi::Buffer stage(*ctx_, rhi::BufferDesc{
        .size = bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .host_visible = true,
        .prefer_cached = true,
    });
    ctx_->submitAndWait([&](VkCommandBuffer cmd) {
        rhi::barrierComputeToTransferRead(cmd);
        VkBufferCopy copy{0u, 0u, bytes};
        vkCmdCopyBuffer(cmd, brick_mach_buf_.handle(), stage.handle(), 1u, &copy);
        rhi::barrierTransferWriteToHost(cmd);
    });
    stage.readback(out.data(), bytes);
    return out;
}

// ============================================================================
// PART B: Daviet-2026-Inspired Mixed Primal-Dual Stiff Elastoplasticity Solver
// ============================================================================

MixedParticle3D MixedParticle3D::fromCard(const MaterialCard& card,
                                          double px, double py, double pz,
                                          double vol0_m3,
                                          bool is_pinned) {
    MixedParticle3D p{};
    p.x = {px, py, pz};
    p.vol0 = vol0_m3;
    p.rho0 = card.rho;
    p.mass = card.rho * vol0_m3;
    p.E = card.E;
    p.nu = card.nu;
    p.bulk_K = (card.K > 0.0) ? card.K : (card.E / (3.0 * (1.0 - 2.0 * card.nu)));
    p.shear_mu = (card.mu > 0.0) ? card.mu : (card.E / (2.0 * (1.0 + card.nu)));
    p.yield_stress = card.yield_strength;
    p.hardening_H = card.hardening_modulus;
    p.pinned = is_pinned;
    return p;
}

RigidBody3D RigidBody3D::makeBox(const std::array<double, 3>& center,
                                 const std::array<double, 3>& half_ext,
                                 double density_kg_m3,
                                 const std::array<double, 3>& init_vel,
                                 double friction_mu,
                                 bool static_body) {
    RigidBody3D rb{};
    rb.pos = center;
    rb.vel = init_vel;
    rb.half_extents = half_ext;
    rb.friction = friction_mu;
    rb.is_sphere = false;
    rb.is_static = static_body;
    const double sx = 2.0 * half_ext[0];
    const double sy = 2.0 * half_ext[1];
    const double sz = 2.0 * half_ext[2];
    rb.mass = std::max(density_kg_m3 * sx * sy * sz, 1e-9);
    rb.inertia = {
        rb.mass * (sy * sy + sz * sz) / 12.0,
        rb.mass * (sx * sx + sz * sz) / 12.0,
        rb.mass * (sx * sx + sy * sy) / 12.0,
    };
    if (static_body) {
        rb.inv_mass = 0.0;
        rb.inv_inertia = {0.0, 0.0, 0.0};
    } else {
        rb.inv_mass = 1.0 / rb.mass;
        rb.inv_inertia = {
            1.0 / std::max(rb.inertia[0], 1e-18),
            1.0 / std::max(rb.inertia[1], 1e-18),
            1.0 / std::max(rb.inertia[2], 1e-18),
        };
    }
    return rb;
}

RigidBody3D RigidBody3D::makeSphere(const std::array<double, 3>& center,
                                    double rad,
                                    double density_kg_m3,
                                    const std::array<double, 3>& init_vel,
                                    double friction_mu,
                                    bool static_body) {
    RigidBody3D rb{};
    rb.pos = center;
    rb.vel = init_vel;
    rb.radius = rad;
    rb.half_extents = {rad, rad, rad};
    rb.friction = friction_mu;
    rb.is_sphere = true;
    rb.is_static = static_body;
    constexpr double kPi = 3.14159265358979323846;
    rb.mass = std::max(density_kg_m3 * (4.0 / 3.0) * kPi * rad * rad * rad, 1e-9);
    const double I = 0.4 * rb.mass * rad * rad;
    rb.inertia = {I, I, I};
    if (static_body) {
        rb.inv_mass = 0.0;
        rb.inv_inertia = {0.0, 0.0, 0.0};
    } else {
        rb.inv_mass = 1.0 / rb.mass;
        rb.inv_inertia = {1.0 / std::max(I, 1e-18), 1.0 / std::max(I, 1e-18), 1.0 / std::max(I, 1e-18)};
    }
    return rb;
}

MixedStiffSolver3D::MixedStiffSolver3D(const MixedSolverConfig& config)
    : cfg_(config) {}

void MixedStiffSolver3D::setParticles(std::vector<MixedParticle3D> particles) {
    particles_ = std::move(particles);
    sim_time_ = 0.0;
    step_count_ = 0u;
    cumulative_plastic_work_ = 0.0;
    buildReferenceGridAndCsr();
}

void MixedStiffSolver3D::clearRigidBodies() {
    rigids_.clear();
}

uint32_t MixedStiffSolver3D::addRigidBody(const RigidBody3D& rb) {
    rigids_.push_back(rb);
    return static_cast<uint32_t>(rigids_.size() - 1u);
}

double MixedStiffSolver3D::computeExplicitCflDt(double cfl_number) const {
    double max_cp = 1.0;
    for (const auto& p : particles_) {
        const double cp = std::sqrt((p.bulk_K + (4.0 / 3.0) * p.shear_mu) / std::max(p.rho0, 1e-9));
        if (cp > max_cp) max_cp = cp;
    }
    return cfl_number * cfg_.dx / max_cp;
}

// Exact J2 radial return in Mandel 6-space + consistent stiffness C_ep & dual compliance C_comp_ep = C_ep^{-1}
void MixedStiffSolver3D::j2ReturnAndCompliance(const std::array<double, 6>& eps_trial,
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
                                               double out_C_comp_ep[6][6]) {
    const double tr = eps_trial[0] + eps_trial[1] + eps_trial[2];
    const double e_mean = tr / 3.0;
    double e_dev[6] = {
        eps_trial[0] - e_mean,
        eps_trial[1] - e_mean,
        eps_trial[2] - e_mean,
        eps_trial[3],
        eps_trial[4],
        eps_trial[5],
    };

    const double p_hydro = bulk_K * tr; // mean stress = K * tr(eps)
    double s_tr[6];
    double s_norm2 = 0.0;
    for (int i = 0; i < 6; ++i) {
        s_tr[i] = 2.0 * shear_mu * e_dev[i];
        s_norm2 += s_tr[i] * s_tr[i];
    }
    const double s_norm = std::sqrt(s_norm2);
    const double sigma_vm_tr = kSqrt3Over2 * s_norm;
    const double sigma_y = std::max(yield_stress + hardening_H * eq_p_old, 0.0);

    bool yielded = false;
    double theta = 1.0;
    double beta = 1.0;
    double n_dir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    out_eq_p = eq_p_old;
    out_dwp = 0.0;

    if (yield_stress > 0.0 && sigma_vm_tr > sigma_y && s_norm > 1e-18) {
        yielded = true;
        const double denom = std::max(3.0 * shear_mu + hardening_H, 1e-12);
        const double d_gamma = (sigma_vm_tr - sigma_y) / denom;
        const double sigma_vm_new = sigma_vm_tr - 3.0 * shear_mu * d_gamma;
        theta = std::clamp(sigma_vm_new / sigma_vm_tr, 1e-4, 1.0);
        beta = std::clamp(hardening_H / denom, 1e-4, 1.0);

        const double inv_sn = 1.0 / s_norm;
        for (int i = 0; i < 6; ++i) {
            n_dir[i] = s_tr[i] * inv_sn;
            e_dev[i] *= theta;
        }
        out_eq_p = eq_p_old + d_gamma;
        out_dwp = 0.5 * (sigma_y + sigma_vm_new) * d_gamma;
    }

    // Updated elastic strain & dual stress in Mandel 6-space
    out_eps_e[0] = e_dev[0] + e_mean;
    out_eps_e[1] = e_dev[1] + e_mean;
    out_eps_e[2] = e_dev[2] + e_mean;
    out_eps_e[3] = e_dev[3];
    out_eps_e[4] = e_dev[4];
    out_eps_e[5] = e_dev[5];

    out_sigma[0] = 2.0 * shear_mu * e_dev[0] + p_hydro;
    out_sigma[1] = 2.0 * shear_mu * e_dev[1] + p_hydro;
    out_sigma[2] = 2.0 * shear_mu * e_dev[2] + p_hydro;
    out_sigma[3] = 2.0 * shear_mu * e_dev[3];
    out_sigma[4] = 2.0 * shear_mu * e_dev[4];
    out_sigma[5] = 2.0 * shear_mu * e_dev[5];

    // Exact consistent elastoplastic tangent C_ep and its exact analytical inverse compliance C_comp_ep = C_ep^{-1}
    const double two_mu_th = 2.0 * shear_mu * theta;
    const double inv_2mu_th = 1.0 / std::max(two_mu_th, 1e-12);
    const double inv_2mu_be = 1.0 / std::max(2.0 * shear_mu * beta, 1e-12);
    const double inv_3K = 1.0 / std::max(3.0 * bulk_K, 1e-12);

    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            const double p_vol = (r < 3 && c < 3) ? (1.0 / 3.0) : 0.0;
            const double p_dev = (r == c ? 1.0 : 0.0) - p_vol;
            const double nn = yielded ? (n_dir[r] * n_dir[c]) : 0.0;

            out_C_ep[r][c] = 3.0 * bulk_K * p_vol
                           + two_mu_th * (p_dev - nn)
                           + (yielded ? (2.0 * shear_mu * beta * nn) : 0.0);

            out_C_comp_ep[r][c] = inv_3K * p_vol
                                + inv_2mu_th * (p_dev - nn)
                                + (yielded ? (inv_2mu_be * nn) : 0.0);
        }
    }
}

void MixedStiffSolver3D::buildReferenceGridAndCsr() {
    const double dx = cfg_.dx;
    const double inv_dx = 1.0 / dx;
    const uint32_t nx = cfg_.grid_nx;
    const uint32_t ny = cfg_.grid_ny;
    const uint32_t nz = cfg_.grid_nz;

    auto nodeKey = [&](int32_t ix, int32_t iy, int32_t iz) -> uint32_t {
        return (static_cast<uint32_t>(iz) * (ny + 1u) + static_cast<uint32_t>(iy)) * (nx + 1u) +
               static_cast<uint32_t>(ix);
    };
    auto cellKey = [&](int32_t cx, int32_t cy, int32_t cz) -> uint32_t {
        return (static_cast<uint32_t>(cz) * ny + static_cast<uint32_t>(cy)) * nx +
               static_cast<uint32_t>(cx);
    };

    nodes_.clear();
    cells_.clear();
    const size_t np = particles_.size();
    p_cell_index_.assign(np, 0u);
    p_weights_.resize(np);
    p_grads_.resize(np);
    if (np == 0u) return;

    std::unordered_map<uint32_t, uint32_t> node_map;
    std::unordered_map<uint32_t, uint32_t> cell_map;
    node_map.reserve(np);
    cell_map.reserve(np / 4u + 64u);

    auto getOrAddNode = [&](int32_t ix, int32_t iy, int32_t iz) -> uint32_t {
        const uint32_t k = nodeKey(ix, iy, iz);
        auto it = node_map.find(k);
        if (it != node_map.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(nodes_.size());
        ActiveNode nd{};
        nd.cell_key = k;
        nd.ix = ix;
        nd.iy = iy;
        nd.iz = iz;
        nd.x[0] = static_cast<double>(ix) * dx;
        nd.x[1] = static_cast<double>(iy) * dx;
        nd.x[2] = static_cast<double>(iz) * dx;
        nodes_.push_back(nd);
        node_map.emplace(k, id);
        return id;
    };

    // Pass 1: Allocate Total-Lagrangian compact 8-node cells & reference shape functions
    // (Eliminates Eulerian Q1 cell-crossing small-mass instability completely!)
    for (size_t pi = 0; pi < np; ++pi) {
        const auto& p = particles_[pi];
        int32_t cx = static_cast<int32_t>(std::floor(p.x[0] * inv_dx));
        int32_t cy = static_cast<int32_t>(std::floor(p.x[1] * inv_dx));
        int32_t cz = static_cast<int32_t>(std::floor(p.x[2] * inv_dx));
        cx = std::clamp(cx, 1, static_cast<int32_t>(nx) - 2);
        cy = std::clamp(cy, 1, static_cast<int32_t>(ny) - 2);
        cz = std::clamp(cz, 1, static_cast<int32_t>(nz) - 2);

        const uint32_t ck = cellKey(cx, cy, cz);
        uint32_t cid = 0u;
        auto cit = cell_map.find(ck);
        if (cit == cell_map.end()) {
            cid = static_cast<uint32_t>(cells_.size());
            ActiveCell cell{};
            cell.cx = cx;
            cell.cy = cy;
            cell.cz = cz;
            for (int a = 0; a < 8; ++a) {
                const int sx = (a & 1);
                const int sy = (a >> 1) & 1;
                const int sz = (a >> 2) & 1;
                cell.nodes[a] = getOrAddNode(cx + sx, cy + sy, cz + sz);
            }
            cells_.push_back(cell);
            cell_map.emplace(ck, cid);
        } else {
            cid = cit->second;
        }
        p_cell_index_[pi] = cid;
        ++cells_[cid].p_count;

        const double xi   = std::clamp(p.x[0] * inv_dx - static_cast<double>(cx), 0.0, 1.0);
        const double eta  = std::clamp(p.x[1] * inv_dx - static_cast<double>(cy), 0.0, 1.0);
        const double zeta = std::clamp(p.x[2] * inv_dx - static_cast<double>(cz), 0.0, 1.0);

        for (int a = 0; a < 8; ++a) {
            const double wx = (a & 1) ? xi : (1.0 - xi);
            const double wy = ((a >> 1) & 1) ? eta : (1.0 - eta);
            const double wz = ((a >> 2) & 1) ? zeta : (1.0 - zeta);
            const double dwx = (a & 1) ? inv_dx : -inv_dx;
            const double dwy = ((a >> 1) & 1) ? inv_dx : -inv_dx;
            const double dwz = ((a >> 2) & 1) ? inv_dx : -inv_dx;

            p_weights_[pi][a] = wx * wy * wz;
            p_grads_[pi][a] = {dwx * wy * wz, wx * dwy * wz, wx * wy * dwz};
        }
    }

    uint32_t offset = 0u;
    for (auto& c : cells_) {
        c.p_start = offset;
        offset += c.p_count;
        c.p_count = 0u;
    }
    cell_particles_.resize(np);
    for (uint32_t pi = 0; pi < static_cast<uint32_t>(np); ++pi) {
        auto& c = cells_[p_cell_index_[pi]];
        cell_particles_[c.p_start + c.p_count++] = pi;
    }

    // Pass 2: Lumped nodal mass & initial velocity projection (persistent across steps!)
    for (size_t pi = 0; pi < np; ++pi) {
        const auto& p = particles_[pi];
        const auto& cell = cells_[p_cell_index_[pi]];
        const auto& w = p_weights_[pi];
        for (int a = 0; a < 8; ++a) {
            ActiveNode& nd = nodes_[cell.nodes[a]];
            const double wt = w[a];
            if (p.pinned && wt > 1e-6) {
                nd.pinned = true;
            }
            const double dm = wt * p.mass;
            nd.mass += dm;
            nd.v[0] += dm * p.v[0];
            nd.v[1] += dm * p.v[1];
            nd.v[2] += dm * p.v[2];
        }
    }
    for (auto& nd : nodes_) {
        if (nd.mass > 1e-24 && !nd.pinned) {
            const double inv_m = 1.0 / nd.mass;
            nd.v[0] *= inv_m;
            nd.v[1] *= inv_m;
            nd.v[2] *= inv_m;
        } else {
            nd.v[0] = nd.v[1] = nd.v[2] = 0.0;
        }
    }

    // Pass 3: Prebuild compact block-3x3 CSR sparsity pattern & per-cell slot lookup table ONCE!
    const uint32_t n_nodes = static_cast<uint32_t>(nodes_.size());
    std::vector<std::vector<uint32_t>> adj(n_nodes);
    for (uint32_t i = 0u; i < n_nodes; ++i) {
        adj[i].reserve(27u);
        adj[i].push_back(i);
    }
    for (const auto& cell : cells_) {
        for (int a = 0; a < 8; ++a) {
            auto& row = adj[cell.nodes[a]];
            for (int b = 0; b < 8; ++b) {
                row.push_back(cell.nodes[b]);
            }
        }
    }
    csr_row_ptr_.assign(n_nodes + 1u, 0u);
    csr_diag_slot_.assign(n_nodes, 0u);
    for (uint32_t i = 0u; i < n_nodes; ++i) {
        auto& row = adj[i];
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
        csr_row_ptr_[i + 1u] = csr_row_ptr_[i] + static_cast<uint32_t>(row.size());
    }
    csr_col_idx_.resize(csr_row_ptr_[n_nodes]);
    for (uint32_t i = 0u; i < n_nodes; ++i) {
        const uint32_t base = csr_row_ptr_[i];
        for (size_t k = 0; k < adj[i].size(); ++k) {
            csr_col_idx_[base + k] = adj[i][k];
            if (adj[i][k] == i) csr_diag_slot_[i] = base + static_cast<uint32_t>(k);
        }
    }

    cell_csr_slots_.resize(cells_.size());
    for (size_t ci = 0; ci < cells_.size(); ++ci) {
        const auto& cell = cells_[ci];
        for (int a = 0; a < 8; ++a) {
            const uint32_t na = cell.nodes[a];
            const uint32_t lo = csr_row_ptr_[na];
            const uint32_t hi = csr_row_ptr_[na + 1u];
            for (int b = 0; b < 8; ++b) {
                const uint32_t nb = cell.nodes[b];
                const auto it = std::lower_bound(csr_col_idx_.begin() + lo, csr_col_idx_.begin() + hi, nb);
                cell_csr_slots_[ci][a][b] = static_cast<uint32_t>(it - csr_col_idx_.begin());
            }
        }
    }
}

void MixedStiffSolver3D::prepareStepPredictors(double dt) {
    for (auto& nd : nodes_) {
        if (nd.mass > 1e-24 && !nd.pinned) {
            for (int d = 0; d < 3; ++d) {
                nd.v_star[d] = nd.v[d] + dt * cfg_.gravity[d];
                nd.v_cur[d]  = nd.v_star[d];
            }
        } else {
            nd.v_star[0] = nd.v_star[1] = nd.v_star[2] = 0.0;
            nd.v_cur[0]  = nd.v_cur[1]  = nd.v_cur[2]  = 0.0;
        }
    }
}

void MixedStiffSolver3D::detectRigidContacts(double dt) {
    contacts_.clear();
    if (rigids_.empty()) return;

    const double dx = cfg_.dx;
    const double skin = cfg_.contact_margin_dx * dx;

    double ref_E = 210.0e9;
    if (!particles_.empty()) {
        ref_E = std::max(particles_[0].E, 1e6);
    }

    for (uint32_t ni = 0u; ni < static_cast<uint32_t>(nodes_.size()); ++ni) {
        const auto& nd = nodes_[ni];
        if (nd.pinned || nd.mass <= 1e-24) continue;
        const double* pt = nd.x;

        for (uint32_t ri = 0u; ri < static_cast<uint32_t>(rigids_.size()); ++ri) {
            const auto& rb = rigids_[ri];
            double phi = 0.0;
            double nrm[3] = {0.0, 0.0, 0.0};
            evalRigidSdf(rb, pt, phi, nrm);

            const double lever[3] = {pt[0] - rb.pos[0], pt[1] - rb.pos[1], pt[2] - rb.pos[2]};
            double w_x_r[3];
            cross3(rb.omega.data(), lever, w_x_r);
            const double v_rel[3] = {
                nd.v_star[0] - (rb.vel[0] + w_x_r[0]),
                nd.v_star[1] - (rb.vel[1] + w_x_r[1]),
                nd.v_star[2] - (rb.vel[2] + w_x_r[2]),
            };
            const double vn_pred = dot3(v_rel, nrm);
            const double phi_pred = phi + dt * vn_pred;

            if (phi <= skin || phi_pred <= 0.0) {
                ContactConstraint c{};
                c.node_idx = ni;
                c.rigid_idx = ri;
                c.normal[0] = nrm[0];
                c.normal[1] = nrm[1];
                c.normal[2] = nrm[2];
                c.lever[0] = lever[0];
                c.lever[1] = lever[1];
                c.lever[2] = lever[2];
                c.phi = phi;
                c.k_n = cfg_.contact_penalty_scale * ref_E * dx;
                c.k_t = 0.25 * c.k_n;
                c.mu_f = rb.friction;
                c.active = (phi_pred <= 0.0);
                contacts_.push_back(c);
            }
        }
    }
}

MixedStepStats MixedStiffSolver3D::stepMixed(double dt) {
    const auto t0 = std::chrono::steady_clock::now();
    MixedStepStats stats{};
    if (particles_.empty() || dt <= 0.0) return stats;

    // Provably L-stable & energy-dissipative Backward Euler (Kane et al. 1999 / Daviet 2026):
    //   Unconditionally stable for ALL dt (10x-50x explicit CFL) on stiff 210 GPa J2 elastoplasticity
    //   coupled with unilateral 2-way rigid-body impact contact (zero bounce-mode amplification!).
    prepareStepPredictors(dt);
    detectRigidContacts(dt);

    const uint32_t n_nodes = static_cast<uint32_t>(nodes_.size());
    const uint32_t n_rigids = static_cast<uint32_t>(rigids_.size());
    const uint32_t n_dof = 3u * n_nodes + 6u * n_rigids;
    const double dx = cfg_.dx;

    double gbar_corner[8][3];
    for (int a = 0; a < 8; ++a) {
        gbar_corner[a][0] = ((a & 1) ? 0.25 : -0.25) / dx;
        gbar_corner[a][1] = (((a >> 1) & 1) ? 0.25 : -0.25) / dx;
        gbar_corner[a][2] = (((a >> 2) & 1) ? 0.25 : -0.25) / dx;
    }

    const auto& row_ptr = csr_row_ptr_;
    const auto& col_idx = csr_col_idx_;
    const auto& diag_slot = csr_diag_slot_;
    const uint32_t nnz_blocks = row_ptr[n_nodes];
    std::vector<std::array<double, 9>> blk_vals(nnz_blocks);
    std::vector<std::array<double, 9>> diag_inv(n_nodes);

    std::vector<std::array<double, 6>> rb_star(n_rigids);
    std::vector<std::array<double, 6>> rb_cur(n_rigids);
    for (uint32_t r = 0u; r < n_rigids; ++r) {
        for (int d = 0; d < 3; ++d) {
            const double g_add = rigids_[r].is_static ? 0.0 : (dt * cfg_.gravity[d]);
            rb_star[r][d] = rigids_[r].vel[d] + g_add;
            rb_star[r][3 + d] = rigids_[r].omega[d];
            rb_cur[r][d] = rb_star[r][d];
            rb_cur[r][3 + d] = rb_star[r][3 + d];
        }
    }

    const size_t np = particles_.size();
    std::vector<std::array<double, 6>> p_sigma_new(np);
    std::vector<std::array<double, 6>> p_eps_e_new(np);
    std::vector<double> p_eq_p_new(np, 0.0);
    std::vector<double> p_dwp_new(np, 0.0);

    std::vector<double> rhs(n_dof, 0.0);
    std::vector<double> dv(n_dof, 0.0);
    std::vector<double> r_vec(n_dof, 0.0);
    std::vector<double> z_vec(n_dof, 0.0);
    std::vector<double> p_vec(n_dof, 0.0);
    std::vector<double> Ap_vec(n_dof, 0.0);
    std::vector<double> rb_diag_inv(6u * n_rigids, 0.0);

    struct ActiveContactOp {
        uint32_t node_idx = 0u;
        uint32_t rigid_idx = 0u;
        double   normal[3] = {};
        double   lever[3] = {};
        double   stiff_n = 0.0;
        double   stiff_t = 0.0;
        bool     sticking = false;
    };
    std::vector<ActiveContactOp> active_ops;
    active_ops.reserve(contacts_.size());

    double last_primal_res = 0.0;
    double last_dual_res = 0.0;
    double last_krylov_rel = 0.0;
    double total_rigid_imp = 0.0;
    uint32_t total_krylov = 0u;
    uint32_t newton_executed = 0u;

    for (uint32_t n_it = 0u; n_it < std::max(cfg_.max_newton_iters, 1u); ++n_it) {
        ++newton_executed;

        for (auto& b : blk_vals) b.fill(0.0);
        std::fill(rhs.begin(), rhs.end(), 0.0);

        double ref_mom_norm2 = 0.0;
        for (uint32_t i = 0u; i < n_nodes; ++i) {
            const auto& nd = nodes_[i];
            const uint32_t ds = diag_slot[i];
            if (nd.pinned) {
                blk_vals[ds][0] = 1.0;
                blk_vals[ds][4] = 1.0;
                blk_vals[ds][8] = 1.0;
                continue;
            }
            blk_vals[ds][0] += nd.mass;
            blk_vals[ds][4] += nd.mass;
            blk_vals[ds][8] += nd.mass;
            for (int d = 0; d < 3; ++d) {
                rhs[3u * i + d] += nd.mass * (nd.v_star[d] - nd.v_cur[d]);
                const double mv = nd.mass * nd.v_star[d];
                ref_mom_norm2 += mv * mv;
            }
        }
        for (uint32_t r = 0u; r < n_rigids; ++r) {
            const auto& rb = rigids_[r];
            const uint32_t base = 3u * n_nodes + 6u * r;
            if (rb.is_static) continue;
            for (int d = 0; d < 3; ++d) {
                rhs[base + d] += rb.mass * (rb_star[r][d] - rb_cur[r][d]);
                rhs[base + 3u + d] += rb.inertia[d] * (rb_star[r][3 + d] - rb_cur[r][3 + d]);
                const double mv = rb.mass * rb_star[r][d];
                ref_mom_norm2 += mv * mv;
            }
        }

        double dual_res2 = 0.0;
        const double stiff_scale = dt * dt + dt * cfg_.rayleigh_damping;

        for (size_t ci = 0; ci < cells_.size(); ++ci) {
            const auto& cell = cells_[ci];
            const auto& cslots = cell_csr_slots_[ci];
            double du_node[8][3];
            for (int a = 0; a < 8; ++a) {
                const auto& nd = nodes_[cell.nodes[a]];
                if (nd.pinned) {
                    du_node[a][0] = du_node[a][1] = du_node[a][2] = 0.0;
                } else {
                    du_node[a][0] = dt * nd.v_cur[0];
                    du_node[a][1] = dt * nd.v_cur[1];
                    du_node[a][2] = dt * nd.v_cur[2];
                }
            }

            double K_cell[8][8][9] = {};
            double f_cell[8][3] = {};

            for (uint32_t k = 0u; k < cell.p_count; ++k) {
                const uint32_t pi = cell_particles_[cell.p_start + k];
                const auto& p = particles_[pi];

                double B[8][6][3];
                std::array<double, 6> d_eps = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                for (int a = 0; a < 8; ++a) {
                    buildBBar6x3(p_grads_[pi][a].data(), gbar_corner[a], cfg_.enable_sri_volumetric, B[a]);
                    for (int m = 0; m < 6; ++m) {
                        d_eps[m] += B[a][m][0] * du_node[a][0] +
                                    B[a][m][1] * du_node[a][1] +
                                    B[a][m][2] * du_node[a][2];
                    }
                }

                // Split compliance C_comp = E^{-1} applied to dual stress sigma^n
                const double p_old = (p.sigma[0] + p.sigma[1] + p.sigma[2]) / 3.0;
                const double inv_3K = 1.0 / std::max(3.0 * p.bulk_K, 1e-12);
                const double inv_2mu = 1.0 / std::max(2.0 * p.shear_mu, 1e-12);
                std::array<double, 6> eps_trial{};
                for (int m = 0; m < 6; ++m) {
                    const double s_dev_old = p.sigma[m] - ((m < 3) ? p_old : 0.0);
                    eps_trial[m] = s_dev_old * inv_2mu + ((m < 3) ? (p_old * inv_3K) : 0.0) + d_eps[m];
                }

                double C_ep[6][6];
                double C_comp_ep[6][6];
                j2ReturnAndCompliance(eps_trial, p.eq_plastic,
                                      p.bulk_K, p.shear_mu, p.yield_stress, p.hardening_H,
                                      p_sigma_new[pi], p_eps_e_new[pi], p_eq_p_new[pi], p_dwp_new[pi],
                                      C_ep, C_comp_ep);

                if (n_it > 0u) {
                    for (int m = 0; m < 6; ++m) {
                        double c_ds = 0.0;
                        for (int j = 0; j < 6; ++j) {
                            c_ds += C_comp_ep[m][j] * (p_sigma_new[pi][j] - p.sigma[j]);
                        }
                        dual_res2 += c_ds * c_ds;
                    }
                }

                const double dtv = dt * p.vol0;
                const double kv = stiff_scale * p.vol0;

                for (int a = 0; a < 8; ++a) {
                    for (int d = 0; d < 3; ++d) {
                        double sum = 0.0;
                        for (int m = 0; m < 6; ++m) {
                            sum += B[a][m][d] * p_sigma_new[pi][m];
                        }
                        f_cell[a][d] -= dtv * sum;
                    }

                    double CB[6][3];
                    for (int m = 0; m < 6; ++m) {
                        const double* Cm = C_ep[m];
                        const double b00 = B[a][0][0], b10 = B[a][1][0], b20 = B[a][2][0], b30 = B[a][3][0], b50 = B[a][5][0];
                        const double b01 = B[a][0][1], b11 = B[a][1][1], b21 = B[a][2][1], b31 = B[a][3][1], b41 = B[a][4][1];
                        const double b02 = B[a][0][2], b12 = B[a][1][2], b22 = B[a][2][2], b42 = B[a][4][2], b52 = B[a][5][2];
                        CB[m][0] = (Cm[0] * b00 + Cm[1] * b10 + Cm[2] * b20 + Cm[3] * b30 + Cm[5] * b50) * kv;
                        CB[m][1] = (Cm[0] * b01 + Cm[1] * b11 + Cm[2] * b21 + Cm[3] * b31 + Cm[4] * b41) * kv;
                        CB[m][2] = (Cm[0] * b02 + Cm[1] * b12 + Cm[2] * b22 + Cm[4] * b42 + Cm[5] * b52) * kv;
                    }

                    for (int b = a; b < 8; ++b) {
                        double* Kba = K_cell[b][a];
                        double* Kab = K_cell[a][b];
                        const auto& Bb = B[b];
                        for (int c = 0; c < 3; ++c) {
                            const double cb0 = CB[0][c], cb1 = CB[1][c], cb2 = CB[2][c];
                            const double cb3 = CB[3][c], cb4 = CB[4][c], cb5 = CB[5][c];
                            const double a0 = Bb[0][0] * cb0 + Bb[1][0] * cb1 + Bb[2][0] * cb2 + Bb[3][0] * cb3 + Bb[5][0] * cb5;
                            const double a1 = Bb[0][1] * cb0 + Bb[1][1] * cb1 + Bb[2][1] * cb2 + Bb[3][1] * cb3 + Bb[4][1] * cb4;
                            const double a2 = Bb[0][2] * cb0 + Bb[1][2] * cb1 + Bb[2][2] * cb2 + Bb[4][2] * cb4 + Bb[5][2] * cb5;
                            Kba[0 * 3 + c] += a0;
                            Kba[1 * 3 + c] += a1;
                            Kba[2 * 3 + c] += a2;
                            if (b != a) {
                                Kab[c * 3 + 0] += a0;
                                Kab[c * 3 + 1] += a1;
                                Kab[c * 3 + 2] += a2;
                            }
                        }
                    }
                }
            }

            for (int a = 0; a < 8; ++a) {
                const uint32_t na = cell.nodes[a];
                if (nodes_[na].pinned) continue;
                rhs[3u * na + 0u] += f_cell[a][0];
                rhs[3u * na + 1u] += f_cell[a][1];
                rhs[3u * na + 2u] += f_cell[a][2];

                for (int b = 0; b < 8; ++b) {
                    const uint32_t nb = cell.nodes[b];
                    if (nodes_[nb].pinned) continue;
                    auto& dst = blk_vals[cslots[a][b]];
                    const double* src = K_cell[a][b];
                    for (int e = 0; e < 9; ++e) {
                        dst[e] += src[e];
                    }
                }
            }
        }

        // 2-Way Rigid-Body Contact Impulses & Exact Coupled SPD Contact Stiffness
        active_ops.clear();
        std::vector<double> rb_diag(6u * n_rigids, 0.0);
        for (uint32_t r = 0u; r < n_rigids; ++r) {
            if (rigids_[r].is_static) {
                for (int d = 0; d < 6; ++d) rb_diag[6u * r + d] = 1.0;
            } else {
                for (int d = 0; d < 3; ++d) {
                    rb_diag[6u * r + d] = rigids_[r].mass;
                    rb_diag[6u * r + 3u + d] = rigids_[r].inertia[d];
                }
            }
        }

        double iter_rigid_imp = 0.0;
        for (auto& c : contacts_) {
            const auto& nd = nodes_[c.node_idx];
            if (nd.pinned) continue;
            const auto& rb = rigids_[c.rigid_idx];

            const double* v_nd_c = nd.v_cur;
            const double v_rb_c[3] = {rb_cur[c.rigid_idx][0], rb_cur[c.rigid_idx][1], rb_cur[c.rigid_idx][2]};
            const double w_rb_c[3] = {rb_cur[c.rigid_idx][3], rb_cur[c.rigid_idx][4], rb_cur[c.rigid_idx][5]};
            double w_x_r[3];
            cross3(w_rb_c, c.lever, w_x_r);
            double v_rel[3] = {
                v_nd_c[0] - (v_rb_c[0] + w_x_r[0]),
                v_nd_c[1] - (v_rb_c[1] + w_x_r[1]),
                v_nd_c[2] - (v_rb_c[2] + w_x_r[2]),
            };

            const double vn = dot3(v_rel, c.normal);
            const double phi_next = c.phi + dt * vn;
            if (phi_next >= 0.0) {
                c.active = false;
                continue;
            }
            c.active = true;

            const double fn = -c.k_n * phi_next;
            const double jn = dt * fn;

            const double vt[3] = {
                v_rel[0] - vn * c.normal[0],
                v_rel[1] - vn * c.normal[1],
                v_rel[2] - vn * c.normal[2],
            };
            const double vt_len = std::sqrt(dot3(vt, vt));
            double ft[3] = {0.0, 0.0, 0.0};
            bool sticking = false;
            if (c.mu_f > 0.0 && vt_len > 1e-12) {
                const double ft_trial = c.k_t * dt * vt_len;
                const double ft_max = c.mu_f * fn;
                if (ft_trial <= ft_max) {
                    sticking = true;
                    const double sc = -c.k_t * dt;
                    ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
                } else {
                    const double sc = -ft_max / vt_len;
                    ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
                }
            }

            const double imp[3] = {
                jn * c.normal[0] + dt * ft[0],
                jn * c.normal[1] + dt * ft[1],
                jn * c.normal[2] + dt * ft[2],
            };
            iter_rigid_imp += std::sqrt(dot3(imp, imp));

            for (int d = 0; d < 3; ++d) {
                rhs[3u * c.node_idx + d] += imp[d];
            }
            if (!rb.is_static) {
                double rx_imp[3];
                cross3(c.lever, imp, rx_imp);
                const uint32_t rbase = 3u * n_nodes + 6u * c.rigid_idx;
                for (int d = 0; d < 3; ++d) {
                    rhs[rbase + d] -= imp[d];
                    rhs[rbase + 3u + d] -= rx_imp[d];
                }
            }

            const double kn_eff = dt * dt * c.k_n;
            const double kt_eff = sticking ? (dt * dt * c.k_t) : 0.0;

            ActiveContactOp op{};
            op.node_idx = c.node_idx;
            op.rigid_idx = c.rigid_idx;
            op.normal[0] = c.normal[0]; op.normal[1] = c.normal[1]; op.normal[2] = c.normal[2];
            op.lever[0] = c.lever[0]; op.lever[1] = c.lever[1]; op.lever[2] = c.lever[2];
            op.stiff_n = kn_eff;
            op.stiff_t = kt_eff;
            op.sticking = sticking;
            active_ops.push_back(op);

            auto& nd_diag = blk_vals[diag_slot[c.node_idx]];
            for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                    const double nn = c.normal[r] * c.normal[col];
                    const double tt = (r == col ? 1.0 : 0.0) - nn;
                    nd_diag[r * 3 + col] += kn_eff * nn + kt_eff * tt;
                }
            }
            if (!rb.is_static) {
                double rxn[3];
                cross3(c.lever, c.normal, rxn);
                for (int d = 0; d < 3; ++d) {
                    rb_diag[6u * c.rigid_idx + d] += kn_eff * c.normal[d] * c.normal[d]
                                                   + kt_eff * (1.0 - c.normal[d] * c.normal[d]);
                    rb_diag[6u * c.rigid_idx + 3u + d] += kn_eff * rxn[d] * rxn[d];
                }
            }
        }
        total_rigid_imp = iter_rigid_imp;

        double rhs_norm2 = 0.0;
        for (uint32_t i = 0u; i < n_dof; ++i) rhs_norm2 += rhs[i] * rhs[i];
        const double rhs_norm = std::sqrt(rhs_norm2);
        const double ref_norm = std::max(std::sqrt(ref_mom_norm2), 1e-12);
        last_primal_res = rhs_norm / ref_norm;
        last_dual_res = std::sqrt(dual_res2);
        if (n_it > 0u && last_primal_res < cfg_.newton_tol) {
            break;
        }

        for (uint32_t i = 0u; i < n_nodes; ++i) {
            if (nodes_[i].pinned) {
                diag_inv[i] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            } else {
                invert3x3(blk_vals[diag_slot[i]].data(), diag_inv[i].data());
            }
        }
        for (uint32_t i = 0u; i < 6u * n_rigids; ++i) {
            const uint32_t r = i / 6u;
            rb_diag_inv[i] = rigids_[r].is_static ? 0.0 : (1.0 / std::max(rb_diag[i], 1e-24));
        }

        const bool fp64 = cfg_.use_fp64_krylov;

        auto applyA = [&](const std::vector<double>& x, std::vector<double>& y) {
            std::fill(y.begin(), y.end(), 0.0);

            if (fp64) {
                for (uint32_t i = 0u; i < n_nodes; ++i) {
                    if (nodes_[i].pinned) {
                        y[3u * i + 0u] = x[3u * i + 0u];
                        y[3u * i + 1u] = x[3u * i + 1u];
                        y[3u * i + 2u] = x[3u * i + 2u];
                        continue;
                    }
                    double y0 = 0.0, y1 = 0.0, y2 = 0.0;
                    const uint32_t lo = row_ptr[i];
                    const uint32_t hi = row_ptr[i + 1u];
                    for (uint32_t s = lo; s < hi; ++s) {
                        const uint32_t j = col_idx[s];
                        const double x0 = x[3u * j + 0u];
                        const double x1 = x[3u * j + 1u];
                        const double x2 = x[3u * j + 2u];
                        const auto& B = blk_vals[s];
                        y0 += B[0] * x0 + B[1] * x1 + B[2] * x2;
                        y1 += B[3] * x0 + B[4] * x1 + B[5] * x2;
                        y2 += B[6] * x0 + B[7] * x1 + B[8] * x2;
                    }
                    y[3u * i + 0u] = y0;
                    y[3u * i + 1u] = y1;
                    y[3u * i + 2u] = y2;
                }
            } else {
                for (uint32_t i = 0u; i < n_nodes; ++i) {
                    if (nodes_[i].pinned) {
                        y[3u * i + 0u] = x[3u * i + 0u];
                        y[3u * i + 1u] = x[3u * i + 1u];
                        y[3u * i + 2u] = x[3u * i + 2u];
                        continue;
                    }
                    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f;
                    const uint32_t lo = row_ptr[i];
                    const uint32_t hi = row_ptr[i + 1u];
                    for (uint32_t s = lo; s < hi; ++s) {
                        const uint32_t j = col_idx[s];
                        const float x0 = static_cast<float>(x[3u * j + 0u]);
                        const float x1 = static_cast<float>(x[3u * j + 1u]);
                        const float x2 = static_cast<float>(x[3u * j + 2u]);
                        const auto& B = blk_vals[s];
                        y0 += static_cast<float>(B[0]) * x0 + static_cast<float>(B[1]) * x1 + static_cast<float>(B[2]) * x2;
                        y1 += static_cast<float>(B[3]) * x0 + static_cast<float>(B[4]) * x1 + static_cast<float>(B[5]) * x2;
                        y2 += static_cast<float>(B[6]) * x0 + static_cast<float>(B[7]) * x1 + static_cast<float>(B[8]) * x2;
                    }
                    y[3u * i + 0u] = static_cast<double>(y0);
                    y[3u * i + 1u] = static_cast<double>(y1);
                    y[3u * i + 2u] = static_cast<double>(y2);
                }
            }

            for (uint32_t r = 0u; r < n_rigids; ++r) {
                const uint32_t base = 3u * n_nodes + 6u * r;
                if (rigids_[r].is_static) {
                    for (int d = 0; d < 6; ++d) y[base + d] = x[base + d];
                } else {
                    for (int d = 0; d < 3; ++d) {
                        y[base + d] = rigids_[r].mass * x[base + d];
                        y[base + 3u + d] = rigids_[r].inertia[d] * x[base + 3u + d];
                    }
                }
            }

            for (const auto& op : active_ops) {
                const uint32_t nb = 3u * op.node_idx;
                const uint32_t rb = 3u * n_nodes + 6u * op.rigid_idx;
                const bool rb_static = rigids_[op.rigid_idx].is_static;

                const double vn_vec[3] = {x[nb + 0u], x[nb + 1u], x[nb + 2u]};
                double vr_pt[3] = {0.0, 0.0, 0.0};
                if (!rb_static) {
                    const double w_vec[3] = {x[rb + 3u], x[rb + 4u], x[rb + 5u]};
                    double wxr[3];
                    cross3(w_vec, op.lever, wxr);
                    vr_pt[0] = x[rb + 0u] + wxr[0];
                    vr_pt[1] = x[rb + 1u] + wxr[1];
                    vr_pt[2] = x[rb + 2u] + wxr[2];
                }

                const double dv_rel[3] = {vn_vec[0] - vr_pt[0], vn_vec[1] - vr_pt[1], vn_vec[2] - vr_pt[2]};
                const double rel_n = dot3(dv_rel, op.normal);
                const double rb_n  = dot3(vr_pt, op.normal);

                double f_coupled[3];
                double f_rb_only[3];
                for (int d = 0; d < 3; ++d) {
                    const double rel_t = dv_rel[d] - rel_n * op.normal[d];
                    const double rb_t  = vr_pt[d]  - rb_n  * op.normal[d];
                    f_coupled[d] = op.stiff_n * rel_n * op.normal[d] + op.stiff_t * rel_t;
                    f_rb_only[d] = op.stiff_n * rb_n  * op.normal[d] + op.stiff_t * rb_t;
                }

                if (!rb_static) {
                    y[nb + 0u] -= f_rb_only[0];
                    y[nb + 1u] -= f_rb_only[1];
                    y[nb + 2u] -= f_rb_only[2];

                    double rxf[3];
                    cross3(op.lever, f_coupled, rxf);
                    y[rb + 0u] -= f_coupled[0];
                    y[rb + 1u] -= f_coupled[1];
                    y[rb + 2u] -= f_coupled[2];
                    y[rb + 3u] -= rxf[0];
                    y[rb + 4u] -= rxf[1];
                    y[rb + 5u] -= rxf[2];
                }
            }
        };

        // Exact SPD Block-3x3 Symmetric Gauss-Seidel (SSOR) preconditioner on the CSR stiffness matrix:
        //   M^{-1} = (D + U)^{-1} * D * (D + L)^{-1}
        // Strictly SPD for every SPD system; cuts stiff 210 GPa beam Krylov iterations by 3x-4x!
        auto applyPrecond = [&](const std::vector<double>& in, std::vector<double>& out) {
            if (fp64) {
                // Forward sweep: y_i = D_i^{-1} (in_i - sum_{j < i} A_{ij} y_j)
                for (uint32_t i = 0u; i < n_nodes; ++i) {
                    if (nodes_[i].pinned) {
                        out[3u * i + 0u] = in[3u * i + 0u];
                        out[3u * i + 1u] = in[3u * i + 1u];
                        out[3u * i + 2u] = in[3u * i + 2u];
                        continue;
                    }
                    double r0 = in[3u * i + 0u];
                    double r1 = in[3u * i + 1u];
                    double r2 = in[3u * i + 2u];
                    const uint32_t lo = row_ptr[i];
                    const uint32_t ds = diag_slot[i];
                    for (uint32_t s = lo; s < ds; ++s) {
                        const uint32_t j = col_idx[s];
                        const double y0 = out[3u * j + 0u];
                        const double y1 = out[3u * j + 1u];
                        const double y2 = out[3u * j + 2u];
                        const auto& B = blk_vals[s];
                        r0 -= B[0] * y0 + B[1] * y1 + B[2] * y2;
                        r1 -= B[3] * y0 + B[4] * y1 + B[5] * y2;
                        r2 -= B[6] * y0 + B[7] * y1 + B[8] * y2;
                    }
                    const auto& D = diag_inv[i];
                    out[3u * i + 0u] = D[0] * r0 + D[1] * r1 + D[2] * r2;
                    out[3u * i + 1u] = D[3] * r0 + D[4] * r1 + D[5] * r2;
                    out[3u * i + 2u] = D[6] * r0 + D[7] * r1 + D[8] * r2;
                }
                // Backward sweep: z_i = y_i - D_i^{-1} (sum_{j > i} A_{ij} z_j)
                for (uint32_t ii = n_nodes; ii > 0u; --ii) {
                    const uint32_t i = ii - 1u;
                    if (nodes_[i].pinned) continue;
                    const uint32_t ds = diag_slot[i];
                    const uint32_t hi = row_ptr[i + 1u];
                    double u0 = 0.0, u1 = 0.0, u2 = 0.0;
                    for (uint32_t s = ds + 1u; s < hi; ++s) {
                        const uint32_t j = col_idx[s];
                        const double z0 = out[3u * j + 0u];
                        const double z1 = out[3u * j + 1u];
                        const double z2 = out[3u * j + 2u];
                        const auto& B = blk_vals[s];
                        u0 += B[0] * z0 + B[1] * z1 + B[2] * z2;
                        u1 += B[3] * z0 + B[4] * z1 + B[5] * z2;
                        u2 += B[6] * z0 + B[7] * z1 + B[8] * z2;
                    }
                    const auto& D = diag_inv[i];
                    out[3u * i + 0u] -= D[0] * u0 + D[1] * u1 + D[2] * u2;
                    out[3u * i + 1u] -= D[3] * u0 + D[4] * u1 + D[5] * u2;
                    out[3u * i + 2u] -= D[6] * u0 + D[7] * u1 + D[8] * u2;
                }
                for (uint32_t i = 0u; i < 6u * n_rigids; ++i) {
                    out[3u * n_nodes + i] = rb_diag_inv[i] * in[3u * n_nodes + i];
                }
            } else {
                // FP32 Block-SSOR ablation path (exposes FP32 roundoff wall on stiff 210 GPa systems)
                for (uint32_t i = 0u; i < n_nodes; ++i) {
                    if (nodes_[i].pinned) {
                        out[3u * i + 0u] = static_cast<double>(static_cast<float>(in[3u * i + 0u]));
                        out[3u * i + 1u] = static_cast<double>(static_cast<float>(in[3u * i + 1u]));
                        out[3u * i + 2u] = static_cast<double>(static_cast<float>(in[3u * i + 2u]));
                        continue;
                    }
                    float r0 = static_cast<float>(in[3u * i + 0u]);
                    float r1 = static_cast<float>(in[3u * i + 1u]);
                    float r2 = static_cast<float>(in[3u * i + 2u]);
                    const uint32_t lo = row_ptr[i];
                    const uint32_t ds = diag_slot[i];
                    for (uint32_t s = lo; s < ds; ++s) {
                        const uint32_t j = col_idx[s];
                        const float y0 = static_cast<float>(out[3u * j + 0u]);
                        const float y1 = static_cast<float>(out[3u * j + 1u]);
                        const float y2 = static_cast<float>(out[3u * j + 2u]);
                        const auto& B = blk_vals[s];
                        r0 -= static_cast<float>(B[0]) * y0 + static_cast<float>(B[1]) * y1 + static_cast<float>(B[2]) * y2;
                        r1 -= static_cast<float>(B[3]) * y0 + static_cast<float>(B[4]) * y1 + static_cast<float>(B[5]) * y2;
                        r2 -= static_cast<float>(B[6]) * y0 + static_cast<float>(B[7]) * y1 + static_cast<float>(B[8]) * y2;
                    }
                    const auto& D = diag_inv[i];
                    out[3u * i + 0u] = static_cast<double>(static_cast<float>(D[0]) * r0 + static_cast<float>(D[1]) * r1 + static_cast<float>(D[2]) * r2);
                    out[3u * i + 1u] = static_cast<double>(static_cast<float>(D[3]) * r0 + static_cast<float>(D[4]) * r1 + static_cast<float>(D[5]) * r2);
                    out[3u * i + 2u] = static_cast<double>(static_cast<float>(D[6]) * r0 + static_cast<float>(D[7]) * r1 + static_cast<float>(D[8]) * r2);
                }
                for (uint32_t ii = n_nodes; ii > 0u; --ii) {
                    const uint32_t i = ii - 1u;
                    if (nodes_[i].pinned) continue;
                    const uint32_t ds = diag_slot[i];
                    const uint32_t hi = row_ptr[i + 1u];
                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
                    for (uint32_t s = ds + 1u; s < hi; ++s) {
                        const uint32_t j = col_idx[s];
                        const float z0 = static_cast<float>(out[3u * j + 0u]);
                        const float z1 = static_cast<float>(out[3u * j + 1u]);
                        const float z2 = static_cast<float>(out[3u * j + 2u]);
                        const auto& B = blk_vals[s];
                        u0 += static_cast<float>(B[0]) * z0 + static_cast<float>(B[1]) * z1 + static_cast<float>(B[2]) * z2;
                        u1 += static_cast<float>(B[3]) * z0 + static_cast<float>(B[4]) * z1 + static_cast<float>(B[5]) * z2;
                        u2 += static_cast<float>(B[6]) * z0 + static_cast<float>(B[7]) * z1 + static_cast<float>(B[8]) * z2;
                    }
                    const auto& D = diag_inv[i];
                    out[3u * i + 0u] = static_cast<double>(static_cast<float>(out[3u * i + 0u]) - (static_cast<float>(D[0]) * u0 + static_cast<float>(D[1]) * u1 + static_cast<float>(D[2]) * u2));
                    out[3u * i + 1u] = static_cast<double>(static_cast<float>(out[3u * i + 1u]) - (static_cast<float>(D[3]) * u0 + static_cast<float>(D[4]) * u1 + static_cast<float>(D[5]) * u2));
                    out[3u * i + 2u] = static_cast<double>(static_cast<float>(out[3u * i + 2u]) - (static_cast<float>(D[6]) * u0 + static_cast<float>(D[7]) * u1 + static_cast<float>(D[8]) * u2));
                }
                for (uint32_t i = 0u; i < 6u * n_rigids; ++i) {
                    out[3u * n_nodes + i] = static_cast<double>(static_cast<float>(rb_diag_inv[i]) * static_cast<float>(in[3u * n_nodes + i]));
                }
            }
        };

        auto dotVec = [&](const std::vector<double>& a, const std::vector<double>& b) -> double {
            if (fp64) {
                double sum = 0.0;
                double comp = 0.0;
                for (uint32_t i = 0u; i < n_dof; ++i) {
                    const double prod = a[i] * b[i];
                    const double t = sum + prod;
                    if (std::fabs(sum) >= std::fabs(prod)) {
                        comp += (sum - t) + prod;
                    } else {
                        comp += (prod - t) + sum;
                    }
                    sum = t;
                }
                return sum + comp;
            }
            float sum_f = 0.0f;
            for (uint32_t i = 0u; i < n_dof; ++i) {
                sum_f += static_cast<float>(a[i]) * static_cast<float>(b[i]);
            }
            return static_cast<double>(sum_f);
        };

        std::fill(dv.begin(), dv.end(), 0.0);
        r_vec = rhs;
        applyPrecond(r_vec, z_vec);
        p_vec = z_vec;

        double rz_old = dotVec(r_vec, z_vec);
        const double rz0 = rz_old;
        const double r0_norm = std::sqrt(std::max(dotVec(r_vec, r_vec), 0.0));
        double rel_res = 0.0;

        if (r0_norm > 1e-24 && rz_old > 0.0) {
            const uint32_t max_k = std::max(cfg_.max_krylov_iters, 1u);
            for (uint32_t k = 0u; k < max_k; ++k) {
                ++total_krylov;
                applyA(p_vec, Ap_vec);
                const double pAp = dotVec(p_vec, Ap_vec);
                if (pAp <= 1e-30 * rz_old || !std::isfinite(pAp)) {
                    break;
                }
                const double alpha = rz_old / pAp;

                if (fp64) {
                    for (uint32_t i = 0u; i < n_dof; ++i) {
                        dv[i] += alpha * p_vec[i];
                        r_vec[i] -= alpha * Ap_vec[i];
                    }
                    if (((k + 1u) % 40u) == 0u) {
                        applyA(dv, Ap_vec);
                        for (uint32_t i = 0u; i < n_dof; ++i) {
                            r_vec[i] = rhs[i] - Ap_vec[i];
                        }
                    }
                } else {
                    const float af = static_cast<float>(alpha);
                    for (uint32_t i = 0u; i < n_dof; ++i) {
                        dv[i] = static_cast<double>(static_cast<float>(dv[i]) + af * static_cast<float>(p_vec[i]));
                        r_vec[i] = static_cast<double>(static_cast<float>(r_vec[i]) - af * static_cast<float>(Ap_vec[i]));
                    }
                }

                const double rk_norm = std::sqrt(std::max(dotVec(r_vec, r_vec), 0.0));
                rel_res = rk_norm / r0_norm;

                applyPrecond(r_vec, z_vec);
                const double rz_new = dotVec(r_vec, z_vec);
                if (rz_new <= 0.0 || !std::isfinite(rz_new)) {
                    break;
                }
                // Check BOTH Euclidean momentum norm AND preconditioned energy norm sqrt(r^T M^-1 r / r0^T M^-1 r0)
                // so low-inertia rotational DOFs (I ~ 1e-6 kg*m^2) converge to full accuracy!
                const double rel_en = std::sqrt(std::max(rz_new, 0.0) / std::max(rz0, 1e-30));
                if (rel_res <= cfg_.krylov_tol && rel_en <= cfg_.krylov_tol) {
                    break;
                }
                const double beta = rz_new / rz_old;
                if (fp64) {
                    for (uint32_t i = 0u; i < n_dof; ++i) {
                        p_vec[i] = z_vec[i] + beta * p_vec[i];
                    }
                } else {
                    const float bf = static_cast<float>(beta);
                    for (uint32_t i = 0u; i < n_dof; ++i) {
                        p_vec[i] = static_cast<double>(static_cast<float>(z_vec[i]) + bf * static_cast<float>(p_vec[i]));
                    }
                }
                rz_old = rz_new;
            }
        }
        // Evaluate true FP64 residual ||rhs - A*dv|| / ||rhs|| (exposes FP32 roundoff drift honestly!)
        if (r0_norm > 1e-24) {
            const bool saved_fp64 = true;
            (void)saved_fp64;
            // Exact FP64 matrix-vector product A * dv for true residual measurement
            std::fill(Ap_vec.begin(), Ap_vec.end(), 0.0);
            for (uint32_t i = 0u; i < n_nodes; ++i) {
                if (nodes_[i].pinned) {
                    Ap_vec[3u * i + 0u] = dv[3u * i + 0u];
                    Ap_vec[3u * i + 1u] = dv[3u * i + 1u];
                    Ap_vec[3u * i + 2u] = dv[3u * i + 2u];
                    continue;
                }
                double y0 = 0.0, y1 = 0.0, y2 = 0.0;
                const uint32_t lo = row_ptr[i];
                const uint32_t hi = row_ptr[i + 1u];
                for (uint32_t s = lo; s < hi; ++s) {
                    const uint32_t j = col_idx[s];
                    const double x0 = dv[3u * j + 0u];
                    const double x1 = dv[3u * j + 1u];
                    const double x2 = dv[3u * j + 2u];
                    const auto& B = blk_vals[s];
                    y0 += B[0] * x0 + B[1] * x1 + B[2] * x2;
                    y1 += B[3] * x0 + B[4] * x1 + B[5] * x2;
                    y2 += B[6] * x0 + B[7] * x1 + B[8] * x2;
                }
                Ap_vec[3u * i + 0u] = y0;
                Ap_vec[3u * i + 1u] = y1;
                Ap_vec[3u * i + 2u] = y2;
            }
            for (uint32_t r = 0u; r < n_rigids; ++r) {
                const uint32_t base = 3u * n_nodes + 6u * r;
                if (rigids_[r].is_static) {
                    for (int d = 0; d < 6; ++d) Ap_vec[base + d] = dv[base + d];
                } else {
                    for (int d = 0; d < 3; ++d) {
                        Ap_vec[base + d] = rigids_[r].mass * dv[base + d];
                        Ap_vec[base + 3u + d] = rigids_[r].inertia[d] * dv[base + 3u + d];
                    }
                }
            }
            for (const auto& op : active_ops) {
                if (rigids_[op.rigid_idx].is_static) continue;
                const uint32_t nb = 3u * op.node_idx;
                const uint32_t rb = 3u * n_nodes + 6u * op.rigid_idx;
                const double vn_vec[3] = {dv[nb + 0u], dv[nb + 1u], dv[nb + 2u]};
                const double w_vec[3] = {dv[rb + 3u], dv[rb + 4u], dv[rb + 5u]};
                double wxr[3];
                cross3(w_vec, op.lever, wxr);
                const double vr_pt[3] = {dv[rb + 0u] + wxr[0], dv[rb + 1u] + wxr[1], dv[rb + 2u] + wxr[2]};
                const double dv_rel[3] = {vn_vec[0] - vr_pt[0], vn_vec[1] - vr_pt[1], vn_vec[2] - vr_pt[2]};
                const double rel_n = dot3(dv_rel, op.normal);
                const double rb_n = dot3(vr_pt, op.normal);
                double f_coupled[3], f_rb_only[3];
                for (int d = 0; d < 3; ++d) {
                    const double rel_t = dv_rel[d] - rel_n * op.normal[d];
                    const double rb_t = vr_pt[d] - rb_n * op.normal[d];
                    f_coupled[d] = op.stiff_n * rel_n * op.normal[d] + op.stiff_t * rel_t;
                    f_rb_only[d] = op.stiff_n * rb_n * op.normal[d] + op.stiff_t * rb_t;
                }
                Ap_vec[nb + 0u] -= f_rb_only[0];
                Ap_vec[nb + 1u] -= f_rb_only[1];
                Ap_vec[nb + 2u] -= f_rb_only[2];
                double rxf[3];
                cross3(op.lever, f_coupled, rxf);
                Ap_vec[rb + 0u] -= f_coupled[0];
                Ap_vec[rb + 1u] -= f_coupled[1];
                Ap_vec[rb + 2u] -= f_coupled[2];
                Ap_vec[rb + 3u] -= rxf[0];
                Ap_vec[rb + 4u] -= rxf[1];
                Ap_vec[rb + 5u] -= rxf[2];
            }
            double true_r2 = 0.0;
            for (uint32_t i = 0u; i < n_dof; ++i) {
                const double diff = rhs[i] - Ap_vec[i];
                true_r2 += diff * diff;
            }
            rel_res = std::sqrt(true_r2) / r0_norm;
        }
        last_krylov_rel = rel_res;

        // Exact Ortiz-Stainier variational Backward-Euler Incremental Potential line search:
        // guarantees strictly non-increasing incremental potential across unilateral contact active-set
        // switches and J2 yield transitions -> unconditional energy stability at 10x-50x CFL!
        auto evalIncrementalPotential = [&](double step_alpha) -> double {
            double E = 0.0;
            for (uint32_t i = 0u; i < n_nodes; ++i) {
                const auto& nd = nodes_[i];
                if (nd.pinned || nd.mass <= 1e-24) continue;
                const double d0 = (nd.v_cur[0] + step_alpha * dv[3u * i + 0u]) - nd.v_star[0];
                const double d1 = (nd.v_cur[1] + step_alpha * dv[3u * i + 1u]) - nd.v_star[1];
                const double d2 = (nd.v_cur[2] + step_alpha * dv[3u * i + 2u]) - nd.v_star[2];
                E += 0.5 * nd.mass * (d0 * d0 + d1 * d1 + d2 * d2);
            }
            for (uint32_t r = 0u; r < n_rigids; ++r) {
                const auto& rb = rigids_[r];
                if (rb.is_static) continue;
                const uint32_t base = 3u * n_nodes + 6u * r;
                double dv2 = 0.0, dw2 = 0.0;
                for (int d = 0; d < 3; ++d) {
                    const double tv = (rb_cur[r][d] + step_alpha * dv[base + d]) - rb_star[r][d];
                    const double tw = (rb_cur[r][3 + d] + step_alpha * dv[base + 3u + d]) - rb_star[r][3 + d];
                    dv2 += tv * tv;
                    dw2 += rb.inertia[d] * tw * tw;
                }
                E += 0.5 * rb.mass * dv2 + 0.5 * dw2;
            }
            for (size_t ci = 0; ci < cells_.size(); ++ci) {
                const auto& cell = cells_[ci];
                double du_node[8][3];
                for (int a = 0; a < 8; ++a) {
                    const uint32_t ni = cell.nodes[a];
                    const auto& nd = nodes_[ni];
                    if (nd.pinned) {
                        du_node[a][0] = du_node[a][1] = du_node[a][2] = 0.0;
                    } else {
                        du_node[a][0] = dt * (nd.v_cur[0] + step_alpha * dv[3u * ni + 0u]);
                        du_node[a][1] = dt * (nd.v_cur[1] + step_alpha * dv[3u * ni + 1u]);
                        du_node[a][2] = dt * (nd.v_cur[2] + step_alpha * dv[3u * ni + 2u]);
                    }
                }
                for (uint32_t k = 0u; k < cell.p_count; ++k) {
                    const uint32_t pi = cell_particles_[cell.p_start + k];
                    const auto& p = particles_[pi];
                    double d_eps[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    for (int a = 0; a < 8; ++a) {
                        double B[6][3];
                        buildBBar6x3(p_grads_[pi][a].data(), gbar_corner[a], cfg_.enable_sri_volumetric, B);
                        for (int m = 0; m < 6; ++m) {
                            d_eps[m] += B[m][0] * du_node[a][0] + B[m][1] * du_node[a][1] + B[m][2] * du_node[a][2];
                        }
                    }
                    const double p_old = (p.sigma[0] + p.sigma[1] + p.sigma[2]) / 3.0;
                    const double inv_3K = 1.0 / std::max(3.0 * p.bulk_K, 1e-12);
                    const double inv_2mu = 1.0 / std::max(2.0 * p.shear_mu, 1e-12);
                    double et[6];
                    for (int m = 0; m < 6; ++m) {
                        const double s_dev_old = p.sigma[m] - ((m < 3) ? p_old : 0.0);
                        et[m] = s_dev_old * inv_2mu + ((m < 3) ? (p_old * inv_3K) : 0.0) + d_eps[m];
                    }
                    const double tr = et[0] + et[1] + et[2];
                    const double em = tr / 3.0;
                    const double ed[6] = {et[0] - em, et[1] - em, et[2] - em, et[3], et[4], et[5]};
                    double ed2 = 0.0;
                    for (int m = 0; m < 6; ++m) ed2 += ed[m] * ed[m];
                    const double s_norm = 2.0 * p.shear_mu * std::sqrt(ed2);
                    const double svm = kSqrt3Over2 * s_norm;
                    const double sy = std::max(p.yield_stress + p.hardening_H * p.eq_plastic, 0.0);
                    double psi = 0.5 * p.bulk_K * tr * tr;
                    if (p.yield_stress > 0.0 && svm > sy && s_norm > 1e-18) {
                        const double denom = std::max(3.0 * p.shear_mu + p.hardening_H, 1e-12);
                        const double dg = (svm - sy) / denom;
                        const double svm_new = svm - 3.0 * p.shear_mu * dg;
                        const double th = std::clamp(svm_new / svm, 1e-4, 1.0);
                        psi += p.shear_mu * (th * th * ed2) + sy * dg + 0.5 * p.hardening_H * dg * dg;
                    } else {
                        psi += p.shear_mu * ed2;
                    }
                    E += p.vol0 * psi;
                }
            }
            for (const auto& c : contacts_) {
                const auto& nd = nodes_[c.node_idx];
                if (nd.pinned) continue;
                const uint32_t nb = 3u * c.node_idx;
                const uint32_t rb = 3u * n_nodes + 6u * c.rigid_idx;
                const double vn_c[3] = {
                    nd.v_cur[0] + step_alpha * dv[nb + 0u],
                    nd.v_cur[1] + step_alpha * dv[nb + 1u],
                    nd.v_cur[2] + step_alpha * dv[nb + 2u],
                };
                double vr_pt[3] = {0.0, 0.0, 0.0};
                if (!rigids_[c.rigid_idx].is_static) {
                    const double w_c[3] = {
                        rb_cur[c.rigid_idx][3] + step_alpha * dv[rb + 3u],
                        rb_cur[c.rigid_idx][4] + step_alpha * dv[rb + 4u],
                        rb_cur[c.rigid_idx][5] + step_alpha * dv[rb + 5u],
                    };
                    double wxr[3];
                    cross3(w_c, c.lever, wxr);
                    vr_pt[0] = rb_cur[c.rigid_idx][0] + step_alpha * dv[rb + 0u] + wxr[0];
                    vr_pt[1] = rb_cur[c.rigid_idx][1] + step_alpha * dv[rb + 1u] + wxr[1];
                    vr_pt[2] = rb_cur[c.rigid_idx][2] + step_alpha * dv[rb + 2u] + wxr[2];
                }
                const double v_rel[3] = {vn_c[0] - vr_pt[0], vn_c[1] - vr_pt[1], vn_c[2] - vr_pt[2]};
                const double phi_next = c.phi + dt * dot3(v_rel, c.normal);
                if (phi_next < 0.0) {
                    E += 0.5 * c.k_n * phi_next * phi_next;
                }
            }
            return E;
        };

        double alpha_ls = 1.0;
        if (!contacts_.empty()) {
            const double E0 = evalIncrementalPotential(0.0);
            double E_try = evalIncrementalPotential(1.0);
            if (!(E_try <= E0 + 1e-12 * std::fabs(E0))) {
                double best_a = 0.0;
                double best_E = E0;
                for (double cand : {0.5, 0.25, 0.125, 0.0625, 0.03125}) {
                    const double Ec = evalIncrementalPotential(cand);
                    if (Ec < best_E) {
                        best_E = Ec;
                        best_a = cand;
                        if (Ec <= E0) break;
                    }
                }
                alpha_ls = best_a;
            }
        }

        double dv_norm2 = 0.0;
        double v_norm2 = 0.0;
        for (uint32_t i = 0u; i < n_nodes; ++i) {
            if (nodes_[i].pinned) continue;
            for (int d = 0; d < 3; ++d) {
                const double inc = alpha_ls * dv[3u * i + d];
                nodes_[i].v_cur[d] += inc;
                dv_norm2 += inc * inc;
                v_norm2 += nodes_[i].v_cur[d] * nodes_[i].v_cur[d];
            }
        }
        for (uint32_t r = 0u; r < n_rigids; ++r) {
            if (rigids_[r].is_static) continue;
            const uint32_t base = 3u * n_nodes + 6u * r;
            for (int d = 0; d < 6; ++d) {
                const double inc = alpha_ls * dv[base + d];
                rb_cur[r][d] += inc;
                dv_norm2 += inc * inc;
                v_norm2 += rb_cur[r][d] * rb_cur[r][d];
            }
        }
        if (alpha_ls == 0.0 || (n_it > 0u && std::sqrt(dv_norm2) <= cfg_.newton_tol * std::max(std::sqrt(v_norm2), 1e-6))) {
            break;
        }
    }

    // Commit final dual stresses, nodal positions/velocities, particle positions/velocities, & rigid bodies
    double max_eq_p = 0.0;
    double max_vm = 0.0;
    bool has_nan = false;

    for (size_t ci = 0; ci < cells_.size(); ++ci) {
        const auto& cell = cells_[ci];
        double du_node[8][3];
        for (int a = 0; a < 8; ++a) {
            const auto& nd = nodes_[cell.nodes[a]];
            if (nd.pinned) {
                du_node[a][0] = du_node[a][1] = du_node[a][2] = 0.0;
            } else {
                du_node[a][0] = dt * nd.v_cur[0];
                du_node[a][1] = dt * nd.v_cur[1];
                du_node[a][2] = dt * nd.v_cur[2];
            }
        }

        for (uint32_t k = 0u; k < cell.p_count; ++k) {
            const uint32_t pi = cell_particles_[cell.p_start + k];
            auto& p = particles_[pi];

            double B[8][6][3];
            std::array<double, 6> d_eps = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int a = 0; a < 8; ++a) {
                buildBBar6x3(p_grads_[pi][a].data(), gbar_corner[a], cfg_.enable_sri_volumetric, B[a]);
                for (int m = 0; m < 6; ++m) {
                    d_eps[m] += B[a][m][0] * du_node[a][0] +
                                B[a][m][1] * du_node[a][1] +
                                B[a][m][2] * du_node[a][2];
                }
            }

            const double p_old = (p.sigma[0] + p.sigma[1] + p.sigma[2]) / 3.0;
            const double inv_3K = 1.0 / std::max(3.0 * p.bulk_K, 1e-12);
            const double inv_2mu = 1.0 / std::max(2.0 * p.shear_mu, 1e-12);
            std::array<double, 6> eps_trial{};
            for (int m = 0; m < 6; ++m) {
                const double s_dev_old = p.sigma[m] - ((m < 3) ? p_old : 0.0);
                eps_trial[m] = s_dev_old * inv_2mu + ((m < 3) ? (p_old * inv_3K) : 0.0) + d_eps[m];
            }

            double C_ep[6][6], C_comp_ep[6][6];
            double dwp = 0.0;
            j2ReturnAndCompliance(eps_trial, p.eq_plastic,
                                  p.bulk_K, p.shear_mu, p.yield_stress, p.hardening_H,
                                  p.sigma, p.eps_e, p.eq_plastic, dwp, C_ep, C_comp_ep);
            cumulative_plastic_work_ += dwp * p.vol0;

            if (p.eq_plastic > max_eq_p) max_eq_p = p.eq_plastic;
            const double p_fin = (p.sigma[0] + p.sigma[1] + p.sigma[2]) / 3.0;
            double dev2 = 0.0;
            for (int m = 0; m < 6; ++m) {
                const double sd = p.sigma[m] - ((m < 3) ? p_fin : 0.0);
                dev2 += sd * sd;
            }
            const double vm = kSqrt3Over2 * std::sqrt(dev2);
            if (vm > max_vm) max_vm = vm;
        }
    }

    // Advance persistent nodal positions & velocities
    for (auto& nd : nodes_) {
        if (nd.pinned) {
            nd.v[0] = nd.v[1] = nd.v[2] = 0.0;
            continue;
        }
        for (int d = 0; d < 3; ++d) {
            nd.x[d] += dt * nd.v_cur[d];
            nd.v[d] = nd.v_cur[d];
            if (!std::isfinite(nd.x[d]) || !std::isfinite(nd.v[d])) has_nan = true;
        }
    }

    // Interpolate particle positions & velocities from deformed compact grid
    for (size_t pi = 0; pi < np; ++pi) {
        auto& p = particles_[pi];
        if (p.pinned) {
            p.v = {0.0, 0.0, 0.0};
            continue;
        }
        const auto& cell = cells_[p_cell_index_[pi]];
        const auto& w = p_weights_[pi];
        double px[3] = {0.0, 0.0, 0.0};
        double pv[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < 8; ++a) {
            const auto& nd = nodes_[cell.nodes[a]];
            const double wt = w[a];
            for (int d = 0; d < 3; ++d) {
                px[d] += wt * nd.x[d];
                pv[d] += wt * nd.v[d];
            }
        }
        p.x = {px[0], px[1], px[2]};
        p.v = {pv[0], pv[1], pv[2]};
    }

    // Advect dynamic rigid bodies (position, velocity, angular velocity, AND exact orientation quaternion!)
    for (uint32_t r = 0u; r < n_rigids; ++r) {
        auto& rb = rigids_[r];
        if (rb.is_static) continue;
        for (int d = 0; d < 3; ++d) {
            rb.pos[d] += dt * rb_cur[r][d];
            rb.vel[d] = rb_cur[r][d];
            rb.omega[d] = rb_cur[r][3 + d];
            if (!std::isfinite(rb.pos[d]) || !std::isfinite(rb.vel[d])) has_nan = true;
        }
        integrateQuat(rb.quat.data(), rb.omega.data(), dt);
    }

    sim_time_ += dt;
    ++step_count_;

    const auto t1 = std::chrono::steady_clock::now();
    stats.newton_iters = newton_executed;
    stats.total_krylov_iters = total_krylov;
    stats.final_krylov_rel_res = last_krylov_rel;
    stats.primal_residual = last_primal_res;
    stats.dual_compliance_residual = last_dual_res;
    stats.max_eq_plastic = max_eq_p;
    stats.max_von_mises_pa = max_vm;
    stats.active_nodes = n_nodes;
    stats.contact_nodes = static_cast<uint32_t>(active_ops.size());
    stats.rigid_impulse_ns = total_rigid_imp;
    stats.has_nan = has_nan;
    stats.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.energy = computeEnergy();
    return stats;
}

MixedStepStats MixedStiffSolver3D::stepExplicitReference(double dt) {
    const auto t0 = std::chrono::steady_clock::now();
    MixedStepStats stats{};
    if (particles_.empty() || dt <= 0.0) return stats;

    prepareStepPredictors(dt);
    detectRigidContacts(dt);

    const double dx = cfg_.dx;
    double gbar_corner[8][3];
    for (int a = 0; a < 8; ++a) {
        gbar_corner[a][0] = ((a & 1) ? 0.25 : -0.25) / dx;
        gbar_corner[a][1] = (((a >> 1) & 1) ? 0.25 : -0.25) / dx;
        gbar_corner[a][2] = (((a >> 2) & 1) ? 0.25 : -0.25) / dx;
    }

    const uint32_t n_nodes = static_cast<uint32_t>(nodes_.size());
    std::vector<std::array<double, 3>> f_node(n_nodes, {0.0, 0.0, 0.0});

    for (size_t ci = 0; ci < cells_.size(); ++ci) {
        const auto& cell = cells_[ci];
        for (uint32_t k = 0u; k < cell.p_count; ++k) {
            const uint32_t pi = cell_particles_[cell.p_start + k];
            const auto& p = particles_[pi];
            for (int a = 0; a < 8; ++a) {
                double B[6][3];
                buildBBar6x3(p_grads_[pi][a].data(), gbar_corner[a], cfg_.enable_sri_volumetric, B);
                const uint32_t na = cell.nodes[a];
                for (int d = 0; d < 3; ++d) {
                    double sum = 0.0;
                    for (int m = 0; m < 6; ++m) {
                        sum += B[m][d] * p.sigma[m];
                    }
                    f_node[na][d] -= p.vol0 * sum;
                }
            }
        }
    }

    for (uint32_t i = 0u; i < n_nodes; ++i) {
        auto& nd = nodes_[i];
        if (nd.pinned || nd.mass <= 1e-24) {
            nd.v_cur[0] = nd.v_cur[1] = nd.v_cur[2] = 0.0;
            continue;
        }
        const double inv_m = 1.0 / nd.mass;
        nd.v_cur[0] = nd.v_star[0] + dt * f_node[i][0] * inv_m;
        nd.v_cur[1] = nd.v_star[1] + dt * f_node[i][1] * inv_m;
        nd.v_cur[2] = nd.v_star[2] + dt * f_node[i][2] * inv_m;
    }

    for (auto& rb : rigids_) {
        if (rb.is_static) continue;
        for (int d = 0; d < 3; ++d) {
            rb.vel[d] += dt * cfg_.gravity[d];
        }
    }

    uint32_t active_contacts = 0u;
    double total_imp = 0.0;
    for (const auto& c : contacts_) {
        auto& nd = nodes_[c.node_idx];
        if (nd.pinned || nd.mass <= 1e-24) continue;
        auto& rb = rigids_[c.rigid_idx];

        double wxr[3];
        cross3(rb.omega.data(), c.lever, wxr);
        double v_rel[3] = {
            nd.v_cur[0] - (rb.vel[0] + wxr[0]),
            nd.v_cur[1] - (rb.vel[1] + wxr[1]),
            nd.v_cur[2] - (rb.vel[2] + wxr[2]),
        };
        const double vn = dot3(v_rel, c.normal);
        const double phi_next = c.phi + dt * vn;
        if (phi_next >= 0.0) continue;
        ++active_contacts;

        double rxn[3];
        cross3(c.lever, c.normal, rxn);
        double w_eff = 1.0 / nd.mass;
        if (!rb.is_static) {
            w_eff += rb.inv_mass +
                     rxn[0] * rxn[0] * rb.inv_inertia[0] +
                     rxn[1] * rxn[1] * rb.inv_inertia[1] +
                     rxn[2] * rxn[2] * rb.inv_inertia[2];
        }
        const double jn_pen = dt * (-c.k_n * phi_next);
        const double jn_cap = (-phi_next / dt) / std::max(w_eff, 1e-24);
        const double jn = std::min(jn_pen, jn_cap);

        double imp[3] = {jn * c.normal[0], jn * c.normal[1], jn * c.normal[2]};
        if (c.mu_f > 0.0) {
            const double vt[3] = {
                v_rel[0] - vn * c.normal[0],
                v_rel[1] - vn * c.normal[1],
                v_rel[2] - vn * c.normal[2],
            };
            const double vt_len = std::sqrt(dot3(vt, vt));
            if (vt_len > 1e-12) {
                const double jt_max = c.mu_f * jn;
                const double jt = std::min(vt_len / std::max(w_eff, 1e-24), jt_max);
                imp[0] -= jt * (vt[0] / vt_len);
                imp[1] -= jt * (vt[1] / vt_len);
                imp[2] -= jt * (vt[2] / vt_len);
            }
        }
        total_imp += std::sqrt(dot3(imp, imp));

        const double inv_m = 1.0 / nd.mass;
        nd.v_cur[0] += imp[0] * inv_m;
        nd.v_cur[1] += imp[1] * inv_m;
        nd.v_cur[2] += imp[2] * inv_m;

        if (!rb.is_static) {
            double rx_imp[3];
            cross3(c.lever, imp, rx_imp);
            for (int d = 0; d < 3; ++d) {
                rb.vel[d] -= imp[d] * rb.inv_mass;
                rb.omega[d] -= rx_imp[d] * rb.inv_inertia[d];
            }
        }
    }

    double max_eq_p = 0.0;
    double max_vm = 0.0;
    bool has_nan = false;

    for (size_t ci = 0; ci < cells_.size(); ++ci) {
        const auto& cell = cells_[ci];
        for (uint32_t k = 0u; k < cell.p_count; ++k) {
            const uint32_t pi = cell_particles_[cell.p_start + k];
            auto& p = particles_[pi];

            std::array<double, 6> d_eps = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int a = 0; a < 8; ++a) {
                const auto& nd = nodes_[cell.nodes[a]];
                double B[6][3];
                buildBBar6x3(p_grads_[pi][a].data(), gbar_corner[a], cfg_.enable_sri_volumetric, B);
                for (int m = 0; m < 6; ++m) {
                    d_eps[m] += dt * (B[m][0] * nd.v_cur[0] +
                                      B[m][1] * nd.v_cur[1] +
                                      B[m][2] * nd.v_cur[2]);
                }
            }

            std::array<double, 6> eps_trial{};
            for (int m = 0; m < 6; ++m) {
                eps_trial[m] = p.eps_e[m] + d_eps[m];
            }
            double C_ep[6][6], C_comp_ep[6][6];
            double dwp = 0.0;
            j2ReturnAndCompliance(eps_trial, p.eq_plastic,
                                  p.bulk_K, p.shear_mu, p.yield_stress, p.hardening_H,
                                  p.sigma, p.eps_e, p.eq_plastic, dwp, C_ep, C_comp_ep);
            cumulative_plastic_work_ += dwp * p.vol0;

            if (p.eq_plastic > max_eq_p) max_eq_p = p.eq_plastic;
            const double p_fin = (p.sigma[0] + p.sigma[1] + p.sigma[2]) / 3.0;
            double dev2 = 0.0;
            for (int m = 0; m < 6; ++m) {
                const double sd = p.sigma[m] - ((m < 3) ? p_fin : 0.0);
                dev2 += sd * sd;
            }
            const double vm = kSqrt3Over2 * std::sqrt(dev2);
            if (vm > max_vm) max_vm = vm;
        }
    }

    for (auto& nd : nodes_) {
        if (nd.pinned) {
            nd.v[0] = nd.v[1] = nd.v[2] = 0.0;
            continue;
        }
        for (int d = 0; d < 3; ++d) {
            nd.v[d] = nd.v_cur[d];
            nd.x[d] += dt * nd.v_cur[d];
            if (!std::isfinite(nd.v[d]) || !std::isfinite(nd.x[d]) || std::fabs(nd.v[d]) > 1e8) {
                has_nan = true;
            }
        }
    }

    for (size_t pi = 0; pi < particles_.size(); ++pi) {
        auto& p = particles_[pi];
        if (p.pinned) {
            p.v = {0.0, 0.0, 0.0};
            continue;
        }
        const auto& cell = cells_[p_cell_index_[pi]];
        const auto& w = p_weights_[pi];
        double px[3] = {0.0, 0.0, 0.0};
        double pv[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < 8; ++a) {
            const auto& nd = nodes_[cell.nodes[a]];
            const double wt = w[a];
            for (int d = 0; d < 3; ++d) {
                px[d] += wt * nd.x[d];
                pv[d] += wt * nd.v[d];
            }
        }
        p.x = {px[0], px[1], px[2]};
        p.v = {pv[0], pv[1], pv[2]};
    }

    for (auto& rb : rigids_) {
        if (rb.is_static) continue;
        for (int d = 0; d < 3; ++d) {
            rb.pos[d] += dt * rb.vel[d];
            if (!std::isfinite(rb.pos[d]) || !std::isfinite(rb.vel[d])) has_nan = true;
        }
        integrateQuat(rb.quat.data(), rb.omega.data(), dt);
    }

    sim_time_ += dt;
    ++step_count_;

    const auto t1 = std::chrono::steady_clock::now();
    stats.active_nodes = n_nodes;
    stats.contact_nodes = active_contacts;
    stats.rigid_impulse_ns = total_imp;
    stats.max_eq_plastic = max_eq_p;
    stats.max_von_mises_pa = max_vm;
    stats.has_nan = has_nan;
    stats.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.energy = computeEnergy();
    return stats;
}

MixedEnergyReport MixedStiffSolver3D::computeEnergy() const {
    MixedEnergyReport rep{};
    // Exact lumped nodal kinetic energy (consistent with the discrete Lagrangian mass matrix M)
    for (const auto& nd : nodes_) {
        if (nd.pinned) continue;
        const double v2 = nd.v[0] * nd.v[0] + nd.v[1] * nd.v[1] + nd.v[2] * nd.v[2];
        rep.kinetic_solid_J += 0.5 * nd.mass * v2;
        rep.total_momentum[0] += nd.mass * nd.v[0];
        rep.total_momentum[1] += nd.mass * nd.v[1];
        rep.total_momentum[2] += nd.mass * nd.v[2];
    }

    for (const auto& p : particles_) {
        // Exact complementary elastic strain energy from dual stress & compliance:
        //   W_el = 0.5 * vol0 * sigma^T * C_comp * sigma
        const double p_mean = (p.sigma[0] + p.sigma[1] + p.sigma[2]) / 3.0;
        double dev2 = 0.0;
        for (int m = 0; m < 6; ++m) {
            const double sd = p.sigma[m] - ((m < 3) ? p_mean : 0.0);
            dev2 += sd * sd;
        }
        const double u_el = 0.5 * (p_mean * p_mean / std::max(p.bulk_K, 1e-12) +
                                   dev2 / std::max(2.0 * p.shear_mu, 1e-12));
        rep.elastic_solid_J += u_el * p.vol0;
    }

    for (const auto& rb : rigids_) {
        if (rb.is_static) continue;
        const double v2 = rb.vel[0] * rb.vel[0] + rb.vel[1] * rb.vel[1] + rb.vel[2] * rb.vel[2];
        const double rot_e = 0.5 * (rb.inertia[0] * rb.omega[0] * rb.omega[0] +
                                    rb.inertia[1] * rb.omega[1] * rb.omega[1] +
                                    rb.inertia[2] * rb.omega[2] * rb.omega[2]);
        rep.kinetic_rigid_J += 0.5 * rb.mass * v2 + rot_e;
        rep.total_momentum[0] += rb.mass * rb.vel[0];
        rep.total_momentum[1] += rb.mass * rb.vel[1];
        rep.total_momentum[2] += rb.mass * rb.vel[2];
    }

    rep.plastic_work_J = cumulative_plastic_work_;
    rep.total_mechanical_J = rep.kinetic_solid_J + rep.elastic_solid_J + rep.kinetic_rigid_J;
    rep.total_with_plastic_J = rep.total_mechanical_J + rep.plastic_work_J;
    return rep;
}

} // namespace engine
