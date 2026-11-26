#include "engine/anvil_acoustics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace engine::audio {

namespace {

using engine::fem3d::ElementFormulation;
using engine::fem3d::HexElement;
using engine::fem3d::HexMaterial;
using engine::fem3d::HexMesh;
using engine::fem3d::MassFormulation;
using engine::fem3d::ModalOptions;
using engine::fem3d::ModalResult;
using engine::fem3d::OrderingMethod;
using engine::fem3d::Vec3d;

// Uniform geometry scale applied to the London-pattern anvil coordinates so mass ~ 140 kg
constexpr double kAnvilScale      = 0.960;
constexpr double kAnvilXHeel      = -0.320 * kAnvilScale;
constexpr double kAnvilXBodyLo    = -0.140 * kAnvilScale;
constexpr double kAnvilXBodyHi    =  0.160 * kAnvilScale;
constexpr double kAnvilXHorn      =  0.460 * kAnvilScale;
constexpr double kAnvilXCenter    =  0.010 * kAnvilScale;
constexpr double kAnvilYFace      =  0.330 * kAnvilScale;
constexpr double kAnvilYHornDrop  =  0.018 * kAnvilScale;

// Deterministic fast splitmix32 hash -> uniform double in [-1.0, +1.0]
inline uint32_t splitmix32(uint32_t& x) noexcept {
    x += 0x9E3779B9u;
    uint32_t z = x;
    z = (z ^ (z >> 16u)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13u)) * 0xC2B2AE35u;
    return z ^ (z >> 16u);
}

inline double nextSignedUnit(uint32_t& state) noexcept {
    const uint32_t r = splitmix32(state);
    constexpr double kScale = 1.0 / 8388608.0; // 2^-23
    const int32_t s24 = static_cast<int32_t>(r >> 8u) - 8388608;
    return static_cast<double>(s24) * kScale;
}

inline float sanitizeFinite(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

// Compute anvil top-surface height y(x) matching buildLondonAnvilMesh()
inline double anvilTopYAtX(double x) noexcept {
    if (x <= kAnvilXBodyHi) {
        return kAnvilYFace;
    }
    const double u_horn = std::clamp((x - kAnvilXBodyHi) / (kAnvilXHorn - kAnvilXBodyHi), 0.0, 1.0);
    return kAnvilYFace - kAnvilYHornDrop * u_horn;
}

// Compute anvil half-width at the top surface along x (for safe micro-jitter clamping)
inline double anvilTopHalfWidthAtX(double x) noexcept {
    const double base_hw = 0.078 * kAnvilScale;
    if (x < kAnvilXBodyLo) {
        const double u_heel = std::clamp((kAnvilXBodyLo - x) / (kAnvilXBodyLo - kAnvilXHeel), 0.0, 1.0);
        return base_hw * (1.0 - 0.12 * u_heel);
    }
    if (x > kAnvilXBodyHi) {
        const double u_horn = std::clamp((x - kAnvilXBodyHi) / (kAnvilXHorn - kAnvilXBodyHi), 0.0, 1.0);
        return base_hw * (1.0 - 0.78 * u_horn);
    }
    return base_hw;
}

} // namespace

// ============================================================================
// 1. 3D London-Pattern ~140 kg Hardened Steel Blacksmith Anvil HexMesh
// ============================================================================

HexMesh ForgingAcoustics::buildLondonAnvilMesh() {
    constexpr uint32_t kNx = 16u;
    constexpr uint32_t kNy = 5u;
    constexpr uint32_t kNz = 3u;

    // Strictly monotonic longitudinal X stations [m] (unscaled, multiplied by kAnvilScale)
    constexpr double kXGrid[kNx + 1u] = {
        -0.320, -0.275, -0.230, -0.185, -0.140, // Heel (ix = 0..3)
        -0.090, -0.040,  0.010,  0.060,  0.110,  0.160, // Body / Face (ix = 4..9)
         0.210,  0.260,  0.310,  0.360,  0.410,  0.460  // Conical Horn (ix = 10..15)
    };

    // Base vertical Y stations [m] (unscaled)
    constexpr double kYBase[kNy + 1u] = {
        0.000, 0.068, 0.135, 0.205, 0.268, 0.330
    };

    // Base half-width Z profile per vertical station [m] (unscaled):
    // wide flared foot -> narrow pinched waist -> wide thick face
    constexpr double kHalfWBase[kNy + 1u] = {
        0.125, 0.088, 0.068, 0.074, 0.078, 0.078
    };

    auto cellActive = [](uint32_t ix, uint32_t iy) noexcept -> bool {
        if (iy == 0u) return (ix >= 3u && ix <= 10u); // Flared foot
        if (iy == 1u) return (ix >= 5u && ix <= 8u);  // Lower waist
        if (iy == 2u) return (ix >= 5u && ix <= 8u);  // Upper waist
        return true;                                   // Chest/face, cantilevered heel & horn (iy = 3, 4)
    };

    auto vertexCoord = [&](uint32_t i, uint32_t j, uint32_t k) noexcept -> Vec3d {
        const double x_raw = kXGrid[i];
        double y_raw = kYBase[j];
        double hw    = kHalfWBase[j];

        // Smooth heel taper on bottom of heel (x < -0.14), keeping top working face flat
        if (x_raw < -0.140) {
            const double u_heel = std::clamp((-0.140 - x_raw) / (-0.140 - (-0.320)), 0.0, 1.0);
            const double y3 = 0.205 + 0.060 * u_heel;
            const double y5 = 0.330;
            if (j == 3u)      y_raw = y3;
            else if (j == 4u) y_raw = 0.5 * (y3 + y5);
            else if (j == 5u) y_raw = y5;
            hw *= (1.0 - 0.12 * u_heel);
        }

        // Smooth conical horn taper (x > +0.16)
        if (x_raw > 0.160) {
            const double u_horn = std::clamp((x_raw - 0.160) / (0.460 - 0.160), 0.0, 1.0);
            const double y3 = 0.205 + 0.075 * u_horn;
            const double y5 = 0.330 - 0.018 * u_horn;
            if (j == 3u)      y_raw = y3;
            else if (j == 4u) y_raw = 0.5 * (y3 + y5);
            else if (j == 5u) y_raw = y5;
            hw *= (1.0 - 0.78 * u_horn);
        }

        const double z_frac = 2.0 * (static_cast<double>(k) / static_cast<double>(kNz)) - 1.0;
        const double z_raw  = hw * z_frac;

        return {x_raw * kAnvilScale, y_raw * kAnvilScale, z_raw * kAnvilScale};
    };

    constexpr uint32_t kInvalidNode = std::numeric_limits<uint32_t>::max();
    const uint32_t stride_j = (kNz + 1u);
    const uint32_t stride_i = (kNy + 1u) * stride_j;
    std::vector<uint32_t> grid_to_node((kNx + 1u) * stride_i, kInvalidNode);

    HexMesh mesh;
    mesh.nodes.reserve(400u);
    mesh.elements.reserve(200u);

    auto getOrCreateNode = [&](uint32_t i, uint32_t j, uint32_t k) -> uint32_t {
        const uint32_t flat = i * stride_i + j * stride_j + k;
        uint32_t& id = grid_to_node[flat];
        if (id == kInvalidNode) {
            id = static_cast<uint32_t>(mesh.nodes.size());
            mesh.nodes.push_back(vertexCoord(i, j, k));
        }
        return id;
    };

    // Forged hardened tool-steel anvil material (spatially varying stump-contact damping at foot)
    HexMaterial face_steel;
    face_steel.E     = 212.0e9; // Hardened high-carbon steel working face & horn
    face_steel.nu    = 0.29;
    face_steel.rho   = 7850.0;
    face_steel.q_inv = 2.2e-4;  // High-Q ringing steel

    HexMaterial body_steel = face_steel;
    body_steel.E     = 208.0e9;
    body_steel.q_inv = 4.0e-4;

    HexMaterial foot_steel = face_steel;
    foot_steel.E     = 205.0e9;
    foot_steel.q_inv = 1.6e-3;  // Oak stump contact friction damps foot-flexing modes naturally

    for (uint32_t ix = 0u; ix < kNx; ++ix) {
        for (uint32_t iy = 0u; iy < kNy; ++iy) {
            if (!cellActive(ix, iy)) continue;
            for (uint32_t iz = 0u; iz < kNz; ++iz) {
                HexElement el{};
                // Right-handed 8-node hex ordering: xi=+X, eta=+Y, zeta=+Z
                el.nodes[0] = getOrCreateNode(ix,      iy,      iz);
                el.nodes[1] = getOrCreateNode(ix + 1u, iy,      iz);
                el.nodes[2] = getOrCreateNode(ix + 1u, iy + 1u, iz);
                el.nodes[3] = getOrCreateNode(ix,      iy + 1u, iz);
                el.nodes[4] = getOrCreateNode(ix,      iy,      iz + 1u);
                el.nodes[5] = getOrCreateNode(ix + 1u, iy,      iz + 1u);
                el.nodes[6] = getOrCreateNode(ix + 1u, iy + 1u, iz + 1u);
                el.nodes[7] = getOrCreateNode(ix,      iy + 1u, iz + 1u);

                if (iy == 0u) {
                    el.mat = foot_steel;
                } else if (iy >= 3u) {
                    el.mat = face_steel;
                } else {
                    el.mat = body_steel;
                }
                mesh.elements.push_back(el);
            }
        }
    }

    return mesh;
}

// ============================================================================
// 2. 3D ~1.5 kg Forged Steel Hammer Head HexMesh (with Hickory Handle Eye)
// ============================================================================

HexMesh ForgingAcoustics::buildHammerHeadMesh() {
    constexpr uint32_t kNx = 8u;
    constexpr uint32_t kNy = 3u;
    constexpr uint32_t kNz = 3u;

    // Longitudinal X from flat striking face (-0.084 m) to cross-peen wedge (+0.084 m)
    constexpr double kXGrid[kNx + 1u] = {
        -0.084, -0.063, -0.042, -0.021, 0.000, 0.021, 0.042, 0.063, 0.084
    };

    // Handle eye is the central through-hole along Y: ix in {3, 4}, iz == 1
    auto cellActive = [](uint32_t ix, uint32_t /*iy*/, uint32_t iz) noexcept -> bool {
        if ((ix == 3u || ix == 4u) && iz == 1u) {
            return false; // Hickory handle eye cutout
        }
        return true;
    };

    auto vertexCoord = [&](uint32_t i, uint32_t j, uint32_t k) noexcept -> Vec3d {
        const double x = kXGrid[i];

        // Height (Y) around flat face & eye, tapering cleanly toward the cross-peen wedge (~1.50 kg total)
        double half_h = 0.0182;
        if (x > 0.022) {
            const double u_peen = std::clamp((x - 0.022) / (0.084 - 0.022), 0.0, 1.0);
            half_h = 0.0182 * (1.0 - 0.56 * u_peen);
        }

        // Cheek width (Z) bulges slightly around the handle eye, sleek forged blacksmith profile
        double half_w = 0.0181;
        const double eye_bell = std::exp(-0.5 * (x / 0.028) * (x / 0.028));
        half_w += 0.0029 * eye_bell;

        const double y_frac = 2.0 * (static_cast<double>(j) / static_cast<double>(kNy)) - 1.0;
        const double z_frac = 2.0 * (static_cast<double>(k) / static_cast<double>(kNz)) - 1.0;

        return {x, half_h * y_frac, half_w * z_frac};
    };

    constexpr uint32_t kInvalidNode = std::numeric_limits<uint32_t>::max();
    const uint32_t stride_j = (kNz + 1u);
    const uint32_t stride_i = (kNy + 1u) * stride_j;
    std::vector<uint32_t> grid_to_node((kNx + 1u) * stride_i, kInvalidNode);

    HexMesh mesh;
    mesh.nodes.reserve(160u);
    mesh.elements.reserve(72u);

    auto getOrCreateNode = [&](uint32_t i, uint32_t j, uint32_t k) -> uint32_t {
        const uint32_t flat = i * stride_i + j * stride_j + k;
        uint32_t& id = grid_to_node[flat];
        if (id == kInvalidNode) {
            id = static_cast<uint32_t>(mesh.nodes.size());
            mesh.nodes.push_back(vertexCoord(i, j, k));
        }
        return id;
    };

    HexMaterial hammer_steel;
    hammer_steel.E     = 210.0e9;
    hammer_steel.nu    = 0.29;
    hammer_steel.rho   = 7850.0;
    hammer_steel.q_inv = 3.6e-4;

    HexMaterial eye_steel = hammer_steel;
    eye_steel.q_inv = 1.5e-3; // Hickory handle wedged into eye adds localized contact friction

    for (uint32_t ix = 0u; ix < kNx; ++ix) {
        for (uint32_t iy = 0u; iy < kNy; ++iy) {
            for (uint32_t iz = 0u; iz < kNz; ++iz) {
                if (!cellActive(ix, iy, iz)) continue;
                HexElement el{};
                el.nodes[0] = getOrCreateNode(ix,      iy,      iz);
                el.nodes[1] = getOrCreateNode(ix + 1u, iy,      iz);
                el.nodes[2] = getOrCreateNode(ix + 1u, iy + 1u, iz);
                el.nodes[3] = getOrCreateNode(ix,      iy + 1u, iz);
                el.nodes[4] = getOrCreateNode(ix,      iy,      iz + 1u);
                el.nodes[5] = getOrCreateNode(ix + 1u, iy,      iz + 1u);
                el.nodes[6] = getOrCreateNode(ix + 1u, iy + 1u, iz + 1u);
                el.nodes[7] = getOrCreateNode(ix,      iy + 1u, iz + 1u);

                const bool near_eye = (ix >= 2u && ix <= 5u);
                el.mat = near_eye ? eye_steel : hammer_steel;
                mesh.elements.push_back(el);
            }
        }
    }

    return mesh;
}

// ============================================================================
// 3. ForgingAcoustics Initialization & Caching
// ============================================================================

bool ForgingAcoustics::initialize(uint32_t num_anvil_modes, uint32_t num_hammer_modes) {
    if (initialized_) {
        return true;
    }

    anvil_mesh_    = buildLondonAnvilMesh();
    anvil_mass_kg_ = anvil_mesh_.totalMass();

    ModalOptions anvil_opts;
    anvil_opts.num_modes   = std::clamp(num_anvil_modes, 6u, 24u);
    anvil_opts.formulation = ElementFormulation::QM6_EAS9;
    anvil_opts.mass_form   = MassFormulation::Consistent;
    anvil_opts.ordering    = OrderingMethod::Auto;
    anvil_opts.free_free   = true;
    anvil_opts.tol         = 1.0e-7;
    anvil_opts.block_size  = 4u;

    anvil_modes_ = engine::fem3d::solveModal(anvil_mesh_, {}, anvil_opts);
    if (!anvil_modes_.success || anvil_modes_.modes.empty()) {
        return false;
    }

    // Compute a reference L2 excitation scale across face + horn + heel so hit amplitudes are O(1)
    // while strictly preserving the exact spatial variation |phi_k(x_hit)| across the anvil!
    double ref_sum2 = 0.0;
    const float ref_stations[3] = {kAnvilHitHeel, kAnvilHitCenterFace, kAnvilHitHornTip};
    for (float sx : ref_stations) {
        const Vec3d p = anvilSurfacePoint(sx, 0.0);
        const Vec3d n{0.0, -1.0, 0.0};
        for (const auto& mode : anvil_modes_.modes) {
            const double a = engine::fem3d::computeHitAmplitude(anvil_mesh_, mode, p, n);
            ref_sum2 += a * a;
        }
    }
    anvil_amp_ref_norm_ = std::max(1.0e-9, std::sqrt(ref_sum2 / 3.0));

    // Build & solve 3D QM6 1.5 kg steel hammer head
    hammer_mesh_    = buildHammerHeadMesh();
    hammer_mass_kg_ = hammer_mesh_.totalMass();

    ModalOptions hammer_opts;
    hammer_opts.num_modes   = std::clamp(num_hammer_modes, 4u, 12u);
    hammer_opts.formulation = ElementFormulation::QM6_EAS9;
    hammer_opts.mass_form   = MassFormulation::Consistent;
    hammer_opts.ordering    = OrderingMethod::Auto;
    hammer_opts.free_free   = true;
    hammer_opts.tol         = 1.0e-7;
    hammer_opts.block_size  = 3u;

    hammer_modes_ = engine::fem3d::solveModal(hammer_mesh_, {}, hammer_opts);
    if (!hammer_modes_.success || hammer_modes_.modes.empty()) {
        return false;
    }

    // Precompute 3D FEM hammer-head modal excitation at flat face (-X) and cross-peen (+X)
    const Vec3d flat_pos{-0.083, 0.002, 0.003};
    const Vec3d flat_nrm{1.0, 0.0, 0.0};
    const Vec3d peen_pos{0.083, 0.001, 0.002};
    const Vec3d peen_nrm{-1.0, 0.0, 0.0};

    hammer_flat_amps_.resize(hammer_modes_.modes.size());
    hammer_peen_amps_.resize(hammer_modes_.modes.size());
    double flat_norm2 = 0.0;
    double peen_norm2 = 0.0;
    for (size_t k = 0u; k < hammer_modes_.modes.size(); ++k) {
        hammer_flat_amps_[k] = engine::fem3d::computeHitAmplitude(hammer_mesh_, hammer_modes_.modes[k], flat_pos, flat_nrm);
        hammer_peen_amps_[k] = engine::fem3d::computeHitAmplitude(hammer_mesh_, hammer_modes_.modes[k], peen_pos, peen_nrm);
        flat_norm2 += hammer_flat_amps_[k] * hammer_flat_amps_[k];
        peen_norm2 += hammer_peen_amps_[k] * hammer_peen_amps_[k];
    }
    const double inv_flat = 1.0 / std::max(1.0e-9, std::sqrt(flat_norm2));
    const double inv_peen = 1.0 / std::max(1.0e-9, std::sqrt(peen_norm2));
    for (size_t k = 0u; k < hammer_modes_.modes.size(); ++k) {
        hammer_flat_amps_[k] *= inv_flat;
        hammer_peen_amps_[k] *= inv_peen;
    }

    // Seasoned oak anvil stump low-frequency resonance modes (85 - 340 Hz, zeta ~ 0.05 - 0.09)
    stump_modes_ = {
        { 92.0f, 0.084f, 0.42f}, // Axial bounce of 140 kg anvil on oak end-grain
        {136.0f, 0.074f, 0.34f}, // Rocking / tilt mode on stump seat
        {188.0f, 0.066f, 0.25f}, // Oak cylinder radial compression
        {242.0f, 0.059f, 0.17f}, // Longitudinal oak block standing wave
        {295.0f, 0.055f, 0.11f}, // Stump-floor coupled low thud
        {336.0f, 0.051f, 0.07f}, // Upper wood-grain chest thump
    };

    initialized_ = true;
    return true;
}

const ForgingAcoustics& ForgingAcoustics::shared() {
    static ForgingAcoustics instance = []() {
        ForgingAcoustics fa;
        (void)fa.initialize();
        return fa;
    }();
    return instance;
}

// ============================================================================
// 4. Anvil Hit-Position Mapping & 3D FEM Modal Coupling
// ============================================================================

Vec3d ForgingAcoustics::anvilSurfacePoint(float hit_x_norm, double z_offset_m) const noexcept {
    const double hn = std::clamp(static_cast<double>(sanitizeFinite(hit_x_norm, 0.0f)), -1.0, 1.0);
    double x = kAnvilXCenter;
    if (hn >= 0.0) {
        x = kAnvilXCenter + hn * (kAnvilXHorn - kAnvilXCenter);
    } else {
        x = kAnvilXCenter + hn * (kAnvilXCenter - kAnvilXHeel);
    }
    const double y = anvilTopYAtX(x);
    const double hw = anvilTopHalfWidthAtX(x);
    const double z = std::clamp(z_offset_m, -0.75 * hw, 0.75 * hw);
    return {x, y, z};
}

std::vector<double> ForgingAcoustics::evaluateAnvilHitAmplitudes(float hit_x_norm, double z_offset_m) const {
    std::vector<double> amps;
    if (!initialized_ || anvil_modes_.modes.empty()) {
        return amps;
    }
    const Vec3d pos = anvilSurfacePoint(hit_x_norm, z_offset_m);
    const Vec3d nrm{0.0, -1.0, 0.0};
    amps.resize(anvil_modes_.modes.size());
    const double inv_ref = 1.0 / std::max(1.0e-9, anvil_amp_ref_norm_);
    for (size_t k = 0u; k < anvil_modes_.modes.size(); ++k) {
        amps[k] = engine::fem3d::computeHitAmplitude(anvil_mesh_, anvil_modes_.modes[k], pos, nrm) * inv_ref;
    }
    return amps;
}

// ============================================================================
// 5. Coupled Multi-Body Forging Blow Synthesis (Zero Heap Allocations!)
// ============================================================================

bool ForgingAcoustics::triggerBlow(ModalAudioEngine& audio,
                                   const ModalResult* billet_modes,
                                   float billet_temp_K,
                                   float hit_x_norm,
                                   float blow_energy,
                                   bool flat_face,
                                   uint32_t blow_seed) const noexcept {
    if (!initialized_ || anvil_modes_.modes.empty()) {
        return false;
    }

    const double temp_K   = std::clamp(static_cast<double>(sanitizeFinite(billet_temp_K, 300.0f)), 250.0, 1750.0);
    const double temp_C   = temp_K - 273.15;
    const double hn       = std::clamp(static_cast<double>(sanitizeFinite(hit_x_norm, 0.0f)), -1.0, 1.0);
    const double energy   = std::clamp(static_cast<double>(sanitizeFinite(blow_energy, 1.0f)), 0.05, 2.5);
    const double amp_e    = std::sqrt(energy);
    const float  pan      = static_cast<float>(std::clamp(hn * 0.45, -0.65, 0.65));

    // Deterministic per-blow PRNG state for subtle organic micro-detuning (+-0.4%) & hit jitter
    uint32_t rng = (blow_seed != 0u) ? blow_seed : 0x6D2B79F5u;
    const double blow_detune = 1.0 + 0.0040 * nextSignedUnit(rng); // +-0.40% organic pitch variance
    const double hit_z_jit   = 0.006 * nextSignedUnit(rng);        // +-6 mm lateral hammer aim scatter
    const double hit_x_jit   = 0.020 * nextSignedUnit(rng);        // slight longitudinal aim scatter
    const float  hn_eff      = static_cast<float>(std::clamp(hn + hit_x_jit, -0.98, 0.98));

    // ------------------------------------------------------------------------
    // Temperature-Dependent Mechanical Impedance Coupling (Carbon Steel)
    //   20 C (300 K)   -> Y ~ 645 MPa, Q^-1 ~ 0.0006 -> e_cold ~ 0.99 (full elastic shock!)
    //  750 C (1023 K)  -> Y ~ 200 MPa, Q^-1 ~ 0.009  -> e_cold ~ 0.25 (cherry-red rebound!)
    // 1100 C (1373 K)  -> Y ~  50 MPa, Q^-1 ~ 0.032  -> e_cold ~ 0.01 (soft plastic cushion!)
    // ------------------------------------------------------------------------
    const double sigma_y_mpa = 40.0 + 610.0 / (1.0 + std::exp((temp_C - 630.0) / 115.0));
    const double e_cold      = std::clamp((sigma_y_mpa - 45.0) / (645.0 - 45.0), 0.0, 1.0);
    const double hotness     = 1.0 - e_cold;
    const double cold_amp    = std::sqrt(e_cold); // Smooth intermediate emergence around cherry-red 750 C
    const double horn_prox   = std::clamp((hn - 0.25) / 0.65, 0.0, 1.0);

    // Contact duration [ms]: crisp 0.22-0.30 ms on cold steel -> wide damped 2.8-3.6 ms on white-hot steel
    const double face_contact_mul = flat_face ? 1.12 : 0.84;
    const double contact_ms       = (0.24 + 2.90 * std::pow(hotness, 1.25)) * face_contact_mul;

    bool any_queued = false;

    // ------------------------------------------------------------------------
    // Body 1: Real 3D QM6/EAS-9 London-Pattern Anvil + Hertzian Contact Transient
    // ------------------------------------------------------------------------
    {
        const Vec3d hit_pos = anvilSurfacePoint(hn_eff, hit_z_jit);
        const Vec3d hit_nrm{0.0, -1.0, 0.0};
        const double inv_ref = 1.0 / std::max(1.0e-9, anvil_amp_ref_norm_);

        std::array<ModalModeParam, 24u> anvil_buf{};
        uint32_t n_anvil = 0u;
        const size_t max_anvil = std::min<size_t>(anvil_modes_.modes.size(), 16u);

        // Acoustic impedance transfer into anvil:
        //   Cold steel transfers full elastic shock (0.54), white-hot plastic billet absorbs ~78% HF
        const double anvil_gain = (0.10 + 0.44 * cold_amp) * (1.0 + 0.16 * horn_prox) * amp_e;

        for (size_t k = 0u; k < max_anvil; ++k) {
            const auto& md = anvil_modes_.modes[k];
            const double raw_a = engine::fem3d::computeHitAmplitude(anvil_mesh_, md, hit_pos, hit_nrm) * inv_ref;
            if (raw_a < 1.0e-5) continue;

            // Soft incandescent billet absorbs high-frequency shock before it enters the anvil face
            const double f_khz    = md.freq_hz * 1.0e-3;
            const double hf_atten = 1.0 / (1.0 + hotness * (3.6 * f_khz * f_khz));

            // Hot soft billet pressed on anvil face adds real mechanical contact damping
            // (warm, shorter ~120 ms anvil body ring when hot; long singing high-Q ring when cold!)
            const double zeta_eff = md.zeta * (1.0 + 3.0 * hotness) + 0.0085 * std::pow(hotness, 1.5);

            // Organic blow-to-blow micro-detuning (+-0.4% global + +-0.12% per-mode)
            const double f_detuned = md.freq_hz * blow_detune * (1.0 + 0.0012 * nextSignedUnit(rng));

            // Mild mode-index brightness weighting (cold/peen blows excite upper modes cleanly)
            const double mode_amp = raw_a * hf_atten * (flat_face ? 1.0 : (0.90 + 0.16 * f_khz));

            anvil_buf[n_anvil++] = {
                static_cast<float>(f_detuned),
                static_cast<float>(std::clamp(zeta_eff, 1.0e-5, 0.25)),
                static_cast<float>(mode_amp)
            };
        }

        // Attach broadband Hertzian metallic contact transient + hot mill-scale crackle to anvil command
        StrikeParams sp{};
        sp.gain                   = static_cast<float>(anvil_gain);
        sp.contact_ms_override    = static_cast<float>(contact_ms);
        sp.pan                    = pan;
        sp.normalize_amps         = false;
        sp.preserve_relative_gain = true;
        sp.replace_bank           = false;

        // Cold: crisp 0.4-0.8 ms steel-on-steel CRACK (4.5-7.5 kHz)
        // Red : emerging warm-bright steel contact (1.6-2.0 kHz, ~1.8 ms)
        // Hot : wider 2.8-3.6 ms damped low-mid plastic squash (540-850 Hz) + subtle hot scale crackle
        sp.impact_click_gain  = static_cast<float>((0.34 + 0.38 * cold_amp) * (flat_face ? 0.94 : 1.14) * amp_e);
        sp.impact_bright_hz   = static_cast<float>(540.0 + (flat_face ? 4400.0 : 5400.0) * e_cold
                                                   + 1100.0 * horn_prox * e_cold);
        sp.impact_decay_ms    = static_cast<float>(3.40 - 2.80 * std::pow(e_cold, 0.85) * (flat_face ? 0.92 : 1.06));
        const double scale_t  = std::clamp((temp_C - 740.0) / 360.0, 0.0, 1.0);
        sp.scale_crackle_gain = static_cast<float>(0.060 * scale_t * amp_e);
        sp.impact_seed        = splitmix32(rng);

        if (audio.strike(anvil_buf.data(), n_anvil, sp)) {
            any_queued = true;
        }
    }

    // ------------------------------------------------------------------------
    // Body 2: Real 3D QM6/EAS-9 1.5 kg Steel Hammer Head (3 - 9 kHz *clink*)
    // ------------------------------------------------------------------------
    if (!hammer_modes_.modes.empty()) {
        const auto& h_amps = flat_face ? hammer_flat_amps_ : hammer_peen_amps_;
        std::array<ModalModeParam, 12u> hammer_buf{};
        uint32_t n_hammer = 0u;
        const size_t max_hammer = std::min<size_t>(hammer_modes_.modes.size(), 8u);

        // Cold steel-on-steel gives a crisp metallic hammer-head clink; white-hot plastic muffles it
        const double hammer_gain = (0.008 + 0.28 * std::pow(e_cold, 0.85)) * (flat_face ? 0.92 : 1.18) * amp_e;

        for (size_t k = 0u; k < max_hammer; ++k) {
            const auto& md = hammer_modes_.modes[k];
            const double a = (k < h_amps.size()) ? h_amps[k] : 0.25;
            if (a < 1.0e-5) continue;

            const double f_detuned = md.freq_hz * blow_detune * (1.0 + 0.0015 * nextSignedUnit(rng));
            const double zeta_eff  = md.zeta * (1.0 + 4.5 * hotness) + 0.012 * std::pow(hotness, 1.5);
            hammer_buf[n_hammer++] = {
                static_cast<float>(f_detuned),
                static_cast<float>(std::clamp(zeta_eff, 1.0e-5, 0.30)),
                static_cast<float>(a)
            };
        }

        if (n_hammer > 0u && hammer_gain > 1.0e-4) {
            StrikeParams sp{};
            sp.gain                   = static_cast<float>(hammer_gain);
            sp.contact_ms_override    = static_cast<float>(std::max(0.20, contact_ms * 0.85));
            sp.pan                    = pan;
            sp.normalize_amps         = false;
            sp.preserve_relative_gain = true;
            sp.replace_bank           = false;
            if (audio.strike(hammer_buf.data(), n_hammer, sp)) {
                any_queued = true;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Body 3: Seasoned Oak Anvil Stump (85 - 340 Hz heavy wooden thud)
    // ------------------------------------------------------------------------
    if (!stump_modes_.empty()) {
        std::array<ModalModeParam, 8u> stump_buf{};
        uint32_t n_stump = 0u;

        // Directly over the center waist couples most strongly into the oak stump;
        // white-hot heavy plastic forging transfers massive low-frequency momentum thud!
        const double center_coupling = 0.72 + 0.28 * std::cos(hn * 1.15);
        const double stump_gain      = (0.16 + 0.62 * hotness) * center_coupling * (flat_face ? 1.06 : 0.92) * amp_e;

        for (size_t k = 0u; k < stump_modes_.size() && n_stump < 8u; ++k) {
            const auto& sm = stump_modes_[k];
            const double f_detuned = static_cast<double>(sm.freq_hz) * (1.0 + 0.0035 * nextSignedUnit(rng));
            // Slightly tighter decay on cold rebound, fuller deep thump on hot dead blow
            const double amp_k = static_cast<double>(sm.amp) * (1.0 + 0.15 * nextSignedUnit(rng));
            stump_buf[n_stump++] = {
                static_cast<float>(f_detuned),
                sm.zeta,
                static_cast<float>(std::max(0.01, amp_k))
            };
        }

        StrikeParams sp{};
        sp.gain                   = static_cast<float>(stump_gain);
        sp.contact_ms_override    = static_cast<float>(1.65 + 1.85 * hotness);
        sp.pan                    = pan * 0.5f; // Grounded central stump image
        sp.normalize_amps         = false;
        sp.preserve_relative_gain = true;
        sp.replace_bank           = false;
        if (audio.strike(stump_buf.data(), n_stump, sp)) {
            any_queued = true;
        }
    }

    // ------------------------------------------------------------------------
    // Body 4: Struck Steel Billet / Blade (optional 3D FEM ModalResult)
    // ------------------------------------------------------------------------
    if (billet_modes && billet_modes->success && !billet_modes->modes.empty()) {
        std::array<ModalModeParam, 16u> billet_buf{};
        uint32_t n_billet = 0u;
        const size_t max_billet = std::min<size_t>(billet_modes->modes.size(), 12u);

        // Temperature softens steel Young's modulus E(T) -> f(T) ~ sqrt(E(T)/E0) (~0.79x at 1100 C)
        const double e_ratio    = std::clamp(1.0 - 0.00034 * std::max(0.0, temp_C - 20.0), 0.58, 1.0);
        const double freq_scale = std::sqrt(e_ratio);

        // High-temperature austenite/grain-boundary internal friction Q^-1(T) ~ 0.03 at 1100 C;
        // even cold billet lying on the anvil experiences mild anvil-contact damping (~0.0012).
        const double contact_zeta_floor = 0.0012 + 0.020 * std::pow(hotness, 1.4);
        const double billet_gain        = (0.30 + 0.06 * cold_amp) * amp_e;

        double l2_sum = 0.0;
        for (size_t k = 0u; k < max_billet; ++k) {
            const auto& md = billet_modes->modes[k];
            if (!std::isfinite(md.freq_hz) || md.freq_hz <= 10.0) continue;

            const double f_eff    = md.freq_hz * freq_scale * blow_detune * (1.0 + 0.0018 * nextSignedUnit(rng));
            const double zeta_eff = std::max(md.zeta, contact_zeta_floor) * (1.0 + 1.8 * hotness);

            // Soft plastic blow strongly damps higher billet overtones -> thick low-mid thump when hot,
            // bright singing blade partials when cold!
            const double f_khz    = f_eff * 1.0e-3;
            const double hf_atten = 1.0 / (1.0 + hotness * (3.6 * f_khz * f_khz));
            const double mode_w   = (1.0 / (1.0 + 0.16 * static_cast<double>(k))) * hf_atten;

            billet_buf[n_billet++] = {
                static_cast<float>(f_eff),
                static_cast<float>(std::clamp(zeta_eff, 1.0e-5, 0.35)),
                static_cast<float>(mode_w)
            };
            l2_sum += mode_w * mode_w;
        }

        if (n_billet > 0u && l2_sum > 1.0e-12) {
            const double inv_l2 = 1.0 / std::sqrt(l2_sum);
            for (uint32_t k = 0u; k < n_billet; ++k) {
                billet_buf[k].amp = static_cast<float>(static_cast<double>(billet_buf[k].amp) * inv_l2);
            }

            StrikeParams sp{};
            sp.gain                   = static_cast<float>(billet_gain);
            sp.contact_ms_override    = static_cast<float>(contact_ms);
            sp.pan                    = pan;
            sp.normalize_amps         = false;
            sp.preserve_relative_gain = true;
            sp.replace_bank           = false;
            if (audio.strike(billet_buf.data(), n_billet, sp)) {
                any_queued = true;
            }
        }
    }

    return any_queued;
}

} // namespace engine::audio
