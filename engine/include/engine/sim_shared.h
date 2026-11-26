#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace engine {

// ============================================================================
// Locked 3D Engine Constants (Milestone 0.1 ABI v1)
// ============================================================================

inline constexpr uint32_t kAbiVersion = 1u;

// Fixed-point 3D particle position encoding inside px_m.xyz:
// 11-bit cell index [0..2047] + 21-bit fractional position (~0.95 nm @ dx=2 mm).
inline constexpr uint32_t kPosCellBits3D = 11u;
inline constexpr uint32_t kPosFracBits3D = 21u;
inline constexpr uint32_t kPosFracMask3D = (1u << kPosFracBits3D) - 1u;
inline constexpr uint32_t kPosMaxCell3D = (1u << kPosCellBits3D) - 1u;

// Packed particle metadata in px_m.w:
// [7:0] mat_id (8b) | [17:8] body_id (10b) | [23:18] regime_flags (6b) | [31:24] seed (8b)
inline constexpr uint32_t kMatIdShift = 0u;
inline constexpr uint32_t kMatIdMask = 0xFFu;
inline constexpr uint32_t kBodyIdShift = 8u;
inline constexpr uint32_t kBodyIdMask = 0x3FFu;
inline constexpr uint32_t kRegimeShift = 18u;
inline constexpr uint32_t kRegimeMask = 0x3Fu;
inline constexpr uint32_t kSeedShift = 24u;
inline constexpr uint32_t kSeedMask = 0xFFu;

// Sparse 4x4x4 brick grid & 7x7x7 SMEM halo constants.
inline constexpr uint32_t kBrickDim = 4u;
inline constexpr uint32_t kBrickNodes = kBrickDim * kBrickDim * kBrickDim;       // 64
inline constexpr uint32_t kSmemHaloDim = 7u;                                     // [-1..5] for drift <= 0.5*dx
inline constexpr uint32_t kSmemHaloNodes = kSmemHaloDim * kSmemHaloDim * kSmemHaloDim; // 343
inline constexpr uint32_t kBrickHashSlots = 65536u;
inline constexpr uint32_t kBrickNeighbors = 27u;
inline constexpr uint32_t kMaxBodies3D = 1024u;

// Binary Material Card v1 magic tags & fixed MLP dimensions.
inline constexpr char kCardMagic[4] = {'A', 'C', 'R', 'D'};
inline constexpr char kLutMagic[4] = {'A', 'L', 'U', 'T'};
inline constexpr char kMlpMagic[4] = {'A', 'M', 'L', 'P'};

inline constexpr uint32_t kLutVersion = 1u;
inline constexpr uint32_t kLutChannels = 4u; // RGBA16F
inline constexpr uint32_t kLutFlagHInKjKg = 1u << 0u;      // Layer 0 .r stores enthalpy in kJ/kg (multiply by 1000 for J/kg)
inline constexpr uint32_t kLutFlagHExcess293K = 1u << 1u;  // Layer 0 .r is h_excess = h - h(293.15 K), matching pv_h.w

inline constexpr uint32_t kMlpVersion = 1u;
inline constexpr uint32_t kMlpInputDim = 16u;
inline constexpr uint32_t kMlpOutputDim = 8u;
inline constexpr uint32_t kMlpFlagResidualEnabled = 1u << 0u;
inline constexpr uint32_t kMlpFlagActSilu = 1u << 1u;      // 0 = tanh, 1 = SiLU

enum class MaterialKind : uint32_t {
    Solid = 0u,
    Fluid = 1u,
    Granular = 2u,
};

enum class CardFlags : uint32_t {
    None = 0u,
    HasLut = 1u << 0u,
    HasMlp = 1u << 1u,
    HasValidationRef = 1u << 2u,
    CubicAnisotropic = 1u << 3u,
    TaitEos = 1u << 4u,
};

// ============================================================================
// std140 / std430 Aligned Vector PODs
// ============================================================================

struct alignas(16) Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};
static_assert(sizeof(Vec4) == 16);
static_assert(alignof(Vec4) == 16);

struct alignas(16) UVec4 {
    uint32_t x = 0u;
    uint32_t y = 0u;
    uint32_t z = 0u;
    uint32_t w = 0u;
};
static_assert(sizeof(UVec4) == 16);
static_assert(alignof(UVec4) == 16);

struct alignas(8) UVec2 {
    uint32_t x = 0u;
    uint32_t y = 0u;
};
static_assert(sizeof(UVec2) == 8);
static_assert(alignof(UVec2) == 8);

// ============================================================================
// Locked 136 B 3D ParticleSoA + 16 B Render-Only x0_crack
// ============================================================================
// On the GPU, each field lives in its own coalesced 8B/16B SoA storage buffer.
// ParticleSoA mirrors the exact 136-byte per-particle simulation state footprint.

struct ParticleSoA {
    uint32_t px_m[4];   // 16 B: xyz = fixed-point pos (11b cell + 21b frac); w = mat(8)|body(10)|regime(6)|seed(8)
    float    pv_h[4];   // 16 B: xyz = velocity [m/s]; w = h_excess = h - h_293K [J/kg] (FP32 exact)
    float    ph0[4];    // 16 B: H[0..3] (3x3 H = F - I, column-major, FP32)
    float    ph1[4];    // 16 B: H[4..7] (FP32)
    float    ph2_s[4];  // 16 B: x = H[8]; y = eps_p; z = damage[0..1] or vc; w = hot_tear/aux
    uint32_t pz[4];     // 16 B: 8xFP16 via packHalf2x16: [x_alloy, f_1, f_2, f_3, ln_d_um, ln_rho_disl, T_cached_K, oxide_nm]
    float    pc0[4];    // 16 B: affine velocity C[0..3] [1/s] (FP32 default)
    float    pc1[4];    // 16 B: affine velocity C[4..7] [1/s] (FP32 default)
    uint32_t pc2_f[2];  //  8 B: x = floatBits(C[8]); y = fiber_tex (2x12b oct unit axis n | 8b strength s)
};
static_assert(sizeof(ParticleSoA) == 136, "ParticleSoA simulation footprint must be exactly 136 bytes");
static_assert(offsetof(ParticleSoA, px_m) == 0);
static_assert(offsetof(ParticleSoA, pv_h) == 16);
static_assert(offsetof(ParticleSoA, ph0) == 32);
static_assert(offsetof(ParticleSoA, ph1) == 48);
static_assert(offsetof(ParticleSoA, ph2_s) == 64);
static_assert(offsetof(ParticleSoA, pz) == 80);
static_assert(offsetof(ParticleSoA, pc0) == 96);
static_assert(offsetof(ParticleSoA, pc1) == 112);
static_assert(offsetof(ParticleSoA, pc2_f) == 128);

// Separate render-only particle attribute buffer (never touched by G2P2G).
struct alignas(16) ParticleRestCrack {
    float    x0[3];               // 12 B: rest position X0 [m] for flow lines / dendrite texture
    uint32_t crack_oct24_flags8;  //  4 B: 24-bit oct crack normal | 8-bit surface/crack flags
};
using X0Crack = ParticleRestCrack;
static_assert(sizeof(ParticleRestCrack) == 16, "x0_crack must be exactly 16 bytes");
static_assert(alignof(ParticleRestCrack) == 16);
static_assert(offsetof(ParticleRestCrack, x0) == 0);
static_assert(offsetof(ParticleRestCrack, crack_oct24_flags8) == 12);

// ============================================================================
// 3D Sparse-Brick Grid Records (GNode3D 80 B, GVel3D 32 B, BrickMeta, BrickRun)
// ============================================================================

struct alignas(16) GNode3D {
    Vec4  slot0_mv;  // 16 B: (mass, mom.x, mom.y, mom.z) for contact slot 0
    Vec4  slot0_vg;  // 16 B: (vol,  grad.x, grad.y, grad.z) for contact slot 0
    Vec4  slot1_mv;  // 16 B: (mass, mom.x, mom.y, mom.z) for contact slot 1
    Vec4  slot1_vg;  // 16 B: (vol,  grad.x, grad.y, grad.z) for contact slot 1
    UVec4 meta;      // 16 B: (tag0, tag1, floatBits(h_mass_sum), floatBits(kT_sum))
};
static_assert(sizeof(GNode3D) == 80, "GNode3D must be exactly 80 bytes");
static_assert(alignof(GNode3D) == 16);
static_assert(offsetof(GNode3D, slot0_mv) == 0);
static_assert(offsetof(GNode3D, slot0_vg) == 16);
static_assert(offsetof(GNode3D, slot1_mv) == 32);
static_assert(offsetof(GNode3D, slot1_vg) == 48);
static_assert(offsetof(GNode3D, meta) == 64);

struct alignas(16) GVel3D {
    float    v0[3];  // 12 B: velocity slot 0 [m/s]
    uint32_t tag0;   //  4 B: body_id of slot 0 (0 = unclaimed)
    float    v1[3];  // 12 B: velocity slot 1 [m/s]
    uint32_t tag1;   //  4 B: body_id of slot 1 (0 = unclaimed)
};
static_assert(sizeof(GVel3D) == 32, "GVel3D must be exactly 32 bytes");
static_assert(alignof(GVel3D) == 16);
static_assert(offsetof(GVel3D, v0) == 0);
static_assert(offsetof(GVel3D, tag0) == 12);
static_assert(offsetof(GVel3D, v1) == 16);
static_assert(offsetof(GVel3D, tag1) == 28);

struct alignas(16) BrickMeta {
    uint32_t bx;            // Brick coordinate X (in bricks of 4 cells)
    uint32_t by;            // Brick coordinate Y
    uint32_t bz;            // Brick coordinate Z
    uint32_t morton_key24;  // 24-bit Morton key of (bx, by, bz)
};
static_assert(sizeof(BrickMeta) == 16, "BrickMeta must be exactly 16 bytes");
static_assert(alignof(BrickMeta) == 16);
static_assert(offsetof(BrickMeta, bx) == 0);
static_assert(offsetof(BrickMeta, by) == 4);
static_assert(offsetof(BrickMeta, bz) == 8);
static_assert(offsetof(BrickMeta, morton_key24) == 12);

struct alignas(16) BrickRun {
    uint32_t brick_id;   // Dense brick index
    uint32_t body_id;    // 10-bit body id [0..1023]
    uint32_t run_start;  // Start index in sorted particle list
    uint32_t run_count;  // Number of particles in this (brick_id, body_id) run
};
static_assert(sizeof(BrickRun) == 16, "BrickRun must be exactly 16 bytes");
static_assert(alignof(BrickRun) == 16);
static_assert(offsetof(BrickRun, brick_id) == 0);
static_assert(offsetof(BrickRun, body_id) == 4);
static_assert(offsetof(BrickRun, run_start) == 8);
static_assert(offsetof(BrickRun, run_count) == 12);

// ============================================================================
// Frame Uniforms, GPU Material Record, and Reduction Counters
// ============================================================================

struct alignas(16) FrameUbo3D {
    Vec4  grid;                        // 0..15:    (dx [m], 1/dx [1/m], gravity_mag [m/s^2], wall_friction)
    Vec4  step;                        // 16..31:   (dt [s], grid_speed_limit [m/s], probe_x [m], probe_speed_thresh [m/s])
    UVec4 domain;                      // 32..47:   (grid_nx, grid_ny, grid_nz, particle_count)
    UVec4 counts;                      // 48..63:   (max_bricks, run_count, substep, flags)
    Vec4  visc;                        // 64..79:   (bulk_visc_quad, bulk_visc_lin, stress_band_y0 [m], stress_band_y1 [m])
    Vec4  contact;                     // 80..95:   (ambient_T_K, single_field, kinetics_dt [s], thermal_substeps)
    Vec4  region;                      // 96..111:  (y0 [m], y1 [m], z0 [m], z1 [m])
    Vec4  gravity_dir;                 // 112..127: (gx, gy, gz [m/s^2], particles_per_cell)
    Vec4  lut_bounds0;                 // 128..143: (t_min, t_max, x_min, x_max)
    Vec4  lut_bounds1;                 // 144..159: (h_min, h_max, pad0, pad1)
    Vec4  body_wave[kMaxBodies3D / 4]; // 160..4255: 1024 persistent body pressure-wave speeds c_p [m/s], 4 per Vec4
};
static_assert(sizeof(FrameUbo3D) == 4256, "FrameUbo3D must be exactly 4256 bytes");
static_assert(alignof(FrameUbo3D) == 16);
static_assert(offsetof(FrameUbo3D, grid) == 0);
static_assert(offsetof(FrameUbo3D, step) == 16);
static_assert(offsetof(FrameUbo3D, domain) == 32);
static_assert(offsetof(FrameUbo3D, counts) == 48);
static_assert(offsetof(FrameUbo3D, visc) == 64);
static_assert(offsetof(FrameUbo3D, contact) == 80);
static_assert(offsetof(FrameUbo3D, region) == 96);
static_assert(offsetof(FrameUbo3D, gravity_dir) == 112);
static_assert(offsetof(FrameUbo3D, lut_bounds0) == 128);
static_assert(offsetof(FrameUbo3D, lut_bounds1) == 144);
static_assert(offsetof(FrameUbo3D, body_wave) == 160);

struct alignas(16) MaterialGpu3D {
    Vec4     elast;    // 0..15:    (rho0 [kg/m^3], lambda [Pa], mu [Pa], bulk_K [Pa])
    Vec4     plast;    // 16..31:   (yield_stress [Pa], harden_H [Pa], fail_strain, dp_alpha)
    Vec4     therm;    // 32..47:   (cp [J/(kg*K)], k_cond [W/(m*K)], alpha_th [1/K], T_melt [K])
    Vec4     phase;    // 48..63:   (L_fusion [J/kg], tait_B [Pa], tait_n, visc_eta [Pa*s])
    Vec4     kinetics; // 64..79:   (bain_vol_frac, k_trip [1/Pa], taylor_quinney, q_inv_damping)
    Vec4     fracture; // 80..95:   (Gc_J_m2 [J/m^2], jc_D1, jc_D2, jc_D3)
    Vec4     cubic_c;  // 96..111:  (C11 [Pa], C12 [Pa], C44 [Pa], ref_wave_speed [m/s])
    uint32_t meta[4];  // 112..127: (kind_u32, lut_layer_offset, mlp_word_offset, flags_u32)
};
static_assert(sizeof(MaterialGpu3D) == 128, "MaterialGpu3D must be exactly 128 bytes");
static_assert(alignof(MaterialGpu3D) == 16);
static_assert(offsetof(MaterialGpu3D, elast) == 0);
static_assert(offsetof(MaterialGpu3D, plast) == 16);
static_assert(offsetof(MaterialGpu3D, therm) == 32);
static_assert(offsetof(MaterialGpu3D, phase) == 48);
static_assert(offsetof(MaterialGpu3D, kinetics) == 64);
static_assert(offsetof(MaterialGpu3D, fracture) == 80);
static_assert(offsetof(MaterialGpu3D, cubic_c) == 96);
static_assert(offsetof(MaterialGpu3D, meta) == 112);

struct alignas(16) Counters3D {
    uint32_t particle_count;
    uint32_t active_brick_count;
    uint32_t occupied_brick_count;
    uint32_t run_count;

    uint32_t brick_overflow;
    uint32_t contact_overflow;
    uint32_t arrival;
    uint32_t max_speed_bits;

    uint32_t max_disp_bits;
    uint32_t max_plastic_bits;
    uint32_t peak_compression_bits;
    uint32_t failed_count;

    uint32_t plastic_count;
    uint32_t solid_count;
    uint32_t region_plastic;
    uint32_t region_solids;

    UVec4    grid_dispatch_args;   // (activeBrickCount, 1, 1, 0)
    UVec4    g2p2g_dispatch_args;  // (runCount, 1, 1, 0)
    UVec4    halo_dispatch_args;   // (occupiedBrickCount, 1, 1, 0)

    // Energy & momentum totals (accumulated per frame by stats.comp):
    // [0] mass, [1..3] momentum xyz, [4] kinetic, [5] elastic, [6] thermal, [7] gravitational potential
    float    stats[8];
};
static_assert(sizeof(Counters3D) == 144, "Counters3D must be exactly 144 bytes");
static_assert(alignof(Counters3D) == 16);
static_assert(offsetof(Counters3D, particle_count) == 0);
static_assert(offsetof(Counters3D, active_brick_count) == 4);
static_assert(offsetof(Counters3D, occupied_brick_count) == 8);
static_assert(offsetof(Counters3D, run_count) == 12);
static_assert(offsetof(Counters3D, brick_overflow) == 16);
static_assert(offsetof(Counters3D, contact_overflow) == 20);
static_assert(offsetof(Counters3D, arrival) == 24);
static_assert(offsetof(Counters3D, max_speed_bits) == 28);
static_assert(offsetof(Counters3D, max_disp_bits) == 32);
static_assert(offsetof(Counters3D, max_plastic_bits) == 36);
static_assert(offsetof(Counters3D, peak_compression_bits) == 40);
static_assert(offsetof(Counters3D, failed_count) == 44);
static_assert(offsetof(Counters3D, plastic_count) == 48);
static_assert(offsetof(Counters3D, solid_count) == 52);
static_assert(offsetof(Counters3D, region_plastic) == 56);
static_assert(offsetof(Counters3D, region_solids) == 60);
static_assert(offsetof(Counters3D, grid_dispatch_args) == 64);
static_assert(offsetof(Counters3D, g2p2g_dispatch_args) == 80);
static_assert(offsetof(Counters3D, halo_dispatch_args) == 96);
static_assert(offsetof(Counters3D, stats) == 112);

// ============================================================================
// Binary Material Card Headers (abi_version = 1, little-endian)
// Must stay byte-for-byte identical to baker/schema.md.
// ============================================================================

struct CardHeader {
    char     magic[4];    // "ACRD"
    uint32_t abi_version; // 1
    uint32_t kind;        // MaterialKind (0=solid, 1=fluid, 2=granular)
    uint32_t flags;       // Bitmask of CardFlags
    uint32_t lut_layers;  // Number of RGBA16F layers in thermo_lut.bin (0 if absent)
    uint32_t mlp_hidden;  // Hidden width in kinetics_mlp.bin (0 if absent)
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(CardHeader) == 32, "CardHeader must be exactly 32 bytes");
static_assert(offsetof(CardHeader, magic) == 0);
static_assert(offsetof(CardHeader, abi_version) == 4);
static_assert(offsetof(CardHeader, kind) == 8);
static_assert(offsetof(CardHeader, flags) == 12);
static_assert(offsetof(CardHeader, lut_layers) == 16);
static_assert(offsetof(CardHeader, mlp_hidden) == 20);
static_assert(offsetof(CardHeader, reserved0) == 24);
static_assert(offsetof(CardHeader, reserved1) == 28);

// thermo_lut.bin header (64 bytes total = 32 B file header + 32 B domain bounds).
// Followed immediately by (layers * height * width * channels) IEEE-754 float16 (uint16_t) values.
// Semantic layers:
//   Layer 0: (H_J_kg, T_inv_K, f_liq, rho_kg_m3)
//   Layer 1: (E_GPa, nu, alpha_1e5_K, k_W_mK)
//   Layer 2: (f_aust_eq, f_ferr_pearl_eq, f_cem_intermet_eq, dG_driving_kJ_mol)
struct LutHeader {
    char     magic[4];    // "ALUT"
    uint32_t version;     // 1
    uint32_t width;       // Grid samples along T (or H) axis
    uint32_t height;      // Grid samples along composition x axis
    uint32_t layers;      // Number of RGBA16F layers (canonical: 3)
    uint32_t channels;    // Always 4 (RGBA16F)
    uint32_t flags;       // Reserved bitflags
    uint32_t reserved;    // Must be 0
    // Domain bounds block (32 bytes):
    float    t_min;       // Minimum temperature [K]
    float    t_max;       // Maximum temperature [K]
    float    x_min;       // Minimum alloy composition
    float    x_max;       // Maximum alloy composition
    float    h_min;       // Minimum specific enthalpy [J/kg]
    float    h_max;       // Maximum specific enthalpy [J/kg]
    float    pad0;
    float    pad1;
};
static_assert(sizeof(LutHeader) == 64, "LutHeader must be exactly 64 bytes (32 B header + 32 B bounds)");
static_assert(offsetof(LutHeader, magic) == 0);
static_assert(offsetof(LutHeader, version) == 4);
static_assert(offsetof(LutHeader, width) == 8);
static_assert(offsetof(LutHeader, height) == 12);
static_assert(offsetof(LutHeader, layers) == 16);
static_assert(offsetof(LutHeader, channels) == 20);
static_assert(offsetof(LutHeader, flags) == 24);
static_assert(offsetof(LutHeader, reserved) == 28);
static_assert(offsetof(LutHeader, t_min) == 32);
static_assert(offsetof(LutHeader, t_max) == 36);
static_assert(offsetof(LutHeader, x_min) == 40);
static_assert(offsetof(LutHeader, x_max) == 44);
static_assert(offsetof(LutHeader, h_min) == 48);
static_assert(offsetof(LutHeader, h_max) == 52);
static_assert(offsetof(LutHeader, pad0) == 56);
static_assert(offsetof(LutHeader, pad1) == 60);

// kinetics_mlp.bin header (32 bytes).
// Followed immediately by MlpNormStats (in_dim float32 mean + in_dim float32 scale = 128 B for in_dim=16)
// and packed IEEE-754 float16 (uint16_t) weights & biases for in_dim -> H -> ... -> out_dim.
struct MlpHeader {
    char     magic[4];    // "AMLP"
    uint32_t version;     // 1
    uint32_t in_dim;      // 16
    uint32_t hidden_dim;  // 16 or 32
    uint32_t num_hidden;  // 2
    uint32_t out_dim;     // 8
    uint32_t flags;       // bit0 = residual_enabled
    uint32_t reserved;    // Must be 0
};
static_assert(sizeof(MlpHeader) == 32, "MlpHeader must be exactly 32 bytes");
static_assert(offsetof(MlpHeader, magic) == 0);
static_assert(offsetof(MlpHeader, version) == 4);
static_assert(offsetof(MlpHeader, in_dim) == 8);
static_assert(offsetof(MlpHeader, hidden_dim) == 12);
static_assert(offsetof(MlpHeader, num_hidden) == 16);
static_assert(offsetof(MlpHeader, out_dim) == 20);
static_assert(offsetof(MlpHeader, flags) == 24);
static_assert(offsetof(MlpHeader, reserved) == 28);

struct MlpNormStats {
    float mean[kMlpInputDim];   // 64 B: input feature means
    float scale[kMlpInputDim];  // 64 B: input feature scales (> 0)
};
static_assert(sizeof(MlpNormStats) == 128, "MlpNormStats must be exactly 128 bytes");
static_assert(offsetof(MlpNormStats, mean) == 0);
static_assert(offsetof(MlpNormStats, scale) == 64);

// ============================================================================
// Inline Packing, Encoding & Size Helpers
// ============================================================================

inline constexpr uint32_t packParticleMeta(uint32_t mat_id, uint32_t body_id, uint32_t regime_flags, uint32_t seed) {
    return ((mat_id & kMatIdMask) << kMatIdShift) |
           ((body_id & kBodyIdMask) << kBodyIdShift) |
           ((regime_flags & kRegimeMask) << kRegimeShift) |
           ((seed & kSeedMask) << kSeedShift);
}

inline constexpr uint32_t unpackMatId(uint32_t packed) { return (packed >> kMatIdShift) & kMatIdMask; }
inline constexpr uint32_t unpackBodyId(uint32_t packed) { return (packed >> kBodyIdShift) & kBodyIdMask; }
inline constexpr uint32_t unpackRegimeFlags(uint32_t packed) { return (packed >> kRegimeShift) & kRegimeMask; }
inline constexpr uint32_t unpackSeed(uint32_t packed) { return (packed >> kSeedShift) & kSeedMask; }

inline uint32_t encodeFixedPos3D(double pos_m, double dx_m) {
    double cells = pos_m / dx_m;
    if (cells < 0.0) cells = 0.0;
    const double max_cells = static_cast<double>(kPosMaxCell3D) + (static_cast<double>(kPosFracMask3D) / static_cast<double>(1u << kPosFracBits3D));
    if (cells > max_cells) cells = max_cells;
    const uint32_t cell = static_cast<uint32_t>(cells);
    const double frac = cells - static_cast<double>(cell);
    uint32_t q = static_cast<uint32_t>(frac * static_cast<double>(1u << kPosFracBits3D) + 0.5);
    if (q > kPosFracMask3D) q = kPosFracMask3D;
    return (cell << kPosFracBits3D) | q;
}

inline double decodeFixedPos3D(uint32_t fixed, double dx_m) {
    const uint32_t cell = fixed >> kPosFracBits3D;
    const uint32_t frac = fixed & kPosFracMask3D;
    return (static_cast<double>(cell) + static_cast<double>(frac) / static_cast<double>(1u << kPosFracBits3D)) * dx_m;
}

// Octahedral unit normal encoding: 2x12-bit signed coordinates + 8-bit strength/flags.
inline uint32_t packOct24Aux8(float nx, float ny, float nz, uint8_t aux) {
    const float l1 = std::fabs(nx) + std::fabs(ny) + std::fabs(nz);
    float ox = 0.0f;
    float oy = 0.0f;
    if (l1 > 1e-20f) {
        ox = nx / l1;
        oy = ny / l1;
        if (nz < 0.0f) {
            const float tx = (1.0f - std::fabs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
            const float ty = (1.0f - std::fabs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
            ox = tx;
            oy = ty;
        }
    }
    auto quant12 = [](float v) -> uint32_t {
        if (v < -1.0f) v = -1.0f;
        if (v > 1.0f) v = 1.0f;
        const float u = (v * 0.5f + 0.5f) * 4095.0f;
        return static_cast<uint32_t>(u + 0.5f) & 0xFFFu;
    };
    return quant12(ox) | (quant12(oy) << 12u) | (static_cast<uint32_t>(aux) << 24u);
}

inline void unpackOct24Aux8(uint32_t packed, float& nx, float& ny, float& nz, uint8_t& aux) {
    const float ox = (static_cast<float>(packed & 0xFFFu) / 4095.0f) * 2.0f - 1.0f;
    const float oy = (static_cast<float>((packed >> 12u) & 0xFFFu) / 4095.0f) * 2.0f - 1.0f;
    aux = static_cast<uint8_t>((packed >> 24u) & 0xFFu);
    float x = ox;
    float y = oy;
    float z = 1.0f - std::fabs(x) - std::fabs(y);
    if (z < 0.0f) {
        const float tx = (1.0f - std::fabs(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        const float ty = (1.0f - std::fabs(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = tx;
        y = ty;
    }
    const float len = std::sqrt(x * x + y * y + z * z);
    if (len > 1e-20f) {
        nx = x / len;
        ny = y / len;
        nz = z / len;
    } else {
        nx = 0.0f;
        ny = 0.0f;
        nz = 1.0f;
    }
}

// IEEE-754 binary16 (FP16) helpers (no hardware F16C requirement).
inline bool halfIsFinite(uint16_t h) {
    return (h & 0x7C00u) != 0x7C00u;
}

inline float halfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal half -> normal float
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return std::bit_cast<float>(bits);
}

inline uint16_t floatToHalf(float f) {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
    const uint32_t exp = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u); // Inf
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13u)); // NaN
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 112;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return sign; // Underflow -> 0
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - new_exp);
        return static_cast<uint16_t>(sign | ((m + 0x00001000u) >> 13u));
    }
    uint32_t rounded = (static_cast<uint32_t>(new_exp) << 10u) | (mant >> 13u);
    if ((mant & 0x00001000u) != 0u) ++rounded;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(rounded));
}

inline constexpr size_t lutPayloadHalfCount(const LutHeader& h) {
    return static_cast<size_t>(h.layers) * static_cast<size_t>(h.height) *
           static_cast<size_t>(h.width) * static_cast<size_t>(h.channels);
}

inline constexpr size_t mlpWeightHalfCount(uint32_t in_dim, uint32_t hidden_dim, uint32_t num_hidden, uint32_t out_dim) {
    if (num_hidden == 0u) {
        return static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) + static_cast<size_t>(out_dim);
    }
    const size_t first = static_cast<size_t>(hidden_dim) * static_cast<size_t>(in_dim) + static_cast<size_t>(hidden_dim);
    const size_t middle = static_cast<size_t>(num_hidden - 1u) *
                          (static_cast<size_t>(hidden_dim) * static_cast<size_t>(hidden_dim) + static_cast<size_t>(hidden_dim));
    const size_t last = static_cast<size_t>(out_dim) * static_cast<size_t>(hidden_dim) + static_cast<size_t>(out_dim);
    return first + middle + last;
}

inline constexpr size_t mlpWeightHalfCount(const MlpHeader& h) {
    return mlpWeightHalfCount(h.in_dim, h.hidden_dim, h.num_hidden, h.out_dim);
}

} // namespace engine
