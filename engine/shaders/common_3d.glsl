// Canonical 3D Sparse-Brick Explicit MPM Shared Header (Vulkan 1.3 / GLSL 450).
// Every physical quantity is in SI units: metres, kilograms, seconds, pascals, kelvins, joules.
//
// Locked 3D Particle SoA ABI (136 B sim + 16 B render-only, 100% 8/16 B coalesced):
//   px_m     (16 B): xyz = fixed-point pos (11b cell [0..2047] + 21b frac = 0.95 nm @ dx=2 mm)
//                    w   = mat_id(8b) | body_id(10b) | regime_flags(6b) | seed(8b)
//   pv_h     (16 B): xyz = velocity [m/s]; w = h_excess = h - h_293K [J/kg]
//   ph0      (16 B): H[0..3] (3x3 H = F - I, column-major, FP32)
//   ph1      (16 B): H[4..7] (FP32)
//   ph2_s    (16 B): x = H[8]; y = eq_plastic_strain (FP32); z = damage [0..1] or vc (FP32); w = hot_tear/aux
//   pz       (16 B): 8xFP16 via packHalf2x16: [x_alloy, f_1, f_2, f_3, ln_d_um, ln_rho_disl, T_cached_K, oxide_nm]
//   pc0      (16 B): C[0..3] (3x3 affine velocity [1/s], column-major, FP32)
//   pc1      (16 B): C[4..7] (FP32)
//   pc2_f    ( 8 B): x = floatBits(C[8]); y = fiber_tex (2x12b oct unit axis n | 8b strength s)
//   x0_crack (16 B): render-only (never touched by G2P2G): xyz = rest pos X0; w = crack_oct24 | flags8
#ifndef COMMON_3D_GLSL
#define COMMON_3D_GLSL

// -----------------------------------------------------------------------------
// Sparse Brick & Fixed-Point Constants
// -----------------------------------------------------------------------------
#define BRICK_DIM        4u
#define BRICK_SHIFT      2u
#define BRICK_NODES      64u
#define HALO_DIM         7
#define HALO_NODES       343u
#define NEIGHBOR_COUNT   27u
#define NEIGHBOR_CENTER  13u

#define HASH_SIZE        65536u
#define HASH_MASK        0xFFFFu
#define HASH_EMPTY       0xFFFFFFFFu
#define HASH_MAX_PROBE   128u
#define MAX_BRICKS       16384u
#define INVALID_BRICK    0xFFFFFFFFu

#define CELL_BITS        21u
#define CELL_MASK        0x1FFFFFu
#define CELL_SCALE       2097152.0
#define INV_CELL_SCALE   (1.0 / 2097152.0)

#define WG_PARTICLES     256u
#define WG_BRICK         64u
#define TRACE_LEN        65536u

// Material kinds
#define KIND_SOLID       0u
#define KIND_FLUID       1u
#define KIND_GRANULAR    2u

// Particle regime flags (6 bits in px_m.w [18..23])
#define REGIME_FAILED         1u
#define REGIME_MELTED         2u
#define REGIME_RIGID          4u
#define REGIME_SURFACE        8u
#define REGIME_KINETICS_DIRTY 16u
#define REGIME_CRACKED        32u

// Frame flags (U.counts.w)
#define FLAG_TRACK_PEAK_STRESS 1u
#define FLAG_ENABLE_THERMAL    2u
#define FLAG_ENABLE_KINETICS   4u
#define FLAG_ENABLE_FBAR       8u
#define FLAG_PERIODIC_XY         16u
#define FLAG_USE_THERMO_LUT      32u
#define FLAG_LEIDENFROST_QUENCH  64u
#define FLAG_JOHNSON_COOK        128u

// Pass mode constants for multi-pass shaders (passed via push constants)
#define ALLOC_PASS_CLEAR           0u
#define ALLOC_PASS_INSERT_PARTS    1u
#define ALLOC_PASS_EXPAND_HALO     2u
#define ALLOC_PASS_BUILD_NEIGHBORS 3u

#define SORT_PASS_BUILD_KEYS       0u
#define SORT_PASS_BUILD_RUNS       1u
#define SORT_PASS_FINALIZE_ARGS    2u

#define GRID_PASS_SOLVE_AND_CLEAR  0u
#define GRID_PASS_SOLVE_NEIGHBOR   1u
#define GRID_PASS_CLEAR_GACC_ONLY  2u

// Card flags (MaterialGpu3D.meta.w, matching sim_shared.h CardFlags)
#define CARD_FLAG_HAS_LUT           1u
#define CARD_FLAG_HAS_MLP           2u
#define CARD_FLAG_HAS_VALIDATION    4u
#define CARD_FLAG_CUBIC_ANISOTROPIC 8u
#define CARD_FLAG_TAIT_EOS          16u

// Thermodynamic LUT binary ABI constants ("ALUT", version 1)
#define ALUT_FLAG_H_IN_KJ_KG        1u  // Layer 0 .r stored in kJ/kg (multiply by 1000.0 for J/kg)
#define ALUT_FLAG_H_EXCESS_293K     2u  // Layer 0 .r is h_excess = h(T,x) - h(293.15 K, x)

// Kinetics MLP binary ABI constants ("AMLP", version 1: supports 16 -> H -> ... -> 8, H in {16, 24, 32}, num_hidden in [1..3])
#define AMLP_MAGIC                  0x504C4D41u
#define AMLP_HEADER_WORDS           8u
#define AMLP_NORM_WORDS             32u
#define AMLP_WEIGHT_OFFSET          40u
#define AMLP_TOTAL_WORDS            380u
#define AMLP_MAX_HIDDEN             32u
#define AMLP_MAX_WORDS              1500u
#define AMLP_FLAG_RESIDUAL_ENABLED  1u
#define AMLP_FLAG_ACT_SILU          2u  // 0 = tanh, 1 = SiLU

#ifdef GRAPHICS
#define BUF readonly buffer
#else
#define BUF buffer
#endif

// -----------------------------------------------------------------------------
// Uniforms, Materials & Locked Buffer Structures (Unified Set 0 Layout)
// -----------------------------------------------------------------------------
layout(std140, set = 0, binding = 0) uniform FrameUbo3D {
    vec4  grid;         // x = dx [m], y = 1/dx [1/m], z = gravity_mag [m/s^2], w = wallFriction
    vec4  step;         // x = dt [s], y = gridSpeedLimit [m/s], z = probeX [m], w = probeSpeedThresh [m/s]
    uvec4 domain;       // x = gridNx, y = gridNy, z = gridNz, w = particleCount
    uvec4 counts;       // x = maxBricks, y = runCount, z = substep, w = flags
    vec4  visc;         // x = bulkViscQuad (1.5), y = bulkViscLin (0.06), z = stressBandY0 [m], w = stressBandY1 [m]
    vec4  contact;      // x = ambientT_K (293.15), y = singleField (0/1), z = kineticsDt [s], w = thermalSubsteps
    vec4  region;       // x = y0 [m], y = y1 [m], z = z0 [m], w = z1 [m]
    vec4  gravityDir;   // xyz = gravity vector [m/s^2] (e.g. 0,-9.81,0), w = particlesPerCell (8.0 3D / 4.0 SLAB_2D)
    vec4  lutBounds0;   // x = t_min, y = t_max, z = x_min, w = x_max (matching thermo_lut.bin ALUT)
    vec4  lutBounds1;   // x = h_min, y = h_max, z = alutFlags (uintBitsToFloat) / pad0, w = pad1
    vec4  bodyWave[256];// 1024 persistent body pressure-wave speeds c_p [m/s], 4 per vec4
} U;

float bodyWaveSpeed(uint body) {
    uint idx = min(body, 1023u);
    return U.bodyWave[idx >> 2u][idx & 3u];
}

// 128 B (8 x vec4) per material card — locked ABI v1 layout matching sim_shared.h
struct MaterialGpu3D {
    vec4  elast;    // 0..15:    x = rho0 [kg/m^3], y = lambda [Pa], z = mu [Pa], w = bulk_K [Pa]
    vec4  plast;    // 16..31:   x = yield_stress [Pa], y = harden_H [Pa], z = fail_strain, w = dp_alpha
    vec4  therm;    // 32..47:   x = cp [J/(kg*K)], y = k_cond [W/(m*K)], z = alpha_th [1/K], w = T_melt [K]
    vec4  phase;    // 48..63:   x = L_fusion [J/kg], y = tait_B [Pa], z = tait_n, w = visc_eta [Pa*s]
    vec4  kinetics; // 64..79:   x = bain_vol_frac, y = k_trip [1/Pa], z = taylor_quinney [0..1], w = q_inv_damping
    vec4  fracture; // 80..95:   x = Gc_J_m2 [J/m^2], y = jc_D1, z = jc_D2, w = jc_D3
    vec4  cubic_c;  // 96..111:  x = C11 [Pa], y = C12 [Pa], z = C44 [Pa], w = ref_wave_speed [m/s]
    uvec4 meta;     // 112..127: x = kind_u32 (0=SOLID,1=FLUID,2=GRANULAR), y = lut_layer_offset, z = mlp_word_offset, w = flags_u32
};

layout(std430, set = 0, binding = 1) readonly buffer Materials3D {
    MaterialGpu3D mats[];
};

// Locked 136 B Particle SoA (sim buffers) + 16 B render-only x0_crack
layout(std430, set = 0, binding = 2)  BUF PX_M     { uvec4 px_m[]; };
layout(std430, set = 0, binding = 3)  BUF PV_H     { vec4  pv_h[]; };
layout(std430, set = 0, binding = 4)  BUF PH0      { vec4  ph0[]; };
layout(std430, set = 0, binding = 5)  BUF PH1      { vec4  ph1[]; };
layout(std430, set = 0, binding = 6)  BUF PH2_S    { vec4  ph2_s[]; };
layout(std430, set = 0, binding = 7)  BUF PZ       { uvec4 pz[]; };
layout(std430, set = 0, binding = 8)  BUF PC0      { vec4  pc0[]; };
layout(std430, set = 0, binding = 9)  BUF PC1      { vec4  pc1[]; };
layout(std430, set = 0, binding = 10) BUF PC2_F    { uvec2 pc2_f[]; };
layout(std430, set = 0, binding = 11) BUF X0_CRACK { vec4  x0_crack[]; };

// 80 B Sparse Grid Node Accumulator (5 x 16 B, std430)
struct GNode3D {
    vec4  slot0_mv;  // x = mass, yzw = momentum [kg*m/s]
    vec4  slot0_vg;  // x = volume [m^3], yzw = mass gradient [kg/m]
    vec4  slot1_mv;  // x = mass, yzw = momentum [kg*m/s]
    vec4  slot1_vg;  // x = volume [m^3], yzw = mass gradient [kg/m]
    uint  tag0;      // body_id of slot 0 (0 = unclaimed)
    uint  tag1;      // body_id of slot 1 (0 = unclaimed)
    float h_mass;    // sum(w * m * h_excess) [J]
    float kT_sum;    // sum(w * m * T_K) [kg*K]
};

// 32 B Sparse Grid Velocity Record (2 x 16 B, std430)
struct GVel3D {
    vec3 v0;
    uint tag0;
    vec3 v1;
    uint tag1;
};

// 16 B Workgroup Run Descriptor for (brick_id, body_id)
struct BrickRun {
    uint brick_id;
    uint body_id;
    uint runStart;
    uint runCount;
};

// Global Reduction & Indirect Dispatch Counters (std430)
struct Counters3D {
    uint  particleCount;
    uint  activeBrickCount;
    uint  occupiedBrickCount;
    uint  runCount;

    uint  brickOverflow;
    uint  contactOverflow;
    uint  arrival;
    uint  maxSpeedBits;

    uint  maxDispBits;
    uint  maxPlasticBits;
    uint  peakCompressionBits;
    uint  failedCount;

    uint  plasticCount;
    uint  solidCount;
    uint  regionPlastic;
    uint  regionSolids;

    uvec4 gridDispatchArgs;   // (activeBrickCount, 1, 1, 0)
    uvec4 g2p2gDispatchArgs;  // (runCount, 1, 1, 0)
    uvec4 haloDispatchArgs;   // (occupiedBrickCount, 1, 1, 0)

    // Energy & momentum totals (accumulated per frame by stats.comp):
    // [0] mass, [1..3] momentum xyz, [4] kinetic, [5] elastic, [6] thermal, [7] gravitational potential
    float stats[8];
};

layout(std430, set = 0, binding = 12) BUF GAcc3D_Buf     { GNode3D   gacc[]; };
layout(std430, set = 0, binding = 13) BUF GVel3D_Buf     { GVel3D    gvel[]; };
// Per-node thermal scratch: x = h_node [J/kg], y = dh_cond [J/kg], z = T_node [K], w = k_vol_acc [W*m^2/K]
layout(std430, set = 0, binding = 14) BUF GThermal_Buf   { vec4      gthermal[]; };
// Per-node F-bar volumetric averaging: xy = fluid (sum w*(J-1), sum w), zw = intact solid (sum w*(J-1), sum w)
layout(std430, set = 0, binding = 15) BUF GJ3D_Buf       { vec4      gj[]; };

// Sparse-Brick Hash Table, Active List, 27-Neighbor Table & Sort Buffers
layout(std430, set = 0, binding = 16) BUF BrickHash_Buf      { uvec2    brickHash[]; };
layout(std430, set = 0, binding = 17) BUF ActiveBricks_Buf   { uvec4    activeBricks[]; };
layout(std430, set = 0, binding = 18) BUF BrickNeighbors_Buf { uint     brickNeighbors[]; };
layout(std430, set = 0, binding = 19) BUF SortKeys_Buf       { uint     sortKeys[]; };
layout(std430, set = 0, binding = 20) BUF SortIndices_Buf    { uint     sortIndices[]; };
layout(std430, set = 0, binding = 21) BUF BrickRuns_Buf      { BrickRun brickRuns[]; };
layout(std430, set = 0, binding = 22) BUF Counters3D_Buf     { Counters3D counters; };

// Kinetics MLP binary payload (AMLP v1) & 2D RGBA16F Thermodynamic LUT (ALUT v1)
layout(std430, set = 0, binding = 23) readonly buffer KineticsMlp_Buf { uint mlpWords[]; };
layout(set = 0, binding = 24) uniform sampler2DArray thermoLut;

// Stress history trace for headless plate-impact / wave validation gates
layout(std430, set = 0, binding = 25) BUF Trace3D_Buf { vec2 trace[]; };

#ifndef GRAPHICS
layout(push_constant) uniform Push3D {
    uint passMode;       // shader-specific pass selector (ALLOC_PASS_*, SORT_PASS_*, GRID_PASS_*)
    uint substep;        // global substep index
    uint flags;          // bit0 = skipG2P (initial substep P2G only)
    uint aux;            // optional auxiliary count / parameter
} push;
#endif

// -----------------------------------------------------------------------------
// Particle Metadata, Matrix & Microstructure Helpers
// -----------------------------------------------------------------------------
uint matOf(uint packed)     { return packed & 0xFFu; }
uint rawBodyOf(uint packed) { return (packed >> 8u) & 0x3FFu; }
uint bodyOf(uint packed)    { return (U.contact.y != 0.0) ? 1u : max(rawBodyOf(packed), 1u); }
uint regimeOf(uint packed)  { return (packed >> 18u) & 0x3Fu; }
uint seedOf(uint packed)    { return (packed >> 24u) & 0xFFu; }

uint packMeta(uint matId, uint bodyId, uint regime, uint seed) {
    return (matId & 0xFFu) | ((bodyId & 0x3FFu) << 8u) | ((regime & 0x3Fu) << 18u) | ((seed & 0xFFu) << 24u);
}

mat3 loadH(uint idx) {
    vec4 a = ph0[idx];
    vec4 b = ph1[idx];
    float h8 = ph2_s[idx].x;
    return mat3(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, h8);
}

void storeH(uint idx, mat3 H, inout vec4 ph2s) {
    ph0[idx] = vec4(H[0][0], H[0][1], H[0][2], H[1][0]);
    ph1[idx] = vec4(H[1][1], H[1][2], H[2][0], H[2][1]);
    ph2s.x   = H[2][2];
}

mat3 loadC(uint idx) {
    vec4 a = pc0[idx];
    vec4 b = pc1[idx];
    float c8 = uintBitsToFloat(pc2_f[idx].x);
    return mat3(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c8);
}

void storeC(uint idx, mat3 C, uint fiberTex) {
    pc0[idx]   = vec4(C[0][0], C[0][1], C[0][2], C[1][0]);
    pc1[idx]   = vec4(C[1][1], C[1][2], C[2][0], C[2][1]);
    pc2_f[idx] = uvec2(floatBitsToUint(C[2][2]), fiberTex);
}

// Microstructure state unpacked from uvec4 pz (8 x FP16)
struct MicroState {
    float x_alloy;
    float f_1;          // e.g. austenite
    float f_2;          // e.g. martensite
    float f_3;          // e.g. pearlite / bainite
    float ln_d_um;      // ln(grain_d / 1 um)
    float ln_rho_disl;  // ln(rho_disl / 1 m^-2)
    float T_cached_K;   // cached temperature [K]
    float oxide_nm;     // surface oxide thickness [nm]
};

MicroState unpackPz(uvec4 packed) {
    vec2 p0 = unpackHalf2x16(packed.x);
    vec2 p1 = unpackHalf2x16(packed.y);
    vec2 p2 = unpackHalf2x16(packed.z);
    vec2 p3 = unpackHalf2x16(packed.w);
    MicroState ms;
    ms.x_alloy     = p0.x;
    ms.f_1         = p0.y;
    ms.f_2         = p1.x;
    ms.f_3         = p1.y;
    ms.ln_d_um     = p2.x;
    ms.ln_rho_disl = p2.y;
    ms.T_cached_K  = p3.x;
    ms.oxide_nm    = p3.y;
    return ms;
}

uvec4 packPz(MicroState ms) {
    return uvec4(
        packHalf2x16(vec2(ms.x_alloy, ms.f_1)),
        packHalf2x16(vec2(ms.f_2, ms.f_3)),
        packHalf2x16(vec2(ms.ln_d_um, ms.ln_rho_disl)),
        packHalf2x16(vec2(ms.T_cached_K, ms.oxide_nm))
    );
}

// -----------------------------------------------------------------------------
// Fixed-Point Coordinates & 24-Bit Morton Sparse-Brick Hashing
// -----------------------------------------------------------------------------
vec3 positionMetres(uvec3 xu) {
    return vec3(xu) * (U.grid.x * INV_CELL_SCALE);
}

void gridCoords3D(uvec3 xu, out ivec3 base, out vec3 fx) {
    ivec3 cell = ivec3(xu >> CELL_BITS);
    vec3 f = vec3(xu & CELL_MASK) * INV_CELL_SCALE;
    base = cell - ivec3(lessThan(f, vec3(0.5)));
    fx = f + vec3(cell - base);
}

uint part1By2_8(uint x) {
    x &= 0xFFu;
    x = (x | (x << 8u)) & 0x00F00Fu;
    x = (x | (x << 4u)) & 0x0C30C3u;
    x = (x | (x << 2u)) & 0x249249u;
    return x;
}

uint morton3D_24(uvec3 b) {
    return part1By2_8(b.x) | (part1By2_8(b.y) << 1u) | (part1By2_8(b.z) << 2u);
}

uint hashMorton24(uint key) {
    key ^= key >> 16u;
    key *= 0x7FEB352Du;
    key ^= key >> 15u;
    key *= 0x846CA68Bu;
    key ^= key >> 16u;
    return key & HASH_MASK;
}

// Read-only lookup in brickHash (safe after brick_alloc barrier)
uint hashLookupBrick(uint mortonKey) {
    uint slot = hashMorton24(mortonKey);
    for (uint probe = 0u; probe < HASH_MAX_PROBE; ++probe) {
        uvec2 entry = brickHash[slot];
        if (entry.x == mortonKey) return entry.y;
        if (entry.x == HASH_EMPTY) return INVALID_BRICK;
        slot = (slot + 1u) & HASH_MASK;
    }
    return INVALID_BRICK;
}

uint neighborIndex(ivec3 off) {
    return uint((off.z + 1) * 9 + (off.y + 1) * 3 + (off.x + 1));
}

// Resolve a world-grid node offset relative to brickOrigin = brickCoord * 4 using brickNeighbors[].
// Valid for rel in [-4, 7]^3; G2P2G 7x7x7 halo uses rel in [-1, 5]^3.
bool resolveBrickNode(uint brickIdx, ivec3 rel, out uint globalNode) {
    ivec3 nbOff = ivec3(
        rel.x < 0 ? -1 : (rel.x >= 4 ? 1 : 0),
        rel.y < 0 ? -1 : (rel.y >= 4 ? 1 : 0),
        rel.z < 0 ? -1 : (rel.z >= 4 ? 1 : 0)
    );
    ivec3 inBrick = rel - nbOff * 4;
    if (any(lessThan(inBrick, ivec3(0))) || any(greaterThanEqual(inBrick, ivec3(4)))) {
        globalNode = 0u;
        return false;
    }
    uint nbBrick = brickNeighbors[brickIdx * NEIGHBOR_COUNT + neighborIndex(nbOff)];
    if (nbBrick == INVALID_BRICK) {
        globalNode = 0u;
        return false;
    }
    uint localNode = uint((inBrick.z << 4) | (inBrick.y << 2) | inBrick.x);
    globalNode = nbBrick * BRICK_NODES + localNode;
    return true;
}

int fbarGroup3D(MaterialGpu3D M, uint regime) {
    if ((U.counts.w & FLAG_ENABLE_FBAR) == 0u) return -1;
    uint kind = M.meta.x;
    if (kind == KIND_FLUID) return 0;
    if (kind == KIND_SOLID && (regime & REGIME_FAILED) == 0u) return 1;
    return -1;
}

// -----------------------------------------------------------------------------
// Octahedral Unit-Vector Pack / Unpack (2x12b oct normal + 8b texture strength)
// -----------------------------------------------------------------------------
vec2 octEncode(vec3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    vec3 p = (l1 > 1e-12) ? (n / l1) : vec3(0.0, 0.0, 1.0);
    if (p.z < 0.0) {
        vec2 sgn = vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p.xy = (1.0 - abs(p.yx)) * sgn;
    }
    return p.xy;
}

vec3 octDecode(vec2 e) {
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        vec2 sgn = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * sgn;
    }
    float len = length(v);
    return (len > 1e-12) ? (v / len) : vec3(0.0, 0.0, 1.0);
}

uint packFiberTex(vec3 axis, float strength) {
    vec2 e = clamp(octEncode(axis) * 0.5 + 0.5, 0.0, 1.0);
    uint qx = uint(round(e.x * 4095.0)) & 0xFFFu;
    uint qy = uint(round(e.y * 4095.0)) & 0xFFFu;
    uint qs = uint(round(clamp(strength, 0.0, 1.0) * 255.0)) & 0xFFu;
    return qx | (qy << 12u) | (qs << 24u);
}

void unpackFiberTex(uint packed, out vec3 axis, out float strength) {
    vec2 e = vec2(float(packed & 0xFFFu), float((packed >> 12u) & 0xFFFu)) * (2.0 / 4095.0) - 1.0;
    axis = octDecode(e);
    strength = float((packed >> 24u) & 0xFFu) * (1.0 / 255.0);
}

// -----------------------------------------------------------------------------
// Cancellation-Free 3x3 Math, Polar Decomposition & Symmetric 3x3 Eigensolver
// -----------------------------------------------------------------------------
mat3 diag3(vec3 v) {
    return mat3(v.x, 0.0, 0.0, 0.0, v.y, 0.0, 0.0, 0.0, v.z);
}

// Safe log(1 + x) and exp(x) - 1 clamped at 1 + x >= 1e-6 (zero cancellation for tiny strains)
float log1pS(float x) {
    float xc = max(x, -1.0 + 1e-6);
    if (abs(xc) < 1e-3) {
        return xc * (1.0 - xc * (0.5 - xc * (0.3333333333 - 0.25 * xc)));
    }
    return log(1.0 + xc);
}

float expm1S(float x) {
    float xc = clamp(x, -20.0, 20.0);
    if (abs(xc) < 1e-3) {
        return xc * (1.0 + xc * (0.5 + xc * (0.1666666667 + 0.0416666667 * xc)));
    }
    return exp(xc) - 1.0;
}

// Exact det(I + H) - 1 without subtracting 1.0
float jMinusOne3(mat3 H) {
    float i1 = H[0][0] + H[1][1] + H[2][2];
    float m01 = H[0][0] * H[1][1] - H[1][0] * H[0][1];
    float m12 = H[1][1] * H[2][2] - H[2][1] * H[1][2];
    float m20 = H[2][2] * H[0][0] - H[0][2] * H[2][0];
    float i3 = determinant(H);
    return i1 + (m01 + m12 + m20) + i3;
}

// Unit quaternion helpers: q = (qx, qy, qz, qw)
vec4 quatMul(vec4 a, vec4 b) {
    return vec4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

// Exact R(q) - I without subtracting 1.0 (full 24-bit mantissa precision for small angles)
mat3 quatToRmI(vec4 q) {
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    return mat3(
        -2.0 * (yy + zz),  2.0 * (xy + wz),  2.0 * (xz - wy),
         2.0 * (xy - wz), -2.0 * (xx + zz),  2.0 * (yz + wx),
         2.0 * (xz + wy),  2.0 * (yz - wx), -2.0 * (xx + yy)
    );
}

// Symmetric 3x3 cyclic Jacobi eigensolver: A = V * diag(evals) * V^T, det(V) = +1.
// Uses pure algebraic Givens rotations: ZERO atan(0, 0) UB, exact on degenerate eigenvalues.
void jacobiRotate(inout mat3 A, inout mat3 V, int p, int q, int r) {
    float apq = A[q][p];
    float app = A[p][p];
    float aqq = A[q][q];
    if (abs(apq) <= 1e-12 * (abs(app) + abs(aqq)) + 1e-30) return;

    float tau = (aqq - app) / (2.0 * apq);
    float t;
    if (abs(tau) > 1e10) {
        t = 0.5 / tau;
    } else {
        float root = sqrt(1.0 + tau * tau);
        t = (tau >= 0.0) ? (1.0 / (tau + root)) : (-1.0 / (-tau + root));
    }
    float c = inversesqrt(1.0 + t * t);
    float s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[q][p] = 0.0;
    A[p][q] = 0.0;

    float arp = A[p][r];
    float arq = A[q][r];
    float nrp = c * arp - s * arq;
    float nrq = s * arp + c * arq;
    A[p][r] = nrp; A[r][p] = nrp;
    A[q][r] = nrq; A[r][q] = nrq;

    vec3 vp = V[p];
    vec3 vq = V[q];
    V[p] = c * vp - s * vq;
    V[q] = s * vp + c * vq;
}

void eigSym3(mat3 A_in, out vec3 evals, out mat3 V) {
    // Symmetrize defensively
    mat3 A = 0.5 * (A_in + transpose(A_in));
    V = mat3(1.0);
    for (int sweep = 0; sweep < 6; ++sweep) {
        jacobiRotate(A, V, 0, 1, 2);
        jacobiRotate(A, V, 0, 2, 1);
        jacobiRotate(A, V, 1, 2, 0);
    }
    evals = vec3(A[0][0], A[1][1], A[2][2]);
}

// Re-orthogonalize an SO(3) matrix cleanly from two dominant columns (fallback for near-singular F)
mat3 makeSO3(mat3 U_in, vec3 sig) {
    // Identify smallest singular value index to rebuild via cross product
    int kMin = (sig.x <= sig.y && sig.x <= sig.z) ? 0 : ((sig.y <= sig.z) ? 1 : 2);
    int i0 = (kMin + 1) % 3;
    int i1 = (kMin + 2) % 3;

    vec3 c0 = U_in[i0];
    float l0 = length(c0);
    c0 = (l0 > 1e-12) ? (c0 / l0) : vec3(1.0, 0.0, 0.0);

    vec3 c1 = U_in[i1] - dot(U_in[i1], c0) * c0;
    float l1 = length(c1);
    if (l1 <= 1e-12) {
        vec3 alt = (abs(c0.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        c1 = normalize(cross(c0, alt));
    } else {
        c1 /= l1;
    }
    vec3 c2 = cross(c0, c1);

    mat3 Q;
    Q[i0]   = c0;
    Q[i1]   = c1;
    Q[kMin] = c2;
    return Q;
}

// Cancellation-free 3x3 polar + principal Hencky log-strain decomposition of F = I + H:
//   F = (I + RmI) * V * diag(exp(eps)) * V^T
// Small/moderate ||H||_F < 0.5 uses cancellation-free quaternion polar iteration on H;
// large ||H||_F >= 0.5 uses exact Jacobi SVD on F^T F (immune to 180-deg rotation saddles).
void henckyFromH3(mat3 H, out mat3 RmI, out mat3 V, out vec3 eps) {
    float hNorm2 = dot(H[0], H[0]) + dot(H[1], H[1]) + dot(H[2], H[2]);
    if (hNorm2 < 0.25) {
        vec4 q = vec4(0.0, 0.0, 0.0, 1.0);
        mat3 E = H;
        RmI = mat3(0.0);
        for (int it = 0; it < 6; ++it) {
            RmI = quatToRmI(q);
            E = H + transpose(RmI) + transpose(RmI) * H;
            vec3 skew = vec3(E[1][2] - E[2][1], E[2][0] - E[0][2], E[0][1] - E[1][0]);
            float sk2 = dot(skew, skew);
            if (sk2 < 1e-16) break;
            float denom = max(2.0 + E[0][0] + E[1][1] + E[2][2], 0.5);
            vec3 w = skew / denom;
            float ang = length(w);
            float halfAng = 0.5 * ang;
            float s = (halfAng < 1e-3) ? (0.5 * (1.0 - halfAng * halfAng * 0.1666666667)) : (sin(halfAng) / ang);
            vec4 dq = vec4(w * s, cos(halfAng));
            q = normalize(quatMul(q, dq));
        }
        RmI = quatToRmI(q);
        E = H + transpose(RmI) + transpose(RmI) * H;
        vec3 e;
        eigSym3(E, e, V);
        eps = vec3(log1pS(e.x), log1pS(e.y), log1pS(e.z));
    } else {
        mat3 F = mat3(1.0) + H;
        mat3 C_rt = transpose(F) * F;
        vec3 s2;
        eigSym3(C_rt, s2, V);
        vec3 sig = sqrt(max(s2, vec3(1e-12)));
        mat3 U_raw = F * V * diag3(1.0 / sig);
        mat3 U_so3 = makeSO3(U_raw, sig);
        mat3 R = U_so3 * transpose(V);
        RmI = R - mat3(1.0);
        eps = vec3(log1pS(sig.x - 1.0), log1pS(sig.y - 1.0), log1pS(sig.z - 1.0));
    }
}

// Inverse reconstruction: H = R * S - I = SmI + RmI * SmI + RmI (zero cancellation)
mat3 hFromHencky3(mat3 RmI, mat3 V, vec3 eps) {
    mat3 SmI = V * diag3(vec3(expm1S(eps.x), expm1S(eps.y), expm1S(eps.z))) * transpose(V);
    return SmI + RmI * SmI + RmI;
}

// 3D Hencky Kirchhoff stress: tau = U * diag(2*mu*eps + lambda*tr(eps)) * U^T, U = (I + RmI) * V
mat3 henckyTau3(float lambda, float mu, mat3 RmI, mat3 V, vec3 eps) {
    mat3 U_rot = (mat3(1.0) + RmI) * V;
    float tr = eps.x + eps.y + eps.z;
    vec3 principal = 2.0 * mu * eps + vec3(lambda * tr);
    return U_rot * diag3(principal) * transpose(U_rot);
}

// Lode angle invariant cos(3 * theta_L) in [-1, 1] from principal deviatoric strain/stress
// (+1 = uniaxial tension, 0 = pure shear, -1 = uniaxial compression)
float lodeCos3(vec3 dev) {
    float n2 = dot(dev, dev);
    if (n2 < 1e-24) return 0.0;
    float denom = n2 * sqrt(n2);
    return clamp(7.3484692283 * (dev.x * dev.y * dev.z) / denom, -1.0, 1.0);
}

// -----------------------------------------------------------------------------
// 3D Constitutive Models: Tait Liquid (Zero-Cancellation), Hencky/J2, Drucker-Prager
// -----------------------------------------------------------------------------

// Taylor-expanded Tait liquid pressure & strain energy density (zero hydrostatic cancellation!).
// For p(J) = B * (J^-n - 1), J = 1 + c (c <= 0 in compression, liquids carry no tension):
//   Psi(1 + c) = B * c^2 * [n/2 - n(n+1)/6 * c + n(n+1)(n+2)/24 * c^2 - n(n+1)(n+2)(n+3)/120 * c^3]
void taitFluidEOS(float jm1, float n, float B, float bulkK, out float p, out float energy) {
    float c = min(jm1, 0.0);
    if (n > 0.0 && B > 0.0) {
        float lj = log1pS(c);
        p = B * expm1S(-n * lj);
        if (abs(c) < 2e-2) {
            float c0 = 0.5 * n;
            float c1 = -c0 * (n + 1.0) * 0.3333333333;
            float c2 = -c1 * (n + 2.0) * 0.25;
            float c3 = -c2 * (n + 3.0) * 0.2;
            float c4 = -c3 * (n + 4.0) * 0.1666666667;
            energy = B * c * c * (c0 + c * (c1 + c * (c2 + c * (c3 + c * c4))));
        } else if (abs(n - 1.0) < 1e-4) {
            energy = B * (c - lj);
        } else {
            energy = B * (expm1S((1.0 - n) * lj) / (n - 1.0) + c);
        }
    } else {
        p = -bulkK * c;
        energy = 0.5 * bulkK * c * c;
    }
}

// Pure elastic 3D Kirchhoff stress & stored elastic energy density (used by stats.comp & diagnostics)
mat3 elasticTau3(MaterialGpu3D M, mat3 H, out float energy) {
    uint kind = M.meta.x;
    float jm1 = jMinusOne3(H);
    if (kind == KIND_FLUID) {
        float p;
        taitFluidEOS(jm1, M.phase.z, M.phase.y, M.elast.w, p, energy);
        float J = max(1.0 + min(jm1, 0.0), 1e-6);
        return mat3(-p * J);
    }
    mat3 RmI, V;
    vec3 eps;
    henckyFromH3(H, RmI, V, eps);
    float lambda = M.elast.y, mu = M.elast.z;
    float tr = eps.x + eps.y + eps.z;
    energy = mu * dot(eps, eps) + 0.5 * lambda * tr * tr;
    return henckyTau3(lambda, mu, RmI, V, eps);
}

// Exact 3D J2 radial return in principal log-strain space with consistent linear hardening factor
// 3*mu / (3*mu + H_eff). Returns plastic dissipation density dw_p [J/m^3].
float j2RadialReturn3D(
    inout vec3 eps,
    inout float eqPlast,
    float mu,
    float yield0,
    float hardeningH,
    float yieldResidual,
    out float sigmaVM_out,
    out float lode_out
) {
    float tr = eps.x + eps.y + eps.z;
    vec3 dev = eps - vec3(tr * 0.3333333333);
    float dn = length(dev);
    lode_out = lodeCos3(dev);

    const float SQRT6 = 2.4494897428;
    float sigmaVM_trial = SQRT6 * mu * dn;
    sigmaVM_out = sigmaVM_trial;
    if (yield0 <= 0.0 || mu <= 0.0) return 0.0;

    float scaleR = max(1.0 + clamp(yieldResidual, -0.75, 3.0), 0.25);
    float sy = max((yield0 + hardeningH * eqPlast) * scaleR, 1.0);
    if (sigmaVM_trial <= sy || dn <= 1e-12) return 0.0;

    float hEff = max(hardeningH * scaleR, 0.0);
    float denom = max(3.0 * mu + hEff, 1e-12);
    // Consistent hardening factor: 3*mu / (3*mu + H_eff)
    float dEp = (sigmaVM_trial - sy) / denom;
    float sigmaVM_new = sigmaVM_trial - 3.0 * mu * dEp;
    float shrink = clamp(sigmaVM_new / sigmaVM_trial, 0.0, 1.0);

    dev *= shrink;
    eps = vec3(tr * 0.3333333333) + dev;
    eqPlast += dEp;
    sigmaVM_out = sigmaVM_new;
    return 0.5 * (sy + sigmaVM_new) * dEp;
}

// Exact 3D Drucker-Prager return in log-strain space (Klar et al. 2016 + Tampubolon volume correction)
void druckerPrager3D(inout vec3 eps, inout float vc, float lambda, float mu, float alpha) {
    vec3 eps0 = eps;
    eps = eps0 + vec3(vc * 0.3333333333);
    float tr = eps.x + eps.y + eps.z;
    if (tr >= 0.0) {
        eps = vec3(0.0);
    } else {
        vec3 dev = eps - vec3(tr * 0.3333333333);
        float ehn = length(dev);
        float bulkFactor = (3.0 * lambda + 2.0 * mu) / max(2.0 * mu, 1e-12);
        float dg = ehn + bulkFactor * tr * alpha;
        if (dg > 0.0 && ehn > 1e-12) {
            float keep = max(ehn - dg, 0.0) / ehn;
            eps = vec3(tr * 0.3333333333) + dev * keep;
        }
    }
    float tr0 = eps0.x + eps0.y + eps0.z;
    float tr1 = eps.x + eps.y + eps.z;
    vc = clamp(vc + tr0 - tr1, -1.0, 1.0);
}

// -----------------------------------------------------------------------------
// Exact Exponential-Integrator Microstructure Kinetics + Portable FP16 MLP
// -----------------------------------------------------------------------------

// Unconditionally stable exact exponential integrator:
//   z <- z_inf + (z - z_inf) * exp(-dt * tau_inv)
float expIntegrate(float z, float zInf, float tauInv, float dt) {
    float decay = exp(-max(tauInv, 0.0) * max(dt, 0.0));
    return zInf + (z - zInf) * decay;
}

float silu(float x) {
    return x / (1.0 + exp(-clamp(x, -20.0, 20.0)));
}

// Hidden-layer activation selected by AMLP_FLAG_ACT_SILU (bit 1): 0 = tanh, 1 = SiLU
float mlpActivate(float x, uint mlpFlags) {
    if ((mlpFlags & AMLP_FLAG_ACT_SILU) != 0u) {
        return silu(x);
    }
    return tanh(clamp(x, -20.0, 20.0));
}

float softplus(float x) {
    if (x > 20.0) return x;
    if (x < -20.0) return 0.0;
    return log(1.0 + exp(x));
}

// Compute exact word length of an AMLP v1 payload from header (hDim even <= 32, nHid in [1..3])
uint amlpWordCount(uint hDim, uint nHid) {
    uint halfH = hDim >> 1u;
    uint w = AMLP_WEIGHT_OFFSET;
    w += hDim * 8u + halfH;                             // Layer 0: 16 -> hDim
    if (nHid > 1u) {
        w += (nHid - 1u) * (hDim * halfH + halfH);      // Hidden layers: hDim -> hDim
    }
    w += 8u * halfH + 4u;                               // Output layer: hDim -> 8
    return w;
}

// Evaluate portable FP16 residual MLP (16 -> H^nHid -> 8, H in {16, 24, 32}) from AMLP binary payload
// using unpackHalf2x16 (zero 16-bit storage extensions required).
// Returns true if residual MLP was active and outputs populated; false for zero-residual stub.
bool evalKineticsMlp(uint wordOffset, float xIn[16], out float yOut[8]) {
    for (int o = 0; o < 8; ++o) yOut[o] = 0.0;
    if (mlpWords.length() < wordOffset + AMLP_WEIGHT_OFFSET) return false;
    uint magic = mlpWords[wordOffset + 0u];
    uint hDim  = mlpWords[wordOffset + 3u];
    uint nHid  = mlpWords[wordOffset + 4u];
    uint flags = mlpWords[wordOffset + 6u];
    if (magic != AMLP_MAGIC || (flags & AMLP_FLAG_RESIDUAL_ENABLED) == 0u) return false;
    if (hDim == 0u || hDim > AMLP_MAX_HIDDEN || (hDim & 1u) != 0u || nHid == 0u || nHid > 3u) return false;
    uint totalWords = amlpWordCount(hDim, nHid);
    if (mlpWords.length() < wordOffset + totalWords) return false;

    // Normalize 16 inputs using header mean/scale (clamped to [-8, 8] per baker/schema.md §3.2)
    float h0[16];
    for (int i = 0; i < 16; ++i) {
        float mean  = uintBitsToFloat(mlpWords[wordOffset + AMLP_HEADER_WORDS + uint(i)]);
        float scale = uintBitsToFloat(mlpWords[wordOffset + AMLP_HEADER_WORDS + 16u + uint(i)]);
        h0[i] = (abs(scale) > 1e-12) ? clamp((xIn[i] - mean) / scale, -8.0, 8.0) : 0.0;
    }

    // Layer 0: 16 -> hDim
    uint halfH = hDim >> 1u;
    uint wBase = wordOffset + AMLP_WEIGHT_OFFSET;
    uint bBase = wBase + hDim * 8u;
    float cur[AMLP_MAX_HIDDEN];
    float nxt[AMLP_MAX_HIDDEN];
    for (uint row = 0u; row < hDim; ++row) {
        uint rowOff = wBase + row * 8u;
        float acc = 0.0;
        for (int k = 0; k < 8; ++k) {
            vec2 w2 = unpackHalf2x16(mlpWords[rowOff + uint(k)]);
            acc += w2.x * h0[2 * k] + w2.y * h0[2 * k + 1];
        }
        vec2 b2 = unpackHalf2x16(mlpWords[bBase + (row >> 1u)]);
        float bias = ((row & 1u) == 0u) ? b2.x : b2.y;
        cur[row] = mlpActivate(acc + bias, flags);
    }

    // Additional hidden layers: hDim -> hDim
    for (uint hl = 1u; hl < nHid; ++hl) {
        wBase = bBase + halfH;
        bBase = wBase + hDim * halfH;
        for (uint row = 0u; row < hDim; ++row) {
            uint rowOff = wBase + row * halfH;
            float acc = 0.0;
            for (uint k = 0u; k < halfH; ++k) {
                vec2 w2 = unpackHalf2x16(mlpWords[rowOff + k]);
                acc += w2.x * cur[2u * k] + w2.y * cur[2u * k + 1u];
            }
            vec2 b2 = unpackHalf2x16(mlpWords[bBase + (row >> 1u)]);
            float bias = ((row & 1u) == 0u) ? b2.x : b2.y;
            nxt[row] = mlpActivate(acc + bias, flags);
        }
        for (uint r = 0u; r < hDim; ++r) cur[r] = nxt[r];
    }

    // Output layer: hDim -> 8
    wBase = bBase + halfH;
    bBase = wBase + 8u * halfH;
    for (uint row = 0u; row < 8u; ++row) {
        uint rowOff = wBase + row * halfH;
        float acc = 0.0;
        for (uint k = 0u; k < halfH; ++k) {
            vec2 w2 = unpackHalf2x16(mlpWords[rowOff + k]);
            acc += w2.x * cur[2u * k] + w2.y * cur[2u * k + 1u];
        }
        vec2 b2 = unpackHalf2x16(mlpWords[bBase + (row >> 1u)]);
        float bias = ((row & 1u) == 0u) ? b2.x : b2.y;
        yOut[row] = acc + bias;
    }
    return true;
}

// Half-texel centered normalized coordinates (baker/schema.md §2.3):
// Eliminates boundary bias under VK_FILTER_LINEAR + VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE.
vec2 thermoLutTexCoords(float uNorm, float vNorm) {
    ivec2 sz = max(textureSize(thermoLut, 0).xy, ivec2(1));
    float w = float(sz.x);
    float h = float(sz.y);
    float uTex = (0.5 + clamp(uNorm, 0.0, 1.0) * (w - 1.0)) / w;
    float vTex = (0.5 + clamp(vNorm, 0.0, 1.0) * (h - 1.0)) / h;
    return vec2(uTex, vTex);
}

// Hardware RGBA16F forward LUT lookup indexed by (u_T, v_x) matching thermo_lut.bin (ALUT v1):
//   Layer +0: (H [J/kg, or kJ/kg when ALUT_FLAG_H_IN_KJ_KG set], (use sampleThermoLutByH for T_inv_K), f_liq, rho_kg_m3)
//   Layer +1: (E_GPa, nu, alpha_1e5_K, k_W_mK)
//   Layer +2: (f_aust_eq, f_ferr_pearl_eq, f_cem_intermet_eq, dG_driving_kJ_mol)
vec4 sampleThermoLut(float T_K, float xAlloy, float layerIdx) {
    float uT = clamp((T_K - U.lutBounds0.x) / max(U.lutBounds0.y - U.lutBounds0.x, 1e-6), 0.0, 1.0);
    float vX = (U.lutBounds0.w > U.lutBounds0.z)
        ? clamp((xAlloy - U.lutBounds0.z) / max(U.lutBounds0.w - U.lutBounds0.z, 1e-6), 0.0, 1.0)
        : 0.0;
    vec2 uv = thermoLutTexCoords(uT, vX);
    return textureLod(thermoLut, vec3(uv, layerIdx), 0.0);
}

// Forward Layer 0 lookup indexed by (u_T, v_x) applying ALUT_FLAG_H_IN_KJ_KG (* 1000.0) to .x (H -> J/kg).
vec4 sampleThermoLutLayer0(float T_K, float xAlloy, float layerOffset, uint alutFlags) {
    vec4 t0 = sampleThermoLut(T_K, xAlloy, layerOffset);
    if ((alutFlags & ALUT_FLAG_H_IN_KJ_KG) != 0u) {
        t0.x *= 1000.0;
    }
    return t0;
}

vec4 sampleThermoLutLayer0(float T_K, float xAlloy, float layerOffset) {
    return sampleThermoLutLayer0(T_K, xAlloy, layerOffset, floatBitsToUint(U.lutBounds1.z));
}

// Inverse Layer 0 lookup indexed by (u_H, v_x) matching baker/schema.md §2.4:
//   Channel .y returns T_inv_K(hExcess, xAlloy) [K].
vec4 sampleThermoLutByH(float hExcess, float xAlloy, float layerOffset) {
    float uH = clamp((hExcess - U.lutBounds1.x) / max(U.lutBounds1.y - U.lutBounds1.x, 1e-6), 0.0, 1.0);
    float vX = (U.lutBounds0.w > U.lutBounds0.z)
        ? clamp((xAlloy - U.lutBounds0.z) / max(U.lutBounds0.w - U.lutBounds0.z, 1e-6), 0.0, 1.0)
        : 0.0;
    vec2 uv = thermoLutTexCoords(uH, vX);
    return textureLod(thermoLut, vec3(uv, layerOffset), 0.0);
}

#endif // COMMON_3D_GLSL
