#include "engine/card.h"
#include "engine/fem_3d.h"
#include "engine/rhi.h"
#include "engine/sim.h"
#include "engine/sim_shared.h"

#if defined(ENGINE_HAS_LEVELS) && __has_include("engine/levels.h")
#include "engine/levels.h"
#define VERIFY_WITH_LEVELS 1
#else
#define VERIFY_WITH_LEVELS 0
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Compiled with: glslc --target-env=vulkan1.3 -O -mfmt=c smoke.comp
// Computes: dst.data[idx] = src.data[idx] * pc.scale + pc.bias (local_size_x = 64)
constexpr uint32_t kSmokeComputeSpirv[] = {
    0x07230203, 0x00010600, 0x000d000b, 0x00000035, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000014, 0x00000021,
    0x00000026, 0x00060010, 0x00000004, 0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00040047,
    0x0000000b, 0x0000000b, 0x0000001c, 0x00030047, 0x00000012, 0x00000002, 0x00050048, 0x00000012,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000012, 0x00000001, 0x00000023, 0x00000004,
    0x00050048, 0x00000012, 0x00000002, 0x00000023, 0x00000008, 0x00040047, 0x0000001e, 0x00000006,
    0x00000004, 0x00030047, 0x0000001f, 0x00000002, 0x00040048, 0x0000001f, 0x00000000, 0x00000019,
    0x00050048, 0x0000001f, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000021, 0x00000019,
    0x00040047, 0x00000021, 0x00000021, 0x00000001, 0x00040047, 0x00000021, 0x00000022, 0x00000000,
    0x00040047, 0x00000023, 0x00000006, 0x00000004, 0x00030047, 0x00000024, 0x00000002, 0x00040048,
    0x00000024, 0x00000000, 0x00000018, 0x00050048, 0x00000024, 0x00000000, 0x00000023, 0x00000000,
    0x00030047, 0x00000026, 0x00000018, 0x00040047, 0x00000026, 0x00000021, 0x00000000, 0x00040047,
    0x00000026, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000009, 0x00000006, 0x00000003,
    0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001,
    0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d, 0x00000001, 0x00000006,
    0x00030016, 0x00000011, 0x00000020, 0x0005001e, 0x00000012, 0x00000006, 0x00000011, 0x00000011,
    0x00040020, 0x00000013, 0x00000009, 0x00000012, 0x0004003b, 0x00000013, 0x00000014, 0x00000009,
    0x00040015, 0x00000015, 0x00000020, 0x00000001, 0x0004002b, 0x00000015, 0x00000016, 0x00000000,
    0x00040020, 0x00000017, 0x00000009, 0x00000006, 0x00020014, 0x0000001a, 0x0003001d, 0x0000001e,
    0x00000011, 0x0003001e, 0x0000001f, 0x0000001e, 0x00040020, 0x00000020, 0x0000000c, 0x0000001f,
    0x0004003b, 0x00000020, 0x00000021, 0x0000000c, 0x0003001d, 0x00000023, 0x00000011, 0x0003001e,
    0x00000024, 0x00000023, 0x00040020, 0x00000025, 0x0000000c, 0x00000024, 0x0004003b, 0x00000025,
    0x00000026, 0x0000000c, 0x00040020, 0x00000028, 0x0000000c, 0x00000011, 0x0004002b, 0x00000015,
    0x0000002b, 0x00000001, 0x00040020, 0x0000002c, 0x00000009, 0x00000011, 0x0004002b, 0x00000015,
    0x00000030, 0x00000002, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006,
    0x0000000f, 0x0000000e, 0x00050041, 0x00000017, 0x00000018, 0x00000014, 0x00000016, 0x0004003d,
    0x00000006, 0x00000019, 0x00000018, 0x000500b0, 0x0000001a, 0x0000001b, 0x0000000f, 0x00000019,
    0x000300f7, 0x0000001d, 0x00000000, 0x000400fa, 0x0000001b, 0x0000001c, 0x0000001d, 0x000200f8,
    0x0000001c, 0x00060041, 0x00000028, 0x00000029, 0x00000026, 0x00000016, 0x0000000f, 0x0004003d,
    0x00000011, 0x0000002a, 0x00000029, 0x00050041, 0x0000002c, 0x0000002d, 0x00000014, 0x0000002b,
    0x0004003d, 0x00000011, 0x0000002e, 0x0000002d, 0x00050085, 0x00000011, 0x0000002f, 0x0000002a,
    0x0000002e, 0x00050041, 0x0000002c, 0x00000031, 0x00000014, 0x00000030, 0x0004003d, 0x00000011,
    0x00000032, 0x00000031, 0x00050081, 0x00000011, 0x00000033, 0x0000002f, 0x00000032, 0x00060041,
    0x00000028, 0x00000034, 0x00000021, 0x00000016, 0x0000000f, 0x0003003e, 0x00000034, 0x00000033,
    0x000200f9, 0x0000001d, 0x000200f8, 0x0000001d, 0x000100fd, 0x00010038
};

struct SmokePushConstants {
    uint32_t count;
    float scale;
    float bias;
};
static_assert(sizeof(SmokePushConstants) == 12);

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("Self-test assertion failed: " + msg);
}

void expectThrows(const std::function<void()>& fn, const std::string& label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error("Expected rejection/exception for case: " + label);
    }
}

std::filesystem::path resolveRuntimePath(const std::filesystem::path& rel, const std::filesystem::path& exe_dir) {
    if (rel.is_absolute() || std::filesystem::exists(rel)) return rel;
    const std::filesystem::path candidates[] = {
        exe_dir / rel,
        exe_dir.parent_path() / rel,
        exe_dir.parent_path().parent_path() / rel,
        exe_dir.parent_path().parent_path().parent_path() / rel,
    };
    for (const auto& c : candidates) {
        if (!c.empty() && std::filesystem::exists(c)) return c;
    }
    return rel;
}

void runAbiSelfTests() {
    using namespace engine;
    std::printf("[verify] 1/4 Running locked 3D ABI checks...\n");

    require(sizeof(ParticleSoA) == 136, "ParticleSoA != 136 B");
    require(sizeof(ParticleRestCrack) == 16, "x0_crack != 16 B");
    require(sizeof(GNode3D) == 80, "GNode3D != 80 B");
    require(sizeof(GVel3D) == 32, "GVel3D != 32 B");
    require(offsetof(GVel3D, tag0) == 12 && offsetof(GVel3D, v1) == 16 && offsetof(GVel3D, tag1) == 28, "GVel3D layout mismatch");
    require(sizeof(BrickMeta) == 16, "BrickMeta != 16 B");
    require(sizeof(BrickRun) == 16, "BrickRun != 16 B");
    require(sizeof(FrameUbo3D) == 4256, "FrameUbo3D != 4256 B");
    require(offsetof(FrameUbo3D, body_wave) == 160, "FrameUbo3D body_wave offset != 160");
    require(sizeof(MaterialGpu3D) == 128, "MaterialGpu3D != 128 B");
    require(offsetof(MaterialGpu3D, meta) == 112, "MaterialGpu3D meta offset != 112");
    require(sizeof(Counters3D) == 144, "Counters3D != 144 B");
    require(offsetof(Counters3D, grid_dispatch_args) == 64 && offsetof(Counters3D, stats) == 112, "Counters3D layout mismatch");
    require(sizeof(CardHeader) == 32, "CardHeader != 32 B");
    require(sizeof(LutHeader) == 64, "LutHeader != 64 B");
    require(sizeof(MlpHeader) == 32, "MlpHeader != 32 B");
    require(sizeof(MlpNormStats) == 128, "MlpNormStats != 128 B");
    require(kSmemHaloNodes == 343u, "SMEM halo must be 7x7x7 = 343 nodes");

    // Fixed-point position precision check (~0.95 nm @ dx = 2 mm).
    const double dx = 0.002;
    const double p_in = 0.123456789;
    const uint32_t encoded = encodeFixedPos3D(p_in, dx);
    const double p_out = decodeFixedPos3D(encoded, dx);
    require(std::fabs(p_out - p_in) < 1e-9, "Fixed-point 3D position round-trip exceeded 1 nm");

    // Particle meta bitfield round-trip.
    const uint32_t packed = packParticleMeta(42u, 777u, 25u, 199u);
    require(unpackMatId(packed) == 42u, "unpackMatId mismatch");
    require(unpackBodyId(packed) == 777u, "unpackBodyId mismatch");
    require(unpackRegimeFlags(packed) == 25u, "unpackRegimeFlags mismatch");
    require(unpackSeed(packed) == 199u, "unpackSeed mismatch");

    // Octahedral unit normal + strength round-trip across +/- Z hemispheres.
    const float dirs[3][3] = {
        {0.57735027f, 0.57735027f, 0.57735027f},
        {-0.3f, 0.4f, -0.8660254f},
        {0.0f, -1.0f, 0.0f},
    };
    for (const auto& d : dirs) {
        const uint32_t oct = packOct24Aux8(d[0], d[1], d[2], 173u);
        float rx = 0.0f, ry = 0.0f, rz = 0.0f;
        uint8_t aux = 0u;
        unpackOct24Aux8(oct, rx, ry, rz, aux);
        const float dot = rx * d[0] + ry * d[1] + rz * d[2];
        require(aux == 173u, "oct aux8 mismatch");
        require(dot > 0.9999f, "oct normal round-trip accuracy failed");
    }

    // FP16 round-trip & NaN/Inf detection.
    const float test_vals[] = {0.0f, 1.0f, -2.5f, 1234.0f, 0.0001220703125f};
    for (float v : test_vals) {
        const uint16_t h = floatToHalf(v);
        require(halfIsFinite(h), "finite float produced non-finite half");
        const float back = halfToFloat(h);
        require(std::fabs(back - v) <= std::fabs(v) * 1e-3f + 1e-6f, "FP16 round-trip error");
    }
    require(!halfIsFinite(0x7C00u), "+Inf half must not be finite");
    require(!halfIsFinite(0x7E00u), "NaN half must not be finite");

    // Verify canonical 16->16->16->8 and 16->32->32->8 MLP sizes.
    require(mlpWeightHalfCount(16, 16, 2, 8) == 680u, "16->16->16->8 weight count must be 680 halves (1360 B)");
    require(mlpWeightHalfCount(16, 32, 2, 8) == 1864u, "16->32->32->8 weight count must be 1864 halves (3728 B)");

    std::printf("[verify] 1/4 ABI checks PASSED.\n");
}

void runCardSelfTests() {
    using namespace engine;
    std::printf("[verify] 2/4 Running Material Card v1 parser & strict validator checks...\n");

    // Valid solid card
    const std::string valid_solid = R"({
        "abi_version": 1,
        "name": "Iron",
        "symbol": "Fe",
        "kind": "solid",
        "color": [0.5, 0.52, 0.56],
        "density_kg_m3": 7874,
        "youngs_modulus_Pa": 211e9,
        "poisson_ratio": 0.29,
        "plasticity": {
            "yield_strength_Pa": 150e6,
            "ultimate_strength_Pa": 280e6,
            "elongation_at_break": 0.4
        },
        "thermal": {
            "conductivity_W_mK": 80.4,
            "specific_heat_J_kgK": 449,
            "expansion_1_K": 1.18e-5,
            "melting_point_K": 1811,
            "latent_heat_fusion_J_kg": 247000
        }
    })";
    const MaterialCard fe = parseCardJson(valid_solid, "test_fe.json");
    require(fe.kind == MaterialKind::Solid, "Fe kind mismatch");
    require(std::fabs(fe.c_0 - std::sqrt(211e9 / 7874.0)) < 1e-6, "Fe bar wave speed mismatch");
    require(fe.c_p > fe.c_0 && fe.c_0 > fe.c_s && fe.c_s > 0.0, "Fe wave speed ordering failed");
    {
        // Verify MaterialGpu3D exact locked 128 B layout (therm = (cp, k_cond, alpha_th, T_melt))
        const MaterialGpu3D g = fe.toGpu(3u, 40u);
        require(std::fabs(g.elast.x - 7874.0f) < 1e-3f, "MaterialGpu3D elast.x (rho0) mismatch");
        require(std::fabs(g.therm.x - 449.0f) < 1e-3f, "MaterialGpu3D therm.x (cp) mismatch");
        require(std::fabs(g.therm.y - 80.4f) < 1e-3f, "MaterialGpu3D therm.y (k_cond) mismatch");
        require(std::fabs(g.therm.w - 1811.0f) < 1e-3f, "MaterialGpu3D therm.w (T_melt) mismatch");
        require(std::fabs(g.phase.x - 247000.0f) < 1e-1f, "MaterialGpu3D phase.x (L_fusion) mismatch");
        require(std::fabs(g.cubic_c.w - static_cast<float>(fe.c_p)) < 1e-2f, "MaterialGpu3D cubic_c.w (c_p) mismatch");
        require(g.meta[0] == static_cast<uint32_t>(MaterialKind::Solid), "MaterialGpu3D meta[0] kind mismatch");
        require(g.meta[1] == 3u && g.meta[2] == 40u, "MaterialGpu3D meta lut/mlp offsets mismatch");
    }

    // Backward-compatible "metal" kind alias + reference_state + phase_kinetics + fracture_acoustics + combustion
    {
        const std::string legacy_metal = R"({
            "abi_version": 1,
            "name": "LegacyMetal",
            "kind": "metal",
            "reference_state": {
                "rho0_kg_m3": 7850,
                "E_Pa": 210e9,
                "nu": 0.29,
                "c_p_J_kgK": 458.0,
                "k_W_mK": 40.0,
                "alpha_th_1_K": 1.18e-5,
                "T_solidus_K": 1655.0,
                "L_fusion_J_kg": 247000.0
            },
            "elasticity_eos": {
                "cubic_Cij_alpha_GPa": { "C11": 231.4, "C12": 134.7, "C44": 116.4 },
                "tait_B_Pa": 9.5e10,
                "tait_n": 4.0,
                "eta_liq_Pa_s": 0.0055
            },
            "plasticity": {
                "yield_pearlite_Pa": 5.5e8,
                "hardening_H_Pa": 1.8e9,
                "taylor_quinney_chi": 0.9
            },
            "phase_kinetics": {
                "bain_eigenstrain_vol_frac": 0.041,
                "K_TRIP_1_Pa": 5.2e-11
            },
            "fracture_acoustics": {
                "Gc_ferrite_pearlite_J_m2": 45000.0,
                "jc_damage": { "D1": 0.05, "D2": 3.44, "D3": -2.12 },
                "internal_friction_Q_inv_solid": 4.0e-4
            }
        })";
        const MaterialCard lm = parseCardJson(legacy_metal, "test_legacy_metal.json");
        require(lm.kind == MaterialKind::Solid, "metal alias must map to Solid");
        require(lm.has_cubic && lm.has_tait, "reference_state/elasticity_eos flags missing");
        require(lm.specific_heat > 450.0 && lm.conductivity > 39.0, "reference_state thermal fields dropped");
        require(lm.melting_point_K > 1650.0 && lm.latent_heat_fusion > 240000.0, "reference_state phase fields dropped");
        require(lm.bain_dv_v > 0.04 && lm.k_trip > 5e-11 && lm.q_inv_acoustic > 3e-4, "kinetics/acoustic fields dropped");
        require(lm.gc > 40000.0 && lm.jc_d[0] > 0.04 && lm.jc_d[2] < -2.0, "fracture/JC fields dropped");
    }

    // Valid fluid card (Tait EOS)
    const std::string valid_fluid = R"({
        "abi_version": 1,
        "name": "Water",
        "kind": "fluid",
        "density_kg_m3": 998.2,
        "bulk_modulus_Pa": 2.2e9,
        "dynamic_viscosity_Pa_s": 0.001,
        "equation_of_state": { "type": "tait", "n": 7.15, "B_Pa": 304.7e6 }
    })";
    const MaterialCard water = parseCardJson(valid_fluid, "test_water.json");
    require(water.kind == MaterialKind::Fluid && water.has_tait, "Water Tait parse failed");
    require(water.c_p > 1400.0 && water.c_p < 1550.0, "Water sound speed out of range");

    // Strict physical rejection cases
    expectThrows([&] {
        parseCardJson(R"({"abi_version":1,"name":"BadNu05","kind":"solid","density_kg_m3":7800,"youngs_modulus_Pa":2e11,"poisson_ratio":0.5})");
    }, "nu == 0.5");

    expectThrows([&] {
        parseCardJson(R"({"abi_version":1,"name":"BadNuHi","kind":"solid","density_kg_m3":7800,"youngs_modulus_Pa":2e11,"poisson_ratio":0.55})");
    }, "nu > 0.5");

    expectThrows([&] {
        parseCardJson(R"({"abi_version":1,"name":"BadNuLo","kind":"solid","density_kg_m3":7800,"youngs_modulus_Pa":2e11,"poisson_ratio":-1.0})");
    }, "nu <= -1.0");

    expectThrows([&] {
        parseCardJson(R"({"abi_version":1,"name":"BadTait","kind":"fluid","density_kg_m3":1000,"bulk_modulus_Pa":2e9,"equation_of_state":{"type":"tait","n":1.0,"B_Pa":3e8}})");
    }, "Tait n == 1");

    expectThrows([&] {
        parseCardJson(R"({"abi_version":1,"name":"BadNaN","kind":"solid","density_kg_m3":NaN,"youngs_modulus_Pa":2e11,"poisson_ratio":0.3})");
    }, "NaN token");

    expectThrows([&] {
        parseCardJson(R"({"abi_version":1,"name":"BadInf","kind":"solid","density_kg_m3":1e400,"youngs_modulus_Pa":2e11,"poisson_ratio":0.3})");
    }, "Inf overflow");

    expectThrows([&] {
        parseCardJson(R"({"abi_version":1,"name":"BadKind","kind":"plasma","density_kg_m3":1.0,"youngs_modulus_Pa":1e9,"poisson_ratio":0.3})");
    }, "unknown kind");

    expectThrows([&] {
        parseCardJson(R"({"abi_version":2,"name":"BadAbi","kind":"solid","density_kg_m3":7800,"youngs_modulus_Pa":2e11,"poisson_ratio":0.3})");
    }, "bad abi_version");

    // In-memory ALUT valid + rejection tests
    {
        LutHeader h{};
        std::memcpy(h.magic, kLutMagic, 4);
        h.version = kLutVersion;
        h.width = 4;
        h.height = 2;
        h.layers = 3;
        h.channels = 4;
        h.t_min = 250.0f;
        h.t_max = 2000.0f;
        h.x_min = 0.0f;
        h.x_max = 0.015f;
        h.h_min = -50000.0f;
        h.h_max = 1500000.0f;

        const size_t n_halves = lutPayloadHalfCount(h);
        std::vector<uint8_t> bytes(sizeof(LutHeader) + n_halves * sizeof(uint16_t), 0);
        std::memcpy(bytes.data(), &h, sizeof(LutHeader));
        for (size_t i = 0; i < n_halves; ++i) {
            const uint16_t v = floatToHalf(static_cast<float>(i % 16) * 0.25f);
            std::memcpy(bytes.data() + sizeof(LutHeader) + i * 2, &v, 2);
        }

        LutHeader parsed_h{};
        std::vector<uint16_t> parsed_data;
        parseLutBinary(bytes, parsed_h, parsed_data);
        require(parsed_data.size() == n_halves, "ALUT parsed size mismatch");

        auto bad_magic = bytes;
        bad_magic[0] = 'X';
        expectThrows([&] { parseLutBinary(bad_magic, parsed_h, parsed_data); }, "ALUT bad magic");

        auto bad_ver = bytes;
        uint32_t v2 = 2u;
        std::memcpy(bad_ver.data() + 4, &v2, 4);
        expectThrows([&] { parseLutBinary(bad_ver, parsed_h, parsed_data); }, "ALUT bad version");

        auto bad_nan = bytes;
        uint16_t nan_h = 0x7E00u;
        std::memcpy(bad_nan.data() + sizeof(LutHeader), &nan_h, 2);
        expectThrows([&] { parseLutBinary(bad_nan, parsed_h, parsed_data); }, "ALUT FP16 NaN");
    }

    // In-memory AMLP valid + rejection tests
    {
        MlpHeader h{};
        std::memcpy(h.magic, kMlpMagic, 4);
        h.version = kMlpVersion;
        h.in_dim = kMlpInputDim;
        h.hidden_dim = 16;
        h.num_hidden = 2;
        h.out_dim = kMlpOutputDim;
        h.flags = 0u;

        MlpNormStats norm{};
        for (uint32_t i = 0; i < kMlpInputDim; ++i) {
            norm.mean[i] = 0.0f;
            norm.scale[i] = 1.0f;
        }
        const size_t n_halves = mlpWeightHalfCount(h);
        std::vector<uint8_t> bytes(sizeof(MlpHeader) + sizeof(MlpNormStats) + n_halves * sizeof(uint16_t), 0);
        std::memcpy(bytes.data(), &h, sizeof(MlpHeader));
        std::memcpy(bytes.data() + sizeof(MlpHeader), &norm, sizeof(MlpNormStats));

        MlpHeader parsed_h{};
        MlpNormStats parsed_norm{};
        std::vector<uint16_t> parsed_w;
        parseMlpBinary(bytes, parsed_h, parsed_norm, parsed_w);
        require(parsed_w.size() == n_halves, "AMLP parsed size mismatch");

        auto bad_magic = bytes;
        bad_magic[0] = 'X';
        expectThrows([&] { parseMlpBinary(bad_magic, parsed_h, parsed_norm, parsed_w); }, "AMLP bad magic");

        auto bad_ver = bytes;
        uint32_t v2 = 2u;
        std::memcpy(bad_ver.data() + 4, &v2, 4);
        expectThrows([&] { parseMlpBinary(bad_ver, parsed_h, parsed_norm, parsed_w); }, "AMLP bad version");

        auto bad_scale = bytes;
        float zero = 0.0f;
        std::memcpy(bad_scale.data() + sizeof(MlpHeader) + offsetof(MlpNormStats, scale), &zero, 4);
        expectThrows([&] { parseMlpBinary(bad_scale, parsed_h, parsed_norm, parsed_w); }, "AMLP zero scale");

        auto bad_inf = bytes;
        uint16_t inf_h = 0x7C00u;
        std::memcpy(bad_inf.data() + sizeof(MlpHeader) + sizeof(MlpNormStats), &inf_h, 2);
        expectThrows([&] { parseMlpBinary(bad_inf, parsed_h, parsed_norm, parsed_w); }, "AMLP FP16 Inf");
    }

    std::printf("[verify] 2/4 Material Card validator checks PASSED.\n");
}

void runGpuSmokeTest(int32_t gpu_index, bool enable_validation, bool require_validation) {
    using namespace engine::rhi;
    std::printf("[verify] 3/4 Running headless Vulkan 1.3 RHI compute smoke test...\n");

    // Verify strict --gpu=N error behavior on an out-of-range GPU index.
    expectThrows([] {
        ContextDesc bad_desc{};
        bad_desc.gpu_index = 9999;
        bad_desc.enable_validation = false;
        Context ctx(bad_desc);
        (void)ctx;
    }, "--gpu=9999 strict range check");

    ContextDesc desc{};
    desc.app_name = "alchemist_3d_verify";
    desc.gpu_index = gpu_index;
    desc.enable_validation = enable_validation;
    desc.require_validation = require_validation;

    Context ctx(desc);
    const auto& caps = ctx.capabilities();
    std::printf("  Selected GPU: %s (%s, Vulkan %s, VRAM %.0f MiB)\n",
                caps.device_name.c_str(),
                deviceTypeName(caps.device_type),
                formatApiVersion(caps.api_version).c_str(),
                static_cast<double>(caps.device_local_vram_bytes) / (1024.0 * 1024.0));
    std::printf("  Features: sync2=%d fp16=%d bufFloatAtom=%d shFloatAtom=%d subgroup=%u(arith=%d) validation=%s\n",
                caps.synchronization2 ? 1 : 0,
                caps.shader_float16 ? 1 : 0,
                caps.buffer_float32_atomic_add ? 1 : 0,
                caps.shared_float32_atomic_add ? 1 : 0,
                caps.subgroup_size,
                caps.subgroup_arithmetic ? 1 : 0,
                caps.validation_active ? "ACTIVE" : (caps.validation_requested ? "UNAVAILABLE" : "OFF"));

    {
        // Inner RAII scope: every GPU resource must destroy cleanly before Context::reset().
        constexpr uint32_t kCount = 4096u;
        constexpr VkDeviceSize kBytes = kCount * sizeof(float);
        constexpr uint32_t kRingSlots = 3u;

        std::vector<float> host_in(kCount);
        for (uint32_t i = 0; i < kCount; ++i) {
            host_in[i] = static_cast<float>(i) * 0.5f - 100.0f;
        }

        Buffer upload_buf(ctx, BufferDesc{
            .size = kBytes,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            .host_visible = true,
            .prefer_cached = false,
        });
        upload_buf.upload(host_in.data(), kBytes);

        Buffer src_buf(ctx, BufferDesc{
            .size = kBytes,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .host_visible = false,
        });
        Buffer dst_buf(ctx, BufferDesc{
            .size = kBytes,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            .host_visible = false,
        });

        // Exercise RGBA16F 2D-array LUT image + sampler + Sync2 layout transition.
        Image lut_img(ctx, ImageDesc{
            .width = 16,
            .height = 8,
            .layers = 3,
            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            .view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        });
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        Sampler lut_sampler(ctx, sci);
        (void)lut_sampler;

        // Upload src_buf and transition LUT image in one Sync2 batch.
        ctx.submitAndWait([&](VkCommandBuffer cmd) {
            VkBufferCopy copy{0, 0, kBytes};
            vkCmdCopyBuffer(cmd, upload_buf.handle(), src_buf.handle(), 1, &copy);
            barrierTransferWriteToCompute(cmd);
            imageBarrier(cmd, lut_img.handle(),
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         lut_img.layers());
        });

        // Build compute pipeline from verified Vulkan 1.3 SPIR-V.
        const VkDescriptorSetLayoutBinding bindings[2] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        DescriptorSetLayout set_layout(ctx, bindings);

        const VkDescriptorPoolSize pool_sizes[1] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
        };
        DescriptorPool desc_pool(ctx, 1, pool_sizes);
        VkDescriptorSet desc_set = desc_pool.allocate(set_layout.handle());

        VkDescriptorBufferInfo src_info{src_buf.handle(), 0, kBytes};
        VkDescriptorBufferInfo dst_info{dst_buf.handle(), 0, kBytes};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = desc_set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &src_info;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = desc_set;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &dst_info;
        vkUpdateDescriptorSets(ctx.device(), 2, writes, 0, nullptr);

        const VkDescriptorSetLayout layouts[1] = {set_layout.handle()};
        const VkPushConstantRange pc_ranges[1] = {
            {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SmokePushConstants)},
        };
        PipelineLayout pipe_layout(ctx, layouts, pc_ranges);
        ShaderModule shader(ctx, kSmokeComputeSpirv);
        ComputePipeline pipeline(ctx, pipe_layout.handle(), shader.handle());

        ReadbackRing ring(ctx, kRingSlots, kBytes);
        std::vector<float> host_out(kCount, 0.0f);

        for (uint32_t iter = 0; iter < kRingSlots + 1; ++iter) {
            const uint32_t slot = iter % kRingSlots;
            const SmokePushConstants pc{kCount, 2.5f + static_cast<float>(iter), -7.25f + static_cast<float>(iter) * 3.0f};

            VkCommandBuffer cmd = ring.beginSlot(slot);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout.handle(), 0, 1, &desc_set, 0, nullptr);
            vkCmdPushConstants(cmd, pipe_layout.handle(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (kCount + 63u) / 64u, 1u, 1u);
            ring.recordCopyFrom(slot, dst_buf.handle(), kBytes, 0);
            ring.submitSlot(slot);

            ring.waitAndRead(slot, host_out.data(), kBytes);
            for (uint32_t i = 0; i < kCount; ++i) {
                const float expected = host_in[i] * pc.scale + pc.bias;
                if (std::fabs(host_out[i] - expected) > 1e-4f) {
                    throw std::runtime_error("GPU compute readback mismatch at index " + std::to_string(i));
                }
            }
        }
        ring.waitAll();
        ctx.waitIdle();
    }

    // Explicitly tear down Vulkan device & instance while ValidationState is still alive
    // so any leaked handles caught during vkDestroyDevice / vkDestroyInstance increment error count.
    ctx.reset();

    const uint32_t val_errors = ctx.validationErrorCount();
    const uint32_t val_warnings = ctx.validationWarningCount();
    std::printf("  Teardown complete: validation_errors=%u, validation_warnings=%u\n", val_errors, val_warnings);
    if (val_errors != 0) {
        throw std::runtime_error("Vulkan validation reported " + std::to_string(val_errors) + " error(s)!");
    }

    std::printf("[verify] 3/4 Headless GPU compute smoke test + zero-leak teardown PASSED.\n");
}

void runOptionalLevelsCheck(const std::filesystem::path& exe_dir) {
#if VERIFY_WITH_LEVELS
    const auto levels_path = resolveRuntimePath("cards/commissions/levels.txt", exe_dir);
    if (std::filesystem::exists(levels_path)) {
        std::printf("[verify] 4/4 Running levels self-test (%s)...\n", levels_path.string().c_str());
        require(engine::selfTestLevels(levels_path.string()), "engine::selfTestLevels failed");
        std::printf("[verify] 4/4 Levels self-test PASSED.\n");
    } else {
        std::printf("[verify] 4/4 Skipping optional levels check (cards/commissions/levels.txt not present).\n");
    }
#else
    (void)exe_dir;
    std::printf("[verify] 4/4 Skipping optional levels check (engine/src/levels.cpp not present in this tree).\n");
#endif
}

void printUsage() {
    std::printf(
        "Usage: verify [options]\n"
        "  --self-test          Run ABI, card validator, and headless Vulkan 1.3 GPU smoke tests\n"
        "  --test=<name>        Run headless 3D physics CI gate: wave | plate | plate-al | jet | taylor | stefan | jominy | mlp\n"
        "  --slab2d             Run thin-slab plane-strain (SLAB_2D=1) specialization mode\n"
        "  --substeps=N         Override substep count for physics gates\n"
        "  --validate           Enable VK_LAYER_KHRONOS_validation (notes gracefully if unavailable)\n"
        "  --require-validate   Fail if VK_LAYER_KHRONOS_validation is not installed\n"
        "  --gpu=N              Strictly select Vulkan physical device index N\n"
        "  --card=<dir>         Load and strictly validate a cards/<alloy>/ directory\n"
        "  --help               Show this help message\n");
}

// ============================================================================
// Headless 3D Physics CI Gates (Milestone 0.2)
// ============================================================================

std::filesystem::path resolveShaderDirForVerify(const std::filesystem::path& exe_dir) {
    const std::filesystem::path candidates[] = {
        exe_dir / "shaders",
        "shaders",
        "build/shaders",
        "build/Release/shaders",
        exe_dir.parent_path() / "shaders",
    };
    for (const auto& c : candidates) {
        if (!c.empty() && std::filesystem::exists(c / "g2p2g.comp.spv")) {
            return c;
        }
    }
    return exe_dir / "shaders";
}

double sampleLutForwardChannel(const engine::MaterialCard& card,
                               double T_K,
                               double x_wt,
                               uint32_t layer,
                               uint32_t channel) {
    const auto& hdr = card.lut_header;
    const double u_norm = std::clamp((T_K - hdr.t_min) / std::max<double>(hdr.t_max - hdr.t_min, 1e-9), 0.0, 1.0);
    const double v_norm = (hdr.x_max > hdr.x_min)
        ? std::clamp((x_wt - hdr.x_min) / std::max<double>(hdr.x_max - hdr.x_min, 1e-9), 0.0, 1.0)
        : 0.0;
    const double fx = u_norm * static_cast<double>(hdr.width - 1u);
    const double fy = v_norm * static_cast<double>(hdr.height > 1u ? hdr.height - 1u : 0u);
    const uint32_t x0 = static_cast<uint32_t>(fx);
    const uint32_t y0 = static_cast<uint32_t>(fy);
    const uint32_t x1 = std::min(x0 + 1u, hdr.width - 1u);
    const uint32_t y1 = std::min(y0 + 1u, hdr.height - 1u);
    const double tx = fx - static_cast<double>(x0);
    const double ty = fy - static_cast<double>(y0);

    auto fetch = [&](uint32_t ix, uint32_t iy) -> double {
        const size_t idx = ((static_cast<size_t>(layer) * hdr.height + iy) * hdr.width + ix) * hdr.channels + channel;
        return static_cast<double>(engine::halfToFloat(card.lut_half_data[idx]));
    };

    const double v00 = fetch(x0, y0);
    const double v10 = fetch(x1, y0);
    const double v01 = fetch(x0, y1);
    const double v11 = fetch(x1, y1);
    const double val = (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) +
                       ty * ((1.0 - tx) * v01 + tx * v11);
    if (layer == 0u && channel == 0u && (hdr.flags & engine::kLutFlagHInKjKg) != 0u) {
        return val * 1000.0;
    }
    return val;
}

double solveNeumannLambda(double ste) {
    // Solve lambda * exp(lambda^2) * erf(lambda) = ste / sqrt(pi)
    const double rhs = ste / std::sqrt(3.14159265358979323846);
    double lo = 0.0;
    double hi = 4.0;
    for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double f = mid * std::exp(mid * mid) * std::erf(mid);
        if (f < rhs) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

void verifyZeroValidationIssues(const engine::rhi::Context& ctx, const char* label) {
    const uint32_t errs = ctx.validationErrorCount();
    const uint32_t warns = ctx.validationWarningCount();
    std::printf("  [%s] Teardown: validation_errors=%u, validation_warnings=%u\n", label, errs, warns);
    if (errs != 0u || warns != 0u) {
        throw std::runtime_error(std::string(label) + ": Vulkan validation reported errors=" +
                                 std::to_string(errs) + ", warnings=" + std::to_string(warns));
    }
}

void runWaveMode(const engine::rhi::Context& ctx,
                 const engine::MaterialCard& fe_c,
                 const std::filesystem::path& shader_dir,
                 bool slab_2d,
                 uint32_t substeps_override) {
    using namespace engine;
    const char* mode_name = slab_2d ? "SLAB_2D=1" : "3D (SLAB_2D=0)";

    // SLAB_2D=1: wave propagates along +X (periodic X,Y; plane strain in Z).
    // 3D (SLAB_2D=0): wave propagates along +Z in a periodic-XY 3D column (exact uniaxial strain
    // eps_xx = eps_yy = 0 with zero free-surface Poisson conversion and full 3D Z-brick halo).
    const double dx = 0.002;
    const uint32_t nx = slab_2d ? 256u : 8u;
    const uint32_t ny = slab_2d ? 12u  : 8u;
    const uint32_t nz = slab_2d ? 4u   : 168u;
    const uint32_t z_start = slab_2d ? 2u : 6u;
    const uint32_t z_end   = slab_2d ? 3u : 162u;

    const uint32_t ppc_xy = 2u;
    const uint32_t ppc_z = slab_2d ? 1u : 2u;
    const uint32_t n_particles = nx * ny * (z_end - z_start) * ppc_xy * ppc_xy * ppc_z;

    SimConfig cfg{};
    cfg.grid_nx = nx;
    cfg.grid_ny = ny;
    cfg.grid_nz = nz;
    cfg.dx = dx;
    cfg.max_particles = n_particles;
    cfg.max_bricks = kMaxBricks3D;
    cfg.slab_2d = slab_2d;
    cfg.particles_per_cell = slab_2d ? 4.0f : 8.0f;
    cfg.wall_friction = 0.0f;
    cfg.bulk_visc_quad = 0.0f;
    cfg.bulk_visc_lin = 0.0f;
    cfg.single_field = true;
    cfg.flags = kSimFlagPeriodicXY;
    cfg.shader_dir = shader_dir;

    const std::vector<MaterialCard> mats = {fe_c};
    SimEngine sim(ctx, cfg, mats);

    const double span = slab_2d
        ? (static_cast<double>(nx) * dx)
        : (static_cast<double>(z_end - z_start) * dx);
    const double origin = slab_2d ? 0.0 : (static_cast<double>(z_start) * dx);
    const double x0 = origin + 0.22 * span;
    const double sigma = 6.0 * dx;
    const double v0 = 2.0; // Strictly elastic (strain ~ 3.4e-4 << yield strain 2.6e-3)
    const double dt = 0.20 * dx / fe_c.c_p;

    auto spawnWave = [&](bool is_shear) {
        std::vector<ParticleSoA> pts;
        pts.reserve(n_particles);
        const double c_wave = is_shear ? fe_c.c_s : fe_c.c_p;
        for (uint32_t iz = z_start; iz < z_end; ++iz) {
            for (uint32_t iy = 0; iy < ny; ++iy) {
                for (uint32_t ix = 0; ix < nx; ++ix) {
                    for (uint32_t sz = 0; sz < ppc_z; ++sz) {
                        const double pz_m = slab_2d
                            ? (2.5 * dx)
                            : ((static_cast<double>(iz) + (static_cast<double>(sz) + 0.5) / ppc_z) * dx);
                        for (uint32_t sy = 0; sy < ppc_xy; ++sy) {
                            const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc_xy) * dx;
                            for (uint32_t sx = 0; sx < ppc_xy; ++sx) {
                                const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc_xy) * dx;
                                const double coord = slab_2d ? px_m : pz_m;
                                const double d = (coord - x0) / sigma;
                                const double amp = v0 * std::exp(-0.5 * d * d);

                                ParticleSoA p{};
                                p.px_m[0] = encodeFixedPos3D(px_m, dx);
                                p.px_m[1] = encodeFixedPos3D(py_m, dx);
                                p.px_m[2] = encodeFixedPos3D(pz_m, dx);
                                p.px_m[3] = packParticleMeta(0u, 1u, 0u, 0u);
                                if (slab_2d) {
                                    if (!is_shear) {
                                        p.pv_h[0] = static_cast<float>(amp);
                                        p.ph0[0]  = static_cast<float>(-amp / c_wave); // H_xx = H[0][0]
                                    } else {
                                        p.pv_h[1] = static_cast<float>(amp);
                                        p.ph0[1]  = static_cast<float>(-amp / c_wave); // H_yx = H[0][1]
                                    }
                                } else {
                                    if (!is_shear) {
                                        p.pv_h[2] = static_cast<float>(amp);
                                        p.ph2_s[0] = static_cast<float>(-amp / c_wave); // H_zz = H[2][2]
                                    } else {
                                        p.pv_h[0] = static_cast<float>(amp);
                                        p.ph1[2]  = static_cast<float>(-amp / c_wave); // H_xz = H[2][0]
                                    }
                                }
                                SimEngine::packMicroState(p.pz, 0.8f, 0.0f, 0.0f, 1.0f, 3.0f, 25.0f, 293.15f, 0.0f);
                                pts.push_back(p);
                            }
                        }
                    }
                }
            }
        }
        sim.uploadParticles(pts);
    };

    auto measureCentroid = [&](const std::vector<ParticleSoA>& pts, bool is_shear) -> double {
        double num = 0.0;
        double den = 0.0;
        const int pos_axis = slab_2d ? 0 : 2;
        const int vel_comp = slab_2d ? (is_shear ? 1 : 0) : (is_shear ? 0 : 2);
        for (const auto& p : pts) {
            const double v = static_cast<double>(p.pv_h[vel_comp]);
            const double w = v * v;
            num += w * decodeFixedPos3D(p.px_m[pos_axis], dx);
            den += w;
        }
        return (den > 1e-30) ? (num / den) : 0.0;
    };

    std::vector<ParticleSoA> snap;

    // --- 1. Longitudinal P-wave ---
    spawnWave(false);
    const Counters3D c_p0 = sim.computeStatsAndReadCounters();
    const double e_p0 = static_cast<double>(c_p0.stats[4]) + static_cast<double>(c_p0.stats[5]);
    const int p_mom_idx = slab_2d ? 1 : 3;
    const double mom_p0 = static_cast<double>(c_p0.stats[p_mom_idx]);

    const uint32_t p_warmup = 40u;
    const uint32_t p_steps = (substeps_override > 0u) ? substeps_override : (slab_2d ? 460u : 280u);
    sim.stepSubsteps(p_warmup, dt, 64u);
    const double t_p1 = sim.simTime();
    sim.downloadParticles(snap);
    const double x_p1 = measureCentroid(snap, false);

    const StepTiming p_timing = sim.stepSubsteps(p_steps, dt, 64u);
    const double t_p2 = sim.simTime();
    sim.downloadParticles(snap);
    const double x_p2 = measureCentroid(snap, false);
    const Counters3D c_p1 = sim.computeStatsAndReadCounters();
    const double e_p1 = static_cast<double>(c_p1.stats[4]) + static_cast<double>(c_p1.stats[5]);
    const double mom_p1 = static_cast<double>(c_p1.stats[p_mom_idx]);

    const double cp_meas = (x_p2 - x_p1) / (t_p2 - t_p1);
    const double cp_err = std::fabs(cp_meas - fe_c.c_p) / fe_c.c_p;
    const double p_mom_drift = std::fabs(mom_p1 - mom_p0) / std::max(std::fabs(mom_p0), 1e-12);
    const double p_e_drift = std::fabs(e_p1 - e_p0) / std::max(e_p0, 1e-12);

    // --- 2. Transverse S-wave ---
    spawnWave(true);
    const Counters3D c_s0 = sim.computeStatsAndReadCounters();
    const double e_s0 = static_cast<double>(c_s0.stats[4]) + static_cast<double>(c_s0.stats[5]);
    const int s_mom_idx = slab_2d ? 2 : 1;
    const double mom_s0 = static_cast<double>(c_s0.stats[s_mom_idx]);

    const uint32_t s_warmup = 60u;
    const uint32_t s_steps = (substeps_override > 0u) ? substeps_override : (slab_2d ? 640u : 420u);
    sim.stepSubsteps(s_warmup, dt, 64u);
    const double t_s1 = sim.simTime();
    sim.downloadParticles(snap);
    const double x_s1 = measureCentroid(snap, true);

    const StepTiming s_timing = sim.stepSubsteps(s_steps, dt, 64u);
    const double t_s2 = sim.simTime();
    sim.downloadParticles(snap);
    const double x_s2 = measureCentroid(snap, true);
    const Counters3D c_s1 = sim.computeStatsAndReadCounters();
    const double e_s1 = static_cast<double>(c_s1.stats[4]) + static_cast<double>(c_s1.stats[5]);
    const double mom_s1 = static_cast<double>(c_s1.stats[s_mom_idx]);

    const double cs_meas = (x_s2 - x_s1) / (t_s2 - t_s1);
    const double cs_err = std::fabs(cs_meas - fe_c.c_s) / fe_c.c_s;
    const double s_mom_drift = std::fabs(mom_s1 - mom_s0) / std::max(std::fabs(mom_s0), 1e-12);
    const double s_e_drift = std::fabs(e_s1 - e_s0) / std::max(e_s0, 1e-12);

    std::printf(
        "  [wave %s] N=%u bricks=%u | P-wave: c_p=%.2f m/s (theory %.2f, err=%.3f%%, mom=%.2e, dE=%.3f%%, %.1f us/sub)\n",
        mode_name, n_particles, c_p1.active_brick_count,
        cp_meas, fe_c.c_p, cp_err * 100.0, p_mom_drift, p_e_drift * 100.0, p_timing.us_per_substep);
    std::printf(
        "  [wave %s] N=%u bricks=%u | S-wave: c_s=%.2f m/s (theory %.2f, err=%.3f%%, mom=%.2e, dE=%.3f%%, %.1f us/sub)\n",
        mode_name, n_particles, c_s1.active_brick_count,
        cs_meas, fe_c.c_s, cs_err * 100.0, s_mom_drift, s_e_drift * 100.0, s_timing.us_per_substep);

    require(cp_err <= 0.02, std::string("P-wave speed error exceeded 2.0% in ") + mode_name);
    require(cs_err <= 0.02, std::string("S-wave speed error exceeded 2.0% in ") + mode_name);
    require(p_mom_drift < 1e-3, std::string("P-wave momentum drift >= 1e-3 in ") + mode_name);
    require(s_mom_drift < 1e-3, std::string("S-wave momentum drift >= 1e-3 in ") + mode_name);
    require(p_e_drift < 0.02, std::string("P-wave energy drift >= 2.0% in ") + mode_name);
    require(s_e_drift < 0.02, std::string("S-wave energy drift >= 2.0% in ") + mode_name);
}

void runWaveGate(const std::filesystem::path& exe_dir,
                 int32_t gpu_index,
                 bool enable_validation,
                 bool require_validation,
                 bool slab2d_only,
                 uint32_t substeps_override) {
    using namespace engine;
    std::printf("[verify] Running --test=wave (3D Elastic Waves & Conservation on cards/fe_c)...\n");

    const auto card_path = resolveRuntimePath("cards/fe_c", exe_dir);
    const MaterialCard fe_c = loadCardDirectory(card_path);
    const auto shader_dir = resolveShaderDirForVerify(exe_dir);

    rhi::ContextDesc desc{};
    desc.app_name = "alchemist_3d_verify_wave";
    desc.gpu_index = gpu_index;
    desc.enable_validation = enable_validation;
    desc.require_validation = require_validation;
    rhi::Context ctx(desc);

    {
        runWaveMode(ctx, fe_c, shader_dir, true, substeps_override);
        if (!slab2d_only) {
            runWaveMode(ctx, fe_c, shader_dir, false, substeps_override);
        }
    }

    ctx.reset();
    verifyZeroValidationIssues(ctx, "wave");
    std::printf("[verify] --test=wave PASSED.\n");
}

void runPlateGateForCard(const std::filesystem::path& exe_dir,
                         int32_t gpu_index,
                         bool enable_validation,
                         bool require_validation,
                         bool force_slab2d,
                         uint32_t substeps_override,
                         const char* card_rel_path,
                         const char* gate_label,
                         float x_alloy_init) {
    using namespace engine;
    (void)force_slab2d;
    // Plate impact uses SLAB_2D=1 periodic-XY uniaxial strain slab (exact true 3D plane-strain H[2][2]=0)
    const bool slab_2d = true;
    std::printf("[verify] Running --test=%s (3D Plate Impact & True 3D HEL on %s)...\n", gate_label, card_rel_path);

    const auto card_path = resolveRuntimePath(card_rel_path, exe_dir);
    const MaterialCard card = loadCardDirectory(card_path);
    const auto shader_dir = resolveShaderDirForVerify(exe_dir);

    const double Z = card.rho * card.c_p;
    const double hel_theory = card.yield_strength * (1.0 - card.nu) / (1.0 - 2.0 * card.nu);
    const double v_hel = 2.0 * hel_theory / Z;

    rhi::ContextDesc desc{};
    desc.app_name = std::string("alchemist_3d_verify_") + gate_label;
    desc.gpu_index = gpu_index;
    desc.enable_validation = enable_validation;
    desc.require_validation = require_validation;
    rhi::Context ctx(desc);

    {
        const double dx = 0.001; // 1 mm
        const uint32_t nx = 12u;
        const uint32_t ny = 192u;
        const uint32_t nz = 4u;
        const uint32_t target_y0 = 20u;
        const uint32_t impact_y  = 96u;
        const uint32_t flyer_y1  = 172u;
        const uint32_t ppc_xy = 2u;
        const uint32_t n_particles = nx * (flyer_y1 - target_y0) * ppc_xy * ppc_xy;

        SimConfig cfg{};
        cfg.grid_nx = nx;
        cfg.grid_ny = ny;
        cfg.grid_nz = nz;
        cfg.dx = dx;
        cfg.max_particles = n_particles;
        cfg.max_bricks = kMaxBricks3D;
        cfg.slab_2d = slab_2d;
        cfg.particles_per_cell = 4.0f;
        cfg.wall_friction = 0.0f;
        cfg.bulk_visc_quad = 2.0f;
        cfg.bulk_visc_lin = 0.45f;
        cfg.single_field = false; // 2-body acoustic impedance contact (flyer body=1, target body=2)
        cfg.flags = kSimFlagPeriodicXY | kSimFlagTrackPeakStress;
        cfg.stress_band_y0 = static_cast<float>(56.0 * dx);
        cfg.stress_band_y1 = static_cast<float>(76.0 * dx);
        cfg.region_y0 = static_cast<float>(56.0 * dx);
        cfg.region_y1 = static_cast<float>(76.0 * dx);
        cfg.shader_dir = shader_dir;

        const std::vector<MaterialCard> mats = {card};
        SimEngine sim(ctx, cfg, mats);

        const double dt = 0.20 * dx / card.c_p;
        const uint32_t n_steps = (substeps_override > 0u) ? substeps_override : 360u;

        struct PlateShot {
            double plateau_pa = 0.0;
            double plastic_frac = 0.0;
            uint32_t rebuilds = 0u;
            double us_per_sub = 0.0;
        };

        auto runShot = [&](double v_imp) -> PlateShot {
            std::vector<ParticleSoA> pts;
            pts.reserve(n_particles);
            for (uint32_t iy = target_y0; iy < flyer_y1; ++iy) {
                const bool is_flyer = (iy >= impact_y);
                const uint32_t body_id = is_flyer ? 1u : 2u;
                const float vy = is_flyer ? static_cast<float>(-v_imp) : 0.0f;
                for (uint32_t ix = 0; ix < nx; ++ix) {
                    for (uint32_t sy = 0; sy < ppc_xy; ++sy) {
                        const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc_xy) * dx;
                        for (uint32_t sx = 0; sx < ppc_xy; ++sx) {
                            const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc_xy) * dx;
                            ParticleSoA p{};
                            p.px_m[0] = encodeFixedPos3D(px_m, dx);
                            p.px_m[1] = encodeFixedPos3D(py_m, dx);
                            p.px_m[2] = encodeFixedPos3D(2.5 * dx, dx);
                            p.px_m[3] = packParticleMeta(0u, body_id, 0u, 0u);
                            p.pv_h[1] = vy;
                            SimEngine::packMicroState(p.pz, x_alloy_init, 0.0f, 0.0f, 1.0f, 3.0f, 25.0f, 293.15f, 0.0f);
                            pts.push_back(p);
                        }
                    }
                }
            }

            sim.uploadParticles(pts);
            const StepTiming timing = sim.stepSubsteps(n_steps, dt, 40u);
            const Counters3D c = sim.computeStatsAndReadCounters();
            const auto trace = sim.readTrace(n_steps);

            // Average plateau stress in [240, 330] (shock fully traversed band [56..76], before rarefaction)
            const uint32_t w0 = std::min<uint32_t>(240u, n_steps > 20u ? n_steps - 20u : 0u);
            const uint32_t w1 = std::min<uint32_t>(330u, n_steps);
            double sum_p = 0.0;
            uint32_t n_w = 0u;
            for (uint32_t s = w0; s < w1; ++s) {
                if (trace[s].count > 0.5f) {
                    sum_p += static_cast<double>(trace[s].sum_stress) / static_cast<double>(trace[s].count);
                    ++n_w;
                }
            }

            PlateShot res{};
            res.plateau_pa = (n_w > 0u) ? (sum_p / static_cast<double>(n_w)) : 0.0;
            res.plastic_frac = (c.region_solids > 0u)
                ? (static_cast<double>(c.region_plastic) / static_cast<double>(c.region_solids))
                : 0.0;
            res.rebuilds = timing.brick_rebuilds;
            res.us_per_sub = timing.us_per_substep;
            return res;
        };

        // 1. Elastic Hugoniot plateau check (0.60 * v_HEL -> cleanly below HEL)
        const double v_elast = 0.60 * v_hel;
        const double p_theory = 0.5 * Z * v_elast;
        const PlateShot s_el = runShot(v_elast);
        const double p_err = std::fabs(s_el.plateau_pa - p_theory) / p_theory;
        std::printf(
            "  [%s elastic] v=%.2f m/s | P_meas=%.2f MPa (theory %.2f MPa, err=%.3f%%) | plast=%.1f%% | %.1f us/sub\n",
            gate_label, v_elast, s_el.plateau_pa * 1e-6, p_theory * 1e-6, p_err * 100.0,
            s_el.plastic_frac * 100.0, s_el.us_per_sub);
        require(p_err <= 0.03, "Hugoniot plateau pressure error exceeded 3.0%");
        require(s_el.plastic_frac < 0.01, "Unexpected plastic yield during elastic plate impact");

        // 2. True 3D HEL bulk plastic yield onset bracket & bisection
        double v_lo = 0.94 * v_hel;
        double v_hi = 1.06 * v_hel;
        const PlateShot s_lo = runShot(v_lo);
        const PlateShot s_hi = runShot(v_hi);
        std::printf(
            "  [%s HEL bracket] v_lo=%.2f m/s (0.94*v_HEL) -> plast=%.1f%% | v_hi=%.2f m/s (1.06*v_HEL) -> plast=%.1f%% (rebuilds=%u)\n",
            gate_label, v_lo, s_lo.plastic_frac * 100.0, v_hi, s_hi.plastic_frac * 100.0, s_hi.rebuilds);
        require(s_lo.plastic_frac < 0.10, "Bulk plastic yield triggered too early (< 0.94 * HEL)");
        require(s_hi.plastic_frac > 0.50, "Bulk plastic yield did not trigger above 1.06 * HEL");

        // Bisect 4 steps to measure exact onset velocity & stress
        double b_lo = v_lo;
        double b_hi = v_hi;
        for (int it = 0; it < 4; ++it) {
            const double v_mid = 0.5 * (b_lo + b_hi);
            const PlateShot s_mid = runShot(v_mid);
            if (s_mid.plastic_frac >= 0.50) b_hi = v_mid;
            else b_lo = v_mid;
        }
        const double v_onset = 0.5 * (b_lo + b_hi);
        const double hel_meas = 0.5 * Z * v_onset;
        const double hel_err = std::fabs(hel_meas - hel_theory) / hel_theory;
        std::printf(
            "  [%s HEL onset] HEL_meas=%.2f MPa (theory %.2f MPa, v_onset=%.2f vs %.2f m/s, err=%.3f%%)\n",
            gate_label, hel_meas * 1e-6, hel_theory * 1e-6, v_onset, v_hel, hel_err * 100.0);
        require(hel_err <= 0.05, "Bulk plastic yield onset deviated > 5.0% from true 3D HEL");
    }

    ctx.reset();
    verifyZeroValidationIssues(ctx, gate_label);
    std::printf("[verify] --test=%s PASSED.\n", gate_label);
}

void runPlateGate(const std::filesystem::path& exe_dir,
                  int32_t gpu_index,
                  bool enable_validation,
                  bool require_validation,
                  bool force_slab2d,
                  uint32_t substeps_override) {
    runPlateGateForCard(exe_dir, gpu_index, enable_validation, require_validation,
                        force_slab2d, substeps_override, "cards/fe_c", "plate", 0.8f);
}

void runPlateAlGate(const std::filesystem::path& exe_dir,
                    int32_t gpu_index,
                    bool enable_validation,
                    bool require_validation,
                    bool force_slab2d,
                    uint32_t substeps_override) {
    runPlateGateForCard(exe_dir, gpu_index, enable_validation, require_validation,
                        force_slab2d, substeps_override, "cards/aluminium_6061", "plate-al", 1.0f);
}

void runStefanGate(const std::filesystem::path& exe_dir,
                   int32_t gpu_index,
                   bool enable_validation,
                   bool require_validation,
                   bool slab_2d,
                   uint32_t substeps_override) {
    using namespace engine;
    const bool use_slab = true; // 1D solidification slab (SLAB_2D=1 default; 3D tested if needed)
    (void)slab_2d;
    std::printf("[verify] Running --test=stefan (Conservative Enthalpy Diffusion & Neumann Solidification)...\n");

    const auto card_path = resolveRuntimePath("cards/fe_c", exe_dir);
    const MaterialCard fe_c = loadCardDirectory(card_path);
    require(fe_c.has_lut, "cards/fe_c must have thermo_lut.bin (ALUT)");
    const auto shader_dir = resolveShaderDirForVerify(exe_dir);

    rhi::ContextDesc desc{};
    desc.app_name = "alchemist_3d_verify_stefan";
    desc.gpu_index = gpu_index;
    desc.enable_validation = enable_validation;
    desc.require_validation = require_validation;
    rhi::Context ctx(desc);

    {
        // --------------------------------------------------------------------
        // Subtest A: Insulated Slab Total Enthalpy Conservation (< 1e-3 drift)
        // --------------------------------------------------------------------
        const double dx = 0.001; // 1 mm
        const double x_wt = 0.0; // Pure Fe slice (sharp melting at 1811..1815 K)
        {
            const uint32_t nx = 28u;
            const uint32_t ny = 12u;
            const uint32_t nz = 4u;
            const uint32_t x0_cell = 4u, x1_cell = 24u;
            const uint32_t y0_cell = 4u, y1_cell = 8u;
            const uint32_t ppc_xy = 2u;
            const uint32_t n_parts = (x1_cell - x0_cell) * (y1_cell - y0_cell) * ppc_xy * ppc_xy;

            SimConfig cfg{};
            cfg.grid_nx = nx;
            cfg.grid_ny = ny;
            cfg.grid_nz = nz;
            cfg.dx = dx;
            cfg.max_particles = n_parts;
            cfg.max_bricks = kMaxBricks3D;
            cfg.slab_2d = use_slab;
            cfg.particles_per_cell = 4.0f;
            cfg.ambient_T_K = 293.15f;
            cfg.single_field = true;
            cfg.flags = kSimFlagEnableThermal | kSimFlagUseThermoLut;
            cfg.shader_dir = shader_dir;

            const std::vector<MaterialCard> mats = {fe_c};
            SimEngine sim(ctx, cfg, mats);

            const double h_hot = sampleLutForwardChannel(fe_c, 1900.0, x_wt, 0u, 0u);
            const double h_cold = sampleLutForwardChannel(fe_c, 1200.0, x_wt, 0u, 0u);

            std::vector<ParticleSoA> pts;
            pts.reserve(n_parts);
            for (uint32_t iy = y0_cell; iy < y1_cell; ++iy) {
                for (uint32_t ix = x0_cell; ix < x1_cell; ++ix) {
                    const bool is_hot = (ix < 14u);
                    const float h_init = static_cast<float>(is_hot ? h_hot : h_cold);
                    const float t_init = is_hot ? 1900.0f : 1200.0f;
                    for (uint32_t sy = 0; sy < ppc_xy; ++sy) {
                        const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc_xy) * dx;
                        for (uint32_t sx = 0; sx < ppc_xy; ++sx) {
                            const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc_xy) * dx;
                            ParticleSoA p{};
                            p.px_m[0] = encodeFixedPos3D(px_m, dx);
                            p.px_m[1] = encodeFixedPos3D(py_m, dx);
                            p.px_m[2] = encodeFixedPos3D(2.5 * dx, dx);
                            p.px_m[3] = packParticleMeta(0u, 1u, kRegimeRigid, 0u);
                            p.pv_h[3] = h_init;
                            SimEngine::packMicroState(p.pz, static_cast<float>(x_wt), 0.0f, 0.0f, 1.0f, 3.0f, 25.0f, t_init, 0.0f);
                            pts.push_back(p);
                        }
                    }
                }
            }

            sim.uploadParticles(pts);
            const Counters3D c0 = sim.computeStatsAndReadCounters();
            const double H0 = static_cast<double>(c0.stats[6]);

            const double dt_th = 0.003; // 3 ms (Fo ~ 0.023 << 0.12)
            const uint32_t n_cons_steps = 1000u;
            const StepTiming t_cons = sim.stepSubsteps(n_cons_steps, dt_th, 128u);
            const Counters3D c1 = sim.computeStatsAndReadCounters();
            const double H1 = static_cast<double>(c1.stats[6]);
            const double h_drift = std::fabs(H1 - H0) / std::max(std::fabs(H0), 1e-12);

            std::vector<ParticleSoA> snap;
            sim.downloadParticles(snap);
            float t_min_after = 1e9f, t_max_after = -1e9f;
            for (const auto& p : snap) {
                float xa, f1, f2, f3, ld, lr, tc, ox;
                SimEngine::unpackMicroState(p.pz, xa, f1, f2, f3, ld, lr, tc, ox);
                t_min_after = std::min(t_min_after, tc);
                t_max_after = std::max(t_max_after, tc);
            }

            std::printf(
                "  [stefan insulated] H0=%.6f J, H1=%.6f J, rel_drift=%.3e | T=[%.1f, %.1f] K | %.1f us/sub\n",
                H0, H1, h_drift, t_min_after, t_max_after, t_cons.us_per_substep);
            require(h_drift < 1e-3, "Insulated total enthalpy drift >= 1e-3");
            require(t_min_after > 1205.0f && t_max_after < 1895.0f, "Thermal diffusion did not progress in insulated slab");
        }

        // --------------------------------------------------------------------
        // Subtest B: Neumann 1D Solidification Front vs Analytical Solution
        // --------------------------------------------------------------------
        {
            const double T_wall = 1350.0; // Above A3 (1185 K) & T_Curie (1043 K) -> clean single-phase solid
            // Sample just outside the single 7.84 K ALUT texel straddling [1811, 1815] K
            // so cp_s has zero latent-heat contamination and H_liq carries 100% of L_fusion.
            const double T_sol_edge = 1807.5;
            const double T_liq_edge = 1816.5;
            const double T_m = 1813.0;

            const double H_wall = sampleLutForwardChannel(fe_c, T_wall,     x_wt, 0u, 0u);
            const double H_sol  = sampleLutForwardChannel(fe_c, T_sol_edge, x_wt, 0u, 0u);
            const double H_liq  = sampleLutForwardChannel(fe_c, T_liq_edge, x_wt, 0u, 0u);
            const double H_mid  = 0.5 * (H_sol + H_liq);
            const double cp_s   = (H_sol - H_wall) / (T_sol_edge - T_wall);
            const double L_eff  = (H_liq - H_sol) - cp_s * (T_liq_edge - T_sol_edge);
            const double alpha_s = fe_c.conductivity / (fe_c.rho * cp_s);
            const double ste = cp_s * (T_m - T_wall) / L_eff;
            const double lam = solveNeumannLambda(ste);

            // Material 1: high-heat-capacity cold Dirichlet boundary (matched rho so quadratic B-spline
            // interface stays centered at x_wall = wall_x1 * dx without spilling mass into x = wall_x1 + 1).
            MaterialCard cold_wall = fe_c;
            cold_wall.name = "ColdDirichletWall";
            cold_wall.has_lut = false;
            cold_wall.has_mlp = false;
            cold_wall.rho = fe_c.rho;
            cold_wall.specific_heat = 1e9;
            cold_wall.conductivity = fe_c.conductivity;

            const uint32_t nx = 64u;
            const uint32_t ny = 12u;
            const uint32_t nz = 4u;
            const uint32_t wall_x0 = 4u, wall_x1 = 8u;
            const uint32_t melt_x1 = 60u;
            const uint32_t y0_cell = 4u, y1_cell = 8u;
            const uint32_t ppc_xy = 2u;
            const uint32_t n_parts = (melt_x1 - wall_x0) * (y1_cell - y0_cell) * ppc_xy * ppc_xy;

            SimConfig cfg{};
            cfg.grid_nx = nx;
            cfg.grid_ny = ny;
            cfg.grid_nz = nz;
            cfg.dx = dx;
            cfg.max_particles = n_parts;
            cfg.max_bricks = kMaxBricks3D;
            cfg.slab_2d = use_slab;
            cfg.particles_per_cell = 4.0f;
            cfg.ambient_T_K = static_cast<float>(T_wall);
            cfg.single_field = false; // Separate wall (body 2) and melt (body 1) into distinct SMEM scaling runs
            cfg.flags = kSimFlagEnableThermal | kSimFlagUseThermoLut;
            cfg.shader_dir = shader_dir;

            const std::vector<MaterialCard> mats = {fe_c, cold_wall};
            SimEngine sim(ctx, cfg, mats);

            std::vector<ParticleSoA> pts;
            pts.reserve(n_parts);
            for (uint32_t iy = y0_cell; iy < y1_cell; ++iy) {
                for (uint32_t ix = wall_x0; ix < melt_x1; ++ix) {
                    const bool is_wall = (ix < wall_x1);
                    const uint32_t mat_id = is_wall ? 1u : 0u;
                    const uint32_t body_id = is_wall ? 2u : 1u;
                    const float h_init = is_wall ? 0.0f : static_cast<float>(H_liq);
                    const float t_init = static_cast<float>(is_wall ? T_wall : T_liq_edge);
                    for (uint32_t sy = 0; sy < ppc_xy; ++sy) {
                        const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc_xy) * dx;
                        for (uint32_t sx = 0; sx < ppc_xy; ++sx) {
                            const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc_xy) * dx;
                            ParticleSoA p{};
                            p.px_m[0] = encodeFixedPos3D(px_m, dx);
                            p.px_m[1] = encodeFixedPos3D(py_m, dx);
                            p.px_m[2] = encodeFixedPos3D(2.5 * dx, dx);
                            p.px_m[3] = packParticleMeta(mat_id, body_id, kRegimeRigid, 0u);
                            p.pv_h[3] = h_init;
                            SimEngine::packMicroState(p.pz, static_cast<float>(x_wt), 0.0f, 0.0f, 1.0f, 3.0f, 25.0f, t_init, 0.0f);
                            pts.push_back(p);
                        }
                    }
                }
            }

            sim.uploadParticles(pts);

            auto measureFront = [&](const std::vector<ParticleSoA>& snap) -> double {
                // Bin melt particles by sub-cell X columns (resolution dx/2)
                const uint32_t n_bins = (melt_x1 - wall_x1) * ppc_xy;
                std::vector<double> h_sum(n_bins, 0.0);
                std::vector<double> x_sum(n_bins, 0.0);
                std::vector<uint32_t> cnt(n_bins, 0u);
                const double x_wall_m = static_cast<double>(wall_x1) * dx;
                for (const auto& p : snap) {
                    if (unpackMatId(p.px_m[3]) != 0u) continue;
                    const double x_m = decodeFixedPos3D(p.px_m[0], dx);
                    const double rel = (x_m - x_wall_m) / (dx / static_cast<double>(ppc_xy));
                    if (rel < 0.0) continue;
                    const uint32_t b = static_cast<uint32_t>(rel);
                    if (b < n_bins) {
                        h_sum[b] += static_cast<double>(p.pv_h[3]);
                        x_sum[b] += x_m;
                        ++cnt[b];
                    }
                }
                for (uint32_t b = 1u; b < n_bins; ++b) {
                    if (cnt[b - 1u] == 0u || cnt[b] == 0u) continue;
                    const double h0 = h_sum[b - 1u] / cnt[b - 1u];
                    const double h1 = h_sum[b] / cnt[b];
                    if (h0 <= H_mid && h1 >= H_mid && h1 > h0) {
                        const double x0_m = x_sum[b - 1u] / cnt[b - 1u];
                        const double x1_m = x_sum[b] / cnt[b];
                        const double frac = (H_mid - h0) / (h1 - h0);
                        return (x0_m + frac * (x1_m - x0_m)) - x_wall_m;
                    }
                }
                return 0.0;
            };

            const double dt_th = 0.004; // 4 ms (Fo ~ 0.031 << 0.12)
            const uint32_t half_steps = (substeps_override > 0u) ? (substeps_override / 2u) : 2000u;

            std::vector<ParticleSoA> snap;
            const StepTiming t1_run = sim.stepSubsteps(half_steps, dt_th, 256u);
            const double t1 = sim.simTime();
            sim.downloadParticles(snap);
            const double xm1 = measureFront(snap);
            const double xm1_th = 2.0 * lam * std::sqrt(alpha_s * t1);
            const double err1 = std::fabs(xm1 - xm1_th) / xm1_th;

            const StepTiming t2_run = sim.stepSubsteps(half_steps, dt_th, 256u);
            const double t2 = sim.simTime();
            sim.downloadParticles(snap);
            const double xm2 = measureFront(snap);
            const double xm2_th = 2.0 * lam * std::sqrt(alpha_s * t2);
            const double err2 = std::fabs(xm2 - xm2_th) / xm2_th;

            const double sqrt_ratio = (xm1 > 0.0) ? (xm2 / xm1) : 0.0;

            std::printf(
                "  [stefan Neumann] Ste=%.4f lam=%.4f cp_s=%.1f J/kgK L_eff=%.0f J/kg alpha_s=%.3e m^2/s\n",
                ste, lam, cp_s, L_eff, alpha_s);
            std::printf(
                "  [stefan Neumann] t1=%.1f s: x_m=%.3f mm (theory %.3f mm, err=%.2f%%) | "
                "t2=%.1f s: x_m=%.3f mm (theory %.3f mm, err=%.2f%%) | x2/x1=%.4f (sqrt2=%.4f) | %.1f us/sub\n",
                t1, xm1 * 1e3, xm1_th * 1e3, err1 * 100.0,
                t2, xm2 * 1e3, xm2_th * 1e3, err2 * 100.0,
                sqrt_ratio, std::sqrt(2.0), 0.5 * (t1_run.us_per_substep + t2_run.us_per_substep));

            require(err1 <= 0.05, "Stefan solidification front x_m(t1) exceeded +/-5.0% of Neumann theory");
            require(err2 <= 0.05, "Stefan solidification front x_m(t2) exceeded +/-5.0% of Neumann theory");
        }
    }

    ctx.reset();
    verifyZeroValidationIssues(ctx, "stefan");
    std::printf("[verify] --test=stefan PASSED.\n");
}

// ============================================================================
// Gate: --test=jet (Fixed 3D Water Jet / Acoustic Contact)
// ============================================================================
void runJetGate(const std::filesystem::path& exe_dir,
                int32_t gpu_index,
                bool enable_validation,
                bool require_validation,
                uint32_t substeps_override) {
    using namespace engine;
    std::printf("[verify] Running --test=jet (3D Water Jet Per-Substep Slab Emission & Persistent Acoustic Contact)...\n");

    const MaterialCard water = loadCardDirectory(resolveRuntimePath("cards/water", exe_dir));
    const MaterialCard al    = loadCardDirectory(resolveRuntimePath("cards/aluminium_6061", exe_dir));
    const auto shader_dir    = resolveShaderDirForVerify(exe_dir);

    constexpr uint32_t kBodySolid  = 1u;
    constexpr uint32_t kBodyLiquid = 2u;

    rhi::ContextDesc desc{};
    desc.app_name = "alchemist_3d_verify_jet";
    desc.gpu_index = gpu_index;
    desc.enable_validation = enable_validation;
    desc.require_validation = require_validation;
    rhi::Context ctx(desc);

    {
        const double dx = 0.003; // 3 mm
        const uint32_t nx = 24u;
        const uint32_t ny = 48u;
        const uint32_t nz = 24u;
        const uint32_t ppc = 2u;
        const double dy_p = dx / static_cast<double>(ppc); // 1.5 mm exact particle slab pitch

        // Al-6061 target plate: 4.8 cm x 2.4 cm x 4.8 cm resting on frictionless y=4*dx wall
        const uint32_t plate_x0 = 4u,  plate_x1 = 20u;
        const uint32_t plate_y0 = 4u,  plate_y1 = 12u;
        const uint32_t plate_z0 = 4u,  plate_z1 = 20u;
        const uint32_t n_plate = (plate_x1 - plate_x0) * (plate_y1 - plate_y0) * (plate_z1 - plate_z0) * ppc * ppc * ppc;

        const double cx = 0.5 * static_cast<double>(nx) * dx;
        const double cz = 0.5 * static_cast<double>(nz) * dx;
        const double r_jet = 0.009; // 1.8 cm diameter circular 3D water jet
        const double y_nozzle = 36.0 * dx; // 7.2 cm above plate top (y=12*dx) so full 6 cm jet is airborne at cutoff

        // Precompute circular nozzle cross-section XZ particle offsets for one slab
        std::vector<std::pair<double, double>> nozzle_xz;
        for (uint32_t iz = 6u; iz < 18u; ++iz) {
            for (uint32_t ix = 6u; ix < 18u; ++ix) {
                for (uint32_t sz = 0u; sz < ppc; ++sz) {
                    const double pz_m = (static_cast<double>(iz) + (static_cast<double>(sz) + 0.5) / ppc) * dx;
                    for (uint32_t sx = 0u; sx < ppc; ++sx) {
                        const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc) * dx;
                        const double dr2 = (px_m - cx) * (px_m - cx) + (pz_m - cz) * (pz_m - cz);
                        if (dr2 <= r_jet * r_jet) {
                            nozzle_xz.emplace_back(px_m, pz_m);
                        }
                    }
                }
            }
        }

        const double jet_len_target = 0.060; // Exact 6.0 cm jet length
        const uint32_t n_slabs_6cm = static_cast<uint32_t>(std::lround(jet_len_target / dy_p)); // 40 slabs
        const uint32_t max_particles = n_plate + static_cast<uint32_t>(nozzle_xz.size()) * (n_slabs_6cm + 8u);

        SimConfig cfg{};
        cfg.grid_nx = nx;
        cfg.grid_ny = ny;
        cfg.grid_nz = nz;
        cfg.dx = dx;
        cfg.max_particles = max_particles;
        cfg.max_bricks = kMaxBricks3D;
        cfg.slab_2d = false; // Full 3D (SLAB_2D=0)
        cfg.particles_per_cell = 8.0f;
        cfg.wall_friction = 0.0f;
        cfg.bulk_visc_quad = 1.5f;
        cfg.bulk_visc_lin = 0.15f;
        cfg.single_field = false; // 2-body acoustic impedance contact
        cfg.flags = kSimFlagTrackPeakStress;
        cfg.stress_band_y0 = static_cast<float>(8.5 * dx);
        cfg.stress_band_y1 = static_cast<float>(11.0 * dx);
        cfg.region_y0 = static_cast<float>(6.0 * dx);
        cfg.region_y1 = static_cast<float>(10.5 * dx);
        cfg.shader_dir = shader_dir;

        const std::vector<MaterialCard> mats = {water, al};
        SimEngine sim(ctx, cfg, mats);

        auto buildPlate = [&]() -> std::vector<ParticleSoA> {
            std::vector<ParticleSoA> pts;
            pts.reserve(n_plate);
            for (uint32_t iz = plate_z0; iz < plate_z1; ++iz) {
                for (uint32_t iy = plate_y0; iy < plate_y1; ++iy) {
                    for (uint32_t ix = plate_x0; ix < plate_x1; ++ix) {
                        for (uint32_t sz = 0u; sz < ppc; ++sz) {
                            const double pz_m = (static_cast<double>(iz) + (static_cast<double>(sz) + 0.5) / ppc) * dx;
                            for (uint32_t sy = 0u; sy < ppc; ++sy) {
                                const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc) * dx;
                                for (uint32_t sx = 0u; sx < ppc; ++sx) {
                                    const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc) * dx;
                                    ParticleSoA p{};
                                    p.px_m[0] = encodeFixedPos3D(px_m, dx);
                                    p.px_m[1] = encodeFixedPos3D(py_m, dx);
                                    p.px_m[2] = encodeFixedPos3D(pz_m, dx);
                                    p.px_m[3] = packParticleMeta(1u, kBodySolid, 0u, 0u);
                                    SimEngine::packMicroState(p.pz, 1.0f, 0.0f, 0.0f, 1.0f, 3.0f, 25.0f, 293.15f, 0.0f);
                                    pts.push_back(p);
                                }
                            }
                        }
                    }
                }
            }
            return pts;
        };

        auto makeWaterSlab = [&](double y_m, double v_jet) -> std::vector<ParticleSoA> {
            std::vector<ParticleSoA> slab;
            slab.reserve(nozzle_xz.size());
            for (const auto& [px_m, pz_m] : nozzle_xz) {
                ParticleSoA p{};
                p.px_m[0] = encodeFixedPos3D(px_m, dx);
                p.px_m[1] = encodeFixedPos3D(y_m, dx);
                p.px_m[2] = encodeFixedPos3D(pz_m, dx);
                p.px_m[3] = packParticleMeta(0u, kBodyLiquid, 0u, 0u);
                p.pv_h[1] = static_cast<float>(-v_jet);
                SimEngine::packMicroState(p.pz, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 293.15f, 0.0f);
                slab.push_back(p);
            }
            return slab;
        };

        const double dt = 0.25 * dx / std::max(al.c_p, water.c_p);
        const double z_w = water.rho * water.c_p;
        const double z_a = al.rho * al.c_p;
        const double z_eff = (z_w * z_a) / (z_w + z_a);

        // --- Shot 1: High-velocity 6.0 cm 3D water jet (v = 450 m/s -> water-hammer > Al HEL) ---
        {
            const double v_jet = 450.0;
            sim.uploadParticles(buildPlate());
            sim.setBodyWaveSpeed(kBodyLiquid, static_cast<float>(water.c_p));

            // Exact per-substep slab emission: emit slab s at exact time t_s = s * dy_p / v_jet
            uint32_t emitted_slabs = 0u;
            double emit_accum = dy_p; // emit first slab immediately at t = 0
            const double t_emit_end = jet_len_target / v_jet;
            while (emitted_slabs < n_slabs_6cm) {
                if (emit_accum >= dy_p - 1e-12) {
                    const double overshoot = emit_accum - dy_p;
                    const double y_emit = y_nozzle - overshoot;
                    sim.appendParticles(makeWaterSlab(y_emit, v_jet));
                    emit_accum -= dy_p;
                    ++emitted_slabs;
                }
                if (emitted_slabs >= n_slabs_6cm) break;
                const uint32_t steps_to_next = std::max<uint32_t>(
                    1u, static_cast<uint32_t>(std::ceil((dy_p - emit_accum) / (v_jet * dt))));
                sim.stepSubsteps(steps_to_next, dt, steps_to_next);
                emit_accum += static_cast<double>(steps_to_next) * v_jet * dt;
            }
            // Advance any remaining fraction up to exact t_emit_end
            if (sim.simTime() < t_emit_end) {
                const uint32_t rem = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround((t_emit_end - sim.simTime()) / dt)));
                sim.stepSubsteps(rem, dt, rem);
            }

            // Verify EXACT 6.0 cm airborne water jet length right after emission stops!
            std::vector<ParticleSoA> snap_air;
            sim.downloadParticles(snap_air);
            double y_min_w = 1e9, y_max_w = -1e9;
            uint32_t water_cnt = 0u;
            for (const auto& p : snap_air) {
                if (unpackMatId(p.px_m[3]) == 0u) {
                    const double ym = decodeFixedPos3D(p.px_m[1], dx);
                    y_min_w = std::min(y_min_w, ym);
                    y_max_w = std::max(y_max_w, ym);
                    ++water_cnt;
                }
            }
            const double jet_len_meas = (y_max_w - y_min_w) + dy_p;
            const double len_err = std::fabs(jet_len_meas - jet_len_target) / jet_len_target;

            // Verify persistent bodyWave[BODY_LIQUID] after emission has ended!
            const float bw_after_emit = sim.bodyWaveSpeed(kBodyLiquid);
            require(std::fabs(bw_after_emit - static_cast<float>(water.c_p)) < 1e-2f,
                    "bodyWave[BODY_LIQUID] was lost after jet emission ended!");

            // Continue stepping through impact and sustained water-hammer impingement
            const double standoff = (y_nozzle - static_cast<double>(plate_y1) * dx);
            const double t_total = (standoff + jet_len_target) / v_jet + 4.5e-5;
            const uint32_t impact_steps = (substeps_override > 0u)
                ? substeps_override
                : static_cast<uint32_t>(std::ceil(std::max(t_total - sim.simTime(), 1e-5) / dt));
            const StepTiming imp_timing = sim.stepSubsteps(impact_steps, dt, 32u);
            const Counters3D c = sim.computeStatsAndReadCounters();

            // Verify bodyWave[BODY_LIQUID] STILL persists after impact
            const float bw_after_imp = sim.bodyWaveSpeed(kBodyLiquid);
            require(std::fabs(bw_after_imp - static_cast<float>(water.c_p)) < 1e-2f,
                    "bodyWave[BODY_LIQUID] was lost during jet impact!");

            const float peak_comp_pa = std::bit_cast<float>(c.peak_compression_bits);
            const float max_plast = std::bit_cast<float>(c.max_plastic_bits);
            const double p_wh_lin = z_eff * v_jet;

            // Verify sustained impulse by counting substeps with strong band compression (> 20 MPa)
            const auto trace = sim.readTrace(sim.substepCount());
            uint32_t sustained_steps = 0u;
            double max_band_avg = 0.0;
            for (const auto& ts : trace) {
                if (ts.count > 0.5f) {
                    const double avg = static_cast<double>(ts.sum_stress) / static_cast<double>(ts.count);
                    max_band_avg = std::max(max_band_avg, avg);
                    if (avg > 20.0e6) ++sustained_steps;
                }
            }
            const double sustained_us = static_cast<double>(sustained_steps) * dt * 1e6;

            std::printf(
                "  [jet 450 m/s] slabs=%u water_N=%u | L_jet=%.3f cm (target 6.000 cm, err=%.2f%%) | "
                "bodyWave[LIQ]=%.1f m/s\n",
                emitted_slabs, water_cnt, jet_len_meas * 100.0, len_err * 100.0, bw_after_imp);
            std::printf(
                "  [jet 450 m/s] peak_comp=%.1f MPa (band_avg=%.1f MPa, lin_Zeff*v=%.1f MPa) | "
                "sustained=%.1f us (%u steps) | plast_cnt=%u max_ep=%.4f | overflow=%u | %.1f us/sub\n",
                peak_comp_pa * 1e-6, max_band_avg * 1e-6, p_wh_lin * 1e-6,
                sustained_us, sustained_steps, c.plastic_count, max_plast, c.contact_overflow, imp_timing.us_per_substep);

            require(len_err <= 0.03, "Emitted water jet length deviated > 3% from exact 6.0 cm");
            require(c.contact_overflow == 0u, "Contact overflow occurred during 3D water jet impact");
            require(peak_comp_pa > 250.0e6f, "Water-hammer compression stress too low (< 250 MPa)");
            require(sustained_us >= 15.0, "Water-hammer acoustic impulse was not sustained (< 15 us)");
            require(c.plastic_count > 10u && max_plast > 0.005f, "Al-6061 target failed to reach plastic onset under 450 m/s water jet");
        }

        // --- Shot 2: Elastic sub-threshold water jet (v = 40 m/s -> clean acoustic impulse, zero plastic yield) ---
        {
            const double v_low = 40.0;
            const double y_low_nozzle = 15.5 * dx; // 1.05 cm standoff for fast elastic verification
            const uint32_t n_slabs_low = 14u;      // 2.1 cm slug
            sim.uploadParticles(buildPlate());
            sim.setBodyWaveSpeed(kBodyLiquid, static_cast<float>(water.c_p));

            // Pre-emit 14 exact slabs spaced by dy_p via appendParticles to test clean acoustic transfer below yield
            for (uint32_t s = 0u; s < n_slabs_low; ++s) {
                sim.appendParticles(makeWaterSlab(y_low_nozzle + static_cast<double>(s) * dy_p, v_low));
            }
            const double t_run = (0.0105 + 0.018) / v_low;
            const uint32_t low_steps = std::min<uint32_t>(
                (substeps_override > 0u) ? substeps_override : static_cast<uint32_t>(std::ceil(t_run / dt)),
                3600u);
            sim.stepSubsteps(low_steps, dt, 48u);
            const Counters3D c_low = sim.computeStatsAndReadCounters();
            const float peak_low_pa = std::bit_cast<float>(c_low.peak_compression_bits);

            std::printf(
                "  [jet  40 m/s] peak_comp=%.1f MPa (lin_Zeff*v=%.1f MPa) | region_plast=%u, total_plast=%u (expect 0)\n",
                peak_low_pa * 1e-6, (z_eff * v_low) * 1e-6, c_low.region_plastic, c_low.plastic_count);
            require(peak_low_pa > 15.0e6f && peak_low_pa < 250.0e6f, "Low-speed elastic water-hammer stress out of physical range");
            require(c_low.region_plastic == 0u && c_low.plastic_count == 0u,
                    "Spurious plastic yield occurred in sub-threshold 40 m/s water jet");
        }
    }

    ctx.reset();
    verifyZeroValidationIssues(ctx, "jet");
    std::printf("[verify] --test=jet PASSED.\n");
}

// ============================================================================
// Gate: --test=taylor (Full 3D SLAB_2D=0 OFHC Copper Taylor Cylinder Impact)
// ============================================================================
void runTaylorGate(const std::filesystem::path& exe_dir,
                   int32_t gpu_index,
                   bool enable_validation,
                   bool require_validation,
                   uint32_t substeps_override) {
    using namespace engine;
    std::printf("[verify] Running --test=taylor (Full 3D OFHC Copper Taylor Cylinder Impact, Banerjee 2005/2012)...\n");

    const MaterialCard cu = loadCardDirectory(resolveRuntimePath("cards/copper_ofhc", exe_dir));
    const auto shader_dir = resolveShaderDirForVerify(exe_dir);

    // Banerjee (2005/2012) & Wilkins OFHC Cu benchmark parameters (cards/copper_ofhc/validation_ref.json)
    const double L0 = 0.0254;      // 25.4 mm
    const double D0 = 0.0076;      // 7.6 mm
    const double R0 = 0.5 * D0;    // 3.8 mm
    const double v0 = 190.0;       // 190 m/s
    const double Lf_ref = 0.0162;  // 16.2 mm
    const double Df_ref = 0.0135;  // 13.5 mm

    rhi::ContextDesc desc{};
    desc.app_name = "alchemist_3d_verify_taylor";
    desc.gpu_index = gpu_index;
    desc.enable_validation = enable_validation;
    desc.require_validation = require_validation;
    rhi::Context ctx(desc);

    {
        const double dx = 0.00065; // 0.65 mm (~11.7 cells across D0, ~39 cells along L0)
        const uint32_t nx = 48u;
        const uint32_t ny = 48u;
        const uint32_t nz = 56u;
        const uint32_t ppc = 2u;

        const double cx = 0.5 * static_cast<double>(nx) * dx;
        const double cy = 0.5 * static_cast<double>(ny) * dx;
        const double z_bot = 4.2 * dx; // Immediately above rigid frictionless wall (cell.z < 4)
        const double z_top = z_bot + L0;

        std::vector<ParticleSoA> pts;
        const uint32_t iz0 = 4u;
        const uint32_t iz1 = std::min<uint32_t>(nz - 4u, static_cast<uint32_t>(std::ceil(z_top / dx)) + 1u);
        for (uint32_t iz = iz0; iz < iz1; ++iz) {
            for (uint32_t iy = 14u; iy < 34u; ++iy) {
                for (uint32_t ix = 14u; ix < 34u; ++ix) {
                    for (uint32_t sz = 0u; sz < ppc; ++sz) {
                        const double pz_m = (static_cast<double>(iz) + (static_cast<double>(sz) + 0.5) / ppc) * dx;
                        if (pz_m < z_bot || pz_m > z_top) continue;
                        for (uint32_t sy = 0u; sy < ppc; ++sy) {
                            const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc) * dx;
                            for (uint32_t sx = 0u; sx < ppc; ++sx) {
                                const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc) * dx;
                                const double r2 = (px_m - cx) * (px_m - cx) + (py_m - cy) * (py_m - cy);
                                if (r2 <= R0 * R0) {
                                    ParticleSoA p{};
                                    p.px_m[0] = encodeFixedPos3D(px_m, dx);
                                    p.px_m[1] = encodeFixedPos3D(py_m, dx);
                                    p.px_m[2] = encodeFixedPos3D(pz_m, dx);
                                    p.px_m[3] = packParticleMeta(0u, 1u, 0u, 0u);
                                    p.pv_h[2] = static_cast<float>(-v0);
                                    SimEngine::packMicroState(p.pz, 0.0f, 0.0f, 0.0f, 1.0f, 3.0f, 25.0f, 293.15f, 0.0f);
                                    pts.push_back(p);
                                }
                            }
                        }
                    }
                }
            }
        }

        SimConfig cfg{};
        cfg.grid_nx = nx;
        cfg.grid_ny = ny;
        cfg.grid_nz = nz;
        cfg.dx = dx;
        cfg.max_particles = static_cast<uint32_t>(pts.size());
        cfg.max_bricks = kMaxBricks3D;
        cfg.slab_2d = false; // True 3D (SLAB_2D=0)
        cfg.particles_per_cell = 8.0f;
        cfg.wall_friction = 0.0f; // Rigid frictionless wall
        cfg.bulk_visc_quad = 1.5f;
        cfg.bulk_visc_lin = 0.06f;
        cfg.ambient_T_K = 293.15f;
        cfg.single_field = true;
        cfg.flags = kSimFlagJohnsonCook;
        cfg.shader_dir = shader_dir;

        const std::vector<MaterialCard> mats = {cu};
        SimEngine sim(ctx, cfg, mats);
        sim.uploadParticles(pts);

        const Counters3D c0 = sim.computeStatsAndReadCounters();
        const double ke0 = static_cast<double>(c0.stats[4]);

        const double dt = 0.30 * dx / cu.c_p;
        const uint32_t max_steps = (substeps_override > 0u) ? substeps_override : 3000u;
        const uint32_t chunk = 100u;

        double total_wall = 0.0;
        uint32_t steps_done = 0u;
        double ke_ratio = 1.0;
        while (steps_done < max_steps) {
            const uint32_t run_n = std::min(chunk, max_steps - steps_done);
            const StepTiming st = sim.stepSubsteps(run_n, dt, 32u);
            total_wall += st.wall_seconds;
            steps_done += run_n;

            const Counters3D c = sim.computeStatsAndReadCounters();
            ke_ratio = static_cast<double>(c.stats[4]) / std::max(ke0, 1e-12);
            if (substeps_override == 0u && ke_ratio < 0.01) {
                break;
            }
        }

        std::vector<ParticleSoA> snap;
        sim.downloadParticles(snap);
        const Counters3D c_fin = sim.computeStatsAndReadCounters();

        double z_min = 1e9, z_max = -1e9;
        double max_T = 293.15;
        double max_ep = 0.0;
        for (const auto& p : snap) {
            const double zm = decodeFixedPos3D(p.px_m[2], dx);
            z_min = std::min(z_min, zm);
            z_max = std::max(z_max, zm);
            max_ep = std::max(max_ep, static_cast<double>(p.ph2_s[1]));

            float xa, f1, f2, f3, ld, lr, tc, ox;
            SimEngine::unpackMicroState(p.pz, xa, f1, f2, f3, ld, lr, tc, ox);
            max_T = std::max(max_T, static_cast<double>(tc));
            require(std::isfinite(p.pv_h[0]) && std::isfinite(p.pv_h[1]) && std::isfinite(p.pv_h[2]) && std::isfinite(tc),
                    "Non-finite particle state in Taylor cylinder impact");
        }

        // Measure foot radius near impact face (z <= z_min + 2.5 * dx)
        std::vector<double> foot_radii;
        for (const auto& p : snap) {
            const double zm = decodeFixedPos3D(p.px_m[2], dx);
            if (zm <= z_min + 2.5 * dx) {
                const double xm = decodeFixedPos3D(p.px_m[0], dx);
                const double ym = decodeFixedPos3D(p.px_m[1], dx);
                foot_radii.push_back(std::hypot(xm - cx, ym - cy));
            }
        }
        std::sort(foot_radii.begin(), foot_radii.end());
        require(!foot_radii.empty(), "No mushroom foot particles found");

        const double p_pitch = dx / static_cast<double>(ppc);
        const double r_max = foot_radii.back();
        const double r_p99 = foot_radii[static_cast<size_t>(0.99 * static_cast<double>(foot_radii.size() - 1u))];
        const double Lf_meas = (z_max - z_min) + p_pitch;
        const double Df_meas = 2.0 * (r_p99 + 0.5 * p_pitch);
        const double Df_max  = 2.0 * (r_max + 0.5 * p_pitch);

        const double Lf_err = std::fabs(Lf_meas - Lf_ref) / Lf_ref;
        const double Df_err = std::fabs(Df_meas - Df_ref) / Df_ref;
        const double dT_max = max_T - 293.15;
        const double us_per_sub = (total_wall * 1e6) / std::max<uint32_t>(steps_done, 1u);

        std::printf(
            "  [taylor 3D] N=%zu steps=%u (t=%.1f us) KE/KE0=%.4f | failed=%u | %.1f us/sub\n",
            snap.size(), steps_done, sim.simTime() * 1e6, ke_ratio, c_fin.failed_count, us_per_sub);
        std::printf(
            "  [taylor 3D] L_f=%.3f mm (ref %.3f mm, err=%.2f%%) | D_f=%.3f mm (max %.3f mm, ref %.3f mm, err=%.2f%%) | "
            "max_ep=%.3f | max_dT=%.1f K (T_max=%.1f K)\n",
            Lf_meas * 1e3, Lf_ref * 1e3, Lf_err * 100.0,
            Df_meas * 1e3, Df_max * 1e3, Df_ref * 1e3, Df_err * 100.0,
            max_ep, dT_max, max_T);

        require(ke_ratio < 0.02, "Taylor cylinder did not decelerate to rebound (KE/KE0 >= 2%)");
        require(Lf_err <= 0.05, "Taylor cylinder final length L_f exceeded +/-5.0% of Banerjee/Wilkins reference");
        require(Df_err <= 0.05, "Taylor cylinder mushroom diameter D_f exceeded +/-5.0% of Banerjee/Wilkins reference");
        require(dT_max > 40.0, "Adiabatic Taylor-Quinney heating (max_T - T0) was <= 40 K");
    }

    ctx.reset();
    verifyZeroValidationIssues(ctx, "taylor");
    std::printf("[verify] --test=taylor PASSED.\n");
}

// ============================================================================
// Gate: --test=jominy (Full Atomic -> Microstructure -> Macro 3D Jominy Quench
//                      + Coupled 3D Blade Sori & Acoustic Shift via fem_3d)
// ============================================================================
void runJominyGate(const std::filesystem::path& exe_dir,
                   int32_t gpu_index,
                   bool enable_validation,
                   bool require_validation,
                   uint32_t substeps_override) {
    using namespace engine;
    std::printf("[verify] Running --test=jominy (3D ALUT+JMAK+KM Jominy Quench + Coupled 3D Blade Sori & Acoustics)...\n");

    const MaterialCard fe_c  = loadCardDirectory(resolveRuntimePath("cards/fe_c", exe_dir));
    const MaterialCard water = loadCardDirectory(resolveRuntimePath("cards/water", exe_dir));
    require(fe_c.has_lut, "cards/fe_c must have thermo_lut.bin (ALUT)");
    const auto shader_dir = resolveShaderDirForVerify(exe_dir);

    // SAE 1045 medium-carbon Jominy hardenability steel (0.45 wt% C -> Ms = 621.8 K per validation_ref.json)
    const double x_wt = 0.45;
    const double T_aust = 1123.15; // 850 C austenitizing temperature
    const double T_water = 293.15; // 20 C water quench bath
    const double h_aust = sampleLutForwardChannel(fe_c, T_aust, x_wt, 0u, 0u);

    // Material 1: Isothermal forced water-quench sink (k = cards/water k = 0.598 triggers Nukiyama-Leidenfrost boiling in grid.comp)
    MaterialCard quench_water = fe_c;
    quench_water.name = "LeidenfrostWaterSink";
    quench_water.has_lut = false;
    quench_water.has_mlp = false;
    quench_water.rho = fe_c.rho;
    quench_water.specific_heat = 1.0e9;
    quench_water.conductivity = water.conductivity; // 0.598 W/(m*K)
    quench_water.bain_dv_v = 0.0;

    rhi::ContextDesc desc{};
    desc.app_name = "alchemist_3d_verify_jominy";
    desc.gpu_index = gpu_index;
    desc.enable_validation = enable_validation;
    desc.require_validation = require_validation;
    rhi::Context ctx(desc);

    {
        // --------------------------------------------------------------------
        // Part A: Full 3D (SLAB_2D=0) Jominy End-Quench Bar on GPU
        // --------------------------------------------------------------------
        {
            const double dx = 0.0010; // 1.0 mm (resolves ASTM A255 J1.5 quenched face skin cleanly)
            const uint32_t nx = 32u;
            const uint32_t ny = 12u;
            const uint32_t nz = 12u;
            const uint32_t ppc = 2u;

            const uint32_t bath_x0 = 4u, bath_x1 = 7u;
            const uint32_t bar_x0  = 7u, bar_x1  = 29u;  // 22 cells = 22 mm Jominy bar (insulated sides & far end)
            const uint32_t yz0 = 4u, yz1 = 8u;           // 4 mm x 4 mm 3D cross-section

            std::vector<ParticleSoA> pts;
            pts.reserve((bar_x1 - bath_x0) * (yz1 - yz0) * (yz1 - yz0) * ppc * ppc * ppc);
            for (uint32_t iz = yz0; iz < yz1; ++iz) {
                for (uint32_t iy = yz0; iy < yz1; ++iy) {
                    for (uint32_t ix = bath_x0; ix < bar_x1; ++ix) {
                        const bool is_bath = (ix < bath_x1);
                        const uint32_t mat_id = is_bath ? 1u : 0u;
                        const uint32_t body_id = is_bath ? 2u : 1u;
                        const float h_init = (mat_id == 0u) ? static_cast<float>(h_aust) : 0.0f;
                        const float t_init = static_cast<float>((mat_id == 0u) ? T_aust : T_water);
                        const float f_aust = (mat_id == 0u) ? 1.0f : 0.0f;
                        const float f_pearl = (mat_id == 0u) ? 0.0f : 1.0f;
                        for (uint32_t sz = 0u; sz < ppc; ++sz) {
                            const double pz_m = (static_cast<double>(iz) + (static_cast<double>(sz) + 0.5) / ppc) * dx;
                            for (uint32_t sy = 0u; sy < ppc; ++sy) {
                                const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc) * dx;
                                for (uint32_t sx = 0u; sx < ppc; ++sx) {
                                    const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc) * dx;
                                    ParticleSoA p{};
                                    p.px_m[0] = encodeFixedPos3D(px_m, dx);
                                    p.px_m[1] = encodeFixedPos3D(py_m, dx);
                                    p.px_m[2] = encodeFixedPos3D(pz_m, dx);
                                    p.px_m[3] = packParticleMeta(mat_id, body_id, kRegimeRigid, 0u);
                                    p.pv_h[3] = h_init;
                                    SimEngine::packMicroState(p.pz, static_cast<float>(x_wt), f_aust, 0.0f, f_pearl,
                                                              3.0f, 25.0f, t_init, 0.0f);
                                    pts.push_back(p);
                                }
                            }
                        }
                    }
                }
            }

            SimConfig cfg{};
            cfg.grid_nx = nx;
            cfg.grid_ny = ny;
            cfg.grid_nz = nz;
            cfg.dx = dx;
            cfg.max_particles = static_cast<uint32_t>(pts.size());
            cfg.max_bricks = kMaxBricks3D;
            cfg.slab_2d = false; // Full 3D (SLAB_2D=0)
            cfg.particles_per_cell = 8.0f;
            cfg.ambient_T_K = static_cast<float>(T_water);
            cfg.single_field = false;
            cfg.flags = kSimFlagEnableThermal | kSimFlagUseThermoLut | kSimFlagEnableKinetics | kSimFlagLeidenfrostQuench;
            cfg.shader_dir = shader_dir;

            const std::vector<MaterialCard> mats = {fe_c, quench_water};
            SimEngine sim(ctx, cfg, mats);
            sim.uploadParticles(pts);

            // Large thermal timesteps (dt = 4 ms, Fo = 0.044 << 0.12) for 20.0 s total quench
            const double dt_th = 0.004;
            const uint32_t n_steps = (substeps_override > 0u) ? substeps_override : 5000u;
            const StepTiming jt = sim.stepSubsteps(n_steps, dt_th, 256u);

            std::vector<ParticleSoA> snap;
            sim.downloadParticles(snap);

            const double x_face_m = static_cast<double>(bar_x0) * dx;
            double face_fM = 0.0, face_fP = 0.0, face_T = 0.0;
            uint32_t face_n = 0u;
            double far_fM = 0.0, far_fP = 0.0, far_T = 0.0;
            uint32_t far_n = 0u;
            double max_phase_err = 0.0;

            for (const auto& p : snap) {
                if (unpackMatId(p.px_m[3]) != 0u) continue;
                const double dist_m = decodeFixedPos3D(p.px_m[0], dx) - x_face_m;
                float xa, fA, fM, fP, ld, lr, tc, ox;
                SimEngine::unpackMicroState(p.pz, xa, fA, fM, fP, ld, lr, tc, ox);
                require(std::isfinite(fA) && std::isfinite(fM) && std::isfinite(fP) && std::isfinite(tc),
                        "Non-finite microstructure state in 3D Jominy quench");
                max_phase_err = std::max(max_phase_err, std::fabs(static_cast<double>(fA + fM + fP) - 1.0));
                if (dist_m < 0.0010) {
                    face_fM += fM; face_fP += fP; face_T += tc; ++face_n;
                } else if (dist_m > 0.0160) {
                    far_fM += fM; far_fP += fP; far_T += tc; ++far_n;
                }
            }
            require(face_n > 0u && far_n > 0u, "Missing Jominy face/far-end samples");
            face_fM /= face_n; face_fP /= face_n; face_T /= face_n;
            far_fM  /= far_n;  far_fP  /= far_n;  far_T  /= far_n;

            std::printf(
                "  [jominy 3D bar] t=%.1f s (%u steps, dt=%.0f ms, %.1f us/sub) | phase_sum_err=%.4f\n",
                sim.simTime(), n_steps, dt_th * 1e3, jt.us_per_substep, max_phase_err);
            std::printf(
                "  [jominy 3D bar] Quenched face (0-1.0 mm): f_mart=%.3f, f_pearl=%.3f, T=%.1f K | "
                "Far end (16-22 mm): f_mart=%.3f, f_pearl=%.3f, T=%.1f K\n",
                face_fM, face_fP, face_T, far_fM, far_fP, far_T);

            require(face_fM > 0.90, "Jominy quenched face f_mart did not exceed 0.90");
            require(far_fP > 0.50, "Jominy slow-cooled far end f_pearl did not exceed 0.50");
            require(far_fM < 0.25, "Jominy slow-cooled far end f_mart did not stay < 0.25");
            require(max_phase_err < 0.025, "Jominy phase sum conservation drifted > 0.025");
        }

        // --------------------------------------------------------------------
        // Part B: Differentially-Quenched 3D Steel Blade (Yaki-Ire) -> Coupled engine::fem3d
        //         Bare cutting edge [0, W/3] quenched in 3D water bath on +/-Z flats & edge;
        //         clay-coated spine [W/3, W] insulated -> real GPU pz -> 3D Sori + Acoustic Shift!
        // --------------------------------------------------------------------
        {
            const double dx = 0.0020;      // 2.0 mm
            const double blade_L = 0.240;  // 240 mm along X (120 cells)
            const double blade_W = 0.030;  //  30 mm along Y ( 15 cells: y=0 cutting edge, y=W clay spine)
            const double blade_t = 0.004;  //   4 mm along Z (  2 cells)

            const uint32_t nx = 132u;
            const uint32_t ny = 28u;
            const uint32_t nz = 12u;
            const uint32_t ppc = 2u;

            const uint32_t bx0 = 6u,  bx1 = 126u; // 120 cells = 240 mm
            const uint32_t wy0 = 5u,  wy1 = 8u;   // Water bath below cutting edge
            const uint32_t by0 = 8u,  by1 = 23u;  // 15 cells = 30 mm blade width
            const uint32_t hamon_y = 13u;         // Uncoated cutting edge y in [8..13) (10 mm = W/3), clay spine [13..23)
            const uint32_t wz0 = 3u,  bz0 = 5u, bz1 = 7u, wz1 = 9u; // 2 cells = 4 mm blade flanked by +/-Z water on bare edge

            std::vector<ParticleSoA> pts;
            for (uint32_t iz = wz0; iz < wz1; ++iz) {
                const bool is_z_bath = (iz < bz0 || iz >= bz1);
                for (uint32_t iy = wy0; iy < by1; ++iy) {
                    const bool is_y_bath = (iy < wy1);
                    const bool is_bare_edge = (iy >= by0 && iy < hamon_y);
                    // Only spawn particles for: (a) steel blade [by0..by1)x[bz0..bz1),
                    // (b) water below cutting edge, (c) water on +/-Z flats of bare edge [by0..hamon_y)
                    bool spawn = false;
                    bool is_water = false;
                    if (!is_z_bath && iy >= by0) {
                        spawn = true;
                        is_water = false;
                    } else if (!is_z_bath && is_y_bath) {
                        spawn = true;
                        is_water = true;
                    } else if (is_z_bath && (is_y_bath || is_bare_edge)) {
                        spawn = true;
                        is_water = true;
                    }
                    if (!spawn) continue;

                    const uint32_t mat_id  = is_water ? 1u : 0u;
                    const uint32_t body_id = is_water ? 2u : 1u;
                    const float h_init = (mat_id == 0u) ? static_cast<float>(h_aust) : 0.0f;
                    const float t_init = static_cast<float>((mat_id == 0u) ? T_aust : T_water);
                    const float f_aust = (mat_id == 0u) ? 1.0f : 0.0f;
                    const float f_pearl = (mat_id == 0u) ? 0.0f : 1.0f;

                    for (uint32_t ix = bx0; ix < bx1; ++ix) {
                        for (uint32_t sz = 0u; sz < ppc; ++sz) {
                            const double pz_m = (static_cast<double>(iz) + (static_cast<double>(sz) + 0.5) / ppc) * dx;
                            for (uint32_t sy = 0u; sy < ppc; ++sy) {
                                const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc) * dx;
                                for (uint32_t sx = 0u; sx < ppc; ++sx) {
                                    const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc) * dx;
                                    ParticleSoA p{};
                                    p.px_m[0] = encodeFixedPos3D(px_m, dx);
                                    p.px_m[1] = encodeFixedPos3D(py_m, dx);
                                    p.px_m[2] = encodeFixedPos3D(pz_m, dx);
                                    p.px_m[3] = packParticleMeta(mat_id, body_id, kRegimeRigid, 0u);
                                    p.pv_h[3] = h_init;
                                    SimEngine::packMicroState(p.pz, static_cast<float>(x_wt), f_aust, 0.0f, f_pearl,
                                                              3.0f, 25.0f, t_init, 0.0f);
                                    pts.push_back(p);
                                }
                            }
                        }
                    }
                }
            }

            SimConfig cfg{};
            cfg.grid_nx = nx;
            cfg.grid_ny = ny;
            cfg.grid_nz = nz;
            cfg.dx = dx;
            cfg.max_particles = static_cast<uint32_t>(pts.size());
            cfg.max_bricks = kMaxBricks3D;
            cfg.slab_2d = false;
            cfg.particles_per_cell = 8.0f;
            cfg.ambient_T_K = static_cast<float>(T_water);
            cfg.single_field = false;
            cfg.flags = kSimFlagEnableThermal | kSimFlagUseThermoLut | kSimFlagEnableKinetics | kSimFlagLeidenfrostQuench;
            cfg.shader_dir = shader_dir;

            const std::vector<MaterialCard> mats = {fe_c, quench_water};
            SimEngine sim(ctx, cfg, mats);
            sim.uploadParticles(pts);

            const double dt_th = 0.015;
            const uint32_t blade_steps = (substeps_override > 0u) ? substeps_override : 1600u; // 24.0 s differential quench
            const StepTiming bt = sim.stepSubsteps(blade_steps, dt_th, 128u);

            std::vector<ParticleSoA> snap;
            sim.downloadParticles(snap);

            // Build 3D QM6/EAS-9 HexMesh matching the 240 mm x 30 mm x 4 mm blade
            using namespace engine::fem3d;
            const uint32_t fem_nx = 32u, fem_ny = 6u, fem_nz = 2u;
            HexMaterial annealed_mat;
            annealed_mat.E     = fe_c.E;
            annealed_mat.nu    = fe_c.nu;
            annealed_mat.rho   = fe_c.rho;
            annealed_mat.q_inv = fe_c.q_inv_acoustic; // 4.0e-4 (annealed ferrite/pearlite)

            HexMesh annealed_mesh = HexMesh::makeBox(blade_L, blade_W, blade_t, fem_nx, fem_ny, fem_nz, annealed_mat);
            HexMesh quenched_mesh = annealed_mesh;

            // Map real GPU-simulated pz (f_mart, f_pearl, T) directly onto each 3D hex element!
            const size_t n_elems = quenched_mesh.elements.size();
            const size_t n_bins = static_cast<size_t>(fem_nx) * fem_ny * fem_nz;
            std::vector<double> bin_fM(n_bins, 0.0), bin_fP(n_bins, 0.0), bin_T(n_bins, 0.0);
            std::vector<uint32_t> bin_cnt(n_bins, 0u);

            const double ox_m = static_cast<double>(bx0) * dx;
            const double oy_m = static_cast<double>(by0) * dx;
            const double oz_m = static_cast<double>(bz0) * dx;

            double edge_fM = 0.0, spine_fP = 0.0, spine_fM = 0.0;
            uint32_t edge_cnt = 0u, spine_cnt = 0u;

            for (const auto& p : snap) {
                if (unpackMatId(p.px_m[3]) != 0u) continue;
                const double lx = decodeFixedPos3D(p.px_m[0], dx) - ox_m;
                const double ly = decodeFixedPos3D(p.px_m[1], dx) - oy_m;
                const double lz = decodeFixedPos3D(p.px_m[2], dx) - oz_m;
                float xa, fA, fM, fP, ld, lr, tc, ox;
                SimEngine::unpackMicroState(p.pz, xa, fA, fM, fP, ld, lr, tc, ox);

                if (ly < 0.0080) { edge_fM += fM; ++edge_cnt; }
                if (ly > 0.0180) { spine_fP += fP; spine_fM += fM; ++spine_cnt; }

                const uint32_t ex = std::min<uint32_t>(fem_nx - 1u, static_cast<uint32_t>(std::max(0.0, lx / blade_L) * fem_nx));
                const uint32_t ey = std::min<uint32_t>(fem_ny - 1u, static_cast<uint32_t>(std::max(0.0, ly / blade_W) * fem_ny));
                const uint32_t ez = std::min<uint32_t>(fem_nz - 1u, static_cast<uint32_t>(std::max(0.0, lz / blade_t) * fem_nz));
                const size_t b = (static_cast<size_t>(ez) * fem_ny + ey) * fem_nx + ex;
                bin_fM[b] += fM; bin_fP[b] += fP; bin_T[b] += tc; ++bin_cnt[b];
            }

            const double q_inv_mart = 0.00025; // cards/fe_c/card.json internal_friction_Q_inv_martensite
            for (size_t ei = 0; ei < n_elems; ++ei) {
                auto& elem = quenched_mesh.elements[ei];
                Vec3d c{};
                for (int a = 0; a < 8; ++a) c = c + quenched_mesh.nodes[elem.nodes[a]];
                c = c * 0.125;
                const uint32_t ex = std::min<uint32_t>(fem_nx - 1u, static_cast<uint32_t>(std::max(0.0, c.x / blade_L) * fem_nx));
                const uint32_t ey = std::min<uint32_t>(fem_ny - 1u, static_cast<uint32_t>(std::max(0.0, c.y / blade_W) * fem_ny));
                const uint32_t ez = std::min<uint32_t>(fem_nz - 1u, static_cast<uint32_t>(std::max(0.0, c.z / blade_t) * fem_nz));
                const size_t b = (static_cast<size_t>(ez) * fem_ny + ey) * fem_nx + ex;
                const double fm = (bin_cnt[b] > 0u) ? (bin_fM[b] / bin_cnt[b]) : 0.0;
                elem.mat.eigenstrain = SymMat6d::volumetric(fe_c.bain_dv_v * fm);
                // Real untempered BCT martensite elastic softening (~8% E drop: 210 -> 193 GPa, Speich & Leslie 1973),
                // Bain volume density drop rho0/(1+dV/V), and lower internal friction Q^-1 (cards/fe_c/card.json)
                elem.mat.E     = fe_c.E * (1.0 - 0.08 * fm);
                elem.mat.rho   = fe_c.rho / (1.0 + fe_c.bain_dv_v * fm);
                elem.mat.q_inv = fe_c.q_inv_acoustic * (1.0 - fm) + q_inv_mart * fm;
            }

            QuasistaticOptions qs_opts;
            qs_opts.formulation = ElementFormulation::QM6_EAS9;
            qs_opts.auto_pin_rigid_body = true;
            const QuasistaticResult qs = solveQuasistatic(quenched_mesh, {}, {}, qs_opts);
            require(qs.success && qs.relative_residual < 1.0e-10, "Coupled 3D blade quasistatic sori solve failed");

            auto avgYDispAtX = [&](double x_target) -> double {
                double sum = 0.0;
                int cnt = 0;
                for (uint32_t i = 0; i < quenched_mesh.numNodes(); ++i) {
                    if (std::fabs(quenched_mesh.nodes[i].x - x_target) < 1.0e-7) {
                        sum += qs.u[3u * i + 1u];
                        ++cnt;
                    }
                }
                return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
            };

            const double y0   = avgYDispAtX(0.0);
            const double y50  = avgYDispAtX(0.5 * blade_L);
            const double y100 = avgYDispAtX(blade_L);
            // Positive edge-convex sori: ends curve toward +y (spine) relative to mid-length
            const double sori_mm = (0.5 * (y0 + y100) - y50) * 1.0e3;

            // Update quenched blade coordinates with sori warp before 3D modal acoustic extraction
            HexMesh warped_quenched_mesh = quenched_mesh;
            for (uint32_t i = 0; i < warped_quenched_mesh.numNodes(); ++i) {
                warped_quenched_mesh.nodes[i].x += qs.u[3u * i + 0u];
                warped_quenched_mesh.nodes[i].y += qs.u[3u * i + 1u];
                warped_quenched_mesh.nodes[i].z += qs.u[3u * i + 2u];
            }

            ModalOptions m_opts;
            m_opts.num_modes = 6;
            m_opts.formulation = ElementFormulation::QM6_EAS9;
            m_opts.mass_form = MassFormulation::Consistent;
            m_opts.free_free = true;
            m_opts.tol = 1.0e-9;

            const ModalResult m_ann = solveModal(annealed_mesh, {}, m_opts);
            const ModalResult m_qnc = solveModal(warped_quenched_mesh, {}, m_opts);
            require(m_ann.success && !m_ann.modes.empty(), "Annealed 3D blade modal solve failed");
            require(m_qnc.success && !m_qnc.modes.empty(), "Quenched 3D blade modal solve failed");

            const double f1_ann = m_ann.modes[0].freq_hz;
            const double f1_qnc = m_qnc.modes[0].freq_hz;
            const double z1_ann = m_ann.modes[0].zeta;
            const double z1_qnc = m_qnc.modes[0].zeta;
            const double freq_shift_pct = 100.0 * (f1_qnc - f1_ann) / f1_ann;
            const double zeta_shift_pct = 100.0 * (z1_qnc - z1_ann) / z1_ann;

            edge_fM  /= std::max<uint32_t>(edge_cnt, 1u);
            spine_fP /= std::max<uint32_t>(spine_cnt, 1u);
            spine_fM /= std::max<uint32_t>(spine_cnt, 1u);

            std::printf(
                "  [jominy 3D blade] GPU quench t=%.1f s (%.1f us/sub) | edge f_mart=%.3f | spine f_pearl=%.3f, f_mart=%.3f\n",
                sim.simTime(), bt.us_per_substep, edge_fM, spine_fP, spine_fM);
            std::printf(
                "  [jominy 3D blade] Coupled FEM sori = %+.3f mm (res=%.2e) | "
                "f1: annealed=%.2f Hz -> quenched=%.2f Hz (%+.2f%%) | "
                "zeta1: %.3e -> %.3e (%+.2f%%)\n",
                sori_mm, qs.relative_residual, f1_ann, f1_qnc, freq_shift_pct, z1_ann, z1_qnc, zeta_shift_pct);

            require(edge_fM > 0.80, "Differentially quenched blade edge f_mart <= 0.80");
            require(spine_fP > 0.50, "Differentially quenched blade spine f_pearl <= 0.50");
            require(sori_mm > 1.0, "Coupled 3D blade positive edge-convex sori curvature <= 1.0 mm");
            require(std::fabs(freq_shift_pct) > 0.25, "Quenched vs annealed fundamental frequency shift too small (< 0.25%)");
            require(z1_qnc < z1_ann && std::fabs(zeta_shift_pct) > 5.0,
                    "Quenched vs annealed acoustic damping shift not observed (> 5% reduction expected)");
        }
    }

    ctx.reset();
    verifyZeroValidationIssues(ctx, "jominy");
    std::printf("[verify] --test=jominy PASSED.\n");
}

// ============================================================================
// Gate: --test=mlp (Portable FP16 SMEM AMLP Live GPU Parity Gate: tanh + SiLU)
// ============================================================================
void runMlpGate(const std::filesystem::path& exe_dir,
                int32_t gpu_index,
                bool enable_validation,
                bool require_validation) {
    using namespace engine;
    std::printf("[verify] Running --test=mlp (Portable FP16 SMEM AMLP 16->16->16->8 Live GPU Parity Gate)...\n");

    const MaterialCard base_card = loadCardDirectory(resolveRuntimePath("cards/aluminium_6061", exe_dir));
    const auto shader_dir = resolveShaderDirForVerify(exe_dir);

    auto runActivationMode = [&](const rhi::Context& ctx, bool use_silu) {
        const char* act_name = use_silu ? "SiLU" : "tanh";

        // Build deterministic non-zero 16->16->16->8 AMLP payload & verify via strict parseMlpBinary
        MlpHeader hdr{};
        std::memcpy(hdr.magic, kMlpMagic, 4);
        hdr.version = kMlpVersion;
        hdr.in_dim = kMlpInputDim;
        hdr.hidden_dim = 16u;
        hdr.num_hidden = 2u;
        hdr.out_dim = kMlpOutputDim;
        hdr.flags = kMlpFlagResidualEnabled | (use_silu ? kMlpFlagActSilu : 0u);
        hdr.reserved = 0u;

        MlpNormStats norm{};
        const float means[16] = {
            600.0f, 0.0f, 0.5f, 0.5f, 0.25f, 0.25f, 2.5f, 24.0f,
            0.05f, -5.0f, 0.1f, 0.1f, 0.0f, 0.5f, 0.5f, 0.1f
        };
        const float scales[16] = {
            300.0f, 500.0f, 0.5f, 0.5f, 0.5f, 0.5f, 2.0f, 5.0f,
            0.1f, 5.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.5f, 0.5f
        };
        for (uint32_t i = 0; i < 16u; ++i) {
            norm.mean[i] = means[i];
            norm.scale[i] = scales[i];
        }

        const size_t n_halves = mlpWeightHalfCount(hdr);
        require(n_halves == 680u, "16->16->16->8 AMLP half count must be 680");
        std::vector<uint16_t> w_halves(n_halves);
        for (size_t i = 0; i < n_halves; ++i) {
            const float val = 0.28f * std::sin(static_cast<float>(i) * 0.73f + (use_silu ? 1.1f : 0.3f))
                            + 0.11f * std::cos(static_cast<float>(i) * 1.91f);
            w_halves[i] = floatToHalf(val);
        }

        // Round-trip through binary serializer + strict parseMlpBinary
        std::vector<uint8_t> raw_bytes(sizeof(MlpHeader) + sizeof(MlpNormStats) + n_halves * sizeof(uint16_t));
        std::memcpy(raw_bytes.data(), &hdr, sizeof(MlpHeader));
        std::memcpy(raw_bytes.data() + sizeof(MlpHeader), &norm, sizeof(MlpNormStats));
        std::memcpy(raw_bytes.data() + sizeof(MlpHeader) + sizeof(MlpNormStats), w_halves.data(), n_halves * sizeof(uint16_t));

        MaterialCard mlp_card = base_card;
        mlp_card.has_lut = false;
        mlp_card.has_mlp = true;
        mlp_card.bain_dv_v = 0.0; // Isolate pure MLP kinetics + J2 yieldResidual check
        parseMlpBinary(raw_bytes, mlp_card.mlp_header, mlp_card.mlp_norm, mlp_card.mlp_weight_half_data, "test_mlp.bin");

        // CPU reference matching common_3d.glsl & g2p2g.comp
        auto cpuActivate = [&](float x) -> float {
            const float xc = std::clamp(x, -20.0f, 20.0f);
            if (use_silu) return xc / (1.0f + std::exp(-xc));
            return std::tanh(xc);
        };
        auto cpuSoftplus = [](float x) -> float {
            if (x > 20.0f) return x;
            if (x < -20.0f) return 0.0f;
            return std::log(1.0f + std::exp(x));
        };
        auto cpuExpIntegrate = [](float z, float z_inf, float tau_inv, float dt_k) -> float {
            return z_inf + (z - z_inf) * std::exp(-std::max(tau_inv, 0.0f) * std::max(dt_k, 0.0f));
        };
        auto cpuEvalMlp = [&](const float x_in[16], float y_out[8]) {
            float h0[16];
            for (int i = 0; i < 16; ++i) {
                h0[i] = std::clamp((x_in[i] - mlp_card.mlp_norm.mean[i]) / mlp_card.mlp_norm.scale[i], -8.0f, 8.0f);
            }
            const auto& w = mlp_card.mlp_weight_half_data;
            size_t off = 0;
            float h1[16];
            for (int r = 0; r < 16; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < 16; ++c) acc += halfToFloat(w[off + static_cast<size_t>(r * 16 + c)]) * h0[c];
                h1[r] = cpuActivate(acc + halfToFloat(w[off + 256u + static_cast<size_t>(r)]));
            }
            off += 256u + 16u;
            float h2[16];
            for (int r = 0; r < 16; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < 16; ++c) acc += halfToFloat(w[off + static_cast<size_t>(r * 16 + c)]) * h1[c];
                h2[r] = cpuActivate(acc + halfToFloat(w[off + 256u + static_cast<size_t>(r)]));
            }
            off += 256u + 16u;
            for (int r = 0; r < 8; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < 16; ++c) acc += halfToFloat(w[off + static_cast<size_t>(r * 16 + c)]) * h2[c];
                y_out[r] = acc + halfToFloat(w[off + 128u + static_cast<size_t>(r)]);
            }
        };

        const double dx = 0.002;
        const uint32_t n_parts = 256u;
        const double dt = 1.0e-7;
        const float dt_kin = 0.35f;

        SimConfig cfg{};
        cfg.grid_nx = 24u;
        cfg.grid_ny = 24u;
        cfg.grid_nz = 24u;
        cfg.dx = dx;
        cfg.max_particles = n_parts;
        cfg.max_bricks = kMaxBricks3D;
        cfg.slab_2d = false;
        cfg.particles_per_cell = 8.0f;
        cfg.ambient_T_K = 293.15f;
        cfg.single_field = true;
        cfg.kinetics_dt = dt_kin;
        cfg.flags = kSimFlagEnableKinetics;
        cfg.shader_dir = shader_dir;

        const std::vector<MaterialCard> mats = {mlp_card};
        SimEngine sim(ctx, cfg, mats);

        std::vector<ParticleSoA> pts(n_parts);
        for (uint32_t i = 0; i < n_parts; ++i) {
            const double fi = static_cast<double>(i) / static_cast<double>(n_parts);
            const double px_m = (5.5 + static_cast<double>(i % 8u) * 1.5) * dx;
            const double py_m = (5.5 + static_cast<double>((i / 8u) % 8u) * 1.5) * dx;
            const double pz_m = (5.5 + static_cast<double>(i / 64u) * 2.5) * dx;

            ParticleSoA& p = pts[i];
            p.px_m[0] = encodeFixedPos3D(px_m, dx);
            p.px_m[1] = encodeFixedPos3D(py_m, dx);
            p.px_m[2] = encodeFixedPos3D(pz_m, dx);
            p.px_m[3] = packParticleMeta(0u, 1u, 0u, static_cast<uint32_t>(i & 0xFFu));

            // Varied enthalpy/temperature, diagonal strain H, velocity gradient C, fiber texture, damage
            const float T_target = 350.0f + 700.0f * static_cast<float>(fi);
            p.pv_h[3] = (T_target - cfg.ambient_T_K) * static_cast<float>(mlp_card.specific_heat);

            // Diagonal small strains (some exceeding yield to also exercise yieldResidual = mlpOut[6]!)
            const float e0 = (i % 4u == 0u) ? 0.012f : (0.001f * std::sin(static_cast<float>(i)));
            const float e1 = -0.5f * e0;
            const float e2 = -0.5f * e0;
            p.ph0[0]   = std::expm1(e0);
            p.ph1[0]   = std::expm1(e1);
            p.ph2_s[0] = std::expm1(e2);
            p.ph2_s[1] = 0.01f * static_cast<float>(i % 5u);
            p.ph2_s[2] = 0.05f * static_cast<float>(i % 4u);

            p.pc0[0] = 2.0f * static_cast<float>((i % 7u) + 1u);
            p.pc1[0] = -1.0f * static_cast<float>((i % 5u) + 1u);
            const float c22 = -1.0f * static_cast<float>((i % 3u) + 1u);
            p.pc2_f[0] = std::bit_cast<uint32_t>(c22);
            const float ax = std::cos(static_cast<float>(i) * 0.21f);
            const float ay = std::sin(static_cast<float>(i) * 0.21f) * 0.6f;
            const float az = std::sqrt(std::max(1.0f - ax * ax - ay * ay, 0.0f));
            p.pc2_f[1] = packOct24Aux8(ax, ay, az, static_cast<uint8_t>(50u + (i % 180u)));

            const float f1 = 0.15f + 0.70f * static_cast<float>((i * 37u) % 100u) / 100.0f;
            const float f2 = (1.0f - f1) * 0.4f;
            const float f3 = 1.0f - f1 - f2;
            const float ln_d = 1.5f + 3.0f * static_cast<float>(fi);
            const float ln_rho = 22.0f + 4.0f * static_cast<float>(fi);
            const float T_cached = T_target - 1e-4f * static_cast<float>((i % 11u) - 5);
            SimEngine::packMicroState(p.pz, 0.2f + 0.8f * static_cast<float>(fi),
                                      f1, f2, f3, ln_d, ln_rho, T_cached, 0.0f);
        }

        sim.uploadParticles(pts);
        sim.stepSubsteps(1u, dt, 1u);
        std::vector<ParticleSoA> gpu_out;
        sim.downloadParticles(gpu_out);

        double max_err_micro = 0.0;
        double max_err_ep = 0.0;
        double max_delta_init = 0.0;
        const float lambda = static_cast<float>(mlp_card.lambda);
        const float mu     = static_cast<float>(mlp_card.mu);
        const float yield0 = static_cast<float>(mlp_card.yield_strength);
        const float hardH  = static_cast<float>(mlp_card.hardening_modulus);

        for (uint32_t i = 0; i < n_parts; ++i) {
            const auto& p0 = pts[i];
            const auto& pg = gpu_out[i];

            // NaN / Inf check across all outputs
            for (int k = 0; k < 4; ++k) {
                require(std::isfinite(pg.pv_h[k]) && std::isfinite(pg.ph0[k]) &&
                        std::isfinite(pg.ph1[k]) && std::isfinite(pg.ph2_s[k]),
                        std::string("Non-finite GPU output in MLP parity gate (") + act_name + ")");
            }

            float xa0, f10, f20, f30, ld0, lr0, tc0, ox0;
            SimEngine::unpackMicroState(p0.pz, xa0, f10, f20, f30, ld0, lr0, tc0, ox0);
            float xag, f1g, f2g, f3g, ldg, lrg, tcg, oxg;
            SimEngine::unpackMicroState(pg.pz, xag, f1g, f2g, f3g, ldg, lrg, tcg, oxg);
            require(std::isfinite(f1g) && std::isfinite(f2g) && std::isfinite(f3g) && std::isfinite(ldg),
                    std::string("Non-finite GPU pz field in MLP parity gate (") + act_name + ")");

            // Exact CPU reference inputs matching g2p2g.comp
            const float cp_eff = std::max(static_cast<float>(mlp_card.specific_heat), 1.0f);
            const float T_K = cfg.ambient_T_K + p0.pv_h[3] / cp_eff;
            const float dTdt = (T_K - tc0) / static_cast<float>(std::max(dt, 1e-12));

            const float eps[3] = {
                std::log1p(p0.ph0[0]),
                std::log1p(p0.ph1[0]),
                std::log1p(p0.ph2_s[0]),
            };
            const float trE = eps[0] + eps[1] + eps[2];
            const float dev[3] = {eps[0] - trE / 3.0f, eps[1] - trE / 3.0f, eps[2] - trE / 3.0f};
            const float dn = std::sqrt(dev[0] * dev[0] + dev[1] * dev[1] + dev[2] * dev[2]);
            const float n2 = dn * dn;
            const float lode0 = (n2 < 1e-24f) ? 0.0f
                : std::clamp(7.3484692283f * (dev[0] * dev[1] * dev[2]) / (n2 * dn), -1.0f, 1.0f);
            const float pHydro = -(lambda + 0.6666666667f * mu) * trE;
            const float sigVM0 = 2.4494897428f * mu * dn;
            const float c22 = std::bit_cast<float>(p0.pc2_f[0]);
            const float epsDot = std::sqrt(p0.pc0[0] * p0.pc0[0] + p0.pc1[0] * p0.pc1[0] + c22 * c22);

            float fax = 0.0f, fay = 0.0f, faz = 0.0f;
            uint8_t fstr_u8 = 0u;
            unpackOct24Aux8(p0.pc2_f[1], fax, fay, faz, fstr_u8);
            const float fiber_str = static_cast<float>(fstr_u8) / 255.0f;
            const int k_max = (eps[0] >= eps[1] && eps[0] >= eps[2]) ? 0 : ((eps[1] >= eps[2]) ? 1 : 2);
            const float fa_max = (k_max == 0) ? fax : ((k_max == 1) ? fay : faz);
            const float align_sq = fa_max * fa_max; // Diagonal H -> V = I -> eMaxDir = V[k_max]

            const float mlp_in[16] = {
                T_K, dTdt, xa0, f10, f20, f30, ld0, lr0,
                p0.ph2_s[1], std::log(std::max(epsDot, 1e-6f)),
                pHydro * 1e-9f, sigVM0 * 1e-9f, lode0,
                fiber_str, align_sq, p0.ph2_s[2]
            };

            float mlp_out[8] = {};
            cpuEvalMlp(mlp_in, mlp_out);

            const float f1_inf = std::clamp(0.5f + 0.5f * std::tanh(mlp_out[0]), 0.0f, 1.0f);
            const float f2_inf = std::clamp(0.5f + 0.5f * std::tanh(mlp_out[1]), 0.0f, 1.0f);
            const float d_inf  = std::clamp(mlp_out[2], -4.0f, 8.0f);
            const float t1 = cpuSoftplus(mlp_out[3]);
            const float t2 = cpuSoftplus(mlp_out[4]);
            const float t3 = cpuSoftplus(mlp_out[5]);

            const float f1_ref = cpuExpIntegrate(f10, f1_inf, t1, dt_kin);
            const float f2_ref = cpuExpIntegrate(f20, f2_inf, t2, dt_kin);
            const float f3_ref = std::max(1.0f - f1_ref - f2_ref, 0.0f);
            const float ld_ref = cpuExpIntegrate(ld0, d_inf, t3, dt_kin);

            // Also check J2 radial return with yieldResidual = clamp(mlp_out[6], -0.75, 3.0)
            const float yield_res = std::clamp(mlp_out[6], -0.75f, 3.0f);
            const float scale_r = std::max(1.0f + yield_res, 0.25f);
            float ep_ref = p0.ph2_s[1];
            const float sy = std::max((yield0 + hardH * ep_ref) * scale_r, 1.0f);
            if (sigVM0 > sy && dn > 1e-12f) {
                const float d_ep = (sigVM0 - sy) / std::max(3.0f * mu + std::max(hardH * scale_r, 0.0f), 1e-12f);
                ep_ref += d_ep;
            }

            max_err_micro = std::max(max_err_micro, static_cast<double>(std::fabs(f1g - f1_ref)));
            max_err_micro = std::max(max_err_micro, static_cast<double>(std::fabs(f2g - f2_ref)));
            max_err_micro = std::max(max_err_micro, static_cast<double>(std::fabs(f3g - f3_ref)));
            max_err_micro = std::max(max_err_micro, static_cast<double>(std::fabs(ldg - ld_ref)));
            max_err_ep    = std::max(max_err_ep, static_cast<double>(std::fabs(pg.ph2_s[1] - ep_ref)));

            max_delta_init = std::max(max_delta_init, static_cast<double>(std::fabs(f1g - f10)));
            max_delta_init = std::max(max_delta_init, static_cast<double>(std::fabs(f2g - f20)));
            max_delta_init = std::max(max_delta_init, static_cast<double>(std::fabs(ldg - ld0)));
        }

        std::printf(
            "  [mlp %4s] N=%u | max_micro_err=%.3e (< 2.0e-2) | max_ep_err=%.3e | max_delta_from_init=%.3f\n",
            act_name, n_parts, max_err_micro, max_err_ep, max_delta_init);

        require(max_delta_init > 0.05, std::string("MLP ") + act_name + " did not produce non-trivial microstructure update");
        require(max_err_micro < 2.0e-2, std::string("MLP ") + act_name + " GPU vs CPU microstructure parity error >= 2e-2");
        require(max_err_ep < 2.0e-2, std::string("MLP ") + act_name + " GPU vs CPU yieldResidual plastic parity error >= 2e-2");
    };

    rhi::ContextDesc desc{};
    desc.app_name = "alchemist_3d_verify_mlp";
    desc.gpu_index = gpu_index;
    desc.enable_validation = enable_validation;
    desc.require_validation = require_validation;
    rhi::Context ctx(desc);

    {
        runActivationMode(ctx, false); // tanh
        runActivationMode(ctx, true);  // SiLU
    }

    ctx.reset();
    verifyZeroValidationIssues(ctx, "mlp");
    std::printf("[verify] --test=mlp PASSED.\n");
}

} // namespace

int main(int argc, char** argv) {
    bool do_self_test = false;
    bool enable_validation = false;
    bool require_validation = false;
    bool slab_2d = false;
    uint32_t substeps_override = 0u;
    int32_t gpu_index = -1;
    std::string card_arg;
    std::string test_arg;

    std::filesystem::path exe_dir;
    if (argc > 0 && argv[0] != nullptr) {
        std::error_code ec;
        auto p = std::filesystem::weakly_canonical(argv[0], ec);
        if (!ec) exe_dir = p.parent_path();
    }

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--self-test") {
            do_self_test = true;
        } else if (arg == "--slab2d") {
            slab_2d = true;
        } else if (arg == "--validate") {
            enable_validation = true;
        } else if (arg == "--require-validate") {
            enable_validation = true;
            require_validation = true;
        } else if (arg.rfind("--test=", 0) == 0) {
            test_arg = arg.substr(7);
        } else if (arg == "--test" && i + 1 < argc) {
            test_arg = argv[++i];
        } else if (arg.rfind("--substeps=", 0) == 0) {
            const std::string val = arg.substr(11);
            char* end = nullptr;
            unsigned long n = std::strtoul(val.c_str(), &end, 10);
            if (val.empty() || end != val.c_str() + val.size() || n == 0ul || n > 1000000ul) {
                std::fprintf(stderr, "Invalid --substeps value: '%s'\n", val.c_str());
                return 2;
            }
            substeps_override = static_cast<uint32_t>(n);
        } else if (arg == "--substeps" && i + 1 < argc) {
            const std::string val = argv[++i];
            char* end = nullptr;
            unsigned long n = std::strtoul(val.c_str(), &end, 10);
            if (val.empty() || end != val.c_str() + val.size() || n == 0ul || n > 1000000ul) {
                std::fprintf(stderr, "Invalid --substeps value: '%s'\n", val.c_str());
                return 2;
            }
            substeps_override = static_cast<uint32_t>(n);
        } else if (arg.rfind("--gpu=", 0) == 0) {
            const std::string val = arg.substr(6);
            char* end = nullptr;
            long idx = std::strtol(val.c_str(), &end, 10);
            if (val.empty() || end != val.c_str() + val.size() || idx < 0 || idx > 1024) {
                std::fprintf(stderr, "Invalid --gpu value: '%s'\n", val.c_str());
                return 2;
            }
            gpu_index = static_cast<int32_t>(idx);
        } else if (arg.rfind("--card=", 0) == 0) {
            card_arg = arg.substr(7);
        } else if (arg == "--card" && i + 1 < argc) {
            card_arg = argv[++i];
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            printUsage();
            return 2;
        }
    }

    if (!do_self_test && card_arg.empty() && test_arg.empty()) {
        do_self_test = true;
    }

    try {
        if (do_self_test) {
            runAbiSelfTests();
            runCardSelfTests();
            runGpuSmokeTest(gpu_index, enable_validation, require_validation);
            runOptionalLevelsCheck(exe_dir);
        }

        if (!test_arg.empty()) {
            if (test_arg == "wave") {
                runWaveGate(exe_dir, gpu_index, enable_validation, require_validation, slab_2d, substeps_override);
            } else if (test_arg == "plate") {
                runPlateGate(exe_dir, gpu_index, enable_validation, require_validation, slab_2d, substeps_override);
            } else if (test_arg == "plate-al") {
                runPlateAlGate(exe_dir, gpu_index, enable_validation, require_validation, slab_2d, substeps_override);
            } else if (test_arg == "jet") {
                runJetGate(exe_dir, gpu_index, enable_validation, require_validation, substeps_override);
            } else if (test_arg == "taylor") {
                runTaylorGate(exe_dir, gpu_index, enable_validation, require_validation, substeps_override);
            } else if (test_arg == "stefan") {
                runStefanGate(exe_dir, gpu_index, enable_validation, require_validation, slab_2d, substeps_override);
            } else if (test_arg == "jominy") {
                runJominyGate(exe_dir, gpu_index, enable_validation, require_validation, substeps_override);
            } else if (test_arg == "mlp") {
                runMlpGate(exe_dir, gpu_index, enable_validation, require_validation);
            } else {
                std::fprintf(stderr,
                             "Unknown --test value: '%s' (expected wave|plate|plate-al|jet|taylor|stefan|jominy|mlp)\n",
                             test_arg.c_str());
                return 2;
            }
        }

        if (!card_arg.empty()) {
            const auto card_path = resolveRuntimePath(card_arg, exe_dir);
            std::printf("[verify] Validating material card: %s\n", card_path.string().c_str());
            const engine::MaterialCard card = engine::loadCardDirectory(card_path);
            const engine::MaterialGpu3D gpu = card.toGpu();
            require(gpu.meta[0] == static_cast<uint32_t>(card.kind), "MaterialGpu3D kind mismatch");
            require(std::fabs(gpu.therm.x - static_cast<float>(card.specific_heat)) <= 1e-3f, "MaterialGpu3D therm.x (cp) mismatch");
            require(std::fabs(gpu.therm.y - static_cast<float>(card.conductivity)) <= 1e-3f, "MaterialGpu3D therm.y (k_cond) mismatch");

            std::printf("  Card '%s' (%s): abi_v%u, kind=%u, rho=%.2f kg/m^3, c_p=%.1f m/s, c_s=%.1f m/s, c_0=%.1f m/s\n",
                        card.name.c_str(),
                        card.symbol.c_str(),
                        card.abi_version,
                        static_cast<uint32_t>(card.kind),
                        card.rho,
                        card.c_p,
                        card.c_s,
                        card.c_0);
            std::printf("  Thermal/Mech: cp=%.2f J/(kg*K), k=%.3f W/(m*K), alpha=%.3e 1/K, T_melt=%.2f K, L_f=%.1f J/kg, Y=%.3g Pa, H=%.3g Pa, chi=%.2f\n",
                        card.specific_heat,
                        card.conductivity,
                        card.expansion_coeff,
                        card.melting_point_K,
                        card.latent_heat_fusion,
                        card.yield_strength,
                        card.hardening_modulus,
                        card.taylor_quinney);
            std::printf("  Kinetics/Acoustics/EOS: Q_inv=%.3e, bain_dV=%.4f, k_trip=%.3e, Gc=%.1f J/m^2, cubic=%s, tait=%s\n",
                        card.q_inv_acoustic,
                        card.bain_dv_v,
                        card.k_trip,
                        card.gc,
                        card.has_cubic ? "YES" : "no",
                        card.has_tait ? "YES" : "no");
            if (card.combustion_energy > 0.0 || card.ignition_point_K > 0.0) {
                std::printf("  Combustion: T_ign=%.2f K, H_comb=%.3g J/kg, tau_burn=%.1f s, T_glow=%.2f K, ash=%.3f\n",
                            card.ignition_point_K,
                            card.combustion_energy,
                            card.burn_timescale_s,
                            card.glow_cap_K,
                            card.ash_fraction);
            }
            std::printf("  Attachments: ALUT=%s (%ux%ux%u), AMLP=%s (%u->%u[x%u]->%u), validation_ref=%s\n",
                        card.has_lut ? "YES" : "no",
                        card.lut_header.width,
                        card.lut_header.height,
                        card.lut_header.layers,
                        card.has_mlp ? "YES" : "no",
                        card.mlp_header.in_dim,
                        card.mlp_header.hidden_dim,
                        card.mlp_header.num_hidden,
                        card.mlp_header.out_dim,
                        card.has_validation_ref ? "YES" : "no");

            // Explicit non-drop assertions for canonical repo cards
            const std::string dir_name = std::filesystem::is_directory(card_path)
                                             ? card_path.filename().string()
                                             : card_path.parent_path().filename().string();
            require(card.specific_heat > 0.0 && card.conductivity > 0.0, "card thermal cp/k silently dropped");
            if (dir_name == "fe_c") {
                require(card.kind == engine::MaterialKind::Solid, "fe_c must be Solid");
                require(card.has_lut && card.has_mlp && card.has_validation_ref, "fe_c missing ALUT/AMLP/validation_ref");
                require(card.has_cubic && card.has_tait, "fe_c cubic/tait fields silently dropped");
                require(card.q_inv_acoustic > 0.0 && card.bain_dv_v > 0.0 && card.k_trip > 0.0 && card.gc > 0.0,
                        "fe_c kinetics/fracture/Q_inv silently dropped");
                require(card.melting_point_K > 0.0 && card.latent_heat_fusion > 0.0 && card.yield_strength > 0.0 && card.hardening_modulus > 0.0,
                        "fe_c melting/yield/hardening silently dropped");
            } else if (dir_name == "wrought_iron") {
                require(card.kind == engine::MaterialKind::Solid, "wrought_iron must be Solid");
                require(card.q_inv_acoustic > 0.0, "wrought_iron internal_friction_Q_inv silently dropped");
                require(card.melting_point_K > 0.0 && card.latent_heat_fusion > 0.0 && card.yield_strength > 0.0,
                        "wrought_iron thermal/plasticity fields silently dropped");
            } else if (dir_name == "charcoal") {
                require(card.kind == engine::MaterialKind::Granular, "charcoal must be Granular");
                require(card.ignition_point_K > 0.0 && card.combustion_energy > 0.0 &&
                        card.burn_timescale_s > 0.0 && card.glow_cap_K > 0.0 && card.ash_fraction > 0.0,
                        "charcoal combustion fields silently dropped");
            }

            std::printf("[verify] Card validation PASSED.\n");
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[verify] FAILED: %s\n", ex.what());
        return 1;
    }

    return 0;
}
