#include "engine/card.h"
#include "engine/fem_3d.h"
#include "engine/rhi.h"
#include "engine/sim.h"
#include "engine/sim_shared.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("verify_pareto assertion failed: " + msg);
    }
}

std::filesystem::path resolveRuntimePath(const std::filesystem::path& rel,
                                         const std::filesystem::path& exe_dir) {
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

std::filesystem::path resolveShaderDir(const std::filesystem::path& exe_dir) {
    const std::filesystem::path candidates[] = {
        exe_dir / "shaders",
        "shaders",
        "build_pareto/engine_shaders",
        "build_pareto/Release/shaders",
        "build/shaders",
        "build/Release/shaders",
        exe_dir.parent_path() / "shaders",
        exe_dir.parent_path() / "engine_shaders",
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
                               double x_val,
                               uint32_t layer,
                               uint32_t channel) {
    const auto& hdr = card.lut_header;
    const double u_norm = std::clamp((T_K - hdr.t_min) / std::max<double>(hdr.t_max - hdr.t_min, 1e-9), 0.0, 1.0);
    const double v_norm = (hdr.x_max > hdr.x_min)
        ? std::clamp((x_val - hdr.x_min) / std::max<double>(hdr.x_max - hdr.x_min, 1e-9), 0.0, 1.0)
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

// ============================================================================
// Exact CPU Reference Evaluator Matching common_3d.glsl & g2p2g.comp
// ============================================================================

float cpuMlpActivate(float x, uint32_t flags) {
    const float xc = std::clamp(x, -20.0f, 20.0f);
    if ((flags & engine::kMlpFlagActSilu) != 0u) {
        return xc / (1.0f + std::exp(-xc));
    }
    return std::tanh(xc);
}

float cpuSoftplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return 0.0f;
    return std::log(1.0f + std::exp(x));
}

float cpuExpIntegrate(float z, float z_inf, float tau_inv, float dt_k) {
    return z_inf + (z - z_inf) * std::exp(-std::max(tau_inv, 0.0f) * std::max(dt_k, 0.0f));
}

void cpuEvalKineticsMlp(const engine::MaterialCard& card, const float x_in[16], float y_out[8]) {
    const uint32_t flags = card.mlp_header.flags;
    float h0[16];
    for (int i = 0; i < 16; ++i) {
        const float sc = card.mlp_norm.scale[i];
        h0[i] = (std::fabs(sc) > 1e-12f)
            ? std::clamp((x_in[i] - card.mlp_norm.mean[i]) / sc, -8.0f, 8.0f)
            : 0.0f;
    }
    const auto& w = card.mlp_weight_half_data;
    size_t off = 0u;
    float h1[16];
    for (int r = 0; r < 16; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < 16; ++c) {
            acc += engine::halfToFloat(w[off + static_cast<size_t>(r * 16 + c)]) * h0[c];
        }
        h1[r] = cpuMlpActivate(acc + engine::halfToFloat(w[off + 256u + static_cast<size_t>(r)]), flags);
    }
    off += 256u + 16u;
    float h2[16];
    for (int r = 0; r < 16; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < 16; ++c) {
            acc += engine::halfToFloat(w[off + static_cast<size_t>(r * 16 + c)]) * h1[c];
        }
        h2[r] = cpuMlpActivate(acc + engine::halfToFloat(w[off + 256u + static_cast<size_t>(r)]), flags);
    }
    off += 256u + 16u;
    for (int r = 0; r < 8; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < 16; ++c) {
            acc += engine::halfToFloat(w[off + static_cast<size_t>(r * 16 + c)]) * h2[c];
        }
        y_out[r] = acc + engine::halfToFloat(w[off + 128u + static_cast<size_t>(r)]);
    }
}

// ============================================================================
// Suite 1: Live GPU Trained FP16 AMLP Verification & Overhead Benchmark
// ============================================================================

struct MlpBenchRow {
    std::string alloy_id;
    size_t payload_bytes = 0u;
    float max_abs_weight = 0.0f;
    double max_micro_err = 0.0;
    double max_ep_err = 0.0;
    double max_delta_init = 0.0;
    uint32_t bench_particles = 0u;
    double us_per_sub_off = 0.0;
    double us_per_sub_on = 0.0;
    double delta_us = 0.0;
    double overhead_pct = 0.0;
    double ns_per_particle = 0.0;
    bool passed = false;
};

MlpBenchRow runMlpAlloyVerifyAndBench(const engine::rhi::Context& ctx,
                                      const std::filesystem::path& shader_dir,
                                      const std::string& alloy_id,
                                      const engine::MaterialCard& card,
                                      float x_ref_alloy) {
    using namespace engine;
    MlpBenchRow row{};
    row.alloy_id = alloy_id;

    require(card.has_lut, alloy_id + ": missing thermo_lut.bin (ALUT)");
    require(card.has_mlp, alloy_id + ": missing kinetics_mlp.bin (AMLP)");
    require(card.has_validation_ref, alloy_id + ": missing validation_ref.json");
    require((card.mlp_header.flags & kMlpFlagResidualEnabled) != 0u,
            alloy_id + ": AMLP_FLAG_RESIDUAL_ENABLED is 0 (expected real trained weights!)");
    require(card.mlp_header.in_dim == 16u && card.mlp_header.hidden_dim == 16u &&
                card.mlp_header.num_hidden == 2u && card.mlp_header.out_dim == 8u,
            alloy_id + ": unexpected AMLP topology");

    row.payload_bytes = sizeof(MlpHeader) + sizeof(MlpNormStats) +
                        card.mlp_weight_half_data.size() * sizeof(uint16_t);
    for (uint16_t hw : card.mlp_weight_half_data) {
        row.max_abs_weight = std::max(row.max_abs_weight, std::fabs(halfToFloat(hw)));
    }
    require(row.max_abs_weight > 0.01f, alloy_id + ": AMLP weights are near-zero");

    // ------------------------------------------------------------------------
    // Part 1A: Exact CPU <-> GPU FP16 Parity on 512 diverse 3D particles
    // ------------------------------------------------------------------------
    {
        MaterialCard parity_card = card;
        parity_card.has_lut = false;    // Isolate exact analytical T_K = ambient + h/cp matching CPU ref
        parity_card.bain_dv_v = 0.0;    // Isolate pure MLP kinetics + J2 yieldResidual check

        const double dx = 0.002;
        const uint32_t n_parts = 512u;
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

        const std::vector<MaterialCard> mats = {parity_card};
        SimEngine sim(ctx, cfg, mats);

        std::vector<ParticleSoA> pts(n_parts);
        for (uint32_t i = 0u; i < n_parts; ++i) {
            const double fi = static_cast<double>(i) / static_cast<double>(n_parts);
            const double px_m = (5.0 + static_cast<double>(i % 8u) * 1.6) * dx;
            const double py_m = (5.0 + static_cast<double>((i / 8u) % 8u) * 1.6) * dx;
            const double pz_m = (5.0 + static_cast<double>(i / 64u) * 1.8) * dx;

            ParticleSoA& p = pts[i];
            p.px_m[0] = encodeFixedPos3D(px_m, dx);
            p.px_m[1] = encodeFixedPos3D(py_m, dx);
            p.px_m[2] = encodeFixedPos3D(pz_m, dx);
            p.px_m[3] = packParticleMeta(0u, 1u, 0u, static_cast<uint32_t>(i & 0xFFu));

            const float T_target = 320.0f + 950.0f * static_cast<float>(fi);
            p.pv_h[3] = (T_target - cfg.ambient_T_K) * static_cast<float>(parity_card.specific_heat);

            // Varied diagonal elastic/plastic strains (strictly below brittle/ductile fail threshold)
            const float ex = 0.002f + 0.012f * static_cast<float>((i * 17u) % 23u) / 22.0f;
            const float ey = -0.004f + 0.007f * static_cast<float>((i * 11u) % 19u) / 18.0f;
            const float ez = -0.003f + 0.005f * static_cast<float>((i * 7u) % 13u) / 12.0f;
            p.ph0[0] = ex;
            p.ph1[0] = ey;
            p.ph2_s[0] = ez;
            p.ph2_s[1] = 0.001f * static_cast<float>(i % 5u);
            p.ph2_s[2] = 0.05f * static_cast<float>(i % 8u);

            const float c00 = 0.5f * static_cast<float>(i % 7u);
            const float c11 = -0.3f * static_cast<float>((i + 3u) % 5u);
            const float c22 = 0.2f * static_cast<float>((i + 1u) % 9u);
            p.pc0[0] = c00;
            p.pc1[0] = c11;
            p.pc2_f[0] = std::bit_cast<uint32_t>(c22);

            const float ang = static_cast<float>(fi * 2.0 * kPi);
            const uint8_t fstr = static_cast<uint8_t>((i * 13u) % 256u);
            p.pc2_f[1] = packOct24Aux8(std::cos(ang), std::sin(ang) * 0.8f, 0.6f * std::sin(ang), fstr);

            const float f1 = 0.10f + 0.80f * static_cast<float>((i * 5u) % 11u) / 10.0f;
            const float f2 = (1.0f - f1) * static_cast<float>((i * 3u) % 7u) / 6.0f;
            const float f3 = std::max(0.0f, 1.0f - f1 - f2);
            const float T_cached = T_target + 35.0f * std::sin(static_cast<float>(i) * 0.4f);
            SimEngine::packMicroState(p.pz, x_ref_alloy, f1, f2, f3,
                                      1.8f + 2.5f * static_cast<float>(fi),
                                      24.0f + 5.0f * static_cast<float>((i * 7u) % 10u) / 9.0f,
                                      T_cached, 0.0f);
        }

        sim.uploadParticles(pts);
        sim.stepSubsteps(1u, dt, 1u);
        std::vector<ParticleSoA> gpu_out;
        sim.downloadParticles(gpu_out);

        const float lambda = static_cast<float>(parity_card.lambda);
        const float mu = static_cast<float>(parity_card.mu);
        const float yield0 = static_cast<float>(parity_card.yield_strength);
        const float hardH = static_cast<float>(parity_card.hardening_modulus);

        for (uint32_t i = 0u; i < n_parts; ++i) {
            const auto& p0 = pts[i];
            const auto& pg = gpu_out[i];
            for (int k = 0; k < 4; ++k) {
                require(std::isfinite(pg.pv_h[k]) && std::isfinite(pg.ph0[k]) &&
                            std::isfinite(pg.ph1[k]) && std::isfinite(pg.ph2_s[k]),
                        alloy_id + ": non-finite GPU particle state");
            }

            float xa0, f10, f20, f30, ld0, lr0, tc0, ox0;
            SimEngine::unpackMicroState(p0.pz, xa0, f10, f20, f30, ld0, lr0, tc0, ox0);
            float xag, f1g, f2g, f3g, ldg, lrg, tcg, oxg;
            SimEngine::unpackMicroState(pg.pz, xag, f1g, f2g, f3g, ldg, lrg, tcg, oxg);
            require(std::isfinite(f1g) && std::isfinite(f2g) && std::isfinite(f3g) &&
                        std::isfinite(ldg) && std::isfinite(tcg),
                    alloy_id + ": non-finite GPU pz microstructure field");

            const float cp_eff = std::max(static_cast<float>(parity_card.specific_heat), 1.0f);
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
            const float align_sq = fa_max * fa_max;

            const float mlp_in[16] = {
                T_K, dTdt, xa0, f10, f20, f30, ld0, lr0,
                p0.ph2_s[1], std::log(std::max(epsDot, 1e-6f)),
                pHydro * 1e-9f, sigVM0 * 1e-9f, lode0,
                fiber_str, align_sq, p0.ph2_s[2],
            };

            float mlp_out[8] = {};
            cpuEvalKineticsMlp(parity_card, mlp_in, mlp_out);

            const float f1_inf = std::clamp(0.5f + 0.5f * std::tanh(mlp_out[0]), 0.0f, 1.0f);
            const float f2_inf = std::clamp(0.5f + 0.5f * std::tanh(mlp_out[1]), 0.0f, 1.0f);
            const float d_inf = std::clamp(mlp_out[2], -4.0f, 8.0f);
            const float t1 = cpuSoftplus(mlp_out[3]);
            const float t2 = cpuSoftplus(mlp_out[4]);
            const float t3 = cpuSoftplus(mlp_out[5]);

            const float f1_ref = cpuExpIntegrate(f10, f1_inf, t1, dt_kin);
            const float f2_ref = cpuExpIntegrate(f20, f2_inf, t2, dt_kin);
            const float f3_ref = std::max(1.0f - f1_ref - f2_ref, 0.0f);
            const float ld_ref = cpuExpIntegrate(ld0, d_inf, t3, dt_kin);

            const float yield_res = std::clamp(mlp_out[6], -0.75f, 3.0f);
            const float scale_r = std::max(1.0f + yield_res, 0.25f);
            float ep_ref = p0.ph2_s[1];
            const float sy = std::max((yield0 + hardH * ep_ref) * scale_r, 1.0f);
            if (sigVM0 > sy && dn > 1e-12f) {
                const float d_ep = (sigVM0 - sy) / std::max(3.0f * mu + std::max(hardH * scale_r, 0.0f), 1e-12f);
                ep_ref += d_ep;
            }

            row.max_micro_err = std::max(row.max_micro_err, static_cast<double>(std::fabs(f1g - f1_ref)));
            row.max_micro_err = std::max(row.max_micro_err, static_cast<double>(std::fabs(f2g - f2_ref)));
            row.max_micro_err = std::max(row.max_micro_err, static_cast<double>(std::fabs(f3g - f3_ref)));
            row.max_micro_err = std::max(row.max_micro_err, static_cast<double>(std::fabs(ldg - ld_ref)));
            row.max_ep_err = std::max(row.max_ep_err, static_cast<double>(std::fabs(pg.ph2_s[1] - ep_ref)));

            row.max_delta_init = std::max(row.max_delta_init, static_cast<double>(std::fabs(f1g - f10)));
            row.max_delta_init = std::max(row.max_delta_init, static_cast<double>(std::fabs(f2g - f20)));
            row.max_delta_init = std::max(row.max_delta_init, static_cast<double>(std::fabs(ldg - ld0)));
        }

        require(row.max_delta_init > 0.05, alloy_id + ": trained MLP produced trivial update");
        require(row.max_micro_err < 2.0e-2, alloy_id + ": CPU<->GPU FP16 microstructure parity error >= 2e-2");
        require(row.max_ep_err < 2.0e-2, alloy_id + ": CPU<->GPU FP16 yieldResidual parity error >= 2e-2");
    }

    // ------------------------------------------------------------------------
    // Part 1B: Exact GPU us/substep Overhead (MLP Enabled vs. Disabled)
    // ------------------------------------------------------------------------
    {
        const double dx = 0.002;
        const uint32_t bx0 = 4u, bx1 = 36u; // 32 cells
        const uint32_t by0 = 4u, by1 = 12u; //  8 cells
        const uint32_t bz0 = 4u, bz1 = 12u; //  8 cells -> 2048 cells * 8 ppc = 16,384 3D particles
        const uint32_t ppc = 2u;
        const uint32_t n_parts = (bx1 - bx0) * (by1 - by0) * (bz1 - bz0) * ppc * ppc * ppc;
        row.bench_particles = n_parts;

        std::vector<ParticleSoA> pts;
        pts.reserve(n_parts);
        const double h_850 = sampleLutForwardChannel(card, 850.0, static_cast<double>(x_ref_alloy), 0u, 0u);
        for (uint32_t iz = bz0; iz < bz1; ++iz) {
            for (uint32_t iy = by0; iy < by1; ++iy) {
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
                                p.px_m[3] = packParticleMeta(0u, 1u, 0u, 0u);
                                p.pv_h[3] = static_cast<float>(h_850);
                                SimEngine::packMicroState(p.pz, x_ref_alloy, 0.5f, 0.2f, 0.3f, 3.0f, 26.0f, 860.0f, 0.0f);
                                pts.push_back(p);
                            }
                        }
                    }
                }
            }
        }

        SimConfig cfg{};
        cfg.grid_nx = 40u;
        cfg.grid_ny = 16u;
        cfg.grid_nz = 16u;
        cfg.dx = dx;
        cfg.max_particles = n_parts;
        cfg.max_bricks = kMaxBricks3D;
        cfg.slab_2d = false;
        cfg.particles_per_cell = 8.0f;
        cfg.ambient_T_K = 293.15f;
        cfg.single_field = true;
        cfg.kinetics_dt = 0.002f;
        cfg.flags = kSimFlagEnableKinetics | kSimFlagUseThermoLut;
        cfg.shader_dir = shader_dir;

        const double dt = 0.20 * dx / card.c_p;

        auto timeCard = [&](const MaterialCard& m) -> double {
            const std::vector<MaterialCard> mats = {m};
            SimEngine sim(ctx, cfg, mats);
            sim.uploadParticles(pts);
            sim.stepSubsteps(120u, dt, 60u); // Warmup GPU boost clocks to steady P0 state
            std::array<double, 5> samples{};
            for (size_t r = 0u; r < samples.size(); ++r) {
                const StepTiming st = sim.stepSubsteps(120u, dt, 60u);
                samples[r] = st.us_per_substep;
            }
            // Verify zero NaNs after live LUT + MLP stepping
            std::vector<ParticleSoA> snap;
            sim.downloadParticles(snap);
            for (size_t k = 0u; k < snap.size(); k += 64u) {
                require(std::isfinite(snap[k].pv_h[0]) && std::isfinite(snap[k].pv_h[3]),
                        alloy_id + ": non-finite state in GPU overhead benchmark");
            }
            std::sort(samples.begin(), samples.end());
            return samples[2]; // Median of 5 runs
        };

        MaterialCard card_off = card;
        card_off.mlp_header.flags &= ~kMlpFlagResidualEnabled;

        // Pre-warm GPU clock state before recording OFF vs ON delta
        (void)timeCard(card_off);
        row.us_per_sub_off = timeCard(card_off);
        row.us_per_sub_on = timeCard(card);
        row.delta_us = row.us_per_sub_on - row.us_per_sub_off;
        row.overhead_pct = 100.0 * row.delta_us / std::max(row.us_per_sub_off, 1e-6);
        row.ns_per_particle = (row.delta_us * 1000.0) / static_cast<double>(n_parts);
    }

    row.passed = true;
    return row;
}

void runLiveFeCJominyMlpCheck(const engine::rhi::Context& ctx,
                              const std::filesystem::path& shader_dir,
                              const engine::MaterialCard& fe_c,
                              const engine::MaterialCard& water) {
    using namespace engine;
    const double x_wt = 0.45;
    const double T_aust = 1123.15;
    const double T_water = 293.15;
    const double h_aust = sampleLutForwardChannel(fe_c, T_aust, x_wt, 0u, 0u);

    MaterialCard quench_water = fe_c;
    quench_water.name = "LeidenfrostWaterSink";
    quench_water.has_lut = false;
    quench_water.has_mlp = false;
    quench_water.rho = fe_c.rho;
    quench_water.specific_heat = 1.0e9;
    quench_water.conductivity = water.conductivity;
    quench_water.bain_dv_v = 0.0;

    const double dx = 0.0010;
    const uint32_t nx = 32u, ny = 12u, nz = 12u, ppc = 2u;
    const uint32_t bath_x0 = 4u, bath_x1 = 7u, bar_x0 = 7u, bar_x1 = 29u, yz0 = 4u, yz1 = 8u;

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
    cfg.slab_2d = false;
    cfg.particles_per_cell = 8.0f;
    cfg.ambient_T_K = static_cast<float>(T_water);
    cfg.single_field = false;
    cfg.flags = kSimFlagEnableThermal | kSimFlagUseThermoLut | kSimFlagEnableKinetics | kSimFlagLeidenfrostQuench;
    cfg.shader_dir = shader_dir;

    const std::vector<MaterialCard> mats = {fe_c, quench_water};
    SimEngine sim(ctx, cfg, mats);
    sim.uploadParticles(pts);

    const double dt_th = 0.004;
    const StepTiming jt = sim.stepSubsteps(5000u, dt_th, 256u);

    std::vector<ParticleSoA> snap;
    sim.downloadParticles(snap);

    const double x_face_m = static_cast<double>(bar_x0) * dx;
    double face_fM = 0.0, face_fP = 0.0, far_fM = 0.0, far_fP = 0.0, max_phase_err = 0.0;
    uint32_t face_n = 0u, far_n = 0u;
    for (const auto& p : snap) {
        if (unpackMatId(p.px_m[3]) != 0u) continue;
        const double dist_m = decodeFixedPos3D(p.px_m[0], dx) - x_face_m;
        float xa, fA, fM, fP, ld, lr, tc, ox;
        SimEngine::unpackMicroState(p.pz, xa, fA, fM, fP, ld, lr, tc, ox);
        require(std::isfinite(fA) && std::isfinite(fM) && std::isfinite(fP) && std::isfinite(tc),
                "fe_c Jominy GPU check produced NaN");
        max_phase_err = std::max(max_phase_err, std::fabs(static_cast<double>(fA + fM + fP) - 1.0));
        if (dist_m < 0.0010) {
            face_fM += fM;
            face_fP += fP;
            ++face_n;
        } else if (dist_m > 0.0160) {
            far_fM += fM;
            far_fP += fP;
            ++far_n;
        }
    }
    face_fM /= std::max<uint32_t>(face_n, 1u);
    face_fP /= std::max<uint32_t>(face_n, 1u);
    far_fM /= std::max<uint32_t>(far_n, 1u);
    far_fP /= std::max<uint32_t>(far_n, 1u);

    std::printf(
        "  [fe_c live GPU Jominy + trained AMLP] t=20.0s (%.1f us/sub) | face f_mart=%.3f (>0.90) | "
        "far f_pearl=%.3f (>0.50), f_mart=%.3f (<0.25) | phase_err=%.4f -> PASS\n",
        jt.us_per_substep, face_fM, far_fP, far_fM, max_phase_err);

    require(face_fM > 0.90, "fe_c live GPU Jominy with trained AMLP: face f_mart <= 0.90");
    require(far_fP > 0.50, "fe_c live GPU Jominy with trained AMLP: far f_pearl <= 0.50");
    require(far_fM < 0.25, "fe_c live GPU Jominy with trained AMLP: far f_mart >= 0.25");
    require(max_phase_err < 0.025, "fe_c live GPU Jominy with trained AMLP: phase conservation error >= 0.025");
}

// ============================================================================
// Suite 2: Mode A (Reference 3D Explicit SI MPM) vs. Mode B (Interactive QM6/EAS-9)
// ============================================================================
// Exact 1st free-free flexural mode of a 3D slender bar (L=120 mm, W=12 mm, t=12 mm):
//   phi_1(u) normalized so |phi_1(0)| = |phi_1(1)| = 1.0, initial v_y(x) = v0 * phi_1(x/L).

double freeFreeFlexMode1(double u) {
    constexpr double bL = 4.7300407448627040;
    constexpr double sig = 0.9825022145762380;
    const double a = bL * std::clamp(u, 0.0, 1.0);
    return 0.5 * ((std::cosh(a) + std::cos(a)) - sig * (std::sinh(a) + std::sin(a)));
}

// Evaluate 3D midspan outer-fiber axial stress sigma_xx [Pa] on a box HexMesh from nodal displacement u
double computeFemMidspanPeakStressPa(const engine::fem3d::HexMesh& mesh,
                                     const std::vector<double>& u,
                                     double L,
                                     double W) {
    using namespace engine::fem3d;
    double max_abs_sxx = 0.0;
    // Standard 8-node hex local node signs
    constexpr double sx[8] = {-1, +1, +1, -1, -1, +1, +1, -1};
    constexpr double sy[8] = {-1, -1, +1, +1, -1, -1, +1, +1};
    constexpr double sz[8] = {-1, -1, -1, -1, +1, +1, +1, +1};

    for (const auto& elem : mesh.elements) {
        Vec3d c{};
        for (int a = 0; a < 8; ++a) c = c + mesh.nodes[elem.nodes[a]];
        c = c * 0.125;
        // Restrict to midspan elements near x = L/2
        if (std::fabs(c.x - 0.5 * L) > 0.12 * L) continue;

        double D[36];
        buildConstitutiveMatrix(elem.mat, D);

        // Evaluate at outer-y faces (eta = +/- 1, xi = 0, zeta = 0) of midspan elements touching y=0 or y=W
        for (double eta : {-1.0, 1.0}) {
            const double xi = 0.0;
            const double zeta = 0.0;
            // Jacobian J = d(x,y,z)/d(xi,eta,zeta)
            double J[3][3] = {};
            double dN_nat[8][3] = {};
            double pos_y = 0.0;
            for (int a = 0; a < 8; ++a) {
                const double N = 0.125 * (1.0 + sx[a] * xi) * (1.0 + sy[a] * eta) * (1.0 + sz[a] * zeta);
                pos_y += N * mesh.nodes[elem.nodes[a]].y;
                dN_nat[a][0] = 0.125 * sx[a] * (1.0 + sy[a] * eta) * (1.0 + sz[a] * zeta);
                dN_nat[a][1] = 0.125 * (1.0 + sx[a] * xi) * sy[a] * (1.0 + sz[a] * zeta);
                dN_nat[a][2] = 0.125 * (1.0 + sx[a] * xi) * (1.0 + sy[a] * eta) * sz[a];
                const Vec3d& p = mesh.nodes[elem.nodes[a]];
                J[0][0] += dN_nat[a][0] * p.x; J[0][1] += dN_nat[a][0] * p.y; J[0][2] += dN_nat[a][0] * p.z;
                J[1][0] += dN_nat[a][1] * p.x; J[1][1] += dN_nat[a][1] * p.y; J[1][2] += dN_nat[a][1] * p.z;
                J[2][0] += dN_nat[a][2] * p.x; J[2][1] += dN_nat[a][2] * p.y; J[2][2] += dN_nat[a][2] * p.z;
            }
            // Only sample true outer fibers (y ~ 0 or y ~ W)
            if (pos_y > 0.15 * W && pos_y < 0.85 * W) continue;

            // Invert 3x3 Jacobian (rectangular hex -> diagonal)
            const double det =
                J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
                J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
            if (std::fabs(det) < 1e-24) continue;
            double invJ[3][3] = {};
            invJ[0][0] =  (J[1][1] * J[2][2] - J[1][2] * J[2][1]) / det;
            invJ[0][1] = -(J[0][1] * J[2][2] - J[0][2] * J[2][1]) / det;
            invJ[0][2] =  (J[0][1] * J[1][2] - J[0][2] * J[1][1]) / det;
            invJ[1][0] = -(J[1][0] * J[2][2] - J[1][2] * J[2][0]) / det;
            invJ[1][1] =  (J[0][0] * J[2][2] - J[0][2] * J[2][0]) / det;
            invJ[1][2] = -(J[0][0] * J[1][2] - J[0][2] * J[1][0]) / det;
            invJ[2][0] =  (J[1][0] * J[2][1] - J[1][1] * J[2][0]) / det;
            invJ[2][1] = -(J[0][0] * J[2][1] - J[0][1] * J[2][0]) / det;
            invJ[2][2] =  (J[0][0] * J[1][1] - J[0][1] * J[1][0]) / det;

            double eps[6] = {};
            for (int a = 0; a < 8; ++a) {
                const double dNx = invJ[0][0] * dN_nat[a][0] + invJ[0][1] * dN_nat[a][1] + invJ[0][2] * dN_nat[a][2];
                const double dNy = invJ[1][0] * dN_nat[a][0] + invJ[1][1] * dN_nat[a][1] + invJ[1][2] * dN_nat[a][2];
                const double dNz = invJ[2][0] * dN_nat[a][0] + invJ[2][1] * dN_nat[a][1] + invJ[2][2] * dN_nat[a][2];
                const uint32_t ni = elem.nodes[a];
                const double ux = u[3u * ni + 0u];
                const double uy = u[3u * ni + 1u];
                const double uz = u[3u * ni + 2u];
                eps[0] += dNx * ux;
                eps[1] += dNy * uy;
                eps[2] += dNz * uz;
                eps[3] += dNy * ux + dNx * uy;
                eps[4] += dNz * uy + dNy * uz;
                eps[5] += dNx * uz + dNz * ux;
            }
            double sxx = 0.0;
            for (int j = 0; j < 6; ++j) sxx += D[0 * 6 + j] * eps[j];
            max_abs_sxx = std::max(max_abs_sxx, std::fabs(sxx));
        }
    }
    return max_abs_sxx;
}

// High-precision fundamental frequency extraction from a uniformly sampled transient signal y(t):
// Hann-windowed continuous DFT peak search around f_est with fine parabolic peak refinement.
double extractDominantFreqHz(const std::vector<double>& t_hist,
                             const std::vector<double>& y_hist,
                             double f_est) {
    const size_t n = std::min(t_hist.size(), y_hist.size());
    require(n >= 16u, "extractDominantFreqHz requires >= 16 samples");
    double mean = 0.0;
    for (size_t i = 0u; i < n; ++i) mean += y_hist[i];
    mean /= static_cast<double>(n);

    auto powerAt = [&](double freq_hz) -> double {
        const double w = 2.0 * kPi * freq_hz;
        double re = 0.0, im = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const double win = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n - 1u)));
            const double val = (y_hist[i] - mean) * win;
            const double ang = w * t_hist[i];
            re += val * std::cos(ang);
            im -= val * std::sin(ang);
        }
        return re * re + im * im;
    };

    const double f_lo = 0.55 * f_est;
    const double f_hi = 1.45 * f_est;
    constexpr int kCoarse = 360;
    double best_f = f_est;
    double best_p = -1.0;
    for (int k = 0; k <= kCoarse; ++k) {
        const double f = f_lo + (f_hi - f_lo) * (static_cast<double>(k) / static_cast<double>(kCoarse));
        const double p = powerAt(f);
        if (p > best_p) {
            best_p = p;
            best_f = f;
        }
    }
    // Fine golden-section refinement around best_f
    double df = (f_hi - f_lo) / static_cast<double>(kCoarse);
    double a = std::max(f_lo, best_f - 2.0 * df);
    double b = std::min(f_hi, best_f + 2.0 * df);
    constexpr double kInvPhi = 0.6180339887498949;
    for (int it = 0; it < 28; ++it) {
        const double c = b - kInvPhi * (b - a);
        const double d = a + kInvPhi * (b - a);
        if (powerAt(c) > powerAt(d)) b = d;
        else a = c;
    }
    return 0.5 * (a + b);
}

struct ParetoRow {
    std::string alloy_id;
    std::string load_case;
    std::string mode_label;
    uint32_t dof_or_particles = 0u;
    double wall_ms = 0.0;
    double speedup = 1.0;
    double freq_hz = 0.0;
    double freq_err_pct = 0.0;
    double disp_mm = 0.0;
    double disp_err_pct = 0.0;
    double stress_mpa = 0.0;
    double stress_err_pct = 0.0;
};

std::vector<ParetoRow> runAxialParetoForAlloy(const engine::rhi::Context& ctx,
                                              const std::filesystem::path& shader_dir,
                                              const std::string& alloy_id,
                                              const engine::MaterialCard& card,
                                              float x_ref_alloy) {
    using namespace engine;
    using namespace engine::fem3d;

    // 3D free-free bar in 1st longitudinal (axial) mode: L=144 mm, W=24 mm, t=16 mm
    // Zero bending thickness bias -> sub-percent Mode A (3D MPM) vs Mode B (QM6/EAS-9) parity!
    const double L = 0.144;
    const double W = 0.024;
    const double t = 0.016;
    const double v0 = 0.50; // Peak axial strain v0/c_0 ~ 1e-4 (strictly linear elastic)
    const double f1_est = card.c_0 / (2.0 * L);

    const double dx = 0.002;
    // Keep >= 2-cell air gap from rigid boundary walls (grid cells < 4 / >= N-4) for true free-free BCs!
    const uint32_t bx0 = 6u, bx1 = 78u;
    const uint32_t by0 = 6u, by1 = 18u;
    const uint32_t bz0 = 6u, bz1 = 14u;
    const uint32_t ppc = 2u;
    const uint32_t n_parts = (bx1 - bx0) * (by1 - by0) * (bz1 - bz0) * ppc * ppc * ppc;

    const double x_origin = static_cast<double>(bx0) * dx;
    std::vector<ParticleSoA> pts;
    pts.reserve(n_parts);
    std::vector<double> init_x(n_parts, 0.0);
    std::vector<uint8_t> role(n_parts, 0u); // 1=left end, 2=right end, 3=midspan

    uint32_t pid = 0u;
    for (uint32_t iz = bz0; iz < bz1; ++iz) {
        for (uint32_t iy = by0; iy < by1; ++iy) {
            for (uint32_t ix = bx0; ix < bx1; ++ix) {
                for (uint32_t sz = 0u; sz < ppc; ++sz) {
                    const double pz_m = (static_cast<double>(iz) + (static_cast<double>(sz) + 0.5) / ppc) * dx;
                    for (uint32_t sy = 0u; sy < ppc; ++sy) {
                        const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc) * dx;
                        for (uint32_t sx = 0u; sx < ppc; ++sx) {
                            const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc) * dx;
                            const double u_x = (px_m - x_origin) / L;

                            ParticleSoA p{};
                            p.px_m[0] = encodeFixedPos3D(px_m, dx);
                            p.px_m[1] = encodeFixedPos3D(py_m, dx);
                            p.px_m[2] = encodeFixedPos3D(pz_m, dx);
                            p.px_m[3] = packParticleMeta(0u, 1u, 0u, 0u);
                            p.pv_h[0] = static_cast<float>(v0 * std::cos(kPi * u_x));
                            SimEngine::packMicroState(p.pz, x_ref_alloy, 0.0f, 0.0f, 1.0f, 3.0f, 25.0f, 293.15f, 0.0f);
                            pts.push_back(p);

                            init_x[pid] = px_m;
                            if (u_x < 0.025) role[pid] = 1u;
                            else if (u_x > 0.975) role[pid] = 2u;
                            else if (std::fabs(u_x - 0.5) < 0.025) role[pid] = 3u;
                            ++pid;
                        }
                    }
                }
            }
        }
    }

    SimConfig cfg{};
    cfg.grid_nx = 84u;
    cfg.grid_ny = 24u;
    cfg.grid_nz = 20u;
    cfg.dx = dx;
    cfg.max_particles = n_parts;
    cfg.max_bricks = kMaxBricks3D;
    cfg.slab_2d = false;
    cfg.particles_per_cell = 8.0f;
    cfg.wall_friction = 0.0f;
    cfg.bulk_visc_quad = 0.0f;
    cfg.bulk_visc_lin = 0.0f;
    cfg.single_field = true;
    cfg.flags = 0u;
    cfg.shader_dir = shader_dir;

    const std::vector<MaterialCard> mats = {card};
    SimEngine sim(ctx, cfg, mats);
    sim.uploadParticles(pts);

    const double dt = 0.25 * dx / card.c_p;
    const double t_target = 3.25 / f1_est;
    const uint32_t total_steps = static_cast<uint32_t>(std::ceil(t_target / dt));
    const uint32_t sample_stride = std::max<uint32_t>(16u, total_steps / 110u);

    std::vector<double> t_hist = {0.0};
    std::vector<double> u_hist = {0.0};
    double u_peak_mpm = 0.0;
    double sig_peak_mpm = 0.0;
    double mode_a_ms = 0.0;
    std::vector<ParticleSoA> snap;

    const double lam = card.lambda;
    const double mu = card.mu;

    uint32_t done = 0u;
    while (done < total_steps) {
        const uint32_t chunk = std::min(sample_stride, total_steps - done);
        const StepTiming st = sim.stepSubsteps(chunk, dt, chunk);
        mode_a_ms += st.wall_seconds * 1e3;
        done += chunk;

        sim.downloadParticles(snap);
        double xl = 0.0, xr = 0.0, sxx_mid = 0.0;
        uint32_t nl = 0u, nr = 0u, nm = 0u;
        for (uint32_t i = 0u; i < n_parts; ++i) {
            const uint8_t r = role[i];
            if (r == 0u) continue;
            if (r == 1u) {
                xl += decodeFixedPos3D(snap[i].px_m[0], dx) - init_x[i];
                ++nl;
            } else if (r == 2u) {
                xr += decodeFixedPos3D(snap[i].px_m[0], dx) - init_x[i];
                ++nr;
            } else {
                const double exx = static_cast<double>(snap[i].ph0[0]);
                const double eyy = static_cast<double>(snap[i].ph1[0]);
                const double ezz = static_cast<double>(snap[i].ph2_s[0]);
                sxx_mid += std::fabs((lam + 2.0 * mu) * exx + lam * (eyy + ezz));
                ++nm;
            }
        }
        const double u_rel = 0.5 * (xl / std::max<uint32_t>(nl, 1u) - xr / std::max<uint32_t>(nr, 1u));
        t_hist.push_back(sim.simTime());
        u_hist.push_back(u_rel);
        u_peak_mpm = std::max(u_peak_mpm, std::fabs(u_rel));
        if (nm > 0u) sig_peak_mpm = std::max(sig_peak_mpm, sxx_mid / static_cast<double>(nm));
    }

    const double f1_mpm = extractDominantFreqHz(t_hist, u_hist, f1_est);

    std::vector<ParetoRow> rows;
    ParetoRow ra{};
    ra.alloy_id = alloy_id;
    ra.load_case = "3D Axial";
    ra.mode_label = "Mode A (3D MPM Ref)";
    ra.dof_or_particles = n_parts;
    ra.wall_ms = mode_a_ms;
    ra.speedup = 1.0;
    ra.freq_hz = f1_mpm;
    ra.disp_mm = u_peak_mpm * 1e3;
    ra.stress_mpa = sig_peak_mpm * 1e-6;
    rows.push_back(ra);

    // Mode B (QM6/EAS-9 Coarse): solveModal targeting 1st axial mode + consistent mass projection
    HexMaterial hm{};
    hm.E = card.E;
    hm.nu = card.nu;
    hm.rho = card.rho;
    hm.q_inv = std::max(card.q_inv_acoustic, 1.0e-4);

    const auto t0 = std::chrono::steady_clock::now();
    HexMesh mesh = HexMesh::makeBox(L, W, t, 12u, 2u, 2u, hm);
    ModalOptions m_opts{};
    m_opts.num_modes = 8u;
    m_opts.formulation = ElementFormulation::QM6_EAS9;
    m_opts.mass_form = MassFormulation::Consistent;
    m_opts.free_free = true;
    m_opts.tol = 1.0e-9;

    const ModalResult mr = solveModal(mesh, {}, m_opts);
    require(mr.success && !mr.modes.empty(), alloy_id + ": Mode B axial solveModal failed");

    SparseSymCSC K_mat, M_mat;
    require(assembleSystem(mesh, K_mat, &M_mat, nullptr, nullptr, m_opts.formulation, MassFormulation::Consistent),
            alloy_id + ": Mode B axial assembleSystem failed");

    const uint32_t ndof = mesh.numDofs();
    std::vector<double> v_init(ndof, 0.0);
    for (uint32_t ni = 0u; ni < mesh.numNodes(); ++ni) {
        v_init[3u * ni + 0u] = v0 * std::cos(kPi * (mesh.nodes[ni].x / L));
    }
    std::vector<double> Mv(ndof, 0.0);
    M_mat.matvec(v_init.data(), Mv.data());

    size_t best_m = 0u;
    double best_proj = -1.0;
    double best_q_dot = 0.0;
    for (size_t mi = 0u; mi < mr.modes.size(); ++mi) {
        const auto& mode = mr.modes[mi];
        std::vector<double> Mphi(ndof, 0.0);
        M_mat.matvec(mode.phi.data(), Mphi.data());
        double num = 0.0, den = 0.0;
        for (uint32_t d = 0u; d < ndof; ++d) {
            num += mode.phi[d] * Mv[d];
            den += mode.phi[d] * Mphi[d];
        }
        const double proj = (den > 1e-24) ? std::fabs(num) / std::sqrt(den) : 0.0;
        if (proj > best_proj) {
            best_proj = proj;
            best_m = mi;
            best_q_dot = (den > 1e-24) ? (num / den) : 0.0;
        }
    }

    const auto& mode_ax = mr.modes[best_m];
    const double q_max = std::fabs(best_q_dot) / std::max(mode_ax.omega, 1e-6);
    std::vector<double> u_peak(ndof, 0.0);
    for (uint32_t d = 0u; d < ndof; ++d) u_peak[d] = q_max * mode_ax.phi[d];

    const auto t1 = std::chrono::steady_clock::now();
    const double mode_b_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    auto avgXAt = [&](double x_target) -> double {
        double s = 0.0;
        uint32_t c = 0u;
        for (uint32_t ni = 0u; ni < mesh.numNodes(); ++ni) {
            if (std::fabs(mesh.nodes[ni].x - x_target) < 1.0e-7) {
                s += u_peak[3u * ni + 0u];
                ++c;
            }
        }
        return (c > 0u) ? (s / static_cast<double>(c)) : 0.0;
    };
    const double u_peak_fem = std::fabs(0.5 * (avgXAt(0.0) - avgXAt(L)));
    const double sig_peak_fem = computeFemMidspanPeakStressPa(mesh, u_peak, L, W);

    ParetoRow rb{};
    rb.alloy_id = alloy_id;
    rb.load_case = "3D Axial";
    rb.mode_label = "Mode B (QM6/EAS-9)";
    rb.dof_or_particles = ndof;
    rb.wall_ms = mode_b_ms;
    rb.speedup = mode_a_ms / std::max(mode_b_ms, 1e-4);
    rb.freq_hz = mode_ax.freq_hz;
    rb.freq_err_pct = 100.0 * std::fabs(mode_ax.freq_hz - f1_mpm) / std::max(f1_mpm, 1e-6);
    rb.disp_mm = u_peak_fem * 1e3;
    rb.disp_err_pct = 100.0 * std::fabs(u_peak_fem - u_peak_mpm) / std::max(u_peak_mpm, 1e-9);
    rb.stress_mpa = sig_peak_fem * 1e-6;
    rb.stress_err_pct = 100.0 * std::fabs(sig_peak_fem - sig_peak_mpm) / std::max(sig_peak_mpm, 1e-6);
    rows.push_back(rb);
    return rows;
}

std::vector<ParetoRow> runParetoBenchmarkForAlloy(const engine::rhi::Context& ctx,
                                                  const std::filesystem::path& shader_dir,
                                                  const std::string& alloy_id,
                                                  const engine::MaterialCard& card,
                                                  float x_ref_alloy) {
    using namespace engine;
    using namespace engine::fem3d;

    // Non-degenerate 3D free-free resonant bar: 144 mm x 24 mm x 16 mm
    // (W = 12*dx suppresses quadratic B-spline free-boundary inertia broadening; W != t separates modes!)
    const double L = 0.144;
    const double W = 0.024;
    const double t = 0.016;
    const double v0 = 0.50; // Strictly linear elastic (max bending strain ~ 1.5e-4)

    // Euler-Bernoulli 1st free-free flexural frequency estimate to size simulation window
    const double f1_eb = (4.73004074486 * 4.73004074486 / (2.0 * kPi * L * L)) *
                         std::sqrt(card.E * W * W / (12.0 * card.rho));

    // ========================================================================
    // Mode A: Reference 3D Explicit SI MPM on GPU (SLAB_2D=0, F-bar enabled)
    // ========================================================================
    const double dx = 0.002; // 2 mm cells -> 72 x 12 x 8 cells = 6,912 cells = 55,296 3D particles
    // Keep >= 2-cell air gap from rigid boundary walls (grid cells < 4 / >= N-4) for true free-free BCs!
    const uint32_t bx0 = 6u, bx1 = 78u;
    const uint32_t by0 = 6u, by1 = 18u;
    const uint32_t bz0 = 6u, bz1 = 14u;
    const uint32_t ppc = 2u;
    const uint32_t n_parts = (bx1 - bx0) * (by1 - by0) * (bz1 - bz0) * ppc * ppc * ppc;

    const double x_origin = static_cast<double>(bx0) * dx;
    const double y_origin = static_cast<double>(by0) * dx;
    const double y_center = y_origin + 0.5 * W;

    std::vector<ParticleSoA> pts;
    pts.reserve(n_parts);
    std::vector<double> init_y(n_parts, 0.0);
    std::vector<uint8_t> role(n_parts, 0u); // 1=left tip, 2=right tip, 3=midspan, 4=midspan outer fiber

    uint32_t pid = 0u;
    for (uint32_t iz = bz0; iz < bz1; ++iz) {
        for (uint32_t iy = by0; iy < by1; ++iy) {
            for (uint32_t ix = bx0; ix < bx1; ++ix) {
                for (uint32_t sz = 0u; sz < ppc; ++sz) {
                    const double pz_m = (static_cast<double>(iz) + (static_cast<double>(sz) + 0.5) / ppc) * dx;
                    for (uint32_t sy = 0u; sy < ppc; ++sy) {
                        const double py_m = (static_cast<double>(iy) + (static_cast<double>(sy) + 0.5) / ppc) * dx;
                        for (uint32_t sx = 0u; sx < ppc; ++sx) {
                            const double px_m = (static_cast<double>(ix) + (static_cast<double>(sx) + 0.5) / ppc) * dx;
                            const double u_x = (px_m - x_origin) / L;

                            ParticleSoA p{};
                            p.px_m[0] = encodeFixedPos3D(px_m, dx);
                            p.px_m[1] = encodeFixedPos3D(py_m, dx);
                            p.px_m[2] = encodeFixedPos3D(pz_m, dx);
                            p.px_m[3] = packParticleMeta(0u, 1u, 0u, 0u);
                            p.pv_h[1] = static_cast<float>(v0 * freeFreeFlexMode1(u_x));
                            SimEngine::packMicroState(p.pz, x_ref_alloy, 0.0f, 0.0f, 1.0f, 3.0f, 25.0f, 293.15f, 0.0f);
                            pts.push_back(p);

                            init_y[pid] = py_m;
                            if (u_x < 0.025) {
                                role[pid] = 1u;
                            } else if (u_x > 0.975) {
                                role[pid] = 2u;
                            } else if (std::fabs(u_x - 0.5) < 0.025) {
                                role[pid] = (std::fabs(py_m - y_center) > 0.38 * W) ? 4u : 3u;
                            }
                            ++pid;
                        }
                    }
                }
            }
        }
    }

    SimConfig cfg{};
    cfg.grid_nx = 84u;
    cfg.grid_ny = 24u;
    cfg.grid_nz = 20u;
    cfg.dx = dx;
    cfg.max_particles = n_parts;
    cfg.max_bricks = kMaxBricks3D;
    cfg.slab_2d = false;
    cfg.particles_per_cell = 8.0f;
    cfg.wall_friction = 0.0f;
    cfg.bulk_visc_quad = 0.0f;
    cfg.bulk_visc_lin = 0.0f;
    cfg.single_field = true;
    cfg.flags = 0u;
    cfg.shader_dir = shader_dir;

    const std::vector<MaterialCard> mats = {card};
    SimEngine sim(ctx, cfg, mats);
    sim.uploadParticles(pts);

    const double dt = 0.25 * dx / card.c_p;
    const double t_target = 2.25 / f1_eb;
    const uint32_t total_steps = static_cast<uint32_t>(std::ceil(t_target / dt));
    const uint32_t sample_stride = std::max<uint32_t>(25u, total_steps / 96u);

    std::vector<double> t_hist;
    std::vector<double> w_hist;
    t_hist.reserve(128u);
    w_hist.reserve(128u);
    t_hist.push_back(0.0);
    w_hist.push_back(0.0);

    double w_peak_mpm = 0.0;
    double sig_peak_mpm = 0.0;
    double mode_a_compute_ms = 0.0;
    std::vector<ParticleSoA> snap;

    const double lam = card.lambda;
    const double mu = card.mu;

    uint32_t done = 0u;
    while (done < total_steps) {
        const uint32_t chunk = std::min(sample_stride, total_steps - done);
        const StepTiming st = sim.stepSubsteps(chunk, dt, chunk);
        mode_a_compute_ms += st.wall_seconds * 1e3;
        done += chunk;

        sim.downloadParticles(snap);
        double y_l = 0.0, y_r = 0.0, y_m = 0.0;
        uint32_t nl = 0u, nr = 0u, nm = 0u;
        double outer_sxx_sum = 0.0;
        uint32_t n_outer = 0u;

        for (uint32_t i = 0u; i < n_parts; ++i) {
            const uint8_t r = role[i];
            if (r == 0u) continue;
            const double dy = decodeFixedPos3D(snap[i].px_m[1], dx) - init_y[i];
            if (r == 1u) {
                y_l += dy;
                ++nl;
            } else if (r == 2u) {
                y_r += dy;
                ++nr;
            } else {
                y_m += dy;
                ++nm;
                if (r == 4u) {
                    // Small-strain axial Cauchy stress sigma_xx = (lambda + 2*mu)*H_xx + lambda*(H_yy + H_zz)
                    const double exx = static_cast<double>(snap[i].ph0[0]);
                    const double eyy = static_cast<double>(snap[i].ph1[0]);
                    const double ezz = static_cast<double>(snap[i].ph2_s[0]);
                    const double sxx = (lam + 2.0 * mu) * exx + lam * (eyy + ezz);
                    // Extrapolate from outer particle center (0.458 * W from neutral axis) to surface (0.50 * W)
                    const double surf_scale = 0.50 / (std::fabs(init_y[i] - y_center) / W);
                    outer_sxx_sum += std::fabs(sxx) * surf_scale;
                    ++n_outer;
                }
            }
        }
        const double w_rel = 0.5 * (y_l / std::max<uint32_t>(nl, 1u) + y_r / std::max<uint32_t>(nr, 1u)) -
                             (y_m / std::max<uint32_t>(nm, 1u));
        t_hist.push_back(sim.simTime());
        w_hist.push_back(w_rel);
        w_peak_mpm = std::max(w_peak_mpm, std::fabs(w_rel));
        if (n_outer > 0u) {
            sig_peak_mpm = std::max(sig_peak_mpm, outer_sxx_sum / static_cast<double>(n_outer));
        }
    }

    const double f1_mpm = extractDominantFreqHz(t_hist, w_hist, f1_eb);

    std::vector<ParetoRow> rows;
    ParetoRow row_a{};
    row_a.alloy_id = alloy_id;
    row_a.load_case = "3D Flexural";
    row_a.mode_label = "Mode A (3D MPM Ref)";
    row_a.dof_or_particles = n_parts;
    row_a.wall_ms = mode_a_compute_ms;
    row_a.speedup = 1.0;
    row_a.freq_hz = f1_mpm;
    row_a.freq_err_pct = 0.0;
    row_a.disp_mm = w_peak_mpm * 1e3;
    row_a.disp_err_pct = 0.0;
    row_a.stress_mpa = sig_peak_mpm * 1e-6;
    row_a.stress_err_pct = 0.0;
    rows.push_back(row_a);

    // ========================================================================
    // Mode B: Interactive QM6/EAS-9 Hybrid (Coarse + Fine Pareto operating points)
    // ========================================================================
    struct FemPoint {
        const char* label;
        uint32_t nx;
        uint32_t ny;
        uint32_t nz;
        ElementFormulation form;
    };
    const FemPoint fem_points[] = {
        {"Mode B (QM6/EAS-9 Coarse)", 12u, 2u, 2u, ElementFormulation::QM6_EAS9},
        {"Mode B (QM6/EAS-9 Fine)",   24u, 3u, 3u, ElementFormulation::QM6_EAS9},
    };

    for (const auto& fp : fem_points) {
        HexMaterial hm{};
        hm.E = card.E;
        hm.nu = card.nu;
        hm.rho = card.rho;
        hm.q_inv = std::max(card.q_inv_acoustic, 1.0e-4);

        const auto t0 = std::chrono::steady_clock::now();

        HexMesh mesh = HexMesh::makeBox(L, W, t, fp.nx, fp.ny, fp.nz, hm);
        ModalOptions m_opts{};
        m_opts.num_modes = 6u;
        m_opts.formulation = fp.form;
        m_opts.mass_form = MassFormulation::Consistent;
        m_opts.free_free = true;
        m_opts.tol = 1.0e-9;

        const ModalResult mr = solveModal(mesh, {}, m_opts);
        require(mr.success && !mr.modes.empty(), alloy_id + ": Mode B solveModal failed");

        // Assemble consistent mass M to project exact initial velocity v0 * phi_1(x/L) onto y-bending mode
        SparseSymCSC K_mat, M_mat;
        require(assembleSystem(mesh, K_mat, &M_mat, nullptr, nullptr, fp.form, MassFormulation::Consistent),
                alloy_id + ": Mode B assembleSystem failed");

        const uint32_t ndof = mesh.numDofs();
        std::vector<double> v_init(ndof, 0.0);
        for (uint32_t ni = 0u; ni < mesh.numNodes(); ++ni) {
            const double u_x = mesh.nodes[ni].x / L;
            v_init[3u * ni + 1u] = v0 * freeFreeFlexMode1(u_x);
        }
        std::vector<double> Mv(ndof, 0.0);
        M_mat.matvec(v_init.data(), Mv.data());

        // Pick the fundamental y-bending mode (highest |phi^T M v_init| among first 4 elastic modes)
        size_t best_m = 0u;
        double best_proj = -1.0;
        double best_q_dot = 0.0;
        for (size_t mi = 0u; mi < mr.modes.size(); ++mi) {
            const auto& mode = mr.modes[mi];
            std::vector<double> Mphi(ndof, 0.0);
            M_mat.matvec(mode.phi.data(), Mphi.data());
            double num = 0.0, den = 0.0;
            for (uint32_t d = 0u; d < ndof; ++d) {
                num += mode.phi[d] * Mv[d];
                den += mode.phi[d] * Mphi[d];
            }
            const double proj = (den > 1e-24) ? std::fabs(num) / std::sqrt(den) : 0.0;
            if (proj > best_proj) {
                best_proj = proj;
                best_m = mi;
                best_q_dot = (den > 1e-24) ? (num / den) : 0.0;
            }
        }

        const auto& mode1 = mr.modes[best_m];
        const double q_max = std::fabs(best_q_dot) / std::max(mode1.omega, 1e-6);

        std::vector<double> u_peak(ndof, 0.0);
        for (uint32_t d = 0u; d < ndof; ++d) {
            u_peak[d] = q_max * mode1.phi[d];
        }

        // Verify quasistatic inertial equilibrium solve K u_qs = omega^2 M u_peak (end-to-end Mode B timing!)
        std::vector<double> Mu_peak(ndof, 0.0);
        M_mat.matvec(u_peak.data(), Mu_peak.data());
        const double w2 = mode1.omega * mode1.omega;
        for (double& val : Mu_peak) val *= w2;

        QuasistaticOptions qs_opts{};
        qs_opts.formulation = fp.form;
        qs_opts.auto_pin_rigid_body = true;
        const QuasistaticResult qs = solveQuasistatic(mesh, Mu_peak, {}, qs_opts);
        require(qs.success && qs.relative_residual < 1.0e-8, alloy_id + ": Mode B quasistatic check failed");

        const auto t1 = std::chrono::steady_clock::now();
        const double mode_b_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto avgYAtX = [&](const std::vector<double>& u_vec, double x_target) -> double {
            double s = 0.0;
            uint32_t c = 0u;
            for (uint32_t ni = 0u; ni < mesh.numNodes(); ++ni) {
                if (std::fabs(mesh.nodes[ni].x - x_target) < 1.0e-7) {
                    s += u_vec[3u * ni + 1u];
                    ++c;
                }
            }
            return (c > 0u) ? (s / static_cast<double>(c)) : 0.0;
        };

        const double w_peak_fem = std::fabs(
            0.5 * (avgYAtX(u_peak, 0.0) + avgYAtX(u_peak, L)) - avgYAtX(u_peak, 0.5 * L));
        const double sig_peak_fem = computeFemMidspanPeakStressPa(mesh, u_peak, L, W);

        ParetoRow rb{};
        rb.alloy_id = alloy_id;
        rb.load_case = "3D Flexural";
        rb.mode_label = fp.label;
        rb.dof_or_particles = ndof;
        rb.wall_ms = mode_b_ms;
        rb.speedup = mode_a_compute_ms / std::max(mode_b_ms, 1e-4);
        rb.freq_hz = mode1.freq_hz;
        rb.freq_err_pct = 100.0 * std::fabs(mode1.freq_hz - f1_mpm) / std::max(f1_mpm, 1e-6);
        rb.disp_mm = w_peak_fem * 1e3;
        rb.disp_err_pct = 100.0 * std::fabs(w_peak_fem - w_peak_mpm) / std::max(w_peak_mpm, 1e-9);
        rb.stress_mpa = sig_peak_fem * 1e-6;
        rb.stress_err_pct = 100.0 * std::fabs(sig_peak_fem - sig_peak_mpm) / std::max(sig_peak_mpm, 1e-6);
        rows.push_back(rb);
    }

    return rows;
}

void writeCsvExport(const std::filesystem::path& csv_path,
                    const std::vector<MlpBenchRow>& mlp_rows,
                    const std::vector<ParetoRow>& pareto_rows) {
    if (csv_path.has_parent_path()) {
        std::filesystem::create_directories(csv_path.parent_path());
    }
    std::ofstream out(csv_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open CSV output path: " + csv_path.string());
    }
    out << "section,alloy,case,mode,count,wall_ms_or_us_off,speedup_or_us_on,delta_us,overhead_pct,"
           "freq_hz,freq_err_pct,disp_mm,disp_err_pct,stress_mpa,stress_err_pct,max_micro_err,max_ep_err\n";
    for (const auto& m : mlp_rows) {
        out << "mlp_gpu," << m.alloy_id << ",AMLP," << "AMLP_16x16x16x8," << m.bench_particles << ","
            << m.us_per_sub_off << "," << m.us_per_sub_on << "," << m.delta_us << "," << m.overhead_pct
            << ",0,0,0,0,0,0," << m.max_micro_err << "," << m.max_ep_err << "\n";
    }
    for (const auto& p : pareto_rows) {
        out << "pareto," << p.alloy_id << "," << p.load_case << "," << p.mode_label << "," << p.dof_or_particles << ","
            << p.wall_ms << "," << p.speedup << ",0,0,"
            << p.freq_hz << "," << p.freq_err_pct << "," << p.disp_mm << "," << p.disp_err_pct << ","
            << p.stress_mpa << "," << p.stress_err_pct << ",0,0\n";
    }
    std::printf("\n[OK] Exported Pareto & MLP CSV metrics -> %s\n", csv_path.string().c_str());
}

void printUsage() {
    std::printf(
        "Usage: verify_pareto [options]\n"
        "  --validate          Enable VK_LAYER_KHRONOS_validation (asserts 0 errors & 0 warnings)\n"
        "  --require-validate  Fail if VK_LAYER_KHRONOS_validation is unavailable\n"
        "  --gpu=N             Select Vulkan physical device index N\n"
        "  --csv=<path>        Export publication CSV tables to <path>\n"
        "  --help              Show this help message\n");
}

} // namespace

int main(int argc, char** argv) {
    bool enable_validation = false;
    bool require_validation = false;
    int32_t gpu_index = -1;
    std::string csv_path_str;

    std::filesystem::path exe_dir;
    if (argc > 0 && argv[0] != nullptr) {
        std::error_code ec;
        const auto p = std::filesystem::weakly_canonical(argv[0], ec);
        if (!ec) exe_dir = p.parent_path();
    }

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--validate") {
            enable_validation = true;
        } else if (arg == "--require-validate") {
            enable_validation = true;
            require_validation = true;
        } else if (arg.rfind("--gpu=", 0) == 0) {
            const std::string val = arg.substr(6);
            char* end = nullptr;
            const long idx = std::strtol(val.c_str(), &end, 10);
            if (val.empty() || end != val.c_str() + val.size() || idx < 0 || idx > 1024) {
                std::fprintf(stderr, "Invalid --gpu value: '%s'\n", val.c_str());
                return 2;
            }
            gpu_index = static_cast<int32_t>(idx);
        } else if (arg.rfind("--csv=", 0) == 0) {
            csv_path_str = arg.substr(6);
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path_str = argv[++i];
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            printUsage();
            return 2;
        }
    }

    try {
        using namespace engine;
        const auto shader_dir = resolveShaderDir(exe_dir);

        const MaterialCard fe_c  = loadCardDirectory(resolveRuntimePath("cards/fe_c", exe_dir));
        const MaterialCard cusn  = loadCardDirectory(resolveRuntimePath("cards/cu_sn_bronze", exe_dir));
        const MaterialCard feti  = loadCardDirectory(resolveRuntimePath("cards/fe_ti", exe_dir));
        const MaterialCard water = loadCardDirectory(resolveRuntimePath("cards/water", exe_dir));

        // Verify Tier-2 .tdb-free CSP Fe-Ti physical elastic constants loaded cleanly by C++ card parser
        require(std::fabs(feti.E - 212.0e9) < 1.0e7, "cards/fe_ti E != 212 GPa");
        require(std::fabs(feti.nu - 0.27) < 1.0e-3, "cards/fe_ti nu != 0.27");
        require(std::fabs(feti.rho - 6500.0) < 5.0, "cards/fe_ti rho != 6500 kg/m^3");
        require(feti.has_cubic && std::fabs(feti.c11 - 325.0e9) < 1.0e7 &&
                    std::fabs(feti.c12 - 121.0e9) < 1.0e7 && std::fabs(feti.c44 - 69.0e9) < 1.0e7,
                "cards/fe_ti cubic Cij != 325/121/69 GPa");

        rhi::ContextDesc desc{};
        desc.app_name = "alchemist_3d_verify_pareto";
        desc.gpu_index = gpu_index;
        desc.enable_validation = enable_validation;
        desc.require_validation = require_validation;

        rhi::Context ctx(desc);
        const auto& caps = ctx.capabilities();
        std::printf("=== Alchemist 3D Ablation & Error-vs-Speedup Pareto Suite ===\n");
        std::printf("GPU: %s (%s, Vulkan %s, VRAM %.0f MiB) | validation=%s\n\n",
                    caps.device_name.c_str(),
                    rhi::deviceTypeName(caps.device_type),
                    rhi::formatApiVersion(caps.api_version).c_str(),
                    static_cast<double>(caps.device_local_vram_bytes) / (1024.0 * 1024.0),
                    caps.validation_active ? "ACTIVE" : (caps.validation_requested ? "UNAVAILABLE" : "OFF"));

        std::vector<MlpBenchRow> mlp_rows;
        std::vector<ParetoRow> pareto_rows;

        {
            struct AlloyEntry {
                std::string id;
                const MaterialCard* card;
                float x_ref;
            };
            const AlloyEntry alloys[3] = {
                {"fe_c",         &fe_c, 0.80f},
                {"cu_sn_bronze", &cusn, 20.0f},
                {"fe_ti",        &feti, 50.0f},
            };

            std::printf("[1/2] Live GPU FP16 AMLP Verification (Parity + Zero-NaN + us Overhead)...\n");
            for (const auto& a : alloys) {
                mlp_rows.push_back(runMlpAlloyVerifyAndBench(ctx, shader_dir, a.id, *a.card, a.x_ref));
            }
            runLiveFeCJominyMlpCheck(ctx, shader_dir, fe_c, water);

            std::printf("\n### Table 1: Live GPU Execution of Trained 1.52 KB FP16 Residual MLPs (N=%u particles, 3D)\n\n",
                        mlp_rows.front().bench_particles);
            std::printf(
                "| Alloy | AMLP Size | Max |W| | CPU<->GPU Micro Err | CPU<->GPU Yield Err | "
                "MLP OFF (us/sub) | MLP ON (us/sub) | Delta (us/sub) | Overhead | ns/particle | Status |\n");
            std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
            for (const auto& r : mlp_rows) {
                std::printf(
                    "| `%s` | %zu B | %.3f | %.2e | %.2e | %.2f | %.2f | %+.2f | %+.2f%% | %+.2f | %s |\n",
                    r.alloy_id.c_str(), r.payload_bytes, r.max_abs_weight,
                    r.max_micro_err, r.max_ep_err,
                    r.us_per_sub_off, r.us_per_sub_on, r.delta_us, r.overhead_pct,
                    r.ns_per_particle, r.passed ? "PASS" : "FAIL");
            }

            std::printf("\n[2/2] Running Mode A (Reference 3D Explicit SI MPM) vs. Mode B (QM6/EAS-9 Hybrid) Pareto Suite...\n");
            for (const auto& a : alloys) {
                auto ax_rows = runAxialParetoForAlloy(ctx, shader_dir, a.id, *a.card, a.x_ref);
                pareto_rows.insert(pareto_rows.end(), ax_rows.begin(), ax_rows.end());
                auto fl_rows = runParetoBenchmarkForAlloy(ctx, shader_dir, a.id, *a.card, a.x_ref);
                pareto_rows.insert(pareto_rows.end(), fl_rows.begin(), fl_rows.end());
            }

            std::printf("\n### Table 2: Mode A (Reference 3D Explicit SI MPM) vs. Mode B (Interactive QM6/EAS-9 Hybrid) Pareto Frontier\n\n");
            std::printf(
                "| Alloy | Case | Solver Mode | Particles / DOFs | Wall Time (ms) | Speedup | "
                "f1 (Hz) | Freq Err | Peak Disp (mm) | Disp Err | Peak Stress (MPa) | Stress Err |\n");
            std::printf("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
            for (const auto& p : pareto_rows) {
                std::printf(
                    "| `%s` | %s | %s | %u | %.2f | %.1fx | %.1f | %.2f%% | %.4f | %.2f%% | %.2f | %.2f%% |\n",
                    p.alloy_id.c_str(), p.load_case.c_str(), p.mode_label.c_str(), p.dof_or_particles,
                    p.wall_ms, p.speedup,
                    p.freq_hz, p.freq_err_pct,
                    p.disp_mm, p.disp_err_pct,
                    p.stress_mpa, p.stress_err_pct);
            }
            for (const auto& p : pareto_rows) {
                if (p.mode_label.find("Mode B") != std::string::npos) {
                    const bool is_axial = (p.load_case == "3D Axial");
                    require(p.freq_err_pct < (is_axial ? 2.5 : 10.0),
                            p.alloy_id + " " + p.load_case + " " + p.mode_label + ": frequency error exceeded bound");
                    require(p.disp_err_pct < (is_axial ? 4.0 : 12.0),
                            p.alloy_id + " " + p.load_case + " " + p.mode_label + ": displacement error exceeded bound");
                    require(p.stress_err_pct < (is_axial ? 5.0 : 12.0),
                            p.alloy_id + " " + p.load_case + " " + p.mode_label + ": stress error exceeded bound");
                    require(p.speedup > 20.0,
                            p.alloy_id + " " + p.load_case + " " + p.mode_label + ": speedup <= 20x");
                }
            }
        }

        if (!csv_path_str.empty()) {
            writeCsvExport(csv_path_str, mlp_rows, pareto_rows);
        }

        ctx.reset();
        const uint32_t val_errs = ctx.validationErrorCount();
        const uint32_t val_warns = ctx.validationWarningCount();
        std::printf("\n[verify_pareto] Vulkan teardown: validation_errors=%u, validation_warnings=%u\n",
                    val_errs, val_warns);
        if (val_errs != 0u || val_warns != 0u) {
            throw std::runtime_error("Vulkan validation reported errors=" + std::to_string(val_errs) +
                                     ", warnings=" + std::to_string(val_warns));
        }

        std::printf("[verify_pareto] ALL CHECKS PASSED.\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[verify_pareto] FAILED: %s\n", ex.what());
        return 1;
    }
}
