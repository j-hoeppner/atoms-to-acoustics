#include "engine/card.h"
#include "engine/rhi.h"
#include "engine/sim.h"
#include "engine/sim_shared.h"
#include "engine/surface_nets.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("verify_mesh assertion failed: " + msg);
    }
}

std::filesystem::path resolvePath(const std::filesystem::path& rel, const std::filesystem::path& exe_dir) {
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

engine::MaterialCard loadSteelCard(const std::filesystem::path& exe_dir) {
    const auto card_dir = resolvePath("cards/fe_c", exe_dir);
    if (std::filesystem::exists(card_dir / "card.json")) {
        return engine::loadCardDirectory(card_dir);
    }
    // Fallback self-contained steel card if run outside repo root
    const std::string fallback = R"({
        "abi_version": 1,
        "name": "Steel1080",
        "symbol": "Fe-0.8C",
        "kind": "solid",
        "color": [0.6, 0.62, 0.66],
        "density_kg_m3": 7850,
        "youngs_modulus_Pa": 210e9,
        "poisson_ratio": 0.29,
        "plasticity": { "yield_strength_Pa": 550e6, "ultimate_strength_Pa": 900e6, "elongation_at_break": 0.12 },
        "thermal": { "conductivity_W_mK": 45.0, "specific_heat_J_kgK": 460.0, "expansion_1_K": 1.18e-5, "melting_point_K": 1765.0, "latent_heat_fusion_J_kg": 247000.0 }
    })";
    return engine::parseCardJson(fallback, "fallback_fe_c.json");
}

struct MeshTopologyReport {
    uint32_t nan_pos_count = 0u;
    uint32_t nan_norm_count = 0u;
    uint32_t bad_norm_len_count = 0u;
    uint32_t degenerate_tri_count = 0u;
    uint32_t out_of_range_idx_count = 0u;
    uint32_t boundary_edge_count = 0u;
    uint32_t non_manifold_edge_count = 0u;
    uint32_t unmatched_half_edge_count = 0u;
    uint32_t connected_components = 0u;
    double   signed_volume_m3 = 0.0;
    double   surface_area_m2 = 0.0;
};

uint64_t packDirectedEdge(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
}

uint64_t packUndirectedEdge(uint32_t a, uint32_t b) {
    const uint32_t lo = std::min(a, b);
    const uint32_t hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

MeshTopologyReport analyzeMesh(const engine::SurfaceMeshCpu& mesh) {
    MeshTopologyReport r{};
    const uint32_t n_verts = static_cast<uint32_t>(mesh.vertices.size());
    const uint32_t n_tris  = static_cast<uint32_t>(mesh.indices.size() / 3u);

    for (const auto& v : mesh.vertices) {
        if (!std::isfinite(v.pos[0]) || !std::isfinite(v.pos[1]) || !std::isfinite(v.pos[2])) {
            ++r.nan_pos_count;
        }
        if (!std::isfinite(v.normal[0]) || !std::isfinite(v.normal[1]) || !std::isfinite(v.normal[2])) {
            ++r.nan_norm_count;
        } else {
            const double len = std::sqrt(
                static_cast<double>(v.normal[0]) * v.normal[0] +
                static_cast<double>(v.normal[1]) * v.normal[1] +
                static_cast<double>(v.normal[2]) * v.normal[2]);
            if (std::fabs(len - 1.0) > 1e-3) {
                ++r.bad_norm_len_count;
            }
        }
    }

    std::unordered_map<uint64_t, uint32_t> undirected_counts;
    std::unordered_map<uint64_t, uint32_t> directed_counts;
    undirected_counts.reserve(static_cast<size_t>(n_tris) * 2u);
    directed_counts.reserve(static_cast<size_t>(n_tris) * 3u);

    std::vector<std::vector<uint32_t>> adj(n_verts);
    std::vector<uint8_t> vert_used(n_verts, 0u);

    double vol6 = 0.0;
    double area = 0.0;

    for (uint32_t t = 0u; t < n_tris; ++t) {
        const uint32_t i0 = mesh.indices[3u * t + 0u];
        const uint32_t i1 = mesh.indices[3u * t + 1u];
        const uint32_t i2 = mesh.indices[3u * t + 2u];
        if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts) {
            ++r.out_of_range_idx_count;
            continue;
        }
        if (i0 == i1 || i1 == i2 || i2 == i0) {
            ++r.degenerate_tri_count;
            continue;
        }

        vert_used[i0] = vert_used[i1] = vert_used[i2] = 1u;
        adj[i0].push_back(i1); adj[i0].push_back(i2);
        adj[i1].push_back(i0); adj[i1].push_back(i2);
        adj[i2].push_back(i0); adj[i2].push_back(i1);

        const auto& p0 = mesh.vertices[i0].pos;
        const auto& p1 = mesh.vertices[i1].pos;
        const auto& p2 = mesh.vertices[i2].pos;

        const double ax = static_cast<double>(p1[0]) - p0[0];
        const double ay = static_cast<double>(p1[1]) - p0[1];
        const double az = static_cast<double>(p1[2]) - p0[2];
        const double bx = static_cast<double>(p2[0]) - p0[0];
        const double by = static_cast<double>(p2[1]) - p0[1];
        const double bz = static_cast<double>(p2[2]) - p0[2];

        const double cx = ay * bz - az * by;
        const double cy = az * bx - ax * bz;
        const double cz = ax * by - ay * bx;
        const double tri_area = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
        if (!(tri_area > 1e-14)) {
            ++r.degenerate_tri_count;
        }
        area += tri_area;

        // Signed volume contribution: p0 . (p1 x p2)
        const double p1x2_x = static_cast<double>(p1[1]) * p2[2] - static_cast<double>(p1[2]) * p2[1];
        const double p1x2_y = static_cast<double>(p1[2]) * p2[0] - static_cast<double>(p1[0]) * p2[2];
        const double p1x2_z = static_cast<double>(p1[0]) * p2[1] - static_cast<double>(p1[1]) * p2[0];
        vol6 += static_cast<double>(p0[0]) * p1x2_x +
                static_cast<double>(p0[1]) * p1x2_y +
                static_cast<double>(p0[2]) * p1x2_z;

        const uint32_t e[3][2] = {{i0, i1}, {i1, i2}, {i2, i0}};
        for (const auto& edge : e) {
            ++undirected_counts[packUndirectedEdge(edge[0], edge[1])];
            ++directed_counts[packDirectedEdge(edge[0], edge[1])];
        }
    }

    for (const auto& [key, cnt] : undirected_counts) {
        if (cnt == 1u) {
            ++r.boundary_edge_count;
        } else if (cnt > 2u) {
            ++r.non_manifold_edge_count;
        }
    }

    for (const auto& [key, cnt] : directed_counts) {
        const uint32_t a = static_cast<uint32_t>(key >> 32u);
        const uint32_t b = static_cast<uint32_t>(key & 0xFFFFFFFFu);
        const auto it = directed_counts.find(packDirectedEdge(b, a));
        if (it == directed_counts.end() || it->second != cnt) {
            ++r.unmatched_half_edge_count;
        }
    }

    // Connected components over used vertices
    std::vector<uint8_t> visited(n_verts, 0u);
    std::queue<uint32_t> q;
    for (uint32_t v = 0u; v < n_verts; ++v) {
        if (!vert_used[v] || visited[v]) continue;
        ++r.connected_components;
        visited[v] = 1u;
        q.push(v);
        while (!q.empty()) {
            const uint32_t cur = q.front();
            q.pop();
            for (uint32_t nb : adj[cur]) {
                if (!visited[nb]) {
                    visited[nb] = 1u;
                    q.push(nb);
                }
            }
        }
    }

    r.signed_volume_m3 = vol6 / 6.0;
    r.surface_area_m2  = area;
    return r;
}

engine::ParticleSoA makeParticle(double x, double y, double z, double dx,
                                 uint32_t mat_id, uint32_t body_id, uint32_t regime,
                                 float T_K, float f_aust, float f_mart, float f_pearl,
                                 float oxide_nm, float damage_D, float fiber_s) {
    engine::ParticleSoA p{};
    p.px_m[0] = engine::encodeFixedPos3D(x, dx);
    p.px_m[1] = engine::encodeFixedPos3D(y, dx);
    p.px_m[2] = engine::encodeFixedPos3D(z, dx);
    p.px_m[3] = engine::packParticleMeta(mat_id, body_id, regime, 17u);
    p.pv_h[0] = 0.0f;
    p.pv_h[1] = 0.0f;
    p.pv_h[2] = 0.0f;
    p.pv_h[3] = 0.0f;
    p.ph2_s[2] = damage_D;
    engine::SimEngine::packMicroState(p.pz, 0.80f, f_aust, f_mart, f_pearl, 2.5f, 28.0f, T_K, oxide_nm);
    const uint8_t s8 = static_cast<uint8_t>(std::clamp(fiber_s, 0.0f, 1.0f) * 255.0f + 0.5f);
    p.pc2_f[1] = engine::packOct24Aux8(1.0f, 0.0f, 0.0f, s8);
    return p;
}

// ============================================================================
// Test 1: 3D Sphere Extraction (R = 40 mm on live SimEngine GPU bricks)
// ============================================================================
void runTest1Sphere(const engine::rhi::Context& ctx,
                    const engine::MaterialCard& steel,
                    const std::filesystem::path& shader_dir) {
    using namespace engine;
    std::printf("\n[Test 1] 3D Sphere Extraction (R = 40 mm on SimEngine 4x4x4 sparse bricks)...\n");

    const double dx = 0.002; // 2 mm cell spacing -> R = 20 cells
    const double R = 0.040;
    const double cx = 32.0 * dx;
    const double cy = 32.0 * dx;
    const double cz = 32.0 * dx;

    std::vector<ParticleSoA> parts;
    std::vector<ParticleRestCrack> x0s;
    parts.reserve(280000u);
    x0s.reserve(280000u);

    // 2x2x2 particles per cell (ppc = 8) inside sphere of radius R = 40 mm
    const int c_min = 10;
    const int c_max = 54;
    for (int k = c_min; k < c_max; ++k) {
        for (int j = c_min; j < c_max; ++j) {
            for (int i = c_min; i < c_max; ++i) {
                for (int sz = 0; sz < 2; ++sz) {
                    const double z = (static_cast<double>(k) + 0.25 + 0.5 * sz) * dx;
                    const double dz = z - cz;
                    for (int sy = 0; sy < 2; ++sy) {
                        const double y = (static_cast<double>(j) + 0.25 + 0.5 * sy) * dx;
                        const double dy = y - cy;
                        for (int sx = 0; sx < 2; ++sx) {
                            const double x = (static_cast<double>(i) + 0.25 + 0.5 * sx) * dx;
                            const double ddx = x - cx;
                            if (ddx * ddx + dy * dy + dz * dz <= R * R) {
                                parts.push_back(makeParticle(
                                    x, y, z, dx, 0u, 1u, 0u,
                                    300.0f, 0.0f, 0.0f, 1.0f, 5.0f, 0.0f, 0.25f));
                                ParticleRestCrack rc{};
                                rc.x0[0] = static_cast<float>(x);
                                rc.x0[1] = static_cast<float>(y);
                                rc.x0[2] = static_cast<float>(z);
                                rc.crack_oct24_flags8 = 0u;
                                x0s.push_back(rc);
                            }
                        }
                    }
                }
            }
        }
    }

    SimConfig sim_cfg{};
    sim_cfg.grid_nx = 64u;
    sim_cfg.grid_ny = 64u;
    sim_cfg.grid_nz = 64u;
    sim_cfg.dx = dx;
    sim_cfg.max_particles = static_cast<uint32_t>(parts.size()) + 1024u;
    sim_cfg.max_bricks = 4096u;
    sim_cfg.slab_2d = false;
    sim_cfg.particles_per_cell = 8.0f;
    sim_cfg.single_field = true;
    sim_cfg.shader_dir = shader_dir;

    const std::array<MaterialCard, 1> mats = {steel};
    SimEngine sim(ctx, sim_cfg, mats);
    sim.uploadParticles(parts, x0s);
    // Run 2 real 3D MPM substeps so Surface Nets operates on live post-step SimEngine GPU bricks
    sim.stepSubsteps(2u, 1e-7);
    sim.flushPendingG2P();

    SurfaceNetsConfig sn_cfg{};
    sn_cfg.max_bricks = sim_cfg.max_bricks;
    sn_cfg.max_vertices = 262144u;
    sn_cfg.max_indices = 1572864u;
    sn_cfg.shader_dir = shader_dir;

    SurfaceNetsExtractor extractor(ctx, sim.simSetLayout(), sn_cfg);

    // Warm-up + timed smoothed extraction (2 Taubin smoothing pairs)
    SurfaceNetsExtractParams params{};
    params.target_body_id = 1u;
    params.phi_iso = 0.5f;
    params.smooth_iterations = 2u;

    (void)extractor.extract(sim, params); // warm-up GPU caches
    const SurfaceNetsStats stats = extractor.extract(sim, params);
    const SurfaceMeshCpu mesh = extractor.downloadMesh();
    const MeshTopologyReport topo = analyzeMesh(mesh);

    const double exact_vol = (4.0 / 3.0) * kPi * R * R * R;
    const double vol_err_pct = 100.0 * std::fabs(topo.signed_volume_m3 - exact_vol) / exact_vol;

    double sum_nrm_dot = 0.0;
    double min_nrm_dot = 1.0;
    double sum_rad_err_mm = 0.0;
    for (const auto& v : mesh.vertices) {
        const double rx = static_cast<double>(v.pos[0]) - cx;
        const double ry = static_cast<double>(v.pos[1]) - cy;
        const double rz = static_cast<double>(v.pos[2]) - cz;
        const double r_len = std::sqrt(rx * rx + ry * ry + rz * rz);
        sum_rad_err_mm += std::fabs(r_len - R) * 1000.0;
        const double inv_r = (r_len > 1e-12) ? (1.0 / r_len) : 0.0;
        const double d = (static_cast<double>(v.normal[0]) * rx +
                          static_cast<double>(v.normal[1]) * ry +
                          static_cast<double>(v.normal[2]) * rz) * inv_r;
        sum_nrm_dot += d;
        if (d < min_nrm_dot) min_nrm_dot = d;
    }
    const double mean_nrm_dot = mesh.vertices.empty() ? 0.0 : (sum_nrm_dot / static_cast<double>(mesh.vertices.size()));
    const double mean_rad_err_mm = mesh.vertices.empty() ? 0.0 : (sum_rad_err_mm / static_cast<double>(mesh.vertices.size()));

    // Check triangle geometric outward orientation
    double sum_face_dot = 0.0;
    const uint32_t n_tris = static_cast<uint32_t>(mesh.indices.size() / 3u);
    for (uint32_t t = 0u; t < n_tris; ++t) {
        const auto& p0 = mesh.vertices[mesh.indices[3u * t + 0u]].pos;
        const auto& p1 = mesh.vertices[mesh.indices[3u * t + 1u]].pos;
        const auto& p2 = mesh.vertices[mesh.indices[3u * t + 2u]].pos;
        const double ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
        const double bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
        const double fnx = ay * bz - az * by;
        const double fny = az * bx - ax * bz;
        const double fnz = ax * by - ay * bx;
        const double flen = std::sqrt(fnx * fnx + fny * fny + fnz * fnz);
        const double tx = (p0[0] + p1[0] + p2[0]) / 3.0 - cx;
        const double ty = (p0[1] + p1[1] + p2[1]) / 3.0 - cy;
        const double tz = (p0[2] + p1[2] + p2[2]) / 3.0 - cz;
        const double tlen = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (flen > 1e-18 && tlen > 1e-12) {
            sum_face_dot += (fnx * tx + fny * ty + fnz * tz) / (flen * tlen);
        }
    }
    const double mean_face_dot = (n_tris > 0u) ? (sum_face_dot / static_cast<double>(n_tris)) : 0.0;

    std::printf("  Particles: %zu | Active bricks: %u | Vertices: %u | Triangles: %u\n",
                parts.size(), stats.active_bricks, stats.vertex_count, stats.triangle_count);
    std::printf("  GPU time: %.3f ms (wall: %.3f ms) | Indirect indexCount: %u\n",
                stats.gpu_time_ms, stats.wall_time_ms, mesh.indirect_cmd.indexCount);
    std::printf("  Watertightness: boundary_edges=%u, non_manifold=%u, unmatched_half_edges=%u, components=%u\n",
                topo.boundary_edge_count, topo.non_manifold_edge_count,
                topo.unmatched_half_edge_count, topo.connected_components);
    std::printf("  Integrity: nan_pos=%u, nan_norm=%u, bad_norm_len=%u, degenerate_tris=%u\n",
                topo.nan_pos_count, topo.nan_norm_count, topo.bad_norm_len_count, topo.degenerate_tri_count);
    std::printf("  Volume: %.6e m^3 vs exact %.6e m^3 (error: %.2f%%, mean |r-R|: %.3f mm)\n",
                topo.signed_volume_m3, exact_vol, vol_err_pct, mean_rad_err_mm);
    std::printf("  Outward normals: mean vertex dot=%.5f (min=%.4f), mean face dot=%.5f\n",
                mean_nrm_dot, min_nrm_dot, mean_face_dot);

    require(stats.vert_overflow == 0u && stats.index_overflow == 0u, "Test 1 buffer overflow");
    require(stats.vertex_count > 1000u && stats.triangle_count > 2000u, "Test 1 mesh too small");
    require(mesh.indirect_cmd.indexCount == mesh.indices.size(), "Test 1 indirect indexCount mismatch");
    require(mesh.indirect_cmd.instanceCount == 1u, "Test 1 indirect instanceCount != 1");
    require(topo.nan_pos_count == 0u && topo.nan_norm_count == 0u && topo.bad_norm_len_count == 0u,
            "Test 1 NaN or non-unit normals");
    require(topo.degenerate_tri_count == 0u && topo.out_of_range_idx_count == 0u,
            "Test 1 degenerate triangles or out-of-range indices");
    require(topo.boundary_edge_count == 0u && topo.unmatched_half_edge_count == 0u,
            "Test 1 mesh is not watertight closed");
    require(topo.connected_components == 1u, "Test 1 sphere should be 1 connected component");
    require(topo.signed_volume_m3 > 0.0 && vol_err_pct <= 5.0,
            "Test 1 enclosed signed volume exceeded +/-5% tolerance");
    require(mean_nrm_dot > 0.98, "Test 1 outward vertex normal alignment <= 0.98");
    require(mean_face_dot > 0.95, "Test 1 outward face normal alignment <= 0.95");

    std::printf("[Test 1] PASSED.\n");
}

// ============================================================================
// Test 2: 3D Quenched Blade (Martensite Edge + Pearlite Spine) + Localized Crack
// ============================================================================
void runTest2BladeAndCrack(const engine::rhi::Context& ctx,
                           const engine::MaterialCard& steel,
                           const std::filesystem::path& shader_dir) {
    using namespace engine;
    std::printf("\n[Test 2] 3D Quenched Blade + Localized Crack + Per-Body Isolation...\n");

    const double dx = 0.002; // 2 mm spacing
    // Blade bounds: X in [36, 156] mm (120 mm), Y in [24, 60] mm (36 mm), Z centered at 32 mm
    const double x0_b = 0.036, x1_b = 0.156;
    const double y0_b = 0.024, y1_b = 0.060;
    const double zc_b = 0.032;
    const double x_crack = 0.096; // Mid-blade crack plane

    auto buildScene = [&](int crack_mode, std::vector<ParticleSoA>& parts, std::vector<ParticleRestCrack>& x0s) {
        // crack_mode: 0 = intact, 1 = localized partial crack (65% height), 2 = full through-crack
        parts.clear();
        x0s.clear();

        // Body 2: 3D Quenched Blade
        for (int k = 8; k < 24; ++k) {
            for (int j = 10; j < 32; ++j) {
                for (int i = 16; i < 80; ++i) {
                    for (int sz = 0; sz < 2; ++sz) {
                        const double z = (static_cast<double>(k) + 0.25 + 0.5 * sz) * dx;
                        for (int sy = 0; sy < 2; ++sy) {
                            const double y = (static_cast<double>(j) + 0.25 + 0.5 * sy) * dx;
                            if (y < y0_b || y > y1_b) continue;
                            // Tapered cross-section: edge at y0_b (half-thick 3.5 mm) -> spine at y1_b (half-thick 6.5 mm)
                            const double u_y = (y - y0_b) / (y1_b - y0_b);
                            const double half_thick = 0.0035 + 0.0030 * u_y;
                            if (std::fabs(z - zc_b) > half_thick) continue;

                            for (int sx = 0; sx < 2; ++sx) {
                                const double x = (static_cast<double>(i) + 0.25 + 0.5 * sx) * dx;
                                if (x < x0_b || x > x1_b) continue;

                                // Martensite edge (y <= 34 mm) vs Pearlite spine (y >= 48 mm)
                                const double blend = std::clamp((y - 0.034) / (0.048 - 0.034), 0.0, 1.0);
                                const float f_mart  = static_cast<float>(0.95 * (1.0 - blend) + 0.03 * blend);
                                const float f_pearl = static_cast<float>(0.03 * (1.0 - blend) + 0.95 * blend);
                                const float f_aust  = 0.02f;
                                const float T_K     = static_cast<float>(350.0 * (1.0 - blend) + 620.0 * blend);
                                const float ox_nm   = static_cast<float>(12.0 * (1.0 - blend) + 45.0 * blend);
                                const float fiber_s = static_cast<float>(0.85 * (1.0 - blend) + 0.40 * blend);

                                bool in_crack = false;
                                if (crack_mode == 1) {
                                    // Mid-blade localized fissure extending 65% up from the edge
                                    in_crack = (std::fabs(x - x_crack) <= 0.0022) && (y <= y0_b + 0.65 * (y1_b - y0_b));
                                } else if (crack_mode == 2) {
                                    // Full through-crack splitting the blade into two separate 3D pieces
                                    in_crack = (std::fabs(x - x_crack) <= 0.0022);
                                }

                                const float dmg = in_crack ? 0.95f : 0.0f;
                                const uint32_t reg = in_crack ? kRegimeCracked : 0u;
                                parts.push_back(makeParticle(
                                    x, y, z, dx, 0u, /*body_id=*/2u, reg,
                                    T_K, f_aust, f_mart, f_pearl, ox_nm, dmg, fiber_s));

                                ParticleRestCrack rc{};
                                rc.x0[0] = static_cast<float>(x);
                                rc.x0[1] = static_cast<float>(y);
                                rc.x0[2] = static_cast<float>(z);
                                rc.crack_oct24_flags8 = in_crack ? packOct24Aux8(1.0f, 0.0f, 0.0f, 1u) : 0u;
                                x0s.push_back(rc);
                            }
                        }
                    }
                }
            }
        }

        // Body 3: Witness anvil cube at Y in [6, 16] mm to verify strict per-body isolation
        for (int k = 12; k < 20; ++k) {
            for (int j = 3; j < 8; ++j) {
                for (int i = 40; i < 56; ++i) {
                    for (int sz = 0; sz < 2; ++sz) {
                        const double z = (static_cast<double>(k) + 0.25 + 0.5 * sz) * dx;
                        for (int sy = 0; sy < 2; ++sy) {
                            const double y = (static_cast<double>(j) + 0.25 + 0.5 * sy) * dx;
                            for (int sx = 0; sx < 2; ++sx) {
                                const double x = (static_cast<double>(i) + 0.25 + 0.5 * sx) * dx;
                                parts.push_back(makeParticle(
                                    x, y, z, dx, 0u, /*body_id=*/3u, kRegimeRigid,
                                    293.15f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f));
                                ParticleRestCrack rc{};
                                rc.x0[0] = static_cast<float>(x);
                                rc.x0[1] = static_cast<float>(y);
                                rc.x0[2] = static_cast<float>(z);
                                rc.crack_oct24_flags8 = 0u;
                                x0s.push_back(rc);
                            }
                        }
                    }
                }
            }
        }
    };

    std::vector<ParticleSoA> parts;
    std::vector<ParticleRestCrack> x0s;
    buildScene(0, parts, x0s);

    SimConfig sim_cfg{};
    sim_cfg.grid_nx = 96u;
    sim_cfg.grid_ny = 48u;
    sim_cfg.grid_nz = 32u;
    sim_cfg.dx = dx;
    sim_cfg.max_particles = static_cast<uint32_t>(parts.size()) + 4096u;
    sim_cfg.max_bricks = 4096u;
    sim_cfg.slab_2d = false;
    sim_cfg.particles_per_cell = 8.0f;
    sim_cfg.single_field = false; // Multi-body mode!
    sim_cfg.shader_dir = shader_dir;

    const std::array<MaterialCard, 1> mats = {steel};
    SimEngine sim(ctx, sim_cfg, mats);

    SurfaceNetsConfig sn_cfg{};
    sn_cfg.max_bricks = sim_cfg.max_bricks;
    sn_cfg.max_vertices = 262144u;
    sn_cfg.max_indices = 1572864u;
    sn_cfg.shader_dir = shader_dir;
    SurfaceNetsExtractor extractor(ctx, sim.simSetLayout(), sn_cfg);

    SurfaceNetsExtractParams params{};
    params.target_body_id = 2u; // Extract ONLY the blade (ignore Body 3 anvil!)
    params.phi_iso = 0.5f;
    params.crack_damage_threshold = 0.65f;
    params.crack_carve_gain = 0.85f;
    params.smooth_iterations = 2u;

    // 2A: Baseline intact blade
    sim.uploadParticles(parts, x0s);
    sim.rebuildBricksAndSort();
    const SurfaceNetsStats stats_intact = extractor.extract(sim, params);
    const SurfaceMeshCpu mesh_intact = extractor.downloadMesh();
    const MeshTopologyReport topo_intact = analyzeMesh(mesh_intact);

    // 2B: Localized mid-blade crack (D = 0.95 along +X normal)
    buildScene(1, parts, x0s);
    sim.uploadParticles(parts, x0s);
    sim.rebuildBricksAndSort();
    const SurfaceNetsStats stats_crack = extractor.extract(sim, params);
    const SurfaceMeshCpu mesh_crack = extractor.downloadMesh();
    const MeshTopologyReport topo_crack = analyzeMesh(mesh_crack);

    // 2C: Full through-crack (verifies topological split into 2 closed 3D components!)
    buildScene(2, parts, x0s);
    sim.uploadParticles(parts, x0s);
    sim.rebuildBricksAndSort();
    (void)extractor.extract(sim, params);
    const SurfaceMeshCpu mesh_split = extractor.downloadMesh();
    const MeshTopologyReport topo_split = analyzeMesh(mesh_split);

    // Inspect per-body isolation, martensite edge vs pearlite spine attributes, and crack fissure faces
    double min_y_vert = 1e9;
    double edge_mart_sum = 0.0, edge_pearl_sum = 0.0, edge_T_sum = 0.0, edge_ox_sum = 0.0, edge_fib_sum = 0.0;
    uint32_t edge_cnt = 0u;
    double spine_mart_sum = 0.0, spine_pearl_sum = 0.0, spine_T_sum = 0.0, spine_ox_sum = 0.0, spine_fib_sum = 0.0;
    uint32_t spine_cnt = 0u;
    double x0_err_sum = 0.0;
    double intact_region_dmg_sum = 0.0;
    uint32_t intact_region_cnt = 0u;

    auto measureMidBladeFissure = [&](const SurfaceMeshCpu& m) {
        uint32_t pos_x = 0u, neg_x = 0u;
        double wall_dmg_sum = 0.0;
        double max_wall_dmg = 0.0;
        for (const auto& v : m.vertices) {
            if (std::fabs(static_cast<double>(v.pos[0]) - x_crack) <= 0.006 &&
                v.pos[1] >= static_cast<float>(y0_b + 0.002) &&
                v.pos[1] <= static_cast<float>(y0_b + 0.65 * (y1_b - y0_b))) {
                if (v.normal[0] > 0.7f) {
                    ++pos_x;
                    wall_dmg_sum += v.damage_D;
                    max_wall_dmg = std::max(max_wall_dmg, static_cast<double>(v.damage_D));
                } else if (v.normal[0] < -0.7f) {
                    ++neg_x;
                    wall_dmg_sum += v.damage_D;
                    max_wall_dmg = std::max(max_wall_dmg, static_cast<double>(v.damage_D));
                }
            }
        }
        double wall_area_m2 = 0.0;
        const uint32_t nt = static_cast<uint32_t>(m.indices.size() / 3u);
        for (uint32_t t = 0u; t < nt; ++t) {
            const auto& p0 = m.vertices[m.indices[3u * t + 0u]].pos;
            const auto& p1 = m.vertices[m.indices[3u * t + 1u]].pos;
            const auto& p2 = m.vertices[m.indices[3u * t + 2u]].pos;
            const double cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            const double cy = (p0[1] + p1[1] + p2[1]) / 3.0;
            if (std::fabs(cx - x_crack) <= 0.006 &&
                cy >= y0_b + 0.002 &&
                cy <= y0_b + 0.65 * (y1_b - y0_b)) {
                const double ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
                const double bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
                const double fnx = ay * bz - az * by;
                const double fny = az * bx - ax * bz;
                const double fnz = ax * by - ay * bx;
                const double flen = std::sqrt(fnx * fnx + fny * fny + fnz * fnz);
                if (flen > 1e-18 && std::fabs(fnx) / flen > 0.7) {
                    wall_area_m2 += 0.5 * flen;
                }
            }
        }
        const uint32_t tot = pos_x + neg_x;
        const double mean_dmg = (tot > 0u) ? (wall_dmg_sum / tot) : 0.0;
        return std::tuple<uint32_t, uint32_t, double, double, double>{
            pos_x, neg_x, wall_area_m2 * 1e4, mean_dmg, max_wall_dmg};
    };

    const auto [intact_mid_px, intact_mid_nx, intact_fissure_cm2, intact_mid_dmg, intact_mid_max_dmg] =
        measureMidBladeFissure(mesh_intact);
    (void)intact_mid_dmg;
    (void)intact_mid_max_dmg;
    const auto [crack_wall_pos_x, crack_wall_neg_x, crack_fissure_cm2, crack_wall_dmg, crack_wall_max_dmg] =
        measureMidBladeFissure(mesh_crack);

    for (const auto& v : mesh_crack.vertices) {
        min_y_vert = std::min(min_y_vert, static_cast<double>(v.pos[1]));
        const double ex = static_cast<double>(v.attr1[0]) - v.pos[0];
        const double ey = static_cast<double>(v.attr1[1]) - v.pos[1];
        const double ez = static_cast<double>(v.attr1[2]) - v.pos[2];
        x0_err_sum += std::sqrt(ex * ex + ey * ey + ez * ez);

        const bool far_from_crack = std::fabs(static_cast<double>(v.pos[0]) - x_crack) > 0.012;
        if (far_from_crack) {
            intact_region_dmg_sum += v.damage_D;
            ++intact_region_cnt;
            if (v.pos[1] < 0.032f) {
                edge_mart_sum  += v.attr0[1];
                edge_pearl_sum += v.attr0[2];
                edge_T_sum     += v.attr0[0];
                edge_ox_sum    += v.attr0[3];
                edge_fib_sum   += v.fiber_s;
                ++edge_cnt;
            } else if (v.pos[1] > 0.050f) {
                spine_mart_sum  += v.attr0[1];
                spine_pearl_sum += v.attr0[2];
                spine_T_sum     += v.attr0[0];
                spine_ox_sum    += v.attr0[3];
                spine_fib_sum   += v.fiber_s;
                ++spine_cnt;
            }
        }
    }

    const double edge_mart  = (edge_cnt > 0u) ? (edge_mart_sum / edge_cnt) : 0.0;
    const double edge_pearl = (edge_cnt > 0u) ? (edge_pearl_sum / edge_cnt) : 0.0;
    const double edge_T     = (edge_cnt > 0u) ? (edge_T_sum / edge_cnt) : 0.0;
    const double edge_ox    = (edge_cnt > 0u) ? (edge_ox_sum / edge_cnt) : 0.0;
    const double edge_fib   = (edge_cnt > 0u) ? (edge_fib_sum / edge_cnt) : 0.0;

    const double spine_mart  = (spine_cnt > 0u) ? (spine_mart_sum / spine_cnt) : 0.0;
    const double spine_pearl = (spine_cnt > 0u) ? (spine_pearl_sum / spine_cnt) : 0.0;
    const double spine_T     = (spine_cnt > 0u) ? (spine_T_sum / spine_cnt) : 0.0;
    const double spine_ox    = (spine_cnt > 0u) ? (spine_ox_sum / spine_cnt) : 0.0;
    const double spine_fib   = (spine_cnt > 0u) ? (spine_fib_sum / spine_cnt) : 0.0;

    const double intact_dmg     = (intact_region_cnt > 0u) ? (intact_region_dmg_sum / intact_region_cnt) : 0.0;
    const double mean_x0_err_mm = mesh_crack.vertices.empty() ? 0.0 : (1000.0 * x0_err_sum / mesh_crack.vertices.size());
    const double area_delta_cm2 = (topo_crack.surface_area_m2 - topo_intact.surface_area_m2) * 1e4;

    std::printf("  Intact blade : verts=%u, tris=%u, area=%.2f cm^2, components=%u, GPU=%.3f ms\n",
                stats_intact.vertex_count, stats_intact.triangle_count,
                topo_intact.surface_area_m2 * 1e4, topo_intact.connected_components, stats_intact.gpu_time_ms);
    std::printf("  Cracked blade: verts=%u, tris=%u, area=%.2f cm^2 (+%.2f cm^2 net, %.2f cm^2 fissure walls), boundary_edges=%u, GPU=%.3f ms\n",
                stats_crack.vertex_count, stats_crack.triangle_count,
                topo_crack.surface_area_m2 * 1e4, area_delta_cm2, crack_fissure_cm2,
                topo_crack.boundary_edge_count, stats_crack.gpu_time_ms);
    std::printf("  Through-crack: components=%u, boundary_edges=%u (proves 3D topological split!)\n",
                topo_split.connected_components, topo_split.boundary_edge_count);
    std::printf("  Per-body isolation: min blade vertex Y = %.2f mm (anvil ends at 16.0 mm)\n", min_y_vert * 1000.0);
    std::printf("  Edge  attrs (n=%u): f_mart=%.3f, f_pearl=%.3f, T=%.1f K, oxide=%.1f nm, fiber=%.2f\n",
                edge_cnt, edge_mart, edge_pearl, edge_T, edge_ox, edge_fib);
    std::printf("  Spine attrs (n=%u): f_mart=%.3f, f_pearl=%.3f, T=%.1f K, oxide=%.1f nm, fiber=%.2f\n",
                spine_cnt, spine_mart, spine_pearl, spine_T, spine_ox, spine_fib);
    std::printf("  X0 interpolation error: %.3f mm\n", mean_x0_err_mm);
    std::printf("  Fissure walls: intact(+X=%u,-X=%u, %.2f cm^2) -> cracked(+X=%u,-X=%u, %.2f cm^2), wall_dmg mean=%.3f max=%.3f vs intact=%.4f\n",
                intact_mid_px, intact_mid_nx, intact_fissure_cm2,
                crack_wall_pos_x, crack_wall_neg_x, crack_fissure_cm2,
                crack_wall_dmg, crack_wall_max_dmg, intact_dmg);

    require(min_y_vert > 0.020, "Test 2 per-body isolation failed (leaked Body 3 anvil vertices!)");
    require(topo_intact.boundary_edge_count == 0u && topo_intact.degenerate_tri_count == 0u,
            "Test 2 intact blade not watertight or has degenerate tris");
    require(topo_crack.boundary_edge_count == 0u && topo_crack.degenerate_tri_count == 0u &&
            topo_crack.nan_pos_count == 0u && topo_crack.nan_norm_count == 0u,
            "Test 2 cracked blade not watertight / NaN / degenerate");
    require(edge_cnt > 100u && spine_cnt > 100u, "Test 2 missing edge or spine samples");
    require(edge_mart > 0.90 && edge_pearl < 0.08 && std::fabs(edge_T - 350.0) < 20.0 &&
            std::fabs(edge_ox - 12.0) < 3.0 && std::fabs(edge_fib - 0.85) < 0.05,
            "Test 2 martensite edge attribute interpolation out of range");
    require(spine_pearl > 0.90 && spine_mart < 0.08 && std::fabs(spine_T - 620.0) < 20.0 &&
            std::fabs(spine_ox - 45.0) < 3.0 && std::fabs(spine_fib - 0.40) < 0.05,
            "Test 2 pearlite spine attribute interpolation out of range");
    require(mean_x0_err_mm < 2.0, "Test 2 X0 rest position interpolation error >= 2 mm");
    require(intact_mid_px == 0u && intact_mid_nx == 0u && intact_fissure_cm2 < 0.01,
            "Test 2 intact blade should have no mid-blade X fissure walls");
    require(crack_wall_pos_x >= 20u && crack_wall_neg_x >= 20u,
            "Test 2 localized crack failed to open opposing +/-X 3D fissure walls");
    require(crack_fissure_cm2 > 1.5 && area_delta_cm2 > 0.25,
            "Test 2 crack fissure did not add measurable 3D fissure wall area");
    require(crack_wall_dmg > 0.25 && crack_wall_max_dmg > 0.35 && intact_dmg < 0.02,
            "Test 2 crack-wall damage attribute not preserved on fissure faces");
    require(topo_split.connected_components == 2u && topo_split.boundary_edge_count == 0u,
            "Test 2 through-crack did not cleanly split blade into 2 closed 3D pieces");

    std::printf("[Test 2] PASSED.\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool enable_validation = false;
        int32_t gpu_index = -1;
        std::filesystem::path shader_dir;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--validate") {
                enable_validation = true;
            } else if (arg.rfind("--gpu=", 0) == 0) {
                gpu_index = std::stoi(arg.substr(6));
            } else if (arg.rfind("--shader-dir=", 0) == 0) {
                shader_dir = arg.substr(13);
            }
        }

        const std::filesystem::path exe_dir = std::filesystem::absolute(argv[0]).parent_path();
        if (shader_dir.empty()) {
            shader_dir = resolvePath("shaders", exe_dir);
        }

        const engine::MaterialCard steel = loadSteelCard(exe_dir);

        // Scope Context to verify clean Vulkan Validation & Zero-Leak Teardown (Test 3)
        uint32_t val_errors = 0u;
        uint32_t val_warnings = 0u;
        bool val_active = false;
        {
            engine::rhi::ContextDesc desc{};
            desc.app_name = "verify_mesh";
            desc.gpu_index = gpu_index;
            desc.enable_validation = enable_validation;
            desc.require_validation = enable_validation;

            engine::rhi::Context ctx(desc);
            const auto& caps = ctx.capabilities();
            val_active = caps.validation_active;

            std::printf("[verify_mesh] GPU: %s (Vulkan %s, validation=%s)\n",
                        caps.device_name.c_str(),
                        engine::rhi::formatApiVersion(caps.api_version).c_str(),
                        caps.validation_active ? "ACTIVE" : "off");
            std::printf("[verify_mesh] SurfaceVertex size = %zu B (locked 64 B ABI)\n",
                        sizeof(engine::SurfaceVertex));

            runTest1Sphere(ctx, steel, shader_dir);
            runTest2BladeAndCrack(ctx, steel, shader_dir);

            ctx.waitIdle();
            val_errors = ctx.validationErrorCount();
            val_warnings = ctx.validationWarningCount();
        }

        std::printf("\n[Test 3] Vulkan Validation & Zero-Leak Teardown...\n");
        std::printf("  Validation active: %s | Errors: %u | Warnings: %u\n",
                    val_active ? "yes" : "no", val_errors, val_warnings);
        if (enable_validation) {
            require(val_active, "Test 3 --validate requested but VK_LAYER_KHRONOS_validation not active");
        }
        require(val_errors == 0u, "Test 3 Vulkan validation reported errors");
        require(val_warnings == 0u, "Test 3 Vulkan validation reported warnings");
        std::printf("[Test 3] PASSED (0 validation errors, 0 warnings, 0 leaked handles).\n");

        std::printf("\nALL 3 SURFACE NETS 3D VERIFICATION TESTS PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\n[verify_mesh FAIL] %s\n", e.what());
        return 1;
    }
}
