#include "engine/audio.h"
#include "engine/card.h"
#include "engine/fem_3d.h"
#include "engine/physical_bridge.h"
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
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("verify_physical assertion failed: " + msg);
    }
}

// RAII temporary file cleaner so no STL/SVG/WAV artifacts ever remain on disk
class TempFileGuard {
public:
    explicit TempFileGuard(std::filesystem::path p) : path_(std::move(p)) {}
    ~TempFileGuard() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
    }
    const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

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

engine::ParticleSoA makeParticle(double x, double y, double z, double dx,
                                 uint32_t mat_id, uint32_t body_id, uint32_t regime,
                                 float T_K, float f_aust, float f_mart, float f_pearl,
                                 float oxide_nm, float damage_D, float fiber_s) {
    engine::ParticleSoA p{};
    p.px_m[0] = engine::encodeFixedPos3D(x, dx);
    p.px_m[1] = engine::encodeFixedPos3D(y, dx);
    p.px_m[2] = engine::encodeFixedPos3D(z, dx);
    p.px_m[3] = engine::packParticleMeta(mat_id, body_id, regime, 17u);
    p.ph2_s[2] = damage_D;
    engine::SimEngine::packMicroState(p.pz, 0.80f, f_aust, f_mart, f_pearl, 2.5f, 28.0f, T_K, oxide_nm);
    const uint8_t s8 = static_cast<uint8_t>(std::clamp(fiber_s, 0.0f, 1.0f) * 255.0f + 0.5f);
    p.pc2_f[1] = engine::packOct24Aux8(1.0f, 0.0f, 0.0f, s8);
    return p;
}

double computeSurfaceMeshVolumeCm3(const engine::SurfaceMeshCpu& mesh) {
    const size_t n_tris = mesh.indices.size() / 3u;
    if (n_tris == 0u || mesh.vertices.empty()) return 0.0;
    const auto& r0 = mesh.vertices[mesh.indices[0]].pos;
    const double rx = static_cast<double>(r0[0]);
    const double ry = static_cast<double>(r0[1]);
    const double rz = static_cast<double>(r0[2]);
    double vol6_m3 = 0.0;
    for (size_t t = 0u; t < n_tris; ++t) {
        const auto& a = mesh.vertices[mesh.indices[3u * t + 0u]].pos;
        const auto& b = mesh.vertices[mesh.indices[3u * t + 1u]].pos;
        const auto& c = mesh.vertices[mesh.indices[3u * t + 2u]].pos;
        const double ax = a[0] - rx, ay = a[1] - ry, az = a[2] - rz;
        const double bx = b[0] - rx, by = b[1] - ry, bz = b[2] - rz;
        const double cx = c[0] - rx, cy = c[1] - ry, cz = c[2] - rz;
        const double bxc_x = by * cz - bz * cy;
        const double bxc_y = bz * cx - bx * cz;
        const double bxc_z = bx * cy - by * cx;
        vol6_m3 += ax * bxc_x + ay * bxc_y + az * bxc_z;
    }
    return (vol6_m3 / 6.0) * 1.0e6; // m^3 -> cm^3
}

std::vector<engine::fem3d::ProfileStation> buildPerrinTaylorBellProfile() {
    struct Ctrl {
        double r_mid;
        double z_mid;
        double thick;
    };
    const std::vector<Ctrl> ctrl_mm = {
        {335.0,   6.0, 32.0},
        {316.0,  34.0, 44.5},
        {294.0,  68.0, 46.5},
        {262.0, 112.0, 38.0},
        {233.0, 162.0, 28.5},
        {214.0, 218.0, 21.0},
        {204.0, 276.0, 17.5},
        {198.0, 334.0, 16.0},
        {194.0, 392.0, 15.8},
        {188.0, 444.0, 17.0},
        {172.0, 486.0, 22.0},
        {138.0, 518.0, 31.0},
        { 96.0, 536.0, 37.0},
        { 52.0, 546.0, 40.0},
    };

    const size_t n = ctrl_mm.size();
    std::vector<engine::fem3d::ProfileStation> stations(n);
    for (size_t i = 0u; i < n; ++i) {
        const size_t im = (i > 0u) ? (i - 1u) : i;
        const size_t ip = (i + 1u < n) ? (i + 1u) : i;
        const double dr = ctrl_mm[ip].r_mid - ctrl_mm[im].r_mid;
        const double dz = ctrl_mm[ip].z_mid - ctrl_mm[im].z_mid;
        const double len = std::hypot(dr, dz);
        double nr = dz / len;
        double nz = -dr / len;
        if (i == 0u) {
            nr = 1.0;
            nz = 0.0;
        } else if (i + 1u == n) {
            nr = 0.0;
            nz = 1.0;
        }
        const double ht = 0.5 * ctrl_mm[i].thick;
        stations[i].r_in  = (ctrl_mm[i].r_mid - ht * nr) * 1.0e-3;
        stations[i].z_in  = (ctrl_mm[i].z_mid - ht * nz) * 1.0e-3;
        stations[i].r_out = (ctrl_mm[i].r_mid + ht * nr) * 1.0e-3;
        stations[i].z_out = (ctrl_mm[i].z_mid + ht * nz) * 1.0e-3;
    }
    return stations;
}

int classifyCircumferentialM(const engine::fem3d::HexMesh& mesh,
                             const engine::fem3d::ModalMode& mode,
                             double z_min,
                             double z_max,
                             double& out_dominance) {
    double cos_sum[7] = {};
    double sin_sum[7] = {};
    double total_r2 = 0.0;
    for (uint32_t i = 0u; i < mesh.numNodes(); ++i) {
        const auto& p = mesh.nodes[i];
        if (p.z < z_min || p.z > z_max) continue;
        const double r = std::hypot(p.x, p.y);
        if (r < 1.0e-6) continue;
        const double ct = p.x / r;
        const double st = p.y / r;
        const double theta = std::atan2(p.y, p.x);
        const double ur = mode.phi[3u * i + 0u] * ct + mode.phi[3u * i + 1u] * st;
        total_r2 += ur * ur;
        for (int m = 0; m <= 6; ++m) {
            cos_sum[m] += ur * std::cos(static_cast<double>(m) * theta);
            sin_sum[m] += ur * std::sin(static_cast<double>(m) * theta);
        }
    }
    int best_m = 0;
    double best_p = -1.0;
    double sum_p = 0.0;
    for (int m = 0; m <= 6; ++m) {
        const double pm = (m == 0) ? (0.5 * cos_sum[0] * cos_sum[0])
                                   : (cos_sum[m] * cos_sum[m] + sin_sum[m] * sin_sum[m]);
        sum_p += pm;
        if (pm > best_p) {
            best_p = pm;
            best_m = m;
        }
    }
    out_dominance = (sum_p > 1.0e-30 && total_r2 > 1.0e-30) ? (best_p / sum_p) : 0.0;
    return best_m;
}

// Deterministic xorshift64* + Box-Muller Gaussian white noise generator
struct DetRng {
    uint64_t state = 0x5EED12349A7C3B11ull;

    double nextUniform01() noexcept {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        const uint64_t r = x * 2685821657736338717ull;
        return std::max(1.0e-12, static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0));
    }

    double nextGaussian() noexcept {
        const double u1 = nextUniform01();
        const double u2 = nextUniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }
};

void addWhiteNoiseDb(std::vector<float>& samples, double noise_dbfs, uint64_t seed) {
    const double sigma = std::pow(10.0, noise_dbfs / 20.0);
    DetRng rng{seed};
    for (float& s : samples) {
        const double noisy = static_cast<double>(s) + sigma * rng.nextGaussian();
        s = static_cast<float>(std::clamp(noisy, -1.0, 1.0));
    }
}

std::string readFileText(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

size_t countOccurrences(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return 0u;
    size_t cnt = 0u;
    size_t pos = 0u;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++cnt;
        pos += needle.size();
    }
    return cnt;
}

bool hasNoUnescapedAmpersands(const std::string& xml) {
    for (size_t i = 0u; i < xml.size(); ++i) {
        if (xml[i] != '&') continue;
        if (xml.compare(i, 5u, "&amp;") == 0 ||
            xml.compare(i, 4u, "&lt;") == 0 ||
            xml.compare(i, 4u, "&gt;") == 0 ||
            xml.compare(i, 6u, "&quot;") == 0 ||
            xml.compare(i, 6u, "&apos;") == 0) {
            continue;
        }
        return false;
    }
    return true;
}

// ============================================================================
// Test 1: Live GPU Surface Nets -> Binary STL Round-Trip (+ FEM HexMesh STL)
// ============================================================================
void runTest1GpuSurfaceNetsToStl(const engine::rhi::Context& ctx,
                                 const engine::MaterialCard& steel,
                                 const std::filesystem::path& shader_dir) {
    using namespace engine;
    using namespace engine::physical;

    std::printf("\n[Test 1] Live GPU Surface Nets -> Binary STL Round-Trip...\n");

    const double dx = 0.002; // 2 mm cell spacing
    const double x0_b = 0.036, x1_b = 0.156;
    const double y0_b = 0.024, y1_b = 0.060;
    const double zc_b = 0.032;
    const double x_crack = 0.096;

    std::vector<ParticleSoA> parts;
    std::vector<ParticleRestCrack> x0s;
    parts.reserve(120000u);
    x0s.reserve(120000u);

    // Build a 3D quenched metal blade with a localized mid-blade quench fissure
    for (int k = 8; k < 24; ++k) {
        for (int j = 10; j < 32; ++j) {
            for (int i = 16; i < 80; ++i) {
                for (int sz = 0; sz < 2; ++sz) {
                    const double z = (static_cast<double>(k) + 0.25 + 0.5 * sz) * dx;
                    for (int sy = 0; sy < 2; ++sy) {
                        const double y = (static_cast<double>(j) + 0.25 + 0.5 * sy) * dx;
                        if (y < y0_b || y > y1_b) continue;
                        const double u_y = (y - y0_b) / (y1_b - y0_b);
                        const double half_thick = 0.0035 + 0.0030 * u_y;
                        if (std::fabs(z - zc_b) > half_thick) continue;
                        for (int sx = 0; sx < 2; ++sx) {
                            const double x = (static_cast<double>(i) + 0.25 + 0.5 * sx) * dx;
                            if (x < x0_b || x > x1_b) continue;

                            const double blend = std::clamp((y - 0.034) / (0.048 - 0.034), 0.0, 1.0);
                            const float f_mart  = static_cast<float>(0.95 * (1.0 - blend) + 0.03 * blend);
                            const float f_pearl = static_cast<float>(0.03 * (1.0 - blend) + 0.95 * blend);
                            const float T_K     = static_cast<float>(340.0 * (1.0 - blend) + 600.0 * blend);
                            const bool in_crack = (std::fabs(x - x_crack) <= 0.0022) &&
                                                  (y <= y0_b + 0.65 * (y1_b - y0_b));
                            const float dmg = in_crack ? 0.95f : 0.0f;
                            const uint32_t reg = in_crack ? kRegimeCracked : 0u;

                            parts.push_back(makeParticle(
                                x, y, z, dx, 0u, /*body_id=*/1u, reg,
                                T_K, 0.02f, f_mart, f_pearl, 18.0f, dmg, 0.75f));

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

    SimConfig sim_cfg{};
    sim_cfg.grid_nx = 96u;
    sim_cfg.grid_ny = 48u;
    sim_cfg.grid_nz = 32u;
    sim_cfg.dx = dx;
    sim_cfg.max_particles = static_cast<uint32_t>(parts.size()) + 2048u;
    sim_cfg.max_bricks = 4096u;
    sim_cfg.slab_2d = false;
    sim_cfg.particles_per_cell = 8.0f;
    sim_cfg.single_field = true;
    sim_cfg.shader_dir = shader_dir;

    const std::array<MaterialCard, 1> mats = {steel};
    SimEngine sim(ctx, sim_cfg, mats);
    sim.uploadParticles(parts, x0s);
    sim.stepSubsteps(2u, 1.0e-7);
    sim.flushPendingG2P();

    SurfaceNetsConfig sn_cfg{};
    sn_cfg.max_bricks = sim_cfg.max_bricks;
    sn_cfg.max_vertices = 262144u;
    sn_cfg.max_indices = 1572864u;
    sn_cfg.shader_dir = shader_dir;
    SurfaceNetsExtractor extractor(ctx, sim.simSetLayout(), sn_cfg);

    SurfaceNetsExtractParams extract_params{};
    extract_params.target_body_id = 1u;
    extract_params.phi_iso = 0.5f;
    extract_params.crack_damage_threshold = 0.65f;
    extract_params.crack_carve_gain = 0.85f;
    extract_params.smooth_iterations = 2u;

    const SurfaceNetsStats sn_stats = extractor.extract(sim, extract_params);
    const SurfaceMeshCpu gpu_mesh = extractor.downloadMesh();
    const double gpu_vol_cm3 = computeSurfaceMeshVolumeCm3(gpu_mesh);

    const auto tmp_dir = std::filesystem::temp_directory_path();
    TempFileGuard stl_guard(tmp_dir / "verify_physical_quenched_blade.stl");

    StlExportOptions stl_opts{};
    stl_opts.scale_to_mm = 1000.0;
    stl_opts.header_note = "Quenched Cracked Blade (GPU Surface Nets)";

    const StlExportReport exp_rep = exportSurfaceMeshToStl(gpu_mesh, stl_guard.path(), stl_opts);
    const StlValidationReport val_rep = readAndValidateBinaryStl(stl_guard.path());

    const double vol_err_pct = 100.0 * std::abs(val_rep.signed_volume_cm3 - gpu_vol_cm3) /
                               std::max(1.0e-9, std::abs(gpu_vol_cm3));

    std::printf("  GPU Mesh   : particles=%zu, verts=%u, tris=%u, vol=%.4f cm^3 (GPU=%.3f ms)\n",
                parts.size(), sn_stats.vertex_count, sn_stats.triangle_count, gpu_vol_cm3, sn_stats.gpu_time_ms);
    std::printf("  Binary STL : tris=%u, bytes=%llu (expected=%llu), nan=%u, degen=%u, bad_nrm=%u\n",
                val_rep.triangle_count,
                static_cast<unsigned long long>(val_rep.file_size_bytes),
                static_cast<unsigned long long>(val_rep.expected_size_bytes),
                val_rep.nan_or_inf_count, val_rep.degenerate_tri_count, val_rep.bad_normal_count);
    std::printf("  STL BBox   : [%.2f..%.2f] x [%.2f..%.2f] x [%.2f..%.2f] mm\n",
                val_rep.bbox_min_mm[0], val_rep.bbox_max_mm[0],
                val_rep.bbox_min_mm[1], val_rep.bbox_max_mm[1],
                val_rep.bbox_min_mm[2], val_rep.bbox_max_mm[2]);
    std::printf("  STL Volume : %.4f cm^3 vs GPU %.4f cm^3 (parity error=%.6f%%, area=%.2f cm^2)\n",
                val_rep.signed_volume_cm3, gpu_vol_cm3, vol_err_pct, val_rep.surface_area_cm2);

    require(sn_stats.vert_overflow == 0u && sn_stats.index_overflow == 0u, "Test 1 GPU buffer overflow");
    require(exp_rep.ok, "Test 1 STL export failed: " + exp_rep.error);
    require(val_rep.ok, "Test 1 STL validation failed: " + val_rep.error);
    require(val_rep.exact_byte_size && val_rep.file_size_bytes == 84ull + 50ull * val_rep.triangle_count,
            "Test 1 STL byte size != 84 + 50*N_tri");
    require(val_rep.triangle_count == sn_stats.triangle_count && val_rep.triangle_count > 1000u,
            "Test 1 STL triangle count mismatch");
    require(val_rep.nan_or_inf_count == 0u && val_rep.degenerate_tri_count == 0u && val_rep.bad_normal_count == 0u,
            "Test 1 STL contains NaN/degenerate/bad-normal facets");
    require(val_rep.signed_volume_cm3 > 10.0 && vol_err_pct < 0.1,
            "Test 1 STL enclosed volume parity exceeded 0.1% vs GPU mesh");

    // Also validate FEM HexMesh -> Binary STL exterior shell export on a 3D Perrin Bell
    fem3d::HexMaterial bronze{};
    bronze.E = 103.0e9;
    bronze.nu = 0.34;
    bronze.rho = 8850.0;
    const auto bell_stations = buildPerrinTaylorBellProfile();
    const fem3d::HexMesh bell_mesh = fem3d::HexMesh::makeRevolvedShell(bell_stations, 36u, 1u, bronze);
    const double fem_vol_cm3 = (bell_mesh.totalMass() / bronze.rho) * 1.0e6;

    TempFileGuard fem_stl_guard(tmp_dir / "verify_physical_perrin_bell.stl");
    StlExportOptions bell_stl_opts{};
    bell_stl_opts.scale_to_mm = 1000.0;
    bell_stl_opts.place_on_build_plate_z = true;
    bell_stl_opts.header_note = "Perrin 3D Taylor Bell FEM Shell";

    const StlExportReport fem_exp = exportFemMeshToStl(bell_mesh, fem_stl_guard.path(), bell_stl_opts);
    const StlValidationReport fem_val = readAndValidateBinaryStl(fem_stl_guard.path());
    const double fem_vol_err_pct = 100.0 * std::abs(fem_val.signed_volume_cm3 - fem_vol_cm3) /
                                   std::max(1.0e-9, fem_vol_cm3);

    std::printf("  FEM Bell STL: tris=%u, bytes=%llu, vol=%.1f cm^3 vs HexMesh %.1f cm^3 (err=%.4f%%)\n",
                fem_val.triangle_count,
                static_cast<unsigned long long>(fem_val.file_size_bytes),
                fem_val.signed_volume_cm3, fem_vol_cm3, fem_vol_err_pct);

    require(fem_exp.ok && fem_val.ok && fem_val.exact_byte_size, "Test 1 FEM Bell STL export/validation failed");
    require(fem_val.nan_or_inf_count == 0u && fem_val.degenerate_tri_count == 0u, "Test 1 FEM Bell STL invalid facets");
    require(fem_vol_err_pct < 0.25, "Test 1 FEM Bell STL volume mismatch vs HexMesh");

    std::printf("[Test 1] PASSED.\n");
}

// ============================================================================
// Test 2: 1:1 Printable Bell Strickle & Blade Profile SVG Export
// ============================================================================
void runTest2PrintableSvgTemplates() {
    using namespace engine::physical;

    std::printf("\n[Test 2] 1:1 Printable Bell Strickle & Blade Profile SVG Export...\n");

    const auto tmp_dir = std::filesystem::temp_directory_path();
    TempFileGuard bell_svg_guard(tmp_dir / "verify_physical_bell_strickle.svg");
    TempFileGuard blade_svg_guard(tmp_dir / "verify_physical_blade_template.svg");

    // 2A. 1:1 Bell Strickle Board SVG (Perrin Taylor Bell profile)
    BellStrickleSpec bell_spec{};
    bell_spec.title             = "Perrin Taylor True-Harmonic Bell Strickle (1:1)";
    bell_spec.stations          = buildPerrinTaylorBellProfile();
    bell_spec.scale_factor      = 1.0;
    bell_spec.bore_diameter_mm  = 28.0;
    bell_spec.vent_radius_mm    = 78.0;
    bell_spec.shrinkage_pct     = 1.65;
    bell_spec.alloy_name        = "Bell Bronze Cu-20Sn (80Cu-20Sn)";
    bell_spec.pour_temp_C       = 1120.0;
    bell_spec.mold_preheat_C    = 220.0;
    bell_spec.target_hum_hz     = 293.0;
    bell_spec.target_nominal_hz = 1172.0;
    bell_spec.predicted_mass_kg = 214.0;
    bell_spec.recipe_notes      = {
        "Sweep inner loam core with red inner contour, then false bell with black outer contour.",
        "Dry loam mold 48h; bake at 220 C prior to pouring; slow-cool 24h in pit to avoid thermal crack."
    };

    const SvgExportReport bell_rep = exportBellStrickleSvg(bell_spec, bell_svg_guard.path());
    require(bell_rep.ok, "Test 2 bell strickle SVG export failed: " + bell_rep.error);

    const std::string bell_xml = readFileText(bell_svg_guard.path());
    require(bell_xml.rfind("<?xml version=\"1.0\" encoding=\"UTF-8\"?>", 0) == 0,
            "Test 2 bell SVG missing XML declaration");
    require(bell_xml.find("<svg xmlns=\"http://www.w3.org/2000/svg\"") != std::string::npos &&
            bell_xml.find("</svg>") != std::string::npos,
            "Test 2 bell SVG missing <svg> root bounds");
    require(countOccurrences(bell_xml, "<g ") == countOccurrences(bell_xml, "</g>"),
            "Test 2 bell SVG unbalanced <g> tags");
    require(hasNoUnescapedAmpersands(bell_xml), "Test 2 bell SVG contains unescaped '&'");
    require(bell_xml.find("mm\" height=\"") != std::string::npos &&
            bell_xml.find("viewBox=\"0 0 ") != std::string::npos,
            "Test 2 bell SVG missing true-mm width/height/viewBox");
    require(bell_xml.find("width=\"50.000\"") != std::string::npos &&
            bell_xml.find("50 mm CALIBRATION BAR") != std::string::npos,
            "Test 2 bell SVG missing 50 mm calibration ruler");
    require(bell_xml.find("SPINDLE AXIS") != std::string::npos &&
            bell_xml.find("GAS VENT") != std::string::npos &&
            bell_xml.find("FOUNDRY ALLOY") != std::string::npos,
            "Test 2 bell SVG missing bore/vent markers or alloy recipe");
    require(bell_rep.path_count >= 4u && countOccurrences(bell_xml, "<path ") >= 4u,
            "Test 2 bell SVG missing geometry paths");

    // 2B. 1:1 Blade Profile + Clay-Coat Hamon + Expected Sori SVG
    BladeTemplateSpec blade_spec{};
    blade_spec.title              = "1080 Differential-Quench Living Blade Template (1:1)";
    blade_spec.length_mm          = 250.0;
    blade_spec.tang_length_mm     = 85.0;
    blade_spec.width_heel_mm      = 32.0;
    blade_spec.width_tip_mm       = 24.0;
    blade_spec.thickness_spine_mm = 6.0;
    blade_spec.thickness_edge_mm  = 1.2;
    blade_spec.expected_sori_mm   = 4.74;
    blade_spec.hamon_height_frac  = 0.34;
    blade_spec.hamon_wave_amp_mm  = 2.2;
    blade_spec.hamon_wave_cycles  = 5;
    blade_spec.alloy_name         = "1080 High-Carbon Steel (Fe-0.80C)";
    blade_spec.austenitize_temp_C = 820.0;
    blade_spec.soak_minutes       = 8.0;
    blade_spec.quench_medium      = "Warm Water / Park 50 (25 C)";
    blade_spec.temper_temp_C      = 200.0;
    blade_spec.temper_minutes     = 60.0;
    blade_spec.predicted_hrc_edge = 62.5;
    blade_spec.predicted_hrc_spine = 41.0;
    blade_spec.recipe_notes       = {
        "Apply 3 mm refractory satanite clay coat above red dashed hamon line; dry 12h before austenitizing.",
        "Quench edge-first within 1.5s of furnace exit; temper 2 x 60 min at 200 C immediately after hand-warm."
    };

    const SvgExportReport blade_rep = exportBladeProfileSvg(blade_spec, blade_svg_guard.path());
    require(blade_rep.ok, "Test 2 blade profile SVG export failed: " + blade_rep.error);

    const std::string blade_xml = readFileText(blade_svg_guard.path());
    require(blade_xml.rfind("<?xml version=\"1.0\" encoding=\"UTF-8\"?>", 0) == 0,
            "Test 2 blade SVG missing XML declaration");
    require(blade_xml.find("<svg xmlns=\"http://www.w3.org/2000/svg\"") != std::string::npos &&
            blade_xml.find("</svg>") != std::string::npos,
            "Test 2 blade SVG missing <svg> root bounds");
    require(countOccurrences(blade_xml, "<g ") == countOccurrences(blade_xml, "</g>"),
            "Test 2 blade SVG unbalanced <g> tags");
    require(hasNoUnescapedAmpersands(blade_xml), "Test 2 blade SVG contains unescaped '&'");
    require(blade_xml.find("mm\" height=\"") != std::string::npos &&
            blade_xml.find("viewBox=\"0 0 ") != std::string::npos,
            "Test 2 blade SVG missing true-mm width/height/viewBox");
    require(blade_xml.find("width=\"50.000\"") != std::string::npos &&
            blade_xml.find("50 mm CALIBRATION BAR") != std::string::npos,
            "Test 2 blade SVG missing 50 mm calibration ruler");
    require(blade_xml.find("clay-coat-hamon") != std::string::npos &&
            blade_xml.find("SORI SAGITTA") != std::string::npos &&
            blade_xml.find("HEAT-TREATMENT") != std::string::npos,
            "Test 2 blade SVG missing hamon/sori/heat-treatment annotations");
    require(blade_rep.path_count >= 5u && countOccurrences(blade_xml, "<path ") >= 5u,
            "Test 2 blade SVG missing geometry paths");

    std::printf("  Bell Strickle SVG : %.1f x %.1f mm | %u paths | %llu B (XML & 50mm bar OK)\n",
                bell_rep.width_mm, bell_rep.height_mm, bell_rep.path_count,
                static_cast<unsigned long long>(bell_rep.bytes_written));
    std::printf("  Blade Profile SVG : %.1f x %.1f mm | %u paths | %llu B (XML & 50mm bar OK)\n",
                blade_rep.width_mm, blade_rep.height_mm, blade_rep.path_count,
                static_cast<unsigned long long>(blade_rep.bytes_written));
    std::printf("[Test 2] PASSED.\n");
}

// ============================================================================
// Test 3: Noisy Real-World Acoustic Round-Trip (-45 dB) & Crack Detection
// ============================================================================
void runTest3NoisyAcousticRoundTrip() {
    using namespace engine::fem3d;
    using namespace engine::audio;
    using namespace engine::physical;

    std::printf("\n[Test 3] Noisy Real-World Acoustic Round-Trip (-45 dB) & Crack Detection...\n");

    // 3A. Solve 3D QM6/EAS-9 FEM eigenmodes for intact & cracked Perrin Taylor bell
    HexMaterial bell_bronze{};
    bell_bronze.E     = 103.0e9;
    bell_bronze.nu    = 0.34;
    bell_bronze.rho   = 8850.0;
    bell_bronze.q_inv = 1.5e-4;

    const auto stations = buildPerrinTaylorBellProfile();
    const uint32_t n_theta = 36u;
    HexMesh intact_bell = HexMesh::makeRevolvedShell(stations, n_theta, 1u, bell_bronze);

    ModalOptions opts{};
    opts.num_modes   = 12u;
    opts.formulation = ElementFormulation::QM6_EAS9;
    opts.mass_form   = MassFormulation::Consistent;
    opts.free_free   = true;
    opts.tol         = 1.0e-9;

    const ModalResult intact_fem = solveModal(intact_bell, {}, opts);
    require(intact_fem.success && intact_fem.modes.size() >= 10u, "Test 3 intact bell FEM solve failed");

    // Identify the 5 classic Perrin partials (Hum, Prime, Tierce, Quint, Nominal) in intact FEM
    std::vector<double> m2_f, m3_f, m4_f;
    for (const auto& md : intact_fem.modes) {
        double dom = 0.0;
        const int m = classifyCircumferentialM(intact_bell, md, -0.01, 0.14, dom);
        if (dom < 0.5) continue;
        if (m == 2) m2_f.push_back(md.freq_hz);
        else if (m == 3) m3_f.push_back(md.freq_hz);
        else if (m == 4) m4_f.push_back(md.freq_hz);
    }
    require(m2_f.size() >= 4u && m3_f.size() >= 4u && m4_f.size() >= 2u,
            "Test 3 intact bell missing expected 5 Perrin partial families");

    const std::array<std::pair<const char*, double>, 5> perrin_partials = {{
        {"Hum",     0.5 * (m2_f[0] + m2_f[1])},
        {"Prime",   0.5 * (m2_f[2] + m2_f[3])},
        {"Tierce",  0.5 * (m3_f[0] + m3_f[1])},
        {"Quint",   0.5 * (m3_f[2] + m3_f[3])},
        {"Nominal", 0.5 * (m4_f[0] + m4_f[1])},
    }};

    // Build cracked Perrin bell: localized meridional crack at theta in [0, 2*pi/36), z < 120 mm
    HexMesh cracked_bell = intact_bell;
    uint32_t cracked_elems = 0u;
    for (auto& el : cracked_bell.elements) {
        Vec3d c{0.0, 0.0, 0.0};
        for (int a = 0; a < 8; ++a) c = c + cracked_bell.nodes[el.nodes[a]];
        c = c * 0.125;
        const double theta = std::atan2(c.y, c.x);
        if (theta >= 0.0 && theta < (2.0 * kPi / static_cast<double>(n_theta)) && c.z < 0.12) {
            el.mat.damage = 0.99;
            el.mat.q_inv  = 8.0e-3;
            ++cracked_elems;
        }
    }

    ModalOptions crack_opts = opts;
    crack_opts.num_modes = 14u;
    const ModalResult cracked_fem = solveModal(cracked_bell, {}, crack_opts);
    require(cracked_fem.success && cracked_fem.modes.size() >= 10u, "Test 3 cracked bell FEM solve failed");

    const double fem_crack_hum_lo = cracked_fem.modes[0].freq_hz;
    const double fem_crack_hum_hi = cracked_fem.modes[1].freq_hz;
    const double fem_crack_split_cents = 1200.0 * std::log2(fem_crack_hum_hi / fem_crack_hum_lo);
    const double fem_crack_beat_hz = fem_crack_hum_hi - fem_crack_hum_lo;

    // 3B. Render 3.0 s strikes at sound bow (theta = 19 deg) + add realistic -45 dB white noise
    constexpr uint32_t kFs = kDefaultSampleRate;
    constexpr size_t kNumSamples = static_cast<size_t>(kFs) * 3u;

    const double hit_theta = 19.0 * (kPi / 180.0);
    const Vec3d hit_pos{stations[2].r_out * std::cos(hit_theta),
                        stations[2].r_out * std::sin(hit_theta),
                        stations[2].z_out};
    const Vec3d hit_norm{-std::cos(hit_theta), -std::sin(hit_theta), 0.0};

    StrikeParams sp{};
    sp.gain            = 0.72f;
    sp.mallet_hardness = 0.95f;
    sp.normalize_amps  = true;

    std::vector<float> wav_intact(kNumSamples, 0.0f);
    {
        ModalAudioEngine eng(kFs);
        eng.strikeMesh(intact_bell, intact_fem, hit_pos, hit_norm, sp);
        eng.renderSamples(wav_intact.data(), kNumSamples);
    }
    addWhiteNoiseDb(wav_intact, -45.0, 0x1122334455667788ull);

    std::vector<float> wav_cracked(kNumSamples, 0.0f);
    {
        ModalAudioEngine eng(kFs);
        eng.strikeMesh(cracked_bell, cracked_fem, hit_pos, hit_norm, sp);
        eng.renderSamples(wav_cracked.data(), kNumSamples);
    }
    addWhiteNoiseDb(wav_cracked, -45.0, 0x8877665544332211ull);

    // 3C. Write 16-bit WAV files and reload via loadWav16
    const auto tmp_dir = std::filesystem::temp_directory_path();
    TempFileGuard intact_wav_guard(tmp_dir / "verify_physical_intact_bell.wav");
    TempFileGuard cracked_wav_guard(tmp_dir / "verify_physical_cracked_bell.wav");

    require(ModalAudioEngine::writeWav16(intact_wav_guard.path().string(), wav_intact.data(), kNumSamples, kFs, 1u),
            "Test 3 failed writing intact bell WAV16");
    require(ModalAudioEngine::writeWav16(cracked_wav_guard.path().string(), wav_cracked.data(), kNumSamples, kFs, 1u),
            "Test 3 failed writing cracked bell WAV16");

    AudioBuffer loaded_intact{};
    AudioBuffer loaded_cracked{};
    std::string wav_err;
    require(loadWav16(intact_wav_guard.path(), loaded_intact, &wav_err),
            "Test 3 loadWav16 failed on intact WAV: " + wav_err);
    require(loadWav16(cracked_wav_guard.path(), loaded_cracked, &wav_err),
            "Test 3 loadWav16 failed on cracked WAV: " + wav_err);
    require(loaded_intact.sample_rate == kFs && loaded_intact.samples.size() == kNumSamples,
            "Test 3 intact WAV sample count/rate mismatch");
    require(loaded_cracked.sample_rate == kFs && loaded_cracked.samples.size() == kNumSamples,
            "Test 3 cracked WAV sample count/rate mismatch");

    // Verify captureMicWav rejects invalid args safely without hanging
    AudioBuffer dummy_mic{};
    std::string mic_err;
    require(!captureMicWav(0.0f, kFs, dummy_mic, &mic_err), "Test 3 captureMicWav should reject 0 s");

    // 3D. Run Hann Radix-2 FFT + quadratic interpolation + narrowband Q^-1 regression
    StrikeAnalysisOptions a_opts{};
    a_opts.fft_size = 65536u;
    a_opts.max_peaks = 24u;
    a_opts.min_freq_hz = 100.0;
    a_opts.max_freq_hz = 4000.0;
    a_opts.min_snr_db = 14.0;

    const StrikeAnalysis ana_intact  = analyzeStrikeAudio(loaded_intact, a_opts);
    const StrikeAnalysis ana_cracked = analyzeStrikeAudio(loaded_cracked, a_opts);
    require(ana_intact.ok && ana_intact.peaks.size() >= 5u, "Test 3 intact strike analysis failed");
    require(ana_cracked.ok && ana_cracked.peaks.size() >= 6u, "Test 3 cracked strike analysis failed");

    ModalMatchOptions m_opts{};
    m_opts.degenerate_merge_cents = 3.0;
    m_opts.match_window_cents     = 220.0;
    m_opts.doublet_min_cents      = 6.0;
    m_opts.doublet_max_cents      = 260.0;

    const ModalMatchReport intact_match         = compareRecordedToFemModes(ana_intact, intact_fem, m_opts);
    const ModalMatchReport cracked_vs_intact    = compareRecordedToFemModes(ana_cracked, intact_fem, m_opts);
    const ModalMatchReport cracked_vs_cracked   = compareRecordedToFemModes(ana_cracked, cracked_fem, m_opts);

    require(intact_match.ok, "Test 3 intact modal match failed");
    require(cracked_vs_intact.ok, "Test 3 cracked-vs-intact modal match failed");
    require(cracked_vs_cracked.ok, "Test 3 cracked-vs-cracked modal match failed");

    std::printf("  Intact Perrin Bell (FFT=%u, df=%.3f Hz, noise=-45 dB, score=%.1f/100):\n",
                ana_intact.fft_size, ana_intact.bin_hz, intact_match.acoustic_match_score);

    double max_perrin_cent_err = 0.0;
    double max_perrin_q_err_pct = 0.0;
    uint32_t perrin_matched_cnt = 0u;
    uint32_t perrin_q_valid_cnt = 0u;

    for (const auto& [name, f_target] : perrin_partials) {
        const MatchedMode* best = nullptr;
        double best_df = 1.0e9;
        for (const auto& m : intact_match.modes) {
            const double df = std::abs(m.fem_freq_hz - f_target);
            if (df < best_df) {
                best_df = df;
                best = &m;
            }
        }
        require(best != nullptr && best->matched, std::string("Test 3 missing matched Perrin partial: ") + name);
        const double abs_ct = std::abs(best->cent_error);
        const double q_err_pct = 100.0 * best->q_inv_rel_error;
        max_perrin_cent_err = std::max(max_perrin_cent_err, abs_ct);
        if (best->damping_valid) {
            max_perrin_q_err_pct = std::max(max_perrin_q_err_pct, std::abs(q_err_pct));
            ++perrin_q_valid_cnt;
        }
        ++perrin_matched_cnt;

        std::printf("    %-7s: FEM=%7.2f Hz | Meas=%7.2f Hz (err=%+.3f ct) | Q^-1=%.2e vs %.2e (%+.1f%%, T60=%.1f s, SNR=%.1f dB)\n",
                    name, best->fem_freq_hz, best->measured_freq_hz, best->cent_error,
                    best->measured_q_inv, best->fem_q_inv, q_err_pct,
                    best->measured_t60_s, best->measured_snr_db);
    }

    // Locate Hum doublet split detected in cracked bell (both against intact blueprint & cracked FEM)
    const DetectedDoublet* hum_doublet_blind = nullptr;
    for (const auto& dd : cracked_vs_intact.doublets) {
        if (std::abs(dd.fem_ref_freq_hz - perrin_partials[0].second) < 30.0) {
            hum_doublet_blind = &dd;
            break;
        }
    }
    const DetectedDoublet* hum_doublet_fem = nullptr;
    for (const auto& dd : cracked_vs_cracked.doublets) {
        if (std::abs(dd.fem_ref_freq_hz - 0.5 * (fem_crack_hum_lo + fem_crack_hum_hi)) < 30.0) {
            hum_doublet_fem = &dd;
            break;
        }
    }

    require(hum_doublet_blind != nullptr, "Test 3 failed to detect cracked Hum doublet vs intact FEM");
    require(hum_doublet_fem != nullptr, "Test 3 failed to detect cracked Hum doublet vs cracked FEM");

    const double split_err_blind_ct = std::abs(hum_doublet_blind->split_cents - fem_crack_split_cents);
    const double split_err_fem_ct   = std::abs(hum_doublet_fem->split_cents - fem_crack_split_cents);

    std::printf("  Cracked Perrin Bell (%u damaged hexes, noise=-45 dB):\n", cracked_elems);
    std::printf("    FEM Hum Doublet     : %.2f / %.2f Hz -> split = %.2f ct (beat = %.2f Hz)\n",
                fem_crack_hum_lo, fem_crack_hum_hi, fem_crack_split_cents, fem_crack_beat_hz);
    std::printf("    Blind vs Intact FEM : %.2f / %.2f Hz -> split = %.2f ct (err = %.3f ct, beat = %.2f Hz)\n",
                hum_doublet_blind->freq_lo_hz, hum_doublet_blind->freq_hi_hz,
                hum_doublet_blind->split_cents, split_err_blind_ct, hum_doublet_blind->beat_hz);
    std::printf("    Match vs Cracked FEM: %.2f / %.2f Hz -> split = %.2f ct (err = %.3f ct, score = %.1f/100)\n",
                hum_doublet_fem->freq_lo_hz, hum_doublet_fem->freq_hi_hz,
                hum_doublet_fem->split_cents, split_err_fem_ct, cracked_vs_cracked.acoustic_match_score);
    std::printf("    Cracked Hum Q^-1    : lo=%.2e (FEM %.2e, err=%+.1f%%) | hi=%.2e (FEM %.2e, err=%+.1f%%)\n",
                cracked_vs_cracked.modes[0].measured_q_inv, cracked_vs_cracked.modes[0].fem_q_inv,
                100.0 * cracked_vs_cracked.modes[0].q_inv_rel_error,
                cracked_vs_cracked.modes[1].measured_q_inv, cracked_vs_cracked.modes[1].fem_q_inv,
                100.0 * cracked_vs_cracked.modes[1].q_inv_rel_error);

    require(perrin_matched_cnt == 5u, "Test 3 did not recover all 5 Perrin partials");
    require(max_perrin_cent_err < 3.0, "Test 3 intact Perrin partial cent error >= 3.0 ct");
    require(perrin_q_valid_cnt == 5u && max_perrin_q_err_pct <= 15.0,
            "Test 3 intact Perrin Q^-1 recovery exceeded +/-15%");
    require(!intact_match.crack_detected, "Test 3 false-positive crack detected on intact bell");
    require(cracked_vs_intact.crack_detected && cracked_vs_cracked.crack_detected,
            "Test 3 failed to flag crack_detected on cracked bell");
    require(fem_crack_split_cents > 100.0 && fem_crack_split_cents < 190.0,
            "Test 3 cracked Hum FEM split outside expected ~140 ct regime");
    require(split_err_blind_ct < 3.0 && split_err_fem_ct < 3.0,
            "Test 3 cracked Hum doublet split error >= 3.0 cents");
    require(cracked_vs_cracked.modes[0].damping_valid &&
            std::abs(cracked_vs_cracked.modes[0].q_inv_rel_error) <= 0.15 &&
            cracked_vs_cracked.modes[1].damping_valid &&
            std::abs(cracked_vs_cracked.modes[1].q_inv_rel_error) <= 0.15,
            "Test 3 cracked Hum doublet Q^-1 recovery exceeded +/-15%");

    std::printf("[Test 3] PASSED (max Perrin err=%.3f ct, max Q^-1 err=%.1f%%, Hum split=%.2f ct err=%.3f ct).\n",
                max_perrin_cent_err, max_perrin_q_err_pct, hum_doublet_blind->split_cents, split_err_blind_ct);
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

        std::printf("======================================================================\n");
        std::printf(" Wave 5 Sim-to-Physical World Bridge Verification Suite\n");
        std::printf("======================================================================\n");

        uint32_t val_errors = 0u;
        uint32_t val_warnings = 0u;
        bool val_active = false;
        {
            engine::rhi::ContextDesc desc{};
            desc.app_name = "verify_physical";
            desc.gpu_index = gpu_index;
            desc.enable_validation = enable_validation;
            desc.require_validation = enable_validation;

            engine::rhi::Context ctx(desc);
            const auto& caps = ctx.capabilities();
            val_active = caps.validation_active;

            std::printf("[verify_physical] GPU: %s (Vulkan %s, validation=%s)\n",
                        caps.device_name.c_str(),
                        engine::rhi::formatApiVersion(caps.api_version).c_str(),
                        caps.validation_active ? "ACTIVE" : "off");

            runTest1GpuSurfaceNetsToStl(ctx, steel, shader_dir);
            runTest2PrintableSvgTemplates();
            runTest3NoisyAcousticRoundTrip();

            ctx.waitIdle();
            val_errors = ctx.validationErrorCount();
            val_warnings = ctx.validationWarningCount();
        }

        std::printf("\n[Vulkan Teardown] active=%s | errors=%u | warnings=%u\n",
                    val_active ? "yes" : "no", val_errors, val_warnings);
        if (enable_validation) {
            require(val_active, "--validate requested but VK_LAYER_KHRONOS_validation not active");
        }
        require(val_errors == 0u, "Vulkan validation reported errors");
        require(val_warnings == 0u, "Vulkan validation reported warnings");

        std::printf("\nALL 3 WAVE 5 SIM-TO-PHYSICAL BRIDGE VERIFICATION TESTS PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\n[verify_physical FAIL] %s\n", e.what());
        return 1;
    }
}
