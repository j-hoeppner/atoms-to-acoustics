#include "engine/audio.h"
#include "engine/fem_3d.h"
#include "engine/physical_bridge.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef REAL_LAB_STANDALONE_NO_VULKAN
// Standalone build compiles engine/src/physical_bridge.cpp without Vulkan.
// Provide the single unused SurfaceNetsExtractor symbol referenced by the GPU STL overload.
namespace engine {
SurfaceMeshCpu SurfaceNetsExtractor::downloadMesh() const {
    return SurfaceMeshCpu{};
}
} // namespace engine
#endif

namespace {

using namespace engine::fem3d;
using namespace engine::audio;
using namespace engine::physical;

constexpr double kPi    = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

// ============================================================================
// Everyday Physical Materials Library (Accurate SI Values)
// ============================================================================

struct MaterialPreset {
    const char* id;
    const char* display_name;
    const char* examples;
    double E_pa;      // Young's modulus [Pa]
    double nu;        // Poisson's ratio
    double rho;       // Density [kg/m^3]
    double q_inv;     // Typical internal friction loss factor Q^-1
};

constexpr MaterialPreset kMaterials[] = {
    {"glass",        "Soda-Lime Glass",        "drinking tumbler, jar, bottle",    70.0e9, 0.22, 2500.0, 6.0e-4},
    {"crystal",      "Lead / Barium Crystal",  "wine glass, crystal goblet",       62.0e9, 0.23, 3100.0, 3.0e-4},
    {"borosilicate", "Borosilicate (Pyrex)",   "lab beaker, Pyrex glass",          64.0e9, 0.20, 2230.0, 5.0e-4},
    {"stainless",    "Stainless Steel 304/316","kitchen knife, mixing bowl, spoon",195.0e9, 0.29, 7900.0, 4.0e-4},
    {"steel",        "Carbon Steel",           "steel ruler, spring bar, blade",  210.0e9, 0.29, 7850.0, 3.0e-4},
    {"aluminum",     "Aluminum 6061",          "extruded bar, pan, chime tube",    69.0e9, 0.33, 2700.0, 2.0e-4},
    {"copper",       "Copper",                 "copper bowl, busbar, pipe",       124.0e9, 0.34, 8960.0, 8.0e-4},
    {"brass",        "Brass (Cu-30Zn)",        "hand bell, brass bar, cymbal",    100.0e9, 0.34, 8500.0, 4.0e-4},
    {"bronze",       "Bell Bronze (Cu-20Sn)",  "cast bell, Tibetan singing bowl", 103.0e9, 0.34, 8850.0, 1.5e-4},
    {"ceramic",      "Ceramic / Porcelain",    "coffee mug, porcelain bowl",       70.0e9, 0.23, 2400.0, 1.5e-3},
};

constexpr size_t kNumMaterials = sizeof(kMaterials) / sizeof(kMaterials[0]);

std::string toLowerCopy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trimCopy(const std::string& s) {
    size_t a = 0u;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1u]))) --b;
    return s.substr(a, b - a);
}

const MaterialPreset* findMaterial(const std::string& raw) {
    const std::string k = toLowerCopy(trimCopy(raw));
    if (k.empty()) return nullptr;
    for (size_t i = 0u; i < kNumMaterials; ++i) {
        if (k == kMaterials[i].id) return &kMaterials[i];
    }
    // Convenient aliases
    if (k == "pyrex" || k == "boro") return &kMaterials[2];
    if (k == "ss" || k == "304" || k == "316" || k == "knife") return &kMaterials[3];
    if (k == "carbon" || k == "ruler" || k == "iron") return &kMaterials[4];
    if (k == "aluminium" || k == "al") return &kMaterials[5];
    if (k == "cu") return &kMaterials[6];
    if (k == "porcelain" || k == "mug" || k == "stoneware") return &kMaterials[9];
    // Numeric index 1..10
    char* endp = nullptr;
    const long idx = std::strtol(k.c_str(), &endp, 10);
    if (endp && *endp == '\0' && idx >= 1 && static_cast<size_t>(idx) <= kNumMaterials) {
        return &kMaterials[static_cast<size_t>(idx - 1)];
    }
    return nullptr;
}

HexMaterial makeHexMaterial(const MaterialPreset& preset) {
    HexMaterial m{};
    m.E     = preset.E_pa;
    m.nu    = preset.nu;
    m.rho   = preset.rho;
    m.q_inv = preset.q_inv;
    return m;
}

// ============================================================================
// Object Specification & Musical Pitch Formatting
// ============================================================================

enum class ShapeKind {
    Glass,
    Bar,
    Bowl,
    Bell,
    Profile,
};

struct ProfilePointMm {
    double z_mm = 0.0;
    double r_mm = 30.0; // Outer radius [mm]
    double t_mm = 2.5;  // Wall thickness [mm]
};

enum class BowlStyle {
    Spherical,   // Closed-pole O-grid hemispherical / curved kitchen bowl
    Cylindrical, // Open-bottom cylindrical-wall singing bowl (Terwagne & Bush 2011)
};

struct ObjectSpec {
    ShapeKind shape      = ShapeKind::Glass;
    BowlStyle bowl_style = BowlStyle::Spherical;
    MaterialPreset mat   = kMaterials[0];

    // Glass dimensions [mm]
    double glass_d_mm     = 75.0;
    double glass_h_mm     = 100.0;
    double glass_t_mm     = 2.5;
    double glass_tb_mm    = 6.0;
    double glass_taper    = 1.0; // base_D / rim_D (e.g. 0.85 for tapered tumbler/wine glass)

    // Bar / ruler / knife dimensions [mm]
    double bar_l_mm       = 200.0;
    double bar_w_mm       = 25.0;
    double bar_t_mm       = 2.0;

    // Bowl dimensions [mm]
    double bowl_r_mm      = 75.0;
    double bowl_h_mm      = 55.0;
    double bowl_t_mm      = 2.0;

    // Bell dimensions [mm]
    double bell_d_mm      = 300.0;
    double bell_h_mm      = 240.0;
    double bell_t_mm      = 20.0;

    // Custom traced axisymmetric profile [mm]: z0:r0:t0,z1:r1:t1,...
    std::vector<ProfilePointMm> profile_pts;
    double profile_tb_mm  = -1.0; // <0: auto closed base (=t0); 0: open bottom; >0: explicit solid bottom thickness [mm]

    uint32_t num_modes    = 14u;
};

const char* shapeName(ShapeKind s) noexcept {
    switch (s) {
        case ShapeKind::Glass:   return "glass";
        case ShapeKind::Bar:     return "bar";
        case ShapeKind::Bowl:    return "bowl";
        case ShapeKind::Bell:    return "bell";
        case ShapeKind::Profile: return "profile";
    }
    return "glass";
}

const char* shapeTitle(ShapeKind s) noexcept {
    switch (s) {
        case ShapeKind::Glass:   return "Drinking / Wine Glass";
        case ShapeKind::Bar:     return "Metal Bar / Ruler / Knife";
        case ShapeKind::Bowl:    return "Metal / Ceramic Bowl";
        case ShapeKind::Bell:    return "Perrin-Profile Bell";
        case ShapeKind::Profile: return "Photo-Traced Axisymmetric Vessel";
    }
    return "Physical Object";
}

std::string formatDouble(double v, int prec = 2) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string formatSci(double v, int prec = 2) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::scientific << std::setprecision(prec) << v;
    return oss.str();
}

std::string freqToNote(double freq_hz) {
    if (!(freq_hz > 10.0) || !std::isfinite(freq_hz)) return "--";
    static constexpr const char* kNotes[12] = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
    };
    const double midi = 69.0 + 12.0 * std::log2(freq_hz / 440.0);
    const int nearest = static_cast<int>(std::llround(midi));
    const int cents   = static_cast<int>(std::llround((midi - static_cast<double>(nearest)) * 100.0));
    int pc = nearest % 12;
    if (pc < 0) pc += 12;
    const int octave = (nearest - pc) / 12 - 1;
    std::ostringstream oss;
    oss << kNotes[pc] << octave << " (" << (cents >= 0 ? "+" : "") << cents << " ct)";
    return oss.str();
}

std::string freqToNoteShort(double freq_hz) {
    if (!(freq_hz > 10.0) || !std::isfinite(freq_hz)) return "--";
    static constexpr const char* kNotes[12] = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
    };
    const double midi = 69.0 + 12.0 * std::log2(freq_hz / 440.0);
    const int nearest = static_cast<int>(std::llround(midi));
    int pc = nearest % 12;
    if (pc < 0) pc += 12;
    const int octave = (nearest - pc) / 12 - 1;
    return std::string(kNotes[pc]) + std::to_string(octave);
}

double centsDiffLocal(double f_ref, double f_val) noexcept {
    if (f_ref <= 0.0 || f_val <= 0.0) return 0.0;
    return 1200.0 * std::log2(f_val / f_ref);
}

std::string describeObject(const ObjectSpec& spec) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << shapeTitle(spec.shape) << " (" << spec.mat.display_name << ") — ";
    switch (spec.shape) {
        case ShapeKind::Glass:
            oss << "D=" << formatDouble(spec.glass_d_mm, 1) << " mm, H=" << formatDouble(spec.glass_h_mm, 1)
                << " mm, t=" << formatDouble(spec.glass_t_mm, 2) << " mm, tb=" << formatDouble(spec.glass_tb_mm, 1)
                << " mm, taper=" << formatDouble(spec.glass_taper, 2);
            break;
        case ShapeKind::Bar:
            oss << "L=" << formatDouble(spec.bar_l_mm, 1) << " mm, W=" << formatDouble(spec.bar_w_mm, 1)
                << " mm, t=" << formatDouble(spec.bar_t_mm, 2) << " mm";
            break;
        case ShapeKind::Bowl:
            oss << "R=" << formatDouble(spec.bowl_r_mm, 1) << " mm, H=" << formatDouble(spec.bowl_h_mm, 1)
                << " mm, t=" << formatDouble(spec.bowl_t_mm, 2) << " mm"
                << (spec.bowl_style == BowlStyle::Cylindrical ? " [cylindrical]" : " [curved]");
            break;
        case ShapeKind::Bell:
            oss << "D=" << formatDouble(spec.bell_d_mm, 1) << " mm, H=" << formatDouble(spec.bell_h_mm, 1)
                << " mm, t=" << formatDouble(spec.bell_t_mm, 1) << " mm";
            break;
        case ShapeKind::Profile:
            if (!spec.profile_pts.empty()) {
                const double h_span = spec.profile_pts.back().z_mm - spec.profile_pts.front().z_mm;
                double r_max = 0.0;
                for (const auto& pt : spec.profile_pts) r_max = std::max(r_max, pt.r_mm);
                oss << spec.profile_pts.size() << " profile stations, H=" << formatDouble(h_span, 1)
                    << " mm, max D=" << formatDouble(2.0 * r_max, 1) << " mm";
                if (spec.profile_tb_mm > 0.0) {
                    oss << ", tb=" << formatDouble(spec.profile_tb_mm, 1) << " mm";
                } else if (spec.profile_tb_mm == 0.0) {
                    oss << " [open bottom]";
                }
            } else {
                oss << "custom profile";
            }
            break;
    }
    return oss.str();
}

// ============================================================================
// 1. 3D QM6/EAS-9 Hex Mesh Builders for All 4 Everyday Physical Objects
// ============================================================================

struct BuiltObject {
    HexMesh mesh;
    Vec3d   hit_pos{};
    Vec3d   hit_normal{};
    double  rim_z_min = 0.0;
    double  rim_z_max = 0.0;
    bool    axisymmetric = false;
};

// Pure-hex 3D hollow cylindrical/conical drinking glass with conforming solid bottom base.
// Uses a non-degenerate elliptical O-grid in the center of the solid base, transitioning
// radially outward to the inner wall radius, then through the outer wall thickness, and
// extruding upward along the tapered/cylindrical glass wall with 100% conforming nodes
// and strictly positive right-handed Jacobians everywhere.
HexMesh buildGlassMesh(double d_rim_mm,
                       double h_mm,
                       double t_wall_mm,
                       double t_base_mm,
                       double taper,
                       const HexMaterial& mat,
                       uint32_t n_theta = 32u,
                       uint32_t n_wall_z = 10u) {
    HexMesh mesh;
    if ((n_theta % 4u) != 0u || n_theta < 16u) n_theta = 32u;

    const double R_rim_out  = std::max(0.008, 0.5 * d_rim_mm * 1.0e-3);
    const double H          = std::max(0.015, h_mm * 1.0e-3);
    const double t_wall     = std::clamp(t_wall_mm * 1.0e-3, 0.0005, 0.35 * R_rim_out);
    const double t_base     = std::clamp(t_base_mm * 1.0e-3, 0.001, 0.50 * H);
    const double taper_c    = std::clamp(taper, 0.45, 1.35);

    const double R_bot0_out = std::max(t_wall + 0.005, taper_c * R_rim_out);
    auto rOutAtZ = [&](double z) -> double {
        const double u = std::clamp(z / H, 0.0, 1.0);
        return R_bot0_out + u * (R_rim_out - R_bot0_out);
    };
    auto rInAtZ = [&](double z) -> double {
        return std::max(0.003, rOutAtZ(z) - t_wall);
    };

    const uint32_t m         = n_theta / 4u; // m x m central O-grid
    const uint32_t n_rad_in  = 2u;           // radial rings between O-grid perimeter and inner wall
    const uint32_t n_base_z  = 1u;           // 1 QM6 hex through solid base thickness
    const uint32_t nz_base   = n_base_z + 1u;
    const double   r_ogrid_frac = 0.52;

    // 1. Central O-grid nodes: (kb, j, i) for kb = 0..n_base_z, j = 0..m, i = 0..m
    const uint32_t patch_stride = (m + 1u) * (m + 1u);
    mesh.nodes.resize(static_cast<size_t>(nz_base) * patch_stride);

    auto patchNid = [&](uint32_t kb, uint32_t i, uint32_t j) -> uint32_t {
        return kb * patch_stride + j * (m + 1u) + i;
    };

    for (uint32_t kb = 0u; kb < nz_base; ++kb) {
        const double z = t_base * static_cast<double>(kb) / static_cast<double>(n_base_z);
        const double r_og = r_ogrid_frac * rInAtZ(z);
        for (uint32_t j = 0u; j <= m; ++j) {
            const double v = -1.0 + 2.0 * static_cast<double>(j) / static_cast<double>(m);
            for (uint32_t i = 0u; i <= m; ++i) {
                const double u = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(m);
                const double du = u * std::sqrt(std::max(0.0, 1.0 - 0.5 * v * v));
                const double dv = v * std::sqrt(std::max(0.0, 1.0 - 0.5 * u * u));
                mesh.nodes[patchNid(kb, i, j)] = {r_og * du, r_og * dv, z};
            }
        }
    }

    // Central O-grid hexes: xi=+i (+x), eta=+j (+y), zeta=+kb (+z) -> detJ > 0
    for (uint32_t kb = 0u; kb < n_base_z; ++kb) {
        for (uint32_t j = 0u; j < m; ++j) {
            for (uint32_t i = 0u; i < m; ++i) {
                HexElement e{};
                e.nodes[0] = patchNid(kb,     i,     j);
                e.nodes[1] = patchNid(kb,     i + 1, j);
                e.nodes[2] = patchNid(kb,     i + 1, j + 1);
                e.nodes[3] = patchNid(kb,     i,     j + 1);
                e.nodes[4] = patchNid(kb + 1, i,     j);
                e.nodes[5] = patchNid(kb + 1, i + 1, j);
                e.nodes[6] = patchNid(kb + 1, i + 1, j + 1);
                e.nodes[7] = patchNid(kb + 1, i,     j + 1);
                e.mat = mat;
                mesh.elements.push_back(e);
            }
        }
    }

    // 2. CCW perimeter of O-grid (4m = n_theta nodes)
    std::vector<std::pair<uint32_t, uint32_t>> perim_ij;
    perim_ij.reserve(n_theta);
    for (uint32_t i = 0u; i < m; ++i) perim_ij.push_back({i, 0u});
    for (uint32_t j = 0u; j < m; ++j) perim_ij.push_back({m, j});
    for (uint32_t i = m; i > 0u; --i) perim_ij.push_back({i, m});
    for (uint32_t j = m; j > 0u; --j) perim_ij.push_back({0u, j});

    std::vector<double> perim_theta(n_theta, 0.0);
    for (uint32_t k = 0u; k < n_theta; ++k) {
        const auto [pi, pj] = perim_ij[k];
        const Vec3d& p = mesh.nodes[patchNid(0u, pi, pj)];
        perim_theta[k] = std::atan2(p.y, p.x);
    }

    // 3. Base radial rings s = 1 .. (n_rad_in + 1):
    //    s = 0            : O-grid perimeter (r = r_ogrid_frac * r_in)
    //    s = 1..n_rad_in  : interior base up to r_in (s = n_rad_in sits at r = r_in)
    //    s = n_rad_in + 1 : outer base ring at r = r_out (directly under the side wall!)
    const uint32_t n_rad_total = n_rad_in + 1u;
    const uint32_t base_ring_start = static_cast<uint32_t>(mesh.nodes.size());
    mesh.nodes.resize(static_cast<size_t>(base_ring_start) +
                      static_cast<size_t>(nz_base) * n_rad_total * n_theta);

    auto baseRingNid = [&](uint32_t kb, uint32_t s, uint32_t k) -> uint32_t {
        const uint32_t km = k % n_theta;
        if (s == 0u) {
            const auto [pi, pj] = perim_ij[km];
            return patchNid(kb, pi, pj);
        }
        return base_ring_start + (kb * n_rad_total + (s - 1u)) * n_theta + km;
    };

    for (uint32_t kb = 0u; kb < nz_base; ++kb) {
        const double z    = t_base * static_cast<double>(kb) / static_cast<double>(n_base_z);
        const double r_in = rInAtZ(z);
        const double r_ou = rOutAtZ(z);
        const double r_og = r_ogrid_frac * r_in;

        for (uint32_t s = 1u; s <= n_rad_total; ++s) {
            const double r = (s <= n_rad_in)
                ? (r_og + (r_in - r_og) * (static_cast<double>(s) / static_cast<double>(n_rad_in)))
                : r_ou;
            const double blend = std::min(1.0, static_cast<double>(s) / static_cast<double>(n_rad_in));
            for (uint32_t k = 0u; k < n_theta; ++k) {
                const double theta_u = -0.75 * kPi + (kTwoPi * static_cast<double>(k)) / static_cast<double>(n_theta);
                double dth = theta_u - perim_theta[k];
                while (dth > kPi)  dth -= kTwoPi;
                while (dth < -kPi) dth += kTwoPi;
                const double theta = perim_theta[k] + blend * dth;
                mesh.nodes[baseRingNid(kb, s, k)] = {r * std::cos(theta), r * std::sin(theta), z};
            }
        }
    }

    // Base radial hexes: xi=+r (s->s+1), eta=+theta (k->kn), zeta=+z (kb->kb+1) -> detJ > 0
    for (uint32_t kb = 0u; kb < n_base_z; ++kb) {
        for (uint32_t s = 0u; s < n_rad_total; ++s) {
            for (uint32_t k = 0u; k < n_theta; ++k) {
                const uint32_t kn = (k + 1u) % n_theta;
                HexElement e{};
                e.nodes[0] = baseRingNid(kb,     s,     k);
                e.nodes[1] = baseRingNid(kb,     s + 1, k);
                e.nodes[2] = baseRingNid(kb,     s + 1, kn);
                e.nodes[3] = baseRingNid(kb,     s,     kn);
                e.nodes[4] = baseRingNid(kb + 1, s,     k);
                e.nodes[5] = baseRingNid(kb + 1, s + 1, k);
                e.nodes[6] = baseRingNid(kb + 1, s + 1, kn);
                e.nodes[7] = baseRingNid(kb + 1, s,     kn);
                e.mat = mat;
                mesh.elements.push_back(e);
            }
        }
    }

    // 4. Hollow cylindrical/conical side wall rising from z = t_base (wz=0) to z = H (wz=n_wall_z)
    const uint32_t wall_node_start = static_cast<uint32_t>(mesh.nodes.size());
    mesh.nodes.resize(static_cast<size_t>(wall_node_start) +
                      static_cast<size_t>(n_wall_z) * 2u * n_theta);

    auto wallNid = [&](uint32_t wz, uint32_t t_idx, uint32_t k) -> uint32_t {
        const uint32_t km = k % n_theta;
        if (wz == 0u) {
            // Conforming interface with the top of the outermost base ring!
            return baseRingNid(n_base_z, n_rad_in + t_idx, km);
        }
        return wall_node_start + ((wz - 1u) * 2u + t_idx) * n_theta + km;
    };

    for (uint32_t wz = 1u; wz <= n_wall_z; ++wz) {
        const double frac = static_cast<double>(wz) / static_cast<double>(n_wall_z);
        const double z    = t_base + frac * (H - t_base);
        const double r_in = rInAtZ(z);
        const double r_ou = rOutAtZ(z);
        for (uint32_t k = 0u; k < n_theta; ++k) {
            const double theta = -0.75 * kPi + (kTwoPi * static_cast<double>(k)) / static_cast<double>(n_theta);
            const double ct = std::cos(theta);
            const double st = std::sin(theta);
            mesh.nodes[wallNid(wz, 0u, k)] = {r_in * ct, r_in * st, z};
            mesh.nodes[wallNid(wz, 1u, k)] = {r_ou * ct, r_ou * st, z};
        }
    }

    // Wall hexes: xi=+r (inner->outer), eta=+theta (CCW), zeta=+z (upward) -> detJ > 0
    for (uint32_t wz = 0u; wz < n_wall_z; ++wz) {
        for (uint32_t k = 0u; k < n_theta; ++k) {
            const uint32_t kn = (k + 1u) % n_theta;
            HexElement e{};
            e.nodes[0] = wallNid(wz,     0u, k);
            e.nodes[1] = wallNid(wz,     1u, k);
            e.nodes[2] = wallNid(wz,     1u, kn);
            e.nodes[3] = wallNid(wz,     0u, kn);
            e.nodes[4] = wallNid(wz + 1, 0u, k);
            e.nodes[5] = wallNid(wz + 1, 1u, k);
            e.nodes[6] = wallNid(wz + 1, 1u, kn);
            e.nodes[7] = wallNid(wz + 1, 0u, kn);
            e.mat = mat;
            mesh.elements.push_back(e);
        }
    }

    return mesh;
}

// Perrin, Charnley & DePont (1983) true-harmonic Taylor bell scaled to arbitrary (D, H, t) in mm.
std::vector<ProfileStation> buildScaledPerrinBellProfile(double d_mm, double h_mm, double t_mm) {
    struct Ctrl {
        double r_mid;
        double z_mid;
        double thick;
    };
    // Reference Perrin Taylor bell: mouth outer D = 702 mm, H = 566 mm, sound-bow peak t = 46.5 mm
    const std::vector<Ctrl> ref_mm = {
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

    const double sr = std::max(0.05, d_mm / 702.0);
    const double sz = std::max(0.05, h_mm / 566.0);
    const double st = std::max(0.02, t_mm / 46.5);

    std::vector<Ctrl> scaled(ref_mm.size());
    for (size_t i = 0u; i < ref_mm.size(); ++i) {
        scaled[i].r_mid = ref_mm[i].r_mid * sr;
        scaled[i].z_mid = ref_mm[i].z_mid * sz;
        scaled[i].thick = std::min(ref_mm[i].thick * st, 0.70 * scaled[i].r_mid);
    }

    const size_t n = scaled.size();
    std::vector<ProfileStation> stations(n);
    for (size_t i = 0u; i < n; ++i) {
        const size_t im = (i > 0u) ? (i - 1u) : i;
        const size_t ip = (i + 1u < n) ? (i + 1u) : i;
        const double dr = scaled[ip].r_mid - scaled[im].r_mid;
        const double dz = scaled[ip].z_mid - scaled[im].z_mid;
        const double len = std::max(1.0e-9, std::hypot(dr, dz));
        double nr = dz / len;
        double nz = -dr / len;
        if (i == 0u) {
            nr = 1.0;
            nz = 0.0;
        } else if (i + 1u == n) {
            nr = 0.0;
            nz = 1.0;
        }
        const double ht = 0.5 * scaled[i].thick;
        stations[i].r_in  = std::max(0.002, (scaled[i].r_mid - ht * nr) * 1.0e-3);
        stations[i].z_in  = (scaled[i].z_mid - ht * nz) * 1.0e-3;
        stations[i].r_out = (scaled[i].r_mid + ht * nr) * 1.0e-3;
        stations[i].z_out = (scaled[i].z_mid + ht * nz) * 1.0e-3;
    }
    return stations;
}

bool parseProfileString(const std::string& raw,
                        double default_t_mm,
                        std::vector<ProfilePointMm>& out_pts) {
    out_pts.clear();
    std::istringstream ss(raw);
    std::string token;
    while (std::getline(ss, token, ',')) {
        token = trimCopy(token);
        if (token.empty()) continue;
        std::vector<std::string> parts;
        std::istringstream ps(token);
        std::string item;
        while (std::getline(ps, item, ':')) {
            parts.push_back(trimCopy(item));
        }
        if (parts.size() < 2u || parts.size() > 3u) return false;
        char* e0 = nullptr;
        char* e1 = nullptr;
        char* e2 = nullptr;
        const double z = std::strtod(parts[0].c_str(), &e0);
        const double r = std::strtod(parts[1].c_str(), &e1);
        double t = default_t_mm;
        if (parts.size() == 3u && !parts[2].empty()) {
            t = std::strtod(parts[2].c_str(), &e2);
            if (e2 == parts[2].c_str() || !std::isfinite(t) || t <= 0.0) return false;
        }
        if (e0 == parts[0].c_str() || e1 == parts[1].c_str() ||
            !std::isfinite(z) || !std::isfinite(r) || r <= 0.0) {
            return false;
        }
        out_pts.push_back({z, r, t});
    }
    if (out_pts.size() < 2u) return false;
    std::sort(out_pts.begin(), out_pts.end(), [](const ProfilePointMm& a, const ProfilePointMm& b) {
        return a.z_mm < b.z_mm;
    });
    // Ensure strictly ascending heights
    for (size_t i = 1u; i < out_pts.size(); ++i) {
        if (out_pts[i].z_mm <= out_pts[i - 1u].z_mm + 1.0e-4) {
            return false;
        }
    }
    return true;
}

// Pure-hex 3D axisymmetric vessel from an arbitrary photo-traced piecewise-linear profile
// (z_mm, r_out_mm, t_mm). When tb_mm > 0 (or auto-closed via tb_mm < 0), constructs a
// conforming O-grid solid bottom disk at z0 seamlessly connected to the curved wall.
// When tb_mm == 0, constructs an open-bottom revolved shell via HexMesh::makeRevolvedShell.
HexMesh buildProfileMesh(const std::vector<ProfilePointMm>& pts_mm,
                         double tb_mm,
                         const HexMaterial& mat,
                         uint32_t n_theta = 32u) {
    HexMesh mesh;
    if (pts_mm.size() < 2u) return mesh;
    if ((n_theta % 4u) != 0u || n_theta < 16u) n_theta = 32u;

    const double z0_m   = pts_mm.front().z_mm * 1.0e-3;
    const double z1_m   = pts_mm.back().z_mm * 1.0e-3;
    const double H_m    = z1_m - z0_m;
    if (H_m < 0.004) return mesh;

    auto sampleRT = [&](double z_m, double& out_r_m, double& out_t_m) {
        const double z_mm = z_m * 1.0e3;
        if (z_mm <= pts_mm.front().z_mm) {
            out_r_m = pts_mm.front().r_mm * 1.0e-3;
            out_t_m = pts_mm.front().t_mm * 1.0e-3;
            return;
        }
        if (z_mm >= pts_mm.back().z_mm) {
            out_r_m = pts_mm.back().r_mm * 1.0e-3;
            out_t_m = pts_mm.back().t_mm * 1.0e-3;
            return;
        }
        for (size_t i = 0u; i + 1u < pts_mm.size(); ++i) {
            if (z_mm <= pts_mm[i + 1u].z_mm) {
                const double span = std::max(1.0e-6, pts_mm[i + 1u].z_mm - pts_mm[i].z_mm);
                const double u = std::clamp((z_mm - pts_mm[i].z_mm) / span, 0.0, 1.0);
                out_r_m = (pts_mm[i].r_mm + u * (pts_mm[i + 1u].r_mm - pts_mm[i].r_mm)) * 1.0e-3;
                out_t_m = (pts_mm[i].t_mm + u * (pts_mm[i + 1u].t_mm - pts_mm[i].t_mm)) * 1.0e-3;
                return;
            }
        }
        out_r_m = pts_mm.back().r_mm * 1.0e-3;
        out_t_m = pts_mm.back().t_mm * 1.0e-3;
    };

    auto buildWallStations = [&](double z_start_m) -> std::vector<ProfileStation> {
        std::vector<double> zs;
        zs.push_back(z_start_m);
        const double max_seg = std::max(0.002, (z1_m - z_start_m) / 12.0);
        for (const auto& p : pts_mm) {
            const double zp = p.z_mm * 1.0e-3;
            if (zp <= z_start_m + 1.0e-5) continue;
            const double prev_z = zs.back();
            const uint32_t sub = std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil((zp - prev_z) / max_seg)));
            for (uint32_t s = 1u; s <= sub; ++s) {
                zs.push_back(prev_z + (zp - prev_z) * (static_cast<double>(s) / static_cast<double>(sub)));
            }
        }
        if (zs.size() < 2u) zs.push_back(z1_m);

        const size_t ns = zs.size();
        std::vector<double> r_out(ns, 0.0), t_val(ns, 0.0);
        for (size_t i = 0u; i < ns; ++i) {
            sampleRT(zs[i], r_out[i], t_val[i]);
            r_out[i] = std::max(0.003, r_out[i]);
            t_val[i] = std::clamp(t_val[i], 0.0004, 0.70 * r_out[i]);
        }

        std::vector<ProfileStation> st(ns);
        for (size_t i = 0u; i < ns; ++i) {
            const size_t im = (i > 0u) ? (i - 1u) : i;
            const size_t ip = (i + 1u < ns) ? (i + 1u) : i;
            const double dr = r_out[ip] - r_out[im];
            const double dz = zs[ip] - zs[im];
            const double len = std::max(1.0e-9, std::hypot(dr, dz));
            double nr = dz / len;
            double nz = -dr / len;
            if (i == 0u || i + 1u == ns) {
                nr = 1.0;
                nz = 0.0;
            }
            // Gently bound axial offset so strongly flared wine-glass bowls never invert z_in
            const double rin_raw = r_out[i] - t_val[i] * std::max(0.45, nr);
            const double zin_raw = zs[i] - 0.5 * t_val[i] * std::clamp(nz, -0.65, 0.65);
            st[i].r_out = r_out[i];
            st[i].z_out = zs[i];
            st[i].r_in  = std::clamp(rin_raw, 0.25 * r_out[i], r_out[i] - 0.0003);
            st[i].z_in  = (i == 0u || i + 1u == ns) ? zs[i] : zin_raw;
            if (i > 0u) {
                const double min_zin = st[i - 1u].z_in + 0.15 * (zs[i] - zs[i - 1u]);
                st[i].z_in = std::max(st[i].z_in, min_zin);
            }
        }
        return st;
    };

    const bool closed_bottom = (tb_mm != 0.0);
    if (!closed_bottom) {
        const auto stations = buildWallStations(z0_m);
        return HexMesh::makeRevolvedShell(stations, n_theta, 1u, mat);
    }

    const double tb_eff_mm = (tb_mm > 0.0) ? tb_mm : std::max(pts_mm.front().t_mm, 2.5);
    const double tb_m = std::clamp(tb_eff_mm * 1.0e-3, 0.001, 0.40 * H_m);
    const double z_base_top = z0_m + tb_m;

    const auto wall_st = buildWallStations(z_base_top);
    if (wall_st.size() < 2u) return mesh;

    double r_bot0_out = 0.0, t_bot0 = 0.0;
    sampleRT(z0_m, r_bot0_out, t_bot0);
    r_bot0_out = std::max(0.003, r_bot0_out);
    t_bot0     = std::clamp(t_bot0, 0.0004, 0.70 * r_bot0_out);
    const double r_bot0_in  = std::max(0.25 * r_bot0_out, r_bot0_out - t_bot0);
    const double r_top_out  = wall_st[0].r_out;
    const double r_top_in   = wall_st[0].r_in;

    const uint32_t m            = n_theta / 4u;
    const uint32_t n_rad_in     = 2u;
    const uint32_t n_base_z     = 1u;
    const uint32_t nz_base      = n_base_z + 1u;
    const double   r_ogrid_frac = 0.52;

    // 1. Central O-grid nodes in solid bottom base
    const uint32_t patch_stride = (m + 1u) * (m + 1u);
    mesh.nodes.resize(static_cast<size_t>(nz_base) * patch_stride);
    auto patchNid = [&](uint32_t kb, uint32_t i, uint32_t j) -> uint32_t {
        return kb * patch_stride + j * (m + 1u) + i;
    };

    for (uint32_t kb = 0u; kb < nz_base; ++kb) {
        const double z    = (kb == 0u) ? z0_m : z_base_top;
        const double r_in = (kb == 0u) ? r_bot0_in : r_top_in;
        const double r_og = r_ogrid_frac * r_in;
        for (uint32_t j = 0u; j <= m; ++j) {
            const double v = -1.0 + 2.0 * static_cast<double>(j) / static_cast<double>(m);
            for (uint32_t i = 0u; i <= m; ++i) {
                const double u = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(m);
                const double du = u * std::sqrt(std::max(0.0, 1.0 - 0.5 * v * v));
                const double dv = v * std::sqrt(std::max(0.0, 1.0 - 0.5 * u * u));
                mesh.nodes[patchNid(kb, i, j)] = {r_og * du, r_og * dv, z};
            }
        }
    }

    for (uint32_t kb = 0u; kb < n_base_z; ++kb) {
        for (uint32_t j = 0u; j < m; ++j) {
            for (uint32_t i = 0u; i < m; ++i) {
                HexElement e{};
                e.nodes[0] = patchNid(kb,     i,     j);
                e.nodes[1] = patchNid(kb,     i + 1, j);
                e.nodes[2] = patchNid(kb,     i + 1, j + 1);
                e.nodes[3] = patchNid(kb,     i,     j + 1);
                e.nodes[4] = patchNid(kb + 1, i,     j);
                e.nodes[5] = patchNid(kb + 1, i + 1, j);
                e.nodes[6] = patchNid(kb + 1, i + 1, j + 1);
                e.nodes[7] = patchNid(kb + 1, i,     j + 1);
                e.mat = mat;
                mesh.elements.push_back(e);
            }
        }
    }

    // 2. O-grid CCW perimeter
    std::vector<std::pair<uint32_t, uint32_t>> perim_ij;
    perim_ij.reserve(n_theta);
    for (uint32_t i = 0u; i < m; ++i) perim_ij.push_back({i, 0u});
    for (uint32_t j = 0u; j < m; ++j) perim_ij.push_back({m, j});
    for (uint32_t i = m; i > 0u; --i) perim_ij.push_back({i, m});
    for (uint32_t j = m; j > 0u; --j) perim_ij.push_back({0u, j});

    std::vector<double> perim_theta(n_theta, 0.0);
    for (uint32_t k = 0u; k < n_theta; ++k) {
        const auto [pi, pj] = perim_ij[k];
        const Vec3d& p = mesh.nodes[patchNid(0u, pi, pj)];
        perim_theta[k] = std::atan2(p.y, p.x);
    }

    // 3. Base radial rings transitioning from O-grid -> r_in -> r_out
    const uint32_t n_rad_total = n_rad_in + 1u;
    const uint32_t base_ring_start = static_cast<uint32_t>(mesh.nodes.size());
    mesh.nodes.resize(static_cast<size_t>(base_ring_start) +
                      static_cast<size_t>(nz_base) * n_rad_total * n_theta);

    auto baseRingNid = [&](uint32_t kb, uint32_t s, uint32_t k) -> uint32_t {
        const uint32_t km = k % n_theta;
        if (s == 0u) {
            const auto [pi, pj] = perim_ij[km];
            return patchNid(kb, pi, pj);
        }
        return base_ring_start + (kb * n_rad_total + (s - 1u)) * n_theta + km;
    };

    for (uint32_t kb = 0u; kb < nz_base; ++kb) {
        const double z    = (kb == 0u) ? z0_m : z_base_top;
        const double r_in = (kb == 0u) ? r_bot0_in : r_top_in;
        const double r_ou = (kb == 0u) ? r_bot0_out : r_top_out;
        const double r_og = r_ogrid_frac * r_in;

        for (uint32_t s = 1u; s <= n_rad_total; ++s) {
            const double r = (s <= n_rad_in)
                ? (r_og + (r_in - r_og) * (static_cast<double>(s) / static_cast<double>(n_rad_in)))
                : r_ou;
            const double blend = std::min(1.0, static_cast<double>(s) / static_cast<double>(n_rad_in));
            for (uint32_t k = 0u; k < n_theta; ++k) {
                const double theta_u = -0.75 * kPi + (kTwoPi * static_cast<double>(k)) / static_cast<double>(n_theta);
                double dth = theta_u - perim_theta[k];
                while (dth > kPi)  dth -= kTwoPi;
                while (dth < -kPi) dth += kTwoPi;
                const double theta = perim_theta[k] + blend * dth;
                mesh.nodes[baseRingNid(kb, s, k)] = {r * std::cos(theta), r * std::sin(theta), z};
            }
        }
    }

    for (uint32_t kb = 0u; kb < n_base_z; ++kb) {
        for (uint32_t s = 0u; s < n_rad_total; ++s) {
            for (uint32_t k = 0u; k < n_theta; ++k) {
                const uint32_t kn = (k + 1u) % n_theta;
                HexElement e{};
                e.nodes[0] = baseRingNid(kb,     s,     k);
                e.nodes[1] = baseRingNid(kb,     s + 1, k);
                e.nodes[2] = baseRingNid(kb,     s + 1, kn);
                e.nodes[3] = baseRingNid(kb,     s,     kn);
                e.nodes[4] = baseRingNid(kb + 1, s,     k);
                e.nodes[5] = baseRingNid(kb + 1, s + 1, k);
                e.nodes[6] = baseRingNid(kb + 1, s + 1, kn);
                e.nodes[7] = baseRingNid(kb + 1, s,     kn);
                e.mat = mat;
                mesh.elements.push_back(e);
            }
        }
    }

    // 4. Curved revolved wall rising seamlessly from wall_st[0] (top of outer base ring) to rim
    const uint32_t n_wall_seg = static_cast<uint32_t>(wall_st.size() - 1u);
    const uint32_t wall_node_start = static_cast<uint32_t>(mesh.nodes.size());
    mesh.nodes.resize(static_cast<size_t>(wall_node_start) +
                      static_cast<size_t>(n_wall_seg) * 2u * n_theta);

    auto wallNid = [&](uint32_t wz, uint32_t t_idx, uint32_t k) -> uint32_t {
        const uint32_t km = k % n_theta;
        if (wz == 0u) {
            return baseRingNid(n_base_z, n_rad_in + t_idx, km);
        }
        return wall_node_start + ((wz - 1u) * 2u + t_idx) * n_theta + km;
    };

    for (uint32_t wz = 1u; wz <= n_wall_seg; ++wz) {
        const auto& st = wall_st[wz];
        for (uint32_t k = 0u; k < n_theta; ++k) {
            const double theta = -0.75 * kPi + (kTwoPi * static_cast<double>(k)) / static_cast<double>(n_theta);
            const double ct = std::cos(theta);
            const double st_s = std::sin(theta);
            mesh.nodes[wallNid(wz, 0u, k)] = {st.r_in  * ct, st.r_in  * st_s, st.z_in};
            mesh.nodes[wallNid(wz, 1u, k)] = {st.r_out * ct, st.r_out * st_s, st.z_out};
        }
    }

    for (uint32_t wz = 0u; wz < n_wall_seg; ++wz) {
        for (uint32_t k = 0u; k < n_theta; ++k) {
            const uint32_t kn = (k + 1u) % n_theta;
            HexElement e{};
            e.nodes[0] = wallNid(wz,     0u, k);
            e.nodes[1] = wallNid(wz,     1u, k);
            e.nodes[2] = wallNid(wz,     1u, kn);
            e.nodes[3] = wallNid(wz,     0u, kn);
            e.nodes[4] = wallNid(wz + 1, 0u, k);
            e.nodes[5] = wallNid(wz + 1, 1u, k);
            e.nodes[6] = wallNid(wz + 1, 1u, kn);
            e.nodes[7] = wallNid(wz + 1, 0u, kn);
            e.mat = mat;
            mesh.elements.push_back(e);
        }
    }

    return mesh;
}

BuiltObject buildPhysicalObject(const ObjectSpec& spec) {
    BuiltObject obj{};
    const HexMaterial mat = makeHexMaterial(spec.mat);

    switch (spec.shape) {
        case ShapeKind::Glass: {
            obj.mesh = buildGlassMesh(spec.glass_d_mm, spec.glass_h_mm,
                                      spec.glass_t_mm, spec.glass_tb_mm,
                                      spec.glass_taper, mat, 32u, 10u);
            const double R_rim = 0.5 * spec.glass_d_mm * 1.0e-3;
            const double H     = spec.glass_h_mm * 1.0e-3;
            // Strike radially near the upper rim at an off-axis angle so both doublet phases excite cleanly
            const double ang = 0.35;
            obj.hit_pos      = {R_rim * std::cos(ang), R_rim * std::sin(ang), 0.92 * H};
            obj.hit_normal   = {std::cos(ang), std::sin(ang), 0.0};
            obj.rim_z_min    = 0.80 * H;
            obj.rim_z_max    = H + 0.002;
            obj.axisymmetric = true;
            break;
        }
        case ShapeKind::Bar: {
            const double L = std::max(0.020, spec.bar_l_mm * 1.0e-3);
            const double W = std::max(0.003, spec.bar_w_mm * 1.0e-3);
            const double t = std::max(0.0004, spec.bar_t_mm * 1.0e-3);
            obj.mesh = HexMesh::makeBox(L, W, t, 32u, 4u, 1u, mat);
            // Strike near end-edge off-center so both bending and torsion modes excite naturally
            obj.hit_pos      = {0.06 * L, 0.25 * W, t};
            obj.hit_normal   = {0.0, 0.0, 1.0};
            obj.axisymmetric = false;
            break;
        }
        case ShapeKind::Bowl: {
            const double R = std::max(0.015, spec.bowl_r_mm * 1.0e-3);
            const double H = std::max(0.010, spec.bowl_h_mm * 1.0e-3);
            const double t = std::clamp(spec.bowl_t_mm * 1.0e-3, 0.0005, 0.25 * R);
            if (spec.bowl_style == BowlStyle::Cylindrical) {
                const uint32_t n_merid = 6u;
                std::vector<ProfileStation> stations(n_merid + 1u);
                for (uint32_t s = 0u; s <= n_merid; ++s) {
                    const double z = H * static_cast<double>(s) / static_cast<double>(n_merid);
                    stations[s] = {R - 0.5 * t, z, R + 0.5 * t, z};
                }
                obj.mesh = HexMesh::makeRevolvedShell(stations, 36u, 1u, mat);
                obj.hit_pos    = {(R + 0.5 * t) * std::cos(0.3), (R + 0.5 * t) * std::sin(0.3), 0.95 * H};
                obj.hit_normal = {std::cos(0.3), std::sin(0.3), 0.0};
                obj.rim_z_min  = 0.70 * H;
                obj.rim_z_max  = H + 0.002;
            } else {
                // Spherical-cap bowl matching mouth radius R and depth H:
                // R_sph = (R^2 + H^2) / (2 * H) for H <= R; cap at hemisphere if H >= R
                const double H_cap = std::min(H, R);
                const double R_sph = (R * R + H_cap * H_cap) / (2.0 * H_cap);
                const double cos_phi = std::clamp((R_sph - H_cap) / R_sph, 0.0, 0.95);
                const double phi_max = std::acos(cos_phi);
                obj.mesh = HexMesh::makeSphericalBowl(R_sph, t, phi_max, 32u, 8u, 1u, mat);
                double z_max = 0.0;
                for (const auto& p : obj.mesh.nodes) z_max = std::max(z_max, p.z);
                obj.hit_pos    = {R * std::cos(0.3), R * std::sin(0.3), 0.94 * z_max};
                obj.hit_normal = {std::cos(0.3), std::sin(0.3), 0.0};
                obj.rim_z_min  = 0.75 * z_max;
                obj.rim_z_max  = z_max + 0.002;
            }
            obj.axisymmetric = true;
            break;
        }
        case ShapeKind::Bell: {
            const auto stations = buildScaledPerrinBellProfile(spec.bell_d_mm, spec.bell_h_mm, spec.bell_t_mm);
            obj.mesh = HexMesh::makeRevolvedShell(stations, 36u, 1u, mat);
            const double r_sb = stations[2].r_out;
            const double z_sb = stations[2].z_out;
            obj.hit_pos      = {r_sb * std::cos(0.3), r_sb * std::sin(0.3), z_sb};
            obj.hit_normal   = {std::cos(0.3), std::sin(0.3), 0.0};
            obj.rim_z_min    = 0.0;
            obj.rim_z_max    = 0.25 * (spec.bell_h_mm * 1.0e-3);
            obj.axisymmetric = true;
            break;
        }
        case ShapeKind::Profile: {
            obj.mesh = buildProfileMesh(spec.profile_pts, spec.profile_tb_mm, mat, 32u);
            if (!spec.profile_pts.empty()) {
                const double z0 = spec.profile_pts.front().z_mm * 1.0e-3;
                const double z1 = spec.profile_pts.back().z_mm * 1.0e-3;
                const double r_rim = spec.profile_pts.back().r_mm * 1.0e-3;
                const double ang = 0.35;
                obj.hit_pos    = {r_rim * std::cos(ang), r_rim * std::sin(ang), z0 + 0.92 * (z1 - z0)};
                obj.hit_normal = {std::cos(ang), std::sin(ang), 0.0};
                obj.rim_z_min  = z0 + 0.80 * (z1 - z0);
                obj.rim_z_max  = z1 + 0.002;
            }
            obj.axisymmetric = true;
            break;
        }
    }
    return obj;
}

// ============================================================================
// 2. Mode Classification & Axisymmetric Line Grouping
// ============================================================================

int classifyCircumferentialM(const HexMesh& mesh,
                             const ModalMode& mode,
                             double z_min,
                             double z_max,
                             double& out_dominance) {
    double cos_sum[7] = {};
    double sin_sum[7] = {};
    double total_r2 = 0.0;
    for (uint32_t i = 0u; i < mesh.numNodes(); ++i) {
        const Vec3d& p = mesh.nodes[i];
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

struct PredictedPartial {
    uint32_t    fem_index    = 0u;
    uint32_t    multiplicity = 1u;
    double      freq_hz      = 0.0;
    double      q_inv        = 0.0;
    double      t60_s        = 0.0;
    double      rel_amp      = 0.0;
    int         circ_m       = -1;
    std::string label;
};

std::vector<PredictedPartial> summarizePredictedPartials(const BuiltObject& obj,
                                                         const ModalResult& modal,
                                                         const std::vector<double>& hit_amps) {
    std::vector<PredictedPartial> lines;
    double max_amp = 1.0e-12;
    for (double a : hit_amps) max_amp = std::max(max_amp, a);

    for (size_t i = 0u; i < modal.modes.size(); ++i) {
        const auto& md = modal.modes[i];
        if (!std::isfinite(md.freq_hz) || md.freq_hz <= 5.0) continue;
        const double amp = (i < hit_amps.size()) ? hit_amps[i] : 0.0;

        if (obj.axisymmetric && !lines.empty() &&
            std::abs(centsDiffLocal(lines.back().freq_hz, md.freq_hz)) <= 3.0) {
            auto& ln = lines.back();
            const double w = static_cast<double>(ln.multiplicity);
            ln.freq_hz = (ln.freq_hz * w + md.freq_hz) / (w + 1.0);
            ln.q_inv   = (ln.q_inv * w + 2.0 * md.zeta) / (w + 1.0);
            ln.rel_amp = std::hypot(ln.rel_amp, amp / max_amp);
            ++ln.multiplicity;
        } else {
            PredictedPartial p{};
            p.fem_index    = static_cast<uint32_t>(i);
            p.multiplicity = 1u;
            p.freq_hz      = md.freq_hz;
            p.q_inv        = 2.0 * md.zeta;
            p.rel_amp      = amp / max_amp;
            if (obj.axisymmetric) {
                double dom = 0.0;
                p.circ_m = classifyCircumferentialM(obj.mesh, md, obj.rim_z_min, obj.rim_z_max, dom);
                p.label = "m=" + std::to_string(p.circ_m);
            } else {
                p.label = "Mode " + std::to_string(lines.size() + 1u);
            }
            lines.push_back(p);
        }
    }

    double max_line_amp = 1.0e-12;
    for (const auto& p : lines) max_line_amp = std::max(max_line_amp, p.rel_amp);
    for (auto& p : lines) {
        p.rel_amp /= max_line_amp;
        const double sigma = kPi * p.freq_hz * std::max(1.0e-9, p.q_inv);
        p.t60_s = std::log(1000.0) / sigma;
    }
    return lines;
}

std::vector<double> computeObjectHitAmps(const BuiltObject& obj, const ModalResult& modal) {
    std::vector<double> amps(modal.modes.size(), 0.0);
    for (size_t k = 0u; k < modal.modes.size(); ++k) {
        amps[k] = computeHitAmplitude(obj.mesh, modal.modes[k], obj.hit_pos, obj.hit_normal);
    }
    // For axisymmetric bodies, ensure degenerate doublet partners get balanced phase energy
    // (simulating real room radiation from a physical rim tap).
    if (obj.axisymmetric) {
        for (size_t k = 0u; k + 1u < modal.modes.size(); ++k) {
            if (std::abs(centsDiffLocal(modal.modes[k].freq_hz, modal.modes[k + 1u].freq_hz)) <= 3.0) {
                const double combined = std::hypot(amps[k], amps[k + 1u]);
                amps[k]      = combined * 0.75;
                amps[k + 1u] = combined * 0.66;
                ++k;
            }
        }
    }
    return amps;
}

// ============================================================================
// 3. Offline & Real-Time Audio Synthesis (Windows waveOut + WAV export)
// ============================================================================

AudioBuffer synthesizeSimulatedStrike(const ModalResult& modal,
                                      const std::vector<double>& hit_amps,
                                      double duration_sec = 2.5,
                                      uint32_t sample_rate = kDefaultSampleRate) {
    ModalAudioEngine engine(sample_rate);
    StrikeParams sp{};
    sp.gain              = 0.72f;
    sp.mallet_hardness   = 0.88f;
    sp.normalize_amps    = true;
    sp.replace_bank      = true;
    sp.impact_click_gain = 0.08f;
    sp.impact_bright_hz  = 5200.0f;
    sp.impact_decay_ms   = 0.6f;

    engine.strike(modal, hit_amps, sp);

    const size_t n_frames = static_cast<size_t>(std::llround(std::max(0.5, duration_sec) * sample_rate));
    AudioBuffer buf{};
    buf.sample_rate  = sample_rate;
    buf.num_channels = 1u;
    buf.samples.resize(n_frames, 0.0f);
    engine.renderSamples(buf.samples.data(), n_frames);
    return buf;
}

bool playSimulatedSoundRealtime(const ModalResult& modal,
                                const std::vector<double>& hit_amps,
                                double play_sec = 2.2) {
    ModalAudioEngine engine(kDefaultSampleRate);
    if (!engine.startRealtime()) {
        return false;
    }
    StrikeParams sp{};
    sp.gain              = 0.75f;
    sp.mallet_hardness   = 0.88f;
    sp.normalize_amps    = true;
    sp.replace_bank      = true;
    sp.impact_click_gain = 0.10f;
    sp.impact_bright_hz  = 5200.0f;
    sp.impact_decay_ms   = 0.6f;

    engine.strike(modal, hit_amps, sp);
    const auto ms = static_cast<int>(std::llround(std::clamp(play_sec, 0.5, 6.0) * 1000.0));
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    engine.stopRealtime();
    return true;
}

// ============================================================================
// 4. Spectrum Curve Extraction + Base64 WAV Encoding for Standalone HTML Report
// ============================================================================

void fftRadix2Local(std::vector<double>& re, std::vector<double>& im) {
    const size_t n = re.size();
    for (size_t i = 1u, j = 0u; i < n; ++i) {
        size_t bit = n >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (size_t len = 2u; len <= n; len <<= 1u) {
        const double ang = -kTwoPi / static_cast<double>(len);
        const double wlen_re = std::cos(ang);
        const double wlen_im = std::sin(ang);
        for (size_t i = 0u; i < n; i += len) {
            double w_re = 1.0, w_im = 0.0;
            const size_t half = len >> 1u;
            for (size_t j = 0u; j < half; ++j) {
                const double u_re = re[i + j];
                const double u_im = im[i + j];
                const double v_re = re[i + j + half] * w_re - im[i + j + half] * w_im;
                const double v_im = re[i + j + half] * w_im + im[i + j + half] * w_re;
                re[i + j]        = u_re + v_re;
                im[i + j]        = u_im + v_im;
                re[i + j + half] = u_re - v_re;
                im[i + j + half] = u_im - v_im;
                const double nr = w_re * wlen_re - w_im * wlen_im;
                const double ni = w_re * wlen_im + w_im * wlen_re;
                w_re = nr;
                w_im = ni;
            }
        }
    }
}

struct SpectrumCurve {
    std::vector<double> freq_hz;
    std::vector<double> mag_db;
    double f_max_hz = 6000.0;
};

SpectrumCurve computePlotSpectrum(const AudioBuffer& audio,
                                  double onset_time_s,
                                  double f_max_hz,
                                  size_t target_points = 900u) {
    SpectrumCurve curve{};
    curve.f_max_hz = f_max_hz;
    if (audio.samples.empty() || audio.sample_rate < 4000u) return curve;

    const double fs = static_cast<double>(audio.sample_rate);
    const size_t start_idx = std::min(
        audio.samples.size() > 1024u ? audio.samples.size() - 1024u : 0u,
        static_cast<size_t>(std::max(0.0, onset_time_s + 0.015) * fs));

    constexpr uint32_t kFftN = 65536u;
    const size_t active_n = std::min<size_t>(kFftN, audio.samples.size() - start_idx);
    if (active_n < 512u) return curve;

    std::vector<double> re(kFftN, 0.0), im(kFftN, 0.0);
    const double inv_am1 = 1.0 / static_cast<double>(active_n - 1u);
    for (size_t i = 0u; i < active_n; ++i) {
        const double hann = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) * inv_am1));
        const float s = audio.samples[start_idx + i];
        re[i] = (std::isfinite(s) ? static_cast<double>(s) : 0.0) * hann;
    }
    fftRadix2Local(re, im);

    const double bin_hz = fs / static_cast<double>(kFftN);
    const size_t max_bin = std::min<size_t>(kFftN / 2u, static_cast<size_t>(std::ceil(f_max_hz / bin_hz)));
    if (max_bin < 8u) return curve;

    double peak_mag = 1.0e-12;
    std::vector<double> mags(max_bin + 1u, 0.0);
    for (size_t k = 0u; k <= max_bin; ++k) {
        mags[k] = std::hypot(re[k], im[k]);
        peak_mag = std::max(peak_mag, mags[k]);
    }

    // Peak-preserving downsampling into `target_points` frequency buckets so narrow
    // high-Q resonances are never averaged away in the chart.
    const size_t n_pts = std::min(target_points, max_bin);
    curve.freq_hz.reserve(n_pts);
    curve.mag_db.reserve(n_pts);

    for (size_t p = 0u; p < n_pts; ++p) {
        const size_t b0 = (p * max_bin) / n_pts;
        const size_t b1 = std::max(b0 + 1u, ((p + 1u) * max_bin) / n_pts);
        size_t best_b = b0;
        double best_m = -1.0;
        for (size_t b = b0; b < b1 && b <= max_bin; ++b) {
            if (mags[b] > best_m) {
                best_m = mags[b];
                best_b = b;
            }
        }
        const double db = 20.0 * std::log10(std::max(best_m / peak_mag, 1.0e-5));
        curve.freq_hz.push_back(static_cast<double>(best_b) * bin_hz);
        curve.mag_db.push_back(std::max(-95.0, db));
    }
    return curve;
}

std::string base64Encode(const std::vector<uint8_t>& bytes) {
    static constexpr char kTbl[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2u) / 3u) * 4u);
    size_t i = 0u;
    while (i + 3u <= bytes.size()) {
        const uint32_t v = (static_cast<uint32_t>(bytes[i]) << 16u) |
                           (static_cast<uint32_t>(bytes[i + 1u]) << 8u) |
                           static_cast<uint32_t>(bytes[i + 2u]);
        out.push_back(kTbl[(v >> 18u) & 63u]);
        out.push_back(kTbl[(v >> 12u) & 63u]);
        out.push_back(kTbl[(v >> 6u) & 63u]);
        out.push_back(kTbl[v & 63u]);
        i += 3u;
    }
    if (i < bytes.size()) {
        const uint32_t b0 = bytes[i];
        const uint32_t b1 = (i + 1u < bytes.size()) ? bytes[i + 1u] : 0u;
        const uint32_t v  = (b0 << 16u) | (b1 << 8u);
        out.push_back(kTbl[(v >> 18u) & 63u]);
        out.push_back(kTbl[(v >> 12u) & 63u]);
        out.push_back((i + 1u < bytes.size()) ? kTbl[(v >> 6u) & 63u] : '=');
        out.push_back('=');
    }
    return out;
}

std::string encodeCompactWavBase64(const AudioBuffer& audio, double max_sec = 2.5) {
    if (audio.samples.empty() || audio.sample_rate < 4000u) return {};
    // Downsample by 2x if >= 44.1 kHz (24 kHz mono 16-bit is crisp up to 12 kHz and stays compact)
    const uint32_t stride = (audio.sample_rate >= 44100u) ? 2u : 1u;
    const uint32_t out_sr = audio.sample_rate / stride;
    const size_t max_in = static_cast<size_t>(std::llround(max_sec * static_cast<double>(audio.sample_rate)));
    const size_t usable_in = std::min(audio.samples.size(), max_in);
    const size_t n_out = usable_in / stride;
    if (n_out < 64u) return {};

    float peak = 1.0e-6f;
    for (size_t i = 0u; i < usable_in; ++i) {
        if (std::isfinite(audio.samples[i])) peak = std::max(peak, std::abs(audio.samples[i]));
    }
    const float norm = (peak > 1.0e-4f) ? (0.90f / peak) : 1.0f;

    const uint32_t data_bytes = static_cast<uint32_t>(n_out * 2u);
    std::vector<uint8_t> wav(44u + data_bytes, 0u);
    auto putU16 = [&](size_t off, uint16_t v) {
        wav[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        wav[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    };
    auto putU32 = [&](size_t off, uint32_t v) {
        wav[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        wav[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        wav[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        wav[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };

    wav[0] = 'R'; wav[1] = 'I'; wav[2] = 'F'; wav[3] = 'F';
    putU32(4u, 36u + data_bytes);
    wav[8] = 'W'; wav[9] = 'A'; wav[10] = 'V'; wav[11] = 'E';
    wav[12] = 'f'; wav[13] = 'm'; wav[14] = 't'; wav[15] = ' ';
    putU32(16u, 16u);
    putU16(20u, 1u);
    putU16(22u, 1u);
    putU32(24u, out_sr);
    putU32(28u, out_sr * 2u);
    putU16(32u, 2u);
    putU16(34u, 16u);
    wav[36] = 'd'; wav[37] = 'a'; wav[38] = 't'; wav[39] = 'a';
    putU32(40u, data_bytes);

    for (size_t i = 0u; i < n_out; ++i) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < stride; ++s) {
            const float v = audio.samples[i * stride + s];
            acc += std::isfinite(v) ? v : 0.0f;
        }
        const float val = std::clamp((acc / static_cast<float>(stride)) * norm, -1.0f, 1.0f);
        const int16_t pcm = static_cast<int16_t>(std::llround(val * 32767.0f));
        putU16(44u + 2u * i, static_cast<uint16_t>(pcm));
    }
    return base64Encode(wav);
}

std::string htmlEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (char c : s) {
        switch (c) {
            case '&':  out += "&amp;";  break;
            case '<':  out += "&lt;";   break;
            case '>':  out += "&gt;";   break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;";  break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

// ============================================================================
// 5. Standalone Visual HTML Report Generator (real_vs_sim.html)
// ============================================================================

bool writeComparisonHtmlReport(const std::filesystem::path& out_path,
                               const ObjectSpec& spec,
                               const BuiltObject& obj,
                               const ModalResult& modal,
                               const std::vector<PredictedPartial>& partials,
                               const AudioBuffer* measured_audio,
                               const StrikeAnalysis* analysis,
                               const ModalMatchReport* match,
                               const std::string& source_label) {
    // Choose chart frequency ceiling cleanly covering all predicted & measured partials
    double f_max = 2000.0;
    for (const auto& p : partials) f_max = std::max(f_max, p.freq_hz * 1.18);
    if (analysis && analysis->ok) {
        for (const auto& pk : analysis->peaks) f_max = std::max(f_max, pk.freq_hz * 1.12);
    }
    f_max = std::clamp(std::ceil(f_max / 250.0) * 250.0, 1000.0, 9000.0);

    SpectrumCurve curve{};
    std::string real_wav_b64;
    if (measured_audio && !measured_audio->samples.empty()) {
        const double onset = (analysis && analysis->ok) ? analysis->onset_time_s : 0.0;
        curve = computePlotSpectrum(*measured_audio, onset, f_max, 900u);
        real_wav_b64 = encodeCompactWavBase64(*measured_audio, 2.5);
    }

    const double mass_g = obj.mesh.totalMass() * 1.0e3;
    const bool has_real = (analysis != nullptr && analysis->ok && match != nullptr);

    std::ostringstream html;
    html.imbue(std::locale::classic());

    html << "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
         << "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
         << "<title>Real-World Acoustic Lab — 3D QM6 FEM vs. Measured Spectrum</title>\n"
         << "<style>\n"
         << ":root{--bg:#0b101b;--card:#121a2b;--border:#23314d;--text:#e6edf7;--muted:#8ea3c2;"
         << "--cyan:#38bdf8;--gold:#f59e0b;--green:#34d399;--red:#f87171;--purple:#c084fc;}\n"
         << "*{box-sizing:border-box;}body{margin:0;background:radial-gradient(circle at top,#132038,#080c14 65%);"
         << "color:var(--text);font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;line-height:1.45;}\n"
         << ".wrap{max-width:1180px;margin:0 auto;padding:24px 20px 48px;}\n"
         << "header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:14px;"
         << "border-bottom:1px solid var(--border);padding-bottom:16px;margin-bottom:20px;}\n"
         << "h1{margin:0;font-size:1.55rem;letter-spacing:-0.01em;} .sub{color:var(--muted);font-size:0.92rem;margin-top:4px;}\n"
         << ".pill{display:inline-block;padding:4px 10px;border-radius:999px;font-size:0.78rem;font-weight:600;}\n"
         << ".pill-ok{background:rgba(52,211,153,.15);color:var(--green);border:1px solid rgba(52,211,153,.4);}\n"
         << ".pill-warn{background:rgba(245,158,11,.15);color:var(--gold);border:1px solid rgba(245,158,11,.45);}\n"
         << ".pill-bad{background:rgba(248,113,113,.15);color:var(--red);border:1px solid rgba(248,113,113,.45);}\n"
         << ".kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:20px;}\n"
         << ".card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px;box-shadow:0 8px 28px rgba(0,0,0,.35);}\n"
         << ".kpi-lbl{font-size:0.76rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);}\n"
         << ".kpi-val{font-size:1.45rem;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums;}\n"
         << ".kpi-sub{font-size:0.80rem;color:var(--muted);margin-top:2px;}\n"
         << ".controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:14px;}\n"
         << "button{cursor:pointer;border:1px solid var(--border);background:#1b2842;color:var(--text);"
         << "padding:9px 15px;border-radius:9px;font-weight:600;font-size:0.88rem;transition:all .15s;}\n"
         << "button:hover{background:#253759;border-color:var(--cyan);} button.primary{background:linear-gradient(135deg,#0284c7,#0ea5e9);border-color:#38bdf8;color:#04111d;}\n"
         << "button.gold{background:linear-gradient(135deg,#d97706,#f59e0b);border-color:#fbbf24;color:#1b1002;}\n"
         << ".chart-box{position:relative;margin-bottom:20px;}\n"
         << "canvas{width:100%;height:390px;display:block;border-radius:10px;background:#090e18;border:1px solid var(--border);}\n"
         << ".legend{display:flex;flex-wrap:wrap;gap:16px;font-size:0.82rem;color:var(--muted);margin-top:10px;}\n"
         << ".dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle;}\n"
         << "table{width:100%;border-collapse:collapse;font-size:0.88rem;font-variant-numeric:tabular-nums;}\n"
         << "th,td{padding:9px 10px;text-align:right;border-bottom:1px solid #1d2940;}\n"
         << "th{color:var(--muted);font-weight:600;font-size:0.78rem;text-transform:uppercase;letter-spacing:.05em;}\n"
         << "th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left;}\n"
         << "tr:hover td{background:rgba(56,189,248,.05);}\n"
         << ".badge{display:inline-block;padding:2px 7px;border-radius:6px;font-size:0.78rem;font-weight:700;}\n"
         << ".b-ok{background:rgba(52,211,153,.18);color:var(--green);}\n"
         << ".b-warn{background:rgba(245,158,11,.18);color:var(--gold);}\n"
         << ".b-bad{background:rgba(248,113,113,.18);color:var(--red);}\n"
         << ".b-mut{background:rgba(142,163,194,.14);color:var(--muted);}\n"
         << ".doublet-box{margin-top:16px;padding:12px 14px;border-radius:10px;background:rgba(192,132,252,.10);border:1px solid rgba(192,132,252,.35);}\n"
         << "footer{margin-top:24px;color:var(--muted);font-size:0.78rem;text-align:center;}\n"
         << "</style>\n</head>\n<body>\n<div class=\"wrap\">\n";

    // Header
    html << "<header>\n<div>\n<h1>Real-World Physical Object Acoustic Lab</h1>\n"
         << "<div class=\"sub\">" << htmlEscape(describeObject(spec)) << " &bull; Source: "
         << htmlEscape(source_label) << "</div>\n</div>\n<div>";
    if (has_real) {
        if (match->crack_detected) {
            html << "<span class=\"pill pill-warn\">Asymmetry / Crack Doublet: &Delta;="
                 << formatDouble(match->max_doublet_split_cents, 1) << " ct ("
                 << formatDouble(match->max_doublet_beat_hz, 2) << " Hz beat)</span>";
        } else {
            html << "<span class=\"pill pill-ok\">Intact Symmetry &bull; No Crack Split</span>";
        }
    } else {
        html << "<span class=\"pill pill-ok\">3D QM6/EAS-9 Forward Prediction</span>";
    }
    html << "</div>\n</header>\n";

    // KPI Cards
    html << "<div class=\"kpis\">\n";
    html << "<div class=\"card\"><div class=\"kpi-lbl\">Fundamental 3D QM6</div><div class=\"kpi-val\">"
         << (partials.empty() ? std::string("--") : (formatDouble(partials[0].freq_hz, 1) + " Hz"))
         << "</div><div class=\"kpi-sub\">"
         << (partials.empty() ? std::string("") : htmlEscape(freqToNote(partials[0].freq_hz)))
         << "</div></div>\n";

    html << "<div class=\"card\"><div class=\"kpi-lbl\">3D FEM Model</div><div class=\"kpi-val\">"
         << obj.mesh.numElements() << " hexes</div><div class=\"kpi-sub\">"
         << modal.num_dofs << " DOFs &bull; " << formatDouble(mass_g, 1) << " g &bull; "
         << formatDouble(modal.total_ms, 1) << " ms</div></div>\n";

    if (has_real) {
        html << "<div class=\"card\"><div class=\"kpi-lbl\">Mean |Pitch Error|</div><div class=\"kpi-val\">"
             << formatDouble(match->mean_abs_cent_error, 1) << " ct</div><div class=\"kpi-sub\">"
             << match->fem_lines_matched << " / " << match->fem_lines_total
             << " FEM partials matched</div></div>\n";
        html << "<div class=\"card\"><div class=\"kpi-lbl\">Acoustic Match Score</div><div class=\"kpi-val\">"
             << formatDouble(match->acoustic_match_score, 1) << " / 100</div><div class=\"kpi-sub\">"
             << "Broadband T60 = " << formatDouble(analysis->broadband_t60_s, 2) << " s</div></div>\n";
    } else {
        html << "<div class=\"card\"><div class=\"kpi-lbl\">Material Elasticity</div><div class=\"kpi-val\">"
             << formatDouble(spec.mat.E_pa * 1.0e-9, 1) << " GPa</div><div class=\"kpi-sub\">"
             << "&nu;=" << formatDouble(spec.mat.nu, 2) << " &bull; &rho;="
             << formatDouble(spec.mat.rho, 0) << " kg/m&sup3; &bull; Q&supmin;&sup1;="
             << formatSci(spec.mat.q_inv, 1) << "</div></div>\n";
    }
    html << "</div>\n";

    // Audio A/B Controls + Spectrum Chart
    html << "<div class=\"card chart-box\">\n"
         << "<div class=\"controls\">\n"
         << "<button class=\"gold\" id=\"btnSim\">&#9654; Play 3D QM6 Simulation</button>\n";
    if (!real_wav_b64.empty()) {
        html << "<button class=\"primary\" id=\"btnReal\">&#9654; Play Real Recording</button>\n";
    }
    html << "<button id=\"btnScale\">Toggle Log / Linear Hz</button>\n"
         << "<span id=\"hoverInfo\" style=\"margin-left:auto;color:var(--muted);font-size:0.84rem;font-variant-numeric:tabular-nums;\">"
         << "Hover spectrum to inspect Hz &amp; musical note</span>\n"
         << "</div>\n"
         << "<canvas id=\"specCanvas\" width=\"1120\" height=\"390\"></canvas>\n"
         << "<div class=\"legend\">"
         << "<span><i class=\"dot\" style=\"background:var(--cyan)\"></i>Measured Audio FFT (dB)</span>"
         << "<span><i class=\"dot\" style=\"background:var(--gold)\"></i>3D QM6/EAS-9 Predicted Partials</span>"
         << "<span><i class=\"dot\" style=\"background:var(--green)\"></i>Matched Partial (&lt;15 ct)</span>"
         << "<span><i class=\"dot\" style=\"background:var(--purple)\"></i>Split Doublet / Asymmetry</span>"
         << "</div>\n</div>\n";

    // Side-by-side Table
    html << "<div class=\"card\">\n<h2 style=\"margin:0 0 12px;font-size:1.05rem;\">Mode-by-Mode Acoustic Comparison</h2>\n"
         << "<table>\n<thead><tr>"
         << "<th>Mode</th><th>Note</th><th>3D QM6 Hz</th><th>Measured Hz</th>"
         << "<th>Error (ct)</th><th>Pred Q<sup>-1</sup></th><th>Meas Q<sup>-1</sup></th>"
         << "<th>T60 (s)</th><th>SNR (dB)</th></tr></thead>\n<tbody>\n";

    const size_t n_rows = has_real ? match->modes.size() : partials.size();
    for (size_t i = 0u; i < n_rows; ++i) {
        const double f_fem = has_real ? match->modes[i].fem_freq_hz : partials[i].freq_hz;
        const double q_fem = has_real ? match->modes[i].fem_q_inv   : partials[i].q_inv;
        const uint32_t mult = has_real ? match->modes[i].fem_multiplicity : partials[i].multiplicity;
        const std::string lbl = (i < partials.size() && !partials[i].label.empty())
                                    ? partials[i].label
                                    : ("Mode " + std::to_string(i + 1u));

        html << "<tr><td>" << htmlEscape(lbl) << " <span class=\"badge b-mut\">x" << mult << "</span></td>"
             << "<td>" << htmlEscape(freqToNote(f_fem)) << "</td>"
             << "<td>" << formatDouble(f_fem, 2) << "</td>";

        if (has_real && match->modes[i].matched) {
            const auto& m = match->modes[i];
            const double abs_ct = std::abs(m.cent_error);
            const char* bcls = (abs_ct < 15.0) ? "b-ok" : ((abs_ct < 45.0) ? "b-warn" : "b-bad");
            html << "<td>" << formatDouble(m.measured_freq_hz, 2) << "</td>"
                 << "<td><span class=\"badge " << bcls << "\">"
                 << (m.cent_error >= 0.0 ? "+" : "") << formatDouble(m.cent_error, 1) << " ct</span></td>"
                 << "<td>" << formatSci(q_fem, 2) << "</td>"
                 << "<td>" << (m.damping_valid ? formatSci(m.measured_q_inv, 2) : std::string("--")) << "</td>"
                 << "<td>" << (m.damping_valid ? formatDouble(m.measured_t60_s, 2) : std::string("--")) << "</td>"
                 << "<td>" << formatDouble(m.measured_snr_db, 1) << "</td>";
        } else {
            const double pred_t60 = (i < partials.size()) ? partials[i].t60_s : 0.0;
            html << "<td style=\"color:var(--muted)\">--</td>"
                 << "<td><span class=\"badge b-mut\">--</span></td>"
                 << "<td>" << formatSci(q_fem, 2) << "</td>"
                 << "<td style=\"color:var(--muted)\">--</td>"
                 << "<td>" << formatDouble(pred_t60, 2) << " (sim)</td>"
                 << "<td style=\"color:var(--muted)\">--</td>";
        }
        html << "</tr>\n";
    }
    html << "</tbody>\n</table>\n";

    if (has_real && !match->doublets.empty()) {
        html << "<div class=\"doublet-box\"><strong>Detected Split Doublets (Asymmetry / Crack Check):</strong><ul style=\"margin:6px 0 0;padding-left:18px;\">";
        for (const auto& d : match->doublets) {
            html << "<li>Near " << formatDouble(d.fem_ref_freq_hz, 1) << " Hz: <strong>"
                 << formatDouble(d.freq_lo_hz, 2) << " Hz</strong> &amp; <strong>"
                 << formatDouble(d.freq_hi_hz, 2) << " Hz</strong> &rarr; &Delta; = <strong>"
                 << formatDouble(d.split_cents, 1) << " ct</strong> (beat rate "
                 << formatDouble(d.beat_hz, 2) << " Hz)</li>";
        }
        html << "</ul></div>\n";
    }

    html << "</div>\n"
         << "<footer>Generated by Alchemist 3D Real-World Physical Object Acoustic Lab (QM6/EAS-9 Solid Hex FEM + FP64 Sparse LDLT)</footer>\n"
         << "</div>\n";

    // Embedded JSON data + Interactive Canvas Spectrum & WebAudio A/B Synthesizer
    html << "<script>\nconst F_MAX = " << formatDouble(f_max, 1) << ";\n";

    html << "const SPEC_F = [";
    for (size_t i = 0u; i < curve.freq_hz.size(); ++i) {
        if (i) html << ",";
        html << formatDouble(curve.freq_hz[i], 1);
    }
    html << "];\nconst SPEC_DB = [";
    for (size_t i = 0u; i < curve.mag_db.size(); ++i) {
        if (i) html << ",";
        html << formatDouble(curve.mag_db[i], 2);
    }
    html << "];\nconst PREDICTED = [";
    for (size_t i = 0u; i < partials.size(); ++i) {
        if (i) html << ",";
        bool matched = false;
        double err_ct = 0.0;
        double meas_hz = 0.0;
        if (has_real && i < match->modes.size()) {
            matched = match->modes[i].matched;
            err_ct  = match->modes[i].cent_error;
            meas_hz = match->modes[i].measured_freq_hz;
        }
        html << "{f:" << formatDouble(partials[i].freq_hz, 2)
             << ",q:" << formatSci(partials[i].q_inv, 3)
             << ",a:" << formatDouble(partials[i].rel_amp, 3)
             << ",lbl:\"" << htmlEscape(partials[i].label) << "\""
             << ",note:\"" << htmlEscape(freqToNoteShort(partials[i].freq_hz)) << "\""
             << ",matched:" << (matched ? "true" : "false")
             << ",err:" << formatDouble(err_ct, 1)
             << ",meas:" << formatDouble(meas_hz, 2) << "}";
    }
    html << "];\nconst DOUBLETS = [";
    if (has_real) {
        for (size_t i = 0u; i < match->doublets.size(); ++i) {
            if (i) html << ",";
            const auto& d = match->doublets[i];
            html << "{lo:" << formatDouble(d.freq_lo_hz, 2)
                 << ",hi:" << formatDouble(d.freq_hi_hz, 2)
                 << ",ct:" << formatDouble(d.split_cents, 1)
                 << ",beat:" << formatDouble(d.beat_hz, 2) << "}";
        }
    }
    html << "];\nconst REAL_WAV_B64 = \"" << real_wav_b64 << "\";\n";

    html << R"JS(
let useLogX = false;
let audioCtx = null;
const canvas = document.getElementById('specCanvas');
const ctx = canvas.getContext('2d');
const hoverEl = document.getElementById('hoverInfo');

const PAD = {l:58, r:24, t:34, b:42};
function fToX(f, w) {
  const pw = w - PAD.l - PAD.r;
  if (!useLogX) return PAD.l + (Math.max(0, Math.min(F_MAX, f)) / F_MAX) * pw;
  const fMin = 50.0;
  const clamped = Math.max(fMin, Math.min(F_MAX, f));
  return PAD.l + (Math.log10(clamped / fMin) / Math.log10(F_MAX / fMin)) * pw;
}
function xToF(x, w) {
  const pw = w - PAD.l - PAD.r;
  const u = Math.max(0, Math.min(1, (x - PAD.l) / pw));
  if (!useLogX) return u * F_MAX;
  return 50.0 * Math.pow(F_MAX / 50.0, u);
}
function dbToY(db, h) {
  const ph = h - PAD.t - PAD.b;
  const clamped = Math.max(-95, Math.min(4, db));
  return PAD.t + ((4 - clamped) / 99) * ph;
}
function freqNote(f) {
  if (f < 20) return '--';
  const names = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
  const m = 69 + 12 * Math.log2(f / 440);
  const n = Math.round(m);
  const ct = Math.round((m - n) * 100);
  return names[((n % 12) + 12) % 12] + (Math.floor(n / 12) - 1) + ' (' + (ct >= 0 ? '+' : '') + ct + ' ct)';
}

function drawSpectrum(hoverX = -1) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(600, Math.round(rect.width));
  const H = 390;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#090e18';
  ctx.fillRect(0, 0, W, H);

  // Grid lines
  ctx.strokeStyle = '#18243a';
  ctx.lineWidth = 1;
  ctx.font = '11px system-ui,sans-serif';
  ctx.fillStyle = '#7e93b2';
  for (let db = 0; db >= -90; db -= 15) {
    const y = dbToY(db, H);
    ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(W - PAD.r, y); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(db + ' dB', PAD.l - 8, y + 4);
  }
  const fTicks = useLogX ? [50,100,200,500,1000,2000,4000,8000] :
    Array.from({length: 9}, (_,i) => Math.round((F_MAX / 8) * i));
  ctx.textAlign = 'center';
  for (const ft of fTicks) {
    if (ft > F_MAX || (useLogX && ft < 50)) continue;
    const x = fToX(ft, W);
    ctx.beginPath(); ctx.moveTo(x, PAD.t); ctx.lineTo(x, H - PAD.b); ctx.stroke();
    ctx.fillText(ft >= 1000 ? (ft/1000).toFixed(1) + 'k' : ft + '', x, H - PAD.b + 18);
  }
  ctx.fillText('Frequency (Hz)', PAD.l + (W - PAD.l - PAD.r)/2, H - 8);

  // Predicted vertical markers
  PREDICTED.forEach((p, idx) => {
    const x = fToX(p.f, W);
    const col = p.matched ? (Math.abs(p.err) < 15 ? '#34d399' : '#f59e0b') : '#f59e0b';
    ctx.save();
    ctx.strokeStyle = col;
    ctx.globalAlpha = 0.72;
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x, PAD.t); ctx.lineTo(x, H - PAD.b); ctx.stroke();
    ctx.restore();

    const yBadge = PAD.t + 6 + (idx % 3) * 18;
    const txt = p.matched ? (p.note + ' ' + (p.err >= 0 ? '+' : '') + p.err.toFixed(1) + 'ct') : (p.note + ' ' + Math.round(p.f) + 'Hz');
    ctx.font = 'bold 10px system-ui,sans-serif';
    const tw = ctx.measureText(txt).width + 8;
    ctx.fillStyle = 'rgba(11,16,27,0.88)';
    ctx.fillRect(x - tw/2, yBadge - 9, tw, 14);
    ctx.strokeStyle = col; ctx.lineWidth = 1;
    ctx.strokeRect(x - tw/2, yBadge - 9, tw, 14);
    ctx.fillStyle = col; ctx.textAlign = 'center';
    ctx.fillText(txt, x, yBadge + 1);
  });

  // Measured FFT spectrum curve
  if (SPEC_F.length > 2) {
    const grad = ctx.createLinearGradient(0, PAD.t, 0, H - PAD.b);
    grad.addColorStop(0, 'rgba(56,189,248,0.34)');
    grad.addColorStop(1, 'rgba(56,189,248,0.01)');
    ctx.beginPath();
    ctx.moveTo(fToX(SPEC_F[0], W), H - PAD.b);
    for (let i = 0; i < SPEC_F.length; ++i) {
      ctx.lineTo(fToX(SPEC_F[i], W), dbToY(SPEC_DB[i], H));
    }
    ctx.lineTo(fToX(SPEC_F[SPEC_F.length - 1], W), H - PAD.b);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < SPEC_F.length; ++i) {
      const x = fToX(SPEC_F[i], W), y = dbToY(SPEC_DB[i], H);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }

  // Doublet annotations
  DOUBLETS.forEach(d => {
    const x1 = fToX(d.lo, W), x2 = fToX(d.hi, W);
    const xm = 0.5 * (x1 + x2);
    ctx.strokeStyle = '#c084fc'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x1, H - PAD.b - 18); ctx.lineTo(x2, H - PAD.b - 18); ctx.stroke();
    ctx.fillStyle = '#c084fc'; ctx.font = 'bold 11px system-ui,sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('Split ' + d.ct.toFixed(1) + ' ct (' + d.beat.toFixed(1) + ' Hz)', xm, H - PAD.b - 24);
  });

  if (hoverX >= PAD.l && hoverX <= W - PAD.r) {
    const f = xToF(hoverX, W);
    ctx.strokeStyle = 'rgba(230,237,247,0.35)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hoverX, PAD.t); ctx.lineTo(hoverX, H - PAD.b); ctx.stroke();
    hoverEl.textContent = f.toFixed(1) + ' Hz  |  ' + freqNote(f);
  }
}

canvas.addEventListener('mousemove', e => {
  const r = canvas.getBoundingClientRect();
  drawSpectrum(e.clientX - r.left);
});
canvas.addEventListener('mouseleave', () => drawSpectrum(-1));
window.addEventListener('resize', () => drawSpectrum(-1));
document.getElementById('btnScale').addEventListener('click', () => { useLogX = !useLogX; drawSpectrum(-1); });

function getAudioCtx() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === 'suspended') audioCtx.resume();
  return audioCtx;
}

document.getElementById('btnSim').addEventListener('click', () => {
  const ac = getAudioCtx();
  const sr = ac.sampleRate;
  const dur = 2.4;
  const N = Math.floor(sr * dur);
  const buf = ac.createBuffer(1, N, sr);
  const data = buf.getChannelData(0);
  let ampSum = 0;
  PREDICTED.forEach(p => ampSum += Math.max(0.05, p.a));
  if (ampSum < 1e-6) ampSum = 1;
  for (const p of PREDICTED) {
    const w = 2 * Math.PI * p.f;
    const sigma = Math.PI * p.f * Math.max(1e-5, p.q);
    const a = 0.72 * Math.max(0.05, p.a) / ampSum;
    for (let i = 0; i < N; ++i) {
      const t = i / sr;
      const env = Math.exp(-sigma * t) * Math.min(1, t / 0.0012);
      data[i] += a * env * Math.sin(w * t);
    }
  }
  const src = ac.createBufferSource();
  src.buffer = buf;
  src.connect(ac.destination);
  src.start();
});

const btnReal = document.getElementById('btnReal');
if (btnReal && REAL_WAV_B64.length > 0) {
  btnReal.addEventListener('click', async () => {
    const ac = getAudioCtx();
    const bin = atob(REAL_WAV_B64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; ++i) arr[i] = bin.charCodeAt(i);
    const decoded = await ac.decodeAudioData(arr.buffer.slice(0));
    const src = ac.createBufferSource();
    src.buffer = decoded;
    src.connect(ac.destination);
    src.start();
  });
}

drawSpectrum(-1);
</script>
</body>
</html>
)JS";

    if (!out_path.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const std::string content = html.str();
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    return ofs.good();
}

// ============================================================================
// 6. Console Printing Helpers
// ============================================================================

void printPredictedTable(const ObjectSpec& spec,
                         const BuiltObject& obj,
                         const ModalResult& modal,
                         const std::vector<PredictedPartial>& partials) {
    std::printf("\n==============================================================================\n");
    std::printf("  3D QM6/EAS-9 FEM PREDICTION: %s\n", describeObject(spec).c_str());
    std::printf("  Mesh: %u hexes (%u DOFs) | Mass: %.1f g | Solve: %.1f ms\n",
                obj.mesh.numElements(), modal.num_dofs,
                obj.mesh.totalMass() * 1.0e3, modal.total_ms);
    std::printf("==============================================================================\n");
    std::printf("  %-8s | %9s | %-14s | %9s | %7s | %6s\n",
                "Mode", "Freq [Hz]", "Musical Note", "Pred Q^-1", "T60 [s]", "Excit");
    std::printf("  ---------+-----------+----------------+-----------+---------+-------\n");
    const size_t show = std::min<size_t>(partials.size(), 10u);
    for (size_t i = 0u; i < show; ++i) {
        const auto& p = partials[i];
        std::string lbl = p.label + (p.multiplicity > 1u ? (" x" + std::to_string(p.multiplicity)) : "");
        std::printf("  %-8s | %9.2f | %-14s | %9.2e | %7.2f | %5.0f%%\n",
                    lbl.c_str(), p.freq_hz, freqToNote(p.freq_hz).c_str(),
                    p.q_inv, p.t60_s, p.rel_amp * 100.0);
    }
    std::printf("==============================================================================\n");
}

void printComparisonTable(const std::vector<PredictedPartial>& partials,
                          const StrikeAnalysis& analysis,
                          const ModalMatchReport& match) {
    std::printf("\n========================================================================================================\n");
    std::printf("  REAL MEASURED AUDIO vs. 3D QM6/EAS-9 FEM PREDICTION\n");
    std::printf("  Matched: %u / %u partials | Mean |Error|: %.2f ct | Match Score: %.1f / 100 | Broadband T60: %.2f s\n",
                match.fem_lines_matched, match.fem_lines_total,
                match.mean_abs_cent_error, match.acoustic_match_score,
                analysis.broadband_t60_s);
    std::printf("========================================================================================================\n");
    std::printf("  %-8s | %9s | %-11s | %9s | %9s | %9s | %9s | %6s | %6s\n",
                "Mode", "3D QM6 Hz", "Note", "Real Hz", "Err [ct]", "Pred Q^-1", "Real Q^-1", "T60[s]", "SNR");
    std::printf("  ---------+-----------+-------------+-----------+-----------+-----------+-----------+--------+-------\n");
    const size_t show = std::min<size_t>(match.modes.size(), 10u);
    for (size_t i = 0u; i < show; ++i) {
        const auto& m = match.modes[i];
        const std::string lbl = (i < partials.size()) ? partials[i].label : ("Mode " + std::to_string(i + 1u));
        if (m.matched) {
            std::printf("  %-8s | %9.2f | %-11s | %9.2f | %+8.1f  | %9.2e | ",
                        lbl.c_str(), m.fem_freq_hz, freqToNoteShort(m.fem_freq_hz).c_str(),
                        m.measured_freq_hz, m.cent_error, m.fem_q_inv);
            if (m.damping_valid) {
                std::printf("%9.2e | %6.2f | %5.1fdB\n", m.measured_q_inv, m.measured_t60_s, m.measured_snr_db);
            } else {
                std::printf("      --  |     -- | %5.1fdB\n", m.measured_snr_db);
            }
        } else {
            std::printf("  %-8s | %9.2f | %-11s |        -- |        -- | %9.2e |       --  |     -- |     --\n",
                        lbl.c_str(), m.fem_freq_hz, freqToNoteShort(m.fem_freq_hz).c_str(), m.fem_q_inv);
        }
    }
    std::printf("--------------------------------------------------------------------------------------------------------\n");
    if (match.crack_detected && !match.doublets.empty()) {
        std::printf("  [ASYMMETRY / CRACK CHECK] SPLIT DOUBLET DETECTED!\n");
        for (const auto& d : match.doublets) {
            std::printf("    Near %7.1f Hz: %7.2f Hz & %7.2f Hz  ->  Split = %.1f ct  (beat = %.2f Hz)\n",
                        d.fem_ref_freq_hz, d.freq_lo_hz, d.freq_hi_hz, d.split_cents, d.beat_hz);
        }
    } else {
        std::printf("  [ASYMMETRY / CRACK CHECK] Clean intact symmetry (no split doublets >= 6 ct detected).\n");
    }
    std::printf("========================================================================================================\n");
}

// ============================================================================
// 7. Interactive Guided Lab & Live Microphone Capture Workflow
// ============================================================================

std::string promptLine(const std::string& prompt) {
    std::cout << prompt << std::flush;
    std::string line;
    if (!std::getline(std::cin, line)) return {};
    return trimCopy(line);
}

double parseDoubleOrDefault(const std::string& s, double def_val) {
    if (s.empty()) return def_val;
    char* endp = nullptr;
    const double v = std::strtod(s.c_str(), &endp);
    if (endp == s.c_str() || !std::isfinite(v) || v <= 0.0) return def_val;
    return v;
}

bool solveObjectModal(const ObjectSpec& spec,
                      BuiltObject& out_obj,
                      ModalResult& out_modal,
                      std::vector<double>& out_amps,
                      std::vector<PredictedPartial>& out_partials) {
    out_obj = buildPhysicalObject(spec);
    if (out_obj.mesh.numElements() == 0u) return false;

    ModalOptions mopts{};
    mopts.num_modes   = spec.num_modes;
    mopts.formulation = ElementFormulation::QM6_EAS9;
    mopts.mass_form   = MassFormulation::Consistent;
    mopts.free_free   = true;
    mopts.tol         = 1.0e-9;

    out_modal = solveModal(out_obj.mesh, {}, mopts);
    if (!out_modal.success || out_modal.modes.empty()) return false;

    out_amps     = computeObjectHitAmps(out_obj, out_modal);
    out_partials = summarizePredictedPartials(out_obj, out_modal, out_amps);
    return !out_partials.empty();
}

bool runLiveMicSession(const ObjectSpec& spec,
                       const BuiltObject& obj,
                       const ModalResult& modal,
                       const std::vector<PredictedPartial>& partials,
                       float mic_seconds,
                       const std::filesystem::path& report_html_path) {
    std::printf("\n  Hold your %s near the microphone (lightly pinched at the bottom/node).\n",
                shapeTitle(spec.shape));
    std::printf("  Get ready to tap it cleanly with a spoon/knuckle...\n");
    std::fflush(stdout);
    for (int c = 3; c >= 1; --c) {
        std::printf("    %d...\n", c);
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(750));
    }
    std::printf("  >>> TAP NOW! (Recording %.1f s @ 48 kHz) <<<\n", static_cast<double>(mic_seconds));
    std::fflush(stdout);

    AudioBuffer mic_buf{};
    std::string err;
    if (!captureMicWav(mic_seconds, kDefaultSampleRate, mic_buf, &err)) {
        std::printf("  [Mic Error] %s\n", err.c_str());
        return false;
    }

    const std::string cap_wav = "last_capture.wav";
    if (writeWav16(cap_wav, mic_buf.samples.data(), mic_buf.samples.size(), mic_buf.sample_rate, 1u)) {
        std::printf("  Saved raw microphone capture -> %s (%.2f s)\n", cap_wav.c_str(), mic_buf.durationSec());
    }

    StrikeAnalysisOptions aopts{};
    aopts.min_freq_hz = 60.0;
    aopts.max_freq_hz = 8500.0;
    const StrikeAnalysis analysis = analyzeStrikeAudio(mic_buf, aopts);
    if (!analysis.ok) {
        std::printf("  [Analysis Error] %s (try tapping louder or closer to the mic)\n", analysis.error.c_str());
        return false;
    }

    ModalMatchOptions mopts{};
    const ModalMatchReport match = compareRecordedToFemModes(analysis, modal, mopts);
    printComparisonTable(partials, analysis, match);

    if (!report_html_path.empty()) {
        if (writeComparisonHtmlReport(report_html_path, spec, obj, modal, partials,
                                      &mic_buf, &analysis, &match, "Live Microphone (last_capture.wav)")) {
            std::printf("  Visual comparison report written -> %s\n",
                        std::filesystem::absolute(report_html_path).string().c_str());
        }
    }
    return true;
}

bool runWavSession(const std::filesystem::path& wav_path,
                   const ObjectSpec& spec,
                   const BuiltObject& obj,
                   const ModalResult& modal,
                   const std::vector<PredictedPartial>& partials,
                   const std::filesystem::path& report_html_path) {
    AudioBuffer wav_buf{};
    std::string err;
    if (!loadWav16(wav_path, wav_buf, &err)) {
        std::printf("  [WAV Error] %s\n", err.c_str());
        return false;
    }
    std::printf("  Loaded WAV: %s (%u Hz, %.2f s, %u ch)\n",
                wav_path.string().c_str(), wav_buf.sample_rate, wav_buf.durationSec(), wav_buf.num_channels);

    StrikeAnalysisOptions aopts{};
    aopts.min_freq_hz = 60.0;
    aopts.max_freq_hz = 8500.0;
    const StrikeAnalysis analysis = analyzeStrikeAudio(wav_buf, aopts);
    if (!analysis.ok) {
        std::printf("  [Analysis Error] %s\n", analysis.error.c_str());
        return false;
    }

    ModalMatchOptions mopts{};
    const ModalMatchReport match = compareRecordedToFemModes(analysis, modal, mopts);
    printComparisonTable(partials, analysis, match);

    if (!report_html_path.empty()) {
        if (writeComparisonHtmlReport(report_html_path, spec, obj, modal, partials,
                                      &wav_buf, &analysis, &match, "WAV: " + wav_path.filename().string())) {
            std::printf("  Visual comparison report written -> %s\n",
                        std::filesystem::absolute(report_html_path).string().c_str());
        }
    }
    return true;
}

int runInteractiveMode() {
    std::printf("\n==============================================================================\n");
    std::printf("   ALCHEMIST 3D — REAL-WORLD PHYSICAL OBJECT ACOUSTIC LAB\n");
    std::printf("   Tap any glass, knife, ruler, bowl, or bell & verify against 3D QM6 FEM!\n");
    std::printf("==============================================================================\n");

    while (true) {
        ObjectSpec spec{};

        // Prompt 1: Shape
        std::printf("\n[1/3] Choose your real physical object:\n");
        std::printf("  [1] Drinking Glass / Wine Glass   (default)\n");
        std::printf("  [2] Metal Bar / Steel Ruler / Kitchen Knife\n");
        std::printf("  [3] Metal or Ceramic Bowl / Singing Bowl\n");
        std::printf("  [4] Bronze / Brass Bell\n");
        const std::string s_in = toLowerCopy(promptLine("  Select shape [1-4, or Q to quit]: "));
        if (s_in == "q" || s_in == "quit" || s_in == "exit") return 0;
        if (s_in == "2" || s_in == "bar" || s_in == "ruler" || s_in == "knife") {
            spec.shape = ShapeKind::Bar;
            spec.mat   = kMaterials[4]; // steel
        } else if (s_in == "3" || s_in == "bowl") {
            spec.shape = ShapeKind::Bowl;
            spec.mat   = kMaterials[3]; // stainless
        } else if (s_in == "4" || s_in == "bell") {
            spec.shape = ShapeKind::Bell;
            spec.mat   = kMaterials[8]; // bronze
        } else {
            spec.shape = ShapeKind::Glass;
            spec.mat   = kMaterials[0]; // glass
        }

        // Prompt 2: Material
        std::printf("\n[2/3] Choose material (default: %s):\n", spec.mat.id);
        for (size_t i = 0u; i < kNumMaterials; ++i) {
            std::printf("  [%2zu] %-13s %-23s (%s)\n",
                        i + 1u, kMaterials[i].id, kMaterials[i].display_name, kMaterials[i].examples);
        }
        const std::string m_in = promptLine("  Material [1-10 or name, Enter=" + std::string(spec.mat.id) + "]: ");
        if (const MaterialPreset* mp = findMaterial(m_in)) {
            spec.mat = *mp;
        }

        // Prompt 3: Dimensions in mm
        std::printf("\n[3/3] Enter dimensions in millimeters (press Enter for sensible default):\n");
        switch (spec.shape) {
            case ShapeKind::Glass: {
                spec.glass_d_mm  = parseDoubleOrDefault(promptLine("  Rim outer diameter D [mm, default 75]: "), 75.0);
                spec.glass_h_mm  = parseDoubleOrDefault(promptLine("  Total height H       [mm, default 100]: "), 100.0);
                spec.glass_t_mm  = parseDoubleOrDefault(promptLine("  Wall thickness t     [mm, default 2.5]: "), 2.5);
                spec.glass_tb_mm = parseDoubleOrDefault(promptLine("  Bottom thickness tb  [mm, default 6.0]: "), 6.0);
                spec.glass_taper = parseDoubleOrDefault(promptLine("  Base/Rim taper ratio [1.0=cyl, 0.85=tapered, default 1.0]: "), 1.0);
                break;
            }
            case ShapeKind::Bar: {
                spec.bar_l_mm = parseDoubleOrDefault(promptLine("  Length L    [mm, default 200]: "), 200.0);
                spec.bar_w_mm = parseDoubleOrDefault(promptLine("  Width W     [mm, default 25]: "), 25.0);
                spec.bar_t_mm = parseDoubleOrDefault(promptLine("  Thickness t [mm, default 2.0]: "), 2.0);
                break;
            }
            case ShapeKind::Bowl: {
                spec.bowl_r_mm = parseDoubleOrDefault(promptLine("  Mouth radius R  [mm, default 75]: "), 75.0);
                spec.bowl_h_mm = parseDoubleOrDefault(promptLine("  Bowl depth H    [mm, default 55]: "), 55.0);
                spec.bowl_t_mm = parseDoubleOrDefault(promptLine("  Wall thick t    [mm, default 2.0]: "), 2.0);
                break;
            }
            case ShapeKind::Bell: {
                spec.bell_d_mm = parseDoubleOrDefault(promptLine("  Mouth diameter D   [mm, default 300]: "), 300.0);
                spec.bell_h_mm = parseDoubleOrDefault(promptLine("  Bell height H      [mm, default 240]: "), 240.0);
                spec.bell_t_mm = parseDoubleOrDefault(promptLine("  Sound-bow thick t  [mm, default 20]: "), 20.0);
                break;
            }
            case ShapeKind::Profile: {
                const std::string pstr = promptLine("  Profile z0:r0:t0,z1:r1:t1,... [mm]: ");
                if (!parseProfileString(pstr, 2.5, spec.profile_pts)) {
                    parseProfileString("0:24:5,25:38:2.2,65:41:2.0,105:35:1.8", 2.5, spec.profile_pts);
                }
                break;
            }
        }

        std::printf("\n  Solving 3D QM6/EAS-9 solid-hex eigenmodes...\n");
        std::fflush(stdout);

        BuiltObject obj{};
        ModalResult modal{};
        std::vector<double> hit_amps;
        std::vector<PredictedPartial> partials;
        if (!solveObjectModal(spec, obj, modal, hit_amps, partials)) {
            std::printf("  [Error] 3D FEM modal solve failed — check that dimensions are physically valid.\n");
            continue;
        }

        printPredictedTable(spec, obj, modal, partials);

        // Play the simulated 3D sound right away so the user hears the predicted pitch!
        std::printf("  Playing 3D QM6 predicted strike so you can compare by ear...\n");
        std::fflush(stdout);
        if (!playSimulatedSoundRealtime(modal, hit_amps, 1.9)) {
            std::printf("  (Audio output unavailable; saving prediction to sim_prediction.wav)\n");
            const AudioBuffer sim_buf = synthesizeSimulatedStrike(modal, hit_amps, 2.2);
            writeWav16("sim_prediction.wav", sim_buf.samples.data(), sim_buf.samples.size(), sim_buf.sample_rate, 1u);
        }

        // Action loop for this object
        while (true) {
            const std::string act = toLowerCopy(promptLine(
                "\n  Action — [M] Tap via Mic | [P] Play Sim | [W] Load WAV | [H] Save HTML | [N] New Object | [Q] Quit: "));
            if (act.empty() || act == "m") {
                runLiveMicSession(spec, obj, modal, partials, 2.5f, "real_vs_sim.html");
            } else if (act == "p") {
                std::printf("  Playing 3D QM6 simulated sound...\n");
                if (!playSimulatedSoundRealtime(modal, hit_amps, 2.1)) {
                    std::printf("  [Audio Error] Could not open Windows waveOut device.\n");
                }
            } else if (act == "w") {
                const std::string p = promptLine("  Path to 16-bit PCM .wav file: ");
                if (!p.empty()) {
                    runWavSession(p, spec, obj, modal, partials, "real_vs_sim.html");
                }
            } else if (act == "h") {
                const AudioBuffer sim_buf = synthesizeSimulatedStrike(modal, hit_amps, 2.2);
                const StrikeAnalysis sim_an = analyzeStrikeAudio(sim_buf);
                const ModalMatchReport sim_m = compareRecordedToFemModes(sim_an, modal);
                if (writeComparisonHtmlReport("real_vs_sim.html", spec, obj, modal, partials,
                                              &sim_buf, &sim_an, &sim_m, "3D QM6 Forward Prediction")) {
                    std::printf("  Wrote HTML report -> %s\n",
                                std::filesystem::absolute("real_vs_sim.html").string().c_str());
                }
            } else if (act == "n") {
                break;
            } else if (act == "q" || act == "quit" || act == "exit") {
                return 0;
            }
        }
    }
}

// ============================================================================
// 8. Headless Self-Test Verification Suite (--self-test)
// ============================================================================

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

struct DetRng {
    uint64_t state = 0x5EED2026BADC0FFEULL;
    double nextUniform01() noexcept {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        const uint64_t r = x * 2685821657736338717ULL;
        return std::max(1.0e-12, static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0));
    }
    double nextGaussian() noexcept {
        return std::sqrt(-2.0 * std::log(nextUniform01())) * std::cos(kTwoPi * nextUniform01());
    }
};

int runSelfTest() {
    std::printf("\n==============================================================================\n");
    std::printf("  REAL OBJECT LAB — HEADLESS PHYSICS & ACOUSTIC SELF-TEST SUITE\n");
    std::printf("==============================================================================\n");

    bool all_ok = true;

    // ------------------------------------------------------------------------
    // Test 1: Steel Ruler / Flat Bar vs Exact Euler-Bernoulli Free-Free Theory
    // ------------------------------------------------------------------------
    {
        ObjectSpec spec{};
        spec.shape     = ShapeKind::Bar;
        spec.mat       = *findMaterial("steel"); // E=210 GPa, nu=0.29, rho=7850
        spec.bar_l_mm  = 200.0;
        spec.bar_w_mm  = 25.0;
        spec.bar_t_mm  = 2.0;
        spec.num_modes = 8u;

        BuiltObject obj{};
        ModalResult modal{};
        std::vector<double> amps;
        std::vector<PredictedPartial> partials;
        const bool solved = solveObjectModal(spec, obj, modal, amps, partials);

        const double L = spec.bar_l_mm * 1.0e-3;
        const double W = spec.bar_w_mm * 1.0e-3;
        const double t = spec.bar_t_mm * 1.0e-3;
        const double I = W * t * t * t / 12.0;
        const double A = W * t;
        const double f1_eb = (22.373285 / (kTwoPi * L * L)) * std::sqrt(spec.mat.E_pa * I / (spec.mat.rho * A));
        const double f2_eb = (61.672823 / (kTwoPi * L * L)) * std::sqrt(spec.mat.E_pa * I / (spec.mat.rho * A));

        const double f1_fem = (solved && modal.modes.size() >= 1u) ? modal.modes[0].freq_hz : 0.0;
        const double f2_fem = (solved && modal.modes.size() >= 2u) ? modal.modes[1].freq_hz : 0.0;
        const double err1_pct = 100.0 * (f1_fem - f1_eb) / f1_eb;
        const double err2_pct = 100.0 * (f2_fem - f2_eb) / f2_eb;

        const bool pass = solved && (std::abs(err1_pct) <= 2.0) && (std::abs(err2_pct) <= 2.5);
        all_ok = all_ok && pass;

        std::printf("\n[Test 1] Steel Ruler Free-Free Bar (200x25x2.0 mm, E=210 GPa, rho=7850)\n");
        std::printf("  f1 QM6 = %.2f Hz vs Euler-Bernoulli %.2f Hz (err = %+.2f%%, %+.1f ct)\n",
                    f1_fem, f1_eb, err1_pct, centsDiffLocal(f1_eb, f1_fem));
        std::printf("  f2 QM6 = %.2f Hz vs Euler-Bernoulli %.2f Hz (err = %+.2f%%) | solve = %.1f ms -> %s\n",
                    f2_fem, f2_eb, err2_pct, modal.total_ms, pass ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // Test 2: Soda-Lime Drinking Glass (Straight & Tapered) vs Shell Theory
    // ------------------------------------------------------------------------
    BuiltObject glass_obj{};
    ModalResult glass_modal{};
    std::vector<double> glass_amps;
    std::vector<PredictedPartial> glass_partials;
    ObjectSpec glass_spec{};
    {
        glass_spec.shape       = ShapeKind::Glass;
        glass_spec.mat         = *findMaterial("glass"); // E=70 GPa, nu=0.22, rho=2500, Q^-1=6e-4
        glass_spec.glass_d_mm  = 75.0;
        glass_spec.glass_h_mm  = 100.0;
        glass_spec.glass_t_mm  = 2.5;
        glass_spec.glass_tb_mm = 6.0;
        glass_spec.glass_taper = 1.0;
        glass_spec.num_modes   = 12u;

        const bool solved = solveObjectModal(glass_spec, glass_obj, glass_modal, glass_amps, glass_partials);

        // Analytical Rayleigh open-cylinder inextensional limit for m=2:
        // f_open(2,0) = (1/(2*pi)) * (t / R_mid^2) * sqrt(E / (12 * rho * (1 - nu^2))) * (m*(m^2-1)/sqrt(m^2+1))
        const double R_out = 0.5 * glass_spec.glass_d_mm * 1.0e-3;
        const double t     = glass_spec.glass_t_mm * 1.0e-3;
        const double tb    = glass_spec.glass_tb_mm * 1.0e-3;
        const double H     = glass_spec.glass_h_mm * 1.0e-3;
        const double R_mid = R_out - 0.5 * t;
        const double R_in  = R_out - t;
        const double c_plate = std::sqrt(glass_spec.mat.E_pa /
                                         (glass_spec.mat.rho * (1.0 - glass_spec.mat.nu * glass_spec.mat.nu)));
        const double f_rayleigh_open =
            (1.0 / kTwoPi) * (t / (std::sqrt(12.0) * R_mid * R_mid)) * c_plate * (6.0 / std::sqrt(5.0));

        // French (1983) closed-bottom stiffening estimate for cylinder of height H_eff = H - tb:
        const double H_eff = H - tb;
        const double f_french_est = f_rayleigh_open * std::sqrt(1.0 + 1.25 * std::pow(R_mid / H_eff, 4.0));

        // Exact analytical glass mass
        const double vol_exact = kPi * R_out * R_out * tb + kPi * (R_out * R_out - R_in * R_in) * (H - tb);
        const double mass_exact_g = vol_exact * glass_spec.mat.rho * 1.0e3;
        const double mass_fem_g   = glass_obj.mesh.totalMass() * 1.0e3;
        const double mass_err_pct = 100.0 * (mass_fem_g - mass_exact_g) / mass_exact_g;

        const double f20_a = (solved && glass_modal.modes.size() >= 1u) ? glass_modal.modes[0].freq_hz : 0.0;
        const double f20_b = (solved && glass_modal.modes.size() >= 2u) ? glass_modal.modes[1].freq_hz : 0.0;
        const double f20   = 0.5 * (f20_a + f20_b);
        const double doublet_split = std::abs(centsDiffLocal(f20_a, f20_b));

        // Also test tapered glass (taper=0.85)
        ObjectSpec tap_spec = glass_spec;
        tap_spec.glass_taper = 0.85;
        tap_spec.num_modes   = 6u;
        BuiltObject tap_obj{};
        ModalResult tap_modal{};
        std::vector<double> tap_amps;
        std::vector<PredictedPartial> tap_partials;
        const bool tap_ok = solveObjectModal(tap_spec, tap_obj, tap_modal, tap_amps, tap_partials);
        const double f_tap = (tap_ok && !tap_partials.empty()) ? tap_partials[0].freq_hz : 0.0;

        const bool in_shell_band = (f20 > 1.00 * f_rayleigh_open) && (f20 < 1.35 * f_rayleigh_open);
        const bool pass = solved && tap_ok && in_shell_band &&
                          (doublet_split < 1.0) &&
                          (std::abs(mass_err_pct) < 1.5) &&
                          (f_tap > f20 * 1.02); // narrower tapered base stiffens the glass!
        all_ok = all_ok && pass;

        std::printf("\n[Test 2] Soda-Lime Drinking Glass (D=75, H=100, t=2.5, tb=6.0 mm)\n");
        std::printf("  f(2,0) QM6 = %.2f Hz (%s) | Rayleigh open = %.2f Hz, French closed est = %.2f Hz\n",
                    f20, freqToNote(f20).c_str(), f_rayleigh_open, f_french_est);
        std::printf("  Doublet split = %.3f ct | Mass = %.1f g vs exact %.1f g (%+.2f%%) | Tapered 0.85 f(2,0) = %.2f Hz -> %s\n",
                    doublet_split, mass_fem_g, mass_exact_g, mass_err_pct, f_tap, pass ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // Test 3: Terwagne & Bush (2011) Singing Bowl (236 Hz within +-1%) + Curved Bowl
    // ------------------------------------------------------------------------
    {
        ObjectSpec terw{};
        terw.shape        = ShapeKind::Bowl;
        terw.bowl_style   = BowlStyle::Cylindrical;
        terw.mat          = {"terwagne_bronze", "Terwagne Bronze", "singing bowl", 77.0e9, 0.34, 8600.0, 2.0e-4};
        terw.bowl_r_mm    = 75.0;
        terw.bowl_h_mm    = 50.0;
        terw.bowl_t_mm    = 3.4;
        terw.num_modes    = 8u;

        BuiltObject obj{};
        ModalResult modal{};
        std::vector<double> amps;
        std::vector<PredictedPartial> partials;
        const bool solved = solveObjectModal(terw, obj, modal, amps, partials);

        const double f20 = (solved && !partials.empty()) ? partials[0].freq_hz : 0.0;
        const double err_pct = 100.0 * (f20 - 236.0) / 236.0;

        // Also test closed O-grid curved kitchen stainless bowl
        ObjectSpec kbowl{};
        kbowl.shape      = ShapeKind::Bowl;
        kbowl.bowl_style = BowlStyle::Spherical;
        kbowl.mat        = *findMaterial("stainless");
        kbowl.bowl_r_mm  = 75.0;
        kbowl.bowl_h_mm  = 55.0;
        kbowl.bowl_t_mm  = 2.0;
        kbowl.num_modes  = 6u;
        BuiltObject kobj{};
        ModalResult kmodal{};
        std::vector<double> kamps;
        std::vector<PredictedPartial> kparts;
        const bool k_ok = solveObjectModal(kbowl, kobj, kmodal, kamps, kparts);

        const bool pass = solved && k_ok && (std::abs(err_pct) <= 1.0) &&
                          (!kparts.empty() && kparts[0].freq_hz > 100.0);
        all_ok = all_ok && pass;

        std::printf("\n[Test 3] Terwagne & Bush (2011) Bronze Singing Bowl + Curved Stainless Bowl\n");
        std::printf("  Terwagne Bowl f(2,0) = %.2f Hz vs 236.00 Hz (err = %+.2f%%) | Curved stainless bowl f1 = %.2f Hz -> %s\n",
                    f20, err_pct, kparts.empty() ? 0.0 : kparts[0].freq_hz, pass ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // Test 4: Perrin-Profile Bronze Bell (D=300, H=240, t=20 mm)
    // ------------------------------------------------------------------------
    {
        ObjectSpec bell{};
        bell.shape     = ShapeKind::Bell;
        bell.mat       = *findMaterial("bronze");
        bell.bell_d_mm = 300.0;
        bell.bell_h_mm = 240.0;
        bell.bell_t_mm = 20.0;
        bell.num_modes = 12u;

        BuiltObject obj{};
        ModalResult modal{};
        std::vector<double> amps;
        std::vector<PredictedPartial> partials;
        const bool solved = solveObjectModal(bell, obj, modal, amps, partials);

        const double f_hum = (solved && partials.size() >= 1u) ? partials[0].freq_hz : 0.0;
        // Find Prime (second m=2) or check harmonic spread
        const bool pass = solved && (partials.size() >= 4u) && (f_hum > 550.0 && f_hum < 820.0);
        all_ok = all_ok && pass;

        std::printf("\n[Test 4] Perrin-Profile Bronze Bell (D=300, H=240, t=20 mm, mass=%.2f kg)\n",
                    obj.mesh.totalMass());
        std::printf("  Hum = %.2f Hz (%s) | %zu distinct partials | solve = %.1f ms -> %s\n",
                    f_hum, freqToNote(f_hum).c_str(), partials.size(), modal.total_ms, pass ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // Test 5: Noisy WAV Round-Trip + Q^-1 Recovery + Cracked Doublet + HTML Report
    // ------------------------------------------------------------------------
    {
        const auto tmp_dir = std::filesystem::temp_directory_path();
        TempFileGuard wav_guard(tmp_dir / "real_lab_selftest_glass.wav");
        TempFileGuard html_guard(tmp_dir / "real_lab_selftest_report.html");

        // 5a. Intact drinking glass strike + -38 dBFS white room noise
        AudioBuffer sim_buf = synthesizeSimulatedStrike(glass_modal, glass_amps, 2.5, kDefaultSampleRate);
        const double noise_sigma = std::pow(10.0, -38.0 / 20.0);
        DetRng rng{};
        for (float& s : sim_buf.samples) {
            s = static_cast<float>(std::clamp(static_cast<double>(s) + noise_sigma * rng.nextGaussian(), -1.0, 1.0));
        }

        const bool wrote_wav = writeWav16(wav_guard.path().string(), sim_buf.samples.data(),
                                          sim_buf.samples.size(), sim_buf.sample_rate, 1u);
        AudioBuffer loaded_buf{};
        std::string err;
        const bool read_wav = loadWav16(wav_guard.path(), loaded_buf, &err);

        const StrikeAnalysis an = analyzeStrikeAudio(loaded_buf);
        const ModalMatchReport mr = compareRecordedToFemModes(an, glass_modal);

        // 5b. Cracked / asymmetric glass doublet test (18 cent split on fundamental)
        const double f0 = glass_partials.empty() ? 1350.0 : glass_partials[0].freq_hz;
        const double split_target_ct = 18.0;
        const double f0_hi = f0 * std::pow(2.0, split_target_ct / 1200.0);
        std::vector<ModalModeParam> crack_modes;
        crack_modes.push_back({static_cast<float>(f0),    static_cast<float>(0.5 * glass_spec.mat.q_inv), 0.55f});
        crack_modes.push_back({static_cast<float>(f0_hi), static_cast<float>(0.5 * glass_spec.mat.q_inv), 0.45f});
        if (glass_partials.size() >= 2u) {
            crack_modes.push_back({static_cast<float>(glass_partials[1].freq_hz),
                                   static_cast<float>(0.5 * glass_spec.mat.q_inv), 0.30f});
        }
        ModalAudioEngine crack_eng(kDefaultSampleRate);
        StrikeParams csp{};
        csp.gain = 0.70f;
        csp.normalize_amps = true;
        csp.replace_bank = true;
        crack_eng.strike(crack_modes.data(), static_cast<uint32_t>(crack_modes.size()), csp);
        AudioBuffer crack_buf{};
        crack_buf.sample_rate = kDefaultSampleRate;
        crack_buf.num_channels = 1u;
        crack_buf.samples.resize(static_cast<size_t>(2.5 * kDefaultSampleRate), 0.0f);
        crack_eng.renderSamples(crack_buf.samples.data(), crack_buf.samples.size());
        for (float& s : crack_buf.samples) {
            s = static_cast<float>(std::clamp(static_cast<double>(s) + noise_sigma * rng.nextGaussian(), -1.0, 1.0));
        }
        const StrikeAnalysis crack_an = analyzeStrikeAudio(crack_buf);
        const ModalMatchReport crack_mr = compareRecordedToFemModes(crack_an, glass_modal);

        // 5c. HTML report generation & verification
        const bool wrote_html = writeComparisonHtmlReport(
            html_guard.path(), glass_spec, glass_obj, glass_modal, glass_partials,
            &loaded_buf, &an, &mr, "Self-Test Noisy WAV (-38 dBFS)");
        std::string html_content;
        if (wrote_html) {
            std::ifstream ifs(html_guard.path(), std::ios::binary);
            std::ostringstream oss;
            oss << ifs.rdbuf();
            html_content = oss.str();
        }
        const bool html_ok = wrote_html &&
                             (html_content.size() > 8000u) &&
                             (html_content.find("<!DOCTYPE html>") != std::string::npos) &&
                             (html_content.find("specCanvas") != std::string::npos) &&
                             (html_content.find("AudioContext") != std::string::npos) &&
                             (html_content.find("SPEC_DB") != std::string::npos);

        const bool roundtrip_ok = wrote_wav && read_wav && an.ok && mr.ok &&
                                  (mr.fem_lines_matched >= 2u) &&
                                  (mr.mean_abs_cent_error < 3.0) &&
                                  (!mr.crack_detected);
        const bool crack_ok = crack_an.ok && crack_mr.ok && crack_mr.crack_detected &&
                              (std::abs(crack_mr.max_doublet_split_cents - split_target_ct) < 2.5);

        const bool pass = roundtrip_ok && crack_ok && html_ok;
        all_ok = all_ok && pass;

        std::printf("\n[Test 5] Noisy WAV Round-Trip (-38 dBFS) + Crack Doublet + Visual HTML Report\n");
        std::printf("  Intact glass WAV : matched=%u/%u, mean |err|=%.2f ct, Q^-1 rel err=%.1f%%, score=%.1f/100\n",
                    mr.fem_lines_matched, mr.fem_lines_total, mr.mean_abs_cent_error,
                    mr.mean_abs_q_inv_rel_err * 100.0, mr.acoustic_match_score);
        std::printf("  Cracked doublet  : detected=%s, split=%.2f ct (target %.1f ct, beat=%.2f Hz)\n",
                    crack_mr.crack_detected ? "YES" : "NO",
                    crack_mr.max_doublet_split_cents, split_target_ct, crack_mr.max_doublet_beat_hz);
        std::printf("  HTML report      : %zu bytes (Canvas + WebAudio A/B + FFT curve verified) -> %s\n",
                    html_content.size(), pass ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // Test 6: Photo-Traced Custom Axisymmetric Profile (--shape=profile)
    // ------------------------------------------------------------------------
    {
        ObjectSpec prof{};
        prof.shape = ShapeKind::Profile;
        prof.mat   = *findMaterial("crystal");
        prof.profile_tb_mm = 5.0;
        prof.num_modes = 8u;
        const bool parsed = parseProfileString("0:24:5.0,25:38:2.2,65:41:2.0,105:35:1.8", 2.0, prof.profile_pts);

        BuiltObject obj{};
        ModalResult modal{};
        std::vector<double> amps;
        std::vector<PredictedPartial> partials;
        const bool solved = parsed && solveObjectModal(prof, obj, modal, amps, partials);

        const double f20_a = (solved && modal.modes.size() >= 1u) ? modal.modes[0].freq_hz : 0.0;
        const double f20_b = (solved && modal.modes.size() >= 2u) ? modal.modes[1].freq_hz : 0.0;
        const double f20   = 0.5 * (f20_a + f20_b);
        const double split_ct = std::abs(centsDiffLocal(f20_a, f20_b));

        const bool pass = solved && (f20 > 400.0 && f20 < 2200.0) && (split_ct < 1.0);
        all_ok = all_ok && pass;

        std::printf("\n[Test 6] Photo-Traced Curved Wine Glass Profile (--shape=profile, Crystal)\n");
        std::printf("  Mesh: %u hexes (%u DOFs) | f(2,0) = %.2f Hz (%s) | doublet split = %.3f ct | solve = %.1f ms -> %s\n",
                    obj.mesh.numElements(), modal.num_dofs, f20, freqToNote(f20).c_str(),
                    split_ct, modal.total_ms, pass ? "PASS" : "FAIL");
    }

    std::printf("\n==============================================================================\n");
    std::printf("  OVERALL SELF-TEST RESULT: %s\n", all_ok ? "ALL CHECKS PASSED" : "FAILED");
    std::printf("==============================================================================\n");
    return all_ok ? 0 : 1;
}

// ============================================================================
// 9. CLI Argument Parser & Entry Point
// ============================================================================

void printHelp() {
    std::printf(
        "Alchemist 3D — Real-World Physical Object Acoustic Lab (real_lab.exe)\n"
        "\n"
        "Run with NO arguments for the guided interactive lab, or pass flags:\n"
        "\n"
        "  --shape=glass|bar|bowl|bell|profile  Physical geometry (default: glass)\n"
        "  --material=<name>                glass, crystal, borosilicate, stainless, steel,\n"
        "                                   aluminum, copper, brass, bronze, ceramic\n"
        "  Glass mm:   --d=75 --h=100 --t=2.5 --tb=6.0 --taper=1.0 (0.85 for tapered glass)\n"
        "  Bar mm:     --l=200 --w=25 --t=2.0\n"
        "  Bowl mm:    --r=75 --h=55 --t=2.0 [--bowl-style=spherical|cylindrical]\n"
        "  Bell mm:    --d=300 --h=240 --t=20\n"
        "  Profile mm: --profile=z0:r0:t0,z1:r1:t1,... [--tb=5.0 | --tb=0 for open]\n"
        "  Actions:\n"
        "    --play                         Play 3D QM6 simulated strike via Windows audio\n"
        "    --mic [--mic-sec=2.5]          Countdown + live mic capture -> last_capture.wav\n"
        "    --wav=<file.wav>               Compare recorded 16-bit WAV against 3D QM6 FEM\n"
        "    --save-sim-wav=<file.wav>      Export 3D QM6 synthesized strike WAV\n"
        "    --report-html=<file.html>      Write visual FFT vs 3D QM6 + WebAudio A/B report\n"
        "    --modes=14                     Number of 3D eigenmodes to solve\n"
        "    --self-test                    Run automated headless verification suite\n"
        "    --help                         Show this help\n");
}

bool parseFlagValue(const std::string& arg, const std::string& prefix, std::string& out_val) {
    if (arg.size() > prefix.size() && arg.compare(0u, prefix.size(), prefix) == 0) {
        out_val = arg.substr(prefix.size());
        return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc <= 1) {
        return runInteractiveMode();
    }

    ObjectSpec spec{};
    bool shape_set    = false;
    bool mat_set      = false;
    bool do_self_test = false;
    bool do_play      = false;
    bool do_mic       = false;
    float mic_sec     = 2.5f;
    std::string wav_path;
    std::string sim_wav_path;
    std::string report_html_path;
    std::string profile_str;

    // Track generic --t=<mm>, --tb=<mm> so they apply to whichever shape was selected
    bool has_t = false;
    double generic_t_mm = 0.0;
    bool has_tb = false;
    double generic_tb_mm = 0.0;
    bool has_d = false;
    double generic_d_mm = 0.0;
    bool has_h = false;
    double generic_h_mm = 0.0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string val;
        if (arg == "--help" || arg == "-h") {
            printHelp();
            return 0;
        } else if (arg == "--self-test") {
            do_self_test = true;
        } else if (arg == "--play") {
            do_play = true;
        } else if (arg == "--mic") {
            do_mic = true;
        } else if (parseFlagValue(arg, "--shape=", val)) {
            const std::string v = toLowerCopy(val);
            if (v == "glass" || v == "wine" || v == "tumbler") {
                spec.shape = ShapeKind::Glass;
            } else if (v == "bar" || v == "ruler" || v == "knife" || v == "blade") {
                spec.shape = ShapeKind::Bar;
            } else if (v == "bowl" || v == "singing_bowl") {
                spec.shape = ShapeKind::Bowl;
            } else if (v == "bell") {
                spec.shape = ShapeKind::Bell;
            } else if (v == "profile" || v == "vessel" || v == "custom") {
                spec.shape = ShapeKind::Profile;
            } else {
                std::fprintf(stderr, "Unknown --shape=%s\n", val.c_str());
                return 2;
            }
            shape_set = true;
        } else if (parseFlagValue(arg, "--profile=", val)) {
            profile_str = val;
            if (!shape_set) {
                spec.shape = ShapeKind::Profile;
                shape_set = true;
            }
        } else if (parseFlagValue(arg, "--material=", val) || parseFlagValue(arg, "--mat=", val)) {
            const MaterialPreset* mp = findMaterial(val);
            if (!mp) {
                std::fprintf(stderr, "Unknown material '%s'\n", val.c_str());
                return 2;
            }
            spec.mat = *mp;
            mat_set = true;
        } else if (parseFlagValue(arg, "--bowl-style=", val)) {
            const std::string v = toLowerCopy(val);
            spec.bowl_style = (v == "cylindrical" || v == "cyl" || v == "terwagne")
                                  ? BowlStyle::Cylindrical : BowlStyle::Spherical;
        } else if (parseFlagValue(arg, "--d=", val)) {
            generic_d_mm = parseDoubleOrDefault(val, 75.0);
            has_d = true;
        } else if (parseFlagValue(arg, "--h=", val)) {
            generic_h_mm = parseDoubleOrDefault(val, 100.0);
            has_h = true;
        } else if (parseFlagValue(arg, "--t=", val)) {
            generic_t_mm = parseDoubleOrDefault(val, 2.5);
            has_t = true;
        } else if (parseFlagValue(arg, "--tb=", val)) {
            char* endp = nullptr;
            const double tb_v = std::strtod(val.c_str(), &endp);
            if (endp != val.c_str() && std::isfinite(tb_v) && tb_v >= 0.0) {
                generic_tb_mm = tb_v;
                has_tb = true;
            }
        } else if (parseFlagValue(arg, "--taper=", val)) {
            spec.glass_taper = parseDoubleOrDefault(val, 1.0);
        } else if (parseFlagValue(arg, "--l=", val)) {
            spec.bar_l_mm = parseDoubleOrDefault(val, 200.0);
        } else if (parseFlagValue(arg, "--w=", val)) {
            spec.bar_w_mm = parseDoubleOrDefault(val, 25.0);
        } else if (parseFlagValue(arg, "--r=", val)) {
            spec.bowl_r_mm = parseDoubleOrDefault(val, 75.0);
        } else if (parseFlagValue(arg, "--mic-sec=", val)) {
            mic_sec = static_cast<float>(std::clamp(parseDoubleOrDefault(val, 2.5), 0.5, 15.0));
        } else if (parseFlagValue(arg, "--wav=", val)) {
            wav_path = val;
        } else if (parseFlagValue(arg, "--save-sim-wav=", val)) {
            sim_wav_path = val;
        } else if (parseFlagValue(arg, "--report-html=", val)) {
            report_html_path = val;
        } else if (parseFlagValue(arg, "--modes=", val)) {
            spec.num_modes = static_cast<uint32_t>(std::clamp(std::atoi(val.c_str()), 4, 32));
        } else {
            std::fprintf(stderr, "Unrecognized argument: %s (use --help)\n", arg.c_str());
            return 2;
        }
    }

    if (do_self_test) {
        return runSelfTest();
    }

    // Apply shape-specific default materials when --material wasn't explicitly given
    if (shape_set && !mat_set) {
        switch (spec.shape) {
            case ShapeKind::Glass:   spec.mat = kMaterials[0]; break; // glass
            case ShapeKind::Bar:     spec.mat = kMaterials[4]; break; // steel
            case ShapeKind::Bowl:    spec.mat = kMaterials[3]; break; // stainless
            case ShapeKind::Bell:    spec.mat = kMaterials[8]; break; // bronze
            case ShapeKind::Profile: spec.mat = kMaterials[0]; break; // glass
        }
    }

    // Apply generic --d, --h, --t, --tb to active shape
    if (has_d) {
        if (spec.shape == ShapeKind::Bell) spec.bell_d_mm = generic_d_mm;
        else                               spec.glass_d_mm = generic_d_mm;
    }
    if (has_h) {
        if (spec.shape == ShapeKind::Bell)      spec.bell_h_mm = generic_h_mm;
        else if (spec.shape == ShapeKind::Bowl) spec.bowl_h_mm = generic_h_mm;
        else                                    spec.glass_h_mm = generic_h_mm;
    }
    if (has_t) {
        if (spec.shape == ShapeKind::Bar)       spec.bar_t_mm = generic_t_mm;
        else if (spec.shape == ShapeKind::Bowl) spec.bowl_t_mm = generic_t_mm;
        else if (spec.shape == ShapeKind::Bell) spec.bell_t_mm = generic_t_mm;
        else                                    spec.glass_t_mm = generic_t_mm;
    }
    if (has_tb) {
        if (spec.shape == ShapeKind::Profile) spec.profile_tb_mm = generic_tb_mm;
        else if (generic_tb_mm > 0.0)         spec.glass_tb_mm   = generic_tb_mm;
    }
    if (spec.shape == ShapeKind::Profile) {
        if (profile_str.empty()) {
            std::fprintf(stderr, "Error: --shape=profile requires --profile=z0:r0:t0,z1:r1:t1,...\n");
            return 2;
        }
        const double def_t = has_t ? generic_t_mm : 2.5;
        if (!parseProfileString(profile_str, def_t, spec.profile_pts)) {
            std::fprintf(stderr, "Error: invalid --profile string '%s' (expected ascending z0:r0:t0,z1:r1:t1,... in mm)\n",
                         profile_str.c_str());
            return 2;
        }
    }

    BuiltObject obj{};
    ModalResult modal{};
    std::vector<double> hit_amps;
    std::vector<PredictedPartial> partials;
    if (!solveObjectModal(spec, obj, modal, hit_amps, partials)) {
        std::fprintf(stderr, "Error: 3D QM6/EAS-9 modal solve failed.\n");
        return 1;
    }

    printPredictedTable(spec, obj, modal, partials);

    if (!sim_wav_path.empty()) {
        const AudioBuffer sim_buf = synthesizeSimulatedStrike(modal, hit_amps, 2.5);
        if (writeWav16(sim_wav_path, sim_buf.samples.data(), sim_buf.samples.size(), sim_buf.sample_rate, 1u)) {
            std::printf("  Saved simulated 3D strike WAV -> %s\n", sim_wav_path.c_str());
        } else {
            std::fprintf(stderr, "  [Error] Failed to write %s\n", sim_wav_path.c_str());
            return 1;
        }
    }

    if (do_play) {
        std::printf("  Playing 3D QM6 simulated strike...\n");
        if (!playSimulatedSoundRealtime(modal, hit_amps, 2.1)) {
            std::printf("  [Audio Note] Windows waveOut device unavailable.\n");
        }
    }

    const std::string effective_html = !report_html_path.empty()
        ? report_html_path
        : ((do_mic || !wav_path.empty()) ? "real_vs_sim.html" : "");

    if (!wav_path.empty()) {
        if (!runWavSession(wav_path, spec, obj, modal, partials, effective_html)) {
            return 1;
        }
    } else if (do_mic) {
        if (!runLiveMicSession(spec, obj, modal, partials, mic_sec, effective_html)) {
            return 1;
        }
    } else if (!report_html_path.empty()) {
        const AudioBuffer sim_buf = synthesizeSimulatedStrike(modal, hit_amps, 2.4);
        const StrikeAnalysis sim_an = analyzeStrikeAudio(sim_buf);
        const ModalMatchReport sim_m = compareRecordedToFemModes(sim_an, modal);
        if (writeComparisonHtmlReport(report_html_path, spec, obj, modal, partials,
                                      &sim_buf, &sim_an, &sim_m, "3D QM6 Forward Prediction")) {
            std::printf("  Visual report written -> %s\n",
                        std::filesystem::absolute(report_html_path).string().c_str());
        } else {
            std::fprintf(stderr, "  [Error] Failed to write HTML report: %s\n", report_html_path.c_str());
            return 1;
        }
    }

    return 0;
}
