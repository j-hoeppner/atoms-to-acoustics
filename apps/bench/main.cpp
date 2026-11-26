// ============================================================================
// "The Living Blade" — Flagship 3D Playable Interactive Showcase (apps/bench)
// ============================================================================
// Drives real 3D GPU SimEngine (cards/fe_c) + real 3D FP64 fem_3d QM6/EAS-9
// quasistatic sori warp & background 3D modal acoustics inside a daylight
// Vulkan 1.3 smithy workbench diorama with live cutaway, 100 um Metallograph
// + 5 nm 3D raymarched Bravais Lattice loupes, and live Fe-C CCT mini-diagram.
// ============================================================================

#include "engine/anvil_acoustics.h"
#include "engine/audio.h"
#include "engine/card.h"
#include "engine/fem_3d.h"
#include "engine/levels.h"
#include "engine/physical_bridge.h"
#include "engine/rhi.h"
#include "engine/sim.h"
#include "engine/sim_shared.h"
#include "engine/surface_nets.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <windowsx.h>
#include <mmsystem.h>
#endif

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace bench {

constexpr float kPi = 3.14159265358979323846f;
constexpr double kPiD = 3.14159265358979323846;
constexpr double kGasR = 8.314462618; // J/(mol*K)
constexpr double kStefanBoltzmann = 5.670374419e-8;

// ============================================================================
// 1. Minimal Linear Algebra & Orbit Camera
// ============================================================================

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
};

struct Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

inline float dot3(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline float len3(const Vec3& v) noexcept {
    return std::sqrt(dot3(v, v));
}

inline Vec3 norm3(const Vec3& v) noexcept {
    const float l = len3(v);
    return (l > 1e-12f) ? (v / l) : Vec3{0.0f, 1.0f, 0.0f};
}

struct Mat4 {
    // Column-major 4x4 (matches GLSL mat4)
    float m[16] = {};

    static Mat4 identity() noexcept {
        Mat4 r{};
        r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
        return r;
    }

    static Mat4 mul(const Mat4& a, const Mat4& b) noexcept {
        Mat4 r{};
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    s += a.m[k * 4 + row] * b.m[col * 4 + k];
                }
                r.m[col * 4 + row] = s;
            }
        }
        return r;
    }

    Vec4 mulVec(const Vec4& v) const noexcept {
        return {
            m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12] * v.w,
            m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13] * v.w,
            m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14] * v.w,
            m[3] * v.x + m[7] * v.y + m[11] * v.z + m[15] * v.w,
        };
    }

    static Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& up) noexcept {
        const Vec3 f = norm3(target - eye);
        const Vec3 s = norm3(cross3(f, up));
        const Vec3 u = cross3(s, f);
        Mat4 r = identity();
        r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -dot3(s, eye);
        r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -dot3(u, eye);
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] = dot3(f, eye);
        return r;
    }

    // Vulkan clip-space perspective (Y flipped for Vulkan NDC, depth [0, 1])
    static Mat4 perspectiveVulkan(float fovy_rad, float aspect, float z_near, float z_far) noexcept {
        const float f = 1.0f / std::tan(fovy_rad * 0.5f);
        Mat4 r{};
        r.m[0]  = f / std::max(aspect, 1e-4f);
        r.m[5]  = -f; // Vulkan NDC Y points down
        r.m[10] = z_far / (z_near - z_far);
        r.m[11] = -1.0f;
        r.m[14] = (z_near * z_far) / (z_near - z_far);
        return r;
    }

    static Mat4 invert(const Mat4& in) noexcept {
        // General 4x4 Gauss-Jordan inverse in double for precision
        double a[4][8]{};
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                a[r][c] = static_cast<double>(in.m[c * 4 + r]);
            }
            a[c][4 + c] = 1.0;
        }
        for (int col = 0; col < 4; ++col) {
            int piv = col;
            double best = std::abs(a[col][col]);
            for (int r = col + 1; r < 4; ++r) {
                if (std::abs(a[r][col]) > best) {
                    best = std::abs(a[r][col]);
                    piv = r;
                }
            }
            if (best < 1e-18) return identity();
            if (piv != col) {
                for (int k = 0; k < 8; ++k) std::swap(a[col][k], a[piv][k]);
            }
            const double inv_p = 1.0 / a[col][col];
            for (int k = 0; k < 8; ++k) a[col][k] *= inv_p;
            for (int r = 0; r < 4; ++r) {
                if (r == col) continue;
                const double f = a[r][col];
                for (int k = 0; k < 8; ++k) a[r][k] -= f * a[col][k];
            }
        }
        Mat4 out{};
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                out.m[c * 4 + r] = static_cast<float>(a[r][4 + c]);
            }
        }
        return out;
    }
};

struct OrbitCamera {
    Vec3 target = {0.0f, 0.055f, 0.0f};
    float yaw = 0.42f;
    float pitch = 0.42f;
    float distance = 0.54f;
    float fovy_rad = 38.0f * kPi / 180.0f;

    Vec3 eye() const noexcept {
        const float cp = std::cos(pitch);
        return {
            target.x + distance * std::sin(yaw) * cp,
            target.y + distance * std::sin(pitch),
            target.z + distance * std::cos(yaw) * cp,
        };
    }

    Mat4 viewMatrix() const noexcept {
        return Mat4::lookAt(eye(), target, {0.0f, 1.0f, 0.0f});
    }

    Mat4 viewProj(float aspect) const noexcept {
        return Mat4::mul(Mat4::perspectiveVulkan(fovy_rad, aspect, 0.01f, 20.0f), viewMatrix());
    }

    void snapPreset(int preset) noexcept {
        if (preset == 1) {
            // 3/4 Elevated Daylight Smithy Workbench
            target = {0.0f, 0.055f, 0.0f};
            yaw = 0.36f;
            pitch = 0.40f;
            distance = 0.56f;
        } else if (preset == 2) {
            // Top-Down Overview (Hearth | Anvil | Tank)
            target = {0.0f, 0.03f, 0.0f};
            yaw = 0.0f;
            pitch = 1.38f;
            distance = 0.72f;
        } else if (preset == 3) {
            // Cutaway Hero Close-Up (angled to show curved blade + exposed interior cross-section)
            target = {-0.015f, 0.068f, 0.0f};
            yaw = 0.54f;
            pitch = 0.28f;
            distance = 0.30f;
        }
    }

    void snapBellPreset(int preset) noexcept {
        if (preset == 1) {
            // 3/4 Daylight 3D Bell Pit Hero View
            target = {0.0f, 0.085f, 0.0f};
            yaw = 0.52f;
            pitch = 0.36f;
            distance = 0.70f;
        } else if (preset == 2) {
            // Top-Down Bell Pit Overview (crown, sprue & 3D Luftpfeifen vents)
            target = {0.0f, 0.06f, 0.0f};
            yaw = 0.0f;
            pitch = 1.30f;
            distance = 0.78f;
        } else if (preset == 3) {
            // Cutaway Hero Close-Up (full 3D bell, crown, continuous dome cope, 3D Luftpfeifen vents, crack & cutaway!)
            target = {-0.01f, 0.115f, 0.0f};
            yaw = 0.62f;
            pitch = 0.30f;
            distance = 0.78f;
        }
    }
};

// ============================================================================
// 2. Shared GPU Vertex & Uniform Structs (matching shaders/bench_common.glsl)
// ============================================================================

struct alignas(16) SceneUbo {
    Mat4 viewProj;
    Mat4 invViewProj;
    Vec4 camPosTime;
    Vec4 sunDirIntensity;
    Vec4 glowPosPower;
    Vec4 clipPlane;
    Vec4 tankBoundsMin;
    Vec4 tankBoundsMax;
    Vec4 viewportParams;
    Vec4 loupeCenterRad;
    Vec4 cursorMicro0;
    Vec4 cursorMicro1;
    Vec4 cursorStrain0;
    Vec4 cursorStrain1;
    Vec4 cursorStrain2;
    Vec4 hudTelemetry0;
    Vec4 hudTelemetry1;
    Vec4 cctMeta;
    Vec4 cctPoints[32];
    Vec4 fiberForge;
    Vec4 bellMeta;
    Vec4 bellPartials0;
    Vec4 bellPartials1;
};
static_assert(sizeof(SceneUbo) == 960, "SceneUbo must match std140 layout (960 B)");

struct SurfaceVertex {
    Vec4 pos_mat;    // xyz = world pos [m], w = matId
    Vec4 nrm_stress; // xyz = normal, w = stress_MPa
    Vec4 x0_grain;   // xyz = material rest X0 [m], w = ln_d_um
    Vec4 phys0;      // x=T_K, y=f_mart, z=f_pearl, w=f_aust
    Vec4 phys1;      // x=oxide_nm, y=clay_mask, z=damage, w=aux/modal
};
static_assert(sizeof(SurfaceVertex) == 80);

struct FxVertex {
    Vec4 pos_kind;   // xyz = world pos, w = kind (0=glass, 1=liquid, 2=steam, 3=ember)
    Vec4 nrm_alpha;  // xyz = normal or billboard uv.xy + radius, w = alpha
    Vec4 color_temp; // rgb = tint, w = T_K
};
static_assert(sizeof(FxVertex) == 48);

struct HudVertex {
    Vec4 pos_uv;     // xy = pixel pos, zw = uv
    Vec4 color;      // rgba
    float mode;      // 0=rect, 1=glyph, 2=CCT mini-diagram
    float pad[3];
};
static_assert(sizeof(HudVertex) == 48);

// ============================================================================
// 3. Runtime Asset Resolver & Minimal 5x7 Crisp Bitmap Font Atlas
// ============================================================================

std::filesystem::path getExeDir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH]{};
    const DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return std::filesystem::path(buf).parent_path();
    }
#endif
    return std::filesystem::current_path();
}

std::filesystem::path resolveAssetPath(const std::filesystem::path& rel) {
    if (rel.is_absolute() && std::filesystem::exists(rel)) return rel;
    if (std::filesystem::exists(rel)) return rel;
    const auto exe_dir = getExeDir();
    const std::filesystem::path bases[] = {
        exe_dir,
        exe_dir.parent_path(),
        exe_dir.parent_path().parent_path(),
        exe_dir.parent_path().parent_path().parent_path(),
        std::filesystem::current_path(),
        std::filesystem::current_path().parent_path(),
        std::filesystem::current_path().parent_path().parent_path(),
    };
    for (const auto& b : bases) {
        if (!b.empty() && std::filesystem::exists(b / rel)) {
            return b / rel;
        }
    }
    return rel;
}

// 5x7 crisp bitmap font (ASCII 32..95 uppercase + digits + symbols; lowercase mapped to upper)
struct BitmapFont {
    static constexpr uint32_t kCols = 16u;
    static constexpr uint32_t kRows = 6u;
    static constexpr uint32_t kCellW = 8u;
    static constexpr uint32_t kCellH = 8u;
    static constexpr uint32_t kAtlasW = kCols * kCellW; // 128
    static constexpr uint32_t kAtlasH = kRows * kCellH; // 48

    static std::array<uint8_t, 7> glyphRows(char ch) noexcept {
        if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
        switch (ch) {
        case '0': return {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E};
        case '1': return {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case '2': return {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F};
        case '3': return {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E};
        case '4': return {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02};
        case '5': return {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E};
        case '6': return {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E};
        case '7': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08};
        case '8': return {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E};
        case '9': return {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C};
        case 'A': return {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        case 'B': return {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E};
        case 'C': return {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E};
        case 'D': return {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C};
        case 'E': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F};
        case 'F': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10};
        case 'G': return {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F};
        case 'H': return {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        case 'I': return {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case 'J': return {0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C};
        case 'K': return {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11};
        case 'L': return {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F};
        case 'M': return {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11};
        case 'N': return {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11};
        case 'O': return {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'P': return {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10};
        case 'Q': return {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D};
        case 'R': return {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11};
        case 'S': return {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E};
        case 'T': return {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
        case 'U': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'V': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04};
        case 'W': return {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11};
        case 'X': return {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11};
        case 'Y': return {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04};
        case 'Z': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F};
        case '.': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C};
        case ',': return {0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08};
        case ':': return {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00};
        case '-': return {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
        case '+': return {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00};
        case '/': return {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10};
        case '%': return {0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03};
        case '(': return {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02};
        case ')': return {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08};
        case '[': return {0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E};
        case ']': return {0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E};
        case '=': return {0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00};
        case '|': return {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
        case '!': return {0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04};
        case '\'': return {0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00};
        case '<': return {0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02};
        case '>': return {0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08};
        case '*': return {0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00};
        case '?': return {0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04};
        case '_': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F};
        case '&': return {0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D};
        case '#': return {0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A};
        default:  return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
        }
    }

    static std::vector<uint8_t> buildAtlas() {
        std::vector<uint8_t> pixels(kAtlasW * kAtlasH, 0u);
        for (uint32_t code = 32u; code < 128u; ++code) {
            const uint32_t idx = code - 32u;
            const uint32_t gx = idx % kCols;
            const uint32_t gy = idx / kCols;
            if (gy >= kRows) continue;
            const auto rows = glyphRows(static_cast<char>(code));
            for (uint32_t r = 0; r < 7u; ++r) {
                for (uint32_t c = 0; c < 5u; ++c) {
                    if ((rows[r] & (1u << (4u - c))) != 0u) {
                        const uint32_t px = gx * kCellW + 1u + c;
                        const uint32_t py = gy * kCellH + r;
                        pixels[py * kAtlasW + px] = 255u;
                    }
                }
            }
        }
        return pixels;
    }
};

// ============================================================================
// 4. "The Living Blade" Real 3D Physics Core (cards/fe_c + SimEngine + fem_3d)
// ============================================================================

enum class BladeStation : int {
    Anvil = 0,  // Center workbench (clay brush, cutaway, modal strike)
    Hearth = 1, // Left glowing coals (~1165 K austenitizing)
    Quench = 2, // Right glass water/oil quench tank (Leidenfrost/Nukiyama)
    Temper = 3, // Hovering above warm embers (~535 K temper & oxide growth)
};

enum class QuenchMedium : int {
    Water = 0,
    Oil = 1,
};

enum class ActiveBench : int {
    LivingBlade = 0, // F1: The Living Blade + 3D Forging Hammer
    BellPit = 1,     // F2: The 3D Bell Pit + 18 Historical Commissions + Luftpfeifen Vents
    Crucible = 2,    // F3: The Live 3D Crucible & Free-Form Matter Sandbox (GPU Surface Nets + Fe-Ti AMLP)
};

enum class ToolMode : int {
    Inspect = 0,
    ClayBrush = 1,
    Cutaway = 2,
    Strike = 3,
    ForgeHammer = 4,
    VentPunch = 5,
};

struct FeCKineticsParams {
    double x_c_wt = 0.80;
    double A1_K = 1000.15;
    double Ms_K = 473.75;
    double km_alpha = 0.011;
    double bain_dv_v = 0.041;
    double bain_ca_slope = 0.045;
    double pearl_n = 2.5;
    double pearl_T_nose = 823.15;
    double pearl_tau_nose = 0.85;
    double bain_T_nose = 680.15;
    double bain_tau_nose = 4.5;
    double Q_temper = 165000.0;
    double tau0_temper = 1e-12;
    double Q_gg = 190000.0;
    double k0_gg = 0.025;
    double d0_um = 20.0;
    double Gc_untempered = 2200.0;
    double Gc_tempered = 14000.0;
    double Gc_pearlite = 45000.0;
    double q_inv_solid = 0.0004;
    double q_inv_mart = 0.00025;
};

struct BladeCellState {
    double T_K = 295.15;
    double f_aust = 0.0;
    double f_mart = 0.0;
    double f_pearl = 1.0;
    double pearl_inc = 0.0;     // Scheil additivity incubation fraction
    double ln_d_um = 2.9957;    // ln(20 um)
    double ln_rho_disl = 26.5;  // dislocation density ln(m^-2)
    double oxide_nm = 0.0;      // surface oxide film thickness [nm]
    double clay_mask = 0.0;     // 0=bare steel, 1=insulating loam clay coat
    double temper_frac = 0.0;   // 0=as-quenched brittle, 1=fully tempered
    double damage = 0.0;        // 0=intact, 1=cleavage crack
    double eps_p = 0.0;         // accumulated equivalent plastic forging strain
    uint32_t fiber_tex = 0u;    // 4-byte oct24 forging fiber axis | 8-bit strength (matches ParticleSoA::pc2_f[1])
    double stress_MPa = 0.0;    // max principal residual stress [MPa]
    double strain_H[9] = {};    // 3x3 elastic deformation gradient H = F - I (col-major)
};

struct FxParticle {
    Vec3 pos{};
    Vec3 vel{};
    float size = 0.006f;
    float life = 0.0f;
    float max_life = 1.0f;
    float temp_K = 400.0f;
    int kind = 2; // 2=steam, 3=ember
};

struct CctPoint {
    float log10_t = -1.5f;
    float T_K = 295.0f;
    float f_mart = 0.0f;
    float f_pearl = 1.0f;
};

class LivingBladeSim {
public:
    static constexpr uint32_t kNx = 32u;
    static constexpr uint32_t kNy = 6u;
    static constexpr uint32_t kNz = 2u;
    static constexpr double kBladeL = 0.250; // 250 mm
    static constexpr double kBladeW = 0.030; //  30 mm
    static constexpr double kBladeT = 0.006; //   6 mm spine tapering to 1.4 mm edge

    explicit LivingBladeSim(bool enable_validation, bool enable_realtime_audio = false, bool sync_init = true)
        : rhi_ctx_(engine::rhi::ContextDesc{
              .app_name = "living_blade_sim",
              .gpu_index = -1,
              .enable_validation = enable_validation,
              .require_validation = false,
              .verbose = false,
          }) {
        loadFeCCard();
        buildBladeHexMesh();
        initGpuSimEngine();
        startPersistentWorker();
        forging_acoustics_thread_ = std::thread([this]() {
            if (forging_acoustics_.initialize()) {
                forging_acoustics_ready_.store(true, std::memory_order_release);
            }
        });
        resetBlade(sync_init);
        if (enable_realtime_audio) {
            (void)audio_.startRealtime();
        }
    }

    ~LivingBladeSim() {
        stopWorkers();
        stopAudio();
    }

    LivingBladeSim(const LivingBladeSim&) = delete;
    LivingBladeSim& operator=(const LivingBladeSim&) = delete;

    uint32_t simValidationErrors() const noexcept { return rhi_ctx_.validationErrorCount(); }
    uint32_t simValidationWarnings() const noexcept { return rhi_ctx_.validationWarningCount(); }

    void stopWorkers() {
        {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            worker_stop_ = true;
            pending_quasistatic_ = false;
            pending_modal_ = false;
        }
        worker_cv_.notify_all();
        if (worker_thread_.joinable()) worker_thread_.join();
        if (forging_acoustics_thread_.joinable()) forging_acoustics_thread_.join();
    }

    void waitWorkersIdle() {
        std::unique_lock<std::mutex> lk(worker_mtx_);
        worker_done_cv_.wait(lk, [&]() { return !worker_busy_ && !pending_quasistatic_ && !pending_modal_; });
        pollCompletedFemResults();
    }

    void stopAudio() {
        audio_.setQuenchHeatFlux(0.0f);
        audio_.stopRealtime();
    }

    void resetBlade(bool sync_solve = false) {
        audio_.setQuenchHeatFlux(0.0f);
        (void)audio_.clearAllVoices();
        ++state_gen_;
        station_ = BladeStation::Anvil;
        billet_anvil_x_ = 0.0f;
        billet_roll_target_deg_ = 90.0f;
        billet_roll_cur_deg_ = 90.0f;
        blade_world_pos_ = stationAnchor(BladeStation::Anvil);
        sim_speed_ = 1.0f;
        sim_time_ = 0.0;
        quench_clock_ = 0.0;
        quench_clock_active_ = false;
        temper_target_K_ = 525.0;
        sori_mm_ = 0.0;
        peak_stress_MPa_ = 0.0;
        crack_count_ = 0;
        avg_mart_ = 0.0;
        max_T_K_ = 295.15;
        strike_timer_ = 0.0;
        strike_amp_ = 0.0;
        hammer_anim_ = 0.0;
        hammer_x_local_ = 0.0f;
        hammer_last_hot_ = false;
        forge_blows_hot_ = 0;
        forge_blows_cold_ = 0;
        max_eps_p_ = 0.0;
        min_grain_um_ = kin_.d0_um;
        avg_fiber_strength_ = 0.0;
        forge_t_scale_.fill(1.0);
        forge_w_scale_.fill(1.0);
        forge_x_scale_.fill(1.0);
        forge_bevel_scale_.fill(1.0);
        forged_blade_L_ = kBladeL;
        rebuildForgedBladeMesh();
        base_blade_mass_ = base_mesh_.totalMass();
        cct_trace_.clear();
        fx_particles_.clear();

        cells_.assign(kNx * kNy * kNz, BladeCellState{});
        for (auto& c : cells_) {
            c.T_K = 295.15;
            c.f_aust = 0.0;
            c.f_mart = 0.0;
            c.f_pearl = 1.0;
            c.ln_d_um = std::log(kin_.d0_um);
            c.ln_rho_disl = 26.5;
            c.eps_p = 0.0;
            c.fiber_tex = engine::packOct24Aux8(1.0f, 0.0f, 0.0f, 0u);
        }
        {
            std::lock_guard<std::mutex> lk(fem_mtx_);
            disp_u_.assign(base_mesh_.numDofs(), 0.0);
            has_pending_fem_out_ = false;
        }
        probe_elem_ = elemIdx(kNx / 2u, 1u, 0u);
        gpu_dirty_ = true;
        if (sync_solve) {
            syncParticlesToSimEngine(true);
            solveQuasistaticSync();
            solveModalSync();
            baseline_fund_hz_ = fund_hz_;
        } else {
            requestAsyncFem(true, true);
        }
    }

    // Full 3D Billet Rotation & Anvil Positioning
    void setBilletRollDeg(float deg) noexcept {
        float d = std::fmod(deg, 360.0f);
        if (d < 0.0f) d += 360.0f;
        billet_roll_target_deg_ = d;
    }
    void cycleBilletRoll() noexcept {
        if (billet_roll_target_deg_ < 10.0f)       billet_roll_target_deg_ = 20.0f;
        else if (billet_roll_target_deg_ < 55.0f)  billet_roll_target_deg_ = 90.0f;
        else if (billet_roll_target_deg_ < 135.0f) billet_roll_target_deg_ = 180.0f;
        else                                       billet_roll_target_deg_ = 0.0f;
    }
    void flipBillet180() noexcept {
        billet_roll_target_deg_ = std::fmod(billet_roll_target_deg_ + 180.0f, 360.0f);
    }
    float billetRollTargetDeg() const noexcept { return billet_roll_target_deg_; }
    float billetRollCurDeg() const noexcept { return billet_roll_cur_deg_; }
    const char* billetRollLabel() const noexcept {
        const float d = std::fmod(billet_roll_target_deg_ + 360.0f, 360.0f);
        if (d < 12.0f || d > 348.0f) return "FLAT 0 DEG";
        if (d < 45.0f)               return "BEVEL 20 DEG";
        if (d < 135.0f)              return "EDGE-UP 90 DEG";
        if (d < 225.0f)              return "FLIPPED 180 DEG";
        if (d < 315.0f)              return "EDGE-DN 270 DEG";
        return "FLAT 0 DEG";
    }
    void setBilletAnvilX(float x_m) noexcept {
        billet_anvil_x_ = std::clamp(x_m, -0.085f, 0.085f);
    }
    void slideBilletAnvilX(float dx_m) noexcept {
        setBilletAnvilX(billet_anvil_x_ + dx_m);
    }
    float billetAnvilX() const noexcept { return billet_anvil_x_; }

    Vec3 effectiveStationAnchor(BladeStation st) const noexcept {
        Vec3 a = stationAnchor(st);
        if (st == BladeStation::Anvil) {
            a.x += billet_anvil_x_;
        }
        return a;
    }

    // Rotate local cross-section (ly, lz) around longitudinal X-axis according to roll_deg:
    //   90 deg = upright on cutting edge/spine (classic cutaway/quench profile)
    //    0 deg = lying flat on broad face (+Z facing up under hammer)
    //   20 deg = bevel-forging tilt along cutting edge
    //  180 deg = flipped flat on opposite face (-Z facing up under hammer)
    static void rotateLocalYZ(float ly, float lz, float roll_deg, float& out_y, float& out_z) noexcept {
        const float y_c = 0.5f * static_cast<float>(kBladeW);
        const float dy = ly - y_c;
        const float alpha = (90.0f - roll_deg) * (kPi / 180.0f);
        const float ca = std::cos(alpha);
        const float sa = std::sin(alpha);
        const float ry = dy * ca + lz * sa;
        const float rz = -dy * sa + lz * ca;
        out_y = y_c + ry;
        out_z = rz;
    }

    static void invRotateLocalYZ(float wy, float wz, float roll_deg, float& out_ly, float& out_lz) noexcept {
        const float y_c = 0.5f * static_cast<float>(kBladeW);
        const float ry = wy - y_c;
        const float alpha = (90.0f - roll_deg) * (kPi / 180.0f);
        const float ca = std::cos(alpha);
        const float sa = std::sin(alpha);
        const float dy = ry * ca - wz * sa;
        const float lz = ry * sa + wz * ca;
        out_ly = y_c + dy;
        out_lz = lz;
    }

    static Vec3 stationAnchor(BladeStation st) noexcept {
        switch (st) {
        case BladeStation::Hearth: return {-0.33f, 0.095f, 0.0f};
        case BladeStation::Quench: return { 0.34f, 0.025f, 0.0f}; // submerged inside glass tank
        case BladeStation::Temper: return {-0.33f, 0.165f, 0.0f}; // hovering above warm embers
        case BladeStation::Anvil:
        default:                   return { 0.00f, 0.068f, 0.0f};
        }
    }

    static uint32_t elemIdx(uint32_t ix, uint32_t iy, uint32_t iz) noexcept {
        return (iz * kNy + iy) * kNx + ix;
    }

    // Calibrated Leidenfrost / Nukiyama boiling heat-transfer coefficient h(T) [W/(m^2*K)]
    double quenchHtc(double T_K, QuenchMedium med, double clay_mask) const noexcept {
        double h_bare = 25.0;
        if (med == QuenchMedium::Water) {
            if (T_K > 960.0) {
                // Agitated cold-water film boiling on thin steel edge (collapses rapidly below ~960 K)
                h_bare = 2400.0;
            } else if (T_K > 600.0) {
                // Transition boiling collapse -> steep Nukiyama rise past pearlite nose!
                const double u = (960.0 - T_K) / 360.0;
                h_bare = 2400.0 + 16600.0 * u * u;
            } else if (T_K > 400.0) {
                // Peak nucleate boiling (vigorous Leidenfrost steam bubbles)
                const double u = (T_K - 400.0) / 200.0;
                h_bare = 1200.0 + 17800.0 * std::sin(u * kPiD * 0.5);
            } else {
                h_bare = 1200.0;
            }
        } else {
            // Quench oil: gentler cooling avoids brittle cleavage cracks in un-clayed steel
            if (T_K > 920.0) {
                h_bare = 850.0;
            } else if (T_K > 600.0) {
                const double u = (920.0 - T_K) / 320.0;
                h_bare = 850.0 + 4200.0 * u * u;
            } else if (T_K > 420.0) {
                const double u = (T_K - 420.0) / 180.0;
                h_bare = 500.0 + 4550.0 * std::sin(u * kPiD * 0.5);
            } else {
                h_bare = 500.0;
            }
        }
        // Insulating yakiba-tsuchi loam clay (~2.8 mm, k ~ 0.42 W/mK -> R_clay ~ 0.0067 m^2K/W)
        const double r_clay = 0.0067 * std::clamp(clay_mask, 0.0, 1.0);
        return 1.0 / (1.0 / std::max(h_bare, 1.0) + r_clay);
    }

    // Paint clay along spine (preset or interactive raycast brush)
    void paintClaySpine(double y_threshold_m = 0.0115) {
        for (uint32_t iz = 0; iz < kNz; ++iz) {
            for (uint32_t iy = 0; iy < kNy; ++iy) {
                const double y_mid = (static_cast<double>(iy) + 0.5) * (kBladeW / static_cast<double>(kNy));
                for (uint32_t ix = 0; ix < kNx; ++ix) {
                    const double x_u = (static_cast<double>(ix) + 0.5) / static_cast<double>(kNx);
                    // Traditional gentle wavy gunome-midare hamon clay line
                    const double wave = 0.0022 * std::sin(x_u * 6.0 * kPiD);
                    const double mask = std::clamp((y_mid - (y_threshold_m + wave)) / 0.004, 0.0, 1.0);
                    cells_[elemIdx(ix, iy, iz)].clay_mask = std::max(cells_[elemIdx(ix, iy, iz)].clay_mask, mask);
                }
            }
        }
    }

    void paintClayAtLocal(const Vec3& local_p, float radius_m, bool mirror_z, bool erase = false) {
        const double dx = forged_blade_L_ / static_cast<double>(kNx);
        const double dy = kBladeW / static_cast<double>(kNy);
        for (uint32_t iz = 0; iz < kNz; ++iz) {
            const double cz = (iz == 0u) ? -0.0015 : 0.0015;
            for (uint32_t iy = 0; iy < kNy; ++iy) {
                const double cy = (static_cast<double>(iy) + 0.5) * dy;
                for (uint32_t ix = 0; ix < kNx; ++ix) {
                    const double cx = -0.5 * forged_blade_L_ + (static_cast<double>(ix) + 0.5) * dx;
                    const double dist_xy = std::hypot(cx - local_p.x, cy - local_p.y);
                    const double dist_z = mirror_z ? 0.0 : std::abs(cz - local_p.z);
                    const double d = std::hypot(dist_xy, dist_z);
                    if (d < static_cast<double>(radius_m)) {
                        const double w = 1.0 - d / static_cast<double>(radius_m);
                        auto& cm = cells_[elemIdx(ix, iy, iz)].clay_mask;
                        cm = erase ? std::max(0.0, cm - 0.8 * w) : std::min(1.0, cm + 0.85 * w);
                    }
                }
            }
        }
        // Auto-brake chronometer on tool interaction
        if (sim_speed_ > 1.0f) sim_speed_ = 1.0f;
    }

    // Interactive 3D Forging Hammer Blow at cursor/probe X station along the blade!
    // Physically thins & draws out 3D profile (strictly conserving volume), applies plastic strain eps_p,
    // raises dislocation density ln_rho_disl, triggers DRX grain refinement when hot (> 1050 K) vs
    // cold work-hardening & edge-crack risk when cold, tilts 4-byte fiber_tex, plays hot thud vs cold ring,
    // and updates live 3D QM6 FEM mesh & modal frequencies!
    void forgeHammerAt(float local_x_m, bool sync_solve = false) {
        if (station_ != BladeStation::Anvil) {
            station_ = BladeStation::Anvil;
            blade_world_pos_ = effectiveStationAnchor(BladeStation::Anvil);
        }
        if (sim_speed_ > 1.0f) sim_speed_ = 1.0f;

        const double half_L = 0.5 * forged_blade_L_;
        const double hit_x = std::clamp(static_cast<double>(local_x_m), -half_L * 0.90, half_L * 0.90);
        hammer_x_local_ = static_cast<float>(hit_x);
        hammer_anim_ = 1.0;

        // Compute current column center X positions
        std::array<double, kNx> col_cx{};
        double x_acc = 0.0;
        const double dx0 = kBladeL / static_cast<double>(kNx);
        for (uint32_t ix = 0; ix < kNx; ++ix) {
            const double dxi = dx0 * forge_x_scale_[ix];
            col_cx[ix] = (x_acc + 0.5 * dxi) - half_L;
            x_acc += dxi;
        }

        // Sample temperature at impact X station
        uint32_t best_ix = 0u;
        double best_dx = 1e9;
        for (uint32_t ix = 0; ix < kNx; ++ix) {
            const double d = std::abs(col_cx[ix] - hit_x);
            if (d < best_dx) { best_dx = d; best_ix = ix; }
        }
        double T_hit = 0.0;
        for (uint32_t iy = 0; iy < kNy; ++iy) {
            for (uint32_t iz = 0; iz < kNz; ++iz) {
                T_hit += cells_[elemIdx(best_ix, iy, iz)].T_K;
            }
        }
        T_hit /= static_cast<double>(kNy * kNz);
        const bool is_hot = (T_hit > 1050.0);
        hammer_last_hot_ = is_hot;
        if (is_hot) ++forge_blows_hot_;
        else        ++forge_blows_cold_;

        // Determine orientation-dependent forging mode from billet_roll_target_deg_:
        //   0 deg / 180 deg -> Flat on Face (thins thickness Z, draws length/width)
        //   20 deg          -> Edge Bevel   (tapers cutting edge bevel, widens edge)
        //   90 deg          -> Edge-Up      (narrows height Y, straightens curvature!)
        const float r_mod = std::fmod(billet_roll_target_deg_ + 360.0f, 360.0f);
        const bool mode_bevel = (r_mod >= 12.0f && r_mod <= 48.0f) || (r_mod >= 192.0f && r_mod <= 228.0f);
        const bool mode_edge_up = (r_mod >= 60.0f && r_mod <= 125.0f) || (r_mod >= 240.0f && r_mod <= 305.0f);

        bool new_cold_crack = false;
        const double sigma_x = 0.024; // ~48 mm hammer face impact footprint

        for (uint32_t ix = 0; ix < kNx; ++ix) {
            const double dist = col_cx[ix] - hit_x;
            const double g = std::exp(-0.5 * (dist / sigma_x) * (dist / sigma_x));
            if (g < 0.05) continue;

            if (mode_bevel) {
                // Striking Bevel (20 deg): tapers cutting-edge bevel sharper & flares blade width slightly
                const double bevel_drop = (is_hot ? 0.14 : 0.035) * g;
                forge_bevel_scale_[ix] = std::max(0.42, forge_bevel_scale_[ix] * (1.0 - bevel_drop));
                forge_t_scale_[ix] = std::max(0.48, forge_t_scale_[ix] * (1.0 - (is_hot ? 0.045 : 0.012) * g));
                forge_w_scale_[ix] = std::min(1.38, forge_w_scale_[ix] * (1.0 + (is_hot ? 0.040 : 0.010) * g));
                forge_x_scale_[ix] = 1.0 / (forge_t_scale_[ix] * forge_w_scale_[ix]);
            } else if (mode_edge_up) {
                // Striking Edge-Up (90 deg): narrows blade height (Y), thickens gently, straightens curvature
                const double narrow_frac = (is_hot ? 0.075 : 0.018) * g;
                forge_w_scale_[ix] = std::max(0.68, forge_w_scale_[ix] * (1.0 - narrow_frac));
                forge_t_scale_[ix] = std::min(1.22, forge_t_scale_[ix] * (1.0 + narrow_frac * 0.45));
                forge_x_scale_[ix] = 1.0 / (forge_t_scale_[ix] * forge_w_scale_[ix]);
            } else {
                // Striking Flat (0 deg / 180 deg): thins thickness (Z) and draws out length/width!
                const double thin_frac = (is_hot ? 0.115 : 0.026) * g;
                forge_t_scale_[ix] = std::max(0.48, forge_t_scale_[ix] * (1.0 - thin_frac));
                forge_w_scale_[ix] = std::pow(1.0 / forge_t_scale_[ix], 0.22);
                forge_x_scale_[ix] = 1.0 / (forge_t_scale_[ix] * forge_w_scale_[ix]);
            }

            for (uint32_t iy = 0; iy < kNy; ++iy) {
                const float y_frac = (static_cast<float>(iy) + 0.5f) / static_cast<float>(kNy);
                for (uint32_t iz = 0; iz < kNz; ++iz) {
                    auto& c = cells_[elemIdx(ix, iy, iz)];
                    const double d_eps = (is_hot ? 0.145 : 0.045) * g;
                    c.eps_p += d_eps;

                    // Hot Edge-Up straightening relaxes prior martensite/temper residual bending
                    if (mode_edge_up && is_hot) {
                        c.temper_frac = std::min(1.0, c.temper_frac + 0.35 * g);
                    }

                    if (c.T_K > 1050.0) {
                        c.ln_rho_disl = std::min(33.2, c.ln_rho_disl + 1.35 * d_eps);
                        const double ln_drx_target = std::log(6.5);
                        const double drx_alpha = std::clamp(0.55 * g, 0.0, 0.72);
                        c.ln_d_um = c.ln_d_um + (ln_drx_target - c.ln_d_um) * drx_alpha;
                        c.ln_rho_disl = std::max(27.2, c.ln_rho_disl - 0.35 * d_eps);
                        c.T_K = std::clamp(c.T_K + 14.0 * d_eps - 6.0 * g, 295.0, 1500.0);
                    } else {
                        c.ln_rho_disl = std::min(34.8, c.ln_rho_disl + 4.4 * d_eps);
                        const bool edge_zone = (iy <= 1u);
                        const bool brittle_risk = (c.f_mart > 0.30) || (c.T_K > 470.0 && c.T_K < 650.0) || (c.eps_p > 0.085);
                        if (brittle_risk && (edge_zone || c.f_mart > 0.35)) {
                            const double prev_d = c.damage;
                            c.damage = std::min(1.0, c.damage + (0.28 + 0.55 * c.f_mart) * g);
                            if (prev_d <= 0.35 && c.damage > 0.35) new_cold_crack = true;
                        }
                    }

                    float fx = 1.0f, fy = 0.0f, fz = 0.0f;
                    uint8_t s_u8 = 0u;
                    engine::unpackOct24Aux8(c.fiber_tex, fx, fy, fz, s_u8);
                    const float sign_x = (dist >= 0.0) ? 1.0f : -1.0f;
                    const float target_fy = 0.28f * (y_frac - 0.5f) * sign_x;
                    const Vec3 cur_dir{fx, fy, fz};
                    const Vec3 flow_dir = norm3(Vec3{1.0f, target_fy, 0.0f});
                    const float blend = std::clamp(0.45f * static_cast<float>(g), 0.0f, 0.85f);
                    const Vec3 next_dir = norm3(cur_dir * (1.0f - blend) + flow_dir * blend);
                    const float next_s = std::clamp(static_cast<float>(s_u8) / 255.0f + 0.32f * static_cast<float>(g), 0.0f, 1.0f);
                    c.fiber_tex = engine::packOct24Aux8(next_dir.x, next_dir.y, next_dir.z,
                                                        static_cast<uint8_t>(next_s * 255.0f + 0.5f));
                }
            }
        }

        probe_elem_ = elemIdx(best_ix, 1u, 0u);
        rebuildForgedBladeMesh();
        recomputeForgingTelemetry();

        const Vec3 impact_w = blade_world_pos_ + Vec3{hammer_x_local_, 0.018f, 0.0f};
        auto randf = [&]() -> float {
            fx_rng_ = fx_rng_ * 1664525u + 1013904223u;
            return static_cast<float>(fx_rng_ & 0xFFFFu) / 65535.0f;
        };
        const int n_sparks = is_hot ? 22 : 8;
        for (int k = 0; k < n_sparks && fx_particles_.size() < 260u; ++k) {
            FxParticle sp{};
            sp.kind = 3;
            sp.pos = impact_w + Vec3{(randf() - 0.5f) * 0.018f, randf() * 0.008f, (randf() - 0.5f) * 0.012f};
            const float ang = randf() * 2.0f * kPi;
            const float spd = (is_hot ? 0.35f : 0.22f) + randf() * 0.45f;
            sp.vel = {std::cos(ang) * spd, 0.18f + randf() * 0.30f, std::sin(ang) * spd};
            sp.size = 0.0028f + randf() * 0.0028f;
            sp.max_life = 0.30f + randf() * 0.38f;
            sp.temp_K = is_hot ? (1250.0f + randf() * 200.0f) : 1050.0f;
            fx_particles_.push_back(sp);
        }

        const float hit_temp_K = static_cast<float>(T_hit);
        const float anvil_hit_x_norm = std::clamp((blade_world_pos_.x + hammer_x_local_) / 0.155f, -1.0f, 1.0f);
        const float blow_energy = mode_bevel ? 0.85f : (mode_edge_up ? 0.95f : 1.15f);
        const bool is_flat_face = !mode_bevel;

        if (!forging_acoustics_ready_.load(std::memory_order_acquire) && sync_solve &&
            forging_acoustics_thread_.joinable()) {
            forging_acoustics_thread_.join();
        }
        if (forging_acoustics_ready_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(modal_mtx_);
            const engine::fem3d::ModalResult* billet_modal_ptr =
                (modal_result_.success && !modal_result_.modes.empty()) ? &modal_result_ : nullptr;
            (void)forging_acoustics_.triggerBlow(audio_,
                                                 billet_modal_ptr,
                                                 hit_temp_K,
                                                 anvil_hit_x_norm,
                                                 blow_energy,
                                                 is_flat_face,
                                                 ++blow_seed_);
        }
        if (new_cold_crack) {
            const float crack_pan = std::clamp((blade_world_pos_.x + hammer_x_local_) * 3.0f, -0.6f, 0.6f);
            (void)audio_.triggerCrackPing(0.95f, 4100.0f, crack_pan);
        }

        fem_dirty_ = true;
        gpu_dirty_ = true;
        if (sync_solve) {
            solveQuasistaticSync();
            solveModalSync();
            stepGpuSimEngine(2u);
        } else {
            // Coalescing persistent worker: NEVER .join() on UI thread!
            requestAsyncFem(true, true);
        }
    }

    // Advance 3D thermal diffusion + Leidenfrost/Nukiyama quench + Fe-C JMAK/KM kinetics
    void stepPhysics(double wall_dt, bool sync_fem = false) {
        // Apply any completed background QM6/EAS-9 quasistatic result cleanly on the main thread (ZERO cells_ data race!)
        pollCompletedFemResults();

        const double clamped_wall = std::clamp(wall_dt, 0.0, 0.05);
        const double phys_dt = clamped_wall * static_cast<double>(sim_speed_);
        sim_time_ += phys_dt;

        // Smoothly move blade toward active station anchor (including anvil X offset) & animate billet roll!
        const Vec3 target_pos = effectiveStationAnchor(station_);
        const float lerp_a = std::min(1.0f, static_cast<float>(clamped_wall * 9.0));
        blade_world_pos_ = blade_world_pos_ + (target_pos - blade_world_pos_) * lerp_a;

        // Shortest-arc smooth roll animation (0 deg <-> 20 deg <-> 90 deg <-> 180 deg)
        float droll = billet_roll_target_deg_ - billet_roll_cur_deg_;
        while (droll >  180.0f) droll -= 360.0f;
        while (droll < -180.0f) droll += 360.0f;
        billet_roll_cur_deg_ += droll * std::min(1.0f, static_cast<float>(clamped_wall * 12.0));
        if (std::abs(droll) < 0.05f) billet_roll_cur_deg_ = billet_roll_target_deg_;

        if (station_ == BladeStation::Quench && !quench_clock_active_) {
            quench_clock_active_ = true;
            quench_clock_ = 0.0;
            cct_trace_.clear();
            recordCctSample(0.03);
        } else if (station_ == BladeStation::Hearth) {
            quench_clock_active_ = false;
        }

        // Substepped 3D finite-volume thermal conduction & boundary convection (unconditionally stable)
        const double dx = kBladeL / static_cast<double>(kNx);
        const double dy = kBladeW / static_cast<double>(kNy);
        const double rho = fe_c_card_.rho;
        const double cp = fe_c_card_.specific_heat;
        const double k_cond = fe_c_card_.conductivity;
        const double dz_min = 0.0014;
        const double dt_max_diff = 0.14 * rho * cp * dz_min * dz_min / std::max(k_cond, 1.0);
        const int n_sub = std::clamp(static_cast<int>(std::ceil(phys_dt / std::max(dt_max_diff, 1e-4))), 1, 120);
        const double sub_dt = phys_dt / static_cast<double>(n_sub);

        std::vector<double> dT(cells_.size(), 0.0);
        double total_heat_flux_quench = 0.0;

        for (int s = 0; s < n_sub; ++s) {
            std::fill(dT.begin(), dT.end(), 0.0);

            for (uint32_t iz = 0; iz < kNz; ++iz) {
                for (uint32_t iy = 0; iy < kNy; ++iy) {
                    const double y_frac = (static_cast<double>(iy) + 0.5) / static_cast<double>(kNy);
                    const double local_t = 0.0014 + (kBladeT - 0.0014) * y_frac;
                    const double dz = local_t / static_cast<double>(kNz);
                    const double cell_vol = dx * dy * dz;
                    const double cell_mass = rho * cell_vol;
                    const double cap = std::max(cell_mass * cp, 1e-9);

                    for (uint32_t ix = 0; ix < kNx; ++ix) {
                        const uint32_t idx = elemIdx(ix, iy, iz);
                        const auto& c = cells_[idx];
                        double q_net = 0.0; // Watts

                        // 6-neighbor conservative conduction
                        if (ix + 1u < kNx) {
                            const uint32_t nb = elemIdx(ix + 1u, iy, iz);
                            const double q = k_cond * (dy * dz / dx) * (cells_[nb].T_K - c.T_K);
                            dT[idx] += (q * sub_dt) / cap;
                            dT[nb]  -= (q * sub_dt) / cap;
                        }
                        if (iy + 1u < kNy) {
                            const uint32_t nb = elemIdx(ix, iy + 1u, iz);
                            const double q = k_cond * (dx * dz / dy) * (cells_[nb].T_K - c.T_K);
                            dT[idx] += (q * sub_dt) / cap;
                            dT[nb]  -= (q * sub_dt) / cap;
                        }
                        if (iz + 1u < kNz) {
                            const uint32_t nb = elemIdx(ix, iy, iz + 1u);
                            const double q = k_cond * (dx * dy / dz) * (cells_[nb].T_K - c.T_K);
                            dT[idx] += (q * sub_dt) / cap;
                            dT[nb]  -= (q * sub_dt) / cap;
                        }

                        // Exposed surface area of this hex element
                        double area_ext = dx * dy; // outer side face (z=0 or z=kNz-1)
                        if (iy == 0u || iy == kNy - 1u) area_ext += dx * dz;
                        if (ix == 0u || ix == kNx - 1u) area_ext += dy * dz;

                        // Station thermal boundary condition
                        if (station_ == BladeStation::Hearth) {
                            const double T_hearth = 1175.0;
                            const double h_conv = 140.0 / (1.0 + 1.2 * c.clay_mask);
                            const double eps_rad = 0.82;
                            const double q_conv = h_conv * (T_hearth - c.T_K);
                            const double q_rad = eps_rad * kStefanBoltzmann * (std::pow(T_hearth, 4.0) - std::pow(c.T_K, 4.0));
                            q_net += (q_conv + q_rad) * area_ext;
                        } else if (station_ == BladeStation::Quench) {
                            const double T_bath = (medium_ == QuenchMedium::Water) ? 295.15 : 325.15;
                            const double h_eff = quenchHtc(c.T_K, medium_, c.clay_mask);
                            const double q_flux = h_eff * (T_bath - c.T_K);
                            q_net += q_flux * area_ext;
                            if (s == 0 && q_flux < 0.0) {
                                total_heat_flux_quench += (-q_flux) * area_ext;
                            }
                        } else if (station_ == BladeStation::Temper) {
                            const double h_temp = 135.0;
                            q_net += h_temp * (temper_target_K_ - c.T_K) * area_ext;
                        } else {
                            // Ambient workshop air + gentle radiation
                            const double T_amb = 295.15;
                            const double h_air = 18.0;
                            const double q_rad = 0.45 * kStefanBoltzmann * (std::pow(T_amb, 4.0) - std::pow(c.T_K, 4.0));
                            q_net += (h_air * (T_amb - c.T_K) + q_rad) * area_ext;
                        }

                        dT[idx] += (q_net * sub_dt) / cap;
                    }
                }
            }

            // Apply temperature update & exact Fe-C phase / grain / oxide kinetics
            for (size_t i = 0; i < cells_.size(); ++i) {
                auto& c = cells_[i];
                const double T_prev = c.T_K;
                c.T_K = std::clamp(c.T_K + dT[i], 290.0, 1550.0);
                advanceKinetics(c, T_prev, sub_dt);
            }
        }

        if (quench_clock_active_) {
            quench_clock_ += phys_dt;
            if (cct_trace_.empty() || (quench_clock_ > 0.035 &&
                std::abs(std::log10(quench_clock_) - cct_trace_.back().log10_t) > 0.085)) {
                recordCctSample(quench_clock_);
            }
        }

        // Compute summary telemetry
        double mart_sum = 0.0;
        double t_max = 295.0;
        int cracks = 0;
        for (const auto& c : cells_) {
            mart_sum += c.f_mart;
            t_max = std::max(t_max, c.T_K);
            if (c.damage > 0.35) ++cracks;
        }
        avg_mart_ = mart_sum / static_cast<double>(cells_.size());
        max_T_K_ = t_max;

        // Trigger auto-brake & crystalline quench crack *ping* if new quench crack appeared
        if (cracks > crack_count_) {
            const int new_cracks = cracks - crack_count_;
            if (sim_speed_ > 1.0f) {
                sim_speed_ = 1.0f;
            }
            const float ping_intensity = std::clamp(0.75f + 0.15f * static_cast<float>(new_cracks - 1), 0.75f, 1.35f);
            const float ping_hz = 3800.0f + 220.0f * static_cast<float>(cracks % 5);
            const float ping_pan = std::clamp(blade_world_pos_.x * 1.2f, -0.85f, 0.85f);
            (void)audio_.triggerCrackPing(ping_intensity, ping_hz, ping_pan);
            fem_dirty_ = true;
        }
        crack_count_ = cracks;

        // Modulate continuous Leidenfrost steam hiss with live boiling heat flux during quenching
        float steam_flux_01 = 0.0f;
        if (station_ == BladeStation::Quench && total_heat_flux_quench > 25.0) {
            const double norm_flux = total_heat_flux_quench / (total_heat_flux_quench + 8500.0);
            const double medium_scale = (medium_ == QuenchMedium::Water) ? 1.0 : 0.62;
            steam_flux_01 = static_cast<float>(std::clamp(norm_flux * medium_scale, 0.0, 1.0));
        }
        audio_.setQuenchHeatFlux(steam_flux_01, std::clamp(blade_world_pos_.x * 1.2f, -0.85f, 0.85f));

        // Emit steam bubbles during quench & hearth embers
        updateParticlesFx(clamped_wall, total_heat_flux_quench);

        // Advance strike modal vibration & 3D forging hammer swing animation
        if (strike_amp_ > 1e-4) {
            strike_timer_ += clamped_wall;
            strike_amp_ *= std::exp(-clamped_wall * 1.65);
        }
        if (hammer_anim_ > 0.0) {
            hammer_anim_ = std::max(0.0, hammer_anim_ - clamped_wall * 3.1);
        }

        // Trigger amortized 3D QM6/EAS-9 FEM sori & modal solve on persistent worker (ZERO UI-thread stalls!)
        fem_cooldown_ -= clamped_wall;
        if (sync_fem) {
            solveQuasistaticSync();
        } else if (fem_cooldown_ <= 0.0) {
            const bool state_changed =
                std::abs(avg_mart_ - last_fem_mart_) > 0.008 ||
                std::abs(max_T_K_ - last_fem_max_T_) > 18.0 ||
                fem_dirty_;
            if (state_changed) {
                requestAsyncFem(true, true);
                fem_cooldown_ = 0.14;
                fem_dirty_ = false;
                gpu_dirty_ = true;
            }
        }
    }

    // Strike the blade -> excites live 3D Chladni vibration & ModalAudioEngine (ZERO blocking GPU sync!)
    void strikeBlade(Vec3 local_hit = {0.04f, 0.015f, 0.0f}, Vec3 local_nrm = {0.0f, 0.0f, 1.0f}) {
        strike_timer_ = 0.0;
        strike_amp_ = 1.0;
        if (sim_speed_ > 1.0f) sim_speed_ = 1.0f;

        {
            std::lock_guard<std::mutex> lk(modal_mtx_);
            const size_t nm = modal_result_.modes.size();
            mode_weights_.assign(nm, 0.0);
            const engine::fem3d::Vec3d hp{local_hit.x + 0.5 * kBladeL, local_hit.y, local_hit.z};
            const engine::fem3d::Vec3d hn{local_nrm.x, local_nrm.y, local_nrm.z};
            double max_w = 1e-9;
            for (size_t k = 0; k < nm; ++k) {
                if (modal_result_.modes[k].phi.size() == base_mesh_.numDofs()) {
                    mode_weights_[k] = engine::fem3d::computeHitAmplitude(base_mesh_, modal_result_.modes[k], hp, hn);
                } else {
                    mode_weights_[k] = 1.0 / (1.0 + 0.4 * static_cast<double>(k));
                }
                max_w = std::max(max_w, mode_weights_[k]);
            }
            for (double& w : mode_weights_) w /= max_w;

            if (modal_result_.success && !modal_result_.modes.empty()) {
                engine::audio::StrikeParams sp{};
                sp.gain = 0.72f;
                sp.mallet_hardness = 0.88f;
                sp.pan = std::clamp(blade_world_pos_.x * 1.4f, -0.85f, 0.85f);
                sp.normalize_amps = true;
                sp.replace_bank = false;
                sp.impact_click_gain = 0.22f;
                sp.impact_bright_hz = 5200.0f;
                sp.impact_decay_ms = 0.55f;
                sp.impact_seed = ++blow_seed_;
                (void)audio_.strike(modal_result_, mode_weights_, sp);
            }
        }
        requestAsyncFem(false, true);
    }

    void solveQuasistaticSync() {
        waitWorkersIdle();
        FemSnapshot snap = buildFemSnapshot();
        auto out = computeQuasistaticOnSnapshot(snap);
        if (out.valid) {
            applyFemOutputOnMainThread(out);
        }
    }

    void solveModalSync() {
        waitWorkersIdle();
        engine::fem3d::HexMesh mesh = buildActiveFemMesh();
        engine::fem3d::ModalOptions opts;
        opts.num_modes = 8u;
        opts.formulation = engine::fem3d::ElementFormulation::QM6_EAS9;
        opts.free_free = true;
        auto res = engine::fem3d::solveModal(mesh, {}, opts);
        applyModalResult(std::move(res));
    }

    void requestAsyncFem(bool do_quasistatic, bool do_modal) {
        FemSnapshot snap = buildFemSnapshot();
        last_fem_mart_ = avg_mart_;
        last_fem_max_T_ = max_T_K_;
        {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            pending_snap_ = std::move(snap);
            if (do_quasistatic) pending_quasistatic_ = true;
            if (do_modal)       pending_modal_ = true;
        }
        worker_cv_.notify_one();
    }

    void stepGpuSimEngine(uint32_t substeps) {
        std::lock_guard<std::mutex> lk(rhi_mtx_);
        if (!sim_engine_) return;
        syncParticlesToSimEngineLocked(false);
        sim_engine_->stepSubsteps(substeps, 2.5e-7, substeps);
        last_counters_ = sim_engine_->computeStatsAndReadCounters();
    }

    // Build deformed & 3D-rotated Living Blade surface mesh + optional solid interior cutaway cap
    void buildBladeRenderMeshes(std::vector<SurfaceVertex>& out_surface,
                                std::vector<SurfaceVertex>& out_cap,
                                bool cutaway_active,
                                float slice_t_norm) {
        std::vector<double> u_copy;
        {
            std::lock_guard<std::mutex> lk(fem_mtx_);
            u_copy = disp_u_;
        }

        // Compute live 3D modal Chladni vibration displacement per node
        std::vector<Vec3> modal_disp(base_mesh_.numNodes(), Vec3{0.0f, 0.0f, 0.0f});
        std::vector<float> modal_amp_node(base_mesh_.numNodes(), 0.0f);
        if (strike_amp_ > 1e-4) {
            std::lock_guard<std::mutex> lk(modal_mtx_);
            const size_t nm = std::min<size_t>(modal_result_.modes.size(), 4u);
            for (size_t k = 0; k < nm; ++k) {
                const auto& mode = modal_result_.modes[k];
                if (mode.phi.size() != base_mesh_.numDofs()) continue;
                const double w_hit = (k < mode_weights_.size()) ? mode_weights_[k] : (k == 0 ? 1.0 : 0.35);
                const double vis_omega = 18.0 + 11.0 * static_cast<double>(k);
                const double env = strike_amp_ * w_hit * std::exp(-mode.zeta * mode.omega * strike_timer_ * 0.25);
                const double phase = std::sin(vis_omega * strike_timer_);
                double max_phi = 1e-12;
                for (double v : mode.phi) max_phi = std::max(max_phi, std::abs(v));
                const double scale = (0.0028 * env * phase) / max_phi;
                for (uint32_t i = 0; i < base_mesh_.numNodes(); ++i) {
                    const float mx = static_cast<float>(mode.phi[3u * i + 0u] * scale);
                    const float my = static_cast<float>(mode.phi[3u * i + 1u] * scale);
                    const float mz = static_cast<float>(mode.phi[3u * i + 2u] * scale);
                    modal_disp[i] += Vec3{mx, my, mz};
                    modal_amp_node[i] = std::max(modal_amp_node[i], static_cast<float>(std::abs(mz) / 0.0022));
                }
            }
        }

        // Deformed & rotated world positions around blade_world_pos_
        const uint32_t nn = base_mesh_.numNodes();
        std::vector<Vec3> pos_w(nn);
        std::vector<Vec3> x0_n(nn);
        float min_wy = 1e9f;
        for (uint32_t i = 0; i < nn; ++i) {
            const auto& p = base_mesh_.nodes[i];
            const double ux = (3u * i + 0u < u_copy.size()) ? u_copy[3u * i + 0u] : 0.0;
            const double uy = (3u * i + 1u < u_copy.size()) ? u_copy[3u * i + 1u] : 0.0;
            const double uz = (3u * i + 2u < u_copy.size()) ? u_copy[3u * i + 2u] : 0.0;
            const float lx = static_cast<float>(p.x - 0.5 * forged_blade_L_ + ux) + modal_disp[i].x;
            const float ly = static_cast<float>(p.y + uy - mean_uy_) + modal_disp[i].y;
            const float lz = static_cast<float>(p.z + uz) + modal_disp[i].z;
            float ry = 0.0f, rz = 0.0f;
            rotateLocalYZ(ly, lz, billet_roll_cur_deg_, ry, rz);
            pos_w[i] = {
                blade_world_pos_.x + lx,
                blade_world_pos_.y + ry,
                blade_world_pos_.z + rz,
            };
            min_wy = std::min(min_wy, pos_w[i].y);
            x0_n[i] = {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
        }

        // Keep bottom of rotated blade seated cleanly on the anvil top face (y = 0.067 m) at any roll angle!
        if (station_ == BladeStation::Anvil) {
            const float dy_seat = 0.067f - min_wy;
            last_anvil_seat_dy_ = dy_seat;
            for (auto& pw : pos_w) pw.y += dy_seat;
        } else {
            last_anvil_seat_dy_ = 0.0f;
        }

        // Average per-element physics to nodes for smooth shading
        struct NodePhys {
            float T_K = 0.0f, f_mart = 0.0f, f_pearl = 0.0f, f_aust = 0.0f;
            float oxide_nm = 0.0f, clay = 0.0f, damage = 0.0f, stress = 0.0f, ln_d = 0.0f;
            float wt = 0.0f;
        };
        std::vector<NodePhys> np(nn);
        for (uint32_t e = 0; e < base_mesh_.numElements(); ++e) {
            const auto& he = base_mesh_.elements[e];
            const auto& c = cells_[e];
            for (int a = 0; a < 8; ++a) {
                auto& acc = np[he.nodes[a]];
                acc.T_K      += static_cast<float>(c.T_K);
                acc.f_mart   += static_cast<float>(c.f_mart);
                acc.f_pearl  += static_cast<float>(c.f_pearl);
                acc.f_aust   += static_cast<float>(c.f_aust);
                acc.oxide_nm += static_cast<float>(c.oxide_nm);
                acc.clay     += static_cast<float>(c.clay_mask);
                acc.damage   += static_cast<float>(c.damage);
                acc.stress   += static_cast<float>(c.stress_MPa);
                acc.ln_d     += static_cast<float>(c.ln_d_um);
                acc.wt       += 1.0f;
            }
        }
        for (auto& acc : np) {
            if (acc.wt > 0.0f) {
                const float inv = 1.0f / acc.wt;
                acc.T_K *= inv; acc.f_mart *= inv; acc.f_pearl *= inv; acc.f_aust *= inv;
                acc.oxide_nm *= inv; acc.clay *= inv; acc.damage *= inv; acc.stress *= inv; acc.ln_d *= inv;
            }
        }

        auto emitQuad = [&](uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
            const Vec3 n = norm3(cross3(pos_w[i1] - pos_w[i0], pos_w[i2] - pos_w[i0]));
            const uint32_t tris[6] = {i0, i1, i2, i0, i2, i3};
            for (uint32_t vi : tris) {
                const auto& a = np[vi];
                SurfaceVertex v{};
                v.pos_mat    = {pos_w[vi].x, pos_w[vi].y, pos_w[vi].z, 0.0f}; // matId = 0 (blade steel)
                v.nrm_stress = {n.x, n.y, n.z, a.stress};
                v.x0_grain   = {x0_n[vi].x, x0_n[vi].y, x0_n[vi].z, a.ln_d};
                v.phys0      = {a.T_K, a.f_mart, a.f_pearl, a.f_aust};
                v.phys1      = {a.oxide_nm, a.clay, a.damage, modal_amp_node[vi]};
                out_surface.push_back(v);
            }
        };

        // Emit all exterior boundary faces of the 32x6x2 hex blade
        for (uint32_t iz = 0; iz < kNz; ++iz) {
            for (uint32_t iy = 0; iy < kNy; ++iy) {
                for (uint32_t ix = 0; ix < kNx; ++ix) {
                    const auto& n = base_mesh_.elements[elemIdx(ix, iy, iz)].nodes;
                    if (iz == 0u)      emitQuad(n[0], n[3], n[2], n[1]); // -Z side
                    if (iz == kNz - 1) emitQuad(n[4], n[5], n[6], n[7]); // +Z side
                    if (iy == 0u)      emitQuad(n[0], n[1], n[5], n[4]); // cutting edge -Y
                    if (iy == kNy - 1) emitQuad(n[3], n[7], n[6], n[2]); // spine +Y
                    if (ix == 0u)      emitQuad(n[0], n[4], n[7], n[3]); // tang -X
                    if (ix == kNx - 1) emitQuad(n[1], n[2], n[6], n[5]); // tip +X
                }
            }
        }

        // Solid interior cutaway cross-section cap at exact slice_t_norm in [0.05, 0.95]
        if (cutaway_active) {
            const float f_ix = std::clamp(slice_t_norm, 0.04f, 0.96f) * static_cast<float>(kNx);
            const uint32_t ix = std::min<uint32_t>(static_cast<uint32_t>(f_ix), kNx - 1u);
            const float alpha = std::clamp(f_ix - static_cast<float>(ix), 0.0f, 1.0f);

            // Sample (kNy + 1) x (kNz + 1) cross-section grid interpolated along x between ix and ix+1
            const uint32_t ny1 = kNy + 1u;
            const uint32_t nz1 = kNz + 1u;
            auto nodeAt = [](uint32_t x, uint32_t y, uint32_t z) -> uint32_t {
                return (z * (kNy + 1u) + y) * (kNx + 1u) + x;
            };

            std::vector<SurfaceVertex> slice_grid(ny1 * nz1);
            for (uint32_t iz = 0; iz < nz1; ++iz) {
                for (uint32_t iy = 0; iy < ny1; ++iy) {
                    const uint32_t na = nodeAt(ix, iy, iz);
                    const uint32_t nb = nodeAt(ix + 1u, iy, iz);
                    const Vec3 p = pos_w[na] * (1.0f - alpha) + pos_w[nb] * alpha;
                    const Vec3 x0 = x0_n[na] * (1.0f - alpha) + x0_n[nb] * alpha;
                    const auto& pa = np[na];
                    const auto& pb = np[nb];
                    auto mixf = [&](float a, float b) { return a * (1.0f - alpha) + b * alpha; };

                    const float u_y = static_cast<float>(iy) / static_cast<float>(kNy);
                    const float u_z = static_cast<float>(iz) / static_cast<float>(kNz);
                    const float rim = std::min(std::min(u_y, 1.0f - u_y), std::min(u_z, 1.0f - u_z));

                    SurfaceVertex sv{};
                    sv.pos_mat    = {p.x, p.y, p.z, rim};
                    sv.nrm_stress = {1.0f, 0.0f, 0.0f, mixf(pa.stress, pb.stress)};
                    sv.x0_grain   = {x0.x, x0.y, x0.z, mixf(pa.ln_d, pb.ln_d)};
                    sv.phys0      = {mixf(pa.T_K, pb.T_K), mixf(pa.f_mart, pb.f_mart),
                                     mixf(pa.f_pearl, pb.f_pearl), mixf(pa.f_aust, pb.f_aust)};
                    sv.phys1      = {mixf(pa.oxide_nm, pb.oxide_nm), mixf(pa.clay, pb.clay),
                                     mixf(pa.damage, pb.damage), rim};
                    slice_grid[iz * ny1 + iy] = sv;
                }
            }

            for (uint32_t iz = 0; iz < kNz; ++iz) {
                for (uint32_t iy = 0; iy < kNy; ++iy) {
                    const auto& v00 = slice_grid[iz * ny1 + iy];
                    const auto& v10 = slice_grid[iz * ny1 + (iy + 1u)];
                    const auto& v11 = slice_grid[(iz + 1u) * ny1 + (iy + 1u)];
                    const auto& v01 = slice_grid[(iz + 1u) * ny1 + iy];
                    out_cap.push_back(v00); out_cap.push_back(v10); out_cap.push_back(v11);
                    out_cap.push_back(v00); out_cap.push_back(v11); out_cap.push_back(v01);
                }
            }
        }
    }

    // World X position of cutaway plane given normalized slice_t in [0, 1]
    float cutawayWorldX(float slice_t_norm) const noexcept {
        return blade_world_pos_.x + (std::clamp(slice_t_norm, 0.04f, 0.96f) - 0.5f) * static_cast<float>(forged_blade_L_);
    }

    // Raycast against rotated blade bounding box in local unrolled frame -> returns hit local point & updates probe_elem_
    bool raycastBlade(const Vec3& ray_o, const Vec3& ray_d, Vec3& out_local) {
        const Vec3 origin_w{blade_world_pos_.x, blade_world_pos_.y + last_anvil_seat_dy_, blade_world_pos_.z};
        const Vec3 rel_o = ray_o - origin_w;
        float lo_y = 0.0f, lo_z = 0.0f;
        invRotateLocalYZ(rel_o.y, rel_o.z, billet_roll_cur_deg_, lo_y, lo_z);
        const float y_c = 0.5f * static_cast<float>(kBladeW);
        float ld_y = 0.0f, ld_z = 0.0f;
        invRotateLocalYZ(y_c + ray_d.y, ray_d.z, billet_roll_cur_deg_, ld_y, ld_z);
        ld_y -= y_c;
        const Vec3 ro_l{rel_o.x, lo_y, lo_z};
        const Vec3 rd_l{ray_d.x, ld_y, ld_z};

        const Vec3 bmin{-static_cast<float>(0.5 * forged_blade_L_), -0.008f, -0.014f};
        const Vec3 bmax{+static_cast<float>(0.5 * forged_blade_L_), static_cast<float>(kBladeW) + 0.014f, 0.014f};
        float tmin = 0.0f;
        float tmax = 100.0f;
        auto slab = [&](float ro, float rd, float lo, float hi) -> bool {
            if (std::abs(rd) < 1e-8f) return (ro >= lo && ro <= hi);
            float t0 = (lo - ro) / rd;
            float t1 = (hi - ro) / rd;
            if (t0 > t1) std::swap(t0, t1);
            tmin = std::max(tmin, t0);
            tmax = std::min(tmax, t1);
            return tmax >= tmin;
        };
        if (!slab(ro_l.x, rd_l.x, bmin.x, bmax.x) ||
            !slab(ro_l.y, rd_l.y, bmin.y, bmax.y) ||
            !slab(ro_l.z, rd_l.z, bmin.z, bmax.z)) {
            return false;
        }
        out_local = ro_l + rd_l * tmin;
        const int ix = std::clamp(static_cast<int>(((out_local.x + 0.5f * static_cast<float>(forged_blade_L_)) / static_cast<float>(forged_blade_L_)) * kNx), 0, static_cast<int>(kNx - 1u));
        const int iy = std::clamp(static_cast<int>((out_local.y / static_cast<float>(kBladeW)) * kNy), 0, static_cast<int>(kNy - 1u));
        const int iz = (out_local.z >= 0.0f) ? 1 : 0;
        probe_elem_ = elemIdx(static_cast<uint32_t>(ix), static_cast<uint32_t>(iy), static_cast<uint32_t>(iz));
        return true;
    }

    // Accessors
    const engine::rhi::Context& rhiContext() const noexcept { return rhi_ctx_; }
    std::mutex& rhiMutex() noexcept { return rhi_mtx_; }
    float lastAnvilSeatDy() const noexcept { return last_anvil_seat_dy_; }
    engine::audio::ModalAudioEngine* audioEngine() noexcept { return &audio_; }
    const BladeCellState& probeCell() const noexcept { return cells_[std::min<size_t>(probe_elem_, cells_.size() - 1u)]; }
    Vec4 probeFiberVec4() const noexcept {
        const auto& c = probeCell();
        float fx = 1.0f, fy = 0.0f, fz = 0.0f;
        uint8_t s_u8 = 0u;
        engine::unpackOct24Aux8(c.fiber_tex, fx, fy, fz, s_u8);
        return {fx, fy, fz, static_cast<float>(s_u8) / 255.0f};
    }
    double forgedLengthMm() const noexcept { return forged_blade_L_ * 1e3; }
    double massConservationRatio() const noexcept {
        return (base_blade_mass_ > 1e-9) ? (base_mesh_.totalMass() / base_blade_mass_) : 1.0;
    }
    float hammerAnim() const noexcept { return static_cast<float>(hammer_anim_); }
    float hammerLocalX() const noexcept { return hammer_x_local_; }
    int forgeBlowsHot() const noexcept { return forge_blows_hot_; }
    int forgeBlowsCold() const noexcept { return forge_blows_cold_; }
    double maxEpsP() const noexcept { return max_eps_p_; }
    double minGrainUm() const noexcept { return min_grain_um_; }
    double avgFiberStrength() const noexcept { return avg_fiber_strength_; }
    const FeCKineticsParams& kinetics() const noexcept { return kin_; }
    const std::vector<CctPoint>& cctTrace() const noexcept { return cct_trace_; }
    const std::vector<FxParticle>& fxParticles() const noexcept { return fx_particles_; }
    Vec3 bladeWorldPos() const noexcept { return blade_world_pos_; }

    BladeStation station() const noexcept { return station_; }
    void setStation(BladeStation s) noexcept { station_ = s; fem_dirty_ = true; }
    QuenchMedium medium() const noexcept { return medium_; }
    void setMedium(QuenchMedium m) noexcept { medium_ = m; }
    float simSpeed() const noexcept { return sim_speed_; }
    void setSimSpeed(float s) noexcept { sim_speed_ = std::clamp(s, 1.0f, 1000.0f); }
    double soriMm() const noexcept { return sori_mm_; }
    double fundHz() const noexcept { return fund_hz_; }
    double baselineFundHz() const noexcept { return baseline_fund_hz_; }
    double fundQInv() const noexcept { return fund_q_inv_; }
    double peakStressMPa() const noexcept { return peak_stress_MPa_; }
    double avgMart() const noexcept { return avg_mart_; }
    double maxTempK() const noexcept { return max_T_K_; }
    int crackCount() const noexcept { return crack_count_; }
    uint32_t activeGpuBricks() const noexcept { return last_counters_.active_brick_count; }
    void setProbeElement(uint32_t ix, uint32_t iy, uint32_t iz) noexcept {
        probe_elem_ = elemIdx(std::min(ix, kNx - 1u), std::min(iy, kNy - 1u), std::min(iz, kNz - 1u));
    }
    void setTemperTargetK(double t) noexcept { temper_target_K_ = std::clamp(t, 473.15, 673.15); }
    double temperTargetK() const noexcept { return temper_target_K_; }

    // Deformed 3D FEM HexMesh (includes forging elongation + live QM6/EAS-9 sori warp) for STL export
    engine::fem3d::HexMesh buildDeformedFemMesh() const {
        engine::fem3d::HexMesh mesh = buildActiveFemMesh();
        std::lock_guard<std::mutex> lk(fem_mtx_);
        const uint32_t nn = mesh.numNodes();
        if (disp_u_.size() == static_cast<size_t>(nn) * 3u) {
            for (uint32_t i = 0u; i < nn; ++i) {
                mesh.nodes[i].x += disp_u_[3u * i + 0u];
                mesh.nodes[i].y += disp_u_[3u * i + 1u];
                mesh.nodes[i].z += disp_u_[3u * i + 2u];
            }
        }
        return mesh;
    }

    engine::fem3d::ModalResult modalResultCopy() const {
        std::lock_guard<std::mutex> lk(modal_mtx_);
        return modal_result_;
    }

    double estimatedHrcAtEdge() const noexcept {
        double fm = 0.0;
        for (uint32_t ix = 0u; ix < kNx; ++ix) {
            fm += cells_[elemIdx(ix, 0u, 0u)].f_mart;
        }
        fm /= static_cast<double>(kNx);
        return 30.0 + 34.0 * std::clamp(fm, 0.0, 1.0);
    }

    double estimatedHrcAtSpine() const noexcept {
        double fm = 0.0;
        for (uint32_t ix = 0u; ix < kNx; ++ix) {
            fm += cells_[elemIdx(ix, kNy - 1u, 0u)].f_mart;
        }
        fm /= static_cast<double>(kNx);
        return 30.0 + 34.0 * std::clamp(fm, 0.0, 1.0);
    }

private:
    void loadFeCCard() {
        const auto card_dir = resolveAssetPath("cards/fe_c");
        fe_c_card_ = engine::loadCardDirectory(card_dir);
        // Parse detailed phase_kinetics & fracture_acoustics directly from cards/fe_c/card.json
        std::ifstream ifs(card_dir / "card.json");
        if (ifs) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            const engine::Json root = engine::Json::parse(oss.str());
            if (root.has("reference_state")) {
                kin_.x_c_wt = root["reference_state"]["x_ref_wt_pct"].asNumber(0.80);
            }
            if (root.has("phase_kinetics")) {
                const auto& pk = root["phase_kinetics"];
                kin_.A1_K = pk["A1_eutectoid_K"].asNumber(1000.15);
                const double ms_base = pk["Ms_base_K"].asNumber(812.15);
                const double ms_slope = pk["Ms_c_slope_K_per_wt"].asNumber(423.0);
                kin_.Ms_K = ms_base - ms_slope * kin_.x_c_wt;
                kin_.km_alpha = pk["km_alpha_1_K"].asNumber(0.011);
                kin_.bain_dv_v = pk["bain_eigenstrain_vol_frac"].asNumber(0.041);
                kin_.bain_ca_slope = pk["bain_c_over_a_c_slope_per_wt"].asNumber(0.045);
                if (pk.has("jmak_pearlite")) {
                    kin_.pearl_n = pk["jmak_pearlite"]["n"].asNumber(2.5);
                    kin_.pearl_T_nose = pk["jmak_pearlite"]["T_nose_K"].asNumber(823.15);
                    kin_.pearl_tau_nose = pk["jmak_pearlite"]["tau_nose_s"].asNumber(0.85);
                }
                if (pk.has("jmak_bainite")) {
                    kin_.bain_T_nose = pk["jmak_bainite"]["T_nose_K"].asNumber(680.15);
                    kin_.bain_tau_nose = pk["jmak_bainite"]["tau_nose_s"].asNumber(4.5);
                }
                if (pk.has("tempering")) {
                    kin_.Q_temper = pk["tempering"]["Q_temper_J_mol"].asNumber(165000.0);
                    kin_.tau0_temper = pk["tempering"]["tau0_s"].asNumber(1e-12);
                }
                if (pk.has("austenite_grain_growth")) {
                    kin_.Q_gg = pk["austenite_grain_growth"]["Q_gg_J_mol"].asNumber(190000.0);
                    kin_.k0_gg = pk["austenite_grain_growth"]["k0_m2_s"].asNumber(0.025);
                    kin_.d0_um = pk["austenite_grain_growth"]["d0_um"].asNumber(20.0);
                }
            }
            if (root.has("fracture_acoustics")) {
                const auto& fa = root["fracture_acoustics"];
                kin_.Gc_pearlite = fa["Gc_ferrite_pearlite_J_m2"].asNumber(45000.0);
                kin_.Gc_untempered = fa["Gc_martensite_untempered_J_m2"].asNumber(2200.0);
                kin_.Gc_tempered = fa["Gc_martensite_tempered_J_m2"].asNumber(14000.0);
                kin_.q_inv_solid = fa["internal_friction_Q_inv_solid"].asNumber(0.0004);
                kin_.q_inv_mart = fa["internal_friction_Q_inv_martensite"].asNumber(0.00025);
            }
        }
    }

    void buildBladeHexMesh() {
        forge_t_scale_.fill(1.0);
        forge_w_scale_.fill(1.0);
        forge_x_scale_.fill(1.0);
        forge_bevel_scale_.fill(1.0);
        forged_blade_L_ = kBladeL;
        rebuildForgedBladeMesh();
        base_blade_mass_ = base_mesh_.totalMass();
    }

    void rebuildForgedBladeMesh() {
        engine::fem3d::HexMaterial base_mat{};
        base_mat.E = fe_c_card_.E;
        base_mat.nu = fe_c_card_.nu;
        base_mat.rho = fe_c_card_.rho;
        base_mat.q_inv = kin_.q_inv_solid;

        base_mesh_ = engine::fem3d::HexMesh::makeBox(kBladeL, kBladeW, kBladeT, kNx, kNy, kNz, base_mat);

        std::array<double, kNx + 1u> x_nodes{};
        const double dx0 = kBladeL / static_cast<double>(kNx);
        for (uint32_t ix = 0; ix < kNx; ++ix) {
            x_nodes[ix + 1u] = x_nodes[ix] + dx0 * forge_x_scale_[ix];
        }
        forged_blade_L_ = x_nodes[kNx];

        const uint32_t nx1 = kNx + 1u;
        const uint32_t ny1 = kNy + 1u;
        for (uint32_t iz = 0; iz <= kNz; ++iz) {
            for (uint32_t iy = 0; iy <= kNy; ++iy) {
                const double y_u = static_cast<double>(iy) / static_cast<double>(kNy);
                const double z_u = (static_cast<double>(iz) / static_cast<double>(kNz)) - 0.5;
                for (uint32_t ix = 0; ix <= kNx; ++ix) {
                    const uint32_t idx = (iz * ny1 + iy) * nx1 + ix;
                    const uint32_t c_lo = (ix > 0u) ? (ix - 1u) : 0u;
                    const uint32_t c_hi = (ix < kNx) ? ix : (kNx - 1u);
                    const double t_s = 0.5 * (forge_t_scale_[c_lo] + forge_t_scale_[c_hi]);
                    const double w_s = 0.5 * (forge_w_scale_[c_lo] + forge_w_scale_[c_hi]);
                    const double bev_s = 0.5 * (forge_bevel_scale_[c_lo] + forge_bevel_scale_[c_hi]);

                    const double x_m = x_nodes[ix];
                    const double x_u = std::clamp(x_m / std::max(forged_blade_L_, 1e-6), 0.0, 1.0);
                    // Cutting-edge bevel taper: sharpens edge (y_u -> 0) while slightly compensating spine for mass balance
                    const double edge_t = 0.0014 * bev_s;
                    const double spine_t = kBladeT + (0.0014 - edge_t) * 0.35;
                    const double half_t = 0.5 * (edge_t + (spine_t - edge_t) * std::pow(y_u, 0.78)) * t_s;
                    double y_shaped = (y_u * kBladeW) * w_s;
                    if (x_u > 0.86) {
                        const double kt = (x_u - 0.86) / 0.14;
                        y_shaped += 0.011 * kt * kt * (1.0 - y_u) * w_s;
                    }
                    base_mesh_.nodes[idx] = {x_m, y_shaped, z_u * 2.0 * half_t};
                }
            }
        }
    }

    void recomputeForgingTelemetry() {
        double max_ep = 0.0;
        double min_d = 1e9;
        double sum_fs = 0.0;
        for (const auto& c : cells_) {
            max_ep = std::max(max_ep, c.eps_p);
            min_d = std::min(min_d, std::exp(c.ln_d_um));
            float fx = 0.0f, fy = 0.0f, fz = 0.0f;
            uint8_t s_u8 = 0u;
            engine::unpackOct24Aux8(c.fiber_tex, fx, fy, fz, s_u8);
            sum_fs += static_cast<double>(s_u8) / 255.0;
        }
        max_eps_p_ = max_ep;
        min_grain_um_ = (min_d < 1e8) ? min_d : kin_.d0_um;
        avg_fiber_strength_ = sum_fs / static_cast<double>(std::max<size_t>(1u, cells_.size()));
    }

    void initGpuSimEngine() {
        engine::SimConfig sc{};
        sc.grid_nx = 96u;
        sc.grid_ny = 32u;
        sc.grid_nz = 24u;
        sc.dx = 0.004; // 4 mm sparse brick grid covering 384 x 128 x 96 mm
        sc.max_particles = 4096u;
        sc.max_bricks = 2048u;
        sc.slab_2d = false;
        sc.ambient_T_K = 293.15f;
        sc.single_field = true;
        sc.flags = engine::kSimFlagEnableThermal | engine::kSimFlagEnableKinetics | engine::kSimFlagUseThermoLut;
        sc.shader_dir = getExeDir() / "shaders";
        if (!std::filesystem::exists(sc.shader_dir / "g2p2g.comp.spv")) {
            sc.shader_dir = getExeDir().parent_path() / "shaders";
        }
        if (!std::filesystem::exists(sc.shader_dir / "g2p2g.comp.spv")) {
            sc.shader_dir = resolveAssetPath("shaders");
        }
        std::array<engine::MaterialCard, 1> mats = {fe_c_card_};
        sim_engine_ = std::make_unique<engine::SimEngine>(rhi_ctx_, sc, mats);
    }

    void syncParticlesToSimEngine(bool force_upload) {
        std::lock_guard<std::mutex> lk(rhi_mtx_);
        syncParticlesToSimEngineLocked(force_upload);
    }

    void syncParticlesToSimEngineLocked(bool force_upload) {
        if (!sim_engine_) return;
        if (!force_upload && !gpu_dirty_ && sim_engine_->particleCount() == cells_.size()) return;
        const double dx_grid = sim_engine_->config().dx;
        const double ox = 0.06;
        const double oy = 0.04;
        const double oz = 0.04;
        std::vector<engine::ParticleSoA> pts;
        std::vector<engine::ParticleRestCrack> rest;
        pts.reserve(cells_.size());
        rest.reserve(cells_.size());

        for (uint32_t e = 0; e < base_mesh_.numElements(); ++e) {
            const auto& he = base_mesh_.elements[e];
            double cx = 0.0, cy = 0.0, cz = 0.0;
            for (int a = 0; a < 8; ++a) {
                cx += base_mesh_.nodes[he.nodes[a]].x;
                cy += base_mesh_.nodes[he.nodes[a]].y;
                cz += base_mesh_.nodes[he.nodes[a]].z;
            }
            cx *= 0.125; cy *= 0.125; cz *= 0.125;
            const auto& c = cells_[e];

            engine::ParticleSoA p{};
            p.px_m[0] = engine::encodeFixedPos3D(ox + cx, dx_grid);
            p.px_m[1] = engine::encodeFixedPos3D(oy + cy, dx_grid);
            p.px_m[2] = engine::encodeFixedPos3D(oz + cz, dx_grid);
            const uint32_t reg = (c.damage > 0.5) ? engine::kRegimeCracked : 0u;
            p.px_m[3] = engine::packParticleMeta(0u, 1u, reg, static_cast<uint32_t>(e & 0xFFu));

            p.pv_h[0] = 0.0f;
            p.pv_h[1] = 0.0f;
            p.pv_h[2] = 0.0f;
            p.pv_h[3] = static_cast<float>(fe_c_card_.specific_heat * (c.T_K - 293.15));

            p.ph0[0] = static_cast<float>(c.strain_H[0]);
            p.ph0[1] = static_cast<float>(c.strain_H[1]);
            p.ph0[2] = static_cast<float>(c.strain_H[2]);
            p.ph0[3] = static_cast<float>(c.strain_H[3]);
            p.ph1[0] = static_cast<float>(c.strain_H[4]);
            p.ph1[1] = static_cast<float>(c.strain_H[5]);
            p.ph1[2] = static_cast<float>(c.strain_H[6]);
            p.ph1[3] = static_cast<float>(c.strain_H[7]);
            p.ph2_s[0] = static_cast<float>(c.strain_H[8]);
            p.ph2_s[1] = static_cast<float>(c.eps_p);
            p.ph2_s[2] = static_cast<float>(c.damage);
            p.pc2_f[1] = c.fiber_tex;

            engine::SimEngine::packMicroState(
                p.pz,
                static_cast<float>(kin_.x_c_wt),
                static_cast<float>(c.f_aust),
                static_cast<float>(c.f_mart),
                static_cast<float>(c.f_pearl),
                static_cast<float>(c.ln_d_um),
                static_cast<float>(c.ln_rho_disl),
                static_cast<float>(c.T_K),
                static_cast<float>(c.oxide_nm));

            engine::ParticleRestCrack rc{};
            rc.x0[0] = static_cast<float>(cx);
            rc.x0[1] = static_cast<float>(cy);
            rc.x0[2] = static_cast<float>(cz);
            rc.crack_oct24_flags8 = engine::packOct24Aux8(0.0f, 1.0f, 0.0f, static_cast<uint8_t>(c.damage * 255.0));

            pts.push_back(p);
            rest.push_back(rc);
        }
        sim_engine_->uploadParticles(pts, rest);
        gpu_dirty_ = false;
    }

    void advanceKinetics(BladeCellState& c, double T_prev, double dt) const noexcept {
        const double T = c.T_K;
        // 1. Austenitization above A1 (1000.15 K)
        if (T > kin_.A1_K) {
            const double overheat = (T - kin_.A1_K) / 45.0;
            const double rate = 0.65 * (1.0 + overheat * overheat);
            const double decay = std::exp(-rate * dt);
            const double prev_non_aust = 1.0 - c.f_aust;
            c.f_aust = 1.0 - prev_non_aust * decay;
            c.f_mart *= decay;
            c.f_pearl *= decay;
            c.pearl_inc = 0.0;
            c.temper_frac = 0.0;

            // Arrhenius austenite grain growth: d^2 = d0^2 + k0 * exp(-Q_gg / RT) * dt
            const double d_m = std::exp(c.ln_d_um) * 1e-6;
            const double d2_next = d_m * d_m + kin_.k0_gg * std::exp(-kin_.Q_gg / (kGasR * T)) * dt;
            c.ln_d_um = std::clamp(std::log(std::sqrt(d2_next) * 1e6), 2.0, 5.2);
            // Recovery of dislocation density in hot austenite
            c.ln_rho_disl += (26.2 - c.ln_rho_disl) * (1.0 - std::exp(-0.5 * dt));
        } else {
            // 2. Pearlite / Bainite diffusional transformation (Scheil + JMAK between Ms and A1)
            if (c.f_aust > 1e-4 && T > kin_.Ms_K && T < kin_.A1_K - 5.0) {
                const double dT_n = (T - kin_.pearl_T_nose) / 135.0;
                const double tau_p = kin_.pearl_tau_nose * std::exp(1.85 * dT_n * dT_n);
                const double dT_b = (T - kin_.bain_T_nose) / 95.0;
                const double tau_b = kin_.bain_tau_nose * std::exp(1.95 * dT_b * dT_b);
                const double rate_diff = (1.0 / std::max(tau_p, 0.05)) + (1.0 / std::max(tau_b, 0.1));
                c.pearl_inc += rate_diff * dt;
                if (c.pearl_inc > 0.35) {
                    const double df = c.f_aust * (1.0 - std::exp(-rate_diff * dt * 1.45));
                    c.f_aust = std::max(0.0, c.f_aust - df);
                    c.f_pearl = std::min(1.0, c.f_pearl + df);
                }
            }

            // 3. Athermal Koistinen-Marburger martensite formation below Ms (473.75 K)
            if (c.f_aust > 1e-4 && T < kin_.Ms_K && T < T_prev) {
                const double f_km = 1.0 - std::exp(-kin_.km_alpha * (kin_.Ms_K - T));
                const double avail = c.f_aust + c.f_mart;
                const double target_mart = std::clamp(avail * f_km, c.f_mart, avail);
                const double dm = target_mart - c.f_mart;
                if (dm > 0.0) {
                    c.f_mart += dm;
                    c.f_aust = std::max(0.0, c.f_aust - dm);
                    // High lath martensite dislocation density (~10^15 m^-2 -> ln ~ 34.5)
                    c.ln_rho_disl = std::min(34.6, c.ln_rho_disl + dm * 7.8);
                }
            }
        }

        // Normalize phase fractions cleanly
        const double fsum = c.f_aust + c.f_mart + c.f_pearl;
        if (fsum > 1e-6) {
            c.f_aust /= fsum;
            c.f_mart /= fsum;
            c.f_pearl /= fsum;
        }

        // 4. Tempering relaxation (440..750 K)
        if (c.f_mart > 0.05 && T > 430.0 && T < 880.0) {
            // Arrhenius carbide precipitation & internal stress relief
            const double rate_t = 0.045 * std::exp(-7200.0 * (1.0 / T - 1.0 / 530.0));
            c.temper_frac = std::clamp(c.temper_frac + (1.0 - c.temper_frac) * (1.0 - std::exp(-rate_t * dt)), 0.0, 1.0);
            c.ln_rho_disl -= 2.2 * rate_t * dt * (1.0 - c.temper_frac);
            c.ln_rho_disl = std::max(c.ln_rho_disl, 29.0);
        }

        // 5. Real parabolic Wagner thin-film oxide growth (Fe3O4 temper colors 15..75 nm)
        // Grows smoothly in oxidizing temper air (440..760 K) to produce straw (22nm) -> bronze (33nm) -> purple (45nm) -> blue (58nm)
        if (T > 440.0 && T < 780.0 && c.clay_mask < 0.35 && station_ != BladeStation::Quench && station_ != BladeStation::Hearth) {
            const double k_p = 18.0 * std::exp(-9200.0 * (1.0 / T - 1.0 / 540.0));
            const double d2 = c.oxide_nm * c.oxide_nm + k_p * dt;
            c.oxide_nm = std::min(95.0, std::sqrt(d2));
        }
    }

    engine::fem3d::HexMesh buildActiveFemMesh() const {
        engine::fem3d::HexMesh mesh = base_mesh_;
        for (uint32_t e = 0; e < mesh.numElements(); ++e) {
            const auto& c = cells_[e];
            auto& mat = mesh.elements[e].mat;
            // Temperature-dependent elastic modulus E(T) + slight martensite/pearlite stiffness contrast
            const double t_soft = std::clamp(1.0 - 3.6e-4 * std::max(c.T_K - 293.15, 0.0), 0.55, 1.0);
            const double phase_e = 1.0 - 0.035 * c.f_mart - 0.09 * c.f_aust;
            mat.E = fe_c_card_.E * t_soft * phase_e;
            mat.nu = fe_c_card_.nu;
            mat.rho = fe_c_card_.rho * (1.0 - kin_.bain_dv_v * c.f_mart);
            mat.damage = c.damage;
            // Internal friction Q^-1 depends on microstructure & temperature
            const double q_phase = c.f_mart * kin_.q_inv_mart + (1.0 - c.f_mart) * kin_.q_inv_solid;
            mat.q_inv = q_phase * (1.0 + 0.002 * std::max(c.T_K - 293.15, 0.0));

            // Real 3D thermal + Bain martensitic volumetric eigenstrain (partially relaxed by tempering)
            const double eps_th_vol = 3.0 * fe_c_card_.expansion_coeff * (c.T_K - 293.15);
            const double eps_bain_vol = kin_.bain_dv_v * c.f_mart * (1.0 - 0.16 * c.temper_frac);
            mat.eigenstrain = engine::fem3d::SymMat6d::volumetric(eps_th_vol + eps_bain_vol);
        }
        return mesh;
    }

    struct FemSnapshot {
        engine::fem3d::HexMesh mesh{};
        std::vector<double> f_mart;
        std::vector<double> clay;
        std::vector<double> temper;
        uint64_t gen = 0u;
    };

    struct PendingFemOutput {
        bool valid = false;
        uint64_t gen = 0u;
        std::vector<double> disp_u;
        double sori_mm = 0.0;
        double mean_uy = 0.0;
        double peak_stress_MPa = 0.0;
        std::vector<double> elem_sig;
        std::vector<std::array<double, 9>> elem_H;
        std::vector<double> elem_dmg_add;
    };

    FemSnapshot buildFemSnapshot() const {
        FemSnapshot s{};
        s.mesh = buildActiveFemMesh();
        const size_t ne = cells_.size();
        s.f_mart.resize(ne);
        s.clay.resize(ne);
        s.temper.resize(ne);
        for (size_t e = 0; e < ne; ++e) {
            s.f_mart[e] = cells_[e].f_mart;
            s.clay[e]   = cells_[e].clay_mask;
            s.temper[e] = cells_[e].temper_frac;
        }
        s.gen = state_gen_.load();
        return s;
    }

    void startPersistentWorker() {
        worker_thread_ = std::thread([this]() {
            while (true) {
                FemSnapshot snap{};
                bool do_qs = false;
                bool do_mod = false;
                {
                    std::unique_lock<std::mutex> lk(worker_mtx_);
                    worker_cv_.wait(lk, [&]() { return worker_stop_ || pending_quasistatic_ || pending_modal_; });
                    if (worker_stop_) break;
                    snap = std::move(pending_snap_);
                    do_qs = pending_quasistatic_;
                    do_mod = pending_modal_;
                    pending_quasistatic_ = false;
                    pending_modal_ = false;
                    worker_busy_ = true;
                }

                if (do_qs && snap.gen == state_gen_.load()) {
                    auto out = computeQuasistaticOnSnapshot(snap);
                    if (out.valid && out.gen == state_gen_.load()) {
                        std::lock_guard<std::mutex> lk(fem_mtx_);
                        pending_fem_out_ = std::move(out);
                        has_pending_fem_out_ = true;
                    }
                }
                if (do_mod && snap.gen == state_gen_.load()) {
                    engine::fem3d::ModalOptions opts;
                    opts.num_modes = 8u;
                    opts.formulation = engine::fem3d::ElementFormulation::QM6_EAS9;
                    opts.free_free = true;
                    auto res = engine::fem3d::solveModal(snap.mesh, {}, opts);
                    if (snap.gen == state_gen_.load()) {
                        applyModalResult(std::move(res));
                    }
                }

                {
                    std::lock_guard<std::mutex> lk(worker_mtx_);
                    worker_busy_ = false;
                }
                worker_done_cv_.notify_all();
            }
        });
    }

    PendingFemOutput computeQuasistaticOnSnapshot(const FemSnapshot& snap) const {
        PendingFemOutput out{};
        engine::fem3d::QuasistaticOptions opts;
        opts.formulation = engine::fem3d::ElementFormulation::QM6_EAS9;
        opts.auto_pin_rigid_body = true;
        auto res = engine::fem3d::solveQuasistatic(snap.mesh, {}, {}, opts);
        if (!res.success || res.u.size() != snap.mesh.numDofs()) return out;

        const auto& mesh = snap.mesh;
        auto avgYAtCol = [&](uint32_t ix_col) -> double {
            const uint32_t nx1 = kNx + 1u;
            const uint32_t ny1 = kNy + 1u;
            double sum = 0.0;
            int cnt = 0;
            for (uint32_t iz = 0; iz <= kNz; ++iz) {
                for (uint32_t iy = 0; iy <= kNy; ++iy) {
                    const uint32_t ni = (iz * ny1 + iy) * nx1 + ix_col;
                    if (3u * ni + 1u < res.u.size()) {
                        sum += res.u[3u * ni + 1u];
                        ++cnt;
                    }
                }
            }
            return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
        };
        const double y0 = avgYAtCol(0u);
        const double y50 = avgYAtCol(kNx / 2u);
        const double y100 = avgYAtCol(kNx);
        const double sagitta_m = 0.5 * (y0 + y100) - y50;

        double sum_uy = 0.0;
        for (uint32_t i = 0; i < mesh.numNodes(); ++i) sum_uy += res.u[3u * i + 1u];
        const double mean_uy = sum_uy / std::max<double>(1.0, static_cast<double>(mesh.numNodes()));

        double peak_sig = 0.0;
        const uint32_t ne = mesh.numElements();
        out.elem_sig.assign(ne, 0.0);
        out.elem_H.resize(ne);
        out.elem_dmg_add.assign(ne, 0.0);

        for (uint32_t e = 0; e < ne; ++e) {
            const auto& he = mesh.elements[e];
            const auto& n0 = mesh.nodes[he.nodes[0]];
            const auto& n1 = mesh.nodes[he.nodes[1]];
            const auto& n3 = mesh.nodes[he.nodes[3]];
            const auto& n4 = mesh.nodes[he.nodes[4]];
            const double lx = std::max(std::abs(n1.x - n0.x), 1e-6);
            const double ly = std::max(std::abs(n3.y - n0.y), 1e-6);
            const double lz = std::max(std::abs(n4.z - n0.z), 1e-6);

            auto getU = [&](uint32_t ni) -> engine::fem3d::Vec3d {
                return {res.u[3u * ni + 0u], res.u[3u * ni + 1u], res.u[3u * ni + 2u]};
            };
            const auto u0 = getU(he.nodes[0]);
            const auto u1 = getU(he.nodes[1]);
            const auto u2 = getU(he.nodes[2]);
            const auto u3 = getU(he.nodes[3]);
            const auto u4 = getU(he.nodes[4]);
            const auto u5 = getU(he.nodes[5]);
            const auto u6 = getU(he.nodes[6]);
            const auto u7 = getU(he.nodes[7]);

            const auto dudx = ((u1 - u0) + (u2 - u3) + (u5 - u4) + (u6 - u7)) * (0.25 / lx);
            const auto dudy = ((u3 - u0) + (u2 - u1) + (u7 - u4) + (u6 - u5)) * (0.25 / ly);
            const auto dudz = ((u4 - u0) + (u5 - u1) + (u6 - u2) + (u7 - u3)) * (0.25 / lz);

            const double eig = he.mat.eigenstrain.v[0];
            const double exx = dudx.x - eig;
            const double eyy = dudy.y - eig;
            const double ezz = dudz.z - eig;
            const double gxy = dudy.x + dudx.y;
            const double gyz = dudz.y + dudy.z;
            const double gzx = dudx.z + dudz.x;

            double D[36]{};
            engine::fem3d::buildConstitutiveMatrix(he.mat, D);
            const double eps[6] = {exx, eyy, ezz, gxy, gyz, gzx};
            const double fm = (e < snap.f_mart.size()) ? snap.f_mart[e] : 0.0;
            const double trip_relax = 1.0 / (1.0 + 3.2 * fm);
            double sig[6]{};
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 6; ++c) sig[r] += D[r * 6 + c] * eps[c] * trip_relax;
            }
            const double p_mean = (sig[0] + sig[1] + sig[2]) / 3.0;
            const double s0 = sig[0] - p_mean, s1 = sig[1] - p_mean, s2 = sig[2] - p_mean;
            const double vm = std::sqrt(std::max(0.0, 1.5 * (s0 * s0 + s1 * s1 + s2 * s2 + 2.0 * (sig[3] * sig[3] + sig[4] * sig[4] + sig[5] * sig[5]))));
            const double max_tens = std::max({sig[0], sig[1], sig[2]});
            const double sig_mpa = (p_mean > 0.0 && max_tens > 0.0) ? (max_tens * 1e-6) : (-vm * 1e-6);
            out.elem_sig[e] = sig_mpa;
            peak_sig = std::max(peak_sig, vm * 1e-6);

            out.elem_H[e] = {
                dudx.x - eig, dudx.y, dudx.z,
                dudy.x, dudy.y - eig, dudy.z,
                dudz.x, dudz.y, dudz.z - eig
            };

            const double cm = (e < snap.clay.size()) ? snap.clay[e] : 0.0;
            const double tf = (e < snap.temper.size()) ? snap.temper[e] : 0.0;
            if (fm > 0.55 && cm < 0.25 && tf < 0.20) {
                const double Gc = kin_.Gc_untempered + (kin_.Gc_tempered - kin_.Gc_untempered) * tf;
                const double sig_crit_MPa = std::sqrt(2.0 * fe_c_card_.E * Gc / (kPiD * 0.00045)) * 1e-6;
                if (sig_mpa > sig_crit_MPa) {
                    const double excess = (sig_mpa - sig_crit_MPa) / sig_crit_MPa;
                    out.elem_dmg_add[e] = 0.35 + 0.65 * excess;
                }
            }
        }

        out.valid = true;
        out.gen = snap.gen;
        out.disp_u = std::move(res.u);
        out.sori_mm = sagitta_m * 1e3;
        out.mean_uy = mean_uy;
        out.peak_stress_MPa = peak_sig;
        return out;
    }

    // Runs ONLY on the main thread -> 100% eliminates cells_ data race!
    void pollCompletedFemResults() {
        PendingFemOutput out{};
        {
            std::lock_guard<std::mutex> lk(fem_mtx_);
            if (!has_pending_fem_out_) return;
            out = std::move(pending_fem_out_);
            has_pending_fem_out_ = false;
        }
        if (out.valid && out.gen == state_gen_.load()) {
            applyFemOutputOnMainThread(out);
        }
    }

    void applyFemOutputOnMainThread(const PendingFemOutput& out) {
        {
            std::lock_guard<std::mutex> lk(fem_mtx_);
            disp_u_ = out.disp_u;
            sori_mm_ = out.sori_mm;
            mean_uy_ = out.mean_uy;
            peak_stress_MPa_ = out.peak_stress_MPa;
        }
        const size_t ne = std::min(cells_.size(), out.elem_sig.size());
        for (size_t e = 0; e < ne; ++e) {
            cells_[e].stress_MPa = out.elem_sig[e];
            for (int k = 0; k < 9; ++k) cells_[e].strain_H[k] = out.elem_H[e][k];
            if (out.elem_dmg_add[e] > 0.0) {
                cells_[e].damage = std::min(1.0, cells_[e].damage + out.elem_dmg_add[e]);
            }
        }
    }

    void applyModalResult(engine::fem3d::ModalResult res) {
        std::lock_guard<std::mutex> lk(modal_mtx_);
        if (res.success && !res.modes.empty()) {
            fund_hz_ = res.modes[0].freq_hz;
            if (baseline_fund_hz_ <= 1.0) baseline_fund_hz_ = fund_hz_;
            fund_q_inv_ = 2.0 * res.modes[0].zeta;
            modal_result_ = std::move(res);
        }
    }

    void recordCctSample(double t_s) {
        const auto& c = probeCell();
        CctPoint pt{};
        pt.log10_t = static_cast<float>(std::log10(std::max(t_s, 0.03)));
        pt.T_K = static_cast<float>(c.T_K);
        pt.f_mart = static_cast<float>(c.f_mart);
        pt.f_pearl = static_cast<float>(c.f_pearl);
        if (cct_trace_.size() >= 32u) {
            cct_trace_.erase(cct_trace_.begin());
        }
        cct_trace_.push_back(pt);
    }

    void updateParticlesFx(double dt, double quench_watts) {
        // Simple deterministic PRNG for visual particles
        auto randf = [&]() -> float {
            fx_rng_ = fx_rng_ * 1664525u + 1013904223u;
            return static_cast<float>(fx_rng_ & 0xFFFFu) / 65535.0f;
        };

        // Advance existing particles
        for (size_t i = 0; i < fx_particles_.size();) {
            auto& p = fx_particles_[i];
            p.life += static_cast<float>(dt);
            if (p.life >= p.max_life) {
                fx_particles_[i] = fx_particles_.back();
                fx_particles_.pop_back();
            } else {
                p.pos += p.vel * static_cast<float>(dt);
                if (p.kind == 2) {
                    // Rising steam expands slightly
                    p.size += static_cast<float>(dt) * 0.018f;
                    p.vel.x += (randf() - 0.5f) * 0.04f * static_cast<float>(dt);
                } else {
                    // Hearth embers drift upward gently
                    p.vel.x += (randf() - 0.5f) * 0.12f * static_cast<float>(dt);
                }
                ++i;
            }
        }

        // Emit Leidenfrost steam bubbles when blade is hot in quench tank
        if (station_ == BladeStation::Quench && quench_watts > 25.0 && fx_particles_.size() < 260u) {
            const int emit = std::clamp(static_cast<int>(quench_watts / 1200.0) + 2, 1, 10);
            for (int k = 0; k < emit && fx_particles_.size() < 260u; ++k) {
                FxParticle p{};
                p.kind = 2;
                p.pos = {
                    blade_world_pos_.x + (randf() - 0.5f) * 0.22f,
                    blade_world_pos_.y + randf() * 0.032f,
                    blade_world_pos_.z + (randf() - 0.5f) * 0.025f,
                };
                p.vel = {(randf() - 0.5f) * 0.04f, 0.14f + randf() * 0.14f, (randf() - 0.5f) * 0.04f};
                p.size = 0.008f + randf() * 0.010f;
                p.max_life = 0.55f + randf() * 0.55f;
                p.temp_K = static_cast<float>(max_T_K_);
                fx_particles_.push_back(p);
            }
        }

        // Always emit gentle glowing embers above the hearth coals
        if (fx_particles_.size() < 260u && randf() < 0.65f) {
            FxParticle p{};
            p.kind = 3;
            p.pos = {
                -0.33f + (randf() - 0.5f) * 0.18f,
                 0.045f + randf() * 0.015f,
                 (randf() - 0.5f) * 0.14f,
            };
            p.vel = {(randf() - 0.5f) * 0.04f, 0.12f + randf() * 0.12f, (randf() - 0.5f) * 0.04f};
            p.size = 0.0025f + randf() * 0.0025f;
            p.max_life = 0.7f + randf() * 0.8f;
            p.temp_K = 1120.0f + randf() * 180.0f;
            fx_particles_.push_back(p);
        }
    }

    engine::rhi::Context rhi_ctx_;
    engine::MaterialCard fe_c_card_{};
    FeCKineticsParams kin_{};
    engine::fem3d::HexMesh base_mesh_{};
    std::unique_ptr<engine::SimEngine> sim_engine_;
    engine::Counters3D last_counters_{};

    std::vector<BladeCellState> cells_;
    std::vector<double> disp_u_;
    double mean_uy_ = 0.0;
    uint32_t probe_elem_ = 0u;

    BladeStation station_ = BladeStation::Anvil;
    QuenchMedium medium_ = QuenchMedium::Water;
    Vec3 blade_world_pos_ = {0.0f, 0.068f, 0.0f};
    float sim_speed_ = 1.0f;
    double sim_time_ = 0.0;
    double quench_clock_ = 0.0;
    bool quench_clock_active_ = false;
    double temper_target_K_ = 525.0;

    double sori_mm_ = 0.0;
    double fund_hz_ = 0.0;
    double baseline_fund_hz_ = 0.0;
    double fund_q_inv_ = 0.0004;
    double peak_stress_MPa_ = 0.0;
    double avg_mart_ = 0.0;
    double max_T_K_ = 295.15;
    int crack_count_ = 0;

    double strike_timer_ = 0.0;
    double strike_amp_ = 0.0;
    double hammer_anim_ = 0.0;
    float hammer_x_local_ = 0.0f;
    bool hammer_last_hot_ = false;
    int forge_blows_hot_ = 0;
    int forge_blows_cold_ = 0;
    double max_eps_p_ = 0.0;
    double min_grain_um_ = 20.0;
    double avg_fiber_strength_ = 0.0;
    std::array<double, kNx> forge_t_scale_{};
    std::array<double, kNx> forge_w_scale_{};
    std::array<double, kNx> forge_x_scale_{};
    std::array<double, kNx> forge_bevel_scale_{};
    double forged_blade_L_ = kBladeL;
    double base_blade_mass_ = 0.0;
    float billet_roll_target_deg_ = 90.0f;
    float billet_roll_cur_deg_ = 90.0f;
    float billet_anvil_x_ = 0.0f;
    float last_anvil_seat_dy_ = 0.0f;

    double fem_cooldown_ = 0.0;
    double last_fem_mart_ = 0.0;
    double last_fem_max_T_ = 295.15;
    bool fem_dirty_ = false;
    bool gpu_dirty_ = true;

    engine::audio::ModalAudioEngine audio_{engine::audio::kDefaultSampleRate};
    engine::audio::ForgingAcoustics forging_acoustics_{};
    std::atomic<bool> forging_acoustics_ready_{false};
    std::thread forging_acoustics_thread_;
    uint32_t blow_seed_ = 0u;

    std::mutex rhi_mtx_;
    std::atomic<uint64_t> state_gen_{0u};
    std::mutex worker_mtx_;
    std::condition_variable worker_cv_;
    std::condition_variable worker_done_cv_;
    bool worker_stop_ = false;
    bool worker_busy_ = false;
    bool pending_quasistatic_ = false;
    bool pending_modal_ = false;
    FemSnapshot pending_snap_{};
    std::thread worker_thread_;

    mutable std::mutex fem_mtx_;
    bool has_pending_fem_out_ = false;
    PendingFemOutput pending_fem_out_{};

    mutable std::mutex modal_mtx_;
    engine::fem3d::ModalResult modal_result_{};
    std::vector<double> mode_weights_;

    std::vector<CctPoint> cct_trace_;
    std::vector<FxParticle> fx_particles_;
    uint32_t fx_rng_ = 0x13579BDFu;
};

// ============================================================================
// 5. Procedural 3D Diorama, Quench Tank & Daylight HUD Geometry Builders
// ============================================================================

void appendBox(std::vector<SurfaceVertex>& dst,
               Vec3 center,
               Vec3 half_ext,
               float mat_id) {
    const Vec3 p[8] = {
        {center.x - half_ext.x, center.y - half_ext.y, center.z - half_ext.z},
        {center.x + half_ext.x, center.y - half_ext.y, center.z - half_ext.z},
        {center.x + half_ext.x, center.y + half_ext.y, center.z - half_ext.z},
        {center.x - half_ext.x, center.y + half_ext.y, center.z - half_ext.z},
        {center.x - half_ext.x, center.y - half_ext.y, center.z + half_ext.z},
        {center.x + half_ext.x, center.y - half_ext.y, center.z + half_ext.z},
        {center.x + half_ext.x, center.y + half_ext.y, center.z + half_ext.z},
        {center.x - half_ext.x, center.y + half_ext.y, center.z + half_ext.z},
    };
    const int faces[6][4] = {
        {4, 5, 6, 7}, // +Z
        {1, 0, 3, 2}, // -Z
        {5, 1, 2, 6}, // +X
        {0, 4, 7, 3}, // -X
        {3, 7, 6, 2}, // +Y
        {0, 1, 5, 4}, // -Y
    };
    const Vec3 nrms[6] = {
        {0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}
    };
    for (int f = 0; f < 6; ++f) {
        const int tri[6] = {faces[f][0], faces[f][1], faces[f][2], faces[f][0], faces[f][2], faces[f][3]};
        for (int vi : tri) {
            SurfaceVertex v{};
            v.pos_mat = {p[vi].x, p[vi].y, p[vi].z, mat_id};
            v.nrm_stress = {nrms[f].x, nrms[f].y, nrms[f].z, 0.0f};
            v.x0_grain = {p[vi].x, p[vi].y, p[vi].z, 3.0f};
            v.phys0 = {295.0f, 0.0f, 1.0f, 0.0f};
            dst.push_back(v);
        }
    }
}

void appendOrientedBox(std::vector<SurfaceVertex>& dst,
                       Vec3 pivot,
                       Vec3 local_center,
                       Vec3 half_ext,
                       float angle_z_rad,
                       float mat_id) {
    const float cs = std::cos(angle_z_rad);
    const float sn = std::sin(angle_z_rad);
    auto xformPt = [&](Vec3 lp) -> Vec3 {
        return {
            pivot.x + lp.x * cs - lp.y * sn,
            pivot.y + lp.x * sn + lp.y * cs,
            pivot.z + lp.z,
        };
    };
    auto xformNrm = [&](Vec3 ln) -> Vec3 {
        return {ln.x * cs - ln.y * sn, ln.x * sn + ln.y * cs, ln.z};
    };
    const Vec3 c = local_center;
    const Vec3 p[8] = {
        xformPt({c.x - half_ext.x, c.y - half_ext.y, c.z - half_ext.z}),
        xformPt({c.x + half_ext.x, c.y - half_ext.y, c.z - half_ext.z}),
        xformPt({c.x + half_ext.x, c.y + half_ext.y, c.z - half_ext.z}),
        xformPt({c.x - half_ext.x, c.y + half_ext.y, c.z - half_ext.z}),
        xformPt({c.x - half_ext.x, c.y - half_ext.y, c.z + half_ext.z}),
        xformPt({c.x + half_ext.x, c.y - half_ext.y, c.z + half_ext.z}),
        xformPt({c.x + half_ext.x, c.y + half_ext.y, c.z + half_ext.z}),
        xformPt({c.x - half_ext.x, c.y + half_ext.y, c.z + half_ext.z}),
    };
    const int faces[6][4] = {
        {4, 5, 6, 7}, {1, 0, 3, 2}, {5, 1, 2, 6}, {0, 4, 7, 3}, {3, 7, 6, 2}, {0, 1, 5, 4},
    };
    const Vec3 nrms[6] = {
        xformNrm({0, 0, 1}), xformNrm({0, 0, -1}), xformNrm({1, 0, 0}),
        xformNrm({-1, 0, 0}), xformNrm({0, 1, 0}), xformNrm({0, -1, 0}),
    };
    for (int f = 0; f < 6; ++f) {
        const int tri[6] = {faces[f][0], faces[f][1], faces[f][2], faces[f][0], faces[f][2], faces[f][3]};
        for (int vi : tri) {
            SurfaceVertex v{};
            v.pos_mat = {p[vi].x, p[vi].y, p[vi].z, mat_id};
            v.nrm_stress = {nrms[f].x, nrms[f].y, nrms[f].z, 0.0f};
            v.x0_grain = {p[vi].x, p[vi].y, p[vi].z, 3.0f};
            v.phys0 = {295.0f, 0.0f, 1.0f, 0.0f};
            dst.push_back(v);
        }
    }
}

#include "bell_pit.h"
#include "crucible_sandbox.h"

void buildWorkbenchDiorama(std::vector<SurfaceVertex>& dst,
                           bool cutaway_active,
                           float slice_x,
                           Vec3 blade_pos,
                           float hammer_anim = 0.0f,
                           float hammer_x_local = 0.0f,
                           float billet_roll_deg = 90.0f,
                           float blade_len_m = 0.25f,
                           float seat_dy = 0.0f) {
    // 1. Bright daylight studio backdrop floor & rear wall (matId = 5)
    appendBox(dst, {0.0f, -0.34f, 0.0f}, {1.6f, 0.02f, 1.4f}, 5.0f);
    appendBox(dst, {0.0f, 0.25f, -0.52f}, {1.6f, 0.65f, 0.02f}, 5.0f);

    // 2. Heavy oak smithy workbench top & apron (matId = 4)
    appendBox(dst, {0.0f, -0.025f, 0.0f}, {0.58f, 0.025f, 0.24f}, 4.0f);
    appendBox(dst, {-0.50f, -0.18f, -0.18f}, {0.03f, 0.14f, 0.03f}, 4.0f);
    appendBox(dst, { 0.50f, -0.18f, -0.18f}, {0.03f, 0.14f, 0.03f}, 4.0f);
    appendBox(dst, {-0.50f, -0.18f,  0.18f}, {0.03f, 0.14f, 0.03f}, 4.0f);
    appendBox(dst, { 0.50f, -0.18f,  0.18f}, {0.03f, 0.14f, 0.03f}, 4.0f);

    // 3. Left Station: Refractory Stone Forge Hearth (matId = 1) + Glowing Charcoal Coals (matId = 2)
    appendBox(dst, {-0.33f, 0.015f,  0.00f}, {0.145f, 0.015f, 0.115f}, 1.0f);
    appendBox(dst, {-0.33f, 0.045f, -0.10f}, {0.145f, 0.030f, 0.018f}, 1.0f);
    appendBox(dst, {-0.33f, 0.036f,  0.10f}, {0.145f, 0.022f, 0.016f}, 1.0f);
    appendBox(dst, {-0.46f, 0.045f,  0.00f}, {0.018f, 0.030f, 0.115f}, 1.0f);
    appendBox(dst, {-0.20f, 0.040f,  0.00f}, {0.016f, 0.024f, 0.115f}, 1.0f);
    appendBox(dst, {-0.33f, 0.038f,  0.00f}, {0.112f, 0.012f, 0.082f}, 2.0f);

    // 4. Center Station: Forged Steel Anvil (matId = 3)
    appendBox(dst, {0.0f, 0.014f, 0.0f}, {0.135f, 0.014f, 0.068f}, 3.0f);
    appendBox(dst, {0.0f, 0.038f, 0.0f}, {0.095f, 0.016f, 0.042f}, 3.0f);
    appendBox(dst, {0.0f, 0.056f, 0.0f}, {0.155f, 0.010f, 0.054f}, 3.0f); // wide polished anvil face

    // 4a. Forged Blacksmith Tongs gripping the tang (-X end of the blade) & rotating smoothly with billet_roll_deg!
    {
        const float tang_x = blade_pos.x - 0.5f * blade_len_m;
        const float y_c = 0.5f * static_cast<float>(LivingBladeSim::kBladeW);
        const float tang_cy = blade_pos.y + y_c + seat_dy;
        const float tang_cz = blade_pos.z;
        const float alpha = (90.0f - billet_roll_deg) * (kPi / 180.0f);
        const float ca = std::cos(alpha);
        const float sa = std::sin(alpha);
        auto jawPt = [&](float lx, float ly, float lz) -> Vec3 {
            return {tang_x + lx, tang_cy + ly * ca + lz * sa, tang_cz - ly * sa + lz * ca};
        };
        // Twin forged iron gripping jaws clamped around the blade tang (rotate around X with the blade!)
        const Vec3 j_up = jawPt(-0.008f,  0.009f,  0.006f);
        const Vec3 j_dn = jawPt(-0.008f, -0.009f, -0.006f);
        appendBox(dst, j_up, {0.016f, 0.0038f, 0.0045f}, 3.0f);
        appendBox(dst, j_dn, {0.016f, 0.0038f, 0.0045f}, 3.0f);
        // Brass rivet hinge boss (matId = 6)
        appendBox(dst, {tang_x - 0.026f, tang_cy, tang_cz}, {0.007f, 0.007f, 0.008f}, 6.0f);
        // Twin long forged iron tong reins extending left for smith's grip
        const Vec3 r1 = jawPt(-0.088f,  0.006f,  0.003f);
        const Vec3 r2 = jawPt(-0.088f, -0.006f, -0.003f);
        appendBox(dst, r1, {0.062f, 0.0032f, 0.0032f}, 3.0f);
        appendBox(dst, r2, {0.062f, 0.0032f, 0.0032f}, 3.0f);
    }

    // 4b. Animated 3D Blacksmith Forging Hammer landing cleanly on the exact rotated blade face/edge!
    {
        const float alpha = (90.0f - billet_roll_deg) * (kPi / 180.0f);
        const float top_h = 0.006f + 0.013f * std::abs(std::cos(alpha));
        float swing_angle = 0.44f;
        Vec3 pivot{blade_pos.x + hammer_x_local - 0.155f, 0.145f + top_h, -0.022f};
        if (hammer_anim > 0.001f) {
            const float impact = (hammer_anim > 0.55f)
                ? ((hammer_anim - 0.55f) / 0.45f)
                : (1.0f - hammer_anim / 0.55f);
            swing_angle = -0.22f + 0.66f * (impact * impact);
            pivot = {blade_pos.x + hammer_x_local - 0.148f, 0.122f + top_h, -0.004f};
        }
        appendOrientedBox(dst, pivot, {0.068f, 0.0f, 0.0f}, {0.082f, 0.0058f, 0.0068f}, swing_angle, 4.0f);
        appendOrientedBox(dst, pivot, {0.136f, -0.004f, 0.0f}, {0.012f, 0.021f, 0.012f}, swing_angle, 3.0f);
        appendOrientedBox(dst, pivot, {0.136f,  0.018f, 0.0f}, {0.009f, 0.007f, 0.010f}, swing_angle, 3.0f);
        appendOrientedBox(dst, pivot, {0.120f,  0.000f, 0.0f}, {0.004f, 0.007f, 0.008f}, swing_angle, 6.0f);
    }

    // 5. Right Station: Brass-Framed Base for Glass Quench Tank (matId = 6)
    appendBox(dst, {0.34f, 0.006f, 0.0f}, {0.155f, 0.006f, 0.088f}, 3.0f);
    const float tx0 = 0.19f, tx1 = 0.49f, tz0 = -0.082f, tz1 = 0.082f;
    appendBox(dst, {tx0, 0.055f, tz0}, {0.004f, 0.052f, 0.004f}, 6.0f);
    appendBox(dst, {tx1, 0.055f, tz0}, {0.004f, 0.052f, 0.004f}, 6.0f);
    appendBox(dst, {tx0, 0.055f, tz1}, {0.004f, 0.052f, 0.004f}, 6.0f);
    appendBox(dst, {tx1, 0.055f, tz1}, {0.004f, 0.052f, 0.004f}, 6.0f);

    // 6. Sleek Brass Cutaway Slicer Frame Indicator when cutaway is active (matId = 6)
    if (cutaway_active) {
        const float cy = blade_pos.y + 0.016f + seat_dy;
        const float cz = blade_pos.z;
        appendBox(dst, {slice_x, cy - 0.024f, cz}, {0.0012f, 0.0016f, 0.016f}, 6.0f);
        appendBox(dst, {slice_x, cy + 0.024f, cz}, {0.0012f, 0.0016f, 0.016f}, 6.0f);
        appendBox(dst, {slice_x, cy, cz - 0.016f}, {0.0012f, 0.024f, 0.0016f}, 6.0f);
        appendBox(dst, {slice_x, cy, cz + 0.016f}, {0.0012f, 0.024f, 0.0016f}, 6.0f);
    }
}

void buildQuenchFxGeometry(std::vector<FxVertex>& dst,
                           const std::vector<FxParticle>& particles,
                           const OrbitCamera& cam) {
    auto emitFxQuad = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, Vec3 nrm, float alpha, float kind, float T_K) {
        const Vec3 pts[6] = {p0, p1, p2, p0, p2, p3};
        for (const auto& p : pts) {
            FxVertex v{};
            v.pos_kind = {p.x, p.y, p.z, kind};
            v.nrm_alpha = {nrm.x, nrm.y, nrm.z, alpha};
            v.color_temp = {1.0f, 1.0f, 1.0f, T_K};
            dst.push_back(v);
        }
    };

    // Quench Tank Liquid Volume & Meniscus (kind = 1)
    const float x0 = 0.195f, x1 = 0.485f, y0 = 0.013f, y_liq = 0.088f, y_top = 0.105f, z0 = -0.077f, z1 = 0.077f;
    // Top liquid meniscus
    emitFxQuad({x0, y_liq, z0}, {x1, y_liq, z0}, {x1, y_liq, z1}, {x0, y_liq, z1}, {0, 1, 0}, 0.56f, 1.0f, 300.0f);
    // Front/back/side liquid walls
    emitFxQuad({x0, y0, z1}, {x1, y0, z1}, {x1, y_liq, z1}, {x0, y_liq, z1}, {0, 0, 1}, 0.36f, 1.0f, 300.0f);
    emitFxQuad({x1, y0, z0}, {x0, y0, z0}, {x0, y_liq, z0}, {x1, y_liq, z0}, {0, 0, -1}, 0.36f, 1.0f, 300.0f);
    emitFxQuad({x0, y0, z0}, {x0, y0, z1}, {x0, y_liq, z1}, {x0, y_liq, z0}, {-1, 0, 0}, 0.36f, 1.0f, 300.0f);
    emitFxQuad({x1, y0, z1}, {x1, y0, z0}, {x1, y_liq, z0}, {x1, y_liq, z1}, {1, 0, 0}, 0.36f, 1.0f, 300.0f);

    // Outer Glass Tank Walls (kind = 0)
    const float gx0 = 0.191f, gx1 = 0.489f, gz0 = -0.081f, gz1 = 0.081f;
    emitFxQuad({gx0, y0, gz1}, {gx1, y0, gz1}, {gx1, y_top, gz1}, {gx0, y_top, gz1}, {0, 0, 1}, 0.14f, 0.0f, 300.0f);
    emitFxQuad({gx1, y0, gz0}, {gx0, y0, gz0}, {gx0, y_top, gz0}, {gx1, y_top, gz0}, {0, 0, -1}, 0.14f, 0.0f, 300.0f);
    emitFxQuad({gx0, y0, gz0}, {gx0, y0, gz1}, {gx0, y_top, gz1}, {gx0, y_top, gz0}, {-1, 0, 0}, 0.14f, 0.0f, 300.0f);
    emitFxQuad({gx1, y0, gz1}, {gx1, y0, gz0}, {gx1, y_top, gz0}, {gx1, y_top, gz1}, {1, 0, 0}, 0.14f, 0.0f, 300.0f);

    // Camera-facing billboards for Leidenfrost steam bubbles (kind=2) & hearth embers (kind=3)
    const Vec3 fwd = norm3(cam.target - cam.eye());
    const Vec3 right = norm3(cross3(fwd, {0.0f, 1.0f, 0.0f}));
    const Vec3 up = cross3(right, fwd);

    for (const auto& p : particles) {
        const float u = std::clamp(p.life / std::max(p.max_life, 0.01f), 0.0f, 1.0f);
        const float alpha = std::sin(u * kPi) * ((p.kind == 2) ? 0.58f : 0.95f);
        const Vec3 rx = right * p.size;
        const Vec3 uy = up * p.size;
        const Vec3 c0 = p.pos - rx - uy;
        const Vec3 c1 = p.pos + rx - uy;
        const Vec3 c2 = p.pos + rx + uy;
        const Vec3 c3 = p.pos - rx + uy;
        const Vec3 corners[6] = {c0, c1, c2, c0, c2, c3};
        const Vec2 uvs[6] = {{-1, -1}, {1, -1}, {1, 1}, {-1, -1}, {1, 1}, {-1, 1}};
        for (int k = 0; k < 6; ++k) {
            FxVertex v{};
            v.pos_kind = {corners[k].x, corners[k].y, corners[k].z, static_cast<float>(p.kind)};
            v.nrm_alpha = {uvs[k].x, uvs[k].y, p.size, alpha};
            v.color_temp = {1.0f, 1.0f, 1.0f, p.temp_K};
            dst.push_back(v);
        }
    }
}

void pushHudRect(std::vector<HudVertex>& dst, float x, float y, float w, float h, Vec4 col, float mode = 0.0f) {
    const float x1 = x + w, y1 = y + h;
    const HudVertex v0{{x, y, 0.0f, 0.0f}, col, mode, {}};
    const HudVertex v1{{x1, y, 1.0f, 0.0f}, col, mode, {}};
    const HudVertex v2{{x1, y1, 1.0f, 1.0f}, col, mode, {}};
    const HudVertex v3{{x, y1, 0.0f, 1.0f}, col, mode, {}};
    dst.push_back(v0); dst.push_back(v1); dst.push_back(v2);
    dst.push_back(v0); dst.push_back(v2); dst.push_back(v3);
}

void pushHudText(std::vector<HudVertex>& dst, float x, float y, float scale, Vec4 col, const std::string& text) {
    const float adv = 6.0f * scale;
    const float gw = 7.0f * scale;
    const float gh = 7.0f * scale;
    float cx = x;
    for (char ch : text) {
        if (ch >= 32 && ch < 128) {
            const uint32_t idx = static_cast<uint32_t>(ch - 32);
            const uint32_t gx = idx % BitmapFont::kCols;
            const uint32_t gy = idx / BitmapFont::kCols;
            const float u0 = static_cast<float>(gx * BitmapFont::kCellW) / static_cast<float>(BitmapFont::kAtlasW);
            const float v0 = static_cast<float>(gy * BitmapFont::kCellH) / static_cast<float>(BitmapFont::kAtlasH);
            const float u1 = static_cast<float>(gx * BitmapFont::kCellW + 7u) / static_cast<float>(BitmapFont::kAtlasW);
            const float v1 = static_cast<float>(gy * BitmapFont::kCellH + 7u) / static_cast<float>(BitmapFont::kAtlasH);
            const HudVertex q0{{cx, y, u0, v0}, col, 1.0f, {}};
            const HudVertex q1{{cx + gw, y, u1, v0}, col, 1.0f, {}};
            const HudVertex q2{{cx + gw, y + gh, u1, v1}, col, 1.0f, {}};
            const HudVertex q3{{cx, y + gh, u0, v1}, col, 1.0f, {}};
            dst.push_back(q0); dst.push_back(q1); dst.push_back(q2);
            dst.push_back(q0); dst.push_back(q2); dst.push_back(q3);
        }
        cx += adv;
    }
}

#include "ui_widgets.h"

struct WorkshopUiState {
    ActiveBench active_bench = ActiveBench::LivingBlade;
    ToolMode tool = ToolMode::Inspect;
    bool cutaway_active = false;
    float slice_t = 0.55f;
    bool mirror_clay = true;
    int loupe_mode = 3; // 0=off, 1=met, 2=atom, 3=dual
    bool show_strickle_editor = true;
    int active_cam_preset = 1; // 1=3/4, 2=Top, 3=Side/Hero
};

struct WorkshopUiEvents {
    bool switch_bench = false;
    ActiveBench target_bench = ActiveBench::LivingBlade;
    int cam_preset_clicked = 0; // 1=3/4, 2=Top, 3=Side/Close
    bool toggle_cutaway = false;
    bool toggle_loupe = false;
    bool export_clicked = false;
    bool reset_clicked = false;
    bool mic_clicked = false;

    // Bench 1 actions
    bool b1_heat = false;
    bool b1_roll_flat = false;
    bool b1_roll_bevel = false;
    bool b1_roll_edge = false;
    bool b1_flip180 = false;
    bool b1_hammer = false;
    bool b1_clay = false;
    bool b1_quench = false;
    bool b1_water = false;
    bool b1_oil = false;
    bool b1_temper = false;
    bool b1_strike = false;

    // Bench 2 actions
    bool b2_shape_mould = false;
    bool b2_add_vent = false;
    bool b2_pour = false;
    bool b2_break_mould = false;
    bool b2_strike = false;
    bool b2_crack = false;
    bool b2_prev_comm = false;
    bool b2_next_comm = false;
    bool b2_strickle_changed = false;
    int  b2_strickle_preset = -1;

    // Bench 3 actions
    int  b3_select_alloy = -1;
    bool b3_pour = false;
    bool b3_freeze = false;
    bool b3_fracture = false;
    bool b3_ring = false;
};

// Unified Mouse-First Immediate-Mode Workshop UI rendered via hud.vert/frag
WorkshopUiEvents buildWorkshopUi(std::vector<HudVertex>& dst,
                                 UiContext& ui,
                                 uint32_t width,
                                 uint32_t height,
                                 WorkshopUiState& uis,
                                 LivingBladeSim* sim,
                                 BellPitSim* bell,
                                 CrucibleSandbox* cruc,
                                 double gpu_ms) {
    WorkshopUiEvents ev{};
    const float W = static_cast<float>(width);
    const float H = static_cast<float>(height);
    const auto& P = ui.pal;
    char buf[160]{};

    // ========================================================================
    // 1. TOP BAR: Clickable Workshop Tabs + Quick Camera / Cutaway / Loupe Bar
    // ========================================================================
    const float topY = 8.0f;
    const float tabH = 30.0f;
    if (ui.tabButton(dst, 1001u, {14.0f, topY, 206.0f, tabH}, "1. FORGE & QUENCH [F1]",
                     uis.active_bench == ActiveBench::LivingBlade, "SWITCH TO BENCH 1: LIVING BLADE FORGE & QUENCH")) {
        ev.switch_bench = true; ev.target_bench = ActiveBench::LivingBlade;
    }
    if (ui.tabButton(dst, 1002u, {226.0f, topY, 224.0f, tabH}, "2. SHAPE & CAST BELL [F2]",
                     uis.active_bench == ActiveBench::BellPit, "SWITCH TO BENCH 2: STRICKLE BELL MOULD & BRONZE POUR")) {
        ev.switch_bench = true; ev.target_bench = ActiveBench::BellPit;
    }
    if (ui.tabButton(dst, 1003u, {456.0f, topY, 212.0f, tabH}, "3. LIVE 3D CRUCIBLE [F3]",
                     uis.active_bench == ActiveBench::Crucible, "SWITCH TO BENCH 3: LIVE 3D GPU CRUCIBLE & FE-TI")) {
        ev.switch_bench = true; ev.target_bench = ActiveBench::Crucible;
    }

    // Top-Right Quick View Controls: [3/4] [SIDE] [TOP] | [CUTAWAY] [LOUPES]
    const float qy = topY + 2.0f;
    const float qh = 26.0f;
    float qx = W - 14.0f;
    qx -= 96.0f;
    if (ui.pillButton(dst, 1010u, {qx, qy, 96.0f, qh}, uis.loupe_mode > 0 ? "LOUPES: ON" : "LOUPES: OFF",
                      uis.loupe_mode > 0, "TOGGLE 100UM METALLOGRAPH & 5NM LATTICE LOUPES [TAB]", P.accentBlue)) {
        ev.toggle_loupe = true;
    }
    qx -= 108.0f;
    if (ui.pillButton(dst, 1011u, {qx, qy, 102.0f, qh}, uis.cutaway_active ? "CUTAWAY: ON" : "CUTAWAY: OFF",
                      uis.cutaway_active, "TOGGLE LIVE 3D INTERIOR CROSS-SECTION [C]", P.accentAmber)) {
        ev.toggle_cutaway = true;
    }
    qx -= 54.0f;
    if (ui.pillButton(dst, 1012u, {qx, qy, 48.0f, qh}, "TOP", uis.active_cam_preset == 2, "TOP-DOWN VIEW [2]", P.accentGold)) {
        ev.cam_preset_clicked = 2;
    }
    qx -= 56.0f;
    if (ui.pillButton(dst, 1013u, {qx, qy, 52.0f, qh}, "SIDE", uis.active_cam_preset == 3, "CLOSE HERO / SIDE VIEW [3]", P.accentGold)) {
        ev.cam_preset_clicked = 3;
    }
    qx -= 52.0f;
    if (ui.pillButton(dst, 1014u, {qx, qy, 48.0f, qh}, "3/4", uis.active_cam_preset == 1, "3/4 WORKSHOP VIEW [1]", P.accentGold)) {
        ev.cam_preset_clicked = 1;
    }

    // ========================================================================
    // 2. LEFT VERTICAL GUIDED ACTION PANEL + INTERACTIVE SLIDERS
    // ========================================================================
    const float panelX = 14.0f;
    const float panelY = 46.0f;
    const float panelW = 242.0f;
    const float btnH   = 23.0f;
    const float gap    = 4.0f;

    if (uis.active_bench == ActiveBench::LivingBlade && sim) {
        const float panelH = 352.0f;
        ui.registerPanel(dst, {panelX, panelY, panelW, panelH}, P.panelBg, P.accentAmber);
        pushHudText(dst, panelX + 9.0f, panelY + 8.0f, 1.18f, P.inkDark, "WORKSHOP STEPS (BENCH 1)");

        float y = panelY + 25.0f;
        const float bx = panelX + 8.0f;
        const float bw = panelW - 16.0f;
        const bool is_hot = (sim->maxTempK() > 1030.0);
        const bool has_mart = (sim->avgMart() > 0.25);

        if (ui.actionButton(dst, 2001u, {bx, y, bw, btnH}, "1. HEAT IN HEARTH [H]",
                            sim->station() == BladeStation::Hearth, !is_hot && !has_mart,
                            "PLACE BILLET IN GLOWING COALS TO REACH FORGING/AUSTENITE TEMP", P.accentAmber)) {
            ev.b1_heat = true;
        }
        y += btnH + gap;

        // 2. Billet Orientation row: [FLAT 0] [BEVEL 20] [EDGE 90] [FLIP]
        pushHudText(dst, bx + 2.0f, y + 1.0f, 1.00f, P.inkMuted, std::string("2. ROTATE BILLET: ") + sim->billetRollLabel());
        y += 12.0f;
        const float rw = (bw - 9.0f) * 0.25f;
        const float rd = std::fmod(sim->billetRollTargetDeg() + 360.0f, 360.0f);
        if (ui.pillButton(dst, 2002u, {bx, y, rw, 21.0f}, "FLAT", (rd < 12.0f || rd > 348.0f),
                          "LAY FLAT 0 DEG: THINS THICKNESS & DRAWS LENGTH", P.accentAmber)) ev.b1_roll_flat = true;
        if (ui.pillButton(dst, 2003u, {bx + (rw + 3.0f), y, rw, 21.0f}, "BEV20", (rd >= 12.0f && rd < 48.0f),
                          "TILT 20 DEG: TAPERS CUTTING EDGE BEVEL", P.accentAmber)) ev.b1_roll_bevel = true;
        if (ui.pillButton(dst, 2004u, {bx + 2.0f * (rw + 3.0f), y, rw, 21.0f}, "EDGE90", (rd >= 60.0f && rd < 125.0f),
                          "UPRIGHT 90 DEG: NARROWS HEIGHT & STRAIGHTENS CURVE", P.accentAmber)) ev.b1_roll_edge = true;
        if (ui.pillButton(dst, 2005u, {bx + 3.0f * (rw + 3.0f), y, rw, 21.0f}, "FLIP", (rd >= 150.0f && rd <= 210.0f),
                          "FLIP BILLET 180 DEG ON ANVIL [Z]", P.accentBlue)) ev.b1_flip180 = true;
        y += 21.0f + gap;

        if (ui.actionButton(dst, 2006u, {bx, y, bw, btnH}, "3. STRIKE HAMMER [F]",
                            uis.tool == ToolMode::ForgeHammer, is_hot,
                            "FORGE BILLET ON ANVIL (USE A/D OR SLIDER TO POSITION)", P.accentAmber)) {
            ev.b1_hammer = true;
        }
        y += btnH + gap;

        if (ui.actionButton(dst, 2007u, {bx, y, bw, btnH}, "4. PAINT HAMON CLAY [P/B]",
                            uis.tool == ToolMode::ClayBrush, is_hot && sim->forgeBlowsHot() > 0,
                            "APPLY INSULATING YAKIBA-TSUCHI CLAY COAT TO SPINE", P.accentGold)) {
            ev.b1_clay = true;
        }
        y += btnH + gap;

        // 5. Quench button + [WATER] [OIL] pills
        const float qw = bw - 102.0f;
        if (ui.actionButton(dst, 2008u, {bx, y, qw, btnH}, "5. QUENCH [Q]",
                            sim->station() == BladeStation::Quench, is_hot,
                            "PLUNGE BLADE INTO QUENCH TANK FOR MARTENSITE & SORI", P.accentBlue)) {
            ev.b1_quench = true;
        }
        if (ui.pillButton(dst, 2009u, {bx + qw + 4.0f, y, 50.0f, btnH}, "WATER",
                          sim->medium() == QuenchMedium::Water, "WATER BATH (FAST QUENCH, STRONG SORI)", P.accentBlue)) ev.b1_water = true;
        if (ui.pillButton(dst, 2010u, {bx + qw + 58.0f, y, 44.0f, btnH}, "OIL",
                          sim->medium() == QuenchMedium::Oil, "OIL BATH (GENTLE QUENCH, CRACK-SAFE)", P.accentAmber)) ev.b1_oil = true;
        y += btnH + gap;

        if (ui.actionButton(dst, 2011u, {bx, y, bw, btnH}, "6. TEMPER EMBERS [T]",
                            sim->station() == BladeStation::Temper, has_mart && sim->probeCell().oxide_nm < 15.0,
                            "REHEAT TO ~530K FOR TOUGHNESS & TEMPER OXIDE COLORS", P.accentGold)) {
            ev.b1_temper = true;
        }
        y += btnH + gap;

        if (ui.actionButton(dst, 2012u, {bx, y, bw, btnH}, "7. STRIKE & LISTEN [SPACE]",
                            uis.tool == ToolMode::Strike, has_mart,
                            "RING FINISHED BLADE VIA 3D QM6 MODAL AUDIO", P.accentGreen)) {
            ev.b1_strike = true;
        }
        y += btnH + gap;

        // Interactive Sliders: Anvil Slide X, Cutaway Plane %, Time Speed
        float anvil_mm = sim->billetAnvilX() * 1000.0f;
        if (ui.sliderFloat(dst, 2020u, {bx, y, bw, 28.0f}, "ANVIL SLIDE [A/D]", anvil_mm, -85.0f, 85.0f, "%+.0fMM",
                           "SLIDE BILLET LEFT/RIGHT UNDER THE FORGING HAMMER")) {
            sim->setBilletAnvilX(anvil_mm * 0.001f);
        }
        y += 31.0f;

        float cut_pct = uis.slice_t * 100.0f;
        if (ui.sliderFloat(dst, 2021u, {bx, y, bw, 28.0f}, "CUTAWAY PLANE", cut_pct, 5.0f, 95.0f, "%.0f%%",
                           "DRAG TO SLICE THROUGH 3D BLADE MICROSTRUCTURE")) {
            uis.slice_t = cut_pct * 0.01f;
            uis.cutaway_active = true;
        }
        y += 31.0f;

        float spd = sim->simSpeed();
        if (ui.sliderFloat(dst, 2022u, {bx, y, bw, 28.0f}, "TIME SPEED", spd, 1.0f, 500.0f, "%.0fX",
                           "ACCELERATE HEATING, QUENCHING & TEMPERING", true)) {
            sim->setSimSpeed(spd);
        }
        y += 32.0f;

        // Bottom Export / Mic / Reset row
        const float ew = (bw - 8.0f) / 3.0f;
        if (ui.pillButton(dst, 2030u, {bx, y, ew, 21.0f}, "STL/SVG", false, "EXPORT 3D STL & 1:1 SVG TEMPLATE [X]", P.accentBlue)) ev.export_clicked = true;
        if (ui.pillButton(dst, 2031u, {bx + ew + 4.0f, y, ew, 21.0f}, "MIC [R]", false, "RECORD 2S REAL MIC STRIKE & MATCH FEM [R]", P.accentGreen)) ev.mic_clicked = true;
        if (ui.pillButton(dst, 2032u, {bx + 2.0f * (ew + 4.0f), y, ew, 21.0f}, "RESET", false, "RESET BENCH 1 BILLET", P.accentRed)) ev.reset_clicked = true;

        // Top-Right Telemetry Card (Bench 1)
        const float rx = W - 322.0f;
        const float ry = 46.0f;
        ui.registerPanel(dst, {rx, ry, 308.0f, 162.0f}, P.panelBg, P.accentBlue);
        const auto& probe = sim->probeCell();
        std::snprintf(buf, sizeof(buf), "T PROBE: %.0f K (%.0f C) | %s", probe.T_K, probe.T_K - 273.15, sim->billetRollLabel());
        pushHudText(dst, rx + 10.0f, ry + 10.0f, 1.18f, P.inkDark, buf);
        std::snprintf(buf, sizeof(buf), "MARTENSITE: %4.1f%% | PEARL: %4.1f%%", probe.f_mart * 100.0, probe.f_pearl * 100.0);
        pushHudText(dst, rx + 10.0f, ry + 28.0f, 1.25f, P.accentBlue, buf);
        std::snprintf(buf, sizeof(buf), "SORI WARP: %+.2f MM (QM6 FP64)", sim->soriMm());
        pushHudText(dst, rx + 10.0f, ry + 46.0f, 1.28f, P.accentAmber, buf);
        std::snprintf(buf, sizeof(buf), "MODAL F0: %.1f HZ (Q-1 %.2fE-4)", sim->fundHz(), sim->fundQInv() * 1e4);
        pushHudText(dst, rx + 10.0f, ry + 64.0f, 1.24f, P.inkDark, buf);
        std::snprintf(buf, sizeof(buf), "FORGE L=%.1fMM D=%.1fUM EPS=%.2f", sim->forgedLengthMm(), std::exp(probe.ln_d_um), sim->maxEpsP());
        pushHudText(dst, rx + 10.0f, ry + 82.0f, 1.18f, P.inkDark, buf);
        std::snprintf(buf, sizeof(buf), "OXIDE: %.1f NM | STRESS: %.0f MPA", probe.oxide_nm, sim->peakStressMPa());
        pushHudText(dst, rx + 10.0f, ry + 100.0f, 1.18f, P.inkMuted, buf);
        std::snprintf(buf, sizeof(buf), "CRACKS: %d | MASS: %.4f | GPU %.2fMS", sim->crackCount(), sim->massConservationRatio(), gpu_ms);
        pushHudText(dst, rx + 10.0f, ry + 118.0f, 1.14f, sim->crackCount() > 0 ? P.accentRed : P.inkMuted, buf);
        std::snprintf(buf, sizeof(buf), "BLOWS HOT/COLD: %d/%d | FIBER %.0f%%", sim->forgeBlowsHot(), sim->forgeBlowsCold(), sim->avgFiberStrength() * 100.0);
        pushHudText(dst, rx + 10.0f, ry + 136.0f, 1.12f, P.inkMuted, buf);

        // Bottom-Left Live Fe-C CCT Diagram
        const float cctW = 242.0f;
        const float cctH = 148.0f;
        const float cctX = 14.0f;
        const float cctY = H - cctH - 36.0f;
        ui.registerPanel(dst, {cctX, cctY - 20.0f, cctW, cctH + 24.0f}, P.panelBg, P.accentBlue);
        pushHudText(dst, cctX + 8.0f, cctY - 14.0f, 1.12f, P.inkDark, "FE-0.8C CCT DIAGRAM (LOG T, T)");
        pushHudRect(dst, cctX + 4.0f, cctY, cctW - 8.0f, cctH, {1.0f, 1.0f, 1.0f, 0.96f}, 2.0f);
        pushHudText(dst, cctX + 10.0f, cctY + 10.0f, 1.05f, {0.72f, 0.18f, 0.12f, 1.0f}, "A1 1000K");
        pushHudText(dst, cctX + 10.0f, cctY + cctH - 30.0f, 1.05f, P.accentBlue, "MS 474K");
        pushHudText(dst, cctX + cctW - 72.0f, cctY + 54.0f, 1.05f, {0.58f, 0.34f, 0.08f, 1.0f}, "PEARLITE");

    } else if (uis.active_bench == ActiveBench::BellPit && bell) {
        const float panelH = 358.0f;
        ui.registerPanel(dst, {panelX, panelY, panelW, panelH}, P.panelBg, P.accentGold);
        pushHudText(dst, panelX + 9.0f, panelY + 8.0f, 1.16f, P.inkDark, "5-STEP BELL CASTING FLOW");

        float y = panelY + 25.0f;
        const float bx = panelX + 8.0f;
        const float bw = panelW - 16.0f;
        const BellStage stg = bell->stage();

        if (ui.actionButton(dst, 3001u, {bx, y, bw, btnH}, "1. SHAPE BELL MOULD",
                            stg == BellStage::Moulding, stg == BellStage::Moulding,
                            "USE 2D STRICKLE HANDLES BELOW TO SHAPE YOUR CUSTOM 3D MOULD", P.accentGold)) {
            ev.b2_shape_mould = true;
            uis.show_strickle_editor = true;
        }
        y += btnH + gap;

        std::snprintf(buf, sizeof(buf), "2. ADD 3D VENT (%zu | %.1f%% POR)", bell->vents().size(), bell->avgPorosity() * 100.0);
        if (ui.actionButton(dst, 3002u, {bx, y, bw, btnH}, buf,
                            stg == BellStage::Venting, stg == BellStage::Moulding || bell->avgPorosity() > 0.04,
                            "BORE 3D LUFTPFEIFE GAS VENT THROUGH LOAM COPE (DROPS POROSITY!)", P.accentBlue)) {
            ev.b2_add_vent = true;
        }
        y += btnH + gap;

        std::snprintf(buf, sizeof(buf), bell->isPouring() ? "3. POURING BRONZE (%.0f%%)..." : "3. POUR MOLTEN BRONZE [G]",
                      bell->pourFill() * 100.0);
        if (ui.actionButton(dst, 3003u, {bx, y, bw, btnH}, buf,
                            stg == BellStage::Pouring, stg == BellStage::Venting,
                            "POUR 1150 C MOLTEN CU-SN BRONZE FROM FURNACE INTO MOULD", P.accentAmber)) {
            ev.b2_pour = true;
        }
        y += btnH + gap;

        if (ui.actionButton(dst, 3004u, {bx, y, bw, btnH}, "4. BREAK CLAY MOULD [U]",
                            stg == BellStage::BreakMould, stg == BellStage::Pouring && !bell->isPouring(),
                            "HOIST & BREAK BAKED LOAM COPE TO REVEAL YOUR CUSTOM BELL", P.accentAmber)) {
            ev.b2_break_mould = true;
        }
        y += btnH + gap;

        if (ui.actionButton(dst, 3005u, {bx, y, bw, btnH}, "5. STRIKE YOUR BELL [SPACE]",
                            stg == BellStage::RingTune, stg == BellStage::BreakMould || !bell->showCope(),
                            "RING YOUR CUSTOM CAST BELL VIA 3D QM6/EAS-9 AUDIO", P.accentGreen)) {
            ev.b2_strike = true;
        }
        y += btnH + gap;

        // Commission selector + Crack Test row
        const float cw = 34.0f;
        if (ui.pillButton(dst, 3006u, {bx, y, cw, 21.0f}, "<", false, "PREVIOUS HISTORICAL COMMISSION [P]", P.accentBlue)) ev.b2_prev_comm = true;
        if (ui.pillButton(dst, 3007u, {bx + cw + 3.0f, y, cw, 21.0f}, ">", false, "NEXT HISTORICAL COMMISSION [N]", P.accentBlue)) ev.b2_next_comm = true;
        if (ui.pillButton(dst, 3008u, {bx + 2.0f * (cw + 3.0f), y, bw - 2.0f * (cw + 3.0f), 21.0f},
                          bell->isCracked() ? "CRACK: ON [K]" : "CRACK TEST [K]",
                          bell->isCracked(), "TOGGLE 3D MERIDIONAL CRACK (DOUBLET BEATING!)", P.accentRed)) {
            ev.b2_crack = true;
        }
        y += 21.0f + gap;

        // Toggle bottom-left card between 2D Strickle Designer and Cu-Sn Phase/Spectrum
        if (ui.pillButton(dst, 3009u, {bx, y, bw, 20.0f},
                          uis.show_strickle_editor ? "VIEW: STRICKLE EDITOR -> PHASE" : "VIEW: PHASE CHART -> STRICKLE",
                          uis.show_strickle_editor, "TOGGLE 2D STRICKLE MOULD DESIGNER VS CU-SN PHASE DIAGRAM", P.accentGold)) {
            uis.show_strickle_editor = !uis.show_strickle_editor;
        }
        y += 20.0f + gap;

        // Interactive Sliders: Tin %, Cutaway Plane %, Time Speed
        float tin_pct = static_cast<float>(bell->tinWtPct());
        if (ui.sliderFloat(dst, 3020u, {bx, y, bw, 28.0f}, "ALLOY TIN % [-/+]", tin_pct, 10.0f, 25.0f, "%.1f%%",
                           "10% DUCTILE COPPER | 20% BELL BRONZE | 25% BRITTLE LIBERTY")) {
            bell->setTinPct(static_cast<double>(tin_pct), false);
        }
        y += 31.0f;

        float cut_pct = uis.slice_t * 100.0f;
        if (ui.sliderFloat(dst, 3021u, {bx, y, bw, 28.0f}, "CUTAWAY PLANE", cut_pct, 8.0f, 92.0f, "%.0f%%",
                           "DRAG TO INSPECT MOULD FILL, WALL THICKNESS & DENDRITES")) {
            uis.slice_t = cut_pct * 0.01f;
            uis.cutaway_active = true;
        }
        y += 31.0f;

        float spd = bell->simSpeed();
        if (ui.sliderFloat(dst, 3022u, {bx, y, bw, 28.0f}, "COOLING SPEED", spd, 1.0f, 500.0f, "%.0fX",
                           "ACCELERATE BRONZE SOLIDIFICATION & COOLING IN PIT", true)) {
            bell->setSimSpeed(spd);
        }
        y += 32.0f;

        // Export / Mic / Reset row
        const float ew = (bw - 8.0f) / 3.0f;
        if (ui.pillButton(dst, 3030u, {bx, y, ew, 21.0f}, "STL/SVG", false, "EXPORT YOUR CUSTOM BELL STL + STRICKLE SVG [X]", P.accentBlue)) ev.export_clicked = true;
        if (ui.pillButton(dst, 3031u, {bx + ew + 4.0f, y, ew, 21.0f}, "MIC [R]", false, "RECORD 2S REAL MIC BELL STRIKE & MATCH FEM [R]", P.accentGreen)) ev.mic_clicked = true;
        if (ui.pillButton(dst, 3032u, {bx + 2.0f * (ew + 4.0f), y, ew, 21.0f}, "RESET", false, "RESET BELL PIT", P.accentRed)) ev.reset_clicked = true;

        // Top-Right Commission + Perrin 5-Partial Telemetry Card (Bench 2)
        const auto& lv = bell->activeCommission();
        const auto pp = bell->partials();
        const float rx = W - 362.0f;
        const float ry = 46.0f;
        ui.registerPanel(dst, {rx, ry, 348.0f, 202.0f}, P.panelBg, P.accentGold);

        std::snprintf(buf, sizeof(buf), "[%d/%d] %s (%s)", bell->commissionIndex() + 1, bell->commissionCount(),
                      lv.title.c_str(), lv.year.c_str());
        if (std::strlen(buf) > 44) buf[44] = '\0';
        pushHudText(dst, rx + 10.0f, ry + 9.0f, 1.22f, P.accentAmber, buf);

        const double full_hz = pp.f_prime / std::max<double>(lv.scale, 1.0);
        std::snprintf(buf, sizeof(buf), "CU-%.0fSN | %.0fKG | STRIKE %s | %s",
                      bell->tinWtPct(), bell->bellMassKg(),
                      engine::noteName(static_cast<float>(full_hz)).c_str(),
                      bell->isCracked() ? "CRACKED!" : (bell->avgPorosity() > 0.04 ? "POROUS" : "CLEAR"));
        pushHudText(dst, rx + 10.0f, ry + 27.0f, 1.15f, bell->isCracked() ? P.accentRed : P.accentBlue, buf);

        std::snprintf(buf, sizeof(buf), "T BELL: %.0f K | VENTS: %zu | POR: %.1f%%",
                      bell->avgTempK(), bell->vents().size(), bell->avgPorosity() * 100.0);
        pushHudText(dst, rx + 10.0f, ry + 45.0f, 1.18f, bell->avgPorosity() > 0.04 ? P.accentRed : P.inkDark, buf);

        const double r_hum = (pp.f_nominal > 1.0) ? (2.0 * pp.f_hum / pp.f_nominal) : 0.500;
        const double r_prm = (pp.f_nominal > 1.0) ? (2.0 * pp.f_prime / pp.f_nominal) : 1.000;
        const double r_trc = (pp.f_nominal > 1.0) ? (2.0 * pp.f_tierce / pp.f_nominal) : 1.183;
        const double r_qnt = (pp.f_nominal > 1.0) ? (2.0 * pp.f_quint / pp.f_nominal) : 1.507;

        std::snprintf(buf, sizeof(buf), "HUM    :%6.1f HZ (%.3f) SPLIT %4.1f CT", pp.f_hum, r_hum, pp.hum_split_ct);
        pushHudText(dst, rx + 10.0f, ry + 66.0f, 1.18f, pp.hum_split_ct > 5.0 ? P.accentRed : P.inkDark, buf);
        std::snprintf(buf, sizeof(buf), "PRIME  :%6.1f HZ (%.3f) SPLIT %4.1f CT", pp.f_prime, r_prm, pp.prime_split_ct);
        pushHudText(dst, rx + 10.0f, ry + 84.0f, 1.18f, pp.prime_split_ct > 5.0 ? P.accentRed : P.inkDark, buf);
        std::snprintf(buf, sizeof(buf), "TIERCE :%6.1f HZ (%.3f) SPLIT %4.1f CT", pp.f_tierce, r_trc, pp.tierce_split_ct);
        pushHudText(dst, rx + 10.0f, ry + 102.0f, 1.18f, pp.tierce_split_ct > 5.0 ? P.accentRed : P.inkDark, buf);
        std::snprintf(buf, sizeof(buf), "QUINT  :%6.1f HZ (%.3f)", pp.f_quint, r_qnt);
        pushHudText(dst, rx + 10.0f, ry + 120.0f, 1.18f, P.inkMuted, buf);
        std::snprintf(buf, sizeof(buf), "NOMINAL:%6.1f HZ (2.000) Q-1 %.2fE-4", pp.f_nominal, pp.hum_zeta * 2e4);
        pushHudText(dst, rx + 10.0f, ry + 138.0f, 1.18f, P.accentAmber, buf);

        std::string target_str = "FREE PIT SANDBOX";
        if (!lv.bells.empty()) {
            const auto& b0 = lv.bells[0];
            target_str = "GOAL: " + b0.name + " " + (b0.noteText.empty() ? "CLEAR" : b0.noteText);
        }
        if (target_str.size() > 42) target_str.resize(42);
        pushHudText(dst, rx + 10.0f, ry + 158.0f, 1.12f, P.inkDark, target_str);

        std::snprintf(buf, sizeof(buf), "GC: %.0f J/M2 | FEM %.0fMS | GPU %.2fMS", bell->alloyGc(), pp.solve_ms, gpu_ms);
        pushHudText(dst, rx + 10.0f, ry + 178.0f, 1.12f, P.inkMuted, buf);

        // Bottom-Left: Interactive 2D Strickle-Board Mould Designer OR Cu-Sn Phase & Spectrum Card!
        const float blW = 296.0f;
        const float blH = 220.0f;
        const float blX = 14.0f;
        const float blY = H - blH - 36.0f;
        if (uis.show_strickle_editor) {
            BellStrickleParams sp = bell->strickleParams();
            int p_idx = bell->stricklePreset();
            int preset_clicked = -1;
            if (ui.strickleDesigner(dst, {blX, blY, blW, blH}, sp, p_idx, bell->stations(),
                                    bell->bellMassKg(), pp.f_hum, pp.f_prime, preset_clicked)) {
                bell->setStrickleParams(sp, p_idx, false);
                ev.b2_strickle_changed = true;
            }
            if (preset_clicked >= 0) {
                ev.b2_strickle_preset = preset_clicked;
            }
        } else {
            ui.registerPanel(dst, {blX, blY, blW, blH}, P.panelBg, P.accentGold);
            pushHudText(dst, blX + 8.0f, blY + 7.0f, 1.18f, P.inkDark, "CU-SN PHASE & PERRIN SPECTRUM");
            pushHudRect(dst, blX + 6.0f, blY + 24.0f, blW - 12.0f, blH - 30.0f, {1.0f, 1.0f, 1.0f, 0.96f}, 3.0f);
            pushHudText(dst, blX + 12.0f, blY + 32.0f, 1.05f, P.accentAmber, "LIQUIDUS");
            pushHudText(dst, blX + 12.0f, blY + 78.0f, 1.05f, P.inkDark, "ALPHA");
            pushHudText(dst, blX + 150.0f, blY + 78.0f, 1.05f, P.accentBlue, "ALPHA+DELTA");
            pushHudText(dst, blX + 12.0f, blY + blH - 22.0f, 1.05f, P.inkLight,
                        bell->isCracked() ? "SPLIT DOUBLETS (BEATING)" : "HUM  PRM  TRC  QNT  NOM");
        }

    } else if (uis.active_bench == ActiveBench::Crucible && cruc) {
        const float panelH = 266.0f;
        ui.registerPanel(dst, {panelX, panelY, panelW, panelH}, P.panelBg, {0.34f, 0.44f, 0.78f, 1.0f});
        pushHudText(dst, panelX + 9.0f, panelY + 8.0f, 1.16f, P.inkDark, "3D CRUCIBLE SANDBOX");

        float y = panelY + 25.0f;
        const float bx = panelX + 8.0f;
        const float bw = panelW - 16.0f;

        // Alloy selector pills: [FE-C] [CU-SN] [FE-TI]
        pushHudText(dst, bx + 2.0f, y + 1.0f, 1.00f, P.inkMuted, "SELECT ALLOY CARD:");
        y += 12.0f;
        const float aw = (bw - 6.0f) / 3.0f;
        if (ui.pillButton(dst, 4001u, {bx, y, aw, 22.0f}, "FE-C", cruc->alloy() == CrucibleAlloy::FeC,
                          "FE-0.8C HIGH-CARBON STEEL CARD [1]", P.accentBlue)) ev.b3_select_alloy = 0;
        if (ui.pillButton(dst, 4002u, {bx + aw + 3.0f, y, aw, 22.0f}, "CU-SN", cruc->alloy() == CrucibleAlloy::CuSn,
                          "CU-20SN BELL BRONZE CARD [2]", P.accentGold)) ev.b3_select_alloy = 1;
        if (ui.pillButton(dst, 4003u, {bx + 2.0f * (aw + 3.0f), y, aw, 22.0f}, "FE-TI", cruc->alloy() == CrucibleAlloy::FeTi,
                          "FE-TI B2/C14 (.TDB-FREE FP16 AMLP) [3]", {0.44f, 0.24f, 0.72f, 1.0f})) ev.b3_select_alloy = 2;
        y += 22.0f + gap + 2.0f;

        if (ui.actionButton(dst, 4004u, {bx, y, bw, btnH}, "1. POUR MOLTEN [G]",
                            cruc->isPouring(), false,
                            "POUR FRESH MOLTEN ALLOY INTO GRAPHITE CRUCIBLE", P.accentAmber)) ev.b3_pour = true;
        y += btnH + gap;

        if (ui.actionButton(dst, 4005u, {bx, y, bw, btnH}, "2. FREEZE / QUENCH [Q]",
                            false, cruc->isPouring(),
                            "RAPIDLY SOLIDIFY MELT INTO CRYSTALLINE PHASES", P.accentBlue)) ev.b3_freeze = true;
        y += btnH + gap;

        const char* fracLbl = (cruc->crackStage() == 0) ? "3. FRACTURE SPLIT [K]" :
                              (cruc->crackStage() == 1) ? "3. SPLIT THROUGH! [K]" : "3. HEAL / RECAST [K]";
        if (ui.actionButton(dst, 4006u, {bx, y, bw, btnH}, fracLbl,
                            cruc->crackStage() > 0, false,
                            "CARVE WATERTIGHT 3D CLEAVAGE FISSURE IN SURFACE NETS", P.accentRed)) ev.b3_fracture = true;
        y += btnH + gap;

        if (ui.actionButton(dst, 4007u, {bx, y, bw, btnH}, "4. RING SHAPE [SPACE]",
                            cruc->strikeAmp() > 0.05, true,
                            "STRIKE LIVE 3D SHAPE (VOXEL-TO-QM6 AUDIO)", P.accentGreen)) ev.b3_ring = true;
        y += btnH + gap + 2.0f;

        float cut_pct = uis.slice_t * 100.0f;
        if (ui.sliderFloat(dst, 4020u, {bx, y, bw, 28.0f}, "CUTAWAY PLANE", cut_pct, 5.0f, 95.0f, "%.0f%%",
                           "SLICE THROUGH LIVE GPU SURFACE NETS INGOT")) {
            uis.slice_t = cut_pct * 0.01f;
            uis.cutaway_active = true;
        }
        y += 32.0f;

        const float ew = (bw - 8.0f) / 3.0f;
        if (ui.pillButton(dst, 4030u, {bx, y, ew, 21.0f}, "STL [X]", false, "EXPORT LIVE SURFACE NETS 3D STL [X]", P.accentBlue)) ev.export_clicked = true;
        if (ui.pillButton(dst, 4031u, {bx + ew + 4.0f, y, ew, 21.0f}, "MIC [R]", false, "MATCH LIVE MIC STRIKE AGAINST VOXEL-TO-QM6 [R]", P.accentGreen)) ev.mic_clicked = true;
        if (ui.pillButton(dst, 4032u, {bx + 2.0f * (ew + 4.0f), y, ew, 21.0f}, "RESET", false, "RESET CRUCIBLE INGOT", P.accentRed)) ev.reset_clicked = true;

        // Top-Right Telemetry Card (Bench 3)
        const auto sn = cruc->surfaceStats();
        const auto pr = cruc->probe();
        const auto mod = cruc->modalTelemetry();
        const auto& card = cruc->activeCard();
        const float rx = W - 368.0f;
        const float ry = 46.0f;
        ui.registerPanel(dst, {rx, ry, 354.0f, 198.0f}, P.panelBg, {0.34f, 0.44f, 0.78f, 1.0f});

        std::snprintf(buf, sizeof(buf), "ALLOY: %s", cruc->alloyShortName());
        pushHudText(dst, rx + 10.0f, ry + 9.0f, 1.24f, (cruc->alloy() == CrucibleAlloy::FeTi) ? Vec4{0.44f, 0.24f, 0.72f, 1.0f} : P.accentAmber, buf);
        std::snprintf(buf, sizeof(buf), "GPU AMLP: %s (%.2fKB) | ALUT: %s",
                      cruc->amlpActive() ? "ACTIVE" : "OFF",
                      static_cast<double>(cruc->amlpSizeBytes()) / 1000.0,
                      card.has_lut ? "ON" : "OFF");
        pushHudText(dst, rx + 10.0f, ry + 28.0f, 1.15f, P.accentBlue, buf);
        std::snprintf(buf, sizeof(buf), "SURFACE NETS: %uV %uT | %.2fMS", sn.vertex_count, sn.triangle_count, sn.gpu_time_ms);
        pushHudText(dst, rx + 10.0f, ry + 46.0f, 1.15f, P.inkDark, buf);
        std::snprintf(buf, sizeof(buf), "T PROBE: %.0f K (%.0f C) | OX %.1fNM", pr.T_K, pr.T_K - 273.15, pr.oxide_nm);
        pushHudText(dst, rx + 10.0f, ry + 64.0f, 1.15f, P.inkDark, buf);

        if (cruc->alloy() == CrucibleAlloy::FeTi) {
            std::snprintf(buf, sizeof(buf), "B2 %4.1f%% | C14 LAVES %4.1f%% | BCC %3.1f%%", pr.f1 * 100.0, pr.f3 * 100.0, pr.f2 * 100.0);
        } else if (cruc->alloy() == CrucibleAlloy::CuSn) {
            std::snprintf(buf, sizeof(buf), "ALPHA %4.1f%% | DELTA %4.1f%% | LIQ %3.1f%%", pr.f3 * 100.0, pr.f2 * 100.0, pr.f1 * 100.0);
        } else {
            std::snprintf(buf, sizeof(buf), "MART %4.1f%% | PEARL %4.1f%% | AUST %3.1f%%", pr.f2 * 100.0, pr.f3 * 100.0, pr.f1 * 100.0);
        }
        pushHudText(dst, rx + 10.0f, ry + 82.0f, 1.14f, {0.44f, 0.24f, 0.72f, 1.0f}, buf);

        std::snprintf(buf, sizeof(buf), "3D QM6 MODAL (%u HEX, %.0fMS):", mod.hex_elems, mod.solve_ms);
        pushHudText(dst, rx + 10.0f, ry + 102.0f, 1.14f, P.inkDark, buf);
        std::snprintf(buf, sizeof(buf), "F0:%6.1f | F1:%6.1f | F2:%6.1f HZ", mod.f0_hz, mod.f1_hz, mod.f2_hz);
        pushHudText(dst, rx + 10.0f, ry + 120.0f, 1.15f, P.accentBlue, buf);
        const char* crackTxt = (cruc->crackStage() == 0) ? "INTACT" :
                               (cruc->crackStage() == 1) ? "DEEP 3D FISSURE" : "SPLIT (2 WATERTIGHT)";
        std::snprintf(buf, sizeof(buf), "FRACTURE: %s", crackTxt);
        pushHudText(dst, rx + 10.0f, ry + 140.0f, 1.18f, (cruc->crackStage() > 0) ? P.accentRed : P.inkDark, buf);
        std::snprintf(buf, sizeof(buf), "E:%.0fGPA RHO:%.0f | GPU %.2fMS", card.E * 1e-9, card.rho, gpu_ms);
        pushHudText(dst, rx + 10.0f, ry + 160.0f, 1.14f, P.inkMuted, buf);
        std::snprintf(buf, sizeof(buf), "MPM PARTICLES: %u | %s", cruc->particleCount(), cruc->isPouring() ? "POURING" : "SOLID");
        pushHudText(dst, rx + 10.0f, ry + 178.0f, 1.12f, P.inkMuted, buf);

        // Bottom-Left Live Fe-Ti Phase Diagram + 3D Modal Spectrum
        const float diagW = 266.0f;
        const float diagH = 152.0f;
        const float diagX = 14.0f;
        const float diagY = H - diagH - 36.0f;
        ui.registerPanel(dst, {diagX, diagY - 20.0f, diagW, diagH + 24.0f}, P.panelBg, {0.34f, 0.44f, 0.78f, 1.0f});
        pushHudText(dst, diagX + 8.0f, diagY - 14.0f, 1.12f, P.inkDark,
                    (cruc->alloy() == CrucibleAlloy::FeTi) ? "FE-TI (.TDB-FREE) + 3D MODES" : "ALLOY PHASE + 3D MODES");
        pushHudRect(dst, diagX + 4.0f, diagY, diagW - 8.0f, diagH, {1.0f, 1.0f, 1.0f, 0.96f}, 4.0f);
        if (cruc->alloy() == CrucibleAlloy::FeTi) {
            pushHudText(dst, diagX + 10.0f, diagY + 8.0f, 1.02f, P.accentAmber, "LIQUIDUS 1703K");
            pushHudText(dst, diagX + 114.0f, diagY + 44.0f, 1.02f, {0.44f, 0.24f, 0.72f, 1.0f}, "C14 LAVES");
            pushHudText(dst, diagX + 196.0f, diagY + 44.0f, 1.02f, P.accentBlue, "B2 FETI");
        }
        pushHudText(dst, diagX + 10.0f, diagY + diagH - 16.0f, 1.02f, P.inkLight, "VOXEL-TO-QM6 3D SPECTRUM");
    }

    // ========================================================================
    // 3. DUAL LOUPE CAPTIONS (bottom-right brass-rimmed lenses)
    // ========================================================================
    const float rad = std::min(W, H) * 0.125f;
    const float cy = H * 0.72f;
    const char* capMet = (uis.active_bench == ActiveBench::BellPit) ? "100 UM CU-SN DENDRITES" :
                         (uis.active_bench == ActiveBench::Crucible && cruc && cruc->alloy() == CrucibleAlloy::FeTi) ? "100 UM B2/C14 FE-TI" :
                         (uis.active_bench == ActiveBench::Crucible && cruc && cruc->alloy() == CrucibleAlloy::CuSn) ? "100 UM CU-SN DENDRITES" :
                         "100 UM METALLOGRAPH";
    const char* capLat = (uis.active_bench == ActiveBench::BellPit) ? "5 NM FCC CU+SN LATTICE" :
                         (uis.active_bench == ActiveBench::Crucible && cruc && cruc->alloy() == CrucibleAlloy::FeTi) ? "5 NM B2 CSCL / C14 LAVES" :
                         (uis.active_bench == ActiveBench::Crucible && cruc && cruc->alloy() == CrucibleAlloy::CuSn) ? "5 NM FCC CU+SN LATTICE" :
                         "5 NM 3D BRAVAIS LATTICE";
    if (uis.loupe_mode == 1) {
        const float cx = W * 0.85f;
        pushHudRect(dst, cx - 96.0f, cy + rad + 10.0f, 192.0f, 18.0f, P.panelDark);
        pushHudText(dst, cx - 88.0f, cy + rad + 15.0f, 1.15f, P.inkLight, capMet);
    } else if (uis.loupe_mode == 2) {
        const float cx = W * 0.85f;
        pushHudRect(dst, cx - 102.0f, cy + rad + 10.0f, 204.0f, 18.0f, P.panelDark);
        pushHudText(dst, cx - 94.0f, cy + rad + 15.0f, 1.15f, P.inkLight, capLat);
    } else if (uis.loupe_mode == 3) {
        const float c1x = W * 0.65f;
        const float c2x = W * 0.86f;
        pushHudRect(dst, c1x - 96.0f, cy + rad + 10.0f, 192.0f, 18.0f, P.panelDark);
        pushHudText(dst, c1x - 88.0f, cy + rad + 15.0f, 1.15f, P.inkLight, capMet);
        pushHudRect(dst, c2x - 102.0f, cy + rad + 10.0f, 204.0f, 18.0f, P.panelDark);
        pushHudText(dst, c2x - 94.0f, cy + rad + 15.0f, 1.15f, P.inkLight, capLat);
    }

    // ========================================================================
    // 4. BOTTOM LIVE TOOLTIP & CONTROL BAR
    // ========================================================================
    pushHudRect(dst, 14.0f, H - 28.0f, W - 28.0f, 22.0f, P.panelDark);
    const std::string bar_txt = !ui.tooltip.empty() ? ui.tooltip :
        "LMB: CLICK BUTTONS / DRAG SLIDERS / CLICK 3D OBJECT   |   RMB DRAG: ORBIT CAMERA   |   WHEEL: ZOOM   |   [F1/F2/F3] SWITCH BENCH";
    pushHudText(dst, 24.0f, H - 21.0f, 1.08f, !ui.tooltip.empty() ? Vec4{1.0f, 0.90f, 0.56f, 1.0f} : P.inkLight, bar_txt);

    ui.endFrame();
    return ev;
}

void buildHudGeometry(std::vector<HudVertex>& dst,
                      uint32_t width,
                      uint32_t height,
                      LivingBladeSim& sim,
                      ToolMode tool,
                      bool cutaway_active,
                      float slice_t,
                      bool mirror_clay,
                      int loupe_mode,
                      double gpu_ms) {
    UiContext ui{};
    ui.beginFrame(-1000.0f, -1000.0f, false, false, false);
    WorkshopUiState uis{};
    uis.active_bench = ActiveBench::LivingBlade;
    uis.tool = tool;
    uis.cutaway_active = cutaway_active;
    uis.slice_t = slice_t;
    uis.mirror_clay = mirror_clay;
    uis.loupe_mode = loupe_mode;
    uis.active_cam_preset = 3;
    (void)buildWorkshopUi(dst, ui, width, height, uis, &sim, nullptr, nullptr, gpu_ms);
}

void buildBellHudGeometry(std::vector<HudVertex>& dst,
                          uint32_t width,
                          uint32_t height,
                          BellPitSim& bell,
                          bool cutaway_active,
                          float slice_t,
                          int loupe_mode,
                          double gpu_ms) {
    UiContext ui{};
    ui.beginFrame(-1000.0f, -1000.0f, false, false, false);
    WorkshopUiState uis{};
    uis.active_bench = ActiveBench::BellPit;
    uis.cutaway_active = cutaway_active;
    uis.slice_t = slice_t;
    uis.loupe_mode = loupe_mode;
    uis.show_strickle_editor = true;
    uis.active_cam_preset = 3;
    (void)buildWorkshopUi(dst, ui, width, height, uis, nullptr, &bell, nullptr, gpu_ms);
}

void buildCrucibleHudGeometry(std::vector<HudVertex>& dst,
                              uint32_t width,
                              uint32_t height,
                              CrucibleSandbox& cruc,
                              bool cutaway_active,
                              float slice_t,
                              int loupe_mode,
                              double gpu_ms) {
    UiContext ui{};
    ui.beginFrame(-1000.0f, -1000.0f, false, false, false);
    WorkshopUiState uis{};
    uis.active_bench = ActiveBench::Crucible;
    uis.cutaway_active = cutaway_active;
    uis.slice_t = slice_t;
    uis.loupe_mode = loupe_mode;
    uis.active_cam_preset = 3;
    (void)buildWorkshopUi(dst, ui, width, height, uis, nullptr, nullptr, &cruc, gpu_ms);
}

// ============================================================================
// 6. Vulkan 1.3 Interactive + Headless Offscreen Renderer (Zero-Leak RAII)
// ============================================================================

void checkVk(VkResult res, const char* what) {
    if (res != VK_SUCCESS) {
        std::ostringstream oss;
        oss << "Vulkan error in " << what << " (VkResult=" << static_cast<int>(res) << ")";
        throw std::runtime_error(oss.str());
    }
}

bool hasLayer(const char* name) {
    uint32_t n = 0;
    if (vkEnumerateInstanceLayerProperties(&n, nullptr) != VK_SUCCESS || n == 0) return false;
    std::vector<VkLayerProperties> ls(n);
    vkEnumerateInstanceLayerProperties(&n, ls.data());
    for (const auto& l : ls) if (std::strcmp(l.layerName, name) == 0) return true;
    return false;
}

bool hasInstExt(const char* name) {
    uint32_t n = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr) != VK_SUCCESS || n == 0) return false;
    std::vector<VkExtensionProperties> es(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, es.data());
    for (const auto& e : es) if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

bool hasDevExt(VkPhysicalDevice pd, const char* name) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr) != VK_SUCCESS || n == 0) return false;
    std::vector<VkExtensionProperties> es(n);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, es.data());
    for (const auto& e : es) if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

std::vector<uint32_t> loadSpirv(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open SPIR-V shader: " + path.string());
    const auto sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) throw std::runtime_error("Invalid SPIR-V size: " + path.string());
    std::vector<uint32_t> words(static_cast<size_t>(sz) / 4u);
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(words.data()), sz);
    return words;
}

struct ValidationCounters {
    std::atomic<uint32_t> errors{0};
    std::atomic<uint32_t> warnings{0};
};

VKAPI_ATTR VkBool32 VKAPI_CALL vkDebugCb(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                         VkDebugUtilsMessageTypeFlagsEXT type,
                                         const VkDebugUtilsMessengerCallbackDataEXT* data,
                                         void* user_data) {
    auto* c = static_cast<ValidationCounters*>(user_data);
    const char* msg = (data && data->pMessage) ? data->pMessage : "(null)";
    if ((type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) != 0) {
        if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
            if (c) c->errors.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[bench-vk ERROR] %s\n", msg);
        } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
            if (c) c->warnings.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[bench-vk WARN]  %s\n", msg);
        }
    }
    return VK_FALSE;
}

struct GpuBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;

    void destroy(VkDevice dev) noexcept {
        if (mapped && mem != VK_NULL_HANDLE) {
            vkUnmapMemory(dev, mem);
            mapped = nullptr;
        }
        if (buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
        }
        if (mem != VK_NULL_HANDLE) {
            vkFreeMemory(dev, mem, nullptr);
            mem = VK_NULL_HANDLE;
        }
        size = 0;
    }
};

struct GpuImg {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;

    void destroy(VkDevice dev) noexcept {
        if (view != VK_NULL_HANDLE) { vkDestroyImageView(dev, view, nullptr); view = VK_NULL_HANDLE; }
        if (img  != VK_NULL_HANDLE) { vkDestroyImage(dev, img, nullptr); img = VK_NULL_HANDLE; }
        if (mem  != VK_NULL_HANDLE) { vkFreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
    }
};

struct FrameUpload {
    GpuBuf ubo;
    GpuBuf surf_vb;
    GpuBuf cap_vb;
    GpuBuf fx_vb;
    GpuBuf hud_vb;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence in_flight = VK_NULL_HANDLE;
    VkSemaphore image_avail = VK_NULL_HANDLE;
    bool timestamps_written = false;
};

struct LiveGpuMeshDraw {
    VkBuffer vertex_buf = VK_NULL_HANDLE;
    VkBuffer index_buf = VK_NULL_HANDLE;
    VkBuffer indirect_buf = VK_NULL_HANDLE;
    // Optional callback to record SurfaceNetsExtractor::recordExtract inside the exact same
    // Vulkan command buffer right before the graphics render pass (100% zero CPU mesh copy!).
    std::function<void(VkCommandBuffer)> record_extract;
};

class BenchRenderer {
public:
    static constexpr uint32_t kMaxFrames = 2u;
    static constexpr size_t kMaxSurfVerts = 131072u;
    static constexpr size_t kMaxCapVerts  = 16384u;
    static constexpr size_t kMaxFxVerts   = 16384u;
    static constexpr size_t kMaxHudVerts  = 65536u;
    static constexpr size_t kMaxMirrorVerts = 131072u;
    static constexpr size_t kMaxMirrorIdxs  = 786432u;

    BenchRenderer(bool headless,
                  bool enable_validation,
                  uint32_t width,
                  uint32_t height,
                  void* hwnd_ptr,
                  void* hinst_ptr,
                  const engine::rhi::Context* shared_rhi = nullptr)
        : headless_(headless), width_(width), height_(height) {
        if (headless_ && shared_rhi != nullptr && tryBorrowRhiContext(*shared_rhi)) {
            borrowed_device_ = true;
        } else {
            createInstance(enable_validation);
            if (!headless_) {
#ifdef _WIN32
                VkWin32SurfaceCreateInfoKHR sci{};
                sci.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
                sci.hinstance = static_cast<HINSTANCE>(hinst_ptr);
                sci.hwnd = static_cast<HWND>(hwnd_ptr);
                checkVk(vkCreateWin32SurfaceKHR(instance_, &sci, nullptr, &surface_), "vkCreateWin32SurfaceKHR");
#else
                (void)hwnd_ptr;
                (void)hinst_ptr;
#endif
            }
            selectPhysicalDevice();
            createDevice();
        }
        createCommandPool();
        createFontAtlas();
        createDescriptorSetup();
        createRenderTargetsAndPass();
        createPipelines();
        createPerFrameResources();
    }

    ~BenchRenderer() {
        cleanup();
    }

    BenchRenderer(const BenchRenderer&) = delete;
    BenchRenderer& operator=(const BenchRenderer&) = delete;

    bool isSharedDevice() const noexcept { return borrowed_device_; }
    uint32_t validationErrors() const noexcept { return val_counters_.errors.load(); }
    uint32_t validationWarnings() const noexcept { return val_counters_.warnings.load(); }
    uint32_t width() const noexcept { return width_; }
    uint32_t height() const noexcept { return height_; }
    double lastGpuMs() const noexcept { return last_gpu_ms_; }

    void resize(uint32_t w, uint32_t h) {
        if (headless_ || w == 0u || h == 0u) return;
        width_ = w;
        height_ = h;
        swapchain_dirty_ = true;
    }

    // Fallback mirror upload ONLY when interactive Win32 swapchain runs on a separate VkDevice
    void uploadSurfaceMeshMirror(const engine::SurfaceMeshCpu& mesh) {
        if (borrowed_device_) return;
        if (mirror_vb_.buf == VK_NULL_HANDLE) {
            const VkMemoryPropertyFlags host_coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            mirror_vb_  = createBuffer(kMaxMirrorVerts * sizeof(engine::SurfaceVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_coh, true);
            mirror_ib_  = createBuffer(kMaxMirrorIdxs * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_coh, true);
            mirror_ind_ = createBuffer(sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, host_coh, true);
        }
        const size_t nv = std::min(mesh.vertices.size(), kMaxMirrorVerts);
        const size_t ni = std::min(mesh.indices.size(), kMaxMirrorIdxs);
        if (nv > 0u) std::memcpy(mirror_vb_.mapped, mesh.vertices.data(), nv * sizeof(engine::SurfaceVertex));
        if (ni > 0u) std::memcpy(mirror_ib_.mapped, mesh.indices.data(), ni * sizeof(uint32_t));
        VkDrawIndexedIndirectCommand cmd = mesh.indirect_cmd;
        cmd.indexCount = static_cast<uint32_t>(ni);
        cmd.instanceCount = (ni > 0u) ? 1u : 0u;
        std::memcpy(mirror_ind_.mapped, &cmd, sizeof(cmd));
    }

    LiveGpuMeshDraw mirrorDrawHandles() const noexcept {
        LiveGpuMeshDraw d{};
        d.vertex_buf = mirror_vb_.buf;
        d.index_buf = mirror_ib_.buf;
        d.indirect_buf = mirror_ind_.buf;
        return d;
    }

    // Render one frame to either the Win32 swapchain or the headless offscreen color image
    void renderFrame(const SceneUbo& ubo,
                     const std::vector<SurfaceVertex>& surf_verts,
                     const std::vector<SurfaceVertex>& cap_verts,
                     const std::vector<FxVertex>& fx_verts,
                     const std::vector<HudVertex>& hud_verts,
                     const std::filesystem::path* save_bmp_path = nullptr,
                     const LiveGpuMeshDraw* gpu_mesh = nullptr) {
        if (!headless_ && swapchain_dirty_) {
            recreateSwapchain();
        }
        if (!headless_ && (width_ == 0u || height_ == 0u || swapchain_ == VK_NULL_HANDLE)) {
            return;
        }

        auto& fr = frames_[cur_frame_];
        checkVk(vkWaitForFences(device_, 1, &fr.in_flight, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        // Read real hardware Vulkan GPU timestamps from this frame slot's completed previous submission!
        if (!headless_ && fr.timestamps_written && timestamp_pool_ != VK_NULL_HANDLE) {
            uint64_t ts[2]{};
            if (vkGetQueryPoolResults(device_, timestamp_pool_, cur_frame_ * 2u, 2u, sizeof(ts), ts,
                                      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                ts[1] >= ts[0]) {
                last_gpu_ms_ = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(timestamp_period_ns_) * 1e-6;
            }
            fr.timestamps_written = false;
        }

        uint32_t img_idx = 0u;
        if (!headless_) {
            const VkResult acq = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, fr.image_avail, VK_NULL_HANDLE, &img_idx);
            if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
                recreateSwapchain();
                return;
            }
            if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
                checkVk(acq, "vkAcquireNextImageKHR");
            }
        }

        checkVk(vkResetFences(device_, 1, &fr.in_flight), "vkResetFences");

        // Upload frame UBO & dynamic geometry
        std::memcpy(fr.ubo.mapped, &ubo, sizeof(SceneUbo));
        const uint32_t n_surf = static_cast<uint32_t>(std::min(surf_verts.size(), kMaxSurfVerts));
        const uint32_t n_cap  = static_cast<uint32_t>(std::min(cap_verts.size(), kMaxCapVerts));
        const uint32_t n_fx   = static_cast<uint32_t>(std::min(fx_verts.size(), kMaxFxVerts));
        const uint32_t n_hud  = static_cast<uint32_t>(std::min(hud_verts.size(), kMaxHudVerts));
        if (n_surf > 0u) std::memcpy(fr.surf_vb.mapped, surf_verts.data(), n_surf * sizeof(SurfaceVertex));
        if (n_cap  > 0u) std::memcpy(fr.cap_vb.mapped,  cap_verts.data(),  n_cap * sizeof(SurfaceVertex));
        if (n_fx   > 0u) std::memcpy(fr.fx_vb.mapped,   fx_verts.data(),   n_fx * sizeof(FxVertex));
        if (n_hud  > 0u) std::memcpy(fr.hud_vb.mapped,  hud_verts.data(),  n_hud * sizeof(HudVertex));

        const auto t0 = std::chrono::steady_clock::now();

        checkVk(vkResetCommandBuffer(fr.cmd, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        checkVk(vkBeginCommandBuffer(fr.cmd, &bi), "vkBeginCommandBuffer");

        if (timestamp_pool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(fr.cmd, timestamp_pool_, cur_frame_ * 2u, 2u);
            vkCmdWriteTimestamp(fr.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamp_pool_, cur_frame_ * 2u + 0u);
        }

        // Optional Zero-Copy GPU Surface Nets Compute Extraction right before RenderPass
        if (gpu_mesh != nullptr && gpu_mesh->record_extract) {
            gpu_mesh->record_extract(fr.cmd);
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                               VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                               VK_ACCESS_INDEX_READ_BIT;
            vkCmdPipelineBarrier(
                fr.cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        VkClearValue clears[2]{};
        // Bright daylight workshop sky/studio backdrop clear
        clears[0].color = {{0.76f, 0.78f, 0.81f, 1.0f}};
        clears[1].depthStencil = {1.0f, 0u};

        VkRenderPassBeginInfo rpbi{};
        rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass = render_pass_;
        rpbi.framebuffer = headless_ ? offscreen_fb_ : swapchain_fbs_[img_idx];
        rpbi.renderArea.offset = {0, 0};
        rpbi.renderArea.extent = {width_, height_};
        rpbi.clearValueCount = 2u;
        rpbi.pClearValues = clears;
        vkCmdBeginRenderPass(fr.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport vp{};
        vp.x = 0.0f; vp.y = 0.0f;
        vp.width = static_cast<float>(width_);
        vp.height = static_cast<float>(height_);
        vp.minDepth = 0.0f; vp.maxDepth = 1.0f;
        vkCmdSetViewport(fr.cmd, 0, 1, &vp);

        VkRect2D sc{};
        sc.offset = {0, 0};
        sc.extent = {width_, height_};
        vkCmdSetScissor(fr.cmd, 0, 1, &sc);

        vkCmdBindDescriptorSets(fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout_, 0, 1, &fr.desc_set, 0, nullptr);

        VkDeviceSize zero_off = 0;
        // Pass 1: Workbench Diorama + Deformed 3D Living Blade / Bell Pit
        if (n_surf > 0u) {
            vkCmdBindPipeline(fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_blade_);
            vkCmdBindVertexBuffers(fr.cmd, 0, 1, &fr.surf_vb.buf, &zero_off);
            vkCmdDraw(fr.cmd, n_surf, 1, 0, 0);
        }
        // Pass 1b: Live GPU Surface Nets 3D Mesh via vkCmdDrawIndexedIndirect (64 B engine::SurfaceVertex)
        if (gpu_mesh != nullptr &&
            gpu_mesh->vertex_buf != VK_NULL_HANDLE &&
            gpu_mesh->index_buf != VK_NULL_HANDLE &&
            gpu_mesh->indirect_buf != VK_NULL_HANDLE) {
            vkCmdBindPipeline(fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_surface_mesh_);
            vkCmdBindVertexBuffers(fr.cmd, 0, 1, &gpu_mesh->vertex_buf, &zero_off);
            vkCmdBindIndexBuffer(fr.cmd, gpu_mesh->index_buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexedIndirect(fr.cmd, gpu_mesh->indirect_buf, 0, 1u, sizeof(VkDrawIndexedIndirectCommand));
        }
        // Pass 2: Solid Interior 3D Cutaway Cross-Section Cap
        if (n_cap > 0u) {
            vkCmdBindPipeline(fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_cap_);
            vkCmdBindVertexBuffers(fr.cmd, 0, 1, &fr.cap_vb.buf, &zero_off);
            vkCmdDraw(fr.cmd, n_cap, 1, 0, 0);
        }
        // Pass 3: Translucent Glass Water/Oil Quench Tank + Steam Bubbles + Hearth Embers
        if (n_fx > 0u) {
            vkCmdBindPipeline(fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_fx_);
            vkCmdBindVertexBuffers(fr.cmd, 0, 1, &fr.fx_vb.buf, &zero_off);
            vkCmdDraw(fr.cmd, n_fx, 1, 0, 0);
        }
        // Pass 4: Circular Brass-Rimmed 3D Metallograph & 5 nm Atomic Bravais Lattice Loupe
        if (ubo.viewportParams.z > 0.5f) {
            vkCmdBindPipeline(fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_loupe_);
            vkCmdDraw(fr.cmd, 3, 1, 0, 0);
        }
        // Pass 5: Crisp Daylight HUD + Live Fe-C CCT Mini-Diagram
        if (n_hud > 0u) {
            vkCmdBindPipeline(fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_hud_);
            vkCmdBindVertexBuffers(fr.cmd, 0, 1, &fr.hud_vb.buf, &zero_off);
            vkCmdDraw(fr.cmd, n_hud, 1, 0, 0);
        }

        vkCmdEndRenderPass(fr.cmd);

        if (timestamp_pool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(fr.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamp_pool_, cur_frame_ * 2u + 1u);
        }

        // Optional screenshot readback (verified VK_IMAGE_USAGE_TRANSFER_SRC_BIT!)
        const bool do_shot = (save_bmp_path != nullptr && !save_bmp_path->empty() &&
                              (headless_ ? offscreen_transfer_src_ok_ : swapchain_transfer_src_ok_));
        if (do_shot) {
            const VkImage src_img = headless_ ? offscreen_color_.img : swapchain_images_[img_idx];
            const VkImageLayout src_layout = headless_ ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

            if (!headless_) {
                VkImageMemoryBarrier b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                b.oldLayout = src_layout;
                b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = src_img;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(fr.cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            }

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {width_, height_, 1u};
            vkCmdCopyImageToBuffer(fr.cmd, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, shot_staging_.buf, 1, &region);

            if (!headless_) {
                VkImageMemoryBarrier b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                b.dstAccessMask = 0;
                b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = src_img;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(fr.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            }
        }

        checkVk(vkEndCommandBuffer(fr.cmd), "vkEndCommandBuffer");

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &fr.cmd;
        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        if (!headless_) {
            si.waitSemaphoreCount = 1u;
            si.pWaitSemaphores = &fr.image_avail;
            si.pWaitDstStageMask = &wait_stage;
            si.signalSemaphoreCount = 1u;
            si.pSignalSemaphores = &render_finished_[img_idx];
        }
        checkVk(vkQueueSubmit(queue_, 1, &si, fr.in_flight), "vkQueueSubmit");

        if (do_shot) {
            checkVk(vkWaitForFences(device_, 1, &fr.in_flight, VK_TRUE, UINT64_MAX), "vkWaitForFences(shot)");
            if (timestamp_pool_ != VK_NULL_HANDLE) {
                uint64_t ts[2]{};
                if (vkGetQueryPoolResults(device_, timestamp_pool_, cur_frame_ * 2u, 2u, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    last_gpu_ms_ = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(timestamp_period_ns_) * 1e-6;
                }
            }
            writeBmpFromStaging(*save_bmp_path);
        } else if (headless_) {
            checkVk(vkWaitForFences(device_, 1, &fr.in_flight, VK_TRUE, UINT64_MAX), "vkWaitForFences(headless)");
            if (timestamp_pool_ != VK_NULL_HANDLE) {
                uint64_t ts[2]{};
                if (vkGetQueryPoolResults(device_, timestamp_pool_, cur_frame_ * 2u, 2u, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    last_gpu_ms_ = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(timestamp_period_ns_) * 1e-6;
                }
            }
        } else {
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.waitSemaphoreCount = 1u;
            pi.pWaitSemaphores = &render_finished_[img_idx];
            pi.swapchainCount = 1u;
            pi.pSwapchains = &swapchain_;
            pi.pImageIndices = &img_idx;
            const VkResult pr = vkQueuePresentKHR(queue_, &pi);
            if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) {
                swapchain_dirty_ = true;
            } else if (pr != VK_SUCCESS) {
                checkVk(pr, "vkQueuePresentKHR");
            }
            fr.timestamps_written = (timestamp_pool_ != VK_NULL_HANDLE);
            if (timestamp_pool_ == VK_NULL_HANDLE) {
                const auto t1 = std::chrono::steady_clock::now();
                last_gpu_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }

        cur_frame_ = (cur_frame_ + 1u) % kMaxFrames;
    }

private:
    bool tryBorrowRhiContext(const engine::rhi::Context& rhi) {
        if (rhi.device() == VK_NULL_HANDLE || rhi.physicalDevice() == VK_NULL_HANDLE) return false;
        uint32_t qn = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(rhi.physicalDevice(), &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(rhi.physicalDevice(), &qn, qf.data());
        const uint32_t q_idx = rhi.computeQueueFamily();
        if (q_idx >= qn || (qf[q_idx].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u) {
            return false;
        }

        instance_ = rhi.instance();
        phys_dev_ = rhi.physicalDevice();
        device_   = rhi.device();
        queue_    = rhi.computeQueue();
        queue_family_ = q_idx;
        mem_props_ = rhi.memoryProperties();

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys_dev_, &props);
        timestamp_period_ns_ = props.limits.timestampPeriod;
        has_timestamps_ = (props.limits.timestampComputeAndGraphics == VK_TRUE) &&
                          (qf[q_idx].timestampValidBits > 0u);

        const VkFormat depth_candidates[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT};
        for (VkFormat f : depth_candidates) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(phys_dev_, f, &fp);
            if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0u) {
                depth_format_ = f;
                break;
            }
        }
        VkFormatProperties cfp{};
        vkGetPhysicalDeviceFormatProperties(phys_dev_, VK_FORMAT_B8G8R8A8_UNORM, &cfp);
        offscreen_transfer_src_ok_ =
            ((cfp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0u) &&
            ((cfp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) != 0u);

        if (has_timestamps_) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = kMaxFrames * 2u;
            checkVk(vkCreateQueryPool(device_, &qpci, nullptr, &timestamp_pool_), "vkCreateQueryPool(shared)");
        }
        return true;
    }

    uint32_t findMemType(uint32_t type_bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) != 0u && (mem_props_.memoryTypes[i].propertyFlags & req) == req) {
                return i;
            }
        }
        throw std::runtime_error("BenchRenderer: failed to find matching Vulkan memory type");
    }

    GpuBuf createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, bool map_mem) const {
        GpuBuf out{};
        out.size = size;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        checkVk(vkCreateBuffer(device_, &bci, nullptr, &out.buf), "vkCreateBuffer");

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device_, out.buf, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = findMemType(mr.memoryTypeBits, props);
        checkVk(vkAllocateMemory(device_, &mai, nullptr, &out.mem), "vkAllocateMemory(buf)");
        checkVk(vkBindBufferMemory(device_, out.buf, out.mem, 0), "vkBindBufferMemory");
        if (map_mem) {
            checkVk(vkMapMemory(device_, out.mem, 0, size, 0, &out.mapped), "vkMapMemory");
        }
        return out;
    }

    GpuImg createImage(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect) const {
        GpuImg out{};
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        checkVk(vkCreateImage(device_, &ici, nullptr, &out.img), "vkCreateImage");

        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(device_, out.img, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = findMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        checkVk(vkAllocateMemory(device_, &mai, nullptr, &out.mem), "vkAllocateMemory(img)");
        checkVk(vkBindImageMemory(device_, out.img, out.mem, 0), "vkBindImageMemory");

        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = out.img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {aspect, 0u, 1u, 0u, 1u};
        checkVk(vkCreateImageView(device_, &ivci, nullptr, &out.view), "vkCreateImageView");
        return out;
    }

    void createInstance(bool enable_validation) {
        std::vector<const char*> layers;
        std::vector<const char*> exts;
        if (!headless_) {
            exts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
#ifdef _WIN32
            exts.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
#endif
        }
        bool dbg = false;
        if (enable_validation && hasLayer("VK_LAYER_KHRONOS_validation") && hasInstExt(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            dbg = true;
        }

        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "The Living Blade";
        ai.applicationVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
        ai.pEngineName = "alchemist_3d";
        ai.engineVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
        ai.apiVersion = VK_API_VERSION_1_3;

        VkDebugUtilsMessengerCreateInfoEXT dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        dci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dci.pfnUserCallback = vkDebugCb;
        dci.pUserData = &val_counters_;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        ici.enabledLayerCount = static_cast<uint32_t>(layers.size());
        ici.ppEnabledLayerNames = layers.data();
        ici.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        ici.ppEnabledExtensionNames = exts.data();
        if (dbg) ici.pNext = &dci;

        checkVk(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");
        if (dbg) {
            auto fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
            if (fn) checkVk(fn(instance_, &dci, nullptr, &messenger_), "vkCreateDebugUtilsMessengerEXT");
        }
    }

    void selectPhysicalDevice() {
        uint32_t count = 0;
        checkVk(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices");
        if (count == 0u) throw std::runtime_error("No Vulkan physical devices available");
        std::vector<VkPhysicalDevice> pds(count);
        checkVk(vkEnumeratePhysicalDevices(instance_, &count, pds.data()), "vkEnumeratePhysicalDevices");

        int64_t best_score = -1;
        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(pd, &props);
            if (props.apiVersion < VK_API_VERSION_1_3) continue;
            if (!headless_ && !hasDevExt(pd, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) continue;

            uint32_t qn = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qf(qn);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
            uint32_t found_q = UINT32_MAX;
            for (uint32_t i = 0; i < qn; ++i) {
                if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u) continue;
                if (!headless_) {
                    VkBool32 present_ok = VK_FALSE;
                    vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface_, &present_ok);
                    if (!present_ok) continue;
                }
                found_q = i;
                break;
            }
            if (found_q == UINT32_MAX) continue;

            int64_t score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 100000 :
                            (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 10000 : 1000;
            if (score > best_score) {
                best_score = score;
                phys_dev_ = pd;
                queue_family_ = found_q;
                timestamp_period_ns_ = props.limits.timestampPeriod;
                has_timestamps_ = (props.limits.timestampComputeAndGraphics == VK_TRUE) &&
                                  (qf[found_q].timestampValidBits > 0u);
            }
        }
        if (phys_dev_ == VK_NULL_HANDLE) {
            throw std::runtime_error("No eligible Vulkan 1.3 graphics device found");
        }
        vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props_);

        // Pick supported depth format
        const VkFormat depth_candidates[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT};
        for (VkFormat f : depth_candidates) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(phys_dev_, f, &fp);
            if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0u) {
                depth_format_ = f;
                break;
            }
        }
        // Query Vulkan 1.3 features (shaderDemoteToHelperInvocation for GLSL discard, synchronization2)
        VkPhysicalDeviceVulkan13Features f13_q{};
        f13_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceFeatures2 f2_q{};
        f2_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2_q.pNext = &f13_q;
        vkGetPhysicalDeviceFeatures2(phys_dev_, &f2_q);
        has_demote_helper_ = (f13_q.shaderDemoteToHelperInvocation == VK_TRUE);
        has_sync2_ = (f13_q.synchronization2 == VK_TRUE);

        // Check VK_FORMAT_FEATURE_TRANSFER_SRC_BIT for offscreen screenshot format
        VkFormatProperties cfp{};
        vkGetPhysicalDeviceFormatProperties(phys_dev_, VK_FORMAT_B8G8R8A8_UNORM, &cfp);
        offscreen_transfer_src_ok_ =
            ((cfp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0u) &&
            ((cfp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) != 0u);
    }

    void createDevice() {
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &prio;

        std::vector<const char*> exts;
        if (!headless_) exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);

        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f13.shaderDemoteToHelperInvocation = has_demote_helper_ ? VK_TRUE : VK_FALSE;
        f13.synchronization2 = has_sync2_ ? VK_TRUE : VK_FALSE;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f13;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.data();

        checkVk(vkCreateDevice(phys_dev_, &dci, nullptr, &device_), "vkCreateDevice");
        vkGetDeviceQueue(device_, queue_family_, 0u, &queue_);

        if (has_timestamps_) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = kMaxFrames * 2u;
            checkVk(vkCreateQueryPool(device_, &qpci, nullptr, &timestamp_pool_), "vkCreateQueryPool");
        }
    }

    void createCommandPool() {
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_;
        checkVk(vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_), "vkCreateCommandPool");
    }

    void createFontAtlas() {
        const auto pixels = BitmapFont::buildAtlas();
        font_img_ = createImage(BitmapFont::kAtlasW, BitmapFont::kAtlasH, VK_FORMAT_R8_UNORM,
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT);

        GpuBuf stage = createBuffer(pixels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        std::memcpy(stage.mapped, pixels.data(), pixels.size());

        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cmd_pool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1u;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        checkVk(vkAllocateCommandBuffers(device_, &ai, &cmd), "vkAllocateCommandBuffers(font)");

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        checkVk(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer(font)");

        VkImageMemoryBarrier b1{};
        b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.image = font_img_.img;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);

        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {BitmapFont::kAtlasW, BitmapFont::kAtlasH, 1u};
        vkCmdCopyBufferToImage(cmd, stage.buf, font_img_.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

        VkImageMemoryBarrier b2{};
        b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.image = font_img_.img;
        b2.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);

        checkVk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(font)");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cmd;
        checkVk(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit(font)");
        checkVk(vkQueueWaitIdle(queue_), "vkQueueWaitIdle(font)");
        vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
        stage.destroy(device_);

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        checkVk(vkCreateSampler(device_, &sci, nullptr, &font_sampler_), "vkCreateSampler(font)");
    }

    void createDescriptorSetup() {
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0u;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[0].descriptorCount = 1u;
        bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[1].binding = 1u;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[1].descriptorCount = 1u;
        bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2u;
        dslci.pBindings = bindings;
        checkVk(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &desc_layout_), "vkCreateDescriptorSetLayout");

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &desc_layout_;
        checkVk(vkCreatePipelineLayout(device_, &plci, nullptr, &pipe_layout_), "vkCreatePipelineLayout");

        VkDescriptorPoolSize sizes[2]{};
        sizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxFrames};
        sizes[1] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFrames};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kMaxFrames;
        dpci.poolSizeCount = 2u;
        dpci.pPoolSizes = sizes;
        checkVk(vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_), "vkCreateDescriptorPool");
    }

    void createRenderTargetsAndPass() {
        color_format_ = VK_FORMAT_B8G8R8A8_UNORM;
        if (!headless_) {
            uint32_t fmt_n = 0;
            vkGetPhysicalDeviceSurfaceFormatsKHR(phys_dev_, surface_, &fmt_n, nullptr);
            std::vector<VkSurfaceFormatKHR> fmts(fmt_n);
            vkGetPhysicalDeviceSurfaceFormatsKHR(phys_dev_, surface_, &fmt_n, fmts.data());
            if (!fmts.empty()) {
                color_format_ = fmts[0].format;
                color_space_ = fmts[0].colorSpace;
                for (const auto& f : fmts) {
                    if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                        color_format_ = f.format;
                        color_space_ = f.colorSpace;
                        break;
                    }
                }
            }
        }

        // Create RenderPass
        VkAttachmentDescription atts[2]{};
        atts[0].format = color_format_;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout = headless_ ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        atts[1].format = depth_format_;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference col_ref{0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dep_ref{1u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1u;
        sub.pColorAttachments = &col_ref;
        sub.pDepthStencilAttachment = &dep_ref;

        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0u;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 2u;
        rpci.pAttachments = atts;
        rpci.subpassCount = 1u;
        rpci.pSubpasses = &sub;
        rpci.dependencyCount = 1u;
        rpci.pDependencies = &dep;
        checkVk(vkCreateRenderPass(device_, &rpci, nullptr, &render_pass_), "vkCreateRenderPass");

        if (headless_) {
            const VkImageUsageFlags col_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                (offscreen_transfer_src_ok_ ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
            offscreen_color_ = createImage(width_, height_, color_format_, col_usage, VK_IMAGE_ASPECT_COLOR_BIT);
            depth_img_ = createImage(width_, height_, depth_format_, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
            VkImageView views[2] = {offscreen_color_.view, depth_img_.view};
            VkFramebufferCreateInfo fbci{};
            fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbci.renderPass = render_pass_;
            fbci.attachmentCount = 2u;
            fbci.pAttachments = views;
            fbci.width = width_;
            fbci.height = height_;
            fbci.layers = 1u;
            checkVk(vkCreateFramebuffer(device_, &fbci, nullptr, &offscreen_fb_), "vkCreateFramebuffer(offscreen)");
            shot_staging_ = createBuffer(static_cast<VkDeviceSize>(width_) * height_ * 4u,
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        } else {
            recreateSwapchain();
        }
    }

    void destroySwapchainResources() noexcept {
        for (VkFramebuffer fb : swapchain_fbs_) vkDestroyFramebuffer(device_, fb, nullptr);
        swapchain_fbs_.clear();
        for (VkImageView iv : swapchain_views_) vkDestroyImageView(device_, iv, nullptr);
        swapchain_views_.clear();
        for (VkSemaphore s : render_finished_) vkDestroySemaphore(device_, s, nullptr);
        render_finished_.clear();
        depth_img_.destroy(device_);
        shot_staging_.destroy(device_);
        if (swapchain_ != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(device_, swapchain_, nullptr);
            swapchain_ = VK_NULL_HANDLE;
        }
        swapchain_images_.clear();
    }

    void recreateSwapchain() {
        checkVk(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle(recreateSwapchain)");
        VkSurfaceCapabilitiesKHR caps{};
        checkVk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys_dev_, surface_, &caps), "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
        if (caps.currentExtent.width == 0u || caps.currentExtent.height == 0u) {
            return; // minimized
        }
        if (caps.currentExtent.width != UINT32_MAX) {
            width_ = caps.currentExtent.width;
            height_ = caps.currentExtent.height;
        } else {
            width_ = std::clamp(width_, caps.minImageExtent.width, caps.maxImageExtent.width);
            height_ = std::clamp(height_, caps.minImageExtent.height, caps.maxImageExtent.height);
        }

        destroySwapchainResources();

        uint32_t img_count = caps.minImageCount + 1u;
        if (caps.maxImageCount > 0u && img_count > caps.maxImageCount) img_count = caps.maxImageCount;

        // Feature check for VK_IMAGE_USAGE_TRANSFER_SRC_BIT on swapchain images!
        swapchain_transfer_src_ok_ = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u;
        VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (swapchain_transfer_src_ok_) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

        VkSwapchainCreateInfoKHR sci{};
        sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        sci.surface = surface_;
        sci.minImageCount = img_count;
        sci.imageFormat = color_format_;
        sci.imageColorSpace = color_space_;
        sci.imageExtent = {width_, height_};
        sci.imageArrayLayers = 1u;
        sci.imageUsage = usage;
        sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sci.preTransform = caps.currentTransform;
        sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        // Prefer low-latency tear-free MAILBOX_KHR (60-144+ FPS), fallback to guaranteed FIFO_KHR!
        VkPresentModeKHR chosen_present = VK_PRESENT_MODE_FIFO_KHR;
        uint32_t pm_count = 0u;
        if (vkGetPhysicalDeviceSurfacePresentModesKHR(phys_dev_, surface_, &pm_count, nullptr) == VK_SUCCESS && pm_count > 0u) {
            std::vector<VkPresentModeKHR> modes(pm_count);
            if (vkGetPhysicalDeviceSurfacePresentModesKHR(phys_dev_, surface_, &pm_count, modes.data()) == VK_SUCCESS) {
                for (VkPresentModeKHR m : modes) {
                    if (m == VK_PRESENT_MODE_MAILBOX_KHR) {
                        chosen_present = VK_PRESENT_MODE_MAILBOX_KHR;
                        break;
                    }
                }
            }
        }
        sci.presentMode = chosen_present;
        sci.clipped = VK_TRUE;
        checkVk(vkCreateSwapchainKHR(device_, &sci, nullptr, &swapchain_), "vkCreateSwapchainKHR");

        uint32_t actual = 0;
        checkVk(vkGetSwapchainImagesKHR(device_, swapchain_, &actual, nullptr), "vkGetSwapchainImagesKHR");
        swapchain_images_.resize(actual);
        checkVk(vkGetSwapchainImagesKHR(device_, swapchain_, &actual, swapchain_images_.data()), "vkGetSwapchainImagesKHR");

        depth_img_ = createImage(width_, height_, depth_format_, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);

        swapchain_views_.resize(actual);
        swapchain_fbs_.resize(actual);
        render_finished_.resize(actual);
        VkSemaphoreCreateInfo sem_ci{};
        sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (uint32_t i = 0; i < actual; ++i) {
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = swapchain_images_[i];
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = color_format_;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            checkVk(vkCreateImageView(device_, &ivci, nullptr, &swapchain_views_[i]), "vkCreateImageView(sc)");

            VkImageView views[2] = {swapchain_views_[i], depth_img_.view};
            VkFramebufferCreateInfo fbci{};
            fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbci.renderPass = render_pass_;
            fbci.attachmentCount = 2u;
            fbci.pAttachments = views;
            fbci.width = width_;
            fbci.height = height_;
            fbci.layers = 1u;
            checkVk(vkCreateFramebuffer(device_, &fbci, nullptr, &swapchain_fbs_[i]), "vkCreateFramebuffer(sc)");
            checkVk(vkCreateSemaphore(device_, &sem_ci, nullptr, &render_finished_[i]), "vkCreateSemaphore(present)");
        }

        if (swapchain_transfer_src_ok_) {
            shot_staging_ = createBuffer(static_cast<VkDeviceSize>(width_) * height_ * 4u,
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        }
        swapchain_dirty_ = false;
    }

    VkShaderModule makeShader(const std::filesystem::path& shader_dir, const char* filename) const {
        const auto words = loadSpirv(shader_dir / filename);
        VkShaderModuleCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ci.codeSize = words.size() * sizeof(uint32_t);
        ci.pCode = words.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        checkVk(vkCreateShaderModule(device_, &ci, nullptr, &mod), filename);
        return mod;
    }

    VkPipeline buildGraphicsPipeline(VkShaderModule vs,
                                     VkShaderModule fs,
                                     const VkVertexInputBindingDescription* bind,
                                     uint32_t bind_count,
                                     const VkVertexInputAttributeDescription* attrs,
                                     uint32_t attr_count,
                                     bool depth_test,
                                     bool depth_write,
                                     bool alpha_blend) const {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = bind_count;
        vi.pVertexBindingDescriptions = bind;
        vi.vertexAttributeDescriptionCount = attr_count;
        vi.pVertexAttributeDescriptions = attrs;

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1u;
        vps.scissorCount = 1u;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE; // double-sided for cutaway interior visibility
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        cba.blendEnable = alpha_blend ? VK_TRUE : VK_FALSE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1u;
        cb.pAttachments = &cba;

        const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 2u;
        dyn.pDynamicStates = dyn_states;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount = 2u;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &dyn;
        gpci.layout = pipe_layout_;
        gpci.renderPass = render_pass_;
        gpci.subpass = 0u;

        VkPipeline pipe = VK_NULL_HANDLE;
        checkVk(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe), "vkCreateGraphicsPipelines");
        return pipe;
    }

    void createPipelines() {
        std::filesystem::path sh_dir = getExeDir() / "bench_shaders";
        if (!std::filesystem::exists(sh_dir / "blade_surface.vert.spv")) {
            sh_dir = getExeDir() / "shaders";
        }
        if (!std::filesystem::exists(sh_dir / "blade_surface.vert.spv")) {
            sh_dir = getExeDir().parent_path() / "bench_shaders";
        }
        if (!std::filesystem::exists(sh_dir / "blade_surface.vert.spv")) {
            sh_dir = resolveAssetPath("bench_shaders");
        }
        if (!std::filesystem::exists(sh_dir / "blade_surface.vert.spv")) {
            sh_dir = resolveAssetPath("shaders");
        }

        // SurfaceVertex (80 B: 5 x vec4)
        VkVertexInputBindingDescription surf_bind{0u, sizeof(SurfaceVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription surf_attrs[5]{
            {0u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SurfaceVertex, pos_mat)},
            {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SurfaceVertex, nrm_stress)},
            {2u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SurfaceVertex, x0_grain)},
            {3u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SurfaceVertex, phys0)},
            {4u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SurfaceVertex, phys1)},
        };
        VkShaderModule bvs = makeShader(sh_dir, "blade_surface.vert.spv");
        VkShaderModule bfs = makeShader(sh_dir, "blade_surface.frag.spv");
        pipe_blade_ = buildGraphicsPipeline(bvs, bfs, &surf_bind, 1u, surf_attrs, 5u, true, true, false);
        vkDestroyShaderModule(device_, bvs, nullptr);
        vkDestroyShaderModule(device_, bfs, nullptr);

        VkShaderModule cvs = makeShader(sh_dir, "cutaway_cap.vert.spv");
        VkShaderModule cfs = makeShader(sh_dir, "cutaway_cap.frag.spv");
        pipe_cap_ = buildGraphicsPipeline(cvs, cfs, &surf_bind, 1u, surf_attrs, 5u, true, true, false);
        vkDestroyShaderModule(device_, cvs, nullptr);
        vkDestroyShaderModule(device_, cfs, nullptr);

        // Live GPU Surface Nets Mesh (64 B engine::SurfaceVertex: 4 x vec4)
        VkVertexInputBindingDescription sn_bind{0u, sizeof(engine::SurfaceVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription sn_attrs[4]{
            {0u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(engine::SurfaceVertex, pos)},
            {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(engine::SurfaceVertex, normal)},
            {2u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(engine::SurfaceVertex, attr0)},
            {3u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(engine::SurfaceVertex, attr1)},
        };
        VkShaderModule snvs = makeShader(sh_dir, "surface_mesh.vert.spv");
        VkShaderModule snfs = makeShader(sh_dir, "surface_mesh.frag.spv");
        pipe_surface_mesh_ = buildGraphicsPipeline(snvs, snfs, &sn_bind, 1u, sn_attrs, 4u, true, true, false);
        vkDestroyShaderModule(device_, snvs, nullptr);
        vkDestroyShaderModule(device_, snfs, nullptr);

        // FxVertex (48 B: 3 x vec4)
        VkVertexInputBindingDescription fx_bind{0u, sizeof(FxVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription fx_attrs[3]{
            {0u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(FxVertex, pos_kind)},
            {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(FxVertex, nrm_alpha)},
            {2u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(FxVertex, color_temp)},
        };
        VkShaderModule fvs = makeShader(sh_dir, "quench_fx.vert.spv");
        VkShaderModule ffs = makeShader(sh_dir, "quench_fx.frag.spv");
        pipe_fx_ = buildGraphicsPipeline(fvs, ffs, &fx_bind, 1u, fx_attrs, 3u, true, false, true);
        vkDestroyShaderModule(device_, fvs, nullptr);
        vkDestroyShaderModule(device_, ffs, nullptr);

        // Loupe (fullscreen triangle, 0 vertex bindings)
        VkShaderModule lvs = makeShader(sh_dir, "loupe.vert.spv");
        VkShaderModule lfs = makeShader(sh_dir, "loupe.frag.spv");
        pipe_loupe_ = buildGraphicsPipeline(lvs, lfs, nullptr, 0u, nullptr, 0u, false, false, true);
        vkDestroyShaderModule(device_, lvs, nullptr);
        vkDestroyShaderModule(device_, lfs, nullptr);

        // HUD (48 B: vec4, vec4, float)
        VkVertexInputBindingDescription hud_bind{0u, sizeof(HudVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription hud_attrs[3]{
            {0u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(HudVertex, pos_uv)},
            {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(HudVertex, color)},
            {2u, 0u, VK_FORMAT_R32_SFLOAT,          offsetof(HudVertex, mode)},
        };
        VkShaderModule hvs = makeShader(sh_dir, "hud.vert.spv");
        VkShaderModule hfs = makeShader(sh_dir, "hud.frag.spv");
        pipe_hud_ = buildGraphicsPipeline(hvs, hfs, &hud_bind, 1u, hud_attrs, 3u, false, false, true);
        vkDestroyShaderModule(device_, hvs, nullptr);
        vkDestroyShaderModule(device_, hfs, nullptr);
    }

    void createPerFrameResources() {
        const VkMemoryPropertyFlags host_coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

        for (uint32_t i = 0; i < kMaxFrames; ++i) {
            auto& fr = frames_[i];
            fr.ubo     = createBuffer(sizeof(SceneUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_coh, true);
            fr.surf_vb = createBuffer(kMaxSurfVerts * sizeof(SurfaceVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_coh, true);
            fr.cap_vb  = createBuffer(kMaxCapVerts  * sizeof(SurfaceVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_coh, true);
            fr.fx_vb   = createBuffer(kMaxFxVerts   * sizeof(FxVertex),      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_coh, true);
            fr.hud_vb  = createBuffer(kMaxHudVerts  * sizeof(HudVertex),     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_coh, true);

            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = desc_pool_;
            dsai.descriptorSetCount = 1u;
            dsai.pSetLayouts = &desc_layout_;
            checkVk(vkAllocateDescriptorSets(device_, &dsai, &fr.desc_set), "vkAllocateDescriptorSets");

            VkDescriptorBufferInfo bi{fr.ubo.buf, 0u, sizeof(SceneUbo)};
            VkDescriptorImageInfo ii{font_sampler_, font_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet writes[2]{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = fr.desc_set;
            writes[0].dstBinding = 0u;
            writes[0].descriptorCount = 1u;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[0].pBufferInfo = &bi;
            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = fr.desc_set;
            writes[1].dstBinding = 1u;
            writes[1].descriptorCount = 1u;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[1].pImageInfo = &ii;
            vkUpdateDescriptorSets(device_, 2u, writes, 0u, nullptr);

            checkVk(vkAllocateCommandBuffers(device_, &cbai, &fr.cmd), "vkAllocateCommandBuffers");
            checkVk(vkCreateFence(device_, &fci, nullptr, &fr.in_flight), "vkCreateFence");
            checkVk(vkCreateSemaphore(device_, &sci, nullptr, &fr.image_avail), "vkCreateSemaphore");
        }
    }

    void writeBmpFromStaging(const std::filesystem::path& out_path) const {
        if (!shot_staging_.mapped) return;
        const uint8_t* src = static_cast<const uint8_t*>(shot_staging_.mapped);
        const uint32_t row_bytes = width_ * 3u;
        const uint32_t pad = (4u - (row_bytes % 4u)) % 4u;
        const uint32_t stride = row_bytes + pad;
        const uint32_t img_size = stride * height_;
        const uint32_t file_size = 54u + img_size;

        std::vector<uint8_t> bmp(file_size, 0u);
        bmp[0] = 'B'; bmp[1] = 'M';
        auto put32 = [&](size_t off, uint32_t v) {
            bmp[off + 0] = static_cast<uint8_t>(v & 0xFFu);
            bmp[off + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            bmp[off + 2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            bmp[off + 3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        };
        auto put16 = [&](size_t off, uint16_t v) {
            bmp[off + 0] = static_cast<uint8_t>(v & 0xFFu);
            bmp[off + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        };
        put32(2, file_size);
        put32(10, 54u);
        put32(14, 40u);
        put32(18, width_);
        put32(22, height_);
        put16(26, 1u);
        put16(28, 24u);
        put32(34, img_size);

        double sum_luma = 0.0;
        double sum_luma2 = 0.0;
        const bool is_bgra = (color_format_ == VK_FORMAT_B8G8R8A8_UNORM || color_format_ == VK_FORMAT_B8G8R8A8_SRGB);

        for (uint32_t y = 0; y < height_; ++y) {
            const uint32_t dst_y = height_ - 1u - y; // bottom-up BMP
            uint8_t* dst_row = bmp.data() + 54u + static_cast<size_t>(dst_y) * stride;
            const uint8_t* src_row = src + static_cast<size_t>(y) * width_ * 4u;
            for (uint32_t x = 0; x < width_; ++x) {
                const uint8_t c0 = src_row[x * 4u + 0u];
                const uint8_t c1 = src_row[x * 4u + 1u];
                const uint8_t c2 = src_row[x * 4u + 2u];
                const uint8_t b = is_bgra ? c0 : c2;
                const uint8_t g = c1;
                const uint8_t r = is_bgra ? c2 : c0;
                dst_row[x * 3u + 0u] = b;
                dst_row[x * 3u + 1u] = g;
                dst_row[x * 3u + 2u] = r;
                const double luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
                sum_luma += luma;
                sum_luma2 += luma * luma;
            }
        }

        std::ofstream ofs(out_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Failed to write BMP screenshot: " + out_path.string());
        ofs.write(reinterpret_cast<const char*>(bmp.data()), static_cast<std::streamsize>(bmp.size()));
        ofs.close();

        const double n_px = static_cast<double>(width_) * static_cast<double>(height_);
        const double mean = sum_luma / n_px;
        const double var = std::max(0.0, sum_luma2 / n_px - mean * mean);
        std::printf("[bench] Wrote screenshot %s (%ux%u, %u bytes, luma mean=%.4f, stddev=%.4f)\n",
                    out_path.string().c_str(), width_, height_, file_size, mean, std::sqrt(var));
    }

    void cleanup() noexcept {
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            for (uint32_t i = 0; i < kMaxFrames; ++i) {
                auto& fr = frames_[i];
                fr.ubo.destroy(device_);
                fr.surf_vb.destroy(device_);
                fr.cap_vb.destroy(device_);
                fr.fx_vb.destroy(device_);
                fr.hud_vb.destroy(device_);
                if (fr.in_flight   != VK_NULL_HANDLE) { vkDestroyFence(device_, fr.in_flight, nullptr); fr.in_flight = VK_NULL_HANDLE; }
                if (fr.image_avail != VK_NULL_HANDLE) { vkDestroySemaphore(device_, fr.image_avail, nullptr); fr.image_avail = VK_NULL_HANDLE; }
            }
            mirror_vb_.destroy(device_);
            mirror_ib_.destroy(device_);
            mirror_ind_.destroy(device_);
            if (pipe_blade_        != VK_NULL_HANDLE) { vkDestroyPipeline(device_, pipe_blade_, nullptr); pipe_blade_ = VK_NULL_HANDLE; }
            if (pipe_cap_          != VK_NULL_HANDLE) { vkDestroyPipeline(device_, pipe_cap_, nullptr);   pipe_cap_ = VK_NULL_HANDLE; }
            if (pipe_surface_mesh_ != VK_NULL_HANDLE) { vkDestroyPipeline(device_, pipe_surface_mesh_, nullptr); pipe_surface_mesh_ = VK_NULL_HANDLE; }
            if (pipe_fx_           != VK_NULL_HANDLE) { vkDestroyPipeline(device_, pipe_fx_, nullptr);    pipe_fx_ = VK_NULL_HANDLE; }
            if (pipe_loupe_        != VK_NULL_HANDLE) { vkDestroyPipeline(device_, pipe_loupe_, nullptr); pipe_loupe_ = VK_NULL_HANDLE; }
            if (pipe_hud_          != VK_NULL_HANDLE) { vkDestroyPipeline(device_, pipe_hud_, nullptr);   pipe_hud_ = VK_NULL_HANDLE; }

            if (offscreen_fb_ != VK_NULL_HANDLE) { vkDestroyFramebuffer(device_, offscreen_fb_, nullptr); offscreen_fb_ = VK_NULL_HANDLE; }
            offscreen_color_.destroy(device_);
            destroySwapchainResources();

            if (render_pass_    != VK_NULL_HANDLE) { vkDestroyRenderPass(device_, render_pass_, nullptr); render_pass_ = VK_NULL_HANDLE; }
            if (desc_pool_      != VK_NULL_HANDLE) { vkDestroyDescriptorPool(device_, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
            if (pipe_layout_    != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device_, pipe_layout_, nullptr); pipe_layout_ = VK_NULL_HANDLE; }
            if (desc_layout_    != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(device_, desc_layout_, nullptr); desc_layout_ = VK_NULL_HANDLE; }
            if (font_sampler_   != VK_NULL_HANDLE) { vkDestroySampler(device_, font_sampler_, nullptr); font_sampler_ = VK_NULL_HANDLE; }
            font_img_.destroy(device_);
            if (timestamp_pool_ != VK_NULL_HANDLE) { vkDestroyQueryPool(device_, timestamp_pool_, nullptr); timestamp_pool_ = VK_NULL_HANDLE; }
            if (cmd_pool_       != VK_NULL_HANDLE) { vkDestroyCommandPool(device_, cmd_pool_, nullptr); cmd_pool_ = VK_NULL_HANDLE; }
            if (!borrowed_device_) {
                vkDestroyDevice(device_, nullptr);
            }
            device_ = VK_NULL_HANDLE;
        }
        if (!borrowed_device_) {
            if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
                vkDestroySurfaceKHR(instance_, surface_, nullptr);
                surface_ = VK_NULL_HANDLE;
            }
            if (messenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
                auto fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                    vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
                if (fn) fn(instance_, messenger_, nullptr);
                messenger_ = VK_NULL_HANDLE;
            }
            if (instance_ != VK_NULL_HANDLE) {
                vkDestroyInstance(instance_, nullptr);
                instance_ = VK_NULL_HANDLE;
            }
        } else {
            instance_ = VK_NULL_HANDLE;
        }
    }

    bool headless_ = false;
    bool borrowed_device_ = false;
    uint32_t width_ = 1280u;
    uint32_t height_ = 720u;
    bool swapchain_dirty_ = false;
    bool offscreen_transfer_src_ok_ = false;
    bool swapchain_transfer_src_ok_ = false;
    bool has_demote_helper_ = false;
    bool has_sync2_ = false;
    bool has_timestamps_ = false;
    float timestamp_period_ns_ = 1.0f;
    double last_gpu_ms_ = 0.0;

    ValidationCounters val_counters_{};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    uint32_t queue_family_ = 0u;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkQueryPool timestamp_pool_ = VK_NULL_HANDLE;

    VkFormat color_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkColorSpaceKHR color_space_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    VkFormat depth_format_ = VK_FORMAT_D32_SFLOAT;

    VkRenderPass render_pass_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    std::vector<VkImage> swapchain_images_;
    std::vector<VkImageView> swapchain_views_;
    std::vector<VkFramebuffer> swapchain_fbs_;
    std::vector<VkSemaphore> render_finished_;

    GpuImg offscreen_color_{};
    VkFramebuffer offscreen_fb_ = VK_NULL_HANDLE;
    GpuImg depth_img_{};
    GpuBuf shot_staging_{};

    GpuImg font_img_{};
    VkSampler font_sampler_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    VkPipeline pipe_blade_        = VK_NULL_HANDLE;
    VkPipeline pipe_cap_          = VK_NULL_HANDLE;
    VkPipeline pipe_surface_mesh_ = VK_NULL_HANDLE;
    VkPipeline pipe_fx_           = VK_NULL_HANDLE;
    VkPipeline pipe_loupe_        = VK_NULL_HANDLE;
    VkPipeline pipe_hud_          = VK_NULL_HANDLE;

    GpuBuf mirror_vb_{};
    GpuBuf mirror_ib_{};
    GpuBuf mirror_ind_{};

    FrameUpload frames_[kMaxFrames]{};
    uint32_t cur_frame_ = 0u;
};

// ============================================================================
// 7. Scene UBO Builder & Interactive Win32 App State
// ============================================================================

SceneUbo buildSceneUbo(const LivingBladeSim& sim,
                       const OrbitCamera& cam,
                       uint32_t width,
                       uint32_t height,
                       float elapsed_s,
                       bool cutaway_active,
                       float slice_t,
                       int loupe_mode,
                       ToolMode tool) {
    SceneUbo u{};
    const float aspect = static_cast<float>(width) / std::max<float>(1.0f, static_cast<float>(height));
    u.viewProj = cam.viewProj(aspect);
    u.invViewProj = Mat4::invert(u.viewProj);

    const Vec3 eye = cam.eye();
    u.camPosTime = {eye.x, eye.y, eye.z, elapsed_s};
    const Vec3 sun = norm3({0.58f, 0.88f, 0.48f});
    u.sunDirIntensity = {sun.x, sun.y, sun.z, 1.35f};

    // Dynamic glow light tracks hottest glowing metal or hearth coals
    const Vec3 bpos = sim.bladeWorldPos();
    const float blade_glow = std::clamp(static_cast<float>((sim.maxTempK() - 780.0) / 380.0), 0.0f, 1.0f);
    if (blade_glow > 0.25f) {
        u.glowPosPower = {bpos.x, bpos.y + 0.02f, bpos.z, 0.9f + 2.4f * blade_glow};
    } else {
        u.glowPosPower = {-0.33f, 0.09f, 0.0f, 1.15f};
    }

    const float slice_x = sim.cutawayWorldX(slice_t);
    u.clipPlane = {1.0f, 0.0f, 0.0f, slice_x};
    u.tankBoundsMin = {0.19f, 0.01f, -0.08f, cutaway_active ? 1.0f : 0.0f};
    u.tankBoundsMax = {0.49f, 0.105f, 0.08f, (sim.medium() == QuenchMedium::Oil) ? 1.0f : 0.0f};
    u.viewportParams = {static_cast<float>(width), static_cast<float>(height),
                        static_cast<float>(loupe_mode), static_cast<float>(sim.maxTempK())};

    const float rad_px = std::min(static_cast<float>(width), static_cast<float>(height)) * 0.125f;
    if (loupe_mode == 3) {
        u.loupeCenterRad = {0.65f, 0.72f, rad_px, 0.86f};
    } else {
        u.loupeCenterRad = {0.85f, 0.72f, rad_px, 0.85f};
    }

    const auto& p = sim.probeCell();
    const auto& kin = sim.kinetics();
    u.cursorMicro0 = {static_cast<float>(kin.x_c_wt), static_cast<float>(p.f_aust),
                      static_cast<float>(p.f_mart), static_cast<float>(p.f_pearl)};
    u.cursorMicro1 = {static_cast<float>(p.ln_d_um), static_cast<float>(p.ln_rho_disl),
                      static_cast<float>(p.T_K), static_cast<float>(p.oxide_nm)};
    const float c_over_a = 1.0f + static_cast<float>(kin.bain_ca_slope * kin.x_c_wt * p.f_mart);
    u.cursorStrain0 = {static_cast<float>(p.strain_H[0]), static_cast<float>(p.strain_H[1]),
                       static_cast<float>(p.strain_H[2]), static_cast<float>(p.damage)};
    u.cursorStrain1 = {static_cast<float>(p.strain_H[3]), static_cast<float>(p.strain_H[4]),
                       static_cast<float>(p.strain_H[5]), static_cast<float>(p.stress_MPa)};
    u.cursorStrain2 = {static_cast<float>(p.strain_H[6]), static_cast<float>(p.strain_H[7]),
                       static_cast<float>(p.strain_H[8]), c_over_a};

    u.hudTelemetry0 = {static_cast<float>(sim.soriMm()), static_cast<float>(sim.fundHz()),
                       static_cast<float>(sim.fundQInv() * 1e4), sim.simSpeed()};
    u.hudTelemetry1 = {static_cast<float>(static_cast<int>(tool)), static_cast<float>(sim.crackCount()),
                       static_cast<float>(sim.avgMart()), slice_t};

    const auto& cct = sim.cctTrace();
    const uint32_t n_pts = static_cast<uint32_t>(std::min<size_t>(cct.size(), 32u));
    u.cctMeta = {static_cast<float>(n_pts), static_cast<float>(kin.A1_K),
                 static_cast<float>(kin.Ms_K), static_cast<float>(kin.pearl_T_nose)};
    for (uint32_t i = 0; i < n_pts; ++i) {
        u.cctPoints[i] = {cct[i].log10_t, cct[i].T_K, cct[i].f_mart, cct[i].f_pearl};
    }

    // Forging fiber axis + strength (from 4-byte fiber_tex) & Bench 1 mode flag
    u.fiberForge = sim.probeFiberVec4();
    u.bellMeta = {0.0f, 0.0f, 0.0f, 0.0f};
    u.bellPartials0 = {0.0f, 0.0f, 0.0f, 0.0f};
    u.bellPartials1 = {0.0f, 0.0f, 0.0f, 0.0f};
    return u;
}

SceneUbo buildBellSceneUbo(const BellPitSim& bell,
                           const OrbitCamera& cam,
                           uint32_t width,
                           uint32_t height,
                           float elapsed_s,
                           bool cutaway_active,
                           float slice_t,
                           int loupe_mode) {
    SceneUbo u{};
    const float aspect = static_cast<float>(width) / std::max<float>(1.0f, static_cast<float>(height));
    u.viewProj = cam.viewProj(aspect);
    u.invViewProj = Mat4::invert(u.viewProj);

    const Vec3 eye = cam.eye();
    u.camPosTime = {eye.x, eye.y, eye.z, elapsed_s};
    const Vec3 sun = norm3({0.58f, 0.86f, 0.52f});
    u.sunDirIntensity = {sun.x, sun.y, sun.z, 1.38f};

    // Dynamic molten bronze / reverberatory furnace glow light
    const float bell_glow = std::clamp(static_cast<float>((bell.maxTempK() - 760.0) / 480.0), 0.0f, 1.0f);
    if (bell_glow > 0.15f) {
        u.glowPosPower = {0.0f, 0.12f, 0.0f, 0.8f + 2.8f * bell_glow};
    } else {
        u.glowPosPower = {-0.31f, 0.16f, -0.02f, 1.25f};
    }

    const float slice_x = bell.cutawayWorldX(slice_t);
    u.clipPlane = {1.0f, 0.0f, 0.0f, slice_x};
    u.tankBoundsMin = {-0.25f, -0.06f, -0.25f, cutaway_active ? 1.0f : 0.0f};
    u.tankBoundsMax = { 0.25f,  0.30f,  0.25f, 0.0f};
    u.viewportParams = {static_cast<float>(width), static_cast<float>(height),
                        static_cast<float>(loupe_mode), static_cast<float>(bell.maxTempK())};

    const float rad_px = std::min(static_cast<float>(width), static_cast<float>(height)) * 0.125f;
    if (loupe_mode == 3) {
        u.loupeCenterRad = {0.65f, 0.72f, rad_px, 0.86f};
    } else {
        u.loupeCenterRad = {0.85f, 0.72f, rad_px, 0.85f};
    }

    const auto& pe = bell.probeElem();
    const auto pp = bell.partials();
    // Map Cu-Sn microstructure into cursorMicro slots for loupe.frag (benchMode == 1):
    //   x = tin_wt_pct/100, y = f_liq, z = f_delta, w = f_alpha
    u.cursorMicro0 = {static_cast<float>(bell.tinWtPct() / 100.0), static_cast<float>(pe.f_liq),
                      static_cast<float>(pe.f_delta), static_cast<float>(pe.f_alpha)};
    u.cursorMicro1 = {static_cast<float>(pe.ln_d_um), 26.5f,
                      static_cast<float>(pe.T_K), 0.0f};
    u.cursorStrain0 = {0.0f, 0.0f, 0.0f, static_cast<float>(bell.isCracked() ? 0.88 : pe.damage)};
    u.cursorStrain1 = {0.0f, 0.0f, 0.0f, 0.0f};
    u.cursorStrain2 = {0.0f, 0.0f, 0.0f, 1.0f};

    u.fiberForge = {1.0f, 0.0f, 0.0f, 0.0f};
    u.bellMeta = {1.0f, static_cast<float>(bell.tinWtPct()),
                  static_cast<float>(bell.avgPorosity()), static_cast<float>(pp.hum_split_ct)};
    u.bellPartials0 = {static_cast<float>(pp.f_hum), static_cast<float>(pp.f_prime),
                       static_cast<float>(pp.f_tierce), static_cast<float>(pp.f_quint)};
    u.bellPartials1 = {static_cast<float>(pp.f_nominal), static_cast<float>(pp.hum_split_ct),
                       static_cast<float>(pe.f_delta), static_cast<float>(bell.liquidusK())};
    return u;
}

SceneUbo buildCrucibleSceneUbo(const CrucibleSandbox& cruc,
                               const OrbitCamera& cam,
                               uint32_t width,
                               uint32_t height,
                               float elapsed_s,
                               bool cutaway_active,
                               float slice_t,
                               int loupe_mode) {
    SceneUbo u{};
    const float aspect = static_cast<float>(width) / std::max<float>(1.0f, static_cast<float>(height));
    u.viewProj = cam.viewProj(aspect);
    u.invViewProj = Mat4::invert(u.viewProj);

    const Vec3 eye = cam.eye();
    u.camPosTime = {eye.x, eye.y, eye.z, elapsed_s};
    const Vec3 sun = norm3({0.58f, 0.88f, 0.48f});
    u.sunDirIntensity = {sun.x, sun.y, sun.z, 1.38f};

    const auto& pr = cruc.probe();
    const float glow_fac = std::clamp(static_cast<float>((pr.T_K - 720.0) / 700.0), 0.0f, 1.0f);
    if (glow_fac > 0.12f) {
        u.glowPosPower = {0.0f, 0.085f, 0.0f, 0.9f + 2.6f * glow_fac};
    } else {
        u.glowPosPower = {-0.23f, 0.135f, -0.02f, 1.35f};
    }

    const float slice_x = cruc.cutawayWorldX(slice_t);
    u.clipPlane = {1.0f, 0.0f, 0.0f, slice_x};

    const Vec3 off = cruc.meshWorldOffset();
    u.tankBoundsMin = {off.x, off.y, off.z, cutaway_active ? 1.0f : 0.0f};
    u.tankBoundsMax = {
        CrucibleSandbox::kMeshScale,
        static_cast<float>(cruc.strikeAmp()),
        static_cast<float>(cruc.strikeTimer() * 24.0),
        static_cast<float>(static_cast<int>(cruc.alloy()))
    };
    u.viewportParams = {static_cast<float>(width), static_cast<float>(height),
                        static_cast<float>(loupe_mode), static_cast<float>(pr.T_K)};

    const float rad_px = std::min(static_cast<float>(width), static_cast<float>(height)) * 0.125f;
    if (loupe_mode == 3) {
        u.loupeCenterRad = {0.65f, 0.72f, rad_px, 0.86f};
    } else {
        u.loupeCenterRad = {0.85f, 0.72f, rad_px, 0.85f};
    }

    const auto mod = cruc.modalTelemetry();
    const auto& card = cruc.activeCard();
    // Map active alloy microstructure into cursorMicro slots for loupe.frag:
    //   Fe-Ti (alloyId=2): x=x_Ti/100, y=f_b2, z=f_bcc, w=f_laves
    //   Cu-Sn (alloyId=1): x=x_Sn/100, y=f_liq, z=f_delta, w=f_alpha
    //   Fe-C  (alloyId=0): x=x_C,      y=f_aust, z=f_mart, w=f_pearl
    const float x_norm = (cruc.alloy() == CrucibleAlloy::FeC)
        ? static_cast<float>(pr.x_alloy)
        : static_cast<float>(pr.x_alloy / 100.0);
    u.cursorMicro0 = {x_norm, static_cast<float>(pr.f1), static_cast<float>(pr.f2), static_cast<float>(pr.f3)};
    u.cursorMicro1 = {static_cast<float>(pr.ln_d_um), static_cast<float>(pr.ln_rho),
                      static_cast<float>(pr.T_K), static_cast<float>(pr.oxide_nm)};
    u.cursorStrain0 = {0.0f, 0.0f, 0.0f, static_cast<float>(pr.damage)};
    u.cursorStrain1 = {0.0f, 0.0f, 0.0f, 0.0f};
    u.cursorStrain2 = {0.0f, 0.0f, 0.0f, 1.0f};

    u.fiberForge = {1.0f, 0.0f, 0.0f, 0.45f};
    u.bellMeta = {
        2.0f, // benchMode = 2 (Bench 3 Live 3D Crucible)
        static_cast<float>(static_cast<int>(cruc.alloy())),
        static_cast<float>(pr.x_alloy),
        static_cast<float>(pr.f3)
    };
    u.bellPartials0 = {
        static_cast<float>(mod.f0_hz),
        static_cast<float>(mod.f1_hz),
        static_cast<float>(mod.f2_hz),
        static_cast<float>(mod.f3_hz)
    };
    u.bellPartials1 = {
        static_cast<float>(mod.f4_hz),
        static_cast<float>(mod.f5_hz),
        (cruc.crackStage() > 0) ? 1.0f : 0.0f,
        static_cast<float>(card.liquidus_K > 300.0 ? card.liquidus_K : card.melting_point_K)
    };
    return u;
}

// ============================================================================
// 7b. Sim-to-Physical Fabrication Export (X) & Acoustic Matcher (R / --match-wav)
// ============================================================================

void pushHudStatusToast(std::vector<HudVertex>& dst, uint32_t width, const std::string& text) {
    if (text.empty()) return;
    const float W = static_cast<float>(width);
    const float scale = 1.25f;
    const float text_w = static_cast<float>(text.size()) * 6.0f * scale;
    const float pad_x = 14.0f;
    const float box_w = std::min(W - 40.0f, text_w + 2.0f * pad_x);
    const float box_x = 0.5f * (W - box_w);
    const float box_y = 132.0f;
    pushHudRect(dst, box_x, box_y, box_w, 26.0f, {0.11f, 0.14f, 0.19f, 0.92f});
    pushHudRect(dst, box_x, box_y, box_w, 2.5f,  {0.92f, 0.72f, 0.24f, 1.00f});
    pushHudText(dst, box_x + pad_x, box_y + 9.0f, scale, {0.98f, 0.96f, 0.90f, 1.0f}, text);
}

engine::fem3d::HexMesh buildBellFemMeshForPhysical(const BellPitSim& bell) {
    return bell.buildActiveFemMeshCopy();
}

engine::fem3d::ModalResult buildBellModalResultForPhysical(const BellPitSim& bell) {
    auto cached = bell.modalResultCopy();
    if (cached.success && !cached.modes.empty()) {
        return cached;
    }
    const engine::fem3d::HexMesh mesh = buildBellFemMeshForPhysical(bell);
    engine::fem3d::ModalOptions opts{};
    opts.num_modes = 14u;
    opts.formulation = engine::fem3d::ElementFormulation::QM6_EAS9;
    opts.mass_form = engine::fem3d::MassFormulation::Consistent;
    opts.free_free = true;
    opts.tol = 1.0e-8;
    return engine::fem3d::solveModal(mesh, {}, opts);
}

engine::fem3d::ModalResult buildCrucibleModalResultForPhysical(const CrucibleSandbox& cruc) {
    engine::fem3d::ModalResult res{};
    const auto mod = cruc.modalTelemetry();
    const double freqs[6] = {mod.f0_hz, mod.f1_hz, mod.f2_hz, mod.f3_hz, mod.f4_hz, mod.f5_hz};
    for (double f : freqs) {
        if (f > 5.0) {
            engine::fem3d::ModalMode m{};
            m.freq_hz = f;
            m.omega = 2.0 * kPiD * f;
            m.zeta = 0.5 * std::max(mod.q_inv, 1.0e-5);
            res.modes.push_back(std::move(m));
        }
    }
    res.success = mod.valid && !res.modes.empty();
    return res;
}

void exportActiveBenchToPhysical(ActiveBench bench,
                                 const LivingBladeSim& sim,
                                 const BellPitSim& bell,
                                 CrucibleSandbox& cruc,
                                 std::string& out_toast) {
    using namespace engine::physical;
    const std::filesystem::path exp_dir = "exports";
    std::error_code ec;
    std::filesystem::create_directories(exp_dir, ec);

    if (bench == ActiveBench::LivingBlade) {
        const auto stl_path = exp_dir / "living_blade.stl";
        const auto svg_path = exp_dir / "living_blade_template.svg";

        StlExportOptions sopts{};
        sopts.scale_to_mm = 1000.0;
        sopts.recenter_xy = false;
        sopts.place_on_build_plate_z = true;
        sopts.header_note = "Living Blade Fe-0.8C 3D Forged+Sori";
        const StlExportReport srep = exportFemMeshToStl(sim.buildDeformedFemMesh(), stl_path, sopts);

        BladeTemplateSpec bspec{};
        bspec.title = "The Living Blade 1:1 Workshop Template (Fe-0.8C)";
        bspec.length_mm = sim.forgedLengthMm();
        bspec.tang_length_mm = 85.0;
        bspec.width_heel_mm = 30.0;
        bspec.width_tip_mm = 24.0;
        bspec.thickness_spine_mm = 6.0;
        bspec.thickness_edge_mm = 1.4;
        bspec.expected_sori_mm = std::max(0.0, sim.soriMm());
        bspec.hamon_height_frac = 0.36;
        bspec.hamon_wave_amp_mm = 2.2;
        bspec.hamon_wave_cycles = 5;
        bspec.alloy_name = "1080 High-Carbon Steel (Fe-0.80C)";
        bspec.austenitize_temp_C = 840.0;
        bspec.soak_minutes = 8.0;
        bspec.quench_medium = (sim.medium() == QuenchMedium::Water)
            ? "Agitated Water (22 C)" : "Fast Quench Oil (52 C)";
        bspec.temper_temp_C = sim.temperTargetK() - 273.15;
        bspec.temper_minutes = 60.0;
        bspec.predicted_hrc_edge = sim.estimatedHrcAtEdge();
        bspec.predicted_hrc_spine = sim.estimatedHrcAtSpine();
        bspec.recipe_notes = {
            "Exported from Bench 1 (3D QM6/EAS-9 Sori + Forging Hammer DRX).",
            "Apply refractory loam clay above red hamon contour prior to quench."
        };
        const SvgExportReport vrep = exportBladeProfileSvg(bspec, svg_path);

        if (srep.ok && vrep.ok) {
            std::printf("[physical] Bench 1 Export OK:\n"
                        "  STL: %s (%u tris, %.2f cm^3, %llu B)\n"
                        "  SVG: %s (%.1f x %.1f mm, %u paths, %llu B)\n",
                        stl_path.string().c_str(), srep.triangle_count, srep.signed_volume_cm3,
                        static_cast<unsigned long long>(srep.bytes_written),
                        svg_path.string().c_str(), vrep.width_mm, vrep.height_mm, vrep.path_count,
                        static_cast<unsigned long long>(vrep.bytes_written));
            char buf[160]{};
            std::snprintf(buf, sizeof(buf), "EXPORTED EXPORTS/LIVING_BLADE.STL (%u TRIS) + 1:1 SVG",
                          srep.triangle_count);
            out_toast = buf;
        } else {
            std::fprintf(stderr, "[physical] Bench 1 Export FAILED: stl='%s' svg='%s'\n",
                         srep.error.c_str(), vrep.error.c_str());
            out_toast = "EXPORT FAILED (SEE CONSOLE)";
        }
    } else if (bench == ActiveBench::BellPit) {
        const auto stl_path = exp_dir / "bell_pit.stl";
        const auto svg_path = exp_dir / "bell_pit_strickle.svg";

        StlExportOptions sopts{};
        sopts.scale_to_mm = 1000.0;
        sopts.place_on_build_plate_z = true;
        sopts.header_note = "3D Bell Pit Perrin Cu-Sn Bronze";
        const StlExportReport srep = exportFemMeshToStl(buildBellFemMeshForPhysical(bell), stl_path, sopts);

        const auto pp = bell.partials();
        const auto& lv = bell.activeCommission();
        BellStrickleSpec bspec{};
        bspec.title = lv.title + " 1:1 Bell Strickle Board";
        bspec.stations = bell.stations();
        bspec.scale_factor = 1.0;
        bspec.bore_diameter_mm = 28.0;
        bspec.vent_radius_mm = 78.0;
        bspec.shrinkage_pct = 1.65;
        {
            char alloy_buf[64]{};
            std::snprintf(alloy_buf, sizeof(alloy_buf), "Bell Bronze Cu-%.1fSn", bell.tinWtPct());
            bspec.alloy_name = alloy_buf;
        }
        bspec.pour_temp_C = std::max(1060.0, bell.liquidusK() - 273.15 + 120.0);
        bspec.mold_preheat_C = 220.0;
        bspec.target_hum_hz = pp.f_hum;
        bspec.target_nominal_hz = pp.f_nominal;
        bspec.predicted_mass_kg = bell.bellMassKg();
        {
            char vent_note[128]{};
            std::snprintf(vent_note, sizeof(vent_note),
                          "Punch %zu Luftpfeifen shoulder gas vents; predicted porosity %.1f%%.",
                          bell.vents().size(), bell.avgPorosity() * 100.0);
            bspec.recipe_notes = {
                vent_note,
                "Sweep inner loam core (red) and outer false bell (black); slow-cool 24h in pit."
            };
        }
        const SvgExportReport vrep = exportBellStrickleSvg(bspec, svg_path);

        if (srep.ok && vrep.ok) {
            std::printf("[physical] Bench 2 Export OK:\n"
                        "  STL: %s (%u tris, %.1f cm^3, %llu B)\n"
                        "  SVG: %s (%.1f x %.1f mm, %u paths, %llu B)\n",
                        stl_path.string().c_str(), srep.triangle_count, srep.signed_volume_cm3,
                        static_cast<unsigned long long>(srep.bytes_written),
                        svg_path.string().c_str(), vrep.width_mm, vrep.height_mm, vrep.path_count,
                        static_cast<unsigned long long>(vrep.bytes_written));
            char buf[160]{};
            std::snprintf(buf, sizeof(buf), "EXPORTED EXPORTS/BELL_PIT.STL (%u TRIS) + STRICKLE SVG",
                          srep.triangle_count);
            out_toast = buf;
        } else {
            std::fprintf(stderr, "[physical] Bench 2 Export FAILED: stl='%s' svg='%s'\n",
                         srep.error.c_str(), vrep.error.c_str());
            out_toast = "EXPORT FAILED (SEE CONSOLE)";
        }
    } else {
        const char* tag = (cruc.alloy() == CrucibleAlloy::FeTi) ? "fe_ti" :
                          (cruc.alloy() == CrucibleAlloy::CuSn) ? "cu_sn" : "fe_c";
        const auto stl_path = exp_dir / (std::string("crucible_") + tag + ".stl");

        StlExportOptions sopts{};
        sopts.scale_to_mm = 1000.0;
        sopts.place_on_build_plate_z = true;
        sopts.header_note = std::string("Crucible Surface Nets ") + cruc.alloyShortName();
        const engine::SurfaceMeshCpu cpu_mesh = cruc.downloadSurfaceMeshForMirror();
        const StlExportReport srep = exportSurfaceMeshToStl(cpu_mesh, stl_path, sopts);

        if (srep.ok) {
            std::printf("[physical] Bench 3 Export OK:\n"
                        "  STL: %s (%u tris, %.2f cm^3, %.2f cm^2, %llu B)\n",
                        stl_path.string().c_str(), srep.triangle_count,
                        srep.signed_volume_cm3, srep.surface_area_cm2,
                        static_cast<unsigned long long>(srep.bytes_written));
            char buf[160]{};
            std::snprintf(buf, sizeof(buf), "EXPORTED EXPORTS/CRUCIBLE_%s.STL (%u TRIS, %.1f CM3)",
                          tag, srep.triangle_count, srep.signed_volume_cm3);
            out_toast = buf;
        } else {
            std::fprintf(stderr, "[physical] Bench 3 Export FAILED: %s\n", srep.error.c_str());
            out_toast = "STL EXPORT FAILED (SEE CONSOLE)";
        }
    }
}

void printAcousticMatchReport(const char* bench_label,
                              const std::string& source_label,
                              const engine::physical::StrikeAnalysis& ana,
                              const engine::physical::ModalMatchReport& rep) {
    std::printf("\n[physical] Acoustic Strike Match (%s | source=%s)\n",
                bench_label, source_label.c_str());
    std::printf("  Analysis : fs=%u Hz | FFT=%u (df=%.3f Hz) | noise=%.1f dBFS | peaks=%zu | broadband T60=%.2f s\n",
                ana.sample_rate, ana.fft_size, ana.bin_hz, ana.noise_floor_db,
                ana.peaks.size(), ana.broadband_t60_s);
    std::printf("  Summary  : matched=%u/%u FEM lines | score=%.1f/100 | mean |err|=%.3f ct | max |err|=%.3f ct | mean |Q^-1 err|=%.1f%%\n",
                rep.fem_lines_matched, rep.fem_lines_total, rep.acoustic_match_score,
                rep.mean_abs_cent_error, rep.max_abs_cent_error, rep.mean_abs_q_inv_rel_err * 100.0);
    for (size_t i = 0u; i < rep.modes.size(); ++i) {
        const auto& m = rep.modes[i];
        if (m.matched) {
            if (m.damping_valid) {
                std::printf("    Mode %2zu (x%u): FEM=%7.2f Hz | Meas=%7.2f Hz (err=%+7.3f ct) | Q^-1=%.2e vs %.2e (%+.1f%%, T60=%.2f s, SNR=%.1f dB)\n",
                            i + 1u, m.fem_multiplicity, m.fem_freq_hz, m.measured_freq_hz, m.cent_error,
                            m.measured_q_inv, m.fem_q_inv, m.q_inv_rel_error * 100.0,
                            m.measured_t60_s, m.measured_snr_db);
            } else {
                std::printf("    Mode %2zu (x%u): FEM=%7.2f Hz | Meas=%7.2f Hz (err=%+7.3f ct) | Q^-1=n/a (FEM %.2e, SNR=%.1f dB)\n",
                            i + 1u, m.fem_multiplicity, m.fem_freq_hz, m.measured_freq_hz, m.cent_error,
                            m.fem_q_inv, m.measured_snr_db);
            }
        } else {
            std::printf("    Mode %2zu (x%u): FEM=%7.2f Hz | UNMATCHED\n",
                        i + 1u, m.fem_multiplicity, m.fem_freq_hz);
        }
    }
    if (rep.crack_detected) {
        std::printf("  Crack Detection : CRACK DETECTED (%zu split doublet%s, max split=%.2f ct, beat=%.2f Hz)\n",
                    rep.doublets.size(), (rep.doublets.size() == 1u) ? "" : "s",
                    rep.max_doublet_split_cents, rep.max_doublet_beat_hz);
        for (const auto& dd : rep.doublets) {
            std::printf("    Doublet @ %.2f Hz : %.2f / %.2f Hz -> split=%.2f ct (beat=%.2f Hz, Q^-1=%.2e/%.2e)\n",
                        dd.fem_ref_freq_hz, dd.freq_lo_hz, dd.freq_hi_hz,
                        dd.split_cents, dd.beat_hz, dd.q_inv_lo, dd.q_inv_hi);
        }
    } else {
        std::printf("  Crack Detection : INTACT (no crack-induced doublet splitting detected)\n");
    }
}

bool runMatchAudioAgainstActiveBench(ActiveBench bench,
                                     const LivingBladeSim& sim,
                                     const BellPitSim& bell,
                                     const CrucibleSandbox& cruc,
                                     const engine::physical::AudioBuffer& audio,
                                     const std::string& source_label,
                                     std::string& out_toast) {
    using namespace engine::physical;

    StrikeAnalysisOptions aopts{};
    aopts.fft_size = 65536u;
    aopts.max_peaks = 24u;
    aopts.min_freq_hz = 60.0;
    aopts.max_freq_hz = (bench == ActiveBench::Crucible) ? 18000.0 : 8000.0;
    aopts.min_snr_db = 14.0;

    const StrikeAnalysis ana = analyzeStrikeAudio(audio, aopts);
    if (!ana.ok) {
        std::fprintf(stderr, "[physical] Strike audio analysis failed (%s): %s\n",
                     source_label.c_str(), ana.error.c_str());
        out_toast = "MIC MATCH: NO STRIKE PEAKS DETECTED";
        return false;
    }

    const char* label = "Bench 2 (3D Bell Pit)";
    engine::fem3d::ModalResult fem_modal{};
    if (bench == ActiveBench::LivingBlade) {
        label = "Bench 1 (Living Blade)";
        fem_modal = sim.modalResultCopy();
    } else if (bench == ActiveBench::BellPit) {
        label = "Bench 2 (3D Bell Pit)";
        fem_modal = buildBellModalResultForPhysical(bell);
    } else {
        label = "Bench 3 (Live 3D Crucible)";
        fem_modal = buildCrucibleModalResultForPhysical(cruc);
    }

    ModalMatchOptions mopts{};
    mopts.degenerate_merge_cents = 3.0;
    mopts.match_window_cents = 220.0;
    mopts.doublet_min_cents = 6.0;
    mopts.doublet_max_cents = 260.0;

    const ModalMatchReport rep = compareRecordedToFemModes(ana, fem_modal, mopts);
    printAcousticMatchReport(label, source_label, ana, rep);

    char buf[160]{};
    if (!rep.ok) {
        std::snprintf(buf, sizeof(buf), "MATCH: 0/%u MODES (%zu PEAKS FOUND)",
                      rep.fem_lines_total, ana.peaks.size());
    } else if (rep.crack_detected) {
        std::snprintf(buf, sizeof(buf), "MATCH %.0f/100 | CRACK %.1f CT (BEAT %.1f HZ) | MAX %.2f CT",
                      rep.acoustic_match_score, rep.max_doublet_split_cents,
                      rep.max_doublet_beat_hz, rep.max_abs_cent_error);
    } else {
        std::snprintf(buf, sizeof(buf), "MATCH %.0f/100 | %u/%u MODES | MAX %.2f CT | INTACT",
                      rep.acoustic_match_score, rep.fem_lines_matched,
                      rep.fem_lines_total, rep.max_abs_cent_error);
    }
    out_toast = buf;
    return rep.ok;
}

int runMatchWavCli(const std::filesystem::path& wav_path,
                   ActiveBench target_bench,
                   bool enable_validation) {
    using namespace engine::physical;

    AudioBuffer wav{};
    std::string err;
    if (!loadWav16(wav_path, wav, &err)) {
        std::fprintf(stderr, "[physical] FAIL: Could not load WAV '%s': %s\n",
                     wav_path.string().c_str(), err.c_str());
        return 1;
    }

    StrikeAnalysisOptions aopts{};
    aopts.fft_size = 65536u;
    aopts.max_peaks = 24u;
    aopts.min_freq_hz = 60.0;
    aopts.max_freq_hz = (target_bench == ActiveBench::Crucible) ? 18000.0 : 8000.0;
    aopts.min_snr_db = 14.0;

    const StrikeAnalysis ana = analyzeStrikeAudio(wav, aopts);
    if (!ana.ok) {
        std::fprintf(stderr, "[physical] FAIL: Strike analysis failed on '%s': %s\n",
                     wav_path.string().c_str(), ana.error.c_str());
        return 1;
    }

    const char* bench_label = "Bench 2 (3D Bell Pit)";
    engine::fem3d::ModalResult fem_modal{};
    if (target_bench == ActiveBench::LivingBlade) {
        bench_label = "Bench 1 (Living Blade)";
        LivingBladeSim sim(enable_validation, false);
        fem_modal = sim.modalResultCopy();
    } else if (target_bench == ActiveBench::BellPit) {
        bench_label = "Bench 2 (3D Bell Pit)";
        engine::audio::ModalAudioEngine audio(engine::audio::kDefaultSampleRate);
        BellPitSim bell(&audio);
        fem_modal = buildBellModalResultForPhysical(bell);
    } else {
        bench_label = "Bench 3 (Live 3D Crucible)";
        engine::audio::ModalAudioEngine audio(engine::audio::kDefaultSampleRate);
        CrucibleSandbox cruc(nullptr, &audio, enable_validation);
        fem_modal = buildCrucibleModalResultForPhysical(cruc);
    }

    ModalMatchOptions mopts{};
    mopts.degenerate_merge_cents = 3.0;
    mopts.match_window_cents = 220.0;
    mopts.doublet_min_cents = 6.0;
    mopts.doublet_max_cents = 260.0;

    const ModalMatchReport rep = compareRecordedToFemModes(ana, fem_modal, mopts);
    printAcousticMatchReport(bench_label, wav_path.string(), ana, rep);
    return rep.ok ? 0 : 1;
}

// ============================================================================
// 8. Automated Headless Verification Sequence (--autoplay-shot=<path.bmp>)
// ============================================================================

int runAutoplayShot(const std::filesystem::path& shot_path, bool enable_validation) {
    std::printf("[bench] Starting Living Blade autoplay sequence (validate=%s, shot=%s)\n",
                enable_validation ? "ON" : "OFF", shot_path.string().c_str());

    // Skip hardware waveOut open in headless autoplay mode so CI stays silent & deterministic
    LivingBladeSim sim(enable_validation, false);
    const double f0_annealed = sim.baselineFundHz();
    std::printf("[bench] 1/5 Annealed pearlite baseline: f0 = %.2f Hz, Q^-1 = %.2e, sori = %+.3f mm\n",
                f0_annealed, sim.fundQInv(), sim.soriMm());

    // Step 1: Heat in Hearth to forging/austenitizing temperature (~1135 K)
    sim.setStation(BladeStation::Hearth);
    sim.setSimSpeed(40.0f);
    for (int i = 0; i < 48; ++i) sim.stepPhysics(0.04, false);
    sim.solveQuasistaticSync();
    const double grain_before_forge = std::exp(sim.probeCell().ln_d_um);
    std::printf("[bench] 2/6 Austenitized in Hearth: T_max = %.1f K, probe f_aust = %.2f, d_grain = %.1f um\n",
                sim.maxTempK(), sim.probeCell().f_aust, grain_before_forge);

    // Step 1b: Interactive 3D Forging Hammer blows on Anvil while hot (> 1050 K) across Flat (0), Bevel (20), and Edge-Up (90)!
    // Verifies orientation-dependent forging, volume conservation, DRX grain refinement, plastic strain eps_p, 4-byte fiber_tex, and modal shift!
    sim.setStation(BladeStation::Anvil);
    sim.setBilletRollDeg(0.0f); // Flat on Face -> thins thickness Z & draws length
    sim.forgeHammerAt(-0.05f, false);
    sim.forgeHammerAt(-0.01f, false);
    sim.setBilletRollDeg(20.0f); // Edge Bevel -> tapers cutting edge
    sim.forgeHammerAt( 0.03f, false);
    sim.setBilletRollDeg(90.0f); // Edge-Up -> narrows height & straightens
    sim.forgeHammerAt(-0.02f, true);
    const double grain_after_forge = std::exp(sim.probeCell().ln_d_um);
    std::printf("[bench] 3/6 Hot 3D Forging (Flat 0 + Bevel 20 + Edge 90) complete: L=%.1f mm (mass ratio=%.4f), d_grain=%.1f -> %.1f um (DRX), max_eps_p=%.2f, fiber=%.0f%%, f0=%.2f Hz\n",
                sim.forgedLengthMm(), sim.massConservationRatio(), grain_before_forge, grain_after_forge,
                sim.maxEpsP(), sim.avgFiberStrength() * 100.0, sim.fundHz());

    // Step 2: Paint insulating yakiba-tsuchi loam clay along the upper spine while still hot (~1110 K, preserving fine DRX grains!)
    sim.setStation(BladeStation::Anvil);
    sim.paintClaySpine(0.0115);

    // Step 3: Plunge into Water Quench Tank (calibrated Leidenfrost/Nukiyama h(T) curve!)
    // Cool all the way to bath temperature (~300 K) so Koistinen-Marburger finishes full edge martensite (~85%)
    sim.setMedium(QuenchMedium::Water);
    sim.setStation(BladeStation::Quench);
    sim.setSimSpeed(4.0f);
    for (int i = 0; i < 180; ++i) sim.stepPhysics(0.025, false);
    sim.stepGpuSimEngine(8u); // exercise GPU SimEngine MPM runtime cleanly
    sim.solveQuasistaticSync();
    const double sori_quenched = sim.soriMm();
    std::printf("[bench] 4/6 Water Quench complete: avg_mart = %.1f%%, edge_mart = %.1f%%, sori = %+.3f mm, peak_stress = %.1f MPa\n",
                sim.avgMart() * 100.0, sim.probeCell().f_mart * 100.0, sori_quenched, sim.peakStressMPa());

    // Step 4: Temper above warm embers (~565 K) to grow visible thin-film bronze-straw oxide tint (~30 nm)
    sim.setStation(BladeStation::Temper);
    sim.setTemperTargetK(565.0);
    sim.setSimSpeed(25.0f);
    for (int i = 0; i < 75; ++i) sim.stepPhysics(0.035, false);

    // Step 5: Place on Anvil, solve final 3D QM6/EAS-9 sori + 3D eigenmodes, strike blade, enable cutaway + dual loupe
    sim.setStation(BladeStation::Anvil);
    sim.setSimSpeed(1.0f);
    for (int i = 0; i < 40; ++i) sim.stepPhysics(0.025, false); // settle cleanly onto anvil
    sim.solveQuasistaticSync();
    sim.solveModalSync();
    const double f0_final = sim.fundHz();
    const double hz_shift = f0_final - f0_annealed;
    std::printf("[bench] 5/6 Tempered & Modal Solved: oxide = %.1f nm, sori = %+.3f mm, f0 = %.2f Hz (shift %+.2f Hz), Q^-1 = %.2e\n",
                sim.probeCell().oxide_nm, sim.soriMm(), f0_final, hz_shift, sim.fundQInv());

    sim.strikeBlade({0.02f, 0.015f, 0.0f}, {0.0f, 0.0f, 1.0f});
    sim.stepPhysics(0.02, false);
    sim.waitWorkersIdle();

    // Measure 60-frame interactive-loop main-thread frame timing (including rapid async forging & striking!)
    double max_loop_ms = 0.0;
    double sum_loop_ms = 0.0;
    int stalls_gt_16ms = 0;
    std::vector<SurfaceVertex> bench_surf;
    std::vector<SurfaceVertex> bench_cap;
    std::vector<FxVertex> bench_fx;
    std::vector<HudVertex> bench_hud;
    bench_surf.reserve(32768u);
    bench_cap.reserve(4096u);
    bench_fx.reserve(4096u);
    bench_hud.reserve(16384u);
    {
        OrbitCamera tcam{};
        tcam.snapPreset(1);
        for (int f = 0; f < 60; ++f) {
            const auto t0 = std::chrono::steady_clock::now();
            sim.stepPhysics(0.016, false);
            bench_surf.clear(); bench_cap.clear(); bench_fx.clear(); bench_hud.clear();
            const float sx = sim.cutawayWorldX(0.56f);
            buildWorkbenchDiorama(bench_surf, true, sx, sim.bladeWorldPos(), sim.hammerAnim(), sim.hammerLocalX(),
                                  sim.billetRollCurDeg(), static_cast<float>(sim.forgedLengthMm() * 1e-3), sim.lastAnvilSeatDy());
            sim.buildBladeRenderMeshes(bench_surf, bench_cap, true, 0.56f);
            buildQuenchFxGeometry(bench_fx, sim.fxParticles(), tcam);
            buildHudGeometry(bench_hud, 1280u, 720u, sim, ToolMode::Cutaway, true, 0.56f, true, 3, 0.8);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (f >= 5) { // after warmup
                sum_loop_ms += ms;
                max_loop_ms = std::max(max_loop_ms, ms);
                if (ms > 16.0) ++stalls_gt_16ms;
            }
        }
        sim.waitWorkersIdle();
    }
    std::printf("[bench] Interactive Loop Timing (55 post-warmup frames): avg=%.3f ms | max=%.3f ms | stalls(>16ms)=%d\n",
                sum_loop_ms / 55.0, max_loop_ms, stalls_gt_16ms);

    // Render crisp 1280x720 offscreen frame showing curved blade + 3D hammer + tongs + cutaway cap + dual loupe + mouse-first UI
    uint32_t bench_val_err = 0u;
    uint32_t bench_val_warn = 0u;
    double gpu_ms = 0.0;
    {
        BenchRenderer renderer(true, enable_validation, 1280u, 720u, nullptr, nullptr);
        OrbitCamera cam{};
        cam.target = {0.01f, 0.068f, 0.0f};
        cam.yaw = 0.62f;
        cam.pitch = 0.30f;
        cam.distance = 0.43f;

        const bool cutaway = true;
        const float slice_t = 0.56f;
        const int loupe_mode = 3;

        std::vector<SurfaceVertex> surf_verts;
        std::vector<SurfaceVertex> cap_verts;
        std::vector<FxVertex> fx_verts;
        std::vector<HudVertex> hud_verts;

        const float slice_x = sim.cutawayWorldX(slice_t);
        buildWorkbenchDiorama(surf_verts, cutaway, slice_x, sim.bladeWorldPos(), 0.0f, -0.055f,
                              sim.billetRollCurDeg(), static_cast<float>(sim.forgedLengthMm() * 1e-3), sim.lastAnvilSeatDy());
        sim.buildBladeRenderMeshes(surf_verts, cap_verts, cutaway, slice_t);
        buildQuenchFxGeometry(fx_verts, sim.fxParticles(), cam);

        // Warmup render pass + measured final screenshot pass
        SceneUbo ubo = buildSceneUbo(sim, cam, 1280u, 720u, 2.4f, cutaway, slice_t, loupe_mode, ToolMode::Cutaway);
        buildHudGeometry(hud_verts, 1280u, 720u, sim, ToolMode::Cutaway, cutaway, slice_t, true, loupe_mode, 0.8);
        renderer.renderFrame(ubo, surf_verts, cap_verts, fx_verts, hud_verts, nullptr);
        gpu_ms = renderer.lastGpuMs();

        hud_verts.clear();
        buildHudGeometry(hud_verts, 1280u, 720u, sim, ToolMode::Cutaway, cutaway, slice_t, true, loupe_mode, gpu_ms);
        renderer.renderFrame(ubo, surf_verts, cap_verts, fx_verts, hud_verts, &shot_path);
        gpu_ms = renderer.lastGpuMs();

        bench_val_err = renderer.validationErrors();
        bench_val_warn = renderer.validationWarnings();
    }

    const uint32_t total_err = bench_val_err + sim.simValidationErrors();
    const uint32_t total_warn = bench_val_warn + sim.simValidationWarnings();
    std::printf("[bench] 6/6 Blade Summary: GPU=%.3f ms | L=%.1f mm | Sori=%+.3f mm | f0=%.2f -> %.2f Hz (%+.2f Hz) | GPU bricks=%u | Validation: %u errors, %u warnings\n",
                gpu_ms, sim.forgedLengthMm(), sim.soriMm(), f0_annealed, f0_final, hz_shift,
                sim.activeGpuBricks(), total_err, total_warn);

    if (total_err > 0u || total_warn > 0u) {
        std::fprintf(stderr, "[bench] FAIL: Vulkan validation reported %u errors and %u warnings!\n", total_err, total_warn);
        return 1;
    }
    return 0;
}

// ============================================================================
// 8b. Automated Headless Bench 2 Bell Pit Verification (--autoplay-bell-shot)
// ============================================================================

int runAutoplayBellShot(const std::filesystem::path& shot_path, bool enable_validation) {
    std::printf("[bell-pit] Starting 3D Bell Pit autoplay sequence (validate=%s, shot=%s)\n",
                enable_validation ? "ON" : "OFF", shot_path.string().c_str());

    // Offline modal audio engine (zero waveOut hardware opens in CI)
    engine::audio::ModalAudioEngine audio(engine::audio::kDefaultSampleRate);
    BellPitSim bell(&audio);

    std::printf("[bell-pit] 1/5 Loaded %d historical commissions (+ Free Pit = %d playable); active: %s (%s, %s)\n",
                bell.historicalCommissionCount(), bell.commissionCount(),
                bell.activeCommission().title.c_str(),
                bell.activeCommission().year.c_str(),
                bell.activeCommission().place.c_str());

    // Verify custom Strickle-Board profile editing changes real 3D QM6/EAS-9 eigenmodes!
    const auto p_base_strickle = bell.partials();
    {
        BellStrickleParams thick = BellStrickleParams::presetGloriosa();
        thick.soundbow_thick_mm = 62.0f; // thicken soundbow from 46.5 mm -> 62.0 mm!
        bell.setStrickleParams(thick, 3, true);
        const auto p_thick = bell.partials();
        std::printf("[bell-pit] Custom Strickle Check (soundbow 46.5 -> 62.0 mm): Hum %.1f -> %.1f Hz (%+.1f Hz), Prime %.1f -> %.1f Hz (%+.1f Hz), Mass %.1f kg\n",
                    p_base_strickle.f_hum, p_thick.f_hum, p_thick.f_hum - p_base_strickle.f_hum,
                    p_base_strickle.f_prime, p_thick.f_prime, p_thick.f_prime - p_base_strickle.f_prime,
                    bell.bellMassKg());
        // Restore Gloriosa preset for the historical commission verification
        bell.applyStricklePreset(0, true);
    }

    // Verify 3D Luftpfeifen vents reduce trapped gas porosity dramatically!
    bell.clearVents();
    const double por_0 = bell.avgPorosity();
    for (int i = 0; i < 4; ++i) bell.punchVent();
    bell.waitWorkersIdle();
    const double por_4 = bell.avgPorosity();
    std::printf("[bell-pit] 2/5 3D Luftpfeifen Vents: 0 vents porosity=%.2f%% -> 4 vents porosity=%.2f%%\n",
                por_0 * 100.0, por_4 * 100.0);

    // Pour glowing molten Cu-20Sn bronze & solidify down to ~395 K so full alpha+delta Cu41Sn11 (43%) forms
    bell.setTinPct(20.0, false);
    bell.startPour();
    bell.setSimSpeed(30.0f);
    for (int i = 0; i < 65; ++i) bell.stepPhysics(0.04); // fill & solidify
    bell.setSimSpeed(85.0f);
    for (int i = 0; i < 65; ++i) bell.stepPhysics(0.04); // cool down to ~395 K
    bell.setSimSpeed(1.0f);
    for (int i = 0; i < 18; ++i) bell.stepPhysics(0.03); // rise fresh visible steam plumes out of 3D vents!

    // Solve intact Perrin 3D QM6/EAS-9 modal partials
    bell.solveModalSync();
    const auto p_intact = bell.partials();
    std::printf("[bell-pit] 3/5 Intact 3D Perrin Bell (QM6/EAS-9, %.1f ms, T=%.0f K): Hum=%.1f (%.3f) Prime=%.1f (%.3f) Tierce=%.1f (%.3f) Quint=%.1f (%.3f) Nominal=%.1f Hz (2.000) | split=%.2f ct\n",
                p_intact.solve_ms, bell.avgTempK(),
                p_intact.f_hum, 2.0 * p_intact.f_hum / std::max(p_intact.f_nominal, 1.0),
                p_intact.f_prime, 2.0 * p_intact.f_prime / std::max(p_intact.f_nominal, 1.0),
                p_intact.f_tierce, 2.0 * p_intact.f_tierce / std::max(p_intact.f_nominal, 1.0),
                p_intact.f_quint, 2.0 * p_intact.f_quint / std::max(p_intact.f_nominal, 1.0),
                p_intact.f_nominal, p_intact.hum_split_ct);

    // Toggle localized 3D crack (K) -> splits degenerate modes -> audible cracked-bell beating!
    bell.setCracked(true, true);
    const auto p_cracked = bell.partials();
    bell.strikeBell(1.50 + 0.3927);
    bell.stepPhysics(0.025);
    bell.waitWorkersIdle();

    std::printf("[bell-pit] 4/5 Cracked 3D Bell (D=0.99, %.1f ms): Hum %.1f/%.1f Hz (split=%.1f ct) | Prime %.1f/%.1f Hz (split=%.1f ct) | Tierce %.1f/%.1f Hz (split=%.1f ct)\n",
                p_cracked.solve_ms,
                p_cracked.hum_lo, p_cracked.hum_hi, p_cracked.hum_split_ct,
                p_cracked.prime_lo, p_cracked.prime_hi, p_cracked.prime_split_ct,
                p_cracked.tierce_lo, p_cracked.tierce_hi, p_cracked.tierce_split_ct);

    // Render crisp 1280x720 offscreen frame showing 3D revolved bronze bell + loam cope/core + 3D Luftpfeifen vents
    // + cutaway internal wall & dendritic gradient + crack + Cu-Sn dual loupe + Perrin modal HUD!
    uint32_t val_err = 0u;
    uint32_t val_warn = 0u;
    double gpu_ms = 0.0;
    {
        BenchRenderer renderer(true, enable_validation, 1280u, 720u, nullptr, nullptr);
        OrbitCamera cam{};
        cam.snapBellPreset(3);

        const bool cutaway = true;
        const float slice_t = 0.56f;
        const int loupe_mode = 3; // Dual: 100 um Cu-Sn Dendrites + 5 nm FCC Cu+Sn Lattice

        std::vector<SurfaceVertex> surf_verts;
        std::vector<SurfaceVertex> cap_verts;
        std::vector<FxVertex> fx_verts;
        std::vector<HudVertex> hud_verts;

        bell.buildBellRenderMeshes(surf_verts, cap_verts, cutaway, slice_t);
        buildBellPitFxGeometry(fx_verts, bell.fxParticles(), cam);

        SceneUbo ubo = buildBellSceneUbo(bell, cam, 1280u, 720u, 3.1f, cutaway, slice_t, loupe_mode);
        buildBellHudGeometry(hud_verts, 1280u, 720u, bell, cutaway, slice_t, loupe_mode, 0.8);
        renderer.renderFrame(ubo, surf_verts, cap_verts, fx_verts, hud_verts, nullptr);
        gpu_ms = renderer.lastGpuMs();

        hud_verts.clear();
        buildBellHudGeometry(hud_verts, 1280u, 720u, bell, cutaway, slice_t, loupe_mode, gpu_ms);
        renderer.renderFrame(ubo, surf_verts, cap_verts, fx_verts, hud_verts, &shot_path);
        gpu_ms = renderer.lastGpuMs();

        val_err = renderer.validationErrors();
        val_warn = renderer.validationWarnings();
    }

    std::printf("[bell-pit] 5/5 Bell Summary: GPU=%.3f ms | Vents=%zu | Hum split=%.1f ct | Prime split=%.1f ct | Validation: %u errors, %u warnings\n",
                gpu_ms, bell.vents().size(), p_cracked.hum_split_ct, p_cracked.prime_split_ct, val_err, val_warn);

    if (val_err > 0u || val_warn > 0u) {
        std::fprintf(stderr, "[bell-pit] FAIL: Vulkan validation reported %u errors and %u warnings!\n", val_err, val_warn);
        return 1;
    }
    return 0;
}

// ============================================================================
// 8c. Automated Headless Bench 3 Crucible Verification (--autoplay-crucible-shot)
// ============================================================================

int runAutoplayCrucibleShot(const std::filesystem::path& shot_path, bool enable_validation) {
    std::printf("[crucible] Starting Live 3D Crucible autoplay sequence (validate=%s, shot=%s)\n",
                enable_validation ? "ON" : "OFF", shot_path.string().c_str());

    engine::audio::ModalAudioEngine audio(engine::audio::kDefaultSampleRate);

    uint32_t val_err = 0u;
    uint32_t val_warn = 0u;
    double frame_gpu_ms = 0.0;
    engine::SurfaceNetsStats sn_cracked{};
    CrucibleModalTelemetry mod_intact{};
    CrucibleModalTelemetry mod_fissure{};
    CrucibleModalTelemetry mod_split{};

    {
        CrucibleSandbox cruc(nullptr, &audio, enable_validation);
        // 1. Load .tdb-free cards/fe_ti (verifies real trained 1.52 KB FP16 AMLP active on GPU!)
        cruc.selectAlloy(CrucibleAlloy::FeTi, true);
        std::printf("[crucible] 1/5 Loaded .tdb-free alloy: %s | AMLP=%s (%zu B = %.2f KB FP16) | ALUT=%s | particles=%u\n",
                    cruc.alloyShortName(),
                    cruc.amlpActive() ? "ACTIVE" : "OFF",
                    cruc.amlpSizeBytes(),
                    static_cast<double>(cruc.amlpSizeBytes()) / 1000.0,
                    cruc.activeCard().has_lut ? "ON" : "OFF",
                    cruc.particleCount());

        // 2. Molten Pour (G) -> live GPU SimEngine substeps with trained FP16 AMLP!
        cruc.pourMolten(true);
        const auto sn_pour = cruc.surfaceStats();
        std::printf("[crucible] 2/5 Molten Pour (G): T_probe=%.0f K | Surface Nets: %u verts, %u tris, %u bricks, GPU=%.3f ms\n",
                    cruc.probe().T_K, sn_pour.vertex_count, sn_pour.triangle_count, sn_pour.active_bricks, sn_pour.gpu_time_ms);

        // 3. Quench / Freeze (Q) -> solidifies B2 CsCl + C14 Laves + live Voxel-to-QM6 3D Modal Extraction!
        cruc.quenchSolidify(true);
        mod_intact = cruc.modalTelemetry();
        const auto sn_intact = cruc.surfaceStats();
        std::printf("[crucible] 3/5 Quenched Fe-Ti Solid: T=%.0f K (B2=%.1f%%, C14=%.1f%%) | SN: %u verts, %u tris (%.3f ms) | Intact 3D QM6 Modal (%u hex, %.1f ms): f0=%.1f Hz, f1=%.1f Hz, f2=%.1f Hz\n",
                    cruc.probe().T_K, cruc.probe().f1 * 100.0, cruc.probe().f3 * 100.0,
                    sn_intact.vertex_count, sn_intact.triangle_count, sn_intact.gpu_time_ms,
                    mod_intact.hex_elems, mod_intact.solve_ms, mod_intact.f0_hz, mod_intact.f1_hz, mod_intact.f2_hz);

        // 4. Fracture / Crack Impact (K): Stage 1 deep 3D fissure -> Stage 2 full watertight 3D split!
        cruc.setCrackStage(1, true);
        mod_fissure = cruc.modalTelemetry();
        std::printf("[crucible] 4a/5 Deep 3D Fissure (K): SN=%u tris (%.3f ms) | Voxel-to-QM6 f0=%.1f Hz (shift %+.1f Hz)\n",
                    cruc.surfaceStats().triangle_count, cruc.surfaceStats().gpu_time_ms,
                    mod_fissure.f0_hz, mod_fissure.f0_hz - mod_intact.f0_hz);

        cruc.setCrackStage(2, true);
        sn_cracked = cruc.extractSurfaceNetsSync();
        mod_split = cruc.modalTelemetry();
        cruc.strikeIngot(false);
        cruc.stopWorkers();
        std::printf("[crucible] 4b/5 Full Watertight 3D Split (K x2): SN=%u verts, %u tris, %u bricks, GPU=%.3f ms | Split Piece 3D QM6 (%u hex, %.1f ms): f0=%.1f Hz, f1=%.1f Hz\n",
                    sn_cracked.vertex_count, sn_cracked.triangle_count, sn_cracked.active_bricks, sn_cracked.gpu_time_ms,
                    mod_split.hex_elems, mod_split.solve_ms, mod_split.f0_hz, mod_split.f1_hz);

        // 5. Render 1280x720 offscreen frame sharing CrucibleSandbox's rhi::Context for 100% ZERO-COPY vkCmdDrawIndexedIndirect!
        {
            BenchRenderer renderer(true, enable_validation, 1280u, 720u, nullptr, nullptr, &cruc.rhiContext());
            OrbitCamera cam{};
            snapCruciblePreset(cam, 3);

            const bool cutaway = true;
            const float slice_t = 0.64f; // Right of oblique crack fissure so BOTH split crack AND glowing cutaway shine!
            const int loupe_mode = 3;    // Dual: 100 um B2/C14 Fe-Ti + 5 nm 3D B2 CsCl / C14 Laves Lattice!

            std::vector<SurfaceVertex> surf_verts;
            std::vector<SurfaceVertex> cap_verts;
            std::vector<FxVertex> fx_verts;
            std::vector<HudVertex> hud_verts;

            const float slice_x = cruc.cutawayWorldX(slice_t);
            cruc.buildDioramaGeometry(surf_verts, cutaway, slice_x);
            buildCrucibleFxGeometry(fx_verts, cruc.fxParticles(), cam);

            LiveGpuMeshDraw gpu_draw{};
            gpu_draw.vertex_buf   = cruc.surfaceVertexBuffer();
            gpu_draw.index_buf    = cruc.surfaceIndexBuffer();
            gpu_draw.indirect_buf = cruc.surfaceIndirectBuffer();
            gpu_draw.record_extract = [&](VkCommandBuffer cmd) {
                cruc.recordSurfaceNetsExtract(cmd, /*record_timestamps=*/false);
            };
            if (!renderer.isSharedDevice()) {
                renderer.uploadSurfaceMeshMirror(cruc.downloadSurfaceMeshForMirror());
                gpu_draw = renderer.mirrorDrawHandles();
            }

            SceneUbo ubo = buildCrucibleSceneUbo(cruc, cam, 1280u, 720u, 2.8f, cutaway, slice_t, loupe_mode);
            buildCrucibleHudGeometry(hud_verts, 1280u, 720u, cruc, cutaway, slice_t, loupe_mode, 0.8);
            renderer.renderFrame(ubo, surf_verts, cap_verts, fx_verts, hud_verts, nullptr, &gpu_draw);
            frame_gpu_ms = renderer.lastGpuMs();

            hud_verts.clear();
            buildCrucibleHudGeometry(hud_verts, 1280u, 720u, cruc, cutaway, slice_t, loupe_mode, frame_gpu_ms);
            renderer.renderFrame(ubo, surf_verts, cap_verts, fx_verts, hud_verts, &shot_path, &gpu_draw);
            frame_gpu_ms = renderer.lastGpuMs();

            std::printf("[crucible] Zero-Copy Shared-Device Indirect Draw: %s\n",
                        renderer.isSharedDevice() ? "ACTIVE (0 CPU mesh copy!)" : "fallback");

            val_err += renderer.validationErrors();
            val_warn += renderer.validationWarnings();
        }

        val_err += cruc.validationErrors();
        val_warn += cruc.validationWarnings();
    }

    std::printf("[crucible] 5/5 Crucible Summary: Frame GPU=%.3f ms | Surface Nets GPU=%.3f ms (%u verts, %u tris, %u bricks) | Fe-Ti 3D QM6 Modal: intact=%.1f Hz -> fissure=%.1f Hz -> split=%.1f Hz | Validation: %u errors, %u warnings\n",
                frame_gpu_ms, sn_cracked.gpu_time_ms, sn_cracked.vertex_count, sn_cracked.triangle_count, sn_cracked.active_bricks,
                mod_intact.f0_hz, mod_fissure.f0_hz, mod_split.f0_hz, val_err, val_warn);

    if (sn_cracked.vertex_count < 500u || sn_cracked.triangle_count < 1000u || !mod_intact.valid || !mod_split.valid) {
        std::fprintf(stderr, "[crucible] FAIL: Surface Nets mesh or Voxel-to-QM6 modal solve invalid!\n");
        return 1;
    }
    if (val_err > 0u || val_warn > 0u) {
        std::fprintf(stderr, "[crucible] FAIL: Vulkan validation reported %u errors and %u warnings!\n", val_err, val_warn);
        return 1;
    }
    return 0;
}

// ============================================================================
// 9. Interactive Win32 Window & Event Loop
// ============================================================================

#ifdef _WIN32

struct InteractiveState {
    LivingBladeSim* sim = nullptr;
    std::unique_ptr<BellPitSim> bell;
    std::unique_ptr<CrucibleSandbox> cruc;
    BenchRenderer* renderer = nullptr;
    bool enable_validation = false;

    WorkshopUiState uis{};
    UiContext ui{};
    OrbitCamera cam{};
    float last_blade_x = 0.0f;
    bool rmb_down = false;
    bool lmb_down = false;
    bool lmb_pressed = false;
    bool lmb_released = false;
    bool dragging_anvil_billet = false;
    int last_mx = 0;
    int last_my = 0;
    int cur_mx = -1000;
    int cur_my = -1000;

    std::mutex status_mtx_;
    std::string status_msg;
    float status_timer = 0.0f;

    // Background microphone capture thread (ZERO Win32 freeze when pressing R!)
    std::atomic<bool> mic_busy{false};
    std::thread mic_thread;
    bool running = true;

    ~InteractiveState() {
        if (mic_thread.joinable()) mic_thread.join();
    }

    BellPitSim* ensureBell() {
        if (!bell && sim) {
            bell = std::make_unique<BellPitSim>(sim->audioEngine(), /*sync_init=*/false);
        }
        return bell.get();
    }

    CrucibleSandbox* ensureCrucible() {
        if (!cruc && sim) {
            cruc = std::make_unique<CrucibleSandbox>(&sim->rhiContext(), sim->audioEngine(),
                                                     enable_validation, /*sync_init=*/false, &sim->rhiMutex());
        }
        return cruc.get();
    }

    void setStatus(std::string msg, float secs = 5.5f) {
        std::lock_guard<std::mutex> lk(status_mtx_);
        status_msg = std::move(msg);
        status_timer = secs;
    }

    void triggerAsyncMicMatch() {
        if (mic_busy.load() || !sim) return;
        if (mic_thread.joinable()) mic_thread.join();
        const ActiveBench target_b = uis.active_bench;
        engine::fem3d::ModalResult fem_snap{};
        const char* label = "Bench 1 (Living Blade)";
        if (target_b == ActiveBench::LivingBlade) {
            fem_snap = sim->modalResultCopy();
        } else if (target_b == ActiveBench::BellPit) {
            label = "Bench 2 (3D Bell Pit)";
            if (auto* b = ensureBell()) fem_snap = b->modalResultCopy();
        } else {
            label = "Bench 3 (Live 3D Crucible)";
            if (auto* c = ensureCrucible()) fem_snap = buildCrucibleModalResultForPhysical(*c);
        }

        mic_busy.store(true);
        setStatus("LISTENING 2.0S ON MICROPHONE...", 3.0f);
        mic_thread = std::thread([this, target_b, label, fem_snap = std::move(fem_snap)]() mutable {
            using namespace engine::physical;
            AudioBuffer mic_buf{};
            std::string mic_err;
            std::printf("[physical] Capturing 2.0 s live microphone audio (async)...\n");
            if (!captureMicWav(2.0f, engine::audio::kDefaultSampleRate, mic_buf, &mic_err)) {
                std::printf("[physical] Live mic capture unavailable (no-op): %s\n", mic_err.c_str());
                setStatus("MIC UNAVAILABLE (NO-OP)", 4.0f);
            } else {
                StrikeAnalysisOptions aopts{};
                aopts.fft_size = 65536u;
                aopts.max_peaks = 24u;
                aopts.min_freq_hz = 60.0;
                aopts.max_freq_hz = (target_b == ActiveBench::Crucible) ? 18000.0 : 8000.0;
                aopts.min_snr_db = 14.0;
                const StrikeAnalysis ana = analyzeStrikeAudio(mic_buf, aopts);
                if (!ana.ok) {
                    setStatus("MIC MATCH: NO STRIKE PEAKS DETECTED", 5.0f);
                } else {
                    ModalMatchOptions mopts{};
                    mopts.degenerate_merge_cents = 3.0;
                    mopts.match_window_cents = 220.0;
                    mopts.doublet_min_cents = 6.0;
                    mopts.doublet_max_cents = 260.0;
                    const ModalMatchReport rep = compareRecordedToFemModes(ana, fem_snap, mopts);
                    printAcousticMatchReport(label, "live-mic-2.0s", ana, rep);
                    char buf[160]{};
                    if (!rep.ok) {
                        std::snprintf(buf, sizeof(buf), "MATCH: 0/%u MODES (%zu PEAKS)", rep.fem_lines_total, ana.peaks.size());
                    } else if (rep.crack_detected) {
                        std::snprintf(buf, sizeof(buf), "MATCH %.0f/100 | CRACK %.1f CT (BEAT %.1f HZ)",
                                      rep.acoustic_match_score, rep.max_doublet_split_cents, rep.max_doublet_beat_hz);
                    } else {
                        std::snprintf(buf, sizeof(buf), "MATCH %.0f/100 | %u/%u MODES | MAX %.2f CT | INTACT",
                                      rep.acoustic_match_score, rep.fem_lines_matched, rep.fem_lines_total, rep.max_abs_cent_error);
                    }
                    setStatus(buf, 6.5f);
                }
            }
            mic_busy.store(false);
        });
    }

    void resetActiveBench() {
        if (uis.active_bench == ActiveBench::LivingBlade && sim) {
            sim->resetBlade(false);
            setStatus("BENCH 1 RESET", 2.5f);
        } else if (uis.active_bench == ActiveBench::BellPit) {
            if (auto* b = ensureBell()) {
                b->resetBellPit(false);
                setStatus("BENCH 2 RESET", 2.5f);
            }
        } else if (auto* c = ensureCrucible()) {
            c->resetSandbox(false);
            setStatus("BENCH 3 RESET", 2.5f);
        }
    }

    void snapActiveCam(int preset) {
        uis.active_cam_preset = preset;
        if (uis.active_bench == ActiveBench::LivingBlade) {
            cam.snapPreset(preset);
        } else if (uis.active_bench == ActiveBench::BellPit) {
            cam.snapBellPreset(preset);
        } else {
            snapCruciblePreset(cam, preset);
        }
    }

    void switchBench(ActiveBench b) {
        if (uis.active_bench == b) return;
        uis.active_bench = b;
        uis.tool = ToolMode::Inspect;
        if (b == ActiveBench::BellPit) {
            (void)ensureBell();
            uis.show_strickle_editor = true;
        } else if (b == ActiveBench::Crucible) {
            (void)ensureCrucible();
        }
        snapActiveCam(1);
    }

    void handle3DPointerAction(int mx, int my, uint32_t w, uint32_t h, bool is_click_press) {
        if (!sim || w == 0u || h == 0u) return;
        const float aspect = static_cast<float>(w) / static_cast<float>(h);
        const Mat4 inv_vp = Mat4::invert(cam.viewProj(aspect));
        const float ndc_x = (2.0f * static_cast<float>(mx) / static_cast<float>(w)) - 1.0f;
        const float ndc_y = (2.0f * static_cast<float>(my) / static_cast<float>(h)) - 1.0f;
        const Vec4 p_near = inv_vp.mulVec({ndc_x, ndc_y, 0.0f, 1.0f});
        const Vec4 p_far  = inv_vp.mulVec({ndc_x, ndc_y, 1.0f, 1.0f});
        const Vec3 ro = {p_near.x / p_near.w, p_near.y / p_near.w, p_near.z / p_near.w};
        const Vec3 rf = {p_far.x / p_far.w, p_far.y / p_far.w, p_far.z / p_far.w};
        const Vec3 rd = norm3(rf - ro);

        if (uis.active_bench == ActiveBench::LivingBlade) {
            Vec3 hit_local{};
            if (sim->raycastBlade(ro, rd, hit_local)) {
                last_blade_x = hit_local.x;
                if (uis.tool == ToolMode::ClayBrush && lmb_down) {
                    sim->paintClayAtLocal(hit_local, 0.016f, uis.mirror_clay, (GetKeyState(VK_SHIFT) & 0x8000) != 0);
                } else if (is_click_press && uis.tool == ToolMode::ForgeHammer) {
                    sim->forgeHammerAt(hit_local.x, false);
                } else if (is_click_press && sim->station() == BladeStation::Anvil && sim->maxTempK() > 900.0 &&
                           uis.tool != ToolMode::Inspect) {
                    sim->forgeHammerAt(hit_local.x, false);
                } else if (is_click_press && (uis.tool == ToolMode::Strike || uis.tool == ToolMode::Inspect)) {
                    if (sim->station() == BladeStation::Anvil && (GetKeyState(VK_SHIFT) & 0x8000) != 0) {
                        dragging_anvil_billet = true;
                    } else if (sim->station() == BladeStation::Anvil && sim->maxTempK() > 950.0) {
                        sim->forgeHammerAt(hit_local.x, false);
                    } else {
                        sim->strikeBlade(hit_local, {0.0f, 0.0f, 1.0f});
                    }
                }
            }
        } else if (uis.active_bench == ActiveBench::BellPit) {
            if (auto* b = ensureBell()) {
                float hit_theta = 0.0f;
                float hit_z = 0.5f;
                if (b->raycastBell(ro, rd, hit_theta, hit_z) && is_click_press) {
                    if (uis.tool == ToolMode::VentPunch || (b->showCope() && b->copeLift() < 0.2f && hit_z > 0.58f)) {
                        b->punchVent(hit_theta);
                        setStatus("BORED 3D LUFTPFEIFE AIR VENT", 2.5f);
                    } else {
                        b->strikeBell(static_cast<double>(hit_theta));
                    }
                }
            }
        } else if (auto* c = ensureCrucible()) {
            if (is_click_press && c->raycastIngot(ro, rd)) {
                c->strikeIngot(false);
            }
        }
    }

    void applyUiEvents(const WorkshopUiEvents& ev) {
        if (ev.switch_bench) switchBench(ev.target_bench);
        if (ev.cam_preset_clicked > 0) snapActiveCam(ev.cam_preset_clicked);
        if (ev.toggle_cutaway) {
            uis.cutaway_active = !uis.cutaway_active;
            uis.tool = uis.cutaway_active ? ToolMode::Cutaway : ToolMode::Inspect;
        }
        if (ev.toggle_loupe) {
            uis.loupe_mode = (uis.loupe_mode > 0) ? 0 : 3;
        }
        if (ev.export_clicked && sim) {
            std::string toast;
            BellPitSim* b = (uis.active_bench == ActiveBench::BellPit) ? ensureBell() : bell.get();
            CrucibleSandbox* c = (uis.active_bench == ActiveBench::Crucible) ? ensureCrucible() : cruc.get();
            if (uis.active_bench == ActiveBench::LivingBlade || (uis.active_bench == ActiveBench::BellPit && b) ||
                (uis.active_bench == ActiveBench::Crucible && c)) {
                // Safe null-free call using active bench
                if (uis.active_bench == ActiveBench::LivingBlade) {
                    BellPitSim* dummy_b = ensureBell();
                    CrucibleSandbox* dummy_c = ensureCrucible();
                    exportActiveBenchToPhysical(ActiveBench::LivingBlade, *sim, *dummy_b, *dummy_c, toast);
                } else if (uis.active_bench == ActiveBench::BellPit && b) {
                    CrucibleSandbox* dummy_c = ensureCrucible();
                    exportActiveBenchToPhysical(ActiveBench::BellPit, *sim, *b, *dummy_c, toast);
                } else if (c) {
                    BellPitSim* dummy_b = ensureBell();
                    exportActiveBenchToPhysical(ActiveBench::Crucible, *sim, *dummy_b, *c, toast);
                }
                setStatus(std::move(toast), 6.0f);
            }
        }
        if (ev.mic_clicked) triggerAsyncMicMatch();
        if (ev.reset_clicked) resetActiveBench();

        if (sim && uis.active_bench == ActiveBench::LivingBlade) {
            if (ev.b1_heat)       { sim->setStation(BladeStation::Hearth); setStatus("HEATING BILLET IN HEARTH COALS", 2.5f); }
            if (ev.b1_roll_flat)  { sim->setStation(BladeStation::Anvil); sim->setBilletRollDeg(0.0f); setStatus("BILLET FLAT 0 DEG (THINS Z & DRAWS LENGTH)", 2.8f); }
            if (ev.b1_roll_bevel) { sim->setStation(BladeStation::Anvil); sim->setBilletRollDeg(20.0f); setStatus("BILLET BEVEL 20 DEG (TAPERS CUTTING EDGE)", 2.8f); }
            if (ev.b1_roll_edge)  { sim->setStation(BladeStation::Anvil); sim->setBilletRollDeg(90.0f); setStatus("BILLET EDGE-UP 90 DEG (NARROWS & STRAIGHTENS)", 2.8f); }
            if (ev.b1_flip180)    { sim->setStation(BladeStation::Anvil); sim->flipBillet180(); setStatus("FLIPPED BILLET 180 DEG", 2.0f); }
            if (ev.b1_hammer)     { uis.tool = ToolMode::ForgeHammer; sim->forgeHammerAt(-sim->billetAnvilX(), false); }
            if (ev.b1_clay)       { sim->setStation(BladeStation::Anvil); sim->paintClaySpine(0.0115); uis.tool = ToolMode::ClayBrush; setStatus("APPLIED HAMON SPINE CLAY (DRAG TO PAINT MORE)", 3.2f); }
            if (ev.b1_quench)     { sim->setStation(BladeStation::Quench); setStatus("QUENCHING BLADE (LEIDENFROST BOILING + SORI)", 3.0f); }
            if (ev.b1_water)      { sim->setMedium(QuenchMedium::Water); }
            if (ev.b1_oil)        { sim->setMedium(QuenchMedium::Oil); }
            if (ev.b1_temper)     { sim->setStation(BladeStation::Temper); setStatus("TEMPERING OVER EMBERS (~530K OXIDE COLORS)", 3.0f); }
            if (ev.b1_strike)     { sim->setStation(BladeStation::Anvil); uis.tool = ToolMode::Strike; sim->strikeBlade(); }
        } else if (uis.active_bench == ActiveBench::BellPit) {
            if (auto* b = ensureBell()) {
                if (ev.b2_shape_mould) { b->enterStage(BellStage::Moulding); uis.show_strickle_editor = true; setStatus("STEP 1: DRAG STRICKLE HANDLES TO SHAPE YOUR BELL MOULD", 4.0f); }
                if (ev.b2_add_vent)    { uis.tool = ToolMode::VentPunch; b->punchVent(); setStatus("STEP 2: BORED 3D LUFTPFEIFE AIR VENT!", 2.5f); }
                if (ev.b2_pour)        { uis.cutaway_active = true; b->startPour(); setStatus("STEP 3: POURING 1150 C MOLTEN BRONZE INTO MOULD!", 4.0f); }
                if (ev.b2_break_mould) { b->breakClayMould(); setStatus("STEP 4: HOISTING & BREAKING CLAY COPE!", 3.5f); }
                if (ev.b2_strike)      { b->enterStage(BellStage::RingTune); b->strikeBell(0.3927); setStatus("STEP 5: RINGING YOUR CUSTOM-CAST 3D BELL!", 3.0f); }
                if (ev.b2_crack)       { b->toggleCrack(false); }
                if (ev.b2_prev_comm)   { b->prevCommission(); }
                if (ev.b2_next_comm)   { b->nextCommission(); }
                if (ev.b2_strickle_preset >= 0) {
                    b->applyStricklePreset(ev.b2_strickle_preset, false);
                    setStatus("LOADED BELL STRICKLE PROFILE PRESET", 2.5f);
                }
            }
        } else if (uis.active_bench == ActiveBench::Crucible) {
            if (auto* c = ensureCrucible()) {
                if (ev.b3_select_alloy >= 0) c->selectAlloy(static_cast<CrucibleAlloy>(ev.b3_select_alloy), false);
                if (ev.b3_pour)     { c->pourMolten(false); setStatus("POURING MOLTEN ALLOY INTO 3D CRUCIBLE", 3.0f); }
                if (ev.b3_freeze)   { c->quenchSolidify(false); setStatus("QUENCHING & EXTRACTING 3D QM6 MODES", 3.0f); }
                if (ev.b3_fracture) { c->impactCrack(false); }
                if (ev.b3_ring)     { c->strikeIngot(false); }
            }
        }
    }
};

LRESULT CALLBACK benchWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* st = reinterpret_cast<InteractiveState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
    case WM_CLOSE:
    case WM_DESTROY:
        if (st) st->running = false;
        PostQuitMessage(0);
        return 0;
    case WM_DPICHANGED: {
        const auto* rc = reinterpret_cast<const RECT*>(lp);
        if (rc) {
            SetWindowPos(hwnd, nullptr, rc->left, rc->top,
                         rc->right - rc->left, rc->bottom - rc->top,
                         SWP_NOZORDER | SWP_NOACTIVATE);
        }
        return 0;
    }
    case WM_SIZE:
        if (st && st->renderer) {
            st->renderer->resize(LOWORD(lp), HIWORD(lp));
        }
        return 0;
    case WM_RBUTTONDOWN:
        if (st) {
            st->rmb_down = true;
            st->last_mx = GET_X_LPARAM(lp);
            st->last_my = GET_Y_LPARAM(lp);
            SetCapture(hwnd);
        }
        return 0;
    case WM_RBUTTONUP:
        if (st) { st->rmb_down = false; ReleaseCapture(); }
        return 0;
    case WM_LBUTTONDOWN:
        if (st) {
            st->lmb_down = true;
            st->lmb_pressed = true;
            st->cur_mx = GET_X_LPARAM(lp);
            st->cur_my = GET_Y_LPARAM(lp);
            st->last_mx = st->cur_mx;
            st->last_my = st->cur_my;
            SetCapture(hwnd);
        }
        return 0;
    case WM_LBUTTONUP:
        if (st) {
            st->lmb_down = false;
            st->lmb_released = true;
            st->dragging_anvil_billet = false;
            ReleaseCapture();
        }
        return 0;
    case WM_MOUSEMOVE:
        if (st) {
            const int mx = GET_X_LPARAM(lp);
            const int my = GET_Y_LPARAM(lp);
            const int dx = mx - st->last_mx;
            const int dy = my - st->last_my;
            st->cur_mx = mx;
            st->cur_my = my;
            st->last_mx = mx;
            st->last_my = my;
            if (st->rmb_down) {
                st->cam.yaw -= static_cast<float>(dx) * 0.0065f;
                st->cam.pitch = std::clamp(st->cam.pitch + static_cast<float>(dy) * 0.0065f, 0.06f, 1.48f);
            } else if (st->dragging_anvil_billet && st->lmb_down && st->sim) {
                st->sim->slideBilletAnvilX(static_cast<float>(dx) * 0.00055f);
            } else if (st->lmb_down && st->uis.tool == ToolMode::Cutaway && !st->ui.wantsMouse()) {
                st->uis.slice_t = std::clamp(st->uis.slice_t + static_cast<float>(dx) * 0.0025f, 0.05f, 0.95f);
            } else if (st->renderer && !st->ui.wantsMouse()) {
                st->handle3DPointerAction(mx, my, st->renderer->width(), st->renderer->height(), false);
            }
        }
        return 0;
    case WM_MOUSEWHEEL:
        if (st) {
            const int delta = GET_WHEEL_DELTA_WPARAM(wp);
            const float factor = (delta > 0) ? 0.90f : 1.11f;
            st->cam.distance = std::clamp(st->cam.distance * factor, 0.16f, 1.45f);
        }
        return 0;
    case WM_KEYDOWN:
        if (st && st->sim) {
            if (wp == VK_ESCAPE) { st->running = false; PostQuitMessage(0); return 0; }
            if (wp == VK_F1)     { st->switchBench(ActiveBench::LivingBlade); return 0; }
            if (wp == VK_F2)     { st->switchBench(ActiveBench::BellPit); return 0; }
            if (wp == VK_F3)     { st->switchBench(ActiveBench::Crucible); return 0; }
            if (wp == VK_TAB)    { st->uis.loupe_mode = (st->uis.loupe_mode + 1) % 4; return 0; }
            if (wp == 'C') {
                st->uis.cutaway_active = !st->uis.cutaway_active;
                st->uis.tool = st->uis.cutaway_active ? ToolMode::Cutaway : ToolMode::Inspect;
                return 0;
            }
            if (wp == VK_OEM_COMMA)  { st->uis.slice_t = std::clamp(st->uis.slice_t - 0.04f, 0.05f, 0.95f); return 0; }
            if (wp == VK_OEM_PERIOD) { st->uis.slice_t = std::clamp(st->uis.slice_t + 0.04f, 0.05f, 0.95f); return 0; }
            if (wp == VK_BACK)       { st->resetActiveBench(); return 0; }
            if (wp == 'X') {
                WorkshopUiEvents ev{}; ev.export_clicked = true;
                st->applyUiEvents(ev);
                return 0;
            }
            if (wp == 'R') {
                if ((GetKeyState(VK_SHIFT) & 0x8000) != 0) {
                    st->resetActiveBench();
                } else {
                    st->triggerAsyncMicMatch();
                }
                return 0;
            }

            if (st->uis.active_bench == ActiveBench::LivingBlade) {
                switch (wp) {
                case '1': st->snapActiveCam(1); break;
                case '2': st->snapActiveCam(2); break;
                case '3': st->snapActiveCam(3); break;
                case 'H': st->sim->setStation(BladeStation::Hearth); break;
                case 'A':
                    if (st->sim->station() != BladeStation::Anvil) st->sim->setStation(BladeStation::Anvil);
                    else st->sim->slideBilletAnvilX(-0.015f);
                    break;
                case 'D':
                    st->sim->setStation(BladeStation::Anvil);
                    st->sim->slideBilletAnvilX(+0.015f);
                    break;
                case 'E':
                    st->sim->setStation(BladeStation::Anvil);
                    st->sim->cycleBilletRoll();
                    st->setStatus(std::string("BILLET ORIENTATION: ") + st->sim->billetRollLabel(), 2.2f);
                    break;
                case 'Z':
                    st->sim->setStation(BladeStation::Anvil);
                    st->sim->flipBillet180();
                    st->setStatus("FLIPPED BILLET 180 DEG", 2.0f);
                    break;
                case 'Q': st->sim->setStation(BladeStation::Quench); break;
                case 'T': st->sim->setStation(BladeStation::Temper); break;
                case 'W': st->sim->setMedium(QuenchMedium::Water); break;
                case 'O': st->sim->setMedium(QuenchMedium::Oil); break;
                case 'F':
                    st->uis.tool = ToolMode::ForgeHammer;
                    st->sim->forgeHammerAt(-st->sim->billetAnvilX(), false);
                    break;
                case 'B':
                    st->sim->setStation(BladeStation::Anvil);
                    st->uis.tool = (st->uis.tool == ToolMode::ClayBrush) ? ToolMode::Inspect : ToolMode::ClayBrush;
                    break;
                case 'P': st->sim->paintClaySpine(0.0115); break;
                case 'M': st->uis.mirror_clay = !st->uis.mirror_clay; break;
                case VK_SPACE:
                    st->sim->setStation(BladeStation::Anvil);
                    st->sim->strikeBlade();
                    break;
                case VK_OEM_4: st->sim->setSimSpeed(st->sim->simSpeed() * 0.5f); break;
                case VK_OEM_6: st->sim->setSimSpeed(st->sim->simSpeed() * 2.0f); break;
                default: break;
                }
            } else if (st->uis.active_bench == ActiveBench::BellPit) {
                if (auto* b = st->ensureBell()) {
                    switch (wp) {
                    case '1': st->snapActiveCam(1); break;
                    case '2': st->snapActiveCam(2); break;
                    case '3': st->snapActiveCam(3); break;
                    case 'N': b->nextCommission(); break;
                    case 'P': b->prevCommission(); break;
                    case 'V': st->uis.tool = ToolMode::VentPunch; b->punchVent(); break;
                    case 'G':
                    case 'H':
                    case 'Q': st->uis.cutaway_active = true; b->startPour(); break;
                    case 'K': b->toggleCrack(false); break;
                    case 'U': b->toggleCope(); break;
                    case VK_OEM_MINUS:
                    case VK_SUBTRACT:
                    case VK_OEM_4: b->adjustTinPct(-1.0); break;
                    case VK_OEM_PLUS:
                    case VK_ADD:
                    case VK_OEM_6: b->adjustTinPct(+1.0); break;
                    case VK_SPACE: b->enterStage(BellStage::RingTune); b->strikeBell(0.3927); break;
                    default: break;
                    }
                }
            } else if (auto* c = st->ensureCrucible()) {
                switch (wp) {
                case '1': c->selectAlloy(CrucibleAlloy::FeC, false); break;
                case '2': c->selectAlloy(CrucibleAlloy::CuSn, false); break;
                case '3': c->selectAlloy(CrucibleAlloy::FeTi, false); break;
                case 'A': c->cycleAlloy(false); break;
                case 'G': c->pourMolten(false); break;
                case 'Q': c->quenchSolidify(false); break;
                case 'K': c->impactCrack(false); break;
                case VK_SPACE: c->strikeIngot(false); break;
                default: break;
                }
            }
        }
        return 0;
    default:
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
}

void enablePerMonitorDpiAwareness() {
    HMODULE user32 = GetModuleHandleW(L"user32.dll");
    if (!user32) return;
    using SetDpiCtxFn = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
    auto fn = reinterpret_cast<SetDpiCtxFn>(GetProcAddress(user32, "SetProcessDpiAwarenessContext"));
    if (fn) fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
}

int runInteractiveApp(bool enable_validation) {
    enablePerMonitorDpiAwareness();
    HINSTANCE hinst = GetModuleHandleW(nullptr);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(WNDCLASSEXW);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = benchWndProc;
    wc.hInstance = hinst;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.lpszClassName = L"LivingBlade3DWndClass";
    RegisterClassExW(&wc);

    RECT wr{0, 0, 1280, 720};
    AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName, L"Unified Tri-Bench 3D Workshop — [F1] Forge & Quench | [F2] Shape & Cast Bell | [F3] Live 3D Crucible",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
        wr.right - wr.left, wr.bottom - wr.top,
        nullptr, nullptr, hinst, nullptr);
    if (!hwnd) throw std::runtime_error("Failed to create Win32 window");

    // Instant startup: async init for Bench 1, lazy-init Bench 2 & Bench 3 on first visit!
    LivingBladeSim sim(enable_validation, true, /*sync_init=*/false);
    BenchRenderer renderer(false, enable_validation, 1280u, 720u, hwnd, hinst);

    InteractiveState st{};
    st.sim = &sim;
    st.renderer = &renderer;
    st.enable_validation = enable_validation;
    st.cam.snapPreset(1);
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&st));
    ShowWindow(hwnd, SW_SHOW);

    // Pre-allocated dynamic vertex buffers (zero per-frame heap reallocations!)
    std::vector<SurfaceVertex> surf_verts;
    std::vector<SurfaceVertex> cap_verts;
    std::vector<FxVertex> fx_verts;
    std::vector<HudVertex> hud_verts;
    surf_verts.reserve(65536u);
    cap_verts.reserve(8192u);
    fx_verts.reserve(8192u);
    hud_verts.reserve(32768u);

    engine::SurfaceMeshCpu cruc_mirror_mesh{};

    auto prev_t = std::chrono::steady_clock::now();
    float elapsed_s = 0.0f;

    while (st.running) {
        st.lmb_pressed = false;
        st.lmb_released = false;

        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) st.running = false;
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!st.running) break;

        const auto now_t = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now_t - prev_t).count();
        prev_t = now_t;
        elapsed_s += static_cast<float>(std::min(dt, 0.05));

        surf_verts.clear();
        cap_verts.clear();
        fx_verts.clear();
        hud_verts.clear();

        // 1. Evaluate Mouse-First 2D Workshop UI FIRST so UI clicks/drags never leak into 3D scene!
        st.ui.beginFrame(static_cast<float>(st.cur_mx), static_cast<float>(st.cur_my),
                         st.lmb_down, st.lmb_pressed, st.lmb_released);
        const WorkshopUiEvents ui_ev = buildWorkshopUi(
            hud_verts, st.ui, renderer.width(), renderer.height(), st.uis,
            st.sim, st.bell.get(), st.cruc.get(), renderer.lastGpuMs());
        st.applyUiEvents(ui_ev);

        // If user clicked outside UI, route cleanly to 3D raycast interaction!
        if (st.lmb_pressed && !st.ui.wantsMouse()) {
            st.handle3DPointerAction(st.cur_mx, st.cur_my, renderer.width(), renderer.height(), true);
        }

        // 2. Step active bench physics & build 3D meshes
        SceneUbo ubo{};
        LiveGpuMeshDraw gpu_draw{};
        const LiveGpuMeshDraw* gpu_draw_ptr = nullptr;
        if (st.uis.active_bench == ActiveBench::LivingBlade) {
            sim.stepPhysics(dt, false);
            const float slice_x = sim.cutawayWorldX(st.uis.slice_t);
            buildWorkbenchDiorama(surf_verts, st.uis.cutaway_active, slice_x, sim.bladeWorldPos(),
                                  sim.hammerAnim(), sim.hammerLocalX(), sim.billetRollCurDeg(),
                                  static_cast<float>(sim.forgedLengthMm() * 1e-3), sim.lastAnvilSeatDy());
            sim.buildBladeRenderMeshes(surf_verts, cap_verts, st.uis.cutaway_active, st.uis.slice_t);
            buildQuenchFxGeometry(fx_verts, sim.fxParticles(), st.cam);

            ubo = buildSceneUbo(sim, st.cam, renderer.width(), renderer.height(),
                                elapsed_s, st.uis.cutaway_active, st.uis.slice_t, st.uis.loupe_mode, st.uis.tool);
        } else if (st.uis.active_bench == ActiveBench::BellPit) {
            auto* b = st.ensureBell();
            b->stepPhysics(dt);
            b->buildBellRenderMeshes(surf_verts, cap_verts, st.uis.cutaway_active, st.uis.slice_t);
            buildBellPitFxGeometry(fx_verts, b->fxParticles(), st.cam);

            ubo = buildBellSceneUbo(*b, st.cam, renderer.width(), renderer.height(),
                                    elapsed_s, st.uis.cutaway_active, st.uis.slice_t, st.uis.loupe_mode);
        } else {
            auto* c = st.ensureCrucible();
            c->stepFrame(dt);
            const float slice_x = c->cutawayWorldX(st.uis.slice_t);
            c->buildDioramaGeometry(surf_verts, st.uis.cutaway_active, slice_x);
            buildCrucibleFxGeometry(fx_verts, c->fxParticles(), st.cam);
            // Non-blocking O(1) swap when background GPU worker finishes a new Surface Nets mesh!
            if (c->consumeReadyMirrorMesh(cruc_mirror_mesh)) {
                renderer.uploadSurfaceMeshMirror(cruc_mirror_mesh);
            }
            gpu_draw = renderer.mirrorDrawHandles();
            gpu_draw_ptr = &gpu_draw;

            ubo = buildCrucibleSceneUbo(*c, st.cam, renderer.width(), renderer.height(),
                                        elapsed_s, st.uis.cutaway_active, st.uis.slice_t, st.uis.loupe_mode);
        }

        {
            std::lock_guard<std::mutex> lk(st.status_mtx_);
            if (st.status_timer > 0.0f) {
                st.status_timer = std::max(0.0f, st.status_timer - static_cast<float>(std::min(dt, 0.05)));
                pushHudStatusToast(hud_verts, renderer.width(), st.status_msg);
            }
        }

        renderer.renderFrame(ubo, surf_verts, cap_verts, fx_verts, hud_verts, nullptr, gpu_draw_ptr);
    }

    if (st.mic_thread.joinable()) st.mic_thread.join();
    if (st.cruc) st.cruc->stopWorkers();
    if (st.bell) st.bell->stopWorkers();
    sim.stopWorkers();
    sim.stopAudio();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, hinst);
    return 0;
}
#endif

} // namespace bench

int main(int argc, char** argv) {
    try {
        bool enable_validation = false;
        std::filesystem::path autoplay_shot;
        std::filesystem::path autoplay_bell_shot;
        std::filesystem::path autoplay_crucible_shot;
        std::filesystem::path match_wav;
        bench::ActiveBench match_bench = bench::ActiveBench::BellPit;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--validate") {
                enable_validation = true;
            } else if (arg.rfind("--autoplay-shot=", 0) == 0) {
                autoplay_shot = arg.substr(std::strlen("--autoplay-shot="));
            } else if (arg.rfind("--autoplay-bell-shot=", 0) == 0) {
                autoplay_bell_shot = arg.substr(std::strlen("--autoplay-bell-shot="));
            } else if (arg.rfind("--autoplay-crucible-shot=", 0) == 0) {
                autoplay_crucible_shot = arg.substr(std::strlen("--autoplay-crucible-shot="));
            } else if (arg.rfind("--match-wav=", 0) == 0) {
                match_wav = arg.substr(std::strlen("--match-wav="));
            } else if (arg.rfind("--bench=", 0) == 0) {
                const std::string b = arg.substr(std::strlen("--bench="));
                if (b == "blade" || b == "1") match_bench = bench::ActiveBench::LivingBlade;
                else if (b == "crucible" || b == "3") match_bench = bench::ActiveBench::Crucible;
                else match_bench = bench::ActiveBench::BellPit;
            } else if (arg == "--help" || arg == "-h") {
                std::printf("Usage: living_blade [--validate] [--autoplay-shot=<blade.bmp>] [--autoplay-bell-shot=<bell.bmp>] [--autoplay-crucible-shot=<crucible.bmp>] [--match-wav=<strike.wav> [--bench=bell|blade|crucible]]\n");
                return 0;
            }
        }

        if (!match_wav.empty()) {
            return bench::runMatchWavCli(match_wav, match_bench, enable_validation);
        }

        if (!autoplay_shot.empty() || !autoplay_bell_shot.empty() || !autoplay_crucible_shot.empty()) {
            int rc = 0;
            if (!autoplay_shot.empty()) {
                rc = bench::runAutoplayShot(autoplay_shot, enable_validation);
                if (rc != 0) return rc;
            }
            if (!autoplay_bell_shot.empty()) {
                rc = bench::runAutoplayBellShot(autoplay_bell_shot, enable_validation);
                if (rc != 0) return rc;
            }
            if (!autoplay_crucible_shot.empty()) {
                rc = bench::runAutoplayCrucibleShot(autoplay_crucible_shot, enable_validation);
                if (rc != 0) return rc;
            }
            return 0;
        }
#ifdef _WIN32
        return bench::runInteractiveApp(enable_validation);
#else
        return bench::runAutoplayShot("living_blade_shot.bmp", enable_validation);
#endif
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[bench] FATAL: %s\n", ex.what());
        return 1;
    }
}
