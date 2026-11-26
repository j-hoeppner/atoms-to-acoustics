#include "engine/physical_bridge.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmsystem.h>
#if defined(_MSC_VER)
#pragma comment(lib, "winmm.lib")
#endif
#endif

namespace engine::physical {

namespace {

constexpr double kPi    = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

// ============================================================================
// Little-Endian Binary Serialization Helpers (Strict-Aliasing Safe)
// ============================================================================

inline void writeLeU16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void writeLeU32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void writeLeF32(uint8_t* dst, float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(uint32_t));
    writeLeU32(dst, bits);
}

inline uint16_t readLeU16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(src[0]) |
                                 (static_cast<uint16_t>(src[1]) << 8u));
}

inline uint32_t readLeU32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

inline float readLeF32(const uint8_t* src) noexcept {
    const uint32_t bits = readLeU32(src);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

inline bool isFinite3(double x, double y, double z) noexcept {
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
}

struct TriMm {
    double v0[3];
    double v1[3];
    double v2[3];
};

StlExportReport writeTrianglesToBinaryStl(const std::vector<TriMm>& tris,
                                          const std::filesystem::path& path,
                                          const StlExportOptions& opts) {
    StlExportReport report{};

    if (tris.empty()) {
        report.error = "No triangles provided for STL export";
        return report;
    }

    // Compute raw bounding box for optional recentering / build-plate placement
    double raw_min[3] = {
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::max()
    };
    double raw_max[3] = {
        -std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max()
    };
    bool have_valid = false;
    for (const auto& t : tris) {
        const double* vs[3] = {t.v0, t.v1, t.v2};
        for (int k = 0; k < 3; ++k) {
            if (!isFinite3(vs[k][0], vs[k][1], vs[k][2])) continue;
            for (int c = 0; c < 3; ++c) {
                raw_min[c] = std::min(raw_min[c], vs[k][c]);
                raw_max[c] = std::max(raw_max[c], vs[k][c]);
            }
            have_valid = true;
        }
    }
    if (!have_valid) {
        report.error = "All input triangle coordinates are non-finite";
        return report;
    }

    double shift[3] = {0.0, 0.0, 0.0};
    if (opts.recenter_xy) {
        shift[0] = -0.5 * (raw_min[0] + raw_max[0]);
        shift[1] = -0.5 * (raw_min[1] + raw_max[1]);
    }
    if (opts.place_on_build_plate_z) {
        shift[2] = -raw_min[2];
    }

    std::vector<uint8_t> facet_bytes;
    facet_bytes.reserve(tris.size() * 50u);

    double bmin[3] = {
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::max()
    };
    double bmax[3] = {
        -std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max()
    };

    bool has_ref = false;
    double ref_v[3] = {0.0, 0.0, 0.0};
    double vol6_mm3 = 0.0;
    double area_mm2 = 0.0;
    uint32_t valid_tris = 0u;
    uint32_t skipped = 0u;

    for (const auto& t : tris) {
        if (!isFinite3(t.v0[0], t.v0[1], t.v0[2]) ||
            !isFinite3(t.v1[0], t.v1[1], t.v1[2]) ||
            !isFinite3(t.v2[0], t.v2[1], t.v2[2])) {
            ++skipped;
            continue;
        }

        const double p0[3] = {t.v0[0] + shift[0], t.v0[1] + shift[1], t.v0[2] + shift[2]};
        const double p1[3] = {t.v1[0] + shift[0], t.v1[1] + shift[1], t.v1[2] + shift[2]};
        const double p2[3] = {t.v2[0] + shift[0], t.v2[1] + shift[1], t.v2[2] + shift[2]};

        const double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const double cr[3] = {
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0]
        };
        const double cr_len = std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
        const double tri_area = 0.5 * cr_len;

        if (!(tri_area > 1.0e-9)) {
            ++skipped;
            if (opts.skip_degenerate) continue;
        }

        const double inv_len = (cr_len > 1.0e-18) ? (1.0 / cr_len) : 0.0;
        const float n_f[3] = {
            static_cast<float>(cr[0] * inv_len),
            static_cast<float>(cr[1] * inv_len),
            static_cast<float>(cr[2] * inv_len)
        };
        const float v0_f[3] = {static_cast<float>(p0[0]), static_cast<float>(p0[1]), static_cast<float>(p0[2])};
        const float v1_f[3] = {static_cast<float>(p1[0]), static_cast<float>(p1[1]), static_cast<float>(p1[2])};
        const float v2_f[3] = {static_cast<float>(p2[0]), static_cast<float>(p2[1]), static_cast<float>(p2[2])};

        const size_t base = facet_bytes.size();
        facet_bytes.resize(base + 50u);
        uint8_t* dst = facet_bytes.data() + base;
        writeLeF32(dst +  0, n_f[0]);
        writeLeF32(dst +  4, n_f[1]);
        writeLeF32(dst +  8, n_f[2]);
        writeLeF32(dst + 12, v0_f[0]);
        writeLeF32(dst + 16, v0_f[1]);
        writeLeF32(dst + 20, v0_f[2]);
        writeLeF32(dst + 24, v1_f[0]);
        writeLeF32(dst + 28, v1_f[1]);
        writeLeF32(dst + 32, v1_f[2]);
        writeLeF32(dst + 36, v2_f[0]);
        writeLeF32(dst + 40, v2_f[1]);
        writeLeF32(dst + 44, v2_f[2]);
        writeLeU16(dst + 48, 0u);

        for (int c = 0; c < 3; ++c) {
            bmin[c] = std::min({bmin[c], p0[c], p1[c], p2[c]});
            bmax[c] = std::max({bmax[c], p0[c], p1[c], p2[c]});
        }

        if (!has_ref) {
            ref_v[0] = p0[0];
            ref_v[1] = p0[1];
            ref_v[2] = p0[2];
            has_ref = true;
        }
        const double q0[3] = {p0[0] - ref_v[0], p0[1] - ref_v[1], p0[2] - ref_v[2]};
        const double q1[3] = {p1[0] - ref_v[0], p1[1] - ref_v[1], p1[2] - ref_v[2]};
        const double q2[3] = {p2[0] - ref_v[0], p2[1] - ref_v[1], p2[2] - ref_v[2]};
        const double q1x2[3] = {
            q1[1] * q2[2] - q1[2] * q2[1],
            q1[2] * q2[0] - q1[0] * q2[2],
            q1[0] * q2[1] - q1[1] * q2[0]
        };
        vol6_mm3 += q0[0] * q1x2[0] + q0[1] * q1x2[1] + q0[2] * q1x2[2];
        area_mm2 += tri_area;
        ++valid_tris;
    }

    if (valid_tris == 0u) {
        report.error = "No valid non-degenerate triangles to write to STL";
        report.skipped_degenerate = skipped;
        return report;
    }

    if (!path.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        report.error = "Failed to open STL output file for writing: " + path.string();
        return report;
    }

    // 80-byte binary STL header (must never begin with "solid")
    std::array<char, 80> header{};
    header.fill(' ');
    std::string desc = "ALCHEMIST3D-BIN-STL [mm] ";
    if (!opts.header_note.empty()) {
        desc += opts.header_note;
    } else {
        desc += "Watertight 3D Print / Lost-PLA Casting Mesh";
    }
    const size_t copy_len = std::min(desc.size(), header.size());
    for (size_t i = 0u; i < copy_len; ++i) {
        const unsigned char ch = static_cast<unsigned char>(desc[i]);
        header[i] = (ch >= 32u && ch <= 126u) ? static_cast<char>(ch) : ' ';
    }

    uint8_t count_buf[4]{};
    writeLeU32(count_buf, valid_tris);

    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    ofs.write(reinterpret_cast<const char*>(count_buf), 4);
    ofs.write(reinterpret_cast<const char*>(facet_bytes.data()),
              static_cast<std::streamsize>(facet_bytes.size()));

    if (!ofs.good()) {
        report.error = "I/O error while writing binary STL file: " + path.string();
        return report;
    }

    report.ok                 = true;
    report.triangle_count     = valid_tris;
    report.skipped_degenerate = skipped;
    report.bytes_written      = 84ull + static_cast<uint64_t>(valid_tris) * 50ull;
    for (int c = 0; c < 3; ++c) {
        report.bbox_min_mm[c] = bmin[c];
        report.bbox_max_mm[c] = bmax[c];
    }
    report.signed_volume_cm3 = (vol6_mm3 / 6.0) * 1.0e-3;
    report.surface_area_cm2  = area_mm2 * 1.0e-2;
    return report;
}

struct QuadKey {
    std::array<uint32_t, 4> v{};
    bool operator==(const QuadKey& o) const noexcept { return v == o.v; }
};

struct QuadKeyHash {
    size_t operator()(const QuadKey& k) const noexcept {
        uint64_t h = 14695981039346656037ull;
        for (uint32_t x : k.v) {
            h ^= static_cast<uint64_t>(x);
            h *= 1099511628211ull;
        }
        return static_cast<size_t>(h);
    }
};

// ============================================================================
// SVG Formatting Helpers
// ============================================================================

std::string xmlEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (char c : s) {
        switch (c) {
            case '&':  out += "&amp;";  break;
            case '<':  out += "&lt;";   break;
            case '>':  out += "&gt;";   break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

std::string fmtNum(double v, int prec = 2) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

void appendCalibrationBarSvg(std::ostringstream& svg, double x0, double y0) {
    // True 50.000 mm calibration bar (five 10 mm alternating blocks + 5 mm ticks)
    svg << "  <g id=\"calibration-ruler\">\n";
    svg << "    <rect x=\"" << fmtNum(x0, 3) << "\" y=\"" << fmtNum(y0, 3)
        << "\" width=\"50.000\" height=\"5.000\" fill=\"#ffffff\" stroke=\"#111111\" stroke-width=\"0.35\"/>\n";
    for (int i = 0; i < 5; ++i) {
        if ((i % 2) == 0) {
            svg << "    <rect x=\"" << fmtNum(x0 + 10.0 * i, 3) << "\" y=\"" << fmtNum(y0, 3)
                << "\" width=\"10.000\" height=\"5.000\" fill=\"#111111\"/>\n";
        }
    }
    for (int mm = 0; mm <= 50; mm += 5) {
        const double tx = x0 + static_cast<double>(mm);
        const double tick_h = (mm % 10 == 0) ? 3.5 : 2.0;
        svg << "    <line x1=\"" << fmtNum(tx, 3) << "\" y1=\"" << fmtNum(y0 + 5.0, 3)
            << "\" x2=\"" << fmtNum(tx, 3) << "\" y2=\"" << fmtNum(y0 + 5.0 + tick_h, 3)
            << "\" stroke=\"#111111\" stroke-width=\"0.3\"/>\n";
        if (mm % 10 == 0) {
            svg << "    <text x=\"" << fmtNum(tx, 3) << "\" y=\"" << fmtNum(y0 + 12.0, 3)
                << "\" font-family=\"monospace\" font-size=\"3.2\" text-anchor=\"middle\" fill=\"#111111\">"
                << mm << "</text>\n";
        }
    }
    svg << "    <text x=\"" << fmtNum(x0, 3) << "\" y=\"" << fmtNum(y0 - 2.2, 3)
        << "\" font-family=\"monospace\" font-size=\"3.4\" font-weight=\"bold\" fill=\"#111111\">"
        << "50 mm CALIBRATION BAR (VERIFY 1:1 PRINT SCALE)</text>\n";
    svg << "  </g>\n";
}

// ============================================================================
// Pure C++20 Signal Processing Helpers (Cooley-Tukey Radix-2 FFT & Envelope)
// ============================================================================

void fftRadix2(std::vector<double>& re, std::vector<double>& im) {
    const size_t n = re.size();
    for (size_t i = 1u, j = 0u; i < n; ++i) {
        size_t bit = n >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) {
            j ^= bit;
        }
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
            double w_re = 1.0;
            double w_im = 0.0;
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
                const double next_re = w_re * wlen_re - w_im * wlen_im;
                const double next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
        }
    }
}

uint32_t nearestPow2Clamped(uint32_t v, uint32_t lo, uint32_t hi) noexcept {
    const uint32_t c = std::clamp(v, lo, hi);
    uint32_t p = 1u;
    while (p < c && p < hi) {
        p <<= 1u;
    }
    return std::clamp(p, lo, hi);
}

double centsDiff(double f_ref, double f_val) noexcept {
    if (f_ref <= 0.0 || f_val <= 0.0) return 0.0;
    return 1200.0 * std::log2(f_val / f_ref);
}

double computeBroadbandT60(const std::vector<float>& samples,
                           double fs,
                           size_t start_idx) {
    const size_t win = std::max<size_t>(64u, static_cast<size_t>(0.025 * fs));
    if (samples.size() <= start_idx + 4u * win) return 0.0;

    std::vector<double> ts;
    std::vector<double> dbs;
    double peak_rms = 0.0;
    for (size_t pos = start_idx; pos + win <= samples.size(); pos += win) {
        double sum2 = 0.0;
        for (size_t k = 0u; k < win; ++k) {
            const double s = static_cast<double>(samples[pos + k]);
            sum2 += s * s;
        }
        const double rms = std::sqrt(sum2 / static_cast<double>(win));
        peak_rms = std::max(peak_rms, rms);
        if (rms > 1.0e-7) {
            ts.push_back((static_cast<double>(pos) + 0.5 * static_cast<double>(win)) / fs);
            dbs.push_back(20.0 * std::log10(rms));
        }
    }
    if (ts.size() < 4u) return 0.0;

    const double floor_db = 20.0 * std::log10(std::max(peak_rms, 1.0e-9)) - 35.0;
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    size_t cnt = 0u;
    for (size_t i = 0u; i < ts.size(); ++i) {
        if (dbs[i] < floor_db) break;
        sx += ts[i];
        sy += dbs[i];
        sxx += ts[i] * ts[i];
        sxy += ts[i] * dbs[i];
        ++cnt;
    }
    if (cnt < 4u) return 0.0;
    const double n = static_cast<double>(cnt);
    const double den = n * sxx - sx * sx;
    if (std::abs(den) < 1.0e-15) return 0.0;
    const double slope = (n * sxy - sx * sy) / den;
    if (slope >= -1.0e-4) return 999.0;
    return -60.0 / slope;
}

// Measure per-mode exponential decay rate sigma [1/s] using sliding Blackman-windowed
// complex quadrature demodulation at exact frequency `f_hz` (Hilbert-equivalent narrowband envelope).
bool estimateModeDamping(const std::vector<float>& samples,
                         double fs,
                         size_t ring_start_idx,
                         double f_hz,
                         double nearest_neighbor_hz,
                         double broadband_noise_rms,
                         double& out_t60_s,
                         double& out_q_inv,
                         double& out_r2) {
    out_t60_s = 0.0;
    out_q_inv = 0.0;
    out_r2    = 0.0;

    if (samples.size() <= ring_start_idx + 512u || f_hz <= 0.0 || fs <= 0.0) {
        return false;
    }

    const size_t avail = samples.size() - ring_start_idx;
    const double avail_s = static_cast<double>(avail) / fs;
    if (avail_s < 0.25) return false;

    auto tryWindow = [&](double win_s, double& sigma_out, double& r2_out, size_t& pts_out) -> bool {
        const size_t nw = static_cast<size_t>(std::llround(win_s * fs));
        if (nw < 128u || nw >= avail) return false;

        // Precompute Blackman window (mainlobe +-3/W, sidelobes < -58 dB)
        std::vector<double> win(nw, 0.0);
        double win_sum = 0.0;
        const double inv_nm1 = 1.0 / static_cast<double>(nw - 1u);
        for (size_t j = 0u; j < nw; ++j) {
            const double p = static_cast<double>(j) * inv_nm1;
            const double w = 0.42 - 0.50 * std::cos(kTwoPi * p) + 0.08 * std::cos(2.0 * kTwoPi * p);
            win[j] = w;
            win_sum += w;
        }
        const double scale = 2.0 / std::max(win_sum, 1.0e-12);

        // Narrowband noise floor in this Blackman window
        const double nb_noise = 1.32 * broadband_noise_rms / std::sqrt(static_cast<double>(nw));

        constexpr size_t kNumFrames = 36u;
        const size_t max_start = avail - nw;
        const size_t n_frames = std::min<size_t>(kNumFrames, max_start + 1u);
        if (n_frames < 5u) return false;

        std::vector<double> times(n_frames, 0.0);
        std::vector<double> envs(n_frames, 0.0);

        const double omega = kTwoPi * f_hz / fs;
        const double dc = std::cos(omega);
        const double ds = std::sin(omega);

        double peak_env = 0.0;
        for (size_t m = 0u; m < n_frames; ++m) {
            const size_t off = (n_frames > 1u)
                ? (ring_start_idx + (m * max_start) / (n_frames - 1u))
                : ring_start_idx;

            double sum_re = 0.0;
            double sum_im = 0.0;
            double c = 1.0;
            double s = 0.0;
            for (size_t j = 0u; j < nw; ++j) {
                const double xw = static_cast<double>(samples[off + j]) * win[j];
                sum_re += xw * c;
                sum_im -= xw * s;
                const double nc = c * dc - s * ds;
                const double ns = s * dc + c * ds;
                c = nc;
                s = ns;
                if ((j & 255u) == 255u) {
                    const double inv_r = 1.0 / std::hypot(c, s);
                    c *= inv_r;
                    s *= inv_r;
                }
            }

            const double amp = scale * std::hypot(sum_re, sum_im);
            times[m] = (static_cast<double>(off) + 0.5 * static_cast<double>(nw)) / fs;
            envs[m]  = amp;
            peak_env = std::max(peak_env, amp);
        }

        if (peak_env <= 1.0e-8) return false;

        // Keep contiguous clean decay region well above narrowband noise floor
        const double env_floor = std::max(8.0 * nb_noise, peak_env * 0.01);
        std::vector<double> fit_t;
        std::vector<double> fit_y;
        fit_t.reserve(n_frames);
        fit_y.reserve(n_frames);
        for (size_t m = 0u; m < n_frames; ++m) {
            if (envs[m] < env_floor) {
                if (fit_t.size() >= 5u) break;
                continue;
            }
            fit_t.push_back(times[m]);
            fit_y.push_back(std::log(envs[m]));
        }

        pts_out = fit_t.size();
        if (pts_out < 5u) return false;

        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        for (size_t i = 0u; i < pts_out; ++i) {
            sx  += fit_t[i];
            sy  += fit_y[i];
            sxx += fit_t[i] * fit_t[i];
            sxy += fit_t[i] * fit_y[i];
        }
        const double fn = static_cast<double>(pts_out);
        const double den = fn * sxx - sx * sx;
        if (std::abs(den) < 1.0e-15) return false;

        const double slope = (fn * sxy - sx * sy) / den;
        const double inter = (sy - slope * sx) / fn;
        const double mean_y = sy / fn;

        double ss_tot = 0.0;
        double ss_res = 0.0;
        for (size_t i = 0u; i < pts_out; ++i) {
            const double pred = inter + slope * fit_t[i];
            const double r = fit_y[i] - pred;
            const double d = fit_y[i] - mean_y;
            ss_res += r * r;
            ss_tot += d * d;
        }

        sigma_out = -slope;
        r2_out = (ss_tot > 1.0e-15) ? std::max(0.0, 1.0 - ss_res / ss_tot) : 0.0;
        return (sigma_out > 1.0e-6);
    };

    // Choose window wide enough to isolate from nearest neighbor peak (> 58 dB Blackman rejection)
    const double min_iso_win = (nearest_neighbor_hz > 1.0) ? (3.5 / nearest_neighbor_hz) : 0.35;
    double primary_win = std::clamp(min_iso_win, 0.20, 0.45);
    primary_win = std::min(primary_win, 0.35 * avail_s);

    double sigma = 0.0;
    double r2 = 0.0;
    size_t pts = 0u;
    bool ok = tryWindow(primary_win, sigma, r2, pts);

    // Fallback to shorter window for rapidly-decaying heavily-damped modes
    if (!ok || pts < 8u || r2 < 0.85) {
        const double fast_win = std::clamp(0.08, 0.04, 0.25 * avail_s);
        if (fast_win < primary_win * 0.8) {
            double s2 = 0.0, r2_2 = 0.0;
            size_t p2 = 0u;
            if (tryWindow(fast_win, s2, r2_2, p2) && (!ok || r2_2 > r2)) {
                sigma = s2;
                r2 = r2_2;
                pts = p2;
                ok = true;
            }
        }
    }

    if (!ok || sigma <= 1.0e-6) {
        return false;
    }

    out_t60_s = std::log(1000.0) / sigma;
    out_q_inv = sigma / (kPi * f_hz);
    out_r2    = r2;
    return (r2 > 0.80);
}

} // namespace

// ============================================================================
// 1A. Binary STL Exporters & Validator
// ============================================================================

StlExportReport exportSurfaceMeshToStl(const SurfaceMeshCpu& mesh,
                                       const std::filesystem::path& path,
                                       const StlExportOptions& opts) {
    StlExportReport report{};
    if (mesh.vertices.empty() || mesh.indices.size() < 3u) {
        report.error = "SurfaceMeshCpu has no geometry to export";
        return report;
    }
    if (!(opts.scale_to_mm > 0.0) || !std::isfinite(opts.scale_to_mm)) {
        report.error = "Invalid scale_to_mm for STL export";
        return report;
    }

    const size_t n_verts = mesh.vertices.size();
    const size_t n_tris  = mesh.indices.size() / 3u;
    std::vector<TriMm> tris;
    tris.reserve(n_tris);

    for (size_t t = 0u; t < n_tris; ++t) {
        const uint32_t i0 = mesh.indices[3u * t + 0u];
        const uint32_t i1 = mesh.indices[3u * t + 1u];
        const uint32_t i2 = mesh.indices[3u * t + 2u];
        if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts) {
            report.error = "SurfaceMeshCpu index out of vertex bounds";
            return report;
        }
        const auto& a = mesh.vertices[i0].pos;
        const auto& b = mesh.vertices[i1].pos;
        const auto& c = mesh.vertices[i2].pos;
        TriMm tri{};
        for (int k = 0; k < 3; ++k) {
            tri.v0[k] = static_cast<double>(a[k]) * opts.scale_to_mm;
            tri.v1[k] = static_cast<double>(b[k]) * opts.scale_to_mm;
            tri.v2[k] = static_cast<double>(c[k]) * opts.scale_to_mm;
        }
        tris.push_back(tri);
    }

    return writeTrianglesToBinaryStl(tris, path, opts);
}

StlExportReport exportSurfaceMeshToStl(const SurfaceNetsExtractor& extractor,
                                       const std::filesystem::path& path,
                                       const StlExportOptions& opts) {
    const SurfaceMeshCpu mesh = extractor.downloadMesh();
    return exportSurfaceMeshToStl(mesh, path, opts);
}

StlExportReport exportFemMeshToStl(const fem3d::HexMesh& mesh,
                                   const std::filesystem::path& path,
                                   const StlExportOptions& opts) {
    StlExportReport report{};
    if (mesh.nodes.empty() || mesh.elements.empty()) {
        report.error = "fem3d::HexMesh has no elements to export";
        return report;
    }
    if (!(opts.scale_to_mm > 0.0) || !std::isfinite(opts.scale_to_mm)) {
        report.error = "Invalid scale_to_mm for STL export";
        return report;
    }

    // Standard outward CCW quad faces for an 8-node right-handed hexahedron
    static constexpr uint8_t kHexFaces[6][4] = {
        {0, 3, 2, 1}, // -zeta (bottom)
        {4, 5, 6, 7}, // +zeta (top)
        {0, 1, 5, 4}, // -eta  (front)
        {3, 7, 6, 2}, // +eta  (back)
        {0, 4, 7, 3}, // -xi   (left)
        {1, 2, 6, 5}, // +xi   (right)
    };

    struct FaceRecord {
        uint32_t quad[4]{};
        fem3d::Vec3d elem_center{};
        uint32_t count = 0u;
    };

    std::unordered_map<QuadKey, FaceRecord, QuadKeyHash> face_map;
    face_map.reserve(mesh.elements.size() * 6u);

    const uint32_t num_nodes = mesh.numNodes();
    for (const auto& el : mesh.elements) {
        if (el.mat.damage > opts.fem_crack_damage_cut) {
            continue;
        }
        fem3d::Vec3d ec{0.0, 0.0, 0.0};
        for (int a = 0; a < 8; ++a) {
            if (el.nodes[a] >= num_nodes) {
                report.error = "fem3d::HexMesh element references out-of-range node";
                return report;
            }
            ec = ec + mesh.nodes[el.nodes[a]];
        }
        ec = ec * 0.125;

        for (int f = 0; f < 6; ++f) {
            const uint32_t q[4] = {
                el.nodes[kHexFaces[f][0]],
                el.nodes[kHexFaces[f][1]],
                el.nodes[kHexFaces[f][2]],
                el.nodes[kHexFaces[f][3]]
            };
            QuadKey key{{q[0], q[1], q[2], q[3]}};
            std::sort(key.v.begin(), key.v.end());
            auto& rec = face_map[key];
            if (rec.count == 0u) {
                for (int k = 0; k < 4; ++k) rec.quad[k] = q[k];
                rec.elem_center = ec;
            }
            ++rec.count;
        }
    }

    std::vector<TriMm> tris;
    tris.reserve(face_map.size() * 2u);

    auto dist2 = [](const fem3d::Vec3d& a, const fem3d::Vec3d& b) -> double {
        const double dx = a.x - b.x;
        const double dy = a.y - b.y;
        const double dz = a.z - b.z;
        return dx * dx + dy * dy + dz * dz;
    };

    for (const auto& [key, rec] : face_map) {
        if (rec.count != 1u) continue; // Interior shared face

        uint32_t q[4] = {rec.quad[0], rec.quad[1], rec.quad[2], rec.quad[3]};
        const fem3d::Vec3d p0 = mesh.nodes[q[0]];
        const fem3d::Vec3d p1 = mesh.nodes[q[1]];
        const fem3d::Vec3d p2 = mesh.nodes[q[2]];
        const fem3d::Vec3d p3 = mesh.nodes[q[3]];

        // Verify outward orientation relative to owning hex centroid
        const fem3d::Vec3d fc = (p0 + p1 + p2 + p3) * 0.25;
        const fem3d::Vec3d out_vec = fc - rec.elem_center;
        const fem3d::Vec3d e1 = p2 - p0;
        const fem3d::Vec3d e2 = p3 - p1;
        const double nx = e1.y * e2.z - e1.z * e2.y;
        const double ny = e1.z * e2.x - e1.x * e2.z;
        const double nz = e1.x * e2.y - e1.y * e2.x;
        if (nx * out_vec.x + ny * out_vec.y + nz * out_vec.z < 0.0) {
            std::swap(q[1], q[3]);
        }

        const fem3d::Vec3d v0 = mesh.nodes[q[0]] * opts.scale_to_mm;
        const fem3d::Vec3d v1 = mesh.nodes[q[1]] * opts.scale_to_mm;
        const fem3d::Vec3d v2 = mesh.nodes[q[2]] * opts.scale_to_mm;
        const fem3d::Vec3d v3 = mesh.nodes[q[3]] * opts.scale_to_mm;

        auto pushTri = [&](const fem3d::Vec3d& a, const fem3d::Vec3d& b, const fem3d::Vec3d& c) {
            TriMm t{};
            t.v0[0] = a.x; t.v0[1] = a.y; t.v0[2] = a.z;
            t.v1[0] = b.x; t.v1[1] = b.y; t.v1[2] = b.z;
            t.v2[0] = c.x; t.v2[1] = c.y; t.v2[2] = c.z;
            tris.push_back(t);
        };

        // Split along shorter diagonal for well-shaped facets
        if (dist2(v0, v2) <= dist2(v1, v3)) {
            pushTri(v0, v1, v2);
            pushTri(v0, v2, v3);
        } else {
            pushTri(v0, v1, v3);
            pushTri(v1, v2, v3);
        }
    }

    return writeTrianglesToBinaryStl(tris, path, opts);
}

StlValidationReport readAndValidateBinaryStl(const std::filesystem::path& path) {
    StlValidationReport rep{};

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        rep.error = "Failed to open STL file for reading: " + path.string();
        return rep;
    }

    const std::streamoff sz = ifs.tellg();
    if (sz < 84) {
        rep.file_size_bytes = (sz > 0) ? static_cast<uint64_t>(sz) : 0ull;
        rep.error = "STL file too small (< 84 bytes)";
        return rep;
    }
    rep.file_size_bytes = static_cast<uint64_t>(sz);
    ifs.seekg(0, std::ios::beg);

    uint8_t hdr[84]{};
    ifs.read(reinterpret_cast<char*>(hdr), 84);
    if (!ifs.good()) {
        rep.error = "Failed to read 84-byte STL header";
        return rep;
    }

    std::string htext(reinterpret_cast<const char*>(hdr), 80u);
    while (!htext.empty() && (htext.back() == '\0' || htext.back() == ' ')) {
        htext.pop_back();
    }
    rep.header_text = htext;

    rep.triangle_count      = readLeU32(hdr + 80);
    rep.expected_size_bytes = 84ull + static_cast<uint64_t>(rep.triangle_count) * 50ull;
    rep.exact_byte_size     = (rep.file_size_bytes == rep.expected_size_bytes);

    if (!rep.exact_byte_size) {
        rep.error = "Binary STL byte size mismatch (expected 84 + 50*N_tri)";
        return rep;
    }
    if (rep.triangle_count == 0u) {
        rep.error = "Binary STL contains 0 triangles";
        return rep;
    }

    double bmin[3] = {
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::max()
    };
    double bmax[3] = {
        -std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max()
    };

    bool has_ref = false;
    double ref_v[3] = {0.0, 0.0, 0.0};
    double vol6_mm3 = 0.0;
    double area_mm2 = 0.0;

    constexpr uint32_t kChunkTris = 4096u;
    std::vector<uint8_t> buf(static_cast<size_t>(kChunkTris) * 50u);

    uint32_t remaining = rep.triangle_count;
    while (remaining > 0u) {
        const uint32_t batch = std::min(remaining, kChunkTris);
        const std::streamsize bytes = static_cast<std::streamsize>(static_cast<size_t>(batch) * 50u);
        ifs.read(reinterpret_cast<char*>(buf.data()), bytes);
        if (!ifs.good()) {
            rep.error = "Unexpected EOF while reading binary STL facets";
            return rep;
        }

        for (uint32_t i = 0u; i < batch; ++i) {
            const uint8_t* p = buf.data() + static_cast<size_t>(i) * 50u;
            const double n[3]  = {readLeF32(p +  0), readLeF32(p +  4), readLeF32(p +  8)};
            const double v0[3] = {readLeF32(p + 12), readLeF32(p + 16), readLeF32(p + 20)};
            const double v1[3] = {readLeF32(p + 24), readLeF32(p + 28), readLeF32(p + 32)};
            const double v2[3] = {readLeF32(p + 36), readLeF32(p + 40), readLeF32(p + 44)};

            if (!isFinite3(n[0], n[1], n[2]) ||
                !isFinite3(v0[0], v0[1], v0[2]) ||
                !isFinite3(v1[0], v1[1], v1[2]) ||
                !isFinite3(v2[0], v2[1], v2[2])) {
                ++rep.nan_or_inf_count;
                continue;
            }

            for (int c = 0; c < 3; ++c) {
                bmin[c] = std::min({bmin[c], v0[c], v1[c], v2[c]});
                bmax[c] = std::max({bmax[c], v0[c], v1[c], v2[c]});
            }

            const double e1[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
            const double e2[3] = {v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};
            const double cr[3] = {
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0]
            };
            const double cr_len = std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
            const double tri_area = 0.5 * cr_len;
            if (!(tri_area > 1.0e-9)) {
                ++rep.degenerate_tri_count;
            } else {
                const double n_len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                const double dot_g = (n[0] * cr[0] + n[1] * cr[1] + n[2] * cr[2]) / cr_len;
                if (std::abs(n_len - 1.0) > 1.0e-2 || dot_g < 0.99) {
                    ++rep.bad_normal_count;
                }
            }
            area_mm2 += tri_area;

            if (!has_ref) {
                ref_v[0] = v0[0];
                ref_v[1] = v0[1];
                ref_v[2] = v0[2];
                has_ref = true;
            }
            const double q0[3] = {v0[0] - ref_v[0], v0[1] - ref_v[1], v0[2] - ref_v[2]};
            const double q1[3] = {v1[0] - ref_v[0], v1[1] - ref_v[1], v1[2] - ref_v[2]};
            const double q2[3] = {v2[0] - ref_v[0], v2[1] - ref_v[1], v2[2] - ref_v[2]};
            const double q1x2[3] = {
                q1[1] * q2[2] - q1[2] * q2[1],
                q1[2] * q2[0] - q1[0] * q2[2],
                q1[0] * q2[1] - q1[1] * q2[0]
            };
            vol6_mm3 += q0[0] * q1x2[0] + q0[1] * q1x2[1] + q0[2] * q1x2[2];
        }

        remaining -= batch;
    }

    for (int c = 0; c < 3; ++c) {
        rep.bbox_min_mm[c] = bmin[c];
        rep.bbox_max_mm[c] = bmax[c];
    }
    rep.signed_volume_cm3 = (vol6_mm3 / 6.0) * 1.0e-3;
    rep.surface_area_cm2  = area_mm2 * 1.0e-2;
    rep.ok = rep.exact_byte_size &&
             (rep.triangle_count > 0u) &&
             (rep.nan_or_inf_count == 0u) &&
             (rep.degenerate_tri_count == 0u) &&
             (rep.bad_normal_count == 0u);
    return rep;
}

// ============================================================================
// 1B. 1:1 Printable Craft Template SVG Exporters
// ============================================================================

SvgExportReport exportBellStrickleSvg(const BellStrickleSpec& spec,
                                      const std::filesystem::path& path) {
    SvgExportReport rep{};
    if (spec.stations.size() < 2u) {
        rep.error = "BellStrickleSpec requires at least 2 profile stations";
        return rep;
    }
    if (!(spec.scale_factor > 0.0) || !std::isfinite(spec.scale_factor)) {
        rep.error = "BellStrickleSpec scale_factor must be positive";
        return rep;
    }

    const double mm_scale = 1000.0 * spec.scale_factor;
    double r_max = 0.0;
    double z_min = std::numeric_limits<double>::max();
    double z_max = -std::numeric_limits<double>::max();
    double max_wall_mm = 0.0;
    size_t bow_idx = 0u;

    for (size_t i = 0u; i < spec.stations.size(); ++i) {
        const auto& s = spec.stations[i];
        const double ri = s.r_in * mm_scale;
        const double zi = s.z_in * mm_scale;
        const double ro = s.r_out * mm_scale;
        const double zo = s.z_out * mm_scale;
        r_max = std::max({r_max, ri, ro});
        z_min = std::min({z_min, zi, zo});
        z_max = std::max({z_max, zi, zo});
        const double wall = std::hypot(ro - ri, zo - zi);
        if (wall > max_wall_mm) {
            max_wall_mm = wall;
            bow_idx = i;
        }
    }

    const double bell_h = std::max(10.0, z_max - z_min);
    const double left_margin   = 40.0; // Left of spindle axis r = 0
    const double right_margin  = 45.0; // Room for strickle backing board & annotations
    const double top_margin    = 32.0;
    const double bottom_margin = 92.0; // Calibration bar + recipe card

    const double width_mm  = std::max(220.0, left_margin + r_max + right_margin);
    const double height_mm = std::max(180.0, top_margin + bell_h + bottom_margin);

    const double axis_x = left_margin;
    const double base_y = top_margin + bell_h; // z = z_min maps to base_y (SVG +Y points down)

    auto mapX = [&](double r_m) -> double { return axis_x + r_m * mm_scale; };
    auto mapY = [&](double z_m) -> double { return base_y - (z_m * mm_scale - z_min); };

    std::ostringstream svg;
    svg.imbue(std::locale::classic());
    uint32_t paths = 0u;

    svg << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    svg << "<svg xmlns=\"http://www.w3.org/2000/svg\" "
        << "width=\"" << fmtNum(width_mm, 3) << "mm\" "
        << "height=\"" << fmtNum(height_mm, 3) << "mm\" "
        << "viewBox=\"0 0 " << fmtNum(width_mm, 3) << " " << fmtNum(height_mm, 3) << "\">\n";
    svg << "  <title>" << xmlEscape(spec.title) << "</title>\n";

    // Page frame & title header
    svg << "  <rect x=\"4.000\" y=\"4.000\" width=\"" << fmtNum(width_mm - 8.0, 3)
        << "\" height=\"" << fmtNum(height_mm - 8.0, 3)
        << "\" fill=\"#ffffff\" stroke=\"#222222\" stroke-width=\"0.4\"/>\n";
    svg << "  <text x=\"12.000\" y=\"14.000\" font-family=\"monospace\" font-size=\"5.2\" font-weight=\"bold\" fill=\"#111111\">"
        << xmlEscape(spec.title) << "</text>\n";
    svg << "  <text x=\"12.000\" y=\"20.000\" font-family=\"monospace\" font-size=\"3.4\" fill=\"#444444\">"
        << "SCALE " << fmtNum(spec.scale_factor, 3) << ":1 | TRUE MILLIMETER TEMPLATE | LIP DIA "
        << fmtNum(2.0 * spec.stations.front().r_out * mm_scale, 1) << " mm | HEIGHT "
        << fmtNum(bell_h, 1) << " mm | SOUND BOW " << fmtNum(max_wall_mm, 1) << " mm</text>\n";

    // Spindle axis (r = 0) and bore markers
    const double bore_r = 0.5 * spec.bore_diameter_mm * spec.scale_factor;
    svg << "  <g id=\"spindle-and-bore\">\n";
    svg << "    <line x1=\"" << fmtNum(axis_x, 3) << "\" y1=\"" << fmtNum(top_margin - 8.0, 3)
        << "\" x2=\"" << fmtNum(axis_x, 3) << "\" y2=\"" << fmtNum(base_y + 12.0, 3)
        << "\" stroke=\"#0055aa\" stroke-width=\"0.4\" stroke-dasharray=\"6,2,1.5,2\"/>\n";
    svg << "    <rect x=\"" << fmtNum(axis_x - bore_r, 3) << "\" y=\"" << fmtNum(top_margin - 4.0, 3)
        << "\" width=\"" << fmtNum(2.0 * bore_r, 3) << "\" height=\"" << fmtNum(bell_h + 10.0, 3)
        << "\" fill=\"none\" stroke=\"#0055aa\" stroke-width=\"0.25\" stroke-dasharray=\"2,2\"/>\n";
    svg << "    <circle cx=\"" << fmtNum(axis_x, 3) << "\" cy=\"" << fmtNum(top_margin + 4.0, 3)
        << "\" r=\"" << fmtNum(std::max(2.0, bore_r), 3)
        << "\" fill=\"none\" stroke=\"#0055aa\" stroke-width=\"0.35\"/>\n";
    svg << "    <text x=\"" << fmtNum(axis_x - 2.0, 3) << "\" y=\"" << fmtNum(top_margin - 9.0, 3)
        << "\" font-family=\"monospace\" font-size=\"3.0\" fill=\"#0055aa\">"
        << "SPINDLE AXIS r=0 (BORE D=" << fmtNum(spec.bore_diameter_mm * spec.scale_factor, 1) << " mm)</text>\n";
    svg << "  </g>\n";

    // Strickle sweep-board timber backing silhouette
    const double board_r = r_max + 22.0;
    svg << "  <g id=\"strickle-board\">\n";
    svg << "    <path d=\"M " << fmtNum(axis_x + bore_r, 3) << " " << fmtNum(top_margin - 4.0, 3)
        << " L " << fmtNum(axis_x + board_r, 3) << " " << fmtNum(top_margin - 4.0, 3)
        << " L " << fmtNum(axis_x + board_r, 3) << " " << fmtNum(base_y + 6.0, 3)
        << " L " << fmtNum(mapX(spec.stations.front().r_out), 3) << " " << fmtNum(base_y + 6.0, 3);
    for (size_t i = 0u; i < spec.stations.size(); ++i) {
        svg << " L " << fmtNum(mapX(spec.stations[i].r_out), 3) << " " << fmtNum(mapY(spec.stations[i].z_out), 3);
    }
    svg << " L " << fmtNum(axis_x + bore_r, 3) << " " << fmtNum(mapY(spec.stations.back().z_out), 3)
        << " Z\" fill=\"#f5efe0\" stroke=\"#7a5a2b\" stroke-width=\"0.45\" stroke-dasharray=\"4,2\"/>\n";
    ++paths;
    svg << "  </g>\n";

    // Closed bell bronze wall cross-section (inner profile up, outer profile down)
    svg << "  <g id=\"bell-wall-profile\">\n";
    svg << "    <path d=\"M " << fmtNum(mapX(spec.stations.front().r_in), 3) << " "
        << fmtNum(mapY(spec.stations.front().z_in), 3);
    for (size_t i = 1u; i < spec.stations.size(); ++i) {
        svg << " L " << fmtNum(mapX(spec.stations[i].r_in), 3) << " " << fmtNum(mapY(spec.stations[i].z_in), 3);
    }
    for (size_t i = spec.stations.size(); i-- > 0u;) {
        svg << " L " << fmtNum(mapX(spec.stations[i].r_out), 3) << " " << fmtNum(mapY(spec.stations[i].z_out), 3);
    }
    svg << " Z\" fill=\"#d9b36c\" fill-opacity=\"0.45\" stroke=\"#111111\" stroke-width=\"0.65\"/>\n";
    ++paths;

    // Separate cut-line paths for inner core sweep and outer cope sweep
    svg << "    <path d=\"M " << fmtNum(mapX(spec.stations.front().r_in), 3) << " "
        << fmtNum(mapY(spec.stations.front().z_in), 3);
    for (size_t i = 1u; i < spec.stations.size(); ++i) {
        svg << " L " << fmtNum(mapX(spec.stations[i].r_in), 3) << " " << fmtNum(mapY(spec.stations[i].z_in), 3);
    }
    svg << "\" fill=\"none\" stroke=\"#b32400\" stroke-width=\"0.55\"/>\n";
    ++paths;

    svg << "    <path d=\"M " << fmtNum(mapX(spec.stations.front().r_out), 3) << " "
        << fmtNum(mapY(spec.stations.front().z_out), 3);
    for (size_t i = 1u; i < spec.stations.size(); ++i) {
        svg << " L " << fmtNum(mapX(spec.stations[i].r_out), 3) << " " << fmtNum(mapY(spec.stations[i].z_out), 3);
    }
    svg << "\" fill=\"none\" stroke=\"#111111\" stroke-width=\"0.7\"/>\n";
    ++paths;
    svg << "  </g>\n";

    // Sound-bow strike marker & shoulder gas-vent riser marker
    const double bow_x = mapX(spec.stations[bow_idx].r_out);
    const double bow_y = mapY(spec.stations[bow_idx].z_out);
    const double vent_x = axis_x + spec.vent_radius_mm * spec.scale_factor;
    const double vent_y = mapY(spec.stations.back().z_out) + 2.0;

    svg << "  <g id=\"foundry-markers\">\n";
    svg << "    <circle cx=\"" << fmtNum(bow_x, 3) << "\" cy=\"" << fmtNum(bow_y, 3)
        << "\" r=\"2.8\" fill=\"none\" stroke=\"#cc0000\" stroke-width=\"0.45\"/>\n";
    svg << "    <line x1=\"" << fmtNum(bow_x - 4.5, 3) << "\" y1=\"" << fmtNum(bow_y, 3)
        << "\" x2=\"" << fmtNum(bow_x + 4.5, 3) << "\" y2=\"" << fmtNum(bow_y, 3)
        << "\" stroke=\"#cc0000\" stroke-width=\"0.35\"/>\n";
    svg << "    <text x=\"" << fmtNum(bow_x + 6.0, 3) << "\" y=\"" << fmtNum(bow_y + 1.2, 3)
        << "\" font-family=\"monospace\" font-size=\"3.0\" fill=\"#cc0000\">SOUND BOW ("
        << fmtNum(max_wall_mm, 1) << " mm)</text>\n";

    svg << "    <circle cx=\"" << fmtNum(vent_x, 3) << "\" cy=\"" << fmtNum(vent_y, 3)
        << "\" r=\"2.5\" fill=\"none\" stroke=\"#007744\" stroke-width=\"0.45\"/>\n";
    svg << "    <line x1=\"" << fmtNum(vent_x, 3) << "\" y1=\"" << fmtNum(vent_y - 6.0, 3)
        << "\" x2=\"" << fmtNum(vent_x, 3) << "\" y2=\"" << fmtNum(vent_y + 4.0, 3)
        << "\" stroke=\"#007744\" stroke-width=\"0.35\" stroke-dasharray=\"2,1\"/>\n";
    svg << "    <text x=\"" << fmtNum(vent_x + 4.0, 3) << "\" y=\"" << fmtNum(vent_y - 4.0, 3)
        << "\" font-family=\"monospace\" font-size=\"3.0\" fill=\"#007744\">GAS VENT / RISER</text>\n";
    svg << "  </g>\n";

    // 50 mm calibration bar
    const double footer_y = base_y + 22.0;
    appendCalibrationBarSvg(svg, 14.0, footer_y);

    // Foundry & Alloy Recipe Block
    const double box_x = 14.0;
    const double box_y = footer_y + 18.0;
    const double box_w = width_mm - 28.0;
    const double box_h = 42.0;
    svg << "  <g id=\"foundry-recipe-block\">\n";
    svg << "    <rect x=\"" << fmtNum(box_x, 3) << "\" y=\"" << fmtNum(box_y, 3)
        << "\" width=\"" << fmtNum(box_w, 3) << "\" height=\"" << fmtNum(box_h, 3)
        << "\" fill=\"#fafafa\" stroke=\"#222222\" stroke-width=\"0.4\"/>\n";
    svg << "    <text x=\"" << fmtNum(box_x + 4.0, 3) << "\" y=\"" << fmtNum(box_y + 6.0, 3)
        << "\" font-family=\"monospace\" font-size=\"3.6\" font-weight=\"bold\" fill=\"#111111\">"
        << "FOUNDRY ALLOY &amp; CASTING RECIPE</text>\n";
    svg << "    <text x=\"" << fmtNum(box_x + 4.0, 3) << "\" y=\"" << fmtNum(box_y + 12.0, 3)
        << "\" font-family=\"monospace\" font-size=\"3.1\" fill=\"#222222\">"
        << "Alloy: " << xmlEscape(spec.alloy_name)
        << " | Pour: " << fmtNum(spec.pour_temp_C, 0) << " C"
        << " | Mold Preheat: " << fmtNum(spec.mold_preheat_C, 0) << " C"
        << " | Linear Shrinkage: " << fmtNum(spec.shrinkage_pct, 2) << "%</text>\n";
    svg << "    <text x=\"" << fmtNum(box_x + 4.0, 3) << "\" y=\"" << fmtNum(box_y + 18.0, 3)
        << "\" font-family=\"monospace\" font-size=\"3.1\" fill=\"#222222\">"
        << "Predicted Mass: " << fmtNum(spec.predicted_mass_kg, 1) << " kg"
        << " | Target Hum: " << fmtNum(spec.target_hum_hz, 1) << " Hz"
        << " | Target Nominal: " << fmtNum(spec.target_nominal_hz, 1) << " Hz</text>\n";

    double note_y = box_y + 24.5;
    for (size_t i = 0u; i < spec.recipe_notes.size() && i < 3u; ++i) {
        svg << "    <text x=\"" << fmtNum(box_x + 4.0, 3) << "\" y=\"" << fmtNum(note_y, 3)
            << "\" font-family=\"monospace\" font-size=\"2.9\" fill=\"#333333\">- "
            << xmlEscape(spec.recipe_notes[i]) << "</text>\n";
        note_y += 5.2;
    }
    svg << "  </g>\n";
    svg << "</svg>\n";

    if (!path.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    const std::string content = svg.str();
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        rep.error = "Failed to open bell strickle SVG file: " + path.string();
        return rep;
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!ofs.good()) {
        rep.error = "I/O error writing bell strickle SVG file: " + path.string();
        return rep;
    }

    rep.ok            = true;
    rep.width_mm      = width_mm;
    rep.height_mm     = height_mm;
    rep.path_count    = paths;
    rep.bytes_written = static_cast<uint64_t>(content.size());
    return rep;
}

SvgExportReport exportBladeProfileSvg(const BladeTemplateSpec& spec,
                                      const std::filesystem::path& path) {
    SvgExportReport rep{};
    if (!(spec.length_mm > 10.0) || !(spec.width_heel_mm > 2.0) || !(spec.width_tip_mm > 1.0)) {
        rep.error = "BladeTemplateSpec dimensions must be positive";
        return rep;
    }

    const double L   = spec.length_mm;
    const double Lt  = std::max(0.0, spec.tang_length_mm);
    const double w0  = spec.width_heel_mm;
    const double w1  = spec.width_tip_mm;
    const double sori = spec.expected_sori_mm;

    const double margin_l = 22.0;
    const double margin_r = 45.0; // Space for cross-section wedge inset
    const double margin_t = 34.0;
    const double margin_b = 88.0; // Calibration bar + heat-treatment block

    const double blade_band_h = std::max(w0, w1) + std::abs(sori) + 28.0;
    const double width_mm  = std::max(240.0, margin_l + Lt + L + margin_r);
    const double height_mm = std::max(165.0, margin_t + blade_band_h + margin_b);

    const double x_heel = margin_l + Lt;
    const double y_spine_base = margin_t + std::max(0.0, sori) + 12.0; // SVG +Y goes down (edge below spine)

    // Smooth blade width taper + kissaki curve near tip
    auto bladeWidth = [&](double u) -> double {
        const double w_lin = w0 + (w1 - w0) * u;
        if (u <= 0.88) return w_lin;
        const double t = (u - 0.88) / 0.12;
        return w_lin * std::sqrt(std::max(0.0, 1.0 - t * t));
    };

    // Parabolic post-quench sori deflection (positive sori = spine-concave / edge-convex upward bow)
    // Relative to chord through heel (u=0) and tip (u=1), midpoint dips toward edge (+Y in SVG) by +sori
    auto soriOffsetY = [&](double u) -> double {
        return sori * (4.0 * u * (1.0 - u));
    };

    constexpr int kSamples = 64;
    std::ostringstream svg;
    svg.imbue(std::locale::classic());
    uint32_t paths = 0u;

    svg << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    svg << "<svg xmlns=\"http://www.w3.org/2000/svg\" "
        << "width=\"" << fmtNum(width_mm, 3) << "mm\" "
        << "height=\"" << fmtNum(height_mm, 3) << "mm\" "
        << "viewBox=\"0 0 " << fmtNum(width_mm, 3) << " " << fmtNum(height_mm, 3) << "\">\n";
    svg << "  <title>" << xmlEscape(spec.title) << "</title>\n";

    // Page frame & header
    svg << "  <rect x=\"4.000\" y=\"4.000\" width=\"" << fmtNum(width_mm - 8.0, 3)
        << "\" height=\"" << fmtNum(height_mm - 8.0, 3)
        << "\" fill=\"#ffffff\" stroke=\"#222222\" stroke-width=\"0.4\"/>\n";
    svg << "  <text x=\"12.000\" y=\"14.000\" font-family=\"monospace\" font-size=\"5.0\" font-weight=\"bold\" fill=\"#111111\">"
        << xmlEscape(spec.title) << "</text>\n";
    svg << "  <text x=\"12.000\" y=\"20.000\" font-family=\"monospace\" font-size=\"3.3\" fill=\"#444444\">"
        << "1:1 PRINTABLE BLADE &amp; CLAY-COAT TEMPLATE | NAGASA " << fmtNum(L, 1)
        << " mm | TANG " << fmtNum(Lt, 1) << " mm | EXPECTED SORI " << fmtNum(sori, 2) << " mm</text>\n";

    // 1. Pre-quench straight blade reference (dashed grey)
    svg << "  <g id=\"pre-quench-straight-profile\">\n";
    svg << "    <path d=\"M " << fmtNum(x_heel - Lt, 3) << " " << fmtNum(y_spine_base + 0.22 * w0, 3)
        << " L " << fmtNum(x_heel, 3) << " " << fmtNum(y_spine_base, 3);
    for (int i = 1; i <= kSamples; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(kSamples);
        svg << " L " << fmtNum(x_heel + u * L, 3) << " " << fmtNum(y_spine_base, 3);
    }
    for (int i = kSamples; i >= 0; --i) {
        const double u = static_cast<double>(i) / static_cast<double>(kSamples);
        svg << " L " << fmtNum(x_heel + u * L, 3) << " " << fmtNum(y_spine_base + bladeWidth(u), 3);
    }
    svg << " L " << fmtNum(x_heel, 3) << " " << fmtNum(y_spine_base + 0.78 * w0, 3)
        << " L " << fmtNum(x_heel - Lt, 3) << " " << fmtNum(y_spine_base + 0.62 * w0, 3)
        << " Z\" fill=\"none\" stroke=\"#888888\" stroke-width=\"0.35\" stroke-dasharray=\"3,2\"/>\n";
    ++paths;
    svg << "  </g>\n";

    // 2. Post-quench sori-curved blade outline (solid cutting template)
    svg << "  <g id=\"post-quench-sori-blade\">\n";
    svg << "    <path d=\"M " << fmtNum(x_heel - Lt, 3) << " " << fmtNum(y_spine_base + 0.22 * w0, 3)
        << " L " << fmtNum(x_heel, 3) << " " << fmtNum(y_spine_base, 3);
    for (int i = 1; i <= kSamples; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(kSamples);
        svg << " L " << fmtNum(x_heel + u * L, 3) << " " << fmtNum(y_spine_base + soriOffsetY(u), 3);
    }
    for (int i = kSamples; i >= 0; --i) {
        const double u = static_cast<double>(i) / static_cast<double>(kSamples);
        svg << " L " << fmtNum(x_heel + u * L, 3) << " " << fmtNum(y_spine_base + soriOffsetY(u) + bladeWidth(u), 3);
    }
    svg << " L " << fmtNum(x_heel, 3) << " " << fmtNum(y_spine_base + 0.78 * w0, 3)
        << " L " << fmtNum(x_heel - Lt, 3) << " " << fmtNum(y_spine_base + 0.62 * w0, 3)
        << " Z\" fill=\"#e8edf2\" fill-opacity=\"0.55\" stroke=\"#111111\" stroke-width=\"0.65\"/>\n";
    ++paths;

    // 3. Clay-coat hamon region (spine-side clay insulation mask) + distinct hamon wave path
    const double hfrac = std::clamp(spec.hamon_height_frac, 0.10, 0.75);
    auto hamonY = [&](double u) -> double {
        const double bw = bladeWidth(u);
        const double y_sp = y_spine_base + soriOffsetY(u);
        const double y_ed = y_sp + bw;
        const double wave = (u < 0.90)
            ? (spec.hamon_wave_amp_mm * std::sin(kTwoPi * static_cast<double>(spec.hamon_wave_cycles) * u) *
               std::sin(kPi * u / 0.90))
            : 0.0;
        return std::clamp(y_ed - hfrac * bw + wave, y_sp + 1.5, y_ed - 1.5);
    };

    svg << "    <path d=\"M " << fmtNum(x_heel, 3) << " " << fmtNum(y_spine_base, 3);
    for (int i = 1; i <= kSamples; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(kSamples);
        svg << " L " << fmtNum(x_heel + u * L, 3) << " " << fmtNum(y_spine_base + soriOffsetY(u), 3);
    }
    for (int i = kSamples; i >= 0; --i) {
        const double u = static_cast<double>(i) / static_cast<double>(kSamples);
        svg << " L " << fmtNum(x_heel + u * L, 3) << " " << fmtNum(hamonY(u), 3);
    }
    svg << " Z\" fill=\"#c97a40\" fill-opacity=\"0.28\" stroke=\"none\"/>\n";
    ++paths;

    svg << "    <path id=\"clay-coat-hamon\" d=\"M " << fmtNum(x_heel, 3) << " " << fmtNum(hamonY(0.0), 3);
    for (int i = 1; i <= kSamples; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(kSamples);
        svg << " L " << fmtNum(x_heel + u * L, 3) << " " << fmtNum(hamonY(u), 3);
    }
    svg << "\" fill=\"none\" stroke=\"#b83a14\" stroke-width=\"0.6\" stroke-dasharray=\"3,1.2\"/>\n";
    ++paths;

    // Sori sagitta callout at mid-blade
    const double x_mid = x_heel + 0.5 * L;
    svg << "    <line x1=\"" << fmtNum(x_heel, 3) << "\" y1=\"" << fmtNum(y_spine_base, 3)
        << "\" x2=\"" << fmtNum(x_heel + L, 3) << "\" y2=\"" << fmtNum(y_spine_base, 3)
        << "\" stroke=\"#0055aa\" stroke-width=\"0.25\" stroke-dasharray=\"2,2\"/>\n";
    svg << "    <line x1=\"" << fmtNum(x_mid, 3) << "\" y1=\"" << fmtNum(y_spine_base, 3)
        << "\" x2=\"" << fmtNum(x_mid, 3) << "\" y2=\"" << fmtNum(y_spine_base + sori, 3)
        << "\" stroke=\"#0055aa\" stroke-width=\"0.45\"/>\n";
    svg << "    <text x=\"" << fmtNum(x_mid + 3.0, 3) << "\" y=\"" << fmtNum(y_spine_base - 2.0, 3)
        << "\" font-family=\"monospace\" font-size=\"3.0\" fill=\"#0055aa\">"
        << "SORI SAGITTA = " << fmtNum(sori, 2) << " mm</text>\n";
    svg << "    <text x=\"" << fmtNum(x_heel + 12.0, 3) << "\" y=\"" << fmtNum(y_spine_base + sori * 0.5 + 8.0, 3)
        << "\" font-family=\"monospace\" font-size=\"2.9\" fill=\"#8a3010\">CLAY COAT (PEARLITE SPINE)</text>\n";
    svg << "    <text x=\"" << fmtNum(x_heel + 12.0, 3) << "\" y=\"" << fmtNum(y_spine_base + sori * 0.5 + w0 - 2.0, 3)
        << "\" font-family=\"monospace\" font-size=\"2.9\" fill=\"#113355\">EXPOSED EDGE (MARTENSITE)</text>\n";
    svg << "  </g>\n";

    // 4. 1:1 Cross-Section Wedge Inset
    const double cs_x = x_heel + L + 18.0;
    const double cs_y = y_spine_base;
    const double hs = 0.5 * std::max(0.5, spec.thickness_spine_mm);
    const double he = 0.5 * std::max(0.1, spec.thickness_edge_mm);
    svg << "  <g id=\"cross-section-inset\">\n";
    svg << "    <path d=\"M " << fmtNum(cs_x - hs, 3) << " " << fmtNum(cs_y, 3)
        << " L " << fmtNum(cs_x + hs, 3) << " " << fmtNum(cs_y, 3)
        << " L " << fmtNum(cs_x + he, 3) << " " << fmtNum(cs_y + w0, 3)
        << " L " << fmtNum(cs_x - he, 3) << " " << fmtNum(cs_y + w0, 3)
        << " Z\" fill=\"#d0d8e0\" stroke=\"#111111\" stroke-width=\"0.5\"/>\n";
    ++paths;
    svg << "    <text x=\"" << fmtNum(cs_x, 3) << "\" y=\"" << fmtNum(cs_y - 3.0, 3)
        << "\" font-family=\"monospace\" font-size=\"2.7\" text-anchor=\"middle\" fill=\"#222222\">"
        << "1:1 SECTION</text>\n";
    svg << "    <text x=\"" << fmtNum(cs_x, 3) << "\" y=\"" << fmtNum(cs_y + w0 + 5.0, 3)
        << "\" font-family=\"monospace\" font-size=\"2.6\" text-anchor=\"middle\" fill=\"#222222\">"
        << fmtNum(spec.thickness_spine_mm, 1) << "/" << fmtNum(spec.thickness_edge_mm, 1) << " mm</text>\n";
    svg << "  </g>\n";

    // 50 mm calibration ruler
    const double footer_y = margin_t + blade_band_h + 14.0;
    appendCalibrationBarSvg(svg, 14.0, footer_y);

    // Heat-treatment & alloy recipe block
    const double box_x = 14.0;
    const double box_y = footer_y + 18.0;
    const double box_w = width_mm - 28.0;
    const double box_h = 44.0;
    svg << "  <g id=\"heat-treatment-recipe\">\n";
    svg << "    <rect x=\"" << fmtNum(box_x, 3) << "\" y=\"" << fmtNum(box_y, 3)
        << "\" width=\"" << fmtNum(box_w, 3) << "\" height=\"" << fmtNum(box_h, 3)
        << "\" fill=\"#fafafa\" stroke=\"#222222\" stroke-width=\"0.4\"/>\n";
    svg << "    <text x=\"" << fmtNum(box_x + 4.0, 3) << "\" y=\"" << fmtNum(box_y + 6.0, 3)
        << "\" font-family=\"monospace\" font-size=\"3.6\" font-weight=\"bold\" fill=\"#111111\">"
        << "HEAT-TREATMENT &amp; ALLOY RECIPE</text>\n";
    svg << "    <text x=\"" << fmtNum(box_x + 4.0, 3) << "\" y=\"" << fmtNum(box_y + 12.0, 3)
        << "\" font-family=\"monospace\" font-size=\"3.1\" fill=\"#222222\">"
        << "Steel: " << xmlEscape(spec.alloy_name)
        << " | Austenitize: " << fmtNum(spec.austenitize_temp_C, 0) << " C (" << fmtNum(spec.soak_minutes, 0) << " min)"
        << " | Quench: " << xmlEscape(spec.quench_medium) << "</text>\n";
    svg << "    <text x=\"" << fmtNum(box_x + 4.0, 3) << "\" y=\"" << fmtNum(box_y + 18.0, 3)
        << "\" font-family=\"monospace\" font-size=\"3.1\" fill=\"#222222\">"
        << "Temper: " << fmtNum(spec.temper_temp_C, 0) << " C x " << fmtNum(spec.temper_minutes, 0) << " min"
        << " | Target Hardness: Edge " << fmtNum(spec.predicted_hrc_edge, 1) << " HRC / Spine "
        << fmtNum(spec.predicted_hrc_spine, 1) << " HRC | Sori: " << fmtNum(sori, 2) << " mm</text>\n";

    double note_y = box_y + 24.5;
    for (size_t i = 0u; i < spec.recipe_notes.size() && i < 3u; ++i) {
        svg << "    <text x=\"" << fmtNum(box_x + 4.0, 3) << "\" y=\"" << fmtNum(note_y, 3)
            << "\" font-family=\"monospace\" font-size=\"2.9\" fill=\"#333333\">- "
            << xmlEscape(spec.recipe_notes[i]) << "</text>\n";
        note_y += 5.2;
    }
    svg << "  </g>\n";
    svg << "</svg>\n";

    if (!path.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    const std::string content = svg.str();
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        rep.error = "Failed to open blade profile SVG file: " + path.string();
        return rep;
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!ofs.good()) {
        rep.error = "I/O error writing blade profile SVG file: " + path.string();
        return rep;
    }

    rep.ok            = true;
    rep.width_mm      = width_mm;
    rep.height_mm     = height_mm;
    rep.path_count    = paths;
    rep.bytes_written = static_cast<uint64_t>(content.size());
    return rep;
}

// ============================================================================
// 2A. WAV Loader & Optional Windows Microphone Capture
// ============================================================================

bool loadWav16(const std::filesystem::path& path,
               AudioBuffer& out,
               std::string* err) {
    out = AudioBuffer{};
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open WAV file: " + path.string();
        return false;
    }

    uint8_t riff_hdr[12]{};
    ifs.read(reinterpret_cast<char*>(riff_hdr), 12);
    if (!ifs.good() ||
        std::memcmp(riff_hdr, "RIFF", 4) != 0 ||
        std::memcmp(riff_hdr + 8, "WAVE", 4) != 0) {
        if (err) *err = "Invalid RIFF/WAVE header";
        return false;
    }

    bool found_fmt  = false;
    bool found_data = false;
    uint16_t audio_fmt    = 0u;
    uint16_t num_channels = 0u;
    uint32_t sample_rate  = 0u;
    uint16_t bits_sample  = 0u;
    std::vector<uint8_t> raw_data;

    while (ifs.good()) {
        uint8_t chdr[8]{};
        ifs.read(reinterpret_cast<char*>(chdr), 8);
        if (ifs.gcount() < 8) break;

        const uint32_t csize = readLeU32(chdr + 4);
        if (std::memcmp(chdr, "fmt ", 4) == 0) {
            if (csize < 16u) {
                if (err) *err = "Truncated WAV fmt chunk";
                return false;
            }
            std::vector<uint8_t> fmt_buf(csize);
            ifs.read(reinterpret_cast<char*>(fmt_buf.data()), static_cast<std::streamsize>(csize));
            if (!ifs.good()) {
                if (err) *err = "Failed to read WAV fmt chunk";
                return false;
            }
            audio_fmt    = readLeU16(fmt_buf.data() + 0);
            num_channels = readLeU16(fmt_buf.data() + 2);
            sample_rate  = readLeU32(fmt_buf.data() + 4);
            bits_sample  = readLeU16(fmt_buf.data() + 14);
            found_fmt = true;
        } else if (std::memcmp(chdr, "data", 4) == 0) {
            raw_data.resize(csize);
            if (csize > 0u) {
                ifs.read(reinterpret_cast<char*>(raw_data.data()), static_cast<std::streamsize>(csize));
                if (!ifs.good()) {
                    if (err) *err = "Failed to read WAV data chunk";
                    return false;
                }
            }
            found_data = true;
        } else {
            ifs.seekg(static_cast<std::streamoff>(csize), std::ios::cur);
        }

        // RIFF chunks are padded to even byte boundaries
        if ((csize & 1u) != 0u) {
            ifs.seekg(1, std::ios::cur);
        }
        if (found_fmt && found_data) break;
    }

    if (!found_fmt || !found_data) {
        if (err) *err = "WAV missing fmt or data chunk";
        return false;
    }
    if (audio_fmt != 1u || bits_sample != 16u || (num_channels != 1u && num_channels != 2u) || sample_rate == 0u) {
        if (err) *err = "Unsupported WAV format (requires 16-bit PCM mono or stereo)";
        return false;
    }

    const size_t bytes_per_frame = static_cast<size_t>(num_channels) * 2u;
    const size_t num_frames = raw_data.size() / bytes_per_frame;
    if (num_frames == 0u) {
        if (err) *err = "WAV data chunk contains 0 frames";
        return false;
    }

    out.sample_rate  = sample_rate;
    out.num_channels = num_channels;
    out.samples.resize(num_frames);

    constexpr float kInv32768 = 1.0f / 32768.0f;
    if (num_channels == 1u) {
        for (size_t i = 0u; i < num_frames; ++i) {
            const int16_t s = static_cast<int16_t>(readLeU16(raw_data.data() + 2u * i));
            out.samples[i] = static_cast<float>(s) * kInv32768;
        }
    } else {
        for (size_t i = 0u; i < num_frames; ++i) {
            const int16_t l = static_cast<int16_t>(readLeU16(raw_data.data() + 4u * i));
            const int16_t r = static_cast<int16_t>(readLeU16(raw_data.data() + 4u * i + 2u));
            out.samples[i] = 0.5f * (static_cast<float>(l) + static_cast<float>(r)) * kInv32768;
        }
    }

    return true;
}

bool captureMicWav(float seconds,
                   uint32_t sample_rate,
                   AudioBuffer& out,
                   std::string* err) {
    out = AudioBuffer{};
    if (!(seconds > 0.0f) || !std::isfinite(seconds) || sample_rate < 8000u || sample_rate > 192000u) {
        if (err) *err = "Invalid capture duration or sample rate";
        return false;
    }
    const float clamped_sec = std::clamp(seconds, 0.05f, 30.0f);

#ifdef _WIN32
    if (waveInGetNumDevs() == 0u) {
        if (err) *err = "No Windows audio input device available";
        return false;
    }

    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ev) {
        if (err) *err = "Failed to create winmm capture event";
        return false;
    }

    WAVEFORMATEX wfx{};
    wfx.wFormatTag      = WAVE_FORMAT_PCM;
    wfx.nChannels       = 1u;
    wfx.nSamplesPerSec  = static_cast<DWORD>(sample_rate);
    wfx.wBitsPerSample  = 16u;
    wfx.nBlockAlign     = 2u;
    wfx.nAvgBytesPerSec = static_cast<DWORD>(sample_rate) * 2u;
    wfx.cbSize          = 0u;

    HWAVEIN hwi = nullptr;
    const MMRESULT open_rc = waveInOpen(
        &hwi,
        WAVE_MAPPER,
        &wfx,
        reinterpret_cast<DWORD_PTR>(ev),
        0u,
        CALLBACK_EVENT);
    if (open_rc != MMSYSERR_NOERROR || !hwi) {
        CloseHandle(ev);
        if (err) *err = "waveInOpen failed (no accessible microphone)";
        return false;
    }

    const size_t num_frames = static_cast<size_t>(std::llround(static_cast<double>(clamped_sec) * sample_rate));
    std::vector<int16_t> pcm(num_frames, 0);

    WAVEHDR hdr{};
    hdr.lpData         = reinterpret_cast<LPSTR>(pcm.data());
    hdr.dwBufferLength = static_cast<DWORD>(pcm.size() * sizeof(int16_t));

    if (waveInPrepareHeader(hwi, &hdr, sizeof(WAVEHDR)) != MMSYSERR_NOERROR) {
        (void)waveInClose(hwi);
        CloseHandle(ev);
        if (err) *err = "waveInPrepareHeader failed";
        return false;
    }

    bool captured = false;
    if (waveInAddBuffer(hwi, &hdr, sizeof(WAVEHDR)) == MMSYSERR_NOERROR &&
        waveInStart(hwi) == MMSYSERR_NOERROR) {
        const DWORD timeout_ms = static_cast<DWORD>(clamped_sec * 1000.0f) + 1500u;
        const DWORD wait_rc = WaitForSingleObject(ev, timeout_ms);
        captured = (wait_rc == WAIT_OBJECT_0) || ((hdr.dwFlags & WHDR_DONE) != 0u);
    }

    (void)waveInStop(hwi);
    (void)waveInReset(hwi);
    for (int tries = 0; tries < 100 && (hdr.dwFlags & WHDR_INQUEUE) != 0u; ++tries) {
        Sleep(1u);
    }
    (void)waveInUnprepareHeader(hwi, &hdr, sizeof(WAVEHDR));
    (void)waveInClose(hwi);
    CloseHandle(ev);

    const size_t recorded_frames = std::min(num_frames, static_cast<size_t>(hdr.dwBytesRecorded / sizeof(int16_t)));
    if (!captured || recorded_frames == 0u) {
        if (err) *err = "Microphone capture timed out or returned 0 samples";
        return false;
    }

    out.sample_rate  = sample_rate;
    out.num_channels = 1u;
    out.samples.resize(recorded_frames);
    constexpr float kInv32768 = 1.0f / 32768.0f;
    for (size_t i = 0u; i < recorded_frames; ++i) {
        out.samples[i] = static_cast<float>(pcm[i]) * kInv32768;
    }
    return true;
#else
    (void)clamped_sec;
    if (err) *err = "Microphone capture requires Windows winmm";
    return false;
#endif
}

// ============================================================================
// 2B. Pure C++20 Spectral & Decay Analysis (analyzeStrikeAudio)
// ============================================================================

StrikeAnalysis analyzeStrikeAudio(const AudioBuffer& audio,
                                  const StrikeAnalysisOptions& opts) {
    StrikeAnalysis res{};
    if (audio.samples.empty() || audio.sample_rate < 4000u) {
        res.error = "AudioBuffer is empty or has invalid sample rate";
        return res;
    }

    const double fs = static_cast<double>(audio.sample_rate);
    const size_t n_total = audio.samples.size();

    // 1. Detect strike onset
    float max_abs = 0.0f;
    for (float s : audio.samples) {
        if (std::isfinite(s)) {
            max_abs = std::max(max_abs, std::abs(s));
        }
    }
    if (max_abs < 1.0e-7f) {
        res.error = "Audio signal is silent";
        return res;
    }

    size_t onset_idx = 0u;
    const float onset_thresh = 0.15f * max_abs;
    for (size_t i = 0u; i < n_total; ++i) {
        if (std::isfinite(audio.samples[i]) && std::abs(audio.samples[i]) >= onset_thresh) {
            onset_idx = i;
            break;
        }
    }

    const size_t skip_samples = static_cast<size_t>(std::max(0.0, opts.onset_skip_s) * fs);
    const size_t ring_start = (onset_idx + skip_samples + 1024u < n_total)
        ? (onset_idx + skip_samples)
        : onset_idx;

    // 2. Hann-windowed Cooley-Tukey Radix-2 FFT
    const uint32_t n_fft = nearestPow2Clamped(opts.fft_size, 4096u, 131072u);
    const size_t active_n = std::min<size_t>(n_fft, n_total - ring_start);
    if (active_n < 1024u) {
        res.error = "Insufficient audio samples after strike onset";
        return res;
    }

    std::vector<double> re(n_fft, 0.0);
    std::vector<double> im(n_fft, 0.0);
    const double inv_am1 = 1.0 / static_cast<double>(active_n - 1u);
    for (size_t i = 0u; i < active_n; ++i) {
        const double hann = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) * inv_am1));
        const float raw = audio.samples[ring_start + i];
        re[i] = (std::isfinite(raw) ? static_cast<double>(raw) : 0.0) * hann;
    }

    fftRadix2(re, im);

    const size_t half = n_fft / 2u;
    const double bin_hz = fs / static_cast<double>(n_fft);
    std::vector<double> mag(half + 1u, 0.0);
    for (size_t k = 0u; k <= half; ++k) {
        mag[k] = std::hypot(re[k], im[k]);
    }

    const size_t k_min = std::max<size_t>(2u, static_cast<size_t>(std::ceil(opts.min_freq_hz / bin_hz)));
    const size_t k_max = std::min<size_t>(half - 2u, static_cast<size_t>(std::floor(opts.max_freq_hz / bin_hz)));
    if (k_max <= k_min + 2u) {
        res.error = "Invalid frequency analysis band";
        return res;
    }

    // 3. Estimate spectral median noise floor across analysis band
    std::vector<double> band_mags;
    band_mags.reserve(k_max - k_min + 1u);
    for (size_t k = k_min; k <= k_max; ++k) {
        band_mags.push_back(mag[k]);
    }
    const size_t mid = band_mags.size() / 2u;
    std::nth_element(band_mags.begin(), band_mags.begin() + static_cast<std::ptrdiff_t>(mid), band_mags.end());
    const double median_mag = std::max(band_mags[mid], 1.0e-15);

    // Broadband time-domain noise RMS inferred from Hann FFT Rayleigh median (0.83255 * sqrt(0.375 * active_n))
    const double broadband_noise_rms = median_mag / (0.8325546 * std::sqrt(0.375 * static_cast<double>(active_n)));
    const double full_scale_sin_mag = 0.25 * static_cast<double>(active_n);

    // 4. Collect local maxima above min_snr_db
    struct CandPeak {
        size_t bin = 0u;
        double m   = 0.0;
    };
    const double snr_lin_thresh = std::pow(10.0, opts.min_snr_db / 20.0);
    const double prom_lin_thresh = std::pow(10.0, opts.min_prominence_db / 20.0);

    std::vector<CandPeak> cands;
    for (size_t k = k_min; k <= k_max; ++k) {
        if (mag[k] > mag[k - 1u] && mag[k] >= mag[k + 1u] && mag[k] >= median_mag * snr_lin_thresh) {
            cands.push_back({k, mag[k]});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const CandPeak& a, const CandPeak& b) {
        return a.m > b.m;
    });

    const double min_sep_bins = std::max(2.2, opts.min_peak_sep_hz / bin_hz);
    std::vector<size_t> accepted_bins;
    accepted_bins.reserve(opts.max_peaks);

    for (const auto& c : cands) {
        if (accepted_bins.size() >= opts.max_peaks) break;

        bool reject = false;
        for (size_t acc : accepted_bins) {
            const double dk = std::abs(static_cast<double>(c.bin) - static_cast<double>(acc));
            if (dk < min_sep_bins) {
                reject = true;
                break;
            }
            if (dk <= 24.0) {
                // Reject Hann window sidelobe leakage from stronger accepted peak
                const double hann_sidelobe_bound = mag[acc] * 3.5 / std::max(1.0, dk * (dk * dk - 1.0));
                if (c.m <= hann_sidelobe_bound) {
                    reject = true;
                    break;
                }
                // Require clear spectral valley between candidate and stronger neighbor
                const size_t lo = std::min(c.bin, acc);
                const size_t hi = std::max(c.bin, acc);
                double valley = c.m;
                for (size_t b = lo + 1u; b < hi; ++b) {
                    valley = std::min(valley, mag[b]);
                }
                if (c.m < valley * prom_lin_thresh) {
                    reject = true;
                    break;
                }
            }
        }

        if (!reject) {
            accepted_bins.push_back(c.bin);
        }
    }

    // 5. Quadratic / parabolic log-magnitude sub-bin interpolation (< 0.1 Hz precision)
    res.peaks.reserve(accepted_bins.size());
    for (size_t k : accepted_bins) {
        const double ym = std::log(std::max(mag[k - 1u], 1.0e-30));
        const double y0 = std::log(std::max(mag[k],      1.0e-30));
        const double yp = std::log(std::max(mag[k + 1u], 1.0e-30));
        const double denom = ym - 2.0 * y0 + yp;
        double delta = 0.0;
        if (std::abs(denom) > 1.0e-18) {
            delta = std::clamp(0.5 * (ym - yp) / denom, -0.5, 0.5);
        }

        SpectralPeak pk{};
        pk.freq_hz   = (static_cast<double>(k) + delta) * bin_hz;
        pk.magnitude = std::exp(y0 - 0.25 * (ym - yp) * delta);
        pk.snr_db    = 20.0 * std::log10(std::max(pk.magnitude, 1.0e-15) / median_mag);
        res.peaks.push_back(pk);
    }

    std::sort(res.peaks.begin(), res.peaks.end(), [](const SpectralPeak& a, const SpectralPeak& b) {
        return a.freq_hz < b.freq_hz;
    });

    // 6. Per-mode narrowband Hilbert/demodulated log-envelope regression for T60 and Q^-1
    for (size_t i = 0u; i < res.peaks.size(); ++i) {
        double nearest_hz = 100.0;
        if (i > 0u) {
            nearest_hz = std::min(nearest_hz, res.peaks[i].freq_hz - res.peaks[i - 1u].freq_hz);
        }
        if (i + 1u < res.peaks.size()) {
            nearest_hz = std::min(nearest_hz, res.peaks[i + 1u].freq_hz - res.peaks[i].freq_hz);
        }
        double t60 = 0.0, qinv = 0.0, r2 = 0.0;
        const bool valid = estimateModeDamping(
            audio.samples, fs, ring_start, res.peaks[i].freq_hz, nearest_hz, broadband_noise_rms,
            t60, qinv, r2);
        res.peaks[i].t60_s         = t60;
        res.peaks[i].q_inv         = qinv;
        res.peaks[i].zeta          = 0.5 * qinv;
        res.peaks[i].decay_r2      = r2;
        res.peaks[i].damping_valid = valid;
    }

    res.ok              = true;
    res.sample_rate     = audio.sample_rate;
    res.fft_size        = n_fft;
    res.bin_hz          = bin_hz;
    res.onset_time_s    = static_cast<double>(onset_idx) / fs;
    res.noise_floor_db  = 20.0 * std::log10(median_mag / std::max(full_scale_sin_mag, 1.0));
    res.broadband_t60_s = computeBroadbandT60(audio.samples, fs, ring_start);
    return res;
}

// ============================================================================
// 2C. Sim-to-Real Modal Matcher (compareRecordedToFemModes)
// ============================================================================

ModalMatchReport compareRecordedToFemModes(const StrikeAnalysis& analysis,
                                           const fem3d::ModalResult& fem_modal,
                                           const ModalMatchOptions& opts) {
    ModalMatchReport rep{};
    if (!analysis.ok || analysis.peaks.empty()) {
        rep.error = "StrikeAnalysis has no valid peaks";
        return rep;
    }
    if (!fem_modal.success || fem_modal.modes.empty()) {
        rep.error = "fem3d::ModalResult is empty or unsuccessful";
        return rep;
    }

    // 1. Group degenerate axisymmetric FEM modes into distinct spectral lines
    struct FemLine {
        uint32_t first_idx    = 0u;
        uint32_t multiplicity = 0u;
        double   freq_hz      = 0.0;
        double   q_inv        = 0.0;
    };

    std::vector<FemLine> lines;
    for (size_t i = 0u; i < fem_modal.modes.size(); ++i) {
        const auto& md = fem_modal.modes[i];
        if (!std::isfinite(md.freq_hz) || md.freq_hz <= 5.0) continue;

        if (!lines.empty() &&
            std::abs(centsDiff(lines.back().freq_hz, md.freq_hz)) <= opts.degenerate_merge_cents) {
            auto& ln = lines.back();
            const double w = static_cast<double>(ln.multiplicity);
            ln.freq_hz = (ln.freq_hz * w + md.freq_hz) / (w + 1.0);
            ln.q_inv   = (ln.q_inv * w + 2.0 * md.zeta) / (w + 1.0);
            ++ln.multiplicity;
        } else {
            if (lines.size() >= opts.max_fem_lines) break;
            lines.push_back({static_cast<uint32_t>(i), 1u, md.freq_hz, 2.0 * md.zeta});
        }
    }

    if (lines.empty()) {
        rep.error = "No valid positive-frequency FEM modes";
        return rep;
    }

    // 2. Greedy globally-best cent-error bipartite matching between FEM lines and measured peaks
    struct MatchCand {
        size_t line_i = 0u;
        size_t peak_j = 0u;
        double abs_ct = 0.0;
    };
    std::vector<MatchCand> cands;
    for (size_t i = 0u; i < lines.size(); ++i) {
        for (size_t j = 0u; j < analysis.peaks.size(); ++j) {
            const double ct = std::abs(centsDiff(lines[i].freq_hz, analysis.peaks[j].freq_hz));
            if (ct <= opts.match_window_cents) {
                cands.push_back({i, j, ct});
            }
        }
    }
    std::sort(cands.begin(), cands.end(), [](const MatchCand& a, const MatchCand& b) {
        return a.abs_ct < b.abs_ct;
    });

    std::vector<int> line_to_peak(lines.size(), -1);
    std::vector<uint8_t> peak_used(analysis.peaks.size(), 0u);
    for (const auto& c : cands) {
        if (line_to_peak[c.line_i] >= 0 || peak_used[c.peak_j] != 0u) continue;
        line_to_peak[c.line_i] = static_cast<int>(c.peak_j);
        peak_used[c.peak_j] = 1u;
    }

    // 3. Populate per-mode comparison table
    rep.fem_lines_total = static_cast<uint32_t>(lines.size());
    rep.modes.resize(lines.size());

    double sum_abs_ct = 0.0;
    double max_abs_ct = 0.0;
    double sum_q_err  = 0.0;
    uint32_t q_cnt    = 0u;

    for (size_t i = 0u; i < lines.size(); ++i) {
        MatchedMode& m = rep.modes[i];
        m.fem_mode_index   = lines[i].first_idx;
        m.fem_multiplicity = lines[i].multiplicity;
        m.fem_freq_hz      = lines[i].freq_hz;
        m.fem_q_inv        = lines[i].q_inv;

        if (line_to_peak[i] >= 0) {
            const auto& pk = analysis.peaks[static_cast<size_t>(line_to_peak[i])];
            m.matched          = true;
            m.measured_freq_hz = pk.freq_hz;
            m.cent_error       = centsDiff(m.fem_freq_hz, pk.freq_hz);
            m.measured_q_inv   = pk.q_inv;
            m.measured_t60_s   = pk.t60_s;
            m.measured_snr_db  = pk.snr_db;
            m.damping_valid    = pk.damping_valid;
            if (pk.damping_valid && m.fem_q_inv > 1.0e-9) {
                m.q_inv_rel_error = (pk.q_inv - m.fem_q_inv) / m.fem_q_inv;
                sum_q_err += std::abs(m.q_inv_rel_error);
                ++q_cnt;
            }
            ++rep.fem_lines_matched;
            const double act = std::abs(m.cent_error);
            sum_abs_ct += act;
            max_abs_ct = std::max(max_abs_ct, act);
        }
    }

    // 4. Detect crack-induced doublet splitting
    std::vector<std::pair<size_t, size_t>> recorded_peak_pairs;
    auto hasPair = [&](size_t a, size_t b) -> bool {
        const size_t lo = std::min(a, b);
        const size_t hi = std::max(a, b);
        for (const auto& p : recorded_peak_pairs) {
            if (p.first == lo && p.second == hi) return true;
        }
        return false;
    };

    // Pass 4a: Unmatched partner peak splitting away from an intact (degenerate) FEM line
    for (size_t i = 0u; i < lines.size(); ++i) {
        if (line_to_peak[i] < 0) continue;
        const size_t p_main = static_cast<size_t>(line_to_peak[i]);
        const auto& pk_m = analysis.peaks[p_main];

        int best_sec = -1;
        double best_snr = -1.0e9;
        for (size_t j = 0u; j < analysis.peaks.size(); ++j) {
            if (peak_used[j] != 0u) continue;
            const auto& pk_s = analysis.peaks[j];
            const double split_ct = std::abs(centsDiff(pk_m.freq_hz, pk_s.freq_hz));
            if (split_ct < opts.doublet_min_cents || split_ct > opts.doublet_max_cents) continue;
            if (std::abs(pk_m.snr_db - pk_s.snr_db) > opts.doublet_max_amp_diff_db) continue;
            if (std::abs(centsDiff(lines[i].freq_hz, pk_s.freq_hz)) > opts.match_window_cents) continue;
            if (pk_s.snr_db > best_snr) {
                best_snr = pk_s.snr_db;
                best_sec = static_cast<int>(j);
            }
        }

        if (best_sec >= 0) {
            const size_t p_sec = static_cast<size_t>(best_sec);
            peak_used[p_sec] = 1u;
            const auto& a = (pk_m.freq_hz <= analysis.peaks[p_sec].freq_hz) ? pk_m : analysis.peaks[p_sec];
            const auto& b = (pk_m.freq_hz <= analysis.peaks[p_sec].freq_hz) ? analysis.peaks[p_sec] : pk_m;
            DetectedDoublet dd{};
            dd.fem_line_index  = static_cast<uint32_t>(i);
            dd.fem_ref_freq_hz = lines[i].freq_hz;
            dd.freq_lo_hz      = a.freq_hz;
            dd.freq_hi_hz      = b.freq_hz;
            dd.split_cents     = centsDiff(a.freq_hz, b.freq_hz);
            dd.beat_hz         = b.freq_hz - a.freq_hz;
            dd.snr_lo_db       = a.snr_db;
            dd.snr_hi_db       = b.snr_db;
            dd.q_inv_lo        = a.q_inv;
            dd.q_inv_hi        = b.q_inv;
            rep.doublets.push_back(dd);
            recorded_peak_pairs.push_back({std::min(p_main, p_sec), std::max(p_main, p_sec)});
        }
    }

    // Pass 4b: Split doublet explicitly resolved in both cracked FEM and recorded audio
    for (size_t i = 0u; i + 1u < lines.size(); ++i) {
        if (line_to_peak[i] < 0 || line_to_peak[i + 1u] < 0) continue;
        if (lines[i].multiplicity != 1u || lines[i + 1u].multiplicity != 1u) continue;
        const size_t pa = static_cast<size_t>(line_to_peak[i]);
        const size_t pb = static_cast<size_t>(line_to_peak[i + 1u]);
        if (hasPair(pa, pb)) continue;

        const double fem_split = std::abs(centsDiff(lines[i].freq_hz, lines[i + 1u].freq_hz));
        if (fem_split < opts.doublet_min_cents || fem_split > opts.doublet_max_cents) continue;

        const auto& a = (analysis.peaks[pa].freq_hz <= analysis.peaks[pb].freq_hz)
                            ? analysis.peaks[pa] : analysis.peaks[pb];
        const auto& b = (analysis.peaks[pa].freq_hz <= analysis.peaks[pb].freq_hz)
                            ? analysis.peaks[pb] : analysis.peaks[pa];
        const double meas_split = centsDiff(a.freq_hz, b.freq_hz);
        if (meas_split < opts.doublet_min_cents || meas_split > opts.doublet_max_cents) continue;
        if (std::abs(a.snr_db - b.snr_db) > opts.doublet_max_amp_diff_db) continue;

        DetectedDoublet dd{};
        dd.fem_line_index  = static_cast<uint32_t>(i);
        dd.fem_ref_freq_hz = 0.5 * (lines[i].freq_hz + lines[i + 1u].freq_hz);
        dd.freq_lo_hz      = a.freq_hz;
        dd.freq_hi_hz      = b.freq_hz;
        dd.split_cents     = meas_split;
        dd.beat_hz         = b.freq_hz - a.freq_hz;
        dd.snr_lo_db       = a.snr_db;
        dd.snr_hi_db       = b.snr_db;
        dd.q_inv_lo        = a.q_inv;
        dd.q_inv_hi        = b.q_inv;
        rep.doublets.push_back(dd);
        recorded_peak_pairs.push_back({std::min(pa, pb), std::max(pa, pb)});
    }

    for (const auto& dd : rep.doublets) {
        if (dd.split_cents > rep.max_doublet_split_cents) {
            rep.max_doublet_split_cents = dd.split_cents;
            rep.max_doublet_beat_hz     = dd.beat_hz;
        }
    }
    rep.crack_detected = !rep.doublets.empty();

    rep.mean_abs_cent_error    = (rep.fem_lines_matched > 0u)
                                     ? (sum_abs_ct / static_cast<double>(rep.fem_lines_matched)) : 0.0;
    rep.max_abs_cent_error     = max_abs_ct;
    rep.mean_abs_q_inv_rel_err = (q_cnt > 0u) ? (sum_q_err / static_cast<double>(q_cnt)) : 0.0;

    // Overall acoustic match score [0..100]
    const double match_frac = static_cast<double>(rep.fem_lines_matched) /
                              static_cast<double>(std::max(1u, rep.fem_lines_total));
    const double freq_score = std::clamp(1.0 - rep.mean_abs_cent_error / 50.0, 0.0, 1.0);
    const double q_score    = (q_cnt > 0u) ? std::clamp(1.0 - rep.mean_abs_q_inv_rel_err / 0.50, 0.0, 1.0) : 0.5;
    rep.acoustic_match_score = 100.0 * (0.40 * match_frac + 0.40 * freq_score + 0.20 * q_score);
    rep.ok = (rep.fem_lines_matched > 0u);
    return rep;
}

} // namespace engine::physical
