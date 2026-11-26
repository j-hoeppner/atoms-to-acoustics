#include "engine/anvil_acoustics.h"
#include "engine/audio.h"
#include "engine/fem_3d.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace engine::fem3d;
using namespace engine::audio;

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// ============================================================================
// Signal Processing & Spectral Analysis Helpers (Zero External Dependencies)
// ============================================================================

// Exact Goertzel DFT power at arbitrary frequency f_hz on Hann-windowed signal slice
double goertzelPower(const float* samples, size_t n, double sample_rate, double f_hz) {
    if (!samples || n == 0u || f_hz <= 0.0 || f_hz >= 0.5 * sample_rate) {
        return 0.0;
    }
    const double w     = 2.0 * kPi * f_hz / sample_rate;
    const double coeff = 2.0 * std::cos(w);
    double s_prev  = 0.0;
    double s_prev2 = 0.0;
    const double inv_nm1 = (n > 1u) ? (1.0 / static_cast<double>(n - 1u)) : 0.0;

    for (size_t i = 0u; i < n; ++i) {
        const double hann = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) * inv_nm1));
        const double x    = static_cast<double>(samples[i]) * hann;
        const double s    = x + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev  = s;
    }

    const double power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2;
    const double norm  = static_cast<double>(n) * 0.5;
    return std::max(0.0, power) / (norm * norm);
}

// Local peak Goertzel power around a target frequency (handles slight bin/damping shifts)
double goertzelPeakPower(const float* samples, size_t n, double sample_rate,
                         double f_center, double half_span_hz, int steps = 11) {
    double best = 0.0;
    for (int i = -steps; i <= steps; ++i) {
        const double f = f_center + half_span_hz * (static_cast<double>(i) / static_cast<double>(steps));
        best = std::max(best, goertzelPower(samples, n, sample_rate, f));
    }
    return best;
}

double powerToDb(double p) {
    return 10.0 * std::log10(std::max(p, 1.0e-18));
}

// In-place radix-2 Cooley-Tukey FFT (power-of-2 size)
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
        const double ang = -2.0 * kPi / static_cast<double>(len);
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

// Spectral centroid [Hz] over a power-of-2 Hann-windowed slice
double computeSpectralCentroid(const float* samples, size_t n_fft, double sample_rate) {
    std::vector<double> re(n_fft, 0.0);
    std::vector<double> im(n_fft, 0.0);
    const double inv_nm1 = 1.0 / static_cast<double>(n_fft - 1u);
    for (size_t i = 0u; i < n_fft; ++i) {
        const double hann = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) * inv_nm1));
        re[i] = static_cast<double>(samples[i]) * hann;
    }
    fftRadix2(re, im);

    double num = 0.0;
    double den = 0.0;
    const size_t half = n_fft / 2u;
    const double bin_hz = sample_rate / static_cast<double>(n_fft);
    for (size_t k = 1u; k < half; ++k) {
        const double mag = std::hypot(re[k], im[k]);
        num += (static_cast<double>(k) * bin_hz) * mag;
        den += mag;
    }
    return (den > 1.0e-18) ? (num / den) : 0.0;
}

// Measure decay time T60 [s] by linear regression on RMS dB envelope over [t_start, t_end]
double measureT60Seconds(const std::vector<float>& audio,
                         double sample_rate,
                         double t_start = 0.04,
                         double t_end   = 1.80) {
    const size_t win = static_cast<size_t>(0.025 * sample_rate); // 25 ms frames
    const size_t i0  = static_cast<size_t>(t_start * sample_rate);
    const size_t i1  = std::min(audio.size(), static_cast<size_t>(t_end * sample_rate));
    if (i1 <= i0 + 4u * win) return 0.0;

    std::vector<double> times;
    std::vector<double> dbs;

    double peak_rms = 0.0;
    for (size_t pos = i0; pos + win <= i1; pos += win) {
        double sum2 = 0.0;
        for (size_t k = 0u; k < win; ++k) {
            const double s = static_cast<double>(audio[pos + k]);
            sum2 += s * s;
        }
        const double rms = std::sqrt(sum2 / static_cast<double>(win));
        peak_rms = std::max(peak_rms, rms);
        if (rms > 1.0e-7) {
            times.push_back((static_cast<double>(pos) + 0.5 * static_cast<double>(win)) / sample_rate);
            dbs.push_back(20.0 * std::log10(rms));
        }
    }

    // Keep frames above (peak - 50 dB) so we only fit clean decay above numerical floor
    const double floor_db = 20.0 * std::log10(std::max(peak_rms, 1.0e-9)) - 50.0;
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    size_t count = 0u;
    for (size_t i = 0u; i < times.size(); ++i) {
        if (dbs[i] < floor_db) break;
        sx  += times[i];
        sy  += dbs[i];
        sxx += times[i] * times[i];
        sxy += times[i] * dbs[i];
        ++count;
    }
    if (count < 4u) return 0.0;

    const double n = static_cast<double>(count);
    const double denom = n * sxx - sx * sx;
    if (std::abs(denom) < 1.0e-15) return 0.0;
    const double slope_db_per_sec = (n * sxy - sx * sy) / denom;
    if (slope_db_per_sec >= -1.0e-4) return 999.0;
    return -60.0 / slope_db_per_sec;
}

// Quadrature narrowband envelope demodulation around f_center to measure low-frequency beating
struct BeatingMetrics {
    double mod_rms       = 0.0; // Detrended RMS modulation depth (0 = smooth decay, >0.15 = strong beating)
    double mod_depth     = 0.0; // (max - min) / (max + min) of detrended envelope
    double beat_peak_hz  = 0.0; // Dominant beat frequency in [0.5, 30] Hz
    double beat_peak_snr = 0.0; // Ratio of envelope beat peak to average envelope ripple
};

BeatingMetrics measureBandBeating(const std::vector<float>& audio,
                                  double sample_rate,
                                  double f_center,
                                  double t_start = 0.08,
                                  double t_end   = 1.60) {
    BeatingMetrics out{};
    const size_t n = audio.size();
    if (n == 0u) return out;

    // Downsample quadrature demodulated signal to 400 Hz (block average of 120 samples at 48 kHz)
    const size_t decim = std::max<size_t>(1u, static_cast<size_t>(std::llround(sample_rate / 400.0)));
    const double env_fs = sample_rate / static_cast<double>(decim);

    // First-order I/Q demod + 2-pass boxcar lowpass (cutoff ~35 Hz) to cleanly isolate the Hum doublet
    const size_t num_env = n / decim;
    std::vector<double> i_raw(num_env, 0.0);
    std::vector<double> q_raw(num_env, 0.0);
    const double w = 2.0 * kPi * f_center / sample_rate;

    for (size_t b = 0u; b < num_env; ++b) {
        double si = 0.0;
        double sq = 0.0;
        const size_t base = b * decim;
        for (size_t k = 0u; k < decim; ++k) {
            const size_t idx = base + k;
            const double ph  = w * static_cast<double>(idx);
            const double x   = static_cast<double>(audio[idx]);
            si += x * std::cos(ph);
            sq -= x * std::sin(ph);
        }
        i_raw[b] = si / static_cast<double>(decim);
        q_raw[b] = sq / static_cast<double>(decim);
    }

    // Smooth I/Q with 7-tap moving average (~30 Hz lowpass at 400 Hz -> kills Prime/Tierce cleanly)
    auto smoothBox = [](const std::vector<double>& in, int half_w) {
        std::vector<double> res(in.size(), 0.0);
        for (size_t idx = 0u; idx < in.size(); ++idx) {
            double s = 0.0;
            int cnt = 0;
            for (int d = -half_w; d <= half_w; ++d) {
                const int j = static_cast<int>(idx) + d;
                if (j >= 0 && j < static_cast<int>(in.size())) {
                    s += in[static_cast<size_t>(j)];
                    ++cnt;
                }
            }
            res[idx] = s / static_cast<double>(cnt);
        }
        return res;
    };

    const auto i_lp = smoothBox(smoothBox(i_raw, 4), 4);
    const auto q_lp = smoothBox(smoothBox(q_raw, 4), 4);

    const size_t e0 = std::min(num_env, static_cast<size_t>(t_start * env_fs));
    const size_t e1 = std::min(num_env, static_cast<size_t>(t_end * env_fs));
    if (e1 <= e0 + 20u) return out;

    const size_t m = e1 - e0;
    std::vector<double> env(m, 0.0);
    for (size_t k = 0u; k < m; ++k) {
        env[k] = std::hypot(i_lp[e0 + k], q_lp[e0 + k]);
    }

    // Fit exponential decay trend E_trend(t) = exp(a + b*t) via least squares on log(env)
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    size_t fit_n = 0u;
    for (size_t k = 0u; k < m; ++k) {
        if (env[k] > 1.0e-7) {
            const double t = static_cast<double>(k) / env_fs;
            const double y = std::log(env[k]);
            sx  += t;
            sy  += y;
            sxx += t * t;
            sxy += t * y;
            ++fit_n;
        }
    }
    if (fit_n < 10u) return out;

    const double fn = static_cast<double>(fit_n);
    const double slope = (fn * sxy - sx * sy) / std::max(1.0e-15, fn * sxx - sx * sx);
    const double inter = (sy - slope * sx) / fn;

    std::vector<float> ripple(m, 0.0f);
    double sum_r2 = 0.0;
    double r_min = std::numeric_limits<double>::max();
    double r_max = -std::numeric_limits<double>::max();
    double mean_norm = 0.0;

    std::vector<double> norm_env(m, 0.0);
    for (size_t k = 0u; k < m; ++k) {
        const double t = static_cast<double>(k) / env_fs;
        const double trend = std::exp(inter + slope * t);
        norm_env[k] = (trend > 1.0e-9) ? (env[k] / trend) : 1.0;
        mean_norm += norm_env[k];
    }
    mean_norm /= static_cast<double>(m);

    for (size_t k = 0u; k < m; ++k) {
        const double r = (norm_env[k] / std::max(mean_norm, 1.0e-9)) - 1.0;
        ripple[k] = static_cast<float>(r);
        sum_r2 += r * r;
        r_min = std::min(r_min, norm_env[k]);
        r_max = std::max(r_max, norm_env[k]);
    }

    out.mod_rms   = std::sqrt(sum_r2 / static_cast<double>(m));
    out.mod_depth = (r_max + r_min > 1.0e-9) ? ((r_max - r_min) / (r_max + r_min)) : 0.0;

    // Scan envelope beat spectrum in [0.75 Hz, 30.0 Hz]
    double best_p = 0.0;
    double best_f = 0.0;
    double sum_p  = 0.0;
    int bins = 0;
    for (double fb = 0.75; fb <= 30.0; fb += 0.25) {
        const double p = goertzelPower(ripple.data(), ripple.size(), env_fs, fb);
        sum_p += p;
        ++bins;
        if (p > best_p) {
            best_p = p;
            best_f = fb;
        }
    }
    const double avg_p = (bins > 0) ? (sum_p / static_cast<double>(bins)) : 1.0e-18;
    out.beat_peak_hz  = best_f;
    out.beat_peak_snr = best_p / std::max(avg_p, 1.0e-18);
    return out;
}

// ============================================================================
// Perrin et al. (1983) 3D Taylor Bell Profile (matching verify_fem)
// ============================================================================

std::vector<ProfileStation> buildPerrinTaylorBellProfile() {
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
    std::vector<ProfileStation> stations(n);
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
        const double ux = mode.phi[3u * i + 0u];
        const double uy = mode.phi[3u * i + 1u];
        const double ur = ux * ct + uy * st;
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

// ============================================================================
// TEST 1: Real 3D Perrin Bell vs. Cracked Bell Acoustics
// ============================================================================

bool runTest1PerrinBellAcoustics() {
    std::printf("\n=== TEST 1: Real 3D Perrin Bell vs. Cracked Bell Acoustics ===\n");

    HexMaterial bell_bronze;
    bell_bronze.E     = 103.0e9;
    bell_bronze.nu    = 0.34;
    bell_bronze.rho   = 8850.0;
    bell_bronze.q_inv = 1.5e-4;

    const auto stations = buildPerrinTaylorBellProfile();
    const uint32_t n_theta = 36u;
    HexMesh intact_bell = HexMesh::makeRevolvedShell(stations, n_theta, 1u, bell_bronze);

    ModalOptions opts;
    opts.num_modes   = 12u;
    opts.formulation = ElementFormulation::QM6_EAS9;
    opts.mass_form   = MassFormulation::Consistent;
    opts.free_free   = true;
    opts.tol         = 1.0e-9;

    const ModalResult intact_res = solveModal(intact_bell, {}, opts);
    if (!intact_res.success || intact_res.modes.size() < 10u) {
        std::printf("  ERROR: Intact bell FEM modal solve failed!\n");
        return false;
    }

    // Identify Hum (lowest m=2 pair) and Nominal (lowest m=4 pair) frequencies from FEM
    double f_hum = 0.0;
    double f_nominal = 0.0;
    for (const auto& md : intact_res.modes) {
        double dom = 0.0;
        const int m = classifyCircumferentialM(intact_bell, md, -0.01, 0.14, dom);
        if (dom < 0.5) continue;
        if (m == 2 && f_hum == 0.0) f_hum = md.freq_hz;
        if (m == 4 && f_nominal == 0.0) f_nominal = md.freq_hz;
    }

    // Create cracked bell: localized meridional crack at theta in [0, 2*pi/36), z < 120 mm
    HexMesh cracked_bell = intact_bell;
    uint32_t cracked_elems = 0u;
    for (auto& el : cracked_bell.elements) {
        Vec3d c{0.0, 0.0, 0.0};
        for (int a = 0; a < 8; ++a) c = c + cracked_bell.nodes[el.nodes[a]];
        c = c * 0.125;
        const double theta = std::atan2(c.y, c.x);
        if (theta >= 0.0 && theta < (2.0 * kPi / static_cast<double>(n_theta)) && c.z < 0.12) {
            el.mat.damage = 0.99;
            el.mat.q_inv  = 8.0e-3; // Realistic crack friction damping (keeps both split modes ringing to beat!)
            ++cracked_elems;
        }
    }

    ModalOptions crack_opts = opts;
    crack_opts.num_modes = 14u;
    const ModalResult cracked_res = solveModal(cracked_bell, {}, crack_opts);
    if (!cracked_res.success || cracked_res.modes.size() < 10u) {
        std::printf("  ERROR: Cracked bell FEM modal solve failed!\n");
        return false;
    }

    // Extract split Hum doublet from cracked bell (lowest 2 modes are the split m=2 Hum pair)
    const double f_hum_crack_lo = cracked_res.modes[0].freq_hz;
    const double f_hum_crack_hi = cracked_res.modes[1].freq_hz;
    const double f_hum_crack_mid = 0.5 * (f_hum_crack_lo + f_hum_crack_hi);
    const double expected_beat_hz = std::abs(f_hum_crack_hi - f_hum_crack_lo);

    // Strike the sound bow at theta = 19 deg (~0.33 rad) so BOTH split m=2 modes & m=4 Nominal excite strongly!
    const double hit_theta = 19.0 * (kPi / 180.0);
    const double bow_r     = stations[2].r_out;
    const double bow_z     = stations[2].z_out;
    const Vec3d hit_pos{bow_r * std::cos(hit_theta), bow_r * std::sin(hit_theta), bow_z};
    const Vec3d hit_norm{-std::cos(hit_theta), -std::sin(hit_theta), 0.0};

    constexpr uint32_t kFs = kDefaultSampleRate;
    constexpr size_t kNumSamples = kFs * 2u; // 2.0 seconds

    StrikeParams iron_strike;
    iron_strike.gain            = 0.70f;
    iron_strike.mallet_hardness = 0.95f; // Hard iron clapper (~0.22 ms)
    iron_strike.normalize_amps  = true;

    // 1a. Synthesize intact bell (iron clapper)
    ModalAudioEngine engine_intact(kFs);
    engine_intact.strikeMesh(intact_bell, intact_res, hit_pos, hit_norm, iron_strike);
    std::vector<float> wav_intact(kNumSamples, 0.0f);
    engine_intact.renderSamples(wav_intact.data(), kNumSamples);

    // 1b. Synthesize intact bell with soft wood mallet (2.0 ms) to verify mallet overtone tilt
    StrikeParams wood_strike = iron_strike;
    wood_strike.mallet_hardness = 0.0f; // Soft wood/felt mallet (2.0 ms)
    ModalAudioEngine engine_wood(kFs);
    engine_wood.strikeMesh(intact_bell, intact_res, hit_pos, hit_norm, wood_strike);
    std::vector<float> wav_wood(kNumSamples, 0.0f);
    engine_wood.renderSamples(wav_wood.data(), kNumSamples);

    // 1c. Synthesize cracked bell (iron clapper)
    ModalAudioEngine engine_cracked(kFs);
    engine_cracked.strikeMesh(cracked_bell, cracked_res, hit_pos, hit_norm, iron_strike);
    std::vector<float> wav_cracked(kNumSamples, 0.0f);
    engine_cracked.renderSamples(wav_cracked.data(), kNumSamples);

    // 1d. Verify deterministic WAV16 write + header sanity, then delete temp file immediately
    const std::string tmp_wav = "verify_audio_tmp_bell.wav";
    const bool wav_written = ModalAudioEngine::writeWav16(tmp_wav, wav_intact.data(), kNumSamples, kFs, 1u);
    bool wav_valid = false;
    if (wav_written) {
        std::ifstream ifs(tmp_wav, std::ios::binary | std::ios::ate);
        const auto file_size = ifs.tellg();
        ifs.seekg(0);
        char hdr[12]{};
        ifs.read(hdr, 12);
        const std::streamoff expected_size = 44 + static_cast<std::streamoff>(kNumSamples * 2u);
        wav_valid = (file_size == expected_size) &&
                    (std::memcmp(hdr, "RIFF", 4) == 0) &&
                    (std::memcmp(hdr + 8, "WAVE", 4) == 0);
        ifs.close();
        (void)std::remove(tmp_wav.c_str());
    }

    // Spectral verification via Goertzel on first 1.0 s
    const size_t spec_n = kFs;
    const double p_hum_iron  = goertzelPeakPower(wav_intact.data(), spec_n, kFs, f_hum, 4.0);
    const double p_nom_iron  = goertzelPeakPower(wav_intact.data(), spec_n, kFs, f_nominal, 6.0);
    const double p_floor_lo  = goertzelPower(wav_intact.data(), spec_n, kFs, 165.0);
    const double p_floor_mid = goertzelPower(wav_intact.data(), spec_n, kFs, 430.0);
    const double p_floor_hi  = goertzelPower(wav_intact.data(), spec_n, kFs, 1520.0);
    const double p_floor     = (p_floor_lo + p_floor_mid + p_floor_hi) / 3.0;

    const double snr_hum_db = powerToDb(p_hum_iron) - powerToDb(p_floor);
    const double snr_nom_db = powerToDb(p_nom_iron) - powerToDb(p_floor);

    // Mallet hardness tilt: compare Nominal/Hum power ratio (dB) between iron & wood
    const double p_hum_wood = goertzelPeakPower(wav_wood.data(), spec_n, kFs, f_hum, 4.0);
    const double p_nom_wood = goertzelPeakPower(wav_wood.data(), spec_n, kFs, f_nominal, 6.0);
    const double ratio_iron_db = powerToDb(p_nom_iron) - powerToDb(p_hum_iron);
    const double ratio_wood_db = powerToDb(p_nom_wood) - powerToDb(p_hum_wood);
    const double mallet_tilt_db = ratio_iron_db - ratio_wood_db;

    // Beating envelope analysis around Hum band
    const BeatingMetrics beat_intact  = measureBandBeating(wav_intact, kFs, f_hum, 0.08, 1.60);
    const BeatingMetrics beat_cracked = measureBandBeating(wav_cracked, kFs, f_hum_crack_mid, 0.08, 1.60);

    std::printf("  Intact Bell FEM: Hum=%.2f Hz, Nominal=%.2f Hz (solve=%.1f ms)\n",
                f_hum, f_nominal, intact_res.total_ms);
    std::printf("  Intact Spectrum: Hum SNR=%+.1f dB, Nominal SNR=%+.1f dB (WAV16 check=%s)\n",
                snr_hum_db, snr_nom_db, wav_valid ? "OK" : "FAIL");
    std::printf("  Mallet Tilt (Iron 0.2ms vs Wood 2.0ms): Nominal/Hum shift = %+.1f dB\n",
                mallet_tilt_db);
    std::printf("  Cracked Bell (%u hexes): Hum doublet = %.2f / %.2f Hz -> FEM delta_f = %.2f Hz\n",
                cracked_elems, f_hum_crack_lo, f_hum_crack_hi, expected_beat_hz);
    std::printf("  Hum Beating Envelope:\n");
    std::printf("    Intact : mod_rms=%.4f, depth=%.4f\n",
                beat_intact.mod_rms, beat_intact.mod_depth);
    std::printf("    Cracked: mod_rms=%.4f, depth=%.4f, measured beat=%.2f Hz (FEM=%.2f Hz, SNR=%.1fx)\n",
                beat_cracked.mod_rms, beat_cracked.mod_depth,
                beat_cracked.beat_peak_hz, expected_beat_hz, beat_cracked.beat_peak_snr);

    const bool peaks_ok   = (snr_hum_db > 30.0) && (snr_nom_db > 25.0);
    const bool mallet_ok  = (mallet_tilt_db > 15.0);
    const bool beating_ok = (beat_cracked.mod_rms > 0.12) &&
                            (beat_cracked.mod_rms > 4.0 * std::max(beat_intact.mod_rms, 1.0e-4)) &&
                            (std::abs(beat_cracked.beat_peak_hz - expected_beat_hz) <= 1.25);

    const bool pass = wav_valid && peaks_ok && mallet_ok && beating_ok;
    std::printf("  -> Test 1 Perrin Bell & Cracked Beating Acoustics: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// TEST 2: Annealed vs. Quenched Blade Timbre Shift
// ============================================================================

bool runTest2BladeTimbreShift() {
    std::printf("\n=== TEST 2: Annealed vs. Quenched Blade Timbre Shift ===\n");

    const double L = 0.250; // 250 mm
    const double W = 0.030; // 30 mm
    const double t = 0.005; // 5 mm

    // Annealed pearlite/ferrite steel: high dislocation internal friction (short dull ring)
    HexMaterial annealed_mat;
    annealed_mat.E     = 210.0e9;
    annealed_mat.nu    = 0.29;
    annealed_mat.rho   = 7850.0;
    annealed_mat.q_inv = 3.5e-3;

    // Quenched martensite steel: pinned dislocations, low internal friction (long bright crystalline ring)
    HexMaterial quenched_mat;
    quenched_mat.E     = 205.0e9;
    quenched_mat.nu    = 0.29;
    quenched_mat.rho   = 7800.0;
    quenched_mat.q_inv = 2.0e-4;

    HexMesh annealed_blade = HexMesh::makeBox(L, W, t, 20u, 4u, 1u, annealed_mat);
    HexMesh quenched_blade = HexMesh::makeBox(L, W, t, 20u, 4u, 1u, quenched_mat);

    ModalOptions opts;
    opts.num_modes   = 12u;
    opts.formulation = ElementFormulation::QM6_EAS9;
    opts.mass_form   = MassFormulation::Consistent;
    opts.free_free   = true;
    opts.tol         = 1.0e-9;

    const ModalResult res_ann = solveModal(annealed_blade, {}, opts);
    const ModalResult res_qnc = solveModal(quenched_blade, {}, opts);
    if (!res_ann.success || !res_qnc.success || res_ann.modes.size() < 6u || res_qnc.modes.size() < 6u) {
        std::printf("  ERROR: Blade FEM modal solve failed!\n");
        return false;
    }

    // Strike identically off-center on the flat face to excite bending + torsional overtones
    const Vec3d hit_pos{0.19 * L, 0.25 * W, t};
    const Vec3d hit_norm{0.0, 0.0, 1.0};

    constexpr uint32_t kFs = kDefaultSampleRate;
    constexpr size_t kNumSamples = kFs * 2u; // 2.0 s

    StrikeParams sp;
    sp.gain            = 0.65f;
    sp.mallet_hardness = 0.90f;
    sp.normalize_amps  = true;

    ModalAudioEngine eng_ann(kFs);
    eng_ann.strikeMesh(annealed_blade, res_ann, hit_pos, hit_norm, sp);
    std::vector<float> wav_ann(kNumSamples, 0.0f);
    eng_ann.renderSamples(wav_ann.data(), kNumSamples);

    ModalAudioEngine eng_qnc(kFs);
    eng_qnc.strikeMesh(quenched_blade, res_qnc, hit_pos, hit_norm, sp);
    std::vector<float> wav_qnc(kNumSamples, 0.0f);
    eng_qnc.renderSamples(wav_qnc.data(), kNumSamples);

    const double t60_ann = measureT60Seconds(wav_ann, kFs, 0.04, 1.80);
    const double t60_qnc = measureT60Seconds(wav_qnc, kFs, 0.04, 1.80);

    // Measure sustained spectral centroid in [0.15 s .. 0.83 s] (32768-pt FFT = 0.683 s)
    const size_t offset = static_cast<size_t>(0.15 * kFs);
    const size_t n_fft  = 32768u;
    const double cent_ann = computeSpectralCentroid(wav_ann.data() + offset, n_fft, kFs);
    const double cent_qnc = computeSpectralCentroid(wav_qnc.data() + offset, n_fft, kFs);

    const double t60_ann_theory = std::log(1000.0) / (kPi * annealed_mat.q_inv * res_ann.modes[0].freq_hz);
    const double t60_qnc_theory = std::log(1000.0) / (kPi * quenched_mat.q_inv * res_qnc.modes[0].freq_hz);

    std::printf("  Annealed Blade (q_inv=%.1e): f0=%.1f Hz | T60=%.3f s (f0 theory=%.2f s) | sustained centroid=%.1f Hz\n",
                annealed_mat.q_inv, res_ann.modes[0].freq_hz, t60_ann, t60_ann_theory, cent_ann);
    std::printf("  Quenched Blade (q_inv=%.1e): f0=%.1f Hz | T60=%.3f s (f0 theory=%.2f s) | sustained centroid=%.1f Hz\n",
                quenched_mat.q_inv, res_qnc.modes[0].freq_hz, t60_qnc, t60_qnc_theory, cent_qnc);
    std::printf("  Shifts: T60 ratio = %.2fx | brightness centroid shift = %+.1f Hz (%.2fx)\n",
                t60_qnc / std::max(t60_ann, 1.0e-6),
                cent_qnc - cent_ann,
                cent_qnc / std::max(cent_ann, 1.0e-6));

    const bool t60_ok        = (t60_ann > 0.1) && (t60_ann < 2.0) && (t60_qnc > 3.5 * t60_ann);
    const bool brightness_ok = (cent_qnc > cent_ann * 1.25) && (cent_qnc - cent_ann > 200.0);

    const bool pass = t60_ok && brightness_ok;
    std::printf("  -> Test 2 Annealed vs. Quenched Blade Timbre: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// TEST 3: Lock-Free Rapid-Fire Stress Test + Procedural Channels + Teardown
// ============================================================================

bool runTest3LockFreeStress() {
    std::printf("\n=== TEST 3: Lock-Free Rapid-Fire Stress Test (200+ Strikes + Steam + Pings) ===\n");

    constexpr uint32_t kFs = kDefaultSampleRate;

    // 3a. Verify Leidenfrost steam hiss & crystalline crack ping individually
    double steam_rms = 0.0;
    double ping_peak = 0.0;
    {
        ModalAudioEngine proc_eng(kFs);
        proc_eng.setQuenchHeatFlux(0.85f, -0.25f);
        std::vector<float> buf(kFs / 4u, 0.0f); // 0.25 s
        proc_eng.renderSamples(buf.data(), buf.size());
        double s2 = 0.0;
        for (float v : buf) s2 += static_cast<double>(v) * static_cast<double>(v);
        steam_rms = std::sqrt(s2 / static_cast<double>(buf.size()));

        proc_eng.setQuenchHeatFlux(0.0f);
        proc_eng.clearAllVoices();
        proc_eng.renderSamples(buf.data(), 2048u); // drain silence

        proc_eng.triggerCrackPing(1.0f, 4200.0f, 0.3f);
        proc_eng.renderSamples(buf.data(), 4096u);
        for (size_t i = 0u; i < 4096u; ++i) {
            ping_peak = std::max(ping_peak, static_cast<double>(std::abs(buf[i])));
        }
    }

    // 3b. Cross-thread lock-free rapid-fire stress test (Producer + Consumer threads)
    ModalAudioEngine engine(kFs);

    // Pre-build a 32-mode synthetic metallic spectrum (zero alloc in producer loop!)
    std::array<ModalModeParam, kMaxModes> full_bank{};
    for (uint32_t m = 0u; m < kMaxModes; ++m) {
        full_bank[m].freq_hz = 220.0f + 185.0f * static_cast<float>(m);
        full_bank[m].zeta    = 0.0002f + 0.00008f * static_cast<float>(m);
        full_bank[m].amp     = 1.0f / (1.0f + 0.15f * static_cast<float>(m));
    }

    std::atomic<bool> producer_done{false};
    std::atomic<uint32_t> strikes_sent{0u};
    std::atomic<uint32_t> pings_sent{0u};

    const auto t0 = std::chrono::steady_clock::now();

    std::thread producer([&]() {
        // Hammer with 220 overlapping strikes + continuous steam sweep + 44 crack pings + adversarial NaNs
        for (uint32_t i = 0u; i < 220u; ++i) {
            StrikeParams sp;
            sp.gain            = 1.6f; // Intentionally hot to exercise peak clipping guard!
            sp.mallet_hardness = static_cast<float>(i % 11u) * 0.1f;
            sp.pan             = -1.0f + 2.0f * static_cast<float>(i % 21u) / 20.0f;
            sp.normalize_amps  = true;

            // Vary frequencies slightly every few strikes to trigger both mode reuse AND voice stealing
            std::array<ModalModeParam, kMaxModes> modes = full_bank;
            if ((i % 13u) == 0u) {
                for (uint32_t m = 0u; m < kMaxModes; ++m) {
                    modes[m].freq_hz += 73.0f * static_cast<float>((i / 13u) % 5u);
                }
            }
            if ((i % 50u) == 0u) {
                // Inject adversarial NaN / Inf / >Nyquist mode entries to prove sanitization
                modes[0].freq_hz = std::numeric_limits<float>::quiet_NaN();
                modes[1].amp     = std::numeric_limits<float>::infinity();
                modes[2].freq_hz = 99999.0f;
            }

            // Wait-free retry spin if ring temporarily fills under burst
            while (!engine.strike(modes.data(), kMaxModes, sp)) {
                std::this_thread::yield();
            }
            strikes_sent.fetch_add(1u, std::memory_order_relaxed);

            const float flux = 0.5f + 0.5f * std::sin(static_cast<float>(i) * 0.15f);
            engine.setQuenchHeatFlux(flux, sp.pan);

            if ((i % 5u) == 0u) {
                while (!engine.triggerCrackPing(1.2f, 3200.0f + 120.0f * static_cast<float>(i % 25u), sp.pan)) {
                    std::this_thread::yield();
                }
                pings_sent.fetch_add(1u, std::memory_order_relaxed);
            }

            if ((i % 8u) == 0u) {
                std::this_thread::yield();
            }
        }
        engine.setQuenchHeatFlux(0.0f);
        producer_done.store(true, std::memory_order_release);
    });

    // Consumer thread renders stereo and mono blocks continuously while producer hammers queue
    uint64_t total_samples_checked = 0u;
    uint64_t non_finite_count      = 0u;
    uint64_t clip_violations       = 0u;
    float    max_abs_sample        = 0.0f;
    uint32_t blocks_rendered       = 0u;

    std::vector<float> stereo_buf(512u, 0.0f); // 256 stereo frames
    std::vector<float> mono_buf(256u, 0.0f);

    auto inspectBuffer = [&](const float* data, size_t count) {
        for (size_t i = 0u; i < count; ++i) {
            const float v = data[i];
            if (!std::isfinite(v)) {
                ++non_finite_count;
            } else {
                const float av = std::abs(v);
                if (av > 1.0f) ++clip_violations;
                if (av > max_abs_sample) max_abs_sample = av;
            }
        }
        total_samples_checked += count;
    };

    while (!producer_done.load(std::memory_order_acquire) || blocks_rendered < 120u) {
        engine.renderStereo(stereo_buf.data(), 256u);
        inspectBuffer(stereo_buf.data(), stereo_buf.size());

        engine.renderSamples(mono_buf.data(), 256u);
        inspectBuffer(mono_buf.data(), mono_buf.size());

        ++blocks_rendered;
    }

    producer.join();

    // Drain additional tail blocks to verify smooth decay after burst
    for (int t = 0; t < 40; ++t) {
        engine.renderStereo(stereo_buf.data(), 256u);
        inspectBuffer(stereo_buf.data(), stereo_buf.size());
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 3c. Exercise real-time waveOut lifecycle & safe clean teardown (tolerant of headless CI)
    const bool rt_started = engine.startRealtime();
    if (rt_started) {
        engine.setMasterGain(0.0f); // Silent during automated test run
        engine.triggerCrackPing(0.5f, 4000.0f);
        std::this_thread::sleep_for(std::chrono::milliseconds(35));
    }
    engine.stopRealtime();
    engine.stopRealtime(); // Idempotent double-stop safety check

    std::printf("  Procedural Channels: Leidenfrost steam RMS=%.4f | crack ping peak=%.4f\n",
                steam_rms, ping_peak);
    std::printf("  Rapid-Fire Burst: %u strikes + %u crack pings across threads in %.2f ms\n",
                strikes_sent.load(), pings_sent.load(), elapsed_ms);
    std::printf("  Checked %llu float samples: non_finite=%llu, |s|>1.0=%llu, max_abs=%.6f, active_modes=%u\n",
                static_cast<unsigned long long>(total_samples_checked),
                static_cast<unsigned long long>(non_finite_count),
                static_cast<unsigned long long>(clip_violations),
                max_abs_sample,
                engine.activeResonatorCount());
    std::printf("  Real-time waveOut teardown: %s (clean shutdown OK)\n",
                rt_started ? "opened & closed cleanly" : "headless/no device (graceful fallback)");

    const bool proc_ok   = (steam_rms > 0.01) && (ping_peak > 0.05);
    const bool stress_ok = (strikes_sent.load() >= 200u) &&
                           (non_finite_count == 0u) &&
                           (clip_violations == 0u) &&
                           (max_abs_sample > 0.50f) &&
                           (max_abs_sample <= 1.0f) &&
                           (!engine.isRealtimeRunning());

    const bool pass = proc_ok && stress_ok;
    std::printf("  -> Test 3 Lock-Free Rapid-Fire Stress & Teardown: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// TEST 4: Real 3D QM6 Anvil + Hammer + Stump + Billet Hot vs. Cold Forging
// ============================================================================

// Right-tapered impact-preserving window: keeps 100% weight on the t = 0 percussive attack
// and early ring (first 75% of window), then tapers smoothly to 0 with a half-Hann fade-out.
inline double impactWindowWeight(size_t i, size_t n) {
    const size_t flat_end = (n * 3u) / 4u;
    if (i < flat_end) return 1.0;
    const double u = static_cast<double>(i - flat_end) / static_cast<double>(std::max<size_t>(1u, n - flat_end - 1u));
    return 0.5 * (1.0 + std::cos(kPi * u));
}

double computeImpactSpectralCentroid(const float* samples, size_t n_fft, double sample_rate) {
    std::vector<double> re(n_fft, 0.0);
    std::vector<double> im(n_fft, 0.0);
    for (size_t i = 0u; i < n_fft; ++i) {
        re[i] = static_cast<double>(samples[i]) * impactWindowWeight(i, n_fft);
    }
    fftRadix2(re, im);

    double num = 0.0;
    double den = 0.0;
    const size_t half = n_fft / 2u;
    const double bin_hz = sample_rate / static_cast<double>(n_fft);
    for (size_t k = 1u; k < half; ++k) {
        const double mag = std::hypot(re[k], im[k]);
        num += (static_cast<double>(k) * bin_hz) * mag;
        den += mag;
    }
    return (den > 1.0e-18) ? (num / den) : 0.0;
}

double computeBandEnergy(const float* samples, size_t n_fft, double sample_rate,
                         double f_lo_hz, double f_hi_hz) {
    std::vector<double> re(n_fft, 0.0);
    std::vector<double> im(n_fft, 0.0);
    for (size_t i = 0u; i < n_fft; ++i) {
        re[i] = static_cast<double>(samples[i]) * impactWindowWeight(i, n_fft);
    }
    fftRadix2(re, im);

    double energy = 0.0;
    const size_t half = n_fft / 2u;
    const double bin_hz = sample_rate / static_cast<double>(n_fft);
    for (size_t k = 1u; k < half; ++k) {
        const double f = static_cast<double>(k) * bin_hz;
        if (f >= f_lo_hz && f <= f_hi_hz) {
            energy += re[k] * re[k] + im[k] * im[k];
        }
    }
    return energy / (static_cast<double>(n_fft) * static_cast<double>(n_fft));
}

bool runTest4ForgingAcoustics3D() {
    std::printf("\n=== TEST 4: Real 3D QM6 Anvil + Hammer + Billet Hot vs. Cold Forging Acoustics ===\n");

    ForgingAcoustics forge;
    if (!forge.initialize(16u, 8u)) {
        std::printf("  ERROR: ForgingAcoustics::initialize() failed!\n");
        return false;
    }

    const auto& anvil_res  = forge.anvilModes();
    const auto& hammer_res = forge.hammerModes();
    if (anvil_res.modes.empty() || hammer_res.modes.empty()) {
        std::printf("  ERROR: Empty anvil or hammer modal results!\n");
        return false;
    }

    const double anvil_f0  = anvil_res.modes[0].freq_hz;
    const double hammer_f0 = hammer_res.modes[0].freq_hz;
    const double solve_ms  = forge.totalSolveMs();

    std::printf("  3D QM6 London Anvil : %u hexes, %u DOFs, mass=%.1f kg, solve=%.2f ms\n",
                forge.anvilMesh().numElements(), anvil_res.num_dofs,
                forge.anvilMassKg(), forge.anvilSolveMs());
    std::printf("    Anvil modes [Hz]  :");
    for (size_t i = 0u; i < std::min<size_t>(8u, anvil_res.modes.size()); ++i) {
        std::printf(" %.1f", anvil_res.modes[i].freq_hz);
    }
    std::printf("\n");

    std::printf("  3D QM6 Hammer Head  : %u hexes, %u DOFs, mass=%.2f kg, solve=%.2f ms\n",
                forge.hammerMesh().numElements(), hammer_res.num_dofs,
                forge.hammerMassKg(), forge.hammerSolveMs());
    std::printf("    Hammer modes [Hz] :");
    for (size_t i = 0u; i < std::min<size_t>(6u, hammer_res.modes.size()); ++i) {
        std::printf(" %.1f", hammer_res.modes[i].freq_hz);
    }
    std::printf("\n");
    std::printf("  Combined QM6 solve  : %.2f ms (budget < 150 ms)\n", solve_ms);

    // Solve a real 3D QM6 carbon-steel forging billet (240 x 32 x 8 mm)
    HexMaterial billet_mat;
    billet_mat.E     = 208.0e9;
    billet_mat.nu    = 0.29;
    billet_mat.rho   = 7850.0;
    billet_mat.q_inv = 6.0e-4;
    HexMesh billet_mesh = HexMesh::makeBox(0.240, 0.032, 0.008, 16u, 3u, 1u, billet_mat);

    ModalOptions billet_opts;
    billet_opts.num_modes   = 10u;
    billet_opts.formulation = ElementFormulation::QM6_EAS9;
    billet_opts.mass_form   = MassFormulation::Consistent;
    billet_opts.free_free   = true;
    billet_opts.tol         = 1.0e-8;
    const ModalResult billet_res = solveModal(billet_mesh, {}, billet_opts);
    if (!billet_res.success || billet_res.modes.size() < 4u) {
        std::printf("  ERROR: Billet FEM modal solve failed!\n");
        return false;
    }

    constexpr uint32_t kFs = kDefaultSampleRate;
    constexpr size_t kRenderFrames = 32768u; // 0.683 s exact power-of-2 FFT window

    auto renderSingleBlow = [&](float temp_K, float hit_x_norm, bool flat_face, uint32_t seed,
                                uint32_t& out_active_modes) {
        ModalAudioEngine eng(kFs);
        const bool ok = forge.triggerBlow(eng, &billet_res, temp_K, hit_x_norm, 1.0f, flat_face, seed);
        std::vector<float> wav(kRenderFrames, 0.0f);
        eng.renderSamples(wav.data(), kRenderFrames);
        out_active_modes = eng.activeResonatorCount();
        (void)ok;
        return wav;
    };

    uint32_t active_hot = 0u, active_cherry = 0u, active_cold_face = 0u, active_cold_horn = 0u;
    const auto wav_hot       = renderSingleBlow(1373.0f, kAnvilHitCenterFace, true,  101u, active_hot);
    const auto wav_cherry    = renderSingleBlow(1023.0f, kAnvilHitCenterFace, true,  101u, active_cherry);
    const auto wav_cold_face = renderSingleBlow( 300.0f, kAnvilHitCenterFace, true,  101u, active_cold_face);
    const auto wav_cold_horn = renderSingleBlow( 300.0f, kAnvilHitHornTip,    false, 101u, active_cold_horn);

    // 1. Hot (1373 K) vs. Cherry-Red (1023 K) vs. Cold (300 K) spectral centroid & HF (> 1.5 kHz) energy
    //    Uses impact-preserving window starting at t = 0 (captures Hertzian contact transient + modal decay).
    constexpr size_t kSpecFrames = 16384u; // 0.341 s full impact + modal ring window
    const double cent_hot       = computeImpactSpectralCentroid(wav_hot.data(),       kSpecFrames, kFs);
    const double cent_cherry    = computeImpactSpectralCentroid(wav_cherry.data(),    kSpecFrames, kFs);
    const double cent_cold_face = computeImpactSpectralCentroid(wav_cold_face.data(), kSpecFrames, kFs);
    const double cent_cold_horn = computeImpactSpectralCentroid(wav_cold_horn.data(), kSpecFrames, kFs);
    const double centroid_ratio = cent_cold_face / std::max(cent_hot, 1.0e-6);

    const double hf_hot  = computeBandEnergy(wav_hot.data(),       kSpecFrames, kFs, 1500.0, 18000.0);
    const double hf_cold = computeBandEnergy(wav_cold_face.data(), kSpecFrames, kFs, 1500.0, 18000.0);
    const double hf_diff_db = powerToDb(hf_cold) - powerToDb(hf_hot);

    // 2. Horn vs. Center-Face modal ratio distinction (both 3D FEM coupling & rendered Goertzel peaks)
    const size_t n_cmp = std::min<size_t>(8u, anvil_res.modes.size());
    std::vector<double> face_vec(n_cmp, 0.0);
    std::vector<double> horn_vec(n_cmp, 0.0);
    double face_l2 = 0.0, horn_l2 = 0.0;
    for (size_t k = 0u; k < n_cmp; ++k) {
        const double fk = anvil_res.modes[k].freq_hz;
        const double pf = std::sqrt(goertzelPeakPower(wav_cold_face.data(), kRenderFrames, kFs, fk, 20.0));
        const double ph = std::sqrt(goertzelPeakPower(wav_cold_horn.data(), kRenderFrames, kFs, fk, 20.0));
        face_vec[k] = pf;
        horn_vec[k] = ph;
        face_l2 += pf * pf;
        horn_l2 += ph * ph;
    }
    face_l2 = std::max(1.0e-12, std::sqrt(face_l2));
    horn_l2 = std::max(1.0e-12, std::sqrt(horn_l2));
    double cos_sim = 0.0;
    double l1_diff = 0.0;
    for (size_t k = 0u; k < n_cmp; ++k) {
        const double fn = face_vec[k] / face_l2;
        const double hn = horn_vec[k] / horn_l2;
        cos_sim += fn * hn;
        l1_diff += std::abs(fn - hn);
    }
    const double modal_cos_dist = 1.0 - std::clamp(cos_sim, -1.0, 1.0);

    // 3. Layered rapid multi-blow sequence (verify additive polyphony, zero NaNs, zero clipping, waveOut teardown)
    uint64_t non_finite = 0u;
    uint64_t clip_viol  = 0u;
    float    max_abs    = 0.0f;

    auto inspectVec = [&](const std::vector<float>& v) {
        for (float s : v) {
            if (!std::isfinite(s)) {
                ++non_finite;
            } else {
                const float a = std::abs(s);
                if (a > 1.0f) ++clip_viol;
                if (a > max_abs) max_abs = a;
            }
        }
    };
    inspectVec(wav_hot);
    inspectVec(wav_cherry);
    inspectVec(wav_cold_face);
    inspectVec(wav_cold_horn);

    ModalAudioEngine multi_eng(kFs);
    std::vector<float> seq_buf(kFs / 4u, 0.0f); // 0.25 s per blow step
    uint32_t peak_active_modes = 0u;
    for (uint32_t b = 0u; b < 5u; ++b) {
        const float t_k = (b < 2u) ? 1373.0f : ((b == 2u) ? 1023.0f : 300.0f);
        const float x_n = (b == 4u) ? kAnvilHitHornTip : kAnvilHitCenterFace;
        forge.triggerBlow(multi_eng, &billet_res, t_k, x_n, 1.15f, (b != 4u), 200u + b);
        multi_eng.renderSamples(seq_buf.data(), seq_buf.size());
        peak_active_modes = std::max(peak_active_modes, multi_eng.activeResonatorCount());
        inspectVec(seq_buf);
    }

    const bool rt_started = multi_eng.startRealtime();
    if (rt_started) {
        multi_eng.setMasterGain(0.0f);
        forge.triggerBlow(multi_eng, &billet_res, 300.0f, kAnvilHitHornTip, 0.8f, false, 777u);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    multi_eng.stopRealtime();
    multi_eng.stopRealtime();

    std::printf("  Hot vs. Cold Spectral Contrast:\n");
    std::printf("    Hot  (1373 K, face) : centroid = %7.1f Hz | HF(>1.5kHz) = %+6.1f dB\n",
                cent_hot, powerToDb(hf_hot));
    std::printf("    Red  (1023 K, face) : centroid = %7.1f Hz\n", cent_cherry);
    std::printf("    Cold ( 300 K, face) : centroid = %7.1f Hz | HF(>1.5kHz) = %+6.1f dB\n",
                cent_cold_face, powerToDb(hf_cold));
    std::printf("    Cold ( 300 K, horn) : centroid = %7.1f Hz\n", cent_cold_horn);
    std::printf("    Contrast            : Cold/Hot centroid = %.2fx (>1.8x) | HF delta = %+.1f dB (>+6 dB)\n",
                centroid_ratio, hf_diff_db);
    std::printf("  Horn vs. Face Modal Ratios (8 QM6 anvil modes): cos_dist=%.4f, L1_diff=%.4f\n",
                modal_cos_dist, l1_diff);
    std::printf("  Safety & Polyphony  : peak_active_modes=%u (bank=%u), non_finite=%llu, |s|>1=%llu, max_abs=%.4f\n",
                peak_active_modes, kMaxModes,
                static_cast<unsigned long long>(non_finite),
                static_cast<unsigned long long>(clip_viol),
                max_abs);

    const bool fem_ok      = (anvil_f0 > 800.0) && (hammer_f0 > 2500.0) && (solve_ms < 150.0);
    const bool contrast_ok = (centroid_ratio > 1.8) && (hf_diff_db > 6.0) && (cent_cherry > cent_hot);
    const bool horn_ok     = (modal_cos_dist > 0.03) && (l1_diff > 0.15);
    const bool safety_ok   = (non_finite == 0u) && (clip_viol == 0u) && (max_abs > 0.10f) &&
                             (max_abs <= 1.0f) && (!multi_eng.isRealtimeRunning());

    const bool pass = fem_ok && contrast_ok && horn_ok && safety_ok;
    std::printf("  -> Test 4 3D QM6 Forging Acoustics (Hot vs. Cold & Horn vs. Face): %s\n",
                pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main() {
    std::printf("======================================================================\n");
    std::printf(" 3D Lock-Free Modal Audio Synthesizer Verification Suite\n");
    std::printf("======================================================================\n");

    const bool t1 = runTest1PerrinBellAcoustics();
    const bool t2 = runTest2BladeTimbreShift();
    const bool t3 = runTest3LockFreeStress();
    const bool t4 = runTest4ForgingAcoustics3D();

    std::printf("\n======================================================================\n");
    std::printf(" SUMMARY: Test1(Bell)=%s | Test2(Blade)=%s | Test3(Stress)=%s | Test4(Forging3D)=%s\n",
                t1 ? "PASS" : "FAIL",
                t2 ? "PASS" : "FAIL",
                t3 ? "PASS" : "FAIL",
                t4 ? "PASS" : "FAIL");
    std::printf("======================================================================\n");

    return (t1 && t2 && t3 && t4) ? 0 : 1;
}
