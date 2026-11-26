#include "engine/audio.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <thread>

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

namespace engine::audio {

namespace {

constexpr double kPi            = 3.141592653589793238462643383279502884;
constexpr double kTwoPi         = 2.0 * kPi;
constexpr double kInvSqrt2      = 0.707106781186547524400844362104849039;
constexpr double kMinZeta       = 1.0e-6;
constexpr double kMaxZeta       = 0.95;
constexpr double kSilenceEnergy = 1.0e-22; // -220 dB denormal flush threshold

constexpr uint32_t kCrackPingModes      = 4u;
constexpr uint32_t kMaxImpactTransients = 8u;

#ifdef _WIN32
constexpr uint32_t kWaveNumBuffers   = 3u;
constexpr uint32_t kWaveBufferFrames = 512u; // ~10.67 ms at 48 kHz
constexpr uint32_t kWaveChannels     = 2u;
#endif

inline float sanitizeFloat(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

inline double sanitizeDouble(double v, double fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

inline void constantPowerPan(double pan, double& out_l, double& out_r) noexcept {
    const double p = std::clamp(sanitizeDouble(pan, 0.0), -1.0, 1.0);
    const double angle = (p + 1.0) * (0.25 * kPi);
    out_l = std::cos(angle);
    out_r = std::sin(angle);
}

// Smooth C1 soft-clipping peak guard:
//   - Exactly linear for |x| <= 0.85 (zero distortion in nominal range)
//   - Smooth tanh saturation into [-1.0, 1.0] above 0.85
//   - Maps NaN/Inf safely to 0.0f
inline float softLimitSample(double x) noexcept {
    if (!std::isfinite(x)) {
        return 0.0f;
    }
    constexpr double kKnee     = 0.85;
    constexpr double kHeadroom = 1.0 - kKnee;
    const double ax = std::abs(x);
    if (ax <= kKnee) {
        return static_cast<float>(x);
    }
    const double limited = kKnee + kHeadroom * std::tanh((ax - kKnee) / kHeadroom);
    const double clamped = (limited > 1.0) ? 1.0 : limited;
    return static_cast<float>((x >= 0.0) ? clamped : -clamped);
}

// Compute half-sine mallet contact duration [seconds]:
//   mallet_hardness = 0.0 -> 2.0 ms (soft wood/felt)
//   mallet_hardness = 1.0 -> 0.2 ms (hard iron/steel)
inline double computeContactDurationSec(float mallet_hardness, float contact_ms_override) noexcept {
    if (std::isfinite(contact_ms_override) && contact_ms_override > 0.0f) {
        const double ms = std::clamp(static_cast<double>(contact_ms_override), 0.05, 5.0);
        return ms * 1.0e-3;
    }
    const double h = std::clamp(static_cast<double>(sanitizeFloat(mallet_hardness, 0.85f)), 0.0, 1.0);
    // Exponential sweep from 2.0 ms (h=0) down to 0.2 ms (h=1)
    return 2.0e-3 * std::pow(0.1, h);
}

// Deterministic xorshift32 PRNG returning noise in [-1, 1]
inline double nextNoiseSample(uint32_t& state) noexcept {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    // Map upper 24 bits to [-1.0, 1.0]
    constexpr double kScale = 1.0 / 8388608.0; // 2^-23
    const int32_t signed24 = static_cast<int32_t>(x >> 8) - 8388608;
    return static_cast<double>(signed24) * kScale;
}

// Cytomic Topology-Preserving Transform (TPT) State-Variable Filter
// Unconditionally stable under fast cutoff modulation.
struct SvfOutputs {
    double lp = 0.0;
    double bp = 0.0; // Unity-peak-gain bandpass
    double hp = 0.0;
};

struct TptSvf {
    double ic1eq = 0.0;
    double ic2eq = 0.0;

    void reset() noexcept {
        ic1eq = 0.0;
        ic2eq = 0.0;
    }

    SvfOutputs process(double v0, double g, double k) noexcept {
        const double a1 = 1.0 / (1.0 + g * (g + k));
        const double a2 = g * a1;
        const double a3 = g * a2;
        const double v3 = v0 - ic2eq;
        const double v1 = a1 * ic1eq + a2 * v3;
        const double v2 = ic2eq + a2 * ic1eq + a3 * v3;
        ic1eq = 2.0 * v1 - ic1eq;
        ic2eq = 2.0 * v2 - ic2eq;
        const double bp = k * v1;
        const double lp = v2;
        const double hp = v0 - bp - lp;
        return {lp, bp, hp};
    }

    // Unity-peak-gain bandpass output
    double processBandpass(double v0, double g, double k) noexcept {
        return process(v0, g, k).bp;
    }
};

// ============================================================================
// SPSC Lock-Free Command Ring Buffer
// ============================================================================

enum class CommandType : uint8_t {
    None = 0,
    Strike,
    CrackPing,
    ClearAll,
};

struct AudioCommand {
    CommandType type = CommandType::None;
    uint8_t num_modes = 0;
    uint8_t flags = 0; // bit 0: replace_bank
    uint8_t reserved = 0;

    float gain = 0.0f;
    float contact_sec = 0.0005f;
    float pan = 0.0f;
    float base_freq_hz = 3800.0f;

    // Broadband Hertzian impact transient & hot mill-scale crackle parameters
    float impact_click_gain  = 0.0f;
    float impact_bright_hz   = 4500.0f;
    float impact_decay_ms    = 0.8f;
    float scale_crackle_gain = 0.0f;
    uint32_t impact_seed     = 0u;

    std::array<ModalModeParam, kMaxModes> modes{};
};

static_assert((kQueueCapacity & (kQueueCapacity - 1u)) == 0u, "kQueueCapacity must be power of 2");

class SpscCommandQueue {
public:
    bool tryPush(const AudioCommand& cmd) noexcept {
        const uint32_t w = write_idx_.load(std::memory_order_relaxed);
        const uint32_t r = read_idx_.load(std::memory_order_acquire);
        if ((w - r) >= kQueueCapacity) {
            return false;
        }
        ring_[w & kMask] = cmd;
        write_idx_.store(w + 1u, std::memory_order_release);
        return true;
    }

    bool tryPop(AudioCommand& out_cmd) noexcept {
        const uint32_t r = read_idx_.load(std::memory_order_relaxed);
        const uint32_t w = write_idx_.load(std::memory_order_acquire);
        if (r == w) {
            return false;
        }
        out_cmd = ring_[r & kMask];
        read_idx_.store(r + 1u, std::memory_order_release);
        return true;
    }

private:
    static constexpr uint32_t kMask = kQueueCapacity - 1u;

    std::atomic<uint32_t> write_idx_{0u};
    uint8_t pad_write_[60]{}; // Cache-line separation without MSVC C4324 alignas warning
    std::atomic<uint32_t> read_idx_{0u};
    uint8_t pad_read_[60]{};
    std::array<AudioCommand, kQueueCapacity> ring_{};
};

// ============================================================================
// Complex-Phasor Modal Resonator & Active Mallet Pulse Structures
// ============================================================================

struct ModalResonator {
    bool   active  = false;
    double freq_hz = 0.0;
    double zeta    = 1.0e-4;
    double rot_re  = 1.0; // r * cos(omega_d * dt)
    double rot_im  = 0.0; // r * sin(omega_d * dt)
    double re      = 0.0; // Re(z[n])
    double im      = 0.0; // Im(z[n]) -> acoustic radiation output
    double pan_l   = kInvSqrt2;
    double pan_r   = kInvSqrt2;

    void configure(double f_hz, double z_damp, double dt, double p_l, double p_r) noexcept {
        freq_hz = f_hz;
        zeta    = std::clamp(z_damp, kMinZeta, kMaxZeta);
        const double omega0  = kTwoPi * freq_hz;
        const double sigma   = zeta * omega0;
        const double omega_d = omega0 * std::sqrt(std::max(0.0, 1.0 - zeta * zeta));
        const double r       = std::exp(-sigma * dt);
        const double theta   = omega_d * dt;
        rot_re = r * std::cos(theta);
        rot_im = r * std::sin(theta);
        pan_l  = p_l;
        pan_r  = p_r;
        active = true;
    }

    void reset() noexcept {
        active  = false;
        freq_hz = 0.0;
        zeta    = 1.0e-4;
        rot_re  = 1.0;
        rot_im  = 0.0;
        re      = 0.0;
        im      = 0.0;
        pan_l   = kInvSqrt2;
        pan_r   = kInvSqrt2;
    }

    double energy() const noexcept {
        return re * re + im * im;
    }
};

struct ActiveStrikePulse {
    bool     active        = false;
    uint32_t sample_idx    = 0u;
    uint32_t total_samples = 0u;
    double   inv_area      = 1.0;
    uint8_t  count         = 0u;
    std::array<uint8_t, kMaxModes> slot_idx{};
    std::array<double, kMaxModes>  drive_gain{};
};

// Zero-alloc real-time Hertzian metallic contact transient + hot mill-scale crackle voice
struct ImpactTransientVoice {
    bool     active             = false;
    uint32_t rng                = 0x517CC1B7u;
    double   pan_l              = kInvSqrt2;
    double   pan_r              = kInvSqrt2;

    // Broadband Hertzian contact transient (metallic crack vs. soft plastic squash)
    double   click_env          = 0.0;
    double   click_decay        = 0.95;
    double   click_bright_blend = 1.0; // 0 = damped plastic low-mid squash, 1 = crisp HF metallic crack
    double   click_g_main       = 0.25;
    double   click_g_hi         = 0.45;
    double   click_g_hp         = 0.12;
    uint32_t pulse_idx          = 0u;
    uint32_t pulse_len          = 0u;
    double   pulse_amp          = 0.0;
    TptSvf   svf_main{};
    TptSvf   svf_hi{};
    TptSvf   svf_hp{};

    // Hot mill-scale crackle / spark micro-pop burst
    double   crackle_env        = 0.0;
    double   crackle_decay      = 0.9995;
    double   crackle_pop_env    = 0.0;
    double   crackle_pop_decay  = 0.94;
    double   crackle_pop_g      = 0.30;
    TptSvf   svf_crackle{};

    void reset() noexcept {
        active             = false;
        click_env          = 0.0;
        pulse_idx          = 0u;
        pulse_len          = 0u;
        pulse_amp          = 0.0;
        crackle_env        = 0.0;
        crackle_pop_env    = 0.0;
        svf_main.reset();
        svf_hi.reset();
        svf_hp.reset();
        svf_crackle.reset();
    }

    double remainingEnergy() const noexcept {
        return click_env + crackle_env + crackle_pop_env + ((pulse_idx < pulse_len) ? std::abs(pulse_amp) : 0.0);
    }

    void trigger(double click_gain,
                 double bright_hz,
                 double decay_ms,
                 double crackle_gain,
                 double p_l,
                 double p_r,
                 double fs,
                 double dt,
                 uint32_t seed) noexcept {
        reset();
        pan_l = p_l;
        pan_r = p_r;
        rng   = (seed != 0u) ? seed : 0x517CC1B7u;

        const double max_fc = 0.40 * fs;
        const double fc_main = std::clamp(bright_hz, 180.0, std::min(9500.0, max_fc));
        const double fc_hi   = std::clamp(fc_main * 1.65, 500.0, std::min(10500.0, max_fc));
        const double fc_lp   = std::clamp(fc_main * 2.10, 1200.0, std::min(11500.0, max_fc));

        click_g_main = std::tan(kPi * fc_main * dt);
        click_g_hi   = std::tan(kPi * fc_hi * dt);
        click_g_hp   = std::tan(kPi * fc_lp * dt); // Band-limiting upper rolloff (keeps crack in 2-10 kHz)

        // Smooth blend from soft plastic squash (< 1300 Hz) to bright steel-on-steel crack (> 2800 Hz)
        click_bright_blend = std::clamp((fc_main - 1300.0) / 1500.0, 0.0, 1.0);

        if (click_gain > 1.0e-5) {
            const double tau_s = std::clamp(decay_ms, 0.15, 12.0) * 1.0e-3;
            click_env   = click_gain;
            click_decay = std::exp(-dt / tau_s);

            // Short Hertzian contact shockwave right at t = 0:
            //   bright steel impact -> sharp 0.25-0.45 ms bipolar snap
            //   soft hot squash     -> wider 1.8-3.0 ms smooth unipolar thump
            const double pulse_ms = 0.28 + 2.1 * (1.0 - click_bright_blend);
            pulse_len = std::clamp(static_cast<uint32_t>(std::llround(pulse_ms * 1.0e-3 * fs)), 4u, 240u);
            pulse_idx = 0u;
            pulse_amp = click_gain * (0.28 + 0.14 * click_bright_blend);
        }

        if (crackle_gain > 1.0e-5) {
            crackle_env       = crackle_gain;
            crackle_decay     = std::exp(-dt / 0.022); // ~22 ms crisp hot mill-scale spark cascade
            crackle_pop_env   = crackle_gain * 0.65;   // Initial flake-shatter micro-pop right at impact
            crackle_pop_decay = std::exp(-dt / 0.0009);
            const double fc_pop = std::clamp(3200.0 + 1800.0 * std::abs(nextNoiseSample(rng)), 1800.0, max_fc);
            crackle_pop_g     = std::tan(kPi * fc_pop * dt);
        }

        active = (click_env > 1.0e-5) || (crackle_env > 1.0e-5) || (pulse_len > 0u);
    }

    double step(double fs, double dt) noexcept {
        if (!active) return 0.0;

        double out = 0.0;

        // 1. Broadband Hertzian contact transient
        if (click_env > 1.0e-5 || pulse_idx < pulse_len) {
            const double n = nextNoiseSample(rng);
            const SvfOutputs main_out = svf_main.process(n, click_g_main, 1.0 / (0.85 + 0.85 * click_bright_blend));

            double shaped = 0.0;
            if (click_bright_blend > 0.01) {
                // Band-limited 2-10 kHz metallic Hertzian contact CRACK/CLINK (no harsh 15-24 kHz hiss)
                const SvfOutputs lim_out = svf_hp.process(n, click_g_hp, 0.85);
                const SvfOutputs hi_out  = svf_hi.process(lim_out.lp, click_g_hi, 1.0 / 1.8);
                const double metallic_crack = 0.28 * lim_out.bp + 0.65 * main_out.bp + 0.48 * hi_out.bp;
                const double plastic_squash = 0.62 * main_out.lp + 0.48 * main_out.bp;
                shaped = click_bright_blend * metallic_crack + (1.0 - click_bright_blend) * plastic_squash;
            } else {
                shaped = 0.62 * main_out.lp + 0.48 * main_out.bp;
            }

            out += click_env * shaped;
            click_env *= click_decay;
            if (click_env < 1.0e-6) {
                click_env = 0.0;
            }

            if (pulse_idx < pulse_len) {
                const double u = (static_cast<double>(pulse_idx) + 0.5) / static_cast<double>(pulse_len);
                const double sharp_bipole = std::sin(kTwoPi * u) * std::exp(-2.2 * u);
                const double soft_unipole = std::sin(kPi * u);
                const double wave = click_bright_blend * sharp_bipole + (1.0 - click_bright_blend) * soft_unipole;
                out += pulse_amp * wave;
                ++pulse_idx;
            }
        }

        // 2. Hot mill-scale crackle / spark pop cascade
        if (crackle_env > 1.0e-5 || crackle_pop_env > 1.0e-5) {
            const double u_rand = 0.5 * (nextNoiseSample(rng) + 1.0); // [0, 1]
            // Sparse Poisson-like spark micro-pops (~16-24 pops over ~55 ms)
            const double pop_prob = std::min(0.015, 0.0085 * std::clamp(crackle_env * 8.0, 0.15, 1.4));
            if (crackle_env > 1.0e-4 && u_rand < pop_prob) {
                const double pop_strength = 0.45 + 0.55 * std::abs(nextNoiseSample(rng));
                crackle_pop_env = std::max(crackle_pop_env, crackle_env * pop_strength);
                const double fc_pop = std::clamp(2600.0 + 4200.0 * std::abs(nextNoiseSample(rng)), 1600.0, 0.43 * fs);
                crackle_pop_g = std::tan(kPi * fc_pop * dt);
            }

            const double cn = nextNoiseSample(rng);
            const double bp = svf_crackle.processBandpass(cn, crackle_pop_g, 1.0 / 3.2);
            // Tiny crisp pops + very subtle dry oxide grit
            out += (0.85 * crackle_pop_env + 0.06 * crackle_env) * bp;

            crackle_env     *= crackle_decay;
            crackle_pop_env *= crackle_pop_decay;
            if (crackle_env < 1.0e-6) crackle_env = 0.0;
            if (crackle_pop_env < 1.0e-6) crackle_pop_env = 0.0;
        }

        if (click_env == 0.0 && pulse_idx >= pulse_len && crackle_env == 0.0 && crackle_pop_env == 0.0) {
            active = false;
        }
        return out;
    }
};

} // namespace

// ============================================================================
// ModalAudioEngine::Impl
// ============================================================================

struct ModalAudioEngine::Impl {
    uint32_t sample_rate = kDefaultSampleRate;
    double   dt          = 1.0 / static_cast<double>(kDefaultSampleRate);

    // Lock-free SPSC queue & atomic control parameters
    SpscCommandQueue queue;
    std::atomic<float>    quench_flux_target{0.0f};
    std::atomic<float>    quench_pan_target{0.0f};
    std::atomic<float>    master_gain{1.0f};
    std::atomic<uint64_t> dropped_commands{0u};
    std::atomic<uint32_t> active_resonators_telemetry{0u};

    // Audio-thread-owned resonator bank (64 complex-phasor modes)
    std::array<ModalResonator, kMaxModes> resonators{};
    std::array<ActiveStrikePulse, kMaxActivePulses> pulses{};
    std::array<ImpactTransientVoice, kMaxImpactTransients> transients{};
    uint32_t transient_counter = 1u;

    // Audio-thread-owned Leidenfrost quench steam hiss state
    uint32_t rng_state          = 0xA341316Cu;
    double   quench_flux_smooth = 0.0;
    double   quench_pan_smooth  = 0.0;
    double   bubble_env         = 0.0;
    TptSvf   hiss_svf{};
    TptSvf   boil_svf{};

    // Audio-thread-owned crystalline quench crack ping bank (4 high-Q modes)
    std::array<ModalResonator, kCrackPingModes> crack_modes{};
    uint32_t crack_click_remaining = 0u;
    double   crack_click_amp       = 0.0;
    double   crack_pan_l           = kInvSqrt2;
    double   crack_pan_r           = kInvSqrt2;

#ifdef _WIN32
    // Real-time Windows waveOut triple-buffered backend
    std::atomic<bool> rt_running{false};
    HWAVEOUT          hwo       = nullptr;
    HANDLE            rt_event  = nullptr;
    std::thread       rt_thread;
    std::array<WAVEHDR, kWaveNumBuffers> wave_headers{};
    std::array<std::array<int16_t, kWaveBufferFrames * kWaveChannels>, kWaveNumBuffers> pcm_buffers{};
    std::array<float, kWaveBufferFrames * kWaveChannels> rt_float_scratch{};
#endif

    explicit Impl(uint32_t fs) noexcept
        : sample_rate((fs >= 8000u && fs <= 192000u) ? fs : kDefaultSampleRate),
          dt(1.0 / static_cast<double>((fs >= 8000u && fs <= 192000u) ? fs : kDefaultSampleRate)) {}

    void clearAudioState() noexcept {
        for (auto& r : resonators) r.reset();
        for (auto& p : pulses) p.active = false;
        for (auto& t : transients) t.reset();
        for (auto& c : crack_modes) c.reset();
        crack_click_remaining = 0u;
        crack_click_amp = 0.0;
        hiss_svf.reset();
        boil_svf.reset();
        quench_flux_smooth = 0.0;
        bubble_env = 0.0;
        active_resonators_telemetry.store(0u, std::memory_order_relaxed);
    }

    void spawnImpactTransient(const AudioCommand& cmd, double pan_l, double pan_r) noexcept {
        const double click_gain   = std::clamp(static_cast<double>(sanitizeFloat(cmd.impact_click_gain, 0.0f)), 0.0, 2.0);
        const double crackle_gain = std::clamp(static_cast<double>(sanitizeFloat(cmd.scale_crackle_gain, 0.0f)), 0.0, 2.0);
        if (click_gain <= 1.0e-5 && crackle_gain <= 1.0e-5) {
            return;
        }

        // Find an inactive transient slot or steal the quietest active voice
        ImpactTransientVoice* slot = nullptr;
        double min_energy = std::numeric_limits<double>::max();
        for (auto& v : transients) {
            if (!v.active) {
                slot = &v;
                break;
            }
            const double e = v.remainingEnergy();
            if (e < min_energy) {
                min_energy = e;
                slot = &v;
            }
        }
        if (!slot) return;

        uint32_t seed = cmd.impact_seed;
        if (seed == 0u) {
            seed = 0x9E3779B9u ^ (transient_counter * 0x85EBCA6Bu);
        }
        ++transient_counter;

        const double bright_hz = static_cast<double>(sanitizeFloat(cmd.impact_bright_hz, 4500.0f));
        const double decay_ms  = static_cast<double>(sanitizeFloat(cmd.impact_decay_ms, 0.8f));
        slot->trigger(click_gain, bright_hz, decay_ms, crackle_gain, pan_l, pan_r,
                      static_cast<double>(sample_rate), dt, seed);
    }

    void handleStrike(const AudioCommand& cmd) noexcept {
        const bool replace_bank = (cmd.flags & 1u) != 0u;
        if (replace_bank) {
            for (auto& r : resonators) r.reset();
            for (auto& p : pulses) p.active = false;
        }

        double pan_l = kInvSqrt2;
        double pan_r = kInvSqrt2;
        constantPowerPan(static_cast<double>(cmd.pan), pan_l, pan_r);

        // Always inject any attached Hertzian contact transient & hot mill-scale crackle at t = 0
        spawnImpactTransient(cmd, pan_l, pan_r);

        const uint32_t count = std::min<uint32_t>(cmd.num_modes, kMaxModes);
        if (count == 0u) return;

        const double max_freq = 0.48 * static_cast<double>(sample_rate);
        const double strike_gain = std::clamp(static_cast<double>(sanitizeFloat(cmd.gain, 0.0f)), 0.0, 4.0);
        if (strike_gain <= 0.0) return;

        // Allocate a half-sine mallet contact pulse slot
        uint32_t pulse_samples = static_cast<uint32_t>(
            std::llround(static_cast<double>(cmd.contact_sec) * static_cast<double>(sample_rate)));
        pulse_samples = std::clamp(pulse_samples, 2u, 480u);

        double area = 0.0;
        for (uint32_t m = 0u; m < pulse_samples; ++m) {
            area += std::sin(kPi * (static_cast<double>(m) + 0.5) / static_cast<double>(pulse_samples));
        }
        const double inv_area = (area > 1.0e-12) ? (1.0 / area) : 1.0;

        // Find free pulse slot (or steal the pulse closest to finishing)
        ActiveStrikePulse* target_pulse = nullptr;
        uint32_t best_rem = std::numeric_limits<uint32_t>::max();
        for (auto& p : pulses) {
            if (!p.active) {
                target_pulse = &p;
                break;
            }
            const uint32_t rem = (p.total_samples > p.sample_idx) ? (p.total_samples - p.sample_idx) : 0u;
            if (rem < best_rem) {
                best_rem = rem;
                target_pulse = &p;
            }
        }
        if (!target_pulse) return;

        target_pulse->active        = false;
        target_pulse->sample_idx    = 0u;
        target_pulse->total_samples = pulse_samples;
        target_pulse->inv_area      = inv_area;
        target_pulse->count         = 0u;

        uint64_t claimed_mask = 0ull;

        for (uint32_t i = 0u; i < count; ++i) {
            const double f = static_cast<double>(sanitizeFloat(cmd.modes[i].freq_hz, 0.0f));
            const double z = std::clamp(static_cast<double>(sanitizeFloat(cmd.modes[i].zeta, 1.0e-4f)),
                                        kMinZeta, kMaxZeta);
            const double a = static_cast<double>(sanitizeFloat(cmd.modes[i].amp, 0.0f));
            if (f <= 5.0 || f >= max_freq || std::abs(a) < 1.0e-9) {
                continue;
            }

            // 1. Try to reuse an active slot matching this physical mode (not yet claimed by this strike)
            int chosen = -1;
            const double f_tol = std::max(0.25, 0.0005 * f);
            for (uint32_t s = 0u; s < kMaxModes; ++s) {
                if ((claimed_mask & (uint64_t{1} << s)) != 0ull) continue;
                const auto& r = resonators[s];
                if (!r.active) continue;
                const double df = std::abs(r.freq_hz - f);
                const double dz_rel = std::abs(r.zeta - z) / std::max(z, 1.0e-6);
                if (df <= f_tol && dz_rel <= 0.25) {
                    chosen = static_cast<int>(s);
                    break;
                }
            }

            // 2. Otherwise pick an inactive slot
            if (chosen < 0) {
                for (uint32_t s = 0u; s < kMaxModes; ++s) {
                    if ((claimed_mask & (uint64_t{1} << s)) != 0ull) continue;
                    if (!resonators[s].active) {
                        chosen = static_cast<int>(s);
                        break;
                    }
                }
            }

            // 3. Otherwise voice-steal the quietest unclaimed active slot
            if (chosen < 0) {
                double min_e = std::numeric_limits<double>::max();
                for (uint32_t s = 0u; s < kMaxModes; ++s) {
                    if ((claimed_mask & (uint64_t{1} << s)) != 0ull) continue;
                    const double e = resonators[s].energy();
                    if (e < min_e) {
                        min_e = e;
                        chosen = static_cast<int>(s);
                    }
                }
            }

            if (chosen < 0) continue;

            const uint32_t slot = static_cast<uint32_t>(chosen);
            claimed_mask |= (uint64_t{1} << slot);

            auto& res = resonators[slot];
            const bool reusing_same_mode = res.active &&
                                           (std::abs(res.freq_hz - f) <= f_tol) &&
                                           (std::abs(res.zeta - z) / std::max(z, 1.0e-6) <= 0.25);
            if (!reusing_same_mode) {
                res.re = 0.0;
                res.im = 0.0;
            }
            res.configure(f, z, dt, pan_l, pan_r);

            const uint8_t idx = target_pulse->count;
            target_pulse->slot_idx[idx]   = static_cast<uint8_t>(slot);
            target_pulse->drive_gain[idx] = a * strike_gain;
            target_pulse->count           = static_cast<uint8_t>(idx + 1u);
        }

        if (target_pulse->count > 0u) {
            target_pulse->active = true;
        }
    }

    void handleCrackPing(const AudioCommand& cmd) noexcept {
        const double intensity = std::clamp(static_cast<double>(sanitizeFloat(cmd.gain, 1.0f)), 0.0, 2.0);
        if (intensity <= 0.0) return;

        const double f0 = std::clamp(static_cast<double>(sanitizeFloat(cmd.base_freq_hz, 3800.0f)),
                                     1000.0, 9500.0);
        constantPowerPan(static_cast<double>(cmd.pan), crack_pan_l, crack_pan_r);

        constexpr double kRatios[kCrackPingModes] = {1.00, 1.47, 2.19, 2.83};
        constexpr double kZetas[kCrackPingModes]  = {0.0010, 0.0013, 0.0018, 0.0024};
        constexpr double kAmps[kCrackPingModes]   = {0.26, 0.20, 0.14, 0.09};
        const double max_freq = 0.45 * static_cast<double>(sample_rate);

        for (uint32_t k = 0u; k < kCrackPingModes; ++k) {
            const double fk = f0 * kRatios[k];
            if (fk >= max_freq) {
                continue;
            }
            auto& cm = crack_modes[k];
            const bool same_freq = cm.active && std::abs(cm.freq_hz - fk) < 5.0;
            if (!same_freq) {
                cm.re = 0.0;
                cm.im = 0.0;
            }
            cm.configure(fk, kZetas[k], dt, crack_pan_l, crack_pan_r);
            // Direct brittle impulse injection into real component
            cm.re += kAmps[k] * intensity;
        }

        // Ultra-short 3-sample crystalline micro-snap transient
        crack_click_remaining = 3u;
        crack_click_amp       = 0.18 * intensity;
    }

    void drainCommands() noexcept {
        AudioCommand cmd;
        while (queue.tryPop(cmd)) {
            switch (cmd.type) {
                case CommandType::Strike:
                    handleStrike(cmd);
                    break;
                case CommandType::CrackPing:
                    handleCrackPing(cmd);
                    break;
                case CommandType::ClearAll:
                    clearAudioState();
                    break;
                case CommandType::None:
                default:
                    break;
            }
        }
    }

    // Core sample-accurate stereo frame generator (runs in chunks so queue latency stays < 1.3 ms)
    void renderBlock(float* out_buf, size_t num_frames, bool stereo) noexcept {
        if (!out_buf || num_frames == 0u) {
            return;
        }

        constexpr size_t kSubBlock = 64u;
        const double flux_slew_alpha   = 1.0 - std::exp(-dt / 0.005); // 5 ms smoothing
        const double bubble_lp_alpha   = 1.0 - std::exp(-dt / 0.012); // ~13 Hz bubble envelope
        const double inv_fs            = dt;

        size_t offset = 0u;
        while (offset < num_frames) {
            drainCommands();

            const size_t chunk = std::min(kSubBlock, num_frames - offset);
            const double target_flux = std::clamp(
                static_cast<double>(sanitizeFloat(quench_flux_target.load(std::memory_order_relaxed), 0.0f)),
                0.0, 1.0);
            const double target_qpan = std::clamp(
                static_cast<double>(sanitizeFloat(quench_pan_target.load(std::memory_order_relaxed), 0.0f)),
                -1.0, 1.0);
            const double gain_master = std::clamp(
                static_cast<double>(sanitizeFloat(master_gain.load(std::memory_order_relaxed), 1.0f)),
                0.0, 4.0);

            for (size_t f = 0u; f < chunk; ++f) {
                // 1. Accumulate active half-sine mallet contact drives into per-slot drive buffer
                std::array<double, kMaxModes> drive_buf{};
                uint64_t driven_mask = 0ull;

                for (auto& p : pulses) {
                    if (!p.active) continue;
                    const double phase = kPi * (static_cast<double>(p.sample_idx) + 0.5) /
                                         static_cast<double>(p.total_samples);
                    const double w = std::sin(phase) * p.inv_area;
                    for (uint8_t j = 0u; j < p.count; ++j) {
                        const uint8_t s = p.slot_idx[j];
                        drive_buf[s] += p.drive_gain[j] * w;
                        driven_mask |= (uint64_t{1} << s);
                    }
                    if (++p.sample_idx >= p.total_samples) {
                        p.active = false;
                    }
                }

                // 2. Step up to 64 complex-phasor 3D modal resonators
                double sum_l = 0.0;
                double sum_r = 0.0;

                for (uint32_t s = 0u; s < kMaxModes; ++s) {
                    auto& r = resonators[s];
                    if (!r.active) continue;

                    const double drv = drive_buf[s];
                    const double nr  = r.re * r.rot_re - r.im * r.rot_im + drv;
                    const double ni  = r.re * r.rot_im + r.im * r.rot_re;
                    r.re = nr;
                    r.im = ni;

                    sum_l += ni * r.pan_l;
                    sum_r += ni * r.pan_r;

                    if (((driven_mask & (uint64_t{1} << s)) == 0ull) && (nr * nr + ni * ni < kSilenceEnergy)) {
                        r.re = 0.0;
                        r.im = 0.0;
                        r.active = false;
                    }
                }

                // 2b. Broadband Hertzian metallic contact transients & hot mill-scale crackle bursts
                const double fs_d = static_cast<double>(sample_rate);
                for (auto& tv : transients) {
                    if (!tv.active) continue;
                    const double ts = tv.step(fs_d, dt);
                    sum_l += ts * tv.pan_l;
                    sum_r += ts * tv.pan_r;
                }

                // 3. Leidenfrost quench steam hiss channel (bandpass noise modulated by heat flux)
                quench_flux_smooth += flux_slew_alpha * (target_flux - quench_flux_smooth);
                quench_pan_smooth  += flux_slew_alpha * (target_qpan - quench_pan_smooth);

                if (quench_flux_smooth > 1.0e-5) {
                    const double noise = nextNoiseSample(rng_state);
                    const double fc_hiss = std::min(0.40 * static_cast<double>(sample_rate),
                                                    1600.0 + 2800.0 * quench_flux_smooth);
                    const double fc_boil = std::min(0.35 * static_cast<double>(sample_rate),
                                                    420.0 + 680.0 * quench_flux_smooth);
                    const double g_hiss = std::tan(kPi * fc_hiss * inv_fs);
                    const double g_boil = std::tan(kPi * fc_boil * inv_fs);

                    const double bp_hiss = hiss_svf.processBandpass(noise, g_hiss, 1.0 / 1.4);
                    const double bp_boil = boil_svf.processBandpass(noise, g_boil, 1.0 / 1.8);

                    const double mod_noise = std::abs(nextNoiseSample(rng_state));
                    bubble_env += bubble_lp_alpha * (mod_noise - bubble_env);

                    const double steam = quench_flux_smooth *
                                         (0.24 * bp_hiss + 0.14 * (0.4 + 0.6 * bubble_env) * bp_boil);
                    double ql = kInvSqrt2;
                    double qr = kInvSqrt2;
                    constantPowerPan(quench_pan_smooth, ql, qr);
                    sum_l += steam * ql;
                    sum_r += steam * qr;
                } else if (target_flux == 0.0 && quench_flux_smooth > 0.0) {
                    quench_flux_smooth = 0.0;
                    hiss_svf.reset();
                    boil_svf.reset();
                    bubble_env = 0.0;
                }

                // 4. Crystalline quench crack *ping* channel
                for (uint32_t k = 0u; k < kCrackPingModes; ++k) {
                    auto& cm = crack_modes[k];
                    if (!cm.active) continue;
                    const double nr = cm.re * cm.rot_re - cm.im * cm.rot_im;
                    const double ni = cm.re * cm.rot_im + cm.im * cm.rot_re;
                    cm.re = nr;
                    cm.im = ni;
                    sum_l += ni * cm.pan_l;
                    sum_r += ni * cm.pan_r;
                    if (nr * nr + ni * ni < kSilenceEnergy) {
                        cm.re = 0.0;
                        cm.im = 0.0;
                        cm.active = false;
                    }
                }
                if (crack_click_remaining > 0u) {
                    const double snap = crack_click_amp * nextNoiseSample(rng_state);
                    sum_l += snap * crack_pan_l;
                    sum_r += snap * crack_pan_r;
                    crack_click_amp *= 0.55;
                    --crack_click_remaining;
                }

                // 5. Master gain + soft-limiting peak guard (guaranteed finite, |s| <= 1.0)
                const size_t idx = offset + f;
                if (stereo) {
                    out_buf[2u * idx + 0u] = softLimitSample(sum_l * gain_master);
                    out_buf[2u * idx + 1u] = softLimitSample(sum_r * gain_master);
                } else {
                    // Constant-power mono downmix: at pan=0, pan_l=pan_r=1/sqrt(2), so inv_sqrt2*(L+R) = 1.0*s
                    const double mono = kInvSqrt2 * (sum_l + sum_r) * gain_master;
                    out_buf[idx] = softLimitSample(mono);
                }
            }

            offset += chunk;
        }

        // Update active resonator count telemetry
        uint32_t active_cnt = 0u;
        for (const auto& r : resonators) {
            if (r.active) ++active_cnt;
        }
        active_resonators_telemetry.store(active_cnt, std::memory_order_relaxed);
    }

#ifdef _WIN32
    void realtimeWorkerLoop() noexcept {
        // Fill and submit all 3 buffers initially
        for (uint32_t b = 0u; b < kWaveNumBuffers; ++b) {
            if (!rt_running.load(std::memory_order_acquire)) {
                return;
            }
            fillAndSubmitWaveBuffer(b);
        }

        while (rt_running.load(std::memory_order_acquire)) {
            (void)WaitForSingleObject(rt_event, 25u);
            if (!rt_running.load(std::memory_order_acquire)) {
                break;
            }
            for (uint32_t b = 0u; b < kWaveNumBuffers; ++b) {
                if ((wave_headers[b].dwFlags & WHDR_DONE) != 0u) {
                    if (!rt_running.load(std::memory_order_acquire)) {
                        break;
                    }
                    fillAndSubmitWaveBuffer(b);
                }
            }
        }
    }

    void fillAndSubmitWaveBuffer(uint32_t buf_idx) noexcept {
        renderBlock(rt_float_scratch.data(), kWaveBufferFrames, true);
        auto& pcm = pcm_buffers[buf_idx];
        constexpr size_t kTotalSamples = static_cast<size_t>(kWaveBufferFrames) * kWaveChannels;
        for (size_t i = 0u; i < kTotalSamples; ++i) {
            const float s = std::clamp(rt_float_scratch[i], -1.0f, 1.0f);
            const long v = std::lround(s * 32767.0f);
            pcm[i] = static_cast<int16_t>(std::clamp(v, -32768L, 32767L));
        }
        wave_headers[buf_idx].dwFlags &= ~static_cast<DWORD>(WHDR_DONE);
        (void)waveOutWrite(hwo, &wave_headers[buf_idx], sizeof(WAVEHDR));
    }
#endif
};

// ============================================================================
// ModalAudioEngine Public Methods
// ============================================================================

ModalAudioEngine::ModalAudioEngine(uint32_t sample_rate)
    : sample_rate_((sample_rate >= 8000u && sample_rate <= 192000u) ? sample_rate : kDefaultSampleRate),
      impl_(std::make_unique<Impl>(sample_rate_)) {}

ModalAudioEngine::~ModalAudioEngine() {
    stopRealtime();
}

bool ModalAudioEngine::strike(const ModalModeParam* modes,
                              uint32_t num_modes,
                              const StrikeParams& params) noexcept {
    const float click_gain   = std::clamp(sanitizeFloat(params.impact_click_gain, 0.0f), 0.0f, 2.0f);
    const float crackle_gain = std::clamp(sanitizeFloat(params.scale_crackle_gain, 0.0f), 0.0f, 2.0f);
    const bool  has_transient = (click_gain > 1.0e-5f) || (crackle_gain > 1.0e-5f);

    if ((!modes || num_modes == 0u) && !has_transient) {
        return false;
    }

    AudioCommand cmd{};
    cmd.type               = CommandType::Strike;
    cmd.flags              = params.replace_bank ? 1u : 0u;
    cmd.gain               = std::clamp(sanitizeFloat(params.gain, 0.65f), 0.0f, 4.0f);
    cmd.contact_sec        = static_cast<float>(computeContactDurationSec(params.mallet_hardness,
                                                                          params.contact_ms_override));
    cmd.pan                = std::clamp(sanitizeFloat(params.pan, 0.0f), -1.0f, 1.0f);
    cmd.impact_click_gain  = click_gain;
    cmd.impact_bright_hz   = std::clamp(sanitizeFloat(params.impact_bright_hz, 4500.0f), 150.0f, 18000.0f);
    cmd.impact_decay_ms    = std::clamp(sanitizeFloat(params.impact_decay_ms, 0.8f), 0.15f, 12.0f);
    cmd.scale_crackle_gain = crackle_gain;
    cmd.impact_seed        = params.impact_seed;

    const double max_freq = 0.48 * static_cast<double>(sample_rate_);

    // Select up to kMaxModes valid modes (if > 64, keep the 64 strongest |amp| modes, zero heap alloc)
    uint32_t selected = 0u;
    if (modes && num_modes > 0u) {
        for (uint32_t i = 0u; i < num_modes; ++i) {
            const float f = sanitizeFloat(modes[i].freq_hz, 0.0f);
            const float z = std::clamp(sanitizeFloat(modes[i].zeta, 1.0e-4f),
                                       static_cast<float>(kMinZeta), static_cast<float>(kMaxZeta));
            const float a = sanitizeFloat(modes[i].amp, 0.0f);
            if (f <= 5.0f || static_cast<double>(f) >= max_freq || std::abs(a) < 1.0e-9f) {
                continue;
            }
            if (selected < kMaxModes) {
                cmd.modes[selected++] = {f, z, a};
            } else {
                // Replace weakest selected mode if incoming mode is stronger
                uint32_t min_idx = 0u;
                float min_abs = std::abs(cmd.modes[0].amp);
                for (uint32_t j = 1u; j < kMaxModes; ++j) {
                    const float aj = std::abs(cmd.modes[j].amp);
                    if (aj < min_abs) {
                        min_abs = aj;
                        min_idx = j;
                    }
                }
                if (std::abs(a) > min_abs) {
                    cmd.modes[min_idx] = {f, z, a};
                }
            }
        }
    }

    if (selected == 0u && !has_transient) {
        return false;
    }

    if (selected > 0u && params.normalize_amps && !params.preserve_relative_gain) {
        double sum_abs = 0.0;
        for (uint32_t i = 0u; i < selected; ++i) {
            sum_abs += std::abs(static_cast<double>(cmd.modes[i].amp));
        }
        if (sum_abs > 1.0e-12) {
            const double inv_sum = 1.0 / sum_abs;
            for (uint32_t i = 0u; i < selected; ++i) {
                cmd.modes[i].amp = static_cast<float>(static_cast<double>(cmd.modes[i].amp) * inv_sum);
            }
        }
    }

    cmd.num_modes = static_cast<uint8_t>(selected);

    if (!impl_->queue.tryPush(cmd)) {
        impl_->dropped_commands.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    return true;
}

bool ModalAudioEngine::strike(const engine::fem3d::ModalResult& modal,
                              const std::vector<double>& hit_amplitudes,
                              const StrikeParams& params) noexcept {
    if (!modal.success || modal.modes.empty()) {
        return false;
    }

    const size_t n = modal.modes.size();
    const bool has_amps = (hit_amplitudes.size() >= n);

    // Build fixed-size stack array of up to kMaxModes (selecting strongest if n > kMaxModes)
    std::array<ModalModeParam, kMaxModes> buf{};
    uint32_t selected = 0u;
    const double max_freq = 0.48 * static_cast<double>(sample_rate_);

    for (size_t i = 0u; i < n; ++i) {
        const double f = modal.modes[i].freq_hz;
        const double z = modal.modes[i].zeta;
        const double a = has_amps ? hit_amplitudes[i] : 1.0;
        if (!std::isfinite(f) || !std::isfinite(z) || !std::isfinite(a)) continue;
        if (f <= 5.0 || f >= max_freq || std::abs(a) < 1.0e-9) continue;

        const ModalModeParam mp{
            static_cast<float>(f),
            static_cast<float>(std::clamp(z, kMinZeta, kMaxZeta)),
            static_cast<float>(a)
        };
        if (selected < kMaxModes) {
            buf[selected++] = mp;
        } else {
            uint32_t min_idx = 0u;
            float min_abs = std::abs(buf[0].amp);
            for (uint32_t j = 1u; j < kMaxModes; ++j) {
                const float aj = std::abs(buf[j].amp);
                if (aj < min_abs) {
                    min_abs = aj;
                    min_idx = j;
                }
            }
            if (std::abs(mp.amp) > min_abs) {
                buf[min_idx] = mp;
            }
        }
    }

    if (selected == 0u) {
        return false;
    }
    return strike(buf.data(), selected, params);
}

bool ModalAudioEngine::strikeMesh(const engine::fem3d::HexMesh& mesh,
                                  const engine::fem3d::ModalResult& modal,
                                  engine::fem3d::Vec3d hit_pos,
                                  engine::fem3d::Vec3d hit_normal,
                                  const StrikeParams& params) noexcept {
    if (!modal.success || modal.modes.empty()) {
        return false;
    }

    std::array<ModalModeParam, kMaxModes> buf{};
    uint32_t selected = 0u;
    const double max_freq = 0.48 * static_cast<double>(sample_rate_);

    for (size_t i = 0u; i < modal.modes.size(); ++i) {
        const auto& mode = modal.modes[i];
        if (!std::isfinite(mode.freq_hz) || mode.freq_hz <= 5.0 || mode.freq_hz >= max_freq) {
            continue;
        }
        const double a = engine::fem3d::computeHitAmplitude(mesh, mode, hit_pos, hit_normal);
        if (!std::isfinite(a) || std::abs(a) < 1.0e-9) {
            continue;
        }
        const ModalModeParam mp{
            static_cast<float>(mode.freq_hz),
            static_cast<float>(std::clamp(mode.zeta, kMinZeta, kMaxZeta)),
            static_cast<float>(a)
        };
        if (selected < kMaxModes) {
            buf[selected++] = mp;
        } else {
            uint32_t min_idx = 0u;
            float min_abs = std::abs(buf[0].amp);
            for (uint32_t j = 1u; j < kMaxModes; ++j) {
                const float aj = std::abs(buf[j].amp);
                if (aj < min_abs) {
                    min_abs = aj;
                    min_idx = j;
                }
            }
            if (std::abs(mp.amp) > min_abs) {
                buf[min_idx] = mp;
            }
        }
    }

    if (selected == 0u) {
        return false;
    }
    return strike(buf.data(), selected, params);
}

void ModalAudioEngine::setQuenchHeatFlux(float heat_flux_01, float pan) noexcept {
    const float flux = std::clamp(sanitizeFloat(heat_flux_01, 0.0f), 0.0f, 1.0f);
    const float p    = std::clamp(sanitizeFloat(pan, 0.0f), -1.0f, 1.0f);
    impl_->quench_flux_target.store(flux, std::memory_order_relaxed);
    impl_->quench_pan_target.store(p, std::memory_order_relaxed);
}

bool ModalAudioEngine::triggerCrackPing(float intensity,
                                        float base_freq_hz,
                                        float pan) noexcept {
    AudioCommand cmd{};
    cmd.type         = CommandType::CrackPing;
    cmd.gain         = std::clamp(sanitizeFloat(intensity, 1.0f), 0.0f, 2.0f);
    cmd.base_freq_hz = std::clamp(sanitizeFloat(base_freq_hz, 3800.0f), 1000.0f, 9500.0f);
    cmd.pan          = std::clamp(sanitizeFloat(pan, 0.0f), -1.0f, 1.0f);
    if (!impl_->queue.tryPush(cmd)) {
        impl_->dropped_commands.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    return true;
}

bool ModalAudioEngine::clearAllVoices() noexcept {
    AudioCommand cmd{};
    cmd.type = CommandType::ClearAll;
    if (!impl_->queue.tryPush(cmd)) {
        impl_->dropped_commands.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    return true;
}

void ModalAudioEngine::setMasterGain(float gain) noexcept {
    impl_->master_gain.store(std::clamp(sanitizeFloat(gain, 1.0f), 0.0f, 4.0f),
                             std::memory_order_relaxed);
}

float ModalAudioEngine::masterGain() const noexcept {
    return impl_->master_gain.load(std::memory_order_relaxed);
}

uint64_t ModalAudioEngine::droppedCommands() const noexcept {
    return impl_->dropped_commands.load(std::memory_order_relaxed);
}

uint32_t ModalAudioEngine::activeResonatorCount() const noexcept {
    return impl_->active_resonators_telemetry.load(std::memory_order_relaxed);
}

void ModalAudioEngine::renderSamples(float* out_mono, size_t num_frames) noexcept {
    impl_->renderBlock(out_mono, num_frames, false);
}

void ModalAudioEngine::renderStereo(float* out_interleaved, size_t num_frames) noexcept {
    impl_->renderBlock(out_interleaved, num_frames, true);
}

bool ModalAudioEngine::startRealtime() {
#ifdef _WIN32
    if (impl_->rt_running.load(std::memory_order_acquire)) {
        return true;
    }

    impl_->rt_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!impl_->rt_event) {
        return false;
    }

    WAVEFORMATEX wfx{};
    wfx.wFormatTag      = WAVE_FORMAT_PCM;
    wfx.nChannels       = static_cast<WORD>(kWaveChannels);
    wfx.nSamplesPerSec  = static_cast<DWORD>(sample_rate_);
    wfx.wBitsPerSample  = 16u;
    wfx.nBlockAlign     = static_cast<WORD>(wfx.nChannels * (wfx.wBitsPerSample / 8u));
    wfx.nAvgBytesPerSec = wfx.nSamplesPerSec * wfx.nBlockAlign;
    wfx.cbSize          = 0u;

    const MMRESULT open_res = waveOutOpen(
        &impl_->hwo,
        WAVE_MAPPER,
        &wfx,
        reinterpret_cast<DWORD_PTR>(impl_->rt_event),
        0u,
        CALLBACK_EVENT);

    if (open_res != MMSYSERR_NOERROR || !impl_->hwo) {
        CloseHandle(impl_->rt_event);
        impl_->rt_event = nullptr;
        impl_->hwo      = nullptr;
        return false;
    }

    // Prepare triple buffers before launching worker thread
    bool all_prepared = true;
    for (uint32_t b = 0u; b < kWaveNumBuffers; ++b) {
        auto& hdr = impl_->wave_headers[b];
        std::memset(&hdr, 0, sizeof(WAVEHDR));
        hdr.lpData         = reinterpret_cast<LPSTR>(impl_->pcm_buffers[b].data());
        hdr.dwBufferLength = static_cast<DWORD>(impl_->pcm_buffers[b].size() * sizeof(int16_t));
        if (waveOutPrepareHeader(impl_->hwo, &hdr, sizeof(WAVEHDR)) != MMSYSERR_NOERROR) {
            all_prepared = false;
            break;
        }
    }

    if (!all_prepared) {
        for (uint32_t b = 0u; b < kWaveNumBuffers; ++b) {
            if ((impl_->wave_headers[b].dwFlags & WHDR_PREPARED) != 0u) {
                (void)waveOutUnprepareHeader(impl_->hwo, &impl_->wave_headers[b], sizeof(WAVEHDR));
            }
        }
        (void)waveOutClose(impl_->hwo);
        CloseHandle(impl_->rt_event);
        impl_->hwo      = nullptr;
        impl_->rt_event = nullptr;
        return false;
    }

    impl_->rt_running.store(true, std::memory_order_release);
    impl_->rt_thread = std::thread([this]() {
        impl_->realtimeWorkerLoop();
    });
    return true;
#else
    return false;
#endif
}

void ModalAudioEngine::stopRealtime() {
#ifdef _WIN32
    const bool was_running = impl_->rt_running.exchange(false, std::memory_order_acq_rel);
    if (!was_running && !impl_->hwo && !impl_->rt_event) {
        return;
    }

    if (impl_->rt_event) {
        (void)SetEvent(impl_->rt_event);
    }
    if (impl_->rt_thread.joinable()) {
        impl_->rt_thread.join();
    }

    // Worker thread is now completely joined; safe to reset, unprepare, and close with zero UAF.
    if (impl_->hwo) {
        (void)waveOutReset(impl_->hwo);
        for (uint32_t b = 0u; b < kWaveNumBuffers; ++b) {
            auto& hdr = impl_->wave_headers[b];
            if ((hdr.dwFlags & WHDR_PREPARED) != 0u) {
                // Bounded wait for driver to mark header DONE after waveOutReset
                for (int tries = 0; tries < 100 && (hdr.dwFlags & WHDR_INQUEUE) != 0u; ++tries) {
                    Sleep(1u);
                }
                (void)waveOutUnprepareHeader(impl_->hwo, &hdr, sizeof(WAVEHDR));
            }
        }
        (void)waveOutClose(impl_->hwo);
        impl_->hwo = nullptr;
    }

    if (impl_->rt_event) {
        CloseHandle(impl_->rt_event);
        impl_->rt_event = nullptr;
    }
#endif
}

bool ModalAudioEngine::isRealtimeRunning() const noexcept {
#ifdef _WIN32
    return impl_->rt_running.load(std::memory_order_acquire);
#else
    return false;
#endif
}

bool ModalAudioEngine::writeWav16(const std::string& path,
                                  const float* samples,
                                  size_t num_frames,
                                  uint32_t sample_rate,
                                  uint16_t num_channels) {
    if (!samples || num_frames == 0u || (num_channels != 1u && num_channels != 2u) || sample_rate == 0u) {
        return false;
    }

    const uint64_t total_samples = static_cast<uint64_t>(num_frames) * static_cast<uint64_t>(num_channels);
    const uint64_t data_bytes64  = total_samples * 2u;
    if (data_bytes64 > 0xFFFFFF00ull) {
        return false;
    }

    const uint32_t data_bytes  = static_cast<uint32_t>(data_bytes64);
    const uint32_t riff_size   = 36u + data_bytes;
    const uint32_t fmt_size    = 16u;
    const uint16_t audio_fmt   = 1u; // PCM
    const uint16_t bits_sample = 16u;
    const uint16_t block_align = static_cast<uint16_t>(num_channels * 2u);
    const uint32_t byte_rate   = sample_rate * static_cast<uint32_t>(block_align);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return false;
    }

    auto writeU16 = [&](uint16_t v) {
        const char b[2] = {
            static_cast<char>(v & 0xFFu),
            static_cast<char>((v >> 8u) & 0xFFu)
        };
        ofs.write(b, 2);
    };
    auto writeU32 = [&](uint32_t v) {
        const char b[4] = {
            static_cast<char>(v & 0xFFu),
            static_cast<char>((v >> 8u) & 0xFFu),
            static_cast<char>((v >> 16u) & 0xFFu),
            static_cast<char>((v >> 24u) & 0xFFu)
        };
        ofs.write(b, 4);
    };

    ofs.write("RIFF", 4);
    writeU32(riff_size);
    ofs.write("WAVE", 4);

    ofs.write("fmt ", 4);
    writeU32(fmt_size);
    writeU16(audio_fmt);
    writeU16(num_channels);
    writeU32(sample_rate);
    writeU32(byte_rate);
    writeU16(block_align);
    writeU16(bits_sample);

    ofs.write("data", 4);
    writeU32(data_bytes);

    constexpr size_t kChunk = 4096u;
    std::array<int16_t, kChunk> pcm_chunk{};
    size_t idx = 0u;
    while (idx < static_cast<size_t>(total_samples)) {
        const size_t n = std::min(kChunk, static_cast<size_t>(total_samples) - idx);
        for (size_t i = 0u; i < n; ++i) {
            const float s = std::clamp(sanitizeFloat(samples[idx + i], 0.0f), -1.0f, 1.0f);
            const long v = std::lround(s * 32767.0f);
            pcm_chunk[i] = static_cast<int16_t>(std::clamp(v, -32768L, 32767L));
        }
        ofs.write(reinterpret_cast<const char*>(pcm_chunk.data()),
                  static_cast<std::streamsize>(n * sizeof(int16_t)));
        idx += n;
    }

    return ofs.good();
}

bool writeWav16(const std::string& path,
                const float* samples,
                size_t num_frames,
                uint32_t sample_rate,
                uint16_t num_channels) {
    return ModalAudioEngine::writeWav16(path, samples, num_frames, sample_rate, num_channels);
}

} // namespace engine::audio
