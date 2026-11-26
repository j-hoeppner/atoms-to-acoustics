#pragma once

#include "engine/fem_3d.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::audio {

// ============================================================================
// Constants & Modal Strike Parameters
// ============================================================================

inline constexpr uint32_t kDefaultSampleRate = 48000u;
inline constexpr uint32_t kMaxModes          = 64u;
inline constexpr uint32_t kQueueCapacity     = 512u; // Power of 2 for mask indexing
inline constexpr uint32_t kMaxActivePulses   = 32u;

struct ModalModeParam {
    float freq_hz = 0.0f;   // Natural modal frequency [Hz]
    float zeta    = 1.0e-4f; // Modal damping ratio (0.5 * Q^-1)
    float amp     = 0.0f;   // Hit-point modal excitation amplitude A_k
};

struct StrikeParams {
    float    gain                   = 0.65f;   // Master strike gain
    float    mallet_hardness        = 0.85f;   // [0..1]: 0 = soft wood (2.0 ms), 1 = hard iron (0.2 ms)
    float    contact_ms_override    = 0.0f;    // If > 0, explicit half-sine contact duration [ms]
    float    pan                    = 0.0f;    // Constant-power stereo pan [-1 (L) .. +1 (R)]
    bool     normalize_amps         = true;    // Normalize A_k by L1 sum so bell & blade match loudness
    bool     replace_bank           = false;   // If true, clear unrelated resonators before striking
    bool     preserve_relative_gain = false;   // If true, skip L1 normalization so layered bodies keep exact energy balance

    // Broadband Hertzian metallic contact transient (zero-alloc real-time synthesis at t = 0)
    float    impact_click_gain      = 0.0f;    // Broadband impact transient gain [0..2] (0 = disabled)
    float    impact_bright_hz       = 4500.0f; // Spectral brightness / cutoff of contact transient [Hz]
    float    impact_decay_ms        = 0.8f;    // Exponential decay constant of impact transient [ms]

    // Hot mill-scale crackle / spark pop burst (for incandescent steel forging)
    float    scale_crackle_gain     = 0.0f;    // Hot mill-scale crackle burst gain [0..2] (0 = disabled)
    uint32_t impact_seed            = 0u;      // Optional deterministic PRNG seed perturbation for transients
};

// ============================================================================
// Lock-Free Real-Time 3D Modal Audio Synthesizer
// ============================================================================
//
// Zero external dependencies. Uses up to 64 exact complex-phasor modal
// resonators (z[n] = exp((-sigma + i*omega_d)*dt) * z[n-1] + drive[n]),
// half-sine finite-duration mallet impulse excitation (0.2 - 5.0 ms),
// broadband Hertzian metallic contact transients, hot mill-scale crackle
// bursts, continuous Leidenfrost quench steam hiss (TPT SVF bandpass noise),
// crystalline quench crack pings, lock-free SPSC command ring buffer,
// deterministic offline rendering, WAV export, and safe triple-buffered
// Windows waveOut streaming.

class ModalAudioEngine {
public:
    explicit ModalAudioEngine(uint32_t sample_rate = kDefaultSampleRate);
    ~ModalAudioEngine();

    ModalAudioEngine(const ModalAudioEngine&) = delete;
    ModalAudioEngine& operator=(const ModalAudioEngine&) = delete;

    uint32_t sampleRate() const noexcept { return sample_rate_; }

    // ------------------------------------------------------------------------
    // Lock-Free SPSC Producer API (zero heap allocations, wait-free)
    // ------------------------------------------------------------------------

    // Queue a modal strike from an explicit array of mode parameters (up to 64 modes).
    bool strike(const ModalModeParam* modes,
                uint32_t num_modes,
                const StrikeParams& params = {}) noexcept;

    // Queue a modal strike directly from a 3D FEM ModalResult and hit amplitudes A_k.
    bool strike(const engine::fem3d::ModalResult& modal,
                const std::vector<double>& hit_amplitudes,
                const StrikeParams& params = {}) noexcept;

    // Compute hit-point amplitudes A_k = |phi_k(hit_pos) . hit_normal| and queue strike.
    bool strikeMesh(const engine::fem3d::HexMesh& mesh,
                    const engine::fem3d::ModalResult& modal,
                    engine::fem3d::Vec3d hit_pos,
                    engine::fem3d::Vec3d hit_normal,
                    const StrikeParams& params = {}) noexcept;

    // Continuous Leidenfrost quench steam hiss modulated by boiling heat flux in [0, 1].
    void setQuenchHeatFlux(float heat_flux_01, float pan = 0.0f) noexcept;

    // Crystalline martensitic quench crack *ping* (high-Q brittle inharmonic burst).
    bool triggerCrackPing(float intensity = 1.0f,
                          float base_freq_hz = 3800.0f,
                          float pan = 0.0f) noexcept;

    // Clear all currently ringing modal resonators and procedural channels.
    bool clearAllVoices() noexcept;

    // Master output gain (default 1.0, clamped to [0, 4]).
    void setMasterGain(float gain) noexcept;
    float masterGain() const noexcept;

    // Lock-free telemetry
    uint64_t droppedCommands() const noexcept;
    uint32_t activeResonatorCount() const noexcept;

    // ------------------------------------------------------------------------
    // Deterministic Offline Rendering & WAV Export
    // ------------------------------------------------------------------------

    // Render `num_frames` mono float32 samples into `out_mono` (guaranteed finite, |s| <= 1.0).
    void renderSamples(float* out_mono, size_t num_frames) noexcept;

    // Render `num_frames` interleaved stereo float32 frames (2 * num_frames floats).
    void renderStereo(float* out_interleaved, size_t num_frames) noexcept;

    // Write 16-bit PCM RIFF/WAVE file (1 = mono, 2 = interleaved stereo).
    static bool writeWav16(const std::string& path,
                           const float* samples,
                           size_t num_frames,
                           uint32_t sample_rate = kDefaultSampleRate,
                           uint16_t num_channels = 1);

    // ------------------------------------------------------------------------
    // Real-Time Windows waveOut Streaming Backend (triple-buffered, zero UAF)
    // ------------------------------------------------------------------------

    bool startRealtime();
    void stopRealtime();
    bool isRealtimeRunning() const noexcept;

private:
    struct Impl;
    uint32_t sample_rate_ = kDefaultSampleRate;
    std::unique_ptr<Impl> impl_;
};

// Free-function helper for convenient WAV export
bool writeWav16(const std::string& path,
                const float* samples,
                size_t num_frames,
                uint32_t sample_rate = kDefaultSampleRate,
                uint16_t num_channels = 1);

} // namespace engine::audio
