#pragma once

#include "engine/audio.h"
#include "engine/fem_3d.h"
#include "engine/surface_nets.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace engine::physical {

// ============================================================================
// 1A. Digital -> Physical: Watertight IEEE-754 Binary STL Export & Validation
// ============================================================================

struct StlExportOptions {
    double      scale_to_mm            = 1000.0; // Engine SI [m] -> CAD/printer [mm]
    bool        recenter_xy            = false;  // Shift XY bounding-box center to (0, 0)
    bool        place_on_build_plate_z = false;  // Shift Z_min to 0.0 mm
    bool        skip_degenerate        = true;   // Omit zero-area / non-finite facets
    double      fem_crack_damage_cut   = 0.999;  // For FEM export: omit hexes with damage > cutoff
    std::string header_note;                     // Descriptive note written into 80-byte binary header
};

struct StlExportReport {
    bool        ok                 = false;
    uint32_t    triangle_count     = 0u;
    uint32_t    skipped_degenerate = 0u;
    uint64_t    bytes_written      = 0u;
    double      bbox_min_mm[3]     = {0.0, 0.0, 0.0};
    double      bbox_max_mm[3]     = {0.0, 0.0, 0.0};
    double      signed_volume_cm3  = 0.0;
    double      surface_area_cm2   = 0.0;
    std::string error;
};

struct StlValidationReport {
    bool        ok                   = false;
    bool        exact_byte_size      = false;
    uint64_t    file_size_bytes      = 0u;
    uint64_t    expected_size_bytes  = 0u;
    uint32_t    triangle_count       = 0u;
    uint32_t    nan_or_inf_count     = 0u;
    uint32_t    degenerate_tri_count = 0u;
    uint32_t    bad_normal_count     = 0u;
    double      bbox_min_mm[3]       = {0.0, 0.0, 0.0};
    double      bbox_max_mm[3]       = {0.0, 0.0, 0.0};
    double      signed_volume_cm3    = 0.0;
    double      surface_area_cm2     = 0.0;
    std::string header_text;
    std::string error;
};

// Export CPU-downloaded GPU Surface Nets mesh into millimeter-scaled IEEE-754 binary .stl.
StlExportReport exportSurfaceMeshToStl(const SurfaceMeshCpu& mesh,
                                       const std::filesystem::path& path,
                                       const StlExportOptions& opts = {});

// Convenience overload: downloads live GPU Surface Nets mesh and exports binary .stl.
StlExportReport exportSurfaceMeshToStl(const SurfaceNetsExtractor& extractor,
                                       const std::filesystem::path& path,
                                       const StlExportOptions& opts = {});

// Export exterior boundary faces of a 3D FEM HexMesh into millimeter-scaled binary .stl.
StlExportReport exportFemMeshToStl(const fem3d::HexMesh& mesh,
                                   const std::filesystem::path& path,
                                   const StlExportOptions& opts = {});

// Read back a binary .stl file and verify byte size (84 + 50*N_tri), finite vertices/normals,
// zero degenerate triangles, bounding box [mm], surface area [cm^2], and signed volume [cm^3].
StlValidationReport readAndValidateBinaryStl(const std::filesystem::path& path);

// ============================================================================
// 1B. Digital -> Physical: 1:1 Printable Craft Template SVG Exporters
// ============================================================================

struct BellStrickleSpec {
    std::string title = "Bell Foundry Strickle Board (1:1)";
    std::vector<fem3d::ProfileStation> stations; // Profile stations in meters (SI)
    double scale_factor      = 1.0;              // 1.0 = full 1:1 mm scale
    double bore_diameter_mm  = 28.0;             // Central spindle / crown bore diameter [mm]
    double vent_radius_mm    = 75.0;             // Shoulder riser / gas-vent marker radius [mm]
    double shrinkage_pct     = 1.6;              // Bronze linear casting shrinkage note [%]
    std::string alloy_name   = "Bell Bronze Cu-20Sn";
    double pour_temp_C       = 1120.0;
    double mold_preheat_C    = 200.0;
    double target_hum_hz     = 0.0;
    double target_nominal_hz = 0.0;
    double predicted_mass_kg = 0.0;
    std::vector<std::string> recipe_notes;
};

struct BladeTemplateSpec {
    std::string title = "Differential-Quench Blade Template (1:1)";
    double length_mm          = 250.0; // Blade nagasa length [mm]
    double tang_length_mm     = 85.0;  // Tang (nakago) length [mm]
    double width_heel_mm      = 32.0;  // Width at heel (moto-haba) [mm]
    double width_tip_mm       = 24.0;  // Width near tip (saki-haba) [mm]
    double thickness_spine_mm = 6.0;   // Spine thickness (mune) [mm]
    double thickness_edge_mm  = 1.2;   // Pre-grind edge thickness [mm]
    double expected_sori_mm   = 4.2;   // Predicted post-quench curvature sagitta [mm]
    double hamon_height_frac  = 0.33;  // Fraction of width from edge exposed to quench
    double hamon_wave_amp_mm  = 2.2;   // Clay-coat hamon wave amplitude [mm]
    int    hamon_wave_cycles  = 5;     // Number of clay-coat wave undulations along blade
    std::string alloy_name    = "1080 High-Carbon Steel (Fe-0.8C)";
    double austenitize_temp_C = 820.0;
    double soak_minutes       = 8.0;
    std::string quench_medium = "Warm Water / Fast Quench Oil (25 C)";
    double temper_temp_C      = 200.0;
    double temper_minutes     = 60.0;
    double predicted_hrc_edge  = 62.0;
    double predicted_hrc_spine = 42.0;
    std::vector<std::string> recipe_notes;
};

struct SvgExportReport {
    bool        ok              = false;
    double      width_mm        = 0.0;
    double      height_mm       = 0.0;
    uint32_t    path_count      = 0u;
    uint64_t    bytes_written   = 0u;
    std::string error;
};

// Export a true-millimeter 1:1 printable SVG bell strickle board with 50 mm calibration bar,
// inner/outer wall profile, spindle bore & vent markers, and foundry recipe block.
SvgExportReport exportBellStrickleSvg(const BellStrickleSpec& spec,
                                      const std::filesystem::path& path);

// Export a true-millimeter 1:1 printable SVG blade cutting & clay-coat template with 50 mm
// calibration bar, pre-quench vs expected sori curve, clay-coat hamon line, and heat-treat recipe.
SvgExportReport exportBladeProfileSvg(const BladeTemplateSpec& spec,
                                      const std::filesystem::path& path);

// ============================================================================
// 2. Physical -> Digital: Real Audio / Live Mic <-> 3D QM6 FEM Acoustic Matcher
// ============================================================================

struct AudioBuffer {
    uint32_t           sample_rate  = audio::kDefaultSampleRate;
    uint16_t           num_channels = 1u; // Source WAV channels; `samples` is mono downmix
    std::vector<float> samples;           // Normalized mono PCM in [-1.0, 1.0]

    double durationSec() const noexcept {
        return (sample_rate > 0u) ? (static_cast<double>(samples.size()) / static_cast<double>(sample_rate)) : 0.0;
    }
};

// Load 16-bit PCM RIFF/WAVE file (mono or interleaved stereo -> mono float32 in [-1, 1]).
bool loadWav16(const std::filesystem::path& path,
               AudioBuffer& out,
               std::string* err = nullptr);

// Capture mono 16-bit PCM audio from the default Windows microphone via winmm waveIn*.
// Safely returns false (without hanging) if no microphone hardware is present or on non-Windows.
bool captureMicWav(float seconds,
                   uint32_t sample_rate,
                   AudioBuffer& out,
                   std::string* err = nullptr);

struct StrikeAnalysisOptions {
    uint32_t fft_size           = 65536u; // Power of 2 (32768-65536 -> ~0.73-1.46 Hz bins at 48 kHz)
    uint32_t max_peaks          = 24u;    // Maximum spectral peaks to extract
    double   min_freq_hz        = 60.0;   // Lower analysis bound [Hz]
    double   max_freq_hz        = 8000.0; // Upper analysis bound [Hz]
    double   min_snr_db         = 14.0;   // Minimum peak SNR above median spectral floor [dB]
    double   min_prominence_db  = 6.0;    // Minimum valley prominence vs stronger neighbor peak [dB]
    double   min_peak_sep_hz    = 2.2;    // Minimum frequency spacing between distinct peaks [Hz]
    double   onset_skip_s       = 0.015;  // Skip initial mallet impact transient for clean ringdown [s]
};

struct SpectralPeak {
    double freq_hz          = 0.0; // Parabolic log-magnitude sub-bin interpolated frequency [Hz]
    double magnitude        = 0.0; // Peak FFT linear magnitude
    double snr_db           = 0.0; // Peak SNR above broadband spectral noise floor [dB]
    double t60_s            = 0.0; // Measured 60 dB decay time from narrowband log-envelope [s]
    double q_inv            = 0.0; // Measured internal friction loss factor Q^-1 = sigma / (pi * f)
    double zeta             = 0.0; // Measured modal damping ratio = 0.5 * Q^-1
    double decay_r2         = 0.0; // R^2 goodness-of-fit of narrowband log-envelope regression
    bool   damping_valid    = false;
};

struct StrikeAnalysis {
    bool                      ok                = false;
    uint32_t                  sample_rate       = 0u;
    uint32_t                  fft_size          = 0u;
    double                    bin_hz            = 0.0;
    double                    onset_time_s      = 0.0;
    double                    noise_floor_db    = -120.0;
    double                    broadband_t60_s   = 0.0;
    std::vector<SpectralPeak> peaks; // Sorted by frequency ascending
    std::string               error;
};

// Analyze a recorded or synthesized strike waveform using Hann-windowed Cooley-Tukey Radix-2 FFT,
// parabolic log-magnitude sub-bin interpolation (< 0.1 Hz precision), and narrowband demodulated
// log-envelope regression for per-mode T60 and Q^-1.
StrikeAnalysis analyzeStrikeAudio(const AudioBuffer& audio,
                                  const StrikeAnalysisOptions& opts = {});

struct ModalMatchOptions {
    double   degenerate_merge_cents = 3.0;   // Merge axisymmetric FEM doublets within this tolerance
    double   match_window_cents     = 220.0; // Max cent search radius when matching audio peak to FEM mode
    double   doublet_min_cents      = 6.0;   // Minimum splitting to flag a crack-induced doublet [ct]
    double   doublet_max_cents      = 260.0; // Maximum splitting to associate as a split doublet [ct]
    double   doublet_max_amp_diff_db = 24.0; // Max SNR gap between doublet components [dB]
    uint32_t max_fem_lines          = 16u;   // Cap number of distinct FEM spectral lines evaluated
};

struct MatchedMode {
    uint32_t fem_mode_index  = 0u;    // First index in fem3d::ModalResult::modes
    uint32_t fem_multiplicity = 1u;   // 1 = singlet, 2 = degenerate axisymmetric pair
    double   fem_freq_hz     = 0.0;
    double   fem_q_inv       = 0.0;   // 2 * mode.zeta
    bool     matched         = false;
    double   measured_freq_hz = 0.0;
    double   cent_error      = 0.0;   // 1200 * log2(measured_freq_hz / fem_freq_hz)
    double   measured_q_inv  = 0.0;
    double   q_inv_rel_error = 0.0;   // (measured_q_inv - fem_q_inv) / fem_q_inv
    double   measured_t60_s  = 0.0;
    double   measured_snr_db = 0.0;
    bool     damping_valid   = false;
};

struct DetectedDoublet {
    uint32_t fem_line_index   = 0u;
    double   fem_ref_freq_hz  = 0.0;
    double   freq_lo_hz       = 0.0;
    double   freq_hi_hz       = 0.0;
    double   split_cents      = 0.0; // 1200 * log2(freq_hi_hz / freq_lo_hz)
    double   beat_hz          = 0.0; // freq_hi_hz - freq_lo_hz
    double   snr_lo_db        = 0.0;
    double   snr_hi_db        = 0.0;
    double   q_inv_lo         = 0.0;
    double   q_inv_hi         = 0.0;
};

struct ModalMatchReport {
    bool                         ok                     = false;
    uint32_t                     fem_lines_total        = 0u;
    uint32_t                     fem_lines_matched      = 0u;
    double                       mean_abs_cent_error    = 0.0;
    double                       max_abs_cent_error     = 0.0;
    double                       mean_abs_q_inv_rel_err = 0.0;
    bool                         crack_detected         = false;
    double                       max_doublet_split_cents = 0.0;
    double                       max_doublet_beat_hz    = 0.0;
    double                       acoustic_match_score   = 0.0; // [0..100] overall match quality
    std::vector<MatchedMode>     modes;
    std::vector<DetectedDoublet> doublets;
    std::string                  error;
};

// Match measured strike peaks against 3D QM6 FEM elastic eigenmodes, reporting per-mode cent error,
// crack-induced doublet splitting (cents & beat Hz), measured vs predicted Q^-1, and match score.
ModalMatchReport compareRecordedToFemModes(const StrikeAnalysis& analysis,
                                           const fem3d::ModalResult& fem_modal,
                                           const ModalMatchOptions& opts = {});

} // namespace engine::physical
