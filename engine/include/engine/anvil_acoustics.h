#pragma once

#include "engine/audio.h"
#include "engine/fem_3d.h"

#include <cstdint>
#include <vector>

namespace engine::audio {

// ============================================================================
// Normalized Longitudinal Strike Stations Along the London-Pattern Anvil
//   hit_x_norm in [-1.0, +1.0]:
//     -1.0 = cantilevered heel end
//      0.0 = center of thick flat working face (directly over waist/stump)
//     +1.0 = tapered conical horn tip
// ============================================================================

inline constexpr float kAnvilHitHeel       = -0.80f;
inline constexpr float kAnvilHitCenterFace =  0.00f;
inline constexpr float kAnvilHitHornBase   =  0.55f;
inline constexpr float kAnvilHitHornTip    =  0.88f;

// ============================================================================
// 3D QM6/EAS-9 Coupled Anvil + Hammer Head + Oak Stump + Billet Acoustics
// ============================================================================
//
// Builds real 3D hexahedral meshes of:
//   1. A ~140 kg London-pattern hardened steel blacksmith anvil (flared foot,
//      narrow waist, thick flat face, cantilevered heel, tapered conical horn)
//   2. A ~1.5 kg forged steel cross-peen/rounding hammer head with handle eye
// and solves their real 3D QM6/EAS-9 elastic eigenmodes via fem3d::solveModal
// once at startup (cached for reuse). Combines them with physically damped oak
// stump low-frequency modes (85-340 Hz), optional 3D FEM billet modes, and
// temperature-dependent mechanical impedance coupling + Hertzian contact
// transients + hot mill-scale crackle bursts.

class ForgingAcoustics {
public:
    ForgingAcoustics() = default;

    // Build 3D hex meshes and solve & cache real 3D QM6/EAS-9 eigenmodes once.
    // Safe to call multiple times (no-op once initialized).
    bool initialize(uint32_t num_anvil_modes = 16u, uint32_t num_hammer_modes = 8u);

    bool isInitialized() const noexcept { return initialized_; }

    // Process-wide cached instance (solves once on first access, thread-safe in C++11+).
    static const ForgingAcoustics& shared();

    // Construct the 3D hex meshes directly (useful for inspection and verification).
    static engine::fem3d::HexMesh buildLondonAnvilMesh();
    static engine::fem3d::HexMesh buildHammerHeadMesh();

    // Map hit_x_norm in [-1, +1] to the 3D top-surface contact coordinate on the anvil mesh.
    engine::fem3d::Vec3d anvilSurfacePoint(float hit_x_norm, double z_offset_m = 0.0) const noexcept;

    // Evaluate normalized 3D FEM modal excitation amplitudes |phi_k(x_hit) . n_hit| on the anvil.
    std::vector<double> evaluateAnvilHitAmplitudes(float hit_x_norm, double z_offset_m = 0.0) const;

    // Trigger a physically coupled multi-body forging blow:
    //   - 3D QM6 London-pattern anvil modes weighted by |phi_k(hit_x_norm)|
    //   - 3D QM6 1.5 kg steel hammer head modes (3-9 kHz)
    //   - Oak anvil stump low-frequency thud modes (85-340 Hz, zeta ~ 0.05-0.09)
    //   - Optional 3D FEM billet/blade modes shifted & damped by billet_temp_K
    //   - Temperature-dependent mechanical impedance coupling + Hertzian transient
    //     + hot mill-scale crackle + organic blow-to-blow micro-variation.
    bool triggerBlow(ModalAudioEngine& audio,
                     const engine::fem3d::ModalResult* billet_modes,
                     float billet_temp_K,
                     float hit_x_norm,
                     float blow_energy = 1.0f,
                     bool flat_face = true,
                     uint32_t blow_seed = 0u) const noexcept;

    // Inspection & telemetry accessors
    const engine::fem3d::HexMesh&     anvilMesh() const noexcept { return anvil_mesh_; }
    const engine::fem3d::ModalResult& anvilModes() const noexcept { return anvil_modes_; }
    const engine::fem3d::HexMesh&     hammerMesh() const noexcept { return hammer_mesh_; }
    const engine::fem3d::ModalResult& hammerModes() const noexcept { return hammer_modes_; }
    const std::vector<ModalModeParam>& stumpModes() const noexcept { return stump_modes_; }

    double anvilMassKg() const noexcept { return anvil_mass_kg_; }
    double hammerMassKg() const noexcept { return hammer_mass_kg_; }
    double anvilSolveMs() const noexcept { return anvil_modes_.total_ms; }
    double hammerSolveMs() const noexcept { return hammer_modes_.total_ms; }
    double totalSolveMs() const noexcept { return anvil_modes_.total_ms + hammer_modes_.total_ms; }

private:
    bool initialized_ = false;

    engine::fem3d::HexMesh     anvil_mesh_{};
    engine::fem3d::ModalResult anvil_modes_{};
    double                     anvil_mass_kg_      = 0.0;
    double                     anvil_amp_ref_norm_ = 1.0;

    engine::fem3d::HexMesh     hammer_mesh_{};
    engine::fem3d::ModalResult hammer_modes_{};
    double                     hammer_mass_kg_     = 0.0;
    std::vector<double>        hammer_flat_amps_{};
    std::vector<double>        hammer_peen_amps_{};

    std::vector<ModalModeParam> stump_modes_{};
};

} // namespace engine::audio
