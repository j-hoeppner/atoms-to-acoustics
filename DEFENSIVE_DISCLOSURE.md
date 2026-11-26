# Formal Defensive Publication & Enabling Technical Prior-Art Disclosure

## Document Metadata (TDCommons / Patent-Examiner Front Matter)

| Field | Value |
|---|---|
| **Document Title** | *From Atoms to Acoustics: Enabling Technical Disclosure of a Real-Time 3D Multi-Domain Matter Engine, Distilled Material Card Binary ABI (`ALUT`/`AMLP`), Regime-Adaptive Solvers, Fracture-to-Acoustics Pipeline, and Bidirectional Physical Verification* |
| **Disclosure Type** | Public Defensive Publication / Enabling Non-Patent Literature (NPL) Prior Art (35 U.S.C. § 102, EPC Art. 54, PCT Rule 33) |
| **Disclosure Date** | `2026-11-26` |
| **Version / Archive Reference** | `v1.0.0` (GitHub Release, Zenodo DOI, Technical Disclosure Commons, Software Heritage SWHID, arXiv preprint) |
| **Author / Disclosing Party** | Jonas Höppner (Independent Researcher, `contact@jonashoeppner.com`, ORCID: `0009-0004-4311-7708`) |
| **Associated Manuscript** | *From Atoms to Acoustics: Real-Time 3D Multi-Domain Matter via Distilled Material Cards* (`paper/manuscript.tex`) |
| **Document License** | **`CC0 1.0 Universal` (Public Domain Dedication) / `CC-BY-4.0` (Creative Commons Attribution 4.0 International)** — explicitly carved out from the `AGPL-3.0-or-later` license on reference repository source code so Google Patents, Technical Disclosure Commons (TDCommons), USPTO, EPO, WIPO, JPO, CNIPA, and third parties may mirror, index, archive, and quote this disclosure verbatim |
| **IPC / CPC Classification Codes** | `G06F 30/23` · `G06F 30/27` · `G06T 17/20` · `G01N 29/12` · `G10H 7/00` · `G16C 60/00` · `B22D 46/00` · `B33Y 50/00` · `H01M 10/48` |
| **Keywords** | Material Card ABI, ALUT, AMLP, GPU Material Point Method, sparse bricks, FP16 QAT, exponential integrator, Neural-ODE, QM6 EAS-9, Mach-adaptive projection, mixed elastoplasticity, GPU Surface Nets, modal acoustics, doublet splitting, non-destructive testing, CALPHAD, uMLIP, Phonopy-QHA, 3D printing slicer, battery chemo-mechanics, hygro-orthotropic wood, ceramics, smartphone acoustic verification |

---

## Table of Contents

1. [Legal Purpose, License Carve-Out & Scope of Disclosure](#legal-purpose-license-carve-out--scope-of-disclosure)
2. [Abstract of Disclosed System](#abstract-of-disclosed-system)
3. [Mechanism 1: Versioned Binary Material Card ABI v1 (`ALUT` + `AMLP`)](#mechanism-1-versioned-binary-material-card-abi-v1-alut--amlp)
4. [Mechanism 2: Two-Tier `.tdb`-Free Atomic-to-Macro Material Compiler](#mechanism-2-two-tier-tdb-free-atomic-to-macro-material-compiler)
5. [Mechanism 3: Locked `136 B` 3D `ParticleSoA`, Sparse `4×4×4` Bricks, `7×7×7` SMEM Halo & CAS-Only Tag Flush](#mechanism-3-locked-136-b-3d-particlesoa-sparse-444-bricks-777-smem-halo--cas-only-tag-flush)
6. [Mechanism 4: Regime-Adaptive `211 GPa` 3D Solver Stack](#mechanism-4-regime-adaptive-211-gpa-3d-solver-stack)
7. [Mechanism 5: Zero-Copy GPU Surface Nets with Crack Carving → Live Voxel-to-QM6 3D Modal Acoustics, Coupled 4-Body Forging & Casting](#mechanism-5-zero-copy-gpu-surface-nets-with-crack-carving--live-voxel-to-qm6-3d-modal-acoustics-coupled-4-body-forging--casting)
8. [Mechanism 6: Continuum-Driven Multi-Scale `mm → 100 µm → 5 nm` Loupes & Interactive 3D Cutaway Cap](#mechanism-6-continuum-driven-multi-scale-mm--100-m--5-nm-loupes--interactive-3d-cutaway-cap)
9. [Mechanism 7: Bidirectional Sim-to-Physical Fabrication, Acoustic Diagnostic Bridge & Everyday Real-Object Lab](#mechanism-7-bidirectional-sim-to-physical-fabrication-acoustic-diagnostic-bridge--everyday-real-object-lab)
10. [Mechanism 8: Enabling Generalizations, Structural Equivalents, Multi-Domain Extensions & Closed-Loop Inverse Calibration](#mechanism-8-enabling-generalizations-structural-equivalents-multi-domain-extensions--closed-loop-inverse-calibration)
11. [Section 9: Representative Claim-Style Defensive Clauses (Clauses 1–16)](#section-9-representative-claim-style-defensive-clauses-clauses-116)
12. [Enabling Verification & Reproducibility Record](#enabling-verification--reproducibility-record)

---

## Legal Purpose, License Carve-Out & Scope of Disclosure

This document is intentionally published without restriction on technical disclosure so that every architecture, binary wire format, mathematical formulation, GPU algorithm, multi-domain constitutive coupling, and end-to-end pipeline described herein constitutes **publicly accessible, fully enabling prior art** as of `2026-11-26` under **35 U.S.C. §§ 102, 103, 112(a)**, **EPC Arts. 54, 56, 83**, and **PCT Rule 33**. Its explicit purpose is to prevent third-party patenting of these methods, data structures, and system combinations while preserving global freedom to operate for researchers, open-source developers, and industry practitioners.

> **Explicit Document License & Clean-Room Carve-Out:** The text, equations, tables, and technical disclosures in `DEFENSIVE_DISCLOSURE.md` and its compiled companion `DEFENSIVE_DISCLOSURE.pdf` are **dedicated as public enabling prior art and waived under `CC0 1.0 Universal` and alternatively licensed under `CC-BY-4.0` to the fullest extent permitted by applicable law** (including under EU and German statutory copyright frameworks). Independent **clean-room reimplementations** of the `ALUT`/`AMLP` binary wire format and the mathematical methods disclosed herein are free of patent claims and `AGPL-3.0-or-later` copyleft obligations. Copyright in the repository's reference C++20, Vulkan 1.3 GLSL, Python, LaTeX, shipped canonical Material Cards (`cards/`), and `baker/schema.md` prose remains governed by [`LICENSE`](LICENSE) (`AGPL-3.0-or-later`) or a separate written commercial license per [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md).
>
> **Severability & Good-Faith Prior-Art Notice:** The author has made a good-faith effort to review related academic and patent literature; each mechanism, equation, data structure, and cross-domain combination disclosed herein stands independently as enabling prior art. If any individual sub-element is already known in existing prior art or subject to third-party rights, all remaining disclosures and novel combinations remain wholly unaffected. This disclosure makes no claim of patent exclusivity and no warranty of freedom to operate.

---

## Abstract of Disclosed System

We disclose a unified, 3D-first GPU multi-domain matter simulation, microstructure distillation, fracture, acoustics, multi-scale visualization, and bidirectional Sim-to-Physical fabrication and diagnostic system bridging atomistic potentials (`Å` / `fs`), CALPHAD or `.tdb`-free crystal-structure-prediction thermodynamics, crystal-plasticity and polymer/battery/wood/ceramic kinetics, true-SI `211 GPa` 3D continuum mechanics, incompatible-mode finite-element modal acoustics, coupled 4-body forging acoustics, interactive strickle-to-mould casting, `0.63–0.90 ms` interactive rendering, and consumer-smartphone real-object 1:1 acoustic verification. **Mechanisms 1–7** provide self-contained binary byte tables, governing equations, thresholds, and verified benchmark data (including **19 Material Cards**, live Tesla T4 `MACE-MPA-0` + `Phonopy-QHA` runs, and 4 real household physical artifacts) sufficient for a person of ordinary skill in the art to implement and reproduce the entire system without undue experimentation. **Mechanism 8** supplies enabling mathematical formulations and dataflows across compute backends, multi-material welds/FGMs, online LoRA card adaptation, differentiable adjoints, 3D printing slicers, EV battery chemo-mechanics, hygro-orthotropic wood/luthiery, porous ceramics, XR spatial acoustics/haptics, sparse crack tomography, and inline factory QA. **Section 9** distills the disclosure into **16 numbered claim-style defensive clauses** for direct 1-to-1 citation by patent examiners.

---

## Mechanism 1: Versioned Binary Material Card ABI v1 (`ALUT` + `AMLP`)

A self-contained, little-endian, IEEE-754 binary Material Card directory (`cards/<material>/`) decouples offline atomistic, thermodynamic, and kinetic compilation from runtime GPU/CPU execution via four files: `card.json`, `thermo_lut.bin` (`ALUT`), `kinetics_mlp.bin` (`AMLP`), and `validation_ref.json`. Reference implementation: `baker/schema.md`, `engine/include/engine/sim_shared.h`, `engine/src/card.cpp`, `engine/shaders/common_3d.glsl`.

### 1.1 `ALUT`: Dual-Axis `H ↔ T` Hardware-Sampled `RGBA16F` Thermodynamic LUT

`thermo_lut.bin` consists of a 64-byte header (`LutHeader` 32 B + `LutBounds` 32 B) followed immediately by a contiguous IEEE-754 `binary16` payload of total size `64 + (layers · height · width · channels · 2)` bytes (baseline `256 × 32 × 3 × 4 × 2 = 196,672 B`), uploadable via a single staging copy into a `VK_IMAGE_TYPE_2D` array (`VK_FORMAT_R16G16B16A16_SFLOAT`):

| Offset (B) | Size (B) | Type | Field | Semantics / Value |
|---:|---:|---|---|---|
| `0` | 4 | `char[4]` | `magic` | Exact ASCII `"ALUT"` (`0x41 0x4C 0x55 0x54`) |
| `4` | 4 | `uint32_t` | `version` | `1` (`abi_version`) |
| `8` | 4 | `uint32_t` | `width` | Axis-0 samples (`T` for forward channels, `H` for `T_inv_K`; `≥ 2`, baseline `256`) |
| `12` | 4 | `uint32_t` | `height` | Axis-1 composition/state samples (`x_alloy`; `≥ 1`, baseline `32`) |
| `16` | 4 | `uint32_t` | `layers` | Array layers (`≥ 3`, baseline `3`) |
| `20` | 4 | `uint32_t` | `channels` | `4` (`RGBA16F`, `8 B/texel`) |
| `24` | 4 | `uint32_t` | `flags` | Bit 0 (`0x01`, `ALUT_FLAG_H_IN_KJ_KG`): Layer 0 `R` stored in `kJ/kg` (`H_J_kg = texel.r · 1000.0`), preventing IEEE-754 FP16 overflow (`max = 65,504`) where molten alloy enthalpy reaches `~1.4 MJ/kg`. Bit 1 (`0x02`, `ALUT_FLAG_H_EXCESS_293K`): excess enthalpy `h_excess = h(T, x) − h(293.15 K, x)` matching `pv_h.w`. |
| `28` | 4 | `uint32_t` | `reserved` | `0` |
| `32` | 8 | `float[2]` | `t_min, t_max` | Temperature domain `[K]` (`t_max > t_min > 0`) |
| `40` | 8 | `float[2]` | `x_min, x_max` | Composition/state axis-1 domain (`x_max ≥ x_min`; e.g., `wt% C`, `at% Ti`, `x_Li`, `MC%`, `porosity vol%`) |
| `48` | 8 | `float[2]` | `h_min, h_max` | Exact FP32 SI enthalpy bounds `[J/kg]` (`h_max > h_min`) |
| `56` | 8 | `float[2]` | `pad0, pad1` | Reserved (`0.0f`) |

**Half-Texel Centered Bilinear Sampling** (eliminating boundary clamp bias under `VK_FILTER_LINEAR` and `CLAMP_TO_EDGE`):

```text
u_tex = (0.5 + clamp(u_norm, 0.0, 1.0) · (width  − 1)) / width
v_tex = (0.5 + clamp(v_norm, 0.0, 1.0) · (height − 1)) / height
```

**Dual-Axis Semantic Packing (`layers = 3`):**

| Layer | Channel R | Channel G | Channel B | Channel A | Axis-0 Indexing |
|---:|---|---|---|---|---|
| **0** | `H_excess [kJ/kg]` | **`T_inv(H, x) [K]` (pre-inverted)** | `f_liq ∈ [0, 1]` | `ρ [kg/m³]` | R, B, A indexed by `(u_T, v_x)`; **G indexed by `(u_H, v_x)`** for `O(1)` zero-Newton shader temperature recovery |
| **1** | `E [GPa]` | `ν ∈ [0, 0.499]` | `α [10⁻⁵ K⁻¹]` | `k [W/(m·K)]` | All indexed by `(u_T, v_x)` |
| **2** | `f_1,eq` (e.g., austenite) | `f_2,eq` (e.g., ferrite/pearlite) | `f_3,eq` (e.g., cementite/intermetallic) | `ΔG_driving [kJ/mol]` | All indexed by `(u_T, v_x)` |

**Enforced Physical Invariants:** (1) All texels finite within `[-65504, +65504]`; (2) strict monotonicity `H(i_x + 1, i_y) > H(i_x, i_y)` guaranteeing `c_p > 0` and bijective `H ↔ T`; (3) non-decreasing `T_inv(i_x + 1, i_y) ≥ T_inv(i_x, i_y)` within `[t_min − 1, t_max + 1]`; (4) `ρ > 0`, `E ≥ 0`, `0 ≤ ν < 0.5`, `k > 0`; (5) phase partition of unity `|f_liq + f_1,eq + f_2,eq + f_3,eq − 1| ≤ 0.02`.

### 1.2 `AMLP`: 1.52 KB FP16-QAT Exponential-Integrator Neural-ODE (Dual Output Modes)

`kinetics_mlp.bin` encodes a bounded `16 → H → H → 8` (`num_hidden = 2`, default `H = 16`, total **`1,520 B`**; `H = 32` totals `3,888 B`) per-particle Neural-ODE evaluated cooperatively inside compute shared memory (`sMlpWords`):

| Offset (B) | Size (B) | Type | Field | Semantics / Value |
|---:|---:|---|---|---|
| `0` | 4 | `char[4]` | `magic` | Exact ASCII `"AMLP"` (`0x41 0x4D 0x4C 0x50`) |
| `4` | 4 | `uint32_t` | `version` | `1` (`abi_version`) |
| `8` | 4 | `uint32_t` | `in_dim` | `16` (locked microstructure, stress, Lode, fiber & damage invariant vector) |
| `12` | 4 | `uint32_t` | `hidden_dim` | `H` (positive multiple of 8: `16` or `32`) |
| `16` | 4 | `uint32_t` | `num_hidden` | `2` (default; `≥ 1`) |
| `20` | 4 | `uint32_t` | `out_dim` | `8` |
| `24` | 4 | `uint32_t` | `flags` | Bit 0 (`0x01`, `AMLP_FLAG_RESIDUAL_ENABLED`): `0` = analytic-only stub, `1` = active MLP. Bit 1 (`0x02`, `AMLP_FLAG_ACT_SILU`): `0` = `tanh`, `1` = `SiLU`. Bit 2 (`0x04`, `AMLP_FLAG_ADDITIVE_RESIDUAL`): `0` = Mode I direct bounded targets, `1` = Mode II zero-centered additive backbone deltas. |
| `28` | 4 | `uint32_t` | `reserved` | `0` |
| `32` | 64 | `float[16]` | `input_mean` | Per-feature mean subtracted before scaling |
| `96` | 64 | `float[16]` | `input_scale` | Strictly positive std-dev; `x_norm[i] = clamp((x[i] − mean[i]) / scale[i], −8.0, +8.0)` |
| `160` | `1,360` (`H=16`) | `float16[]` | Packed weights | Row-major `(W0[H][16], b0[H], W1[H][H], b1[H], W_out[8][H], b_out[8])`, unpacked via `unpackHalf2x16` |

**Locked 16-Element Input Vector (`x[0..15]`):**
`[0: T_K, 1: dT/dt, 2: x_alloy, 3: f_1, 4: f_2, 5: f_3, 6: ln(d_µm), 7: ln(ρ_disl), 8: ε_p, 9: ln(max(ε̇_eq, 10⁻⁶)), 10: p_hydro [GPa], 11: σ_vM [GPa], 12: cos(3θ_L), 13: s_tex, 14: (n_0 · V[kMax])², 15: D_damage]`.

**Unconditionally Stable Exact Exponential Integrator:** To eliminate explicit-Euler divergence under interactive time-lapse acceleration (`Δt_kin ≫ τ`), every evolving internal state variable `z_k` is updated analytically:

```text
z_k^{n+1} = z_{k,∞}(x) + (z_k^n − z_{k,∞}(x)) · exp(−Δt_kin · τ_k⁻¹(x)),   τ_k⁻¹(x) > 0
```

**Dual Runtime Output Conventions (`y[0..7]` — Both Disclosed & Enabled):**

| Output Mode | Header Flag | `y[0..7]` Decoding & Bounds |
|---|---|---|
| **Mode I — Direct Bounded Targets** (Default GPU `g2p2g.comp` & `train_kinetics_mlp.py`) | `AMLP_FLAG_ADDITIVE_RESIDUAL = 0` (`0x0`) | `f_{1,∞} = clamp(0.5 + 0.5·tanh(y[0]), 0, 1)`; `f_{2,∞} = clamp(0.5 + 0.5·tanh(y[1]), 0, 1)`; `f_3 = max(1 − f_1 − f_2, 0)`; `d_∞ = clamp(y[2], −4, 8)`; `τ_{1..3}⁻¹ = softplus(y[3..5]) > 0`; `r_y = clamp(y[6], −0.75, 3.0)` with `σ_y = σ_backbone · max(1 + r_y, 0.25)`; `y[7]` mirrors `r_y` or encodes a multiplicative fracture-toughness / acoustic-damping residual: `G_c = G_{c,0} · clamp(1 + y[7], 0.1, 4.0)` or `Q⁻¹ = Q_0⁻¹ · exp(clamp(y[7], −2.0, +2.0))`. |
| **Mode II — Zero-Centered Additive Backbone Deltas** (`baker/schema.md §3.5`) | `AMLP_FLAG_ADDITIVE_RESIDUAL = 1` (`0x4`) | All-zero output `y[0..7] = 0` recovers the exact analytic physics backbone: `y[0..2] = dz_∞` (`clamp(dz_∞, −0.5, +0.5)` added to `(f_{1,∞}, f_{2,∞}, f_{3,∞})` before simplex projection `Σ f_i ≤ 1 − f_liq`); `y[3..5] = dlog_τ_inv` (`τ_k⁻¹ = τ_{k,backbone}⁻¹ · exp(clamp(dlog_τ_inv, −2.0, +2.0)) > 0`); `y[6] = dln_d_∞` (`clamp(dln_d_∞, −1.0, +1.0)`); `y[7] = r_y` (`σ_y = σ_backbone · clamp(1 + r_y, 0.25, 4.0)`). |

*Elasticity Separation vs. Inverse Adjoints:* During **forward runtime stepping**, `AMLP` is never differentiated for elasticity (exact Hencky elasticity remains analytic in FP32 to preserve `211 GPa` wave accuracy). During **offline inverse calibration and process/alloy optimization**, exact discrete adjoints backpropagate analytically through the exponential integrator and `ALUT` (Mechanism 8.4).

**FP16 Quantization-Aware Straight-Through Training (QAT-STE) & Verified RTX 3070 Ti Ablation:** Master FP32 weights clamped to `[-6, 6]` are rounded to exact IEEE-754 `binary16` on every forward/backward pass with binary cross-entropy (BCE) on phase fractions `f_{1,2,∞}` (preventing `tanh` gradient saturation), log-rate MSE across decades `‖ln τ⁻¹ − ln τ̂⁻¹‖²`, simplex excess penalty `max(f_{1,∞} + f_{2,∞} − 1, 0)²`, Huber/L1 loss on `r_y`, and extreme out-of-distribution (OOD) finiteness checks (`baker/train_kinetics_mlp.py`).

| Material Card (`1.52 KB` FP16 `AMLP`) | Phase MAE (OFF → ON) | Yield `r_y` MAE (OFF → ON) | Total MAE Reduction | GPU Parity (`max Δμ / Δε_p`) | RTX 3070 Ti (`N=16,384`) OFF / ON | Live GPU Delta (`ns/pt`) |
|---|---:|---:|---:|---:|---:|---:|
| `fe_c` (Tier-1 Steel) | `0.1176 → 0.0307` | `0.5316 → 0.0709` | **`−77.0%`** (`RMSE −70.8%`) | `1.90e-3 / 8.48e-8` | `130.86 / 129.49 µs` | **`−1.37 µs` (`−0.08 ns/pt`)** |
| `cu_sn_bronze` (Tier-1 Bronze) | `0.1205 → 0.0151` | `0.4253 → 0.0431` | **`−92.6%`** (`RMSE −90.7%`) | `1.93e-3 / 8.24e-8` | `109.03 / 120.48 µs` | `+11.46 µs` (`+0.70 ns/pt`) |
| `fe_ti` (Tier-2 `.tdb`-Free) | `0.1367 → 0.0277` | `0.4240 → 0.0679` | **`−88.9%`** (`RMSE −84.9%`) | `1.95e-3 / 8.66e-8` | `109.26 / 119.02 µs` | `+9.76 µs` (`+0.60 ns/pt`) |

---

## Mechanism 2: Two-Tier `.tdb`-Free Atomic-to-Macro Material Compiler

An offline two-tier compiler (`baker/`) compiles both CALPHAD-documented and `.tdb`-free material systems into ABI-identical `ALUT` + `AMLP` Material Cards:

1. **Tier 1 (Open CALPHAD + uMLIP):** Evaluates equilibrium enthalpy `H(T, x)`, latent heat `L_f`, liquid fraction `f_liq`, and solid phase fractions via `pycalphad` / SGTE Gibbs energies, combined with single-crystal elastic tensors `C_ij` and Inden–Hillert–Jarl magnetic heat capacity (`T_Curie`, Bohr magneton `β`, structure factors `p_bcc`, `p_fcc`), demonstrated on `fe_c` (`0–1.5 wt% C`) and `cu_sn_bronze` (`0–28 wt% Sn`).
2. **Tier 2 (`.tdb`-Free CSP + uMLIP + Phonopy-QHA + SQS/CE + SGTE Unary-Anchored Liquid):** Compiles systems lacking public `.tdb` databases (demonstrated on `fe_ti`, `0–55 at% Ti`, and `LiNiO2` / `nmc811_cathode`):
   - **Phase Discovery & Conservative uMLIP Elastic Tensor:** Enumerates competing phases via convex-hull retrieval + generative crystal structure prediction (`MatterGen`), relaxes cells with a conservative uMLIP (`MACE-MPA-0`, `Orb-v3`, or `UMA`), extracts `6 × 6` Voigt `C_ij` via central finite strain, and computes **Voigt–Reuss–Hill (VRH)** polycrystalline moduli:
     ```text
     Cubic VRH:   K_V = K_R = (C_11 + 2·C_12) / 3
                  G_V = (C_11 − C_12 + 3·C_44) / 5
                  G_R = 5·(C_11 − C_12)·C_44 / (4·C_44 + 3·(C_11 − C_12))
                  K_VRH = (K_V + K_R)/2,   G_VRH = (G_V + G_R)/2
                  E = 9·K_VRH·G_VRH / (3·K_VRH + G_VRH),   ν = (3·K_VRH − 2·G_VRH) / (2·(3·K_VRH + G_VRH))
     ```
     (with full general anisotropic compliance `S = C⁻¹` Voigt/Reuss invariants for hexagonal/trigonal phases such as C14 `Fe₂Ti` and layered `LiNiO2`).
   - **Pugh Ductility & Rice–Thomson Cleavage Override:** Flags intrinsic brittleness when Pugh's ratio `K/G < 1.75` or when independent slip systems fall below the 5-system von Mises ductility criterion, combining relaxed cleavage surface energy `γ_s` and unstable stacking fault energy `γ_usf` to emit explicit brittle fracture toughness `G_c ≥ 2·γ_s` (e.g., B2 FeTi with 3 `⟨001⟩{110}` slip systems and C14 `Fe₂Ti` Laves with `G_c = 18 J/m²`).
   - **Phonopy-QHA Thermal Properties & SGTE Unary-Anchored Liquid:** Computes 5-volume supercell quasi-harmonic `C_v(T)`, `C_p(T)`, and linear thermal expansion `α_L(T)`, adds SQS/CE mixing thermodynamics and Inden–Hillert–Jarl magnetism, and anchors liquid Gibbs energy and invariant temperatures (`T_solidus`, `T_liquidus`) to SGTE unary reference data to avoid systematic 0 K PBE / uMLIP softening errors.
   - **Live Cloud GPU Verification (`baker/colab_live_umlip.py`, NVIDIA Tesla T4, `MACE-MPA-0` MIT + `Phonopy 4.11.0`, total wall-clock `66.5 s`, archived in `paper/data/colab_mace_qha_results.json`):**

| Crystal System | Relaxed Lattice (`Å`) | `ρ` (`kg/m³`) | `C_11 / C_12 / C_44` (`GPa`) | `E` (`GPa`) | `ν` | Pugh `K/G` | Live Cleavage / Phonopy-QHA / Eigenstrain Output |
|---|---|---:|---|---:|---:|---:|---|
| `Fe_bcc` | `a = 2.8766` | `7791.2` | `295.02 / 162.51 / 130.10` | `256.63` | `0.2931` | `2.083` | `γ_s^(110) = 2.329 J/m²` (0 K PBE baseline showing need for 300 K thermal/magnetic calibration to `210.04 GPa`) |
| `Cu_fcc` | `a = 3.6392` | `8757.7` | `157.00 / 117.81 / 78.62` | `121.91` | `0.3447` | `2.887` | `−1.69%` vs. experimental `124 GPa` |
| `Al_fcc` | `a = 4.0387` | `2720.6` | `114.65 / 64.75 / 29.25` | `74.02` | `0.3484` | `2.965` | Ductile FCC matrix (`K/G > 1.75`) |
| `FeTi_B2` | `a = 2.9550` | `6674.3` | `340.26 / 91.38 / 90.19` | `257.35` | `0.2540` | **`1.699`** | `γ_s^(110) = 2.394 J/m²`; QHA `300→1100 K`: `C_p = 438.3 → 497.7 J/(kg·K)` (`C_v = 431.8 → 476.9`), `α_L = 0.777 → 0.857 × 10⁻⁵ K⁻¹` |
| `Fe2Ti_C14` | `a = 4.7991, c = 7.7655` | `6842.2` | `235.69 / 92.06 / 63.90` (`C_33 = 268.18`) | `183.30` | `0.2803` | `1.943` | Hexagonal Laves brittle intermetallic phase |
| `LiNiO2_cathode` | Full `a=2.8982, c=14.3495`; 67% delith. `a=2.8350, c=14.0688` | — | `206.39 / 92.73 / 40.22` (`C_33 = 196.81`) | `112.90` | `0.3210` | `2.460` | Live 67% delithiation breathing eigenstrain **`ΔV/V = −6.19%`** (informing `cards/nmc811_cathode`) |

---

## Mechanism 3: Locked `136 B` 3D `ParticleSoA`, Sparse `4×4×4` Bricks, `7×7×7` SMEM Halo & CAS-Only Tag Flush

To simulate `E = 211 GPa` solids (`c_p ≈ 5.9 km/s`, `Δt ~ 10⁻⁷ s`, elastic strain `O(10⁻³)`) in FP32 GPU compute without ULP position stalling or catastrophic cancellation, the engine locks all particle and grid records via `static_assert` across C++20 and GLSL (`engine/include/engine/sim_shared.h`, `engine/shaders/g2p2g.comp`):

### 3.1 Locked `136 B` `ParticleSoA`, Separate `16 B` `x0_crack`, `80 B` `GNode3D` & `32 B` `GVel3D`

| Buffer / Struct | Size (B) | Type / Layout | Exact Bit-Level Semantics |
|---|---:|---|---|
| `ParticleSoA.px_m` | 16 | `uvec4` | `xyz`: 32-bit fixed-point cell position = **11-bit cell index `[0..2047]`** + **21-bit fractional offset** (`~0.95 nm` at `dx = 2 mm`, eliminating FP32 sub-ULP freezing); `w`: `mat_id[7:0] \| body_id[17:8] \| regime_flags[23:18] \| seed[31:24]`. |
| `ParticleSoA.pv_h` | 16 | `vec4` | `xyz`: FP32 velocity `[m/s]`; `w`: exact FP32 excess specific enthalpy `h_excess = h − h(293.15 K) [J/kg]`. |
| `ParticleSoA.ph0, ph1, ph2_s` | 48 | `3 × vec4` | Column-major 3×3 displacement gradient **`H = F − I`** updated via `H ← H + Δt · C · (I + H)`, preserving full 23-bit mantissa accuracy for `O(10⁻³)` elastic strains in cancellation-free Hencky polar/eigen decomposition; `ph2_s.yzw` = `(ε_p, D_damage ∈ [0,1] or vc, hot_tear_aux)`. |
| `ParticleSoA.pz` | 16 | `uvec4` | `8 × FP16` via `packHalf2x16`: `[x_alloy, f_1, f_2, f_3, ln(d_µm), ln(ρ_disl), T_cached_K, oxide_nm]`. |
| `ParticleSoA.pc0, pc1, pc2_f` | 40 | `2×vec4 + uvec2` | 3×3 APIC affine velocity matrix `C` (`36 B`) + **4-byte octahedral fiber/layer descriptor `pc2_f.y`**: bits `[23:0]` = `2 × 12-bit` octahedral unit reference-frame vector `n_0`; bits `[31:24]` = 8-bit texture / interlayer weld strength `s ∈ [0, 1]`. |
| **Separate `x0_crack`** | 16 | `vec4 / uvec4` | Render-only rest coordinates `X_0[3]` (`12 B`) + `crack_oct24_flags8` (`4 B`: 24-bit octahedral crack-plane normal + 8-bit flags), completely excluded from G2P2G bandwidth. |
| **`GNode3D`** | 80 | Two-slot grid node | Two multi-body contact slots (`slot0`, `slot1`), each carrying `tag` (`body_id + 1`), accumulated mass `m`, momentum `p[3]`, thermal energy `m·h`, and outward body normal `n[3]` (`40 B × 2`). |
| **`GVel3D`** | 32 | Grid velocity record | Post-contact resolved velocities `v_0[3]`, `v_1[3]` and contact/friction state (`32 B/node`). |

**Drift-Free Reference-Frame Fiber Orientation (`pc2_f.y`) & Plastic-Spin Transport:** Because polar decomposition `henckyFromH3(H, RmI, V, eps)` outputs total polar rotation `R = I + RmI` (not incremental spin `dR`) and principal right-stretch eigenvectors `V[0..2]` in the reference frame (with `kMax = argmax(eps)`), keeping the unit fiber/layer axis `n_0` in the reference frame makes the squared alignment evaluation **exact, frame-invariant, and free of 24-bit octahedral re-quantization drift**:

```text
(R · n_0) · (R · V[kMax])  ≡  n_0 · V[kMax],    kMax = argmax_{k ∈ {0,1,2}} ε_k
```

During large plastic flow, molten extrusion, or forging elongation where material fibers reorient permanently relative to the lattice, `n_0` is updated via incremental spin (`n ← dR · n`) or **Jeffery / plastic-spin transport**:

```text
dn_0/dt = λ_f · (D_p · n_0 − (n_0ᵀ · D_p · n_0) · n_0),   λ_f ∈ [0, 1]   (re-normalized & packed into pc2_f.y[23:0])
```

### 3.2 Sparse `4×4×4` Bricks, `(brick_id, body_id)` Radix Sort, Dual-Mode Rebuild Law & CAS-Only Flush

- **Sparse Brick Grid & Zero-Hash Stencil:** Active cells allocate `4×4×4` bricks (`64` nodes/brick) via a 65,536-slot open-addressed hash table and a precomputed 27-neighbor table `brickNeighbors[brick · 27]`. A zero-CPU-readback 8-pass 4-bit LSD GPU radix sort (`radix_sort.comp`) orders particles into contiguous `BrickRun` ranges `(brick_id, body_id, run_start, run_count)`.
- **Fused G2P2G with `7×7×7` SMEM Halo & Cooperative `AMLP` Cache:** Each 256-thread workgroup processes one `(brick_id, body_id)` run in 256-particle batches, cooperatively loads the `1.52 KB` `AMLP` once into `sMlpWords`, and accumulates quadratic B-spline P2G scatter into a `7×7×7` (`343`-node, `[-1..5]³`) SMEM halo.
- **Dual-Mode Rebuild Law & Adaptive Batch Displacement Budget (`engine/src/sim.cpp`):** Topology rebuild triggers on substep `n` under the compound predicate:
  ```text
  Rebuild(n)  ⇔  always_rebuild  ∨  bricks_dirty  ∨  (accum_max_disp ≥ η_drift · dx,  η_drift = 0.35)
                 ∨  (max_b Ma_b ≥ 0.1)  ∨  (ΔN_fracture > 0)
  ```
  - **Deterministic Per-Substep Split Mode (`always_rebuild = true`):** Sets `batch = 1`, executing `G2P-only (SKIP_P2G = 2) → rebuildBricksAndSort → clearGrid → P2G-only (SKIP_G2P = 1)` on every substep for bit-exact step-invariant verification and extreme high-Mach splashes/splits.
  - **Drift-Amortized Fused Fast Path (`always_rebuild = false`):** Preserves a `0.15 · dx` margin inside the hard `0.50 · dx` `7×7×7` halo boundary by computing an adaptive batch budget per GPU submission:
    ```text
    safe_steps = clamp(floor((0.35 · dx − accum_max_disp) / max(v_max · dt, 10⁻¹⁸)), 1, max_batch_per_submit)
    ```
    (seeded with `0.30 · dx` immediately following a rebuild), running fused `G2P2G` across `safe_steps` substeps before executing `G2P-only → rebuildBricksAndSort → P2G-only`.
- **CAS-Only Tag Flush (Vulkan Memory Model Data-Race-Free):** Flushing each non-zero SMEM halo node `g` into two-slot global `GNode3D[g]` claims `slot0` or `slot1` exclusively via `atomicCompSwap` with **zero plain reads prior to `atomicAdd`**:
  ```text
  uint myTag = body_id + 1u;
  uint prev0 = atomicCompSwap(grid[g].tag0, 0u, myTag);
  if (prev0 == 0u || prev0 == myTag) {
      atomicAdd(grid[g].slot0.mass, m);  atomicAdd(grid[g].slot0.mom, p);  atomicAdd(grid[g].slot0.norm, n);
  } else {
      uint prev1 = atomicCompSwap(grid[g].tag1, 0u, myTag);
      if (prev1 == 0u || prev1 == myTag) {
          atomicAdd(grid[g].slot1.mass, m);  atomicAdd(grid[g].slot1.mom, p);  atomicAdd(grid[g].slot1.norm, n);
      }
  }
  ```
- **`SLAB_2D` Specialization Constant (`constant_id = 0`):** Compiles the exact same SPIR-V compute shader into full 3D (`SLAB_2D = 0`, 27-node stencil) and quasi-2D plane-strain validation slabs (`SLAB_2D = 1`, 9-node constant-folded Z-loop with full 3×3 `H`) with zero runtime branch penalty.

---

## Mechanism 4: Regime-Adaptive `211 GPa` 3D Solver Stack

Four complementary solvers share the exact Material Card ABI and physical state without softening `E = 211 GPa`:

1. **Mode A — True-SI Explicit Sparse-Brick 3D MPM (`SimEngine`):** Wave-resolving ground truth verified to `0.359%` 3D P-wave speed (`5900.14` vs. `5921.42 m/s`), `0.412%` S-wave speed, `0.375%` 3D uniaxial-strain Hugoniot elastic limit (`HEL = Y(1−ν)/(1−2ν)` on both steel `933.25 MPa` and Al 6061 `545.92 MPa`), `1.58% / 0.96%` 3D OFHC Cu Taylor cylinder (`L_f / D_f`), and `9.20 × 10⁻⁸` insulated enthalpy conservation.
2. **Mode B — Brick-Coarsened FP64 3D QM6/EAS-9 Incompatible-Mode FEM (`engine/src/fem_3d.cpp`):** Augments 8-node hexahedral elements with 9 Wilson–Taylor QM6 / Simo–Rifai EAS-9 incompatible bubble modes `M_i(ξ) = 1 − ξ_i²` (`i = 1, 2, 3`) mapped with element-center Jacobian scaling `(det J_0 / det J_g) · J_0⁻ᵀ · ∇_ξ M_i` so curved shells satisfy the constant-strain patch test. Exact local `9 × 9` **FP64 Cholesky static condensation** eliminates all incompatible DOFs per element:
   ```text
   K_e = K_uu − K_uα · K_αα⁻¹ · K_αu,       f_e = f_u − K_uα · K_αα⁻¹ · f_α
   ```
   curing thin-wall Q1 shear locking (`+72.34% → +1.24%`) with zero added global DOFs and delivering **`84.6×–144.6×`** speedups over Mode A on matched 3D bars at `0.29%–1.34%` frequency error. Global sparse symmetric systems use upper-triangular CSC FP64 `LDLᵀ` with automatic flop-based selection between Nodal RCM and Nodal Minimum Degree, plus 3-2-1 isostatic pinning for unconstrained quasistatic solves.
3. **Mode C — Mixed Primal–Dual Stiff Elastoplasticity with FP64-Accumulated Krylov (`MixedStiffSolver3D`, `engine/src/mixed_mpm.cpp`):** Solves `210 GPa` elastoplastic impact at `10×–50×` explicit CFL (`2.67×` wall-clock speedup at `50×` CFL where explicit MPM diverges to `4.89 × 10¹⁴`) via the symmetric Mandel 6-space saddle-point velocity–stress system:
   ```text
   [ M / Δt     −Bᵀ   ] [ v^{n+1} ]   [ (M / Δt)·v^n + f_ext ]
   [  −B      −C_ep   ] [ σ^{n+1} ] = [     −C_ep · σ^n      ]
   ```
   using compact `2×2×2` selective reduced volumetric integration (SRI), exact J2 radial return with consistent elastoplastic Mandel compliance tangent `C_ep = ∂ε_ep / ∂σ`, two-way 6-DOF rigid striker impulse coupling, and **FP64-accumulated residual and Krylov inner products** overcoming the FP32 conditioning wall (`1.41 × 10⁻¹¹` FP64 vs. `1.28 × 10⁻⁷` FP32 relative residual at `50×` CFL).
4. **Mode D — Mach-Adaptive 3D Sparse-Brick Pressure Projection (`MachAdaptiveProjector`, `engine/shaders/project_3d.comp`):** Evaluates per-brick maximum Mach number `Ma_b = max_{i ∈ b} ‖v_i‖ / c_sound` and constructs a binary brick mask `incomp[b] = (Ma_b < 0.1)`:
   - **Low-Mach bricks (`Ma_b < 0.1`):** Solved via MAC-adjoint PCG with in-SMEM `4×4×4` Brick-SSOR and Galerkin coarse-brick preconditioning (`A_c = R · A · Rᵀ`), achieving `57,617×–157,420×` divergence reduction in `1.175 ms` GPU time at `10×` Tait CFL, followed by selective fluid `H = 0` reset strictly on incompressible bricks.
   - **High-Mach bricks (`Ma_b ≥ 0.1`):** Masked out of projection so compressible Tait-EOS shocks and `450 m/s` (`Ma = 0.305`) water-hammer jets propagate untouched (`max |Δv| = 3.05 × 10⁻⁵ m/s`).

---

## Mechanism 5: Zero-Copy GPU Surface Nets with Crack Carving → Live Voxel-to-QM6 3D Modal Acoustics, Coupled 4-Body Forging & Casting

An end-to-end zero-copy fracture-to-sound and workshop-acoustics pipeline connects deforming/cracking 3D particles and parametric forged/cast geometries directly to watertight surface rendering and real-time physical audio (`surface_nets.comp`, `fem_3d.cpp`, `audio.cpp`, `anvil_acoustics.cpp`, `bell_pit.h`):

### 5.1 4-Stage Per-Body GPU Surface Nets with Anisotropic Fissure Carving

- *Stage 1 (Occupancy, Attributes & Fissure Carving):* Splats per-body particle occupancy `w_p(x)` and microstructure attributes (`T_K, f_1..3, oxide_nm, X_0, fiber_s, D`) into `4×4×4` bricks. Wherever `D_p > D_cut` (`D_cut = 0.65`), occupancy is attenuated anisotropically along the unpacked 24-bit octahedral crack normal `n_c` from `x0_crack`:
  ```text
  w_eff(x, p) = w_p(x) · (1 − g_carve · smoothstep(0.65, 1.0, D_p) · clamp(|(x − x_p) · n_c| / dx, 0, 1)),   g_carve = 0.85
  ```
  physically carving opposing fissure walls and splitting through-cracked bodies into multiple watertight topological components without CPU remeshing.
- *Stages 2–4 (Dual Vertex Placement, Zero-Copy Indirect Emission & Taubin Smoothing):* Places one `64 B` `SurfaceVertex` per sign-changing cell with central-difference normals, emits `+X/+Y/+Z` dual quads/triangles across bricks via `brickNeighbors[brick · 27]` directly into `VkDrawIndexedIndirectCommand` buffers (`0.31–0.48 ms` GPU time, zero CPU readback), and optionally applies volume-preserving Taubin `(λ = 0.33, µ = −0.34)` smoothing.

### 5.2 Live Voxel-to-QM6 Arbitrary-Shape 3D Modal Eigensolver

Coarsens occupied particle voxels directly into an 8-node QM6/EAS-9 hexahedral mesh with per-element damage stiffness knockdown `E_eff,e = ((1 − D_e)² + 10⁻⁴) · E_e(T_e, z_e)` and internal friction `Q_e⁻¹(z_e, T_e)`. A **Thick-Restart Shift-Invert Block Lanczos** solver (`block_size = 3` for degenerate 2-fold doublets, exact `M`-orthonormal deflation of 6 rigid-body modes) solves `K · φ_k = ω_k² · M · φ_k`, extracting strain-energy-weighted modal damping `ζ_k = 0.5 · (φ_kᵀ K_{Q⁻¹} φ_k) / (φ_kᵀ K φ_k)` and hit-point amplitudes `A_k = |φ_k(x_hit) · n_hit|`. On Bench 3's `.tdb`-free `fe_ti` crucible, fundamental pitch tracks brittle fracture continuously (`7568.9 Hz` intact → `6948.9 Hz` fissured → `5587.3 Hz` split); on axisymmetric Perrin bells, a 3-hex soundbow crack splits Hum by `140.8 ct` (`Δf = 21.93 Hz`).

### 5.3 Lock-Free 64-Resonator Complex-Phasor Modal Audio Synthesizer (`ModalAudioEngine`)

Synthesizes 48 kHz mono/stereo audio through a wait-free 512-slot SPSC ring buffer (zero mutexes or heap allocations on the audio callback) using up to **64** exact complex-phasor resonators:

```text
z_k[n] = exp((−σ_k + i·ω_{d,k}) · Δt_audio) · z_k[n−1] + d_k[n],    σ_k = ζ_k · ω_k,    ω_{d,k} = ω_k · √(1 − ζ_k²)
```

excited by **32-pulse** overlapping half-sine mallet contact pulses (`0.2 ms` iron to `2.0 ms` soft wood), TPT state-variable-filter Leidenfrost quench steam hiss, and 4-mode crystalline martensitic crack *pings*. Cracked-bell doublet pairs beat physically at `22.00 Hz` (`SNR 29.3×` over intact).

### 5.4 Coupled 4-Body 3D QM6 Forging Acoustics & Strickle-to-Mould *Luftpfeifen* Casting

1. **Coupled 4-Body 3D QM6 Forging Synthesizer (`ForgingAcoustics::triggerBlow`, `anvil_acoustics.cpp`):** Couples (1) a `142.4 kg` 3D QM6 London-pattern steel anvil (`1393–3409 Hz`, strike stations `h_n ∈ [−1, +1]`: heel `−0.80`, center face `0.00`, horn base `+0.55`, horn tip `+0.88`), (2) a `1.50 kg` 3D QM6 cross-peen/rounding hammer head (`6274–15032 Hz`), (3) a seasoned oak anvil stump (6 modes, `92–336 Hz`, `ζ ≈ 0.051–0.084`), and (4) the thermally evolving 3D billet (`f(T) ∝ √(E(T)/E_0)`). Thermal mechanical-impedance coupling across `300 K → 1023 K → 1373 K` follows:
   ```text
   σ_y(T_C)          = 40 + 610 / (1 + exp((T_C − 630) / 115))                   [MPa]
   e_cold            = clamp((σ_y − 45) / (645 − 45), 0, 1),   hotness = 1 − e_cold
   horn_prox         = clamp((h_n − 0.25) / 0.65, 0, 1)
   contact_ms        = (0.24 + 2.90 · hotness^1.25) · m_face                     (m_face = 1.12 flat, 0.84 peen)
   anvil_gain        = (0.10 + 0.44 · √e_cold) · (1 + 0.16 · horn_prox) · A_blow
   hf_atten(f_kHz)   = 1 / (1 + 3.6 · hotness · f_kHz²)
   ζ_eff             = ζ · (1 + 3.0 · hotness) + 0.0085 · hotness^1.5
   impact_bright_hz  = 540 + (4400 [flat] or 5400 [peen]) · e_cold + 1100 · horn_prox · e_cold
   scale_crackle     = 0.060 · clamp((T_C − 740) / 360, 0, 1) · A_blow
   ```
   yielding **`5.12×`** cold-vs-hot spectral centroid contrast and **`+31.8 dB`** high-frequency (`> 1.5 kHz`) contrast.
2. **Interactive 2D-Strickle-to-3D-Mould & *Luftpfeifen* Venting (`apps/bench/bell_pit.h`):** Five draggable strickle-board handles (`BellStrickleParams`, presets `Gloriosa`, `Theophilus`, `Liberty`) sweep the 3D revolved loam core (*Kern*), domed cope (*Mantel*), and bronze bell across `Moulding → Venting → Pouring → BreakMould → RingTune`. Boring `0 → 4` cylindrical 3D *Luftpfeifen* gas vents through the cope drops trapped gas/shrinkage casting porosity from **`15.60% → 0.80%`**, directly governing crack nucleation and background 3D QM6 `PerrinPartials` evaluation.

---

## Mechanism 6: Continuum-Driven Multi-Scale `mm → 100 µm → 5 nm` Loupes & Interactive 3D Cutaway Cap

Interactive GPU inspection shaders (`loupe.frag`, `cutaway_cap.frag`) render three physical length scales simultaneously from the per-particle continuum state `(pz, H, pc2_f.y, ph2_s.z)` without discrete grain meshes or atomic coordinate buffers:

1. **Macro Scale (`mm` — Interactive 3D Cutaway Cap):** Clips geometry against a movable plane SDF `φ_cut(x) = (x − x_plane) · n_plane`, shading the solid interior cap directly from interpolated phase fractions, Planck blackbody `T_K`, von Mises iso-contours (`200 MPa`), `50%` martensite *hamon* contours, casting porosity, temper oxide interference (`oxide_nm`), and damage fissures (`D > 0.2`).
2. **Mesoscale (`100 µm` — Live 3D Voronoi Metallograph Loupe):** Synthesizes an anisotropic 3D polycrystalline cross-section driven by continuum grain diameter `d_µm = clamp(exp(ln_d_um), 5, 120)` (`scale = clamp(95 / d_µm, 2.2, 10)`), forging-fiber stretch along `n_fiber` (`p_aniso = n_f (p·n_f)·mix(1, 0.42, s) + n_⊥ (p·n_⊥)·mix(1, 1.85, s)`, general tensor form `S_f = I + α·s·(n ⊗ n)`), and continuum strain distortion `q_3 = (I + H_clamped) · [p_aniso · scale, z_0]` (or pullback metric `(I + H)⁻¹` for true Lagrangian grain deformation). Nearest/second-nearest Voronoi cell distances yield grain boundaries `edgeDist = √d_2 − √d_1` and phase-switched interior micro-textures (martensite lath packets, pearlite lamellae, dislocation slip bands `ln_rho_disl`, Cu–Sn `α/δ` dendrites, B2 FeTi APDs + `60°` C14 Laves plates + Rice–Thomson cleavage cracks for `D > 0.18`).
3. **Nanoscale (`5 nm` — Live 3D Bravais Crystal Lattice Loupe):** Evaluates analytic ray-sphere / SDF intersections over a deformed Bravais unit-cell cluster transformed by continuum strain `H` and BCT martensite tetragonality `c/a` (`L = (I + H_clamped) · diag(1/√(c/a), c/a, 1/√(c/a))`), with Debye–Waller thermal vibration proportional to `√T_K`:
   ```text
   v_th(t)  = A_DW · √(T_K / 300) · [sin(17t + φ_x), cos(19t + φ_y), sin(21t + φ_z)],   A_DW = 0.042
   c_i(t)   = L · (a_0 · s_i) + v_th(t),      sdf(r) = min_i (‖r − c_i(t)‖ − R_species(i))
   ```
   dynamically switching crystal basis and solute occupancy (`Fe–C` BCC/FCC/BCT + octahedral C; `Cu–Sn` FCC + substitutional Sn; `Fe–Ti` ordered B2 CsCl + hexagonal C14 Laves kagome rings).

---

## Mechanism 7: Bidirectional Sim-to-Physical Fabrication, Acoustic Diagnostic Bridge & Everyday Real-Object Lab

Zero-dependency C++20 fabrication exporters, acoustic diagnostics, and everyday physical verification (`physical_bridge.cpp`, `apps/real_object_lab/main.cpp`, `apps/capture_bridge/server.py`) close the loop between simulation and physical objects:

### 7.1 Millimeter-Scaled Binary STL Export & 7.2 1:1 True-Millimeter Craft SVGs

- **Binary STL (`exportSurfaceMeshToStl`, `exportFemMeshToStl`, `readAndValidateBinaryStl`):** Writes exact `84 + 50 · N_tri` byte IEEE-754 little-endian `.stl` meshes scaled `1000×` to millimeters (`0.000001%` enclosed volume parity on a 43,200-particle cracked GPU blade, `39.8955 cm³`, `5,556` tris; `0.0000%` on the 214 kg Perrin bell FEM shell, `23,882.4 cm³`, `2,016` tris; `0` degenerate/NaN/flipped facets).
- **1:1 Printable Craft SVGs (`exportBellStrickleSvg`, `exportBladeProfileSvg`):** Emits XML-validated true-mm SVGs (`436.0 × 684.0 mm` bell strickle; `402.0 × 186.7 mm` differential-quench blade) with embedded `50.000 mm` calibration ruler bar, vent/bore markers, pre-quench vs. QM6 *sori* curvature, *hamon* contours, and metallurgical schedules.

### 7.3 Physical-to-Digital Strike Audio & Blind Crack Matcher

`analyzeStrikeAudio` (`N_fft = 65,536`, `Δf = 0.732 Hz` at `48 kHz`, Hann window) computes parabolic log-magnitude sub-bin peak frequency and narrowband Blackman quadrature-demodulated log-envelope `Q⁻¹`:

```text
δ = 0.5 · (L[k−1] − L[k+1]) / (L[k−1] − 2·L[k] + L[k+1]),     f_peak = (k + δ) · (f_s / N_fft)
Q_k⁻¹ = 6 · ln(10) / (2π · f_k · T_{60,k}) = −slope_envelope / (π · f_k)
```

Under `-45 dB` broadband noise on the 214 kg Perrin Taylor bell, `compareRecordedToFemModes` recovers all 5 intact partials within **`0.071 ct`** (`score 100.0/100`) and `Q⁻¹` within **`0.1%`**, and blindly detects a 3-hex soundbow crack (`140.85 ct` FEM) at **`140.83 ct`** (`21.92 Hz` beat, **`0.015 ct`** error, `score 99.8/100`).

### 7.4 Everyday Real-Object Acoustic Lab (`real_lab`), `V = m/ρ` Inversion & 4-Object Smartphone Validation

`apps/real_object_lab/main.cpp` (also standalone via `REAL_LAB_STANDALONE_NO_VULKAN`) provides 5 mm-parameterized 3D QM6/EAS-9 geometries (`glass` with non-degenerate central elliptical O-grid solid bottom, `bar`, `bowl` spherical/cylindrical, `bell`, and arbitrary photo-traced `--shape=profile` axisymmetric shells), 10 built-in everyday material presets, live mic / WAV capture, blind doublet detection, and single-file offline HTML5 `<canvas>` + Web Audio reports (`real_vs_sim.html`). For closed vessels where interior wall thickness cannot be calipered, weighing the object (`m`) constrains revolved shell wall thickness via:

```text
V(t) = π · ∫_0^H [ r_out(z)² − (r_out(z) − t(z))² ] dz + V_base(t_b) = m / ρ
```

**Real-World Household Physical Validation (Consumer Smartphone 48 kHz Mic via `apps/capture_bridge` → Headless `real_lab`):**

| Physical Household Object | Scale Mass & Dimensions (`mm`) | Mode | 3D QM6 Predicted | Measured (Phone Mic) | Pitch Error | Damping (`Q⁻¹`, `T_60`) & Blind Asymmetry Finding |
|---|---|---|---:|---:|---:|---|
| **Drinking Glass** (Soda-Lime) | `395 g` (`D=85, H=135`, taper `0.80`, `V=m/ρ → t=3.86`) | `m = 2` | `1939.74 Hz` | `1946.29 Hz` | **`+5.8 ct`** (`+0.34%`) | `Q⁻¹: 6.00 vs. 7.51 × 10⁻⁴` (`T_60: 1.89 vs. 1.51 s`) |
| **Dinner Knife** (304/316 Stainless) | `110 g` (`L=250, W=14, t=3.98`, `~22%` nodal support) | M1 / M8 | `325.50 / 4447.49 Hz` | `310.89 / 4454.46 Hz` | `−4.5%` / **`+2.7 ct`** | **`8/14` partials matched** (`+0.16%` on M8) |
| **Mixing Bowl** (304/316 Stainless) | `175 g` (`R=90, H=74, t=0.65`) | `m = 3` | `416.33 Hz` | `417.74 Hz` | **`+5.9 ct`** (`+0.34%`) | `59.3 dB` SNR; spun-rim doublet `414.59 / 417.74 Hz` (**`13.1 ct`**, `3.15 Hz` beat) |
| **Stoneware Coffee Mug** (incl. Handle) | `326 g` (`D=88, H=90, t=4.8, t_b=9.0`, mesh `321.0 g`) | `m = 2` | `2372.08 Hz` | `2368.67 Hz` | **`−2.5 ct`** (`−0.14%`) | `68.9 dB` SNR (`Q⁻¹: 1.50 vs. 1.67 × 10⁻³`); blind **`108.5 ct`** handle split (`2224.73 / 2368.67 Hz` → **`+13.3%`** modal mass perturbation matching `~12%` handle mass) |

---

## Mechanism 8: Enabling Generalizations, Structural Equivalents, Multi-Domain Extensions & Closed-Loop Inverse Calibration

To ensure complete enablement across the design space under **35 U.S.C. § 112(a)** and **EPC Art. 83** and foreclose narrow derivative patenting, we explicitly disclose the governing equations, binary extensions, and dataflows for every generalization below.

### 8.1 Compute Backends, Quantized Preconditioners, Multi-GPU Sparse Bricks & Hybrid Multi-Physics Coupling

- **Architecture-Agnostic Compute & Numeric Formats:** Mechanisms 1–7 execute identically on Vulkan (GLSL/SPIR-V), CUDA/PTX, Metal (MSL), DirectX 12 (HLSL/DXIL), WebGPU (WGSL), SYCL/oneAPI, OpenCL, CPU SIMD (AVX2/AVX-512/NEON/SVE), and tensor/matrix accelerators (NPUs/TPUs/FPGAs/ASICs). `ALUT` and `AMLP` payloads generalize from FP16 to **FP8 (`E4M3`/`E5M2`)**, **BF16**, **TF32**, **INT8**, **INT4**, or microscaling block-floating-point formats via per-layer quantization header metadata `(scale_ℓ, zero_point_ℓ)` (`W_q = round(W / scale_ℓ) + zero_point_ℓ`), paired with FP32/FP64 accumulation.
- **Generalized `B³` Sparse Bricks & 33-Bit Morton Multi-GPU Ghost-Halo Exchange:** The `4×4×4` brick / `7×7×7` halo generalizes to any brick size `B³` (`2³`, `4³`, `8³`, `16³`, OpenVDB/NanoVDB, SPGrid, sparse octrees) with quadratic B-spline SMEM halo `(B + 3)³`. Across `N_GPU` devices, each active brick coordinate `(b_x, b_y, b_z)` receives a **33-bit Morton space-filling key `M(b_x, b_y, b_z)`**, contiguous Morton ranges are assigned to GPUs `d ∈ {0, …, N_GPU − 1}`, and a **1-brick (`B`-node) ghost halo** of 80 B `GNode3D` records is exchanged via NVLink/PCIe P2P, CUDA-aware MPI, or Vulkan external memory after P2G flush, merging matching `body_id` tags (`tag0`/`tag1`) via CAS-protected momentum and normal summation prior to grid velocity updates.
- **Low-Precision Neural / Algebraic Preconditioners Inside FP64 Flexible Krylov:** Inside `MixedStiffSolver3D` and `MachAdaptiveProjector`, each Krylov iteration evaluates a reduced-precision (`FP8`/`FP16`/`INT8`) preconditioner `z_k = P_low(r_k)`—implemented as a `4×4×4` brick-local GNN/MLP operator surrogate, Chebyshev polynomial filter, or incomplete Cholesky/LU factorization fused with coarse-brick Galerkin projection `A_c = R · A · Rᵀ`—while executing Polak–Ribière / Flexible PCG / FGMRES inner products `α_k, β_k = ⟨r_k, z_k⟩_FP64` in strict IEEE-754 FP64 so low-precision preconditioner noise never stalls convergence above `10⁻¹¹`.
- **Conservative Two-Slot `GNode3D` Multi-Solver Coupling (MPM ↔ QM6 FEM ↔ DEM ↔ CFD):** At shared brick nodes `i`, MPM continuum particles, QM6 FEM boundary nodes, DEM rigid/granular particles, and Mach-adaptive CFD particles scatter mass `m_{i,s}`, momentum `p_{i,s}`, and outward normal `n_{i,s}` into `slot0` and `slot1` via CAS, resolving conservative normal and Coulomb tangential contact impulses within the same substep:
  ```text
  Δj_i = (m_{i,0} · m_{i,1} / (m_{i,0} + m_{i,1})) · [ max((v_{i,0} − v_{i,1}) · n_i, 0) · n_i
         + min(µ · |(v_{i,0} − v_{i,1}) · n_i|, ‖Δv_{i,t}‖) · t̂_i ]
  ```
  interpolating `±Δj_i` back to FEM nodal forces, DEM linear/angular velocities, and MPM/CFD grid velocities (equivalently via mortar/penalty velocity continuity across MPM–FEM boundaries).

### 8.2 Open-Standard Material Card ABI Extensions: Multi-Material Welds/FGM, Tensor-Train `ALUT`, `ALRA` LoRA, ICNN/Clausius–Duhem, Non-Local Operators & `ACRD` Provenance

- **Multi-Material Welds, Dissimilar-Alloy Dilution & Functionally Graded Materials (FGM):**
  1. *Heterogeneous Dispatch:* Index `LutBounds lutBounds[256]` per `mat_id` in SSBO (rather than a single global UBO) and partition mixed-material runs via `(brick_id, body_id, mat_id)` sort keys or subgroup-balloted multi-bank SMEM `sMlpWords[K][380]`.
  2. *Continuous Barycentric Dilution `w ∈ Δ^{M−1}`:* Advect and diffuse mixing weights `dw/dt = ∇ · (D_liq(T, f_liq) ∇w)` across melt pools and FGM transitions; evaluate mass-weighted enthalpy `h_mix(T, w) = Σ_a w_a · h_a(T, x_a)` with 1-step Newton polish seeded from `T_0 = Σ_a w_a · T_{inv,a}(h_excess, x_a)`:
     ```text
     T^(1) = T_0 − (Σ_a w_a · h_a(T_0, x_a) − h_excess) / (Σ_a w_a · c_{p,a}(T_0, x_a))
     ```
     coupled with VRH / Hashin–Shtrikman blended moduli `K_eff(w), G_eff(w)` and harmonic conductivity `k_eff = (Σ_a (w_a/ρ_a) k_a⁻¹ / Σ_b (w_b/ρ_b))⁻¹`.
  3. *Reactive Intermetallic Interface Card Activation:* Whenever dissimilar dilution exceeds critical stoichiometry `Φ_AB(w) = 4·w_A·w_B > θ_react` at `T > T_react` (e.g., `Fe + Ti → fe_ti` B2/C14 Laves; `Al + Cu → θ-Al₂Cu`), activate/blend a dedicated **Interface Reaction Card `card_AB`** with brittle `G_{c,AB}` and a bilinear traction-separation cohesive law `(t_n(δ_n), t_s(δ_s))` across two-slot contact nodes `(slot0, slot1)`.
- **Rank-`R` Tensor-Train `N`-Dimensional `ALUT` Cascade:** Generalize 2D `(T, x)` tables to arbitrary `N`-D state spaces `(u_1 = T/H, u_2..u_k = composition, p, ε̇, dpa, RH, B/E-field)` using rank-`R` Tensor-Train (or Tucker/CP) factorization stored as a cascade of 2D/3D `RGBA16F` textures:
  ```text
  T(u_1, …, u_N) = G_1(u_1) · G_2(u_2) · · · G_N(u_N)
  ```
  where mode-1 retains pre-inverted monotonic `T_inv(u_H, u_2, …, u_N)` (`∂_H T_inv > 0`) for `O(N · R²)` zero-Newton temperature recovery.
- **Online Runtime `ALRA` LoRA Card Adapters (`r = 1..4`, `256–512 B` in SMEM):** Adapt deployed cards per machine or heat lot without modifying immutable base weights `W_ℓ^base`:
  ```text
  W_ℓ^eff = W_ℓ^base + (α / r) · B_ℓ · A_ℓ,     B_ℓ ∈ ℝ^{n_out × r},  A_ℓ ∈ ℝ^{r × n_in}
  ```
  updating `θ_LoRA = vec(A, B)` online via Extended Kalman Filter (EKF), Recursive Least Squares (RLS), or clipped SGD from live pyrometer `T(t)`, press/spindle load `F(t)`, and tap/ultrasonic modal frequencies `f_k(t)`.
- **Thermodynamic Guardrails (`Clausius–Duhem` / `ICNN`) & Non-Local Neural Operators:** Parameterize Helmholtz free energy `ψ(ε^e, T, z)` via an Input-Convex Neural Network (`W^(z) ≥ 0`, `softplus` activations) and enforce non-negative internal dissipation at runtime:
  ```text
  D_int = σ : ε̇^p − ρ · Σ_k (∂ψ / ∂z_k) · τ_k⁻¹(x) · (z_{k,∞}(x) − z_k) ≥ 0,     ∂H/∂T = c_p(T, x) ≥ c_{p,min} > 0
  ```
  Under the same bounded `(z_∞, τ⁻¹ > 0)` exponential / backward-Euler / Rosenbrock contract, `AMLP` generalizes across MLPs, **KANs**, **GNNs**, compact **Transformers**, **RBFs**, **B-splines**, **Chebyshev/Padé** expansions, **SINDy** symbolic ODEs, and **non-local brick-halo neural operators (`FNO`, `DeepONet`, `PINN`, `Neural-CDE`)** consuming `(∇T, ∇²z_k, ∇x_alloy, l_c²∇²D)`.
- **Cryptographic Provenance (`ACRD`), Confidential Supplier Cards & Federated Fleet Calibration (`DP-FedAvg`):**
  1. *`ACRD` Signed Manifest:* SHA-256 Merkle root over `(card.json, thermo_lut.bin, kinetics_mlp.bin, validation_ref.json, umlip_weights_sha256, ctest_gate_digest)` signed via Ed25519 / ECDSA / Sigstore X.509 for load-time safety verification.
  2. *Encrypted / Watermarked Commercial Cards:* AEAD encryption (`AES-256-GCM` / `ChaCha20-Poly1305`) decrypted inside a GPU Trusted Execution Environment (TEE) / driver enclave, paired with QAT null-space weight watermarking `W_wm = W + P_null · s_vendor`.
  3. *Federated Fleet Calibration (`DP-FedAvg`):* Factory sites aggregate clipped, Gaussian-perturbed LoRA gradients `g̃_i = clip(g_i, C) + N(0, σ_DP² · C² · I)` into a shared Material Card registry without transmitting proprietary part CAD, G-code, or audio.

### 8.3 Broad Material Classes, Industrial State Mapping, Continuous Active-Fracture/Chatter Audio & Conveyor QA

While the reference repository ships **19 Material Cards (`17` binary `ALUT`+`AMLP` + `2` scalar JSON)** spanning metals (`fe_c`, `cu_sn_bronze`, `fe_ti`, `copper_ofhc`, `aluminium_6061`, `stainless_304`, `wrought_iron`), FDM polymers (`pla_fdm`, `petg_fdm`, `abs_fdm`, `pa_cf_fdm`), woods (`oak_wood`, `spruce_wood`), ceramics/glass (`porcelain_industrial`, `stoneware_handmade`, `soda_lime_glass`), Li-ion cathode (`nmc811_cathode`), `water`, and `charcoal`, the ABI directly enables:

- **Tempered & Chemically Strengthened Glass:** Tool–Narayanaswamy structural relaxation fictive temperature `dT_f/dt = (T − T_f) / τ_g(T, T_f)` across `T_g`, `K⁺ ↔ Na⁺` ion-exchange surface eigenstrain `ε^IOX(x_K)`, geometric prestress stiffness `K_{σ,ij} = ∫_Ω (∇N_i)ᵀ σ_0 (∇N_j) dV` inside 3D QM6 `(K + K_σ) · φ = ω² · M · φ`, and stored tensile-core strain-energy fragment dicing density.
- **Viscoelastic Polymers & Elastomers:** Generalized Maxwell / Prony deviatoric stress branches `τ_visc = Σ_{m=1}^M τ_m` integrated via `expIntegrate` with WLF time–temperature shift `a_T(T)` and Gent / Arruda–Boyce finite chain locking (`I_1 → J_m`).
- **LPBF / DED / Welding Volumetric Heat Source & Inherent Strain:** Goldak double-ellipsoid or ray-traced laser energy deposition `Δh_{excess,p} = (Δt / ρ_p) · q_Goldak/Laser(x_p − x_beam(t))` directly into `pv_h.w`, Marangoni + recoil-pressure melt-pool tractions, dimensionless Lack-of-Fusion / keyhole porosity criteria `(Π_LoF, Π_KH) → φ_pore`, epitaxial columnar grain orientation `n ∥ ∇T / ‖∇T‖` packed into `pc2_f.y`, and multiscale inherent-strain `ε*` QM6 warpage pre-compensation.
- **Continuous Streaming Modal Audio During Active Fracture & CNC Machining Chatter:**
  1. *MAC-Matched Continuous Eigenmode Slewing:* As material is removed (machining), deposited (LPBF), or progressively cracked across background QM6 updates `t_m → t_{m+1}`, pair modes via the mass-weighted Modal Assurance Criterion:
     ```text
     MAC(φ_j^(m), φ_k^(m+1)) = |φ_j^(m)ᵀ · M · φ_k^(m+1)|² / [ (φ_j^(m)ᵀ · M · φ_j^(m)) · (φ_k^(m+1)ᵀ · M · φ_k^(m+1)) ]
     ```
     and linearly slew per-sample `(ω_{d,k}[n], σ_k[n])` inside `z_k[n]` with zero phase discontinuities.
  2. *Progressive Fracture Acoustic Emission (AE) & Regenerative Chatter Forcing `d_k[n] = φ_k(x_s[n])ᵀ · f_src[n]`:*
     ```text
     f_AE[n]  = Σ_{p : ΔD_p > 0} n_{crack,p} · √(2 · G_c(x_p, T_p) · E_{eff,p} · ΔV_p · ΔD_p) / Δt_audio
     f_cut[n] = K_c(σ_y(T, z, AMLP), w_flank) · b_cut · max(0, h_0 − (u(x_tool[n]) − u(x_tool[n − N_rev])) · n_chip) · n_cut + f_rub(w_flank)
     ```
- **Zero-Contact Inline Conveyor Acoustic QA & Upstream Process MPC:** Optical/ToF trigger excites moving parts (`v_belt`) via pulsed air-jet, EMAT, thermoelastic laser, or micro-impactor; a directional mic array or LDV applies conveyor-noise spectral subtraction and Doppler compensation and evaluates:
  ```text
  REJECT  ⇔  (max_k |Δf_{k,split}| > Δf_max)  ∨  (max_k |1200 · log₂(f_k^meas / f_k^QM6)| > c_max)  ∨  (Q_k^{-1,meas} > Q_{k,max}⁻¹)
  ```
  actuating a pneumatic reject diverter in real time, updating the serialized part twin `(x_alloy*, D*)`, and feeding drifting batch mean `(x̄_alloy, Ē_eff)` back into an upstream PID / Model-Predictive Controller (kiln temperature, sintering dwell, quench flow, or LPBF laser power).

**Industrial Domain State-Mapping Table (Unified `136 B` `ParticleSoA` + `ALUT`/`AMLP`):**

| Industrial Domain | `x_alloy` (`pz[0]`) | `pz[1..3]` Phases | `pc2_f.y` `(n_0, s)` | `H = F − I` Eigenstrain | Inline / Twin Acoustic QA Gate |
|---|---|---|---|---|---|
| **LPBF / DED Metal AM** | Solute / porosity `φ_pore` | Melt / columnar / equiaxed | Epitaxial `∇T/‖∇T‖` | Inherent thermal `ε*` | Lack-of-fusion `Δf`, delamination doublet |
| **Welding / Brazing** | Dilution `w_B` / C_eq | Weld / HAZ / intermetallic | Dendrite growth axis | Solidification + Bain | Hot/cold crack AE & doublet split |
| **Foundry Casting** | Alloy solute / `φ_gas` | Liquid / `α` / `δ` eutectoid | Chill-zone normal | Shrinkage + hot-tear | *Luftpfeifen* porosity `Q⁻¹` & Perrin partials |
| **Forging / Rolling** | `wt% C` / alloying | `γ` / `α+P` / `α'` | Forging flow-line fiber | Thermal + Bain | 4-body anvil/hammer/stump/billet impedance |
| **Machining / Drilling** | Workpiece alloy / `w_flank` | Matrix / white-layer | Shear-band texture | Surface residual stress | Regenerative chatter stability & tool-wear |
| **CFRP / GFRP Composites** | Fiber volume fraction `V_f` | Matrix / fiber / delam | Ply laminate axis | Cure shrinkage | Interlaminar debond `Δf` & `Q⁻¹` rise |
| **Concrete / Geomaterials** | Water-cement / saturation | Hydrated / aggregate / void | Rebar / bedding plane | Drying / ASR swelling | Impact-echo delamination & microcrack `D` |
| **Semiconductor Wafers** | Dopant / SiGe fraction | Crystal / oxide / metal | Cleavage `<110>` | CTE mismatch bow | Bow prestress `K_σ` & micro-crack screening |

### 8.4 Differentiable Adjoint Backpropagation, Inverse Alloy Discovery, Sparse Crack Tomography, Bayesian Card Classification & Fluid Fill-Level Inversion

- **Exact Discrete Adjoint Through `AMLP` Exponential Integrator & `ALUT`:** For inverse calibration, heat-treatment/quench control, or topology optimization, propagate adjoints `λ_z^n = ∂L / ∂z^n` backward analytically:
  ```text
  ∂z_k^{n+1} / ∂z_k^n  = exp(−Δt_kin · τ_k⁻¹(x^n))
  ∂z_k^{n+1} / ∂x^n    = (1 − exp(−Δt_kin · τ_k⁻¹)) · (∂z_{k,∞}/∂x^n) − Δt_kin · (z_k^n − z_{k,∞}) · exp(−Δt_kin · τ_k⁻¹) · (∂τ_k⁻¹/∂x^n)
  ∂T / ∂h_excess       = ∂T_inv(h_excess, x) / ∂h_excess = 1 / c_{p,eff}(T, x)     (from ALUT Layer 0 G)
  ```
  coupled with implicit elastoplastic adjoints (`MixedStiffSolver3D` `C_ep⁻¹`, `∂H^{n+1}/∂C^{n+1} = Δt(I + H^n)`) and damage/microstructure Hellmann–Feynman modal gradients:
  ```text
  ∂(ω_k²) / ∂θ_e = φ_kᵀ · [ (∂K_e/∂E_{eff,e})(∂E_{eff,e}/∂θ_e) − ω_k² · (∂M_e/∂ρ_e)(∂ρ_e/∂θ_e) ] · φ_k,    ∂E_{eff,e}/∂D_e = −2(1 − D_e)·E_e(T_e, z_e)
  ```
- **End-to-End Differentiable Inverse Alloy & Process Discovery:** Parameterize continuous composition `c ∈ Δ^{K−1}` and process controls `u_proc(t)` through a differentiable Material Card generator `G_φ(c) ↦ (ALUT(c), AMLP(c), C_ij(c), G_c(c))` minimizing `J(u_N, z_N, {ω_k}) + λ_cost · p_elemᵀ c + λ_hull · E_hull^uMLIP(c)` via `dJ/dc = (∂J/∂θ_card)(∂G_φ/∂c)`, triggering Tier-2 uMLIP/Phonopy-QHA active-learning queries whenever epistemic ensemble variance `σ_G²(c) > τ_unc`.
- **Rayleigh–Ritz Doublet Perturbation & Sparse `ℓ_1`/TV 3D Crack Localization Tomography:** Precompute per-element doublet frequency sensitivity `S_{k,e} = (f_k^0 / 2) · (φ_{k,+}ᵀ K_{e,0} φ_{k,+} − φ_{k,−}ᵀ K_{e,0} φ_{k,−}) / (φ_kᵀ M φ_k)` and damping sensitivity `S_{Q,k,e}`. From `M ≥ 1` tap azimuths `θ_{hit,m}`, doublet amplitude ratios `A_{k,−}/A_{k,+} = |tan(m(θ_{hit,m} − θ_c))|` determine crack azimuth `θ_c (mod π/m)`, while sparse inversion recovers the 3D damage map `D*`:
  ```text
  D* = argmin_{D ∈ [0,1]^Ne}  Σ_k w_k (Δf_k^meas − S_k·D)² + Σ_k w_{Q,k} (ΔQ_k^{-1,meas} − S_{Q,k}·D)² + λ_1 ‖D‖_1 + λ_TV ‖∇D‖_1
  ```
- **Bayesian Unknown-Material Classification Across a Material Card Library `C = {C_1, …, C_N}`:** Exploiting scaling invariance `f_k(C_j, x, T) = √(E_j(T, x) / ρ_j(T, x)) · f̃_k(ν_j, Ω(t(m/ρ_j)))`, score all candidate cards in `O(N_cards)` algebraic evaluations before final 3D QM6 refinement:
  ```text
  ln P(C_j, x, T, D | f^meas, Q^{-1,meas}, m, I_photo) =
      −(1/2) Σ_k [ (f_k^sim − f_k^meas)²/σ_{f,k}² + (ln Q_k^{-1,sim} − ln Q_k^{-1,meas})²/σ_{Q,k}² + (Δf_k^sim − Δf_k^meas)²/σ_{split,k}² ] + ln P(C_j, x, T)
  ```
- **Liquid Fill-Level, Temperature & Service-Aging Inversion:** Internal liquid fill height `h_fill ∈ [0, H]` enters via wetted-surface added mass `M_tot(h_fill) = M_solid + ρ_f · M_fluid(h_fill)` (shifting radial modes as `f_k(h_fill) = f_k(0) · [1 + γ_k (ρ_f/ρ_s)(R/t) Φ_k(h_fill/H)]^{-1/2}`), while temperature `T` and aging state `z_age` invert via `(1/f_k)(∂f_k/∂T) = (1/(2E))(∂E/∂T) + (1/2)α(T)` and `ΔQ_k⁻¹(z_age)`.
- **Multi-Modal 3D Geometry Capture:** Accepts single/multi-view photos, photogrammetry, structured light, LiDAR/RGB-D, industrial X-ray/CT, or neural 3D reconstruction (TRELLIS, NeRF, 3D Gaussian Splatting) converted directly to `HexMesh` / voxel-QM6 meshes.

### 8.5 XR Spatial Computing, Rayleigh/Helmholtz Acoustic Radiation, HRIR Binaural & Dual-Rate Haptics

Across native desktop, WebGPU/WebAssembly browsers, mobile AR, and VR/AR/MR headsets:
- **6-DOF SLAM/ArUco Registration & Live Mode Overlay:** Align simulated stress, temperature, phase, crack-damage, and animated mode-shape fields `u_k(x, t) = A_k · φ_k(x) · sin(ω_k t)` onto physical artifacts via camera pose `T_{world←obj}`.
- **Surface-Integrated Rayleigh–Helmholtz Radiation & HRIR Binaural Spatialization:** Weight each resonator `z_k[n]` for a 6-DOF listener at `r_L` by the discretized surface radiation integral over zero-copy Surface Nets or QM6 boundary facets `f ∈ ∂Ω` (or multipole/BEM equivalent) and convolve with Head-Related Impulse Responses `HRIR_{L/R}(θ_L, φ_L)`:
  ```text
  p_k(r_L)  = (i · ω_k · ρ_air / (2π)) · Σ_{f ∈ ∂Ω} (φ_{k,f} · n_f) · A_f · exp(−i · k_k ‖r_L − x_f‖) / ‖r_L − x_f‖,    k_k = ω_k / c_air
  σ_{rad,k} = W_{rad,k} / (ρ_air · c_air · Σ_f A_f |φ_{k,f} · n_f|²)
  ```
- **Dual-Rate Material-Card XR Haptics:** Pair the 48 kHz binaural audio stream with a synchronized **1–8 kHz vibrotactile haptic stream** summing temperature/hardness-dependent Hertzian contact pulses `F_H(t) = k_H(E_eff(T, z), R_eff) · δ(t)^{3/2}` (`τ_c ∝ (ρ / E_eff(T, z))^{1/5} · v_imp^{-1/5}`) and sub-1 kHz structural QM6 modes.

### 8.6 3D Printing Slicer G-Code / 3MF / bgcode → `pc2_f.y`, Reptation Weld Kinetics, Non-Planar Dual-Frames, Infill Homogenization & Closed-Loop G-Code Optimization

Demonstrated on `cards/pla_fdm`, `cards/petg_fdm`, `cards/abs_fdm`, and `cards/pa_cf_fdm` for PrusaSlicer, OrcaSlicer, Bambu Studio, Cura, and industrial AM slicers:

1. **Non-Isothermal Polymer Reptation / Autohesion Weld Integral (`t_interlayer → pc2_f.y[31:24]`):** From toolpath timestamps `t_dep(k, x)`, compute interlayer return time `Δt_interlayer = t_{dep,k+1} − t_{dep,k}`, cooled substrate temperature `T_sub = T_env + (T_noz − T_env) · exp(−(h_conv(u_fan)·P_bead / (ρ c_p A_bead)) · Δt_interlayer)`, interfacial temperature `T_int(t)` initialized at `0.5·(T_noz + T_sub)`, and the De Gennes / Wool–O'Connor / WLF reptation healing integral:
   ```text
   D_h(x) = ∫_{t_{dep,k+1}}^{t(T_int = T_g)} dt / (τ_{rep,0} · a_T(T_int(t))),    log₁₀ a_T(T) = −C_1 (T − T_g) / (C_2 + (T − T_g))
   s_weld = min(1, D_h^{1/4}) ∈ [0, 1]   →   packed into pc2_f.y[31:24] = round(255 · s_weld)
   ```
   modulating Z-yield `σ_Z(s_weld) = σ_XY · (r_{Z,0} + (1 − r_{Z,0}) · s_weld)`, interlayer toughness `G_{c,Z}(s_weld) = G_{c,0} + (G_{c,XY} − G_{c,0}) · min(1, D_h^{1/2})`, and directional knockdown via `AMLP` feature 14 `(n_0 · e_max)²`: `σ_y(θ) = σ_∥ · (1 − (1 − k_z) · (n_0 · e_max)²)`.
2. **Non-Planar / 5-Axis Dual-Frames & Shear-Aligned Fiber Tensor:** Store spatially varying local layer normal `n_layer(x)` in `pc2_f.y[23:0]` and bead tangent `t_ras = (p_b − p_a)/‖p_b − p_a‖` (with Folgar–Tucker nozzle shear alignment `dA_2/dt = W A_2 − A_2 W + ξ(D A_2 + A_2 D − 2 A_4 : D) + 2 C_I γ̇ (I − 3 A_2)` for chopped/continuous CF) in auxiliary tangent bits, resolving full orthotropic modes `(t_ras · e_max)²`, `(b · e_max)²`, `(n_layer · e_max)²`.
3. **Sub-Grid Infill Asymptotic / Gibson–Ashby Homogenization:** Map `.3mf` infill patterns `p ∈ {gyroid, honeycomb, cubic, rectilinear, lightning}` and relative density `ρ̄(x)` to coarse MPM/QM6 tensors `C*(x) = C_card(T, x) · H_p(ρ̄)`, `ρ* = ρ_card · ρ̄`, `G_c* = G_{c,card} · ρ̄^{m_p}`.
4. **Closed-Loop Segment-Level G-Code & Pre-Warp Slicer Feedback:** Automatically rewrite per-segment G-code: when `s_{weld,e} < s_min` or `σ_{nn,e}/σ_Z(s_{weld,e}) > η_delam`, throttle cooling fan `M106 S` (`u_{fan,e} ← max(u_min, u_{fan,e} − K_f(s_min − s_{weld,e}))`), raise nozzle temperature `M104/M109`, or boost extrusion multiplier `M_{ext,e}`; when QM6 bed-release warpage exceeds tolerance, pre-deform sliced coordinates `X_pre = X_CAD − β_comp · u_warp^QM6(X_CAD)` and size brim width `w_brim ∝ max_{∂Ω_bed} σ_{zz}^+`.

### 8.7 Coupled Electrochemical-Thermal-Mechanical Battery Twin & Real-Time BMS Current Governor

Demonstrated on `cards/nmc811_cathode` and live Tesla T4 `MACE-MPA-0` `LiNiO2` delithiation (`ΔV/V = −6.19%`):

1. **Stress-Coupled Newman P2D / SPMe & Butler–Volmer Kinetics (`x_alloy = x_Li / x_Na`):** Couple `pz[0] = x_Li = c_s / c_{s,max}` via sparse-brick Fickian/Cahn–Hilliard & radial particle diffusion `∂c_s/∂t = (1/r²) ∂_r(r² D_s(T, x_Li, p_hydro) ∂_r c_s)`, Larché–Cahn pressure-shifted open-circuit potential (`ALUT` Layer 2 `ΔG`/OCP channel), and Bruggeman pore-closure transport:
   ```text
   U_OCP(x_Li, T, p_hydro) = U_0(x_Li, T) − (Ω_Li / F) · p_hydro
   j_BV = i_0(c_s, c_e, T) · [ exp(α_a F η / (R T)) − exp(−α_c F η / (R T)) ]
   ε_e(H) = max(ε_{e,0} + tr(ε), ε_min),     κ_eff = κ_0 · ε_e^{1.5}
   ```
2. **Multiplicative Anisotropic Intercalation Eigenstrain (`F = F_e F_p F_chem(x_Li)`):** Decompose lattice breathing along basal normal `n_0` (`pc2_f.y`) as `Δε^chem = [ε_a'(x_Li)(I − n_0 ⊗ n_0) + ε_c'(x_Li)(n_0 ⊗ n_0)] · Δx_Li` (capturing layered NMC `H2 → H3` `c`-axis collapse, graphite staging, and `300%` Si-anode expansion).
3. **SEI Growth in `pz.oxide_nm`, Li/Na Plating & Solid-State Dendrite Wedge Fracture:** Map `pz[7]` (`oxide_nm`) directly to SEI thickness `δ_SEI [nm]`: `δ̇_SEI = (k_SEI(T) / (2 δ_SEI + δ_0)) · exp(−α_SEI F η_SEI / (R T))`, updating `R_SEI = δ_SEI / κ_SEI`. Trigger metallic plating when `η_pl = φ_s − φ_e − j · R_SEI < 0`; in solid electrolytes (`LLZO`, `Li₆PS₅Cl`), filament pressure `p_Li = −(F / Ω_Li) · η_pl` drives Mode-I crack growth (`x0_crack`) whenever `Y · p_Li · √(π · a_flaw) > √(E' · G_c)`.
4. **Multi-Stage Arrhenius Thermal Runaway in `pv_h.w` (Preserving Monotonic `ALUT`):** Keep `ALUT` equilibrium `H(T, x_Li)` strictly monotonic (`∂H/∂T > 0`) while injecting 4-stage irreversible exothermic abuse (SEI → anode–electrolyte → separator ISC `I_ISC² R_ISC` → cathode `O₂` release) + gas venting pressure `p_gas(T)` into `pv_h.w`:
   ```text
   ρ · ḣ_excess = ∇·(k∇T) + j_BV·η + i_s²/σ_s + i_e²/κ_eff + j_BV·T·(∂U_OCP/∂T)
                  + Σ_{r=1}^4 ρ_r · ΔH_r · A_r · c_r^{m_r} · (1 − c_r)^{n_r} · exp(−E_{a,r} / (R T))
   ```
5. **Joint Ultrasonic ToF + EIS + 3D QM6 Modal Observer & Real-Time BMS Fast-Charge Governor:** Fuse ultrasonic time-of-flight `ToF = L_cell / √((K_eff + (4/3)G_eff) / ρ_eff)`, attenuation `ΔQ⁻¹`, complex impedance `Z_EIS(ω)`, and 3D QM6 casing frequency/doublet shifts `(Δf_k, Δf_split)` to compute safe real-time charging current:
   ```text
   I_max(t) = max { I  |  min_x η_pl(x, I) ≥ η_safe,  max_x σ_1^cath(x, I) ≤ γ_frac·√(2 E G_c / ℓ_c),  T_max(I) ≤ T_lim,  p_stack(I) ≤ p_lim }
   ```

### 8.8 Hygro-Orthotropic Wood (`x_alloy = MC%`), Charring Pyrolysis & Luthiery Graduation Adjoints

Demonstrated on `cards/oak_wood` and `cards/spruce_wood`:
- **Cylindrical Log-Pith Coordinates & Bounded Hygroscopic Eigenstrain:** Define orthotropic material triad `(e_L, e_R(X_0 − X_pith), e_T)` from log pith `X_pith`; map moisture content `x_alloy = MC%` to bounded shrinkage/swelling eigenstrain `Δε_i^hygro = β_i · Δmin(MC, FSP)` (`FSP ≈ 28–30%`, `diag(β_L, β_R, β_T)`) and `Q⁻¹(MC)`.
- **Orthotropic Cross-Grain Cleavage & Pyrolysis:** Pack longitudinal grain `e_L` into `pc2_f.y` and evaluate Hankinson / Tsai–Hill / Tsai–Wu cleavage via `(n_0 · e_max)²` (`~95 MPa` parallel vs. `~6 MPa` transverse in European White Oak). Above `T > 280 °C`, Arrhenius wood-to-char pyrolysis drives `f_1/f_2/f_3` conversion, mass/density loss, and insulating char `k_eff` knockdown.
- **Luthiery Soundboard Tap-Tuning & Graduation Adjoints:** Optimize spruce/maple instrument plate thickness maps `t_e` for target acoustic radiation ratio `R = √(E / ρ³)` and Schelleng tap-tone partials using analytical QM6 thickness adjoints `∂(ω_k²)/∂t_e = φ_kᵀ · (∂K_e/∂t_e − ω_k² · ∂M_e/∂t_e) · φ_k` closed against live microphone tap recordings.

### 8.9 Porous Ceramics (`x_alloy = vol%`), Kiln Sintering, Quartz Dunting & Smartphone Homography / Rim-Ellipse Capture Bridge

Demonstrated on `cards/porcelain_industrial`, `cards/stoneware_handmade`, `cards/soda_lime_glass`, `apps/real_object_lab/`, and `apps/capture_bridge/`:
- **Porosity Stiffness/Strength, Viscous Sintering & Quartz *Dunting*:** Map open/closed pore fraction `x_alloy = φ [vol%]` to Phani–Niyogi / Spriggs / Ryshkewitch laws `E(φ) = E_0 (1 − φ/φ_c)^n` (equivalently `E_0 exp(−b_E φ)`), `σ_f(φ) = σ_0 exp(−b φ)`, and `Q⁻¹(φ)`. Model kiln densification via Coble / Mackenzie–Shuttleworth viscous sintering `φ̇ = −(3 γ_s / (2 η(T) r_p)) · φ (1 − φ)` driving shrinkage eigenstrain `ε^sint = (1/3) ln((1 − φ_0)/(1 − φ))` coupled with helical wheel-throwing clay-platelet orientation in `pc2_f.y`, and capture quartz `α ↔ β` inversion (`846 K`, `ΔV/V ≈ 0.82%`) cooling *dunting* cleavage.
- **Smartphone Photo Homography, Rim-Ellipse Tilt Correction & Auto-HTTPS 48 kHz Capture (`apps/capture_bridge/server.py`):**
  1. *Auto-HTTPS & Raw Audio Protocol:* Self-signed SAN-TLS local LAN server enables smartphone `getUserMedia` with `echoCancellation = false`, `autoGainControl = false`, and `noiseSuppression = false`, streaming lossless `48 kHz` mono 16-bit PCM WAV tap captures directly to desktop `real_lab`.
  2. *2-Tap Caliper, 4-Corner Planar Homography & Rim-Ellipse Foreshortening Correction:* From a 2-tap reference caliper `mm_per_px = L_ref / ‖p_2 − p_1‖_2`, or automatically from the 4 corners `p_{1..4}` of an **ISO/IEC 7810 ID-1 card (`85.60 × 53.98 mm`)** or coin ellipse `(a_coin, b_coin)` paired with the vessel mouth-rim ellipse `(a_rim, b_rim)`, compute the `3 × 3` planar homography `H_hom` and camera elevation tilt angle:
     ```text
     ψ = arccos(b_rim / a_rim),      z_i = ((v_base − v_i) / (cos θ_persp · sin ψ)) · s_{mm/px}(v_i)
     ```
     rectifying perspective scale drift and vertical foreshortening prior to solving the mass-constrained `V(t) = m / ρ` wall-thickness integral and 3D QM6 modal verification.

---

## Section 9: Representative Claim-Style Defensive Clauses (Clauses 1–16)

To facilitate direct 1-to-1 Office Action mapping under 35 U.S.C. §§ 102/103 and EPC Arts. 54/56, the following representative independent and dependent claim-style summaries enumerate the disclosed inventions:

1. **Dual-Axis `ALUT` Hardware-Sampled Thermodynamic Table:** A computer-implemented binary material representation (`ALUT`) comprising a versioned header with an enthalpy unit-scaling flag (`ALUT_FLAG_H_IN_KJ_KG`, preventing IEEE-754 FP16 overflow for high-enthalpy melts), FP32 domain bounds, and a multi-layer `RGBA16F` 2D array texture wherein Layer 0 stores forward specific enthalpy `H(T, x)` in channel R indexed by `(u_T, v_x)` and a strictly monotonic pre-inverted temperature `T_inv(H, x)` in channel G indexed by normalized enthalpy `(u_H, v_x)`, enabling `O(1)` hardware-interpolated enthalpy-to-temperature recovery with zero iterative root-finding in GPU shaders.
2. **SMEM-Cached FP16-QAT Exponential-Integrator `AMLP` Surrogate (Dual Modes):** A GPU simulation method evaluating a compact (`≤ 4 KB`, baseline `1,520 B`) FP16 quantization-aware straight-through-trained (`QAT-STE`) residual Neural-ODE (`AMLP`) cooperatively loaded once per workgroup into shared memory (`sMlpWords`), consuming a normalized 16-element state vector including Lode angle `cos(3θ_L)`, fiber alignment `(n_0 · V[kMax])²`, and damage `D`, and advancing microstructure states via an unconditionally stable exact exponential integrator `z^{n+1} = z_∞(x) + (z^n − z_∞(x))·exp(−Δt_kin · τ⁻¹(x))` under either direct bounded target decoding (Mode I) or flag-selected (`AMLP_FLAG_ADDITIVE_RESIDUAL = 0x4`) zero-centered additive backbone deltas (Mode II) while keeping runtime forward elasticity analytic in FP32.
3. **Two-Tier `.tdb`-Free Atomic-to-Macro Material Compiler:** An automated offline compiler generating ABI-identical `ALUT` + `AMLP` Material Cards from either Tier-1 open CALPHAD equilibria or Tier-2 `.tdb`-free pipelines combining crystal structure prediction, conservative uMLIP cell relaxation and finite-strain Voigt–Reuss–Hill elastic tensors, Pugh (`K/G < 1.75`) and Rice–Thomson cleavage overrides, multi-volume Phonopy-QHA `C_p(T)`/`α_L(T)`, and SGTE unary-anchored liquid free energies.
4. **Precision-Hygiene `136 B` `ParticleSoA`, Reference-Frame Fiber Axis & Dual-Mode Sparse-Brick G2P2G:** A 3D GPU Material Point Method storing per-particle state in a bit-locked `136 B` SoA combining 11-bit cell + 21-bit fractional fixed-point positions, cancellation-free `H = F − I` displacement gradients, `8 × FP16` log-encoded microstructure `pz`, and a 4-byte octahedral fiber/layer descriptor `pc2_f.y` evaluated drift-free in the reference frame via `(R·n_0)·(R·V[kMax]) ≡ n_0·V[kMax]` (with Jeffery/plastic-spin transport under large plastic flow), executing over `4×4×4` sparse bricks sorted by `(brick_id, body_id)`, `7×7×7` SMEM halos, CAS-only two-slot `GNode3D` tag flushes, and a compound `always_rebuild` vs. `0.35·dx` drift-budget switching predicate.
5. **33-Bit Morton Multi-GPU Sparse-Brick Halo Exchange & Two-Slot Multi-Physics Coupling:** The method of Clause 4 distributed across `N_GPU` devices via 33-bit Morton keys `M(b_x, b_y, b_z)` with 1-brick ghost-halo CAS merging of two-slot `GNode3D` records, and/or coupling MPM, QM6 FEM, DEM, and CFD solvers through conservative normal and Coulomb tangential impulses `Δj_i` resolved directly on shared `(slot0, slot1)` grid contact records.
6. **Regime-Adaptive `211 GPa` Solver Stack & FP64-Stabilized Mixed / Low-Precision Preconditioned Krylov:** A unified multi-regime solver sharing one Material Card ABI across (a) true-SI explicit sparse-brick MPM, (b) FP64 3D QM6/EAS-9 incompatible-mode FEM with element-center Jacobian scaling and local `9×9` Cholesky static condensation, (c) Mandel 6-space primal–dual stiff elastoplasticity (`MixedStiffSolver3D`) stabilized by FP64-accumulated Krylov inner products (optionally preconditioned by reduced-precision `FP8`/`FP16`/`INT8` neural/algebraic brick preconditioners), and (d) per-brick Mach-adaptive (`Ma_b < 0.1`) MAC-adjoint PCG pressure projection skipping high-Mach compressible bricks.
7. **Zero-Copy GPU Surface Nets Crack Carving → Voxel-to-QM6 3D Modal Acoustics:** A real-time fracture-to-sound pipeline that anisotropically carves occupancy along per-particle 24-bit octahedral crack normals (`D > 0.65`) inside a 4-stage sparse-brick GPU Surface Nets shader emitting `VkDrawIndexedIndirectCommand` buffers with zero CPU readback, while coarsening occupied bricks with damage knockdown `E_eff = ((1−D)² + 10⁻⁴)E` into a Thick-Restart Shift-Invert Block Lanczos (`block_size = 3`) 3D QM6 eigensolver feeding a wait-free 64-resonator complex-phasor 48 kHz audio synthesizer.
8. **Continuous MAC-Slewed Active-Fracture/Chatter Synthesis, Rayleigh Radiation & XR Haptics:** The acoustic pipeline of Clause 7 extended with mass-weighted Modal Assurance Criterion (`MAC`) mode tracking for continuous frequency/damping slewing during active cracking or regenerative CNC machining chatter, surface-integrated Rayleigh–Helmholtz acoustic radiation weighting convolved with binaural `HRIR_{L/R}`, and a synchronized 1–8 kHz Hertzian + sub-1 kHz modal XR haptic stream.
9. **Coupled 4-Body 3D QM6 Forging Acoustics & Interactive Strickle-to-Mould *Luftpfeifen* Casting:** A real-time workshop acoustics and foundry simulation coupling 3D QM6 eigenmodes of a London-pattern anvil, hammer head, oak stump, and thermally evolving workpiece via temperature-dependent yield softening, high-frequency impedance attenuation `hf_atten`, contact damping `ζ_eff`, broadband Hertzian pulses, and mill-scale crackle, alongside a 5-handle 2D-strickle-to-3D-mould generator with interactive 3D *Luftpfeifen* air vents governing casting porosity (`15.60% → 0.80%`) and bell doublet splitting.
10. **Continuum-Driven Multi-Scale `mm → 100 µm → 5 nm` Inspection Loupes:** A GPU visualization method rendering a movable 3D cutaway cap, an anisotropic 3D Voronoi metallograph deformed by continuum strain `H` and forging fiber `(n_0, s)` at spatial frequency `∝ 1/exp(ln_d_um)`, and a 3D raymarched/SDF Bravais crystal lattice modulated by `H`, BCT `c/a`, and Debye–Waller `√T_K` vibration directly from per-particle continuum state with zero stored grain meshes or atomic coordinate buffers.
11. **Bidirectional Sim-to-Physical Fabrication, Mass-Constrained `V = m/ρ` & Smartphone Homography/Rim-Ellipse Acoustic Bridge:** A physical-digital bridge exporting validated mm-scaled binary STL meshes and 1:1 true-mm craft SVGs, rectifying consumer smartphone photos via 2-tap calipers or 4-corner ISO/IEC 7810 ID-1 planar homography `H_hom` and rim-ellipse camera-tilt correction `ψ = arccos(b_rim / a_rim)`, inverting hidden vessel wall thickness from weighed mass via `V(t) = m/ρ`, and matching 48 kHz tap audio (parabolic FFT + Blackman `Q⁻¹`) against 3D QM6 eigenmodes for blind crack/asymmetry doublet detection.
12. **Differentiable Adjoint Inverse Calibration, Sparse `ℓ_1`/TV Crack Tomography, Bayesian Card Classification & Fluid Fill-Level Inversion:** An inverse-physics loop backpropagating exact discrete adjoints through the `AMLP` exponential integrator, `ALUT` `T_inv(H, x)`, and Hellmann–Feynman modal gradients for material calibration or continuous alloy/process discovery, further comprising Rayleigh–Ritz doublet sensitivity sparse `ℓ_1`/TV 3D crack tomography, Bayesian Material Card library classification, and wetted added-mass liquid fill-level inversion.
13. **3D Printing Slicer Reptation Weld Kinetics, Non-Planar Dual-Frames & Closed-Loop G-Code Optimization:** An additive-manufacturing simulation method rasterizing G-code/`.3mf`/`.bgcode` toolpaths into `pc2_f.y` with De Gennes / WLF non-isothermal reptation healing `s_weld = min(1, D_h^{1/4})`, non-planar layer normals and Folgar–Tucker fiber alignment tensors, sub-grid infill homogenization, and automated closed-loop segment fan/temperature/extrusion rewriting and QM6 warpage pre-compensation `X_pre = X_CAD − β_comp · u_warp^QM6`.
14. **Chemo-Mechanical Battery Twin (`x_alloy = x_Li`), SEI/Dendrite Fracture, Runaway Source & BMS Fast-Charge Governor:** A battery digital twin mapping `x_alloy = x_Li` and `pz.oxide_nm = δ_SEI` inside the `ALUT`/`AMLP` ABI with stress-coupled Newman P2D/Butler–Volmer kinetics, anisotropic `c`-axis intercalation eigenstrain `F = F_e F_p F_chem`, solid-state dendrite Mode-I fracture, multi-stage Arrhenius abuse injected into `pv_h.w` while keeping `ALUT` monotonic, and a joint ultrasonic-ToF + EIS + 3D QM6 modal observer governing real-time BMS fast-charge current limits `I_max(t)`.
15. **Hygro-Orthotropic Wood/Luthiery & Porous Ceramic Sintering / Conveyor Acoustic QA:** Multi-domain specializations of the Material Card ABI encoding (a) wood moisture content `MC%`, log-pith hygroscopic eigenstrain, orthotropic cleavage, pyrolysis charring, and QM6 soundboard graduation adjoints; (b) ceramic porosity `φ`, Phani–Niyogi stiffness, Coble viscous sintering shrinkage, quartz `846 K` *dunting*, and helical wheel-throwing texture; and (c) zero-contact inline conveyor acoustic sorting gates feeding batch drift back into upstream kiln/furnace/LPBF MPC controllers.
16. **Multi-Material FGM / Reactive Interface Cards, `ALRA` LoRA Adapters, ICNN/Clausius–Duhem Guardrails, `N`-D Tensor-Train `ALUT` & `ACRD` Provenance:** Extensions of the Material Card ABI enabling continuous barycentric multi-card dilution `w ∈ Δ^{M−1}` with reactive intermetallic interface card spawning (`Φ_AB > θ_react`), rank-`R` Tensor-Train `N`-D `ALUT` cascades, runtime `ALRA` LoRA SMEM adapters (`256–512 B`) updated via EKF/RLS, hard Clausius–Duhem / ICNN dissipation projection, Ed25519/SHA-256 Merkle `ACRD` provenance manifests, GPU-TEE encrypted/watermarked commercial cards, and `DP-FedAvg` federated fleet calibration.

---

## Enabling Verification & Reproducibility Record

All core mechanisms (Mechanisms 1–7, Wave 6 coupled 4-body forging & strickle-to-mould casting, Wave 7 everyday real-object acoustic lab, Wave 9–11 **19 Material Cards** (`17` binary `ALUT`+`AMLP` + `2` scalar JSON), live Colab Tesla T4 `MACE-MPA-0` + `Phonopy 4.11.0` `66.5 s` atomistic validation, 4-object smartphone household validation, offline website `site/index.html`, and offline disclosure PDF compilation via `scripts/build_disclosure_pdf.py` → `DEFENSIVE_DISCLOSURE.pdf`) are compiled and verified headlessly in this repository via **`42/42` automated CTest gates** (zero Vulkan validation errors/warnings) and reproducible from source via:

- `cmake -S . -B build && cmake --build build --config Release && ctest --test-dir build -C Release --output-on-failure`
- `python -B baker/train_kinetics_mlp.py --all --out-root cards`
- `python -B paper/reproduce_all.py --self-check` (and `--run-live`)
- `python -B apps/capture_bridge/server.py --self-test`
- `python -B scripts/build_disclosure_pdf.py`
- `python -B scripts/stage_v1_release.py --self-test --strict-placeholders`
