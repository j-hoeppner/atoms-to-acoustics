# Material Card Binary ABI Specification (`abi_version = 1`)

This document defines the exact byte-level binary and JSON schemas for `cards/<alloy>/` material cards produced by the Google Colab Material Card Baker (`baker/`) and consumed by the C++20 / Vulkan 1.3 engine (`engine/include/engine/sim_shared.h`, `engine/src/card.cpp`, and `engine/shaders/common_3d.glsl`).

All multi-byte integer and floating-point fields in binary files are **little-endian**. All floating-point fields follow **IEEE-754** (`float32` = binary32, `float16` = binary16). No implicit struct padding exists beyond the explicitly named `pad*` / `reserved` fields.

---

## 1. Directory Layout (`cards/<alloy>/`)

Every compiled material card directory contains four files:

| File | Format | Purpose |
|---|---|---|
| `card.json` | UTF-8 JSON | SI metadata, provenance, validity bounds, analytic 3D elasticity/EOS/plasticity/kinetics/fracture backbone |
| `thermo_lut.bin` | Binary (`ALUT`) | 2D hardware array texture (`VK_FORMAT_R16G16B16A16_SFLOAT`) for `(T, x)` and `(H, x)` equilibrium thermodynamics |
| `kinetics_mlp.bin` | Binary (`AMLP`) | Normalized input statistics + packed FP16 weights for the `16 -> H -> H -> 8` bounded microstructure/yield residual MLP |
| `validation_ref.json` | UTF-8 JSON | Automated 3D headless physics verification targets and pass tolerances consumed by `ctest` |

---

## 2. `thermo_lut.bin` Binary Layout (`ALUT`)

Total file size in bytes:
```text
total_bytes = 32 + 32 + (layers * height * width * channels * 2)
```

### 2.1 Header (`32` bytes, offset `0..31`)

Matches `struct LutHeader` in `engine/include/engine/sim_shared.h` (`static_assert(sizeof(LutHeader) == 32)`):

| Offset | Size | Type | Name | Value / Semantics |
|---:|---:|---|---|---|
| `0` | 4 | `char[4]` | `magic` | Exact ASCII `"ALUT"` (`0x41 0x4C 0x55 0x54`) |
| `4` | 4 | `uint32_t` | `version` | `1` (`abi_version`) |
| `8` | 4 | `uint32_t` | `width` | Texels along axis 0 (`T` for forward channels, `H` for `T_inv_K`); must be `>= 2` (baseline Fe–C: `256`) |
| `12` | 4 | `uint32_t` | `height` | Texels along axis 1 (composition `x_alloy`); must be `>= 1` (baseline Fe–C: `32`) |
| `16` | 4 | `uint32_t` | `layers` | Array layer count; must be `>= 3` for standard 3D cards (baseline Fe–C: `3`) |
| `20` | 4 | `uint32_t` | `channels` | Must be `4` (`RGBA16F`, 8 bytes per texel) |
| `24` | 4 | `uint32_t` | `flags` | Bitmask (see §2.1.1) |
| `28` | 4 | `uint32_t` | `reserved` | Must be `0` |

#### 2.1.1 `flags` Bitmask

| Bit | Mask | Constant | Semantics |
|---:|---|---|---|
| 0 | `0x00000001` | `ALUT_FLAG_H_IN_KJ_KG` | Layer 0 channel R stores specific enthalpy in **`kJ/kg`** (`H_J_kg = texel.r * 1000.0`). **Required for alloys** because raw `J/kg` reaches `~1.4e6`, which overflows IEEE-754 `float16` (`max = 65504.0`). When `0`, Layer 0 channel R is in raw `J/kg`. |
| 1 | `0x00000002` | `ALUT_FLAG_H_EXCESS_293K` | Enthalpy is stored as excess enthalpy `h_excess = h(T, x) - h(293.15 K, x)` matching `ParticleSoA::pv_h.w`. |
| 2..31 | — | Reserved | Must be `0` in `version = 1`. |

### 2.2 Domain Bounds Block (`32` bytes, offset `32..63`)

Matches `struct LutBounds` (`static_assert(sizeof(LutBounds) == 32)`):

| Offset | Size | Type | Name | Semantics |
|---:|---:|---|---|---|
| `32` | 4 | `float` | `t_min` | Minimum temperature [K] (`t_max > t_min > 0`) |
| `36` | 4 | `float` | `t_max` | Maximum temperature [K] |
| `40` | 4 | `float` | `x_min` | Minimum composition (wt% alloying element for binary cards, e.g. `0.0` wt% C) |
| `44` | 4 | `float` | `x_max` | Maximum composition (`x_max >= x_min`; e.g. `1.5` wt% C) |
| `48` | 4 | `float` | `h_min` | Minimum specific enthalpy [J/kg] across domain (exact FP32 SI units) |
| `52` | 4 | `float` | `h_max` | Maximum specific enthalpy [J/kg] across domain (`h_max > h_min`, exact FP32 SI units) |
| `56` | 4 | `float` | `pad0` | Reserved (`0.0f`) |
| `60` | 4 | `float` | `pad1` | Reserved (`0.0f`) |

### 2.3 Texture Payload (offset `64 .. end`)

Contiguous IEEE-754 `float16` array ordered as:
```text
payload[layer][y][x][channel]
  layer   in [0, layers - 1]
  y       in [0, height - 1]   (composition axis: x_alloy)
  x       in [0, width  - 1]   (temperature T or enthalpy H axis)
  channel in [0, 3]            (R, G, B, A)
```
Linear `float16` element index:
```text
idx = (((layer * height + y) * width + x) * 4 + channel)
byte_offset = 64 + idx * 2
```
This matches direct staging-buffer copy into a Vulkan `VK_IMAGE_TYPE_2D` array (`arrayLayers = layers`, `format = VK_FORMAT_R16G16B16A16_SFLOAT`).

#### Exact Normalized Coordinate Mapping (Half-Texel Centered)

For grid index `ix in [0, width - 1]` and `iy in [0, height - 1]`:
```text
u_norm = ix / (width - 1)           -> T = t_min + u_norm * (t_max - t_min)
                                    -> H = h_min + u_norm * (h_max - h_min)
v_norm = iy / max(height - 1, 1)    -> x = x_min + v_norm * (x_max - x_min)
```
When sampling on GPU with `VK_FILTER_LINEAR` and `VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE`, eliminate half-texel boundary bias via:
```glsl
float u_tex = (0.5 + clamp(u_norm, 0.0, 1.0) * float(width  - 1u)) / float(width);
float v_tex = (0.5 + clamp(v_norm, 0.0, 1.0) * float(height - 1u)) / float(height);
```

### 2.4 Semantic Layers (`layers = 3`)

| Layer | Channel R | Channel G | Channel B | Channel A | Axis-0 Domain |
|---:|---|---|---|---|---|
| **0** | `H_J_kg` *(stored in `kJ/kg` when `ALUT_FLAG_H_IN_KJ_KG` is set; multiply by `1000.0`)* | `T_inv_K` [K] | `f_liq` `[0, 1]` | `rho_kg_m3` [kg/m³] | R, B, A indexed by `(u_T, v_x)`; **G indexed by `(u_H, v_x)`** |
| **1** | `E_GPa` [GPa] | `nu` `[0, 0.499]` | `alpha_1e5_K` [`10⁻⁵ K⁻¹`] | `k_W_mK` [W/(m·K)] | All indexed by `(u_T, v_x)` |
| **2** | `f_aust_eq` `[0, 1]` | `f_ferr_pearl_eq` `[0, 1]` | `f_cem_intermet_eq` `[0, 1]` | `dG_driving_kJ_mol` [kJ/mol] | All indexed by `(u_T, v_x)` |

#### Physical Invariants Enforced by Validators

1. All texels are finite (`!isnan && !isinf`) and fit within IEEE-754 binary16 finite bounds `[-65504, +65504]`.
2. Layer 0 `R` (`H(T, x)`) is strictly monotonically increasing along `x` (`T`): `H(ix+1, iy) > H(ix, iy)` for all `ix, iy` (guarantees `C_p > 0` and invertible `T(H)`).
3. Layer 0 `G` (`T_inv_K(H, x)`) is monotonically non-decreasing along `x` (`H`): `T_inv(ix+1, iy) >= T_inv(ix, iy)` and lies within `[t_min - 1, t_max + 1]`.
4. `rho_kg_m3 > 0`, `E_GPa >= 0`, `0 <= nu < 0.5`, `k_W_mK > 0`.
5. Phase fractions `f_liq`, `f_aust_eq`, `f_ferr_pearl_eq`, `f_cem_intermet_eq` each lie in `[0, 1]` and satisfy `|f_liq + f_aust_eq + f_ferr_pearl_eq + f_cem_intermet_eq - 1.0| <= 0.02`.

---

## 3. `kinetics_mlp.bin` Binary Layout (`AMLP`)

Encodes a fixed-input, bounded-output residual MLP (`16 -> H -> H -> 8`, default `num_hidden = 2`) evaluated per particle in Vulkan compute SMEM using portable `f16vec2` / `unpackHalf2x16` math.

### 3.1 Header (`32` bytes, offset `0..31`)

Matches `struct MlpHeader` in `engine/include/engine/sim_shared.h` (`static_assert(sizeof(MlpHeader) == 32)`):

| Offset | Size | Type | Name | Value / Semantics |
|---:|---:|---|---|---|
| `0` | 4 | `char[4]` | `magic` | Exact ASCII `"AMLP"` (`0x41 0x4D 0x4C 0x50`) |
| `4` | 4 | `uint32_t` | `version` | `1` (`abi_version`) |
| `8` | 4 | `uint32_t` | `in_dim` | `16` (locked 3D microstructure & stress invariant input vector) |
| `12` | 4 | `uint32_t` | `hidden_dim` | Hidden layer width `H` (must be positive multiple of 8; Phase 1 stub: `16`; Phase 3 CPFEM: `16` or `32`) |
| `16` | 4 | `uint32_t` | `num_hidden` | Number of hidden layers (default `2` -> `16 -> H -> H -> 8`; `>= 1`) |
| `20` | 4 | `uint32_t` | `out_dim` | `8` (bounded `(z_inf, tau_inv)` residuals + `r_y`) |
| `24` | 4 | `uint32_t` | `flags` | Bitmask (see §3.1.1) |
| `28` | 4 | `uint32_t` | `reserved` | Must be `0` |

#### 3.1.1 `flags` Bitmask

| Bit | Mask | Constant | Semantics |
|---:|---|---|---|
| 0 | `0x00000001` | `AMLP_FLAG_RESIDUAL_ENABLED` | `0` = Phase-1 zero-residual stub (analytic backbone only; weights are exact zeros); `1` = trained MLP active. |
| 1 | `0x00000002` | `AMLP_FLAG_ACT_SILU` | `0` = hidden activation `tanh(x)` (strictly bounded `[-1, 1]`, FP16-overflow-proof); `1` = hidden activation `SiLU(x) = x / (1 + exp(-x))`. |
| 2 | `0x00000004` | `AMLP_FLAG_ADDITIVE_RESIDUAL` | `0` = **Mode I (Direct Bounded Targets)** used by default runtime `g2p2g.comp` and `train_kinetics_mlp.py`; `1` = **Mode II (Zero-Centered Additive/Multiplicative Backbone Deltas)** where `y[0..7] = 0` recovers the exact analytic backbone (see §3.5). |
| 3..31 | — | Reserved | Must be `0` in `version = 1`. |

### 3.2 Input Normalization Block (`128` bytes for `in_dim = 16`, offset `32..159`)

| Offset | Size | Type | Name | Semantics |
|---:|---:|---|---|---|
| `32` | `4 * in_dim` (`64`) | `float[16]` | `input_mean` | Per-feature mean subtracted prior to scaling |
| `96` | `4 * in_dim` (`64`) | `float[16]` | `input_scale` | Per-feature positive standard deviation (`> 0.0f`); `x_norm[i] = clamp((x[i] - input_mean[i]) / input_scale[i], -8.0, 8.0)` |

### 3.3 Packed FP16 Weight & Bias Payload (offset `160 .. end`)

Each affine layer `(n_in -> n_out)` is packed sequentially as:
1. Row-major weight matrix `W[n_out][n_in]` (`n_out * n_in` `float16` values = `2 * n_out * n_in` bytes)
2. Bias vector `b[n_out]` (`n_out` `float16` values = `2 * n_out` bytes)

Layer sequence for `num_hidden = 2`:
1. Layer 0 (`in_dim -> hidden_dim`): `W0[H][16]`, `b0[H]`
2. Layer 1 (`hidden_dim -> hidden_dim`): `W1[H][H]`, `b1[H]`
3. Output layer (`hidden_dim -> out_dim`): `W_out[8][H]`, `b_out[8]` (linear output, bounded analytically by the shader)

Total weight+bias bytes:
- `16 -> 16 -> 16 -> 8`: `(256 + 16 + 256 + 16 + 128 + 8) * 2 = 1,360 B` (`total_bytes = 1,520 B`).
- `16 -> 32 -> 32 -> 8`: `(512 + 32 + 1024 + 32 + 256 + 8) * 2 = 3,728 B` (`total_bytes = 3,888 B`).

### 3.4 Locked 16-Element Input Vector (`in_dim = 16`)

Maps directly to the locked 136 B 3D `ParticleSoA` (`pz`, `ph2_s`, `pc2_f`, `H = F - I`):

| Index | Feature | Units | Source in 3D `ParticleSoA` |
|---:|---|---|---|
| 0 | `T` | K | `T(pv_h.w, pz.x)` |
| 1 | `dT_dt` | K/s | `(T - pz.T_cached_K) / dt_kinetics` |
| 2 | `x_alloy` | wt% (or card unit) | `pz[0]` |
| 3 | `f_1` | `[0, 1]` | `pz[1]` (austenite fraction) |
| 4 | `f_2` | `[0, 1]` | `pz[2]` (ferrite + pearlite fraction) |
| 5 | `f_3` | `[0, 1]` | `pz[3]` (martensite / bainite / cementite fraction) |
| 6 | `ln_d_um` | `ln(µm)` | `pz[4]` (`ln(d_grain / 1 µm)`) |
| 7 | `ln_rho_disl` | `ln(m⁻²)` | `pz[5]` (`ln(rho_disl / 1 m⁻²)`) |
| 8 | `eps_p` | dimensionless | `ph2_s.y` |
| 9 | `log_eps_dot` | `ln(s⁻¹)` | `ln(max(eps_dot_eq, 1e-6))` |
| 10 | `p_hydro` | GPa | `-tr(sigma) / (3e9)` (positive in compression) |
| 11 | `sigma_vM` | GPa | `vonMises(sigma) / 1e9` |
| 12 | `cos_3theta_L` | `[-1, 1]` | `3*sqrt(3)/2 * J3 / J2^(3/2)` |
| 13 | `texture_s` | `[0, 1]` | unpacked 8-bit strength from `pc2_f.y` |
| 14 | `fiber_align_sq` | `[0, 1]` | `(n_0 · V[kMax])^2` using reference-frame unpacked oct24 axis `n_0` from `pc2_f.y` (exact frame-invariant identity `(R n_0)·(R V[kMax]) == n_0·V[kMax]`, avoiding 24-bit quantization drift) |
| 15 | `D_damage` | `[0, 1]` | `ph2_s.z` |

### 3.5 Locked 8-Element Output Vector (`out_dim = 8`, Dual Decoding Modes)

`AMLP` supports two explicitly versioned output decoding modes selected via `AMLP_FLAG_ADDITIVE_RESIDUAL` (`0x00000004` in `MlpHeader::flags`). Both modes drive the unconditionally stable exact exponential integrator `z <- z_inf + (z - z_inf) * exp(-dt_kin * tau_inv)` (`tau_inv > 0`) while keeping runtime forward elasticity strictly analytic in FP32:

#### Mode I — Direct Bounded Targets (`AMLP_FLAG_ADDITIVE_RESIDUAL = 0`, Default GPU `g2p2g.comp` & `train_kinetics_mlp.py`)

| Index | Name | Runtime Bound & Coupling |
|---:|---|---|
| `0` | `f1_inf_raw` | `f_1_inf = clamp(0.5 + 0.5 * tanh(y[0]), 0.0, 1.0)` |
| `1` | `f2_inf_raw` | `f_2_inf = clamp(0.5 + 0.5 * tanh(y[1]), 0.0, 1.0)`; closure `f_3 = max(1.0 - f_1 - f_2, 0.0)` |
| `2` | `d_inf` | Equilibrium log-grain target `clamp(y[2], -4.0, 8.0)` (`ln(d_um)`) |
| `3..5` | `tau_inv_raw[0..2]` | Strictly positive relaxation rates `tau_k_inv = softplus(y[3..5]) = ln(1 + exp(y[k])) > 0` for `(f_1, f_2, ln_d_um)` |
| `6` | `r_y` | Dimensionless yield/hardening multiplier residual: `sigma_y = sigma_backbone * max(1.0 + clamp(y[6], -0.75, 3.0), 0.25)` |
| `7` | `aux_residual` | Mirrors `r_y` in baseline trained cards, or encodes an optional multiplicative fracture-toughness / acoustic-damping residual (`G_c = G_c0 * clamp(1.0 + y[7], 0.1, 4.0)` or `Q^-1 = Q0^-1 * exp(clamp(y[7], -2.0, 2.0))`). |

#### Mode II — Zero-Centered Additive/Multiplicative Backbone Deltas (`AMLP_FLAG_ADDITIVE_RESIDUAL = 1`)

Designed so **all-zero output (`y[0..7] = 0`) recovers the exact analytic physics backbone**:

| Index | Name | Runtime Bound & Coupling |
|---:|---|---|
| `0..2` | `dz_inf[0..2]` | Additive equilibrium target correction `clamp(dz_inf, -0.5, +0.5)` applied to `(f_1_inf, f_2_inf, f_3_inf)` before simplex projection (`sum <= 1 - f_liq`). |
| `3..5` | `dlog_tau_inv[0..2]` | Multiplicative inverse-timescale correction `tau_inv = tau_inv_backbone * exp(clamp(dlog_tau_inv, -2.0, +2.0))` (`> 0` guaranteed for unconditional exponential integration). |
| `6` | `dln_d_inf` | Additive residual on equilibrium log-grain-size target `clamp(dln_d_inf, -1.0, +1.0)`. |
| `7` | `r_y` | Dimensionless yield/hardening multiplier residual: `sigma_y = sigma_backbone * clamp(1.0 + r_y, 0.25, 4.0)` (never differentiated for forward elasticity). |

---

## 4. `card.json` Schema

Strict RFC 8259 JSON (no comments, no trailing commas, no `NaN`/`Infinity`). Top-level required keys:

- `abi_version`: integer `1`
- `id`: short lowercase identifier (e.g. `"fe_c"`)
- `name`: human-readable alloy title
- `kind`: engine material class (`"metal"`, `"granular"`, `"fluid"`, `"fuel"`)
- `tier`: `1` (open CALPHAD `.tdb` + uMLIP) or `2` (`.tdb`-free CSP + uMLIP + QHA + SGTE-anchored liquid)
- `provenance`: generator metadata (`baker_version`, `tdb_source`, `umlip_model`, `notebook`, `generated_utc`, `reference_composition_wt_pct`)
- `validity`: temperature, composition, pressure, and strain-rate envelope
- `files`: relative paths (`thermo_lut`, `kinetics_mlp`, `validation_ref`)
- `reference_state`: scalar SI fallback constants at `T_ref = 293.15 K` (`rho0_kg_m3`, `E_Pa`, `nu`, `K_Pa`, `G_Pa`, `c_p_J_kgK`, `k_W_mK`, `alpha_th_1_K`, `T_solidus_K`, `T_liquidus_K`, `L_fusion_J_kg`)
- `elasticity_eos`: cubic single-crystal `C11, C12, C44` + Tait liquid EOS (`tait_B_Pa`, `tait_n != 1.0`, `rho_liq_ref_kg_m3`, `eta_liq_Pa_s`)
- `magnetism_ihj`: Inden–Hillert–Jarl parameters (`T_curie_K`, `beta_bohr`, `p_structure_bcc`, `p_structure_fcc`)
- `plasticity`: 3D Zerilli–Armstrong + Hall–Petch + Taylor dislocation + phase yields + Taylor–Quinney `chi`
- `phase_kinetics`: `A1`, `A3`, Koistinen–Marburger `Ms(x)` & `km_alpha_1_K`, Bain eigenstrain `bain_eigenstrain_vol_frac` & `c_over_a_c_slope`, `K_TRIP_1_Pa`, JMAK pearlite/ferrite/bainite noses, tempering & austenite grain growth
- `fracture_acoustics`: phase-dependent `G_c`, Johnson–Cook triaxiality damage `D1..D5`, atomistic cleavage `gamma_s` & `gamma_usf`, and acoustic internal friction `Q^{-1}`

---

## 5. `validation_ref.json` Schema

Strict RFC 8259 JSON containing `abi_version: 1`, `card_id`, and structured benchmark suites verified by `apps/verify` via `ctest`:

1. `fe_c_thermodynamics_sanity`: LUT monotonicity, `T(H)` inversion accuracy, critical temperatures (`A1`, `T_curie`, `T_m`), phase sum conservation.
2. `elastic_waves_3d`: 3D bar `c_0`, uniaxial P-wave `c_p`, shear wave `c_s` (`±1.0%`), momentum drift `< 1e-3`, energy drift `< 2%`.
3. `taylor_cylinder_3d`: Banerjee 2005/2012 OFHC Cu 3D cylinder impact (`L_f`, `D_f` within `±5.0%`) + Fe–C high-rate reference.
4. `plate_impact_hel_3d`: 3D uniaxial-strain Hugoniot elastic limit `HEL = Y*(1-nu)/(1-2*nu)` (`±5.0%`) and shock plateau pressure (`±1.0%`).
5. `stefan_chvorinov_3d`: 1D Stefan freezing (`< 3.0%`), 3D 100 mm steel cube in dry quartz sand (`5–9 min`), `2×` scale factor (`3.6–4.0×`), Al/steel ratio (`~1.4×`).
6. `jominy_and_blade_sori_3d`: Jominy end-quench `f_M(0 mm) >= 0.90`, `Ms(0.8% C)` & `Ms(0.45% C)`, positive clay-coated blade *sori* curvature, and monotonic 200 °C temper softening.
7. `modal_acoustics_3d`: Terwagne & Bush (2011) singing bowl (`236 Hz ± 3%`), Perrin et al. (1983) Taylor bell 5 partials (`[293, 586, 693, 883, 1172] Hz ± 3%`), asymmetric crack mode split `>= 6 cents`, plus 3D steel bar flexural reference.
