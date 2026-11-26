# Third-Party Licenses & Commercial-Use Compliance Audit

> **Engineering Notice:** This document is an engineering license & supply-chain compliance audit maintained to keep the repository clean under its **Path B Dual-License** (`AGPL-3.0-or-later` + Commercial License per [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)). **It is not formal legal advice** — organizations deploying commercial derivatives should confirm upstream terms with their own legal counsel.

---

## Executive Summary

| Repository Area | Third-Party Code Vendored? | Upstream Copyleft / Non-Commercial Contamination? | Commercial Dual-License Readiness |
| :--- | :--- | :--- | :--- |
| **Core Engine, Apps, Capture Bridge, Website & Showcase** (`engine/`, `apps/`, `apps/capture_bridge/`, `paper/`, `site/`) | **None (0 vendored libraries)** | **None** | **100% Clean** |
| **Shipped Material Cards** (`cards/` — 19 cards: 17 binary `ALUT`+`AMLP` + 2 JSON-only) | **None (0 `.tdb` files redistributed)** | **None** (published peer-reviewed physical constants & equations only) | **100% Clean** |
| **Local Python Baker, Trainer & PDF Tooling** (`baker/*.py`, `scripts/build_disclosure_pdf.py`) | **None** (Python stdlib + optional NumPy) | **None** | **100% Clean** |
| **Offline Google Colab Notebooks & Live GPU Benchmark** (`baker/*.ipynb`, `baker/colab_live_umlip.py`) | Invokes external pip packages only inside Colab | **Avoid RED list below** (`FlowMM`, `MACE-OMAT-0`, `MACE-OFF23`, proprietary SGTE `.tdb`) | **Clean when using GREEN stack** (`Orb-v3` [Apache-2.0] / `MACE-MPA-0` [MIT] + `MatterGen` [MIT] + open `.tdb` / Tier-2 QHA) |

---

## 1. Core Engine, Apps, Capture Bridge, Website & Showcase (`engine/`, `apps/`, `paper/`, `site/`)

**Zero third-party libraries are vendored or statically bundled.** Every subsystem — the Vulkan 1.3 RAII RHI, `4×4×4` sparse-brick MPM compute shaders, `1.52 KB` FP16 SMEM MLP runtime, Mach-adaptive pressure projector, mixed stiff elastoplasticity solver, GPU Surface Nets isosurface mesher, FP64 3D QM6/EAS-9 modal FEM solver, lock-free 64-resonator `ModalAudioEngine`, binary STL / 1:1 SVG exporters, FFT/ring-down acoustic matcher, Triple-Bench 3D Workshop (`living_blade`), Real-World Physical Object Lab (`real_lab`), zero-dependency smartphone LAN Capture Companion (`apps/capture_bridge/`), offline `paper/showcase.html`, and offline public project website (`site/index.html`) — is written from scratch in C++20, GLSL, Python, and vanilla HTML/JS.

### Standard Toolchain, Runtime & OS Dependencies Only

| Dependency | Scope | License | Notes |
| :--- | :--- | :--- | :--- |
| **C++20 Standard Library** (MSVC / libstdc++ / libc++) | `engine/`, `apps/` | Compiler runtime exception / standard system library | Standard toolchain linkage only. |
| **Vulkan 1.3 SDK (`Vulkan::Vulkan`, `glslc`)** | `engine/`, `apps/` | **Apache-2.0** (Khronos Vulkan-Headers / Vulkan-Loader / shaderc) | Dynamically linked loader + build-time SPIR-V compiler; no SDK code vendored. |
| **Windows OS APIs (`winmm`, `user32`, `gdi32`)** | `engine/src/audio.cpp`, `apps/bench/`, `apps/real_object_lab/`, `apps/capture_bridge/server.py` | Microsoft Windows System Libraries | Standard OS windowing, `waveOut` audio playback, and `waveIn` mic capture. |
| **Python 3 Standard Library** | `baker/card_pack.py`, `baker/train_kinetics_mlp.py`, `baker/test_card_pack.py`, `apps/capture_bridge/server.py`, `paper/reproduce_all.py`, `scripts/build_disclosure_pdf.py` | **PSF-2.0** | All local CLI tools, capture server, and PDF tooling run on pure Python 3 stdlib (zero pip installs). |
| **NumPy** *(optional)* | `baker/card_pack.py`, `baker/train_kinetics_mlp.py` | **BSD-3-Clause** | Optional local speedup; never required at C++ runtime. |
| **OpenSSL CLI** *(optional runtime tool)* | `apps/capture_bridge/server.py` (`--https` auto-TLS) | **Apache-2.0** (OpenSSL 3.x) | Invoked out-of-process only to mint a local self-signed LAN cert on the user's machine; never linked or redistributed; falls back cleanly to HTTP if absent. |

**Compliance Result:** The entire native, web, and local-Python codebase (`engine/`, `apps/`, `apps/capture_bridge/`, `paper/`, `site/`, `scripts/build_disclosure_pdf.py`) is **100% clean for Path B (`AGPL-3.0-or-later` + Commercial Dual-License)** with zero upstream GPL/AGPL/LGPL or non-commercial contamination.

---

## 2. Shipped Material Cards (`cards/` — 19 Cards: 17 Binary `ALUT`+`AMLP` + 2 JSON-Only)

All **19** Material Cards committed in `cards/` (**17 full binary `ALUT`+`AMLP` cards** + **2 JSON-only reference cards**, `wrought_iron` and `charcoal`) are generated deterministically by `baker/card_pack.py` and `baker/train_kinetics_mlp.py` from **published, peer-reviewed scientific formulas and physical constants**. **Zero proprietary `.tdb` database files are included or redistributed anywhere in this repository.**

| Domain / Shipped Cards | Format | Published Scientific Sources & Constants Used | Proprietary `.tdb` Redistributed? |
| :--- | :--- | :--- | :--- |
| **Metals (6 binary):** `fe_c`, `cu_sn_bronze`, `fe_ti`, `copper_ofhc`, `aluminium_6061`, `stainless_304` | Binary (`ALUT` + `AMLP` + JSON) | SGTE unary constants (Dinsdale 1991), Gustafson (1985) Fe–C, Inden–Hillert–Jarl magnetism, Shim et al. (1996) / Perrin (1983) / Terwagne–Bush (2011) Cu–Sn, Tier-2 `.tdb`-free B2 FeTi / C14 $\text{Fe}_2\text{Ti}$ elastic & cleavage data, Banerjee (2005/2012) OFHC Cu, ASM Handbook Al 6061-T6 & 304 TRIP stainless constants. | **No** |
| **FDM 3D-Printing Polymers (4 binary):** `pla_fdm`, `petg_fdm`, `abs_fdm`, `pa_cf_fdm` | Binary (`ALUT` + `AMLP` + JSON) | Published polymer glass-transition ($T_g$), melting/extrusion ($T_m$), CTE thermal-warp, and anisotropic Z-layer / chopped-CF weld-strength mechanics from peer-reviewed additive manufacturing literature. | **No** |
| **Orthotropic Woods (2 binary):** `oak_wood`, `spruce_wood` | Binary (`ALUT` + `AMLP` + JSON) | USDA Forest Products Laboratory *Wood Handbook* moisture-dependent (`MC%`) orthotropic elastic/strength ratios, charring pyrolysis kinetics, and acoustic soundboard $E/\rho$ & $Q^{-1}$ constants. | **No** |
| **Ceramics & Glass (3 binary):** `porcelain_industrial`, `stoneware_handmade`, `soda_lime_glass` | Binary (`ALUT` + `AMLP` + JSON) | Published silicate glass and vitrified/porous ceramic elastic modulus vs. porosity (`vol%`), fracture toughness $G_c$, thermal shock, and internal friction $Q^{-1}$ handbook values. | **No** |
| **Battery Electrodes (1 binary):** `nmc811_cathode` | Binary (`ALUT` + `AMLP` + JSON) | Published $\text{Li}_x\text{Ni}_{0.8}\text{Mn}_{0.1}\text{Co}_{0.1}\text{O}_2$ state-of-charge ($x_{\text{Li}}$) lattice breathing eigenstrain, elastic modulus vs. SoC, Arrhenius thermal-runaway kinetics, and Colab `MACE-MPA-0` / `Phonopy` QHA validation. | **No** |
| **Fluids (1 binary):** `water` | Binary (`ALUT` + `AMLP` + JSON) | IAPWS-95 liquid/ice/steam reference formulation + Tait EOS + Nukiyama/Leidenfrost boiling curve. | **No** |
| **JSON-Only Reference Media (2 JSON-only):** `wrought_iron`, `charcoal` | JSON-only (`card.json`) | Published standard handbook thermophysical constants (ASM Handbook / historical metallurgy & fuel-bed literature). | **No** |

---

## 3. Colab Baker Ecosystem — Verified Commercial-Safety Matrix

When you run the offline Google Colab notebooks (`baker/fe_c_baker.ipynb`, `baker/cu_sn_baker.ipynb`, `baker/csp_alloy_baker.ipynb`) or live GPU atomistic benchmark (`baker/colab_live_umlip.py`) to compile or validate **new** Material Cards (`ALUT` + `AMLP`), the scripts download external scientific Python packages and pretrained atomistic weights inside Colab. Use the **Green / Yellow / Red** matrix below to ensure any Material Cards you bake remain legally safe for commercial redistribution.

### GREEN — Permissive, Commercial-Safe

| Component | Upstream Project | License | Commercial Material Card Guidance |
| :--- | :--- | :--- | :--- |
| **`Orb-v3`** (incl. `orb-v3-conservative-inf-omat`) | `orbital-materials/orb-models` | **Apache-2.0** (code + weights) | **Recommended default uMLIP.** Permissive commercial use of code, weights, and distilled outputs. Retain Apache-2.0 notice & OMat24 attribution. |
| **`OMat24` Training Dataset** | Meta FAIRChem | **CC-BY-4.0** | Commercial use permitted with attribution (see Section 4). |
| **`MACE-MPA-0` / `MACE-MP-0`** | `ACEsuit/mace` (`mace-torch`) | **MIT** (code + weights) | **Recommended commercial-safe MACE checkpoints.** Do **not** confuse with `MACE-OMAT-0` / `MACE-OFF23` (see RED list!). |
| **`MatterGen`** | Microsoft Research | **MIT** (code + weights) | Permissive commercial use for Tier-2 generative crystal structure prediction (CSP). |
| **`Materials Project` / `MPtrj`** | Lawrence Berkeley National Lab | **CC-BY-4.0** | Commercial use permitted with attribution (see Section 4). |
| **`pycalphad`** | `pycalphad/pycalphad` | **MIT** | Permissive commercial use for Tier-1 CALPHAD phase equilibrium evaluation. |
| **`Phonopy`** | `phonopy/phonopy` | **BSD-3-Clause** | Permissive commercial use for Tier-2 quasi-harmonic phonon thermodynamics (QHA). |
| **`NIST-JANAF` Thermochemical Tables** | U.S. NIST | **US Public Domain** | Unrestricted commercial and non-commercial use. |
| **`ASE`** (Atomic Simulation Environment) | `ase` | **LGPL-2.1** | Invoked **offline inside Colab only** to drive structure relaxation/MD. Neither linked into nor distributed with the C++/Vulkan engine; output binary Material Cards (`ALUT`/`AMLP`) carry **zero LGPL obligation**. |
| **Supporting Colab Scientific Stack** | `NumPy`, `SciPy`, `Matplotlib`, `PyTorch` (**BSD-3-Clause**); `JAX`, `Optax` (**Apache-2.0**); `pymatgen`, `mp-api`, `scheil` (**MIT**); `icet` (**MPL-2.0**, offline-only in Colab) | Permissive / file-level weak copyleft (offline only) | Used exclusively offline during Colab card generation; none are bundled into or linked by the C++/Vulkan engine. |

### YELLOW — Permissive, but Gated / Additional Conditions

| Component | Upstream Project | License | Commercial Material Card Guidance |
| :--- | :--- | :--- | :--- |
| **`FAIRChem UMA`** | Meta FAIRChem | **FAIR Chemistry License** | Royalty-free commercial use is permitted, **but** requires gated Hugging Face account registration and compliance with the FAIR Chemistry Acceptable Use Policy. **Not required by our notebooks** — prefer **Apache-2.0 `Orb-v3`** or **MIT `MACE-MPA-0`** for friction-free commercial pipelines. |

### RED — AVOID for Commercial Material Cards

| Component | Upstream Project / Source | License / Restriction | Why to Avoid & Safe Replacement |
| :--- | :--- | :--- | :--- |
| **`FlowMM`** (`facebookresearch/flowmm`) | Meta FAIR | **`CC-BY-NC-4.0` (Non-Commercial!)** | **Explicitly removed from `baker/csp_alloy_baker.ipynb`.** Non-commercial restriction prohibits commercial derivative card pipelines. Use **MIT `MatterGen`**, **MIT `WyFormer`**, or **Materials Project / Alexandria (`CC-BY-4.0`)** retrieval instead. |
| **`MACE-OMAT-0` & `MACE-OFF23` checkpoints** | `ACEsuit/mace` | **Academic Software License (ASL — Non-Commercial!)** | **Explicitly NOT used in our notebooks or `baker/colab_live_umlip.py`.** Prohibits commercial use. Use **MIT `MACE-MPA-0`** or **Apache-2.0 `Orb-v3` (`orb-v3-conservative-inf-omat`)** instead. |
| **Proprietary SGTE `.tdb` database files** (e.g., commercial `unary50.tdb` from SGTE / Thermo-Calc) | SGTE / Thermo-Calc Software | **Proprietary / Commercial License Required** | Redistributing or deriving commercial products from proprietary `.tdb` files requires direct commercial SGTE authorization. For commercial Tier-1/Tier-2 cards, use **open-licensed `.tdb` files (NIST / NIMS / OpenCALPHAD)**, **NIST-JANAF (US Public Domain)**, or the **Tier-2 `.tdb`-free `Orb-v3`/`MACE-MPA-0` + `Phonopy-QHA`** pipeline. |

---

## 4. Required Attributions (For Users Baking Cards in Colab)

If you bake and distribute new Material Cards (`cards/<your_alloy>/`) using the Google Colab notebooks with the GREEN stack above, keep the applicable attribution notices below in your card's `card.json` provenance metadata or accompanying `NOTICE` file:

```text
Third-Party Scientific Data & Model Attributions (Offline Material Card Baking)

- Orb-v3 (orbital-materials/orb-models, incl. orb-v3-conservative-inf-omat):
  Licensed under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
  Copyright Orbital Materials.

- OMat24 (Open Materials 2024, Meta FAIRChem):
  Licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/).
  Barroso-Luque et al., "Open Materials 2024 (OMat24) Inorganic Materials Dataset and Models", Meta FAIRChem (2024).

- MACE-MPA-0 / MACE-MP-0 (mace-torch):
  Licensed under the MIT License (https://opensource.org/licenses/MIT).
  Batatia et al., "A foundation model for atomistic materials chemistry" (2023/2024).

- MatterGen (Microsoft Research):
  Licensed under the MIT License (https://opensource.org/licenses/MIT).
  Zeni et al., "A generative model for inorganic materials design", Nature (2025).

- Materials Project & MPtrj Dataset:
  Licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/).
  Jain et al., "Commentary: The Materials Project: A materials genome approach to accelerating materials innovation",
  APL Materials 1(1), 011002 (2013); Deng et al., "CHGNet / MPtrj", Nature Machine Intelligence (2023).

- pycalphad (MIT License), Phonopy (BSD-3-Clause License), and NIST-JANAF Thermochemical Tables (US Public Domain).
```

---

## Related Documents

- Open-source license (`AGPL-3.0-or-later`): [`LICENSE`](LICENSE)
- Dual-licensing & commercial terms: [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)
- Public technical prior-art disclosure: [`DEFENSIVE_DISCLOSURE.md`](DEFENSIVE_DISCLOSURE.md)
- Practical quick-start recipes by audience: [`WHO_THIS_IS_FOR.md`](WHO_THIS_IS_FOR.md)
