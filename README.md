# From Atoms to Acoustics — Real-Time 3D Multi-Domain Matter via Distilled Material Cards

An atomic-to-macro, 3D-first GPU physics and multi-domain matter engine (*Alchemist 3D*) in C++20 and Vulkan 1.3 — built from first principles to simulate real metallurgy, 3D-printed polymer anisotropy, battery cathode chemo-mechanics, orthotropic wood, ceramics & glass, phase transformations, heat transfer, fracture, and 3D modal acoustics in real time, paired with **19** ABI v1 Material Cards, Colab-backed uMLIP Material Card Bakers, a smartphone capture companion, and **42/42** headless physical verification gates.

> **Start Here & Key Guides**
> - **[Project Website & 19-Material Explorer (`site/index.html`)](site/index.html)** — 100% offline launch site with interactive 19-Material Card Explorer, live anisotropy strength lab, and 6 real-world engineering blueprints (no build required).
> - **[Interactive Offline Scientific Showcase (`paper/showcase.html`)](paper/showcase.html)** — 100% offline browser demo with live A/B Web Audio & interactive physics visuals (no build required).
> - **[Who This Engine Is For (`WHO_THIS_IS_FOR.md`)](WHO_THIS_IS_FOR.md)** — *"Which tool do I open?"* decision table + 5-minute recipes for visitors, everyday glass/metal testers (incl. smartphone capture), craftspeople, materials scientists, NDT engineers, engine developers, and educators.
> - **[Dual-License: `AGPL-3.0-or-later` (`LICENSE`)](LICENSE) + [Commercial License (`LICENSE-COMMERCIAL.md`)](LICENSE-COMMERCIAL.md)** — Open-Core Path B dual-licensing for free open-source/academic use or proprietary commercial/SaaS integration.
> - **[Third-Party Licenses & Compliance Audit (`THIRD_PARTY_LICENSES.md`)](THIRD_PARTY_LICENSES.md)** — Zero-dependency C++/Vulkan audit + Green/Yellow/Red commercial-safety matrix for Colab alloy baking.
> - **[Defensive Prior-Art Disclosure (`DEFENSIVE_DISCLOSURE.md`)](DEFENSIVE_DISCLOSURE.md) · [TDCommons PDF (`DEFENSIVE_DISCLOSURE.pdf`)](DEFENSIVE_DISCLOSURE.pdf)** — Public enabling technical prior-art publication (`CC0 1.0 / CC-BY-4.0`) covering Mechanisms 1–8, binary formats (`ALUT`/`AMLP`), and 16 claim-style clauses.

## Quick Start

Requires CMake 3.24+, a C++20 compiler (MSVC 2022 / Clang / GCC), the Vulkan 1.3 SDK (`glslc`), and Python 3 (for baker unit tests, smartphone capture companion, and reproducibility scripts).

### Build & Run Full Verification Suite

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

A single root build compiles all **10 targets** (`engine_core`, `verify`, `verify_fem`, `verify_audio`, `verify_mesh`, `verify_pareto`, `verify_mixed`, `verify_physical`, `real_lab`, `living_blade`) and all 20 Vulkan 1.3 SPIR-V shaders (8 engine compute shaders + 12 Triple-Bench graphics shaders), and `ctest` runs all **42/42** automated gates: every one of the **19 Material Cards** (17 binary `ALUT`+`AMLP` across metals, FDM polymers, woods, ceramics/glass, Li-ion NMC811 cathode, and water + 2 JSON-only), 3D GPU physics gates, 3D QM6/EAS-9 modal FEM checks, lock-free 64-resonator 3D modal audio checks, GPU Surface Nets mesh extraction (`verify_mesh`), live GPU FP16 MLP ablation & Mode A vs. Mode B Pareto suite (`verify_pareto`), 3D sparse-brick Mach-adaptive incompressible projection & Daviet-2026 mixed stiff elastoplasticity (`verify_mixed`), bidirectional Sim-to-Physical binary STL/1:1 SVG export & noisy `-45 dB` strike audio/crack matching (`verify_physical`), real-world physical object lab & smartphone capture companion self-tests (`verify_real_lab`), headless Vulkan-validated Living Blade / 3D Bell Pit / Live 3D Crucible autoplay gates, Python baker unit tests, and the manuscript/figure reproducibility audit (`paper_repro_self_check`).

### Launch the Triple-Bench 3D Workshop (`living_blade`)

```powershell
build\Release\living_blade.exe

# Match a recorded 16-bit strike WAV against 3D QM6 FEM modes (optional --bench=bell|blade|crucible)
build\Release\living_blade.exe --match-wav=strike.wav --bench=bell
```

- **Switch Benches**: `F1` (**The Living Blade & 3D Forging Hammer**) · `F2` (**The 3D Bell Pit**) · `F3` (**The Live Zero-Copy Surface Nets Crucible**) — all controlled through the clickable mouse-first workshop UI (plus keyboard shortcuts).
- **Bench 1 (`F1` — Living Blade + 3D Forging Hammer)**: `H` (Hearth) · `A` (Anvil) · `F` (3D Forging Hammer blow with DRX grain refinement, forging-fiber alignment, and real 3D QM6-simulated 142 kg London-pattern Anvil + 1.5 kg Hammer + Oak Stump + Hertzian impact & scale crackle acoustics) · 3D billet rotation (`0°` flat / `20°` bevel / `90°` edge-up) & animated blacksmith tongs on the anvil · `B` / `P` (Clay brush / spine preset, `M` mirror) · `Q` (Quench tank, `W`/`O` water/oil) · `T` (Temper embers) · `Space` or click blade (additive real-time 3D modal strike audio + Chladni vibration) · `[`/`]` (chronometer speed).
- **Bench 2 (`F2` — 3D Bell Pit)**: Interactive 5-handle 2D Strickle-Board Bell Mould Designer + animated molten bronze pouring · `N` / `P` (cycle all 18 historical commissions + Free Pit) · `V` (punch 3D *Luftpfeifen* gas vents) · `G` (pour molten bronze) · `K` (toggle 3D crack & doublet splitting) · `U` (lift/lower loam cope) · `-` / `+` (adjust Cu–Sn tin %) · `Space` (Perrin 1983 3D modal bell strike audio).
- **Bench 3 (`F3` — Live Zero-Copy Surface Nets Crucible)**: `1` / `2` / `3` or `A` (switch live GPU alloy across `cards/fe_c`, `cards/cu_sn_bronze`, and `.tdb`-free `cards/fe_ti` with `AMLP 1.52 KB FP16 ACTIVE`) · `G` (molten pour) · `Q` (quench/freeze) · `K` (progressive 3D fracture/crack impact: intact → deep fissure → full watertight 2-piece split via zero-copy `vkCmdDrawIndexedIndirect` GPU Surface Nets) · `Space` or click crucible (live arbitrary-shape Voxel-to-QM6 3D modal extraction & real-time resonant ring).
- **Shared Fabrication, Acoustic & Inspection Controls**: `X` (export millimeter-scaled binary `.stl` + 1:1 printable `.svg` blade/strickle template into `exports/`) · `R` (2.0 s live mic capture & 3D QM6 acoustic/crack matcher; gracefully no-ops if no mic) · `Shift+R` / `Backspace` (reset active bench) · `C` (3D cutaway slicer, `,`/`.` move slice plane) · `Tab` (100 µm Metallograph & 5 nm 3D Bravais Lattice loupes, including B2 CsCl / C14 Fe₂Ti Laves on Bench 3) · `1`/`2`/`3` (camera presets on Benches 1–2; alloy switcher on Bench 3).

### Offline Project Website (`site/index.html`) & Scientific Showcase (`paper/showcase.html`)

- Double-click [site/index.html](site/index.html) (**100% offline**, zero external requests) to browse all **19 Material Cards** in the interactive Material Card Explorer, test directional strength & thermal softening in the live Canvas Anisotropy Lab, and review 6 concrete industrial blueprints (3D printing slicers, EV batteries, woodworking/luthiery, ceramics & glass, metallurgy/craft, and kitchen-to-lab verification). See [site/README.md](site/README.md) for local preview and static deployment options.
- Double-click [paper/showcase.html](paper/showcase.html) (**100% offline**, zero dependencies) to explore the 12-order atomic-to-macro zoom, live A/B Web Audio comparisons for bell, anvil, and blade acoustics, Taylor impact validation, the Mode A vs. Mode B Pareto frontier, and the 6-silo engine map.

### Real-World Physical Object Lab (`real_lab`) & Smartphone Capture Companion (`apps/capture_bridge`)

```powershell
# Interactive guided mode (drinking/wine glasses, metal bars/knives, bowls, bells, or photo-traced --shape=profile)
build\Release\real_lab.exe

# Measure a real object with live Windows mic capture + HTML spectrum overlay (or run self-tests)
build\Release\real_lab.exe --shape=glass --d=75 --h=100 --t=2.2 --mic --report-html=real_vs_sim.html
build\Release\real_lab.exe --self-test

# Launch the zero-dependency Smartphone Capture Companion over LAN (auto-HTTPS for 48 kHz phone mic + 2-tap photo caliper)
python apps/capture_bridge/server.py
```

Open the printed `https://<PC-LAN-IP>:8765` URL on your smartphone (same Wi-Fi) to capture reference-scaled photos with a 2-tap coin/card caliper, enter kitchen-scale mass ($V = m/\rho$), record lossless 48 kHz tap audio directly from your phone mic, and run `real_lab.exe` automatically with an interactive spectrum report (see [apps/capture_bridge/README.md](apps/capture_bridge/README.md)).

### Research Manuscript & Reproducibility Pipeline (`paper/`)

The submission-ready arXiv/ACM TOG manuscript (`paper/manuscript.tex`), verified BibTeX references (`paper/references.bib`), RTX 3070 Ti CSV dataset (`paper/data/pareto.csv`), and pure-stdlib vector figure generator (`paper/reproduce_all.py`) are verified directly in CTest:

```powershell
# Deterministically regenerate CSV + vector SVG figures and audit SVG XML & LaTeX/BibTeX integrity
python paper/reproduce_all.py --self-check

# Re-run live GPU benchmarks (verify_pareto) and regenerate SVG figures from fresh GPU measurements
python paper/reproduce_all.py --run-live
```

### Train FP16 Residual Kinetics MLPs, Run Live Colab uMLIP & Bake Custom Material Cards

Run the local FP16 quantization-aware (QAT-STE) kinetics MLP trainer to regenerate 1,520 B `kinetics_mlp.bin` (`AMLP` v1) payloads across all binary Material Cards:

```powershell
python baker/train_kinetics_mlp.py --all --out-root cards

# Run the live commercially clean Google Colab GPU atomistic benchmark (Orb-v3 Apache-2.0 / MACE-MPA-0 MIT + Phonopy QHA)
colab run --gpu T4 baker/colab_live_umlip.py
```

Or upload any of the self-contained notebooks in `baker/` directly to [Google Colab](https://colab.research.google.com/) (**File → Upload notebook**, select a GPU runtime), run all cells, and extract the resulting `card.json`, `thermo_lut.bin` (`ALUT`), `kinetics_mlp.bin` (`AMLP`), and `validation_ref.json` into `cards/<alloy_id>/`:

- [baker/fe_c_baker.ipynb](baker/fe_c_baker.ipynb) — Binary Fe–C CALPHAD (`pycalphad`) + universal MLIP alloy baker.
- [baker/csp_alloy_baker.ipynb](baker/csp_alloy_baker.ipynb) — Commercially clean `.tdb`-free crystal-structure-prediction (`MatterGen` MIT + `Orb-v3` Apache-2.0 / `MACE-MPA-0` MIT + `Phonopy-QHA`) alloy baker.
- [baker/cu_sn_baker.ipynb](baker/cu_sn_baker.ipynb) — Cu–Sn bell bronze (`0–28 wt% Sn`) baker targeting Perrin (1983) bell & Terwagne–Bush (2011) singing-bowl acoustics.
- [baker/colab_live_umlip.py](baker/colab_live_umlip.py) — Standalone live Colab T4/L4/A100 GPU benchmark computing relaxed lattices, 3D elastic tensors $C_{ij}$, cleavage $\gamma_s$, and Phonopy QHA $C_p(T)/\alpha(T)$ across 6 reference crystal systems (`paper/data/colab_mace_qha_results.json`).

## Architecture

The unified 3D-first engine at repository root provides a single Vulkan 1.3 sparse-brick MPM core (`4×4×4` bricks, `7×7×7` SMEM fused G2P2G, cancellation-free 3D `H = F - I` finite-strain plasticity/fracture, conservative enthalpy transport, and exponential-integrator microstructure kinetics):

- **[engine/](engine/)**: Unified 3D-first C++20 / Vulkan 1.3 simulation engine.
  - `engine/include/engine/` & `engine/src/`: Locked 3D particle/grid ABI (`sim_shared.h`), headless-capable RAII Vulkan 1.3 RHI (`rhi.h`/`rhi.cpp`), material card loader and physical bounds validator (`card.h`/`card.cpp`), 3D GPU sparse-brick MPM runtime (`sim.h`/`sim.cpp`), sparse-brick GPU Mach-adaptive incompressible projector & Daviet-2026-inspired mixed stiff elastoplasticity solver (`mixed_mpm.h`/`mixed_mpm.cpp`), per-body GPU Surface Nets isosurface & crack-fissure mesher (`surface_nets.h`/`surface_nets.cpp`), FP64 3D QM6/EAS-9 quasistatic & modal FEM solver (`fem_3d.h`/`fem_3d.cpp`), lock-free 64-resonator 3D modal audio synthesizer (`audio.h`/`audio.cpp`) and 3D QM6-simulated Anvil + Hammer + Oak Stump forging acoustics (`anvil_acoustics.h`/`anvil_acoustics.cpp`), bidirectional Sim-to-Physical binary STL/1:1 SVG exporter & real strike audio/crack matcher (`physical_bridge.h`/`physical_bridge.cpp`), and the dependency-free historical commission parser & judge (`levels.h`/`levels.cpp`).
  - `engine/shaders/`: Vulkan 1.3 compute shaders for sparse-brick allocation, `(brick_id, body_id)` sorting, fused 3D G2P2G (with `SLAB_2D` specialization constant), grid/contact/enthalpy updates, subgroup-reduced telemetry, GPU Surface Nets extraction (`surface_nets.comp`), and 3D sparse-brick Mach-adaptive pressure projection (`project_3d.comp`).
- **[apps/](apps/)**:
  - `apps/verify/`: True headless CLI verification suite wired to CTest (ABI checks, headless Vulkan 1.3 compute dispatch & Sync2 readback, 19-card validation, commission self-tests, and 3D physics regression gates).
  - `apps/verify_fem/`: Headless 3D QM6/EAS-9 quasistatic & modal FEM verification suite (Euler-Bernoulli beam, Perrin 1983 Taylor bell, cracked bell doublet splitting, and differential quench sori).
  - `apps/verify_audio/`: Headless lock-free 64-resonator 3D modal audio acoustics verification suite (intact vs. cracked bell beating, annealed vs. quenched blade timbre shift, Leidenfrost steam hiss, crack pings, real 3D QM6 London-pattern anvil + hammer + oak stump forging acoustics, and multi-threaded stress test).
  - `apps/verify_mesh/`: Headless 3D GPU Surface Nets verification suite (watertight 3D sphere volume/normal check, per-body isolation, Taubin smoothing, microstructure attribute interpolation, crack-carved fissure walls, and Vulkan validation).
  - `apps/verify_pareto/`: Headless 3D GPU ablation & Mode A (Reference 3D Explicit SI MPM) vs. Mode B (Interactive QM6/EAS-9 Hybrid) Pareto suite covering trained FP16 `AMLP` CPU↔GPU parity, live GPU Jominy quench, per-substep overhead, and error-vs-speedup tables across `fe_c`, `cu_sn_bronze`, and `fe_ti`.
  - `apps/verify_mixed/`: Headless 3D GPU Mach-adaptive incompressible projection (`project_3d.comp` sloshing, hydrostatic, and pool+jet Mach split) and 210 GPa mixed stiff elastoplasticity (`MixedStiffSolver3D` at `10×–50×` explicit CFL with 2-way 6-DOF rigid striker rebound & FP64 vs. FP32 Krylov residual audit) verifier.
  - `apps/verify_physical/`: Headless bidirectional Sim-to-Physical verifier covering live GPU Surface Nets & FEM `HexMesh` binary `.stl` export/volume parity (`0.000001%` / `0.0000%`), true-mm 1:1 printable bell strickle & blade profile `.svg` templates, and `-45 dB` noisy strike audio matching (`0.071 ct` / `0.1% Q^-1` intact recovery and `0.015 ct` blind `140.8 ct` crack detection).
  - `apps/bench/`: Interactive Triple-Bench 3D Workshop (`living_blade` — `F1` Living Blade heat-treatment & 3D Forging Hammer, `F2` 3D Bell Pit with 18 historical commissions & 3D *Luftpfeifen* vents, and `F3` Live Zero-Copy GPU Surface Nets Crucible on `.tdb`-free `fe_ti` with `AMLP 1.52 KB FP16 ACTIVE` and arbitrary-shape Voxel-to-QM6 3D modal audio, plus `X` STL/SVG export and `R` / `--match-wav` acoustic matching).
  - `apps/real_object_lab/`: Real-World Physical Object Lab (`real_lab` — interactive 3D QM6/EAS-9 modal prediction, live Windows mic / WAV strike capture, and `--report-html=real_vs_sim.html` spectrum overlays for real drinking/wine glasses, metal bars/knives, bowls, bells, and photo-traced `--shape=profile` silhouettes).
  - `apps/capture_bridge/`: Zero-dependency Python 3 smartphone LAN companion (`server.py` + `index.html`) for 2-tap coin/card photo calipers, kitchen-scale mass estimation, lossless 48 kHz phone-mic tap recording over auto-HTTPS, and one-tap `real_lab.exe` spectrum matching.
- **[site/](site/)**: 100% offline public launch website (`site/index.html`) featuring the interactive 19-Material Card Explorer, live Canvas anisotropy strength lab, and 6 real-world engineering blueprints.
- **[paper/](paper/)**: Plain-English 100% offline interactive showcase (`showcase.html`), submission-ready arXiv / ACM TOG LaTeX manuscript (`manuscript.tex`), verified BibTeX bibliography (`references.bib`), RTX 3070 Ti & live Colab uMLIP benchmark datasets (`data/`), deterministic vector SVG figures (`figures/`), and zero-dependency Python 3 reproducibility & integrity auditor (`reproduce_all.py`).
- **[baker/](baker/)**: Deterministic FP16 QAT-STE residual MLP trainer (`train_kinetics_mlp.py`), live Colab GPU uMLIP/QHA benchmark (`colab_live_umlip.py`), Google Colab (L4/A100) Material Card Bakers (`fe_c_baker.ipynb`, `csp_alloy_baker.ipynb`, `cu_sn_baker.ipynb`), `card_pack.py` binary packer, `test_card_pack.py` unit tests, and `schema.md` defining the `ALUT`/`AMLP` ABI v1 binary layouts.
- **[cards/](cards/)**: **19** canonical `abi_version: 1` Material Cards (**17 binary `ALUT`+`AMLP`**: `fe_c`, `cu_sn_bronze`, `fe_ti`, `copper_ofhc`, `aluminium_6061`, `stainless_304`, `pla_fdm`, `petg_fdm`, `abs_fdm`, `pa_cf_fdm`, `oak_wood`, `spruce_wood`, `porcelain_industrial`, `stoneware_handmade`, `soda_lime_glass`, `nmc811_cathode`, `water`; **2 JSON-only**: `wrought_iron`, `charcoal`) plus historical commission data (`commissions/levels.txt`).
- **[scripts/build_disclosure_pdf.py](scripts/build_disclosure_pdf.py)**: Pure-stdlib offline `DEFENSIVE_DISCLOSURE.pdf` generator.

## License, Compliance & Prior Art

This repository is distributed under a **Path B Open-Core Dual-License**:

- **Open-Source Tier ([`LICENSE`](LICENSE)):** Licensed under **`AGPL-3.0-or-later`** — free for research, education, hobbyist experimentation, internal evaluation, and compatible open-source projects (with remote network-use reciprocity under AGPL §13).
- **Commercial License Tier ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)):** Available directly from the copyright holder for proprietary desktop/embedded integration, closed-source game/CAD/CAE/NDT distribution, or commercial cloud/SaaS deployment without AGPL source-disclosure obligations.
- **Third-Party Compliance ([`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)):** The C++20/Vulkan 1.3 engine, apps, and shipped Material Cards vendor **zero** third-party libraries or proprietary `.tdb` files; includes a verified Green/Yellow/Red commercial-safety matrix for offline Colab alloy baking.
- **Public Defensive Prior Art ([`DEFENSIVE_DISCLOSURE.md`](DEFENSIVE_DISCLOSURE.md) · [`DEFENSIVE_DISCLOSURE.pdf`](DEFENSIVE_DISCLOSURE.pdf)):** All core algorithms, binary schemas (`ALUT`/`AMLP`), GPU data layouts, multi-domain extensions, and multi-scale workflows are formally published as enabling defensive prior art (`CC0 1.0 / CC-BY-4.0`, with clean-room wire-format reimplementations carved out from AGPL).
