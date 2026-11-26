# Who This Engine Is For — Practical 5-Minute Recipes

> **"What can I actually do with this, and how do I start in 5 minutes?"**  
> Plain-English workflows and copy-paste PowerShell/Python recipes for every audience — from clicking open an offline demo in 2 minutes to testing real kitchenware next to a laptop mic, forging & casting bells to 1:1 printable templates, baking new alloys in Google Colab, running acoustic NDT crack checks, embedding the Vulkan 1.3 engine, or teaching a university lab.

---

## Which Tool Do I Open?

| Goal | Open / Run | Build Required? | Time to First Result |
| :--- | :--- | :--- | :--- |
| **Browse all 19 Material Cards, live anisotropy lab & 6 engineering blueprints** | Double-click [`site/index.html`](site/index.html) | **No** (100% offline HTML) | **2 min** |
| **See & hear what the engine does** (interactive visuals + A/B Web Audio) | Double-click [`paper/showcase.html`](paper/showcase.html) | **No** (100% offline HTML) | **2 min** |
| **Capture real glasses/mugs/knives with your smartphone camera & phone mic** (2-tap coin caliper + 48 kHz WAV) | `python apps/capture_bridge/server.py` | Optional (`real_lab.exe` for instant 3D FEM match) | **3 min** |
| **Tap a real glass, knife, ruler, bowl, or bell next to your PC mic** and compare its real ring to 3D physics | `build\Release\real_lab.exe` | Yes (1-command CMake) | **5 min** |
| **Forge a katana/blade, sculpt a 3D bell mould, pour molten metal, export 1:1 STL/SVG, or live-check real metal** | `build\Release\living_blade.exe` | Yes (Vulkan 1.3 GPU) | **5 min** |
| **Bake a new alloy Material Card** (`ALUT` + 1.52 KB FP16 `AMLP`) from CALPHAD or `.tdb`-free atomistics | [`baker/fe_c_baker.ipynb`](baker/fe_c_baker.ipynb), [`baker/cu_sn_baker.ipynb`](baker/cu_sn_baker.ipynb), [`baker/csp_alloy_baker.ipynb`](baker/csp_alloy_baker.ipynb), or [`baker/colab_live_umlip.py`](baker/colab_live_umlip.py) | No (Colab GPU) + `verify.exe` locally | **10–20 min** |
| **Inspect physical parts for pitch drift, damping ($Q^{-1}$) anomalies, or hidden cracks** | `build\Release\real_lab.exe --wav=...` or `engine/src/physical_bridge.cpp` | Yes | **5 min** |
| **Study or embed the 3D GPU MPM, QM6 FEM, GPU Surface Nets, or lock-free modal audio engine** | [`engine/`](engine/) + [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md) | Yes | **10 min** |
| **Run classroom demos or verify all 42/42 physics & paper checks** | `ctest --test-dir build -C Release --output-on-failure` + `paper/reproduce_all.py` | Yes | **3 min** |

### One-Time Build (Only Needed Once for Native Tools)

Skip this if you only want [`site/index.html`](site/index.html), [`paper/showcase.html`](paper/showcase.html), or the Google Colab notebooks. Requires CMake 3.24+, a C++20 compiler (MSVC 2022 / Clang / GCC), and the Vulkan 1.3 SDK (`glslc`):

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

That single build compiles all 10 native targets and 20 Vulkan 1.3 SPIR-V shaders, and `ctest` verifies all **42/42** automated physics, material-card, acoustic, meshing, fabrication, capture-companion, and paper gates.

---

## 1. Anyone Curious / First-Time Visitor (2 Minutes — No Build Needed)

You do **not** need a compiler, Python, or a Vulkan GPU to experience the core science, 19 Material Cards, and sound of the engine.

1. Double-click **[`site/index.html`](site/index.html)** (100% offline, zero external requests) to explore the **19-Material Card Explorer** (metals, FDM 3D-printing polymers, orthotropic woods, ceramics & glass, and Li-ion NMC811 cathode), drag the angle & temperature sliders in the **Live Canvas Anisotropy Strength Lab**, and inspect 6 real-world engineering blueprints.
2. Double-click **[`paper/showcase.html`](paper/showcase.html)** (works in any modern browser, **100% offline**, zero external CDNs or installs) and click through the interactive sections:
   - **12-Order Atomic-to-Macro Zoom:** Trace how angstrom-scale interatomic forces distill into a 1.52 KB GPU neural kernel and full 3D macro acoustics.
   - **Live A/B Web Audio Comparisons:** Listen side-by-side to an **intact vs. cracked bronze bell** (hear the acoustic beating from doublet splitting), **cold vs. incandescent-hot anvil forging**, and **annealed vs. quenched steel blade timbre**.
   - **Taylor Impact & Mode A vs. Mode B Pareto Frontier:** Explore how the engine trades sub-millisecond interactivity against full-3D explicit reference physics.
   - **6-Silo Architecture Map:** Click through each layer from atomistics to real-world fabrication.

---

## 2. Everyday Makers, Glass/Ceramic/Metal Testers & Hobbyists (5 Minutes)

Pick up a drinking glass, wine glass, stainless kitchen knife, steel ruler, mixing bowl, ceramic mug, or hand bell sitting on your desk — and test whether first-principles 3D finite-element physics (`QM6/EAS-9`) predicts its exact musical pitch before you even tap it.

### Fastest Workflow: Smartphone Photo + 2-Tap Caliper + Phone Mic (`apps/capture_bridge/server.py`)

Use your smartphone over home Wi-Fi as a touch-friendly camera caliper and 48 kHz tap-audio recorder (zero `pip install` needed — pure Python 3 stdlib; see [`apps/capture_bridge/README.md`](apps/capture_bridge/README.md)):

```powershell
python apps/capture_bridge/server.py
```

1. Open the printed `https://<PC-LAN-IP>:8765` URL on your phone (auto-HTTPS unlocks raw 48 kHz WebAudio phone-mic capture in iOS Safari and Android Chrome; accept the local self-signed cert once).
2. **Photo + 2-Tap Caliper:** Set a **2 € coin (25.75 mm)**, **1 € coin (23.25 mm)**, or **credit card (85.60 mm)** next to your object, take a photo, tap 2 edges of the reference (`Set Scale`), and tap 2 points on your object to auto-fill dimensions in millimeters.
3. **Kitchen-Scale Thickness + Phone Mic Tap:** Enter optional kitchen-scale weight in grams ($V = m/\rho$), tap **Record on Phone Mic (2.5s · 48 kHz WAV)** to record your object's ring during the 3-2-1 countdown, and press **Save & Run 3D QM6 Match** to invoke `real_lab.exe` and view the interactive spectrum report right on your phone.

### Quick Guided Mode (Recommended First Run)

```powershell
build\Release\real_lab.exe
```

Follow the 3 prompts (shape → material → dimensions in millimeters). `real_lab.exe` immediately solves the 3D eigenmodes, plays the predicted strike sound through your speakers, and lets you press **`[M]`** to tap your real object next to your laptop microphone. It saves `last_capture.wav` and generates an interactive **`real_vs_sim.html`** spectrum overlay (with live A/B Web Audio playback in your browser).

### One-Line CLI Examples

```powershell
# Drinking glass (75 mm rim diameter, 100 mm tall, 2.2 mm wall) + live mic + HTML overlay
build\Release\real_lab.exe --shape=glass --material=glass --d=75 --h=100 --t=2.2 --mic --report-html=real_vs_sim.html

# Steel ruler or kitchen knife blade (200 x 25 x 2.0 mm)
build\Release\real_lab.exe --shape=bar --material=stainless --l=200 --w=25 --t=2.0 --play --mic --report-html=knife_vs_sim.html

# Tibetan singing bowl or curved kitchen bowl
build\Release\real_lab.exe --shape=bowl --material=bronze --r=75 --h=50 --t=3.4 --bowl-style=cylindrical --play

# Compare a pre-recorded 16-bit PCM WAV file instead of a live mic
build\Release\real_lab.exe --shape=glass --d=75 --h=100 --t=2.5 --wav=my_glass_tap.wav --report-html=real_vs_sim.html
```

### The Photo + Kitchen-Scale Mass Trick (No Calipers Needed!)

Wall thickness $t$ is the hardest number to measure on a drinking glass or wine glass, yet pitch scales almost linearly with $t$. You can get $t$ to ~0.1 mm accuracy using a **normal kitchen scale** and a **phone photo**:

1. **Measure outer geometry with a ruler (or a side-on photo next to a ruler):** Record rim diameter $D$ and height $H$ (plus approximate base thickness $t_b$, usually 5–10 mm on a tumbler).
2. **Weigh the empty object on a kitchen scale:** Record mass $m$ in grams. Because solid volume is $V = m / \rho$ (e.g., soda-lime glass $\rho \approx 2.50\text{ g/cm}^3$, lead/barium crystal $\approx 3.10\text{ g/cm}^3$, stainless steel $\approx 7.90\text{ g/cm}^3$, ceramic $\approx 2.40\text{ g/cm}^3$), your effective wall thickness is:
   $$t \approx \frac{m/\rho - \frac{\pi}{4} D^2 t_b}{\pi D (H - t_b)}$$
3. **Even faster:** Run `real_lab.exe` once with a guess for `--t`. It prints the **3D FEM predicted mass in grams** right in the terminal — just nudge `--t` up or down until the predicted FEM mass matches your kitchen scale to within 1–2 grams!

### Curved Wine Glasses, Goblets & Flared Shapes (`--shape=profile`)

For any curved axisymmetric vessel, take a straight-on side photo next to a ruler, read 4–6 `(height z, outer radius r, wall thickness t)` stations in millimeters from bottom to rim, and pass `--shape=profile`:

```powershell
build\Release\real_lab.exe --shape=profile --material=crystal `
  --profile=0:24:5.0,25:38:2.2,65:41:2.0,105:35:1.8 --tb=5.0 `
  --play --mic --report-html=wine_glass_vs_sim.html
```

---

## 3. Blacksmiths, Bladesmiths, Bellfounders & Traditional Craftspeople

Launch the **Triple-Bench 3D Workshop** (`living_blade.exe`) to test heat-treatment recipes, sculpt bell ribs before cutting wood or packing loam, export 1:1 shop templates and 3D-printable casting patterns, and acoustically inspect your finished physical metalwork:

```powershell
build\Release\living_blade.exe
```

### Bench 1 (`F1`) — The Living Blade & 3D Forging Hammer
- **Forge & refine grain:** Press `H` (hearth) to heat the billet, `A` (anvil) to position it with animated tongs, rotate (`0°` flat / `20°` bevel / `90°` edge-up), and strike with `F` to trigger dynamic recrystallization (DRX), forging-fiber alignment, and real 3D QM6-simulated **142 kg London-pattern anvil + 1.5 kg hammer + oak stump** acoustics.
- **Clay-coat & differential quench:** Use `B` / `P` (clay brush / spine preset, `M` mirror) to insulate the spine, then `Q` (`W` water / `O` oil) to watch real martensitic expansion drive upward **sori** curvature — and hear Leidenfrost steam hiss or brittle crack *pings* if thermal stress exceeds fracture toughness.
- **Temper & ring-test:** Press `T` for temper embers, `Space` (or click the blade) to hear the live 3D modal ring change between annealed pearlite and quenched martensite, and `Tab` to inspect the 100 µm metallograph and 5 nm crystal lattice loupes.

### Bench 2 (`F2`) — The 3D Bell Pit & Strickle-Board Mould Designer
- **Sculpt the bell profile:** Drag the **5-handle 2D strickle-board editor** in real time to tune the Hum, Prime, Tierce, Quint, and Nominal partials, or cycle all 18 historical commissions + Free Pit with `N` / `P`.
- **Cast in bronze:** Adjust Cu–Sn tin content with `-` / `+` (from ductile `10% Sn` gunmetal to resonant `20% Sn` bell bronze to crack-prone `25% Sn` Liberty Bell bronze), punch 3D ***Luftpfeifen* gas vents** with `V`, pour molten bronze with `G`, lift the loam cope with `U`, toggle a 3D casting crack with `K`, and strike with `Space` to hear Perrin (1983) 3D modal acoustics.

### Bench 3 (`F3`) — Live Zero-Copy Surface Nets Crucible
- Switch live GPU alloys (`1` / `2` / `3` or `A`) across `cards/fe_c`, `cards/cu_sn_bronze`, and `.tdb`-free `cards/fe_ti` (with `AMLP 1.52 KB FP16 ACTIVE`), pour (`G`), quench (`Q`), fracture into watertight split pieces (`K`), and click or press `Space` to hear arbitrary-shape 3D modal audio.

### Digital-to-Physical Shop Export (`[X]`) & Real Metal Acoustic Check (`[R]`)
- **Export real shop patterns:** On any bench, press **`X`** to write millimeter-scaled, watertight binary **`.stl`** meshes (ready for slicing & 3D-printing casting patterns or lost-PLA burnout) and **1:1 true-millimeter printable `.svg` templates** (blade profile + clay line, or full bell strickle board with shrinkage notes and bore/vent markers) into `exports/`.
- **Check your finished physical metal:** Press **`R`** inside `living_blade.exe` for a live 2.0 s microphone tap comparison against the active bench's 3D QM6 modes — or match a recorded WAV from your shop floor directly from the command line:

```powershell
build\Release\living_blade.exe --match-wav=my_cast_bell.wav --bench=bell
build\Release\living_blade.exe --match-wav=my_quenched_blade.wav --bench=blade
```

---

## 4. Materials Scientists, Metallurgists & Computational Chemists

Every alloy in the engine is decoupled from C++/GLSL via a versioned, self-contained **Material Card ABI v1** (`cards/<alloy>/`) consisting of `card.json`, a hardware-sampled `RGBA16F` dual-axis $H \leftrightarrow T$ lookup table (`thermo_lut.bin`, magic `ALUT`), a **1,520-byte (1.52 KB) FP16 shared-memory residual Neural-ODE** (`kinetics_mlp.bin`, magic `AMLP`), and `validation_ref.json`.

### Option A — Bake a New Alloy in Google Colab (L4 / A100 GPU)

Upload one of the self-contained notebooks in `baker/` to [Google Colab](https://colab.research.google.com/) (**File → Upload notebook**, select GPU runtime) and run all cells:

| Notebook | Pipeline Tier | Best For |
| :--- | :--- | :--- |
| [`baker/fe_c_baker.ipynb`](baker/fe_c_baker.ipynb) | **Tier 1** (Open CALPHAD `pycalphad` + conservative uMLIP) | Carbon & low-alloy steels (`0–1.5 wt% C`), magnetic IHJ $G_{\text{mag}}(T)$, Bain eigenstrain, CCT kinetics |
| [`baker/cu_sn_baker.ipynb`](baker/cu_sn_baker.ipynb) | **Tier 1** (Open CALPHAD + Scheil coring + uMLIP) | Cu–Sn bronzes (`0–28 wt% Sn`), ductile $\alpha$ → brittle $\delta$-$\text{Cu}_{41}\text{Sn}_{11}$ transition, acoustics |
| [`baker/csp_alloy_baker.ipynb`](baker/csp_alloy_baker.ipynb) | **Tier 2** (**`.tdb`-free** CSP + `Orb-v3` / `MACE-MPA-0` + `Phonopy-QHA` + `icet` SQS/CE + SGTE unary liquid anchors) | Arbitrary binary/ternary alloys lacking public `.tdb` files (default example: `fe_ti` B2 FeTi + C14 $\text{Fe}_2\text{Ti}$ Laves) |

*(See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) before selecting uMLIP checkpoints or `.tdb` files if you plan to ship commercial Material Cards.)*

### Option B — Retrain Local FP16 QAT-STE Kinetics MLPs (`1,520 B`)

To regenerate the 1.52 KB FP16 quantization-aware straight-through (QAT-STE) `kinetics_mlp.bin` payloads locally (runs in seconds on pure Python 3 + optional NumPy):

```powershell
python baker/train_kinetics_mlp.py --all --out-root cards
```

### Validate Your Card & Run 3D Thermo-Mechanical + Acoustic Benchmarks

Drop your downloaded card folder into `cards/<alloy>/`, then run the strict physical bounds, monotonicity, and solver gates:

```powershell
# 1. Validate card schema, ALUT monotonicity/partition-of-unity, and AMLP FP16 integrity
build\Release\verify.exe --card cards/fe_ti

# 2. Run 3D GPU continuum physics benchmarks (wave, plate, plate-al, jet, taylor, stefan, jominy, mlp)
build\Release\verify.exe --test=jominy
build\Release\verify.exe --test=taylor
build\Release\verify.exe --test=stefan

# 3. Run 3D QM6/EAS-9 modal FEM, stiff mixed elastoplasticity, and GPU FP16 MLP ablation suites
build\Release\verify_fem.exe
build\Release\verify_mixed.exe --validate
build\Release\verify_pareto.exe --validate
```

---

## 5. Industrial Quality Assurance & Non-Destructive Testing (NDT) Engineers

Impulse-excitation acoustic resonance testing (ART) is one of the fastest non-destructive ways to catch hidden cracks, porosity, alloy drift, or bad heat-treatment in castings, machined bars, turbine/industrial blades, glass vessels, and ceramic components — without proprietary NDT software or expensive shaker rigs.

Both **`real_lab.exe`** and the underlying C++ library **`engine/src/physical_bridge.cpp`** compare a real tapped part against its 3D QM6/EAS-9 finite-element blueprint and report:

- **Pitch Drift (cents / %):** Flags wall-thickness error, elastic-modulus ($E/\rho$) drift, or wrong alloy/temper.
- **Internal Damping Anomaly ($Q^{-1}$):** Measures per-mode ring-down decay rate from the strike tail to spot micro-cracking, high porosity, or poor metallurgical bonding.
- **Hidden Crack Detection (Doublet Splitting):** In axisymmetric or symmetric parts, an internal fissure breaks symmetry and splits degenerate eigenmodes into an audible beating doublet. The matcher resolves doublet splits down to **`< 0.1 ct`** — verified in CI under **`-45 dB` room noise** (`0.071 ct` / `0.1%` $Q^{-1}$ recovery on intact parts and `0.015 ct` accuracy on blind `140.8 ct` crack detection via `verify_physical.exe`).

### Fast QA / Batch WAV Inspection Workflow

```powershell
# Verify the acoustic matcher & crack detector against calibrated synthetic ground truth first
build\Release\verify_physical.exe --validate

# Inspect a recorded production part WAV against its nominal 3D geometry and save an HTML audit report
build\Release\real_lab.exe --shape=bell --material=bronze --d=300 --h=240 --t=20 `
  --wav=part_serial_042.wav --report-html=qa_part_042.html

# Inspect a custom axisymmetric casting/vessel profile from a shop-floor WAV
build\Release\real_lab.exe --shape=profile --material=stainless `
  --profile=0:40:6.0,50:42:3.5,120:42:3.5 --tb=6.0 `
  --wav=vessel_lot_17.wav --report-html=qa_vessel_17.html
```

To embed the acoustic matcher or STL/SVG bridge directly inside an automated factory test stand or C++ QA service, link against `engine_core` and call `analyzeStrikeAudio()` + `compareRecordedToFemModes()` in [`engine/include/engine/physical_bridge.h`](engine/include/engine/physical_bridge.h) (see licensing options below).

---

## 6. Graphics, Game, Audio & Physics Engine Developers

The entire C++20 / Vulkan 1.3 core in [`engine/`](engine/) has **zero vendored third-party libraries** — every data structure, shader, solver, mesher, and audio DSP kernel is cleanly readable and ready to study or embed:

| Subsystem | Key Files | Highlights |
| :--- | :--- | :--- |
| **Locked 3D Particle & Grid ABI** | [`engine/include/engine/sim_shared.h`](engine/include/engine/sim_shared.h) | Locked **`136 B`** 3D `ParticleSoA` (fixed-point 11b cell + 21b sub-cell position, FP32 $H = F - I$ finite strain, packed `8×FP16` microstructure state, octahedral fiber texture). |
| **Sparse-Brick Vulkan 1.3 MPM** | [`engine/shaders/g2p2g.comp`](engine/shaders/g2p2g.comp), [`engine/src/sim.cpp`](engine/src/sim.cpp) | **`4×4×4`** sparse-brick allocator + **`7×7×7` SMEM halo** fused G2P2G + cooperative **`1.52 KB` FP16 SMEM MLP (`AMLP`)** with unconditionally stable exact exponential integrator. |
| **Mach-Adaptive & Stiff Mixed Solvers** | [`engine/shaders/project_3d.comp`](engine/shaders/project_3d.comp), [`engine/src/mixed_mpm.cpp`](engine/src/mixed_mpm.cpp) | Sparse-brick incompressible pressure projection + Daviet-2026-inspired 210 GPa mixed stiff elastoplasticity (`10×–50×` explicit CFL) with 2-way 6-DOF rigid striker rebound. |
| **Zero-Copy GPU Surface Nets** | [`engine/shaders/surface_nets.comp`](engine/shaders/surface_nets.comp), [`engine/src/surface_nets.cpp`](engine/src/surface_nets.cpp) | Per-body watertight isosurface extraction with damage/crack fissure carving and direct `vkCmdDrawIndexedIndirect` rendering (zero CPU readback on the render loop). |
| **3D QM6/EAS-9 Modal & Quasistatic FEM** | [`engine/include/engine/fem_3d.h`](engine/include/engine/fem_3d.h), [`engine/src/fem_3d.cpp`](engine/src/fem_3d.cpp) | Locking-free 8-node incompatible-mode solid hex elements + FP64 sparse $LDL^T$ shift-invert eigensolver for accurate thin-shell bells, blades, glasses, and quench sori. |
| **Lock-Free 3D Modal Audio Engine** | [`engine/include/engine/audio.h`](engine/include/engine/audio.h), [`engine/src/audio.cpp`](engine/src/audio.cpp) | Zero-alloc SPSC command ring driving **64 exact complex-phasor resonators**, finite-duration mallet impulse, Hertzian metallic contact transient, mill-scale crackle, Leidenfrost steam hiss, and crack pings. |

### Licensing Guidance for Developers (Path B Open-Core Dual-License)

This repository uses a clean **Path B Dual-License** (with zero upstream copyleft or non-commercial dependencies in the core engine — see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)):

- **Free / Open-Source (`AGPL-3.0-or-later`, see [`LICENSE`](LICENSE)):** Use, modify, study, and ship freely in open-source projects, academic research, personal/internal evaluation, and non-distributed tools. If you distribute a modified/combined work or expose a modified version to external users over a network/SaaS API (AGPL §13), you must share the complete Corresponding Source under AGPL-3.0.
- **Commercial License (see [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)):** Want to embed `engine/`, the `ALUT`/`AMLP` runtime, QM6 FEM, GPU Surface Nets, or `ModalAudioEngine` inside a closed-source game, commercial CAD/CAE suite, VFX tool, embedded NDT instrument, or proprietary cloud SaaS without AGPL source-disclosure obligations? Obtain a direct commercial license from the copyright holder.
- **Public Prior Art ([`DEFENSIVE_DISCLOSURE.md`](DEFENSIVE_DISCLOSURE.md)):** All core algorithms and binary formats are formally disclosed as public defensive prior art.

---

## 7. Teachers, Professors & Students (Physics, Materials, Acoustics, Computer Graphics)

Every benchmark in this repo runs deterministically on a standard laptop or lab workstation, making it ideal for lectures, lab assignments, and reproducible research coursework:

### 5 Ready-to-Run Classroom & Lab Demos

1. **Zero-Setup Lecture Demo (Acoustics & Metallurgy):** Open [`paper/showcase.html`](paper/showcase.html) on the lecture projector and toggle **Intact vs. Cracked Bell** (doublet mode splitting & beating) and **Cold vs. Hot Anvil Forging** (temperature-dependent modulus softening + coupled 4-body acoustics).
2. **Hands-On Acoustics Lab — Real Glass vs. 3D FEM:** Have students measure a real drinking glass or ruler with a ruler and kitchen scale, predict its fundamental frequency $f(2,0)$ and overtones with `real_lab.exe`, tap it next to a laptop mic, and hand in the generated `real_vs_sim.html` spectrum overlay:
   ```powershell
   build\Release\real_lab.exe --shape=glass --d=75 --h=100 --t=2.5 --mic --report-html=lab_report.html
   ```
3. **High-Strain-Rate Plasticity — Taylor Impact Cylinder Validation:** Run the classic 3D OFHC copper Taylor anvil impact gate directly from the CLI:
   ```powershell
   build\Release\verify.exe --test=taylor
   ```
4. **Heat Transfer & Phase Change — Stefan Solidification & Jominy End-Quench:** Demonstrate analytical Stefan front tracking and steel hardenability (martensite vs. pearlite cooling-rate curves):
   ```powershell
   build\Release\verify.exe --test=stefan
   build\Release\verify.exe --test=jominy
   ```
5. **1-Command Full Reproducibility & Manuscript Figures:** Verify all **42/42** automated CTest checks and deterministically regenerate + audit the paper's vector SVG figures and LaTeX/BibTeX integrity:
   ```powershell
   ctest --test-dir build -C Release --output-on-failure
   python paper/reproduce_all.py --self-check
   ```
   *(To re-measure fresh GPU timings on your own lab GPU and regenerate the figures from live hardware, run `python paper/reproduce_all.py --run-live`.)*

---

## Next Steps

- **Build & architecture overview:** [`README.md`](README.md)
- **Upstream license & commercial-use audit (especially before baking commercial alloy cards):** [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
- **Open-source (`AGPL-3.0-or-later`) & commercial licensing terms:** [`LICENSE`](LICENSE) · [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)
- **Public technical prior-art disclosure:** [`DEFENSIVE_DISCLOSURE.md`](DEFENSIVE_DISCLOSURE.md)
