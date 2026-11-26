# Research Manuscript & Reproducibility Pipeline (`paper/`)

Submission-ready LaTeX manuscript, BibTeX bibliography, and 1-command reproducibility pipeline for:

> **From Atoms to Acoustics: Real-Time 3D Thermomechanical Metallurgy via Distilled Microstructure Material Cards**  
> Target venues: **arXiv** (`cs.GR` + `cond-mat.mtrl-sci` + `cs.SD`) and **ACM Transactions on Graphics (TOG)**.

---

## Directory Layout

| Path | Purpose |
|---|---|
| `paper/manuscript.tex` | Publication-quality two-column LaTeX manuscript (`article` / `acmart`-compatible) |
| `paper/references.bib` | Verified BibTeX bibliography (29 peer-reviewed & primary-source citations) |
| `paper/reproduce_all.py` | Pure Python 3 stdlib benchmark runner, vector SVG figure generator & LaTeX/BibTeX auditor |
| `paper/data/pareto.csv` | Exact RTX 3070 Ti verified MLP overhead & Mode A vs. Mode B Pareto CSV dataset |
| `paper/figures/mlp_ablation.svg` | Vector figure: 1.52 KB FP16 residual MLP accuracy ablation vs. live GPU substep cost |
| `paper/figures/pareto_frontier.svg` | Vector figure: Mode A (3D MPM Ref) vs. Mode B (QM6/EAS-9) error--speedup Pareto frontier |
| `paper/showcase.html` | 100% offline self-contained interactive visual & Web Audio scientific story (double-click in any browser) |

---

## 1. Quick Verification & Vector Figure Generation (Zero Dependencies)

Run the deterministic self-check to regenerate `paper/data/pareto.csv` and both vector SVG figures, validate SVG XML well-formedness, and verify 100% LaTeX/BibTeX structural & citation integrity:

```powershell
python paper/reproduce_all.py --self-check
```

To regenerate figures from an existing CSV exported by `verify_pareto`:

```powershell
python paper/reproduce_all.py --from-csv paper/data/pareto.csv
```

---

## 2. Full Live GPU Reproducibility (42/42 CTest Suite + Live CSV + Demos)

From the repository root (requires CMake 3.24+, MSVC 2022 / Clang / GCC, Vulkan 1.3 SDK `glslc`, Python 3):

```powershell
# 1. Build all 10 targets and 20 Vulkan 1.3 SPIR-V shaders
cmake -S . -B build
cmake --build build --config Release

# 2. Run all 42/42 headless verification & Vulkan validation gates
ctest --test-dir build -C Release --output-on-failure

# 3. Re-export live GPU Pareto + MLP CSV, regenerate SVG figures, and capture Bench 1 & 2 stills
python paper/reproduce_all.py --run-live --with-demos
```

To retrain all 1,520 B FP16 QAT-STE `AMLP v1` payloads (`fe_c`, `cu_sn_bronze`, `fe_ti`, plus the 11 diverse cards) deterministically:

```powershell
python baker/train_kinetics_mlp.py --all --out-root cards
```

---

## 3. Compiling `manuscript.tex` to PDF

Convert the pure-stdlib vector SVGs to vector PDFs (optional; `manuscript.tex` also compiles cleanly with fallback boxes if PDFs are omitted) and compile with `pdflatex` + `bibtex`:

```powershell
# Option A: Convert SVG -> PDF with Inkscape (or rsvg-convert)
inkscape paper/figures/mlp_ablation.svg --export-filename=paper/figures/mlp_ablation.pdf
inkscape paper/figures/pareto_frontier.svg --export-filename=paper/figures/pareto_frontier.pdf

# Option B: Compile LaTeX + BibTeX
cd paper
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

For **ACM TOG** submission, switch line 4 of `paper/manuscript.tex` from `\documentclass[10pt,twocolumn]{article}` to `\documentclass[acmtog]{acmart}` and replace `\bibliographystyle{plainnat}` with `\bibliographystyle{ACM-Reference-Format}`.

---

## 4. Submitting to arXiv (`cs.GR` + `cond-mat.mtrl-sci` + `cs.SD`)

1. Convert both SVG figures to vector PDF (`paper/figures/mlp_ablation.pdf` and `paper/figures/pareto_frontier.pdf`) and run `pdflatex` + `bibtex` locally to produce `paper/manuscript.bbl`.
2. Create a clean tarball containing:
   - `manuscript.tex`
   - `manuscript.bbl` (arXiv prefers `.bbl` alongside or instead of `.bib`)
   - `references.bib`
   - `figures/mlp_ablation.pdf`
   - `figures/pareto_frontier.pdf`
3. Upload to [arXiv.org](https://arxiv.org/submit), selecting:
   - **Primary category:** `cs.GR` (Graphics)
   - **Cross-lists:** `cond-mat.mtrl-sci` (Materials Science), `cs.SD` (Sound)
4. Verify the compiled arXiv PDF preview and ensure all equations, tables, and vector figures render crisply.

---

## 5. Recording the 60-Second Interactive Showcase Video (with Live Audio)

Capture a single unedited 1080p / 60 FPS screen + desktop-audio recording (e.g., via OBS Studio at 48 kHz stereo PCM/AAC) running `build\Release\living_blade.exe`:

| Timestamp | Bench | Actions & Audio Cues |
|---:|---|---|
| `0:00–0:08` | **Bench 1 (`F1`)** | Heat billet in hearth (`H`) to glowing orange austenite; strike (`Space`) to hear soft, damped annealed thud. |
| `0:08–0:20` | **Bench 1 (`F1`)** | Move to anvil (`A`) and strike 4 hot 3D forging hammer blows (`F`); toggle `Tab` loupes to show DRX grain refinement (`55.2 → 8.9 µm`) & elongated forging fibers. |
| `0:20–0:32` | **Bench 1 (`F1`)** | Apply spine clay (`P`), plunge into water quench (`Q`) to hear Leidenfrost steam hiss & watch martensite hamon + positive `+3.15 mm` *sori* form; temper (`T`) to straw-gold oxide tint; strike (`Space`) to hear bright, long-sustaining quenched ring (`5.36×` longer $T_{60}$). |
| `0:32–0:44` | **Bench 2 (`F2`)** | Switch to 3D Bell Pit (*Gloriosa, 1497 Erfurt*); punch 4 vertical 3D *Luftpfeifen* vents (`V`, porosity `15.6% → 0.8%`) and pour molten Cu–20Sn bronze (`G`). |
| `0:44–0:54` | **Bench 2 (`F2`)** | Lift cope (`U`), activate 3D cutaway (`C`), and strike intact bell (`Space`) to hear pure Perrin 5-partial ring (`0.35 ct` split). |
| `0:54–1:00` | **Bench 2 (`F2`)** | Toggle localized soundbow crack (`K`), inspect glowing fissure & Cu–Sn dendrite loupe, and strike (`Space`) to hear unmistakable `22 Hz` split-doublet beating (`140 ct` Hum split). |
