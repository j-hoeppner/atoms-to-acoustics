# Public Project Website (`site/`)

A **100% self-contained, zero-dependency, offline-ready** public launch website (`site/index.html`) for the unified atomic-to-macro 3D GPU physics, metallurgy, materials, and modal acoustics engine.

## Highlights

- **Zero External Requests:** Zero CDNs, zero external fonts, zero external scripts or images — double-click `site/index.html` anywhere and everything works offline.
- **Interactive 19-Material Card Explorer & Live Anisotropy Strength Lab:**
  - Filterable across all **19 ABI v1 Material Cards** (7 Metals, 4 FDM 3D-Printing Polymers, 2 Woods, 3 Ceramics & Glass, 1 Li-Ion NMC811 Battery Cathode, plus Water & Charcoal).
  - Live HiDPI HTML5 Canvas **Polar Strength Diagram** and **Stress–Strain / Failure Indicator** driven directly by the engine's `1.52 KB` FP16 `AMLP` directional feature `(n · e_max)²` and glass-transition / thermal softening physics (`0° → 90°` load-to-layer/grain angle + `20°C → 180°C` temperature).
- **6 Concrete Real-World Use Case Blueprints:**
  1. **3D Printing & Slicer Software Integration** (PrusaSlicer / OrcaSlicer / Bambu Studio / Cura) with inline SVG architecture diagram mapping G-code toolpaths into our 4-byte octahedral `pc2_f.y` fiber vector.
  2. **Batteries & Accus (EV / Solid-State / Fast-Charging Health)** with inline SVG chemo-mechanical pipeline diagram (`ALUT(H, x_Li)` + `AMLP` + `H = F − I` + acoustic SoH).
  3. **Woodworking, Timber Engineering & Luthiery** (`White Oak` `95 vs 6 MPa`, `Norway Spruce` soundboards).
  4. **Ceramics & Glass** (Industrial Porcelain vs. Handmade Stoneware comparison + live zero-sample Web Audio mug tap demo + kiln crack detection).
  5. **Metallurgy, Blacksmithing, Bellfounding & `.tdb`-Free Alloys** (`living_blade.exe` Triple-Bench 3D Workshop + Tier-2 `fe_ti`).
  6. **Kitchen-to-Lab Verification (`real_lab.exe`) & Education** (1 photo + kitchen scale `V = m / ρ` + laptop mic tap).
- **Path B Open-Core Governance & Patent-Blocking Prior Art:** Clear comparison of `AGPL-3.0-or-later` vs. `LICENSE-COMMERCIAL.md`, `DEFENSIVE_DISCLOSURE.md` Mechanisms 1–8, and the **Zero-Contamination Supply Chain Badge** (`THIRD_PARTY_LICENSES.md`).

## Local Preview

### Option 1 — Open Directly (No Server Needed)
Double-click `site/index.html` in your file explorer, or from the repository root run:

```powershell
start site\index.html
```

### Option 2 — Serve From Repository Root (Best for All Relative Doc & Lab Links)
Serving from the **repository root** ensures relative links to `../paper/showcase.html` and the root markdown documents resolve cleanly:

```powershell
python -m http.server 8080
# Then open http://localhost:8080/site/ in your browser
```

## Deploying as a Static Site

- **GitHub Pages / Cloudflare Pages / Netlify:** Publish the repository root (or copy `site/index.html` alongside `paper/showcase.html` and root docs if deploying a standalone static bundle so the `../paper/showcase.html` CTA and footer links remain live).
- No build step, bundler, or Node package installation is required.

## Verification Checks

Run these checks from the repository root after editing `site/index.html`:

1. **Zero external URLs:**
   ```powershell
   Select-String -Path site\index.html -Pattern "https?://"
   ```
   *(Expected: 0 matches.)*
2. **Inline JavaScript syntax check (`node --check`):** Extract the inline `<script>` block and run `node --check`.
3. **HTML tag balance & offline rendering check:** Verify balanced tags and open `site/index.html` in a browser with DevTools open (`0` console or network errors).
