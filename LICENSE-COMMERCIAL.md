# Dual-Licensing Policy & Commercial License Terms

**Copyright (C) 2026 Jonas Höppner. All rights reserved.**  
**Contact:** contact@jonashoeppner.com

This repository is distributed under a **dual-licensing model** designed to keep the scientific 3D multi-domain matter engine, Material Card ABI, and verification suite permanently open for research, education, and open-source collaboration, while enabling proprietary industrial, enterprise, and SaaS integration through a direct commercial license.

---

## 1. Open-Source License Tier (`AGPL-3.0-or-later`)

Unless you have entered into a separate written commercial license agreement with **Jonas Höppner**, all source code, Vulkan compute/graphics shaders, Material Card schemas (`ALUT`/`AMLP`), offline baker pipelines, verification harnesses, and canonical material cards in this repository are licensed under the **GNU Affero General Public License, version 3 or (at your option) any later version** (`SPDX-License-Identifier: AGPL-3.0-or-later`). See the full verbatim license text in [`LICENSE`](LICENSE).

### Who can use the AGPL-3.0 tier for free?

- **Academic researchers & universities** reproducing benchmarks, publishing papers, or extending the physics/materials pipeline.
- **Students, educators, independent makers, and hobbyists** studying computational metallurgy, GPU MPM, QM6/EAS-9 FEM, or modal acoustics.
- **Open-source projects** that distribute their combined or derivative works under compatible AGPL-3.0 terms.
- **Internal private evaluation** (running and modifying the software privately without conveying copies or offering network interaction to third-party users).

### Key Reciprocity & Patent Protections in AGPL-3.0

1. **Strong Copyleft Distribution (AGPL §4–§6):** Any conveyed copy, modified version, or combined work based on this repository must be licensed as a whole under AGPL-3.0 with complete Corresponding Source.
2. **Remote Network-Use Reciprocity (AGPL §13):** If you modify this software and allow third-party users to interact with it remotely over a computer network (including cloud APIs, web apps, SaaS engineering platforms, or hosted material-baking services), you **must** prominently offer all such network users an opportunity to receive the complete Corresponding Source of your modified version at no charge.
3. **Express Patent Grant & Defensive Retaliation (AGPL §8, §10, §11):** Every contributor grants downstream recipients a worldwide, royalty-free license under their essential patent claims covering their contributor version (§11). Recipients may not initiate patent infringement litigation alleging that the Program infringes a patent claim (§10), and non-compliance automatically terminates license rights including patent grants (§8).

---

## 2. Commercial License Tier (Proprietary / Closed-Source / SaaS)

If your organization wishes to use this software in a way that is incompatible with `AGPL-3.0-or-later`, you may obtain a **Commercial License** directly from the copyright holder:

- **Proprietary Desktop / Embedded Distribution:** Integrate the engine (`engine/`), Material Card runtime (`ALUT`/`AMLP`), QM6/EAS-9 FEM solver, GPU Surface Nets mesher, or modal audio synthesizer into closed-source commercial CAD/CAE, simulation, VFX, digital-twin, or game software without disclosing your proprietary source code.
- **Commercial Cloud / SaaS Deployment:** Host modified versions of the physics engine or Material Card Compiler as a closed-source cloud service or API without triggering AGPL §13 source-disclosure obligations.
- **Custom Engineering & Material Card Baking:** Optional enterprise support, custom alloy calibration, priority bug fixes, or bespoke solver extensions.

### Requesting a Commercial License

To inquire about commercial licensing, OEM redistribution, or enterprise SaaS terms, contact:

- **Licensor / Copyright Holder:** Jonas Höppner
- **Licensing Inquiries:** contact@jonashoeppner.com
- **Please include:** Organization name, intended deployment model (desktop/embedded/SaaS/game), target components, and approximate seat or user scale.

No third party is authorized to grant commercial exceptions or sublicenses to this codebase without written authorization from Jonas Höppner.

---

## 3. Separate Notice for *The Things We Temper* (Not Included in This Public Repository)

The scientific engine core (`engine/`), Material Card ABI v1 (`baker/schema.md`, `ALUT`/`AMLP`), offline bakers (`baker/`), canonical material cards (`cards/`), headless verification suites (`apps/verify*`), real-object lab & smartphone capture companion (`apps/real_object_lab/`, `apps/capture_bridge/`), offline project website (`site/`), and research manuscript/reproducibility assets (`paper/`) remain open under **`AGPL-3.0-or-later`**.

***The Things We Temper*** is a **separate proprietary creative work not included in this public repository**. Its original narrative writing, visual artwork, audio recordings, world-building assets, design lore, trademarks, and standalone commercial game builds are separate creative works; Jonas Höppner reserves all rights to develop and distribute commercial releases, art packs, narrative content, and platform-store builds (e.g., Steam, console, or mobile distributions) of *The Things We Temper* separately under proprietary commercial terms, without restricting the open `AGPL-3.0-or-later` availability of the underlying scientific engine and Material Card ABI published here.

---

## 4. Contributions & Dual-Licensing Integrity

To preserve the copyright holder's ability to offer both the `AGPL-3.0-or-later` open-source tier and the Commercial License tier cleanly, external pull requests may require a lightweight Contributor License Agreement (CLA) granting Jonas Höppner copyright assignment or a broad sublicensable license. Until a formal CLA process is published, submitting a patch does not transfer commercial sublicensing rights unless explicitly agreed in writing.

---

## 5. Defensive Prior-Art Notice & Clean-Room Wire-Format Carve-Out

All core algorithms, binary schemas (`ALUT`/`AMLP`), GPU data layouts, solver couplings, multi-domain constitutive extensions, and multi-scale visualization mechanisms disclosed in [`DEFENSIVE_DISCLOSURE.md`](DEFENSIVE_DISCLOSURE.md) and its compiled companion [`DEFENSIVE_DISCLOSURE.pdf`](DEFENSIVE_DISCLOSURE.pdf) are **dedicated as public enabling prior art and waived under `CC0 1.0 Universal` / `CC-BY-4.0` to the fullest extent permitted by law** (including under EU and German statutory copyright frameworks). Anyone is free to reference, mirror, and quote `DEFENSIVE_DISCLOSURE.md` / `DEFENSIVE_DISCLOSURE.pdf` as prior art under 35 U.S.C. § 102, EPC Art. 54, and PCT Rule 33, and **independent clean-room reimplementations of the `ALUT`/`AMLP` binary wire format and disclosed methods are free of patent and `AGPL-3.0-or-later` restrictions**. Copyright and license compliance for the **reference source code, shipped canonical Material Cards (`cards/`), and `baker/schema.md` prose** in this repository remains dual-licensed under [`LICENSE`](LICENSE) (`AGPL-3.0-or-later`) or a separate written commercial license from Jonas Höppner.
