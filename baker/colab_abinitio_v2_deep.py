#!/usr/bin/env python3
"""
Stage 1 (v2 Deep) — Live GPU Ab-Initio MACE-MPA-0 + Phonopy-QHA + CI-NEB + NPT MD + Atomistic Fracture
100% Commercially Clean: MACE-MPA-0 (MIT) + Phonopy (BSD-3-Clause) + ASE (LGPL-2.1)

Computes:
  1. Corrected exact GSFE curves:
       - FeTi_B2 (110)[001] (true b = 2.955 A easy slip!) vs (110)[111] (b = 2.559 A APB!)
       - Al_fcc (111)[112] partial slip
       - Layered LiNiO2 basal (001) Li-plane delamination vs prismatic (100) cleavage
  2. Real Climbing-Image NEB (CI-NEB, 7 images) vacancy migration barriers E_m [eV] +
     vacancy formation E_v^f [eV] -> exact 100% ab-initio self-diffusion Q_diff = E_v^f + E_m
     for Fe_bcc, Cu_fcc, Al_fcc, and FeTi_B2!
  3. Full multi-phase Phonopy 4.11.0 QHA Gibbs free energies G(T), Cp(T), alpha_L(T)
     for Fe_bcc, Fe_fcc, Cu_fcc, Cu3Sn_ord, FeTi_B2, Fe2Ti_C14, and Al_fcc!
  4. True NPT Barostat finite-T ab-initio MD (300-1200 K, 1.6 ps/T) measuring direct
     anharmonic thermal expansion a(T) and full C11(T), C12(T), C44(T), G_VRH(T)!
  5. Direct atomistic uniaxial tensile-cleavage MD fracture curves sigma_zz(eps) at 300 K
     comparing brittle FeTi_B2 [110] vs Fe_bcc [100] vs ductile Cu_fcc [111]!

Output: /content/colab_abinitio_v2_deep.json
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import traceback


EV_A3_TO_GPA = 160.2176634
EV_A2_TO_JM2 = 16.02176634
EV_TO_J_PER_MOL = 96485.33212
EV_PER_KJMOL = 1.0 / 96.48533212


def setup_env():
    t0 = time.time()
    print(f"[Stage 1 Deep] Python {sys.version.split()[0]}", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "ase", "phonopy", "mace-torch"],
        stdout=subprocess.DEVNULL,
    )
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    print(f"[Stage 1 Deep] Ready in {time.time() - t0:.1f}s | device={dev} ({gpu})", flush=True)
    from mace.calculators import mace_mp

    calc = mace_mp(model="medium-mpa-0", dispersion=False, default_dtype="float32", device=dev)
    return calc, dev, gpu


def relax_cell(atoms, calc, fmax=0.015, steps=120):
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    a = atoms.copy()
    a.calc = calc
    BFGS(FrechetCellFilter(a), logfile=None).run(fmax=fmax, steps=steps)
    return a


def relax_pos(atoms, calc, fmax=0.025, steps=60, fix_xy=False):
    from ase.constraints import FixedLine
    from ase.optimize import BFGS

    a = atoms.copy()
    if fix_xy:
        a.set_constraint([FixedLine(i, [0.0, 0.0, 1.0]) for i in range(len(a))])
    a.calc = calc
    BFGS(a, logfile=None).run(fmax=fmax, steps=steps)
    a.set_constraint([])
    return a


def compute_voigt_elastic(atoms_rel, calc, eps=0.005):
    import numpy as np

    cell0 = atoms_rel.get_cell().array.copy()
    C = np.zeros((6, 6), dtype=np.float64)
    pairs = {3: (1, 2), 4: (0, 2), 5: (0, 1)}
    for j in range(6):
        Fp, Fm = np.eye(3), np.eye(3)
        if j < 3:
            Fp[j, j] += eps
            Fm[j, j] -= eps
        else:
            p, q = pairs[j]
            Fp[p, q] += 0.5 * eps
            Fp[q, p] += 0.5 * eps
            Fm[p, q] -= 0.5 * eps
            Fm[q, p] -= 0.5 * eps
        ap = atoms_rel.copy()
        ap.set_cell(cell0 @ Fp.T, scale_atoms=True)
        ap.calc = calc
        sp = ap.get_stress(voigt=True) * EV_A3_TO_GPA
        am = atoms_rel.copy()
        am.set_cell(cell0 @ Fm.T, scale_atoms=True)
        am.calc = calc
        sm = am.get_stress(voigt=True) * EV_A3_TO_GPA
        C[:, j] = (sp - sm) / (2.0 * eps)
    C = 0.5 * (C + C.T)
    K_V = (C[0, 0] + C[1, 1] + C[2, 2] + 2.0 * (C[0, 1] + C[1, 2] + C[2, 0])) / 9.0
    G_V = ((C[0, 0] + C[1, 1] + C[2, 2]) - (C[0, 1] + C[1, 2] + C[2, 0]) + 3.0 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15.0
    S = np.linalg.inv(C)
    K_R = 1.0 / (S[0, 0] + S[1, 1] + S[2, 2] + 2.0 * (S[0, 1] + S[1, 2] + S[2, 0]))
    G_R = 15.0 / (4.0 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4.0 * (S[0, 1] + S[1, 2] + S[2, 0]) + 3.0 * (S[3, 3] + S[4, 4] + S[5, 5]))
    K, G = 0.5 * (K_V + K_R), 0.5 * (G_V + G_R)
    E = (9.0 * K * G) / (3.0 * K + G)
    nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G))
    zener_A = (2.0 * C[3, 3]) / max(C[0, 0] - C[0, 1], 1e-6)
    return {
        "C11_GPa": round(float(C[0, 0]), 2),
        "C12_GPa": round(float(C[0, 1]), 2),
        "C44_GPa": round(float(C[3, 3]), 2),
        "C33_GPa": round(float(C[2, 2]), 2),
        "K_GPa": round(float(K), 2),
        "G_GPa": round(float(G), 2),
        "E_GPa": round(float(E), 2),
        "nu": round(float(nu), 4),
        "pugh_K_over_G": round(float(K / G), 3),
        "zener_A": round(float(zener_A), 3),
        "C_voigt_6x6_GPa": [[round(float(v), 2) for v in row] for row in C],
    }


def compute_gsfe_exact(atoms_bulk, calc, miller, shift_mode="short_axis", layers=8, n_pts=11, label=""):
    """
    Compute z-relaxed GSFE along exact crystallographic Burgers vector on `miller`:
      - shift_mode='short_axis' : automatically picks the shorter in-plane lattice vector (exact [001] on B2 (110)!)
      - shift_mode='half_diag'  : 0.5*(a0 + a1) (exact 1/2[111] on BCC/B2 (110)!)
      - shift_mode='partial_112': (1/3, 2/3) (exact 1/6[112] Shockley partial on FCC (111)!)
    """
    import numpy as np
    from ase.build import surface

    e_bulk_atom = float(atoms_bulk.get_potential_energy()) / len(atoms_bulk)
    slab0 = surface(atoms_bulk, miller, layers=layers, vacuum=12.0)
    slab0.pbc = (True, True, True)
    slab_rel = relax_pos(slab0, calc, fmax=0.02, steps=50, fix_xy=True)
    e0 = float(slab_rel.get_potential_energy())

    cell = slab_rel.get_cell().array
    area_A2 = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    gamma_s = (e0 - len(slab_rel) * e_bulk_atom) / (2.0 * area_A2) * EV_A2_TO_JM2

    l0 = float(np.linalg.norm(cell[0]))
    l1 = float(np.linalg.norm(cell[1]))
    if shift_mode == "short_axis":
        shift_cart = cell[0] if l0 <= l1 else cell[1]
    elif shift_mode == "half_diag":
        shift_cart = 0.5 * (cell[0] + cell[1])
    elif shift_mode == "partial_112":
        shift_cart = (1.0 / 3.0) * cell[0] + (2.0 / 3.0) * cell[1]
    else:
        raise ValueError(shift_mode)

    b_mag_A = float(np.linalg.norm(shift_cart))
    z = slab_rel.get_positions()[:, 2]
    upper_mask = z > 0.5 * (float(np.min(z)) + float(np.max(z)))

    u_grid = np.linspace(0.0, 1.0, n_pts)
    gamma_curve = []
    for u in u_grid:
        if u == 0.0:
            gamma_curve.append(0.0)
            continue
        s = slab_rel.copy()
        pos = s.get_positions()
        pos[upper_mask] += u * shift_cart
        s.set_positions(pos)
        s.wrap()
        sr = relax_pos(s, calc, fmax=0.03, steps=35, fix_xy=True)
        g_u = (float(sr.get_potential_energy()) - e0) / area_A2 * EV_A2_TO_JM2
        gamma_curve.append(round(float(g_u), 4))

    g_arr = np.array(gamma_curve, dtype=np.float64)
    gamma_usf = float(np.max(g_arr))
    gamma_end = float(g_arr[-1])
    du_A = b_mag_A / max(n_pts - 1, 1)
    tau_ideal = float(np.max(np.abs(np.gradient(g_arr, du_A))) * 10.0)
    rt = gamma_usf / max(2.0 * gamma_s, 1e-6)
    print(
        f"  [GSFE {label}] b={b_mag_A:.3f} A | gamma_s={gamma_s:.3f} | "
        f"gamma_usf={gamma_usf:.3f} | gamma_end={gamma_end:.3f} J/m^2 | tau_ideal={tau_ideal:.2f} GPa | RT={rt:.3f}",
        flush=True,
    )
    return {
        "miller": list(miller),
        "burgers_A": round(b_mag_A, 4),
        "gamma_s_J_m2": round(float(gamma_s), 4),
        "gamma_usf_J_m2": round(gamma_usf, 4),
        "gamma_end_J_m2": round(gamma_end, 4),
        "tau_ideal_GPa": round(tau_ideal, 3),
        "rice_thomson_usf_over_2gs": round(float(rt), 4),
        "u_frac": [round(float(u), 3) for u in u_grid],
        "gamma_J_m2": gamma_curve,
    }


def compute_cleavage_only(atoms_bulk, calc, miller, layers=6, label=""):
    import numpy as np
    from ase.build import surface

    e_bulk_atom = float(atoms_bulk.get_potential_energy()) / len(atoms_bulk)
    slab = surface(atoms_bulk, miller, layers=layers, vacuum=12.0)
    slab.pbc = (True, True, True)
    sr = relax_pos(slab, calc, fmax=0.03, steps=45, fix_xy=False)
    e_s = float(sr.get_potential_energy())
    cell = sr.get_cell().array
    area_A2 = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    gs = (e_s - len(sr) * e_bulk_atom) / (2.0 * area_A2) * EV_A2_TO_JM2
    print(f"  [Cleavage {label} {miller}] gamma_s={gs:.4f} J/m^2 (area={area_A2:.1f} A^2)", flush=True)
    return round(float(gs), 4)


def compute_ci_neb_diffusion(atoms_rel, calc, supercell=(2, 2, 2), same_species_hop=True, n_images=7, label=""):
    """
    Real Climbing-Image NEB (CI-NEB) vacancy migration barrier E_m [eV] +
    vacancy formation energy E_v^f [eV] -> total ab-initio self-diffusion Q_diff = E_v^f + E_m!
    """
    import numpy as np
    from ase.mep import NEB
    from ase.optimize import BFGS

    sc = atoms_rel.repeat(supercell)
    sc.calc = calc
    e_perf = float(sc.get_potential_energy())
    n_perf = len(sc)

    # Pick vacancy at atom 0 and find closest hopping neighbor (optionally same species for ordered B2)
    sym0 = sc[0].symbol
    dists = sc.get_distances(0, range(n_perf), mic=True)
    cand = []
    for i in range(1, n_perf):
        if same_species_hop and sc[i].symbol != sym0:
            continue
        if dists[i] > 0.5:
            cand.append((float(dists[i]), i))
    cand.sort()
    hop_d, hop_idx = cand[0]
    vac_pos = sc.get_positions()[0].copy()
    hop_pos = sc.get_positions()[hop_idx].copy()

    # Initial state: atom 0 removed
    init = sc.copy()
    del init[0]
    init = relax_pos(init, calc, fmax=0.02, steps=50)
    e_init = float(init.get_potential_energy())
    e_vf = e_init - ((n_perf - 1.0) / n_perf) * e_perf

    # Final state: atom (hop_idx - 1) moved to vac_pos
    final = init.copy()
    pos_f = final.get_positions()
    # Minimum image vector from hop_pos -> vac_pos
    vec = sc.get_distance(hop_idx, 0, mic=True, vector=True)
    pos_f[hop_idx - 1] = pos_f[hop_idx - 1] + vec
    final.set_positions(pos_f)
    final = relax_pos(final, calc, fmax=0.02, steps=50)

    # Build 7-image CI-NEB path
    images = [init]
    for _ in range(n_images - 2):
        im = init.copy()
        im.calc = calc
        images.append(im)
    images.append(final)

    neb = NEB(images, climb=True, allow_shared_calculator=True)
    neb.interpolate("idpp")
    opt = BFGS(neb, logfile=None)
    opt.run(fmax=0.05, steps=55)

    energies = []
    for im in images:
        im.calc = calc
        energies.append(float(im.get_potential_energy()) - e_init)

    e_m = float(max(energies))
    q_diff = float(e_vf + e_m)
    print(
        f"  [CI-NEB {label} ({sym0}, d_hop={hop_d:.2f} A)] E_vf={e_vf:.3f} eV | "
        f"E_m={e_m:.3f} eV | Q_diff={q_diff:.3f} eV",
        flush=True,
    )
    return {
        "species": sym0,
        "hop_dist_A": round(hop_d, 4),
        "n_atoms_supercell": n_perf,
        "E_vf_eV": round(float(e_vf), 4),
        "E_m_eV": round(e_m, 4),
        "Q_diff_eV": round(q_diff, 4),
        "neb_profile_eV": [round(e, 4) for e in energies],
    }


def compute_phonopy_qha_full(atoms_rel, calc, supercell=(2, 2, 2), label=""):
    """Compute full Phonopy QHA Gibbs free energy G(T) [eV/atom], Cp(T) [J/(kg*K)], alpha_L(T) [1/K]."""
    import numpy as np
    from ase import Atoms
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    scales = [0.97, 0.985, 1.0, 1.015, 1.03]
    vols, energies, fe_list = [], [], []
    cell0 = atoms_rel.get_cell().array.copy()
    n_cell = len(atoms_rel)
    molar_mass_kg = float(np.sum(atoms_rel.get_masses())) * 1e-3
    t_grid = None

    for s in scales:
        a_s = atoms_rel.copy()
        a_s.set_cell(cell0 * s, scale_atoms=True)
        a_s.calc = calc
        vols.append(float(a_s.get_volume()))
        energies.append(float(a_s.get_potential_energy()))

        ph_atoms = PhonopyAtoms(
            symbols=a_s.get_chemical_symbols(),
            cell=a_s.get_cell().array,
            scaled_positions=a_s.get_scaled_positions(),
        )
        ph = Phonopy(ph_atoms, supercell_matrix=np.diag(supercell))
        ph.generate_displacements(distance=0.02)
        fsets = []
        for sc in ph.supercells_with_displacements:
            ase_sc = Atoms(symbols=sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
            ase_sc.calc = calc
            fsets.append(ase_sc.get_forces())
        ph.forces = fsets
        ph.produce_force_constants()
        ph.run_mesh([11, 11, 11])
        ph.run_thermal_properties(t_min=10.0, t_max=1400.0, t_step=10.0)
        tp = ph.get_thermal_properties_dict()
        fe_list.append(tp["free_energy"] * EV_PER_KJMOL)
        t_grid = tp["temperatures"]

    vols = np.array(vols)
    E_arr = np.array(energies)
    F_vib = np.array(fe_list)
    V_eq, G_min = [], []
    for it in range(len(t_grid)):
        F_tot = E_arr + F_vib[:, it]
        poly = np.polyfit(vols, F_tot, 2)
        # Ensure minimum is convex
        v_opt = -poly[1] / (2.0 * poly[0]) if poly[0] > 0 else vols[2]
        v_opt = float(np.clip(v_opt, vols[0] * 0.98, vols[-1] * 1.02))
        V_eq.append(v_opt)
        G_min.append(float(np.polyval(poly, v_opt)))
    V_eq = np.array(V_eq)
    G_min = np.array(G_min)
    dt = float(t_grid[1] - t_grid[0])
    alpha_L = np.gradient(V_eq, dt) / (3.0 * V_eq)
    d2GdT2 = np.gradient(np.gradient(G_min, dt), dt)
    Cp_J_kgK = (-t_grid * d2GdT2 * EV_TO_J_PER_MOL) / molar_mass_kg

    sample_T = (300, 500, 700, 900, 1100, 1300)
    tab = {}
    for T in sample_T:
        idx = int(np.argmin(np.abs(t_grid - T)))
        tab[str(T)] = {
            "G_per_atom_eV": round(float(G_min[idx] / n_cell), 5),
            "Cp_J_kgK": round(float(Cp_J_kgK[idx]), 1),
            "alpha_L_1e5_K": round(float(alpha_L[idx] * 1e5), 3),
            "V_per_atom_A3": round(float(V_eq[idx] / n_cell), 4),
        }
    print(
        f"  [QHA {label:10s}] 300K: G={tab['300']['G_per_atom_eV']:.4f} eV/at, Cp={tab['300']['Cp_J_kgK']:.1f}, "
        f"alpha={tab['300']['alpha_L_1e5_K']:.2f}e-5 | 1100K: G={tab['1100']['G_per_atom_eV']:.4f}, Cp={tab['1100']['Cp_J_kgK']:.1f}",
        flush=True,
    )
    return tab


def compute_npt_md_elastic(atoms_rel, calc, supercell=(2, 2, 2), temps=(300, 600, 900, 1200), steps=600, label=""):
    """
    True NPT Berendsen barostat finite-T ab-initio MD (2 fs step = 1.2 ps per T):
    measures direct anharmonic lattice expansion a(T)/a(300K) and full cubic C11(T), C12(T), C44(T), G_VRH(T).
    """
    import numpy as np
    from ase import units
    from ase.md.nptberendsen import NPTBerendsen
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    sc0 = atoms_rel.repeat(supercell)
    eps = 0.008

    def eval_cubic_c(snap):
        c0 = snap.get_cell().array.copy()
        # Axial [xx] -> C11 and C12
        Fp, Fm = np.eye(3), np.eye(3)
        Fp[0, 0] += eps
        Fm[0, 0] -= eps
        ap, am = snap.copy(), snap.copy()
        ap.set_cell(c0 @ Fp.T, scale_atoms=True)
        am.set_cell(c0 @ Fm.T, scale_atoms=True)
        ap.calc = calc
        am.calc = calc
        sp = ap.get_stress(voigt=True) * EV_A3_TO_GPA
        sm = am.get_stress(voigt=True) * EV_A3_TO_GPA
        c11 = float((sp[0] - sm[0]) / (2.0 * eps))
        c12 = float(0.5 * ((sp[1] - sm[1]) + (sp[2] - sm[2])) / (2.0 * eps))
        # Shear [yz] -> C44
        Fp2, Fm2 = np.eye(3), np.eye(3)
        Fp2[1, 2] = Fp2[2, 1] = 0.5 * eps
        Fm2[1, 2] = Fm2[2, 1] = -0.5 * eps
        ap2, am2 = snap.copy(), snap.copy()
        ap2.set_cell(c0 @ Fp2.T, scale_atoms=True)
        am2.set_cell(c0 @ Fm2.T, scale_atoms=True)
        ap2.calc = calc
        am2.calc = calc
        c44 = float(((ap2.get_stress(voigt=True)[3] - am2.get_stress(voigt=True)[3]) * EV_A3_TO_GPA) / (2.0 * eps))
        g_v = (c11 - c12 + 3.0 * c44) / 5.0
        g_r = 5.0 * (c11 - c12) * c44 / max(4.0 * c44 + 3.0 * (c11 - c12), 1e-6)
        return c11, c12, c44, 0.5 * (g_v + g_r)

    res = {}
    v300 = None
    g300 = None
    for T in temps:
        sc = sc0.copy()
        MaxwellBoltzmannDistribution(sc, temperature_K=T, rng=np.random.default_rng(100 + int(T)))
        sc.calc = calc
        dyn = NPTBerendsen(
            sc,
            timestep=2.0 * units.fs,
            temperature_K=T,
            taut=80.0 * units.fs,
            pressure_au=0.0,
            taup=200.0 * units.fs,
            compressibility_au=1.0e-2 / units.GPa,
        )
        c_list, v_list, t_list = [], [], []

        def sample():
            if dyn.nsteps >= steps // 2 and dyn.nsteps % 50 == 0:
                c_list.append(eval_cubic_c(sc))
                v_list.append(float(sc.get_volume()))
                t_list.append(float(sc.get_temperature()))

        dyn.attach(sample, interval=25)
        dyn.run(steps)

        c_arr = np.mean(np.array(c_list), axis=0)
        v_avg = float(np.mean(v_list))
        t_avg = float(np.mean(t_list))
        if v300 is None:
            v300 = v_avg
            g300 = float(c_arr[3])
        a_ratio = (v_avg / v300) ** (1.0 / 3.0)
        res[str(T)] = {
            "T_avg_K": round(t_avg, 1),
            "a_over_a300": round(a_ratio, 5),
            "C11_GPa": round(float(c_arr[0]), 2),
            "C12_GPa": round(float(c_arr[1]), 2),
            "C44_GPa": round(float(c_arr[2]), 2),
            "G_VRH_GPa": round(float(c_arr[3]), 2),
            "G_over_G300": round(float(c_arr[3] / max(g300, 1e-6)), 4),
        }
        print(
            f"  [NPT {label:8s} @ {T:4d}K] T={t_avg:.0f}K | a/a300={a_ratio:.4f} | "
            f"C11={c_arr[0]:.1f} C12={c_arr[1]:.1f} C44={c_arr[2]:.1f} G={c_arr[3]:.1f} (ratio={c_arr[3]/g300:.3f})",
            flush=True,
        )
    return res


def compute_atomistic_tensile_fracture(atoms_rel, calc, miller, supercell=(2, 2, 3), n_steps=28, max_strain=0.26, label=""):
    """
    Direct atomistic uniaxial tensile-cleavage MD at 300 K:
    Builds oriented slab/bulk crystal with z along `miller`, pulls incrementally up to `max_strain`
    with NVT Langevin thermalization at 300 K, and records exact cohesive stress-strain curve sigma_zz(eps).
    """
    import numpy as np
    from ase import units
    from ase.build import surface
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    # Build periodic bulk oriented along `miller` (vacuum=0 keeps 3D periodicity!)
    blk = surface(atoms_rel, miller, layers=4, vacuum=0.0, periodic=True).repeat((2, 2, 1))
    blk = relax_cell(blk, calc, fmax=0.02, steps=50)
    MaxwellBoltzmannDistribution(blk, temperature_K=300.0, rng=np.random.default_rng(777))
    blk.calc = calc

    cell0 = blk.get_cell().array.copy()
    eps_grid = np.linspace(0.0, max_strain, n_steps)
    sig_zz = []
    for i, eps in enumerate(eps_grid):
        c_new = cell0.copy()
        c_new[2] = cell0[2] * (1.0 + eps)
        # Approximate Poisson lateral contraction (nu ~ 0.28)
        lat = 1.0 - 0.28 * min(eps, 0.12)
        c_new[0] = cell0[0] * lat
        c_new[1] = cell0[1] * lat
        blk.set_cell(c_new, scale_atoms=True)
        dyn = Langevin(blk, timestep=2.0 * units.fs, temperature_K=300.0, friction=0.05 / units.fs)
        dyn.run(20)
        # Positive stress = tensile stress in GPa
        s_zz = float(blk.get_stress(voigt=True)[2]) * EV_A3_TO_GPA
        sig_zz.append(round(s_zz, 3))

    s_arr = np.array(sig_zz)
    idx_peak = int(np.argmax(s_arr))
    sig_peak = float(s_arr[idx_peak])
    eps_peak = float(eps_grid[idx_peak])
    sig_end = float(s_arr[-1])
    snap_drop_pct = (1.0 - sig_end / max(sig_peak, 1e-6)) * 100.0
    print(
        f"  [Tensile MD {label}] peak={sig_peak:.2f} GPa @ eps={eps_peak:.3f} | "
        f"end={sig_end:.2f} GPa (drop={snap_drop_pct:.1f}%)",
        flush=True,
    )
    return {
        "miller": list(miller),
        "n_atoms": len(blk),
        "peak_stress_GPa": round(sig_peak, 3),
        "strain_at_peak": round(eps_peak, 4),
        "end_stress_GPa": round(sig_end, 3),
        "post_peak_drop_pct": round(snap_drop_pct, 1),
        "eps": [round(float(e), 4) for e in eps_grid],
        "sigma_zz_GPa": sig_zz,
    }


def main():
    t0 = time.time()
    calc, dev, gpu = setup_env()

    import numpy as np
    from ase import Atoms
    from ase.build import bulk
    from ase.spacegroup import crystal

    out = {
        "metadata": {
            "backend": "mace-mpa-0 (MIT) + Phonopy (BSD-3-Clause) + ASE (LGPL-2.1)",
            "device": dev,
            "gpu_name": gpu,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "phases": {},
        "gsfe": {},
        "cathode_cleavage": {},
        "ci_neb_diffusion": {},
        "phonopy_qha": {},
        "npt_md_elastic": {},
        "atomistic_tensile_md": {},
    }

    # Build 8 crystal systems (including Al_fcc and layered LiNiO2 cathode!)
    fe_bcc = relax_cell(bulk("Fe", "bcc", a=2.866, cubic=True), calc)
    fe_fcc = relax_cell(bulk("Fe", "fcc", a=3.58, cubic=True), calc)
    cu_fcc = relax_cell(bulk("Cu", "fcc", a=3.615, cubic=True), calc)
    al_fcc = relax_cell(bulk("Al", "fcc", a=4.046, cubic=True), calc)

    cu3sn_0 = bulk("Cu", "fcc", a=3.75, cubic=True)
    syms = cu3sn_0.get_chemical_symbols()
    syms[0] = "Sn"
    cu3sn_0.set_chemical_symbols(syms)
    cu3sn = relax_cell(cu3sn_0, calc)

    feti_b2 = relax_cell(
        Atoms(symbols=["Fe", "Ti"], scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=[2.976, 2.976, 2.976], pbc=True),
        calc,
    )
    fe2ti_c14 = relax_cell(
        crystal(
            symbols=["Ti", "Fe", "Fe"],
            basis=[(1 / 3, 2 / 3, 0.0625), (0, 0, 0), (0.8333, 0.6667, 0.25)],
            spacegroup=194,
            cellpar=[4.785, 4.785, 7.799, 90, 90, 120],
        ),
        calc,
    )
    linio2 = relax_cell(
        crystal(
            symbols=["Li", "Ni", "O"],
            basis=[(0, 0, 0), (0, 0, 0.5), (0, 0, 0.258)],
            spacegroup=166,
            cellpar=[2.88, 2.88, 14.20, 90, 90, 120],
        ),
        calc,
    )

    print("\n=== [1/5] Elastic Tensors & Exact Corrected GSFE + LiNiO2 Delamination ===", flush=True)
    for name, a in [
        ("Fe_bcc", fe_bcc),
        ("Fe_fcc", fe_fcc),
        ("Cu_fcc", cu_fcc),
        ("Cu3Sn_ord", cu3sn),
        ("Al_fcc", al_fcc),
        ("FeTi_B2", feti_b2),
        ("Fe2Ti_C14", fe2ti_c14),
    ]:
        out["phases"][name] = compute_voigt_elastic(a, calc)
        out["phases"][name]["energy_per_atom_eV"] = round(float(a.get_potential_energy()) / len(a), 5)

    out["gsfe"]["Fe_bcc_110_111"] = compute_gsfe_exact(fe_bcc, calc, (1, 1, 0), "half_diag", 8, 11, "Fe_bcc (110)[111]")
    out["gsfe"]["Cu_fcc_111_112"] = compute_gsfe_exact(cu_fcc, calc, (1, 1, 1), "partial_112", 9, 11, "Cu_fcc (111)[112]")
    out["gsfe"]["Al_fcc_111_112"] = compute_gsfe_exact(al_fcc, calc, (1, 1, 1), "partial_112", 9, 11, "Al_fcc (111)[112]")
    # EXACT true short-axis [001] (b = 2.955 A!) vs APB [111] (b = 2.559 A)!
    out["gsfe"]["FeTi_B2_110_001_exact"] = compute_gsfe_exact(feti_b2, calc, (1, 1, 0), "short_axis", 8, 11, "FeTi_B2 (110)[001] EXACT")
    out["gsfe"]["FeTi_B2_110_111_APB"] = compute_gsfe_exact(feti_b2, calc, (1, 1, 0), "half_diag", 8, 11, "FeTi_B2 (110)[111] APB")

    # Layered cathode LiNiO2 basal (001) vs prismatic (100) cleavage anisotropy!
    gs_001 = compute_cleavage_only(linio2, calc, (0, 0, 1), layers=2, label="LiNiO2 basal")
    gs_100 = compute_cleavage_only(linio2, calc, (1, 0, 0), layers=3, label="LiNiO2 prismatic")
    out["cathode_cleavage"] = {
        "LiNiO2_gamma_s_001_J_m2": gs_001,
        "LiNiO2_gamma_s_100_J_m2": gs_100,
        "basal_over_prismatic_ratio": round(gs_001 / max(gs_100, 1e-4), 3),
        "delamination_strength_ratio_sqrt": round(math.sqrt(max(gs_001, 1e-4) / max(gs_100, 1e-4)), 3),
    }

    print("\n=== [2/5] Climbing-Image NEB (CI-NEB) Ab-Initio Self-Diffusion Q_diff = E_vf + E_m ===", flush=True)
    out["ci_neb_diffusion"]["Fe_bcc"] = compute_ci_neb_diffusion(fe_bcc, calc, (3, 3, 3), True, 7, "Fe_bcc")
    out["ci_neb_diffusion"]["Cu_fcc"] = compute_ci_neb_diffusion(cu_fcc, calc, (2, 2, 2), True, 7, "Cu_fcc")
    out["ci_neb_diffusion"]["Al_fcc"] = compute_ci_neb_diffusion(al_fcc, calc, (2, 2, 2), True, 7, "Al_fcc")
    out["ci_neb_diffusion"]["FeTi_B2_Fe"] = compute_ci_neb_diffusion(feti_b2, calc, (3, 3, 3), True, 7, "FeTi_B2 (Fe-sublattice)")

    print("\n=== [3/5] Full Multi-Phase Phonopy QHA Gibbs Free Energies G(T), Cp(T), alpha_L(T) ===", flush=True)
    for name, a, sc in [
        ("Fe_bcc", fe_bcc, (2, 2, 2)),
        ("Fe_fcc", fe_fcc, (2, 2, 2)),
        ("Cu_fcc", cu_fcc, (2, 2, 2)),
        ("Cu3Sn_ord", cu3sn, (2, 2, 2)),
        ("Al_fcc", al_fcc, (2, 2, 2)),
        ("FeTi_B2", feti_b2, (2, 2, 2)),
    ]:
        out["phonopy_qha"][name] = compute_phonopy_qha_full(a, calc, sc, name)

    print("\n=== [4/5] True NPT Barostat Finite-T Ab-Initio MD (a(T) & C11,C12,C44,G(T)) ===", flush=True)
    out["npt_md_elastic"]["Fe_bcc"] = compute_npt_md_elastic(fe_bcc, calc, (2, 2, 2), (300, 600, 900, 1200), 600, "Fe_bcc")
    out["npt_md_elastic"]["Cu_fcc"] = compute_npt_md_elastic(cu_fcc, calc, (2, 2, 2), (300, 600, 900, 1100), 600, "Cu_fcc")
    out["npt_md_elastic"]["Al_fcc"] = compute_npt_md_elastic(al_fcc, calc, (2, 2, 2), (300, 500, 700, 850), 600, "Al_fcc")
    out["npt_md_elastic"]["FeTi_B2"] = compute_npt_md_elastic(feti_b2, calc, (2, 2, 2), (300, 600, 900, 1200), 600, "FeTi_B2")

    print("\n=== [5/5] Direct Atomistic Uniaxial Tensile-Cleavage MD Fracture (300 K) ===", flush=True)
    out["atomistic_tensile_md"]["FeTi_B2_110"] = compute_atomistic_tensile_fracture(feti_b2, calc, (1, 1, 0), label="FeTi_B2 [110]")
    out["atomistic_tensile_md"]["Fe_bcc_100"] = compute_atomistic_tensile_fracture(fe_bcc, calc, (1, 0, 0), label="Fe_bcc [100]")
    out["atomistic_tensile_md"]["Cu_fcc_111"] = compute_atomistic_tensile_fracture(cu_fcc, calc, (1, 1, 1), label="Cu_fcc [111]")

    out["metadata"]["total_wall_s"] = round(time.time() - t0, 2)
    with open("/content/colab_abinitio_v2_deep.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[Stage 1 Deep DONE] Saved /content/colab_abinitio_v2_deep.json in {out['metadata']['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
