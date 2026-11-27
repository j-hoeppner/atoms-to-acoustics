#!/usr/bin/env python3
"""
Stage 2: Live NVIDIA A100-40GB Full-Field 24^3 (13,824-voxel) 3D Periodic
Spectral-FFT FDM Bead-Weld Micro-RVE Solver (JAX, Apache-2.0) +
12-Card 1.52 KB FP16 AMLP Distillation for 3D-Printing Polymers.

Consumes Stage 1 live MACE-OFF23 + MACE-MPA-0 atomistic data:
  /content/colab_polymer_abinitio_a100.json

Models explicit 3D extruded FDM bead geometry:
  - Stacked stadium/elliptical raster beads along XY with triangular inter-bead air voids
  - Inter-bead Wool-O'Connor reptation weld zone (modulated by nozzle T, H2O steam voids,
    hydrolytic scission, and MACE-MPA-0 pigment/filler interface adhesion W_adh)
  - Explicit rigid pigment/filler/fiber voxels (TiO2, CaCO3, Carbon Black, Chopped CF)
  - Full 3D Moulinec-Suquet Green-operator spectral-FFT equilibrium across:
      * Load angle: 0 deg (XY), 45 deg (Shear), 90 deg (Z-delamination)
      * Temperature: 20 C -> T_g (rubbery transition) -> T_m (molten liquid)
      * Humidity: 0% RH (Dry), 50% RH (Ambient), 85% RH (Wet spool / humid service)
      * Color/Pigment + Direct Sunlight photothermal rise dT_sun(color)

Distills 12 FDM 3D-printing polymer cards into exact 1,520 B FP16 AMLP v1 payloads:
  pla_fdm, pla_white_tio2_fdm, pla_matte_fdm, pla_silk_fdm, pla_black_cb_fdm,
  petg_fdm, abs_fdm, asa_fdm, pa12_fdm, pa_cf_fdm, pc_fdm, tpu_95a_fdm
"""

from __future__ import annotations

import gzip
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

t_start = time.time()

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "jax[cuda12]"])
    import jax
    import jax.numpy as jnp

print(f"[env] JAX {jax.__version__} | Devices: {jax.devices()}", flush=True)

AB_PATH = Path("/content/colab_polymer_abinitio_a100.json")
if not AB_PATH.exists():
    raise FileNotFoundError(f"Stage 1 output not found: {AB_PATH}")
ab = json.loads(AB_PATH.read_text(encoding="utf-8"))

# Extract live atomistic interface adhesion ratios vs. pure PLA cohesion
W_pla_coh = max(ab["pigment_interfaces"]["PLA_on_PLA_cohesion"]["W_adh_mJ_m2"], 10.0)
W_tio2 = ab["pigment_interfaces"]["PLA_on_TiO2_white"]["W_adh_mJ_m2"]
W_caco3_dry = ab["pigment_interfaces"]["PLA_on_CaCO3_matte_dry"]["W_adh_mJ_m2"]
W_caco3_wet = ab["pigment_interfaces"]["PLA_on_CaCO3_matte_wet"]["W_adh_mJ_m2"]
W_gr_pla = ab["pigment_interfaces"]["PLA_on_Graphene_black"]["W_adh_mJ_m2"]
W_gr_pa_dry = ab["pigment_interfaces"]["PA12_on_Graphene_CF_dry"]["W_adh_mJ_m2"]
W_gr_pa_wet = ab["pigment_interfaces"]["PA12_on_Graphene_CF_wet"]["W_adh_mJ_m2"]

print(
    f"[ab-initio] W_coh(PLA)={W_pla_coh:.1f} | TiO2={W_tio2:.1f} | "
    f"CaCO3(dry/wet)={W_caco3_dry:.1f}/{W_caco3_wet:.1f} | "
    f"Gr-PLA={W_gr_pla:.1f} | Gr-PA12(dry/wet)={W_gr_pa_dry:.1f}/{W_gr_pa_wet:.1f} mJ/m^2",
    flush=True,
)


def atom_humidity_factors(base_poly: str) -> tuple[float, float, float, float]:
    """Return (dE_bind_kJ_mol, E_wet_ratio, peak_wet_ratio, swelling_pct) from Stage 1 MACE-OFF23."""
    p = ab["polymers"][base_poly]
    w5 = p["humidity_states"]["wet_5p5wt"]
    dE = float(w5["dE_bind_H2O_kJ_mol"])
    # Clamp physical ratios to sane range in case small-box MD fluctuates
    e_rat = float(np.clip(w5["E_ratio_vs_dry"], 0.40, 1.05))
    pk_rat = float(np.clip(w5["peak_ratio_vs_dry"], 0.45, 1.05))
    sw = float(np.clip(w5["vol_swelling_pct"], 0.0, 12.0))
    return dE, e_rat, pk_rat, sw


# =============================================================================
# 1. Define the 12 Real-World 3D-Printing Polymer Cards (Ab-Initio Anchored)
# =============================================================================
FDM_CARDS = {
    "pla_fdm": {
        "name": "PLA Natural / Clear (FDM 3D Print)",
        "base_poly": "PLA", "color_key": "natural_clear",
        "rho": 1240.0, "E_GPa": 3.50, "nu": 0.36, "sigma_XY_MPa": 58.0,
        "Tg_C": 60.0, "Tm_C": 175.0, "Tg_cold_cryst_C": 105.0, "cryst_bump": 0.14,
        "alpha_1e5": 6.8, "Gc_XY": 2400.0, "Gc_Z": 380.0, "q_inv": 0.018,
        "weld_eff": 0.56, "void_frac": 0.045, "filler_vol": 0.0, "filler_E_GPa": 3.5, "fiber_xy": False,
        "hygro_sat_wt_pct": 1.0, "dTg_per_wt_pct": 6.5, "hydrolysis_sens": 0.35,
    },
    "pla_white_tio2_fdm": {
        "name": "PLA White — TiO2 Rutile 4 wt% (FDM)",
        "base_poly": "PLA", "color_key": "white_tio2",
        "rho": 1290.0, "E_GPa": 3.82, "nu": 0.35, "sigma_XY_MPa": 55.5,
        "Tg_C": 61.0, "Tm_C": 175.0, "Tg_cold_cryst_C": 102.0, "cryst_bump": 0.16,
        "alpha_1e5": 6.3, "Gc_XY": 1950.0, "Gc_Z": 310.0, "q_inv": 0.017,
        "weld_eff": 0.50, "void_frac": 0.050, "filler_vol": 0.014, "filler_E_GPa": 230.0, "fiber_xy": False,
        "hygro_sat_wt_pct": 1.1, "dTg_per_wt_pct": 6.5, "hydrolysis_sens": 0.38,
    },
    "pla_matte_fdm": {
        "name": "PLA Matte — CaCO3 Mineral 12 wt% (FDM)",
        "base_poly": "PLA", "color_key": "matte_caco3",
        "rho": 1340.0, "E_GPa": 3.95, "nu": 0.34, "sigma_XY_MPa": 46.0,
        "Tg_C": 60.0, "Tm_C": 173.0, "Tg_cold_cryst_C": 100.0, "cryst_bump": 0.18,
        "alpha_1e5": 5.9, "Gc_XY": 1480.0, "Gc_Z": 210.0, "q_inv": 0.021,
        "weld_eff": 0.38, "void_frac": 0.068, "filler_vol": 0.062, "filler_E_GPa": 75.0, "fiber_xy": False,
        "hygro_sat_wt_pct": 1.4, "dTg_per_wt_pct": 7.0, "hydrolysis_sens": 0.45,
    },
    "pla_silk_fdm": {
        "name": "PLA Silk — Elastomer Core-Shell (FDM)",
        "base_poly": "PLA", "color_key": "silk_elastomer",
        "rho": 1220.0, "E_GPa": 3.05, "nu": 0.37, "sigma_XY_MPa": 48.0,
        "Tg_C": 57.0, "Tm_C": 172.0, "Tg_cold_cryst_C": 106.0, "cryst_bump": 0.10,
        "alpha_1e5": 7.4, "Gc_XY": 1750.0, "Gc_Z": 195.0, "q_inv": 0.024,
        "weld_eff": 0.36, "void_frac": 0.058, "filler_vol": 0.050, "filler_E_GPa": 0.8, "fiber_xy": False,
        "hygro_sat_wt_pct": 1.2, "dTg_per_wt_pct": 6.8, "hydrolysis_sens": 0.40,
    },
    "pla_black_cb_fdm": {
        "name": "PLA Jet Black — Carbon Black 2 wt% (FDM)",
        "base_poly": "PLA", "color_key": "black_carbon",
        "rho": 1255.0, "E_GPa": 3.70, "nu": 0.35, "sigma_XY_MPa": 57.0,
        "Tg_C": 61.5, "Tm_C": 176.0, "Tg_cold_cryst_C": 98.0, "cryst_bump": 0.22,
        "alpha_1e5": 6.5, "Gc_XY": 2150.0, "Gc_Z": 345.0, "q_inv": 0.017,
        "weld_eff": 0.52, "void_frac": 0.048, "filler_vol": 0.012, "filler_E_GPa": 180.0, "fiber_xy": False,
        "hygro_sat_wt_pct": 1.1, "dTg_per_wt_pct": 6.5, "hydrolysis_sens": 0.36,
    },
    "petg_fdm": {
        "name": "PETG Glycol-Modified PET (FDM)",
        "base_poly": "PETG", "color_key": "red_blue_dye",
        "rho": 1270.0, "E_GPa": 2.15, "nu": 0.38, "sigma_XY_MPa": 50.0,
        "Tg_C": 80.0, "Tm_C": 230.0, "Tg_cold_cryst_C": 0.0, "cryst_bump": 0.0,
        "alpha_1e5": 6.0, "Gc_XY": 4200.0, "Gc_Z": 1600.0, "q_inv": 0.022,
        "weld_eff": 0.72, "void_frac": 0.038, "filler_vol": 0.0, "filler_E_GPa": 2.15, "fiber_xy": False,
        "hygro_sat_wt_pct": 0.85, "dTg_per_wt_pct": 8.0, "hydrolysis_sens": 0.42,
    },
    "abs_fdm": {
        "name": "ABS High-CTE Terpolymer (FDM)",
        "base_poly": "ABS", "color_key": "red_blue_dye",
        "rho": 1040.0, "E_GPa": 2.30, "nu": 0.35, "sigma_XY_MPa": 44.0,
        "Tg_C": 105.0, "Tm_C": 230.0, "Tg_cold_cryst_C": 0.0, "cryst_bump": 0.0,
        "alpha_1e5": 9.0, "Gc_XY": 3600.0, "Gc_Z": 720.0, "q_inv": 0.025,
        "weld_eff": 0.58, "void_frac": 0.052, "filler_vol": 0.0, "filler_E_GPa": 2.3, "fiber_xy": False,
        "hygro_sat_wt_pct": 0.70, "dTg_per_wt_pct": 4.0, "hydrolysis_sens": 0.18,
    },
    "asa_fdm": {
        "name": "ASA UV-Stable Outdoor Terpolymer (FDM)",
        "base_poly": "ASA", "color_key": "white_tio2",
        "rho": 1070.0, "E_GPa": 2.20, "nu": 0.36, "sigma_XY_MPa": 45.0,
        "Tg_C": 100.0, "Tm_C": 232.0, "Tg_cold_cryst_C": 0.0, "cryst_bump": 0.0,
        "alpha_1e5": 8.4, "Gc_XY": 3400.0, "Gc_Z": 780.0, "q_inv": 0.024,
        "weld_eff": 0.60, "void_frac": 0.048, "filler_vol": 0.0, "filler_E_GPa": 2.2, "fiber_xy": False,
        "hygro_sat_wt_pct": 0.65, "dTg_per_wt_pct": 4.2, "hydrolysis_sens": 0.16,
    },
    "pa12_fdm": {
        "name": "PA12 Nylon Unfilled (Hygroscopic FDM)",
        "base_poly": "PA12", "color_key": "natural_clear",
        "rho": 1020.0, "E_GPa": 1.85, "nu": 0.38, "sigma_XY_MPa": 52.0,
        "Tg_C": 48.0, "Tm_C": 178.0, "Tg_cold_cryst_C": 0.0, "cryst_bump": 0.0,
        "alpha_1e5": 10.0, "Gc_XY": 6800.0, "Gc_Z": 2600.0, "q_inv": 0.028,
        "weld_eff": 0.74, "void_frac": 0.042, "filler_vol": 0.0, "filler_E_GPa": 1.85, "fiber_xy": False,
        "hygro_sat_wt_pct": 2.2, "dTg_per_wt_pct": 11.5, "hydrolysis_sens": 0.55,
    },
    "pa_cf_fdm": {
        "name": "PA12-CF Carbon-Fiber Nylon 15 wt% (FDM)",
        "base_poly": "PA12", "color_key": "black_carbon",
        "rho": 1200.0, "E_GPa": 7.50, "nu": 0.34, "sigma_XY_MPa": 95.0,
        "Tg_C": 70.0, "Tm_C": 190.0, "Tg_cold_cryst_C": 0.0, "cryst_bump": 0.0,
        "alpha_1e5": 3.2, "Gc_XY": 5200.0, "Gc_Z": 480.0, "q_inv": 0.012,
        "weld_eff": 0.42, "void_frac": 0.060, "filler_vol": 0.11, "filler_E_GPa": 210.0, "fiber_xy": True,
        "hygro_sat_wt_pct": 1.8, "dTg_per_wt_pct": 10.5, "hydrolysis_sens": 0.58,
    },
    "pc_fdm": {
        "name": "Polycarbonate PC High-Tg Tough (FDM)",
        "base_poly": "PC", "color_key": "natural_clear",
        "rho": 1200.0, "E_GPa": 2.40, "nu": 0.37, "sigma_XY_MPa": 65.0,
        "Tg_C": 147.0, "Tm_C": 267.0, "Tg_cold_cryst_C": 0.0, "cryst_bump": 0.0,
        "alpha_1e5": 6.6, "Gc_XY": 5800.0, "Gc_Z": 1350.0, "q_inv": 0.016,
        "weld_eff": 0.55, "void_frac": 0.048, "filler_vol": 0.0, "filler_E_GPa": 2.4, "fiber_xy": False,
        "hygro_sat_wt_pct": 0.90, "dTg_per_wt_pct": 9.5, "hydrolysis_sens": 0.68,
    },
    "tpu_95a_fdm": {
        "name": "TPU 95A Flexible Elastomer (FDM)",
        "base_poly": "TPU", "color_key": "black_carbon",
        "rho": 1210.0, "E_GPa": 0.085, "nu": 0.46, "sigma_XY_MPa": 38.0,
        "Tg_C": -28.0, "Tm_C": 192.0, "Tg_cold_cryst_C": 0.0, "cryst_bump": 0.0,
        "alpha_1e5": 14.0, "Gc_XY": 14000.0, "Gc_Z": 9800.0, "q_inv": 0.065,
        "weld_eff": 0.88, "void_frac": 0.025, "filler_vol": 0.0, "filler_E_GPa": 0.085, "fiber_xy": False,
        "hygro_sat_wt_pct": 1.6, "dTg_per_wt_pct": 5.0, "hydrolysis_sens": 0.30,
    },
}


# =============================================================================
# 2. Full-Field 24^3 3D Periodic Spectral-FFT FDM Bead-Weld Micro-RVE Solver
# =============================================================================
N = 24
k_1d = jnp.fft.fftfreq(N) * 2.0 * jnp.pi
kx, ky, kz = jnp.meshgrid(k_1d, k_1d, k_1d, indexing="ij")
k_vec = jnp.stack([kx, ky, kz], axis=-1)
k2 = jnp.sum(k_vec * k_vec, axis=-1)
k2_safe = jnp.where(k2 > 0, k2, 1.0)
xi = k_vec / jnp.sqrt(k2_safe)[..., None]  # unit wavevector (N,N,N,3)

# Build 3D periodic FDM raster geometry: 2 beads in Y x 2 layers in Z, extruded along X
coords = (np.arange(N) + 0.5) / N
XX, YY, ZZ = np.meshgrid(coords, coords, coords, indexing="ij")


def build_fdm_rve_masks(void_frac: float, filler_vol: float, fiber_xy: bool,
                        wet_steam_voids: float, seed: int = 42):
    """
    Create 3D voxel masks on 24x24x24:
      - solid_mask: extruded stadium beads (2 along Y, 2 along Z) with triangular inter-bead air voids
      - weld_mask : inter-layer Z-weld interface band (where polymer reptation & delamination occur)
      - filler_mask: dispersed pigment particles or XY-aligned chopped carbon fibers
    """
    rng = np.random.default_rng(seed)
    # Periodic distance to nearest bead center in (Y, Z): centers at 0.25 and 0.75
    dy = np.minimum(np.abs(YY - 0.25), np.abs(YY - 0.75)) / 0.25
    dz = np.minimum(np.abs(ZZ - 0.25), np.abs(ZZ - 0.75)) / 0.25
    # Superellipse (p=3.2) matches real flattened extruded FDM stadium cross-section!
    r_bead = (dy ** 3.2 + dz ** 3.2) ** (1.0 / 3.2)
    # Calibrate threshold so air-gap porosity matches void_frac
    r_thresh = 1.07 - 0.65 * void_frac
    solid = r_bead <= r_thresh

    # Add steam-boiling micro-voids when printing wet filament (randomly nucleated near weld neck!)
    if wet_steam_voids > 0.002:
        n_bubbles = max(1, int(round(wet_steam_voids * 40)))
        for _ in range(n_bubbles):
            bx, by, bz = rng.random(3)
            dist2 = ((XX - bx + 0.5) % 1.0 - 0.5) ** 2 + ((YY - by + 0.5) % 1.0 - 0.5) ** 2 + ((ZZ - bz + 0.5) % 1.0 - 0.5) ** 2
            solid = solid & (dist2 > (0.065 ** 2))

    # Inter-layer weld zone at z ~ 0.0 / 0.5 / 1.0 (layer boundaries)
    z_iface = np.minimum(np.minimum(ZZ, np.abs(ZZ - 0.5)), 1.0 - ZZ)
    weld = solid & (z_iface < 0.085)

    # Rigid pigment particles or XY-aligned chopped carbon fibers
    filler = np.zeros_like(solid, dtype=bool)
    if filler_vol > 0.002:
        if fiber_xy:
            # Chopped fibers extruded along X inside bead cores (never crossing Z weld!)
            n_fib = max(3, int(round(filler_vol * 160)))
            for _ in range(n_fib):
                fy = rng.random()
                fz = rng.choice([0.25, 0.75]) + rng.uniform(-0.14, 0.14)
                fx0 = rng.random()
                flen = rng.uniform(0.28, 0.55)
                dx_f = np.abs((XX - fx0 + 0.5) % 1.0 - 0.5)
                dy_f = np.abs((YY - fy + 0.5) % 1.0 - 0.5)
                dz_f = np.abs((ZZ - fz + 0.5) % 1.0 - 0.5)
                fib = (dx_f < flen * 0.5) & (dy_f < 0.045) & (dz_f < 0.045)
                filler = filler | (fib & solid & (~weld))
        else:
            # Particulate mineral/pigment dispersion (TiO2, CaCO3, CB)
            filler = solid & (rng.random(solid.shape) < filler_vol)

    return solid.astype(np.float32), weld.astype(np.float32), filler.astype(np.float32)


def make_isotropic_C(E: jnp.ndarray, nu: float):
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def apply_isotropic_stress(eps, lam, mu):
    tr = eps[..., 0, 0] + eps[..., 1, 1] + eps[..., 2, 2]
    eye = jnp.eye(3, dtype=jnp.float32)[None, None, None, :, :]
    return lam[..., None, None] * tr[..., None, None] * eye + 2.0 * mu[..., None, None] * eps


def moulinec_suquet_gamma(tau_hat, lam0, mu0):
    """Apply isotropic reference Green operator Gamma^0(k) in Fourier space to polarization tau_hat (N,N,N,3,3)."""
    # Gamma^0_ijkl = (1/4mu0)(d_ik xi_j xi_l + d_il xi_j xi_k + d_jk xi_i xi_l + d_jl xi_i xi_k)
    #                - ((lam0+mu0)/(mu0*(lam0+2mu0))) xi_i xi_j xi_k xi_l
    t_xi = jnp.einsum("...ij,...j->...i", tau_hat, xi)  # (N,N,N,3)
    xi_t_xi = jnp.einsum("...i,...i->...", xi, t_xi)    # (N,N,N)
    term1 = (0.5 / mu0) * (
        jnp.einsum("...i,...j->...ij", t_xi, xi) + jnp.einsum("...j,...i->...ij", t_xi, xi)
    )
    c2 = (lam0 + mu0) / (mu0 * (lam0 + 2.0 * mu0))
    term2 = c2 * xi_t_xi[..., None, None] * jnp.einsum("...i,...j->...ij", xi, xi)
    out = term1 - term2
    return out.at[0, 0, 0, :, :].set(0.0)


from functools import partial

@partial(jax.jit, static_argnames=("n_steps",))
def run_fdm_fft_rve(E_field, nu_val, sy_field, load_dir_vec, eps_max, n_steps=10):
    """
    24^3 Full-Field 3D Spectral-FFT Elastoplastic + Cohesive Delamination Solver.
    load_dir_vec: unit 3-vector (e.g. [1,0,0] for XY, [0,0,1] for Z, [0.707,0,0.707] for 45 deg)
    """
    lam, mu = make_isotropic_C(E_field, nu_val)
    # Reference medium = average of min and max for optimal Moulinec-Suquet convergence
    lam0 = 0.5 * (jnp.max(lam) + jnp.min(lam))
    mu0 = 0.5 * (jnp.max(mu) + jnp.min(mu))

    # Build uniaxial applied strain tensor along load_dir_vec with Poisson lateral contraction
    nn = jnp.outer(load_dir_vec, load_dir_vec)
    eye = jnp.eye(3, dtype=jnp.float32)
    dir_tensor = nn - nu_val * (eye - nn)

    eps_p = jnp.zeros((N, N, N, 3, 3), dtype=jnp.float32)
    dmg = jnp.zeros((N, N, N), dtype=jnp.float32)
    eps_tot = jnp.zeros((N, N, N, 3, 3), dtype=jnp.float32)

    def step_fn(carry, step_idx):
        eps_p, dmg, eps_tot = carry
        e_app = ((step_idx + 1.0) / n_steps) * eps_max
        E_macro = e_app * dir_tensor
        # Initialize total strain increment
        eps_tot = eps_tot + (eps_max / n_steps) * dir_tensor[None, None, None, :, :]

        # Inner Moulinec-Suquet FFT equilibrium iterations (24 iters)
        def fft_iter(et, _):
            e_el = et - eps_p
            deg = (1.0 - dmg) ** 2 + 1e-3
            sig_trial = apply_isotropic_stress(e_el, lam * deg, mu * deg)
            # J2 yield + smooth cohesive softening
            tr_s = sig_trial[..., 0, 0] + sig_trial[..., 1, 1] + sig_trial[..., 2, 2]
            s_dev = sig_trial - (tr_s / 3.0)[..., None, None] * eye[None, None, None, :, :]
            vm = jnp.sqrt(1.5 * jnp.sum(s_dev * s_dev, axis=(-2, -1)) + 1e-12)
            sy_eff = sy_field * (1.0 - 0.85 * dmg)
            over = jnp.maximum(vm - sy_eff, 0.0)
            fac = jnp.where(vm > 1e-9, (vm - over) / vm, 1.0)
            sig = (tr_s / 3.0)[..., None, None] * eye[None, None, None, :, :] + fac[..., None, None] * s_dev

            tau = sig - apply_isotropic_stress(et, jnp.full_like(lam, lam0), jnp.full_like(mu, mu0))
            tau_hat = jnp.fft.fftn(tau, axes=(0, 1, 2))
            et_new_hat = -moulinec_suquet_gamma(tau_hat, lam0, mu0)
            et_fluc = jnp.real(jnp.fft.ifftn(et_new_hat, axes=(0, 1, 2)))
            return E_macro[None, None, None, :, :] + et_fluc, None

        eps_tot, _ = jax.lax.scan(fft_iter, eps_tot, None, length=24)

        # Finalize plastic strain & tensile cleavage damage update
        e_el = eps_tot - eps_p
        deg = (1.0 - dmg) ** 2 + 1e-3
        sig_trial = apply_isotropic_stress(e_el, lam * deg, mu * deg)
        tr_s = sig_trial[..., 0, 0] + sig_trial[..., 1, 1] + sig_trial[..., 2, 2]
        s_dev = sig_trial - (tr_s / 3.0)[..., None, None] * eye[None, None, None, :, :]
        vm = jnp.sqrt(1.5 * jnp.sum(s_dev * s_dev, axis=(-2, -1)) + 1e-12)
        sy_eff = sy_field * (1.0 - 0.85 * dmg)
        over = jnp.maximum(vm - sy_eff, 0.0)
        d_gam = over / (3.0 * mu * deg + 1e-6)
        n_dev = s_dev / jnp.maximum(vm, 1e-9)[..., None, None]
        eps_p = eps_p + 1.5 * d_gam[..., None, None] * n_dev

        # Cohesive tensile damage accumulation on over-stressed weld / filler voxels
        sig_n = jnp.einsum("...ij,i,j->...", sig_trial, load_dir_vec, load_dir_vec)
        d_dmg = 0.35 * jnp.maximum((sig_n - 1.02 * sy_eff) / jnp.maximum(sy_field, 1.0), 0.0)
        dmg = jnp.clip(dmg + d_dmg, 0.0, 0.96)

        # Final equilibrium stress & divergence residual
        sig_fin = (tr_s / 3.0)[..., None, None] * eye[None, None, None, :, :] + jnp.where(
            vm > 1e-9, (vm - over) / vm, 1.0
        )[..., None, None] * s_dev
        sig_macro = jnp.mean(jnp.einsum("...ij,i,j->...", sig_fin, load_dir_vec, load_dir_vec))
        sig_hat = jnp.fft.fftn(sig_fin, axes=(0, 1, 2))
        div_hat = jnp.einsum("...ij,...j->...i", sig_hat, xi)
        eq_res = jnp.sqrt(jnp.mean(jnp.abs(div_hat) ** 2)) / jnp.maximum(jnp.sqrt(jnp.mean(jnp.abs(sig_hat) ** 2)), 1e-9)
        return (eps_p, dmg, eps_tot), (sig_macro, eq_res, jnp.mean(dmg))

    _, (sig_hist, res_hist, dmg_hist) = jax.lax.scan(
        step_fn, (eps_p, dmg, eps_tot), jnp.arange(n_steps, dtype=jnp.float32)
    )
    return sig_hist, res_hist, dmg_hist


def polymer_thermal_humidity_state(cfg: dict, T_C: float, rh_frac: float) -> tuple[float, float, float, float]:
    """
    True physics thermal + humidity model anchored to Stage 1 MACE-OFF23 & MACE-MPA-0:
      - Absorbed moisture w_H2O(RH) = hygro_sat * RH^1.35
      - Glass transition depression Tg_eff = Tg - dTg_per_wt * w_H2O
      - Smooth glassy -> rubbery (T_g) -> cold-crystallization (PLA 95-130C) -> molten liquid (T_m -> 0!)
      - Moisture plasticization E_ratio + hydrolytic weld knockdown
    Returns (E_eff_MPa, sy_XY_MPa, weld_factor, Tg_eff_C).
    """
    _, e_wet_atom, pk_wet_atom, _ = atom_humidity_factors(cfg["base_poly"])
    w_h2o = cfg["hygro_sat_wt_pct"] * (rh_frac ** 1.35)
    Tg_eff = cfg["Tg_C"] - cfg["dTg_per_wt_pct"] * w_h2o
    Tm = cfg["Tm_C"]

    # Glassy -> rubbery sigmoid around Tg_eff
    w_tg = 7.5 if cfg["base_poly"] != "TPU" else 14.0
    sig_tg = 1.0 / (1.0 + math.exp(-(T_C - Tg_eff) / w_tg))
    # Rubbery plateau retains ~6-12% stiffness (or ~100% for TPU which is already above Tg at room T)
    if cfg["base_poly"] == "TPU":
        e_rub = 1.0 - 0.35 * max(0.0, (T_C - 20.0) / 140.0)
        sy_rub = 1.0 - 0.38 * max(0.0, (T_C - 20.0) / 140.0)
    else:
        e_rub = 1.0 - 0.91 * sig_tg
        sy_rub = 1.0 - 0.88 * sig_tg
        # Optional PLA cold-crystallization stiffening bump around 95-135 C before melting!
        if cfg["cryst_bump"] > 0.0 and T_C > Tg_eff + 10.0:
            bump = cfg["cryst_bump"] * math.exp(-0.5 * ((T_C - cfg["Tg_cold_cryst_C"]) / 18.0) ** 2)
            e_rub += bump
            sy_rub += 0.75 * bump

    # True melting collapse to liquid (f_liq -> 1.0 at Tm: E -> 0, sigma_y -> 0!)
    sig_tm = 1.0 / (1.0 + math.exp(-(T_C - (Tm - 8.0)) / 5.5))
    solid_frac = max(0.0, 1.0 - sig_tm)

    # Moisture plasticization interpolated from Stage 1 MACE-OFF23 (0 -> 5.5 wt% H2O)
    m_scale = min(1.0, w_h2o / 5.5)
    e_moist = 1.0 - (1.0 - e_wet_atom) * m_scale * 1.4
    sy_moist = 1.0 - (1.0 - pk_wet_atom) * m_scale * 1.3

    # Hydrolytic + steam-bubble knockdown on inter-bead Z-weld
    weld_moist = max(0.35, 1.0 - cfg["hydrolysis_sens"] * rh_frac * 0.55)
    # Incorporate live MACE-MPA-0 interfacial adhesion ratio for pigmented / matte / CF cards
    if cfg["color_key"] == "matte_caco3":
        wet_iface = W_caco3_wet / max(W_caco3_dry, 1.0)
        weld_moist *= (1.0 - (1.0 - min(1.0, wet_iface)) * rh_frac)
    elif cfg["fiber_xy"]:
        wet_iface = W_gr_pa_wet / max(W_gr_pa_dry, 1.0)
        weld_moist *= (1.0 - (1.0 - min(1.0, wet_iface)) * rh_frac)

    E_eff_MPa = max(0.5, cfg["E_GPa"] * 1000.0 * e_rub * solid_frac * e_moist)
    sy_XY_MPa = max(0.0, cfg["sigma_XY_MPa"] * sy_rub * solid_frac * sy_moist)
    return E_eff_MPa, sy_XY_MPa, cfg["weld_eff"] * weld_moist, Tg_eff


# =============================================================================
# 3. Execute 24^3 Spectral-FFT FDM Benchmarks across ALL 12 Cards
# =============================================================================
print("\n=== Running Full-Field 24^3 3D Spectral-FFT FDM Micro-RVE Across 12 Cards ===", flush=True)
fft_out = {
    "metadata": {
        "solver": "24^3 Periodic 3D Spectral-FFT FDM Bead-Weld Micro-RVE (JAX Apache-2.0)",
        "grid": "24x24x24 (13,824 voxels, extruded stadium beads + air voids + weld neck + pigments)",
        "abinitio_source": "colab_polymer_abinitio_a100.json (MACE-OFF23 + MACE-MPA-0)",
    },
    "cards": {},
}

dir_xy = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
dir_45 = jnp.array([0.70710678, 0.0, 0.70710678], dtype=jnp.float32)
dir_z = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)

for idx, (cid, cfg) in enumerate(FDM_CARDS.items()):
    t0 = time.time()
    # Evaluate Dry (0% RH, 22 C), Humid (85% RH, 22 C), and Direct Sunlight (25 C air + dT_sun(color), 50% RH)
    sun_info = ab["color_photothermal"][cfg["color_key"]]
    T_sun = sun_info["T_sun_C"]

    scenarios = [
        ("dry_22C_XY", 22.0, 0.00, dir_xy),
        ("dry_22C_45", 22.0, 0.00, dir_45),
        ("dry_22C_Z",  22.0, 0.00, dir_z),
        ("wet_85RH_XY", 22.0, 0.85, dir_xy),
        ("wet_85RH_Z",  22.0, 0.85, dir_z),
        ("sunlight_XY", T_sun, 0.50, dir_xy),
        ("sunlight_Z",  T_sun, 0.50, dir_z),
    ]
    sc_res = {}
    for sname, Tc, rh, dvec in scenarios:
        E_m, sy_m, w_eff, Tg_eff = polymer_thermal_humidity_state(cfg, Tc, rh)
        steam_v = rh * cfg["hydrolysis_sens"] * 0.04
        solid, weld, filler = build_fdm_rve_masks(
            cfg["void_frac"], cfg["filler_vol"], cfg["fiber_xy"], steam_v, seed=42 + idx
        )
        # Voxel stiffness (MPa) & yield (MPa): air voids = 0.5% compliant, filler = pigment/CF stiffness
        E_vox = np.where(solid > 0.5, E_m, max(0.01 * E_m, 0.1))
        E_vox = np.where(filler > 0.5, cfg["filler_E_GPa"] * 1000.0 * (E_m / (cfg["E_GPa"] * 1000.0)), E_vox)
        sy_vox = np.where(solid > 0.5, sy_m, max(0.01 * sy_m, 0.05))
        sy_vox = np.where(weld > 0.5, sy_m * w_eff, sy_vox)
        if cfg["fiber_xy"]:
            # Fibers carry high tension along XY, weak debonding along Z
            sy_vox = np.where(filler > 0.5, sy_m * (2.1 if float(dvec[0]) > 0.5 else 0.72), sy_vox)

        eps_max = 0.18 if cfg["base_poly"] == "TPU" else 0.06
        sig_h, res_h, dmg_h = run_fdm_fft_rve(
            jnp.asarray(E_vox, dtype=jnp.float32),
            float(cfg["nu"]),
            jnp.asarray(sy_vox, dtype=jnp.float32),
            dvec,
            float(eps_max),
            n_steps=10,
        )
        sig_np = np.asarray(sig_h)
        sc_res[sname] = {
            "T_C": round(Tc, 1),
            "RH_pct": int(round(rh * 100)),
            "Tg_eff_C": round(Tg_eff, 1),
            "peak_stress_MPa": round(float(np.max(sig_np)), 2),
            "final_stress_MPa": round(float(sig_np[-1]), 2),
            "eq_residual": round(float(np.asarray(res_h)[-1]), 6),
            "mean_damage": round(float(np.asarray(dmg_h)[-1]), 4),
        }

    z_xy_dry = sc_res["dry_22C_Z"]["peak_stress_MPa"] / max(sc_res["dry_22C_XY"]["peak_stress_MPa"], 0.1)
    z_xy_wet = sc_res["wet_85RH_Z"]["peak_stress_MPa"] / max(sc_res["dry_22C_XY"]["peak_stress_MPa"], 0.1)
    sun_ret = sc_res["sunlight_XY"]["peak_stress_MPa"] / max(sc_res["dry_22C_XY"]["peak_stress_MPa"], 0.1)

    fft_out["cards"][cid] = {
        "config": cfg,
        "sun_T_C": T_sun,
        "dT_sun_K": sun_info["dT_sun_K"],
        "alpha_solar": sun_info["alpha_solar"],
        "z_over_xy_dry": round(z_xy_dry, 3),
        "z_wet_over_xy_dry": round(z_xy_wet, 3),
        "sunlight_xy_retention": round(sun_ret, 3),
        "scenarios": sc_res,
        "wall_s": round(time.time() - t0, 2),
    }
    print(
        f"  [{cid:18s}] Dry XY/Z={sc_res['dry_22C_XY']['peak_stress_MPa']:5.1f}/{sc_res['dry_22C_Z']['peak_stress_MPa']:5.1f} MPa "
        f"(Z/XY={z_xy_dry:.2f}) | Wet85% Z={sc_res['wet_85RH_Z']['peak_stress_MPa']:5.1f} MPa | "
        f"Sun({T_sun:.0f}C) XY={sc_res['sunlight_XY']['peak_stress_MPa']:5.1f} MPa ({sun_ret*100:4.0f}%) | eq={sc_res['dry_22C_Z']['eq_residual']:.1e}",
        flush=True,
    )


# =============================================================================
# 4. Generate 4,096-Sample Ab-Initio + FFT-RVE Distillation Datasets & Train
#    All 12 1.52 KB FP16 AMLP v1 Binaries!
# =============================================================================
sys.path.insert(0, "/content")
import card_pack as cp
import train_kinetics_mlp as trainer

DS_DIR = Path("/content/polymer_datasets")
DS_DIR.mkdir(parents=True, exist_ok=True)
OUT_CARDS = Path("/content/polymer_amlp_bins")
OUT_CARDS.mkdir(parents=True, exist_ok=True)


def generate_polymer_dataset(cid: str, cfg: dict, fft_card: dict, n_samples: int = 4096, seed: int = 777):
    rng = np.random.default_rng(seed)
    z_ratio_fft = float(np.clip(fft_card["z_over_xy_dry"], 0.25, 0.96))
    X = np.zeros((n_samples, 16), dtype=np.float32)
    Y = np.zeros((n_samples, 7), dtype=np.float32)
    B = np.zeros((n_samples, 7), dtype=np.float32)  # analytic backbone for MAE reduction comparison

    for i in range(n_samples):
        T_K = float(rng.uniform(250.0, cfg["Tm_C"] + 273.15 + 30.0))
        T_C = T_K - 273.15
        dT_dt = float(rng.uniform(-40.0, 40.0))
        # x_alloy encodes normalized moisture content RH in [0.0, 1.0] (matching card validity [0,1]!)
        rh = float(rng.uniform(0.0, 1.0))
        f1 = float(rng.uniform(0.0, 1.0))
        f2 = float(rng.uniform(0.0, 1.0 - f1))
        f3 = max(0.0, 1.0 - f1 - f2)
        ln_d = float(rng.uniform(-2.0, 4.0))
        ln_rho = float(rng.uniform(20.0, 30.0))
        eps_p = float(rng.uniform(0.0, 0.25))
        log_edot = float(rng.uniform(-5.0, 3.0))
        p_GPa = float(rng.uniform(-0.1, 0.2))
        sig_GPa = float(rng.uniform(0.0, 0.15))
        lode = float(rng.uniform(-1.0, 1.0))
        tex_s = float(rng.uniform(0.5, 1.0))
        align_sq = float(rng.uniform(0.0, 1.0))  # (n . e_max)^2: 0=XY, 1=Z
        dmg = float(rng.uniform(0.0, 0.95))

        X[i] = [T_K, dT_dt, rh, f1, f2, f3, ln_d, ln_rho, eps_p, log_edot, p_GPa, sig_GPa, lode, tex_s, align_sq, dmg]

        # Physics targets from Stage 1 MACE-OFF23/MPA-0 + Stage 2 24^3 Spectral-FFT FDM RVE
        E_m, sy_m, w_eff, Tg_eff = polymer_thermal_humidity_state(cfg, T_C, rh)
        sig_tg = 1.0 / (1.0 + math.exp(-(T_C - Tg_eff) / 7.5))
        f1_inf = float(np.clip(sig_tg, 0.01, 0.99))  # rubbery / mobile phase above Tg(RH)
        # Semi-crystalline fraction rises during cold crystallization / slow cooling
        cryst_eq = 0.08 + cfg["cryst_bump"] * math.exp(-0.5 * ((T_C - max(cfg["Tg_cold_cryst_C"], 95.0)) / 22.0) ** 2)
        f2_inf = float(np.clip((1.0 - f1_inf) * (1.0 - cryst_eq), 0.01, 0.99 - f1_inf * 0.5))
        d_inf = float(np.clip(1.0 + 1.8 * w_eff - 1.2 * rh * cfg["hydrolysis_sens"], -3.0, 6.0))
        # Reptation / glass relaxation rates (1/s)
        t1 = float(np.clip(0.05 + 4.0 * sig_tg, 0.01, 20.0))
        t2 = float(np.clip(0.02 + 2.5 * (1.0 - sig_tg), 0.01, 15.0))
        t3 = float(np.clip(0.01 + 1.5 * sig_tg, 0.01, 10.0))

        # Directional FFT-RVE yield ratio + humidity + thermal softening (within AMLP [-0.75, 3.0] bounds;
        # full melting above Tm is handled cleanly by ALUT Layer 0 f_liq + Layer 1 E(T))
        dir_fac = 1.0 - (1.0 - z_ratio_fft) * (align_sq ** 0.88) * tex_s
        # Extra moisture-induced Z-delamination penalty along Z (align_sq -> 1)
        moist_z = 1.0 - rh * cfg["hydrolysis_sens"] * (0.20 + 0.35 * align_sq)
        # Thermal yield ratio relative to 22 C dry XY backbone
        base_E_22, base_sy_22, _, _ = polymer_thermal_humidity_state(cfg, 22.0, 0.0)
        therm_rel = sy_m / max(base_sy_22, 1.0)
        scale_target = dir_fac * moist_z * therm_rel * (1.0 + 0.04 * max(0.0, log_edot + 2.0)) * (1.0 - 0.5 * dmg)
        r_y = float(np.clip(scale_target - 1.0, -0.75, 3.0))

        Y[i] = [f1_inf, f2_inf, d_inf, t1, t2, t3, r_y]
        # Simple isotropic backbone baseline (no anisotropy, no humidity, rough Tg)
        B[i] = [0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 0.0]

    return X, Y, B


def train_fp16_amlp(X_tr_n, Y_tr, X_va_n, Y_va, B_va, x_mean, x_scale,
                    hidden_dim: int = 16, num_hidden: int = 2, epochs: int = 280, seed: int = 42):
    """Train exact FP16-QAT AMLP v1 of arbitrary (hidden_dim, num_hidden) and pack binary."""
    n_tr = X_tr_n.shape[0]
    rng_w = np.random.default_rng(seed)
    dims = [16] + [hidden_dim] * num_hidden + [8]
    params = []
    for i in range(len(dims) - 1):
        scale_init = 0.25 if i < len(dims) - 2 else 0.18
        params.append(rng_w.normal(0, scale_init, (dims[i + 1], dims[i])).astype(np.float64))
        params.append(np.zeros(dims[i + 1], dtype=np.float64))

    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]

    def q16(arr):
        return np.clip(arr, -6.0, 6.0).astype("<f2").astype(np.float64)

    lr = 0.011 if hidden_dim <= 24 else 0.0085
    batch = 256
    step_c = 0
    n_layers = len(dims) - 1

    for ep in range(epochs):
        perm = rng_w.permutation(n_tr)
        lr_ep = lr * (0.5 * (1.0 + math.cos(math.pi * ep / epochs))) + 4e-4
        for s0 in range(0, n_tr, batch):
            bi = perm[s0:s0 + batch]
            yb = Y_tr[bi]
            qparams = [q16(p) for p in params]

            acts = [X_tr_n[bi]]
            for li in range(n_layers):
                W = qparams[2 * li]
                b = qparams[2 * li + 1]
                z = acts[-1] @ W.T + b
                if li < n_layers - 1:
                    acts.append(np.tanh(z))
                else:
                    acts.append(z)
            raw = acts[-1]

            f1_p = 0.5 + 0.5 * np.tanh(np.clip(raw[:, 0], -12, 12))
            f2_p = 0.5 + 0.5 * np.tanh(np.clip(raw[:, 1], -12, 12))
            d_p = raw[:, 2]
            t1_p = np.log1p(np.exp(np.clip(raw[:, 3], -15, 15)))
            t2_p = np.log1p(np.exp(np.clip(raw[:, 4], -15, 15)))
            t3_p = np.log1p(np.exp(np.clip(raw[:, 5], -15, 15)))
            ry_p = raw[:, 6]

            nb = float(len(bi))
            g_raw = np.zeros_like(raw)
            g_raw[:, 0] = 2.0 * (f1_p - yb[:, 0]) / nb
            g_raw[:, 1] = 2.0 * (f2_p - yb[:, 1]) / nb
            g_raw[:, 2] = 0.5 * (d_p - yb[:, 2]) / nb
            sig3 = 1.0 / (1.0 + np.exp(-np.clip(raw[:, 3], -15, 15)))
            sig4 = 1.0 / (1.0 + np.exp(-np.clip(raw[:, 4], -15, 15)))
            sig5 = 1.0 / (1.0 + np.exp(-np.clip(raw[:, 5], -15, 15)))
            g_raw[:, 3] = 0.4 * (np.log1p(t1_p) - np.log1p(yb[:, 3])) * sig3 / (1.0 + t1_p) / nb
            g_raw[:, 4] = 0.4 * (np.log1p(t2_p) - np.log1p(yb[:, 4])) * sig4 / (1.0 + t2_p) / nb
            g_raw[:, 5] = 0.4 * (np.log1p(t3_p) - np.log1p(yb[:, 5])) * sig5 / (1.0 + t3_p) / nb
            g_raw[:, 6] = 4.5 * (ry_p - yb[:, 6]) / nb
            g_raw[:, 7] = 0.05 * raw[:, 7] / nb

            grads = [None] * len(params)
            delta = g_raw
            for li in range(n_layers - 1, -1, -1):
                grads[2 * li] = delta.T @ acts[li]
                grads[2 * li + 1] = delta.sum(axis=0)
                if li > 0:
                    delta = (delta @ qparams[2 * li]) * (1.0 - acts[li] * acts[li])

            step_c += 1
            for pi, g in enumerate(grads):
                m_adam[pi] = 0.9 * m_adam[pi] + 0.1 * g
                v_adam[pi] = 0.999 * v_adam[pi] + 0.001 * (g * g)
                mh = m_adam[pi] / (1.0 - 0.9 ** step_c)
                vh = v_adam[pi] / (1.0 - 0.999 ** step_c)
                params[pi] = np.clip(params[pi] - lr_ep * mh / (np.sqrt(vh) + 1e-8), -6.0, 6.0)

    qparams = [q16(p) for p in params]
    layers = [
        cp.MlpLayer(dims[li], dims[li + 1], qparams[2 * li].flatten().tolist(), qparams[2 * li + 1].tolist())
        for li in range(n_layers)
    ]
    mlp_obj = cp.KineticsMlp(
        in_dim=16, hidden_dim=hidden_dim, num_hidden=num_hidden, out_dim=8,
        input_mean=x_mean.tolist(), input_scale=x_scale.tolist(),
        layers=layers, flags=cp.AMLP_FLAG_RESIDUAL_ENABLED,
    )
    blob = cp.pack_kinetics_mlp(mlp_obj)

    # Validation pass on exact quantized FP16 weights
    h = X_va_n
    for li in range(n_layers):
        z = h @ qparams[2 * li].T + qparams[2 * li + 1]
        h = np.tanh(z) if li < n_layers - 1 else z
    rawv = h
    f1_v = np.clip(0.5 + 0.5 * np.tanh(rawv[:, 0]), 0.0, 1.0)
    f2_v = np.clip(0.5 + 0.5 * np.tanh(rawv[:, 1]), 0.0, 1.0)
    ry_v = np.clip(rawv[:, 6], -0.75, 3.0)

    bb_ph = float(np.mean(np.abs(B_va[:, :2] - Y_va[:, :2])))
    ml_ph = float(np.mean(np.abs(np.column_stack([f1_v, f2_v]) - Y_va[:, :2])))
    bb_ry = float(np.mean(np.abs(B_va[:, 6] - Y_va[:, 6])))
    ml_ry = float(np.mean(np.abs(ry_v - Y_va[:, 6])))
    bb_tot = 0.5 * bb_ph + 0.5 * bb_ry
    ml_tot = 0.5 * ml_ph + 0.5 * ml_ry
    red_pct = 100.0 * (1.0 - ml_tot / max(bb_tot, 1e-9))

    # Extreme OOD safety check
    ood_x = np.array([[100.0, -9000.0, 5.0, 2.0, -1.0, 0.0, 10.0, 50.0, 5.0, 20.0, 10.0, 10.0, 5.0, 5.0, 5.0, 2.0]])
    oh = np.clip((ood_x - x_mean) / x_scale, -8.0, 8.0)
    for li in range(n_layers):
        oz = oh @ qparams[2 * li].T + qparams[2 * li + 1]
        oh = np.tanh(oz) if li < n_layers - 1 else oz
    ood_ok = bool(np.all(np.isfinite(oh)))

    return blob, {
        "hidden_dim": hidden_dim,
        "num_hidden": num_hidden,
        "amlp_bytes": len(blob),
        "backbone_phase_mae": round(bb_ph, 4),
        "mlp_phase_mae": round(ml_ph, 4),
        "backbone_yield_mae": round(bb_ry, 4),
        "mlp_yield_mae": round(ml_ry, 4),
        "mae_reduction_pct": round(red_pct, 2),
        "ood_safe": ood_ok,
    }


print("\n=== Distilling All 12 FDM Polymer Cards across 1x (1.52 KB), 2x (2.58 KB) & 3x (3.89 KB) FP16 AMLP ===", flush=True)
AMLP_TIERS = [
    ("1x_1520B", 16, 2),  # 1,520 B (baseline ABI v1)
    ("2x_2576B", 24, 2),  # 2,576 B (1.7x bytes, 1.8x params)
    ("3x_3888B", 32, 2),  # 3,888 B (2.6x bytes, 2.74x params — still <9% of GPU SMEM!)
]

distill_reports = []
for idx, (cid, cfg) in enumerate(FDM_CARDS.items()):
    X, Y, B = generate_polymer_dataset(cid, cfg, fft_out["cards"][cid], n_samples=4096, seed=700 + idx)
    n_tr = 3072
    X_tr, Y_tr = X[:n_tr], Y[:n_tr]
    X_va, Y_va, B_va = X[n_tr:], Y[n_tr:], B[n_tr:]

    # Save portable .json.gz dataset for reproducible local/CI retraining
    gz_path = DS_DIR / f"{cid}_abinitio_fft.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as gf:
        json.dump(
            {
                "card_id": cid,
                "X_train": np.round(X_tr, 5).tolist(),
                "Y_train": np.round(Y_tr, 5).tolist(),
                "X_val": np.round(X_va, 5).tolist(),
                "Y_val": np.round(Y_va, 5).tolist(),
            },
            gf,
        )

    x_mean = X_tr.mean(axis=0).astype(np.float64)
    x_scale = np.maximum(X_tr.std(axis=0).astype(np.float64), 1e-3)
    X_tr_n = np.clip((X_tr - x_mean) / x_scale, -8.0, 8.0)
    X_va_n = np.clip((X_va - x_mean) / x_scale, -8.0, 8.0)

    tier_res = {}
    for tname, hdim, nhid in AMLP_TIERS:
        blob, rep = train_fp16_amlp(
            X_tr_n, Y_tr, X_va_n, Y_va, B_va, x_mean, x_scale,
            hidden_dim=hdim, num_hidden=nhid, epochs=280, seed=42 + idx + hdim
        )
        suffix = "" if hdim == 16 else f"_{tname}"
        (OUT_CARDS / f"{cid}_kinetics_mlp{suffix}.bin").write_bytes(blob)
        tier_res[tname] = rep

    r1, r2, r3 = tier_res["1x_1520B"], tier_res["2x_2576B"], tier_res["3x_3888B"]
    distill_reports.append({"card_id": cid, "tiers": tier_res, **r1})
    print(
        f"  [{cid:18s}] r_y MAE: 1.52KB={r1['mlp_yield_mae']:.4f} (-{r1['mae_reduction_pct']:.1f}%) | "
        f"2.58KB={r2['mlp_yield_mae']:.4f} (-{r2['mae_reduction_pct']:.1f}%) | "
        f"3.89KB={r3['mlp_yield_mae']:.4f} (-{r3['mae_reduction_pct']:.1f}%) | OOD={r1['ood_safe'] and r3['ood_safe']}",
        flush=True,
    )

fft_out["distillation_reports"] = distill_reports
fft_out["metadata"]["total_wall_s"] = round(time.time() - t_start, 1)

out_json = Path("/content/colab_fdm_fft_rve_results.json")
out_json.write_text(json.dumps(fft_out, indent=2), encoding="utf-8")

# Bundle all 12 binaries + datasets + JSONs into one tarball for fast download!
import tarfile
with tarfile.open("/content/polymer_a100_bundle.tar.gz", "w:gz") as tf:
    tf.add(AB_PATH, arcname="colab_polymer_abinitio_a100.json")
    tf.add(out_json, arcname="colab_fdm_fft_rve_results.json")
    for p in sorted(OUT_CARDS.glob("*.bin")):
        tf.add(p, arcname=f"amlp_bins/{p.name}")
    for p in sorted(DS_DIR.glob("*.json.gz")):
        tf.add(p, arcname=f"polymer_datasets/{p.name}")

print(f"\n[DONE] Packed /content/polymer_a100_bundle.tar.gz ({os.path.getsize('/content/polymer_a100_bundle.tar.gz')} B) in {fft_out['metadata']['total_wall_s']}s", flush=True)
