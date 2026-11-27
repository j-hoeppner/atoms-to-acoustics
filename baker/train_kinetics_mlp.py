#!/usr/bin/env python3
"""
Deterministic FP16 Quantization-Aware Straight-Through (QAT-STE) Trainer
for the 16 -> 16 -> 16 -> 8 Per-Particle Microstructure & Yield Neural-ODE MLP.

Produces exact AMLP v1 binary payloads (`kinetics_mlp.bin`, 1,520 B) with
`AMLP_FLAG_RESIDUAL_ENABLED = 1` matching:
  - baker/schema.md §3
  - engine/shaders/common_3d.glsl (`evalKineticsMlp`)
  - engine/shaders/g2p2g.comp (`evalKineticsMlpSmem`, lines 545-555 & 635-657)

Supported alloys:
  1. fe_c          : 1080/1045 steel non-isothermal CCT (pearlite/ferrite/bainite +
                     Scheil additivity breakdown + carbon hardenability shift) +
                     Koistinen-Marburger martensite + tempering + grain growth +
                     CPFEM Lode/triaxiality/fiber-anisotropy & phase-composite yield.
  2. cu_sn_bronze  : Cu-Sn (0-28 wt% Sn) Scheil dendritic segregation / coring,
                     brittle delta-Cu41Sn11 embrittlement & homogenization annealing,
                     high-T beta/gamma quench retention, and alpha/delta Lode yield.
  3. fe_ti         : Tier-2 .tdb-free CSP intermetallic (0-55 at% Ti): ordered B2 FeTi
                     + brittle C14 Fe2Ti Laves competition kinetics + Rice-Thomson
                     slip-starved fracture & tension/compression yield asymmetry.

Dependency-light: runs in seconds on pure Python 3.12 stdlib (uses C-accelerated
`sum(map(mul, ...))` dot products), automatically uses NumPy when installed, and
optionally supports PyTorch (`--backend torch`).

Usage:
  python baker/train_kinetics_mlp.py --all --out-root cards
  python baker/train_kinetics_mlp.py --alloy fe_c --out cards/fe_c/kinetics_mlp.bin
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import operator
import random
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

BAKER_DIR = Path(__file__).resolve().parent
if str(BAKER_DIR) not in sys.path:
    sys.path.insert(0, str(BAKER_DIR))

import card_pack as cp  # noqa: E402

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False


# =============================================================================
# Exact IEEE-754 Binary16 Quantization & Shader Activation Helpers
# =============================================================================

_MUL = operator.mul
_PACK_E = struct.Struct("<e").pack
_UNPACK_E = struct.Struct("<e").unpack


def quantize_fp16_scalar(v: float) -> float:
    """Round a finite scalar to exact IEEE-754 binary16 precision."""
    if v > cp.FP16_MAX:
        v = cp.FP16_MAX
    elif v < cp.FP16_MIN:
        v = cp.FP16_MIN
    return _UNPACK_E(_PACK_E(v))[0]


def quantize_fp16_list(vals: Sequence[float]) -> List[float]:
    """Batch-round a flat sequence to exact IEEE-754 binary16."""
    n = len(vals)
    if HAS_NUMPY:
        arr = np.clip(np.asarray(vals, dtype=np.float64), cp.FP16_MIN, cp.FP16_MAX).astype("<f2")
        return arr.astype(np.float64).tolist()
    clamped = [cp.FP16_MAX if v > cp.FP16_MAX else (cp.FP16_MIN if v < cp.FP16_MIN else v) for v in vals]
    return list(struct.unpack(f"<{n}e", struct.pack(f"<{n}e", *clamped)))


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sigmoid(x: float) -> float:
    xc = _clamp(x, -20.0, 20.0)
    return 1.0 / (1.0 + math.exp(-xc))


def _softplus(x: float) -> float:
    if x > 20.0:
        return x
    if x < -20.0:
        return 0.0
    return math.log1p(math.exp(x))


def _exp_integrate(z: float, z_inf: float, tau_inv: float, dt: float) -> float:
    return z_inf + (z - z_inf) * math.exp(-max(tau_inv, 0.0) * max(dt, 0.0))


def _decode_shader_outputs(raw_out: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    Decode raw 8-element AMLP output exactly as engine/shaders/g2p2g.comp does:
      f1_inf = clamp(0.5 + 0.5 * tanh(y[0]), 0, 1)
      f2_inf = clamp(0.5 + 0.5 * tanh(y[1]), 0, 1)
      d_inf  = clamp(y[2], -4, 8)
      t1     = softplus(y[3])
      t2     = softplus(y[4])
      t3     = softplus(y[5])
      r_y    = clamp(y[6], -0.75, 3.0)
    """
    f1_inf = _clamp(0.5 + 0.5 * math.tanh(_clamp(raw_out[0], -20.0, 20.0)), 0.0, 1.0)
    f2_inf = _clamp(0.5 + 0.5 * math.tanh(_clamp(raw_out[1], -20.0, 20.0)), 0.0, 1.0)
    d_inf = _clamp(raw_out[2], -4.0, 8.0)
    t1 = _softplus(raw_out[3])
    t2 = _softplus(raw_out[4])
    t3 = _softplus(raw_out[5])
    r_y = _clamp(raw_out[6], -0.75, 3.0)
    return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y


# =============================================================================
# High-Fidelity Non-Isothermal Physical Reference Models & Analytic Backbones
# =============================================================================
# Input vector x[0..15] (locked to baker/schema.md §3.4 & engine/shaders/g2p2g.comp):
#   0: T [K]               1: dT_dt [K/s]          2: x_alloy [card unit]
#   3: f_1                 4: f_2                  5: f_3
#   6: ln_d_um             7: ln_rho_disl          8: eps_p
#   9: log_eps_dot        10: p_hydro [GPa]       11: sigma_vM [GPa]
#  12: cos_3theta_L       13: texture_s           14: fiber_align_sq
#  15: D_damage
#
# Target physical tuple (7 quantities mapped into 8 MLP channels):
#   (f1_inf, f2_inf, d_inf, t1, t2, t3, r_y)


def _fec_analytic_backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    Exact Python mirror of engine/shaders/g2p2g.comp::stepAnalyticSteelKinetics
    (single-nose JMAK pearlite + KM martensite, static grain size, zero yield residual).
    """
    T, _dTdt, xC, f1, f2, f3, ln_d = x[0], x[1], x[2], x[3], x[4], x[5], x[6]
    xC = _clamp(xC, 0.0, 2.0)
    f_sum = max(f1 + f2 + f3, 1e-6)
    fA, fM, fP = _clamp(f1 / f_sum, 0.0, 1.0), _clamp(f2 / f_sum, 0.0, 1.0), _clamp(f3 / f_sum, 0.0, 1.0)

    A1 = 1000.15
    Ms = max(812.15 - 423.0 * xC, 250.0)
    _, f_aust_eq, _, _ = cp.fec_equilibrium_fractions(T, xC)

    if T >= A1:
        return f_aust_eq, 0.0, ln_d, 2.0, 2.0, 0.0, 0.0
    if T < Ms:
        km = 1.0 - math.exp(-0.011 * max(Ms - T, 0.0))
        pool = fA + fM
        t_mart = max(fM, pool * km)
        return max(pool - t_mart, 0.0), t_mart, ln_d, 10.0, 10.0, 0.0, 0.0

    # Between Ms and A1: single-nose pearlite JMAK (ignores bainite, C-hardenability, Scheil breakdown, tempering)
    T_nose = 823.15
    tau_nose = 0.85
    jmak_n = 2.5
    q_over_r = 135000.0 / 8.3144626
    dT_nose = A1 - T_nose
    B_nuc = q_over_r * (dT_nose ** 3) / (3.0 * T_nose - A1)
    dT_und = max(A1 - T, 2.0)
    arg = q_over_r * (1.0 / T - 1.0 / T_nose) + B_nuc * (1.0 / (T * dT_und * dT_und) - 1.0 / (T_nose * dT_nose * dT_nose))
    tau_base = (math.exp(-max(arg, -10.0)) / tau_nose) if arg < 30.0 else 0.0
    u_prog = max(-math.log(max(1.0 - fP, 1e-4)), 1e-4)
    tau_p = jmak_n * (u_prog ** ((jmak_n - 1.0) / jmak_n)) * tau_base
    return 0.0, fM, ln_d, min(tau_p, 15.0), 0.0, 0.0, 0.0


def _fec_reference_physics(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    High-fidelity non-isothermal Fe-C reference (1080/1045 steel):
      - Carbon-dependent hardenability & dual pearlite/bainite CCT noses
      - Non-isothermal Scheil additivity breakdown (cooling-rate incubation delay)
      - Grain-size-dependent pearlite nucleation (prior austenite d_gamma)
      - Athermal Koistinen-Marburger martensite preserving pearlite pool (1 - f3)
      - Martensite tempering relaxation in [420, 750 K]
      - Austenite grain growth (above A1) + DRX grain refinement
      - CPFEM-calibrated phase-composite + Hall-Petch + Taylor + Lode + fiber yield residual
    """
    (T, dTdt, xC, f1, f2, f3, ln_d, ln_rho, eps_p, log_edot,
     p_hydro, sig_vm, lode, tex_s, align_sq, dmg) = x

    xC = _clamp(xC, 0.0, 1.5)
    f_sum = max(f1 + f2 + f3, 1e-6)
    fA = _clamp(f1 / f_sum, 0.0, 1.0)
    fM = _clamp(f2 / f_sum, 0.0, 1.0)
    fP = _clamp(f3 / f_sum, 0.0, 1.0)
    pool = _clamp(fA + fM, 0.0, 1.0)

    A1 = 1000.15
    Ms = max(812.15 - 423.0 * xC, 300.0)

    # Smooth regime switches for FP16-friendly Neural-ODE continuity
    w_aust = _smoothstep(A1 - 12.0, A1 + 22.0, T)
    w_mart = 1.0 - _smoothstep(Ms - 18.0, Ms + 14.0, T)
    w_mid = max(0.0, 1.0 - w_aust - w_mart)

    # 1. Spike-free conservative equilibrium phase targets (f1_inf + f2_inf <= 1.0):
    #    - f1_inf is a single smooth step at A1 (0 below A1, 1 above A1 -> zero spike at Ms!)
    #    - Below Ms: f2_inf = pool = 1 - f3 while t1 = t2 = rate_km(T), conserving f3 identically
    #      at every exponential-integrator substep!
    km = 1.0 - math.exp(-0.011 * max(Ms - T, 0.0))
    # Tempering window [420..760 K]: untempered martensite relaxes partially toward tempered ferrite+carbide
    w_temper = _smoothstep(410.0, 480.0, T) * (1.0 - _smoothstep(740.0, 820.0, T))
    temper_target_m = fM * (1.0 - 0.30 * w_temper * (1.0 - _smoothstep(-10.0, -80.0, dTdt)))

    f1_inf = w_aust * 0.995
    f2_inf = w_mart * (pool * (1.0 - 0.03 * fP)) + w_mid * temper_target_m
    if f1_inf + f2_inf > 0.999:
        sc = 0.999 / (f1_inf + f2_inf)
        f1_inf *= sc
        f2_inf *= sc

    # 2. Non-isothermal CCT transformation rates (pearlite + bainite + Scheil breakdown)
    # Pearlite nose shifts with carbon hardenability & prior austenite grain size
    t_nose_p = 830.0 - 25.0 * xC
    d_scale = math.exp(_clamp(0.30 * (ln_d - 3.0), -0.7, 0.7))
    c_harden = 0.65 + 0.55 * xC  # Higher C slows pearlite nose (more hardenable)
    gauss_p = math.exp(-0.5 * ((T - t_nose_p) / 68.0) ** 2)
    # Bainite nose near 695 K (secondary peak below pearlite nose)
    t_nose_b = 695.0 - 45.0 * xC
    gauss_b = 0.45 * math.exp(-0.5 * ((T - t_nose_b) / 52.0) ** 2)

    # Scheil additivity breakdown + true JMAK Avrami incubation delay (n = 2.5):
    # Low initial nucleation rate at fP = 0 prevents spurious pearlite during rapid Leidenfrost quench
    # (even under FP16 T_cached_K dT/dt quantization), then accelerates once pearlite nucleates!
    cool_rate = max(-dTdt, 0.0)
    scheil_supp = 1.0 / (1.0 + (cool_rate / 180.0) ** 1.8)
    avrami_boost = 0.015 + 2.30 * (_clamp(fP, 0.0, 1.0) ** 0.70)
    rate_cct = ((1.20 * gauss_p + 0.45 * gauss_b) / (c_harden * d_scale)) * scheil_supp * avrami_boost

    # Below Ms: fast Koistinen-Marburger shear rate (non-zero floor 0.12*14 = 1.68 s^-1 ensures
    # exponential convergence of retained austenite to f_mart > 0.95 at the quenched face, while
    # contractionary f2_inf <= pool*(1 - 0.03*fP) keeps pure pearlite strictly stable!)
    rate_km = 14.0 * (km ** 1.1) * (0.12 + 0.88 * _smoothstep(0.01, 0.25, fA))
    # Above A1: re-austenitization
    rate_aust = 2.2
    # Tempering relaxation rate in [420..760 K] when holding/heating martensite
    rate_temper = 0.35 * w_temper * _smoothstep(0.05, 0.40, fM) * (1.0 - _smoothstep(20.0, 120.0, cool_rate))

    t1 = _clamp(w_aust * rate_aust + w_mid * rate_cct + w_mart * rate_km, 0.002, 14.0)
    t2 = _clamp(w_aust * rate_aust + w_mid * rate_temper + w_mart * rate_km, 0.002, 14.0)

    # 3. Equilibrium log-grain-size target (austenite coarsening above A1, DRX refinement under hot strain)
    drx_refine = 1.15 * _smoothstep(0.05, 0.45, eps_p) * (0.5 + 0.5 * _smoothstep(-2.0, 4.0, log_edot))
    d_inf = _clamp(2.85 + 1.85 * _smoothstep(980.0, 1450.0, T) - drx_refine - 0.35 * fM, 0.8, 5.6)
    t3 = _clamp(0.01 + 0.65 * _smoothstep(950.0, 1380.0, T) + 0.40 * _smoothstep(0.05, 0.5, eps_p), 0.005, 3.0)

    # 4. CPFEM-calibrated yield multiplier residual r_y (relative to pearlite backbone Y0 = 550 MPa)
    # Phase composite: austenite ~ 0.38x, ferrite/pearlite ~ 1.0x, martensite ~ (1.73 + 2.27*sqrt(xC))x
    y_mart_rel = 1.65 + 1.15 * math.sqrt(max(xC, 0.05))
    y_phase = 0.38 * fA + y_mart_rel * fM + (0.62 + 0.48 * min(xC / 0.77, 1.2)) * fP
    # Thermal softening (Zerilli-Armstrong BCC/FCC blend)
    t_soft = 1.0 - 0.58 * _smoothstep(350.0, 1250.0, T)
    # Hall-Petch grain boundary + Taylor dislocation forest
    hp_delta = 0.22 * (math.exp(-0.5 * _clamp(ln_d - 3.0, -1.5, 2.0)) - 1.0)
    disl_delta = 0.14 * _clamp((ln_rho - 26.0) / 4.0, -1.0, 1.5)
    # Multiaxial Lode angle (BCC/BCT tension-compression asymmetry + Hosford shear drop) & triaxiality
    lode_term = -0.08 * lode + 0.05 * (lode * lode - 0.5)
    # Fiber / rolling texture anisotropy (CPFEM Lankford shift)
    fiber_term = 0.16 * _clamp(tex_s, 0.0, 1.0) * (2.0 * _clamp(align_sq, 0.0, 1.0) - 0.67)
    # Damage softening
    dmg_term = -0.55 * _clamp(dmg, 0.0, 1.0)

    r_y = _clamp(y_phase * t_soft - 1.0 + hp_delta + disl_delta + lode_term + fiber_term + dmg_term, -0.70, 2.50)
    return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y


def _cusn_analytic_backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """Static Cu-Sn equilibrium lever-rule backbone (no Scheil coring, no annealing kinetics, r_y = 0)."""
    T, _dTdt, x_sn, _f1, _f2, _f3, ln_d = x[0], x[1], x[2], x[3], x[4], x[5], x[6]
    _, f_beta, _, f_delta = cp.cu_sn_equilibrium_fractions(T, _clamp(x_sn, 0.0, 28.0))
    return f_beta, f_delta, ln_d, 0.2, 0.2, 0.0, 0.0


def _cusn_reference_physics(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    High-fidelity non-isothermal Cu-Sn Bronze reference (0-28 wt% Sn):
      - Phase slots: f_1 = high-T beta/gamma, f_2 = brittle delta-Cu41Sn11, f_3 = ductile alpha-Cu(Sn)
      - Scheil dendritic microsegregation: rapid casting cooling pushes effective alpha solubility
        down from 13.5 wt% Sn (equilibrium) to ~9.2 wt% Sn, raising as-cast delta fraction
      - Homogenization annealing in [650..785 K] dissolves excess Scheil delta back toward equilibrium
      - Rapid quench from > 850 K retains metastable high-T beta (traditional bronze cymbal quench)
      - Alpha/delta composite + Hall-Petch + Lode + fiber texture + brittle delta triaxiality yield residual
    """
    (T, dTdt, x_sn, f1, f2, f3, ln_d, ln_rho, eps_p, log_edot,
     p_hydro, sig_vm, lode, tex_s, align_sq, dmg) = x

    x_sn = _clamp(x_sn, 0.0, 28.0)
    cool_rate = max(-dTdt, 0.0)
    w_high_t = _smoothstep(775.0, 865.0, T)

    # Effective alpha solubility shifts with cooling rate (Scheil dendritic segregation)
    scheil_shift = 4.2 * (1.0 - 1.0 / (1.0 + (cool_rate / 35.0) ** 1.1))
    x_alpha_eff = 13.5 - scheil_shift  # 13.5 wt% equilibrium -> 9.3 wt% rapid cast
    delta_pot = _clamp((x_sn - x_alpha_eff) / (32.6 - x_alpha_eff), 0.0, 0.92)

    # Rapid quench from high-T beta retains partial beta fraction below 793 K
    quench_retain = _smoothstep(40.0, 220.0, cool_rate) * _clamp(f1, 0.0, 1.0)
    f1_inf = w_high_t * min(0.95, delta_pot * 1.15) + (1.0 - w_high_t) * (0.65 * quench_retain * delta_pot)
    f2_inf = (1.0 - w_high_t) * max(0.0, delta_pot - 0.65 * quench_retain * delta_pot)
    if f1_inf + f2_inf > 0.995:
        sc = 0.995 / (f1_inf + f2_inf)
        f1_inf *= sc
        f2_inf *= sc

    # Eutectoid JMAK nose near 710 K + high-T homogenization diffusion
    gauss_eut = math.exp(-0.5 * ((T - 710.0) / 85.0) ** 2)
    diff_mob = _smoothstep(520.0, 850.0, T)
    scheil_supp = 1.0 / (1.0 + (cool_rate / 120.0) ** 1.2)
    t1 = _clamp(0.02 + (1.6 * gauss_eut + 1.2 * w_high_t) * scheil_supp, 0.01, 6.0)
    t2 = _clamp(0.01 + (1.4 * gauss_eut + 0.75 * diff_mob) * scheil_supp, 0.01, 6.0)

    # Grain growth & dynamic recrystallization
    drx = 1.05 * _smoothstep(0.04, 0.40, eps_p)
    d_inf = _clamp(3.2 + 1.5 * _smoothstep(650.0, 1020.0, T) - 0.55 * f2 - drx, 1.0, 5.5)
    t3 = _clamp(0.01 + 0.55 * _smoothstep(680.0, 1020.0, T) + 0.35 * _smoothstep(0.04, 0.4, eps_p), 0.005, 3.0)

    # Yield residual relative to 20 wt% Sn bell bronze backbone (240 MPa)
    # 10% Sn alpha (~145 MPa -> 0.60x), 20% Sn bell (~240 MPa -> 1.0x), 25% Sn delta (~310 MPa -> 1.30x)
    y_comp = 0.52 + 0.022 * x_sn + 0.68 * f2 - 0.22 * f1
    t_soft = 1.0 - 0.62 * _smoothstep(380.0, 1040.0, T)
    hp_delta = 0.18 * (math.exp(-0.5 * _clamp(ln_d - 3.2, -1.5, 2.0)) - 1.0)
    disl_delta = 0.12 * _clamp((ln_rho - 25.0) / 4.0, -1.0, 1.5)
    # Brittle delta-network tension embrittlement (negative p_hydro = tension)
    tens_triax = _clamp(-p_hydro / max(sig_vm, 0.08), 0.0, 2.5)
    delta_embit = -0.38 * _smoothstep(0.30, 0.68, f2) * _smoothstep(0.25, 1.5, tens_triax)
    lode_term = -0.06 * lode * (0.3 + 0.7 * f2)
    fiber_term = 0.14 * _clamp(tex_s, 0.0, 1.0) * (2.0 * _clamp(align_sq, 0.0, 1.0) - 0.67)
    dmg_term = -0.50 * _clamp(dmg, 0.0, 1.0)

    r_y = _clamp(y_comp * t_soft - 1.0 + hp_delta + disl_delta + delta_embit + lode_term + fiber_term + dmg_term, -0.70, 2.20)
    return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y


def _feti_analytic_backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """Static Fe-Ti equilibrium lever-rule backbone (no Laves/B2 ordering kinetics, isotropic J2 r_y = 0)."""
    T, _dTdt, x_ti, _f1, _f2, _f3, ln_d = x[0], x[1], x[2], x[3], x[4], x[5], x[6]
    _, f_b2, _, f_laves = cp.feti_equilibrium_fractions(T, _clamp(x_ti, 0.0, 55.0))
    return f_b2, f_laves, ln_d, 0.2, 0.2, 0.0, 0.0


def _feti_reference_physics(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    High-fidelity non-isothermal Tier-2 CSP Fe-Ti reference (0-55 at% Ti):
      - Phase slots: f_1 = ordered B2 FeTi (50 at% Ti), f_2 = C14 Fe2Ti Laves (33.3 at% Ti),
                     f_3 = disordered BCC alpha-Fe(Ti) / beta-Ti
      - Non-isothermal Laves C14 vs B2 FeTi solidification & aging competition:
        rapid cooling suppresses topologically-close-packed C14 Laves nucleation relative to B2/BCC
      - Rice-Thomson slip-starved fracture & tension/compression yield asymmetry:
        B2 FeTi has only 3 <001>{110} slip systems (< 5 von Mises) and high gamma_usf/gamma_s ~ 0.69.
        Compression reaches 1230-1800 MPa while tensile triaxiality + C14 Laves triggers sharp
        slip-starved cleavage softening (r_y down to -0.65).
    """
    (T, dTdt, x_ti, f1, f2, f3, ln_d, ln_rho, eps_p, log_edot,
     p_hydro, sig_vm, lode, tex_s, align_sq, dmg) = x

    x_ti = _clamp(x_ti, 0.0, 55.0)
    cool_rate = max(-dTdt, 0.0)
    f_liq, f_b2_eq, _, f_laves_eq = cp.feti_equilibrium_fractions(T, x_ti)

    # Sluggish C14 Laves nucleation under rapid cooling suppresses C14 relative to metastable BCC/B2
    laves_supp = 1.0 / (1.0 + (cool_rate / 90.0) ** 1.15)
    f2_inf = _clamp(f_laves_eq * (0.45 + 0.55 * laves_supp), 0.0, 0.98)
    # Near 50 at% Ti, B2 ordering is fast (CsCl short-range jump)
    b2_order = 1.0 - 0.18 * _smoothstep(1200.0, 1580.0, T)
    f1_inf = _clamp(f_b2_eq * b2_order * (1.0 - f_liq), 0.0, 0.99 - f2_inf)

    # Ordering & precipitation kinetics (peak mobility in 950-1500 K)
    mob = _smoothstep(650.0, 1150.0, T) * (1.0 - 0.5 * f_liq)
    t1 = _clamp(0.015 + 2.4 * mob * (0.4 + 0.6 * laves_supp), 0.01, 8.0)
    t2 = _clamp(0.008 + 1.15 * mob * laves_supp, 0.005, 6.0)

    # Grain size evolution (fine eutectic grains near 15 at% Ti, coarser single-phase B2)
    eut_fine = 0.65 * math.exp(-0.5 * ((x_ti - 15.0) / 8.0) ** 2)
    d_inf = _clamp(2.9 + 1.4 * _smoothstep(1050.0, 1550.0, T) - eut_fine - 0.45 * f2, 0.8, 5.2)
    t3 = _clamp(0.008 + 0.50 * _smoothstep(1000.0, 1500.0, T), 0.005, 3.0)

    # Rice-Thomson slip-starved yield & tension/compression asymmetry (relative to 1230 MPa B2 FeTi)
    # Phase base: alpha-Fe(Ti) ~ 0.42x, B2 FeTi ~ 1.00x, C14 Laves compressive ~ 1.48x
    y_phase = 0.42 * _clamp(1.0 - f1 - f2, 0.0, 1.0) + 1.00 * f1 + 1.48 * f2
    # High-T ductile-to-brittle transition above ~950 K softens flow stress
    t_soft = 1.0 - 0.55 * _smoothstep(780.0, 1520.0, T)
    # Pressure/triaxiality + Lode tension/compression asymmetry (Rice-Thomson cleavage!)
    # Positive p_hydro = compression (suppresses cleavage), negative p_hydro = tension (triggers slip-starved cleavage)
    intermet_frac = _clamp(f1 + 1.35 * f2, 0.0, 1.35)
    dbtt_brittle = 1.0 - _smoothstep(850.0, 1150.0, T)
    tens_triax = _clamp(-p_hydro / max(sig_vm, 0.10), -2.0, 2.5)
    comp_boost = 0.20 * _smoothstep(0.2, 2.0, -tens_triax) * intermet_frac
    rice_thomson_drop = -0.58 * _smoothstep(0.10, 1.35, tens_triax) * dbtt_brittle * min(intermet_frac, 1.0)
    lode_asym = -0.14 * lode * dbtt_brittle * min(intermet_frac, 1.0)
    # Cubic elastic/slip anisotropy (Zener A = 0.676 < 1: [001] weakest in tension, [111] stiffest)
    cubic_aniso = -0.18 * _clamp(tex_s, 0.0, 1.0) * (2.0 * _clamp(align_sq, 0.0, 1.0) - 0.67) * dbtt_brittle
    hp_delta = 0.16 * (math.exp(-0.5 * _clamp(ln_d - 2.9, -1.5, 2.0)) - 1.0)
    dmg_term = -0.60 * _clamp(dmg, 0.0, 1.0)

    r_y = _clamp(
        y_phase * t_soft - 1.0 + comp_boost + rice_thomson_drop + lode_asym + cubic_aniso + hp_delta + dmg_term,
        -0.72,
        2.20,
    )
    return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y


# =============================================================================
# Diverse Material Library Physics Models (11 New Cards: FDM, Woods, Ceramics,
# Glass, Stainless 304, Li-ion NMC811 Cathode)
# =============================================================================

DIVERSE_CARD_IDS: Tuple[str, ...] = (
    "pla_fdm",
    "petg_fdm",
    "abs_fdm",
    "pa_cf_fdm",
    "oak_wood",
    "spruce_wood",
    "porcelain_industrial",
    "stoneware_handmade",
    "soda_lime_glass",
    "stainless_304",
    "nmc811_cathode",
)

ALL_TRAINABLE_CARD_IDS: Tuple[str, ...] = ("fe_c", "cu_sn_bronze", "fe_ti") + DIVERSE_CARD_IDS


def _make_fdm_polymer_models(
    t_g: float,
    t_m: float,
    z_ratio: float,
    tg_drop: float,
    x_is_cf: bool = False,
) -> Tuple[
    Callable[[Sequence[float]], Tuple[float, float, float, float, float, float, float]],
    Callable[[Sequence[float]], Tuple[float, float, float, float, float, float, float]],
]:
    """
    Build isotropic analytic backbone + anisotropic FDM polymer reference model:
      - Input #14 align_sq = (n · e_max)^2 where n is the FDM build-layer normal (+Z):
          align_sq = 0 -> XY filament pull (1.00 * sigma_XY)
          align_sq = 1 -> Z inter-layer adhesion (z_ratio * sigma_XY)
      - Sharp viscoelastic softening above glass transition T_g -> melt T_m
      - Phase slots: f1 = rubbery/softened amorphous, f2 = glassy solid, f3 = crystalline/CF
    """
    def backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
        T, ln_d = x[0], x[6]
        f_glass = 1.0 - _smoothstep(t_g - 15.0, t_g + 15.0, T)
        return 1.0 - f_glass, f_glass, ln_d, 0.2, 0.2, 0.0, 0.0

    def reference(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
        (T, dTdt, x_val, _f1, _f2, _f3, ln_d, _ln_rho, eps_p, _log_edot,
         p_hydro, sig_vm, _lode, tex_s, align_sq, dmg) = x

        align_sq = _clamp(align_sq, 0.0, 1.0)
        tex_s = _clamp(tex_s, 0.0, 1.0)
        dmg = _clamp(dmg, 0.0, 1.0)
        cool_rate = max(-dTdt, 0.0)

        w_tg = _smoothstep(t_g - 12.0, t_g + 22.0, T)
        w_tm = _smoothstep(t_m - 18.0, t_m + 18.0, T)
        # Crystalline / fiber baseline occupies f3
        if x_is_cf:
            f_cf = _clamp(x_val / 100.0, 0.0, 0.28)
            f3_base = f_cf + 0.12 * (1.0 - w_tm)
        else:
            # Slow cooling increases semi-crystalline fraction slightly
            cryst_boost = 0.08 / (1.0 + (cool_rate / 40.0) ** 1.2)
            f3_base = _clamp(0.05 + 0.18 * _clamp(x_val, 0.0, 1.0) + cryst_boost, 0.03, 0.30) * (1.0 - w_tm)

        avail = max(0.0, 0.995 - f3_base)
        f2_inf = avail * (1.0 - w_tg)
        f1_inf = avail * w_tg * (1.0 - 0.85 * w_tm)

        # WLF-like segmental relaxation accelerates sharply above T_g
        wlf_mob = 0.05 + 3.2 * _smoothstep(t_g - 20.0, t_g + 35.0, T)
        t1 = _clamp(wlf_mob, 0.02, 6.0)
        t2 = _clamp(0.85 * wlf_mob, 0.02, 6.0)

        # Effective inter-bead craze/spherulite scale
        d_inf = _clamp(3.1 + 0.7 * w_tg - 0.45 * _smoothstep(0.02, 0.25, eps_p), 1.4, 4.8)
        t3 = _clamp(0.03 + 0.8 * w_tg, 0.01, 2.5)

        # True FDM directional yield: XY (align_sq=0) -> 1.0, Z-layer (align_sq=1) -> z_ratio
        # Built-in layer anisotropy always responds to input #14 (n.e_max)^2; tex_s gives small weld polish
        z_eff = _clamp(z_ratio + 0.02 * (tex_s - 0.5), 0.28, 0.85)
        dir_mul = 1.0 - (1.0 - z_eff) * align_sq

        # CF loading modulation in XY for PA12-CF (exact 1.0 at x_ref = 15 wt% CF)
        if x_is_cf:
            cf_mod = 1.0 + 0.014 * (_clamp(x_val, 0.0, 25.0) - 15.0) * (1.0 - align_sq)
        else:
            cf_mod = 1.0 + 0.06 * (_clamp(x_val, 0.0, 1.0) - 0.5)

        # Sharp viscoelastic yield collapse across T_g
        t_soft = 1.0 - tg_drop * w_tg - (0.90 - tg_drop) * _smoothstep(t_g + 25.0, t_m + 10.0, T)
        t_soft = _clamp(t_soft, 0.12, 1.05)

        # Polymer pressure sensitivity (compression strengthens, Z-tension promotes delamination)
        tens_triax = _clamp(-p_hydro / max(sig_vm, 0.05), 0.0, 2.0)
        press_term = 0.07 * _clamp(p_hydro, -0.4, 0.8) - 0.06 * align_sq * tens_triax
        dmg_term = -0.58 * dmg

        r_y = _clamp(dir_mul * cf_mod * t_soft - 1.0 + press_term + dmg_term, -0.74, 2.50)
        return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y

    return reference, backbone


def _make_wood_models(
    t_char: float,
    y_backbone_mpa: float,
    sigma_par_mpa: float,
    sigma_perp_mpa: float,
) -> Tuple[
    Callable[[Sequence[float]], Tuple[float, float, float, float, float, float, float]],
    Callable[[Sequence[float]], Tuple[float, float, float, float, float, float, float]],
]:
    """
    Build orthotropic timber models (Oak / Spruce):
      - Input #14 align_sq = (n · e_max)^2 where n is the longitudinal grain axis (L):
          align_sq = 1 -> along grain (sigma_parallel)
          align_sq = 0 -> cross-grain cleavage/splitting (sigma_perp)
      - Composition x_alloy = moisture content MC [wt%, 0..30], reference 12% MC
      - Phase slots: f1 = dehydrated/hemicellulose-softened wood, f2 = intact lignocellulose, f3 = char (> T_char)
    """
    mult_par = min(4.0, sigma_par_mpa / y_backbone_mpa)
    mult_perp = max(0.25, sigma_perp_mpa / y_backbone_mpa)

    def backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
        T, ln_d = x[0], x[6]
        f_intact = 1.0 - _smoothstep(t_char - 30.0, t_char + 30.0, T)
        return 0.0, f_intact, ln_d, 0.15, 0.15, 0.0, 0.0

    def reference(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
        (T, _dTdt, mc_pct, _f1, _f2, _f3, ln_d, _ln_rho, _eps_p, _log_edot,
         p_hydro, sig_vm, _lode, _tex_s, align_sq, dmg) = x

        align_sq = _clamp(align_sq, 0.0, 1.0)
        mc = _clamp(mc_pct, 0.0, 30.0)
        dmg = _clamp(dmg, 0.0, 1.0)

        w_dry = _smoothstep(365.0, 440.0, T)
        w_char = _smoothstep(t_char - 32.0, t_char + 36.0, T)

        f2_inf = _clamp((1.0 - w_dry) * (1.0 - w_char) * 0.98, 0.0, 0.99)
        f1_inf = _clamp(w_dry * (1.0 - w_char) * 0.95, 0.0, 0.99 - f2_inf)

        # Pyrolysis & dehydration kinetics accelerate above 373 K and surge at T_char
        t1 = _clamp(0.03 + 0.85 * w_dry + 2.2 * w_char, 0.02, 5.0)
        t2 = _clamp(0.02 + 0.65 * w_dry + 2.5 * w_char, 0.02, 5.0)
        d_inf = _clamp(3.6 - 0.9 * w_char, 1.5, 4.6)
        t3 = _clamp(0.01 + 0.55 * w_char, 0.01, 2.0)

        # Smooth Hankinson-like grain strength law spanning exact [mult_perp, mult_par]
        dir_mult = mult_perp + (mult_par - mult_perp) * (align_sq ** 1.75)

        # Moisture effect (12% MC reference): wetter wood softens (~1.4% per % MC)
        mc_mod = _clamp(1.0 - 0.014 * (mc - 12.0), 0.70, 1.18)

        # Thermal softening + sharp pyrolysis loss across T_char
        t_soft = _clamp(1.0 - 0.26 * _smoothstep(355.0, 480.0, T) - 0.66 * w_char, 0.10, 1.05)

        # Compression across/along fibers vs tensile splitting cleavage
        tens_triax = _clamp(-p_hydro / max(sig_vm, 0.04), 0.0, 2.0)
        split_pen = -0.14 * (1.0 - align_sq) * tens_triax
        dmg_scale = 1.0 - 0.72 * dmg

        y_eff_mult = dir_mult * mc_mod * t_soft * dmg_scale + split_pen
        r_y = _clamp(y_eff_mult - 1.0, -0.75, 2.98)
        return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y

    return reference, backbone


def _porcelain_backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    T, ln_d = x[0], x[6]
    f_vit = 1.0 - _smoothstep(1480.0, 1620.0, T)
    return 0.0, f_vit, ln_d, 0.1, 0.1, 0.0, 0.0


def _porcelain_reference(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    Industrial Vitrified Porcelain (<0.5% porosity, E=70 GPa, sigma_f=75 MPa, T_fire=1573 K):
      - Strong brittle tension/compression asymmetry (p_hydro > 0 boosts compressive yield up to ~3.5x)
      - Minimal porosity scatter (x_alloy in [0, 2] % porosity, ref 0.3%)
      - Softening only approaching firing temperature T_fire = 1573 K
    """
    (T, _dTdt, por_pct, _f1, _f2, _f3, ln_d, _ln_rho, _eps_p, _log_edot,
     p_hydro, sig_vm, lode, _tex_s, _align_sq, dmg) = x

    por = _clamp(por_pct, 0.0, 2.5)
    dmg = _clamp(dmg, 0.0, 1.0)
    w_soft = _smoothstep(1250.0, 1580.0, T)
    w_melt = _smoothstep(1560.0, 1730.0, T)

    # Phase slots: f1 = softened silicate glass, f2 = vitrified glassy-quartz matrix, f3 = mullite needles (~0.24)
    f3_mull = 0.24 * (1.0 - w_melt)
    avail = max(0.0, 0.995 - f3_mull)
    f1_inf = avail * w_soft * (1.0 - 0.8 * w_melt)
    f2_inf = avail * (1.0 - w_soft)

    t1 = _clamp(0.02 + 1.8 * w_soft, 0.01, 4.0)
    t2 = _clamp(0.02 + 1.5 * w_soft, 0.01, 4.0)
    d_inf = _clamp(1.6 + 0.5 * w_soft, 0.8, 3.2)
    t3 = _clamp(0.01 + 0.4 * w_soft, 0.01, 2.0)

    # Ryshkewitch porosity law (tight industrial QC, ref 0.3%) + Griffith flaw size
    por_mod = math.exp(-0.075 * (por - 0.3))
    flaw_mod = 1.0 - 0.06 * _clamp(ln_d - 1.6, -1.5, 2.5)
    t_soft = _clamp(1.0 - 0.72 * w_soft, 0.18, 1.0)

    # Brittle ceramic Mohr-Coulomb / Griffith compression boost vs tensile cleavage
    comp_boost = 2.15 * _smoothstep(0.05, 0.90, p_hydro)
    tens_drop = -0.22 * _smoothstep(0.15, 1.2, -p_hydro / max(sig_vm, 0.06))
    lode_term = -0.08 * _clamp(lode, -1.0, 1.0)
    dmg_term = -0.72 * dmg

    r_y = _clamp((por_mod * flaw_mod * t_soft + comp_boost) - 1.0 + tens_drop + lode_term + dmg_term, -0.74, 2.60)
    return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y


def _stoneware_backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    T, ln_d = x[0], x[6]
    f_cer = 1.0 - _smoothstep(1400.0, 1560.0, T)
    return 0.0, f_cer, ln_d, 0.1, 0.1, 0.0, 0.0


def _stoneware_reference(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    Handmade Wheel-Thrown Stoneware Mug (~5% porosity, E=52 GPa, sigma_f=42 MPa, T_fire=1493 K):
      - Strong Ryshkewitch porosity knockdown across x_alloy in [1, 12]% porosity (ref 5.0%)
      - High microstructural pore/grog flaw variability via ln_d_um (Griffith 1/sqrt(d))
      - Subtle wheel-throwing swirl lamination anisotropy via (n · e_max)^2 (~14%)
      - Brittle compression/tension asymmetry + high damping pore crushing under compression
    """
    (T, _dTdt, por_pct, _f1, _f2, _f3, ln_d, _ln_rho, _eps_p, _log_edot,
     p_hydro, sig_vm, lode, _tex_s, align_sq, dmg) = x

    por = _clamp(por_pct, 1.0, 12.0)
    align_sq = _clamp(align_sq, 0.0, 1.0)
    dmg = _clamp(dmg, 0.0, 1.0)
    w_soft = _smoothstep(1180.0, 1500.0, T)
    w_melt = _smoothstep(1480.0, 1660.0, T)

    # Phase slots: f1 = softened silicate glass, f2 = sintered stoneware body, f3 = quartz/grog + open pores
    f3_grog = _clamp(0.22 + 0.012 * por, 0.20, 0.38) * (1.0 - w_melt)
    avail = max(0.0, 0.995 - f3_grog)
    f1_inf = avail * w_soft * (1.0 - 0.8 * w_melt)
    f2_inf = avail * (1.0 - w_soft)

    t1 = _clamp(0.02 + 1.6 * w_soft, 0.01, 4.0)
    t2 = _clamp(0.02 + 1.4 * w_soft, 0.01, 4.0)
    d_inf = _clamp(3.2 + 0.10 * por + 0.4 * w_soft, 1.5, 5.2)
    t3 = _clamp(0.01 + 0.4 * w_soft, 0.01, 2.0)

    # Strong porosity & pore-size variability + throwing-ring swirl anisotropy
    por_mod = math.exp(-0.070 * (por - 5.0))
    flaw_mod = _clamp(1.0 - 0.16 * (ln_d - 3.4), 0.55, 1.35)
    swirl_mod = 1.0 - 0.14 * align_sq  # slightly weaker normal to throwing clay platelets
    t_soft = _clamp(1.0 - 0.70 * w_soft, 0.18, 1.0)

    comp_boost = 1.75 * _smoothstep(0.04, 0.85, p_hydro) * math.exp(-0.04 * (por - 5.0))
    tens_drop = -0.25 * _smoothstep(0.10, 1.2, -p_hydro / max(sig_vm, 0.05))
    lode_term = -0.07 * _clamp(lode, -1.0, 1.0)
    dmg_term = -0.70 * dmg

    r_y = _clamp(
        (por_mod * flaw_mod * swirl_mod * t_soft + comp_boost) - 1.0 + tens_drop + lode_term + dmg_term,
        -0.74,
        2.50,
    )
    return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y


def _soda_lime_glass_backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    T, ln_d = x[0], x[6]
    f_vit = 1.0 - _smoothstep(830.0, 1010.0, T)
    return 1.0 - f_vit, f_vit, ln_d, 0.15, 0.15, 0.0, 0.0


def _soda_lime_glass_reference(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    Soda-Lime Silicate Glass (E=70 GPa, T_g=845 K, T_soft=1000 K, G_c=8 J/m^2):
      - Sharp viscoelastic transition across T_g=845 K -> T_soft=1000 K
      - Extreme tension/compression asymmetry (tensile cleavage ~45 MPa vs compressive >600 MPa)
      - Surface temper/flaw state x_alloy in [0, 1] (0=annealed flawed, 0.2=standard, 1.0=chemically tempered)
    """
    (T, dTdt, temper_x, _f1, _f2, _f3, ln_d, _ln_rho, _eps_p, _log_edot,
     p_hydro, sig_vm, _lode, _tex_s, _align_sq, dmg) = x

    tx = _clamp(temper_x, 0.0, 1.0)
    dmg = _clamp(dmg, 0.0, 1.0)
    w_tg = _smoothstep(825.0, 995.0, T)
    w_flow = _smoothstep(990.0, 1320.0, T)

    # Phase slots: f1 = supercooled viscous network, f2 = rigid vitreous glass, f3 = devitrified/surface-stressed layer
    f3_surf = 0.05 * tx * (1.0 - w_tg)
    avail = max(0.0, 0.995 - f3_surf)
    f1_inf = avail * w_tg * (1.0 - 0.80 * w_flow)
    f2_inf = avail * (1.0 - w_tg)

    # Vogel-Fulcher-Tammann relaxation accelerates above T_g
    vft_mob = 0.015 + 3.8 * _smoothstep(815.0, 1020.0, T)
    t1 = _clamp(vft_mob, 0.01, 6.0)
    t2 = _clamp(0.90 * vft_mob, 0.01, 6.0)
    # Rapid cooling through T_g freezes higher fictive stress/flaw state
    d_inf = _clamp(1.2 + 0.6 * w_tg - 0.3 * _smoothstep(50.0, 300.0, max(-dTdt, 0.0)), 0.5, 3.0)
    t3 = _clamp(0.01 + 0.7 * w_tg, 0.01, 2.5)

    # Temper boost (ref 0.20) + sharp T_g collapse + huge compression/tension asymmetry
    temper_mod = 1.0 + 0.65 * (tx - 0.20) * (1.0 - w_tg)
    flaw_mod = _clamp(1.0 - 0.12 * (ln_d - 1.5), 0.65, 1.25)
    t_soft = _clamp(1.0 - 0.80 * w_tg, 0.12, 1.0)

    comp_boost = 2.40 * _smoothstep(0.04, 0.85, p_hydro) * (1.0 - 0.85 * w_tg)
    tens_drop = -0.25 * _smoothstep(0.10, 1.1, -p_hydro / max(sig_vm, 0.05))
    dmg_term = -0.74 * dmg

    r_y = _clamp((temper_mod * flaw_mod * t_soft + comp_boost) - 1.0 + tens_drop + dmg_term, -0.74, 2.80)
    return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y


def _stainless_304_backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    T, ln_d = x[0], x[6]
    f_aust = 1.0 - _smoothstep(1660.0, 1735.0, T)
    return f_aust, 0.0, ln_d, 0.2, 0.2, 0.0, 0.0


def _stainless_304_reference(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    304 Austenitic Stainless Steel (Fe-18Cr-8Ni, E=195 GPa, sigma_y0=215 MPa -> 580 MPa):
      - Phase slots: f1 = FCC austenite, f2 = strain-induced alpha'-martensite (TRIP), f3 = delta-ferrite/carbides
      - Strong Olson-Cohen TRIP work-hardening (215 MPa -> 580 MPa as eps_p: 0 -> 0.45 at room T)
      - Reversion of strain-induced alpha' -> gamma above 850 K
      - High-T thermal softening approaching T_m = 1700 K
    """
    (T, _dTdt, x_cr, _f1, f2, _f3, ln_d, ln_rho, eps_p, log_edot,
     _p_hydro, _sig_vm, lode, tex_s, align_sq, dmg) = x

    x_cr = _clamp(x_cr, 17.0, 20.0)
    eps_p = _clamp(eps_p, 0.0, 0.60)
    f2 = _clamp(f2, 0.0, 1.0)
    tex_s = _clamp(tex_s, 0.0, 1.0)
    align_sq = _clamp(align_sq, 0.0, 1.0)
    dmg = _clamp(dmg, 0.0, 1.0)

    # Olson-Cohen strain-induced alpha' martensite forms below Md30 ~ 370 K, reverts > 820 K
    w_md = 1.0 - _smoothstep(300.0, 460.0, T)
    w_rev = _smoothstep(780.0, 960.0, T)
    w_melt = _smoothstep(1665.0, 1735.0, T)

    oc_mart = 0.72 * (1.0 - math.exp(-((eps_p / 0.28) ** 1.8))) * w_md
    f2_inf = _clamp(oc_mart * (1.0 - w_rev) * (1.0 - w_melt), 0.0, 0.78)
    f3_delta = _clamp(0.03 + 0.015 * max(0.0, x_cr - 18.0), 0.02, 0.08) * (1.0 - w_melt)
    f1_inf = _clamp((1.0 - w_melt) * (1.0 - f3_delta) - f2_inf, 0.0, 0.98)

    t1 = _clamp(0.08 + 2.5 * _smoothstep(0.03, 0.35, eps_p) * w_md + 2.2 * w_rev, 0.03, 6.0)
    t2 = _clamp(0.08 + 2.8 * _smoothstep(0.03, 0.35, eps_p) * w_md + 2.4 * w_rev, 0.03, 6.0)

    drx = 0.95 * _smoothstep(0.08, 0.45, eps_p)
    d_inf = _clamp(3.3 + 1.4 * _smoothstep(1050.0, 1520.0, T) - drx - 0.35 * f2_inf, 1.0, 5.2)
    t3 = _clamp(0.01 + 0.55 * _smoothstep(1000.0, 1480.0, T) + 0.30 * _smoothstep(0.08, 0.45, eps_p), 0.01, 2.5)

    # Strong work hardening: 215 MPa (r_y=0.0) -> 580 MPa (r_y=+1.70) at eps_p=0.45 + alpha' TRIP
    wh_strain = 1.35 * (1.0 - math.exp(-5.5 * eps_p))
    trip_boost = 0.48 * max(f2, 0.5 * f2_inf)
    rate_boost = 0.04 * _clamp(log_edot, -4.0, 6.0)
    t_soft = _clamp(1.0 - 0.68 * _smoothstep(420.0, 1450.0, T), 0.18, 1.05)
    hp_delta = 0.16 * (math.exp(-0.5 * _clamp(ln_d - 3.3, -1.5, 2.0)) - 1.0)
    disl_delta = 0.10 * _clamp((ln_rho - 25.0) / 4.0, -1.0, 1.5)
    roll_aniso = 0.09 * tex_s * (2.0 * align_sq - 0.67)
    lode_term = -0.05 * _clamp(lode, -1.0, 1.0)
    dmg_term = -0.58 * dmg

    y_mult = (1.0 + wh_strain + trip_boost + rate_boost) * t_soft
    r_y = _clamp(y_mult - 1.0 + hp_delta + disl_delta + roll_aniso + lode_term + dmg_term, -0.72, 2.30)
    return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y


def _nmc811_backbone(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    T, x_li, ln_d = x[0], _clamp(x[2], 0.20, 1.00), x[6]
    f_h3 = 1.0 - _smoothstep(0.24, 0.40, x_li)
    f_dec = _smoothstep(470.0, 620.0, T)
    f1 = max(0.0, (1.0 - f_h3) * (1.0 - f_dec))
    f2 = max(0.0, f_h3 * (1.0 - f_dec))
    return f1, f2, ln_d, 0.15, 0.15, 0.0, 0.0


def _nmc811_reference(x: Sequence[float]) -> Tuple[float, float, float, float, float, float, float]:
    """
    Li-ion Battery Cathode Li_x Ni0.8 Mn0.1 Co0.1 O2 (x_alloy = x_Li in [0.20, 1.00]):
      - Phase slots:
          f1 = layered R-3m active cathode (H1/M/H2)
          f2 = deeply delithiated H3 c-axis-collapsed phase (x_Li < 0.38 -> dV/V = -4.5%!)
          f3 = thermally decomposed spinel/rock-salt + O2 release (> ~470 K runaway onset!)
      - Layered c-axis anisotropy via input #14 (n · e_max)^2: weak Li-plane cleavage (-42%)
      - Deep-delithiation intergranular cracking knockdown + thermal runaway collapse above 470 K
    """
    (T, _dTdt, x_li, _f1, _f2, _f3, ln_d, _ln_rho, _eps_p, _log_edot,
     p_hydro, sig_vm, _lode, _tex_s, align_sq, dmg) = x

    x_li = _clamp(x_li, 0.20, 1.00)
    align_sq = _clamp(align_sq, 0.0, 1.0)
    dmg = _clamp(dmg, 0.0, 1.0)

    # H2 -> H3 anisotropic c-axis collapse occurs at high SoC (x_Li < 0.38)
    w_h3 = 1.0 - _smoothstep(0.24, 0.40, x_li)
    # Exothermic thermal runaway onset lowers with delithiation: ~465 K at x_Li=0.25, ~510 K at x_Li=1.0
    t_onset = 450.0 + 60.0 * x_li
    w_runaway = _smoothstep(t_onset - 18.0, t_onset + 75.0, T)

    f1_inf = _clamp((1.0 - w_h3) * (1.0 - w_runaway) * 0.99, 0.0, 0.99)
    f2_inf = _clamp(w_h3 * (1.0 - w_runaway) * 0.99, 0.0, 0.99 - f1_inf)

    # Kinetics: rapid H2->H3 lattice collapse + steep Arrhenius thermal-runaway decomposition above 470 K
    t1 = _clamp(0.10 + 1.8 * w_h3 + 4.5 * w_runaway, 0.05, 8.0)
    t2 = _clamp(0.12 + 2.4 * w_h3 + 4.8 * w_runaway, 0.05, 8.0)
    # Secondary particle micro-grain fragmentation during deep cycling / runaway
    d_inf = _clamp(2.3 - 0.65 * w_h3 - 0.80 * w_runaway, 0.4, 3.4)
    t3 = _clamp(0.04 + 0.9 * w_h3 + 1.8 * w_runaway, 0.02, 4.0)

    # Layered c-axis delamination anisotropy via (n · e_max)^2 (-42% normal to basal Li planes)
    dir_mul = 1.0 - 0.42 * align_sq
    # SoC microcracking weakening in H3 regime (x_Li < 0.38)
    soc_mod = 1.0 - 0.30 * w_h3
    # Exothermic thermal runaway structural collapse above ~470 K
    t_soft = _clamp(1.0 - 0.62 * w_runaway, 0.16, 1.0)
    # Intergranular brittle ceramic compression boost vs tensile cleavage
    comp_boost = 0.85 * _smoothstep(0.05, 0.90, p_hydro) * (1.0 - 0.7 * w_runaway)
    tens_drop = -0.24 * _smoothstep(0.10, 1.2, -p_hydro / max(sig_vm, 0.06))
    dmg_term = -0.68 * dmg

    r_y = _clamp((dir_mul * soc_mod * t_soft + comp_boost) - 1.0 + tens_drop + dmg_term, -0.74, 2.00)
    return f1_inf, f2_inf, d_inf, t1, t2, t3, r_y


_PLA_REF, _PLA_BB = _make_fdm_polymer_models(t_g=333.0, t_m=448.0, z_ratio=28.0 / 58.0, tg_drop=0.68, x_is_cf=False)
_PETG_REF, _PETG_BB = _make_fdm_polymer_models(t_g=353.0, t_m=503.0, z_ratio=34.0 / 50.0, tg_drop=0.62, x_is_cf=False)
_ABS_REF, _ABS_BB = _make_fdm_polymer_models(t_g=378.0, t_m=503.0, z_ratio=24.0 / 44.0, tg_drop=0.64, x_is_cf=False)
_PACF_REF, _PACF_BB = _make_fdm_polymer_models(t_g=343.0, t_m=463.0, z_ratio=35.0 / 95.0, tg_drop=0.58, x_is_cf=True)
_OAK_REF, _OAK_BB = _make_wood_models(t_char=573.0, y_backbone_mpa=24.0, sigma_par_mpa=95.0, sigma_perp_mpa=6.0)
_SPRUCE_REF, _SPRUCE_BB = _make_wood_models(t_char=563.0, y_backbone_mpa=18.75, sigma_par_mpa=75.0, sigma_perp_mpa=3.5)


# =============================================================================
# Alloy Training Specifications & Dataset Generators
# =============================================================================

@dataclass
class AlloySpec:
    alloy_id: str
    input_mean: List[float]
    input_scale: List[float]
    ref_fn: Callable[[Sequence[float]], Tuple[float, float, float, float, float, float, float]]
    backbone_fn: Callable[[Sequence[float]], Tuple[float, float, float, float, float, float, float]]
    t_range: Tuple[float, float]
    x_range: Tuple[float, float]
    default_out_rel: str


def get_alloy_spec(alloy_id: str) -> AlloySpec:
    if alloy_id == "fe_c":
        return AlloySpec(
            alloy_id="fe_c",
            input_mean=[850.0, -220.0, 0.65, 0.35, 0.30, 0.35, 3.0, 27.0, 0.12, 0.5, 0.0, 0.45, 0.0, 0.35, 0.35, 0.15],
            input_scale=[420.0, 550.0, 0.45, 0.42, 0.42, 0.42, 1.4, 3.5, 0.20, 3.5, 0.8, 0.55, 0.70, 0.35, 0.35, 0.30],
            ref_fn=_fec_reference_physics,
            backbone_fn=_fec_analytic_backbone,
            t_range=(280.0, 1500.0),
            x_range=(0.05, 1.45),
            default_out_rel="cards/fe_c/kinetics_mlp.bin",
        )
    if alloy_id == "cu_sn_bronze":
        return AlloySpec(
            alloy_id="cu_sn_bronze",
            input_mean=[720.0, -40.0, 17.0, 0.20, 0.35, 0.45, 3.2, 25.0, 0.12, 0.0, 0.0, 0.25, 0.0, 0.35, 0.35, 0.15],
            input_scale=[320.0, 180.0, 8.0, 0.35, 0.40, 0.40, 1.3, 3.5, 0.20, 3.5, 0.5, 0.35, 0.70, 0.35, 0.35, 0.30],
            ref_fn=_cusn_reference_physics,
            backbone_fn=_cusn_analytic_backbone,
            t_range=(280.0, 1100.0),
            x_range=(2.0, 27.5),
            default_out_rel="cards/cu_sn_bronze/kinetics_mlp.bin",
        )
    if alloy_id == "fe_ti":
        return AlloySpec(
            alloy_id="fe_ti",
            input_mean=[950.0, -50.0, 36.0, 0.45, 0.30, 0.25, 2.9, 26.0, 0.06, 0.0, 0.0, 0.80, 0.0, 0.35, 0.35, 0.15],
            input_scale=[450.0, 220.0, 16.0, 0.40, 0.40, 0.40, 1.3, 3.5, 0.12, 3.5, 1.0, 0.80, 0.70, 0.35, 0.35, 0.30],
            ref_fn=_feti_reference_physics,
            backbone_fn=_feti_analytic_backbone,
            t_range=(280.0, 1680.0),
            x_range=(2.0, 54.0),
            default_out_rel="cards/fe_ti/kinetics_mlp.bin",
        )
    if alloy_id == "pla_fdm":
        return AlloySpec(
            alloy_id="pla_fdm",
            input_mean=[350.0, -10.0, 0.25, 0.35, 0.50, 0.15, 3.0, 22.0, 0.03, 0.0, 0.0, 0.06, 0.0, 0.50, 0.50, 0.20],
            input_scale=[85.0, 80.0, 0.35, 0.40, 0.42, 0.25, 1.0, 3.5, 0.08, 3.5, 0.30, 0.10, 0.70, 0.38, 0.40, 0.35],
            ref_fn=_PLA_REF,
            backbone_fn=_PLA_BB,
            t_range=(240.0, 520.0),
            x_range=(0.0, 1.0),
            default_out_rel="cards/pla_fdm/kinetics_mlp.bin",
        )
    if alloy_id == "petg_fdm":
        return AlloySpec(
            alloy_id="petg_fdm",
            input_mean=[375.0, -10.0, 0.50, 0.35, 0.50, 0.15, 3.0, 22.0, 0.06, 0.0, 0.0, 0.05, 0.0, 0.50, 0.50, 0.20],
            input_scale=[95.0, 80.0, 0.35, 0.40, 0.42, 0.25, 1.0, 3.5, 0.12, 3.5, 0.30, 0.10, 0.70, 0.38, 0.40, 0.35],
            ref_fn=_PETG_REF,
            backbone_fn=_PETG_BB,
            t_range=(240.0, 560.0),
            x_range=(0.0, 1.0),
            default_out_rel="cards/petg_fdm/kinetics_mlp.bin",
        )
    if alloy_id == "abs_fdm":
        return AlloySpec(
            alloy_id="abs_fdm",
            input_mean=[390.0, -10.0, 0.50, 0.35, 0.50, 0.15, 3.0, 22.0, 0.05, 0.0, 0.0, 0.05, 0.0, 0.50, 0.50, 0.20],
            input_scale=[95.0, 80.0, 0.35, 0.40, 0.42, 0.25, 1.0, 3.5, 0.10, 3.5, 0.30, 0.10, 0.70, 0.38, 0.40, 0.35],
            ref_fn=_ABS_REF,
            backbone_fn=_ABS_BB,
            t_range=(240.0, 560.0),
            x_range=(0.0, 1.0),
            default_out_rel="cards/abs_fdm/kinetics_mlp.bin",
        )
    if alloy_id == "pa_cf_fdm":
        return AlloySpec(
            alloy_id="pa_cf_fdm",
            input_mean=[365.0, -10.0, 15.0, 0.30, 0.45, 0.25, 3.0, 23.0, 0.03, 0.0, 0.0, 0.10, 0.0, 0.60, 0.50, 0.20],
            input_scale=[90.0, 80.0, 8.0, 0.38, 0.40, 0.30, 1.0, 3.5, 0.08, 3.5, 0.35, 0.15, 0.70, 0.35, 0.40, 0.35],
            ref_fn=_PACF_REF,
            backbone_fn=_PACF_BB,
            t_range=(240.0, 540.0),
            x_range=(0.0, 25.0),
            default_out_rel="cards/pa_cf_fdm/kinetics_mlp.bin",
        )
    if alloy_id == "oak_wood":
        return AlloySpec(
            alloy_id="oak_wood",
            input_mean=[420.0, -5.0, 12.0, 0.25, 0.55, 0.20, 3.4, 21.0, 0.02, 0.0, 0.0, 0.08, 0.0, 0.65, 0.50, 0.20],
            input_scale=[160.0, 60.0, 9.5, 0.38, 0.42, 0.35, 1.1, 3.5, 0.06, 3.5, 0.25, 0.12, 0.70, 0.35, 0.40, 0.35],
            ref_fn=_OAK_REF,
            backbone_fn=_OAK_BB,
            t_range=(240.0, 760.0),
            x_range=(0.0, 30.0),
            default_out_rel="cards/oak_wood/kinetics_mlp.bin",
        )
    if alloy_id == "spruce_wood":
        return AlloySpec(
            alloy_id="spruce_wood",
            input_mean=[415.0, -5.0, 12.0, 0.25, 0.55, 0.20, 3.4, 21.0, 0.02, 0.0, 0.0, 0.06, 0.0, 0.65, 0.50, 0.20],
            input_scale=[155.0, 60.0, 9.5, 0.38, 0.42, 0.35, 1.1, 3.5, 0.06, 3.5, 0.25, 0.10, 0.70, 0.35, 0.40, 0.35],
            ref_fn=_SPRUCE_REF,
            backbone_fn=_SPRUCE_BB,
            t_range=(240.0, 760.0),
            x_range=(0.0, 30.0),
            default_out_rel="cards/spruce_wood/kinetics_mlp.bin",
        )
    if alloy_id == "porcelain_industrial":
        return AlloySpec(
            alloy_id="porcelain_industrial",
            input_mean=[900.0, -25.0, 0.4, 0.25, 0.55, 0.20, 1.8, 22.0, 0.005, 0.0, 0.15, 0.20, 0.0, 0.25, 0.50, 0.20],
            input_scale=[480.0, 150.0, 0.7, 0.38, 0.40, 0.25, 1.1, 3.5, 0.02, 3.5, 0.55, 0.35, 0.70, 0.35, 0.40, 0.35],
            ref_fn=_porcelain_reference,
            backbone_fn=_porcelain_backbone,
            t_range=(250.0, 1750.0),
            x_range=(0.0, 2.0),
            default_out_rel="cards/porcelain_industrial/kinetics_mlp.bin",
        )
    if alloy_id == "stoneware_handmade":
        return AlloySpec(
            alloy_id="stoneware_handmade",
            input_mean=[860.0, -25.0, 5.5, 0.25, 0.50, 0.25, 3.4, 22.0, 0.005, 0.0, 0.15, 0.15, 0.0, 0.40, 0.50, 0.20],
            input_scale=[460.0, 150.0, 3.5, 0.38, 0.40, 0.28, 1.2, 3.5, 0.02, 3.5, 0.50, 0.30, 0.70, 0.35, 0.40, 0.35],
            ref_fn=_stoneware_reference,
            backbone_fn=_stoneware_backbone,
            t_range=(250.0, 1680.0),
            x_range=(1.0, 12.0),
            default_out_rel="cards/stoneware_handmade/kinetics_mlp.bin",
        )
    if alloy_id == "soda_lime_glass":
        return AlloySpec(
            alloy_id="soda_lime_glass",
            input_mean=[780.0, -30.0, 0.35, 0.35, 0.60, 0.05, 1.5, 21.0, 0.003, 0.0, 0.15, 0.18, 0.0, 0.20, 0.50, 0.20],
            input_scale=[360.0, 180.0, 0.35, 0.42, 0.42, 0.15, 1.0, 3.5, 0.015, 3.5, 0.55, 0.35, 0.70, 0.30, 0.40, 0.35],
            ref_fn=_soda_lime_glass_reference,
            backbone_fn=_soda_lime_glass_backbone,
            t_range=(240.0, 1450.0),
            x_range=(0.0, 1.0),
            default_out_rel="cards/soda_lime_glass/kinetics_mlp.bin",
        )
    if alloy_id == "stainless_304":
        return AlloySpec(
            alloy_id="stainless_304",
            input_mean=[720.0, -40.0, 18.5, 0.70, 0.25, 0.05, 3.3, 27.0, 0.20, 0.0, 0.0, 0.40, 0.0, 0.35, 0.50, 0.18],
            input_scale=[420.0, 200.0, 1.0, 0.35, 0.32, 0.15, 1.3, 3.5, 0.18, 3.5, 0.65, 0.45, 0.70, 0.35, 0.40, 0.32],
            ref_fn=_stainless_304_reference,
            backbone_fn=_stainless_304_backbone,
            t_range=(240.0, 1750.0),
            x_range=(17.0, 20.0),
            default_out_rel="cards/stainless_304/kinetics_mlp.bin",
        )
    if alloy_id == "nmc811_cathode":
        return AlloySpec(
            alloy_id="nmc811_cathode",
            input_mean=[470.0, 10.0, 0.60, 0.45, 0.30, 0.25, 2.0, 23.0, 0.01, 0.0, 0.10, 0.25, 0.0, 0.55, 0.50, 0.20],
            input_scale=[180.0, 120.0, 0.25, 0.42, 0.38, 0.38, 1.1, 3.5, 0.04, 3.5, 0.50, 0.35, 0.70, 0.35, 0.40, 0.35],
            ref_fn=_nmc811_reference,
            backbone_fn=_nmc811_backbone,
            t_range=(240.0, 920.0),
            x_range=(0.20, 1.00),
            default_out_rel="cards/nmc811_cathode/kinetics_mlp.bin",
        )
    raise ValueError(f"Unknown alloy_id: {alloy_id!r} (expected one of {ALL_TRAINABLE_CARD_IDS})")


def _sample_simplex3(rng: random.Random) -> Tuple[float, float, float]:
    """Sample a 3-phase simplex covering corners, edges, and interior."""
    mode = rng.random()
    if mode < 0.20:
        return (1.0, 0.0, 0.0)
    if mode < 0.35:
        return (0.0, 1.0, 0.0)
    if mode < 0.50:
        return (0.0, 0.0, 1.0)
    if mode < 0.72:
        # Pairwise edge (e.g. austenite+pearlite or austenite+martensite)
        a = rng.random()
        edge = rng.randrange(3)
        if edge == 0:
            return (a, 0.0, 1.0 - a)
        if edge == 1:
            return (a, 1.0 - a, 0.0)
        return (0.0, a, 1.0 - a)
    e1 = -math.log(max(rng.random(), 1e-6))
    e2 = -math.log(max(rng.random(), 1e-6))
    e3 = -math.log(max(rng.random(), 1e-6))
    s = e1 + e2 + e3
    return (e1 / s, e2 / s, e3 / s)


def generate_physics_dataset(
    spec: AlloySpec,
    n_samples: int,
    seed: int,
) -> Tuple[List[List[float]], List[Tuple[float, float, float, float, float, float, float]]]:
    """
    Generate diverse non-isothermal trajectory + multiaxial mechanical state samples.
    Includes concentrated coverage of physical CCT / quench / tempering / annealing
    trajectories so live GPU simulations (including Jominy quench!) sit squarely in-distribution.
    """
    rng = random.Random(seed)
    xs: List[List[float]] = []
    ys: List[Tuple[float, float, float, float, float, float, float]] = []

    t_lo, t_hi = spec.t_range
    x_lo, x_hi = spec.x_range

    for i in range(n_samples):
        # 45% focused thermal-quench / CCT trajectory points (e.g. Jominy bar, blade yaki-ire, bell casting)
        if i < int(0.45 * n_samples):
            if spec.alloy_id == "fe_c":
                x_alloy = rng.choice([0.45, 0.45, 0.45, 0.80, 0.80, 0.25, 1.15])
                T = rng.uniform(290.0, 1180.0)
                if rng.random() < 0.55:
                    # Fast quench (Jominy face / blade edge: dT/dt down to -4500 K/s) + post-quench hold
                    if T > 330.0 and rng.random() < 0.80:
                        dTdt = -rng.uniform(250.0, 4500.0)
                    else:
                        dTdt = -rng.uniform(0.0, 50.0)
                    if T < 650.0:
                        f3 = rng.uniform(0.0, 0.06)
                        # Cover both fresh austenite entering Ms (f2~0) and fully formed martensite (f2~0.95)
                        f2 = rng.uniform(0.0, 1.0 - f3) if rng.random() < 0.7 else rng.uniform(0.0, 0.15)
                        f1 = max(0.0, 1.0 - f2 - f3)
                    else:
                        f3 = rng.uniform(0.0, 0.10)
                        f2 = 0.0
                        f1 = max(0.0, 1.0 - f3)
                else:
                    # Slow cooling (Jominy far end / clay spine) or tempering hold
                    dTdt = -rng.uniform(0.0, 75.0) if rng.random() < 0.82 else rng.uniform(0.0, 30.0)
                    if T > 620.0:
                        f2 = 0.0
                        f1 = rng.uniform(0.0, 1.0)
                        f3 = 1.0 - f1
                    else:
                        # Decorrelate (f1, f2, f3) from dT/dt below Ms by sampling full pearlite/martensite range
                        if rng.random() < 0.65:
                            f3 = rng.uniform(0.60, 0.98)
                        else:
                            f3 = rng.uniform(0.0, 0.35)
                        f2 = rng.uniform(0.0, 1.0 - f3)
                        f1 = max(0.0, 1.0 - f2 - f3)
            elif spec.alloy_id == "cu_sn_bronze":
                x_alloy = rng.choice([10.0, 15.0, 20.0, 20.0, 25.0, rng.uniform(x_lo, x_hi)])
                T = rng.uniform(290.0, 1050.0)
                dTdt = -rng.uniform(0.0, 280.0) if rng.random() < 0.7 else rng.uniform(0.0, 60.0)
                f1, f2, f3 = _sample_simplex3(rng)
            elif spec.alloy_id == "fe_ti":
                x_alloy = rng.choice([15.0, 33.3, 33.3, 50.0, 50.0, rng.uniform(x_lo, x_hi)])
                T = rng.uniform(290.0, 1600.0)
                dTdt = -rng.uniform(0.0, 320.0) if rng.random() < 0.7 else rng.uniform(0.0, 80.0)
                f1, f2, f3 = _sample_simplex3(rng)
            elif spec.alloy_id in ("pla_fdm", "petg_fdm", "abs_fdm", "pa_cf_fdm"):
                # Focused room-T XY/Z directional pull + glass-transition T_g sweep
                x_alloy = (15.0 if spec.alloy_id == "pa_cf_fdm" else 0.5) if rng.random() < 0.55 else rng.uniform(x_lo, x_hi)
                T = 293.15 if rng.random() < 0.42 else rng.uniform(t_lo, t_hi)
                dTdt = rng.uniform(-60.0, 40.0)
                f1, f2, f3 = _sample_simplex3(rng)
            elif spec.alloy_id in ("oak_wood", "spruce_wood"):
                # Focused 12% MC room-T parallel vs cross-grain cleavage + pyrolysis sweep
                x_alloy = 12.0 if rng.random() < 0.55 else rng.uniform(x_lo, x_hi)
                T = 293.15 if rng.random() < 0.45 else rng.uniform(t_lo, t_hi)
                dTdt = rng.uniform(-30.0, 60.0)
                f1, f2, f3 = _sample_simplex3(rng)
            elif spec.alloy_id == "nmc811_cathode":
                # Focused SoC delithiation H2->H3 (x_Li in [0.20, 1.00]) + thermal runaway ~470 K
                x_alloy = rng.choice([0.25, 0.30, 0.35, 0.50, 0.80, 0.95, rng.uniform(x_lo, x_hi)])
                T = 293.15 if rng.random() < 0.35 else rng.uniform(280.0, 720.0)
                dTdt = rng.uniform(-20.0, 150.0)
                f1, f2, f3 = _sample_simplex3(rng)
            elif spec.alloy_id == "stainless_304":
                x_alloy = rng.uniform(x_lo, x_hi)
                T = 293.15 if rng.random() < 0.40 else rng.uniform(t_lo, t_hi)
                dTdt = rng.uniform(-120.0, 80.0)
                f1, f2, f3 = _sample_simplex3(rng)
            else:
                # Ceramics & glass: room-T flexural/compressive + T_g/T_fire sweep
                x_alloy = rng.uniform(x_lo, x_hi)
                T = 293.15 if rng.random() < 0.38 else rng.uniform(t_lo, t_hi)
                dTdt = rng.uniform(-100.0, 60.0)
                f1, f2, f3 = _sample_simplex3(rng)
        else:
            T = rng.uniform(t_lo, t_hi)
            # Mix slow/moderate/rapid cooling and heating rates
            u_r = rng.random()
            if u_r < 0.40:
                dTdt = rng.uniform(-60.0, 40.0)
            elif u_r < 0.80:
                dTdt = -rng.uniform(60.0, 650.0)
            else:
                dTdt = rng.uniform(-1200.0, 200.0)
            x_alloy = rng.uniform(x_lo, x_hi)
            f1, f2, f3 = _sample_simplex3(rng)

        ln_d = rng.uniform(1.0, 5.2)
        ln_rho = rng.uniform(21.0, 33.0)
        eps_p = rng.uniform(0.0, 0.55) if rng.random() < 0.7 else 0.0
        log_edot = rng.uniform(-6.0, 6.0)
        if spec.alloy_id in DIVERSE_CARD_IDS and rng.random() < 0.35:
            p_hydro = 0.0
            sig_vm = rng.uniform(0.05, 0.40)
        else:
            p_hydro = rng.uniform(-1.2, 1.8)
            sig_vm = rng.uniform(0.02, 1.8)
        lode = rng.uniform(-1.0, 1.0)
        tex_s = rng.uniform(0.0, 1.0)
        # Ensure sharp coverage of pure 0.0 (XY / cross-grain) and 1.0 (Z / along-grain) for directional cards
        if spec.alloy_id in ("pla_fdm", "petg_fdm", "abs_fdm", "pa_cf_fdm", "oak_wood", "spruce_wood", "nmc811_cathode"):
            u_a = rng.random()
            if u_a < 0.25:
                align_sq = 0.0
            elif u_a < 0.50:
                align_sq = 1.0
            else:
                align_sq = rng.uniform(0.0, 1.0)
        else:
            align_sq = rng.uniform(0.0, 1.0)
        dmg = rng.uniform(0.0, 0.90) if rng.random() < 0.45 else 0.0

        raw = [
            T, dTdt, x_alloy, f1, f2, f3, ln_d, ln_rho,
            eps_p, log_edot, p_hydro, sig_vm, lode, tex_s, align_sq, dmg,
        ]
        xs.append(raw)
        ys.append(spec.ref_fn(raw))

    return xs, ys


def normalize_input(raw: Sequence[float], mean: Sequence[float], scale: Sequence[float]) -> List[float]:
    """Exact input normalization matching engine/shaders/common_3d.glsl lines 798-800."""
    return [_clamp((raw[i] - mean[i]) / scale[i], -8.0, 8.0) for i in range(len(raw))]


# =============================================================================
# FP16-QAT Straight-Through Trainer (Pure Python Stdlib + Optional NumPy/Torch)
# =============================================================================

@dataclass
class TrainingReport:
    alloy_id: str
    backend: str
    epochs: int
    n_train: int
    n_val: int
    elapsed_s: float
    backbone_phase_mae: float
    mlp_phase_mae: float
    backbone_phase_rmse: float
    mlp_phase_rmse: float
    backbone_rate_mae: float
    mlp_rate_mae: float
    backbone_yield_mae: float
    mlp_yield_mae: float
    backbone_yield_rmse: float
    mlp_yield_rmse: float
    backbone_total_mae: float
    mlp_total_mae: float
    backbone_total_rmse: float
    mlp_total_rmse: float
    mae_reduction_pct: float
    rmse_reduction_pct: float
    ood_all_finite: bool
    ood_all_bounded: bool
    jominy_face_fM: Optional[float] = None
    jominy_far_fP: Optional[float] = None
    jominy_far_fM: Optional[float] = None


def _compute_ablation_metrics(
    spec: AlloySpec,
    mlp_quantized: cp.KineticsMlp,
    x_val: Sequence[Sequence[float]],
    y_val: Sequence[Tuple[float, float, float, float, float, float, float]],
) -> Dict[str, Any]:
    """
    Evaluate exact Analytic-Backbone-Only vs. Quantized-FP16-MLP MAE/RMSE on held-out
    non-isothermal states + OOD stress/temperature bounds check.
    """
    n = len(x_val)
    bb_ph_abs = bb_ph_sq = 0.0
    ml_ph_abs = ml_ph_sq = 0.0
    bb_rt_abs = ml_rt_abs = 0.0
    bb_ry_abs = bb_ry_sq = 0.0
    ml_ry_abs = ml_ry_sq = 0.0
    bb_tot_abs = bb_tot_sq = 0.0
    ml_tot_abs = ml_tot_sq = 0.0

    for raw, tgt in zip(x_val, y_val):
        tf1, tf2, td, tt1, tt2, tt3, try_ = tgt
        bf1, bf2, bd, bt1, bt2, bt3, bry = spec.backbone_fn(raw)
        mf1, mf2, md, mt1, mt2, mt3, mry = _decode_shader_outputs(mlp_quantized.evaluate(raw))

        # Phase equilibrium & grain targets
        for err_b, err_m in (
            (bf1 - tf1, mf1 - tf1),
            (bf2 - tf2, mf2 - tf2),
            ((bd - td) * 0.25, (md - td) * 0.25),
        ):
            bb_ph_abs += abs(err_b)
            bb_ph_sq += err_b * err_b
            ml_ph_abs += abs(err_m)
            ml_ph_sq += err_m * err_m

        # Log-rate accuracy across decades
        for lb, lm, lt in (
            (math.log(bt1 + 0.05), math.log(mt1 + 0.05), math.log(tt1 + 0.05)),
            (math.log(bt2 + 0.05), math.log(mt2 + 0.05), math.log(tt2 + 0.05)),
            (math.log(bt3 + 0.05), math.log(mt3 + 0.05), math.log(tt3 + 0.05)),
        ):
            bb_rt_abs += abs(lb - lt)
            ml_rt_abs += abs(lm - lt)

        # Yield residual r_y
        eb_y = bry - try_
        em_y = mry - try_
        bb_ry_abs += abs(eb_y)
        bb_ry_sq += eb_y * eb_y
        ml_ry_abs += abs(em_y)
        ml_ry_sq += em_y * em_y

        # Combined normalized 7-channel error vector
        b_vec = [
            bf1 - tf1,
            bf2 - tf2,
            (bd - td) * 0.25,
            (math.log(bt1 + 0.05) - math.log(tt1 + 0.05)) * 0.30,
            (math.log(bt2 + 0.05) - math.log(tt2 + 0.05)) * 0.30,
            (math.log(bt3 + 0.05) - math.log(tt3 + 0.05)) * 0.30,
            eb_y,
        ]
        m_vec = [
            mf1 - tf1,
            mf2 - tf2,
            (md - td) * 0.25,
            (math.log(mt1 + 0.05) - math.log(tt1 + 0.05)) * 0.30,
            (math.log(mt2 + 0.05) - math.log(tt2 + 0.05)) * 0.30,
            (math.log(mt3 + 0.05) - math.log(tt3 + 0.05)) * 0.30,
            em_y,
        ]
        for vb, vm in zip(b_vec, m_vec):
            bb_tot_abs += abs(vb)
            bb_tot_sq += vb * vb
            ml_tot_abs += abs(vm)
            ml_tot_sq += vm * vm

    # Extreme OOD stress/temperature blowup guard check
    ood_probes = [
        [120.0, -50000.0, -1.0, 1.0, 0.0, 0.0, -2.0, 15.0, 0.0, -14.0, -20.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        [3200.0, 50000.0, 80.0, 0.0, 1.0, 0.0, 10.0, 40.0, 5.0, 16.0, 50.0, 15.0, 1.0, 1.0, 1.0, 1.0],
        [200.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 20.0, 2.0, 10.0, -50.0, 10.0, 0.5, 1.0, 0.5, 1.0],
        [2500.0, -1e5, 100.0, 0.5, 0.5, 0.0, 8.0, 35.0, 1.0, 12.0, 100.0, 25.0, -0.5, 0.8, 0.9, 0.99],
    ]
    ood_finite = True
    ood_bounded = True
    for probe in ood_probes:
        raw_out = mlp_quantized.evaluate(probe)
        if any(not math.isfinite(v) for v in raw_out):
            ood_finite = False
            ood_bounded = False
            break
        if any(abs(v) > 25.0 for v in raw_out):
            ood_bounded = False
        f1_o, f2_o, d_o, t1_o, t2_o, t3_o, ry_o = _decode_shader_outputs(raw_out)
        if not (0.0 <= f1_o <= 1.0 and 0.0 <= f2_o <= 1.0 and -4.0 <= d_o <= 8.0
                and 0.0 <= t1_o <= 30.0 and 0.0 <= t2_o <= 30.0 and 0.0 <= t3_o <= 30.0
                and -0.75 <= ry_o <= 3.0):
            ood_bounded = False

    bb_tot_mae = bb_tot_abs / (n * 7)
    ml_tot_mae = ml_tot_abs / (n * 7)
    bb_tot_rmse = math.sqrt(bb_tot_sq / (n * 7))
    ml_tot_rmse = math.sqrt(ml_tot_sq / (n * 7))

    return {
        "backbone_phase_mae": bb_ph_abs / (n * 3),
        "mlp_phase_mae": ml_ph_abs / (n * 3),
        "backbone_phase_rmse": math.sqrt(bb_ph_sq / (n * 3)),
        "mlp_phase_rmse": math.sqrt(ml_ph_sq / (n * 3)),
        "backbone_rate_mae": bb_rt_abs / (n * 3),
        "mlp_rate_mae": ml_rt_abs / (n * 3),
        "backbone_yield_mae": bb_ry_abs / n,
        "mlp_yield_mae": ml_ry_abs / n,
        "backbone_yield_rmse": math.sqrt(bb_ry_sq / n),
        "mlp_yield_rmse": math.sqrt(ml_ry_sq / n),
        "backbone_total_mae": bb_tot_mae,
        "mlp_total_mae": ml_tot_mae,
        "backbone_total_rmse": bb_tot_rmse,
        "mlp_total_rmse": ml_tot_rmse,
        "mae_reduction_pct": 100.0 * (bb_tot_mae - ml_tot_mae) / max(bb_tot_mae, 1e-12),
        "rmse_reduction_pct": 100.0 * (bb_tot_rmse - ml_tot_rmse) / max(bb_tot_rmse, 1e-12),
        "ood_all_finite": ood_finite,
        "ood_all_bounded": ood_bounded,
    }


def simulate_fec_jominy_check(mlp: cp.KineticsMlp) -> Tuple[float, float, float]:
    """
    Simulate 1045 steel (0.45 wt% C) Jominy quenched-face (fast cooling) vs.
    slow-cooled far-end trajectories using the exact GPU exponential integrator
    to verify real trained Fe-C AMLP passes ASTM A255 Jominy physics!
    """
    def run_curve(tau_cool_s: float) -> Tuple[float, float, float]:
        T0, T_amb = 1123.15, 293.15
        dt = 0.02
        steps = int(20.0 / dt)
        f1, f2, f3, ln_d = 1.0, 0.0, 0.0, 3.0
        T_prev = T0
        for s in range(1, steps + 1):
            t = s * dt
            T = T_amb + (T0 - T_amb) * math.exp(-t / tau_cool_s)
            dTdt = (T - T_prev) / dt
            T_prev = T
            raw = [T, dTdt, 0.45, f1, f2, f3, ln_d, 25.0, 0.0, math.log(1e-6), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            f1_inf, f2_inf, d_inf, t1, t2, t3, _ = _decode_shader_outputs(mlp.evaluate(raw))
            f1 = _exp_integrate(f1, f1_inf, t1, dt)
            f2 = _exp_integrate(f2, f2_inf, t2, dt)
            f3 = max(1.0 - f1 - f2, 0.0)
            ln_d = _exp_integrate(ln_d, d_inf, t3, dt)
        return f1, f2, f3

    _, face_fM, _ = run_curve(0.18)  # Rapid water-quenched face (~-4600 -> -500 K/s)
    _, far_fM, far_fP = run_curve(8.5)  # Slow-cooled far end (~-100 -> -20 K/s)
    return face_fM, far_fP, far_fM


def _train_stdlib_qat(
    x_norm: List[List[float]],
    y_tgt: List[Tuple[float, float, float, float, float, float, float]],
    hidden_dim: int,
    epochs: int,
    lr_init: float,
    batch_size: int,
    weight_decay: float,
    seed: int,
) -> List[cp.MlpLayer]:
    """
    Pure-Python 3.12 FP16-QAT Straight-Through Estimator (STE) Adam trainer.
    Uses C-accelerated `sum(map(mul, ...))` for fast ~1-2 s training per alloy.
    """
    rng = random.Random(seed)
    in_dim, h_dim, out_dim = 16, hidden_dim, 8
    n_samples = len(x_norm)

    # Xavier/Glorot initialization (FP32 master weights)
    def init_mat(rows: int, cols: int, scale: float) -> List[List[float]]:
        lim = scale * math.sqrt(6.0 / (rows + cols))
        return [[rng.uniform(-lim, lim) for _ in range(cols)] for _ in range(rows)]

    W0 = init_mat(h_dim, in_dim, 0.85)
    b0 = [0.0] * h_dim
    W1 = init_mat(h_dim, h_dim, 0.85)
    b1 = [0.0] * h_dim
    W2 = init_mat(out_dim, h_dim, 0.55)
    b2 = [0.0, -0.4, 2.8, -0.5, -0.5, -1.5, 0.0, 0.0]

    # Adam moments
    def zeros_mat(r: int, c: int) -> List[List[float]]:
        return [[0.0] * c for _ in range(r)]

    mW0, vW0 = zeros_mat(h_dim, in_dim), zeros_mat(h_dim, in_dim)
    mb0, vb0 = [0.0] * h_dim, [0.0] * h_dim
    mW1, vW1 = zeros_mat(h_dim, h_dim), zeros_mat(h_dim, h_dim)
    mb1, vb1 = [0.0] * h_dim, [0.0] * h_dim
    mW2, vW2 = zeros_mat(out_dim, h_dim), zeros_mat(out_dim, h_dim)
    mb2, vb2 = [0.0] * out_dim, [0.0] * out_dim

    # Precompute target log-rates for speed
    t_log_rates = [
        (math.log(t[3] + 0.05), math.log(t[4] + 0.05), math.log(t[5] + 0.05))
        for t in y_tgt
    ]

    indices = list(range(n_samples))
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    step_t = 0
    tanh_fn = math.tanh
    exp_fn = math.exp
    log1p_fn = math.log1p
    log_fn = math.log
    mul_fn = _MUL
    pack_e = _PACK_E
    unpack_e = _UNPACK_E

    def quant_mat(M: List[List[float]]) -> List[List[float]]:
        return [[unpack_e(pack_e(6.0 if v > 6.0 else (-6.0 if v < -6.0 else v)))[0] for v in row] for row in M]

    def quant_vec(V: List[float]) -> List[float]:
        return [unpack_e(pack_e(6.0 if v > 6.0 else (-6.0 if v < -6.0 else v)))[0] for v in V]

    for epoch in range(epochs):
        rng.shuffle(indices)
        # Cosine LR decay with brief warmup
        if epoch < 6:
            lr = lr_init * ((epoch + 1) / 6.0)
        else:
            prog = (epoch - 6) / max(epochs - 6, 1)
            lr = lr_init * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        for b_start in range(0, n_samples, batch_size):
            batch_ids = indices[b_start : b_start + batch_size]
            bs = len(batch_ids)
            inv_bs = 1.0 / bs

            # QAT-STE: quantize weights to exact IEEE-754 FP16 for forward & backward matmul
            qW0 = quant_mat(W0)
            qb0 = quant_vec(b0)
            qW1 = quant_mat(W1)
            qb1 = quant_vec(b1)
            qW2 = quant_mat(W2)
            qb2 = quant_vec(b2)

            # Transpose quantized weights once per minibatch for fast C-accelerated backprop
            qW2T = [[qW2[r][c] for r in range(out_dim)] for c in range(h_dim)]
            qW1T = [[qW1[r][c] for r in range(h_dim)] for c in range(h_dim)]

            gW0 = zeros_mat(h_dim, in_dim)
            gb0 = [0.0] * h_dim
            gW1 = zeros_mat(h_dim, h_dim)
            gb1 = [0.0] * h_dim
            gW2 = zeros_mat(out_dim, h_dim)
            gb2 = [0.0] * out_dim

            for idx in batch_ids:
                h0 = x_norm[idx]
                tf1, tf2, td, _tt1, _tt2, _tt3, try_ = y_tgt[idx]
                tl1, tl2, tl3 = t_log_rates[idx]

                # Layer 0: 16 -> H (tanh)
                h1 = [tanh_fn(sum(map(mul_fn, qW0[r], h0)) + qb0[r]) for r in range(h_dim)]
                # Layer 1: H -> H (tanh)
                h2 = [tanh_fn(sum(map(mul_fn, qW1[r], h1)) + qb1[r]) for r in range(h_dim)]
                # Layer 2: H -> 8 (linear)
                y_raw = [sum(map(mul_fn, qW2[r], h2)) + qb2[r] for r in range(out_dim)]

                # Output loss & exact gradients matching g2p2g.comp decoding
                dy = [0.0] * out_dim

                # y[0] -> f1_inf = 0.5 + 0.5 * tanh(y0)
                th0 = tanh_fn(20.0 if y_raw[0] > 20.0 else (-20.0 if y_raw[0] < -20.0 else y_raw[0]))
                f1_p = 0.5 + 0.5 * th0
                # y[1] -> f2_inf = 0.5 + 0.5 * tanh(y1)
                th1 = tanh_fn(20.0 if y_raw[1] > 20.0 else (-20.0 if y_raw[1] < -20.0 else y_raw[1]))
                f2_p = 0.5 + 0.5 * th1

                # Exact BCE gradient for p = 0.5 + 0.5*tanh(y) = sigmoid(2y): dBCE/dy = 2*(p - t)
                # Eliminates tanh vanishing gradient near 0 and 1 (exact martensite/pearlite convergence!)
                excess = f1_p + f2_p - 1.0
                pen = (3.5 * excess) if excess > 0.0 else 0.0
                dy[0] = 2.2 * (f1_p - tf1) + pen * (0.5 * (1.0 - th0 * th0))
                dy[1] = 2.2 * (f2_p - tf2) + pen * (0.5 * (1.0 - th1 * th1))

                # y[2] -> ln_d_inf
                dy[2] = 0.35 * (y_raw[2] - td)

                # y[3..5] -> log(softplus(y) + 0.05)
                for k, tlk, w_rate in ((3, tl1, 0.95), (4, tl2, 0.95), (5, tl3, 0.35)):
                    yk = y_raw[k]
                    if yk > 20.0:
                        sp, sig = yk, 1.0
                    elif yk < -20.0:
                        sp, sig = 0.0, 0.0
                    else:
                        ey = exp_fn(yk)
                        sp = log1p_fn(ey)
                        sig = ey / (1.0 + ey)
                    lr_err = log_fn(sp + 0.05) - tlk
                    dy[k] = w_rate * lr_err * (sig / (sp + 0.05))

                # y[6] -> yieldResidual r_y (and y[7] mirrors r_y for schema.md §3.5 parity)
                dy[6] = 2.6 * (y_raw[6] - try_)
                dy[7] = 1.0 * (y_raw[7] - try_)

                # Backprop Layer 2
                for r in range(out_dim):
                    dyr = dy[r]
                    gb2[r] += dyr
                    grow = gW2[r]
                    for c in range(h_dim):
                        grow[c] += dyr * h2[c]

                # Backprop Layer 1
                dh2 = [sum(map(mul_fn, qW2T[c], dy)) * (1.0 - h2[c] * h2[c]) for c in range(h_dim)]
                for r in range(h_dim):
                    dr = dh2[r]
                    gb1[r] += dr
                    grow = gW1[r]
                    for c in range(h_dim):
                        grow[c] += dr * h1[c]

                # Backprop Layer 0
                dh1 = [sum(map(mul_fn, qW1T[c], dh2)) * (1.0 - h1[c] * h1[c]) for c in range(h_dim)]
                for r in range(h_dim):
                    dr = dh1[r]
                    gb0[r] += dr
                    grow = gW0[r]
                    for c in range(in_dim):
                        grow[c] += dr * h0[c]

            # Adam update on FP32 master weights (STE)
            step_t += 1
            bc1 = 1.0 - (beta1 ** step_t)
            bc2 = 1.0 - (beta2 ** step_t)
            step_lr = lr * math.sqrt(bc2) / bc1

            for W, gW, mW, vW in (
                (W0, gW0, mW0, vW0),
                (W1, gW1, mW1, vW1),
                (W2, gW2, mW2, vW2),
            ):
                for r in range(len(W)):
                    wrow, grow, mrow, vrow = W[r], gW[r], mW[r], vW[r]
                    for c in range(len(wrow)):
                        g = grow[c] * inv_bs + weight_decay * wrow[c]
                        m = beta1 * mrow[c] + (1.0 - beta1) * g
                        v = beta2 * vrow[c] + (1.0 - beta2) * g * g
                        mrow[c] = m
                        vrow[c] = v
                        nw = wrow[c] - step_lr * m / (math.sqrt(v) + eps_adam)
                        wrow[c] = 6.0 if nw > 6.0 else (-6.0 if nw < -6.0 else nw)

            for b, gb, mb, vb in ((b0, gb0, mb0, vb0), (b1, gb1, mb1, vb1), (b2, gb2, mb2, vb2)):
                for r in range(len(b)):
                    g = gb[r] * inv_bs
                    m = beta1 * mb[r] + (1.0 - beta1) * g
                    v = beta2 * vb[r] + (1.0 - beta2) * g * g
                    mb[r] = m
                    vb[r] = v
                    nb = b[r] - step_lr * m / (math.sqrt(v) + eps_adam)
                    b[r] = 6.0 if nb > 6.0 else (-6.0 if nb < -6.0 else nb)

    # Final exact IEEE-754 FP16 weight export
    def flatten_mat(M: List[List[float]]) -> List[float]:
        out: List[float] = []
        for row in M:
            out.extend(row)
        return quantize_fp16_list(out)

    return [
        cp.MlpLayer(in_features=in_dim, out_features=h_dim, weights=flatten_mat(W0), biases=quantize_fp16_list(b0)),
        cp.MlpLayer(in_features=h_dim, out_features=h_dim, weights=flatten_mat(W1), biases=quantize_fp16_list(b1)),
        cp.MlpLayer(in_features=h_dim, out_features=out_dim, weights=flatten_mat(W2), biases=quantize_fp16_list(b2)),
    ]


def _train_numpy_qat(
    x_norm: List[List[float]],
    y_tgt: List[Tuple[float, float, float, float, float, float, float]],
    hidden_dim: int,
    epochs: int,
    lr_init: float,
    batch_size: int,
    weight_decay: float,
    seed: int,
) -> List[cp.MlpLayer]:
    """Vectorized NumPy FP16-QAT Straight-Through Estimator (STE) Adam trainer."""
    rng = np.random.default_rng(seed)
    X = np.asarray(x_norm, dtype=np.float64)
    Y = np.asarray(y_tgt, dtype=np.float64)
    TL = np.log(Y[:, 3:6] + 0.05)
    n_samples = X.shape[0]
    in_dim, h_dim, out_dim = 16, hidden_dim, 8

    def init_w(r: int, c: int, sc: float) -> Any:
        lim = sc * math.sqrt(6.0 / (r + c))
        return rng.uniform(-lim, lim, size=(r, c)).astype(np.float64)

    W0 = init_w(h_dim, in_dim, 0.85)
    b0 = np.zeros(h_dim, dtype=np.float64)
    W1 = init_w(h_dim, h_dim, 0.85)
    b1 = np.zeros(h_dim, dtype=np.float64)
    W2 = init_w(out_dim, h_dim, 0.55)
    b2 = np.array([0.0, -0.4, 2.8, -0.5, -0.5, -1.5, 0.0, 0.0], dtype=np.float64)

    params = [W0, b0, W1, b1, W2, b2]
    m_buf = [np.zeros_like(p) for p in params]
    v_buf = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step_t = 0

    def q16(arr: Any) -> Any:
        return np.clip(arr, -6.0, 6.0).astype("<f2").astype(np.float64)

    for epoch in range(epochs):
        perm = rng.permutation(n_samples)
        if epoch < 6:
            lr = lr_init * ((epoch + 1) / 6.0)
        else:
            prog = (epoch - 6) / max(epochs - 6, 1)
            lr = lr_init * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        for s in range(0, n_samples, batch_size):
            idx = perm[s : s + batch_size]
            xb = X[idx]
            yb = Y[idx]
            tlb = TL[idx]
            inv_bs = 1.0 / len(idx)

            qW0, qb0 = q16(W0), q16(b0)
            qW1, qb1 = q16(W1), q16(b1)
            qW2, qb2 = q16(W2), q16(b2)

            h1 = np.tanh(xb @ qW0.T + qb0)
            h2 = np.tanh(h1 @ qW1.T + qb1)
            yr = h2 @ qW2.T + qb2

            dy = np.zeros_like(yr)
            th0 = np.tanh(np.clip(yr[:, 0], -20.0, 20.0))
            th1 = np.tanh(np.clip(yr[:, 1], -20.0, 20.0))
            f1_p = 0.5 + 0.5 * th0
            f2_p = 0.5 + 0.5 * th1
            pen = np.maximum(f1_p + f2_p - 1.0, 0.0) * 3.5
            dy[:, 0] = 2.2 * (f1_p - yb[:, 0]) + pen * (0.5 * (1.0 - th0 * th0))
            dy[:, 1] = 2.2 * (f2_p - yb[:, 1]) + pen * (0.5 * (1.0 - th1 * th1))
            dy[:, 2] = 0.35 * (yr[:, 2] - yb[:, 2])

            yc = np.clip(yr[:, 3:6], -20.0, 20.0)
            ey = np.exp(yc)
            sp = np.where(yr[:, 3:6] > 20.0, yr[:, 3:6], np.where(yr[:, 3:6] < -20.0, 0.0, np.log1p(ey)))
            sig = np.where(yr[:, 3:6] > 20.0, 1.0, np.where(yr[:, 3:6] < -20.0, 0.0, ey / (1.0 + ey)))
            rw = np.array([0.95, 0.95, 0.35], dtype=np.float64)
            dy[:, 3:6] = rw * (np.log(sp + 0.05) - tlb) * (sig / (sp + 0.05))
            dy[:, 6] = 2.6 * (yr[:, 6] - yb[:, 6])
            dy[:, 7] = 1.0 * (yr[:, 7] - yb[:, 6])

            gW2 = (dy.T @ h2) * inv_bs + weight_decay * W2
            gb2 = dy.sum(axis=0) * inv_bs
            dh2 = (dy @ qW2) * (1.0 - h2 * h2)
            gW1 = (dh2.T @ h1) * inv_bs + weight_decay * W1
            gb1 = dh2.sum(axis=0) * inv_bs
            dh1 = (dh2 @ qW1) * (1.0 - h1 * h1)
            gW0 = (dh1.T @ xb) * inv_bs + weight_decay * W0
            gb0 = dh1.sum(axis=0) * inv_bs

            step_t += 1
            bc1 = 1.0 - (beta1 ** step_t)
            bc2 = 1.0 - (beta2 ** step_t)
            step_lr = lr * math.sqrt(bc2) / bc1

            grads = [gW0, gb0, gW1, gb1, gW2, gb2]
            for i_p, (p, g) in enumerate(zip(params, grads)):
                m_buf[i_p] = beta1 * m_buf[i_p] + (1.0 - beta1) * g
                v_buf[i_p] = beta2 * v_buf[i_p] + (1.0 - beta2) * (g * g)
                p -= step_lr * m_buf[i_p] / (np.sqrt(v_buf[i_p]) + eps)
                np.clip(p, -6.0, 6.0, out=p)

    return [
        cp.MlpLayer(in_features=in_dim, out_features=h_dim, weights=q16(W0).ravel().tolist(), biases=q16(b0).tolist()),
        cp.MlpLayer(in_features=h_dim, out_features=h_dim, weights=q16(W1).ravel().tolist(), biases=q16(b1).tolist()),
        cp.MlpLayer(in_features=h_dim, out_features=out_dim, weights=q16(W2).ravel().tolist(), biases=q16(b2).tolist()),
    ]


def _train_torch_qat(
    x_norm: List[List[float]],
    y_tgt: List[Tuple[float, float, float, float, float, float, float]],
    hidden_dim: int,
    epochs: int,
    lr_init: float,
    batch_size: int,
    weight_decay: float,
    seed: int,
) -> List[cp.MlpLayer]:
    """Optional PyTorch FP16-QAT STE trainer when torch is installed."""
    torch.manual_seed(seed)
    X = torch.tensor(x_norm, dtype=torch.float32)
    Y = torch.tensor(y_tgt, dtype=torch.float32)
    TL = torch.log(Y[:, 3:6] + 0.05)
    n_samples = X.shape[0]
    in_dim, h_dim, out_dim = 16, hidden_dim, 8

    def ste_fp16(t: Any) -> Any:
        tc = torch.clamp(t, -6.0, 6.0)
        return tc + (tc.half().float() - tc).detach()

    W0 = torch.nn.Parameter(torch.empty(h_dim, in_dim).uniform_(-0.35, 0.35))
    b0 = torch.nn.Parameter(torch.zeros(h_dim))
    W1 = torch.nn.Parameter(torch.empty(h_dim, h_dim).uniform_(-0.35, 0.35))
    b1 = torch.nn.Parameter(torch.zeros(h_dim))
    W2 = torch.nn.Parameter(torch.empty(out_dim, h_dim).uniform_(-0.25, 0.25))
    b2 = torch.nn.Parameter(torch.tensor([0.0, -0.4, 2.8, -0.5, -0.5, -1.5, 0.0, 0.0]))

    opt = torch.optim.Adam(
        [
            {"params": [W0, W1, W2], "weight_decay": weight_decay},
            {"params": [b0, b1, b2], "weight_decay": 0.0},
        ],
        lr=lr_init,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr_init * 0.04)

    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        for s in range(0, n_samples, batch_size):
            idx = perm[s : s + batch_size]
            xb, yb, tlb = X[idx], Y[idx], TL[idx]
            h1 = torch.tanh(xb @ ste_fp16(W0).T + ste_fp16(b0))
            h2 = torch.tanh(h1 @ ste_fp16(W1).T + ste_fp16(b1))
            yr = h2 @ ste_fp16(W2).T + ste_fp16(b2)

            f1_p = 0.5 + 0.5 * torch.tanh(yr[:, 0])
            f2_p = 0.5 + 0.5 * torch.tanh(yr[:, 1])
            pen = torch.relu(f1_p + f2_p - 1.0)
            sp = torch.nn.functional.softplus(yr[:, 3:6])
            lr_err = torch.log(sp + 0.05) - tlb
            loss = (
                1.1 * (
                    torch.nn.functional.binary_cross_entropy_with_logits(2.0 * yr[:, 0], yb[:, 0])
                    + torch.nn.functional.binary_cross_entropy_with_logits(2.0 * yr[:, 1], yb[:, 1])
                )
                + 1.75 * (pen ** 2).mean()
                + 0.175 * ((yr[:, 2] - yb[:, 2]) ** 2).mean()
                + 0.35 * (lr_err[:, 0] ** 2 + lr_err[:, 1] ** 2 + 0.5 * lr_err[:, 2] ** 2).mean()
                + 1.3 * ((yr[:, 6] - yb[:, 6]) ** 2).mean()
                + 0.5 * ((yr[:, 7] - yb[:, 6]) ** 2).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    def to_f16_list(t: Any) -> List[float]:
        return torch.clamp(t.detach(), -6.0, 6.0).half().float().reshape(-1).tolist()

    return [
        cp.MlpLayer(in_features=in_dim, out_features=h_dim, weights=to_f16_list(W0), biases=to_f16_list(b0)),
        cp.MlpLayer(in_features=h_dim, out_features=h_dim, weights=to_f16_list(W1), biases=to_f16_list(b1)),
        cp.MlpLayer(in_features=h_dim, out_features=out_dim, weights=to_f16_list(W2), biases=to_f16_list(b2)),
    ]


def train_alloy_mlp(
    alloy_id: str,
    hidden_dim: int = 16,
    epochs: int = 160,
    n_train: int = 768,
    n_val: int = 256,
    seed: int = 42,
    backend: str = "auto",
    dataset_npz: Optional[Path] = None,
) -> Tuple[cp.KineticsMlp, TrainingReport]:
    """
    Train a real FP16-QAT 16 -> H -> H -> 8 residual Neural-ODE MLP for `alloy_id`,
    round-trip through exact binary AMLP v1 packing, and compute ablation metrics.
    When `dataset_npz` is supplied, trains & validates directly on external GPU
    CPFEM + ab-initio uMLIP trajectories (X_train, Y_train, X_val, Y_val).
    """
    t0 = time.perf_counter()
    spec = get_alloy_spec(alloy_id)

    if backend == "auto":
        chosen = "numpy" if HAS_NUMPY else "stdlib"
    elif backend == "numpy":
        if not HAS_NUMPY:
            raise RuntimeError("Requested --backend=numpy but numpy is not installed")
        chosen = "numpy"
    elif backend == "torch":
        if not HAS_TORCH:
            raise RuntimeError("Requested --backend=torch but torch is not installed")
        chosen = "torch"
    elif backend == "stdlib":
        chosen = "stdlib"
    else:
        raise ValueError(f"Unknown backend: {backend!r}")

    seed_offset = {cid: idx * 1000 for idx, cid in enumerate(ALL_TRAINABLE_CARD_IDS)}[alloy_id]
    if dataset_npz is not None:
        if dataset_npz.name.endswith(".json.gz") or dataset_npz.suffix == ".json":
            opener = gzip.open if dataset_npz.name.endswith(".json.gz") else open
            with opener(dataset_npz, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
            x_train_raw = [[float(v) for v in row] for row in data["X_train"]]
            y_train = [tuple(float(v) for v in row) for row in data["Y_train"]]
            x_val_raw = [[float(v) for v in row] for row in data["X_val"]]
            y_val = [tuple(float(v) for v in row) for row in data["Y_val"]]
        else:
            if not HAS_NUMPY:
                raise RuntimeError("NumPy is required to load .npz datasets (use .json.gz for pure stdlib)")
            data = np.load(dataset_npz)
            x_train_raw = data["X_train"].astype(np.float64).tolist()
            y_train = [tuple(float(v) for v in row) for row in data["Y_train"].astype(np.float64)]
            x_val_raw = data["X_val"].astype(np.float64).tolist()
            y_val = [tuple(float(v) for v in row) for row in data["Y_val"].astype(np.float64)]
        n_train = len(x_train_raw)
        n_val = len(x_val_raw)
    else:
        x_train_raw, y_train = generate_physics_dataset(spec, n_train, seed + seed_offset + 1)
        x_val_raw, y_val = generate_physics_dataset(spec, n_val, seed + seed_offset + 999)

    x_train_norm = [normalize_input(r, spec.input_mean, spec.input_scale) for r in x_train_raw]

    trainer_fn = {
        "stdlib": _train_stdlib_qat,
        "numpy": _train_numpy_qat,
        "torch": _train_torch_qat,
    }[chosen]

    layers = trainer_fn(
        x_norm=x_train_norm,
        y_tgt=y_train,
        hidden_dim=hidden_dim,
        epochs=epochs,
        lr_init=0.028,
        batch_size=32,
        weight_decay=3e-4,
        seed=seed + seed_offset + 7,
    )

    mlp_raw = cp.KineticsMlp(
        in_dim=16,
        hidden_dim=hidden_dim,
        num_hidden=2,
        out_dim=8,
        input_mean=list(spec.input_mean),
        input_scale=list(spec.input_scale),
        layers=layers,
        flags=cp.AMLP_FLAG_RESIDUAL_ENABLED,  # bit0 = 1 (active), bit1 = 0 (tanh)
        version=cp.ABI_VERSION,
        reserved=0,
    )

    # Exact binary FP16 round-trip before computing validation metrics
    blob = cp.pack_kinetics_mlp(mlp_raw)
    mlp_q = cp.unpack_kinetics_mlp(blob)
    errs = cp.validate_kinetics_mlp(mlp_q)
    if errs:
        raise RuntimeError(f"Trained AMLP failed validation for {alloy_id}: {errs}")

    metrics = _compute_ablation_metrics(spec, mlp_q, x_val_raw, y_val)
    elapsed = time.perf_counter() - t0

    j_face = j_far_p = j_far_m = None
    if alloy_id == "fe_c":
        j_face, j_far_p, j_far_m = simulate_fec_jominy_check(mlp_q)

    report = TrainingReport(
        alloy_id=alloy_id,
        backend=chosen,
        epochs=epochs,
        n_train=n_train,
        n_val=n_val,
        elapsed_s=elapsed,
        jominy_face_fM=j_face,
        jominy_far_fP=j_far_p,
        jominy_far_fM=j_far_m,
        **metrics,
    )
    return mlp_q, report


def print_ablation_table(reports: Sequence[TrainingReport]) -> None:
    print("\n=== FP16-QAT Tiny Residual Neural-ODE Ablation (16->16->16->8, 1,520 B AMLP v1) ===")
    print(
        "| Alloy | Phase MAE (Analytic -> +MLP) | Yield r_y MAE (Analytic -> +MLP) | "
        "Total MAE (Analytic -> +MLP, Red.) | Total RMSE (Analytic -> +MLP, Red.) | OOD Safe | Time |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in reports:
        ood_str = "PASS" if (r.ood_all_finite and r.ood_all_bounded) else "FAIL"
        print(
            f"| `{r.alloy_id}` "
            f"| {r.backbone_phase_mae:.4f} -> **{r.mlp_phase_mae:.4f}** "
            f"| {r.backbone_yield_mae:.4f} -> **{r.mlp_yield_mae:.4f}** "
            f"| {r.backbone_total_mae:.4f} -> **{r.mlp_total_mae:.4f}** (**-{r.mae_reduction_pct:.1f}%**) "
            f"| {r.backbone_total_rmse:.4f} -> **{r.mlp_total_rmse:.4f}** (**-{r.rmse_reduction_pct:.1f}%**) "
            f"| {ood_str} | {r.elapsed_s:.2f}s |"
        )
    for r in reports:
        if r.alloy_id == "fe_c" and r.jominy_face_fM is not None:
            print(
                f"  [fe_c Jominy 1045 trajectory check] Quenched face f_mart={r.jominy_face_fM:.3f} (>0.90) | "
                f"Slow far-end f_pearl={r.jominy_far_fP:.3f} (>0.50), f_mart={r.jominy_far_fM:.3f} (<0.25)"
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="FP16-QAT Straight-Through Trainer for 16->16->16->8 AMLP v1 kinetics_mlp.bin"
    )
    parser.add_argument("--all", action="store_true", help="Train core 3 alloys (fe_c, cu_sn_bronze, fe_ti)")
    parser.add_argument("--diverse", action="store_true", help="Train all 11 diverse material cards")
    parser.add_argument("--all-cards", action="store_true", help="Train all 14 cards (3 core + 11 diverse)")
    parser.add_argument("--alloy", choices=list(ALL_TRAINABLE_CARD_IDS), default=None, help="Single card to train")
    parser.add_argument("--out-root", type=Path, default=Path("cards"), help="Root cards directory")
    parser.add_argument("--out", type=Path, default=None, help="Output .bin path for single --alloy")
    parser.add_argument("--hidden-dim", type=int, default=16, help="Hidden width (default 16 = 1,520 B AMLP)")
    parser.add_argument("--epochs", type=int, default=160, help="Training epochs (default 160)")
    parser.add_argument("--n-train", type=int, default=768, help="Training sample count")
    parser.add_argument("--n-val", type=int, default=256, help="Validation sample count")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--backend", choices=["auto", "stdlib", "numpy", "torch"], default="auto")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional directory of external GPU CPFEM/ab-initio <alloy>_cpfem_abinitio.npz datasets",
    )
    parser.add_argument("--json-report", type=Path, default=None, help="Optional JSON metrics export")
    args = parser.parse_args(argv)

    if not args.all and not args.diverse and not args.all_cards and args.alloy is None:
        args.all = True

    if args.all_cards:
        alloys = list(ALL_TRAINABLE_CARD_IDS)
    elif args.diverse:
        alloys = list(DIVERSE_CARD_IDS)
    elif args.all:
        alloys = ["fe_c", "cu_sn_bronze", "fe_ti"]
    else:
        alloys = [args.alloy]
    reports: List[TrainingReport] = []

    for alloy_id in alloys:
        assert alloy_id is not None
        ds_npz = None
        if args.dataset_dir is not None:
            for ext in ("_cpfem_abinitio.npz", "_cpfem_abinitio.json.gz", "_cpfem_abinitio.json"):
                cand = args.dataset_dir / f"{alloy_id}{ext}"
                if cand.exists() and (not ext.endswith(".npz") or HAS_NUMPY):
                    ds_npz = cand
                    break
        mlp, rep = train_alloy_mlp(
            alloy_id=alloy_id,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            n_train=args.n_train,
            n_val=args.n_val,
            seed=args.seed,
            backend=args.backend,
            dataset_npz=ds_npz,
        )
        out_path = (
            args.out
            if (args.alloy is not None and not args.all and not args.diverse and not args.all_cards and args.out is not None)
            else (args.out_root / alloy_id / "kinetics_mlp.bin")
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        blob = cp.pack_kinetics_mlp(mlp)
        out_path.write_bytes(blob)
        print(
            f"[OK] Trained {alloy_id} FP16-QAT AMLP ({rep.backend}, {len(blob)} B, flags=0x{mlp.flags:x}) -> {out_path} "
            f"[MAE -{rep.mae_reduction_pct:.1f}%, RMSE -{rep.rmse_reduction_pct:.1f}%, {rep.elapsed_s:.2f}s]"
        )
        reports.append(rep)

    print_ablation_table(reports)

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(
            json.dumps([r.__dict__ for r in reports], indent=2) + "\n",
            encoding="utf-8",
        )

    for r in reports:
        if not (r.ood_all_finite and r.ood_all_bounded):
            print(f"[FAIL] OOD safety check failed for {r.alloy_id}", file=sys.stderr)
            return 1
        if r.mlp_total_mae >= r.backbone_total_mae or r.mlp_total_rmse >= r.backbone_total_rmse:
            print(f"[FAIL] Trained MLP did not improve over analytic backbone for {r.alloy_id}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
