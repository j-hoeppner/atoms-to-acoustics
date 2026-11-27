#!/usr/bin/env python3
"""
Material Card Binary Packer, Unpacker, Validator, and Baseline Fe-C Generator.

Dependency-light Python 3 (stdlib only; optional NumPy acceleration when installed).
Implements ABI v1 as specified in baker/schema.md:
  - thermo_lut.bin   ("ALUT", 32B header + 32B domain bounds + RGBA16F layers)
  - kinetics_mlp.bin ("AMLP", 32B header + 128B FP32 mean/scale + packed FP16 layers)
  - card.json
  - validation_ref.json

Usage:
  python baker/card_pack.py --generate-baseline-fec --out cards/fe_c
  python baker/card_pack.py --validate cards/fe_c
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False


# =============================================================================
# ABI Constants (locked to baker/schema.md and engine/include/engine/sim_shared.h)
# =============================================================================

ABI_VERSION = 1

ALUT_MAGIC = b"ALUT"
ALUT_HEADER_FMT = "<4s7I"  # 32 bytes
ALUT_BOUNDS_FMT = "<8f"    # 32 bytes
ALUT_HEADER_SIZE = 32
ALUT_BOUNDS_SIZE = 32
ALUT_CHANNELS = 4

ALUT_FLAG_H_IN_KJ_KG = 1 << 0     # Layer 0 R stored in kJ/kg (multiply by 1000 for J/kg)
ALUT_FLAG_H_EXCESS_293K = 1 << 1  # H referenced to T_ref = 293.15 K

AMLP_MAGIC = b"AMLP"
AMLP_HEADER_FMT = "<4s7I"  # 32 bytes
AMLP_HEADER_SIZE = 32
AMLP_DEFAULT_IN_DIM = 16
AMLP_DEFAULT_NUM_HIDDEN = 2
AMLP_DEFAULT_OUT_DIM = 8

AMLP_FLAG_RESIDUAL_ENABLED = 1 << 0
AMLP_FLAG_ACT_SILU = 1 << 1

FP16_MAX = 65504.0
FP16_MIN = -65504.0


# =============================================================================
# Pure-Python / Optional-NumPy IEEE-754 float16 helpers
# =============================================================================

def clamp_fp16(value: float) -> float:
    """Clamp finite float to IEEE-754 binary16 finite bounds; reject NaN/Inf."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float cannot be packed to FP16: {value!r}")
    if value > FP16_MAX:
        return FP16_MAX
    if value < FP16_MIN:
        return FP16_MIN
    return float(value)


def pack_f16_list(values: Sequence[float]) -> bytes:
    """Pack a flat sequence of floats to little-endian IEEE-754 float16 bytes."""
    if HAS_NUMPY:
        arr = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite float encountered while packing FP16 array.")
        arr = np.clip(arr, FP16_MIN, FP16_MAX).astype("<f2")
        return arr.tobytes()
    clamped = [clamp_fp16(v) for v in values]
    return struct.pack(f"<{len(clamped)}e", *clamped)


def unpack_f16_list(data: bytes) -> List[float]:
    """Unpack little-endian IEEE-754 float16 bytes to a Python list of floats."""
    if len(data) % 2 != 0:
        raise ValueError(f"FP16 payload byte length must be even, got {len(data)}")
    n = len(data) // 2
    if HAS_NUMPY:
        arr = np.frombuffer(data, dtype="<f2").astype(np.float64)
        return arr.tolist()
    return list(struct.unpack(f"<{n}e", data))


# =============================================================================
# Data Structures for ALUT and AMLP
# =============================================================================

@dataclass
class ThermoLut:
    width: int
    height: int
    layers: int
    t_min: float
    t_max: float
    x_min: float
    x_max: float
    h_min: float
    h_max: float
    data: List[float]  # Flat length layers * height * width * 4
    flags: int = ALUT_FLAG_H_IN_KJ_KG | ALUT_FLAG_H_EXCESS_293K
    channels: int = ALUT_CHANNELS
    version: int = ABI_VERSION
    reserved: int = 0
    pad0: float = 0.0
    pad1: float = 0.0

    def expected_count(self) -> int:
        return self.layers * self.height * self.width * self.channels

    def texel(self, layer: int, y: int, x: int) -> Tuple[float, float, float, float]:
        base = ((layer * self.height + y) * self.width + x) * self.channels
        return (
            self.data[base + 0],
            self.data[base + 1],
            self.data[base + 2],
            self.data[base + 3],
        )

    def h_scale_to_J_kg(self) -> float:
        return 1000.0 if (self.flags & ALUT_FLAG_H_IN_KJ_KG) else 1.0


@dataclass
class MlpLayer:
    in_features: int
    out_features: int
    weights: List[float]  # Row-major [out_features][in_features]
    biases: List[float]   # Length [out_features]


@dataclass
class KineticsMlp:
    in_dim: int
    hidden_dim: int
    num_hidden: int
    out_dim: int
    input_mean: List[float]
    input_scale: List[float]
    layers: List[MlpLayer]
    flags: int = 0
    version: int = ABI_VERSION
    reserved: int = 0

    def evaluate(self, raw_inputs: Sequence[float]) -> List[float]:
        """Reference CPU forward pass matching GPU f16 shader math."""
        if len(raw_inputs) != self.in_dim:
            raise ValueError(f"Expected {self.in_dim} inputs, got {len(raw_inputs)}")
        # Normalize inputs with clamping to [-8, 8]
        x = [
            max(-8.0, min(8.0, (float(raw_inputs[i]) - self.input_mean[i]) / self.input_scale[i]))
            for i in range(self.in_dim)
        ]
        use_silu = bool(self.flags & AMLP_FLAG_ACT_SILU)
        for idx, layer in enumerate(self.layers):
            out = [0.0] * layer.out_features
            w = layer.weights
            b = layer.biases
            n_in = layer.in_features
            for r in range(layer.out_features):
                acc = b[r]
                row_off = r * n_in
                for c in range(n_in):
                    acc += w[row_off + c] * x[c]
                if idx < len(self.layers) - 1:
                    if use_silu:
                        acc = acc / (1.0 + math.exp(-max(-20.0, min(20.0, acc))))
                    else:
                        acc = math.tanh(acc)
                out[r] = acc
            x = out
        return x


# =============================================================================
# Binary Pack / Unpack Functions
# =============================================================================

def pack_thermo_lut(lut: ThermoLut) -> bytes:
    """Serialize ThermoLut into exact ALUT v1 binary bytes."""
    if lut.version != ABI_VERSION:
        raise ValueError(f"Unsupported ALUT version: {lut.version}")
    if lut.channels != ALUT_CHANNELS:
        raise ValueError(f"ALUT channels must be {ALUT_CHANNELS}, got {lut.channels}")
    if lut.width < 2 or lut.height < 1 or lut.layers < 1:
        raise ValueError(f"Invalid ALUT dims: {lut.width}x{lut.height}x{lut.layers}")
    expected = lut.expected_count()
    if len(lut.data) != expected:
        raise ValueError(f"ALUT payload length {len(lut.data)} != expected {expected}")

    header = struct.pack(
        ALUT_HEADER_FMT,
        ALUT_MAGIC,
        lut.version,
        lut.width,
        lut.height,
        lut.layers,
        lut.channels,
        lut.flags,
        lut.reserved,
    )
    bounds = struct.pack(
        ALUT_BOUNDS_FMT,
        float(lut.t_min),
        float(lut.t_max),
        float(lut.x_min),
        float(lut.x_max),
        float(lut.h_min),
        float(lut.h_max),
        float(lut.pad0),
        float(lut.pad1),
    )
    payload = pack_f16_list(lut.data)
    return header + bounds + payload


def unpack_thermo_lut(blob: bytes) -> ThermoLut:
    """Deserialize ALUT v1 binary bytes into ThermoLut."""
    min_size = ALUT_HEADER_SIZE + ALUT_BOUNDS_SIZE
    if len(blob) < min_size:
        raise ValueError(f"ALUT buffer too small: {len(blob)} < {min_size}")
    magic, version, width, height, layers, channels, flags, reserved = struct.unpack_from(
        ALUT_HEADER_FMT, blob, 0
    )
    if magic != ALUT_MAGIC:
        raise ValueError(f"Bad ALUT magic: {magic!r}")
    if version != ABI_VERSION:
        raise ValueError(f"Unsupported ALUT version: {version}")
    if channels != ALUT_CHANNELS:
        raise ValueError(f"Unsupported ALUT channels: {channels}")
    t_min, t_max, x_min, x_max, h_min, h_max, pad0, pad1 = struct.unpack_from(
        ALUT_BOUNDS_FMT, blob, ALUT_HEADER_SIZE
    )
    expected_payload_bytes = layers * height * width * channels * 2
    actual_payload_bytes = len(blob) - min_size
    if actual_payload_bytes != expected_payload_bytes:
        raise ValueError(
            f"ALUT payload size mismatch: got {actual_payload_bytes} B, "
            f"expected {expected_payload_bytes} B"
        )
    data = unpack_f16_list(blob[min_size:])
    return ThermoLut(
        width=width,
        height=height,
        layers=layers,
        t_min=t_min,
        t_max=t_max,
        x_min=x_min,
        x_max=x_max,
        h_min=h_min,
        h_max=h_max,
        data=data,
        flags=flags,
        channels=channels,
        version=version,
        reserved=reserved,
        pad0=pad0,
        pad1=pad1,
    )


def _expected_mlp_dims(in_dim: int, hidden_dim: int, num_hidden: int, out_dim: int) -> List[Tuple[int, int]]:
    dims: List[Tuple[int, int]] = [(in_dim, hidden_dim)]
    for _ in range(num_hidden - 1):
        dims.append((hidden_dim, hidden_dim))
    dims.append((hidden_dim, out_dim))
    return dims


def pack_kinetics_mlp(mlp: KineticsMlp) -> bytes:
    """Serialize KineticsMlp into exact AMLP v1 binary bytes."""
    if mlp.version != ABI_VERSION:
        raise ValueError(f"Unsupported AMLP version: {mlp.version}")
    if mlp.in_dim <= 0 or mlp.hidden_dim <= 0 or mlp.num_hidden < 1 or mlp.out_dim <= 0:
        raise ValueError("Invalid AMLP layer dimensions")
    if len(mlp.input_mean) != mlp.in_dim or len(mlp.input_scale) != mlp.in_dim:
        raise ValueError("AMLP input_mean/input_scale length must equal in_dim")
    for i, (m, s) in enumerate(zip(mlp.input_mean, mlp.input_scale)):
        if not (math.isfinite(m) and math.isfinite(s)) or s <= 0.0:
            raise ValueError(f"Invalid normalization stats at feature {i}: mean={m}, scale={s}")

    expected_dims = _expected_mlp_dims(mlp.in_dim, mlp.hidden_dim, mlp.num_hidden, mlp.out_dim)
    if len(mlp.layers) != len(expected_dims):
        raise ValueError(f"Expected {len(expected_dims)} affine layers, got {len(mlp.layers)}")

    header = struct.pack(
        AMLP_HEADER_FMT,
        AMLP_MAGIC,
        mlp.version,
        mlp.in_dim,
        mlp.hidden_dim,
        mlp.num_hidden,
        mlp.out_dim,
        mlp.flags,
        mlp.reserved,
    )
    norm_block = struct.pack(f"<{mlp.in_dim}f", *[float(v) for v in mlp.input_mean])
    norm_block += struct.pack(f"<{mlp.in_dim}f", *[float(v) for v in mlp.input_scale])

    chunks = [header, norm_block]
    for idx, (layer, (exp_in, exp_out)) in enumerate(zip(mlp.layers, expected_dims)):
        if layer.in_features != exp_in or layer.out_features != exp_out:
            raise ValueError(
                f"Layer {idx} shape ({layer.in_features}->{layer.out_features}) "
                f"!= expected ({exp_in}->{exp_out})"
            )
        if len(layer.weights) != exp_in * exp_out:
            raise ValueError(f"Layer {idx} weight count mismatch")
        if len(layer.biases) != exp_out:
            raise ValueError(f"Layer {idx} bias count mismatch")
        chunks.append(pack_f16_list(layer.weights))
        chunks.append(pack_f16_list(layer.biases))
    return b"".join(chunks)


def unpack_kinetics_mlp(blob: bytes) -> KineticsMlp:
    """Deserialize AMLP v1 binary bytes into KineticsMlp."""
    if len(blob) < AMLP_HEADER_SIZE:
        raise ValueError(f"AMLP buffer too small: {len(blob)} < {AMLP_HEADER_SIZE}")
    magic, version, in_dim, hidden_dim, num_hidden, out_dim, flags, reserved = struct.unpack_from(
        AMLP_HEADER_FMT, blob, 0
    )
    if magic != AMLP_MAGIC:
        raise ValueError(f"Bad AMLP magic: {magic!r}")
    if version != ABI_VERSION:
        raise ValueError(f"Unsupported AMLP version: {version}")
    if in_dim <= 0 or hidden_dim <= 0 or num_hidden < 1 or out_dim <= 0:
        raise ValueError("Invalid AMLP header dimensions")

    norm_bytes = in_dim * 2 * 4
    offset = AMLP_HEADER_SIZE
    if len(blob) < offset + norm_bytes:
        raise ValueError("AMLP buffer truncated inside normalization block")
    input_mean = list(struct.unpack_from(f"<{in_dim}f", blob, offset))
    offset += in_dim * 4
    input_scale = list(struct.unpack_from(f"<{in_dim}f", blob, offset))
    offset += in_dim * 4

    expected_dims = _expected_mlp_dims(in_dim, hidden_dim, num_hidden, out_dim)
    layers: List[MlpLayer] = []
    for n_in, n_out in expected_dims:
        w_bytes = n_in * n_out * 2
        b_bytes = n_out * 2
        if offset + w_bytes + b_bytes > len(blob):
            raise ValueError("AMLP buffer truncated inside weight/bias payload")
        weights = unpack_f16_list(blob[offset : offset + w_bytes])
        offset += w_bytes
        biases = unpack_f16_list(blob[offset : offset + b_bytes])
        offset += b_bytes
        layers.append(MlpLayer(in_features=n_in, out_features=n_out, weights=weights, biases=biases))

    if offset != len(blob):
        raise ValueError(f"AMLP trailing bytes detected: consumed {offset}, total {len(blob)}")

    return KineticsMlp(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        num_hidden=num_hidden,
        out_dim=out_dim,
        input_mean=input_mean,
        input_scale=input_scale,
        layers=layers,
        flags=flags,
        version=version,
        reserved=reserved,
    )


def make_zero_residual_mlp(
    hidden_dim: int = 16,
    num_hidden: int = AMLP_DEFAULT_NUM_HIDDEN,
    input_mean: Optional[Sequence[float]] = None,
    input_scale: Optional[Sequence[float]] = None,
) -> KineticsMlp:
    """Create a Phase-1 zero-residual 16 -> H -> H -> 8 FP16 MLP stub."""
    in_dim = AMLP_DEFAULT_IN_DIM
    out_dim = AMLP_DEFAULT_OUT_DIM
    default_mean = [
        900.0,   # T [K]
        0.0,     # dT/dt [K/s]
        0.8,     # x_alloy [wt% C]
        0.25,    # f_1 (austenite)
        0.50,    # f_2 (ferrite+pearlite)
        0.25,    # f_3 (martensite/bainite/cementite)
        3.0,     # ln_d_um (~20 um)
        28.0,    # ln_rho_disl (~1.4e12 m^-2)
        0.05,    # eps_p
        0.0,     # log_eps_dot
        0.0,     # p_hydro [GPa]
        0.3,     # sigma_vM [GPa]
        0.0,     # cos(3*theta_L)
        0.0,     # texture_s
        0.33,    # (n.e_max)^2
        0.0,     # D_damage
    ]
    default_scale = [
        500.0, 200.0, 0.5, 0.5, 0.5, 0.5, 2.0, 4.0,
        0.2, 4.0, 1.0, 0.5, 1.0, 1.0, 0.5, 0.5,
    ]
    mean = list(input_mean) if input_mean is not None else default_mean
    scale = list(input_scale) if input_scale is not None else default_scale

    dims = _expected_mlp_dims(in_dim, hidden_dim, num_hidden, out_dim)
    layers = [
        MlpLayer(
            in_features=n_in,
            out_features=n_out,
            weights=[0.0] * (n_in * n_out),
            biases=[0.0] * n_out,
        )
        for n_in, n_out in dims
    ]
    return KineticsMlp(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        num_hidden=num_hidden,
        out_dim=out_dim,
        input_mean=mean,
        input_scale=scale,
        layers=layers,
        flags=0,  # bit0 = 0 => zero-residual stub
        version=ABI_VERSION,
        reserved=0,
    )


# =============================================================================
# Physical Sanity Validators
# =============================================================================

def validate_thermo_lut(lut: ThermoLut) -> List[str]:
    """Validate physical invariants and numerical safety of a ThermoLut. Returns list of errors."""
    errors: List[str] = []
    if lut.version != ABI_VERSION:
        errors.append(f"ALUT version {lut.version} != {ABI_VERSION}")
    if lut.channels != ALUT_CHANNELS:
        errors.append(f"ALUT channels {lut.channels} != {ALUT_CHANNELS}")
    if lut.layers < 3:
        errors.append(f"ALUT layers {lut.layers} < 3 required semantic layers")
    if not (lut.t_min > 0.0 and lut.t_max > lut.t_min):
        errors.append(f"Invalid T bounds: [{lut.t_min}, {lut.t_max}]")
    if not (lut.x_max >= lut.x_min):
        errors.append(f"Invalid x bounds: [{lut.x_min}, {lut.x_max}]")
    if not (lut.h_max > lut.h_min):
        errors.append(f"Invalid H bounds: [{lut.h_min}, {lut.h_max}]")

    for i, val in enumerate(lut.data):
        if not math.isfinite(val):
            errors.append(f"Non-finite texel value at index {i}: {val}")
            return errors

    h_scale = lut.h_scale_to_J_kg()
    for y in range(lut.height):
        prev_h = None
        prev_t_inv = None
        for x in range(lut.width):
            h_raw, t_inv, f_liq, rho = lut.texel(0, y, x)
            e_gpa, nu, alpha_1e5, k_wmK = lut.texel(1, y, x)
            f_aust, f_fp, f_cem, dg = lut.texel(2, y, x)

            h_j = h_raw * h_scale
            if prev_h is not None and not (h_j > prev_h):
                errors.append(
                    f"H(T) not strictly monotonic at y={y}, x={x}: {h_j:.2f} <= {prev_h:.2f} J/kg"
                )
                break
            prev_h = h_j

            if prev_t_inv is not None and t_inv < prev_t_inv - 1.5:
                errors.append(
                    f"T_inv(H) decreased at y={y}, x={x}: {t_inv:.2f} < {prev_t_inv:.2f} K"
                )
                break
            prev_t_inv = t_inv

            if not (lut.t_min - 2.0 <= t_inv <= lut.t_max + 2.0):
                errors.append(f"T_inv out of bounds at ({y},{x}): {t_inv}")
                break
            if not (0.0 <= f_liq <= 1.005):
                errors.append(f"f_liq out of [0,1] at ({y},{x}): {f_liq}")
                break
            if rho <= 0.0:
                errors.append(f"rho <= 0 at ({y},{x}): {rho}")
                break
            if e_gpa < 0.0:
                errors.append(f"E_GPa < 0 at ({y},{x}): {e_gpa}")
                break
            if not (-0.99 < nu < 0.5):
                errors.append(f"nu out of (-1, 0.5) at ({y},{x}): {nu}")
                break
            if k_wmK <= 0.0:
                errors.append(f"k_W_mK <= 0 at ({y},{x}): {k_wmK}")
                break
            for fname, fval in (("f_aust", f_aust), ("f_fp", f_fp), ("f_cem", f_cem)):
                if not (-0.005 <= fval <= 1.005):
                    errors.append(f"{fname} out of [0,1] at ({y},{x}): {fval}")
                    break
            f_sum = f_liq + f_aust + f_fp + f_cem
            if abs(f_sum - 1.0) > 0.025:
                errors.append(f"Phase fractions sum to {f_sum:.4f} != 1.0 at ({y},{x})")
                break
        if errors:
            break
    return errors


def validate_kinetics_mlp(mlp: KineticsMlp) -> List[str]:
    """Validate structural and numerical integrity of a KineticsMlp."""
    errors: List[str] = []
    if mlp.version != ABI_VERSION:
        errors.append(f"AMLP version {mlp.version} != {ABI_VERSION}")
    if mlp.in_dim != AMLP_DEFAULT_IN_DIM:
        errors.append(f"AMLP in_dim {mlp.in_dim} != {AMLP_DEFAULT_IN_DIM}")
    if mlp.out_dim != AMLP_DEFAULT_OUT_DIM:
        errors.append(f"AMLP out_dim {mlp.out_dim} != {AMLP_DEFAULT_OUT_DIM}")
    if mlp.hidden_dim <= 0 or (mlp.hidden_dim % 8) != 0:
        errors.append(f"AMLP hidden_dim {mlp.hidden_dim} must be a positive multiple of 8")
    if mlp.num_hidden < 1:
        errors.append(f"AMLP num_hidden {mlp.num_hidden} < 1")
    for i, (m, s) in enumerate(zip(mlp.input_mean, mlp.input_scale)):
        if not (math.isfinite(m) and math.isfinite(s)) or s <= 0.0:
            errors.append(f"Invalid norm stats at input {i}: mean={m}, scale={s}")
    for li, layer in enumerate(mlp.layers):
        if any(not math.isfinite(v) for v in layer.weights):
            errors.append(f"Non-finite weight in layer {li}")
        if any(not math.isfinite(v) for v in layer.biases):
            errors.append(f"Non-finite bias in layer {li}")
    if not errors:
        probe = mlp.evaluate(mlp.input_mean)
        if any(not math.isfinite(v) for v in probe):
            errors.append(f"Non-finite MLP evaluation output: {probe}")
        if (mlp.flags & AMLP_FLAG_RESIDUAL_ENABLED) == 0:
            if any(abs(v) > 1e-6 for v in probe):
                errors.append(f"Zero-residual MLP stub returned non-zero output: {probe}")
    return errors


def validate_card_directory(card_dir: Path) -> List[str]:
    """Validate an entire cards/<alloy>/ directory against ABI v1."""
    errors: List[str] = []
    card_json_path = card_dir / "card.json"
    if not card_json_path.is_file():
        return [f"Missing required file: {card_json_path}"]

    with card_json_path.open("r", encoding="utf-8") as f:
        card = json.load(f)

    if card.get("abi_version") != ABI_VERSION:
        errors.append(f"card.json abi_version != {ABI_VERSION}")
    if card.get("kind") not in {"solid", "fluid", "granular"}:
        errors.append(f"Unknown material kind: {card.get('kind')!r} (expected solid|fluid|granular)")

    ref = card.get("reference_state", {})
    kind = card.get("kind")
    if ref.get("rho0_kg_m3", 0.0) <= 0.0:
        errors.append("reference_state.rho0_kg_m3 must be > 0")
    if kind == "fluid":
        if ref.get("K_Pa", 0.0) <= 0.0:
            errors.append("fluid reference_state.K_Pa must be > 0")
        if ref.get("E_Pa", 0.0) < 0.0:
            errors.append("fluid reference_state.E_Pa must be >= 0")
        if "nu" in ref:
            nu = ref["nu"]
            if not (-1.0 < nu < 0.5):
                errors.append(f"reference_state.nu out of (-1, 0.5): {nu}")
    else:
        nu = ref.get("nu", 1.0)
        if not (-1.0 < nu < 0.5):
            errors.append(f"reference_state.nu out of (-1, 0.5): {nu}")
        if ref.get("E_Pa", 0.0) <= 0.0:
            errors.append("reference_state.E_Pa must be > 0")

    eos = card.get("elasticity_eos", {})
    tait_n = eos.get("tait_n", 1.0)
    if abs(tait_n - 1.0) < 1e-6 or tait_n <= 0.0:
        errors.append(f"Invalid Tait exponent tait_n={tait_n} (must be > 0 and != 1)")

    files = card.get("files", {})
    lut_path = card_dir / files.get("thermo_lut", "thermo_lut.bin")
    mlp_path = card_dir / files.get("kinetics_mlp", "kinetics_mlp.bin")
    val_path = card_dir / files.get("validation_ref", "validation_ref.json")

    if not lut_path.is_file():
        errors.append(f"Missing {lut_path}")
    else:
        lut = unpack_thermo_lut(lut_path.read_bytes())
        errors.extend(validate_thermo_lut(lut))

    if not mlp_path.is_file():
        errors.append(f"Missing {mlp_path}")
    else:
        mlp = unpack_kinetics_mlp(mlp_path.read_bytes())
        errors.extend(validate_kinetics_mlp(mlp))

    if not val_path.is_file():
        errors.append(f"Missing {val_path}")
    else:
        with val_path.open("r", encoding="utf-8") as f:
            vref = json.load(f)
        if vref.get("abi_version") != ABI_VERSION:
            errors.append(f"validation_ref.json abi_version != {ABI_VERSION}")
        if vref.get("card_id") != card.get("id"):
            errors.append(
                f"validation_ref.json card_id {vref.get('card_id')!r} != card.json id {card.get('id')!r}"
            )
        gates = vref.get("gates", {})
        if not isinstance(gates, dict) or not gates:
            errors.append("validation_ref.json missing non-empty 'gates' object")
        elif card.get("id") == "fe_c":
            required_gates = [
                "fe_c_thermodynamics_sanity",
                "elastic_waves_3d",
                "taylor_cylinder_3d",
                "plate_impact_hel_3d",
                "stefan_chvorinov_3d",
                "jominy_and_blade_sori_3d",
                "modal_acoustics_3d",
            ]
            for g in required_gates:
                if g not in gates:
                    errors.append(f"validation_ref.json missing gate: {g}")
        else:
            if "thermodynamics_sanity" not in gates and "fe_c_thermodynamics_sanity" not in gates:
                errors.append("validation_ref.json missing thermodynamics_sanity gate")
    return errors


# =============================================================================
# Analytical SGTE/CALPHAD-Calibrated Fe-C (0.0 - 1.5 wt% C) Baseline Model
# =============================================================================

R_GAS = 8.314462618      # J/(mol*K)
M_FE = 0.055845          # kg/mol
T_REF_K = 293.15         # K (20 C)
T_CURIE_FE_K = 1043.0    # K (770 C)
BETA_BCC_FE = 2.22       # Bohr magnetons
P_BCC = 0.40             # Inden-Hillert-Jarl structure factor for BCC
A1_K = 1000.15           # K (727 C eutectoid)
X_EUTECTOID = 0.77       # wt% C
L_FUSION_FE_J_KG = 247000.0
L_ALPHA_GAMMA_J_KG = 72000.0


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def ihj_g_and_dg(tau: float, p: float = P_BCC) -> Tuple[float, float]:
    """
    Inden-Hillert-Jarl magnetic polynomial g(tau) and dg/dtau for tau = T / T_C.
    Exact CALPHAD/SGTE formulation (Hillert & Jarl 1978).
    """
    tau = max(tau, 1e-4)
    A = 518.0 / 1125.0 + (11692.0 / 15975.0) * (1.0 / p - 1.0)
    c_p = (474.0 / 497.0) * (1.0 / p - 1.0)
    if tau <= 1.0:
        poly = (tau ** 3) / 6.0 + (tau ** 9) / 135.0 + (tau ** 15) / 600.0
        dpoly = 0.5 * (tau ** 2) + (tau ** 8) / 15.0 + (tau ** 14) / 40.0
        g = 1.0 - (1.0 / A) * (79.0 / (140.0 * p * tau) + c_p * poly)
        dg = -(1.0 / A) * (-79.0 / (140.0 * p * tau * tau) + c_p * dpoly)
    else:
        g = -(1.0 / A) * ((tau ** -5) / 10.0 + (tau ** -15) / 315.0 + (tau ** -25) / 1500.0)
        dg = -(1.0 / A) * (-0.5 * (tau ** -6) - (tau ** -16) / 21.0 - (tau ** -26) / 60.0)
    return g, dg


def ihj_magnetic_enthalpy_J_kg(T: float, T_c: float = T_CURIE_FE_K, beta: float = BETA_BCC_FE) -> float:
    """
    Specific magnetic enthalpy H_mag(T) [J/kg] from Inden-Hillert-Jarl G_mag(T):
      G_mag(T) = R * T * ln(beta + 1) * g(tau)
      H_mag(T) = G_mag - T * dG_mag/dT = -R * T * tau * ln(beta + 1) * g'(tau)
    Shifted so H_mag(0 K) = 0 (strictly increasing with T, sharp peak in dH_mag/dT at T_C).
    """
    tau = max(T, 1.0) / T_c
    _, dg = ihj_g_and_dg(tau, P_BCC)
    # Note: dg > 0 for all tau > 0, and H_mag_raw = -R * T * tau * ln(beta+1) * dg
    # Wait: verify sign! G_mag = R*T*ln(b+1)*g(tau). At T->0, g(tau) -> -79/(140*p*A*tau),
    # so G_mag(0) = -R*T_c*ln(b+1)*79/(140*p*A) < 0 (ferromagnetic binding energy).
    # H_mag = G_mag - T * dG_mag/dT = -R * T * tau * ln(beta + 1) * dg_dtau.
    # Since dg_dtau > 0 and H_mag increases from H_mag(0) < 0 toward 0 as T -> inf:
    # Let's add the constant -H_mag(0) = +R * T_c * ln(beta + 1) * 79 / (140 * p * A) so H_mag >= 0!
    A = 518.0 / 1125.0 + (11692.0 / 15975.0) * (1.0 / P_BCC - 1.0)
    h_mag_mol = -R_GAS * T * tau * math.log(beta + 1.0) * dg
    h_mag_0_mol = -R_GAS * T_c * math.log(beta + 1.0) * (79.0 / (140.0 * P_BCC * A))
    return (h_mag_mol - h_mag_0_mol) / M_FE


def fec_phase_temperatures(x_wt: float) -> Dict[str, float]:
    """CALPHAD-calibrated Fe-C transformation temperatures [K] for x_wt in [0.0, 1.5] wt% C."""
    x = max(0.0, min(2.0, x_wt))
    # A3 (alpha -> gamma) for hypoeutectoid steel (x <= 0.77)
    a3 = max(A1_K, 1185.15 - 295.0 * x + 71.5 * x * x)
    # Acm (gamma + Fe3C -> gamma) for hypereutectoid steel (x > 0.77)
    acm = A1_K + max(0.0, x - X_EUTECTOID) * 313.4
    # Solidus (peritectic at 0.17 wt% C -> eutectic 1420 K at 2.11 wt% C)
    if x <= 0.17:
        t_sol = 1811.0 - 252.9 * x
    else:
        t_sol = 1768.0 - 179.4 * (x - 0.17)
    # Liquidus (1811 K at 0 wt% C -> ~1668 K at 1.5 wt% C)
    t_liq = 1811.0 - 78.0 * x - 11.5 * x * x
    # Ensure minimum mushy width >= 4 K for pure Fe numerical smoothness
    if t_liq < t_sol + 4.0:
        t_liq = t_sol + 4.0
    # Martensite start (Andrews 1965 linear formula)
    ms = max(320.0, 812.15 - 423.0 * x)
    # T0 (gamma/alpha equal-G temperature)
    t0 = 0.5 * (a3 + ms) if x <= X_EUTECTOID else max(ms + 120.0, A1_K - 90.0 * (x - X_EUTECTOID))
    return {
        "A1": A1_K,
        "A3": a3,
        "Acm": acm,
        "T_sol": t_sol,
        "T_liq": t_liq,
        "Ms": ms,
        "T0": t0,
    }


def fec_equilibrium_fractions(T: float, x_wt: float) -> Tuple[float, float, float, float]:
    """
    Compute equilibrium mass fractions (f_liq, f_aust, f_ferr_pearl, f_cem_intermet)
    summing identically to 1.0 for Fe-C at (T [K], x_wt [wt% C]).
    """
    pts = fec_phase_temperatures(x_wt)
    f_liq = _smoothstep(pts["T_sol"], pts["T_liq"], T)
    f_solid = 1.0 - f_liq

    # Below A1: pearlite + proeutectoid ferrite (x <= 0.77) or proeutectoid cementite (x > 0.77)
    # Cementite Fe3C is 6.67 wt% C.
    if x_wt <= X_EUTECTOID:
        # Hypoeutectoid: all solid below A1 is ferrite+pearlite; between A1 and A3 transitions to austenite
        pro_cem_low = 0.0
        f_aust_in_solid = _smoothstep(pts["A1"] - 4.0, max(pts["A3"], pts["A1"] + 6.0), T)
        # Sharp eutectoid jump at A1 for the pearlite fraction (x / 0.77)
        pearlite_frac = min(1.0, x_wt / X_EUTECTOID)
        eutectoid_jump = pearlite_frac * _smoothstep(pts["A1"] - 4.0, pts["A1"] + 4.0, T)
        ferrite_dissolve = (1.0 - pearlite_frac) * _smoothstep(
            pts["A1"] + 2.0, max(pts["A3"], pts["A1"] + 8.0), T
        )
        f_aust_in_solid = min(1.0, eutectoid_jump + ferrite_dissolve)
        f_cem_in_solid = pro_cem_low
        f_fp_in_solid = max(0.0, 1.0 - f_aust_in_solid - f_cem_in_solid)
    else:
        # Hypereutectoid: below A1 has pearlite + proeutectoid Fe3C
        pro_cem_max = (x_wt - X_EUTECTOID) / (6.67 - X_EUTECTOID)
        # Pearlite transforms to austenite at A1
        pearl_to_aust = _smoothstep(pts["A1"] - 4.0, pts["A1"] + 4.0, T)
        # Proeutectoid Fe3C dissolves smoothly between A1 and Acm
        cem_dissolve = _smoothstep(pts["A1"], max(pts["Acm"], pts["A1"] + 10.0), T)
        f_cem_in_solid = pro_cem_max * (1.0 - cem_dissolve)
        f_fp_in_solid = (1.0 - pro_cem_max) * (1.0 - pearl_to_aust)
        f_aust_in_solid = max(0.0, 1.0 - f_fp_in_solid - f_cem_in_solid)

    # High-T delta-ferrite pocket near pure Fe (x < 0.25, T > 1667 K) folded into f_cem_intermet slot
    if x_wt < 0.25 and f_solid > 0.0:
        t_a4 = 1667.15 + 594.0 * x_wt
        delta_w = (1.0 - x_wt / 0.25) * _smoothstep(t_a4 - 8.0, t_a4 + 12.0, T)
        transfer = f_aust_in_solid * delta_w
        f_aust_in_solid -= transfer
        f_cem_in_solid += transfer

    f_aust = f_solid * f_aust_in_solid
    f_fp = f_solid * f_fp_in_solid
    f_cem = f_solid * f_cem_in_solid

    # Exact renormalization to sum = 1.0
    total = f_liq + f_aust + f_fp + f_cem
    return f_liq / total, f_aust / total, f_fp / total, f_cem / total


def fec_enthalpy_raw_J_kg(T: float, x_wt: float) -> float:
    """
    Continuous, strictly increasing specific enthalpy H(T, x) [J/kg] combining:
      1. Calibrated SGTE non-magnetic lattice integral (Debye low-T + high-T polynomial),
      2. Inden-Hillert-Jarl BCC magnetic enthalpy H_mag(T) weighted by alpha presence,
      3. Allotropic alpha -> gamma latent enthalpy,
      4. Latent heat of fusion L_fusion across the solidus-liquidus mushy zone.
    """
    # Lattice baseline: C_p_lat(T) = 435 + 0.14*T - 5e6/T^2 (clamped low-T Debye roll-off)
    # Integrate smoothly from T=0 using analytic antiderivative with soft floor at 150 K
    t_eff = max(T, 50.0)
    # Smooth Debye-like lattice enthalpy integral (strictly increasing, dH/dT ~ 450..680 J/kgK)
    h_lattice = 430.0 * t_eff + 0.075 * t_eff * t_eff - 9500.0 * math.log(1.0 + t_eff / 120.0)

    f_liq, f_aust, f_fp, _ = fec_equilibrium_fractions(T, x_wt)
    # Magnetic enthalpy contribution (attenuated by cementite carbon dilution, retained in ferrite/pearlite;
    # once T > A1, BCC has already absorbed >92% of its Curie magnetic enthalpy, and gamma is paramagnetic,
    # so use smooth transition to full magnetic enthalpy saturated above T_C to preserve strict monotonicity!)
    h_mag_full = ihj_magnetic_enthalpy_J_kg(t_eff, T_CURIE_FE_K, BETA_BCC_FE)
    fe_frac = max(0.85, 1.0 - 0.01 * x_wt)
    h_mag = fe_frac * h_mag_full

    # Alpha -> gamma latent heat (strictly monotonic with T)
    pts = fec_phase_temperatures(x_wt)
    gamma_progress = _smoothstep(pts["A1"] - 6.0, max(pts["A3"], pts["A1"] + 8.0), T)
    h_trans = L_ALPHA_GAMMA_J_KG * gamma_progress

    # Fusion latent heat + slightly higher liquid Cp (~820 J/kgK vs ~660 solid)
    h_fusion = L_FUSION_FE_J_KG * f_liq
    h_liq_extra = 140.0 * max(0.0, T - pts["T_sol"]) * f_liq

    return h_lattice + h_mag + h_trans + h_fusion + h_liq_extra


def fec_enthalpy_excess_J_kg(T: float, x_wt: float) -> float:
    """Excess specific enthalpy h_excess = H(T, x) - H(293.15 K, x) [J/kg]."""
    return fec_enthalpy_raw_J_kg(T, x_wt) - fec_enthalpy_raw_J_kg(T_REF_K, x_wt)


def fec_invert_T_from_H(h_target: float, x_wt: float, t_min: float, t_max: float) -> float:
    """Exact bisection inversion of h_excess(T, x_wt) = h_target on [t_min, t_max]."""
    h_lo = fec_enthalpy_excess_J_kg(t_min, x_wt)
    if h_target <= h_lo:
        return t_min
    h_hi = fec_enthalpy_excess_J_kg(t_max, x_wt)
    if h_target >= h_hi:
        return t_max
    lo, hi = t_min, t_max
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if fec_enthalpy_excess_J_kg(mid, x_wt) < h_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fec_properties_at(T: float, x_wt: float) -> Dict[str, float]:
    """Evaluate all 12 thermo-mechanical LUT channels for Fe-C at (T [K], x_wt [wt% C])."""
    f_liq, f_aust, f_fp, f_cem = fec_equilibrium_fractions(T, x_wt)
    pts = fec_phase_temperatures(x_wt)
    h_exc = fec_enthalpy_excess_J_kg(T, x_wt)

    # Linear thermal expansion alpha [1e-5 /K]
    alpha_fp = 1.18 + 0.00022 * max(0.0, T - T_REF_K)
    alpha_aust = 2.10
    alpha_cem = 0.85
    alpha_liq = 3.80
    alpha_1e5 = (
        f_fp * alpha_fp + f_aust * alpha_aust + f_cem * alpha_cem + f_liq * alpha_liq
    )

    # Density [kg/m^3]: alpha-Fe 7874, slightly lower with C, FCC austenite ~1.2% denser at A1, liquid ~7015
    rho_293 = 7874.0 - 30.0 * x_wt
    dT = T - T_REF_K
    rho_solid = rho_293 / (1.0 + 3.0 * (1.25e-5) * dT)
    rho_solid *= (1.0 + 0.012 * f_aust)
    rho_liq = max(6200.0, 7015.0 - 0.88 * (T - 1811.0) - 45.0 * x_wt)
    rho = (1.0 - f_liq) * rho_solid + f_liq * rho_liq

    # Young's modulus E [GPa]: 211 GPa at 293 K, realistic thermal softening, -> 0 in liquid
    e_293 = 211.0 - 1.2 * x_wt
    t_norm_soft = max(0.0, (T - T_REF_K) / max(1.0, pts["T_sol"] - T_REF_K))
    e_solid = max(35.0, e_293 * (1.0 - 0.55 * (t_norm_soft ** 1.35)))
    e_gpa = e_solid * ((1.0 - f_liq) ** 1.5)

    # Poisson's ratio nu: 0.29 -> 0.36 at solidus -> 0.495 in liquid (strictly < 0.5)
    nu_solid = min(0.37, 0.29 + 0.07 * t_norm_soft)
    nu = (1.0 - f_liq) * nu_solid + f_liq * 0.495

    # Thermal conductivity k [W/(m*K)]
    k_fp = max(24.0, (76.0 - 36.0 * min(1.0, x_wt / 0.8)) * (1.0 - 0.42 * min(1.0, max(0.0, T - T_REF_K) / 750.0)))
    k_aust = 17.0 + 0.011 * T
    k_cem = 12.0 + 0.005 * T
    k_liq = 33.0 + 0.006 * max(0.0, T - 1811.0)
    k_wmK = f_fp * k_fp + f_aust * k_aust + f_cem * k_cem + f_liq * k_liq

    # Chemical driving force dG = G_gamma - G_alpha [kJ/mol]
    # Positive below T0 (favors alpha / martensite), negative in stable gamma, 0 in liquid
    dg_solid = 5.4 * ((pts["T0"] - T) / max(300.0, pts["T0"] - T_REF_K))
    dg_solid = max(-6.0, min(8.5, dg_solid))
    dg_kJ_mol = dg_solid * (1.0 - f_liq)

    return {
        "h_excess_J_kg": h_exc,
        "f_liq": f_liq,
        "rho_kg_m3": rho,
        "E_GPa": e_gpa,
        "nu": nu,
        "alpha_1e5_K": alpha_1e5,
        "k_W_mK": k_wmK,
        "f_aust_eq": f_aust,
        "f_ferr_pearl_eq": f_fp,
        "f_cem_intermet_eq": f_cem,
        "dG_driving_kJ_mol": dg_kJ_mol,
    }


def generate_baseline_fec_lut(
    width: int = 256,
    height: int = 32,
    t_min: float = 200.0,
    t_max: float = 2200.0,
    x_min: float = 0.0,
    x_max: float = 1.5,
) -> ThermoLut:
    """Build the 3-layer RGBA16F thermodynamic LUT for Fe-C (0.0-1.5 wt% C)."""
    layers = 3
    xs = [
        x_min + (iy / max(height - 1, 1)) * (x_max - x_min)
        for iy in range(height)
    ]
    ts = [
        t_min + (ix / (width - 1)) * (t_max - t_min)
        for ix in range(width)
    ]

    # Exact domain bounds for h_excess [J/kg]
    h_min = min(fec_enthalpy_excess_J_kg(t_min, x) for x in xs)
    h_max = max(fec_enthalpy_excess_J_kg(t_max, x) for x in xs)
    hs = [
        h_min + (ix / (width - 1)) * (h_max - h_min)
        for ix in range(width)
    ]

    total = layers * height * width * ALUT_CHANNELS
    buf = [0.0] * total

    for iy, x_wt in enumerate(xs):
        for ix, T in enumerate(ts):
            props = fec_properties_at(T, x_wt)
            t_inv = fec_invert_T_from_H(hs[ix], x_wt, t_min, t_max)

            # Layer 0: (H_kJ_kg, T_inv_K, f_liq, rho_kg_m3)
            b0 = ((0 * height + iy) * width + ix) * 4
            buf[b0 + 0] = props["h_excess_J_kg"] * 1e-3  # kJ/kg (ALUT_FLAG_H_IN_KJ_KG)
            buf[b0 + 1] = t_inv
            buf[b0 + 2] = props["f_liq"]
            buf[b0 + 3] = props["rho_kg_m3"]

            # Layer 1: (E_GPa, nu, alpha_1e5_K, k_W_mK)
            b1 = ((1 * height + iy) * width + ix) * 4
            buf[b1 + 0] = props["E_GPa"]
            buf[b1 + 1] = props["nu"]
            buf[b1 + 2] = props["alpha_1e5_K"]
            buf[b1 + 3] = props["k_W_mK"]

            # Layer 2: (f_aust_eq, f_ferr_pearl_eq, f_cem_intermet_eq, dG_driving_kJ_mol)
            b2 = ((2 * height + iy) * width + ix) * 4
            buf[b2 + 0] = props["f_aust_eq"]
            buf[b2 + 1] = props["f_ferr_pearl_eq"]
            buf[b2 + 2] = props["f_cem_intermet_eq"]
            buf[b2 + 3] = props["dG_driving_kJ_mol"]

    return ThermoLut(
        width=width,
        height=height,
        layers=layers,
        t_min=t_min,
        t_max=t_max,
        x_min=x_min,
        x_max=x_max,
        h_min=h_min,
        h_max=h_max,
        data=buf,
        flags=ALUT_FLAG_H_IN_KJ_KG | ALUT_FLAG_H_EXCESS_293K,
    )


def build_baseline_fec_card_json(lut: ThermoLut) -> Dict[str, Any]:
    """Construct canonical ABI v1 card.json for Fe-C steel (reference 1080 blade steel = 0.80 wt% C)."""
    x_ref = 0.80
    ref_p = fec_properties_at(T_REF_K, x_ref)
    ref_pts = fec_phase_temperatures(x_ref)
    E_Pa = ref_p["E_GPa"] * 1e9
    nu = ref_p["nu"]
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu))
    G_Pa = E_Pa / (2.0 * (1.0 + nu))
    # Finite-difference Cp at 293.15 K
    cp_293 = (
        fec_enthalpy_excess_J_kg(T_REF_K + 1.0, x_ref)
        - fec_enthalpy_excess_J_kg(T_REF_K - 1.0, x_ref)
    ) / 2.0

    return {
        "abi_version": ABI_VERSION,
        "id": "fe_c",
        "name": "Fe-C Carbon Steel (0.0-1.5 wt% C)",
        "kind": "solid",
        "alloy_family": "Fe-C",
        "tier": 1,
        "provenance": {
            "baker_version": "1.0.0",
            "generator": "baker/card_pack.py --generate-baseline-fec",
            "tdb_source": "SGTE-Unary + Gustafson-1985 Fe-C CALPHAD analytical calibration",
            "umlip_model": "baseline_analytical (upgradeable via baker/fe_c_baker.ipynb with Orb-v3 / MACE-MPA-0)",
            "notebook": "baker/fe_c_baker.ipynb",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reference_composition_wt_pct": x_ref,
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 50.0,
            "eps_dot_max_s": 1.0e6,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": x_ref,
            "rho0_kg_m3": round(ref_p["rho_kg_m3"], 2),
            "E_Pa": round(E_Pa, 1),
            "nu": round(nu, 5),
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": round(cp_293, 2),
            "k_W_mK": round(ref_p["k_W_mK"], 3),
            "alpha_th_1_K": round(ref_p["alpha_1e5_K"] * 1e-5, 8),
            "T_solidus_K": round(ref_pts["T_sol"], 2),
            "T_liquidus_K": round(ref_pts["T_liq"], 2),
            "L_fusion_J_kg": L_FUSION_FE_J_KG,
        },
        "elasticity_eos": {
            "model": "hencky_vrh_tait",
            "cubic_Cij_alpha_GPa": {
                "C11": 231.4,
                "C12": 134.7,
                "C44": 116.4,
                "zener_A": 2.407,
            },
            "cubic_Cij_gamma_GPa": {
                "C11": 197.5,
                "C12": 125.0,
                "C44": 122.0,
                "zener_A": 3.366,
            },
            "tait_B_Pa": 9.5e10,
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": 7015.0,
            "eta_liq_Pa_s": 5.5e-3,
        },
        "magnetism_ihj": {
            "T_curie_K": T_CURIE_FE_K,
            "beta_bohr": BETA_BCC_FE,
            "p_structure_bcc": P_BCC,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "za_hall_petch_taylor",
            "yield_ferrite_Pa": 2.20e8,
            "yield_pearlite_Pa": 5.50e8,
            "yield_austenite_Pa": 2.00e8,
            "yield_martensite_base_Pa": 9.50e8,
            "yield_martensite_c_coeff_Pa_per_sqrt_wt": 1.25e9,
            "hardening_H_Pa": 1.80e9,
            "za_C0_Pa": 6.50e7,
            "za_C1_Pa": 1.033e9,
            "za_C3_1_K": 6.98e-3,
            "za_C4_1_K": 4.15e-4,
            "za_C5_Pa": 2.66e8,
            "za_n": 0.289,
            "hall_petch_ky_Pa_sqrt_m": 6.0e5,
            "taylor_alpha": 0.30,
            "taylor_M": 3.06,
            "burgers_b_m": 2.48e-10,
            "taylor_quinney_chi": 0.90,
        },
        "phase_kinetics": {
            "A1_eutectoid_K": A1_K,
            "A3_pure_fe_K": 1185.15,
            "x_eutectoid_wt_pct": X_EUTECTOID,
            "km_alpha_1_K": 0.011,
            "Ms_base_K": 812.15,
            "Ms_c_slope_K_per_wt": 423.0,
            "bain_eigenstrain_vol_frac": 0.041,
            "bain_c_over_a_c_slope_per_wt": 0.045,
            "K_TRIP_1_Pa": 5.2e-11,
            "jmak_pearlite": {
                "n": 2.5,
                "T_nose_K": 823.15,
                "tau_nose_s": 0.85,
                "Q_J_mol": 135000.0,
            },
            "jmak_ferrite": {
                "n": 2.0,
                "T_nose_K": 910.15,
                "tau_nose_s": 1.40,
                "Q_J_mol": 140000.0,
            },
            "jmak_bainite": {
                "n": 2.2,
                "T_nose_K": 680.15,
                "tau_nose_s": 4.50,
                "Q_J_mol": 115000.0,
            },
            "tempering": {
                "Q_temper_J_mol": 165000.0,
                "tau0_s": 1.0e-12,
                "hardness_drop_max_frac": 0.35,
            },
            "austenite_grain_growth": {
                "Q_gg_J_mol": 190000.0,
                "k0_m2_s": 2.5e-2,
                "d0_um": 20.0,
            },
        },
        "fracture_acoustics": {
            "Gc_ferrite_pearlite_J_m2": 45000.0,
            "Gc_martensite_untempered_J_m2": 2200.0,
            "Gc_martensite_tempered_J_m2": 14000.0,
            "jc_damage": {
                "D1": 0.05,
                "D2": 3.44,
                "D3": -2.12,
                "D4": 0.002,
                "D5": 0.61,
            },
            "cleavage_gamma_s_J_m2": 2.45,
            "gsfe_gamma_usf_J_m2": 0.68,
            "internal_friction_Q_inv_solid": 4.0e-4,
            "internal_friction_Q_inv_martensite": 2.5e-4,
        },
    }


def build_baseline_fec_validation_ref(card: Dict[str, Any]) -> Dict[str, Any]:
    """Build validation_ref.json covering every 3D headless physics gate from board #31."""
    ref = card["reference_state"]
    rho = ref["rho0_kg_m3"]
    E = ref["E_Pa"]
    nu = ref["nu"]
    G = ref["G_Pa"]
    c0 = math.sqrt(E / rho)
    cp = math.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu)))
    cs = math.sqrt(G / rho)
    Y_pearl = card["plasticity"]["yield_pearlite_Pa"]
    hel_pearl = Y_pearl * (1.0 - nu) / (1.0 - 2.0 * nu)

    pts_080 = fec_phase_temperatures(0.80)
    pts_045 = fec_phase_temperatures(0.45)

    return {
        "abi_version": ABI_VERSION,
        "card_id": card["id"],
        "reference_composition_wt_pct": ref["x_ref_wt_pct"],
        "gates": {
            "fe_c_thermodynamics_sanity": {
                "T_eutectoid_K": A1_K,
                "T_eutectoid_tol_K": 5.0,
                "T_curie_K": T_CURIE_FE_K,
                "T_curie_tol_K": 5.0,
                "T_melt_pure_Fe_K": 1811.0,
                "T_melt_pure_Fe_tol_K": 10.0,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.025,
            },
            "elastic_waves_3d": {
                "c0_bar_m_s": round(c0, 2),
                "cp_uniaxial_m_s": round(cp, 2),
                "cs_shear_m_s": round(cs, 2),
                "wave_speed_rel_tol": 0.01,
                "momentum_drift_max": 1.0e-3,
                "energy_drift_max": 0.02,
                "min_cells_per_pulse": 50,
            },
            "taylor_cylinder_3d": {
                "benchmark": "Banerjee_2005_2012_OFHC_Cu_3D",
                "L0_m": 0.0254,
                "D0_m": 0.0076,
                "v0_m_s": 190.0,
                "taylor_quinney_chi": 0.90,
                "expected_Lf_m": 0.0162,
                "expected_Df_m": 0.0135,
                "rel_tol": 0.05,
            },
            "plate_impact_hel_3d": {
                "fe_c_pearlite_yield_Pa": Y_pearl,
                "fe_c_pearlite_HEL_Pa": round(hel_pearl, 1),
                "plateau_pressure_rel_tol": 0.01,
                "hel_onset_rel_tol": 0.05,
            },
            "stefan_chvorinov_3d": {
                "stefan_1d_rel_tol": 0.03,
                "cube_edge_m": 0.10,
                "cube_modulus_cm": 1.67,
                "mould_material": "dry_quartz_sand",
                "solidification_time_min_s": 300.0,
                "solidification_time_max_s": 540.0,
                "scale_2x_time_ratio_min": 3.6,
                "scale_2x_time_ratio_max": 4.0,
                "al_to_steel_time_ratio_nominal": 1.4,
            },
            "jominy_and_blade_sori_3d": {
                "Ms_1080_K": round(pts_080["Ms"], 2),
                "Ms_1045_K": round(pts_045["Ms"], 2),
                "Ms_tol_K": 15.0,
                "jominy_quenched_face_fM_min": 0.90,
                "jominy_core_ferrite_pearlite_min": 0.70,
                "blade_sori_positive_edge_convex": True,
                "blade_edge_fM_min": 0.85,
                "blade_spine_ferrite_pearlite_min": 0.65,
                "temper_200C_reduces_hardness_monotonically": True,
                "temper_200C_reduces_residual_stress_monotonically": True,
            },
            "modal_acoustics_3d": {
                "singing_bowl_terwagne_2011": {
                    "R_m": 0.075,
                    "t_m": 0.0034,
                    "E_Pa": 7.7e10,
                    "f_2_0_Hz": 236.0,
                    "rel_tol": 0.03,
                },
                "taylor_bell_perrin_1983": {
                    "D_m": 0.702,
                    "H_m": 0.566,
                    "E_Pa": 1.03e11,
                    "rho_kg_m3": 8850.0,
                    "partials_Hz": {
                        "hum": 293.0,
                        "prime": 586.0,
                        "tierce": 693.0,
                        "quint": 883.0,
                        "nominal": 1172.0,
                    },
                    "rel_tol": 0.03,
                    "asymmetric_crack_min_split_cents": 6.0,
                },
                "steel_bar_flexural_ref": {
                    "L_m": 0.30,
                    "h_m": 0.006,
                    "b_m": 0.030,
                    "f1_cantilever_Hz": round(
                        (1.875104 ** 2 / (2.0 * math.pi * 0.30 * 0.30))
                        * math.sqrt(E * (0.006 ** 2) / (12.0 * rho)),
                        2,
                    ),
                    "rel_tol": 0.03,
                },
            },
        },
    }


def write_card_bundle(
    out_dir: Path,
    card: Dict[str, Any],
    lut: ThermoLut,
    mlp: KineticsMlp,
    validation_ref: Dict[str, Any],
) -> None:
    """Write all four ABI v1 card files and run immediate validation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "thermo_lut.bin").write_bytes(pack_thermo_lut(lut))
    (out_dir / "kinetics_mlp.bin").write_bytes(pack_kinetics_mlp(mlp))
    (out_dir / "card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    (out_dir / "validation_ref.json").write_text(
        json.dumps(validation_ref, indent=2) + "\n", encoding="utf-8"
    )
    errs = validate_card_directory(out_dir)
    if errs:
        raise RuntimeError(f"Generated card failed validation:\n  " + "\n  ".join(errs))


def _build_trained_mlp(alloy_id: str, hidden_dim: int = 16, epochs: int = 160) -> KineticsMlp:
    """Train and return a verified non-zero FP16-QAT AMLP v1 payload for `alloy_id`."""
    import train_kinetics_mlp as tkm

    mlp, _ = tkm.train_alloy_mlp(alloy_id=alloy_id, hidden_dim=hidden_dim, epochs=epochs)
    return mlp


def generate_baseline_fec(
    out_dir: Path,
    width: int = 256,
    height: int = 32,
    hidden_dim: int = 16,
    train_mlp: bool = True,
) -> None:
    """Generate the complete Tier-1 baseline cards/fe_c/ bundle with real trained FP16 AMLP."""
    lut = generate_baseline_fec_lut(width=width, height=height)
    mlp = _build_trained_mlp("fe_c", hidden_dim=hidden_dim) if train_mlp else make_zero_residual_mlp(hidden_dim=hidden_dim)
    card = build_baseline_fec_card_json(lut)
    vref = build_baseline_fec_validation_ref(card)
    write_card_bundle(out_dir, card, lut, mlp, vref)


# =============================================================================
# Shared Generic LUT Builder & Bisection T(H) Inverter for Reference Suite
# =============================================================================

def _invert_T_from_H_generic(
    h_excess_fn: Any,
    h_target: float,
    x_val: float,
    t_min: float,
    t_max: float,
) -> float:
    """Exact bisection inversion of h_excess_fn(T, x_val) = h_target on [t_min, t_max]."""
    h_lo = h_excess_fn(t_min, x_val)
    if h_target <= h_lo:
        return t_min
    h_hi = h_excess_fn(t_max, x_val)
    if h_target >= h_hi:
        return t_max
    lo, hi = t_min, t_max
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if h_excess_fn(mid, x_val) < h_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _build_lut_from_model(
    props_fn: Any,
    h_excess_fn: Any,
    width: int,
    height: int,
    t_min: float,
    t_max: float,
    x_min: float,
    x_max: float,
) -> ThermoLut:
    """Build a 3-layer RGBA16F ALUT v1 table from any analytical thermo-mechanical model."""
    layers = 3
    xs = [
        x_min + (iy / max(height - 1, 1)) * (x_max - x_min)
        for iy in range(height)
    ]
    ts = [
        t_min + (ix / (width - 1)) * (t_max - t_min)
        for ix in range(width)
    ]

    h_min = min(h_excess_fn(t_min, x) for x in xs)
    h_max = max(h_excess_fn(t_max, x) for x in xs)
    hs = [
        h_min + (ix / (width - 1)) * (h_max - h_min)
        for ix in range(width)
    ]

    total = layers * height * width * ALUT_CHANNELS
    buf = [0.0] * total

    for iy, x_val in enumerate(xs):
        for ix, T in enumerate(ts):
            props = props_fn(T, x_val)
            t_inv = _invert_T_from_H_generic(h_excess_fn, hs[ix], x_val, t_min, t_max)

            # Layer 0: (H_kJ_kg, T_inv_K, f_liq, rho_kg_m3)
            b0 = ((0 * height + iy) * width + ix) * 4
            buf[b0 + 0] = props["h_excess_J_kg"] * 1e-3
            buf[b0 + 1] = t_inv
            buf[b0 + 2] = props["f_liq"]
            buf[b0 + 3] = props["rho_kg_m3"]

            # Layer 1: (E_GPa, nu, alpha_1e5_K, k_W_mK)
            b1 = ((1 * height + iy) * width + ix) * 4
            buf[b1 + 0] = props["E_GPa"]
            buf[b1 + 1] = props["nu"]
            buf[b1 + 2] = props["alpha_1e5_K"]
            buf[b1 + 3] = props["k_W_mK"]

            # Layer 2: (f_aust_eq, f_ferr_pearl_eq, f_cem_intermet_eq, dG_driving_kJ_mol)
            b2 = ((2 * height + iy) * width + ix) * 4
            buf[b2 + 0] = props["f_aust_eq"]
            buf[b2 + 1] = props["f_ferr_pearl_eq"]
            buf[b2 + 2] = props["f_cem_intermet_eq"]
            buf[b2 + 3] = props["dG_driving_kJ_mol"]

    return ThermoLut(
        width=width,
        height=height,
        layers=layers,
        t_min=t_min,
        t_max=t_max,
        x_min=x_min,
        x_max=x_max,
        h_min=h_min,
        h_max=h_max,
        data=buf,
        flags=ALUT_FLAG_H_IN_KJ_KG | ALUT_FLAG_H_EXCESS_293K,
    )


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================
# Reference Card 1: OFHC Copper (Gate 4 — 3D Taylor Cylinder Impact)
# =============================================================================

CU_T_MELT_K = 1357.77
CU_T_SOL_K = 1355.77
CU_T_LIQ_K = 1359.77
CU_L_FUSION_J_KG = 205000.0


def copper_ofhc_enthalpy_excess_J_kg(T: float, x_wt: float = 0.0) -> float:
    """Strictly monotonic SGTE-calibrated specific excess enthalpy for OFHC Cu [J/kg]."""
    del x_wt
    dT = T - T_REF_K
    # Exact Cp(293.15 K) = 385.0 J/(kg*K), rising smoothly to ~495 J/(kg*K) near T_m
    h_solid = 385.0 * dT + 0.052 * dT * dT
    f_liq = _smoothstep(CU_T_SOL_K, CU_T_LIQ_K, T)
    h_fusion = CU_L_FUSION_J_KG * f_liq
    # Liquid Cp ~ 495 J/(kg*K)
    h_liq_extra = 25.0 * max(0.0, T - CU_T_SOL_K) * f_liq
    return h_solid + h_fusion + h_liq_extra


def copper_ofhc_properties_at(T: float, x_wt: float = 0.0) -> Dict[str, float]:
    """Evaluate all 12 ALUT thermo-mechanical channels for OFHC Copper."""
    f_liq = _smoothstep(CU_T_SOL_K, CU_T_LIQ_K, T)
    f_fcc = 1.0 - f_liq
    h_exc = copper_ofhc_enthalpy_excess_J_kg(T, x_wt)

    alpha_solid = 1.65 + 0.00045 * max(0.0, T - T_REF_K)
    alpha_liq = 3.20
    alpha_1e5 = f_fcc * alpha_solid + f_liq * alpha_liq

    dT = T - T_REF_K
    rho_solid = 8960.0 / (1.0 + 3.0 * 1.65e-5 * dT)
    rho_liq = max(7200.0, 8020.0 - 0.80 * (T - CU_T_MELT_K))
    rho = f_fcc * rho_solid + f_liq * rho_liq

    t_soft = max(0.0, (T - T_REF_K) / (CU_T_SOL_K - T_REF_K))
    e_solid = max(30.0, 124.0 * (1.0 - 0.42 * (t_soft ** 1.25)))
    e_gpa = e_solid * (f_fcc ** 1.5)

    nu_solid = min(0.40, 0.34 + 0.05 * t_soft)
    nu = f_fcc * nu_solid + f_liq * 0.495

    k_solid = max(310.0, 398.0 - 0.070 * max(0.0, T - T_REF_K))
    k_liq = 165.0 + 0.025 * max(0.0, T - CU_T_MELT_K)
    k_wmK = f_fcc * k_solid + f_liq * k_liq

    return {
        "h_excess_J_kg": h_exc,
        "f_liq": f_liq,
        "rho_kg_m3": rho,
        "E_GPa": e_gpa,
        "nu": nu,
        "alpha_1e5_K": alpha_1e5,
        "k_W_mK": k_wmK,
        "f_aust_eq": f_fcc,
        "f_ferr_pearl_eq": 0.0,
        "f_cem_intermet_eq": 0.0,
        "dG_driving_kJ_mol": 0.0,
    }


def generate_copper_ofhc_lut(
    width: int = 256,
    height: int = 8,
    t_min: float = 200.0,
    t_max: float = 1800.0,
) -> ThermoLut:
    return _build_lut_from_model(
        copper_ofhc_properties_at,
        copper_ofhc_enthalpy_excess_J_kg,
        width=width,
        height=height,
        t_min=t_min,
        t_max=t_max,
        x_min=0.0,
        x_max=0.01,
    )


def build_copper_ofhc_card_json(lut: ThermoLut) -> Dict[str, Any]:
    rho0 = 8960.0
    E_Pa = 124.0e9
    nu = 0.34
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu))
    G_Pa = E_Pa / (2.0 * (1.0 + nu))
    return {
        "abi_version": ABI_VERSION,
        "id": "copper_ofhc",
        "name": "OFHC Copper (C10100, 99.99% Cu)",
        "symbol": "Cu (OFHC)",
        "kind": "solid",
        "alloy_family": "Cu",
        "tier": 1,
        "color": [0.85, 0.45, 0.30],
        "provenance": {
            "baker_version": "1.0.0",
            "generator": "baker/card_pack.py --generate-copper-ofhc",
            "tdb_source": "SGTE-Unary pure Cu (Dinsdale 1991) + Banerjee (2005/2012) OFHC Cu Taylor calibration",
            "umlip_model": "baseline_analytical_mp_anchored",
            "notebook": "baker/cu_sn_baker.ipynb",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": 0.0,
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 50.0,
            "eps_dot_max_s": 1.0e6,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": 0.0,
            "rho0_kg_m3": rho0,
            "E_Pa": E_Pa,
            "nu": nu,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": 385.0,
            "k_W_mK": 398.0,
            "alpha_th_1_K": 1.65e-5,
            "T_solidus_K": CU_T_MELT_K,
            "T_liquidus_K": CU_T_MELT_K,
            "L_fusion_J_kg": CU_L_FUSION_J_KG,
        },
        "thermal": {
            "conductivity_W_mK": 398.0,
            "specific_heat_J_kgK": 385.0,
            "expansion_1_K": 1.65e-5,
            "melting_point_K": CU_T_MELT_K,
            "latent_heat_fusion_J_kg": CU_L_FUSION_J_KG,
            "boiling_point_K": 2835.0,
        },
        "elasticity_eos": {
            "model": "hencky_vrh_tait",
            "cubic_Cij_alpha_GPa": {
                "C11": 168.4,
                "C12": 121.4,
                "C44": 75.4,
                "zener_A": 3.209,
            },
            "tait_B_Pa": 2.4e10,
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": 8020.0,
            "eta_liq_Pa_s": 4.0e-3,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "j2_linear_jc_calibrated",
            "yield_strength_Pa": 9.0e7,
            "hardening_H_Pa": 4.2e8,
            "ultimate_strength_Pa": 3.8e8,
            "elongation_at_break": 1.5,
            "jc_A_Pa": 9.0e7,
            "jc_B_Pa": 2.92e8,
            "jc_n": 0.31,
            "jc_C": 0.025,
            "jc_m": 1.09,
            "jc_T_ref_K": T_REF_K,
            "jc_T_melt_K": CU_T_MELT_K,
            "jc_eps_dot0_1_s": 1.0,
            "taylor_quinney_chi": 0.90,
        },
        "phase_kinetics": {
            "bain_eigenstrain_vol_frac": 0.0,
            "K_TRIP_1_Pa": 0.0,
            "solidification_shrinkage_vol_frac": 0.042,
        },
        "fracture_acoustics": {
            "Gc_J_m2": 85000.0,
            "jc_damage": {
                "D1": 0.54,
                "D2": 4.89,
                "D3": -3.03,
                "D4": 0.014,
                "D5": 1.12,
            },
            "cleavage_gamma_s_J_m2": 1.85,
            "gsfe_gamma_usf_J_m2": 0.16,
            "internal_friction_Q_inv_solid": 8.0e-4,
        },
    }


def build_copper_ofhc_validation_ref(card: Dict[str, Any]) -> Dict[str, Any]:
    ref = card["reference_state"]
    rho = ref["rho0_kg_m3"]
    E = ref["E_Pa"]
    nu = ref["nu"]
    G = ref["G_Pa"]
    c0 = math.sqrt(E / rho)
    cp = math.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu)))
    cs = math.sqrt(G / rho)
    Y0 = card["plasticity"]["yield_strength_Pa"]
    hel = Y0 * (1.0 - nu) / (1.0 - 2.0 * nu)
    return {
        "abi_version": ABI_VERSION,
        "card_id": card["id"],
        "reference_composition_wt_pct": 0.0,
        "gates": {
            "thermodynamics_sanity": {
                "T_melt_K": CU_T_MELT_K,
                "T_melt_tol_K": 5.0,
                "L_fusion_J_kg": CU_L_FUSION_J_KG,
                "c_p_293K_J_kgK": 385.0,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.025,
            },
            "elastic_waves_3d": {
                "c0_bar_m_s": round(c0, 2),
                "cp_uniaxial_m_s": round(cp, 2),
                "cs_shear_m_s": round(cs, 2),
                "wave_speed_rel_tol": 0.01,
                "momentum_drift_max": 1.0e-3,
                "energy_drift_max": 0.02,
            },
            "taylor_cylinder_3d": {
                "benchmark": "Banerjee_2005_2012_Wilkins_OFHC_Cu_3D",
                "L0_m": 0.0254,
                "D0_m": 0.0076,
                "v0_m_s": 190.0,
                "yield_strength_Pa": Y0,
                "hardening_H_Pa": card["plasticity"]["hardening_H_Pa"],
                "taylor_quinney_chi": 0.90,
                "expected_Lf_m": 0.0162,
                "expected_Df_m": 0.0135,
                "rel_tol": 0.05,
                "adiabatic_tip_dT_min_K": 80.0,
            },
            "plate_impact_hel_3d": {
                "yield_strength_Pa": Y0,
                "HEL_Pa": round(hel, 1),
                "HEL_u_p_m_s": round(hel / (rho * cp), 3),
                "hel_onset_rel_tol": 0.05,
                "plateau_pressure_rel_tol": 0.01,
            },
        },
    }


def generate_copper_ofhc(
    out_dir: Path,
    width: int = 256,
    height: int = 8,
    hidden_dim: int = 16,
) -> None:
    """Generate complete ABI v1 cards/copper_ofhc/ bundle."""
    lut = generate_copper_ofhc_lut(width=width, height=height)
    mlp = make_zero_residual_mlp(hidden_dim=hidden_dim)
    card = build_copper_ofhc_card_json(lut)
    vref = build_copper_ofhc_validation_ref(card)
    write_card_bundle(out_dir, card, lut, mlp, vref)


# =============================================================================
# Reference Card 2: Al-6061-T6 (Gate 2 — 3D Plate Impact & HEL)
# =============================================================================

AL_T_SOL_K = 855.15
AL_T_LIQ_K = 925.15
AL_L_FUSION_J_KG = 397000.0


def aluminium_6061_enthalpy_excess_J_kg(T: float, x_wt: float = 1.0) -> float:
    """Strictly monotonic SGTE-calibrated specific excess enthalpy for Al-6061-T6 [J/kg]."""
    del x_wt
    dT = T - T_REF_K
    # Exact Cp(293.15 K) = 896.0 J/(kg*K), rising smoothly toward solidus (~1130 J/(kg*K))
    h_solid = 896.0 * dT + 0.21 * dT * dT
    f_liq = _smoothstep(AL_T_SOL_K, AL_T_LIQ_K, T)
    h_fusion = AL_L_FUSION_J_KG * f_liq
    h_liq_extra = 45.0 * max(0.0, T - AL_T_SOL_K) * f_liq
    return h_solid + h_fusion + h_liq_extra


def aluminium_6061_properties_at(T: float, x_wt: float = 1.0) -> Dict[str, float]:
    """Evaluate all 12 ALUT thermo-mechanical channels for Al-6061-T6."""
    f_liq = _smoothstep(AL_T_SOL_K, AL_T_LIQ_K, T)
    f_fcc = 1.0 - f_liq
    h_exc = aluminium_6061_enthalpy_excess_J_kg(T, x_wt)

    alpha_solid = 2.36 + 0.00080 * max(0.0, T - T_REF_K)
    alpha_liq = 4.10
    alpha_1e5 = f_fcc * alpha_solid + f_liq * alpha_liq

    dT = T - T_REF_K
    rho_solid = 2700.0 / (1.0 + 3.0 * 2.36e-5 * dT)
    rho_liq = max(2100.0, 2375.0 - 0.28 * (T - AL_T_LIQ_K))
    rho = f_fcc * rho_solid + f_liq * rho_liq

    t_soft = max(0.0, (T - T_REF_K) / (AL_T_SOL_K - T_REF_K))
    e_solid = max(18.0, 68.9 * (1.0 - 0.45 * (t_soft ** 1.30)))
    e_gpa = e_solid * (f_fcc ** 1.5)

    nu_solid = min(0.39, 0.33 + 0.05 * t_soft)
    nu = f_fcc * nu_solid + f_liq * 0.495

    k_solid = max(135.0, 167.0 - 0.040 * max(0.0, T - T_REF_K))
    k_liq = 91.0 + 0.032 * max(0.0, T - AL_T_LIQ_K)
    k_wmK = f_fcc * k_solid + f_liq * k_liq

    return {
        "h_excess_J_kg": h_exc,
        "f_liq": f_liq,
        "rho_kg_m3": rho,
        "E_GPa": e_gpa,
        "nu": nu,
        "alpha_1e5_K": alpha_1e5,
        "k_W_mK": k_wmK,
        "f_aust_eq": f_fcc,
        "f_ferr_pearl_eq": 0.0,
        "f_cem_intermet_eq": 0.0,
        "dG_driving_kJ_mol": 0.0,
    }


def generate_aluminium_6061_lut(
    width: int = 256,
    height: int = 8,
    t_min: float = 200.0,
    t_max: float = 1400.0,
) -> ThermoLut:
    return _build_lut_from_model(
        aluminium_6061_properties_at,
        aluminium_6061_enthalpy_excess_J_kg,
        width=width,
        height=height,
        t_min=t_min,
        t_max=t_max,
        x_min=0.8,
        x_max=1.2,
    )


def build_aluminium_6061_card_json(lut: ThermoLut) -> Dict[str, Any]:
    rho0 = 2700.0
    E_Pa = 68.9e9
    nu = 0.33
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu))
    G_Pa = E_Pa / (2.0 * (1.0 + nu))
    return {
        "abi_version": ABI_VERSION,
        "id": "aluminium_6061",
        "name": "Aluminium 6061-T6 (Al-1.0Mg-0.6Si)",
        "symbol": "Al 6061-T6",
        "kind": "solid",
        "alloy_family": "Al-Mg-Si",
        "tier": 1,
        "color": [0.76, 0.78, 0.80],
        "provenance": {
            "baker_version": "1.0.0",
            "generator": "baker/card_pack.py --generate-aluminium-6061",
            "tdb_source": "SGTE-Unary Al + ASM Handbook Al-6061-T6 thermophysical & HEL calibration",
            "umlip_model": "baseline_analytical_mp_anchored",
            "notebook": "baker/csp_alloy_baker.ipynb",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": 1.0,
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 40.0,
            "eps_dot_max_s": 1.0e6,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": 1.0,
            "rho0_kg_m3": rho0,
            "E_Pa": E_Pa,
            "nu": nu,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": 896.0,
            "k_W_mK": 167.0,
            "alpha_th_1_K": 2.36e-5,
            "T_solidus_K": AL_T_SOL_K,
            "T_liquidus_K": AL_T_LIQ_K,
            "L_fusion_J_kg": AL_L_FUSION_J_KG,
        },
        "thermal": {
            "conductivity_W_mK": 167.0,
            "specific_heat_J_kgK": 896.0,
            "expansion_1_K": 2.36e-5,
            "melting_point_K": AL_T_SOL_K,
            "latent_heat_fusion_J_kg": AL_L_FUSION_J_KG,
            "boiling_point_K": 2743.0,
        },
        "elasticity_eos": {
            "model": "hencky_vrh_tait",
            "cubic_Cij_alpha_GPa": {
                "C11": 107.3,
                "C12": 60.8,
                "C44": 28.3,
                "zener_A": 1.217,
            },
            "tait_B_Pa": 1.28e10,
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": 2375.0,
            "eta_liq_Pa_s": 1.3e-3,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "j2_linear_jc_calibrated",
            "yield_strength_Pa": 2.76e8,
            "hardening_H_Pa": 5.50e8,
            "ultimate_strength_Pa": 3.10e8,
            "elongation_at_break": 0.17,
            "jc_A_Pa": 2.76e8,
            "jc_B_Pa": 1.14e8,
            "jc_n": 0.42,
            "jc_C": 0.002,
            "jc_m": 1.34,
            "jc_T_ref_K": T_REF_K,
            "jc_T_melt_K": AL_T_SOL_K,
            "jc_eps_dot0_1_s": 1.0,
            "taylor_quinney_chi": 0.90,
        },
        "phase_kinetics": {
            "bain_eigenstrain_vol_frac": 0.0,
            "K_TRIP_1_Pa": 0.0,
            "solidification_shrinkage_vol_frac": 0.066,
        },
        "fracture_acoustics": {
            "Gc_J_m2": 12000.0,
            "jc_damage": {
                "D1": -0.77,
                "D2": 1.45,
                "D3": -0.47,
                "D4": 0.0,
                "D5": 1.60,
            },
            "cleavage_gamma_s_J_m2": 1.15,
            "gsfe_gamma_usf_J_m2": 0.18,
            "internal_friction_Q_inv_solid": 2.0e-4,
        },
    }


def build_aluminium_6061_validation_ref(card: Dict[str, Any]) -> Dict[str, Any]:
    ref = card["reference_state"]
    rho = ref["rho0_kg_m3"]
    E = ref["E_Pa"]
    nu = ref["nu"]
    G = ref["G_Pa"]
    K = ref["K_Pa"]
    c0 = math.sqrt(E / rho)
    cp = math.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu)))
    cs = math.sqrt(G / rho)
    Y0 = card["plasticity"]["yield_strength_Pa"]
    H = card["plasticity"]["hardening_H_Pa"]
    hel = Y0 * (1.0 - nu) / (1.0 - 2.0 * nu)
    u_p_hel = hel / (rho * cp)
    c_bulk = math.sqrt(K / rho)
    return {
        "abi_version": ABI_VERSION,
        "card_id": card["id"],
        "reference_composition_wt_pct": 1.0,
        "gates": {
            "thermodynamics_sanity": {
                "T_solidus_K": AL_T_SOL_K,
                "T_liquidus_K": AL_T_LIQ_K,
                "T_melt_tol_K": 5.0,
                "L_fusion_J_kg": AL_L_FUSION_J_KG,
                "c_p_293K_J_kgK": 896.0,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.025,
            },
            "elastic_waves_3d": {
                "c0_bar_m_s": round(c0, 2),
                "cp_uniaxial_m_s": round(cp, 2),
                "cs_shear_m_s": round(cs, 2),
                "c_bulk_m_s": round(c_bulk, 2),
                "wave_speed_rel_tol": 0.01,
                "momentum_drift_max": 1.0e-3,
                "energy_drift_max": 0.02,
            },
            "plate_impact_hel_3d": {
                "benchmark": "3D_Al6061_T6_Uniaxial_Strain_HEL",
                "yield_strength_Pa": Y0,
                "hardening_H_Pa": H,
                "nu": nu,
                "HEL_Pa": round(hel, 1),
                "HEL_u_p_m_s": round(u_p_hel, 3),
                "HEL_symmetric_flyer_v0_m_s": round(2.0 * u_p_hel, 3),
                "hel_onset_rel_tol": 0.05,
                "plateau_pressure_rel_tol": 0.01,
                "legacy_02_si_mpm_error_pct": -14.1,
            },
            "stefan_chvorinov_3d": {
                "cube_edge_m": 0.10,
                "mould_material": "dry_quartz_sand",
                "al_to_steel_time_ratio_nominal": 1.4,
                "al_to_steel_time_ratio_tol": 0.20,
            },
        },
    }


def generate_aluminium_6061(
    out_dir: Path,
    width: int = 256,
    height: int = 8,
    hidden_dim: int = 16,
) -> None:
    """Generate complete ABI v1 cards/aluminium_6061/ bundle."""
    lut = generate_aluminium_6061_lut(width=width, height=height)
    mlp = make_zero_residual_mlp(hidden_dim=hidden_dim)
    card = build_aluminium_6061_card_json(lut)
    vref = build_aluminium_6061_validation_ref(card)
    write_card_bundle(out_dir, card, lut, mlp, vref)


# =============================================================================
# Reference Card 3: Pure Water (kind="fluid", Gate 2/3 & Quench Tank)
# =============================================================================

WATER_T_MELT_K = 273.15
WATER_T_BOIL_K = 373.15
WATER_L_FUSION_J_KG = 333500.0
WATER_L_VAP_J_KG = 2257000.0
WATER_RHO0 = 998.2
WATER_TAIT_B_PA = 3.047e8
WATER_TAIT_N = 7.15
WATER_VISC_PA_S = 1.002e-3


def _water_enthalpy_raw_J_kg(T: float) -> float:
    """Continuous, strictly increasing specific enthalpy for H2O across ice/liquid/steam [J/kg]."""
    # Exact analytical integration of piecewise-constant Cp across transitions + smooth latent heats:
    #   Ice (T < 273.15):        Cp_ice   = 2090 J/(kg*K)
    #   Melting (270.15..276.15): L_fus   = 333.5 kJ/kg
    #   Liquid (273.15..373.15): Cp_liq   = 4184 J/(kg*K)  (exact at T_ref = 293.15 K!)
    #   Boiling (370.15..376.15): L_vap   = 2257 kJ/kg
    #   Steam (T > 373.15):      Cp_steam = 2020 + 0.45*(T - 373.15) J/(kg*K)
    t_ice = min(T, WATER_T_MELT_K)
    h_ice = 2090.0 * t_ice

    t_liq = max(0.0, min(T, WATER_T_BOIL_K) - WATER_T_MELT_K)
    h_liq = 4184.0 * t_liq

    t_stm = max(0.0, T - WATER_T_BOIL_K)
    h_stm = 2020.0 * t_stm + 0.225 * t_stm * t_stm

    f_melted = _smoothstep(WATER_T_MELT_K - 3.0, WATER_T_MELT_K + 3.0, T)
    f_vap = _smoothstep(WATER_T_BOIL_K - 3.0, WATER_T_BOIL_K + 3.0, T)
    return h_ice + h_liq + h_stm + WATER_L_FUSION_J_KG * f_melted + WATER_L_VAP_J_KG * f_vap


def water_enthalpy_excess_J_kg(T: float, x_wt: float = 0.0) -> float:
    """Excess specific enthalpy h(T) - h(293.15 K) for H2O [J/kg]."""
    del x_wt
    return _water_enthalpy_raw_J_kg(T) - _water_enthalpy_raw_J_kg(T_REF_K)


def water_properties_at(T: float, x_wt: float = 0.0) -> Dict[str, float]:
    """Evaluate all 12 ALUT thermo-mechanical channels for H2O (ice / liquid water / steam)."""
    f_melted = _smoothstep(WATER_T_MELT_K - 3.0, WATER_T_MELT_K + 3.0, T)
    f_steam = _smoothstep(WATER_T_BOIL_K - 3.0, WATER_T_BOIL_K + 3.0, T)
    f_ice = max(0.0, 1.0 - f_melted)
    f_liq = max(0.0, f_melted - f_steam)
    tot = f_ice + f_liq + f_steam
    f_ice, f_liq, f_steam = f_ice / tot, f_liq / tot, f_steam / tot

    h_exc = water_enthalpy_excess_J_kg(T, x_wt)

    # Linear expansion coefficient alpha [1e-5 /K]: ice ~5.1, liquid water ~6.9 (beta_V/3), steam ~90
    alpha_1e5 = f_ice * 5.1 + f_liq * 6.9 + f_steam * 90.0

    # Density [kg/m^3]: ice Ih ~917, liquid ~998.2 at 293 K -> ~958 at 373 K, 1 atm steam ~0.598*(373.15/T)
    rho_ice = 917.0 + 0.14 * max(0.0, WATER_T_MELT_K - T)
    rho_liq = max(950.0, WATER_RHO0 - 0.207 * (T - T_REF_K) - 0.0036 * ((T - T_REF_K) ** 2))
    rho_steam = max(0.18, 0.598 * (WATER_T_BOIL_K / max(T, WATER_T_BOIL_K)))
    rho = f_ice * rho_ice + f_liq * rho_liq + f_steam * rho_steam

    # Shear stiffness E_GPa: solid ice ~9.1 GPa, liquid water & steam = 0.0 GPa
    e_gpa = 9.1 * (f_ice ** 1.5)
    nu = f_ice * 0.33 + (1.0 - f_ice) * 0.495

    # Thermal conductivity k [W/(m*K)]: ice 2.22, water 0.598 -> 0.68, steam 0.025 -> 0.12
    k_ice = 2.22 + 0.011 * max(0.0, WATER_T_MELT_K - T)
    k_liq = 0.598 + 0.0010 * max(0.0, min(T, WATER_T_BOIL_K) - T_REF_K)
    k_steam = 0.025 + 0.00011 * max(0.0, T - WATER_T_BOIL_K)
    k_wmK = f_ice * k_ice + f_liq * k_liq + f_steam * k_steam

    return {
        "h_excess_J_kg": h_exc,
        "f_liq": f_liq,
        "rho_kg_m3": rho,
        "E_GPa": e_gpa,
        "nu": nu,
        "alpha_1e5_K": alpha_1e5,
        "k_W_mK": k_wmK,
        # Layer 2 semantic mapping for H2O: f_aust_eq = steam/vapor, f_ferr_pearl_eq = solid ice Ih
        "f_aust_eq": f_steam,
        "f_ferr_pearl_eq": f_ice,
        "f_cem_intermet_eq": 0.0,
        "dG_driving_kJ_mol": 0.0,
    }


def generate_water_lut(
    width: int = 256,
    height: int = 8,
    t_min: float = 200.0,
    t_max: float = 1200.0,
) -> ThermoLut:
    return _build_lut_from_model(
        water_properties_at,
        water_enthalpy_excess_J_kg,
        width=width,
        height=height,
        t_min=t_min,
        t_max=t_max,
        x_min=0.0,
        x_max=0.01,
    )


def build_water_card_json(lut: ThermoLut) -> Dict[str, Any]:
    K_Pa = WATER_TAIT_N * WATER_TAIT_B_PA
    return {
        "abi_version": ABI_VERSION,
        "id": "water",
        "name": "Pure Water (H2O, Tait EOS + Quench Boiling)",
        "symbol": "H2O",
        "kind": "fluid",
        "alloy_family": "H2O",
        "tier": 1,
        "color": [0.18, 0.48, 0.78],
        "provenance": {
            "baker_version": "1.0.0",
            "generator": "baker/card_pack.py --generate-water",
            "tdb_source": "IAPWS-95 liquid/ice/steam reference + Tait EOS (B=304.7 MPa, n=7.15) + Nukiyama/Leidenfrost quench curve",
            "umlip_model": "iapws95_analytical",
            "notebook": "baker/card_pack.py",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": 0.0,
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 5.0,
            "eps_dot_max_s": 1.0e6,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": 0.0,
            "rho0_kg_m3": WATER_RHO0,
            "E_Pa": 0.0,
            "nu": 0.495,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": 0.0,
            "c_p_J_kgK": 4184.0,
            "k_W_mK": 0.598,
            "alpha_th_1_K": 6.9e-5,
            "T_solidus_K": WATER_T_MELT_K,
            "T_liquidus_K": WATER_T_MELT_K,
            "L_fusion_J_kg": WATER_L_FUSION_J_KG,
        },
        "thermal": {
            "conductivity_W_mK": 0.598,
            "specific_heat_J_kgK": 4184.0,
            "expansion_1_K": 6.9e-5,
            "melting_point_K": WATER_T_MELT_K,
            "latent_heat_fusion_J_kg": WATER_L_FUSION_J_KG,
            "boiling_point_K": WATER_T_BOIL_K,
            "latent_heat_vaporization_J_kg": WATER_L_VAP_J_KG,
        },
        "elasticity_eos": {
            "model": "tait_newtonian_fluid",
            "tait_B_Pa": WATER_TAIT_B_PA,
            "tait_n": WATER_TAIT_N,
            "rho_liq_ref_kg_m3": WATER_RHO0,
            "eta_liq_Pa_s": WATER_VISC_PA_S,
        },
        "quench_boiling": {
            "T_sat_K": WATER_T_BOIL_K,
            "L_vap_J_kg": WATER_L_VAP_J_KG,
            "T_onb_K": 378.15,
            "T_chf_nukiyama_K": 403.15,
            "q_chf_nukiyama_W_m2": 1.26e6,
            "h_nucleate_peak_W_m2K": 42000.0,
            "T_leidenfrost_K": 563.15,
            "q_min_leidenfrost_W_m2": 2.0e4,
            "h_film_boiling_W_m2K": 250.0,
            "h_conv_natural_W_m2K": 800.0,
            "surface_tension_N_m": 0.0728,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "newtonian_fluid",
            "yield_strength_Pa": 0.0,
            "hardening_H_Pa": 0.0,
            "taylor_quinney_chi": 0.0,
        },
        "phase_kinetics": {
            "bain_eigenstrain_vol_frac": 0.0,
            "K_TRIP_1_Pa": 0.0,
            "phase_slot_map": {
                "f_liq": "liquid_water",
                "f_aust_eq": "steam_vapor",
                "f_ferr_pearl_eq": "ice_Ih",
            },
        },
        "fracture_acoustics": {
            "Gc_J_m2": 0.0,
            "jc_damage": {"D1": 0.0, "D2": 0.0, "D3": 0.0, "D4": 0.0, "D5": 0.0},
            "internal_friction_Q_inv_solid": 1.0e-5,
        },
    }


def build_water_validation_ref(card: Dict[str, Any]) -> Dict[str, Any]:
    K_Pa = WATER_TAIT_N * WATER_TAIT_B_PA
    c0 = math.sqrt(K_Pa / WATER_RHO0)
    return {
        "abi_version": ABI_VERSION,
        "card_id": card["id"],
        "reference_composition_wt_pct": 0.0,
        "gates": {
            "thermodynamics_sanity": {
                "T_melt_K": WATER_T_MELT_K,
                "T_boil_K": WATER_T_BOIL_K,
                "L_fusion_J_kg": WATER_L_FUSION_J_KG,
                "L_vap_J_kg": WATER_L_VAP_J_KG,
                "c_p_293K_J_kgK": 4184.0,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.025,
            },
            "acoustic_waves_fluid_3d": {
                "c_sound_m_s": round(c0, 2),
                "tait_B_Pa": WATER_TAIT_B_PA,
                "tait_n": WATER_TAIT_N,
                "K_Pa": round(K_Pa, 1),
                "visc_eta_Pa_s": WATER_VISC_PA_S,
                "wave_speed_rel_tol": 0.01,
            },
            "water_plate_impact_3d": {
                "benchmark": "3D_Water_Tait_Plate_Impact_Gate2",
                "acoustic_impedance_Pa_s_m": round(WATER_RHO0 * c0, 1),
                "v0_50_m_s_acoustic_P_Pa": round(WATER_RHO0 * c0 * 50.0, 1),
                "plateau_pressure_rel_tol": 0.02,
            },
            "jet_erosion_3d": {
                "benchmark": "3D_Water_Jet_Impingement_Gate3",
                "v_jet_m_s": 25.0,
                "stagnation_pressure_Pa": round(0.5 * WATER_RHO0 * 25.0 * 25.0, 1),
                "visc_eta_Pa_s": WATER_VISC_PA_S,
            },
            "quench_boiling_curve": {
                "T_sat_K": WATER_T_BOIL_K,
                "T_chf_nukiyama_K": 403.15,
                "q_chf_nukiyama_W_m2": 1.26e6,
                "T_leidenfrost_K": 563.15,
                "h_film_boiling_W_m2K": 250.0,
                "h_nucleate_peak_W_m2K": 42000.0,
            },
        },
    }


def generate_water(
    out_dir: Path,
    width: int = 256,
    height: int = 8,
    hidden_dim: int = 16,
) -> None:
    """Generate complete ABI v1 cards/water/ bundle."""
    lut = generate_water_lut(width=width, height=height)
    mlp = make_zero_residual_mlp(hidden_dim=hidden_dim)
    card = build_water_card_json(lut)
    vref = build_water_validation_ref(card)
    write_card_bundle(out_dir, card, lut, mlp, vref)


# =============================================================================
# Reference Card 4: Cu-Sn Bell Bronze (0-28 wt% Sn, ref 20 wt% Sn)
# =============================================================================

CUSN_X_REF_WT = 20.0
CUSN_T_EUTECTOID_K = 793.15     # 520 C (gamma -> alpha + delta)
CUSN_T_BETA_EUTECTOID_K = 859.15  # 586 C (beta -> alpha + gamma)
CUSN_T_PERITECTIC1_K = 1071.0   # 798 C (L + alpha -> beta; exact 20 wt% Sn solidus)
CUSN_T_PERITECTIC2_K = 1028.15  # 755 C (L + beta -> gamma)
CUSN_L_FUSION_20WT_J_KG = 185000.0
CUSN_SHRINKAGE_VOL_FRAC = 0.045


def cu_sn_phase_temperatures(x_sn_wt: float) -> Dict[str, float]:
    """
    CALPHAD-calibrated Cu-Sn transformation temperatures [K] for x_sn_wt in [0, 28] wt% Sn
    (Saunders & Miodownik 1990; Shim et al. 1996; Gierlotka et al. 2007).
    Anchored at pure Cu (1357.77 K) and 20 wt% Sn bell bronze (T_sol = 1071 K, T_liq = 1163 K).
    """
    x = max(0.0, min(30.0, x_sn_wt))
    # Liquidus: passes cleanly through (0, 1357.77), (10, ~1278), (20, 1163.0), (25, ~1092), (28, ~1045)
    t_liq = 1357.77 - 6.1885 * x - 0.1775 * x * x
    # Solidus: drops along alpha-solidus from 1357.77 K (0% Sn) to 1071.0 K at x_alpha = 13.5 wt% Sn,
    # flat peritectic L+alpha->beta plateau at 1071.0 K for 13.5 <= x <= 25.5 wt% Sn,
    # then steps down toward 1028.15 K peritectic for x > 25.5 wt% Sn.
    if x <= 13.5:
        u = x / 13.5
        t_sol = 1357.77 - (1357.77 - CUSN_T_PERITECTIC1_K) * (u ** 0.85)
    elif x <= 25.5:
        t_sol = CUSN_T_PERITECTIC1_K
    else:
        t_sol = max(1005.0, CUSN_T_PERITECTIC1_K - (CUSN_T_PERITECTIC1_K - CUSN_T_PERITECTIC2_K) * ((x - 25.5) / 2.5))
    if t_liq < t_sol + 4.0:
        t_liq = t_sol + 4.0
    return {
        "T_sol": t_sol,
        "T_liq": t_liq,
        "T_eutectoid": CUSN_T_EUTECTOID_K,
        "T_beta_eutectoid": CUSN_T_BETA_EUTECTOID_K,
        "T_peritectic": CUSN_T_PERITECTIC1_K,
    }


def cu_sn_equilibrium_fractions(T: float, x_sn_wt: float) -> Tuple[float, float, float, float]:
    """
    Compute as-cast/metastable-delta phase mass fractions (f_liq, f_beta_gamma, f_alpha, f_delta)
    summing identically to 1.0 across 0-28 wt% Sn:
      - 0-10 wt% Sn: ductile single-phase FCC alpha-Cu(Sn)
      - 20 wt% Sn:   resonant bell bronze (~60% alpha + ~40% brittle delta Cu41Sn11 at 293 K)
      - 25 wt% Sn:   brittle Liberty Bell regime (~35% alpha + ~65% delta intermetallic network)
    Above T_eutectoid (793 K), delta transforms to high-T BCC/DO3 beta/gamma (stored in f_aust_eq slot).
    """
    pts = cu_sn_phase_temperatures(x_sn_wt)
    f_liq = _smoothstep(pts["T_sol"], pts["T_liq"], T)
    f_solid = 1.0 - f_liq

    # Effective as-cast alpha solubility limit (~10.5 wt% Sn under Scheil coring)
    # and delta Cu41Sn11 stoichiometry (32.6 wt% Sn).
    x_alpha_eff = 10.5
    x_delta_stoich = 32.6
    # Lever-rule intermetallic potential in solid (0 at <=10.5% Sn, ~0.43 at 20% Sn, ~0.66 at 25% Sn, ~0.79 at 28% Sn)
    intermet_lever = max(0.0, min(0.95, (x_sn_wt - x_alpha_eff) / (x_delta_stoich - x_alpha_eff)))

    # Below 793 K: alpha + delta; above 793 K: alpha + beta/gamma (quenchable high-T phase)
    high_t_trans = _smoothstep(CUSN_T_EUTECTOID_K - 8.0, CUSN_T_BETA_EUTECTOID_K + 8.0, T)
    # At higher T in 15-28 wt% Sn, beta/gamma phase field widens slightly
    beta_fraction_in_solid = min(1.0, intermet_lever * (1.0 + 0.20 * high_t_trans)) * high_t_trans
    delta_fraction_in_solid = intermet_lever * (1.0 - high_t_trans)
    alpha_fraction_in_solid = max(0.0, 1.0 - beta_fraction_in_solid - delta_fraction_in_solid)

    f_beta = f_solid * beta_fraction_in_solid
    f_alpha = f_solid * alpha_fraction_in_solid
    f_delta = f_solid * delta_fraction_in_solid

    tot = f_liq + f_beta + f_alpha + f_delta
    return f_liq / tot, f_beta / tot, f_alpha / tot, f_delta / tot


def cu_sn_enthalpy_excess_J_kg(T: float, x_sn_wt: float = CUSN_X_REF_WT) -> float:
    """Strictly monotonic specific excess enthalpy for Cu-Sn (0-28 wt% Sn) [J/kg]."""
    pts = cu_sn_phase_temperatures(x_sn_wt)
    f_liq, _, _, _ = cu_sn_equilibrium_fractions(T, x_sn_wt)
    dT = T - T_REF_K
    # Exact Cp(293.15 K) = 385 - 0.75*x => 385 J/kgK at 0% Sn, 370.0 J/kgK at 20% Sn
    cp_293 = 385.0 - 0.75 * max(0.0, min(28.0, x_sn_wt))
    h_solid = cp_293 * dT + 0.045 * dT * dT

    # Eutectoid alpha + delta -> beta/gamma endothermic enthalpy (~20 kJ/kg scaled by delta fraction)
    intermet_lever = max(0.0, min(0.95, (x_sn_wt - 10.5) / (32.6 - 10.5)))
    eutectoid_prog = _smoothstep(CUSN_T_EUTECTOID_K - 10.0, CUSN_T_BETA_EUTECTOID_K + 10.0, T)
    h_eutectoid = 20000.0 * intermet_lever * eutectoid_prog

    # Latent heat of fusion: 205 kJ/kg at 0% Sn -> exact 185 kJ/kg at 20% Sn
    l_fus = 205000.0 - 1000.0 * max(0.0, min(28.0, x_sn_wt))
    h_fusion = l_fus * f_liq
    h_liq_extra = 45.0 * max(0.0, T - pts["T_sol"]) * f_liq
    return h_solid + h_eutectoid + h_fusion + h_liq_extra


def cu_sn_properties_at(T: float, x_sn_wt: float = CUSN_X_REF_WT) -> Dict[str, float]:
    """Evaluate all 12 ALUT thermo-mechanical channels for Cu-Sn Bell Bronze (0-28 wt% Sn)."""
    pts = cu_sn_phase_temperatures(x_sn_wt)
    f_liq, f_beta, f_alpha, f_delta = cu_sn_equilibrium_fractions(T, x_sn_wt)
    h_exc = cu_sn_enthalpy_excess_J_kg(T, x_sn_wt)

    # Linear CTE [1e-5 /K]: 1.65 at pure Cu -> exact 1.80 at 20% Sn
    alpha_293 = 1.65 + 0.0075 * x_sn_wt
    alpha_solid = alpha_293 + 0.00035 * max(0.0, T - T_REF_K)
    alpha_liq = 3.40
    alpha_1e5 = (1.0 - f_liq) * alpha_solid + f_liq * alpha_liq

    # Density [kg/m^3]: 8960 at pure Cu -> exact 8850 at 20% Sn (Perrin 1983 Taylor bell)
    # Liquid density incorporates exact 4.5% solidification shrinkage across [T_sol, T_liq]
    rho_293 = 8960.0 - 5.5 * x_sn_wt
    dT = T - T_REF_K
    rho_solid = rho_293 / (1.0 + 3.0 * (alpha_293 * 1e-5) * dT)
    rho_sol_at_tsol = rho_293 / (1.0 + 3.0 * (alpha_293 * 1e-5) * (pts["T_sol"] - T_REF_K))
    rho_liq_at_tliq = rho_sol_at_tsol * (1.0 - CUSN_SHRINKAGE_VOL_FRAC)
    rho_liq = max(7000.0, rho_liq_at_tliq - 0.78 * (T - pts["T_liq"]))
    rho = (1.0 - f_liq) * rho_solid + f_liq * rho_liq

    # Young's modulus E [GPa]: 124 GPa (0% Sn) -> ~113 GPa (10% Sn) -> exact 103.0 GPa (20% Sn)
    # -> ~107 GPa (25% Sn as stiff delta Cu41Sn11 increases)
    if x_sn_wt <= 20.0:
        e_293 = 124.0 - 1.05 * x_sn_wt
    else:
        e_293 = 103.0 + 0.80 * (x_sn_wt - 20.0)
    t_soft = max(0.0, (T - T_REF_K) / max(1.0, pts["T_sol"] - T_REF_K))
    e_solid = max(25.0, e_293 * (1.0 - 0.44 * (t_soft ** 1.30)))
    e_gpa = e_solid * ((1.0 - f_liq) ** 1.5)

    # Poisson's ratio: exact 0.34 at 293 K, rising toward 0.39 near solidus, 0.495 in liquid
    nu_solid = min(0.39, 0.34 + 0.05 * t_soft)
    nu = (1.0 - f_liq) * nu_solid + f_liq * 0.495

    # Thermal conductivity k [W/(m*K)]: Nordheim solute scattering drops k sharply from 398 W/mK (pure Cu)
    # to ~64 W/mK (10% Sn), exact 45.0 W/mK (20% Sn), ~37 W/mK (25% Sn)
    # Smooth rational fit: k_293(x) = 398 / (1 + 0.392222 * x) -> 398 at x=0, 80.9 at x=10, 45.0 at x=20, 36.8 at x=25
    k_293 = 398.0 / (1.0 + 0.3922222 * x_sn_wt)
    # Alloy conductivity increases gently with T (opposite to pure Cu)
    slope_k = -0.070 if x_sn_wt < 1.0 else 0.028 * min(1.0, x_sn_wt / 10.0)
    k_solid = max(25.0, k_293 + slope_k * max(0.0, T - T_REF_K))
    k_liq = max(35.0, 0.72 * k_solid + 0.015 * max(0.0, T - pts["T_liq"]))
    k_wmK = (1.0 - f_liq) * k_solid + f_liq * k_liq

    # Eutectoid driving force dG = G_beta/gamma - G_(alpha+delta) [kJ/mol]
    dg_solid = 3.2 * ((CUSN_T_EUTECTOID_K - T) / max(200.0, CUSN_T_EUTECTOID_K - T_REF_K))
    dg_solid = max(-4.0, min(5.0, dg_solid))
    dg_kJ_mol = dg_solid * (1.0 - f_liq)

    return {
        "h_excess_J_kg": h_exc,
        "f_liq": f_liq,
        "rho_kg_m3": rho,
        "E_GPa": e_gpa,
        "nu": nu,
        "alpha_1e5_K": alpha_1e5,
        "k_W_mK": k_wmK,
        # Layer 2 mapping: f_aust_eq = high-T beta/gamma, f_ferr_pearl_eq = alpha-Cu(Sn), f_cem_intermet_eq = delta Cu41Sn11
        "f_aust_eq": f_beta,
        "f_ferr_pearl_eq": f_alpha,
        "f_cem_intermet_eq": f_delta,
        "dG_driving_kJ_mol": dg_kJ_mol,
    }


def generate_cu_sn_bronze_lut(
    width: int = 256,
    height: int = 32,
    t_min: float = 200.0,
    t_max: float = 1600.0,
    x_min: float = 0.0,
    x_max: float = 28.0,
) -> ThermoLut:
    return _build_lut_from_model(
        cu_sn_properties_at,
        cu_sn_enthalpy_excess_J_kg,
        width=width,
        height=height,
        t_min=t_min,
        t_max=t_max,
        x_min=x_min,
        x_max=x_max,
    )


def build_cu_sn_bronze_card_json(lut: ThermoLut) -> Dict[str, Any]:
    x_ref = CUSN_X_REF_WT
    ref_p = cu_sn_properties_at(T_REF_K, x_ref)
    ref_pts = cu_sn_phase_temperatures(x_ref)
    rho0 = round(ref_p["rho_kg_m3"], 2)
    E_Pa = round(ref_p["E_GPa"] * 1e9, 1)
    nu = round(ref_p["nu"], 5)
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu))
    G_Pa = E_Pa / (2.0 * (1.0 + nu))
    cp_293 = (
        cu_sn_enthalpy_excess_J_kg(T_REF_K + 1.0, x_ref)
        - cu_sn_enthalpy_excess_J_kg(T_REF_K - 1.0, x_ref)
    ) / 2.0

    return {
        "abi_version": ABI_VERSION,
        "id": "cu_sn_bronze",
        "name": "Cu-Sn Bell Bronze (0-28 wt% Sn, ref Cu-20Sn)",
        "symbol": "Cu-20Sn",
        "kind": "solid",
        "alloy_family": "Cu-Sn",
        "tier": 1,
        "color": [0.80, 0.62, 0.30],
        "provenance": {
            "baker_version": "1.0.0",
            "generator": "baker/card_pack.py --generate-cu-sn-bronze",
            "tdb_source": "SGTE-Unary + Shim-1996 / Gierlotka-2007 Cu-Sn CALPHAD analytical calibration + Perrin (1983) Taylor bell",
            "umlip_model": "baseline_analytical (upgradeable via baker/cu_sn_baker.ipynb with Orb-v3 / MACE-MPA-0)",
            "notebook": "baker/cu_sn_baker.ipynb",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": x_ref,
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 30.0,
            "eps_dot_max_s": 1.0e5,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": x_ref,
            "rho0_kg_m3": rho0,
            "E_Pa": E_Pa,
            "nu": nu,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": round(cp_293, 2),
            "k_W_mK": round(ref_p["k_W_mK"], 3),
            "alpha_th_1_K": round(ref_p["alpha_1e5_K"] * 1e-5, 8),
            "T_solidus_K": round(ref_pts["T_sol"], 2),
            "T_liquidus_K": round(ref_pts["T_liq"], 2),
            "L_fusion_J_kg": CUSN_L_FUSION_20WT_J_KG,
            "solidification_shrinkage_vol_frac": CUSN_SHRINKAGE_VOL_FRAC,
        },
        "thermal": {
            "conductivity_W_mK": round(ref_p["k_W_mK"], 3),
            "specific_heat_J_kgK": round(cp_293, 2),
            "expansion_1_K": round(ref_p["alpha_1e5_K"] * 1e-5, 8),
            "melting_point_K": round(ref_pts["T_sol"], 2),
            "latent_heat_fusion_J_kg": CUSN_L_FUSION_20WT_J_KG,
        },
        "elasticity_eos": {
            "model": "hencky_vrh_tait",
            "cubic_Cij_alpha_GPa": {
                "C11": 148.0,
                "C12": 108.0,
                "C44": 62.0,
                "zener_A": 3.100,
            },
            "cubic_Cij_delta_GPa": {
                "C11": 172.0,
                "C12": 98.0,
                "C44": 48.0,
                "zener_A": 1.297,
            },
            "tait_B_Pa": 2.15e10,
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": 8110.0,
            "eta_liq_Pa_s": 4.2e-3,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "alpha_delta_composite_j2",
            "yield_strength_Pa": 2.40e8,
            "yield_alpha_10wt_Pa": 1.45e8,
            "yield_bell_20wt_Pa": 2.40e8,
            "yield_delta_25wt_Pa": 3.10e8,
            "hardening_H_Pa": 8.50e8,
            "ultimate_strength_Pa": 2.95e8,
            "elongation_at_break": 0.025,
            "elongation_alpha_10wt": 0.38,
            "elongation_brittle_25wt": 0.004,
            "taylor_quinney_chi": 0.90,
        },
        "phase_kinetics": {
            "T_peritectic_K": CUSN_T_PERITECTIC1_K,
            "T_beta_eutectoid_K": CUSN_T_BETA_EUTECTOID_K,
            "T_delta_eutectoid_K": CUSN_T_EUTECTOID_K,
            "x_alpha_max_wt_pct": 13.5,
            "x_alpha_scheil_eff_wt_pct": 10.5,
            "x_delta_stoich_wt_pct": 32.6,
            "solidification_shrinkage_vol_frac": CUSN_SHRINKAGE_VOL_FRAC,
            "bain_eigenstrain_vol_frac": 0.0,
            "K_TRIP_1_Pa": 0.0,
            "jmak_eutectoid_alpha_delta": {
                "n": 2.4,
                "T_nose_K": 710.0,
                "tau_nose_s": 3.5,
                "Q_J_mol": 128000.0,
            },
            "phase_slot_map": {
                "f_liq": "liquid_CuSn",
                "f_aust_eq": "high_T_beta_gamma",
                "f_ferr_pearl_eq": "ductile_alpha_CuSn",
                "f_cem_intermet_eq": "brittle_delta_Cu41Sn11",
            },
        },
        "fracture_acoustics": {
            "Gc_J_m2": 2500.0,
            "Gc_alpha_10wt_J_m2": 45000.0,
            "Gc_bell_20wt_J_m2": 2500.0,
            "Gc_brittle_25wt_J_m2": 350.0,
            "jc_damage": {
                "D1": 0.02,
                "D2": 0.35,
                "D3": -2.20,
                "D4": 0.005,
                "D5": 0.50,
            },
            "cleavage_gamma_s_J_m2": 1.45,
            "cleavage_gamma_s_delta_J_m2": 1.15,
            "gsfe_gamma_usf_J_m2": 0.42,
            "internal_friction_Q_inv_solid": 1.5e-4,
            "internal_friction_Q_inv_alpha_10wt": 4.5e-4,
            "internal_friction_Q_inv_bell_20wt": 1.5e-4,
        },
    }


def build_cu_sn_bronze_validation_ref(card: Dict[str, Any]) -> Dict[str, Any]:
    ref = card["reference_state"]
    rho = ref["rho0_kg_m3"]
    E = ref["E_Pa"]
    nu = ref["nu"]
    G = ref["G_Pa"]
    c0 = math.sqrt(E / rho)
    cp = math.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu)))
    cs = math.sqrt(G / rho)
    return {
        "abi_version": ABI_VERSION,
        "card_id": card["id"],
        "reference_composition_wt_pct": CUSN_X_REF_WT,
        "gates": {
            "thermodynamics_sanity": {
                "T_solidus_20wt_K": 1071.0,
                "T_liquidus_20wt_K": 1163.0,
                "T_eutectoid_K": CUSN_T_EUTECTOID_K,
                "T_tol_K": 5.0,
                "L_fusion_J_kg": CUSN_L_FUSION_20WT_J_KG,
                "solidification_shrinkage_vol_frac": CUSN_SHRINKAGE_VOL_FRAC,
                "c_p_293K_J_kgK": 370.0,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.025,
            },
            "elastic_waves_3d": {
                "c0_bar_m_s": round(c0, 2),
                "cp_uniaxial_m_s": round(cp, 2),
                "cs_shear_m_s": round(cs, 2),
                "wave_speed_rel_tol": 0.01,
                "momentum_drift_max": 1.0e-3,
                "energy_drift_max": 0.02,
            },
            "composition_regimes_wt_pct_Sn": {
                "ductile_alpha_10wt": {
                    "x_wt_pct": 10.0,
                    "f_delta_max": 0.05,
                    "Gc_J_m2": 45000.0,
                },
                "resonant_bell_20wt": {
                    "x_wt_pct": 20.0,
                    "f_delta_min": 0.30,
                    "f_delta_max": 0.55,
                    "Q_inv": 1.5e-4,
                    "Gc_J_m2": 2500.0,
                },
                "brittle_liberty_bell_25wt": {
                    "x_wt_pct": 25.0,
                    "f_delta_min": 0.55,
                    "Gc_J_m2": 350.0,
                },
            },
            "modal_acoustics_3d": {
                "taylor_bell_perrin_1983": {
                    "D_m": 0.702,
                    "H_m": 0.566,
                    "E_Pa": 1.03e11,
                    "nu": 0.34,
                    "rho_kg_m3": 8850.0,
                    "Q_inv": 1.5e-4,
                    "partials_Hz": {
                        "hum": 293.0,
                        "prime": 586.0,
                        "tierce": 693.0,
                        "quint": 883.0,
                        "nominal": 1172.0,
                    },
                    "rel_tol": 0.03,
                    "asymmetric_crack_min_split_cents": 6.0,
                },
                "singing_bowl_terwagne_2011": {
                    "R_m": 0.075,
                    "t_m": 0.0034,
                    "E_Pa": 7.7e10,
                    "rho_kg_m3": 8850.0,
                    "f_2_0_Hz": 236.0,
                    "rel_tol": 0.03,
                },
            },
        },
    }


def generate_cu_sn_bronze(
    out_dir: Path,
    width: int = 256,
    height: int = 32,
    hidden_dim: int = 16,
    train_mlp: bool = True,
) -> None:
    """Generate complete ABI v1 cards/cu_sn_bronze/ bundle with real trained FP16 AMLP."""
    lut = generate_cu_sn_bronze_lut(width=width, height=height)
    if train_mlp:
        mlp = _build_trained_mlp("cu_sn_bronze", hidden_dim=hidden_dim)
    else:
        mlp = make_zero_residual_mlp(hidden_dim=hidden_dim)
        mlp.input_mean[0] = 750.0
        mlp.input_scale[0] = 400.0
        mlp.input_mean[2] = 20.0
        mlp.input_scale[2] = 8.0
    card = build_cu_sn_bronze_card_json(lut)
    vref = build_cu_sn_bronze_validation_ref(card)
    write_card_bundle(out_dir, card, lut, mlp, vref)


# =============================================================================
# Tier-2 .tdb-Free CSP Intermetallic Card: Fe-Ti (0-55 at% Ti, ref B2 FeTi @ 50 at% Ti)
# =============================================================================
# Anchored to reports/Physically accurate MPM and alloys.md:
#   - B2 FeTi (CsCl, a=0.2976 nm): C11=325, C12=121, C44=69 GPa -> VRH E=212 GPa, nu=0.27, rho=6500 kg/m^3
#   - Only 3 independent <001>{110} slip systems (< 5 von Mises) -> Rice-Thomson slip-starved cleavage
#   - C14 Fe2Ti Laves (33.3 at% Ti): congruent melt 1703 K, extreme brittleness (K_IC ~ 2.0 MPa*sqrt(m))
#   - Eutectic at 15 at% Ti (1562 K); B2 FeTi forms at 1590.15 K (1317 C)

FETI_X_REF_AT_PCT = 50.0
FETI_E_293_GPA = 212.0
FETI_NU_293 = 0.27
FETI_RHO_293 = 6500.0
FETI_C11_GPA = 325.0
FETI_C12_GPA = 121.0
FETI_C44_GPA = 69.0
FETI_T_EUTECTIC1_K = 1562.15     # 1289 C at 15 at% Ti
FETI_T_LAVES_MELT_K = 1703.15    # 1430 C congruent C14 Fe2Ti at 33.33 at% Ti
FETI_T_B2_FORM_K = 1590.15       # 1317 C B2 FeTi at 50 at% Ti
FETI_L_FUSION_J_KG = 275000.0


def feti_phase_temperatures(x_ti_at_pct: float) -> Dict[str, float]:
    """
    SGTE-anchored .tdb-free CSP phase boundary curves for Fe-Ti (0-55 at% Ti):
      - 0 at% Ti (pure Fe): 1811 K
      - 15 at% Ti eutectic: 1562.15 K (1289 C)
      - 33.33 at% Ti congruent C14 Fe2Ti Laves: 1703.15 K (1430 C)
      - 50.0 at% Ti B2 FeTi: T_sol = 1590.15 K (1317 C)
    """
    x = max(0.0, min(55.0, x_ti_at_pct))
    if x <= 15.0:
        u = x / 15.0
        t_liq = 1811.0 - (1811.0 - FETI_T_EUTECTIC1_K) * (u ** 1.15)
        t_sol = max(FETI_T_EUTECTIC1_K, 1811.0 - (1811.0 - FETI_T_EUTECTIC1_K) * (min(1.0, x / 9.0) ** 0.85))
    elif x <= 33.33:
        u = (x - 15.0) / (33.33 - 15.0)
        t_liq = FETI_T_EUTECTIC1_K + (FETI_T_LAVES_MELT_K - FETI_T_EUTECTIC1_K) * math.sin(0.5 * math.pi * u)
        t_sol = FETI_T_EUTECTIC1_K + (FETI_T_LAVES_MELT_K - 12.0 - FETI_T_EUTECTIC1_K) * (u ** 3.0)
    elif x <= 50.0:
        u = (x - 33.33) / (50.0 - 33.33)
        t_liq = FETI_T_LAVES_MELT_K - (FETI_T_LAVES_MELT_K - (FETI_T_B2_FORM_K + 22.0)) * (u ** 1.25)
        t_sol = FETI_T_B2_FORM_K + (FETI_T_LAVES_MELT_K - 12.0 - FETI_T_B2_FORM_K) * ((1.0 - u) ** 3.0)
    else:
        u = (x - 50.0) / 5.0
        t_liq = (FETI_T_B2_FORM_K + 22.0) - 48.0 * u
        t_sol = FETI_T_B2_FORM_K - 60.0 * u

    if t_liq < t_sol + 8.0:
        t_liq = t_sol + 8.0
    return {
        "T_sol": t_sol,
        "T_liq": t_liq,
        "T_eutectic": FETI_T_EUTECTIC1_K,
        "T_laves_melt": FETI_T_LAVES_MELT_K,
        "T_b2_form": FETI_T_B2_FORM_K,
    }


def feti_equilibrium_fractions(T: float, x_ti_at_pct: float) -> Tuple[float, float, float, float]:
    """
    Equilibrium mass fractions (f_liq, f_b2_feti, f_bcc_fe_ti, f_c14_laves) summing to 1.0:
      - Layer 2 slot mapping:
          f_aust_eq         = ordered B2 FeTi (stoichiometric at 50 at% Ti)
          f_ferr_pearl_eq   = disordered BCC alpha-Fe(Ti) / beta-Ti solid solution
          f_cem_intermet_eq = brittle C14 Fe2Ti Laves (stoichiometric at 33.33 at% Ti)
    """
    x = max(0.0, min(55.0, x_ti_at_pct))
    pts = feti_phase_temperatures(x)
    f_liq = _smoothstep(pts["T_sol"], pts["T_liq"], T)
    f_solid = 1.0 - f_liq

    # Lever-rule solid partitioning across alpha-Fe (0..33.33), C14 Fe2Ti (33.33), B2 FeTi (50.0), beta-Ti (>50)
    if x <= 33.33:
        # Smooth solubility pocket (~3 at% Ti in alpha-Fe)
        laves_in_s = max(0.0, min(1.0, (x - 2.0) / (33.33 - 2.0)))
        b2_in_s = 0.0
        bcc_in_s = 1.0 - laves_in_s
    elif x <= 50.0:
        u = (x - 33.33) / (50.0 - 33.33)
        b2_in_s = u
        laves_in_s = 1.0 - u
        bcc_in_s = 0.0
    else:
        u = (x - 50.0) / 50.0
        b2_in_s = max(0.0, 1.0 - 1.5 * u)
        laves_in_s = 0.0
        bcc_in_s = 1.0 - b2_in_s

    # High-T partial B2 antisite disordering above 1350 K
    disorder = 0.08 * _smoothstep(1350.0, pts["T_sol"], T)
    d_shift = b2_in_s * disorder
    b2_in_s -= d_shift
    bcc_in_s += d_shift

    f_b2 = f_solid * b2_in_s
    f_bcc = f_solid * bcc_in_s
    f_laves = f_solid * laves_in_s
    tot = f_liq + f_b2 + f_bcc + f_laves
    return f_liq / tot, f_b2 / tot, f_bcc / tot, f_laves / tot


def feti_enthalpy_excess_J_kg(T: float, x_ti_at_pct: float = FETI_X_REF_AT_PCT) -> float:
    """Strictly monotonic QHA + SGTE-anchored specific excess enthalpy for Fe-Ti [J/kg]."""
    x = max(0.0, min(55.0, x_ti_at_pct))
    pts = feti_phase_temperatures(x)
    f_liq, _, f_bcc, _ = feti_equilibrium_fractions(T, x)
    dT = T - T_REF_K

    # Dulong-Petit + anharmonic QHA cp: 449 J/kgK (Fe) -> 475 J/kgK (B2 FeTi @ 50 at% Ti)
    cp_293 = 449.0 + 0.52 * x
    h_lat = cp_293 * dT + 0.055 * dT * dT

    # Ferromagnetic IHJ contribution weighted by alpha-Fe rich BCC fraction (fades above 15 at% Ti)
    mag_w = max(0.0, 1.0 - x / 18.0)
    h_mag = mag_w * (ihj_magnetic_enthalpy_J_kg(T) - ihj_magnetic_enthalpy_J_kg(T_REF_K)) if mag_w > 0.0 else 0.0

    # Latent heat of fusion: 247 kJ/kg (pure Fe) -> 275 kJ/kg (B2 FeTi @ 50 at% Ti)
    l_fus = 247000.0 + 560.0 * x
    h_fus = l_fus * f_liq
    h_liq_extra = 75.0 * max(0.0, T - pts["T_sol"]) * f_liq
    return h_lat + h_mag + h_fus + h_liq_extra


def feti_properties_at(T: float, x_ti_at_pct: float = FETI_X_REF_AT_PCT) -> Dict[str, float]:
    """Evaluate all 12 ALUT thermo-mechanical channels for Tier-2 CSP Fe-Ti (0-55 at% Ti)."""
    x = max(0.0, min(55.0, x_ti_at_pct))
    pts = feti_phase_temperatures(x)
    f_liq, f_b2, f_bcc, f_laves = feti_equilibrium_fractions(T, x)
    h_exc = feti_enthalpy_excess_J_kg(T, x)
    dT = T - T_REF_K

    # Linear CTE [1e-5 /K]: 1.18 (Fe) -> 1.08 (B2 FeTi @ 50 at% Ti)
    alpha_293 = 1.18 - 0.0020 * x
    alpha_solid = alpha_293 + 0.00022 * max(0.0, dT)
    alpha_1e5 = (1.0 - f_liq) * alpha_solid + f_liq * 2.40

    # Density [kg/m^3]: 7874 (pure Fe) -> exact 6500.0 (B2 FeTi @ 50 at% Ti)
    rho_293 = 7874.0 - 27.48 * x
    rho_solid = rho_293 / (1.0 + 3.0 * (alpha_293 * 1e-5) * dT)
    rho_sol_tsol = rho_293 / (1.0 + 3.0 * (alpha_293 * 1e-5) * (pts["T_sol"] - T_REF_K))
    rho_liq = max(5000.0, rho_sol_tsol * 0.945 - 0.55 * (T - pts["T_liq"]))
    rho = (1.0 - f_liq) * rho_solid + f_liq * rho_liq

    # Young's modulus E [GPa]: 211 (Fe) -> 225 (C14 Laves @ 33.3%) -> exact 212.0 (B2 FeTi @ 50%)
    if x <= 33.33:
        e_293 = 211.0 + 14.0 * (x / 33.33)
    else:
        e_293 = 225.0 - 13.0 * ((x - 33.33) / (50.0 - 33.33))
    t_soft = max(0.0, (T - T_REF_K) / max(1.0, pts["T_sol"] - T_REF_K))
    e_solid = max(35.0, e_293 * (1.0 - 0.36 * (t_soft ** 1.35)))
    e_gpa = e_solid * ((1.0 - f_liq) ** 1.5)

    # Poisson's ratio: 0.29 (Fe) -> exact 0.27 (B2 FeTi @ 50 at% Ti)
    nu_293 = 0.29 - 0.0004 * x
    nu_solid = min(0.36, nu_293 + 0.05 * t_soft)
    nu = (1.0 - f_liq) * nu_solid + f_liq * 0.495

    # Thermal conductivity k [W/(m*K)]: 76 (pure Fe) -> 19.5 (B2 FeTi intermetallic phonon/electron scattering)
    k_293 = 76.0 / (1.0 + 0.0579487 * x)  # 76.0 at x=0 -> exact 19.50 at x=50
    k_solid = max(14.0, k_293 + 0.008 * max(0.0, dT))
    k_liq = max(18.0, 0.85 * k_solid + 0.012 * max(0.0, T - pts["T_liq"]))
    k_wmK = (1.0 - f_liq) * k_solid + f_liq * k_liq

    # Intermetallic ordering / Laves precipitation driving force [kJ/mol]
    dg_solid = 8.5 * ((pts["T_sol"] - T) / max(300.0, pts["T_sol"] - T_REF_K)) * (0.25 + 0.75 * min(1.0, x / 33.33))
    dg_kJ_mol = max(-4.0, min(10.0, dg_solid)) * (1.0 - f_liq)

    return {
        "h_excess_J_kg": h_exc,
        "f_liq": f_liq,
        "rho_kg_m3": rho,
        "E_GPa": e_gpa,
        "nu": nu,
        "alpha_1e5_K": alpha_1e5,
        "k_W_mK": k_wmK,
        "f_aust_eq": f_b2,
        "f_ferr_pearl_eq": f_bcc,
        "f_cem_intermet_eq": f_laves,
        "dG_driving_kJ_mol": dg_kJ_mol,
    }


def generate_feti_lut(
    width: int = 256,
    height: int = 32,
    t_min: float = 200.0,
    t_max: float = 2300.0,
    x_min: float = 0.0,
    x_max: float = 55.0,
) -> ThermoLut:
    return _build_lut_from_model(
        feti_properties_at,
        feti_enthalpy_excess_J_kg,
        width=width,
        height=height,
        t_min=t_min,
        t_max=t_max,
        x_min=x_min,
        x_max=x_max,
    )


def build_feti_card_json(lut: ThermoLut) -> Dict[str, Any]:
    x_ref = FETI_X_REF_AT_PCT
    ref_p = feti_properties_at(T_REF_K, x_ref)
    ref_pts = feti_phase_temperatures(x_ref)
    rho0 = round(ref_p["rho_kg_m3"], 2)
    E_Pa = round(ref_p["E_GPa"] * 1e9, 1)
    nu = round(ref_p["nu"], 5)
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu))
    G_Pa = E_Pa / (2.0 * (1.0 + nu))
    cp_293 = (
        feti_enthalpy_excess_J_kg(T_REF_K + 1.0, x_ref)
        - feti_enthalpy_excess_J_kg(T_REF_K - 1.0, x_ref)
    ) / 2.0
    zener_a = round((2.0 * FETI_C44_GPA) / (FETI_C11_GPA - FETI_C12_GPA), 4)

    return {
        "abi_version": ABI_VERSION,
        "id": "fe_ti",
        "name": "Fe-Ti Intermetallic (B2 FeTi + C14 Fe2Ti Laves, 0-55 at% Ti)",
        "symbol": "FeTi",
        "kind": "solid",
        "alloy_family": "Fe-Ti",
        "tier": 2,
        "color": [0.64, 0.67, 0.72],
        "provenance": {
            "baker_version": "1.1.0",
            "generator": "baker/card_pack.py --generate-feti",
            "tdb_source": "none (Tier-2 .tdb-free CSP + QHA + SGTE unary liquid anchors)",
            "umlip_model": "CSP-QHA-calibrated (upgradeable via baker/csp_alloy_baker.ipynb with Orb-v3 / MACE-MPA-0)",
            "notebook": "baker/csp_alloy_baker.ipynb",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": x_ref,
            "composition_unit": "at_pct_Ti",
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 50.0,
            "eps_dot_max_s": 1.0e5,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_at_pct": x_ref,
            "rho0_kg_m3": rho0,
            "E_Pa": E_Pa,
            "nu": nu,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": round(cp_293, 2),
            "k_W_mK": round(ref_p["k_W_mK"], 3),
            "alpha_th_1_K": round(ref_p["alpha_1e5_K"] * 1e-5, 8),
            "T_solidus_K": round(ref_pts["T_sol"], 2),
            "T_liquidus_K": round(ref_pts["T_liq"], 2),
            "L_fusion_J_kg": FETI_L_FUSION_J_KG,
        },
        "thermal": {
            "conductivity_W_mK": round(ref_p["k_W_mK"], 3),
            "specific_heat_J_kgK": round(cp_293, 2),
            "expansion_1_K": round(ref_p["alpha_1e5_K"] * 1e-5, 8),
            "melting_point_K": round(ref_pts["T_sol"], 2),
            "latent_heat_fusion_J_kg": FETI_L_FUSION_J_KG,
        },
        "elasticity_eos": {
            "model": "hencky_vrh_tait",
            "cubic_Cij_alpha_GPa": {
                "C11": FETI_C11_GPA,
                "C12": FETI_C12_GPA,
                "C44": FETI_C44_GPA,
                "zener_A": zener_a,
            },
            "tait_B_Pa": 7.8e10,
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": 5920.0,
            "eta_liq_Pa_s": 5.0e-3,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "b2_laves_rice_thomson_j2",
            "yield_strength_Pa": 1.23e9,
            "yield_b2_feti_comp_Pa": 1.23e9,
            "yield_c14_laves_comp_Pa": 1.82e9,
            "hardening_H_Pa": 2.40e9,
            "ultimate_strength_Pa": 1.38e9,
            "elongation_at_break": 0.012,
            "independent_slip_systems_b2": 3,
            "taylor_quinney_chi": 0.90,
        },
        "phase_kinetics": {
            "T_eutectic_15at_K": FETI_T_EUTECTIC1_K,
            "T_laves_congruent_K": FETI_T_LAVES_MELT_K,
            "T_b2_form_K": FETI_T_B2_FORM_K,
            "bain_eigenstrain_vol_frac": 0.0,
            "K_TRIP_1_Pa": 0.0,
            "phase_slot_map": {
                "f_liq": "liquid_FeTi",
                "f_aust_eq": "ordered_B2_FeTi",
                "f_ferr_pearl_eq": "disordered_BCC_alphaFe_betaTi",
                "f_cem_intermet_eq": "brittle_C14_Fe2Ti_Laves",
            },
        },
        "fracture_acoustics": {
            "Gc_J_m2": 85.0,
            "Gc_b2_feti_J_m2": 85.0,
            "Gc_c14_laves_J_m2": 18.0,
            "K_IC_laves_MPa_sqrt_m": 2.0,
            "jc_damage": {
                "D1": 0.005,
                "D2": 0.12,
                "D3": -2.80,
                "D4": 0.002,
                "D5": 0.40,
            },
            "cleavage_gamma_s_J_m2": 2.10,
            "gsfe_gamma_usf_J_m2": 1.45,
            "rice_thomson_brittle_override": True,
            "internal_friction_Q_inv_solid": 3.0e-4,
        },
    }


def build_feti_validation_ref(card: Dict[str, Any]) -> Dict[str, Any]:
    ref = card["reference_state"]
    rho = ref["rho0_kg_m3"]
    E = ref["E_Pa"]
    nu = ref["nu"]
    G = ref["G_Pa"]
    c0 = math.sqrt(E / rho)
    cp = math.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu)))
    cs = math.sqrt(G / rho)
    return {
        "abi_version": ABI_VERSION,
        "card_id": card["id"],
        "reference_composition_at_pct_Ti": FETI_X_REF_AT_PCT,
        "gates": {
            "thermodynamics_sanity": {
                "T_eutectic_15at_K": FETI_T_EUTECTIC1_K,
                "T_laves_congruent_K": FETI_T_LAVES_MELT_K,
                "T_b2_solidus_K": FETI_T_B2_FORM_K,
                "T_tol_K": 8.0,
                "L_fusion_J_kg": FETI_L_FUSION_J_KG,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.025,
            },
            "csp_elastic_validation": {
                "C11_GPa": FETI_C11_GPA,
                "C12_GPa": FETI_C12_GPA,
                "C44_GPa": FETI_C44_GPA,
                "E_VRH_GPa": FETI_E_293_GPA,
                "nu_VRH": FETI_NU_293,
                "rho_kg_m3": FETI_RHO_293,
                "rel_tol": 0.10,
            },
            "elastic_waves_3d": {
                "c0_bar_m_s": round(c0, 2),
                "cp_uniaxial_m_s": round(cp, 2),
                "cs_shear_m_s": round(cs, 2),
                "wave_speed_rel_tol": 0.015,
                "momentum_drift_max": 1.0e-3,
                "energy_drift_max": 0.02,
            },
            "intermetallic_fracture_regimes": {
                "b2_feti_50at_Ti": {
                    "x_at_pct": 50.0,
                    "f_b2_min": 0.95,
                    "yield_comp_Pa": 1.23e9,
                    "Gc_J_m2": 85.0,
                    "slip_systems": 3,
                },
                "c14_laves_33at_Ti": {
                    "x_at_pct": 33.33,
                    "f_laves_min": 0.95,
                    "Gc_J_m2": 18.0,
                },
            },
        },
    }


def generate_feti(
    out_dir: Path,
    width: int = 256,
    height: int = 32,
    hidden_dim: int = 16,
    train_mlp: bool = True,
) -> None:
    """Generate complete ABI v1 Tier-2 .tdb-free CSP cards/fe_ti/ bundle with trained FP16 AMLP."""
    lut = generate_feti_lut(width=width, height=height)
    if train_mlp:
        mlp = _build_trained_mlp("fe_ti", hidden_dim=hidden_dim)
    else:
        mlp = make_zero_residual_mlp(hidden_dim=hidden_dim)
        mlp.input_mean[0] = 950.0
        mlp.input_scale[0] = 450.0
        mlp.input_mean[2] = 36.0
        mlp.input_scale[2] = 16.0
    card = build_feti_card_json(lut)
    vref = build_feti_validation_ref(card)
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_reference_suite(
    out_root: Path,
    width: int = 256,
    hidden_dim: int = 16,
) -> Dict[str, Path]:
    """Generate Reference Material Cards into out_root/<card_id>/."""
    targets = {
        "copper_ofhc": (out_root / "copper_ofhc", lambda d: generate_copper_ofhc(d, width=width, hidden_dim=hidden_dim)),
        "aluminium_6061": (out_root / "aluminium_6061", lambda d: generate_aluminium_6061(d, width=width, hidden_dim=hidden_dim)),
        "water": (out_root / "water", lambda d: generate_water(d, width=width, hidden_dim=hidden_dim)),
        "cu_sn_bronze": (out_root / "cu_sn_bronze", lambda d: generate_cu_sn_bronze(d, width=width, hidden_dim=hidden_dim)),
        "fe_ti": (out_root / "fe_ti", lambda d: generate_feti(d, width=width, hidden_dim=hidden_dim)),
    }
    created: Dict[str, Path] = {}
    for card_id, (card_dir, fn) in targets.items():
        fn(card_dir)
        created[card_id] = card_dir
    return created


# =============================================================================
# Phase 9 Diverse Material Library (11 New ABI v1 Cards: 8 -> 19 Verified Cards)
#   - FDM 3D-Printed Polymers (true Z-layer anisotropy): pla_fdm, petg_fdm, abs_fdm, pa_cf_fdm
#   - Orthotropic Woods (true grain vs. cross-grain):    oak_wood, spruce_wood
#   - Ceramics & Glass:                                  porcelain_industrial, stoneware_handmade, soda_lime_glass
#   - Austenitic Stainless Steel:                        stainless_304
#   - Li-ion Battery Cathode:                            nmc811_cathode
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


def _elastic_wave_gate(ref: Dict[str, Any], rel_tol: float = 0.015) -> Dict[str, Any]:
    rho = ref["rho0_kg_m3"]
    E = ref["E_Pa"]
    nu = ref["nu"]
    G = ref["G_Pa"]
    c0 = math.sqrt(E / rho)
    cp_w = math.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu)))
    cs = math.sqrt(G / rho)
    return {
        "c0_bar_m_s": round(c0, 2),
        "cp_uniaxial_m_s": round(cp_w, 2),
        "cs_shear_m_s": round(cs, 2),
        "specific_acoustic_c0_over_rho": round(c0 / rho, 4),
        "wave_speed_rel_tol": rel_tol,
        "momentum_drift_max": 1.0e-3,
        "energy_drift_max": 0.02,
    }


def _make_fdm_polymer_card(
    *,
    card_id: str,
    name: str,
    symbol: str,
    color: List[float],
    rho0: float,
    e0_gpa: float,
    nu0: float,
    t_g: float,
    t_m: float,
    alpha_1_K: float,
    k_wmK: float,
    cp_293: float,
    l_fusion: float,
    sigma_xy_mpa: float,
    sigma_z_mpa: float,
    gc_xy: float,
    gc_z: float,
    elongation: float,
    hardening_mpa: float,
    q_inv: float,
    t_max: float,
    x_min: float,
    x_max: float,
    x_ref: float,
    x_unit: str,
    x_is_cf: bool = False,
    is_elastomer: bool = False,
    height: int = 8,
    width: int = 256,
    hidden_dim: int = 16,
    train_mlp: bool = True,
) -> Tuple[Dict[str, Any], ThermoLut, KineticsMlp, Dict[str, Any]]:
    t_min = 200.0
    t_sol = t_m - 12.0
    t_liq = t_m + 12.0
    z_ratio = sigma_z_mpa / sigma_xy_mpa

    def h_excess_fn(T: float, x_val: float = x_ref) -> float:
        dT = T - T_REF_K
        cp_base = cp_293 * (1.0 - 0.004 * (x_val - x_ref)) if x_is_cf else cp_293
        h_glass = cp_base * dT + 0.35 * dT * dT
        # Glass transition delta-Cp step (~320 J/kgK above T_g) integrated smoothly
        h_tg_extra = 320.0 * max(0.0, T - t_g) * _smoothstep(t_g - 10.0, t_g + 15.0, T)
        f_liq = _smoothstep(t_sol, t_liq, T)
        h_fus = l_fusion * f_liq
        h_liq_extra = 120.0 * max(0.0, T - t_sol) * f_liq
        return h_glass + h_tg_extra + h_fus + h_liq_extra

    def props_fn(T: float, x_val: float = x_ref) -> Dict[str, float]:
        f_liq = _smoothstep(t_sol, t_liq, T)
        f_solid = 1.0 - f_liq
        w_tg = _smoothstep(t_g - 12.0, t_g + 22.0, T)

        if x_is_cf:
            f_cryst_in_s = max(0.05, min(0.32, x_val / 100.0 + 0.10))
        else:
            f_cryst_in_s = max(0.04, min(0.25, 0.06 + 0.14 * max(0.0, min(1.0, x_val))))
        avail = 1.0 - f_cryst_in_s
        f_rub_in_s = avail * w_tg
        f_glass_in_s = avail * (1.0 - w_tg)

        f_aust = f_solid * f_rub_in_s
        f_fp = f_solid * f_glass_in_s
        f_cem = f_solid * f_cryst_in_s
        tot = f_liq + f_aust + f_fp + f_cem
        f_liq, f_aust, f_fp, f_cem = f_liq / tot, f_aust / tot, f_fp / tot, f_cem / tot

        h_exc = h_excess_fn(T, x_val)
        dT = T - T_REF_K

        # CTE doubles across polymer T_g; CF constrains CTE in PA12-CF
        cf_alpha_scale = max(0.65, 1.0 - 0.015 * (x_val - x_ref)) if x_is_cf else 1.0
        a0_1e5 = (alpha_1_K * 1e5) * cf_alpha_scale
        alpha_solid = a0_1e5 * (1.0 + 0.95 * w_tg)
        alpha_1e5 = f_solid * alpha_solid + f_liq * (a0_1e5 * 2.4)

        rho_293 = rho0 * (1.0 + 0.004 * (x_val - x_ref)) if x_is_cf else rho0
        rho_solid = rho_293 / max(0.75, 1.0 + 3.0 * (a0_1e5 * 1e-5) * dT)
        rho_liq = max(rho_293 * 0.72, rho_293 * 0.86 - 0.55 * max(0.0, T - t_m))
        rho = f_solid * rho_solid + f_liq * rho_liq

        # Sharp modulus drop across T_g (glassy -> rubbery plateau), then -> 0 on melt
        e_ref_x = e0_gpa * max(0.55, 1.0 + 0.030 * (x_val - x_ref)) if x_is_cf else e0_gpa
        if is_elastomer:
            # Elastomer (e.g. TPU 95A, T_g < 293 K): e0_gpa is room-T rubbery modulus; stiffens below T_g!
            e_glass = e_ref_x * 12.0
            e_rub = e_ref_x * max(0.45, 1.0 - 0.35 * max(0.0, (T - T_REF_K) / max(40.0, t_sol - T_REF_K)))
            e_solid = max(0.015, e_glass * (1.0 - w_tg) + e_rub * w_tg)
            nu_solid = min(0.485, 0.36 + (nu0 - 0.36) * w_tg)
            k_ref_x = k_wmK
            k_solid = max(0.08, k_ref_x * (1.0 + 0.12 * (1.0 - w_tg)))
        else:
            t_sub = max(0.0, min(1.0, (T - T_REF_K) / max(15.0, t_g - T_REF_K)))
            e_glass = e_ref_x * (1.0 - 0.14 * t_sub)
            e_rub = e_ref_x * (0.18 if x_is_cf else 0.08)
            e_solid = max(0.04, e_glass * (1.0 - w_tg) + e_rub * w_tg)
            nu_solid = min(0.47, nu0 + (0.45 - nu0) * w_tg)
            k_ref_x = k_wmK * max(0.55, 1.0 + 0.025 * (x_val - x_ref)) if x_is_cf else k_wmK
            k_solid = max(0.08, k_ref_x * (1.0 - 0.10 * w_tg))
        e_gpa = e_solid * (f_solid ** 1.5)
        nu = f_solid * nu_solid + f_liq * 0.495
        k_liq = max(0.08, k_ref_x * 0.78)
        k_val = f_solid * k_solid + f_liq * k_liq

        dg = max(-4.0, min(4.0, 2.5 * ((t_g - T) / 120.0))) * f_solid
        return {
            "h_excess_J_kg": h_exc,
            "f_liq": f_liq,
            "rho_kg_m3": rho,
            "E_GPa": e_gpa,
            "nu": nu,
            "alpha_1e5_K": alpha_1e5,
            "k_W_mK": k_val,
            "f_aust_eq": f_aust,
            "f_ferr_pearl_eq": f_fp,
            "f_cem_intermet_eq": f_cem,
            "dG_driving_kJ_mol": dg,
        }

    lut = _build_lut_from_model(
        props_fn, h_excess_fn, width=width, height=height,
        t_min=t_min, t_max=t_max, x_min=x_min, x_max=x_max,
    )
    mlp = _build_trained_mlp(card_id, hidden_dim=hidden_dim) if train_mlp else make_zero_residual_mlp(hidden_dim=hidden_dim)

    E_Pa = e0_gpa * 1e9
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu0))
    G_Pa = E_Pa / (2.0 * (1.0 + nu0))
    tait_B = max(0.5e9, K_Pa / 4.0)

    card: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "id": card_id,
        "name": name,
        "symbol": symbol,
        "kind": "solid",
        "alloy_family": "FDM-Polymer",
        "tier": 1,
        "color": color,
        "provenance": {
            "baker_version": "1.2.0",
            "generator": "baker/card_pack.py --generate-all-diverse",
            "tdb_source": f"FDM additive-manufacturing thermomechanical literature calibration ({symbol})",
            "umlip_model": "fp16_qat_anisotropic_fdm_mlp",
            "notebook": "baker/card_pack.py",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": x_ref,
            "composition_unit": x_unit,
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 2.0,
            "eps_dot_max_s": 1.0e4,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": x_ref,
            "rho0_kg_m3": rho0,
            "E_Pa": round(E_Pa, 1),
            "nu": nu0,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": cp_293,
            "k_W_mK": k_wmK,
            "alpha_th_1_K": alpha_1_K,
            "T_g_K": t_g,
            "T_solidus_K": t_sol,
            "T_liquidus_K": t_liq,
            "L_fusion_J_kg": l_fusion,
        },
        "thermal": {
            "conductivity_W_mK": k_wmK,
            "specific_heat_J_kgK": cp_293,
            "expansion_1_K": alpha_1_K,
            "glass_transition_K": t_g,
            "melting_point_K": t_m,
            "latent_heat_fusion_J_kg": l_fusion,
        },
        "elasticity_eos": {
            "model": "hencky_viscoelastic_tait",
            "tait_B_Pa": round(tait_B, 1),
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": round(rho0 * 0.86, 1),
            "eta_liq_Pa_s": 120.0,
        },
        "anisotropy": {
            "axis_semantics": "fdm_build_normal_Z",
            "mlp_input_index": 14,
            "sigma_XY_Pa": round(sigma_xy_mpa * 1e6, 1),
            "sigma_Z_Pa": round(sigma_z_mpa * 1e6, 1),
            "z_to_xy_strength_ratio": round(z_ratio, 4),
            "Gc_XY_J_m2": gc_xy,
            "Gc_Z_J_m2": gc_z,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "fdm_anisotropic_j2_amlp",
            "yield_strength_Pa": round(sigma_xy_mpa * 1e6, 1),
            "yield_XY_Pa": round(sigma_xy_mpa * 1e6, 1),
            "yield_Z_Pa": round(sigma_z_mpa * 1e6, 1),
            "hardening_H_Pa": round(hardening_mpa * 1e6, 1),
            "ultimate_strength_Pa": round((sigma_xy_mpa * 1.07) * 1e6, 1),
            "elongation_at_break": elongation,
            "taylor_quinney_chi": 0.65,
        },
        "phase_kinetics": {
            "T_g_K": t_g,
            "T_m_K": t_m,
            "bain_eigenstrain_vol_frac": 0.0,
            "K_TRIP_1_Pa": 0.0,
            "phase_slot_map": {
                "f_liq": "molten_polymer",
                "f_aust_eq": "rubbery_above_Tg",
                "f_ferr_pearl_eq": "glassy_solid",
                "f_cem_intermet_eq": "cf_reinforcement_and_crystalline" if x_is_cf else "semi_crystalline_lamellae",
            },
        },
        "fracture_acoustics": {
            "Gc_J_m2": gc_z,
            "Gc_XY_J_m2": gc_xy,
            "Gc_Z_J_m2": gc_z,
            "jc_damage": {"D1": 0.02, "D2": 0.25, "D3": -1.8, "D4": 0.01, "D5": 0.8},
            "internal_friction_Q_inv_solid": q_inv,
        },
    }

    vref: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "card_id": card_id,
        "reference_composition_wt_pct": x_ref,
        "gates": {
            "thermodynamics_sanity": {
                "T_g_K": t_g,
                "T_m_K": t_m,
                "T_tol_K": 5.0,
                "L_fusion_J_kg": l_fusion,
                "c_p_293K_J_kgK": cp_293,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.02,
            },
            "elastic_waves_3d": _elastic_wave_gate(card["reference_state"]),
            "anisotropic_fdm_layer_3d": {
                "sigma_XY_Pa": round(sigma_xy_mpa * 1e6, 1),
                "sigma_Z_Pa": round(sigma_z_mpa * 1e6, 1),
                "z_to_xy_ratio": round(z_ratio, 4),
                "Gc_XY_J_m2": gc_xy,
                "Gc_Z_J_m2": gc_z,
                "T_g_softening_K": t_g,
                "rel_tol": 0.12,
            },
        },
    }
    return card, lut, mlp, vref


def _make_wood_card(
    *,
    card_id: str,
    name: str,
    symbol: str,
    color: List[float],
    rho0: float,
    e_l_gpa: float,
    e_r_gpa: float,
    e_t_gpa: float,
    nu0: float,
    k_wmK: float,
    alpha_l_1_K: float,
    cp_293: float,
    t_char: float,
    y_backbone_mpa: float,
    sigma_par_mpa: float,
    sigma_perp_mpa: float,
    gc_par: float,
    gc_perp: float,
    q_inv: float,
    width: int = 256,
    height: int = 16,
    hidden_dim: int = 16,
    train_mlp: bool = True,
) -> Tuple[Dict[str, Any], ThermoLut, KineticsMlp, Dict[str, Any]]:
    t_min, t_max = 200.0, 900.0
    x_min, x_max, x_ref = 0.0, 30.0, 12.0  # wt% moisture content (MC)

    def h_excess_fn(T: float, mc_pct: float = x_ref) -> float:
        dT = T - T_REF_K
        # Moisture raises heat capacity linearly (FPL Wood Handbook): exact cp_293 at 12% MC
        cp_mc = cp_293 + 22.0 * (mc_pct - x_ref)
        h_sens = cp_mc * dT + 0.55 * dT * dT
        # Endothermic bound-water desorption near 373 K (~2250 kJ/kg * moisture fraction)
        h_evap = 22500.0 * max(0.0, mc_pct) * _smoothstep(365.0, 425.0, T)
        # Endothermic pyrolysis/charring enthalpy ramp across T_char
        h_pyro = 160000.0 * _smoothstep(t_char - 35.0, t_char + 45.0, T)
        return h_sens + h_evap + h_pyro

    def props_fn(T: float, mc_pct: float = x_ref) -> Dict[str, float]:
        mc = max(0.0, min(30.0, mc_pct))
        w_dry = _smoothstep(365.0, 440.0, T)
        w_char = _smoothstep(t_char - 32.0, t_char + 36.0, T)

        # Wood chars rather than melts: f_liq = 0 identically across [200, 900 K]
        f_liq = 0.0
        f_intact = (1.0 - w_dry) * (1.0 - w_char)
        f_dehyd = w_dry * (1.0 - w_char)
        f_char = w_char
        tot = f_intact + f_dehyd + f_char
        f_intact, f_dehyd, f_char = f_intact / tot, f_dehyd / tot, f_char / tot

        h_exc = h_excess_fn(T, mc)
        # Density increases with moisture content and drops ~45% on pyrolysis to char
        rho_293 = rho0 * (1.0 + 0.0055 * (mc - x_ref))
        rho = max(rho0 * 0.35, rho_293 * (1.0 - 0.06 * (mc / 30.0) * w_dry) * (1.0 - 0.45 * w_char))

        # Longitudinal modulus E_L: exact e_l_gpa at (293.15 K, 12% MC)
        e_mc = e_l_gpa * max(0.72, 1.0 - 0.011 * (mc - x_ref))
        t_soft = max(0.0, (T - T_REF_K) / max(50.0, t_char - T_REF_K))
        e_gpa = max(0.35, e_mc * (1.0 - 0.25 * min(1.0, t_soft)) * (1.0 - 0.85 * w_char))

        nu = min(0.42, nu0 * (1.0 - 0.20 * w_char))
        alpha_1e5 = (alpha_l_1_K * 1e5) * (1.0 + 0.35 * w_char)
        k_val = max(0.06, k_wmK * (1.0 + 0.010 * (mc - x_ref)) * (1.0 - 0.30 * w_char))
        dg = max(-4.0, min(6.0, 4.5 * ((T - t_char) / 180.0)))
        return {
            "h_excess_J_kg": h_exc,
            "f_liq": f_liq,
            "rho_kg_m3": rho,
            "E_GPa": e_gpa,
            "nu": nu,
            "alpha_1e5_K": alpha_1e5,
            "k_W_mK": k_val,
            "f_aust_eq": f_dehyd,
            "f_ferr_pearl_eq": f_intact,
            "f_cem_intermet_eq": f_char,
            "dG_driving_kJ_mol": dg,
        }

    lut = _build_lut_from_model(
        props_fn, h_excess_fn, width=width, height=height,
        t_min=t_min, t_max=t_max, x_min=x_min, x_max=x_max,
    )
    mlp = _build_trained_mlp(card_id, hidden_dim=hidden_dim) if train_mlp else make_zero_residual_mlp(hidden_dim=hidden_dim)

    E_Pa = e_l_gpa * 1e9
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu0))
    G_Pa = E_Pa / (2.0 * (1.0 + nu0))
    perp_ratio = sigma_perp_mpa / sigma_par_mpa

    card: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "id": card_id,
        "name": name,
        "symbol": symbol,
        "kind": "solid",
        "alloy_family": "Orthotropic-Wood",
        "tier": 1,
        "color": color,
        "provenance": {
            "baker_version": "1.2.0",
            "generator": "baker/card_pack.py --generate-all-diverse",
            "tdb_source": f"USDA Forest Products Laboratory Wood Handbook (12% MC) calibration ({symbol})",
            "umlip_model": "fp16_qat_orthotropic_wood_mlp",
            "notebook": "baker/card_pack.py",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": x_ref,
            "composition_unit": "wt_pct_moisture",
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 0.5,
            "eps_dot_max_s": 1.0e4,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": x_ref,
            "rho0_kg_m3": rho0,
            "E_Pa": round(E_Pa, 1),
            "nu": nu0,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": cp_293,
            "k_W_mK": k_wmK,
            "alpha_th_1_K": alpha_l_1_K,
            "T_char_K": t_char,
            "T_solidus_K": t_char,
            "T_liquidus_K": t_char + 80.0,
            "L_fusion_J_kg": 0.0,
        },
        "thermal": {
            "conductivity_W_mK": k_wmK,
            "specific_heat_J_kgK": cp_293,
            "expansion_1_K": alpha_l_1_K,
            "melting_point_K": t_char,
            "latent_heat_fusion_J_kg": 0.0,
        },
        "combustion": {
            "ignition_temp_K": t_char,
            "heat_of_combustion_J_kg": 1.75e7,
            "burn_timescale_s": 1200.0,
            "glow_cap_K": 1050.0,
            "ash_mass_fraction": 0.02,
        },
        "elasticity_eos": {
            "model": "hencky_orthotropic_wood",
            "E_L_GPa": e_l_gpa,
            "E_R_GPa": e_r_gpa,
            "E_T_GPa": e_t_gpa,
            "tait_B_Pa": round(K_Pa / 4.0, 1),
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": round(rho0 * 0.55, 1),
            "eta_liq_Pa_s": 10.0,
        },
        "anisotropy": {
            "axis_semantics": "wood_grain_longitudinal_L",
            "mlp_input_index": 14,
            "sigma_parallel_Pa": round(sigma_par_mpa * 1e6, 1),
            "sigma_perp_Pa": round(sigma_perp_mpa * 1e6, 1),
            "perp_to_parallel_ratio": round(perp_ratio, 4),
            "Gc_parallel_J_m2": gc_par,
            "Gc_perp_J_m2": gc_perp,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "orthotropic_hankinson_amlp",
            "yield_strength_Pa": round(y_backbone_mpa * 1e6, 1),
            "yield_parallel_Pa": round(sigma_par_mpa * 1e6, 1),
            "yield_perp_Pa": round(sigma_perp_mpa * 1e6, 1),
            "hardening_H_Pa": round(y_backbone_mpa * 2.0e6, 1),
            "ultimate_strength_Pa": round(sigma_par_mpa * 1e6, 1),
            "elongation_at_break": 0.018,
            "taylor_quinney_chi": 0.30,
        },
        "phase_kinetics": {
            "T_char_K": t_char,
            "bain_eigenstrain_vol_frac": 0.0,
            "K_TRIP_1_Pa": 0.0,
            "phase_slot_map": {
                "f_liq": "none_nonmelting",
                "f_aust_eq": "dehydrated_softened_wood",
                "f_ferr_pearl_eq": "intact_lignocellulose",
                "f_cem_intermet_eq": "pyrolyzed_char",
            },
        },
        "fracture_acoustics": {
            "Gc_J_m2": gc_perp,
            "Gc_perp_cleavage_J_m2": gc_perp,
            "Gc_parallel_fiber_J_m2": gc_par,
            "jc_damage": {"D1": 0.008, "D2": 0.12, "D3": -2.4, "D4": 0.005, "D5": 0.4},
            "internal_friction_Q_inv_solid": q_inv,
        },
    }

    vref: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "card_id": card_id,
        "reference_composition_wt_pct": x_ref,
        "gates": {
            "thermodynamics_sanity": {
                "T_char_K": t_char,
                "T_tol_K": 10.0,
                "c_p_293K_J_kgK": cp_293,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.02,
            },
            "elastic_waves_3d": _elastic_wave_gate(card["reference_state"]),
            "orthotropic_wood_grain_3d": {
                "sigma_parallel_Pa": round(sigma_par_mpa * 1e6, 1),
                "sigma_perp_Pa": round(sigma_perp_mpa * 1e6, 1),
                "perp_to_parallel_ratio": round(perp_ratio, 4),
                "Q_inv": q_inv,
                "Gc_perp_J_m2": gc_perp,
                "Gc_parallel_J_m2": gc_par,
                "rel_tol": 0.15,
            },
        },
    }
    return card, lut, mlp, vref


def generate_pla_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="pla_fdm",
        name="FDM 3D-Printed PLA (Polylactic Acid, Z-Layer Anisotropic)",
        symbol="PLA-FDM",
        color=[0.90, 0.32, 0.22],
        rho0=1240.0, e0_gpa=3.5, nu0=0.36, t_g=333.0, t_m=448.0,
        alpha_1_K=6.8e-5, k_wmK=0.13, cp_293=1800.0, l_fusion=45000.0,
        sigma_xy_mpa=58.0, sigma_z_mpa=28.0, gc_xy=2400.0, gc_z=350.0,
        elongation=0.045, hardening_mpa=120.0, q_inv=1.8e-2,
        t_max=600.0, x_min=0.0, x_max=1.0, x_ref=0.15, x_unit="crystallinity_index",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_petg_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="petg_fdm",
        name="FDM 3D-Printed PETG (Glycol-Modified PET, Ductile Z-Fusion)",
        symbol="PETG-FDM",
        color=[0.20, 0.62, 0.86],
        rho0=1270.0, e0_gpa=2.1, nu0=0.38, t_g=353.0, t_m=503.0,
        alpha_1_K=6.0e-5, k_wmK=0.20, cp_293=1300.0, l_fusion=40000.0,
        sigma_xy_mpa=50.0, sigma_z_mpa=34.0, gc_xy=4200.0, gc_z=1600.0,
        elongation=0.14, hardening_mpa=180.0, q_inv=2.2e-2,
        t_max=650.0, x_min=0.0, x_max=1.0, x_ref=0.50, x_unit="layer_fusion_index",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_abs_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="abs_fdm",
        name="FDM 3D-Printed ABS (High-CTE Thermal-Warp Polymer)",
        symbol="ABS-FDM",
        color=[0.88, 0.78, 0.24],
        rho0=1040.0, e0_gpa=2.3, nu0=0.35, t_g=378.0, t_m=503.0,
        alpha_1_K=9.0e-5, k_wmK=0.17, cp_293=1400.0, l_fusion=35000.0,
        sigma_xy_mpa=44.0, sigma_z_mpa=24.0, gc_xy=3600.0, gc_z=720.0,
        elongation=0.08, hardening_mpa=140.0, q_inv=2.5e-2,
        t_max=650.0, x_min=0.0, x_max=1.0, x_ref=0.50, x_unit="layer_fusion_index",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_pa_cf_fdm(out_dir: Path, width: int = 256, height: int = 16, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="pa_cf_fdm",
        name="FDM Carbon-Fiber Nylon PA12-CF (15 wt% Chopped CF)",
        symbol="PA12-CF",
        color=[0.18, 0.20, 0.22],
        rho0=1200.0, e0_gpa=7.5, nu0=0.34, t_g=343.0, t_m=463.0,
        alpha_1_K=3.2e-5, k_wmK=0.45, cp_293=1550.0, l_fusion=65000.0,
        sigma_xy_mpa=95.0, sigma_z_mpa=35.0, gc_xy=5200.0, gc_z=480.0,
        elongation=0.035, hardening_mpa=320.0, q_inv=1.2e-2,
        t_max=620.0, x_min=0.0, x_max=25.0, x_ref=15.0, x_unit="wt_pct_CF",
        x_is_cf=True, width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_pla_white_tio2_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 24, train_mlp: bool = False) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="pla_white_tio2_fdm",
        name="FDM PLA White (4 wt% TiO2 Rutile Pigment, Solar-Reflective)",
        symbol="PLA-W",
        color=[0.95, 0.96, 0.97],
        rho0=1290.0, e0_gpa=3.82, nu0=0.35, t_g=334.0, t_m=448.0,
        alpha_1_K=6.3e-5, k_wmK=0.145, cp_293=1740.0, l_fusion=44000.0,
        sigma_xy_mpa=55.5, sigma_z_mpa=27.8, gc_xy=1950.0, gc_z=310.0,
        elongation=0.038, hardening_mpa=130.0, q_inv=1.7e-2,
        t_max=600.0, x_min=0.0, x_max=1.0, x_ref=0.0, x_unit="relative_humidity_frac",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_pla_matte_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 24, train_mlp: bool = False) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="pla_matte_fdm",
        name="FDM PLA Matte (12 wt% CaCO3 Calcite Mineral Filler)",
        symbol="PLA-M",
        color=[0.66, 0.62, 0.56],
        rho0=1340.0, e0_gpa=3.95, nu0=0.34, t_g=333.0, t_m=446.0,
        alpha_1_K=5.9e-5, k_wmK=0.16, cp_293=1650.0, l_fusion=41000.0,
        sigma_xy_mpa=46.0, sigma_z_mpa=18.4, gc_xy=1480.0, gc_z=210.0,
        elongation=0.028, hardening_mpa=110.0, q_inv=2.1e-2,
        t_max=600.0, x_min=0.0, x_max=1.0, x_ref=0.0, x_unit="relative_humidity_frac",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_pla_silk_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 32, train_mlp: bool = False) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="pla_silk_fdm",
        name="FDM PLA Silk (Elastomer Core-Shell Gloss Blend, Low Z-Weld)",
        symbol="PLA-S",
        color=[0.84, 0.72, 0.42],
        rho0=1220.0, e0_gpa=3.05, nu0=0.37, t_g=330.0, t_m=445.0,
        alpha_1_K=7.4e-5, k_wmK=0.125, cp_293=1820.0, l_fusion=42000.0,
        sigma_xy_mpa=48.0, sigma_z_mpa=17.4, gc_xy=1750.0, gc_z=195.0,
        elongation=0.055, hardening_mpa=95.0, q_inv=2.4e-2,
        t_max=600.0, x_min=0.0, x_max=1.0, x_ref=0.0, x_unit="relative_humidity_frac",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_pla_black_cb_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 32, train_mlp: bool = False) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="pla_black_cb_fdm",
        name="FDM PLA Jet Black (2 wt% Carbon Black, High Solar Absorption)",
        symbol="PLA-B",
        color=[0.12, 0.13, 0.15],
        rho0=1255.0, e0_gpa=3.70, nu0=0.35, t_g=334.5, t_m=449.0,
        alpha_1_K=6.5e-5, k_wmK=0.15, cp_293=1780.0, l_fusion=45000.0,
        sigma_xy_mpa=57.0, sigma_z_mpa=29.6, gc_xy=2150.0, gc_z=345.0,
        elongation=0.042, hardening_mpa=125.0, q_inv=1.7e-2,
        t_max=600.0, x_min=0.0, x_max=1.0, x_ref=0.0, x_unit="relative_humidity_frac",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_asa_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 24, train_mlp: bool = False) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="asa_fdm",
        name="FDM ASA (UV-Stable Outdoor Acrylonitrile-Styrene-Acrylate)",
        symbol="ASA-FDM",
        color=[0.90, 0.91, 0.93],
        rho0=1070.0, e0_gpa=2.20, nu0=0.36, t_g=373.0, t_m=505.0,
        alpha_1_K=8.4e-5, k_wmK=0.18, cp_293=1420.0, l_fusion=36000.0,
        sigma_xy_mpa=45.0, sigma_z_mpa=27.0, gc_xy=3400.0, gc_z=780.0,
        elongation=0.09, hardening_mpa=135.0, q_inv=2.4e-2,
        t_max=650.0, x_min=0.0, x_max=1.0, x_ref=0.0, x_unit="relative_humidity_frac",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_pa12_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 32, train_mlp: bool = False) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="pa12_fdm",
        name="FDM PA12 Nylon Unfilled (Hygroscopic Polyamide-12)",
        symbol="PA12",
        color=[0.84, 0.82, 0.76],
        rho0=1020.0, e0_gpa=1.85, nu0=0.38, t_g=321.0, t_m=451.0,
        alpha_1_K=10.0e-5, k_wmK=0.24, cp_293=1700.0, l_fusion=62000.0,
        sigma_xy_mpa=52.0, sigma_z_mpa=33.8, gc_xy=6800.0, gc_z=2600.0,
        elongation=0.22, hardening_mpa=160.0, q_inv=2.8e-2,
        t_max=620.0, x_min=0.0, x_max=1.0, x_ref=0.0, x_unit="relative_humidity_frac",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_pc_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 32, train_mlp: bool = False) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="pc_fdm",
        name="FDM Polycarbonate PC (High-Tg 147C Engineering Thermoplastic)",
        symbol="PC-FDM",
        color=[0.78, 0.87, 0.94],
        rho0=1200.0, e0_gpa=2.40, nu0=0.37, t_g=420.0, t_m=540.0,
        alpha_1_K=6.6e-5, k_wmK=0.20, cp_293=1250.0, l_fusion=48000.0,
        sigma_xy_mpa=65.0, sigma_z_mpa=36.4, gc_xy=5800.0, gc_z=1350.0,
        elongation=0.11, hardening_mpa=190.0, q_inv=1.6e-2,
        t_max=680.0, x_min=0.0, x_max=1.0, x_ref=0.0, x_unit="relative_humidity_frac",
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_tpu_95a_fdm(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 24, train_mlp: bool = False) -> None:
    card, lut, mlp, vref = _make_fdm_polymer_card(
        card_id="tpu_95a_fdm",
        name="FDM TPU 95A (Flexible Elastomer, Strong Z-Weld)",
        symbol="TPU-95A",
        color=[0.20, 0.22, 0.26],
        rho0=1210.0, e0_gpa=0.085, nu0=0.46, t_g=245.0, t_m=465.0,
        alpha_1_K=14.0e-5, k_wmK=0.19, cp_293=1600.0, l_fusion=32000.0,
        sigma_xy_mpa=38.0, sigma_z_mpa=32.3, gc_xy=14000.0, gc_z=9800.0,
        elongation=0.45, hardening_mpa=25.0, q_inv=6.5e-2,
        t_max=600.0, x_min=0.0, x_max=1.0, x_ref=0.0, x_unit="relative_humidity_frac",
        is_elastomer=True, width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_polymer_suite(
    out_root: Path,
    width: int = 256,
    train_mlp: bool = False,
) -> Dict[str, Path]:
    """Generate the 8 extended 3D-printing polymer derivative cards (v1.2.0)."""
    targets = {
        "pla_white_tio2_fdm": lambda d: generate_pla_white_tio2_fdm(d, width=width, train_mlp=train_mlp),
        "pla_matte_fdm":      lambda d: generate_pla_matte_fdm(d, width=width, train_mlp=train_mlp),
        "pla_silk_fdm":       lambda d: generate_pla_silk_fdm(d, width=width, train_mlp=train_mlp),
        "pla_black_cb_fdm":   lambda d: generate_pla_black_cb_fdm(d, width=width, train_mlp=train_mlp),
        "asa_fdm":            lambda d: generate_asa_fdm(d, width=width, train_mlp=train_mlp),
        "pa12_fdm":           lambda d: generate_pa12_fdm(d, width=width, train_mlp=train_mlp),
        "pc_fdm":             lambda d: generate_pc_fdm(d, width=width, train_mlp=train_mlp),
        "tpu_95a_fdm":        lambda d: generate_tpu_95a_fdm(d, width=width, train_mlp=train_mlp),
    }
    created: Dict[str, Path] = {}
    for card_id, fn in targets.items():
        card_dir = out_root / card_id
        fn(card_dir)
        created[card_id] = card_dir
    return created


def generate_oak_wood(out_dir: Path, width: int = 256, height: int = 16, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    card, lut, mlp, vref = _make_wood_card(
        card_id="oak_wood",
        name="European White Oak (Quercus robur, 12% MC Orthotropic Timber)",
        symbol="Oak",
        color=[0.58, 0.42, 0.26],
        rho0=720.0, e_l_gpa=12.5, e_r_gpa=1.85, e_t_gpa=0.95, nu0=0.35,
        k_wmK=0.17, alpha_l_1_K=5.0e-6, cp_293=1760.0, t_char=573.0,
        y_backbone_mpa=24.0, sigma_par_mpa=95.0, sigma_perp_mpa=6.0,
        gc_par=8500.0, gc_perp=380.0, q_inv=8.0e-3,
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_spruce_wood(out_dir: Path, width: int = 256, height: int = 16, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    card, lut, mlp, vref = _make_wood_card(
        card_id="spruce_wood",
        name="Norway/Sitka Spruce (Picea abies, Acoustic Soundboard & Timber)",
        symbol="Spruce",
        color=[0.84, 0.72, 0.52],
        rho0=450.0, e_l_gpa=11.0, e_r_gpa=0.86, e_t_gpa=0.48, nu0=0.37,
        k_wmK=0.12, alpha_l_1_K=4.0e-6, cp_293=1720.0, t_char=563.0,
        y_backbone_mpa=18.75, sigma_par_mpa=75.0, sigma_perp_mpa=3.5,
        gc_par=6200.0, gc_perp=180.0, q_inv=4.0e-3,
        width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def _make_ceramic_card(
    *,
    card_id: str,
    name: str,
    symbol: str,
    color: List[float],
    rho0: float,
    e0_gpa: float,
    nu0: float,
    alpha_1_K: float,
    k_wmK: float,
    cp_293: float,
    t_fire: float,
    l_fusion: float,
    porosity_ref: float,
    por_min: float,
    por_max: float,
    sigma_f_mpa: float,
    gc_j_m2: float,
    q_inv: float,
    elongation: float,
    t_max: float,
    height: int = 8,
    width: int = 256,
    hidden_dim: int = 16,
    train_mlp: bool = True,
) -> Tuple[Dict[str, Any], ThermoLut, KineticsMlp, Dict[str, Any]]:
    t_min = 200.0
    t_sol = t_fire
    t_liq = t_fire + 160.0

    def h_excess_fn(T: float, por_pct: float = porosity_ref) -> float:
        del por_pct
        dT = T - T_REF_K
        h_solid = cp_293 * dT + 0.14 * dT * dT
        f_liq = _smoothstep(t_sol, t_liq, T)
        return h_solid + l_fusion * f_liq + 80.0 * max(0.0, T - t_sol) * f_liq

    def props_fn(T: float, por_pct: float = porosity_ref) -> Dict[str, float]:
        por = max(0.0, min(20.0, por_pct))
        f_liq = _smoothstep(t_sol, t_liq, T)
        f_solid = 1.0 - f_liq
        w_soft = _smoothstep(t_fire - 320.0, t_fire, T)

        f_mull = min(0.35, 0.24 + 0.008 * por)
        avail = 1.0 - f_mull
        f_aust = f_solid * avail * w_soft
        f_fp = f_solid * avail * (1.0 - w_soft)
        f_cem = f_solid * f_mull
        tot = f_liq + f_aust + f_fp + f_cem
        f_liq, f_aust, f_fp, f_cem = f_liq / tot, f_aust / tot, f_fp / tot, f_cem / tot

        h_exc = h_excess_fn(T, por)
        dT = T - T_REF_K
        # Porosity reduces density, modulus (Phani-Niyogi), and thermal conductivity (Maxwell-Eucken)
        por_delta = (por - porosity_ref) * 0.01
        rho_293 = rho0 * max(0.75, 1.0 - por_delta)
        rho_solid = rho_293 / (1.0 + 3.0 * alpha_1_K * dT)
        rho_liq = max(rho_293 * 0.78, rho_293 * 0.90 - 0.15 * max(0.0, T - t_sol))
        rho = f_solid * rho_solid + f_liq * rho_liq

        e_293 = e0_gpa * max(0.50, (1.0 - por_delta) ** 2.1)
        t_norm = max(0.0, (T - T_REF_K) / max(100.0, t_sol - T_REF_K))
        e_solid = max(8.0, e_293 * (1.0 - 0.35 * (t_norm ** 2.2)))
        e_gpa = e_solid * (f_solid ** 1.5)

        nu_solid = min(0.38, nu0 + 0.10 * w_soft)
        nu = f_solid * nu_solid + f_liq * 0.495

        alpha_1e5 = (alpha_1_K * 1e5) * (1.0 + 0.20 * w_soft)
        k_293 = k_wmK * max(0.55, 1.0 - 1.5 * por_delta)
        k_solid = max(0.4, k_293 * (1.0 + 0.00025 * max(0.0, dT)))
        k_val = f_solid * k_solid + f_liq * (k_solid * 0.85)
        dg = max(-4.0, min(5.0, 3.0 * ((t_fire - T) / 600.0))) * f_solid
        return {
            "h_excess_J_kg": h_exc,
            "f_liq": f_liq,
            "rho_kg_m3": rho,
            "E_GPa": e_gpa,
            "nu": nu,
            "alpha_1e5_K": alpha_1e5,
            "k_W_mK": k_val,
            "f_aust_eq": f_aust,
            "f_ferr_pearl_eq": f_fp,
            "f_cem_intermet_eq": f_cem,
            "dG_driving_kJ_mol": dg,
        }

    lut = _build_lut_from_model(
        props_fn, h_excess_fn, width=width, height=height,
        t_min=t_min, t_max=t_max, x_min=por_min, x_max=por_max,
    )
    mlp = _build_trained_mlp(card_id, hidden_dim=hidden_dim) if train_mlp else make_zero_residual_mlp(hidden_dim=hidden_dim)

    E_Pa = e0_gpa * 1e9
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu0))
    G_Pa = E_Pa / (2.0 * (1.0 + nu0))

    card: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "id": card_id,
        "name": name,
        "symbol": symbol,
        "kind": "solid",
        "alloy_family": "Silicate-Ceramic",
        "tier": 1,
        "color": color,
        "provenance": {
            "baker_version": "1.2.0",
            "generator": "baker/card_pack.py --generate-all-diverse",
            "tdb_source": f"Silicate ceramic thermophysical & acoustic calibration ({symbol})",
            "umlip_model": "fp16_qat_brittle_ceramic_mlp",
            "notebook": "baker/card_pack.py",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": porosity_ref,
            "composition_unit": "vol_pct_porosity",
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 20.0,
            "eps_dot_max_s": 1.0e5,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": porosity_ref,
            "rho0_kg_m3": rho0,
            "E_Pa": round(E_Pa, 1),
            "nu": nu0,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": cp_293,
            "k_W_mK": k_wmK,
            "alpha_th_1_K": alpha_1_K,
            "porosity_pct": porosity_ref,
            "T_fire_K": t_fire,
            "T_solidus_K": t_sol,
            "T_liquidus_K": t_liq,
            "L_fusion_J_kg": l_fusion,
        },
        "thermal": {
            "conductivity_W_mK": k_wmK,
            "specific_heat_J_kgK": cp_293,
            "expansion_1_K": alpha_1_K,
            "firing_temp_K": t_fire,
            "melting_point_K": t_fire,
            "latent_heat_fusion_J_kg": l_fusion,
        },
        "elasticity_eos": {
            "model": "hencky_brittle_ceramic_tait",
            "tait_B_Pa": round(K_Pa / 4.0, 1),
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": round(rho0 * 0.90, 1),
            "eta_liq_Pa_s": 500.0,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "brittle_mohr_griffith_amlp",
            "yield_strength_Pa": round(sigma_f_mpa * 1e6, 1),
            "flexural_cleavage_Pa": round(sigma_f_mpa * 1e6, 1),
            "hardening_H_Pa": 0.0,
            "ultimate_strength_Pa": round(sigma_f_mpa * 1e6, 1),
            "elongation_at_break": elongation,
            "taylor_quinney_chi": 0.15,
        },
        "phase_kinetics": {
            "T_fire_K": t_fire,
            "porosity_pct_ref": porosity_ref,
            "bain_eigenstrain_vol_frac": 0.0,
            "K_TRIP_1_Pa": 0.0,
            "phase_slot_map": {
                "f_liq": "molten_silicate",
                "f_aust_eq": "softened_glassy_matrix",
                "f_ferr_pearl_eq": "vitrified_ceramic_body",
                "f_cem_intermet_eq": "mullite_quartz_and_pores",
            },
        },
        "fracture_acoustics": {
            "Gc_J_m2": gc_j_m2,
            "jc_damage": {"D1": 0.001, "D2": 0.02, "D3": -3.0, "D4": 0.0, "D5": 0.2},
            "cleavage_gamma_s_J_m2": round(gc_j_m2 * 0.08, 2),
            "internal_friction_Q_inv_solid": q_inv,
        },
    }

    vref: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "card_id": card_id,
        "reference_composition_wt_pct": porosity_ref,
        "gates": {
            "thermodynamics_sanity": {
                "T_fire_K": t_fire,
                "T_tol_K": 10.0,
                "c_p_293K_J_kgK": cp_293,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.02,
            },
            "elastic_waves_3d": _elastic_wave_gate(card["reference_state"]),
            "brittle_ceramic_acoustics_3d": {
                "porosity_pct": porosity_ref,
                "flexural_sigma_f_Pa": round(sigma_f_mpa * 1e6, 1),
                "Gc_J_m2": gc_j_m2,
                "Q_inv": q_inv,
                "rel_tol": 0.10,
            },
        },
    }
    return card, lut, mlp, vref


def generate_porcelain_industrial(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    card, lut, mlp, vref = _make_ceramic_card(
        card_id="porcelain_industrial",
        name="Industrial Vitrified Porcelain (<0.5% Porosity, Bright Ring)",
        symbol="Porcelain",
        color=[0.95, 0.96, 0.97],
        rho0=2400.0, e0_gpa=70.0, nu0=0.22, alpha_1_K=5.5e-6, k_wmK=1.5,
        cp_293=840.0, t_fire=1573.0, l_fusion=280000.0,
        porosity_ref=0.3, por_min=0.0, por_max=2.0,
        sigma_f_mpa=75.0, gc_j_m2=22.0, q_inv=8.0e-4, elongation=0.0012,
        t_max=2000.0, width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_stoneware_handmade(out_dir: Path, width: int = 256, height: int = 16, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    card, lut, mlp, vref = _make_ceramic_card(
        card_id="stoneware_handmade",
        name="Handmade Wheel-Thrown Stoneware (~5% Porosity, Warm Ring)",
        symbol="Stoneware",
        color=[0.66, 0.54, 0.44],
        rho0=2220.0, e0_gpa=52.0, nu0=0.23, alpha_1_K=6.2e-6, k_wmK=1.1,
        cp_293=880.0, t_fire=1493.0, l_fusion=250000.0,
        porosity_ref=5.0, por_min=1.0, por_max=12.0,
        sigma_f_mpa=42.0, gc_j_m2=16.0, q_inv=2.2e-3, elongation=0.0009,
        t_max=1950.0, width=width, height=height, hidden_dim=hidden_dim, train_mlp=train_mlp,
    )
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_soda_lime_glass(out_dir: Path, width: int = 256, height: int = 8, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    """Generate ABI v1 Soda-Lime Silicate Glass card (T_g=845 K, T_soft=1000 K, G_c=8 J/m^2)."""
    t_min, t_max = 200.0, 1650.0
    t_g, t_soft, t_liq = 845.0, 1000.0, 1350.0
    rho0, e0_gpa, nu0, alpha_1_K, k_wmK, cp_293 = 2500.0, 70.0, 0.22, 8.5e-6, 1.0, 840.0
    l_soft = 140000.0
    x_min, x_max, x_ref = 0.0, 1.0, 0.20

    def h_excess_fn(T: float, x_val: float = x_ref) -> float:
        del x_val
        dT = T - T_REF_K
        h_vit = cp_293 * dT + 0.16 * dT * dT
        h_tg_extra = 240.0 * max(0.0, T - t_g) * _smoothstep(t_g - 20.0, t_g + 40.0, T)
        f_liq = _smoothstep(t_soft, t_liq, T)
        return h_vit + h_tg_extra + l_soft * f_liq

    def props_fn(T: float, x_val: float = x_ref) -> Dict[str, float]:
        f_liq = _smoothstep(t_soft, t_liq, T)
        f_solid = 1.0 - f_liq
        w_tg = _smoothstep(t_g - 20.0, t_soft, T)
        f_surf = 0.05 * max(0.0, min(1.0, x_val)) * (1.0 - w_tg)
        avail = 1.0 - f_surf
        f_aust = f_solid * avail * w_tg
        f_fp = f_solid * avail * (1.0 - w_tg)
        f_cem = f_solid * f_surf
        tot = f_liq + f_aust + f_fp + f_cem
        f_liq, f_aust, f_fp, f_cem = f_liq / tot, f_aust / tot, f_fp / tot, f_cem / tot

        h_exc = h_excess_fn(T, x_val)
        dT = T - T_REF_K
        rho_solid = rho0 / (1.0 + 3.0 * alpha_1_K * dT)
        rho_liq = max(2150.0, 2360.0 - 0.14 * max(0.0, T - t_soft))
        rho = f_solid * rho_solid + f_liq * rho_liq

        t_sub = max(0.0, min(1.0, (T - T_REF_K) / (t_g - T_REF_K)))
        e_vit = e0_gpa * (1.0 - 0.08 * t_sub)
        e_soft = 4.5
        e_solid = max(1.0, e_vit * (1.0 - w_tg) + e_soft * w_tg)
        e_gpa = e_solid * (f_solid ** 1.5)

        nu_solid = min(0.45, nu0 + 0.18 * w_tg)
        nu = f_solid * nu_solid + f_liq * 0.495
        alpha_1e5 = (alpha_1_K * 1e5) * (1.0 + 1.5 * w_tg)
        k_val = max(0.6, k_wmK + 0.00055 * max(0.0, dT))
        dg = max(-4.0, min(4.0, 3.0 * ((t_g - T) / 250.0))) * f_solid
        return {
            "h_excess_J_kg": h_exc,
            "f_liq": f_liq,
            "rho_kg_m3": rho,
            "E_GPa": e_gpa,
            "nu": nu,
            "alpha_1e5_K": alpha_1e5,
            "k_W_mK": k_val,
            "f_aust_eq": f_aust,
            "f_ferr_pearl_eq": f_fp,
            "f_cem_intermet_eq": f_cem,
            "dG_driving_kJ_mol": dg,
        }

    lut = _build_lut_from_model(
        props_fn, h_excess_fn, width=width, height=height,
        t_min=t_min, t_max=t_max, x_min=x_min, x_max=x_max,
    )
    mlp = _build_trained_mlp("soda_lime_glass", hidden_dim=hidden_dim) if train_mlp else make_zero_residual_mlp(hidden_dim=hidden_dim)

    E_Pa = e0_gpa * 1e9
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu0))
    G_Pa = E_Pa / (2.0 * (1.0 + nu0))

    card: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "id": "soda_lime_glass",
        "name": "Soda-Lime Silicate Glass (Drinking / Window Glass)",
        "symbol": "Glass",
        "kind": "solid",
        "alloy_family": "Silicate-Glass",
        "tier": 1,
        "color": [0.82, 0.93, 0.95],
        "provenance": {
            "baker_version": "1.2.0",
            "generator": "baker/card_pack.py --generate-all-diverse",
            "tdb_source": "Standard 72SiO2-14Na2O-10CaO soda-lime glass thermophysical calibration",
            "umlip_model": "fp16_qat_brittle_glass_mlp",
            "notebook": "baker/card_pack.py",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": x_ref,
            "composition_unit": "temper_index",
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 15.0,
            "eps_dot_max_s": 1.0e5,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": x_ref,
            "rho0_kg_m3": rho0,
            "E_Pa": round(E_Pa, 1),
            "nu": nu0,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": cp_293,
            "k_W_mK": k_wmK,
            "alpha_th_1_K": alpha_1_K,
            "T_g_K": t_g,
            "T_soft_K": t_soft,
            "T_solidus_K": t_soft,
            "T_liquidus_K": t_liq,
            "L_fusion_J_kg": l_soft,
        },
        "thermal": {
            "conductivity_W_mK": k_wmK,
            "specific_heat_J_kgK": cp_293,
            "expansion_1_K": alpha_1_K,
            "glass_transition_K": t_g,
            "softening_point_K": t_soft,
            "melting_point_K": t_soft,
            "latent_heat_fusion_J_kg": l_soft,
        },
        "elasticity_eos": {
            "model": "hencky_vitreous_tait",
            "tait_B_Pa": round(K_Pa / 4.0, 1),
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": 2360.0,
            "eta_liq_Pa_s": 100.0,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "brittle_griffith_vft_amlp",
            "yield_strength_Pa": 45.0e6,
            "hardening_H_Pa": 0.0,
            "ultimate_strength_Pa": 45.0e6,
            "elongation_at_break": 0.0007,
            "taylor_quinney_chi": 0.10,
        },
        "phase_kinetics": {
            "T_g_K": t_g,
            "T_soft_K": t_soft,
            "bain_eigenstrain_vol_frac": 0.0,
            "K_TRIP_1_Pa": 0.0,
            "phase_slot_map": {
                "f_liq": "molten_glass",
                "f_aust_eq": "supercooled_viscous_network",
                "f_ferr_pearl_eq": "rigid_vitreous_glass",
                "f_cem_intermet_eq": "tempered_surface_layer",
            },
        },
        "fracture_acoustics": {
            "Gc_J_m2": 8.0,
            "jc_damage": {"D1": 0.0005, "D2": 0.01, "D3": -3.2, "D4": 0.0, "D5": 0.1},
            "cleavage_gamma_s_J_m2": 3.5,
            "internal_friction_Q_inv_solid": 6.0e-4,
        },
    }

    vref: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "card_id": "soda_lime_glass",
        "reference_composition_wt_pct": x_ref,
        "gates": {
            "thermodynamics_sanity": {
                "T_g_K": t_g,
                "T_soft_K": t_soft,
                "T_tol_K": 10.0,
                "c_p_293K_J_kgK": cp_293,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.02,
            },
            "elastic_waves_3d": _elastic_wave_gate(card["reference_state"]),
            "brittle_glass_acoustics_3d": {
                "T_g_K": t_g,
                "T_soft_K": t_soft,
                "Gc_J_m2": 8.0,
                "Q_inv": 6.0e-4,
                "rel_tol": 0.10,
            },
        },
    }
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_stainless_304(out_dir: Path, width: int = 256, height: int = 16, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    """Generate ABI v1 304 Austenitic Stainless Steel card (Fe-18Cr-8Ni)."""
    t_min, t_max = 200.0, 2100.0
    t_sol, t_liq, t_m = 1673.0, 1727.0, 1700.0
    rho0, e0_gpa, nu0, alpha_1_K, k_wmK, cp_293 = 7900.0, 195.0, 0.29, 1.73e-5, 16.2, 500.0
    l_fusion = 270000.0
    x_min, x_max, x_ref = 17.0, 20.0, 18.5  # wt% Cr

    def h_excess_fn(T: float, x_cr: float = x_ref) -> float:
        del x_cr
        dT = T - T_REF_K
        h_solid = cp_293 * dT + 0.070 * dT * dT
        f_liq = _smoothstep(t_sol, t_liq, T)
        return h_solid + l_fusion * f_liq + 90.0 * max(0.0, T - t_sol) * f_liq

    def props_fn(T: float, x_cr: float = x_ref) -> Dict[str, float]:
        f_liq = _smoothstep(t_sol, t_liq, T)
        f_solid = 1.0 - f_liq
        # Equilibrium FCC austenite + small high-Cr delta-ferrite pocket near solidus
        f_delta_in_s = min(0.14, max(0.02, 0.02 + 0.015 * max(0.0, x_cr - 18.0)) + 0.06 * _smoothstep(1500.0, t_sol, T))
        f_aust = f_solid * (1.0 - f_delta_in_s)
        f_fp = 0.0
        f_cem = f_solid * f_delta_in_s
        tot = f_liq + f_aust + f_fp + f_cem
        f_liq, f_aust, f_fp, f_cem = f_liq / tot, f_aust / tot, f_fp / tot, f_cem / tot

        h_exc = h_excess_fn(T, x_cr)
        dT = T - T_REF_K
        rho_solid = rho0 / (1.0 + 3.0 * alpha_1_K * dT)
        rho_liq = max(6400.0, 6950.0 - 0.72 * max(0.0, T - t_m))
        rho = f_solid * rho_solid + f_liq * rho_liq

        t_soft = max(0.0, (T - T_REF_K) / max(100.0, t_sol - T_REF_K))
        e_solid = max(40.0, e0_gpa * (1.0 - 0.46 * (t_soft ** 1.35)))
        e_gpa = e_solid * (f_solid ** 1.5)

        nu_solid = min(0.37, nu0 + 0.06 * t_soft)
        nu = f_solid * nu_solid + f_liq * 0.495

        alpha_solid = (alpha_1_K * 1e5) + 0.00025 * max(0.0, dT)
        alpha_1e5 = f_solid * alpha_solid + f_liq * 3.5
        # Austenitic stainless k rises smoothly with T (16.2 W/mK @ 293 K -> ~30 W/mK near solidus)
        k_solid = max(12.0, k_wmK + 0.0115 * max(0.0, dT))
        k_liq = 26.0 + 0.006 * max(0.0, T - t_m)
        k_val = f_solid * k_solid + f_liq * k_liq

        dg = max(-5.0, min(4.0, 2.2 * ((450.0 - T) / 250.0))) * f_solid
        return {
            "h_excess_J_kg": h_exc,
            "f_liq": f_liq,
            "rho_kg_m3": rho,
            "E_GPa": e_gpa,
            "nu": nu,
            "alpha_1e5_K": alpha_1e5,
            "k_W_mK": k_val,
            "f_aust_eq": f_aust,
            "f_ferr_pearl_eq": f_fp,
            "f_cem_intermet_eq": f_cem,
            "dG_driving_kJ_mol": dg,
        }

    lut = _build_lut_from_model(
        props_fn, h_excess_fn, width=width, height=height,
        t_min=t_min, t_max=t_max, x_min=x_min, x_max=x_max,
    )
    mlp = _build_trained_mlp("stainless_304", hidden_dim=hidden_dim) if train_mlp else make_zero_residual_mlp(hidden_dim=hidden_dim)

    E_Pa = e0_gpa * 1e9
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu0))
    G_Pa = E_Pa / (2.0 * (1.0 + nu0))

    card: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "id": "stainless_304",
        "name": "304 Austenitic Stainless Steel (Fe-18Cr-8Ni, TRIP Work-Hardening)",
        "symbol": "SS 304",
        "kind": "solid",
        "alloy_family": "Fe-Cr-Ni",
        "tier": 1,
        "color": [0.74, 0.77, 0.80],
        "provenance": {
            "baker_version": "1.2.0",
            "generator": "baker/card_pack.py --generate-all-diverse",
            "tdb_source": "ASM Handbook AISI 304 (Fe-18Cr-8Ni) + Olson-Cohen TRIP calibration",
            "umlip_model": "fp16_qat_austenitic_trip_mlp",
            "notebook": "baker/card_pack.py",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": x_ref,
            "composition_unit": "wt_pct_Cr",
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 50.0,
            "eps_dot_max_s": 1.0e6,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_wt_pct": x_ref,
            "rho0_kg_m3": rho0,
            "E_Pa": round(E_Pa, 1),
            "nu": nu0,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": cp_293,
            "k_W_mK": k_wmK,
            "alpha_th_1_K": alpha_1_K,
            "T_solidus_K": t_sol,
            "T_liquidus_K": t_liq,
            "L_fusion_J_kg": l_fusion,
        },
        "thermal": {
            "conductivity_W_mK": k_wmK,
            "specific_heat_J_kgK": cp_293,
            "expansion_1_K": alpha_1_K,
            "melting_point_K": t_m,
            "latent_heat_fusion_J_kg": l_fusion,
        },
        "elasticity_eos": {
            "model": "hencky_vrh_tait",
            "cubic_Cij_alpha_GPa": {
                "C11": 205.0,
                "C12": 138.0,
                "C44": 126.0,
                "zener_A": 3.761,
            },
            "tait_B_Pa": 3.8e10,
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": 6950.0,
            "eta_liq_Pa_s": 5.8e-3,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "austenitic_trip_work_hardening_amlp",
            "yield_strength_Pa": 215.0e6,
            "hardening_H_Pa": 1.45e9,
            "ultimate_strength_Pa": 580.0e6,
            "elongation_at_break": 0.45,
            "taylor_quinney_chi": 0.90,
        },
        "phase_kinetics": {
            "Md30_K": 303.0,
            "T_reversion_K": 850.0,
            "bain_eigenstrain_vol_frac": 0.025,
            "K_TRIP_1_Pa": 3.8e-11,
            "phase_slot_map": {
                "f_liq": "liquid_304",
                "f_aust_eq": "fcc_austenite",
                "f_ferr_pearl_eq": "strain_induced_alpha_prime_martensite",
                "f_cem_intermet_eq": "delta_ferrite_carbides",
            },
        },
        "fracture_acoustics": {
            "Gc_J_m2": 120000.0,
            "jc_damage": {"D1": 0.69, "D2": 0.0, "D3": 0.0, "D4": 0.054, "D5": 0.0},
            "cleavage_gamma_s_J_m2": 2.30,
            "gsfe_gamma_usf_J_m2": 0.18,
            "internal_friction_Q_inv_solid": 4.0e-4,
        },
    }

    vref: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "card_id": "stainless_304",
        "reference_composition_wt_pct": x_ref,
        "gates": {
            "thermodynamics_sanity": {
                "T_melt_K": t_m,
                "T_tol_K": 10.0,
                "L_fusion_J_kg": l_fusion,
                "c_p_293K_J_kgK": cp_293,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.02,
            },
            "elastic_waves_3d": _elastic_wave_gate(card["reference_state"]),
            "austenitic_work_hardening_3d": {
                "sigma_y0_Pa": 215.0e6,
                "sigma_uts_Pa": 580.0e6,
                "Q_inv": 4.0e-4,
                "rel_tol": 0.10,
            },
        },
    }
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_nmc811_cathode(out_dir: Path, width: int = 256, height: int = 32, hidden_dim: int = 16, train_mlp: bool = True) -> None:
    """
    Generate ABI v1 Li-ion Battery Cathode card: Li_x Ni0.8 Mn0.1 Co0.1 O2 (x_Li in [0.20, 1.00]).
      - Composition axis x_alloy = x_Li (State of Charge!)
      - Anisotropic lattice-breathing eigenstrain dV/V = -4.5% on delithiation (H2->H3 collapse)
      - Brittle intergranular particle cracking G_c = 12 J/m^2
      - Exothermic thermal-runaway onset above ~470 K (encoded in combustion + Layer 2 dG & phase decomposition,
        while sensible enthalpy H(T) remains strictly monotonic for exact invertible T_inv(H)!)
    """
    t_min, t_max = 200.0, 1200.0
    x_min, x_max, x_ref = 0.20, 1.00, 0.80  # x_Li stoichiometry
    rho0, e0_gpa, nu0, alpha_1_K, k_wmK, cp_293 = 4750.0, 140.0, 0.25, 1.35e-5, 3.0, 840.0
    t_runaway_ref = 470.0

    def h_excess_fn(T: float, x_li: float = x_ref) -> float:
        x_c = max(x_min, min(x_max, x_li))
        dT = T - T_REF_K
        # Strictly positive sensible heat capacity (840..1050 J/kgK) guarantees strict H(T) monotonicity!
        cp_x = cp_293 * (0.94 + 0.075 * x_c)
        h_sens = cp_x * dT + 0.11 * dT * dT
        # Subtle high-T decomposition/lattice-rearrangement enthalpy step (still strictly monotonic)
        t_on = 450.0 + 60.0 * x_c
        h_phase = 35000.0 * _smoothstep(t_on - 15.0, t_on + 85.0, T)
        return h_sens + h_phase

    def props_fn(T: float, x_li: float = x_ref) -> Dict[str, float]:
        x_c = max(x_min, min(x_max, x_li))
        t_on = 450.0 + 60.0 * x_c  # ~465 K at x_Li=0.25, ~498 K at x_Li=0.80
        w_h3 = 1.0 - _smoothstep(0.24, 0.40, x_c)
        w_run = _smoothstep(t_on - 18.0, t_on + 75.0, T)

        # Solid oxide active particles (no melt below 1200 K); f3 tracks spinel/rock-salt runaway product
        f_liq = 0.0
        f_layered = (1.0 - w_h3) * (1.0 - w_run)
        f_h3 = w_h3 * (1.0 - w_run)
        f_decomp = w_run
        tot = f_layered + f_h3 + f_decomp
        f_layered, f_h3, f_decomp = f_layered / tot, f_h3 / tot, f_decomp / tot

        h_exc = h_excess_fn(T, x_c)
        dT = T - T_REF_K
        # Anisotropic delithiation lattice-breathing contraction dV/V ~ -4.5% (density rises as c-axis collapses)
        # Anchored to exact rho0 = 4750 kg/m^3 at (293.15 K, x_Li = 0.80)
        dv_v_x = -0.045 * ((1.0 - x_c) / 0.80)
        dv_v_ref = -0.045 * ((1.0 - x_ref) / 0.80)
        rho_x_293 = rho0 * (1.0 + dv_v_ref) / max(0.85, 1.0 + dv_v_x)
        rho = max(3600.0, (rho_x_293 / (1.0 + 3.0 * alpha_1_K * dT)) * (1.0 - 0.08 * w_run))

        # Elastic modulus softens modestly on deep delithiation H2->H3 and during runaway cracking
        e_x = e0_gpa * (1.0 - 0.18 * w_h3)
        e_gpa = max(18.0, e_x * (1.0 - 0.12 * max(0.0, (T - T_REF_K) / 900.0)) * (1.0 - 0.45 * w_run))

        nu = min(0.36, nu0 + 0.05 * w_run)
        alpha_1e5 = (alpha_1_K * 1e5) * (1.0 + 0.25 * w_h3)
        k_val = max(0.8, k_wmK * (1.0 - 0.20 * w_h3) * (1.0 - 0.35 * w_run))

        # Exothermic thermal-runaway chemical driving force [kJ/mol] surges sharply above ~470 K!
        dg_exotherm = 42.0 * (1.0 - 0.45 * x_c) * w_run
        return {
            "h_excess_J_kg": h_exc,
            "f_liq": f_liq,
            "rho_kg_m3": rho,
            "E_GPa": e_gpa,
            "nu": nu,
            "alpha_1e5_K": alpha_1e5,
            "k_W_mK": k_val,
            "f_aust_eq": f_layered,
            "f_ferr_pearl_eq": f_h3,
            "f_cem_intermet_eq": f_decomp,
            "dG_driving_kJ_mol": dg_exotherm,
        }

    lut = _build_lut_from_model(
        props_fn, h_excess_fn, width=width, height=height,
        t_min=t_min, t_max=t_max, x_min=x_min, x_max=x_max,
    )
    mlp = _build_trained_mlp("nmc811_cathode", hidden_dim=hidden_dim) if train_mlp else make_zero_residual_mlp(hidden_dim=hidden_dim)

    E_Pa = e0_gpa * 1e9
    K_Pa = E_Pa / (3.0 * (1.0 - 2.0 * nu0))
    G_Pa = E_Pa / (2.0 * (1.0 + nu0))

    card: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "id": "nmc811_cathode",
        "name": "Li-ion Battery Cathode NMC811 (Li_x Ni0.8 Mn0.1 Co0.1 O2)",
        "symbol": "NMC811",
        "kind": "solid",
        "alloy_family": "Li-NMC-Oxide",
        "tier": 2,
        "color": [0.22, 0.25, 0.30],
        "provenance": {
            "baker_version": "1.2.0",
            "generator": "baker/card_pack.py --generate-all-diverse",
            "tdb_source": "NMC811 chemo-mechanical & DSC thermal-runaway calibration (x_Li in [0.20, 1.00])",
            "umlip_model": "fp16_qat_electrochem_cathode_mlp",
            "notebook": "baker/card_pack.py",
            "generated_utc": _utc_now_iso(),
            "reference_composition_wt_pct": x_ref,
            "composition_unit": "x_Li_stoichiometry_SoC",
        },
        "validity": {
            "t_min_K": lut.t_min,
            "t_max_K": lut.t_max,
            "x_min_wt_pct": lut.x_min,
            "x_max_wt_pct": lut.x_max,
            "p_max_GPa": 10.0,
            "eps_dot_max_s": 1.0e5,
        },
        "files": {
            "thermo_lut": "thermo_lut.bin",
            "kinetics_mlp": "kinetics_mlp.bin",
            "validation_ref": "validation_ref.json",
        },
        "reference_state": {
            "T_ref_K": T_REF_K,
            "x_ref_Li": x_ref,
            "rho0_kg_m3": rho0,
            "E_Pa": round(E_Pa, 1),
            "nu": nu0,
            "K_Pa": round(K_Pa, 1),
            "G_Pa": round(G_Pa, 1),
            "c_p_J_kgK": cp_293,
            "k_W_mK": k_wmK,
            "alpha_th_1_K": alpha_1_K,
            "T_runaway_onset_K": t_runaway_ref,
            "T_solidus_K": 1200.0,
            "T_liquidus_K": 1350.0,
            "L_fusion_J_kg": 0.0,
        },
        "thermal": {
            "conductivity_W_mK": k_wmK,
            "specific_heat_J_kgK": cp_293,
            "expansion_1_K": alpha_1_K,
            "melting_point_K": 1200.0,
            "latent_heat_fusion_J_kg": 0.0,
        },
        "combustion": {
            "ignition_temp_K": t_runaway_ref,
            "heat_of_combustion_J_kg": 520000.0,
            "burn_timescale_s": 12.0,
            "glow_cap_K": 1150.0,
            "ash_mass_fraction": 0.72,
            "notes": "Exothermic layered R-3m -> spinel -> rock-salt + O2 release thermal runaway onset above ~470 K.",
        },
        "elasticity_eos": {
            "model": "hencky_layered_oxide_tait",
            "tait_B_Pa": round(K_Pa / 4.0, 1),
            "tait_n": 4.0,
            "rho_liq_ref_kg_m3": 4200.0,
            "eta_liq_Pa_s": 50.0,
        },
        "anisotropy": {
            "axis_semantics": "layered_R3m_c_axis_normal",
            "mlp_input_index": 14,
            "delithiation_eigenstrain_dV_V": -0.045,
            "c_axis_delamination_ratio": 0.58,
        },
        "magnetism_ihj": {
            "T_curie_K": 0.0,
            "beta_bohr": 0.0,
            "p_structure_bcc": 0.4,
            "p_structure_fcc": 0.28,
        },
        "plasticity": {
            "model": "chemo_mechanical_intergranular_amlp",
            "yield_strength_Pa": 180.0e6,
            "hardening_H_Pa": 0.0,
            "ultimate_strength_Pa": 180.0e6,
            "elongation_at_break": 0.0018,
            "taylor_quinney_chi": 0.20,
        },
        "phase_kinetics": {
            "x_Li_min": x_min,
            "x_Li_max": x_max,
            "x_Li_H2_H3_transition": 0.35,
            "T_runaway_onset_K": t_runaway_ref,
            "bain_eigenstrain_vol_frac": -0.045,
            "K_TRIP_1_Pa": 0.0,
            "phase_slot_map": {
                "f_liq": "none_solid_oxide",
                "f_aust_eq": "layered_R3m_H1_H2",
                "f_ferr_pearl_eq": "delithiated_H3_c_collapsed",
                "f_cem_intermet_eq": "decomposed_spinel_rocksalt_runaway",
            },
        },
        "fracture_acoustics": {
            "Gc_J_m2": 12.0,
            "jc_damage": {"D1": 0.001, "D2": 0.02, "D3": -2.8, "D4": 0.0, "D5": 0.3},
            "cleavage_gamma_s_J_m2": 1.10,
            "internal_friction_Q_inv_solid": 1.5e-3,
        },
    }

    vref: Dict[str, Any] = {
        "abi_version": ABI_VERSION,
        "card_id": "nmc811_cathode",
        "reference_composition_x_Li": x_ref,
        "gates": {
            "thermodynamics_sanity": {
                "T_runaway_onset_K": t_runaway_ref,
                "T_tol_K": 15.0,
                "c_p_293K_J_kgK": cp_293,
                "H_T_strictly_monotonic": True,
                "T_inv_roundtrip_max_err_K": 5.0,
                "phase_sum_tol": 0.02,
            },
            "elastic_waves_3d": _elastic_wave_gate(card["reference_state"]),
            "electrochem_thermal_runaway_3d": {
                "x_Li_min": x_min,
                "x_Li_max": x_max,
                "delithiation_eigenstrain_dV_V": -0.045,
                "Gc_intergranular_J_m2": 12.0,
                "T_runaway_onset_K": t_runaway_ref,
                "rel_tol": 0.12,
            },
        },
    }
    write_card_bundle(out_dir, card, lut, mlp, vref)


def generate_all_diverse(
    out_root: Path,
    width: int = 256,
    hidden_dim: int = 16,
    train_mlp: bool = True,
) -> Dict[str, Path]:
    """Generate all 11 Phase-9 diverse material cards into out_root/<card_id>/."""
    targets = {
        "pla_fdm": lambda d: generate_pla_fdm(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "petg_fdm": lambda d: generate_petg_fdm(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "abs_fdm": lambda d: generate_abs_fdm(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "pa_cf_fdm": lambda d: generate_pa_cf_fdm(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "oak_wood": lambda d: generate_oak_wood(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "spruce_wood": lambda d: generate_spruce_wood(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "porcelain_industrial": lambda d: generate_porcelain_industrial(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "stoneware_handmade": lambda d: generate_stoneware_handmade(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "soda_lime_glass": lambda d: generate_soda_lime_glass(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "stainless_304": lambda d: generate_stainless_304(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
        "nmc811_cathode": lambda d: generate_nmc811_cathode(d, width=width, hidden_dim=hidden_dim, train_mlp=train_mlp),
    }
    created: Dict[str, Path] = {}
    for card_id, fn in targets.items():
        card_dir = out_root / card_id
        fn(card_dir)
        created[card_id] = card_dir
    return created


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Material Card Binary Packer, Validator, and Reference Suite Generator (ABI v1)"
    )
    parser.add_argument(
        "--generate-baseline-fec",
        action="store_true",
        help="Generate Tier-1 analytical Fe-C card bundle",
    )
    parser.add_argument(
        "--generate-reference-suite",
        action="store_true",
        help="Generate reference cards (copper_ofhc, aluminium_6061, water, cu_sn_bronze, fe_ti)",
    )
    parser.add_argument(
        "--generate-all-diverse",
        action="store_true",
        help="Generate all 11 Phase-9 diverse cards (FDM polymers, woods, ceramics, glass, stainless 304, NMC811)",
    )
    parser.add_argument(
        "--generate-polymer-suite",
        action="store_true",
        help="Generate the 8 extended 3D-printing polymer derivative cards (PLA White/Matte/Silk/Black, ASA, PA12, PC, TPU 95A)",
    )
    parser.add_argument("--no-train-mlp", action="store_true", help="Skip MLP training (zero-stub) for fast LUT-only smoke tests")
    parser.add_argument("--generate-copper-ofhc", action="store_true", help="Generate copper_ofhc card bundle")
    parser.add_argument("--generate-aluminium-6061", action="store_true", help="Generate aluminium_6061 card bundle")
    parser.add_argument("--generate-water", action="store_true", help="Generate water (fluid) card bundle")
    parser.add_argument("--generate-cu-sn-bronze", action="store_true", help="Generate cu_sn_bronze card bundle")
    parser.add_argument("--generate-feti", action="store_true", help="Generate Tier-2 .tdb-free CSP fe_ti card bundle")
    parser.add_argument("--out", type=Path, default=Path("cards/fe_c"), help="Output card directory (single card)")
    parser.add_argument("--out-root", type=Path, default=Path("cards"), help="Output root directory (--generate-reference-suite)")
    parser.add_argument("--width", type=int, default=256, help="LUT width (T/H samples)")
    parser.add_argument("--height", type=int, default=32, help="LUT height (composition samples)")
    parser.add_argument("--hidden-dim", type=int, default=16, help="MLP hidden dimension (multiple of 8)")
    parser.add_argument("--validate", type=Path, default=None, help="Validate an existing card directory")
    args = parser.parse_args(argv)

    def _report(label: str, card_dir: Path) -> None:
        lut_size = (card_dir / "thermo_lut.bin").stat().st_size
        mlp_size = (card_dir / "kinetics_mlp.bin").stat().st_size
        print(
            f"[OK] Generated {label} Material Card v{ABI_VERSION} in {card_dir} "
            f"(thermo_lut.bin={lut_size} B, kinetics_mlp.bin={mlp_size} B, numpy={HAS_NUMPY})"
        )

    if args.generate_all_diverse:
        created = generate_all_diverse(
            args.out_root,
            width=args.width,
            hidden_dim=args.hidden_dim,
            train_mlp=not args.no_train_mlp,
        )
        for card_id, card_dir in created.items():
            _report(card_id, card_dir)
        return 0

    if args.generate_polymer_suite:
        created = generate_polymer_suite(args.out_root, width=args.width, train_mlp=False)
        for card_id, card_dir in created.items():
            _report(card_id, card_dir)
        return 0

    if args.generate_reference_suite:
        created = generate_reference_suite(args.out_root, width=args.width, hidden_dim=args.hidden_dim)
        for card_id, card_dir in created.items():
            _report(card_id, card_dir)
        return 0

    if args.generate_baseline_fec:
        generate_baseline_fec(args.out, width=args.width, height=args.height, hidden_dim=args.hidden_dim)
        _report("Fe-C", args.out)
        return 0

    if args.generate_copper_ofhc:
        out_dir = args.out if args.out != Path("cards/fe_c") else Path("cards/copper_ofhc")
        generate_copper_ofhc(out_dir, width=args.width, height=min(args.height, 8), hidden_dim=args.hidden_dim)
        _report("copper_ofhc", out_dir)
        return 0

    if args.generate_aluminium_6061:
        out_dir = args.out if args.out != Path("cards/fe_c") else Path("cards/aluminium_6061")
        generate_aluminium_6061(out_dir, width=args.width, height=min(args.height, 8), hidden_dim=args.hidden_dim)
        _report("aluminium_6061", out_dir)
        return 0

    if args.generate_water:
        out_dir = args.out if args.out != Path("cards/fe_c") else Path("cards/water")
        generate_water(out_dir, width=args.width, height=min(args.height, 8), hidden_dim=args.hidden_dim)
        _report("water", out_dir)
        return 0

    if args.generate_cu_sn_bronze:
        out_dir = args.out if args.out != Path("cards/fe_c") else Path("cards/cu_sn_bronze")
        generate_cu_sn_bronze(out_dir, width=args.width, height=args.height, hidden_dim=args.hidden_dim)
        _report("cu_sn_bronze", out_dir)
        return 0

    if args.generate_feti:
        out_dir = args.out if args.out != Path("cards/fe_c") else Path("cards/fe_ti")
        generate_feti(out_dir, width=args.width, height=args.height, hidden_dim=args.hidden_dim)
        _report("fe_ti", out_dir)
        return 0

    if args.validate is not None:
        errs = validate_card_directory(args.validate)
        if errs:
            print(f"[FAIL] Validation errors in {args.validate}:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print(f"[OK] Card directory {args.validate} passed all ABI v{ABI_VERSION} checks.")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
