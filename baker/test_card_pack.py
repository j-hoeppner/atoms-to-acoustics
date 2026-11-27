#!/usr/bin/env python3
"""
Unit test suite for baker/card_pack.py and generated cards/fe_c/ bundle.

Run with:
  python -m unittest baker/test_card_pack.py
"""

from __future__ import annotations

import ast
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

# Allow running from repo root via `python -m unittest baker/test_card_pack.py`
BAKER_DIR = Path(__file__).resolve().parent
REPO_ROOT = BAKER_DIR.parent
if str(BAKER_DIR) not in sys.path:
    sys.path.insert(0, str(BAKER_DIR))

import card_pack as cp  # noqa: E402


class TestFloat16Packing(unittest.TestCase):
    def test_f16_roundtrip_and_endianness(self) -> None:
        values = [0.0, -0.0, 1.0, -2.5, 0.29, 211.0, 7850.0, 65504.0, -65504.0]
        raw = cp.pack_f16_list(values)
        self.assertEqual(len(raw), len(values) * 2)
        # IEEE-754 binary16 for 1.0 is 0x3C00 -> little-endian bytes b"\x00\x3c"
        self.assertEqual(raw[4:6], b"\x00\x3c")
        unpacked = cp.unpack_f16_list(raw)
        for v, u in zip(values, unpacked):
            self.assertAlmostEqual(v, u, delta=max(1e-3, abs(v) * 1e-3))

    def test_f16_rejects_nan_and_inf(self) -> None:
        with self.assertRaises(ValueError):
            cp.pack_f16_list([1.0, float("nan")])
        with self.assertRaises(ValueError):
            cp.pack_f16_list([1.0, float("inf")])
        with self.assertRaises(ValueError):
            cp.pack_f16_list([float("-inf")])

    def test_f16_clamps_overflow(self) -> None:
        raw = cp.pack_f16_list([1e7, -1e7])
        unpacked = cp.unpack_f16_list(raw)
        self.assertEqual(unpacked, [cp.FP16_MAX, cp.FP16_MIN])


class TestThermoLutBinary(unittest.TestCase):
    def test_alut_header_layout_and_roundtrip(self) -> None:
        lut = cp.generate_baseline_fec_lut(width=32, height=8)
        blob = cp.pack_thermo_lut(lut)

        expected_bytes = 32 + 32 + (3 * 8 * 32 * 4 * 2)
        self.assertEqual(len(blob), expected_bytes)

        # Verify raw little-endian 32-byte header
        magic, ver, w, h, layers, ch, flags, res = struct.unpack_from("<4s7I", blob, 0)
        self.assertEqual(magic, b"ALUT")
        self.assertEqual(ver, 1)
        self.assertEqual((w, h, layers, ch), (32, 8, 3, 4))
        self.assertEqual(flags, cp.ALUT_FLAG_H_IN_KJ_KG | cp.ALUT_FLAG_H_EXCESS_293K)
        self.assertEqual(res, 0)

        # Verify 32-byte domain bounds block
        t_min, t_max, x_min, x_max, h_min, h_max, pad0, pad1 = struct.unpack_from("<8f", blob, 32)
        self.assertAlmostEqual(t_min, 200.0, places=3)
        self.assertAlmostEqual(t_max, 2200.0, places=3)
        self.assertAlmostEqual(x_min, 0.0, places=5)
        self.assertAlmostEqual(x_max, 1.5, places=5)
        self.assertLess(h_min, 0.0)
        self.assertGreater(h_max, 1.2e6)
        self.assertEqual((pad0, pad1), (0.0, 0.0))

        # Round-trip unpack and validate
        lut2 = cp.unpack_thermo_lut(blob)
        self.assertEqual((lut2.width, lut2.height, lut2.layers), (32, 8, 3))
        self.assertEqual(cp.validate_thermo_lut(lut2), [])

    def test_alut_bad_magic_and_truncated(self) -> None:
        lut = cp.generate_baseline_fec_lut(width=8, height=4)
        blob = bytearray(cp.pack_thermo_lut(lut))
        blob[0:4] = b"NOPE"
        with self.assertRaises(ValueError):
            cp.unpack_thermo_lut(bytes(blob))

        valid = cp.pack_thermo_lut(lut)
        with self.assertRaises(ValueError):
            cp.unpack_thermo_lut(valid[:-2])

    def test_alut_detects_non_monotonic_H(self) -> None:
        lut = cp.generate_baseline_fec_lut(width=16, height=4)
        # Swap two adjacent H entries in Layer 0, row 0
        i0 = ((0 * 4 + 0) * 16 + 5) * 4 + 0
        i1 = ((0 * 4 + 0) * 16 + 6) * 4 + 0
        lut.data[i0], lut.data[i1] = lut.data[i1], lut.data[i0]
        errs = cp.validate_thermo_lut(lut)
        self.assertTrue(any("monotonic" in e for e in errs), f"Expected monotonicity error, got {errs}")


class TestKineticsMlpBinary(unittest.TestCase):
    def test_amlp_zero_stub_16_layout_and_roundtrip(self) -> None:
        mlp = cp.make_zero_residual_mlp(hidden_dim=16, num_hidden=2)
        blob = cp.pack_kinetics_mlp(mlp)

        # 32B header + 128B mean/scale + ((16*16+16) + (16*16+16) + (16*8+8))*2 = 1520 B
        self.assertEqual(len(blob), 1520)

        magic, ver, in_d, hid_d, n_hid, out_d, flags, res = struct.unpack_from("<4s7I", blob, 0)
        self.assertEqual(magic, b"AMLP")
        self.assertEqual(ver, 1)
        self.assertEqual((in_d, hid_d, n_hid, out_d), (16, 16, 2, 8))
        self.assertEqual(flags, 0)
        self.assertEqual(res, 0)

        mlp2 = cp.unpack_kinetics_mlp(blob)
        self.assertEqual(cp.validate_kinetics_mlp(mlp2), [])
        out = mlp2.evaluate([1000.0, -50.0, 0.8, 0.9, 0.1, 0.0, 3.0, 28.0, 0.02, 1.0, 0.1, 0.4, 0.0, 0.0, 0.3, 0.0])
        self.assertEqual(out, [0.0] * 8)

    def test_amlp_32_hidden_nonzero_residual_roundtrip(self) -> None:
        mlp = cp.make_zero_residual_mlp(hidden_dim=32, num_hidden=2)
        mlp.flags = cp.AMLP_FLAG_RESIDUAL_ENABLED | cp.AMLP_FLAG_ACT_SILU
        mlp.layers[0].weights[0] = 0.5
        mlp.layers[0].biases[0] = 0.25
        mlp.layers[1].weights[0] = 0.5
        mlp.layers[2].weights[0] = 0.25
        mlp.layers[2].biases[7] = 0.125

        blob = cp.pack_kinetics_mlp(mlp)
        # 32B + 128B + ((16*32+32) + (32*32+32) + (32*8+8))*2 = 3888 B
        self.assertEqual(len(blob), 3888)

        mlp2 = cp.unpack_kinetics_mlp(blob)
        self.assertEqual(cp.validate_kinetics_mlp(mlp2), [])
        probe = [v + 0.5 * s for v, s in zip(mlp2.input_mean, mlp2.input_scale)]
        out_orig = mlp.evaluate(probe)
        out_unpacked = mlp2.evaluate(probe)
        for a, b in zip(out_orig, out_unpacked):
            self.assertAlmostEqual(a, b, places=3)
        self.assertAlmostEqual(out_unpacked[7], 0.125, places=3)

    def test_amlp_rejects_bad_scale(self) -> None:
        mlp = cp.make_zero_residual_mlp(hidden_dim=16)
        mlp.input_scale[3] = 0.0
        with self.assertRaises(ValueError):
            cp.pack_kinetics_mlp(mlp)


class TestFeCPhysicsAndGeneratedCard(unittest.TestCase):
    def test_ihj_curie_anomaly_peak(self) -> None:
        # Specific magnetic heat capacity dH_mag/dT must peak right at T_C = 1043 K
        def cp_mag(T: float) -> float:
            return (cp.ihj_magnetic_enthalpy_J_kg(T + 1.0) - cp.ihj_magnetic_enthalpy_J_kg(T - 1.0)) / 2.0

        cp_low = cp_mag(600.0)
        cp_peak = cp_mag(1041.0)
        cp_high = cp_mag(1300.0)
        self.assertGreater(cp_peak, 3.0 * cp_low)
        self.assertGreater(cp_peak, 5.0 * cp_high)
        # Total magnetic enthalpy of BCC Fe ~ 163 kJ/kg
        h_mag_inf = cp.ihj_magnetic_enthalpy_J_kg(2500.0)
        self.assertTrue(140000.0 < h_mag_inf < 190000.0, f"Unexpected H_mag_inf={h_mag_inf}")

    def test_fec_phase_transitions_and_t_inversion(self) -> None:
        pts_080 = cp.fec_phase_temperatures(0.80)
        self.assertAlmostEqual(pts_080["A1"], 1000.15, delta=1.0)
        self.assertAlmostEqual(pts_080["Ms"], 473.75, delta=2.0)

        # At 300 K, 0.80 wt% C should be ~100% ferrite+pearlite, solid
        f_liq, f_aust, f_fp, f_cem = cp.fec_equilibrium_fractions(300.0, 0.80)
        self.assertAlmostEqual(f_liq, 0.0, places=5)
        self.assertAlmostEqual(f_aust, 0.0, places=5)
        self.assertGreater(f_fp, 0.99)
        self.assertAlmostEqual(f_liq + f_aust + f_fp + f_cem, 1.0, places=6)

        # At 1200 K, 0.80 wt% C should be ~100% austenite
        f_liq, f_aust, f_fp, f_cem = cp.fec_equilibrium_fractions(1200.0, 0.80)
        self.assertAlmostEqual(f_liq, 0.0, places=5)
        self.assertGreater(f_aust, 0.99)

        # At 1900 K, 0.80 wt% C should be 100% liquid
        f_liq, f_aust, f_fp, f_cem = cp.fec_equilibrium_fractions(1900.0, 0.80)
        self.assertAlmostEqual(f_liq, 1.0, places=5)

        # Round-trip T(H(T)) inversion accuracy
        for T_test in (250.0, 293.15, 700.0, 1043.0, 1300.0, 1700.0, 2000.0):
            h = cp.fec_enthalpy_excess_J_kg(T_test, 0.80)
            t_back = cp.fec_invert_T_from_H(h, 0.80, 200.0, 2200.0)
            self.assertAlmostEqual(T_test, t_back, delta=0.05)

    def test_generate_and_validate_temp_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fe_c"
            cp.generate_baseline_fec(out_dir, width=64, height=16, hidden_dim=16)
            self.assertEqual(cp.validate_card_directory(out_dir), [])
            card_path = out_dir / "card.json"
            card = json.loads(card_path.read_text(encoding="utf-8"))
            self.assertEqual(card["kind"], "solid")
            # Non-canonical kind must fail validation
            card["kind"] = "metal"
            card_path.write_text(json.dumps(card), encoding="utf-8")
            errs = cp.validate_card_directory(out_dir)
            self.assertTrue(any("Unknown material kind" in e for e in errs), f"Expected kind error, got {errs}")

    def test_repo_cards_fe_c_bundle_integrity(self) -> None:
        card_dir = REPO_ROOT / "cards" / "fe_c"
        if not card_dir.is_dir():
            self.skipTest("cards/fe_c not yet generated")
        errs = cp.validate_card_directory(card_dir)
        self.assertEqual(errs, [], f"cards/fe_c validation failed: {errs}")

        card = json.loads((card_dir / "card.json").read_text(encoding="utf-8"))
        self.assertEqual(card["abi_version"], 1)
        self.assertEqual(card["kind"], "solid")
        self.assertAlmostEqual(card["phase_kinetics"]["bain_eigenstrain_vol_frac"], 0.041, places=4)
        self.assertGreater(card["phase_kinetics"]["K_TRIP_1_Pa"], 0.0)

        lut = cp.unpack_thermo_lut((card_dir / "thermo_lut.bin").read_bytes())
        self.assertEqual((lut.width, lut.height, lut.layers), (256, 32, 3))
        # Verify LUT-sampled T(H(T)) round-trip error across LUT grid <= 5.0 K
        h_scale = lut.h_scale_to_J_kg()
        max_err = 0.0
        for iy in (0, lut.height // 2, lut.height - 1):
            for ix in range(1, lut.width - 1, 8):
                t_true = lut.t_min + (ix / (lut.width - 1)) * (lut.t_max - lut.t_min)
                h_j = lut.texel(0, iy, ix)[0] * h_scale
                # Linearly interpolate T_inv(H) from Layer 0 channel G
                u_h = max(0.0, min(1.0, (h_j - lut.h_min) / (lut.h_max - lut.h_min)))
                f_idx = u_h * (lut.width - 1)
                i0 = int(math.floor(f_idx))
                i1 = min(lut.width - 1, i0 + 1)
                frac = f_idx - i0
                t_est = (1.0 - frac) * lut.texel(0, iy, i0)[1] + frac * lut.texel(0, iy, i1)[1]
                max_err = max(max_err, abs(t_est - t_true))
        self.assertLessEqual(max_err, 5.0, f"LUT T(H(T)) max round-trip error {max_err:.2f} K > 5.0 K")


class TestReferenceSuiteCards(unittest.TestCase):
    def _assert_lut_t_roundtrip(self, lut: cp.ThermoLut, max_err_K: float = 5.0) -> None:
        h_scale = lut.h_scale_to_J_kg()
        max_err = 0.0
        ys = sorted({0, lut.height // 2, lut.height - 1})
        for iy in ys:
            for ix in range(1, lut.width - 1, 4):
                t_true = lut.t_min + (ix / (lut.width - 1)) * (lut.t_max - lut.t_min)
                h_j = lut.texel(0, iy, ix)[0] * h_scale
                u_h = max(0.0, min(1.0, (h_j - lut.h_min) / (lut.h_max - lut.h_min)))
                f_idx = u_h * (lut.width - 1)
                i0 = int(math.floor(f_idx))
                i1 = min(lut.width - 1, i0 + 1)
                frac = f_idx - i0
                t_est = (1.0 - frac) * lut.texel(0, iy, i0)[1] + frac * lut.texel(0, iy, i1)[1]
                max_err = max(max_err, abs(t_est - t_true))
        self.assertLessEqual(max_err, max_err_K, f"LUT T(H(T)) max round-trip error {max_err:.2f} K > {max_err_K} K")

    def test_generate_reference_suite_temp_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "cards"
            rc = cp.main(["--generate-reference-suite", "--out-root", str(out_root), "--width", "64"])
            self.assertEqual(rc, 0)
            for cid in ("copper_ofhc", "aluminium_6061", "water", "cu_sn_bronze", "fe_ti"):
                cdir = out_root / cid
                self.assertEqual(cp.validate_card_directory(cdir), [], f"Validation failed for {cid}")
                self.assertEqual(cp.main(["--validate", str(cdir)]), 0)

    def test_copper_ofhc_physics_and_repo_bundle(self) -> None:
        card_dir = REPO_ROOT / "cards" / "copper_ofhc"
        if not card_dir.is_dir():
            self.skipTest("cards/copper_ofhc not yet generated")
        self.assertEqual(cp.validate_card_directory(card_dir), [])
        card = json.loads((card_dir / "card.json").read_text(encoding="utf-8"))
        vref = json.loads((card_dir / "validation_ref.json").read_text(encoding="utf-8"))

        self.assertEqual(card["kind"], "solid")
        ref = card["reference_state"]
        self.assertAlmostEqual(ref["rho0_kg_m3"], 8960.0, places=2)
        self.assertAlmostEqual(ref["E_Pa"], 124.0e9, delta=1e5)
        self.assertAlmostEqual(ref["nu"], 0.34, places=4)
        self.assertAlmostEqual(ref["c_p_J_kgK"], 385.0, places=1)
        self.assertAlmostEqual(ref["k_W_mK"], 398.0, places=1)
        self.assertAlmostEqual(ref["alpha_th_1_K"], 1.65e-5, places=8)
        self.assertAlmostEqual(ref["T_solidus_K"], 1357.77, places=2)
        self.assertAlmostEqual(ref["L_fusion_J_kg"], 205000.0, places=1)
        self.assertAlmostEqual(card["plasticity"]["yield_strength_Pa"], 90.0e6, delta=1e3)
        self.assertAlmostEqual(card["plasticity"]["taylor_quinney_chi"], 0.90, places=4)
        self.assertAlmostEqual(card["fracture_acoustics"]["internal_friction_Q_inv_solid"], 8.0e-4, places=6)

        tc = vref["gates"]["taylor_cylinder_3d"]
        self.assertAlmostEqual(tc["v0_m_s"], 190.0, places=2)
        self.assertAlmostEqual(tc["expected_Lf_m"], 0.0162, places=4)
        self.assertAlmostEqual(tc["expected_Df_m"], 0.0135, places=4)

        lut = cp.unpack_thermo_lut((card_dir / "thermo_lut.bin").read_bytes())
        self.assertEqual((lut.width, lut.height, lut.layers), (256, 8, 3))
        self._assert_lut_t_roundtrip(lut, max_err_K=5.0)

    def test_aluminium_6061_physics_and_hel_target(self) -> None:
        card_dir = REPO_ROOT / "cards" / "aluminium_6061"
        if not card_dir.is_dir():
            self.skipTest("cards/aluminium_6061 not yet generated")
        self.assertEqual(cp.validate_card_directory(card_dir), [])
        card = json.loads((card_dir / "card.json").read_text(encoding="utf-8"))
        vref = json.loads((card_dir / "validation_ref.json").read_text(encoding="utf-8"))

        self.assertEqual(card["kind"], "solid")
        ref = card["reference_state"]
        self.assertAlmostEqual(ref["rho0_kg_m3"], 2700.0, places=2)
        self.assertAlmostEqual(ref["E_Pa"], 68.9e9, delta=1e5)
        self.assertAlmostEqual(ref["nu"], 0.33, places=4)
        self.assertAlmostEqual(ref["c_p_J_kgK"], 896.0, places=1)
        self.assertAlmostEqual(ref["k_W_mK"], 167.0, places=1)
        self.assertAlmostEqual(ref["L_fusion_J_kg"], 397000.0, places=1)
        self.assertAlmostEqual(card["plasticity"]["yield_strength_Pa"], 276.0e6, delta=1e3)
        self.assertAlmostEqual(card["plasticity"]["hardening_H_Pa"], 550.0e6, delta=1e3)
        self.assertAlmostEqual(card["fracture_acoustics"]["internal_friction_Q_inv_solid"], 2.0e-4, places=6)

        expected_hel = 276.0e6 * (1.0 - 0.33) / (1.0 - 2.0 * 0.33)
        hel_gate = vref["gates"]["plate_impact_hel_3d"]
        self.assertAlmostEqual(hel_gate["HEL_Pa"], expected_hel, delta=10.0)

        lut = cp.unpack_thermo_lut((card_dir / "thermo_lut.bin").read_bytes())
        self.assertEqual((lut.width, lut.height, lut.layers), (256, 8, 3))
        self._assert_lut_t_roundtrip(lut, max_err_K=5.0)

    def test_water_fluid_tait_and_ice_liquid_steam_lut(self) -> None:
        card_dir = REPO_ROOT / "cards" / "water"
        if not card_dir.is_dir():
            self.skipTest("cards/water not yet generated")
        self.assertEqual(cp.validate_card_directory(card_dir), [])
        card = json.loads((card_dir / "card.json").read_text(encoding="utf-8"))
        vref = json.loads((card_dir / "validation_ref.json").read_text(encoding="utf-8"))

        self.assertEqual(card["kind"], "fluid")
        ref = card["reference_state"]
        eos = card["elasticity_eos"]
        self.assertAlmostEqual(ref["rho0_kg_m3"], 998.2, places=2)
        self.assertAlmostEqual(eos["tait_B_Pa"], 3.047e8, delta=1e3)
        self.assertAlmostEqual(eos["tait_n"], 7.15, places=4)
        self.assertAlmostEqual(eos["eta_liq_Pa_s"], 1.002e-3, places=6)
        self.assertAlmostEqual(ref["c_p_J_kgK"], 4184.0, places=1)
        self.assertAlmostEqual(ref["k_W_mK"], 0.598, places=3)
        self.assertAlmostEqual(ref["T_solidus_K"], 273.15, places=2)
        self.assertAlmostEqual(ref["L_fusion_J_kg"], 333500.0, places=1)

        c0_expected = math.sqrt(eos["tait_n"] * eos["tait_B_Pa"] / ref["rho0_kg_m3"])
        self.assertAlmostEqual(vref["gates"]["acoustic_waves_fluid_3d"]["c_sound_m_s"], c0_expected, delta=0.1)
        self.assertIn("quench_boiling", card)
        self.assertIn("quench_boiling_curve", vref["gates"])
        self.assertGreater(card["quench_boiling"]["T_leidenfrost_K"], card["quench_boiling"]["T_chf_nukiyama_K"])

        # Verify ice (250 K), liquid water (293.15 K), and steam (500 K) phases in model & LUT
        p_ice = cp.water_properties_at(250.0)
        p_liq = cp.water_properties_at(293.15)
        p_stm = cp.water_properties_at(500.0)
        self.assertGreater(p_ice["f_ferr_pearl_eq"], 0.99)
        self.assertGreater(p_liq["f_liq"], 0.99)
        self.assertGreater(p_stm["f_aust_eq"], 0.99)
        self.assertGreater(p_stm["h_excess_J_kg"], 2.5e6)

        lut = cp.unpack_thermo_lut((card_dir / "thermo_lut.bin").read_bytes())
        self.assertEqual((lut.width, lut.height, lut.layers), (256, 8, 3))
        self._assert_lut_t_roundtrip(lut, max_err_K=5.0)

    def test_cu_sn_bronze_regimes_and_bell_acoustics(self) -> None:
        card_dir = REPO_ROOT / "cards" / "cu_sn_bronze"
        if not card_dir.is_dir():
            self.skipTest("cards/cu_sn_bronze not yet generated")
        self.assertEqual(cp.validate_card_directory(card_dir), [])
        card = json.loads((card_dir / "card.json").read_text(encoding="utf-8"))
        vref = json.loads((card_dir / "validation_ref.json").read_text(encoding="utf-8"))

        self.assertEqual(card["kind"], "solid")
        ref = card["reference_state"]
        self.assertAlmostEqual(ref["rho0_kg_m3"], 8850.0, places=1)
        self.assertAlmostEqual(ref["E_Pa"], 103.0e9, delta=1e6)
        self.assertAlmostEqual(ref["nu"], 0.34, places=4)
        self.assertAlmostEqual(ref["c_p_J_kgK"], 370.0, delta=0.5)
        self.assertAlmostEqual(ref["k_W_mK"], 45.0, delta=0.5)
        self.assertAlmostEqual(ref["alpha_th_1_K"], 1.8e-5, places=8)
        self.assertAlmostEqual(ref["T_solidus_K"], 1071.0, delta=1.0)
        self.assertAlmostEqual(ref["T_liquidus_K"], 1163.0, delta=1.0)
        self.assertAlmostEqual(ref["L_fusion_J_kg"], 185000.0, places=1)
        self.assertAlmostEqual(ref["solidification_shrinkage_vol_frac"], 0.045, places=4)
        self.assertAlmostEqual(card["fracture_acoustics"]["internal_friction_Q_inv_solid"], 1.5e-4, places=6)

        # Composition regimes across 0-28 wt% Sn at 293.15 K
        _, _, f_alpha_10, f_delta_10 = cp.cu_sn_equilibrium_fractions(293.15, 10.0)
        _, _, f_alpha_20, f_delta_20 = cp.cu_sn_equilibrium_fractions(293.15, 20.0)
        _, _, f_alpha_25, f_delta_25 = cp.cu_sn_equilibrium_fractions(293.15, 25.0)
        self.assertGreater(f_alpha_10, 0.99)
        self.assertLess(f_delta_10, 0.01)
        self.assertTrue(0.30 <= f_delta_20 <= 0.55, f"Unexpected 20% Sn f_delta={f_delta_20}")
        self.assertGreater(f_delta_25, 0.55)

        # Perrin (1983) Taylor bell & Terwagne & Bush (2011) singing bowl targets
        partials = vref["gates"]["modal_acoustics_3d"]["taylor_bell_perrin_1983"]["partials_Hz"]
        self.assertEqual(
            [partials["hum"], partials["prime"], partials["tierce"], partials["quint"], partials["nominal"]],
            [293.0, 586.0, 693.0, 883.0, 1172.0],
        )
        self.assertEqual(vref["gates"]["modal_acoustics_3d"]["singing_bowl_terwagne_2011"]["f_2_0_Hz"], 236.0)

        lut = cp.unpack_thermo_lut((card_dir / "thermo_lut.bin").read_bytes())
        self.assertEqual((lut.width, lut.height, lut.layers), (256, 32, 3))
        self.assertAlmostEqual(lut.x_min, 0.0, places=4)
        self.assertAlmostEqual(lut.x_max, 28.0, places=4)
        self._assert_lut_t_roundtrip(lut, max_err_K=5.0)

    def test_feti_csp_card_cli_and_repo_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fe_ti"
            rc = cp.main(["--generate-feti", "--out", str(out_dir), "--width", "64", "--height", "16"])
            self.assertEqual(rc, 0)
            self.assertEqual(cp.validate_card_directory(out_dir), [])
            self.assertEqual(cp.main(["--validate", str(out_dir)]), 0)

        card_dir = REPO_ROOT / "cards" / "fe_ti"
        if not card_dir.is_dir():
            self.skipTest("cards/fe_ti not yet generated")
        self.assertEqual(cp.validate_card_directory(card_dir), [])
        card = json.loads((card_dir / "card.json").read_text(encoding="utf-8"))
        vref = json.loads((card_dir / "validation_ref.json").read_text(encoding="utf-8"))

        self.assertEqual(card["abi_version"], 1)
        self.assertEqual(card["id"], "fe_ti")
        self.assertEqual(card["kind"], "solid")
        self.assertEqual(card["tier"], 2)

        ref = card["reference_state"]
        self.assertAlmostEqual(ref["E_Pa"], 212.0e9, delta=1e6)
        self.assertAlmostEqual(ref["nu"], 0.27, places=4)
        self.assertAlmostEqual(ref["rho0_kg_m3"], 6500.0, places=1)
        cij = card["elasticity_eos"]["cubic_Cij_alpha_GPa"]
        self.assertAlmostEqual(cij["C11"], 325.0, places=2)
        self.assertAlmostEqual(cij["C12"], 121.0, places=2)
        self.assertAlmostEqual(cij["C44"], 69.0, places=2)
        self.assertEqual(card["plasticity"]["independent_slip_systems_b2"], 3)
        self.assertTrue(card["fracture_acoustics"]["rice_thomson_brittle_override"])
        self.assertIn("csp_elastic_validation", vref["gates"])

        # Verify phase partitioning across 0..55 at% Ti at 293.15 K
        _, f_b2_0, f_bcc_0, f_lav_0 = cp.feti_equilibrium_fractions(293.15, 0.0)
        _, f_b2_33, _, f_lav_33 = cp.feti_equilibrium_fractions(293.15, 33.33)
        _, f_b2_50, _, f_lav_50 = cp.feti_equilibrium_fractions(293.15, 50.0)
        self.assertGreater(f_bcc_0, 0.99)
        self.assertLess(f_b2_0 + f_lav_0, 0.01)
        self.assertGreater(f_lav_33, 0.98)
        self.assertGreater(f_b2_50, 0.98)
        self.assertLess(f_lav_50, 0.02)

        lut = cp.unpack_thermo_lut((card_dir / "thermo_lut.bin").read_bytes())
        self.assertEqual((lut.width, lut.height, lut.layers), (256, 32, 3))
        self.assertAlmostEqual(lut.x_min, 0.0, places=4)
        self.assertAlmostEqual(lut.x_max, 55.0, places=4)
        self._assert_lut_t_roundtrip(lut, max_err_K=5.0)


class TestTrainedKineticsMlpBundles(unittest.TestCase):
    def test_repo_trained_amlp_bundles_nonzero_and_ablation(self) -> None:
        import train_kinetics_mlp as tkm

        for alloy_id in ("fe_c", "cu_sn_bronze", "fe_ti"):
            mlp_path = REPO_ROOT / "cards" / alloy_id / "kinetics_mlp.bin"
            self.assertTrue(mlp_path.is_file(), f"Missing trained kinetics_mlp.bin for {alloy_id}")
            blob = mlp_path.read_bytes()
            self.assertEqual(len(blob), 1520, f"{alloy_id} AMLP size must be 1520 B (16->16->16->8)")
            mlp = cp.unpack_kinetics_mlp(blob)
            self.assertEqual(cp.validate_kinetics_mlp(mlp), [])
            self.assertTrue(
                bool(mlp.flags & cp.AMLP_FLAG_RESIDUAL_ENABLED),
                f"{alloy_id} AMLP_FLAG_RESIDUAL_ENABLED must be set to 1",
            )
            # Confirm real non-zero FP16 weights across every layer
            for li, layer in enumerate(mlp.layers):
                max_abs_w = max(abs(w) for w in layer.weights)
                self.assertGreater(max_abs_w, 1e-2, f"{alloy_id} layer {li} weights look uninitialized/zero")

            # Confirm quantitative error reduction vs analytic backbone & OOD safety
            spec = tkm.get_alloy_spec(alloy_id)
            x_val, y_val = tkm.generate_physics_dataset(spec, 128, 777 + len(alloy_id))
            metrics = tkm._compute_ablation_metrics(spec, mlp, x_val, y_val)
            self.assertTrue(metrics["ood_all_finite"], f"{alloy_id} OOD finite check failed")
            self.assertTrue(metrics["ood_all_bounded"], f"{alloy_id} OOD bounded check failed")
            self.assertGreater(
                metrics["mae_reduction_pct"],
                25.0,
                f"{alloy_id} trained MLP MAE reduction too small: {metrics['mae_reduction_pct']:.1f}%",
            )
            self.assertGreater(
                metrics["rmse_reduction_pct"],
                25.0,
                f"{alloy_id} trained MLP RMSE reduction too small: {metrics['rmse_reduction_pct']:.1f}%",
            )

            if alloy_id == "fe_c":
                face_fM, far_fP, far_fM = tkm.simulate_fec_jominy_check(mlp)
                self.assertGreater(face_fM, 0.90, f"fe_c Jominy quenched face f_mart={face_fM:.3f} <= 0.90")
                self.assertGreater(far_fP, 0.50, f"fe_c Jominy far end f_pearl={far_fP:.3f} <= 0.50")
                self.assertLess(far_fM, 0.25, f"fe_c Jominy far end f_mart={far_fM:.3f} >= 0.25")


class TestDiverseMaterialLibrary(unittest.TestCase):
    DIVERSE_IDS = (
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

    def _assert_lut_abi_invariants(self, lut: cp.ThermoLut, card_id: str) -> None:
        self.assertEqual(lut.version, 1, f"{card_id}: ALUT version != 1")
        self.assertEqual(lut.channels, 4, f"{card_id}: ALUT channels != 4")
        self.assertEqual(lut.layers, 3, f"{card_id}: ALUT layers != 3")
        self.assertEqual(
            lut.flags,
            cp.ALUT_FLAG_H_IN_KJ_KG | cp.ALUT_FLAG_H_EXCESS_293K,
            f"{card_id}: ALUT flags mismatch",
        )
        self.assertEqual(lut.reserved, 0, f"{card_id}: ALUT reserved != 0")
        self.assertEqual(cp.validate_thermo_lut(lut), [], f"{card_id}: LUT failed validate_thermo_lut")

        # Strict schema.md §2.4 phase sum <= 0.02 and non-decreasing T_inv(H)
        h_scale = lut.h_scale_to_J_kg()
        for iy in range(lut.height):
            prev_h = None
            prev_t = None
            for ix in range(lut.width):
                h_raw, t_inv, f_liq, rho = lut.texel(0, iy, ix)
                e_gpa, nu, _alpha, k_val = lut.texel(1, iy, ix)
                f1, f2, f3, _dg = lut.texel(2, iy, ix)
                h_j = h_raw * h_scale
                if prev_h is not None:
                    self.assertGreater(h_j, prev_h, f"{card_id}: H not strictly monotonic at ({iy},{ix})")
                prev_h = h_j
                if prev_t is not None:
                    self.assertGreaterEqual(t_inv, prev_t, f"{card_id}: T_inv decreased at ({iy},{ix})")
                prev_t = t_inv
                self.assertGreater(rho, 0.0)
                self.assertGreaterEqual(e_gpa, 0.0)
                self.assertTrue(0.0 <= nu < 0.5)
                self.assertGreater(k_val, 0.0)
                self.assertLessEqual(
                    abs((f_liq + f1 + f2 + f3) - 1.0),
                    0.02,
                    f"{card_id}: phase partition of unity violated at ({iy},{ix})",
                )

        # Round-trip T(H(T)) error <= 5.0 K
        max_err = 0.0
        for iy in sorted({0, lut.height // 2, lut.height - 1}):
            for ix in range(1, lut.width - 1, 4):
                t_true = lut.t_min + (ix / (lut.width - 1)) * (lut.t_max - lut.t_min)
                h_j = lut.texel(0, iy, ix)[0] * h_scale
                u_h = max(0.0, min(1.0, (h_j - lut.h_min) / (lut.h_max - lut.h_min)))
                f_idx = u_h * (lut.width - 1)
                i0 = int(math.floor(f_idx))
                i1 = min(lut.width - 1, i0 + 1)
                frac = f_idx - i0
                t_est = (1.0 - frac) * lut.texel(0, iy, i0)[1] + frac * lut.texel(0, iy, i1)[1]
                max_err = max(max_err, abs(t_est - t_true))
        self.assertLessEqual(max_err, 5.0, f"{card_id}: LUT T(H(T)) max error {max_err:.2f} K > 5.0 K")

    def test_cli_generate_all_diverse_fast_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "cards"
            rc = cp.main(["--generate-all-diverse", "--out-root", str(out_root), "--width", "64", "--no-train-mlp"])
            self.assertEqual(rc, 0)
            for cid in self.DIVERSE_IDS:
                cdir = out_root / cid
                self.assertEqual(cp.validate_card_directory(cdir), [], f"Temp validation failed for {cid}")
                self.assertEqual(cp.main(["--validate", str(cdir)]), 0)

    def test_repo_11_diverse_cards_abi_and_trained_mlps(self) -> None:
        import train_kinetics_mlp as tkm

        for cid in self.DIVERSE_IDS:
            cdir = REPO_ROOT / "cards" / cid
            if not cdir.is_dir():
                self.skipTest(f"cards/{cid} not yet generated")
            self.assertEqual(cp.validate_card_directory(cdir), [], f"cards/{cid} failed validation")

            # Strict ALUT binary invariants
            lut_blob = (cdir / "thermo_lut.bin").read_bytes()
            self.assertEqual(lut_blob[0:4], b"ALUT")
            lut = cp.unpack_thermo_lut(lut_blob)
            self._assert_lut_abi_invariants(lut, cid)

            # Strict AMLP binary & quantitative QAT ablation invariants
            mlp_blob = (cdir / "kinetics_mlp.bin").read_bytes()
            self.assertEqual(mlp_blob[0:4], b"AMLP")
            self.assertEqual(len(mlp_blob), 1520, f"{cid}: AMLP size must be 1520 B")
            mlp = cp.unpack_kinetics_mlp(mlp_blob)
            self.assertEqual(cp.validate_kinetics_mlp(mlp), [])
            self.assertTrue(bool(mlp.flags & cp.AMLP_FLAG_RESIDUAL_ENABLED), f"{cid}: residual flag not set")
            for li, layer in enumerate(mlp.layers):
                self.assertGreater(max(abs(w) for w in layer.weights), 1e-2, f"{cid} layer {li} zeroed")

            spec = tkm.get_alloy_spec(cid)
            x_val, y_val = tkm.generate_physics_dataset(spec, 128, 1200 + len(cid))
            metrics = tkm._compute_ablation_metrics(spec, mlp, x_val, y_val)
            self.assertTrue(metrics["ood_all_finite"], f"{cid}: OOD finite check failed")
            self.assertTrue(metrics["ood_all_bounded"], f"{cid}: OOD bounded check failed")
            self.assertGreater(
                metrics["mae_reduction_pct"],
                35.0,
                f"{cid}: trained MLP MAE reduction too small: {metrics['mae_reduction_pct']:.1f}%",
            )

            # Card JSON Born stability check if cubic_Cij_alpha_GPa present
            card = json.loads((cdir / "card.json").read_text(encoding="utf-8"))
            self.assertEqual(card["kind"], "solid")
            cij = card.get("elasticity_eos", {}).get("cubic_Cij_alpha_GPa")
            if cij is not None:
                c11, c12, c44 = cij["C11"], cij["C12"], cij["C44"]
                self.assertTrue(c11 > 0 and c44 > 0 and (c11 - c12) > 0 and (c11 + 2.0 * c12) > 0)

    def test_diverse_cards_physical_anisotropy_and_domain_probes(self) -> None:
        import train_kinetics_mlp as tkm

        def probe_ry(cid: str, raw: list[float]) -> float:
            mlp = cp.unpack_kinetics_mlp((REPO_ROOT / "cards" / cid / "kinetics_mlp.bin").read_bytes())
            return tkm._decode_shader_outputs(mlp.evaluate(raw))[6]

        # 1. FDM polymers: Z-layer knockdown via (n.e_max)^2 + T_g drop
        fdm_targets = {
            "pla_fdm": (0.15, 333.0, 28.0 / 58.0),
            "petg_fdm": (0.50, 353.0, 34.0 / 50.0),
            "abs_fdm": (0.50, 378.0, 24.0 / 44.0),
            "pa_cf_fdm": (15.0, 343.0, 35.0 / 95.0),
        }
        for cid, (x_ref, t_g, exp_ratio) in fdm_targets.items():
            if not (REPO_ROOT / "cards" / cid).is_dir():
                self.skipTest(f"cards/{cid} not generated")
            xy_in = [293.15, 0.0, x_ref, 0.0, 0.85, 0.15, 3.0, 22.0, 0.0, -6.0, 0.0, 0.05, 0.0, 0.8, 0.0, 0.0]
            z_in = list(xy_in)
            z_in[14] = 1.0
            hot_in = list(xy_in)
            hot_in[0] = t_g + 40.0
            ry_xy = probe_ry(cid, xy_in)
            ry_z = probe_ry(cid, z_in)
            ry_hot = probe_ry(cid, hot_in)
            ratio_eff = (1.0 + ry_z) / max(1.0 + ry_xy, 0.1)
            self.assertAlmostEqual(
                ratio_eff,
                exp_ratio,
                delta=0.14,
                msg=f"{cid}: Z/XY strength ratio {ratio_eff:.3f} vs target {exp_ratio:.3f}",
            )
            self.assertLess(ry_hot, ry_xy - 0.35, f"{cid}: missing sharp yield drop above T_g")

        # 2. Woods: huge parallel vs cross-grain cleavage contrast + spruce soundboard radiation ratio
        for cid in ("oak_wood", "spruce_wood"):
            if not (REPO_ROOT / "cards" / cid).is_dir():
                self.skipTest(f"cards/{cid} not generated")
            perp_in = [293.15, 0.0, 12.0, 0.0, 0.98, 0.02, 3.4, 21.0, 0.0, -6.0, 0.0, 0.05, 0.0, 0.9, 0.0, 0.0]
            par_in = list(perp_in)
            par_in[14] = 1.0
            ry_perp = probe_ry(cid, perp_in)
            ry_par = probe_ry(cid, par_in)
            ratio_grain = (1.0 + ry_par) / max(1.0 + ry_perp, 0.05)
            self.assertGreater(ratio_grain, 8.0, f"{cid}: parallel/perp ratio {ratio_grain:.2f} too small")

        oak_card = json.loads((REPO_ROOT / "cards" / "oak_wood" / "card.json").read_text(encoding="utf-8"))
        spruce_card = json.loads((REPO_ROOT / "cards" / "spruce_wood" / "card.json").read_text(encoding="utf-8"))
        self.assertLess(
            spruce_card["fracture_acoustics"]["internal_friction_Q_inv_solid"],
            oak_card["fracture_acoustics"]["internal_friction_Q_inv_solid"],
        )

        # 3. Industrial porcelain vs handmade stoneware acoustic & porosity contrast
        porc = json.loads((REPO_ROOT / "cards" / "porcelain_industrial" / "card.json").read_text(encoding="utf-8"))
        stone = json.loads((REPO_ROOT / "cards" / "stoneware_handmade" / "card.json").read_text(encoding="utf-8"))
        self.assertLess(porc["reference_state"]["porosity_pct"], 0.5)
        self.assertAlmostEqual(stone["reference_state"]["porosity_pct"], 5.0, places=1)
        self.assertGreater(porc["reference_state"]["E_Pa"], stone["reference_state"]["E_Pa"])
        self.assertLess(
            porc["fracture_acoustics"]["internal_friction_Q_inv_solid"],
            stone["fracture_acoustics"]["internal_friction_Q_inv_solid"],
        )

        # 4. Stainless 304 work hardening (215 -> ~580 MPa)
        ss_low = [293.15, 0.0, 18.5, 0.95, 0.0, 0.05, 3.3, 25.0, 0.0, -4.0, 0.0, 0.2, 0.0, 0.2, 0.33, 0.0]
        ss_hi = list(ss_low)
        ss_hi[8] = 0.45
        ss_hi[4] = 0.55
        ss_hi[3] = 0.40
        self.assertGreater(probe_ry("stainless_304", ss_hi) - probe_ry("stainless_304", ss_low), 1.0)

        # 5. Li-ion NMC811 cathode: SoC x_Li in [0.20, 1.00], dV/V = -4.5%, G_c = 12 J/m^2, runaway ~470 K
        nmc = json.loads((REPO_ROOT / "cards" / "nmc811_cathode" / "card.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(nmc["phase_kinetics"]["bain_eigenstrain_vol_frac"], -0.045, places=4)
        self.assertAlmostEqual(nmc["fracture_acoustics"]["Gc_J_m2"], 12.0, places=2)
        self.assertAlmostEqual(nmc["combustion"]["ignition_temp_K"], 470.0, places=1)
        nmc_lut = cp.unpack_thermo_lut((REPO_ROOT / "cards" / "nmc811_cathode" / "thermo_lut.bin").read_bytes())
        self.assertAlmostEqual(nmc_lut.x_min, 0.20, places=4)
        self.assertAlmostEqual(nmc_lut.x_max, 1.00, places=4)
        nmc_cool = [293.15, 0.0, 0.80, 0.95, 0.05, 0.0, 2.0, 23.0, 0.0, -6.0, 0.0, 0.1, 0.0, 0.8, 0.0, 0.0]
        nmc_hot = list(nmc_cool)
        nmc_hot[0] = 600.0
        nmc_hot[2] = 0.25
        self.assertLess(probe_ry("nmc811_cathode", nmc_hot), probe_ry("nmc811_cathode", nmc_cool) - 0.35)


class TestExtendedPolymerSuiteAndTiers(unittest.TestCase):
    EXTENDED_POLYMER_IDS = (
        "pla_white_tio2_fdm",
        "pla_matte_fdm",
        "pla_silk_fdm",
        "pla_black_cb_fdm",
        "asa_fdm",
        "pa12_fdm",
        "pc_fdm",
        "tpu_95a_fdm",
    )

    def test_repo_8_extended_polymers_and_1x_2x_3x_fp16_tiers(self) -> None:
        all_12 = ("pla_fdm", "petg_fdm", "abs_fdm", "pa_cf_fdm") + self.EXTENDED_POLYMER_IDS
        for cid in all_12:
            cdir = REPO_ROOT / "cards" / cid
            if not cdir.is_dir():
                self.skipTest(f"cards/{cid} not generated")
            self.assertEqual(cp.validate_card_directory(cdir), [], f"cards/{cid} failed validation")
            for fname, exp_bytes, exp_h in (
                ("kinetics_mlp_1x.bin", 1520, 16),
                ("kinetics_mlp_2x.bin", 2576, 24),
                ("kinetics_mlp_3x.bin", 3888, 32),
            ):
                p = cdir / fname
                self.assertTrue(p.is_file(), f"Missing {cid}/{fname}")
                blob = p.read_bytes()
                self.assertEqual(len(blob), exp_bytes, f"{cid}/{fname} size mismatch")
                mlp = cp.unpack_kinetics_mlp(blob)
                self.assertEqual(mlp.hidden_dim, exp_h)
                self.assertEqual(cp.validate_kinetics_mlp(mlp), [])
                self.assertTrue(bool(mlp.flags & cp.AMLP_FLAG_RESIDUAL_ENABLED))


class TestColabNotebooks(unittest.TestCase):
    def test_notebooks_valid_json_and_python_syntax(self) -> None:
        for nb_name in ("fe_c_baker.ipynb", "csp_alloy_baker.ipynb", "cu_sn_baker.ipynb"):
            nb_path = BAKER_DIR / nb_name
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            self.assertIn("cells", nb)
            cells = nb["cells"]
            code_cells = [c for c in cells if c.get("cell_type") == "code"]
            md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
            self.assertGreaterEqual(len(code_cells), 5, f"{nb_name} has too few code cells")
            self.assertGreaterEqual(len(md_cells), 4, f"{nb_name} has too few markdown cells")
            for idx, cell in enumerate(code_cells):
                src = "".join(cell.get("source", []))
                # Strip Colab shell/line magics if any before ast.parse
                py_lines = [
                    line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))
                ]
                ast.parse("\n".join(py_lines), filename=f"{nb_name}:cell[{idx}]")


if __name__ == "__main__":
    unittest.main()
