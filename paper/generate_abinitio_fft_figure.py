#!/usr/bin/env python3
"""
Pure-stdlib Publication-Grade 4-Panel Vector SVG Figure Generator for:
  Live Ab-Initio (MACE-MPA-0 CI-NEB / GSFE / NPT-MD) +
  Full-Field 16^3/24^3 3D Voronoi Spectral-FFT JAX-CPFEM -> 1.52 KB FP16 AMLP Distillation.

Reads:
  - paper/data/colab_abinitio_v2_deep.json
  - paper/data/colab_fft_cpfem_v2_results.json
  - paper/data/colab_fft_direct_proof.json

Writes:
  - paper/figures/abinitio_fft_cpfem.svg
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

PAPER_DIR = Path(__file__).resolve().parent
DATA_DIR = PAPER_DIR / "data"
OUT_SVG = PAPER_DIR / "figures" / "abinitio_fft_cpfem.svg"


class Svg:
    def __init__(self, w: int, h: int, title: str):
        self.w, self.h = w, h
        self.p = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{xml_escape(title)}">',
            f"  <title>{xml_escape(title)}</title>",
            "  <defs><style><![CDATA[",
            "    .bg { fill: #ffffff; }",
            "    .panel { fill: #fbfcfd; stroke: #d8dee6; stroke-width: 1; }",
            "    .title { font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif; font-size: 15px; font-weight: 700; fill: #1a2433; }",
            "    .sub { font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif; font-size: 11px; fill: #4a5568; }",
            "    .plbl { font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif; font-size: 11px; font-weight: 700; fill: #1e293b; }",
            "    .albl { font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif; font-size: 10px; font-weight: 600; fill: #334155; }",
            "    .tick { font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif; font-size: 9.5px; fill: #475569; }",
            "    .val { font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif; font-size: 9px; font-weight: 700; fill: #1e293b; }",
            "    .leg { font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif; font-size: 9.5px; fill: #334155; }",
            "    .grid { stroke: #e2e8f0; stroke-width: 0.9; stroke-dasharray: 3,3; }",
            "    .axis { stroke: #475569; stroke-width: 1.2; }",
            "  ]]></style></defs>",
            f'  <rect class="bg" x="0" y="0" width="{w}" height="{h}" />',
        ]

    def add(self, s: str):
        self.p.append("  " + s)

    def rect(self, x, y, w, h, fill, stroke="none", sw=0.0, rx=0.0, op=1.0):
        st = f' stroke="{stroke}" stroke-width="{sw:.2f}"' if stroke != "none" else ""
        rxs = f' rx="{rx:.2f}"' if rx > 0 else ""
        ops = f' fill-opacity="{op:.2f}"' if op < 1.0 else ""
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(w,0):.2f}" height="{max(h,0):.2f}" fill="{fill}"{st}{rxs}{ops} />')

    def line(self, x1, y1, x2, y2, cls="", stroke=None, sw=None, dash=None):
        c = f' class="{cls}"' if cls else ""
        s = f' stroke="{stroke}"' if stroke else ""
        w = f' stroke-width="{sw:.2f}"' if sw is not None else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}"{c}{s}{w}{d} />')

    def poly(self, pts, stroke, sw=2.0, dash=None):
        ps = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<polyline points="{ps}" fill="none" stroke="{stroke}" stroke-width="{sw:.2f}"{d} />')

    def circ(self, cx, cy, r, fill, stroke="#ffffff", sw=1.1):
        self.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" />')

    def text(self, x, y, txt, cls="tick", anchor="start", fill=None, rot=None):
        f = f' fill="{fill}"' if fill else ""
        r = f' transform="rotate({rot:.1f} {x:.2f} {y:.2f})"' if rot is not None else ""
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" class="{cls}" text-anchor="{anchor}"{f}{r}>{xml_escape(txt)}</text>')

    def render(self) -> str:
        return "\n".join(self.p + ["</svg>", ""])


def main() -> int:
    ab = json.loads((DATA_DIR / "colab_abinitio_v2_deep.json").read_text(encoding="utf-8"))
    fft_res = json.loads((DATA_DIR / "colab_fft_cpfem_v2_results.json").read_text(encoding="utf-8"))
    proof = json.loads((DATA_DIR / "colab_fft_direct_proof.json").read_text(encoding="utf-8"))

    W, H = 980, 680
    svg = Svg(W, H, "Ab-Initio MACE-MPA-0 and Full-Field 3D Voronoi Spectral-FFT CPFEM to 1.52 KB FP16 AMLP")

    svg.text(W / 2, 24, "Live Ab-Initio (MACE-MPA-0) + Full-Field 3D Spectral-FFT CPFEM -> 1.52 KB FP16 Material Cards", cls="title", anchor="middle")
    svg.text(W / 2, 40, "NVIDIA A100-40GB: CI-NEB Diffusion, Exact GSFE, NPT MD, 16^3/24^3 Voronoi FFT-CPFEM (eq_res <= 5e-4), and 42/42 RTX 3070 Ti Verification", cls="sub", anchor="middle")

    # =========================================================================
    # Panel (a): Exact MACE-MPA-0 GSFE Curves (B2 [001] vs [111] APB + Cu [112])
    # =========================================================================
    px, py, pw, ph = 18, 54, 466, 294
    svg.add(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" />')
    svg.text(px + 14, py + 20, "(a) Live MACE-MPA-0 GSFE: B2 FeTi [001] vs. [111] APB Locking", cls="plbl")

    al, ar, at, ab_y = px + 54, px + pw - 18, py + 44, py + ph - 44
    ym = 1.85
    def xa(u): return al + u * (ar - al)
    def ya(g): return ab_y - (g / ym) * (ab_y - at)

    for tv in (0.0, 0.5, 1.0, 1.5):
        yy = ya(tv)
        svg.line(al, yy, ar, yy, cls="grid")
        svg.text(al - 7, yy + 3.5, f"{tv:.1f}", anchor="end")
    for uv in (0.0, 0.25, 0.5, 0.75, 1.0):
        xx = xa(uv)
        svg.line(xx, at, xx, ab_y, cls="grid")
        svg.text(xx, ab_y + 14, f"{uv:.2f}", anchor="middle")
    svg.line(al, at, al, ab_y, cls="axis")
    svg.line(al, ab_y, ar, ab_y, cls="axis")
    svg.text(px + 15, (at + ab_y) / 2, "GSFE gamma(u) [J/m^2]", cls="albl", anchor="middle", rot=-90)
    svg.text((al + ar) / 2, ab_y + 30, "Normalized Burgers Displacement u / b", cls="albl", anchor="middle")

    g_001 = ab["gsfe"]["FeTi_B2_110_001_exact"]
    g_111 = ab["gsfe"]["FeTi_B2_110_111_APB"]
    g_cu = ab["gsfe"]["Cu_fcc_111_112"]

    curves = [
        (g_001["u_frac"], g_001["gamma_J_m2"], "#2b7a5b", None, "FeTi B2 (110)[001] easy (b=2.96 A, returns to 0)"),
        (g_111["u_frac"], g_111["gamma_J_m2"], "#dc2626", "5,3", "FeTi B2 (110)[111] APB (gamma_APB = 1.01 J/m^2!)"),
        (g_cu["u_frac"], g_cu["gamma_J_m2"], "#c86d1f", None, "Cu FCC (111)[112] (gamma_isf = 28.5 mJ/m^2)"),
    ]
    for u_l, g_l, col, dsh, _ in curves:
        pts = [(xa(u), ya(g)) for u, g in zip(u_l, g_l)]
        svg.poly(pts, col, sw=2.2, dash=dsh)
        for x0, y0 in pts:
            svg.circ(x0, y0, 3.0, col)

    # Annotate APB energy at u=1.0
    svg.rect(ar - 132, ya(1.01) - 10, 126, 17, fill="#fef2f2", stroke="#dc2626", sw=0.8, rx=4)
    svg.text(ar - 69, ya(1.01) + 2, "APB = 1.009 J/m^2", cls="val", anchor="middle", fill="#991b1b")

    # Compact legend top-left
    ly = py + 36
    for col, dsh, lbl in [("#2b7a5b", None, "B2 [001]"), ("#dc2626", "4,2", "B2 [111] APB"), ("#c86d1f", None, "Cu [112]")]:
        svg.line(al + 6, ly, al + 22, ly, stroke=col, sw=2.2, dash=dsh)
        svg.text(al + 26, ly + 3.5, lbl, cls="leg")
        al_off = 96 if "APB" in lbl else 74
        al += al_off
    al = px + 54  # restore

    # =========================================================================
    # Panel (b): Live MACE-MPA-0 CI-NEB Self-Diffusion Q_diff = E_vf + E_m
    # =========================================================================
    px2, py2, pw2, ph2 = 496, 54, 466, 294
    svg.add(f'<rect class="panel" x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" rx="6" />')
    svg.text(px2 + 14, py2 + 20, "(b) Ab-Initio CI-NEB Self-Diffusion Q_diff = E_v^f + E_m [eV]", cls="plbl")

    bl, br, bt, bb = px2 + 54, px2 + pw2 - 18, py2 + 52, py2 + ph2 - 44
    ym_b = 6.5
    def yb(v): return bb - (v / ym_b) * (bb - bt)

    for tv in (0, 1, 2, 3, 4, 5, 6):
        yy = yb(float(tv))
        svg.line(bl, yy, br, yy, cls="grid")
        svg.text(bl - 7, yy + 3.5, f"{tv}", anchor="end")
    svg.line(bl, bt, bl, bb, cls="axis")
    svg.line(bl, bb, br, bb, cls="axis")
    svg.text(px2 + 15, (bt + bb) / 2, "Activation Energy [eV]", cls="albl", anchor="middle", rot=-90)

    # Legend
    svg.rect(bl + 4, py2 + 31, 10, 10, fill="#1f4e79", rx=1.5)
    svg.text(bl + 18, py2 + 39.5, "Vacancy Formation E_v^f", cls="leg")
    svg.rect(bl + 160, py2 + 31, 10, 10, fill="#60a5fa", rx=1.5)
    svg.text(bl + 174, py2 + 39.5, "CI-NEB Migration E_m", cls="leg")
    svg.circ(bl + 302, py2 + 36, 4.0, "#dc2626")
    svg.text(bl + 310, py2 + 39.5, "Exp. Q_diff", cls="leg")

    neb_items = [
        ("Al_fcc", "Al (FCC)", 1.28),
        ("Cu_fcc", "Cu (FCC)", 1.97),
        ("Fe_bcc", "Fe (BCC)", 2.95),
        ("FeTi_B2_Fe", "FeTi (B2)", None),
    ]
    gw = (br - bl) / len(neb_items)
    bw = 42.0
    for i, (k, lbl, exp_q) in enumerate(neb_items):
        d = ab["ci_neb_diffusion"][k]
        evf, em, qd = d["E_vf_eV"], d["E_m_eV"], d["Q_diff_eV"]
        cx = bl + (i + 0.5) * gw
        y_vf = yb(evf)
        y_tot = yb(qd)
        svg.rect(cx - bw / 2, y_vf, bw, bb - y_vf, fill="#1f4e79", rx=1.5)
        svg.rect(cx - bw / 2, y_tot, bw, y_vf - y_tot, fill="#60a5fa", rx=1.5)
        val_y = y_tot - 6
        if exp_q is not None:
            ye = yb(exp_q)
            if abs(ye - y_tot) < 16:
                val_y = min(y_tot, ye) - 9
            svg.circ(cx, ye, 4.2, "#dc2626")
            svg.text(cx + 25, ye + 3, f"exp {exp_q:.2f}", cls="tick", fill="#b91c1c")
        svg.text(cx, val_y, f"{qd:.2f} eV", cls="val", anchor="middle")
        svg.text(cx, bb + 15, lbl, cls="albl", anchor="middle")
        svg.text(cx, bb + 28, f"({evf:.2f}+{em:.2f})", cls="tick", anchor="middle")

    # =========================================================================
    # Panel (c): Full-Field 16^3 & 24^3 3D Voronoi Spectral-FFT CPFEM Stress-Strain
    # =========================================================================
    px3, py3, pw3, ph3 = 18, 362, 466, 302
    svg.add(f'<rect class="panel" x="{px3}" y="{py3}" width="{pw3}" height="{ph3}" rx="6" />')
    svg.text(px3 + 14, py3 + 20, "(c) Full-Field 3D Voronoi Spectral-FFT CPFEM (16^3 & 24^3 RVE, A100)", cls="plbl")

    cl, cr, ct, cb = px3 + 54, px3 + pw3 - 18, py3 + 48, py3 + ph3 - 44
    xm_c, ym_c = 8.2, 1400.0
    def xc(e_pct): return cl + (e_pct / xm_c) * (cr - cl)
    def yc(s): return cb - (s / ym_c) * (cb - ct)

    for tv in (0, 300, 600, 900, 1200):
        yy = yc(float(tv))
        svg.line(cl, yy, cr, yy, cls="grid")
        svg.text(cl - 7, yy + 3.5, f"{tv}", anchor="end")
    for ev in (0, 2, 4, 6, 8):
        xx = xc(float(ev))
        svg.line(xx, ct, xx, cb, cls="grid")
        svg.text(xx, cb + 14, f"{ev}%", anchor="middle")
    svg.line(cl, ct, cl, cb, cls="axis")
    svg.line(cl, cb, cr, cb, cls="axis")
    svg.text(px3 + 15, (ct + cb) / 2, "Macroscopic Stress sigma_vM [MPa]", cls="albl", anchor="middle", rot=-90)
    svg.text((cl + cr) / 2, cb + 30, "Applied Macroscopic Strain (%)", cls="albl", anchor="middle")

    eps_pct = [0.5 * (k + 1) for k in range(16)]
    fft_curves = [
        (proof["true_si_fft_16"]["fe_ti_compression"]["vm_stress_MPa"], "#2b7a5b", None, "FeTi Comp 16^3 (1284 MPa, 0%)"),
        (proof["mesh_convergence_24"]["fe_c"]["vm_stress_MPa"], "#1f4e79", None, "Fe-C 24^3 (64 gr., 529 MPa)"),
        (proof["true_si_fft_16"]["fe_ti_tension_cleavage"]["vm_stress_MPa"], "#dc2626", "5,3", "FeTi Tens 16^3 (413 MPa, 100%)"),
        (proof["true_si_fft_16"]["stainless_304"]["vm_stress_MPa"], "#7c3aed", None, "304 SS TRIP 16^3 (405 MPa)"),
        (proof["true_si_fft_16"]["cu_sn_bronze"]["vm_stress_MPa"], "#c86d1f", None, "Cu-Sn Bronze 16^3 (282 MPa)"),
    ]
    for s_l, col, dsh, _ in fft_curves:
        pts = [(xc(e), yc(s)) for e, s in zip(eps_pct, s_l)]
        svg.poly(pts, col, sw=2.1, dash=dsh)

    # Clean floating legend placed inside the completely empty 640-960 MPa band (zero curve collisions!)
    leg_x, leg_y, leg_w, leg_h = cl + 6, yc(955.0), 382, 56
    svg.rect(leg_x, leg_y, leg_w, leg_h, fill="#ffffff", stroke="#cbd5e1", sw=0.9, rx=4, op=0.95)
    for idx, (_, col, dsh, lbl) in enumerate(fft_curves):
        col_i = idx % 2
        row_i = idx // 2
        lx0 = leg_x + 7 + col_i * 194
        ly0 = leg_y + 13 + row_i * 17
        svg.line(lx0, ly0, lx0 + 14, ly0, stroke=col, sw=2.2, dash=dsh)
        svg.text(lx0 + 18, ly0 + 3, lbl, cls="tick", fill=col)

    svg.rect(cl + 6, ct + 4, 214, 16, fill="#e6f4ea", stroke="#2b7a5b", sw=0.8, rx=4)
    svg.text(cl + 113, ct + 15, "eq_res = 2.3e-5..5.1e-4 | K99 = 1.8-2.2x", cls="val", anchor="middle", fill="#1b5e43")

    # =========================================================================
    # Panel (d): 5-Card FP16 AMLP Distillation + Unseen Non-Proportional Speedup
    # =========================================================================
    px4, py4, pw4, ph4 = 496, 362, 466, 302
    svg.add(f'<rect class="panel" x="{px4}" y="{py4}" width="{pw4}" height="{ph4}" rx="6" />')
    svg.text(px4 + 14, py4 + 20, "(d) 1.52 KB FP16 AMLP: 5-Card CPFEM/Ab-Initio Error Reduction", cls="plbl")

    dl, dr, dt, db = px4 + 54, px4 + pw4 - 18, py4 + 54, py4 + ph4 - 66
    ym_d = 0.62
    def yd(v): return db - (v / ym_d) * (db - dt)

    for tv in (0.0, 0.2, 0.4, 0.6):
        yy = yd(tv)
        svg.line(dl, yy, dr, yy, cls="grid")
        svg.text(dl - 7, yy + 3.5, f"{tv:.1f}", anchor="end")
    svg.line(dl, dt, dl, db, cls="axis")
    svg.line(dl, db, dr, db, cls="axis")
    svg.text(px4 + 15, (dt + db) / 2, "Held-Out Yield r_y MAE", cls="albl", anchor="middle", rot=-90)

    svg.rect(dl + 4, py4 + 31, 10, 10, fill="#cbd5e1", rx=1.5)
    svg.text(dl + 18, py4 + 39.5, "Analytic Backbone", cls="leg")
    svg.rect(dl + 134, py4 + 31, 10, 10, fill="#1f4e79", rx=1.5)
    svg.text(dl + 148, py4 + 39.5, "+1.52 KB FP16 AMLP (100% OOD Safe)", cls="leg")

    reps = fft_res["distillation_reports"]
    short_lbl = {"fe_c": "Fe-C", "cu_sn_bronze": "Cu-Sn", "fe_ti": "Fe-Ti", "stainless_304": "304 SS", "nmc811_cathode": "NMC811"}
    cols_d = {"fe_c": "#1f4e79", "cu_sn_bronze": "#c86d1f", "fe_ti": "#2b7a5b", "stainless_304": "#7c3aed", "nmc811_cathode": "#0284c7"}
    gw_d = (dr - dl) / len(reps)
    bw_d = 22.0
    for i, r in enumerate(reps):
        aid = r["alloy_id"]
        cx = dl + (i + 0.5) * gw_d
        y_off = yd(r["backbone_yield_mae"])
        y_on = yd(r["mlp_yield_mae"])
        svg.rect(cx - bw_d - 2, y_off, bw_d, db - y_off, fill="#cbd5e1", stroke="#64748b", sw=0.6, rx=2)
        svg.rect(cx + 2, y_on, bw_d, db - y_on, fill=cols_d[aid], rx=2)
        svg.text(cx + 2 + bw_d / 2, y_on - 4, f"{r['mlp_yield_mae']:.3f}", cls="val", anchor="middle", fill=cols_d[aid])
        svg.text(cx, y_off - 5, f"-{r['mae_reduction_pct']:.1f}%", cls="val", anchor="middle", fill="#1b5e43")
        svg.text(cx, db + 15, short_lbl[aid], cls="albl", anchor="middle")

    # Bottom callout banner inside panel (d) with unseen non-proportional FFT-CPFEM speedup & correlation!
    fe_p = proof["unseen_nonproportional_proof"]["fe_c"]
    cu_p = proof["unseen_nonproportional_proof"]["cu_sn_bronze"]
    svg.rect(dl, db + 24, dr - dl, 32, fill="#eff6ff", stroke="#2563eb", sw=0.9, rx=5)
    svg.text(
        (dl + dr) / 2,
        db + 37,
        f"Unseen Non-Proportional Full-Field FFT-CPFEM Paths (Hot Forge -> Quench -> Cold Shear):",
        cls="val",
        anchor="middle",
        fill="#1e3a8a",
    )
    svg.text(
        (dl + dr) / 2,
        db + 50,
        f"Fe-C r={fe_p['trajectory_pearson_r']:.4f} (1.80% shape err) | Cu-Sn r={cu_p['trajectory_pearson_r']:.4f} (3.02%) | 7.2M-9.1M x Speedup",
        cls="val",
        anchor="middle",
        fill="#1d4ed8",
    )

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(svg.render(), encoding="utf-8")
    ET.parse(OUT_SVG)
    print(f"[OK] Generated and validated XML -> {OUT_SVG} ({OUT_SVG.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
