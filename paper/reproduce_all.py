#!/usr/bin/env python3
"""
1-Command Reproducibility & Vector Asset Generator for:
  "From Atoms to Acoustics: Real-Time 3D Thermomechanical Metallurgy
   via Distilled Microstructure Material Cards"

Pure Python 3 standard-library implementation (ZERO matplotlib/numpy required).

Capabilities:
  1. --run-live:
       Invokes compiled Release binaries (`verify_pareto --csv=paper/data/pareto.csv`,
       optional `verify_audio`, and `living_blade` autoplay screenshots) to regenerate
       live GPU metrics, WAV clips, and PNG showcase stills.
  2. --dry-run-from-verified / --from-csv <path>:
       Writes/loads the exact verified RTX 3070 Ti CSV dataset (`paper/data/pareto.csv`)
       and deterministically renders publication-grade vector SVG charts:
         - paper/figures/mlp_ablation.svg
         - paper/figures/pareto_frontier.svg
  3. --self-check:
       Generates verified CSV + both SVG figures, validates XML well-formedness via
       `xml.etree.ElementTree`, and runs strict LaTeX/BibTeX structural integrity
       checks on `paper/manuscript.tex` and `paper/references.bib` (balanced braces,
       matched environments, 100% citation key resolution, zero placeholder tokens).

Usage:
  python paper/reproduce_all.py --self-check
  python paper/reproduce_all.py --dry-run-from-verified
  python paper/reproduce_all.py --from-csv paper/data/pareto.csv
  python paper/reproduce_all.py --run-live --with-demos
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
DATA_DIR = PAPER_DIR / "data"
FIGURES_DIR = PAPER_DIR / "figures"
DEFAULT_CSV = DATA_DIR / "pareto.csv"


# =============================================================================
# Strictly Verified RTX 3070 Ti Dataset (CTest 42/42 PASS on engine-3d-unified)
# Exact values captured from `baker/train_kinetics_mlp.py` and
# `build/Release/verify_pareto.exe --validate`.
# =============================================================================

@dataclass(frozen=True)
class OfflineAblationRow:
    alloy: str
    label: str
    phase_mae_off: float
    phase_mae_on: float
    yield_mae_off: float
    yield_mae_on: float
    total_mae_off: float
    total_mae_on: float
    mae_red_pct: float
    total_rmse_off: float
    total_rmse_on: float
    rmse_red_pct: float


VERIFIED_OFFLINE_ABLATION: Tuple[OfflineAblationRow, ...] = (
    OfflineAblationRow(
        alloy="fe_c",
        label="Fe-C Steel",
        phase_mae_off=0.1176,
        phase_mae_on=0.0307,
        yield_mae_off=0.5316,
        yield_mae_on=0.0709,
        total_mae_off=0.2237,
        total_mae_on=0.0515,
        mae_red_pct=77.0,
        total_rmse_off=0.3628,
        total_rmse_on=0.1059,
        rmse_red_pct=70.8,
    ),
    OfflineAblationRow(
        alloy="cu_sn_bronze",
        label="Cu-Sn Bronze",
        phase_mae_off=0.1205,
        phase_mae_on=0.0151,
        yield_mae_off=0.4253,
        yield_mae_on=0.0431,
        total_mae_off=0.2683,
        total_mae_on=0.0199,
        mae_red_pct=92.6,
        total_rmse_off=0.3592,
        total_rmse_on=0.0333,
        rmse_red_pct=90.7,
    ),
    OfflineAblationRow(
        alloy="fe_ti",
        label="Fe-Ti (Tier-2)",
        phase_mae_off=0.1367,
        phase_mae_on=0.0277,
        yield_mae_off=0.4240,
        yield_mae_on=0.0679,
        total_mae_off=0.2666,
        total_mae_on=0.0295,
        mae_red_pct=88.9,
        total_rmse_off=0.3571,
        total_rmse_on=0.0541,
        rmse_red_pct=84.9,
    ),
)

# Exact schema produced by apps/verify_pareto/main.cpp::writeCsvExport
CSV_HEADER = [
    "section",
    "alloy",
    "case",
    "mode",
    "count",
    "wall_ms_or_us_off",
    "speedup_or_us_on",
    "delta_us",
    "overhead_pct",
    "freq_hz",
    "freq_err_pct",
    "disp_mm",
    "disp_err_pct",
    "stress_mpa",
    "stress_err_pct",
    "max_micro_err",
    "max_ep_err",
]

VERIFIED_CSV_ROWS: Tuple[Tuple[str, ...], ...] = (
    # Live GPU FP16 AMLP overhead & CPU<->GPU parity (N = 16,384 3D particles)
    ("mlp_gpu", "fe_c", "AMLP", "AMLP_16x16x16x8", "16384", "130.86", "129.49", "-1.37", "-1.05", "0", "0", "0", "0", "0", "0", "1.90e-03", "8.48e-08"),
    ("mlp_gpu", "cu_sn_bronze", "AMLP", "AMLP_16x16x16x8", "16384", "109.03", "120.48", "11.46", "10.51", "0", "0", "0", "0", "0", "0", "1.93e-03", "8.24e-08"),
    ("mlp_gpu", "fe_ti", "AMLP", "AMLP_16x16x16x8", "16384", "109.26", "119.02", "9.76", "8.94", "0", "0", "0", "0", "0", "0", "1.95e-03", "8.66e-08"),
    # Mode A (Reference 3D Explicit SI MPM, 55,296 particles) vs Mode B (QM6/EAS-9) Pareto
    ("pareto", "fe_c", "3D Axial", "Mode A (3D MPM Ref)", "55296", "618.83", "1.0", "0", "0", "17936.1", "0.00", "0.0044", "0.00", "20.29", "0.00", "0", "0"),
    ("pareto", "fe_c", "3D Axial", "Mode B (QM6/EAS-9)", "351", "7.32", "84.6", "0", "0", "17998.8", "0.35", "0.0044", "0.29", "19.82", "2.30", "0", "0"),
    ("pareto", "fe_c", "3D Flexural", "Mode A (3D MPM Ref)", "55296", "1209.41", "1.0", "0", "0", "5647.2", "0.00", "0.0197", "0.00", "30.56", "0.00", "0", "0"),
    ("pareto", "fe_c", "3D Flexural", "Mode B (QM6/EAS-9 Coarse)", "351", "8.60", "140.7", "0", "0", "5722.0", "1.32", "0.0202", "2.32", "26.92", "11.91", "0", "0"),
    ("pareto", "fe_c", "3D Flexural", "Mode B (QM6/EAS-9 Fine)", "1200", "41.89", "28.9", "0", "0", "5666.0", "0.33", "0.0204", "3.40", "27.05", "11.49", "0", "0"),
    ("pareto", "cu_sn_bronze", "3D Axial", "Mode A (3D MPM Ref)", "55296", "689.24", "1.0", "0", "0", "11822.9", "0.00", "0.0067", "0.00", "15.02", "0.00", "0", "0"),
    ("pareto", "cu_sn_bronze", "3D Axial", "Mode B (QM6/EAS-9)", "351", "5.84", "118.1", "0", "0", "11867.9", "0.38", "0.0067", "0.35", "14.69", "2.18", "0", "0"),
    ("pareto", "cu_sn_bronze", "3D Flexural", "Mode A (3D MPM Ref)", "55296", "1262.25", "1.0", "0", "0", "3722.2", "0.00", "0.0299", "0.00", "21.81", "0.00", "0", "0"),
    ("pareto", "cu_sn_bronze", "3D Flexural", "Mode B (QM6/EAS-9 Coarse)", "351", "8.73", "144.6", "0", "0", "3770.9", "1.31", "0.0306", "2.35", "21.06", "3.41", "0", "0"),
    ("pareto", "cu_sn_bronze", "3D Flexural", "Mode B (QM6/EAS-9 Fine)", "1200", "40.54", "31.1", "0", "0", "3733.1", "0.29", "0.0309", "3.45", "20.85", "4.37", "0", "0"),
    ("pareto", "fe_ti", "3D Axial", "Mode A (3D MPM Ref)", "55296", "613.81", "1.0", "0", "0", "19807.0", "0.00", "0.0040", "0.00", "18.60", "0.00", "0", "0"),
    ("pareto", "fe_ti", "3D Axial", "Mode B (QM6/EAS-9)", "351", "5.96", "103.0", "0", "0", "19873.6", "0.34", "0.0040", "0.22", "18.14", "2.46", "0", "0"),
    ("pareto", "fe_ti", "3D Flexural", "Mode A (3D MPM Ref)", "55296", "1160.49", "1.0", "0", "0", "6235.9", "0.00", "0.0179", "0.00", "27.42", "0.00", "0", "0"),
    ("pareto", "fe_ti", "3D Flexural", "Mode B (QM6/EAS-9 Coarse)", "351", "8.94", "129.8", "0", "0", "6319.5", "1.34", "0.0183", "2.20", "24.27", "11.49", "0", "0"),
    ("pareto", "fe_ti", "3D Flexural", "Mode B (QM6/EAS-9 Fine)", "1200", "40.41", "28.7", "0", "0", "6258.1", "0.36", "0.0185", "3.27", "24.49", "10.69", "0", "0"),
)


@dataclass
class MlpGpuRow:
    alloy: str
    particles: int
    us_off: float
    us_on: float
    delta_us: float
    overhead_pct: float
    max_micro_err: float
    max_ep_err: float

    @property
    def ns_per_particle(self) -> float:
        return (self.delta_us * 1000.0) / max(self.particles, 1)


@dataclass
class ParetoPoint:
    alloy: str
    case: str
    mode: str
    count: int
    wall_ms: float
    speedup: float
    freq_hz: float
    freq_err_pct: float
    disp_mm: float
    disp_err_pct: float
    stress_mpa: float
    stress_err_pct: float


ALLOY_LABELS: Dict[str, str] = {
    "fe_c": "Fe-C Steel",
    "cu_sn_bronze": "Cu-Sn Bronze",
    "fe_ti": "Fe-Ti (Tier-2)",
}

ALLOY_COLORS: Dict[str, str] = {
    "fe_c": "#1f4e79",          # Deep steel blue
    "cu_sn_bronze": "#c86d1f",  # Warm bell bronze
    "fe_ti": "#2b7a5b",         # Titanium teal
}


def write_verified_csv(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_HEADER)
        for row in VERIFIED_CSV_ROWS:
            writer.writerow(row)


def load_pareto_csv(csv_path: Path) -> Tuple[List[MlpGpuRow], List[ParetoPoint]]:
    mlp_rows: List[MlpGpuRow] = []
    pareto_rows: List[ParetoPoint] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            sec = r["section"].strip()
            if sec == "mlp_gpu":
                mlp_rows.append(
                    MlpGpuRow(
                        alloy=r["alloy"].strip(),
                        particles=int(float(r["count"])),
                        us_off=float(r["wall_ms_or_us_off"]),
                        us_on=float(r["speedup_or_us_on"]),
                        delta_us=float(r["delta_us"]),
                        overhead_pct=float(r["overhead_pct"]),
                        max_micro_err=float(r["max_micro_err"]),
                        max_ep_err=float(r["max_ep_err"]),
                    )
                )
            elif sec == "pareto":
                pareto_rows.append(
                    ParetoPoint(
                        alloy=r["alloy"].strip(),
                        case=r["case"].strip(),
                        mode=r["mode"].strip(),
                        count=int(float(r["count"])),
                        wall_ms=float(r["wall_ms_or_us_off"]),
                        speedup=float(r["speedup_or_us_on"]),
                        freq_hz=float(r["freq_hz"]),
                        freq_err_pct=float(r["freq_err_pct"]),
                        disp_mm=float(r["disp_mm"]),
                        disp_err_pct=float(r["disp_err_pct"]),
                        stress_mpa=float(r["stress_mpa"]),
                        stress_err_pct=float(r["stress_err_pct"]),
                    )
                )
    if not mlp_rows or not pareto_rows:
        raise ValueError(f"CSV {csv_path} missing mlp_gpu or pareto rows")
    return mlp_rows, pareto_rows


# =============================================================================
# Publication-Grade Pure-Stdlib Vector SVG Renderer
# =============================================================================

class SvgCanvas:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.width = width
        self.height = height
        self.title = title
        self.parts: List[str] = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" '
                f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
                f'role="img" aria-label="{xml_escape(title)}">'
            ),
            f"  <title>{xml_escape(title)}</title>",
            "  <defs>",
            "    <style><![CDATA[",
            "      .bg { fill: #ffffff; }",
            "      .panel-bg { fill: #fbfcfd; stroke: #d8dee6; stroke-width: 1; }",
            "      .title { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 15px; font-weight: 700; fill: #1a2433; }",
            "      .subtitle { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 11px; fill: #4a5568; }",
            "      .axis-label { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 11px; font-weight: 600; fill: #2d3748; }",
            "      .tick { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 10px; fill: #4a5568; }",
            "      .val { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 9.5px; font-weight: 600; fill: #1a2433; }",
            "      .badge { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 9.5px; font-weight: 700; }",
            "      .legend { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 10px; fill: #2d3748; }",
            "      .grid { stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3,3; }",
            "      .axis { stroke: #4a5568; stroke-width: 1.25; }",
            "    ]]></style>",
            "  </defs>",
            f'  <rect class="bg" x="0" y="0" width="{width}" height="{height}" />',
        ]

    def add(self, elem: str) -> None:
        self.parts.append(f"  {elem}")

    def text(
        self,
        x: float,
        y: float,
        content: str,
        cls: str = "tick",
        anchor: str = "start",
        fill: Optional[str] = None,
        rotate: Optional[float] = None,
    ) -> None:
        attrs = [
            f'x="{x:.2f}"',
            f'y="{y:.2f}"',
            f'class="{cls}"',
            f'text-anchor="{anchor}"',
        ]
        if fill:
            attrs.append(f'fill="{fill}"')
        if rotate is not None:
            attrs.append(f'transform="rotate({rotate:.1f} {x:.2f} {y:.2f})"')
        self.add(f'<text {" ".join(attrs)}>{xml_escape(content)}</text>')

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        stroke: str = "none",
        stroke_width: float = 0.0,
        rx: float = 0.0,
        opacity: float = 1.0,
    ) -> None:
        attrs = [
            f'x="{x:.2f}"',
            f'y="{y:.2f}"',
            f'width="{max(w, 0.0):.2f}"',
            f'height="{max(h, 0.0):.2f}"',
            f'fill="{fill}"',
        ]
        if stroke != "none":
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{stroke_width:.2f}"')
        if rx > 0.0:
            attrs.append(f'rx="{rx:.2f}"')
        if opacity < 1.0:
            attrs.append(f'fill-opacity="{opacity:.2f}"')
        self.add(f'<rect {" ".join(attrs)} />')

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        cls: str = "",
        stroke: Optional[str] = None,
        stroke_width: Optional[float] = None,
        dasharray: Optional[str] = None,
    ) -> None:
        attrs = [f'x1="{x1:.2f}"', f'y1="{y1:.2f}"', f'x2="{x2:.2f}"', f'y2="{y2:.2f}"']
        if cls:
            attrs.append(f'class="{cls}"')
        if stroke:
            attrs.append(f'stroke="{stroke}"')
        if stroke_width is not None:
            attrs.append(f'stroke-width="{stroke_width:.2f}"')
        if dasharray:
            attrs.append(f'stroke-dasharray="{dasharray}"')
        self.add(f'<line {" ".join(attrs)} />')

    def polyline(
        self,
        pts: Sequence[Tuple[float, float]],
        stroke: str,
        stroke_width: float = 1.8,
        dasharray: Optional[str] = None,
    ) -> None:
        pt_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        attrs = [
            f'points="{pt_str}"',
            'fill="none"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
        ]
        if dasharray:
            attrs.append(f'stroke-dasharray="{dasharray}"')
        self.add(f'<polyline {" ".join(attrs)} />')

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str,
        stroke: str = "#ffffff",
        stroke_width: float = 1.4,
    ) -> None:
        self.add(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}" />'
        )

    def polygon(
        self,
        pts: Sequence[Tuple[float, float]],
        fill: str,
        stroke: str = "#ffffff",
        stroke_width: float = 1.3,
    ) -> None:
        pt_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.add(
            f'<polygon points="{pt_str}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}" />'
        )

    def render(self) -> str:
        return "\n".join(self.parts + ["</svg>", ""])


def generate_mlp_ablation_svg(
    mlp_rows: Sequence[MlpGpuRow],
    out_path: Path,
) -> None:
    """
    Generate 2-panel vector SVG:
      (a) Offline FP16-QAT residual MLP ablation: Analytic Backbone vs +1.52 KB AMLP
      (b) Live RTX 3070 Ti GPU substep time (MLP OFF vs MLP ON, N = 16,384 3D particles)
    """
    W, H = 980, 410
    svg = SvgCanvas(W, H, "FP16 Residual Kinetics MLP Ablation and Live GPU Cost")

    # Main figure banner
    svg.text(
        W / 2,
        24,
        "1.52 KB FP16 Residual Neural-ODE MLP: Accuracy Gain vs. Live RTX 3070 Ti GPU Cost",
        cls="title",
        anchor="middle",
    )
    svg.text(
        W / 2,
        40,
        "16 -> 16 -> 16 -> 8 FP16-QAT AMLP v1 evaluated cooperatively from Vulkan SMEM (N = 16,384 3D particles, 0 NaNs)",
        cls="subtitle",
        anchor="middle",
    )

    # -------------------------------------------------------------------------
    # Panel (a): Offline Ablation (Total MAE & Yield r_y MAE)
    # -------------------------------------------------------------------------
    p1x, p1y, p1w, p1h = 18, 54, 466, 338
    svg.add(f'<rect class="panel-bg" x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="6" />')
    svg.text(p1x + 14, p1y + 22, "(a) Held-Out Microstructure & Yield MAE (Lower is Better)", cls="axis-label")

    ax_l, ax_r = p1x + 56, p1x + p1w - 18
    ax_t, ax_b = p1y + 58, p1y + p1h - 52
    y_max = 0.68

    def y_map_a(v: float) -> float:
        return ax_b - (v / y_max) * (ax_b - ax_t)

    for tick_v in (0.0, 0.15, 0.30, 0.45, 0.60):
        yy = y_map_a(tick_v)
        svg.line(ax_l, yy, ax_r, yy, cls="grid")
        svg.text(ax_l - 7, yy + 3.5, f"{tick_v:.2f}", cls="tick", anchor="end")

    svg.line(ax_l, ax_t, ax_l, ax_b, cls="axis")
    svg.line(ax_l, ax_b, ax_r, ax_b, cls="axis")
    svg.text(p1x + 16, (ax_t + ax_b) / 2, "Mean Absolute Error (normalized)", cls="axis-label", anchor="middle", rotate=-90)

    # Legend for panel (a)
    leg_y = p1y + 40
    legend_items_a = [
        ("#9aa5b1", "Analytic Total"),
        ("#1f4e79", "+MLP Total"),
        ("#e6b08a", "Analytic Yield"),
        ("#c86d1f", "+MLP Yield"),
    ]
    lx = ax_l
    for col, lbl in legend_items_a:
        svg.rect(lx, leg_y - 8, 10, 10, fill=col, rx=1.5)
        svg.text(lx + 14, leg_y + 0.5, lbl, cls="legend")
        lx += 96

    # Grouped bars for 3 alloys
    n_groups = len(VERIFIED_OFFLINE_ABLATION)
    group_w = (ax_r - ax_l) / n_groups
    bar_w = 21.0
    gap = 4.0

    for i, row in enumerate(VERIFIED_OFFLINE_ABLATION):
        cx = ax_l + (i + 0.5) * group_w
        bars = [
            (row.total_mae_off, "#9aa5b1", f"{row.total_mae_off:.3f}"),
            (row.total_mae_on, "#1f4e79", f"{row.total_mae_on:.3f}"),
            (row.yield_mae_off, "#e6b08a", f"{row.yield_mae_off:.2f}"),
            (row.yield_mae_on, "#c86d1f", f"{row.yield_mae_on:.3f}"),
        ]
        total_w = len(bars) * bar_w + (len(bars) - 1) * gap
        start_x = cx - total_w / 2
        for j, (val, col, txt) in enumerate(bars):
            bx = start_x + j * (bar_w + gap)
            by = y_map_a(val)
            bh = ax_b - by
            svg.rect(bx, by, bar_w, bh, fill=col, rx=2.0)
            svg.text(bx + bar_w / 2, by - 4.5, txt, cls="val", anchor="middle")

        # Reduction callout pill placed cleanly above the tallest bar in the group
        tallest_y = y_map_a(max(row.total_mae_off, row.yield_mae_off))
        badge_y = tallest_y - 23
        svg.rect(cx - 48, badge_y - 11, 96, 15, fill="#e6f4ea", stroke="#2b7a5b", stroke_width=0.9, rx=7.5)
        svg.text(cx, badge_y, f"-{row.mae_red_pct:.1f}% Total MAE", cls="badge", anchor="middle", fill="#1b5e43")
        svg.text(cx, ax_b + 18, row.label, cls="axis-label", anchor="middle")
        svg.text(cx, ax_b + 32, f"RMSE -{row.rmse_red_pct:.1f}%", cls="tick", anchor="middle")

    # -------------------------------------------------------------------------
    # Panel (b): Live RTX 3070 Ti GPU Substep Cost (us/substep)
    # -------------------------------------------------------------------------
    p2x, p2y, p2w, p2h = 496, 54, 466, 338
    svg.add(f'<rect class="panel-bg" x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="6" />')
    svg.text(p2x + 14, p2y + 22, "(b) Live RTX 3070 Ti GPU Substep Time (N = 16,384 3D Particles)", cls="axis-label")

    bx_l, bx_r = p2x + 58, p2x + p2w - 18
    bx_t, bx_b = p2y + 58, p2y + p2h - 52
    y_max_b = 160.0

    def y_map_b(v: float) -> float:
        return bx_b - (v / y_max_b) * (bx_b - bx_t)

    for tick_v in (0, 40, 80, 120, 160):
        yy = y_map_b(float(tick_v))
        svg.line(bx_l, yy, bx_r, yy, cls="grid")
        svg.text(bx_l - 7, yy + 3.5, f"{tick_v}", cls="tick", anchor="end")

    svg.line(bx_l, bx_t, bx_l, bx_b, cls="axis")
    svg.line(bx_l, bx_b, bx_r, bx_b, cls="axis")
    svg.text(p2x + 16, (bx_t + bx_b) / 2, "Median GPU Time (us / substep)", cls="axis-label", anchor="middle", rotate=-90)

    # Legend for panel (b)
    leg_b = [
        ("#cbd5e1", "MLP OFF (Analytic Backbone)"),
        ("#2b7a5b", "MLP ON (SMEM FP16 AMLP, 1.52 KB)"),
    ]
    lx = bx_l
    for col, lbl in leg_b:
        svg.rect(lx, leg_y - 8, 10, 10, fill=col, rx=1.5)
        svg.text(lx + 14, leg_y + 0.5, lbl, cls="legend")
        lx += 186

    gpu_by_alloy = {r.alloy: r for r in mlp_rows}
    ordered_alloys = ["fe_c", "cu_sn_bronze", "fe_ti"]
    group_wb = (bx_r - bx_l) / len(ordered_alloys)
    bar_wb = 34.0
    gap_b = 8.0

    for i, alloy_id in enumerate(ordered_alloys):
        row = gpu_by_alloy[alloy_id]
        cx = bx_l + (i + 0.5) * group_wb
        x_off = cx - bar_wb - gap_b / 2
        x_on = cx + gap_b / 2

        y_off = y_map_b(row.us_off)
        y_on = y_map_b(row.us_on)
        svg.rect(x_off, y_off, bar_wb, bx_b - y_off, fill="#cbd5e1", stroke="#64748b", stroke_width=0.7, rx=2.5)
        svg.rect(x_on, y_on, bar_wb, bx_b - y_on, fill=ALLOY_COLORS[alloy_id], rx=2.5)

        svg.text(x_off + bar_wb / 2, y_off - 4.5, f"{row.us_off:.1f}", cls="val", anchor="middle")
        svg.text(x_on + bar_wb / 2, y_on - 4.5, f"{row.us_on:.1f}", cls="val", anchor="middle")

        # Delta callout badge
        top_y = min(y_off, y_on) - 25
        is_faster = row.delta_us <= 0.0
        pill_bg = "#e6f4ea" if is_faster else "#fef3c7"
        pill_fg = "#1b5e43" if is_faster else "#92400e"
        pill_bd = "#2b7a5b" if is_faster else "#d97706"
        sign = "+" if row.delta_us > 0 else ""
        ns_pt = row.ns_per_particle
        ns_sign = "+" if ns_pt > 0 else ""
        svg.rect(cx - 57, top_y - 11, 114, 16, fill=pill_bg, stroke=pill_bd, stroke_width=0.9, rx=8.0)
        svg.text(
            cx,
            top_y + 0.5,
            f"{sign}{row.delta_us:.2f} us ({ns_sign}{ns_pt:.2f} ns/pt)",
            cls="badge",
            anchor="middle",
            fill=pill_fg,
        )

        svg.text(cx, bx_b + 18, ALLOY_LABELS[alloy_id], cls="axis-label", anchor="middle")
        svg.text(
            cx,
            bx_b + 32,
            f"parity {row.max_micro_err:.2e} / {row.max_ep_err:.1e}",
            cls="tick",
            anchor="middle",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg.render(), encoding="utf-8")


def generate_pareto_frontier_svg(
    pareto_rows: Sequence[ParetoPoint],
    out_path: Path,
) -> None:
    """
    Generate 2-panel vector SVG:
      (a) Error vs. Speedup Pareto Frontier (Log-scale speedup vs. frequency error %)
      (b) Wall-clock runtime comparison (ms, log scale): Mode A (55,296 MPM pts) vs Mode B (QM6/EAS-9)
    """
    W, H = 980, 425
    svg = SvgCanvas(W, H, "Mode A vs Mode B Error-Speedup Pareto Frontier")

    svg.text(
        W / 2,
        24,
        "Regime-Adaptive 211 GPa Pareto Frontier: Reference 3D SI MPM (Mode A) vs. QM6/EAS-9 Hybrid (Mode B)",
        cls="title",
        anchor="middle",
    )
    svg.text(
        W / 2,
        40,
        "Matched 144 x 24 x 16 mm 3D free-free bars across Fe-C, Cu-Sn Bronze, and Tier-2 CSP Fe-Ti (RTX 3070 Ti)",
        cls="subtitle",
        anchor="middle",
    )

    # -------------------------------------------------------------------------
    # Panel (a): Log Speedup vs Frequency Error (%)
    # -------------------------------------------------------------------------
    p1x, p1y, p1w, p1h = 18, 54, 492, 354
    svg.add(f'<rect class="panel-bg" x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="6" />')
    svg.text(p1x + 14, p1y + 22, "(a) Speedup vs. Modal Frequency Error (Top-Left is Ideal)", cls="axis-label")

    ax_l, ax_r = p1x + 56, p1x + p1w - 20
    ax_t, ax_b = p1y + 52, p1y + p1h - 62

    x_min, x_max = 0.0, 1.60  # Frequency error %
    log_y_min, log_y_max = math.log10(0.8), math.log10(420.0)

    def x_map_a(err_pct: float) -> float:
        return ax_l + (err_pct - x_min) / (x_max - x_min) * (ax_r - ax_l)

    def y_map_a(speedup: float) -> float:
        lv = math.log10(max(speedup, 0.8))
        return ax_b - (lv - log_y_min) / (log_y_max - log_y_min) * (ax_b - ax_t)

    # Interactive >25x shading region
    y_25 = y_map_a(25.0)
    svg.rect(ax_l, ax_t, ax_r - ax_l, y_25 - ax_t, fill="#e6f4ea", opacity=0.45)
    svg.text(ax_r - 6, ax_t + 14, "Interactive Hybrid Regime (>25x speedup, <1.5% err)", cls="badge", anchor="end", fill="#1b5e43")

    # Gridlines
    for xv in (0.0, 0.4, 0.8, 1.2, 1.6):
        xx = x_map_a(xv)
        svg.line(xx, ax_t, xx, ax_b, cls="grid")
        svg.text(xx, ax_b + 15, f"{xv:.1f}%", cls="tick", anchor="middle")

    for yv in (1, 10, 30, 100, 200):
        yy = y_map_a(float(yv))
        svg.line(ax_l, yy, ax_r, yy, cls="grid")
        svg.text(ax_l - 7, yy + 3.5, f"{yv}x", cls="tick", anchor="end")

    svg.line(ax_l, ax_t, ax_l, ax_b, cls="axis")
    svg.line(ax_l, ax_b, ax_r, ax_b, cls="axis")
    svg.text((ax_l + ax_r) / 2, ax_b + 33, "Fundamental Frequency Error vs. Reference 3D MPM (%)", cls="axis-label", anchor="middle")
    svg.text(p1x + 16, (ax_t + ax_b) / 2, "Wall-Clock Speedup (log scale)", cls="axis-label", anchor="middle", rotate=-90)

    # Plot Mode A reference anchor at (0.0%, 1.0x)
    x_ref, y_ref = x_map_a(0.0), y_map_a(1.0)
    svg.rect(x_ref - 5, y_ref - 5, 10, 10, fill="#334155", stroke="#ffffff", stroke_width=1.2)
    svg.text(x_ref + 10, y_ref + 3, "Mode A: 3D Explicit SI MPM Ref (55,296 pts, 1.0x)", cls="val", anchor="start")

    # Connect Fine -> Coarse flexural Pareto trajectories per alloy
    for alloy_id in ("fe_c", "cu_sn_bronze", "fe_ti"):
        col = ALLOY_COLORS[alloy_id]
        flex_pts = [
            p for p in pareto_rows
            if p.alloy == alloy_id and p.case == "3D Flexural" and "Mode B" in p.mode
        ]
        flex_pts.sort(key=lambda p: p.freq_err_pct)
        if len(flex_pts) == 2:
            svg.polyline(
                [(x_map_a(p.freq_err_pct), y_map_a(p.speedup)) for p in flex_pts],
                stroke=col,
                stroke_width=1.6,
                dasharray="4,3",
            )

    # Plot Mode B points (circle = 3D Axial, diamond = 3D Flexural Coarse, triangle = 3D Flexural Fine)
    label_offsets: Dict[Tuple[str, str, str], Tuple[float, float, str]] = {
        ("cu_sn_bronze", "3D Axial", "Mode B (QM6/EAS-9)"): (9, -8, "start"),
        ("fe_ti", "3D Axial", "Mode B (QM6/EAS-9)"): (9, 2, "start"),
        ("fe_c", "3D Axial", "Mode B (QM6/EAS-9)"): (9, 12, "start"),
        ("cu_sn_bronze", "3D Flexural", "Mode B (QM6/EAS-9 Coarse)"): (-8, -8, "end"),
        ("fe_c", "3D Flexural", "Mode B (QM6/EAS-9 Coarse)"): (-8, 5, "end"),
        ("fe_ti", "3D Flexural", "Mode B (QM6/EAS-9 Coarse)"): (-8, 17, "end"),
        ("cu_sn_bronze", "3D Flexural", "Mode B (QM6/EAS-9 Fine)"): (10, 4, "start"),
        ("fe_c", "3D Flexural", "Mode B (QM6/EAS-9 Fine)"): (10, 16, "start"),
        ("fe_ti", "3D Flexural", "Mode B (QM6/EAS-9 Fine)"): (10, 28, "start"),
    }

    for p in pareto_rows:
        if "Mode B" not in p.mode:
            continue
        col = ALLOY_COLORS.get(p.alloy, "#1f4e79")
        px = x_map_a(p.freq_err_pct)
        py = y_map_a(p.speedup)

        if p.case == "3D Axial":
            svg.circle(px, py, 5.5, fill=col)
        elif "Fine" in p.mode:
            svg.polygon([(px, py - 6.2), (px + 5.8, py + 4.8), (px - 5.8, py + 4.8)], fill=col)
        else:
            svg.polygon([(px, py - 6.5), (px + 6.2, py), (px, py + 6.5), (px - 6.2, py)], fill=col)

        dx, dy, anch = label_offsets.get((p.alloy, p.case, p.mode), (8, 0, "start"))
        short_name = {"fe_c": "Fe-C", "cu_sn_bronze": "Cu-Sn", "fe_ti": "Fe-Ti"}[p.alloy]
        svg.text(px + dx, py + dy, f"{short_name} {p.speedup:.1f}x ({p.freq_err_pct:.2f}%)", cls="val", anchor=anch, fill=col)

    # Compact shape + color legend inside panel (a) bottom
    ly = p1y + p1h - 14
    svg.circle(ax_l + 6, ly - 3, 4.2, fill="#475569")
    svg.text(ax_l + 15, ly, "3D Axial (351 DOFs)", cls="legend")
    svg.polygon([(ax_l + 132, ly - 8), (ax_l + 137, ly + 1), (ax_l + 127, ly + 1)], fill="#475569")
    svg.text(ax_l + 143, ly, "3D Flex Fine (1200)", cls="legend")
    svg.polygon([(ax_l + 266, ly - 8), (ax_l + 271, ly - 3), (ax_l + 266, ly + 2), (ax_l + 261, ly - 3)], fill="#475569")
    svg.text(ax_l + 277, ly, "3D Flex Coarse (351)", cls="legend")

    # -------------------------------------------------------------------------
    # Panel (b): Wall-Clock Runtime Comparison (ms, Log Scale)
    # -------------------------------------------------------------------------
    p2x, p2y, p2w, p2h = 522, 54, 440, 354
    svg.add(f'<rect class="panel-bg" x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="6" />')
    svg.text(p2x + 14, p2y + 22, "(b) End-to-End Solve Time (ms, Log Scale)", cls="axis-label")

    bx_l, bx_r = p2x + 64, p2x + p2w - 18
    bx_t, bx_b = p2y + 58, p2y + p2h - 52
    log_ms_min, log_ms_max = math.log10(2.0), math.log10(2500.0)

    def y_map_b(ms: float) -> float:
        lv = math.log10(max(ms, 2.0))
        return bx_b - (lv - log_ms_min) / (log_ms_max - log_ms_min) * (bx_b - bx_t)

    # 16.67 ms (60 Hz frame budget) y-position (drawn on top after bars below)
    y_60hz = y_map_b(16.67)

    for tick_ms in (5, 10, 50, 100, 500, 1000):
        yy = y_map_b(float(tick_ms))
        svg.line(bx_l, yy, bx_r, yy, cls="grid")
        svg.text(bx_l - 7, yy + 3.5, f"{tick_ms}", cls="tick", anchor="end")

    svg.line(bx_l, bx_t, bx_l, bx_b, cls="axis")
    svg.line(bx_l, bx_b, bx_r, bx_b, cls="axis")
    svg.text(p2x + 16, (bx_t + bx_b) / 2, "Wall-Clock Time (ms, log scale)", cls="axis-label", anchor="middle", rotate=-90)

    # Legend for panel (b)
    leg_b = [
        ("#64748b", "Mode A MPM Ref"),
        ("#93c5fd", "Mode B Fine"),
        ("#1f4e79", "Mode B Coarse"),
    ]
    lx = bx_l
    for col, lbl in leg_b:
        svg.rect(lx, p2y + 34, 10, 10, fill=col, rx=1.5)
        svg.text(lx + 14, p2y + 42.5, lbl, cls="legend")
        lx += 116

    # Lookup flexural rows for all 3 alloys
    flex_lookup: Dict[Tuple[str, str], ParetoPoint] = {}
    for p in pareto_rows:
        if p.case == "3D Flexural":
            flex_lookup[(p.alloy, p.mode)] = p

    ordered_alloys = ["fe_c", "cu_sn_bronze", "fe_ti"]
    gw = (bx_r - bx_l) / len(ordered_alloys)
    bw = 25.0
    gap = 5.0

    for i, alloy_id in enumerate(ordered_alloys):
        cx = bx_l + (i + 0.5) * gw
        p_ref = flex_lookup[(alloy_id, "Mode A (3D MPM Ref)")]
        p_fine = flex_lookup[(alloy_id, "Mode B (QM6/EAS-9 Fine)")]
        p_coarse = flex_lookup[(alloy_id, "Mode B (QM6/EAS-9 Coarse)")]

        series = [
            (p_ref.wall_ms, "#64748b", f"{p_ref.wall_ms:.0f}"),
            (p_fine.wall_ms, "#93c5fd", f"{p_fine.wall_ms:.1f}"),
            (p_coarse.wall_ms, ALLOY_COLORS[alloy_id], f"{p_coarse.wall_ms:.1f}"),
        ]
        tw = 3 * bw + 2 * gap
        sx = cx - tw / 2
        for j, (ms_v, col, lbl) in enumerate(series):
            bx = sx + j * (bw + gap)
            by = y_map_b(ms_v)
            svg.rect(bx, by, bw, bx_b - by, fill=col, rx=2.2)
            svg.text(bx + bw / 2, by - 4.5, lbl, cls="val", anchor="middle")

        # Speedup badge placed cleanly above the tall Mode A bar (zero overlap with 60 Hz line)
        by_top = y_map_b(p_ref.wall_ms) - 21
        svg.rect(cx - 26, by_top - 10, 52, 14, fill="#e6f4ea", stroke="#2b7a5b", stroke_width=0.85, rx=7.0)
        svg.text(cx, by_top, f"{p_coarse.speedup:.1f}x", cls="badge", anchor="middle", fill="#1b5e43")

        svg.text(cx, bx_b + 18, ALLOY_LABELS[alloy_id], cls="axis-label", anchor="middle")
        svg.text(cx, bx_b + 32, "3D Flexural Bar", cls="tick", anchor="middle")

    # Draw 16.67 ms (60 Hz frame budget) reference line & pill ON TOP of bars for zero occlusion
    svg.line(bx_l, y_60hz, bx_r, y_60hz, stroke="#dc2626", stroke_width=1.25, dasharray="5,3")
    svg.rect(bx_r - 134, y_60hz - 18, 130, 15, fill="#fff5f5", stroke="#dc2626", stroke_width=0.85, rx=4.0)
    svg.text(bx_r - 69, y_60hz - 7.5, "16.67 ms (60 Hz budget)", cls="badge", anchor="middle", fill="#b91c1c")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg.render(), encoding="utf-8")


# =============================================================================
# Optional Live Binary Runner (verify_pareto, verify_audio, living_blade)
# =============================================================================

def _find_binary(name: str) -> Optional[Path]:
    candidates = [
        REPO_ROOT / "build" / "Release" / f"{name}.exe",
        REPO_ROOT / "build" / "Release" / name,
        REPO_ROOT / "build" / f"{name}.exe",
        REPO_ROOT / "build" / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def run_live_benchmarks(csv_path: Path, with_demos: bool) -> None:
    vp = _find_binary("verify_pareto")
    if vp is None:
        raise FileNotFoundError(
            "verify_pareto binary not found under build/Release/. "
            "Build first with: cmake -S . -B build && cmake --build build --config Release"
        )
    cmd = [str(vp), f"--csv={csv_path}"]
    print(f"[run-live] Executing: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    if with_demos:
        va = _find_binary("verify_audio")
        if va is not None:
            print(f"[run-live] Executing audio verification: {va}")
            subprocess.run([str(va)], cwd=REPO_ROOT, check=True)
        lb = _find_binary("living_blade")
        if lb is not None:
            shots_dir = PAPER_DIR / "artifacts"
            shots_dir.mkdir(parents=True, exist_ok=True)
            blade_bmp = shots_dir / "living_blade_bench1.bmp"
            bell_bmp = shots_dir / "bell_pit_bench2.bmp"
            print(f"[run-live] Capturing Bench 1 still -> {blade_bmp}")
            subprocess.run([str(lb), f"--autoplay-shot={blade_bmp}"], cwd=REPO_ROOT, check=True)
            print(f"[run-live] Capturing Bench 2 still -> {bell_bmp}")
            subprocess.run([str(lb), f"--autoplay-bell-shot={bell_bmp}"], cwd=REPO_ROOT, check=True)


# =============================================================================
# Strict Self-Check: XML SVG Validation + LaTeX & BibTeX Integrity Audit
# =============================================================================

def validate_svg_file(svg_path: Path) -> None:
    if not svg_path.exists():
        raise AssertionError(f"Missing SVG figure: {svg_path}")
    raw = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(raw)
    if not root.tag.endswith("svg"):
        raise AssertionError(f"{svg_path}: root element is {root.tag}, expected svg")
    if "viewBox" not in root.attrib:
        raise AssertionError(f"{svg_path}: missing viewBox attribute")
    rects = root.findall(".//{http://www.w3.org/2000/svg}rect")
    texts = root.findall(".//{http://www.w3.org/2000/svg}text")
    if len(rects) < 5 or len(texts) < 10:
        raise AssertionError(f"{svg_path}: suspiciously sparse SVG ({len(rects)} rects, {len(texts)} texts)")
    print(f"[OK] Validated SVG XML: {svg_path.relative_to(REPO_ROOT)} ({len(raw):,} B, {len(rects)} rects, {len(texts)} texts)")


def _is_escaped(s: str, idx: int) -> bool:
    bs = 0
    j = idx - 1
    while j >= 0 and s[j] == "\\":
        bs += 1
        j -= 1
    return (bs % 2) == 1


def strip_tex_comments(tex: str) -> str:
    cleaned: List[str] = []
    for line in tex.splitlines():
        out = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "%" and not _is_escaped(line, i):
                break
            out.append(ch)
            i += 1
        cleaned.append("".join(out))
    return "\n".join(cleaned)


def validate_latex_and_bib(tex_path: Path, bib_path: Path) -> None:
    if not tex_path.exists():
        raise AssertionError(f"Missing LaTeX manuscript: {tex_path}")
    if not bib_path.exists():
        raise AssertionError(f"Missing BibTeX file: {bib_path}")

    tex_raw = tex_path.read_text(encoding="utf-8")
    bib_raw = bib_path.read_text(encoding="utf-8")
    tex = strip_tex_comments(tex_raw)

    # 1. Placeholder token check
    for bad in ("TODO", "FIXME", "XXX", "TBD"):
        if re.search(rf"\b{bad}\b", tex):
            raise AssertionError(f"Found forbidden placeholder token '{bad}' in {tex_path}")

    # 2. Balanced braces check (ignoring truly escaped \{ and \}, handling \\{ properly)
    depth = 0
    for idx, ch in enumerate(tex):
        if ch == "{" and not _is_escaped(tex, idx):
            depth += 1
        elif ch == "}" and not _is_escaped(tex, idx):
            depth -= 1
            if depth < 0:
                raise AssertionError(f"Unmatched closing brace '}}' in {tex_path} at char {idx}")
    if depth != 0:
        raise AssertionError(f"Unclosed braces in {tex_path}: net depth = {depth}")

    # 3. Matched \begin{env} ... \end{env} stack check
    env_stack: List[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            env_stack.append(env)
        else:
            if not env_stack or env_stack[-1] != env:
                top = env_stack[-1] if env_stack else "<empty>"
                raise AssertionError(f"Mismatched LaTeX environment: \\end{{{env}}} while top is '{top}'")
            env_stack.pop()
    if env_stack:
        raise AssertionError(f"Unclosed LaTeX environments: {env_stack}")

    # 4. BibTeX key parsing & 100% \cite{...} match check
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_raw))
    if len(bib_keys) < 12:
        raise AssertionError(f"Expected >= 12 BibTeX entries in {bib_path}, found {len(bib_keys)}")

    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks:
                cited_keys.add(ks)

    missing_keys = sorted(cited_keys - bib_keys)
    if missing_keys:
        raise AssertionError(f"LaTeX cites keys missing from references.bib: {missing_keys}")
    uncited_keys = sorted(bib_keys - cited_keys)
    if uncited_keys:
        print(f"[WARN] Uncited BibTeX entries (informational): {uncited_keys}")

    # 5. Balanced BibTeX braces
    b_depth = 0
    for idx, ch in enumerate(bib_raw):
        if ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth -= 1
            if b_depth < 0:
                raise AssertionError(f"Unmatched '}}' in {bib_path} at char {idx}")
    if b_depth != 0:
        raise AssertionError(f"Unclosed braces in {bib_path}: net depth = {b_depth}")

    print(
        f"[OK] Validated LaTeX + BibTeX: {len(cited_keys)}/{len(bib_keys)} citations resolved, "
        f"braces & environments balanced, 0 placeholders."
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce CSV benchmarks, vector SVG figures, and LaTeX integrity checks."
    )
    parser.add_argument(
        "--dry-run-from-verified",
        action="store_true",
        help="Write verified RTX 3070 Ti CSV to paper/data/pareto.csv and generate SVG figures.",
    )
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        help="Read an existing Pareto CSV file and regenerate both vector SVG figures.",
    )
    parser.add_argument(
        "--run-live",
        action="store_true",
        help="Run compiled build/Release/verify_pareto --csv=paper/data/pareto.csv on the live GPU.",
    )
    parser.add_argument(
        "--with-demos",
        action="store_true",
        help="With --run-live, also run verify_audio and capture Bench 1/2 living_blade screenshots.",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Generate figures (from CSV or verified baseline), validate SVG XML and LaTeX/BibTeX integrity.",
    )
    args = parser.parse_args(argv)

    if not any((args.dry_run_from_verified, args.from_csv, args.run_live, args.self_check)):
        args.dry_run_from_verified = True

    csv_path = args.from_csv if args.from_csv is not None else DEFAULT_CSV

    if args.run_live:
        run_live_benchmarks(csv_path, with_demos=args.with_demos)
    elif args.dry_run_from_verified or (args.self_check and not csv_path.exists()):
        write_verified_csv(csv_path)
        print(f"[OK] Wrote verified benchmark CSV -> {csv_path.relative_to(REPO_ROOT)}")

    mlp_rows, pareto_rows = load_pareto_csv(csv_path)

    mlp_svg = FIGURES_DIR / "mlp_ablation.svg"
    pareto_svg = FIGURES_DIR / "pareto_frontier.svg"
    generate_mlp_ablation_svg(mlp_rows, mlp_svg)
    generate_pareto_frontier_svg(pareto_rows, pareto_svg)
    print(f"[OK] Rendered vector SVG -> {mlp_svg.relative_to(REPO_ROOT)}")
    print(f"[OK] Rendered vector SVG -> {pareto_svg.relative_to(REPO_ROOT)}")

    if args.self_check:
        validate_svg_file(mlp_svg)
        validate_svg_file(pareto_svg)
        tex_path = PAPER_DIR / "manuscript.tex"
        bib_path = PAPER_DIR / "references.bib"
        if tex_path.exists() and bib_path.exists():
            validate_latex_and_bib(tex_path, bib_path)
        else:
            raise AssertionError("paper/manuscript.tex and paper/references.bib must both exist for --self-check")
        print("[PASS] paper/reproduce_all.py --self-check succeeded.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
