#!/usr/bin/env python3
"""Mobile-friendly local companion server for Real-World Physical Object Acoustic Lab.

Pure Python 3 standard library (zero pip dependencies).
Serves a touch-friendly smartphone UI for capturing photos, millimeter caliper
measurements, kitchen-scale weight, and lossless 48 kHz tap audio, then invokes
build/Release/real_lab.exe to compare the physical object against 3D QM6 FEM.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import datetime as _dt
import email.parser
import email.policy
import io
import json
import math
import mimetypes
import os
import posixpath
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Constants & Real-Lab Material / Shape Definitions (synced with main.cpp)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
INDEX_HTML_PATH = SCRIPT_DIR / "index.html"

MAX_REQUEST_BYTES = 45 * 1024 * 1024  # 45 MB (multiple phone photos + WAV)
MAX_PC_MIC_SLOTS = 12

SHAPES: list[dict[str, str]] = [
    {"id": "glass", "label": "Drinking / Wine Glass / Mug"},
    {"id": "bar", "label": "Metal Bar / Ruler / Knife / Fork"},
    {"id": "bowl", "label": "Metal / Ceramic Bowl"},
    {"id": "bell", "label": "Perrin-Profile Bell"},
    {"id": "profile", "label": "Custom Traced Axisymmetric Profile"},
]
VALID_SHAPE_IDS = {s["id"] for s in SHAPES}

MATERIALS: list[dict[str, Any]] = [
    {"id": "glass", "name": "Soda-Lime Glass", "rho": 2500.0, "E_gpa": 70.0, "q_inv": 6.0e-4},
    {"id": "crystal", "name": "Lead / Barium Crystal", "rho": 3100.0, "E_gpa": 62.0, "q_inv": 3.0e-4},
    {"id": "borosilicate", "name": "Borosilicate (Pyrex)", "rho": 2230.0, "E_gpa": 64.0, "q_inv": 5.0e-4},
    {"id": "stainless", "name": "Stainless Steel 304/316", "rho": 7900.0, "E_gpa": 195.0, "q_inv": 4.0e-4},
    {"id": "steel", "name": "Carbon Steel", "rho": 7850.0, "E_gpa": 210.0, "q_inv": 3.0e-4},
    {"id": "aluminum", "name": "Aluminum 6061", "rho": 2700.0, "E_gpa": 69.0, "q_inv": 2.0e-4},
    {"id": "copper", "name": "Copper", "rho": 8960.0, "E_gpa": 124.0, "q_inv": 8.0e-4},
    {"id": "brass", "name": "Brass (Cu-30Zn)", "rho": 8500.0, "E_gpa": 100.0, "q_inv": 4.0e-4},
    {"id": "bronze", "name": "Bell Bronze (Cu-20Sn)", "rho": 8850.0, "E_gpa": 103.0, "q_inv": 1.5e-4},
    {"id": "ceramic", "name": "Ceramic / Porcelain", "rho": 2400.0, "E_gpa": 70.0, "q_inv": 1.5e-3},
]
VALID_MATERIAL_IDS = {m["id"] for m in MATERIALS}


# ---------------------------------------------------------------------------
# Networking & Binary Discovery Helpers
# ---------------------------------------------------------------------------

def detect_lan_ipv4() -> str:
    """Detect the PC's primary LAN IPv4 address without sending network traffic."""
    # Primary: UDP connect trick asks the OS routing table for the outbound interface.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.25)
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127.") and ip != "0.0.0.0":
                return ip
    except OSError:
        pass

    # Fallback: resolve hostname addresses and pick first non-loopback IPv4.
    try:
        _, _, addrs = socket.gethostbyname_ex(socket.gethostname())
        for addr in addrs:
            if addr and not addr.startswith("127.") and addr != "0.0.0.0":
                return addr
    except OSError:
        pass

    return "127.0.0.1"


def find_real_lab_exe(repo_root: Path = REPO_ROOT) -> Path | None:
    """Locate build/Release/real_lab.exe (or fallback build configurations)."""
    candidates = [
        repo_root / "build" / "Release" / "real_lab.exe",
        repo_root / "build" / "RelWithDebInfo" / "real_lab.exe",
        repo_root / "build" / "Debug" / "real_lab.exe",
        repo_root / "build" / "real_lab.exe",
        repo_root / "build" / "Release" / "real_lab",
        repo_root / "build" / "real_lab",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def find_openssl_exe() -> Path | None:
    """Locate openssl on PATH or common Windows Git/OpenSSL install locations."""
    found = shutil.which("openssl")
    if found:
        return Path(found)

    candidates: list[Path] = []
    git_bin = shutil.which("git")
    if git_bin:
        git_root = Path(git_bin).resolve().parent.parent
        candidates.extend([
            git_root / "usr" / "bin" / "openssl.exe",
            git_root / "mingw64" / "bin" / "openssl.exe",
            git_root / "usr" / "bin" / "openssl",
        ])

    if sys.platform == "win32":
        candidates.extend([
            Path(r"C:\Program Files\Git\usr\bin\openssl.exe"),
            Path(r"C:\Program Files\Git\mingw64\bin\openssl.exe"),
            Path(r"C:\Program Files (x86)\Git\usr\bin\openssl.exe"),
            Path(r"C:\Program Files\OpenSSL-Win64\bin\openssl.exe"),
        ])

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def ensure_self_signed_cert(tls_dir: Path, lan_ip: str) -> tuple[Path, Path]:
    """Ensure a local self-signed SAN cert covering LAN IP + localhost exists via openssl."""
    tls_dir.mkdir(parents=True, exist_ok=True)
    cert_path = tls_dir / "cert.pem"
    key_path = tls_dir / "key.pem"
    ip_stamp = tls_dir / "lan_ip.txt"

    if (
        cert_path.is_file()
        and key_path.is_file()
        and ip_stamp.is_file()
        and ip_stamp.read_text(encoding="utf-8").strip() == lan_ip
    ):
        return cert_path, key_path

    openssl = find_openssl_exe()
    if openssl is None:
        raise RuntimeError(
            "OpenSSL was not found on PATH or in Git for Windows. "
            "Install OpenSSL / Git for Windows, or supply --cert and --key."
        )

    san_entries = ["DNS:localhost", "IP:127.0.0.1"]
    if lan_ip and lan_ip != "127.0.0.1" and re.match(r"^\d{1,3}(\.\d{1,3}){3}$", lan_ip):
        san_entries.append(f"IP:{lan_ip}")

    cnf_path = tls_dir / "openssl.cnf"
    cnf_text = (
        "[req]\n"
        "default_bits = 2048\n"
        "prompt = no\n"
        "default_md = sha256\n"
        "distinguished_name = dn\n"
        "x509_extensions = v3_ext\n"
        "\n"
        "[dn]\n"
        "CN = Alchemist 3D Local Capture Companion\n"
        "\n"
        "[v3_ext]\n"
        "basicConstraints = CA:FALSE\n"
        "keyUsage = digitalSignature, keyEncipherment\n"
        "extendedKeyUsage = serverAuth\n"
        f"subjectAltName = {', '.join(san_entries)}\n"
    )
    cnf_path.write_text(cnf_text, encoding="utf-8")

    cmd = [
        str(openssl),
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-sha256",
        "-days",
        "365",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-config",
        str(cnf_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
    if proc.returncode != 0 or not cert_path.is_file() or not key_path.is_file():
        raise RuntimeError(f"openssl cert generation failed: {proc.stderr.strip() or proc.stdout.strip()}")

    ip_stamp.write_text(lan_ip, encoding="utf-8")
    return cert_path, key_path


def create_server_ssl_context(cert_path: Path, key_path: Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    return ctx


def slugify(text: str, default: str = "object") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (cleaned[:40] or default)


def parse_opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


# ---------------------------------------------------------------------------
# Pure-Python Windows Microphone Capture via winmm.dll (waveIn*)
# ---------------------------------------------------------------------------

class _WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", ctypes.c_uint16),
        ("nChannels", ctypes.c_uint16),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_uint16),
        ("wBitsPerSample", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint16),
    ]


class _WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", ctypes.c_uint32),
        ("dwBytesRecorded", ctypes.c_uint32),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", ctypes.c_uint32),
        ("dwLoops", ctypes.c_uint32),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


def _pcm16_stats(pcm_bytes: bytes, sample_rate: int) -> tuple[float, float, float]:
    """Return (duration_s, peak_dbfs, rms_dbfs) for 16-bit signed mono PCM."""
    n_samples = len(pcm_bytes) // 2
    if n_samples <= 0 or sample_rate <= 0:
        return 0.0, -96.0, -96.0
    samples = struct.unpack(f"<{n_samples}h", pcm_bytes[: n_samples * 2])
    peak = 0
    sum_sq = 0.0
    for s in samples:
        a = -s if s < 0 else s
        if a > peak:
            peak = a
        sum_sq += float(s) * float(s)
    peak_norm = max(peak / 32768.0, 1.0e-5)
    rms_norm = max(math.sqrt(sum_sq / n_samples) / 32768.0, 1.0e-5)
    return (
        n_samples / float(sample_rate),
        round(20.0 * math.log10(peak_norm), 2),
        round(20.0 * math.log10(rms_norm), 2),
    )


def _wrap_pcm16_wav(pcm_bytes: bytes, sample_rate: int = 48000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def record_pc_mic_wav(duration_sec: float = 2.5, sample_rate: int = 48000) -> dict[str, Any]:
    """Record lossless 48 kHz 16-bit mono PCM WAV from the default Windows mic via winmm.dll."""
    if sys.platform != "win32":
        raise RuntimeError("PC microphone capture via winmm.dll is only available on Windows.")

    duration_sec = max(0.5, min(10.0, float(duration_sec)))
    sample_rate = int(sample_rate)

    try:
        winmm = ctypes.WinDLL("winmm.dll")
    except OSError as exc:
        raise RuntimeError(f"Could not load Windows winmm.dll: {exc}") from exc

    # Configure 64-bit safe prototypes
    winmm.waveInGetNumDevs.argtypes = []
    winmm.waveInGetNumDevs.restype = ctypes.c_uint32

    winmm.waveInOpen.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.POINTER(_WAVEFORMATEX),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    winmm.waveInOpen.restype = ctypes.c_uint32

    winmm.waveInPrepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32]
    winmm.waveInPrepareHeader.restype = ctypes.c_uint32

    winmm.waveInAddBuffer.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32]
    winmm.waveInAddBuffer.restype = ctypes.c_uint32

    winmm.waveInStart.argtypes = [ctypes.c_void_p]
    winmm.waveInStart.restype = ctypes.c_uint32

    winmm.waveInStop.argtypes = [ctypes.c_void_p]
    winmm.waveInStop.restype = ctypes.c_uint32

    winmm.waveInReset.argtypes = [ctypes.c_void_p]
    winmm.waveInReset.restype = ctypes.c_uint32

    winmm.waveInUnprepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32]
    winmm.waveInUnprepareHeader.restype = ctypes.c_uint32

    winmm.waveInClose.argtypes = [ctypes.c_void_p]
    winmm.waveInClose.restype = ctypes.c_uint32

    if winmm.waveInGetNumDevs() == 0:
        raise RuntimeError("No Windows microphone recording device detected.")

    wave_mapper = 0xFFFFFFFF
    wave_format_pcm = 1
    whdr_done = 0x00000001

    wfx = _WAVEFORMATEX(
        wFormatTag=wave_format_pcm,
        nChannels=1,
        nSamplesPerSec=sample_rate,
        nAvgBytesPerSec=sample_rate * 2,
        nBlockAlign=2,
        wBitsPerSample=16,
        cbSize=0,
    )

    hwi = ctypes.c_void_p()
    mm_err = winmm.waveInOpen(ctypes.byref(hwi), wave_mapper, ctypes.byref(wfx), 0, 0, 0)
    if mm_err != 0 or not hwi.value:
        raise RuntimeError(f"Windows waveInOpen failed (MMRESULT={mm_err}). Check Windows mic privacy permissions.")

    n_samples = int(round(duration_sec * sample_rate))
    buf_bytes = n_samples * 2
    pcm_buf = ctypes.create_string_buffer(buf_bytes)
    hdr = _WAVEHDR()
    hdr.lpData = ctypes.cast(pcm_buf, ctypes.c_void_p)
    hdr.dwBufferLength = buf_bytes
    hdr.dwBytesRecorded = 0
    hdr.dwFlags = 0

    prepared = False
    try:
        err = winmm.waveInPrepareHeader(hwi, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR))
        if err != 0:
            raise RuntimeError(f"waveInPrepareHeader failed (MMRESULT={err}).")
        prepared = True

        err = winmm.waveInAddBuffer(hwi, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR))
        if err != 0:
            raise RuntimeError(f"waveInAddBuffer failed (MMRESULT={err}).")

        err = winmm.waveInStart(hwi)
        if err != 0:
            raise RuntimeError(f"waveInStart failed (MMRESULT={err}).")

        deadline = time.monotonic() + duration_sec + 2.5
        while (hdr.dwFlags & whdr_done) == 0 and time.monotonic() < deadline:
            time.sleep(0.02)

        winmm.waveInStop(hwi)
        winmm.waveInReset(hwi)
        recorded = min(int(hdr.dwBytesRecorded), buf_bytes)
        if recorded < 64:
            raise RuntimeError("Microphone capture returned no audio samples.")
        raw_pcm = pcm_buf.raw[:recorded]
    finally:
        if prepared:
            winmm.waveInUnprepareHeader(hwi, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR))
        winmm.waveInClose(hwi)

    wav_bytes = _wrap_pcm16_wav(raw_pcm, sample_rate=sample_rate, channels=1)
    actual_dur, peak_dbfs, rms_dbfs = _pcm16_stats(raw_pcm, sample_rate)
    return {
        "wav_bytes": wav_bytes,
        "duration_s": round(actual_dur, 3),
        "sample_rate": sample_rate,
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
    }


# ---------------------------------------------------------------------------
# WAV Inspection & Normalization (ensure 16-bit mono PCM when possible)
# ---------------------------------------------------------------------------

def inspect_and_normalize_wav(raw_bytes: bytes) -> tuple[bytes, dict[str, Any]]:
    """Validate WAV bytes; convert multi-channel PCM WAV to 16-bit mono if needed."""
    info: dict[str, Any] = {"is_wav": False}
    if len(raw_bytes) < 44 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        return raw_bytes, info

    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_ch = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            frames = wf.readframes(n_frames)
    except wave.Error as exc:
        info["wav_error"] = str(exc)
        return raw_bytes, info

    info["is_wav"] = True
    info["sample_rate"] = sr
    info["channels"] = n_ch
    info["sampwidth"] = sampwidth
    info["frames"] = n_frames

    if sampwidth == 2 and n_ch == 1:
        dur, peak_db, rms_db = _pcm16_stats(frames, sr)
        info["duration_s"] = round(dur, 3)
        info["peak_dbfs"] = peak_db
        info["rms_dbfs"] = rms_db
        return raw_bytes, info

    # Convert 16-bit stereo or 8/24-bit PCM into 16-bit mono PCM for real_lab.exe
    if sampwidth == 2 and n_ch >= 2 and n_frames > 0:
        total = n_frames * n_ch
        vals = struct.unpack(f"<{total}h", frames[: total * 2])
        mono = [
            max(-32768, min(32767, sum(vals[i : i + n_ch]) // n_ch))
            for i in range(0, total, n_ch)
        ]
        mono_bytes = struct.pack(f"<{len(mono)}h", *mono)
        out_wav = _wrap_pcm16_wav(mono_bytes, sample_rate=sr, channels=1)
        dur, peak_db, rms_db = _pcm16_stats(mono_bytes, sr)
        info["channels"] = 1
        info["converted_to_mono16"] = True
        info["duration_s"] = round(dur, 3)
        info["peak_dbfs"] = peak_db
        info["rms_dbfs"] = rms_db
        return out_wav, info

    info["duration_s"] = round(n_frames / float(sr), 3) if sr > 0 else 0.0
    return raw_bytes, info


def sniff_image_ext(raw_bytes: bytes, fallback: str = ".jpg") -> str:
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP":
        return ".webp"
    return fallback


def decode_b64_payload(data_str: str) -> bytes:
    """Decode raw base64 or a data:...;base64,... URL."""
    s = (data_str or "").strip()
    if "," in s and s.lower().startswith("data:"):
        s = s.split(",", 1)[1]
    return base64.b64decode(s, validate=False)


# ---------------------------------------------------------------------------
# real_lab.exe CLI Construction & Output Parsing
# ---------------------------------------------------------------------------

def build_real_lab_command(
    exe_path: Path,
    meta: dict[str, Any],
    wav_path: Path | None,
    report_html_path: Path,
) -> list[str]:
    """Build exact CLI flags matching apps/real_object_lab/main.cpp."""
    shape = str(meta.get("shape") or "glass").lower()
    material = str(meta.get("material") or "glass").lower()
    dims = meta.get("dimensions") or {}

    cmd = [
        str(exe_path),
        f"--shape={shape}",
        f"--material={material}",
    ]

    def add_pos(flag: str, key: str) -> None:
        v = parse_opt_float(dims.get(key))
        if v is not None and v > 0.0:
            cmd.append(f"--{flag}={v:.4g}")

    if shape == "glass":
        add_pos("d", "d")
        add_pos("h", "h")
        add_pos("t", "t")
        add_pos("tb", "tb")
        add_pos("taper", "taper")
    elif shape == "bar":
        add_pos("l", "l")
        add_pos("w", "w")
        add_pos("t", "t")
    elif shape == "bowl":
        add_pos("r", "r")
        add_pos("h", "h")
        add_pos("t", "t")
        bowl_style = str(dims.get("bowl_style") or "").strip().lower()
        if bowl_style in ("spherical", "cylindrical"):
            cmd.append(f"--bowl-style={bowl_style}")
    elif shape == "bell":
        add_pos("d", "d")
        add_pos("h", "h")
        add_pos("t", "t")
    elif shape == "profile":
        prof = str(dims.get("profile") or "").strip()
        if prof:
            cmd.append(f"--profile={prof}")
        add_pos("t", "t")
        tb_val = parse_opt_float(dims.get("tb"))
        if tb_val is not None and tb_val >= 0.0:
            cmd.append(f"--tb={tb_val:.4g}")

    if wav_path is not None and wav_path.is_file():
        cmd.append(f"--wav={wav_path}")

    cmd.append(f"--report-html={report_html_path}")
    return cmd


def parse_real_lab_output(stdout_text: str) -> dict[str, Any]:
    """Parse real_lab.exe stdout into structured mesh, predicted, comparison, and doublet metrics."""
    parsed: dict[str, Any] = {
        "mesh": {},
        "summary": {},
        "predicted": [],
        "comparison": [],
        "crack_detected": False,
        "doublets": [],
    }

    # Mesh line: Mesh: 1280 hexes (4608 DOFs) | Mass: 158.4 g | Solve: 84.2 ms
    m_mesh = re.search(
        r"Mesh:\s*(\d+)\s*hexes\s*\((\d+)\s*DOFs\)\s*\|\s*Mass:\s*([0-9.]+)\s*g\s*\|\s*Solve:\s*([0-9.]+)\s*ms",
        stdout_text,
    )
    if m_mesh:
        parsed["mesh"] = {
            "hexes": int(m_mesh.group(1)),
            "dofs": int(m_mesh.group(2)),
            "mass_g": float(m_mesh.group(3)),
            "solve_ms": float(m_mesh.group(4)),
        }

    # Comparison summary line:
    # Matched: 4 / 6 partials | Mean |Error|: 8.42 ct | Match Score: 92.3 / 100 | Broadband T60: 1.45 s
    m_sum = re.search(
        r"Matched:\s*(\d+)\s*/\s*(\d+)\s*partials\s*\|\s*Mean\s*\|Error\|:\s*([0-9.]+)\s*ct\s*\|\s*"
        r"Match\s*Score:\s*([0-9.]+)\s*/\s*100\s*\|\s*Broadband\s*T60:\s*([0-9.]+)\s*s",
        stdout_text,
    )
    if m_sum:
        parsed["summary"] = {
            "matched": int(m_sum.group(1)),
            "total": int(m_sum.group(2)),
            "mean_abs_cent_error": float(m_sum.group(3)),
            "match_score": float(m_sum.group(4)),
            "broadband_t60_s": float(m_sum.group(5)),
        }

    section = None
    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if "3D QM6/EAS-9 FEM PREDICTION:" in line:
            section = "predicted"
            continue
        if "REAL MEASURED AUDIO vs. 3D QM6/EAS-9 FEM PREDICTION" in line:
            section = "comparison"
            continue
        if "[ASYMMETRY / CRACK CHECK]" in line:
            section = "doublet"
            if "SPLIT DOUBLET DETECTED" in line:
                parsed["crack_detected"] = True
            continue

        if section == "predicted" and "|" in line:
            cols = [c.strip() for c in line.split("|")]
            if len(cols) == 6 and re.match(r"^[0-9]+(\.[0-9]+)?$", cols[1]):
                parsed["predicted"].append({
                    "mode": cols[0],
                    "freq_hz": float(cols[1]),
                    "note": cols[2],
                    "pred_q_inv": cols[3],
                    "t60_s": parse_opt_float(cols[4]),
                    "excit": cols[5],
                })
        elif section == "comparison" and "|" in line:
            cols = [c.strip() for c in line.split("|")]
            if len(cols) == 9 and re.match(r"^[0-9]+(\.[0-9]+)?$", cols[1]):
                real_hz = parse_opt_float(cols[3])
                err_ct = parse_opt_float(cols[4])
                parsed["comparison"].append({
                    "mode": cols[0],
                    "fem_hz": float(cols[1]),
                    "note": cols[2],
                    "real_hz": real_hz,
                    "cent_error": err_ct,
                    "pred_q_inv": cols[5],
                    "real_q_inv": None if cols[6] == "--" else cols[6],
                    "t60_s": parse_opt_float(cols[7]),
                    "snr": None if cols[8] == "--" else cols[8],
                    "matched": real_hz is not None,
                })
        elif section == "doublet":
            # Near 1345.2 Hz: 1340.10 Hz & 1354.20 Hz  ->  Split = 18.1 ct  (beat = 14.10 Hz)
            m_dbl = re.search(
                r"Near\s+([0-9.]+)\s*Hz:\s*([0-9.]+)\s*Hz\s*&\s*([0-9.]+)\s*Hz\s*->\s*"
                r"Split\s*=\s*([0-9.]+)\s*ct\s*\(beat\s*=\s*([0-9.]+)\s*Hz\)",
                line,
            )
            if m_dbl:
                parsed["crack_detected"] = True
                parsed["doublets"].append({
                    "ref_hz": float(m_dbl.group(1)),
                    "lo_hz": float(m_dbl.group(2)),
                    "hi_hz": float(m_dbl.group(3)),
                    "split_cents": float(m_dbl.group(4)),
                    "beat_hz": float(m_dbl.group(5)),
                })

    if parsed["predicted"] and "fundamental_hz" not in parsed["summary"]:
        parsed["summary"]["fundamental_hz"] = parsed["predicted"][0]["freq_hz"]
        parsed["summary"]["fundamental_note"] = parsed["predicted"][0]["note"]

    return parsed


# ---------------------------------------------------------------------------
# Multipart Parser (Pure Python 3.12+ stdlib via email.parser)
# ---------------------------------------------------------------------------

def parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Parse multipart/form-data into (fields_dict, files_list) using stdlib email.parser."""
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(header_block + body)
    fields: dict[str, str] = {}
    files: list[dict[str, Any]] = []

    if not msg.is_multipart():
        return fields, files

    for part in msg.iter_parts():
        disp = part.get_content_disposition()
        if disp != "form-data":
            continue
        name = part.get_param("name", header="content-disposition") or ""
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            files.append({
                "field": name,
                "filename": filename,
                "content_type": part.get_content_type(),
                "data": payload,
            })
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")

    return fields, files


# ---------------------------------------------------------------------------
# Server State & HTTP Handler
# ---------------------------------------------------------------------------

class CaptureBridgeServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        captures_dir: Path,
        lan_ip: str,
        real_lab_exe: Path | None,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.captures_dir = captures_dir.resolve()
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.lan_ip = lan_ip
        self.real_lab_exe = real_lab_exe
        self.ssl_context = ssl_context
        self.mic_lock = threading.Lock()
        self.mic_slots_lock = threading.Lock()
        self.mic_slots: dict[str, dict[str, Any]] = {}
        self.mic_slot_order: list[str] = []
        super().__init__(server_address, CaptureBridgeHandler)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        if self.ssl_context is not None:
            try:
                request = self.ssl_context.wrap_socket(request, server_side=True)
            except (ssl.SSLError, OSError) as exc:
                if not getattr(self, "quiet", False):
                    msg = str(exc)
                    if "HTTP_REQUEST" in msg:
                        sys.stdout.write(
                            f"[TLS] {client_address[0]} sent plain HTTP — open https://{self.lan_ip}:{self.server_address[1]}\n"
                        )
                        sys.stdout.flush()
                self.shutdown_request(request)
                return
        super().process_request_thread(request, client_address)

    def store_pc_mic_slot(self, info: dict[str, Any]) -> str:
        slot_id = uuid.uuid4().hex[:12]
        with self.mic_slots_lock:
            self.mic_slots[slot_id] = info
            self.mic_slot_order.append(slot_id)
            while len(self.mic_slot_order) > MAX_PC_MIC_SLOTS:
                oldest = self.mic_slot_order.pop(0)
                self.mic_slots.pop(oldest, None)
        return slot_id

    def get_pc_mic_slot(self, slot_id: str) -> dict[str, Any] | None:
        with self.mic_slots_lock:
            return self.mic_slots.get(slot_id)


class CaptureBridgeHandler(BaseHTTPRequestHandler):
    server: CaptureBridgeServer

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "quiet", False):
            return
        ts = _dt.datetime.now().strftime("%H:%M:%S")
        sys.stdout.write(f"[{ts}] {self.client_address[0]} {fmt % args}\n")
        sys.stdout.flush()

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_body(self) -> bytes | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length header."})
            return None
        if length < 0 or length > MAX_REQUEST_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"ok": False, "error": f"Request body too large (limit {MAX_REQUEST_BYTES // (1024 * 1024)} MB)."},
            )
            return None
        return self.rfile.read(length) if length > 0 else b""

    # ---- GET Routes ----

    def do_GET(self) -> None:
        parsed_url = urllib.parse.urlsplit(self.path)
        raw_path = parsed_url.path

        if raw_path in ("/", "/index.html"):
            self._handle_index()
            return
        if raw_path == "/api/status":
            self._handle_status()
            return
        if raw_path == "/api/captures":
            self._handle_list_captures()
            return
        if raw_path.startswith("/captures/"):
            self._handle_serve_capture(raw_path[len("/captures/"):])
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})

    def _handle_index(self) -> None:
        if not INDEX_HTML_PATH.is_file():
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": "index.html missing."})
            return
        self._send_bytes(HTTPStatus.OK, INDEX_HTML_PATH.read_bytes(), "text/html; charset=utf-8")

    def _handle_status(self) -> None:
        exe = self.server.real_lab_exe
        if exe is None or not exe.is_file():
            exe = find_real_lab_exe()
            self.server.real_lab_exe = exe
        port = self.server.server_address[1]
        scheme = "https" if self.server.ssl_context is not None else "http"
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "real_lab_found": exe is not None and exe.is_file(),
                "real_lab_path": str(exe) if exe is not None else None,
                "scheme": scheme,
                "https_enabled": self.server.ssl_context is not None,
                "lan_ip": self.server.lan_ip,
                "lan_url": f"{scheme}://{self.server.lan_ip}:{port}",
                "local_url": f"{scheme}://127.0.0.1:{port}",
                "captures_dir": str(self.server.captures_dir),
                "platform": sys.platform,
                "pc_mic_supported": sys.platform == "win32",
                "shapes": SHAPES,
                "materials": MATERIALS,
            },
        )

    def _handle_list_captures(self) -> None:
        items: list[dict[str, Any]] = []
        base = self.server.captures_dir
        if base.is_dir():
            dirs = sorted(
                (p for p in base.iterdir() if p.is_dir()),
                key=lambda p: p.name,
                reverse=True,
            )
            for cap_dir in dirs[:100]:
                meta_path = cap_dir / "meta.json"
                meta: dict[str, Any] = {}
                if meta_path.is_file():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        meta = {}
                folder = cap_dir.name
                photos = sorted(
                    f.name
                    for f in cap_dir.iterdir()
                    if f.is_file() and f.name.startswith("photo_") and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
                )
                audio_file = None
                if (cap_dir / "tap.wav").is_file():
                    audio_file = "tap.wav"
                else:
                    for f in sorted(cap_dir.iterdir()):
                        if f.is_file() and f.name.startswith("tap."):
                            audio_file = f.name
                            break
                report_exists = (cap_dir / "report.html").is_file()
                output_exists = (cap_dir / "real_lab_output.txt").is_file()
                items.append({
                    "folder": folder,
                    "name": meta.get("name") or folder,
                    "created_at": meta.get("created_at"),
                    "shape": meta.get("shape"),
                    "material": meta.get("material"),
                    "dimensions": meta.get("dimensions") or {},
                    "weight_g": meta.get("weight_g"),
                    "scale_ref": meta.get("scale_ref"),
                    "photos": [f"/captures/{urllib.parse.quote(folder)}/{urllib.parse.quote(p)}" for p in photos],
                    "audio_url": (
                        f"/captures/{urllib.parse.quote(folder)}/{urllib.parse.quote(audio_file)}"
                        if audio_file
                        else None
                    ),
                    "report_url": (
                        f"/captures/{urllib.parse.quote(folder)}/report.html"
                        if report_exists
                        else None
                    ),
                    "output_url": (
                        f"/captures/{urllib.parse.quote(folder)}/real_lab_output.txt"
                        if output_exists
                        else None
                    ),
                    "summary": (meta.get("analysis") or {}).get("summary") or {},
                    "crack_detected": bool((meta.get("analysis") or {}).get("crack_detected", False)),
                })

        self._send_json(HTTPStatus.OK, {"ok": True, "captures": items})

    def _handle_serve_capture(self, encoded_rel: str) -> None:
        # Strict path-traversal guard: reject encoded dots, backslashes, null bytes, drive prefixes.
        if "\x00" in encoded_rel:
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Forbidden path."})
            return
        decoded_rel = urllib.parse.unquote(encoded_rel)
        if "\x00" in decoded_rel or "\\" in decoded_rel or decoded_rel.startswith("/"):
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Forbidden path."})
            return

        parts = [p for p in decoded_rel.split("/") if p != ""]
        if not parts or any(p in (".", "..") or ":" in p for p in parts):
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Path traversal blocked."})
            return

        normalized = posixpath.normpath("/".join(parts))
        if normalized.startswith("..") or normalized.startswith("/"):
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Path traversal blocked."})
            return

        base_dir = self.server.captures_dir.resolve()
        target = (base_dir / Path(*parts)).resolve()
        try:
            if not target.is_relative_to(base_dir) or target == base_dir:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Path traversal blocked."})
                return
        except ValueError:
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Path traversal blocked."})
            return

        if not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "File not found."})
            return

        ctype, _ = mimetypes.guess_type(target.name)
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/json":
            ctype = f"{ctype}; charset=utf-8"
        self._send_bytes(HTTPStatus.OK, target.read_bytes(), ctype)

    # ---- POST Routes ----

    def do_POST(self) -> None:
        parsed_url = urllib.parse.urlsplit(self.path)
        raw_path = parsed_url.path

        if raw_path == "/api/capture-pc-mic":
            self._handle_capture_pc_mic()
            return
        if raw_path == "/api/save-and-analyze":
            self._handle_save_and_analyze()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})

    def _handle_capture_pc_mic(self) -> None:
        body = self._read_body()
        if body is None:
            return
        duration_sec = 2.5
        if body:
            try:
                payload = json.loads(body.decode("utf-8"))
                d = parse_opt_float(payload.get("duration_sec"))
                if d is not None:
                    duration_sec = max(0.5, min(10.0, d))
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass

        if not self.server.mic_lock.acquire(blocking=False):
            self._send_json(
                HTTPStatus.CONFLICT,
                {"ok": False, "error": "PC microphone is already recording another tap."},
            )
            return

        try:
            rec = record_pc_mic_wav(duration_sec=duration_sec, sample_rate=48000)
        except RuntimeError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:  # pragma: no cover - defensive guard
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"Mic error: {exc}"})
            return
        finally:
            self.server.mic_lock.release()

        slot_id = self.server.store_pc_mic_slot(rec)
        wav_bytes = rec["wav_bytes"]
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "pc_mic_id": slot_id,
                "duration_s": rec["duration_s"],
                "sample_rate": rec["sample_rate"],
                "peak_dbfs": rec["peak_dbfs"],
                "rms_dbfs": rec["rms_dbfs"],
                "size_bytes": len(wav_bytes),
                "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
            },
        )

    def _handle_save_and_analyze(self) -> None:
        body = self._read_body()
        if body is None:
            return

        ctype = self.headers.get("Content-Type", "")
        fields: dict[str, Any] = {}
        photo_blobs: list[tuple[str, bytes]] = []
        audio_blob: tuple[str, bytes] | None = None

        if "multipart/form-data" in ctype.lower():
            form_fields, form_files = parse_multipart_form(ctype, body)
            fields.update(form_fields)
            # Support optional JSON-encoded scale_ref inside multipart field
            if isinstance(fields.get("scale_ref"), str) and fields["scale_ref"].startswith("{"):
                try:
                    fields["scale_ref"] = json.loads(fields["scale_ref"])
                except json.JSONDecodeError:
                    pass
            for f in form_files:
                fname = (f.get("filename") or "").lower()
                ffield = (f.get("field") or "").lower()
                fctype = (f.get("content_type") or "").lower()
                if ffield in ("audio", "tap", "wav") or fctype.startswith("audio/") or fname.endswith((".wav", ".m4a", ".mp3", ".ogg", ".webm")):
                    audio_blob = (f.get("filename") or "tap.wav", f["data"])
                else:
                    photo_blobs.append((f.get("filename") or "photo.jpg", f["data"]))
        else:
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON payload: {exc}"})
                return
            if not isinstance(payload, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "JSON body must be an object."})
                return
            fields.update(payload)

            raw_photos = payload.get("photos") or []
            if isinstance(raw_photos, list):
                for idx, item in enumerate(raw_photos):
                    try:
                        if isinstance(item, str) and item.strip():
                            photo_blobs.append((f"photo_{idx + 1}.jpg", decode_b64_payload(item)))
                        elif isinstance(item, dict) and item.get("data"):
                            photo_blobs.append((str(item.get("filename") or f"photo_{idx + 1}.jpg"), decode_b64_payload(str(item["data"]))))
                    except Exception:
                        continue

            if payload.get("audio_b64"):
                try:
                    audio_blob = (
                        str(payload.get("audio_filename") or "tap.wav"),
                        decode_b64_payload(str(payload["audio_b64"])),
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid audio_b64: {exc}"})
                    return

        # Extract & validate core fields
        name = str(fields.get("name") or "").strip() or "Captured Object"
        shape = str(fields.get("shape") or "glass").strip().lower()
        if shape not in VALID_SHAPE_IDS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Unsupported shape '{shape}'."})
            return

        material = str(fields.get("material") or "glass").strip().lower()
        if material not in VALID_MATERIAL_IDS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Unsupported material '{material}'."})
            return

        raw_dims = fields.get("dimensions") if isinstance(fields.get("dimensions"), dict) else {}

        def get_dim(key: str) -> Any:
            if key in raw_dims and raw_dims[key] not in (None, ""):
                return raw_dims[key]
            return fields.get(key)

        dims: dict[str, Any] = {}
        for num_key in ("d", "h", "t", "tb", "l", "w", "r", "taper"):
            val = parse_opt_float(get_dim(num_key))
            if val is not None:
                dims[num_key] = val
        if get_dim("profile"):
            dims["profile"] = str(get_dim("profile")).strip()
        if get_dim("bowl_style"):
            dims["bowl_style"] = str(get_dim("bowl_style")).strip().lower()

        weight_g = parse_opt_float(fields.get("weight_g"))
        scale_ref = fields.get("scale_ref")
        notes = str(fields.get("notes") or "").strip()

        # Resolve PC mic slot if no direct audio upload was sent
        pc_mic_id = str(fields.get("pc_mic_id") or "").strip()
        if audio_blob is None and pc_mic_id:
            slot = self.server.get_pc_mic_slot(pc_mic_id)
            if slot is None:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "PC mic recording expired or not found — please tap again."},
                )
                return
            audio_blob = ("tap.wav", slot["wav_bytes"])

        # Allocate capture directory: captures/<YYYYMMDD_HHMMSS>_<slug>/
        now = _dt.datetime.now()
        base_folder = f"{now.strftime('%Y%m%d_%H%M%S')}_{slugify(name, shape)}"
        cap_dir = self.server.captures_dir / base_folder
        suffix = 2
        while cap_dir.exists():
            cap_dir = self.server.captures_dir / f"{base_folder}_{suffix}"
            suffix += 1
        cap_dir.mkdir(parents=True, exist_ok=False)
        folder = cap_dir.name

        # Save photos
        saved_photos: list[str] = []
        for idx, (orig_name, raw_bytes) in enumerate(photo_blobs, start=1):
            if not raw_bytes:
                continue
            ext = sniff_image_ext(raw_bytes, fallback=Path(orig_name).suffix.lower() or ".jpg")
            if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                ext = ".jpg"
            fname = f"photo_{idx}{ext}"
            (cap_dir / fname).write_bytes(raw_bytes)
            saved_photos.append(fname)

        # Save audio
        saved_audio_name: str | None = None
        wav_for_lab: Path | None = None
        audio_info: dict[str, Any] = {}
        if audio_blob is not None and audio_blob[1]:
            orig_audio_name, raw_audio = audio_blob
            norm_bytes, audio_info = inspect_and_normalize_wav(raw_audio)
            if audio_info.get("is_wav"):
                saved_audio_name = "tap.wav"
                wav_for_lab = cap_dir / saved_audio_name
                wav_for_lab.write_bytes(norm_bytes)
            else:
                ext = Path(orig_audio_name).suffix.lower()
                if not re.match(r"^\.[a-z0-9]{1,5}$", ext):
                    ext = ".bin"
                saved_audio_name = f"tap{ext}"
                (cap_dir / saved_audio_name).write_bytes(raw_audio)

        meta: dict[str, Any] = {
            "folder": folder,
            "created_at": now.isoformat(timespec="seconds"),
            "name": name,
            "shape": shape,
            "material": material,
            "dimensions": dims,
            "weight_g": weight_g,
            "scale_ref": scale_ref,
            "notes": notes,
            "photos": saved_photos,
            "audio": saved_audio_name,
            "audio_info": audio_info,
        }

        # Run real_lab.exe if available
        exe = self.server.real_lab_exe
        if exe is None or not exe.is_file():
            exe = find_real_lab_exe()
            self.server.real_lab_exe = exe

        report_path = cap_dir / "report.html"
        output_path = cap_dir / "real_lab_output.txt"

        real_lab_result: dict[str, Any] = {
            "found": exe is not None and exe.is_file(),
            "ran": False,
            "returncode": None,
            "command": [],
            "stdout": "",
            "stderr": "",
            "parsed": None,
            "error": None,
        }

        if exe is not None and exe.is_file():
            if shape == "profile" and not dims.get("profile"):
                real_lab_result["error"] = "Shape 'profile' requires a non-empty --profile string."
            else:
                cmd = build_real_lab_command(exe, meta, wav_for_lab, report_path)
                real_lab_result["command"] = cmd
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(cap_dir),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=20,
                    )
                    real_lab_result["ran"] = True
                    real_lab_result["returncode"] = proc.returncode
                    real_lab_result["stdout"] = proc.stdout
                    real_lab_result["stderr"] = proc.stderr
                    combined_out = proc.stdout
                    if proc.stderr.strip():
                        combined_out = combined_out + "\n--- STDERR ---\n" + proc.stderr
                    output_path.write_text(combined_out, encoding="utf-8")
                    parsed_out = parse_real_lab_output(proc.stdout)
                    real_lab_result["parsed"] = parsed_out
                    meta["analysis"] = {
                        "returncode": proc.returncode,
                        "mesh": parsed_out.get("mesh"),
                        "summary": parsed_out.get("summary"),
                        "crack_detected": parsed_out.get("crack_detected"),
                        "doublets": parsed_out.get("doublets"),
                        "has_report": report_path.is_file(),
                    }
                    if proc.returncode != 0:
                        real_lab_result["error"] = (
                            proc.stderr.strip() or f"real_lab.exe exited with code {proc.returncode}"
                        )
                except subprocess.TimeoutExpired:
                    real_lab_result["error"] = "real_lab.exe timed out after 20 seconds."
                except OSError as exc:
                    real_lab_result["error"] = f"Failed to launch real_lab.exe: {exc}"
        else:
            real_lab_result["error"] = (
                "build/Release/real_lab.exe not found yet. Capture files were saved cleanly; "
                "build real_lab with: cmake --build build --config Release --target real_lab"
            )

        (cap_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        q_folder = urllib.parse.quote(folder)
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "folder": folder,
                "meta_url": f"/captures/{q_folder}/meta.json",
                "photos": [f"/captures/{q_folder}/{urllib.parse.quote(p)}" for p in saved_photos],
                "audio_url": (
                    f"/captures/{q_folder}/{urllib.parse.quote(saved_audio_name)}"
                    if saved_audio_name
                    else None
                ),
                "report_url": f"/captures/{q_folder}/report.html" if report_path.is_file() else None,
                "output_url": f"/captures/{q_folder}/real_lab_output.txt" if output_path.is_file() else None,
                "real_lab": real_lab_result,
                "meta": meta,
            },
        )


# ---------------------------------------------------------------------------
# Automated Headless Self-Test (--self-test)
# ---------------------------------------------------------------------------

def _make_synthetic_jpeg() -> bytes:
    """Return a minimal valid JPEG byte stream (SOI + APP0 + EOI)."""
    return (
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        b"\xff\xdb\x00\x43\x00" + bytes([16] * 64) + b"\xff\xd9"
    )


def _make_synthetic_glass_wav(duration_s: float = 1.2, sr: int = 48000) -> bytes:
    """Generate a synthetic 48 kHz 16-bit mono PCM drinking-glass ring WAV."""
    n = int(duration_s * sr)
    samples = []
    f1, f2 = 1320.0, 2910.0
    for i in range(n):
        t = i / float(sr)
        env1 = math.exp(-2.8 * t) * min(1.0, t / 0.002)
        env2 = math.exp(-5.0 * t) * min(1.0, t / 0.002)
        val = 0.65 * env1 * math.sin(2.0 * math.pi * f1 * t) + 0.22 * env2 * math.sin(2.0 * math.pi * f2 * t)
        samples.append(max(-32767, min(32767, int(round(val * 32767.0)))))
    pcm = struct.pack(f"<{n}h", *samples)
    return _wrap_pcm16_wav(pcm, sample_rate=sr, channels=1)


def _http_request(
    url: str,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    ssl_context: ssl.SSLContext | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=25, context=ssl_context) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def run_self_test() -> int:
    print("======================================================================")
    print("  CAPTURE BRIDGE COMPANION — HEADLESS SELF-TEST SUITE")
    print("======================================================================")

    all_ok = True
    tmp_dir_path: Path | None = None

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal all_ok
        all_ok = all_ok and cond
        tag = "PASS" if cond else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"  [{tag}] {label}{suffix}")

    with tempfile.TemporaryDirectory(prefix="capture_bridge_selftest_") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        captures_dir = tmp_dir_path / "captures"
        lan_ip = detect_lan_ipv4()
        real_lab_exe = find_real_lab_exe()

        srv = CaptureBridgeServer(("127.0.0.1", 0), captures_dir, lan_ip, real_lab_exe)
        srv.quiet = True  # type: ignore[attr-defined]
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()

        try:
            # 1. GET /
            st, body, hdrs = _http_request(f"{base}/")
            html_txt = body.decode("utf-8", errors="replace")
            ext_urls = re.findall(r"https?://", html_txt, flags=re.IGNORECASE)
            check(
                "GET / serves mobile UI HTML with 0 external URLs",
                st == 200 and "<!DOCTYPE html>" in html_txt and "caliperCanvas" in html_txt and len(ext_urls) == 0,
                f"HTTP {st}, {len(body)} bytes, ext_urls={len(ext_urls)}",
            )

            # 2. GET /api/status
            st, body, _ = _http_request(f"{base}/api/status")
            status_json = json.loads(body.decode("utf-8"))
            check(
                "GET /api/status returns valid config & capabilities",
                st == 200
                and status_json.get("ok") is True
                and len(status_json.get("shapes", [])) == 5
                and len(status_json.get("materials", [])) == 10
                and isinstance(status_json.get("real_lab_found"), bool),
                f"real_lab_found={status_json.get('real_lab_found')}, lan_ip={status_json.get('lan_ip')}",
            )

            # 3. POST /api/save-and-analyze (JSON with synthetic JPEG + synthetic 48 kHz WAV)
            syn_jpg = _make_synthetic_jpeg()
            syn_wav = _make_synthetic_glass_wav()
            payload = {
                "name": "SelfTest Tumbler Glass",
                "shape": "glass",
                "material": "glass",
                "dimensions": {"d": 75.0, "h": 100.0, "t": 2.5, "tb": 6.0, "taper": 0.92},
                "weight_g": 162.5,
                "scale_ref": {"preset": "2eur", "mm": 25.75, "px_per_mm": 12.4},
                "photos": [f"data:image/jpeg;base64,{base64.b64encode(syn_jpg).decode('ascii')}"],
                "audio_b64": base64.b64encode(syn_wav).decode("ascii"),
                "audio_filename": "tap.wav",
            }
            st, body, _ = _http_request(
                f"{base}/api/save-and-analyze",
                method="POST",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            save_json = json.loads(body.decode("utf-8"))
            folder = save_json.get("folder", "")
            saved_dir = captures_dir / folder
            files_ok = (
                (saved_dir / "meta.json").is_file()
                and (saved_dir / "photo_1.jpg").is_file()
                and (saved_dir / "tap.wav").is_file()
            )
            check(
                "POST /api/save-and-analyze (JSON) persists meta.json + photo_1.jpg + tap.wav",
                st == 200 and save_json.get("ok") is True and files_ok,
                f"folder={folder}, real_lab_ran={save_json.get('real_lab', {}).get('ran')}",
            )

            # Verify serving saved files via /captures/<folder>/...
            st_p, body_p, _ = _http_request(f"{base}{save_json['photos'][0]}")
            st_a, body_a, _ = _http_request(f"{base}{save_json['audio_url']}")
            check(
                "GET /captures/<folder>/photo_1.jpg & tap.wav return exact saved bytes",
                st_p == 200 and body_p == syn_jpg and st_a == 200 and body_a == syn_wav,
                f"photo={len(body_p)}B, wav={len(body_a)}B",
            )

            # 4. POST /api/save-and-analyze via multipart/form-data
            boundary = "----CaptureBridgeSelfTestBoundary"
            mp_parts = [
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\nKitchen Knife Bar\r\n".encode(),
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"shape\"\r\n\r\nbar\r\n".encode(),
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"material\"\r\n\r\nstainless\r\n".encode(),
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"l\"\r\n\r\n200\r\n".encode(),
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"w\"\r\n\r\n24\r\n".encode(),
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"t\"\r\n\r\n2.0\r\n".encode(),
                (
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"knife.jpg\"\r\n"
                    f"Content-Type: image/jpeg\r\n\r\n"
                ).encode()
                + syn_jpg
                + b"\r\n",
                (
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"tap.wav\"\r\n"
                    f"Content-Type: audio/wav\r\n\r\n"
                ).encode()
                + syn_wav
                + b"\r\n",
                f"--{boundary}--\r\n".encode(),
            ]
            st_mp, body_mp, _ = _http_request(
                f"{base}/api/save-and-analyze",
                method="POST",
                data=b"".join(mp_parts),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            mp_json = json.loads(body_mp.decode("utf-8"))
            check(
                "POST /api/save-and-analyze (multipart/form-data) works cleanly",
                st_mp == 200 and mp_json.get("ok") is True and len(mp_json.get("photos", [])) == 1,
                f"folder={mp_json.get('folder')}",
            )

            # 5. GET /api/captures
            st_c, body_c, _ = _http_request(f"{base}/api/captures")
            caps_json = json.loads(body_c.decode("utf-8"))
            check(
                "GET /api/captures lists saved captures newest-first",
                st_c == 200
                and caps_json.get("ok") is True
                and len(caps_json.get("captures", [])) == 2
                and all(c.get("photos") and c.get("audio_url") for c in caps_json["captures"]),
                f"count={len(caps_json.get('captures', []))}",
            )

            # 6. Path-traversal rejection
            traversal_paths = [
                "/captures/../server.py",
                "/captures/%2e%2e/server.py",
                "/captures/..%5cserver.py",
                f"/captures/{folder}/../../server.py",
            ]
            trav_statuses = []
            for tp in traversal_paths:
                # Send raw path without client-side dot normalization using http.client
                import http.client

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("GET", tp)
                resp = conn.getresponse()
                resp.read()
                trav_statuses.append(resp.status)
                conn.close()
            check(
                "Path traversal attempts rejected with 403/404",
                all(code in (403, 404) for code in trav_statuses),
                f"statuses={trav_statuses}",
            )

            # 7. Output parser unit verification (matching apps/real_object_lab/main.cpp format)
            sample_stdout = (
                "  3D QM6/EAS-9 FEM PREDICTION: Drinking / Wine Glass (Soda-Lime Glass)\n"
                "  Mesh: 1280 hexes (4608 DOFs) | Mass: 158.4 g | Solve: 84.2 ms\n"
                "  m=2 x2   |   1320.50 | E6 (+2 ct)     |  6.00e-04 |    2.78 |  100%\n"
                "  REAL MEASURED AUDIO vs. 3D QM6/EAS-9 FEM PREDICTION\n"
                "  Matched: 3 / 4 partials | Mean |Error|: 6.25 ct | Match Score: 94.1 / 100 | Broadband T60: 1.85 s\n"
                "  m=2      |   1320.50 | E6          |   1324.10 |    +4.7  |  6.00e-04 |  6.40e-04 |   2.61 |  42.3dB\n"
                "  [ASYMMETRY / CRACK CHECK] SPLIT DOUBLET DETECTED!\n"
                "    Near  1320.5 Hz: 1318.20 Hz & 1331.90 Hz  ->  Split = 17.9 ct  (beat = 13.70 Hz)\n"
            )
            parsed_sample = parse_real_lab_output(sample_stdout)
            check(
                "real_lab.exe stdout parser extracts mesh, Hz, cents, Q^-1, and doublet split",
                parsed_sample["mesh"].get("hexes") == 1280
                and parsed_sample["summary"].get("matched") == 3
                and abs(parsed_sample["summary"].get("mean_abs_cent_error", 0.0) - 6.25) < 1e-6
                and len(parsed_sample["comparison"]) == 1
                and parsed_sample["crack_detected"] is True
                and abs(parsed_sample["doublets"][0]["split_cents"] - 17.9) < 1e-6,
                f"matched={parsed_sample['summary'].get('matched')}, split={parsed_sample['doublets'][0]['split_cents']} ct",
            )

            # 8. HTTPS self-signed TLS check (when openssl is available)
            openssl_bin = find_openssl_exe()
            if openssl_bin is not None:
                tls_dir = tmp_dir_path / ".tls"
                cert_p, key_p = ensure_self_signed_cert(tls_dir, lan_ip)
                srv_tls = CaptureBridgeServer(
                    ("127.0.0.1", 0),
                    captures_dir,
                    lan_ip,
                    real_lab_exe,
                    ssl_context=create_server_ssl_context(cert_p, key_p),
                )
                srv_tls.quiet = True  # type: ignore[attr-defined]
                tls_port = srv_tls.server_address[1]
                t_tls = threading.Thread(target=srv_tls.serve_forever, daemon=True)
                t_tls.start()
                try:
                    client_ctx = ssl._create_unverified_context()
                    st_tls, body_tls, _ = _http_request(
                        f"https://127.0.0.1:{tls_port}/api/status", ssl_context=client_ctx
                    )
                    tls_json = json.loads(body_tls.decode("utf-8"))
                    check(
                        "HTTPS self-signed TLS mode serves /api/status cleanly (enables LAN Phone Mic)",
                        st_tls == 200 and tls_json.get("https_enabled") is True and tls_json.get("scheme") == "https",
                        f"openssl={openssl_bin.name}, HTTP {st_tls}",
                    )
                finally:
                    srv_tls.shutdown()
                    srv_tls.server_close()
        finally:
            srv.shutdown()
            srv.server_close()

    check(
        "Temporary self-test capture directory cleaned up",
        tmp_dir_path is not None and not tmp_dir_path.exists(),
    )

    print("======================================================================")
    print(f"  SELF-TEST RESULT: {'ALL CHECKS PASSED' if all_ok else 'FAILED'}")
    print("======================================================================")
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mobile-friendly local capture bridge for Real-World Physical Object Acoustic Lab (real_lab.exe)."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="Server port (default: 8765)")
    parser.add_argument(
        "--captures-dir",
        default="captures",
        help="Directory to store captured photos, WAVs, metadata, and HTML reports (default: captures)",
    )
    tls_group = parser.add_mutually_exclusive_group()
    tls_group.add_argument(
        "--https",
        action="store_true",
        help="Require HTTPS (auto-generates local self-signed cert via openssl for live LAN Phone Mic).",
    )
    tls_group.add_argument(
        "--http",
        action="store_true",
        help="Serve over plain HTTP instead of auto-enabling HTTPS.",
    )
    parser.add_argument("--cert", default="", help="Optional path to custom PEM certificate for HTTPS.")
    parser.add_argument("--key", default="", help="Optional path to custom PEM private key for HTTPS.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run automated headless verification suite and exit.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    captures_path = Path(args.captures_dir)
    if not captures_path.is_absolute():
        captures_path = (Path.cwd() / captures_path).resolve()

    lan_ip = detect_lan_ipv4()
    real_lab_exe = find_real_lab_exe()

    # Default: auto-try HTTPS so iOS Safari / Android Chrome unlock live 48 kHz WebAudio Phone Mic over Wi-Fi!
    ssl_ctx: ssl.SSLContext | None = None
    tls_note = ""
    if not args.http:
        try:
            if args.cert and args.key:
                cert_p, key_p = Path(args.cert), Path(args.key)
            else:
                cert_p, key_p = ensure_self_signed_cert(captures_path / ".tls", lan_ip)
            ssl_ctx = create_server_ssl_context(cert_p, key_p)
            tls_note = f"Auto-HTTPS enabled (cert: {cert_p}) — tap 'Advanced -> Proceed' once on phone for live 48 kHz Phone Mic."
        except RuntimeError as exc:
            if args.https:
                print(f"[Error] --https requested but TLS setup failed: {exc}", file=sys.stderr)
                return 2
            tls_note = (
                f"Plain HTTP fallback ({exc}). Native Phone Mic picker & PC Mic still work; "
                "re-run with --https once OpenSSL is available for live WebAudio Phone Mic."
            )
    else:
        tls_note = "Plain HTTP mode (--http). Run with --https for live 48 kHz WebAudio Phone Mic over LAN."

    srv = CaptureBridgeServer((args.host, args.port), captures_path, lan_ip, real_lab_exe, ssl_context=ssl_ctx)
    actual_port = srv.server_address[1]
    scheme = "https" if ssl_ctx is not None else "http"

    print("======================================================================")
    print("  Alchemist 3D — Mobile Physical Capture Companion")
    print("======================================================================")
    print(f"  Phone URL : {scheme}://{lan_ip}:{actual_port}")
    print(f"  Local URL : {scheme}://127.0.0.1:{actual_port}")
    print(f"  TLS Mode  : {tls_note}")
    print(f"  Captures  : {captures_path}")
    if real_lab_exe:
        print(f"  real_lab  : FOUND ({real_lab_exe})")
    else:
        print("  real_lab  : NOT BUILT YET (build/Release/real_lab.exe)")
        print("              Build with: cmake --build build --config Release --target real_lab")
    print("======================================================================")
    print("  Open the Phone URL on your smartphone (same Wi-Fi). Press Ctrl+C to stop.\n")

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Capture Bridge server...")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
