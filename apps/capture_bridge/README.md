# Mobile Capture Companion (`apps/capture_bridge`)

A zero-dependency, pure-Python-3 local companion web app that lets you open your PC's LAN URL on your smartphone to rapidly capture **photos + 2-tap millimeter caliper dimensions + kitchen-scale weight + lossless 48 kHz phone-mic tap audio** for real physical objects (drinking glass, wine glass, knife, fork, metal bowl, mug, bell) and immediately compare them against the 3D QM6/EAS-9 FEM solver (`build/Release/real_lab.exe`).

---

## 1-Minute Quick Start

1. **(Optional, once)** Make sure `real_lab.exe` is built:
   ```powershell
   cmake --build build --config Release --target real_lab
   ```
   *(The companion still saves photos, dimensions, weights, and WAV files cleanly even before `real_lab.exe` is built.)*

2. **Start the capture companion** (zero `pip install` needed — Python 3 standard library only):
   ```powershell
   python apps/capture_bridge/server.py
   ```
   - **Auto-HTTPS (Default when OpenSSL / Git for Windows is installed):** Automatically generates a local self-signed SAN certificate in `captures/.tls/` covering your PC's LAN IP and prints:
     ```text
     Phone URL : https://<PC-LAN-IP>:8765
     Local URL : https://127.0.0.1:8765
     ```
     Serving over **HTTPS** unlocks live, raw 48 kHz WebAudio **Phone Mic** recording (`getUserMedia`) directly inside iOS Safari and Android Chrome over Wi-Fi (just tap **Advanced → Proceed** once on the local self-signed cert screen).
   - If OpenSSL is not found, the server automatically falls back to plain `http://<PC-LAN-IP>:8765` (where the native phone mic recorder `<input capture="microphone">` and PC mic fallback still work!). You can also force either mode explicitly with `--https` or `--http`.

3. **Open `Phone URL` on your smartphone** (same Wi-Fi as your PC):
   - **Step 1 — Photos & 2-Tap Caliper:** Place a **2 € coin (25.75 mm)**, **1 € coin (23.25 mm)**, or **credit card (85.60 mm)** next to your object, tap **Take Photo**, tap 2 opposite edges of the reference (`Set Scale`), then tap 2 points on your object to auto-fill dimensions in millimeters.
   - **Step 2 — Object, Material & Kitchen-Scale Estimator:** Pick a preset (**Drinking Glass**, **Wine Glass**, **Knife / Metal Bar**, **Fork**, **Metal Bowl**, **Coffee Mug**, **Bell**) and optionally enter its weight in grams to estimate wall thickness from $V = m / \rho$.
   - **Step 3 — Tap Sound Capture (Phone Mic First!):**
     - **Record on Phone Mic (2.5s · 48 kHz WAV)** *(Primary over HTTPS / `localhost`)* — live 3-2-1 countdown recording raw lossless 48 kHz mono PCM WAV directly from your phone's microphone (AGC/echo-cancellation disabled).
     - **Native Phone Mic Recorder** (`capture="microphone"`) — opens your phone's native audio recorder directly and auto-converts to 48 kHz 16-bit mono WAV in the browser (works over plain HTTP and HTTPS!).
     - **Upload Voice Memo / Audio** — attach any saved audio clip or Voice Memo.
     - **Record via PC Mic (2.5s)** — optional secondary fallback recording through your PC's Windows microphone (`winmm.dll`).
   - **Step 4 — Save & Run 3D QM6 Match:** Saves everything under `captures/<YYYYMMDD_HHMMSS>_<slug>/` (`meta.json`, `photo_*.jpg`, `tap.wav`, `real_lab_output.txt`, `report.html`) and shows predicted vs. measured Hz, cent error, $Q^{-1}$, doublet crack checks, and a one-tap **Open Interactive Spectrum Report** button.

---

## CLI Options

```powershell
# Default: auto-HTTPS (for live 48 kHz Phone Mic over Wi-Fi)
python apps/capture_bridge/server.py --host 0.0.0.0 --port 8765 --captures-dir captures

# Force HTTPS (or pass your own PEM cert/key)
python apps/capture_bridge/server.py --https
python apps/capture_bridge/server.py --https --cert mycert.pem --key mykey.pem

# Force plain HTTP
python apps/capture_bridge/server.py --http
```

Run the automated headless self-test suite (verifies HTTP + auto-HTTPS TLS, all REST endpoints, JPEG/WAV persistence, multipart uploads, path-traversal protection, and `real_lab.exe` stdout parsing, cleaning up its temp folder afterward):

```powershell
python -B apps/capture_bridge/server.py --self-test
```

---

## Troubleshooting: Phone Cannot Reach Port 8765 (Windows Firewall)

If your phone times out opening `https://<PC-LAN-IP>:8765`, Windows Defender Firewall may be blocking inbound LAN traffic on TCP port 8765. Run this once in an **Administrator PowerShell**:

```powershell
New-NetFirewallRule -DisplayName "Alchemist 3D Capture Companion (TCP 8765)" -Direction Inbound -Protocol TCP -LocalPort 8765 -Action Allow -Profile Private,Domain
```

To remove the rule later:

```powershell
Remove-NetFirewallRule -DisplayName "Alchemist 3D Capture Companion (TCP 8765)"
```
