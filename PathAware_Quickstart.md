# PathAware Quickstart (Windows 11, PowerShell, ₹0)

PathAware sends frames from a camera to a small program on your laptop, which runs a free object detector
(YOLOX, Apache-2.0) and shows what it found in a browser, with optional spoken feedback.

**Read this first:** it is an experimental learning project. It cannot measure distance and can miss things.
Never use it to decide whether a path is safe.

---

## Part 1 — Run it on your laptop (about 10 minutes)

### 1. Install Python (once)
1. Go to https://www.python.org/downloads/ and install **Python 3.12** (3.10 – 3.13 work).
2. On the first installer screen, **tick "Add python.exe to PATH"**, then Install.
3. Open a new PowerShell and check: `python --version`

### 2. Open the project
1. Unzip `PathAware_MVP.zip` (for example to `C:\Users\<you>\PathAware`).
2. In VS Code: **File → Open Folder…** → choose the `PathAware` folder.
3. Open a terminal: **Terminal → New Terminal** (it should say PowerShell and the folder name).

### 3. Create a virtual environment and install packages
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell says *"running scripts is disabled"*, run this once, then repeat the Activate line:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
You should now see `(.venv)` at the start of the prompt. Run the Activate line again in every new terminal.

### 4. The model file
`models\yolox_tiny.onnx` is already inside the ZIP (YOLOX-Tiny, Apache-2.0, 20 MB). If it is missing:
```powershell
python scripts/download_model.py
```
This downloads from the official YOLOX GitHub release and checks the SHA-256 checksum.
Want it faster and lighter? `python scripts/download_model.py --model yolox_nano`, then set `PATHAWARE_MODEL=yolox_nano` in `.env`.

### 5. (Optional but recommended) Test the model on a photo
Use any photo that has a person, chair, car, etc.:
```powershell
python scripts/check_model.py C:\path\to\photo.jpg
```
It prints each detection, its left/center/right position and the sentence that would be spoken.

### 6. Start the server
```powershell
python -m app.main
```
Open **http://127.0.0.1:8000** in Chrome or Edge. Press **Start Camera**, allow the camera, and tick **Voice feedback** if you want speech.
(On the laptop itself, `http://127.0.0.1` is allowed to use the camera.) Stop the server with `Ctrl+C`.

You should see: *Server: connected*, *Model: yolox_tiny ready*, boxes and labels over the video, objects listed under Left / Center / Right.
If you see **Model: missing**, do step 4.

### 7. Run the automated tests (optional)
```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

---

## Part 2 — Use your phone's rear camera

### Why this needs extra steps
* On your phone, `127.0.0.1` means *the phone itself*, not your laptop. The phone must use your laptop's Wi-Fi address, like `192.168.1.23`.
* Phone browsers **refuse camera access on normal `http://` pages** unless the page is `localhost`. So the connection to the laptop must be **`https://`**.
* Free solution used here: `make_cert.py` creates a certificate for your laptop's address, signed by a throw-away authority whose private key is **deleted immediately**. You install only that authority's public certificate on the phone. No domain, no cloud, nothing leaves your Wi-Fi.

### Safety rules (please read)
* LAN mode makes the server reachable by **every device on your Wi-Fi**. They could send frames or look at the latest frame. Use only on your **home network**, never public Wi-Fi, hotspots of strangers or college guest networks.
* Do not port-forward, tunnel or otherwise expose port 8000 to the internet.
* Keep `certs\server.key` private. Only `certs\phone-trust.crt` goes to the phone.
* When you finish testing, remove the certificate from the phone (step 8) and turn LAN mode off.
* The server never sends frames anywhere except to your own browser pages; the newest frame is kept in memory only, never saved.

### 1. Same Wi-Fi
Connect laptop and phone to the **same** Wi-Fi network (not a "guest" network with device isolation).
On Windows set the network to **Private**: Settings → Network & internet → Wi-Fi → your network → *Private network*.

### 2. Create the certificate (stop the server first with Ctrl+C)
```powershell
python scripts/make_cert.py
```
It prints your laptop's address (for example `192.168.1.23`). If you think it picked the wrong one, run `ipconfig`, find *Wireless LAN adapter Wi-Fi → IPv4 Address*, and run:
```powershell
python scripts/make_cert.py --ip 192.168.1.23
```
The certificate lasts 90 days. **If your laptop's IP changes later, run this again** and reinstall `phone-trust.crt` on the phone.

### 3. Turn on LAN + HTTPS
```powershell
Copy-Item .env.example .env
```
Open `.env` in VS Code and **remove the `#` at the start of these three lines**:
```
PATHAWARE_ALLOW_LAN=1
PATHAWARE_SSL_CERT=certs/server.crt
PATHAWARE_SSL_KEY=certs/server.key
```
(The server refuses to start in LAN mode without the certificate, on purpose.)

### 4. Start the server
```powershell
python -m app.main
```
When Windows Defender Firewall asks, allow Python on **Private networks only** (untick Public).
On the laptop open **https://127.0.0.1:8000** — the browser will warn "not private" because the laptop doesn't know your certificate. For your own certificate on your own machine you can click *Advanced → Continue*. The laptop only needs to *watch*, so no camera permission is needed there.

### 5. Copy the trust certificate to the phone
Send `certs\phone-trust.crt` to the phone using a USB cable, Nearby Share, or Bluetooth (it is a public certificate, so any method is fine; just never send `server.key`).

### 6. Install it on the phone
**Android (Chrome)** — menu names vary slightly by brand:
Settings → Security (or *Security & privacy*) → *More security settings* → *Encryption & credentials* → **Install a certificate** → **CA certificate** → *Install anyway* → pick `phone-trust.crt`. (Android may ask you to set a screen lock first.)

**iPhone (Safari)**:
Open the file (Files / AirDrop) → *Allow* the profile download → Settings → *Profile Downloaded* → Install.
Then Settings → General → About → **Certificate Trust Settings** → switch **on** full trust for "PathAware local CA".

### 7. Test
1. Phone browser: **`https://<laptop-IP>:8000/camera`** (for example `https://192.168.1.23:8000/camera`). There should be no certificate warning.
2. Tap **Start Camera**, allow the permission. The badge should say *Camera: on (environment)* = rear camera.
3. The phone page shows boxes, Left/Center/Right lists and speaks when voice is on (tap the Voice toggle once; phones need a tap before speech works).
4. On the laptop dashboard press **Watch Phone Feed** to see the same frames and detections there.

Lower **Frames per second** or **Image width** under *Capture settings* if the phone or Wi-Fi feels slow.

### 8. Clean up when done
* Stop the server (`Ctrl+C`) and put `#` back in front of the three `.env` lines.
* Android: Settings → Security → Encryption & credentials → *User credentials* → "PathAware local CA" → **Remove**.
  iPhone: Settings → General → VPN & Device Management → remove the profile.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Phone says "can't reach this site" | Wrong IP, different Wi-Fi, guest network isolation, or the firewall prompt was denied. Check `ipconfig`; allow Python on Private networks (Windows Security → Firewall → *Allow an app*). |
| Certificate warning on the phone | `phone-trust.crt` not installed (or iPhone full trust not enabled), or the laptop IP changed → rerun `make_cert.py`. |
| "Camera blocked… not a secure context" | You opened an `http://` address. Use `https://`. |
| "Camera permission denied" | Browser site settings → allow Camera for that address, then Start Camera again. |
| *Model: missing* | `python scripts/download_model.py` |
| Server exits saying LAN needs HTTPS | Run `python scripts/make_cert.py` and enable all three `.env` lines. |
| Slow / laggy | Use `yolox_nano`, lower FPS (1) or width (320). |
| Port already in use | Change `PATHAWARE_PORT` in `.env` (then use that port in the URLs). |
| NVIDIA GPU | Optional and not needed. For experiments: `pip uninstall onnxruntime`, `pip install onnxruntime-gpu`, set `PATHAWARE_USE_GPU=1`. Needs matching CUDA/cuDNN; if it fails, stay on CPU. |

## What was and wasn't verified
See `PathAware_Test_Report.md`. In short: the server, real model inference, HTTPS and the page logic were tested in a Linux sandbox;
**real Windows, a real phone, a real phone browser, certificate installation on Android/iOS and speech output were not testable there** and are
the things to check in step 7 above.
