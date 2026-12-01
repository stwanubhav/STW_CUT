# Deploying PeakCut on Your Server (195.123.189.237:25812)

This package contains everything needed to run PeakCut **24x7 continuously** on your server.

---

## What is Configured

* **Server IP & Port**: `http://195.123.189.237:25812` (bound to `0.0.0.0:25812`).
* **24x7 Auto-Restart**: If the server process ever terminates unexpectedly or runs out of memory, it automatically restarts within 3 seconds.
* **Pre-configured Startup Files**:
  * `server.py` (Default entry point for Python hosting panels like Pterodactyl / HidenCloud / cPanel)
  * `start.sh` (Linux VPS / bash runner)
  * `start.bat` (Windows VPS runner)
  * `peakcut.service` (Linux systemd service for 24/7 background autostart on system boot)
  * `start.py` and `main.py` (Aliases that run `server.py`)
* **All Features Active**:
  * Live Indian Standard Time (IST) clock at the header.
  * Scheduled Shorts uploading in IST.
  * YouTube `cookies.txt` support and dedicated upload tab in Settings.
  * Arabic speech models, AI post text rewrite, and multi-format caption styling.

---

## Option 1: Hosting Panel (Pterodactyl, HidenCloud, etc.)

1. Upload `peakcut.zip` to your server's root folder and extract it.
2. In the hosting panel's **Startup** settings:
   * Startup command: `python server.py` (or `python start.py`)
3. Click **Start** or **Restart**.
4. The server will install dependencies and start on `http://195.123.189.237:25812`.

---

## Option 2: Linux VPS / Dedicated Server (Ubuntu / Debian)

### Quick Run:
```bash
# 1. Extract the zip
unzip peakcut.zip -d peakcut
cd peakcut

# 2. Make start script executable and run
chmod +x start.sh
./start.sh
```

### Run as a 24x7 System Service (Autostart on Boot):
```bash
# 1. Move to /opt/peakcut
sudo mv peakcut /opt/peakcut
cd /opt/peakcut

# 2. Install FFmpeg if not installed
sudo apt update && sudo apt install -y ffmpeg

# 3. Copy the systemd service file
sudo cp peakcut.service /etc/systemd/system/

# 4. Enable and start the service
sudo systemctl daemon-reload
sudo systemctl enable --now peakcut

# 5. Check status
sudo systemctl status peakcut
```

---

## Option 3: Windows VPS

1. Extract `peakcut.zip`.
2. Double-click `start.bat` (or run `python server.py` in CMD / PowerShell).

---

## How to Access PeakCut

Open your browser and navigate to:
**http://195.123.189.237:25812**

### AI Configuration (Gemini API Key)
* Once the web page opens, go to **Settings → AI**.
* Select **Gemini**, paste your free key from [Google AI Studio](https://aistudio.google.com/apikey), and click **Save and test**.

### YouTube Cookies (To avoid bot verification / IP blocks)
* Go to **Settings → YouTube cookies**.
* Paste your `cookies.txt` or upload your cookie file.
