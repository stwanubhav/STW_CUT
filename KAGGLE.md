# Running PeakCut on Kaggle (Free CPU)

You can run PeakCut 100% free on Kaggle's free CPU tier without any GPU quota or credit card.

---

## Free Kaggle Resources
- **4 vCPUs** (Intel Xeon 2.20 GHz)
- **30 GB RAM**
- **~73 GB disk space** in `/kaggle/working`
- **Pre-installed `ffmpeg`**
- **Up to 12 hours** execution per session

PeakCut's speech-to-text uses an 8-bit quantized ONNX model (`sherpa-onnx`) optimized for CPUs, transcribing roughly **70× faster than real-time** on 4 CPU cores.

---

## 1-Minute Deployment

### Step 1: Create a Kaggle Notebook
1. Go to [kaggle.com/code](https://www.kaggle.com/code) and click **New Notebook**.
2. In the right sidebar under **Notebook settings**:
   - **Accelerator**: `None` (CPU)
   - **Internet**: **`ON`** *(Requires a free phone-verified Kaggle account to allow downloading YouTube clips and speech models)*

---

### Step 2: Upload or Run the Notebook
You can either upload [kaggle_peakcut.ipynb](file:///D:/peak/PeakCut-main%20(1)/kaggle_peakcut.ipynb) to Kaggle via **File → Upload notebook**, or simply paste these two cells into your notebook:

#### **Cell 1: Setup & Dependencies**
```bash
# Move to working directory and clone repository
import os
if os.path.exists('/kaggle/working'):
    os.chdir('/kaggle/working')

if not os.path.exists('peakcut') and not os.path.exists('studio'):
    !git clone https://github.com/stwanubhav/stw-cut.git || git clone https://github.com/stwanubhav/
    os.chdir('stw-cut')
elif os.path.exists('stw-cut'):
    os.chdir('stw-cut')

# Install dependencies
!pip install -q -r requirements.txt
!pip install -q sherpa-onnx
```

#### **Cell 2: Start Server & Cloudflare Tunnel**
```bash
!python kaggle_start.py
```

---

## What Happens Automatically
When you run `!python kaggle_start.py`:
1. It verifies your internet connection.
2. It automatically downloads the latest `cloudflared` binary for Linux x86_64.
3. It sets `PEAKCUT_DATA` to `/kaggle/working/peakcut_data` (giving you ~73 GB of disk space).
4. It starts the PeakCut server in the background on port `8765`.
5. It opens a secure Cloudflare Tunnel and prints a live URL:
   ```
   ==================================================================
     PEAKCUT IS RUNNING ON KAGGLE!
     Public Web URL: https://example-random-words.trycloudflare.com
   ==================================================================
   ```
6. In Kaggle, a button will appear: click **Open PeakCut Studio →** to open your app!

---

## Important Tips
- **Keep Notebook Tab Open**: Interactive notebooks remain active while the browser tab is open (up to 12 hours). If you close the tab, Kaggle will sleep after ~40 minutes of inactivity.
- **Save Your Clips**: Kaggle resets `/kaggle/working` after the session ends. Make sure to download your generated video shorts to your computer or use the direct posting feature before shutting down the notebook.
- **YouTube Cookies**: Go to **Settings → YouTube cookies** to upload or paste your `cookies.txt` file to prevent bot detection and 429 rate limit blocks from Kaggle's IP range.
