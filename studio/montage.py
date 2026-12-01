"""Montage Edit Mode: reusable music setup, dialogue separation, DSP beat/energy analysis, and montage planning.

All beat timestamps, attack strength, and energy rises/falls are measured directly from the WAV audio samples
that will play in the montage (never from YouTube captions or transcripts).
"""
import hashlib
import json
import math
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import soundfile as sf

from . import brain, config, ctx, media

DEFAULT_REF_URL = "https://www.youtube.com/shorts/VnHSK6818Ps"
ANALYSIS_VERSION = 1
TARGET_SR = 48000
MUSIC_GAIN = 0.30
MAX_MONTAGE_SEC = 60.0

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".ts", ".flv"}

_lock = threading.RLock()


def montage_dir(uid: str = "") -> Path:
    """Per-user reusable montage folder: users/<uid>/montage/."""
    u = uid or ctx.uid()
    d = (config.user_dir(u) / "montage").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def tune_path(uid: str = "") -> Path:
    return montage_dir(uid) / "tune.wav"


def analysis_path(uid: str = "") -> Path:
    return montage_dir(uid) / "analysis.json"


def _meta_path(uid: str = "") -> Path:
    return montage_dir(uid) / "meta.json"


def _cand_dir(uid: str = "") -> Path:
    d = montage_dir(uid) / "candidate"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(path: Path, data: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default if default is not None else {}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _to_wav(src: Path, dst: Path):
    """Normalize any audio or video container into 48 kHz stereo PCM s16le WAV."""
    media.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(src),
        "-vn", "-ar", str(TARGET_SR), "-ac", "2",
        "-af", "aresample=async=1:first_pts=0",
        "-c:a", "pcm_s16le", str(dst),
    ])


def _has_video_stream(path: Path) -> bool:
    try:
        out = media.run([
            "ffprobe", "-v", "error", "-select_streams", "v",
            "-show_entries", "stream=codec_type", "-of", "json", str(path),
        ])
        return bool((json.loads(out) or {}).get("streams"))
    except Exception:  # noqa: BLE001
        return path.suffix.lower() in VIDEO_EXTS


# ================================================================ DSP audio analysis (never captions)
def _stft_mag(mono: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Vectorized Hann-windowed STFT magnitude matrix shape (n_frames, n_bins)."""
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    frames = sliding_window_view(mono, n_fft)[::hop]
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.fft.rfft(frames * win[None, :], axis=1)
    return np.abs(spec).astype(np.float32)


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x.astype(np.float32, copy=True)
    pad = k // 2
    xp = np.pad(x, (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k, dtype=np.float32) / k, mode="valid")[: len(x)]


def _estimate_bpm(onset: np.ndarray, fps: float) -> float:
    """Autocorrelation tempo estimation across 60..190 BPM with subtle tempo prior."""
    n = len(onset)
    if n < max(16, int(fps * 2)):
        return 120.0
    x = onset - float(onset.mean())
    size = 1 << (2 * n - 1).bit_length()
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, size)) ** 2, size)[:n]
    if ac[0] > 0:
        ac = ac / ac[0]
    lo_lag = max(4, int(round(fps * 60.0 / 190.0)))
    hi_lag = min(n - 1, int(round(fps * 60.0 / 60.0)))
    if hi_lag <= lo_lag:
        return 120.0
    lags = np.arange(lo_lag, hi_lag + 1)
    bpms = 60.0 * fps / lags
    # Log-Gaussian musical prior around ~118 BPM helps avoid half/double-time jumps
    prior = np.exp(-0.5 * (np.log2(bpms / 118.0) / 0.55) ** 2)
    scores = ac[lo_lag: hi_lag + 1] * prior
    best_lag = int(lags[int(np.argmax(scores))])
    return round(float(60.0 * fps / best_lag), 1)


def _track_beats(onset_norm: np.ndarray, rms_norm: np.ndarray, fps: float, bpm: float) -> list[dict]:
    """Ellis-style DP beat tracker snapped to local onset peaks."""
    n = len(onset_norm)
    if n < 8:
        return []
    period = max(4.0, fps * 60.0 / max(40.0, bpm))
    lo_t = max(2, int(round(0.65 * period)))
    hi_t = max(lo_t + 1, int(round(1.45 * period)))
    taus = np.arange(lo_t, hi_t + 1, dtype=np.int32)
    pen = 5.5 * (np.log(taus / period) ** 2)

    cum = np.zeros(n, dtype=np.float32)
    back = np.full(n, -1, dtype=np.int32)
    for t in range(n):
        best_s = onset_norm[t]
        best_p = -1
        if t >= lo_t:
            valid = taus[taus <= t]
            prev = t - valid
            cand = cum[prev] - pen[: len(valid)]
            j = int(np.argmax(cand))
            if cand[j] + onset_norm[t] > best_s:
                best_s = float(cand[j] + onset_norm[t])
                best_p = int(prev[j])
        cum[t] = best_s
        back[t] = best_p

    # Start backtracking from best beat near end of track
    tail = max(0, n - int(round(2.0 * period)))
    cur = tail + int(np.argmax(cum[tail:]))
    idx = []
    while cur >= 0:
        idx.append(cur)
        cur = int(back[cur])
    idx.reverse()

    # Snap each beat within ±3 frames to exact attack peak, and deduplicate too-close hits
    min_gap = max(2, int(round(0.24 * fps)))
    refined = []
    snap = max(1, min(4, int(round(0.035 * fps))))
    for k in idx:
        a, b = max(0, k - snap), min(n, k + snap + 1)
        pk = a + int(np.argmax(onset_norm[a:b]))
        if not refined or pk - refined[-1] >= min_gap:
            refined.append(pk)

    return [{
        "t": round(pk / fps, 3),
        "strength": round(float(onset_norm[pk]), 3),
        "energy": round(float(rms_norm[pk]), 3),
    } for pk in refined]


def _contiguous_spans(mask: np.ndarray, step_sec: float, min_dur: float, vals: np.ndarray, key: str) -> list[dict]:
    spans = []
    start = None
    for i, on in enumerate(mask):
        if on and start is None:
            start = i
        elif not on and start is not None:
            dur = (i - start) * step_sec
            if dur >= min_dur:
                seg = vals[start:i]
                spans.append({"start": round(start * step_sec, 2), "end": round(i * step_sec, 2),
                              key: round(float(seg.mean()), 3)})
            start = None
    if start is not None:
        dur = (len(mask) - start) * step_sec
        if dur >= min_dur:
            seg = vals[start:]
            spans.append({"start": round(start * step_sec, 2), "end": round(len(mask) * step_sec, 2),
                          key: round(float(seg.mean()), 3)})
    return spans


def analyze_audio(wav_path: Path) -> dict:
    """Measure beat times, attack strength, BPM, strong accents, and energy dynamics directly from WAV."""
    wav_path = Path(wav_path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")
    sha = file_sha256(wav_path)
    data, sr = sf.read(str(wav_path), dtype="float32")
    mono = data.mean(axis=1) if data.ndim > 1 else data
    duration = round(len(mono) / sr, 3)
    if len(mono) < sr * 0.5:
        raise ValueError("Reference audio is too short (under 0.5 seconds).")

    n_fft, hop = 2048, 512
    fps = sr / hop
    mag = _stft_mag(mono, sr, n_fft=n_fft, hop=hop)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    log_mag = np.log1p(10.0 * mag)
    flux = np.maximum(0.0, np.diff(log_mag, axis=0, prepend=log_mag[:1]))

    # Multi-band weights favor kick punch + crisp percussion attacks
    w = np.ones_like(freqs, dtype=np.float32)
    w[(freqs >= 20) & (freqs < 250)] = 1.6
    w[(freqs >= 250) & (freqs < 2500)] = 1.0
    w[(freqs >= 2500) & (freqs <= 9000)] = 0.85
    w[freqs > 9000] = 0.25
    spec_onset = (flux * w[None, :]).mean(axis=1)

    # Frame RMS & time-domain attack slope
    padded = np.pad(mono, (0, max(0, n_fft - len(mono))))
    frames = sliding_window_view(padded, n_fft)[::hop][: len(spec_onset)]
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    rms_diff = np.maximum(0.0, np.diff(_smooth(rms, 3), prepend=rms[0]))

    p99_o = float(np.percentile(spec_onset, 99.2)) or 1.0
    p99_d = float(np.percentile(rms_diff, 99.2)) or 1.0
    p99_r = float(np.percentile(rms, 99.0)) or 1.0
    onset_norm = np.clip(0.75 * (spec_onset / p99_o) + 0.25 * (rms_diff / p99_d), 0.0, 1.0)
    rms_norm = np.clip(rms / p99_r, 0.0, 1.0)

    bpm = _estimate_bpm(onset_norm, fps)
    beats = _track_beats(onset_norm, rms_norm, fps, bpm)

    # Strong accents: beats clearly sharper/louder than surrounding median
    strengths = np.array([b["strength"] for b in beats], dtype=np.float32) if beats else np.zeros(1)
    thresh = max(0.42, float(np.percentile(strengths, 72))) if len(beats) else 0.5
    strong_accents = [b for b in beats if b["strength"] >= thresh]
    if beats and not strong_accents:
        strong_accents = sorted(beats, key=lambda b: -b["strength"])[: max(1, len(beats) // 4)]
        strong_accents.sort(key=lambda b: b["t"])

    # 0.25s energy grid for rises, falls, quieter sections, and UI profile
    step_sec = 0.25
    n_bins = max(4, int(math.floor(duration / step_sec)))
    edges = np.linspace(0, len(rms_norm), n_bins + 1, dtype=np.int32)
    e025 = np.array([float(rms_norm[edges[i]: max(edges[i] + 1, edges[i + 1])].mean()) for i in range(n_bins)], dtype=np.float32)
    a025 = np.array([float(onset_norm[edges[i]: max(edges[i] + 1, edges[i + 1])].max()) for i in range(n_bins)], dtype=np.float32)
    e_smooth = _smooth(e025, 4)

    # Track rises and falls over 1s lookahead (4 bins)
    look = min(4, max(1, n_bins // 4))
    slope = np.zeros_like(e_smooth)
    slope[:-look] = e_smooth[look:] - e_smooth[:-look]
    rises = _contiguous_spans(slope >= 0.035, step_sec, 1.0, slope, "avg_slope")
    falls = _contiguous_spans(slope <= -0.035, step_sec, 1.0, slope, "avg_slope")

    quiet_cut = min(0.45, max(0.16, float(np.percentile(e_smooth, 35))))
    quieter = _contiguous_spans(e_smooth <= quiet_cut, step_sec, 1.25, e_smooth, "avg_energy")

    # 0.5s sampled profile keeps analysis JSON crisp for UI rendering
    profile = [{"t": round(i * step_sec, 2), "energy": round(float(e025[i]), 3), "attack": round(float(a025[i]), 3)}
               for i in range(0, n_bins, 2)]

    return {
        "version": ANALYSIS_VERSION,
        "audio_sha256": sha,
        "duration": duration,
        "sample_rate": int(sr),
        "bpm": bpm,
        "beat_times": [b["t"] for b in beats],
        "beats": beats,
        "strong_accents": strong_accents,
        "energy_rises": rises,
        "energy_falls": falls,
        "quieter_sections": quieter,
        "energy_profile": profile,
    }


def ensure_analysis(uid: str = "", force: bool = False) -> dict | None:
    """Return cached analysis for tune.wav, recomputing automatically whenever tune hash changed."""
    with _lock:
        tw = tune_path(uid)
        if not tw.is_file():
            return None
        ap = analysis_path(uid)
        sha = file_sha256(tw)
        cur = _read_json(ap, {})
        if not force and cur.get("version") == ANALYSIS_VERSION and cur.get("audio_sha256") == sha:
            return cur
        res = analyze_audio(tw)
        _write_json(ap, res)
        meta = _read_json(_meta_path(uid), {})
        meta.update({"audio_sha256": sha, "duration": res["duration"], "bpm": res["bpm"]})
        _write_json(_meta_path(uid), meta)
        return res


# ================================================================ DSP dialogue / music separation
def _istft(spec: np.ndarray, n_fft: int = 2048, hop: int = 512, length: int = 0) -> np.ndarray:
    frames = np.fft.irfft(spec, axis=1).astype(np.float32)
    win = np.hanning(n_fft).astype(np.float32)
    out_len = (len(frames) - 1) * hop + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    w2 = win * win
    for i, fr in enumerate(frames):
        p = i * hop
        y[p: p + n_fft] += fr * win
        wsum[p: p + n_fft] += w2
    y /= np.maximum(wsum, 1e-6)
    return y[:length] if length else y


def separate_music(raw_wav: Path, music_wav: Path, vocals_wav: Path):
    """Separate instrumental music from centered dialogue & foreground effects using Mid/Side + HPSS masking."""
    data, sr = sf.read(str(raw_wav), dtype="float32")
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    n_samples = len(data)
    L, R = data[:, 0], data[:, 1]
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)

    n_fft, hop = 2048, 512
    pad = n_fft - ((n_samples - n_fft) % hop) if n_samples > n_fft else n_fft - n_samples
    L_p = np.pad(L, (0, pad))
    R_p = np.pad(R, (0, pad))
    mid_p = np.pad(mid, (0, pad))
    side_p = np.pad(side, (0, pad))

    win = np.hanning(n_fft).astype(np.float32)
    sL = np.fft.rfft(sliding_window_view(L_p, n_fft)[::hop] * win[None, :], axis=1)
    sR = np.fft.rfft(sliding_window_view(R_p, n_fft)[::hop] * win[None, :], axis=1)
    sM = np.fft.rfft(sliding_window_view(mid_p, n_fft)[::hop] * win[None, :], axis=1)
    sS = np.fft.rfft(sliding_window_view(side_p, n_fft)[::hop] * win[None, :], axis=1)

    m_mag = np.abs(sM)
    s_mag = np.abs(sS)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # Time-direction vs freq-direction median estimate separates sustained harmonics/music vs transient speech/SFX
    kt, kf = 15, 13
    pad_t = np.pad(m_mag, ((kt // 2, kt // 2), (0, 0)), mode="edge")
    harm = np.median(sliding_window_view(pad_t, kt, axis=0), axis=-1)
    pad_f = np.pad(m_mag, ((0, 0), (kf // 2, kf // 2)), mode="edge")
    perc = np.median(sliding_window_view(pad_f, kf, axis=1), axis=-1)

    # Center dominance: speech sits in Mid within 180..4200 Hz while stereo music spreads into Side
    speech_band = ((freqs >= 170.0) & (freqs <= 4400.0)).astype(np.float32)[None, :]
    center_dom = m_mag / (m_mag + 2.2 * s_mag + 1e-6)
    vocal_score = speech_band * center_dom * (perc / (harm + perc + 1e-6))
    center_mask = np.clip(1.0 - 0.88 * center_dom * speech_band - 0.45 * vocal_score, 0.10, 1.0)

    # Sub-bass (<160 Hz) and air (>4800 Hz) belong mainly to music bass/hats -> keep strong
    low_keep = (freqs < 160.0).astype(np.float32)[None, :]
    high_keep = (freqs > 4800.0).astype(np.float32)[None, :]
    center_mask = np.maximum(center_mask, 0.85 * low_keep + 0.65 * high_keep)

    # Reconstruct music by preserving stereo side + masked center
    sM_clean = sM * center_mask
    sL_music = sM_clean + sS
    sR_music = sM_clean - sS
    # Also gently attenuate pure mono transients in L/R
    mL = _istft(sL_music, n_fft, hop, n_samples)
    mR = _istft(sR_music, n_fft, hop, n_samples)
    music = np.stack([mL, mR], axis=1)
    # Soft peak safety
    peak = float(np.max(np.abs(music)))
    if peak > 0.94:
        music *= 0.94 / peak
    vocals = np.clip(data - music, -0.98, 0.98)

    sf.write(str(music_wav), np.clip(music, -1.0, 1.0), sr, subtype="PCM_16")
    sf.write(str(vocals_wav), vocals, sr, subtype="PCM_16")


# ================================================================ reusable setup API helpers
def _clear_candidates(uid: str = ""):
    cd = _cand_dir(uid)
    for f in cd.iterdir():
        try:
            f.unlink()
        except OSError:
            pass


def setup_from_youtube(url: str = DEFAULT_REF_URL, separate: bool = False, uid: str = "") -> dict:
    """First-time reference audio retrieval via yt-dlp."""
    u = (url or DEFAULT_REF_URL).strip()
    if not media.site_allowed(u):
        raise ValueError("Paste a valid YouTube, Twitch, or Kick video link.")
    tmp = Path(tempfile.mkdtemp(prefix="mwyt_"))
    try:
        raw_dl = media.download_audio(u, tmp)
        info = media.info(u)
        if separate:
            with _lock:
                _clear_candidates(uid)
                cd = _cand_dir(uid)
                raw_wav = cd / "raw.wav"
                _to_wav(raw_dl, raw_wav)
                separate_music(raw_wav, cd / "music.wav", cd / "vocals.wav")
                _write_json(cd / "meta.json", {
                    "source_type": "youtube",
                    "source_url": u,
                    "source_name": info.get("title") or u,
                    "separated": True,
                    "needs_preview": True,
                    "updated_at": time.time(),
                })
                ctx.bump()
                return status(uid)
        with _lock:
            _clear_candidates(uid)
            tw = tune_path(uid)
            _to_wav(raw_dl, tw)
            res = analyze_audio(tw)
            _write_json(analysis_path(uid), res)
            _write_json(_meta_path(uid), {
                "source_type": "youtube",
                "source_url": u,
                "source_name": info.get("title") or u,
                "separated": False,
                "audio_sha256": res["audio_sha256"],
                "duration": res["duration"],
                "bpm": res["bpm"],
                "updated_at": time.time(),
            })
            ctx.bump()
            return status(uid)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def upload_reference(file_path: Path, filename: str, kind: str = "auto", uid: str = "") -> dict:
    """Import an uploaded reference MP4 (full mix) or clean music file."""
    ext = Path(filename or file_path.name).suffix.lower()
    if ext not in AUDIO_EXTS and ext not in VIDEO_EXTS:
        raise ValueError("Upload a video (mp4, mov, mkv, webm) or music file (wav, mp3, m4a, flac, ogg).")
    is_mp4 = kind == "mp4" or (kind == "auto" and _has_video_stream(file_path))
    with _lock:
        _clear_candidates(uid)
        if is_mp4:
            # Mixed MP4 contains dialogue & effects: convert, separate, and let user preview before saving!
            cd = _cand_dir(uid)
            raw_wav = cd / "raw.wav"
            _to_wav(file_path, raw_wav)
            separate_music(raw_wav, cd / "music.wav", cd / "vocals.wav")
            _write_json(cd / "meta.json", {
                "source_type": "upload_mp4",
                "source_url": "",
                "source_name": filename,
                "separated": True,
                "needs_preview": True,
                "updated_at": time.time(),
            })
        else:
            # Clean music track -> prefer it directly as reusable tune + analyze immediately
            tw = tune_path(uid)
            _to_wav(file_path, tw)
            res = analyze_audio(tw)
            _write_json(analysis_path(uid), res)
            _write_json(_meta_path(uid), {
                "source_type": "upload_clean",
                "source_url": "",
                "source_name": filename,
                "separated": False,
                "audio_sha256": res["audio_sha256"],
                "duration": res["duration"],
                "bpm": res["bpm"],
                "updated_at": time.time(),
            })
        ctx.bump()
        return status(uid)


def separate_current(uid: str = "") -> dict:
    """Run music separation on active candidate or saved default tune for A/B preview."""
    with _lock:
        cd = _cand_dir(uid)
        raw = cd / "raw.wav"
        if not raw.is_file():
            tw = tune_path(uid)
            if not tw.is_file():
                raise ValueError("No montage tune uploaded or downloaded yet.")
            shutil.copyfile(tw, raw)
            m = _read_json(_meta_path(uid), {})
            _write_json(cd / "meta.json", {
                "source_type": m.get("source_type") or "saved",
                "source_url": m.get("source_url") or "",
                "source_name": m.get("source_name") or "Saved tune",
                "separated": False,
                "needs_preview": True,
                "updated_at": time.time(),
            })
        separate_music(raw, cd / "music.wav", cd / "vocals.wav")
        cm = _read_json(cd / "meta.json", {})
        cm["separated"] = True
        cm["needs_preview"] = True
        cm["updated_at"] = time.time()
        _write_json(cd / "meta.json", cm)
        ctx.bump()
        return status(uid)


def save_candidate(use: str = "music", uid: str = "") -> dict:
    """Save the previewed separated music (or original raw audio) as default reusable tune."""
    with _lock:
        cd = _cand_dir(uid)
        cm = _read_json(cd / "meta.json", {})
        src = (cd / "music.wav") if use == "music" and (cd / "music.wav").is_file() else (cd / "raw.wav")
        if not src.is_file():
            raise ValueError("No preview track ready to save.")
        tw = tune_path(uid)
        shutil.copyfile(src, tw)
        res = analyze_audio(tw)
        _write_json(analysis_path(uid), res)
        _write_json(_meta_path(uid), {
            "source_type": cm.get("source_type") or "upload",
            "source_url": cm.get("source_url") or "",
            "source_name": cm.get("source_name") or "Montage tune",
            "separated": use == "music" and (cd / "music.wav").is_file(),
            "audio_sha256": res["audio_sha256"],
            "duration": res["duration"],
            "bpm": res["bpm"],
            "updated_at": time.time(),
        })
        _clear_candidates(uid)
        ctx.bump()
        return status(uid)


def reset_tune(uid: str = ""):
    with _lock:
        for p in (tune_path(uid), analysis_path(uid), _meta_path(uid)):
            p.unlink(missing_ok=True)
        _clear_candidates(uid)
        ctx.bump()


def audio_file_for(kind: str, uid: str = "") -> Path | None:
    cd = _cand_dir(uid)
    mapping = {
        "default": tune_path(uid),
        "candidate_raw": cd / "raw.wav",
        "candidate_music": cd / "music.wav",
        "candidate_vocals": cd / "vocals.wav",
    }
    p = mapping.get(kind)
    return p if p and p.is_file() else None


def status(uid: str = "") -> dict:
    """Public montage setup & analysis summary for the dashboard."""
    tw = tune_path(uid)
    meta = _read_json(_meta_path(uid), {})
    an = ensure_analysis(uid) if tw.is_file() else None
    cd = _cand_dir(uid)
    cm = _read_json(cd / "meta.json", {}) if (cd / "raw.wav").is_file() else {}
    return {
        "default_ref_url": DEFAULT_REF_URL,
        "ready": bool(tw.is_file() and an),
        "source": {
            "type": meta.get("source_type", ""),
            "name": meta.get("source_name", ""),
            "url": meta.get("source_url", ""),
            "separated": bool(meta.get("separated")),
            "updated_at": meta.get("updated_at"),
        },
        "analysis": {
            "audio_sha256": an["audio_sha256"],
            "duration": an["duration"],
            "bpm": an["bpm"],
            "beats_count": len(an["beats"]),
            "accents_count": len(an["strong_accents"]),
            "rises_count": len(an["energy_rises"]),
            "falls_count": len(an["energy_falls"]),
            "quieter_count": len(an["quieter_sections"]),
            "strong_accents": an["strong_accents"][:40],
            "energy_profile": an["energy_profile"],
        } if an else None,
        "candidate": {
            "ready": (cd / "raw.wav").is_file(),
            "separated": (cd / "music.wav").is_file() and (cd / "vocals.wav").is_file(),
            "source_name": cm.get("source_name", ""),
            "source_type": cm.get("source_type", ""),
        } if (cd / "raw.wav").is_file() else None,
    }


def ensure_tune_for_job(uid: str = "") -> tuple[Path, dict]:
    """Ensure saved default WAV and matching measured analysis exist; retrieve via yt-dlp on first setup."""
    tw = tune_path(uid)
    if not tw.is_file():
        try:
            setup_from_youtube(DEFAULT_REF_URL, separate=False, uid=uid)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"Montage Edit couldn't download the default reference audio ({str(e)[:120]}). "
                "Upload your reference MP4 or clean music file under Montage Audio setup and try again."
            ) from e
    an = ensure_analysis(uid)
    if not an:
        raise RuntimeError("Saved montage audio could not be analyzed.")
    return tw, an


# ================================================================ Montage Planner
def _peak_payoff_in(db: np.ndarray, words: list, s: float, e: float, preferred: float | None = None) -> float:
    """Locate the strongest action/reaction peak inside [s, e]."""
    if preferred is not None and s + 0.8 <= preferred <= e - 0.3:
        return round(float(preferred), 2)
    i0 = max(0, int(round(s + 1.0)))
    i1 = min(len(db), int(round(e - 0.3)))
    if i1 > i0:
        best_sec = i0 + int(np.argmax(db[i0:i1]))
        return round(min(e - 0.4, max(s + 0.8, best_sec + 0.5)), 2)
    return round(s + 0.65 * (e - s), 2)


def loudness_candidates(db: np.ndarray, duration: float, n: int = 8, win_sec: float = 20.0) -> list[tuple[float, float]]:
    """Find top spaced acoustic/action peak windows [(start, end), ...] across a long video."""
    n_sec = len(db)
    if n_sec == 0 or duration <= 0:
        return []
    z = brain.loud_zscore(db)
    gap = max(win_sec * 1.25, duration / max(2, n * 1.6))
    chosen = []
    for sec in np.argsort(-z):
        s = max(0.0, float(sec) - win_sec * 0.55)
        e = min(float(duration), s + win_sec)
        s = max(0.0, e - win_sec)
        if any(abs((s + e) / 2 - (cs + ce) / 2) < gap or not (e <= cs or s >= ce) for cs, ce in chosen):
            continue
        chosen.append((round(s, 2), round(e, 2)))
        if len(chosen) >= n:
            break
    chosen.sort()
    return chosen


def _select_highlights(words: list, db: np.ndarray, duration: float, title: str, uploader: str,
                       n_target: int = 3, bpm: float = 120.0, log=print) -> tuple[list[dict], dict]:
    """Always ask the AI first to pick 2–4 montage highlights (transcript + acoustic peaks), falling back only if AI unavailable."""
    n_target = max(2, min(4, int(n_target or 3)))
    seg_min = 6 if duration >= 24 else max(3, int(duration // 4))
    seg_max = 18 if duration >= 36 else max(seg_min + 2, int(duration // 2))
    cands = loudness_candidates(db, duration, n=12, win_sec=float(seg_max))
    clips, ai = brain.find_montage_clips(
        words, db, duration, title=title, uploader=uploader,
        max_clips=max(2, n_target), min_len=seg_min, max_len=seg_max,
        bpm=bpm, candidates=cands, log=log,
    )
    # Only fall back to pure acoustic peaks if the AI is unavailable or returned fewer than 2 highlights
    if len(clips) < max(2, n_target) and duration >= 8.0:
        want_n = max(2, n_target)
        for idx, (cs, ce) in enumerate(cands, start=1):
            if any(min(ce, x["end"]) - max(cs, x["start"]) > 1.5 for x in clips):
                continue
            p_sec = _peak_payoff_in(db, words, cs, ce)
            clips.append({
                "id": f"peak{idx}",
                "start": cs,
                "end": ce,
                "score": max(65, 88 - idx * 4),
                "category": "action",
                "hook": f"HIGHLIGHT {len(clips) + 1}",
                "title": (f"{title} — Highlight {len(clips) + 1}" if title else f"Highlight {len(clips) + 1}")[:100],
                "description": "",
                "hashtags": ["montage", "highlights", "shorts"],
                "highlight_words": [],
                "reason": "Peak energy/action moment selected from audio dynamics.",
                "payoff": p_sec,
            })
            if len(clips) >= want_n:
                break
        if not ai.get("model") and not ai.get("note"):
            ai["note"] = "The AI was unavailable, so highlights were picked from audio peaks."
    if len(clips) < 2 and duration >= 8.0:
        half = round(duration / 2.0, 2)
        clips = [
            {"id": "h1", "start": 0.0, "end": min(half, float(seg_max)), "title": title or "Part 1", "hook": "HIGHLIGHT 1", "score": 70, "category": "action"},
            {"id": "h2", "start": round(max(half, duration - seg_max), 2), "end": round(duration, 2), "title": title or "Part 2", "hook": "HIGHLIGHT 2", "score": 72, "category": "climax"},
        ]
    clips = sorted(clips, key=lambda c: -float(c.get("score") or 0))[:4]
    clips.sort(key=lambda c: c["start"])
    return clips, ai


def _choose_music_window(analysis: dict, target_dur: float, n_shots: int) -> tuple[float, float]:
    """Pick continuous excerpt [music_start_seconds, music_end_seconds] up to 60s with strong accent cues."""
    dur = float(analysis["duration"])
    excerpt_len = min(MAX_MONTAGE_SEC, dur, max(8.0, target_dur))
    if dur <= excerpt_len + 1.5:
        m_start = 0.0
        return round(m_start, 3), round(min(dur, m_start + excerpt_len), 3)

    beats = analysis.get("beats") or []
    accents = analysis.get("strong_accents") or []
    rises = analysis.get("energy_rises") or []
    quieter = analysis.get("quieter_sections") or []

    cands = [0.0] + [b["t"] for b in beats if b["t"] <= dur - excerpt_len]
    cands += [q["end"] for q in quieter if q["end"] <= dur - excerpt_len]
    cands += [r["start"] for r in rises if r["start"] <= dur - excerpt_len]
    # Deduplicate close candidates (~0.5s)
    uniq = []
    for c in sorted(max(0.0, float(x)) for x in cands):
        if not uniq or c - uniq[-1] >= 0.4:
            uniq.append(c)

    best_start, best_score = 0.0, -1e9
    for st in uniq:
        en = st + excerpt_len
        in_acc = [a for a in accents if st + 2.0 <= a["t"] <= en - 1.2]
        in_beats = [b for b in beats if st <= b["t"] <= en]
        # Prefer windows with ~n_shots strong accents, rising energy inside, and good contrast
        accent_fit = min(n_shots + 1, len(in_acc)) * 2.0 + sum(a["strength"] for a in in_acc[:n_shots])
        rise_bonus = 1.2 if any(r["start"] <= en - 4.0 and r["end"] >= st + 2.0 for r in rises) else 0.0
        beat_start_bonus = 0.6 if any(abs(b["t"] - st) < 0.25 for b in in_beats) else 0.0
        # Slight preference against starting strictly at 0 if there's an energetic mid-track section
        sc = accent_fit + rise_bonus + beat_start_bonus + (0.2 if st > 3.0 else 0.0)
        if sc > best_score:
            best_score = sc
            best_start = st

    best_start = round(min(best_start, max(0.0, dur - excerpt_len)), 3)
    return best_start, round(min(dur, best_start + excerpt_len), 3)


def plan_montage(words: list, db: np.ndarray, duration: float, title: str, uploader: str,
                 options: dict, analysis: dict, log=print) -> tuple[dict, dict]:
    """Select 2-4 video highlights, pick <=60s tune excerpt, map track beats -> output beats, align cuts & payoffs."""
    n_want = max(2, min(4, int(options.get("max_clips") or 3)))
    highlights, ai = _select_highlights(words, db, duration, title, uploader, n_want, bpm=float(analysis.get("bpm") or 120.0), log=log)
    if not highlights:
        return {}, ai

    n = len(highlights)
    raw_durs = [max(3.5, min(18.0, float(h["end"]) - float(h["start"]))) for h in highlights]
    desired_total = min(MAX_MONTAGE_SEC, float(analysis["duration"]), max(12.0, sum(raw_durs)))
    if sum(raw_durs) > desired_total:
        scale = desired_total / sum(raw_durs)
        raw_durs = [max(3.0, d * scale) for d in raw_durs]
        desired_total = min(MAX_MONTAGE_SEC, float(analysis["duration"]), sum(raw_durs))

    music_start, music_end = _choose_music_window(analysis, desired_total, n)
    total_dur = round(min(MAX_MONTAGE_SEC, music_end - music_start, sum(raw_durs)), 3)

    # Convert track cues -> output montage timeline: output_beat_seconds = track_beat_seconds - music_start_seconds
    beats_in = []
    for b in (analysis.get("beats") or []):
        tb = float(b["t"])
        if music_start - 0.05 <= tb <= music_start + total_dur + 0.05:
            ob = round(tb - music_start, 3)
            if 0.0 <= ob <= total_dur:
                beats_in.append({
                    "track_beat_seconds": round(tb, 3),
                    "output_beat_seconds": ob,
                    "strength": float(b["strength"]),
                    "energy": float(b.get("energy", 0.5)),
                    "is_accent": any(abs(a["t"] - tb) < 0.02 for a in (analysis.get("strong_accents") or [])),
                })

    accents_in = [b for b in beats_in if b["is_accent"]]
    if len(accents_in) < n:
        accents_in = sorted(beats_in, key=lambda b: -b["strength"])[: max(n, len(beats_in))]
        accents_in.sort(key=lambda b: b["output_beat_seconds"])

    # Assign monotonic cut boundaries snapped to output_beat_seconds, and payoff inside each shot on an accent beat
    cuts = [0.0]
    cursor = 0.0
    for i in range(n - 1):
        nominal = cursor + (total_dur * (raw_durs[i] / max(0.1, sum(raw_durs))))
        lo_c = cuts[-1] + 2.5
        hi_c = total_dur - 2.5 * (n - 1 - i)
        if lo_c >= hi_c:
            c_out = round(min(total_dur, max(cuts[-1] + 1.0, nominal)), 3)
        else:
            cands = [b["output_beat_seconds"] for b in beats_in if lo_c <= b["output_beat_seconds"] <= hi_c]
            c_out = min(cands, key=lambda t: abs(t - nominal)) if cands else round(min(hi_c, max(lo_c, nominal)), 3)
        cuts.append(round(c_out, 3))
        cursor = c_out
    cuts.append(round(total_dur, 3))

    shots = []
    cut_set = set(cuts[1:-1])
    payoff_set = set()
    for i, h in enumerate(highlights):
        o0, o1 = cuts[i], cuts[i + 1]
        shot_dur = round(o1 - o0, 3)
        # Find best strong accent inside [o0 + 0.6, o1 - 0.3], else nearest beat inside shot
        in_shot_acc = [b for b in accents_in if o0 + 0.6 <= b["output_beat_seconds"] <= o1 - 0.25]
        in_shot_beat = in_shot_acc or [b for b in beats_in if o0 + 0.4 <= b["output_beat_seconds"] <= o1 - 0.2]
        if in_shot_beat:
            payoff_cue = max(in_shot_beat, key=lambda b: (1 if b["is_accent"] else 0, b["strength"]))
            p_out = payoff_cue["output_beat_seconds"]
            p_track = payoff_cue["track_beat_seconds"]
        else:
            p_out = round(o0 + 0.65 * shot_dur, 3)
            p_track = round(music_start + p_out, 3)
        payoff_set.add(p_out)

        # Shift shot source range so payoff_src_seconds lands exactly on payoff_output_seconds!
        p_src = _peak_payoff_in(db, words, float(h["start"]), float(h["end"]), h.get("payoff"))
        offset_in_shot = p_out - o0
        s0 = max(0.0, min(duration - shot_dur, p_src - offset_in_shot))
        s1 = min(duration, s0 + shot_dur)
        if s1 - s0 < shot_dur - 0.05:
            s0 = max(0.0, s1 - shot_dur)
        actual_p_src = round(s0 + offset_in_shot, 3)
        shots.append({
            "index": i + 1,
            "title": h.get("title") or f"Shot {i + 1}",
            "hook": h.get("hook") or "",
            "category": h.get("category") or "action",
            "reason": h.get("reason") or "",
            "src_start": round(s0, 3),
            "src_end": round(s1, 3),
            "output_start": round(o0, 3),
            "output_end": round(o1, 3),
            "payoff_src_seconds": actual_p_src,
            "payoff_output_seconds": round(p_out, 3),
            "payoff_track_seconds": round(p_track, 3),
            "cut_output_seconds": round(o1, 3),
        })

    cues = []
    for b in beats_in:
        ob = b["output_beat_seconds"]
        role = "payoff" if ob in payoff_set else ("cut" if ob in cut_set else "beat")
        shot_idx = next((s["index"] for s in shots if s["output_start"] <= ob <= s["output_end"]), 1)
        cues.append({**b, "role": role, "shot_index": shot_idx})

    return {
        "mode": "montage",
        "audio_sha256": analysis["audio_sha256"],
        "bpm": analysis["bpm"],
        "music_start_seconds": music_start,
        "music_end_seconds": round(music_start + total_dur, 3),
        "total_duration": round(total_dur, 3),
        "music_gain": MUSIC_GAIN,
        "shots": shots,
        "cues": cues,
    }, ai


def retime_words_for_montage(words: list, shots: list) -> list:
    """Map retained source dialogue words from each shot onto the montage 0..total_duration timeline."""
    out = []
    for sh in shots:
        s0, s1, o0 = float(sh["src_start"]), float(sh["src_end"]), float(sh["output_start"])
        for w in words:
            if w["e"] <= s0 or w["s"] >= s1:
                continue
            ns = round(o0 + max(0.0, w["s"] - s0), 3)
            ne = round(o0 + min(s1 - s0, w["e"] - s0), 3)
            if ne > ns:
                out.append({**w, "s": ns, "e": ne})
    out.sort(key=lambda x: x["s"])
    return out
