"""Turns a time range into a vertical clip: 9:16 layout, bouncy word captions, hook title, cover."""
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import config, roman
from .media import NO_WINDOW, check_stopped, run, run_capture

W, H = config.OUT_W, config.OUT_H

# ASS colours are &HBBGGRR. `size` is the ASS font size (line height); _Font turns it into real pixels.
STYLES = {
    "bounce": {"label": "Bounce", "font": "Poppins ExtraBold", "size": 132, "base": "FFFFFF", "active": "00F0FF",
               "strong": "FFFFFF", "outline": 7, "pop": 112, "upper": True, "per": 3},
    "hype": {"label": "Hype", "font": "Anton", "size": 152, "base": "FFFFFF", "active": "3C3CFF",
             "strong": "00D7FF", "outline": 7, "pop": 114, "upper": True, "per": 2},
    "clean": {"label": "Clean", "font": "Poppins ExtraBold", "size": 100, "base": "FFFFFF", "active": "6BD7FF",
              "strong": "FFFFFF", "outline": 5, "pop": 106, "upper": False, "per": 4},
}
CAPTION_POSITIONS = {
    "auto": "Default",
    "top": "Top",
    "upper": "Upper mid",
    "center": "Middle",
    "lower": "Lower mid",
    "bottom": "Bottom",
}
RANDOM_CAPTION_POSITIONS = ("top", "upper", "center", "lower", "bottom")
HOOK = {"font": "Poppins ExtraBold", "size": 96, "ink": "14100E", "box": "FFFFFF", "pad_x": 36, "pad_y": 22, "radius": 26,
        "max_w": 900}
FONT_FILES = {"Poppins ExtraBold": "Poppins-ExtraBold.ttf", "Anton": "Anton-Regular.ttf", "Archivo Black": "ArchivoBlack-Regular.ttf"}
CAP_MAX_W = 960   # captions never run wider than this, whatever is said


class _Font:
    """Measures text exactly as the renderer will draw it, so every word can be placed by hand: the highlighted
    word can grow without pushing its neighbours, and the heading box fits its text."""
    _cache: dict = {}

    def __init__(self, name):
        import struct
        path = Path(__file__).resolve().parent / "fonts" / FONT_FILES.get(name, FONT_FILES["Poppins ExtraBold"])
        d = path.read_bytes()
        tables = {}
        for i in range(struct.unpack(">H", d[4:6])[0]):
            tag, _, off, _ = struct.unpack(">4sIII", d[12 + 16 * i: 28 + 16 * i])
            tables[tag] = off
        self.upm = struct.unpack(">H", d[tables[b"head"] + 18: tables[b"head"] + 20])[0]
        o = tables[b"OS/2"]
        self.asc, self.desc = struct.unpack(">HH", d[o + 74: o + 78])      # what the renderer sizes the font by
        self.cap = struct.unpack(">h", d[o + 88: o + 90])[0] or int(self.upm * 0.7)
        self.path = str(path)
        self._pil = {}

    @classmethod
    def get(cls, name):
        if name not in cls._cache:
            cls._cache[name] = cls(name)
        return cls._cache[name]

    def em(self, size):
        return size * self.upm / (self.asc + self.desc)

    def width(self, text, size):
        """Pixels wide at this ASS size."""
        try:
            from PIL import ImageFont
            if "f" not in self._pil:
                self._pil["f"] = ImageFont.truetype(self.path, 200)
            return self._pil["f"].getlength(text) * self.em(size) / 200
        except Exception:  # noqa: BLE001 - no measuring library: a fair estimate keeps clips rendering
            return len(text) * self.em(size) * 0.62

    def cap_shift(self, size):
        """How far below the anchor the middle of a capital letter sits when text is centred on a point."""
        return ((self.asc - self.desc) / 2 - self.cap / 2) * size / (self.asc + self.desc)


CAPTION_LEAD = 0.0  # measured: word stamps are within 0.15 s of the voice, so no shift is needed
def install_fonts():
    """Copy the bundled caption fonts next to the data, so captions look the same on every machine and server."""
    src = Path(__file__).resolve().parent / "fonts"
    config.FONTS_DIR.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.ttf"):
        if not (config.FONTS_DIR / f.name).exists():
            shutil.copyfile(f, config.FONTS_DIR / f.name)


LAYOUTS = {"blur": "Full frame + blurred fill", "zoom": "Zoomed in + blurred fill", "crop": "Fill the screen (centre crop)",
           "left": "Fill the screen, keep the left side", "right": "Fill the screen, keep the right side",
           "fit": "Full frame on black", "split": "Split screen: left half on top, right half below (two people)",
           "gameplay": "Gameplay fills the screen, facecam in the corner"}
_FILLS = ("crop", "left", "right", "gameplay")      # layouts where the picture covers the whole frame


def _ts(t):
    t = max(0.0, t)
    h, m = int(t // 3600), int(t % 3600 // 60)
    return f"{h}:{m:02d}:{t % 60:05.2f}"


def _clean(text):
    return re.sub(r"[\x00-\x1f\x7f]+", " ", re.sub(r"[{}\\]", "", str(text))).strip()


def _key(word):
    return re.sub(r"[^a-z0-9']", "", word.lower())


def _groups(words, per):
    out, cur = [], []
    for w in words:
        if cur and (len(cur) >= per or sum(len(x["w"]) for x in cur) + len(w["w"]) > 16
                    or w["s"] - cur[-1]["e"] > 0.45 or cur[-1]["w"][-1:] in ".?!"):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def geometry(src_w, src_h, layout):
    """Where the video sits in the 1080x1920 frame, and where hook and captions go."""
    if src_h >= src_w and layout != "crop":
        layout = "crop"  # already vertical or square: nothing to gain from a blurred fill
    if layout not in LAYOUTS:
        layout = "blur"
    if layout in ("blur", "fit"):
        fg_h = min(H, int(round(W * src_h / src_w / 2)) * 2)
    elif layout == "zoom":
        fg_h = 1000
    else:
        fg_h = H
    top = (H - fg_h) // 2
    if layout in _FILLS:
        return layout, fg_h, 300, 1380
    if layout == "split":
        return layout, fg_h, 230, H // 2        # captions sit on the line between the two people
    return layout, fg_h, max(230, top - 190), min(1640, top + fg_h + 180)


def _hook_events(hook, dur, y):
    """The heading: dark text in a white rounded box that fits it, on one line or two balanced ones."""
    f, size = _Font.get(HOOK["font"]), HOOK["size"]
    words = hook.split()
    if not words:
        return []
    lines = [" ".join(words)]
    if f.width(lines[0], size) > HOOK["max_w"] and len(words) > 1:      # two lines, split where they come out most even
        cut = min(range(1, len(words)), key=lambda i: max(f.width(" ".join(words[:i]), size), f.width(" ".join(words[i:]), size)))
        lines = [" ".join(words[:cut]), " ".join(words[cut:])]
    widest = max(f.width(l, size) for l in lines)
    if widest > HOOK["max_w"]:
        size = max(40, int(size * HOOK["max_w"] / widest))
        widest = max(f.width(l, size) for l in lines)
    line_h = f.em(size) * 1.16
    bw, bh = widest + 2 * HOOK["pad_x"], line_h * len(lines) + 2 * HOOK["pad_y"]
    x0, y0, r = (W - bw) / 2, y - bh / 2, min(HOOK["radius"], bh / 2)
    x1, y1 = x0 + bw, y0 + bh
    n = lambda v: f"{v:.0f}"                                                         # noqa: E731
    box = (f"m {n(x0 + r)} {n(y0)} l {n(x1 - r)} {n(y0)} b {n(x1)} {n(y0)} {n(x1)} {n(y0)} {n(x1)} {n(y0 + r)} "
           f"l {n(x1)} {n(y1 - r)} b {n(x1)} {n(y1)} {n(x1)} {n(y1)} {n(x1 - r)} {n(y1)} "
           f"l {n(x0 + r)} {n(y1)} b {n(x0)} {n(y1)} {n(x0)} {n(y1)} {n(x0)} {n(y1 - r)} "
           f"l {n(x0)} {n(y0 + r)} b {n(x0)} {n(y0)} {n(x0)} {n(y0)} {n(x0 + r)} {n(y0)}")
    span = f"{_ts(0)},{_ts(dur)}"
    ev = [f"Dialogue: 3,{span},Hook,,0,0,0,,{{\\an7\\pos(0,0)\\fad(160,0)\\c&H{HOOK['box']}&\\p1}}{box}{{\\p0}}"]
    for i, line in enumerate(lines):
        cy = y - line_h * (len(lines) - 1) / 2 + i * line_h - f.cap_shift(size)
        ev.append(f"Dialogue: 4,{span},Hook,,0,0,0,,{{\\an5\\pos({W // 2},{cy:.0f})\\fad(160,0)\\fs{size}}}{line}")
    return ev


def build_ass(words, start, end, hook, style_name, highlight, hook_y, cap_y) -> str:
    st = STYLES.get(style_name, STYLES["bounce"])
    words = [dict(w, s=w["s"] - CAPTION_LEAD, e=w["e"] - CAPTION_LEAD) for w in words]
    strong = {_key(h) for h in highlight if _key(h)}
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{st['font']},{st['size']},&H00{st['base']},&H00{st['base']},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,{st['outline']},0,5,0,0,0,1
Style: Hook,{HOOK['font']},{HOOK['size']},&H00{HOOK['ink']},&H00{HOOK['ink']},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dur = end - start
    ev = _hook_events(_clean(hook), dur, hook_y)
    f = _Font.get(st["font"])
    inside = [dict(w, w=_clean(w["w"])) for w in words if w["s"] >= start - 0.05 and w["s"] < end]
    inside = sorted((w for w in inside if w["w"]), key=lambda w: w["s"])
    for i, w in enumerate(inside[:-1]):
        w["e"] = max(w["s"], min(w["e"], inside[i + 1]["s"]))
    groups = _groups(inside, st["per"])
    for gi, g in enumerate(groups):
        g_start = max(0.0, g[0]["s"] - start)
        g_end = min(g[-1]["e"] + 0.25, groups[gi + 1][0]["s"] if gi + 1 < len(groups) else end) - start
        if g_end - g_start < 0.02:
            continue
        texts = []
        for x in g:
            t = re.sub(r"[.,;:]+$", "", x["w"])
            texts.append(t.upper() if st["upper"] else t)
        if not all(roman.drawable(t) for t in texts):
            # A script the caption font cannot draw (Japanese, Thai, Chinese...): its words cannot be measured, so
            # they are not placed one by one. The line is drawn whole and centred, in a font the system has for it.
            line = " ".join(texts)
            fs = max(44, min(int(st["size"] * 0.7), int(1500 / max(1, len(line)) * 1.6)))
            ev.append(f"Dialogue: 1,{_ts(g_start)},{_ts(g_end)},Cap,,60,60,0,,{{\\an5\\pos({W // 2},{cap_y:.0f})\\q0\\fs{fs}}}{line}")
            continue
        size = st["size"]
        gap = f.width("n n", size) - 2 * f.width("n", size) + (2 * st["outline"] + 6) * size / st["size"]   # a space, plus room for both outlines
        total = sum(f.width(t, size) for t in texts) + gap * (len(texts) - 1)
        if total > CAP_MAX_W:                                  # a long phrase: shrink it to fit, never run off the frame
            size = max(36, int(size * CAP_MAX_W / total))
            gap = f.width("n n", size) - 2 * f.width("n", size) + (2 * st["outline"] + 6) * size / st["size"]   # a space, plus room for both outlines
            total = sum(f.width(t, size) for t in texts) + gap * (len(texts) - 1)
        cy = cap_y - f.cap_shift(size)
        x = (W - total) / 2
        p = st["pop"]
        for i, (w, t) in enumerate(zip(g, texts)):
            wd = f.width(t, size)
            p = max(104, min(st["pop"], 100 + int(2200 / max(wd, 1))))   # long words grow less, so they never touch their neighbours
            pos = f"\\an5\\pos({x + wd / 2:.0f},{cy:.0f})\\fs{size}"
            x += wd + gap
            a = max(g_start, w["s"] - start)
            b = (g[i + 1]["s"] - start) if i + 1 < len(g) else g_end
            base = st["strong"] if _key(w["w"]) in strong else st["base"]
            if a - g_start >= 0.02:                                                   # waiting to be said
                ev.append(f"Dialogue: 1,{_ts(g_start)},{_ts(a)},Cap,,0,0,0,,{{{pos}\\c&H{base}&}}{t}")
            if b - a >= 0.02:                                                         # being said: colour and a quick pop, in front
                ev.append(f"Dialogue: 2,{_ts(a)},{_ts(b)},Cap,,0,0,0,,{{{pos}\\c&H{st['active']}&\\fscx94\\fscy94"
                          f"\\t(0,90,\\fscx{p}\\fscy{p})\\t(90,200,\\fscx{p - 5}\\fscy{p - 5})}}{t}")
            if g_end - b >= 0.02:                                                     # said
                ev.append(f"Dialogue: 1,{_ts(b)},{_ts(g_end)},Cap,,0,0,0,,{{{pos}\\c&H{base}&\\fscx{p - 5}\\fscy{p - 5}"
                          f"\\t(0,90,\\fscx100\\fscy100)}}{t}")
    return head + "\n".join(ev) + "\n"


PIP_W = 380            # how wide the facecam is in the 1080-wide frame
PIP_MARGIN = 26

# Measured cinematic action-edit color grade (cool steel-teal shadows, lifted blacks,
# preserved warm midtones for skin, crisp white highlights, and micro-contrast clarify):
# applied to video frames right before burning subtitles/hook boxes so text stays pure white.
COLOR_GRADE_FILTER = (
    "hqdn3d=1.2:1.0:2.0:1.5,"
    "curves=master='0/0.03 0.22/0.20 0.55/0.58 0.85/0.91 1/1',"
    "colorbalance=rs=-0.08:gs=0.03:bs=0.09:rm=0.02:gm=0.0:bm=-0.02:rh=-0.02:gh=0.01:bh=0.04:pl=1,"
    "eq=contrast=1.08:brightness=0.01:saturation=1.06,"
    "vibrance=intensity=0.14,"
    "unsharp=5:5:0.70:3:3:0.0"
)


def _grade_chain(in_lbl: str, out_lbl: str, color_grade: bool) -> str:
    """Optionally apply COLOR_GRADE_FILTER between two FFmpeg video pad labels."""
    if not color_grade:
        return ""
    return f"[{in_lbl}]{COLOR_GRADE_FILTER}[{out_lbl}];"


def _filter(layout, fg_h, facecam=None, in_lbl="0:v", out_lbl="v0"):
    if layout == "gameplay" and facecam:
        # The game fills the screen, and the webcam sits in the top corner of it, so a viewer sees
        # the play and the face at the same time.
        fx, fy, fw, fh = (int(v) for v in facecam)
        if fw > 8 and fh > 8:
            pip_h = max(2, int(round(PIP_W * fh / fw)))
            return (f"[{in_lbl}]fps={config.OUT_FPS},split=2[{out_lbl}base][{out_lbl}fc];"
                    f"[{out_lbl}base]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1[{out_lbl}b];"
                    f"[{out_lbl}fc]crop={fw}:{fh}:{fx}:{fy},scale={PIP_W}:{pip_h},setsar=1[{out_lbl}p];"
                    f"[{out_lbl}b][{out_lbl}p]overlay={W - PIP_W - PIP_MARGIN}:{PIP_MARGIN}[{out_lbl}];")
    fill = f"[{in_lbl}]fps={config.OUT_FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    if layout == "crop" or (layout == "gameplay" and not facecam):
        return fill + f",setsar=1[{out_lbl}];"
    if layout == "left":
        return fill + f":0:0,setsar=1[{out_lbl}];"
    if layout == "right":
        return fill + f":in_w-out_w:0,setsar=1[{out_lbl}];"
    if layout == "fit":
        return f"[{in_lbl}]fps={config.OUT_FPS},scale={W}:{fg_h},pad={W}:{H}:0:(oh-ih)/2:black,setsar=1[{out_lbl}];"
    if layout == "split":
        half = f"scale={W}:{H // 2}:force_original_aspect_ratio=increase,crop={W}:{H // 2}"
        return (f"[{in_lbl}]fps={config.OUT_FPS},split=2[{out_lbl}l][{out_lbl}r];[{out_lbl}l]crop=iw/2:ih:0:0,{half}[{out_lbl}t];"
                f"[{out_lbl}r]crop=iw/2:ih:iw/2:0,{half}[{out_lbl}u];[{out_lbl}t][{out_lbl}u]vstack,setsar=1[{out_lbl}];")
    return (f"[{in_lbl}]fps={config.OUT_FPS},split=2[{out_lbl}a][{out_lbl}b];"
            f"[{out_lbl}a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,"
            f"scale={W}:{H},eq=brightness=-0.14:saturation=1.15[{out_lbl}bg];"
            f"[{out_lbl}b]scale={W}:{fg_h}:force_original_aspect_ratio=increase,crop={W}:{fg_h}[{out_lbl}fg];"
            f"[{out_lbl}bg][{out_lbl}fg]overlay=0:(H-h)/2,setsar=1[{out_lbl}];")


def _hook_y(layout, hook_y, facecam=None):
    """Where the heading goes. In the gameplay layout the webcam sits in the top corner, so a heading
    across the top would run under it: it goes just below the picture instead."""
    if layout == "gameplay" and facecam and len(facecam) == 4 and facecam[2] > 8:
        return PIP_MARGIN + int(round(PIP_W * facecam[3] / facecam[2])) + 32
    return hook_y


def resolve_caption_y(hook_y: int, default_cap_y: int, caption_pos: str = "auto") -> int:
    """Resolve vertical caption anchor in 1080x1920, keeping clear of top hook boxes and bottom app chrome."""
    pos = (caption_pos or "auto").strip().lower()
    if pos in ("", "auto") or pos not in CAPTION_POSITIONS:
        return int(default_cap_y)
    safe_min = min(1480, int(hook_y) + 210)
    targets = {
        "top": max(safe_min, 560),
        "upper": max(safe_min + 40, 780),
        "center": max(safe_min + 60, 980),
        "lower": 1360,
        "bottom": 1620,
    }
    return min(1660, int(targets.get(pos, default_cap_y)))


def pick_random_captions(used=()) -> tuple[str, str]:
    """Pick a random (style, caption_pos) combination, avoiding repeats already seen in the same video."""
    pool = [(s, p) for s in STYLES for p in RANDOM_CAPTION_POSITIONS]
    used_set = set(used or ())
    fresh = [pair for pair in pool if pair not in used_set]
    return random.choice(fresh or pool)


_nvenc_ok = None
_qsv_ok = None
X264_PRESET = (config.env("STWCUT_X264_PRESET") or "superfast").strip() or "superfast"
FFMPEG_THREADS = max(0, int(float(config.env("STWCUT_FFMPEG_THREADS") or "0")))
RENDER_SECONDS = max(60, int(float(config.env("STWCUT_RENDER_SECONDS") or (float(config.env("STWCUT_CLIP_MINUTES", "20")) * 60))))


def render_clip(src: Path, out_dir: Path, name: str, clip: dict, words: list, src_w: int, src_h: int) -> dict:
    """Writes <name>.mp4, <name>.jpg and <name>.ass into out_dir. Returns file names."""
    src = Path(src).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = clip["start"], clip["end"]
    layout, fg_h, hook_y, cap_y = geometry(src_w, src_h, clip.get("layout", "blur"))
    face = clip.get("facecam")
    if layout == "gameplay" and not (face and len(face) == 4):
        layout = "crop"     # no webcam found: the game fills the screen, which is still the right shape
    hook_y = _hook_y(layout, hook_y, face)
    cap_y = resolve_caption_y(hook_y, cap_y, clip.get("caption_pos", "auto"))
    ass = build_ass(words if clip.get("captions", True) else [], start, end, clip.get("hook", ""), clip.get("style", "bounce"),
                    clip.get("highlight_words", []), hook_y, cap_y)
    # The clip is made in a short work folder and moved into place afterwards. The caption step of ffmpeg cannot
    # open files whose full path is longer than 260 characters on Windows, which a data folder deep inside other
    # folders easily reaches. Inside the work folder every name is short and relative (a drive colon would also
    # break the filter syntax).
    work = Path(tempfile.mkdtemp(prefix="pk")).resolve()
    try:
        # The title and description are also written into the file itself, for any place that reads them from it.
        meta = {"title": clip.get("title") or "", "description": clip.get("description") or "", "comment": clip.get("description") or ""}
        return _render_in(work, src, out_dir, name, start, end, layout, fg_h, ass, face=face, meta=meta,
                          color_grade=bool(clip.get("color_grade")))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _prepare_work(work: Path, name: str, ass: str):
    (work / f"{name}.ass").write_text(ass, encoding="utf-8")
    (work / "f").mkdir(parents=True, exist_ok=True)
    fonts = list(config.FONTS_DIR.glob("*.ttf"))
    if not fonts:
        fonts = list((Path(__file__).resolve().parent / "fonts").glob("*.ttf"))
    for f in fonts:
        shutil.copyfile(f, work / "f" / f.name)


def _encode_and_move(work: Path, base: list, out_dir: Path, name: str, dur: float, layout: str) -> dict:
    global _nvenc_ok, _qsv_ok
    encoders = []
    if _nvenc_ok is not False:
        encoders.append(("nvenc", ["yuv420p", "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"]))
    if _qsv_ok is not False:
        encoders.append(("qsv", ["nv12", "-c:v", "h264_qsv", "-global_quality", "23", "-preset", "fast"]))
    x264_args = ["yuv420p", "-c:v", "libx264", "-crf", "21", "-preset", X264_PRESET]
    if FFMPEG_THREADS > 0:
        x264_args += ["-threads", str(FFMPEG_THREADS)]
    encoders.append(("x264", x264_args))
    err = None
    for label, enc in encoders:
        try:
            p = run_capture(base + enc + [f"{name}.mp4"], cwd=work, timeout=RENDER_SECONDS)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Render took too long (>{RENDER_SECONDS}s) and was stopped.")
        if p.returncode == 0:
            if label == "nvenc":
                _nvenc_ok = True
            elif label == "qsv":
                _qsv_ok = True
            break
        err = p.stderr[-1200:]
        if label == "nvenc":
            _nvenc_ok = False
        elif label == "qsv":
            _qsv_ok = False
    else:
        raise RuntimeError(f"Render failed: {err}")
    cover_t = min(1.2, max(0.1, dur / 2))
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{cover_t:.2f}", "-i", f"{name}.mp4", "-frames:v", "1",
         "-q:v", "3", f"{name}.jpg"], cwd=work)
    for ext in ("mp4", "jpg", "ass"):
        shutil.move(str(work / f"{name}.{ext}"), str(out_dir / f"{name}.{ext}"))
    return {"file": f"{name}.mp4", "cover": f"{name}.jpg", "layout": layout}


def _render_in(work: Path, src: Path, out_dir: Path, name: str, start, end, layout, fg_h, ass: str,
               face=None, meta=None, color_grade=False) -> dict:
    src = Path(src).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source video file not found: {src}")
    out_dir = Path(out_dir).resolve()
    work = Path(work).resolve()
    _prepare_work(work, name, ass)
    v_lbl = "v0g" if color_grade else "v0"
    fc = _filter(layout, fg_h, face) + (_grade_chain("v0", "v0g", color_grade)) + f"[{v_lbl}]ass={name}.ass:fontsdir=f[v]"
    base = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{end - start:.2f}", "-i", str(src),
            "-filter_complex", fc, "-map", "[v]", "-map", "0:a:0", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000"]
    for k, v in (meta or {}).items():
        if v:
            base += ["-metadata", f"{k}={v}"]
    base += ["-movflags", "+faststart", "-pix_fmt"]
    return _encode_and_move(work, base, out_dir, name, end - start, layout)


def render_montage(shot_sources: list[dict], music_wav: Path, music_start: float, total_duration: float,
                   out_dir: Path, name: str, clip: dict, words: list, src_w: int, src_h: int,
                   music_gain: float = 0.30) -> dict:
    """Render beat-synced vertical (1080x1920, <=60s) montage with continuous WAV @ 0.30 linear gain + Auto Captions.

    shot_sources: list of {"path": Path, "start": float, "end": float} (relative to each path!).
    """
    out_dir = Path(out_dir).resolve()
    music_wav = Path(music_wav).resolve()
    if not shot_sources:
        raise ValueError("No montage highlight shots to render.")
    if not music_wav.is_file():
        raise FileNotFoundError(f"Montage tune not found: {music_wav}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = min(60.0, max(0.5, float(total_duration)))
    layout, fg_h, hook_y, cap_y = geometry(src_w, src_h, clip.get("layout", "blur"))
    face = clip.get("facecam")
    if layout == "gameplay" and not (face and len(face) == 4):
        layout = "crop"
    hook_y = _hook_y(layout, hook_y, face)
    cap_y = resolve_caption_y(hook_y, cap_y, clip.get("caption_pos", "auto"))
    ass = build_ass(words if clip.get("captions", True) else [], 0.0, dur, clip.get("hook", ""),
                    clip.get("style", "bounce"), clip.get("highlight_words", []), hook_y, cap_y)
    work = Path(tempfile.mkdtemp(prefix="pk")).resolve()
    try:
        _prepare_work(work, name, ass)
        cmd = ["ffmpeg", "-y", "-v", "error"]
        fc_parts = []
        v_concat = []
        a_concat = []
        for i, sh in enumerate(shot_sources):
            s_path = Path(sh["path"]).resolve()
            s0, s1 = float(sh["start"]), float(sh["end"])
            s_dur = max(0.2, s1 - s0)
            cmd += ["-ss", f"{s0:.3f}", "-t", f"{s_dur:.3f}", "-i", str(s_path)]
            fc_parts.append(_filter(layout, fg_h, face, in_lbl=f"{i}:v", out_lbl=f"v{i}").rstrip(";"))
            fc_parts.append(
                f"[{i}:a:0]aresample=async=1:first_pts=0,"
                f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"asetpts=PTS-STARTPTS[a{i}]"
            )
            v_concat.append(f"[v{i}]")
            a_concat.append(f"[a{i}]")

        m_idx = len(shot_sources)
        cmd += ["-ss", f"{max(0.0, float(music_start)):.3f}", "-t", f"{dur:.3f}", "-i", str(music_wav)]
        if len(shot_sources) > 1:
            pairs = "".join(f"{v_concat[i]}{a_concat[i]}" for i in range(len(shot_sources)))
            fc_parts.append(f"{pairs}concat=n={len(shot_sources)}:v=1:a=1[vcat][adlg]")
        else:
            fc_parts.append("[v0]null[vcat]")
            fc_parts.append("[a0]anull[adlg]")

        # Continuous tune across cuts at exact 0.30 linear gain; normalize=0 preserves exact 0.30 gain on mix
        fc_parts.append(
            f"[{m_idx}:a:0]asetpts=PTS-STARTPTS,aresample=48000,"
            f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"volume={float(music_gain):.4f}[amusic]"
        )
        fc_parts.append(
            "[adlg]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,"
            "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[adlg_n]"
        )
        fc_parts.append("[adlg_n][amusic]amix=inputs=2:duration=first:normalize=0[aout]")
        if clip.get("color_grade"):
            fc_parts.append(_grade_chain("vcat", "vcatg", True).rstrip(";"))
            fc_parts.append(f"[vcatg]ass={name}.ass:fontsdir=f[v]")
        else:
            fc_parts.append(f"[vcat]ass={name}.ass:fontsdir=f[v]")

        fc = ";".join(fc_parts)
        cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[aout]",
                "-t", f"{dur:.3f}", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
        meta = {"title": clip.get("title") or "", "description": clip.get("description") or "", "comment": clip.get("description") or ""}
        for k, v in meta.items():
            if v:
                cmd += ["-metadata", f"{k}={v}"]
        cmd += ["-movflags", "+faststart", "-pix_fmt"]
        check_stopped()
        return _encode_and_move(work, cmd, out_dir, name, dur, layout)
    finally:
        shutil.rmtree(work, ignore_errors=True)
