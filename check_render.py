#!/usr/bin/env python3
"""Diagnostic tool for STW CUT FFmpeg / libx264 rendering on a deployed server.

Run on the server to pinpoint why FFmpeg failed (missing filter, libass fontconfig,
10-bit pixel format, color grading option, or past-EOF clip/shot timestamps):

  python check_render.py
  python check_render.py /path/to/video.mp4
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _load_dotenv():
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _run(cmd, cwd=None, timeout=60):
    p = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
    )
    return p.returncode, p.stdout, p.stderr


def _step(label: str, cmd, cwd=None) -> bool:
    rc, _, err = _run(cmd, cwd=cwd)
    if rc == 0:
        print(f"  [PASS] {label}")
        return True
    print(f"  [FAIL] {label} (rc={rc})")
    print("  --- cmd ---")
    print("  " + " ".join(str(x) for x in cmd))
    print("  --- ffmpeg stderr ---")
    for line in (err or "").strip().splitlines()[-35:]:
        print("  | " + line)
    return False


def _probe_file(path: Path) -> dict:
    rc, out, err = _run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,size:stream=index,codec_type,codec_name,width,height,pix_fmt,r_frame_rate,duration,nb_frames",
        "-of", "json", str(path),
    ])
    if rc != 0:
        return {"error": err.strip()}
    try:
        return json.loads(out or "{}")
    except ValueError:
        return {"error": out}


def inspect_recent_failures(data_dir: Path):
    print("\n--- Inspecting Recent Failed Jobs / Clips in DATA_DIR ---")
    if not data_dir.is_dir():
        print(f"  [INFO] Data dir not found: {data_dir}")
        return
    jobs_found = []
    for jp in data_dir.rglob("job.json"):
        try:
            j = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        failed_clips = [c for c in (j.get("clips") or []) if c.get("status") == "error"]
        if failed_clips or j.get("status") == "error":
            jobs_found.append((jp.stat().st_mtime, jp, j, failed_clips))
    if not jobs_found:
        print(f"  [INFO] No failed jobs/clips found under {data_dir}")
        return
    jobs_found.sort(reverse=True, key=lambda x: x[0])
    _, jp, j, failed_clips = jobs_found[0]
    jdir = jp.parent
    print(f"  Latest failure: {j.get('id')} ({j.get('title', '')!r}) mode={j.get('options', {}).get('mode')} "
          f"color_grade={j.get('options', {}).get('color_grade')}")
    if j.get("error"):
        print(f"  Job error: {j['error']}")
    for c in failed_clips[:3]:
        print(f"  Clip {c.get('id')}: start={c.get('start')} end={c.get('end')} "
              f"src_offset={c.get('src_offset')} src_end={c.get('src_end')} "
              f"layout={c.get('layout')} color_grade={c.get('color_grade')}")
        print(f"  Error: {c.get('error')}")
        src = Path(c["src"]) if c.get("src") else (Path(j["source_path"]) if j.get("source_path") else None)
        if src and src.is_file():
            print(f"  Source probe ({src.name}): {json.dumps(_probe_file(src))}")
    plan_f = jdir / "plan.json"
    if plan_f.is_file():
        plan = json.loads(plan_f.read_text(encoding="utf-8"))
        for sh in plan.get("shots") or []:
            pf = jdir / "clips" / str(sh.get("piece_file") or "")
            pinfo = _probe_file(pf) if pf.is_file() else {"missing": str(pf)}
            print(f"  Montage shot #{sh.get('index')}: src={sh.get('src_start')}..{sh.get('src_end')} "
                  f"piece_offset={sh.get('piece_offset')} piece={pinfo}")


def main():
    _load_dotenv()
    print("=" * 68)
    print("  STW CUT FFmpeg / libx264 Diagnostic Test")
    print("=" * 68)

    # 1. Version & filter availability
    rc, ver_out, ver_err = _run(["ffmpeg", "-version"])
    if rc != 0:
        print(f"[FAIL] ffmpeg not executable: {ver_err}")
        sys.exit(1)
    first_line = (ver_out or ver_err).splitlines()[0]
    print(f"[OK] {first_line}")

    rc_f, flt_out, _ = _run(["ffmpeg", "-hide_banner", "-filters"])
    needed = ("scale", "crop", "boxblur", "overlay", "eq", "ass", "hqdn3d", "curves", "colorbalance", "vibrance", "unsharp", "loudnorm")
    avail = set()
    for line in flt_out.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            avail.add(parts[1])
    missing = [f for f in needed if f not in avail]
    print(f"[OK] Required filters present" if not missing else f"[FAIL] Missing FFmpeg filters: {missing}")

    from studio import config, render
    print(f"[INFO] DATA_DIR={config.DATA_DIR}")

    work = Path(tempfile.mkdtemp(prefix="stw_chk_")).resolve()
    fails = 0
    try:
        # Prepare source clip (user-supplied path or generated sample)
        user_vid = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
        src = work / "sample.mp4"
        if user_vid and user_vid.is_file():
            src = user_vid
            print(f"[INFO] Using input video: {src}")
            print(f"  Probe: {json.dumps(_probe_file(src))}")
        else:
            if not _step("Generate synthetic test video (yuv420p, 48kHz audio)", [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=3",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
                "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "aac", str(src),
            ]):
                sys.exit(1)

        # 2. Step-by-step filter isolation
        print("\n--- Step-by-Step Filter Isolation ---")
        steps = [
            ("1. Bare libx264 decode -> encode", [
                "ffmpeg", "-y", "-ss", "0.00", "-t", "1.50", "-i", str(src),
                "-vf", "fps=30,scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,format=yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-an", "t1.mp4",
            ]),
            ("2. STW CUT blur layout + loudnorm", [
                "ffmpeg", "-y", "-ss", "0.00", "-t", "1.50", "-i", str(src),
                "-filter_complex", render._filter("blur", 608) + "[v0]null,format=yuv420p[v]",
                "-map", "[v]", "-map", "0:a:0?", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
                "-c:a", "aac", "-ar", "48000", "-pix_fmt", "yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "t2.mp4",
            ]),
            ("3. Bundled ASS captions + fontsdir", [
                "ffmpeg", "-y", "-ss", "0.00", "-t", "1.50", "-i", str(src),
                "-filter_complex", render._filter("crop", 1920) + "[v0]ass=cap.ass:fontsdir=f,format=yuv420p[v]",
                "-map", "[v]", "-an", "-pix_fmt", "yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "t3.mp4",
            ]),
            ("4a. hqdn3d + unsharp", [
                "ffmpeg", "-y", "-ss", "0.00", "-t", "1.50", "-i", str(src),
                "-vf", "fps=30,scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,hqdn3d=1.2:1.0:2.0:1.5,unsharp=5:5:0.70:3:3:0.0,format=yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-an", "t4a.mp4",
            ]),
            ("4b. curves + colorbalance(pl=1)", [
                "ffmpeg", "-y", "-ss", "0.00", "-t", "1.50", "-i", str(src),
                "-vf", "fps=30,scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,curves=master='0/0.03 0.22/0.20 0.55/0.58 0.85/0.91 1/1',colorbalance=rs=-0.08:gs=0.03:bs=0.09:rm=0.02:gm=0.0:bm=-0.02:rh=-0.02:gh=0.01:bh=0.04:pl=1,format=yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-an", "t4b.mp4",
            ]),
            ("4c. eq + vibrance", [
                "ffmpeg", "-y", "-ss", "0.00", "-t", "1.50", "-i", str(src),
                "-vf", "fps=30,scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,eq=contrast=1.08:brightness=0.01:saturation=1.06,vibrance=intensity=0.14,format=yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-an", "t4c.mp4",
            ]),
            ("4d. Full COLOR_GRADE_FILTER + ASS", [
                "ffmpeg", "-y", "-ss", "0.00", "-t", "1.50", "-i", str(src),
                "-filter_complex", render._filter("blur", 608) + f"[v0]{render.COLOR_GRADE_FILTER}[v0g];[v0g]ass=cap.ass:fontsdir=f,format=yuv420p[v]",
                "-map", "[v]", "-map", "0:a:0?", "-pix_fmt", "yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "t4d.mp4",
            ]),
        ]
        # Prepare cap.ass + fonts dir inside work
        ass_txt = render.build_ass([{"w": "Test", "s": 0.1, "e": 0.5}, {"w": "clip", "s": 0.5, "e": 1.0}],
                                   0.0, 1.5, "HOOK TEST", "bounce", ["Test"], 300, 1380)
        render._prepare_work(work, "cap", ass_txt)
        for label, cmd in steps:
            if not _step(label, cmd, cwd=work):
                fails += 1

        # 3. Full studio.render.render_clip & render_montage test
        print("\n--- Testing studio.render Python API ---")
        info = _probe_file(src)
        vs = next((s for s in info.get("streams") or [] if s.get("codec_type") == "video"), {})
        w, h = int(vs.get("width") or 1280), int(vs.get("height") or 720)
        for cg in (False, True):
            try:
                out_dir = work / f"api_{cg}"
                res = render.render_clip(src, out_dir, "clip", {
                    "start": 0.0, "end": 1.5, "layout": "blur", "style": "bounce",
                    "hook": "TEST", "captions": True, "color_grade": cg,
                }, [{"w": "Hello", "s": 0.2, "e": 0.8}], w, h)
                print(f"  [PASS] render.render_clip(color_grade={cg}) -> {res['file']}")
            except Exception as e:
                fails += 1
                print(f"  [FAIL] render.render_clip(color_grade={cg}) -> {e}")

        wav = work / "tune.wav"
        _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=4", str(wav)])
        try:
            res_m = render.render_montage(
                [{"path": src, "start": 0.0, "end": 1.2}, {"path": src, "start": 0.5, "end": 1.7}],
                wav, 0.0, 2.4, work / "api_montage", "m1",
                {"layout": "crop", "style": "bounce", "hook": "MONTAGE", "captions": True, "color_grade": True},
                [{"w": "Beat", "s": 0.2, "e": 0.8}], w, h, music_gain=0.30,
            )
            print(f"  [PASS] render.render_montage(color_grade=True) -> {res_m['file']}")
        except Exception as e:
            fails += 1
            print(f"  [FAIL] render.render_montage(color_grade=True) -> {e}")

        inspect_recent_failures(config.DATA_DIR)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("\n" + "=" * 68)
    print(f"  DONE: {fails} failure(s)")
    print("=" * 68)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
