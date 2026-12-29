"""Tests for the opt-in cinematic color grading toggle across options, settings, creators, render_clip, and render_montage."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="stw_cgrade_")
os.environ["STWCUT_NO_DOTENV"] = "1"
os.environ["STWCUT_DATA"] = _TMP
os.environ["STWCUT_ACCOUNTS"] = "0"

from fastapi.testclient import TestClient  # noqa: E402
from studio import auth, config, ctx, db, accounts, creators, jobs, render, server  # noqa: E402


class ColorGradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init()
        cls.work = Path(_TMP) / "work"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.src = cls.work / "src.mp4"
        cls.wav = cls.work / "tune.wav"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=4",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(cls.src),
        ], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100:duration=6",
            str(cls.wav),
        ], check=True)
        render._nvenc_ok = False
        render._qsv_ok = False
        cls.client = TestClient(server.app, base_url=config.PUBLIC_URL, headers={"Origin": config.PUBLIC_URL})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(_TMP, ignore_errors=True)

    def test_1_options_settings_and_creator_inheritance(self):
        self.assertGreaterEqual(render.RENDER_SECONDS, 1200)
        self.assertEqual(render.X264_PRESET, "superfast")
        self.assertIs(jobs.DEFAULTS["color_grade"], False)
        self.assertEqual(jobs.clean_options({"color_grade": True}), {"color_grade": True})
        with self.assertRaises(ValueError):
            jobs.clean_options({"color_grade": "yes"})

        r = self.client.put("/api/settings", json={"mode": "viral", "style": "bounce", "color_grade": True})
        self.assertEqual(r.status_code, 200)
        st = self.client.get("/api/status").json()
        self.assertIs(st["clip_defaults"]["color_grade"], True)

        with ctx.as_user(auth.local_user().id):
            j1 = jobs.create({"type": "file", "name": "a.mp4", "path": str(self.src)}, {}, enqueue=False)
            self.assertIs(j1["options"]["color_grade"], True)

            c = creators.create({"name": "GradeTest", "color_grade": True})
            j2 = jobs.create({"type": "file", "name": "b.mp4", "path": str(self.src)}, {"color_grade": False},
                             enqueue=False, creator=c["id"])
            self.assertIs(j2["options"]["color_grade"], False)

        # Reset default back to False
        self.client.put("/api/settings", json={"mode": "viral", "style": "bounce", "color_grade": False})

    def test_2_render_clip_and_montage_color_grade(self):
        out = self.work / "out"
        clip_raw = {"start": 0.0, "end": 2.0, "layout": "crop", "style": "bounce",
                    "hook": "", "captions": False, "color_grade": False}
        clip_grd = dict(clip_raw, color_grade=True)
        render.render_clip(self.src, out, "raw", clip_raw, [], 640, 360)
        render.render_clip(self.src, out, "grd", clip_grd, [], 640, 360)
        self.assertTrue((out / "raw.mp4").is_file())
        self.assertTrue((out / "grd.mp4").is_file())

        # Extract middle frames and verify cool-teal shadow shift & contrast change
        from PIL import Image
        import numpy as np
        for tag in ("raw", "grd"):
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-ss", "1.0", "-i", str(out / f"{tag}.mp4"),
                "-frames:v", "1", str(out / f"{tag}.png"),
            ], check=True)
        a_raw = np.asarray(Image.open(out / "raw.png").convert("RGB"), dtype=np.float32)
        a_grd = np.asarray(Image.open(out / "grd.png").convert("RGB"), dtype=np.float32)
        self.assertGreater(float(np.abs(a_grd - a_raw).mean()), 3.0)

        # Montage render with color_grade=True
        shots = [
            {"path": self.src, "start": 0.0, "end": 1.5},
            {"path": self.src, "start": 2.0, "end": 3.5},
        ]
        m_out = render.render_montage(
            shots, self.wav, 0.0, 3.0, out, "mgrd",
            {"layout": "crop", "style": "bounce", "hook": "TEST", "captions": False, "color_grade": True},
            [], 640, 360, music_gain=0.30,
        )
        self.assertTrue((out / m_out["file"]).is_file())

    def test_3_rerender_accepts_color_grade_toggle(self):
        with ctx.as_user(auth.local_user().id):
            j = jobs.create({"type": "file", "name": "c.mp4", "path": str(self.src)}, {"color_grade": False}, enqueue=False)
            j["status"] = "done"
            j["clips"].append({
                "id": "clip01", "start": 0.0, "end": 3.5, "style": "bounce", "layout": "crop",
                "captions": True, "color_grade": False, "hook": "H", "title": "T",
                "description": "D", "hashtags": [], "status": "done", "version": 1,
            })
            jobs.save(j)
            r = self.client.post(f"/api/jobs/{j['id']}/clips/clip01/render", json={"color_grade": True})
            self.assertEqual(r.status_code, 200)
            self.assertIs(jobs.get(j["id"])["clips"][0]["color_grade"], True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
