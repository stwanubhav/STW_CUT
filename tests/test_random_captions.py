"""Tests for automatic random caption style & placement during video creation and UI/API toggles."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="stw_rcap_")
os.environ["STWCUT_NO_DOTENV"] = "1"
os.environ["STWCUT_DATA"] = _TMP
os.environ["STWCUT_ACCOUNTS"] = "0"

from fastapi.testclient import TestClient  # noqa: E402
from studio import auth, config, ctx, db, creators, jobs, live, render, server  # noqa: E402


class RandomCaptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init()
        cls.work = Path(_TMP) / "work"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.src = cls.work / "src.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(cls.src),
        ], check=True)
        cls.cl = TestClient(server.app, base_url=config.PUBLIC_URL, headers={"Origin": config.PUBLIC_URL})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(_TMP, ignore_errors=True)

    def test_1_options_settings_and_creator_defaults(self):
        self.assertIs(jobs.DEFAULTS["random_captions"], False)
        self.assertEqual(jobs.DEFAULTS["caption_pos"], "auto")
        self.assertEqual(jobs.clean_options({"random_captions": True, "caption_pos": "center"}),
                         {"random_captions": True, "caption_pos": "center"})
        with self.assertRaises(ValueError):
            jobs.clean_options({"random_captions": "yes"})

        r = self.cl.put("/api/settings", json={"mode": "viral", "style": "bounce", "caption_pos": "upper", "random_captions": True})
        self.assertEqual(r.status_code, 200)
        st = self.cl.get("/api/status").json()
        self.assertIs(st["clip_defaults"]["random_captions"], True)
        self.assertEqual(st["clip_defaults"]["caption_pos"], "upper")
        self.assertEqual(set(st["caption_positions"].keys()), set(render.CAPTION_POSITIONS.keys()))

        with ctx.as_user(auth.local_user().id):
            j = jobs.create({"type": "file", "name": "a.mp4", "path": str(self.src)}, {}, enqueue=False)
            self.assertIs(j["options"]["random_captions"], True)

            c = creators.create({"name": "RandCreator", "random_captions": False, "caption_pos": "lower"})
            j2 = jobs.create({"type": "file", "name": "b.mp4", "path": str(self.src)}, {}, enqueue=False, creator=c["id"])
            self.assertIs(j2["options"]["random_captions"], False)
            self.assertEqual(j2["options"]["caption_pos"], "lower")

        self.cl.put("/api/settings", json={"mode": "viral", "style": "bounce", "caption_pos": "auto", "random_captions": False})

    def test_2_apply_caption_appearance_varies_across_clips_and_live(self):
        opts = {**jobs.DEFAULTS, "captions": True, "random_captions": True}
        used = set()
        picked = []
        for _ in range(6):
            clip = {}
            jobs.apply_caption_appearance(clip, opts, used)
            self.assertIn(clip["style"], render.STYLES)
            self.assertIn(clip["caption_pos"], render.RANDOM_CAPTION_POSITIONS)
            picked.append((clip["style"], clip["caption_pos"]))
        # All 6 picks must be distinct because 3 styles * 5 positions = 15 combos
        self.assertEqual(len(set(picked)), 6)

        # Disabled randomization keeps exact chosen style and placement
        fixed = {}
        jobs.apply_caption_appearance(fixed, {**jobs.DEFAULTS, "captions": True, "random_captions": False,
                                              "style": "hype", "caption_pos": "top"}, set())
        self.assertEqual((fixed["style"], fixed["caption_pos"]), ("hype", "top"))

        # Live session inherits random_captions cleanly
        with ctx.as_user(auth.local_user().id):
            cr = creators.create({"name": "LiveRand", "random_captions": True})
            ljob = jobs.create({"type": "live", "url": "https://twitch.tv/test", "name": "Stream"},
                               {"random_captions": True}, enqueue=False, creator=cr["id"], kind="live")
            sess = live.Session(ljob, cr)
            with patch.object(jobs, "submit_live"), patch.object(jobs, "save"):
                sess._add_clip({"start": 0.0, "end": 12.0, "score": 90, "hook": "WOW", "title": "T",
                                "description": "", "hashtags": [], "highlight_words": [], "reason": "r"})
            added = sess.job["clips"][0]
            self.assertIn(added["style"], render.STYLES)
            self.assertIn(added["caption_pos"], render.RANDOM_CAPTION_POSITIONS)

    def test_3_resolve_caption_y_placement_and_ui_button(self):
        # Hook box at y=300: top/upper/center/lower/bottom stay safely below hook box and above bottom HUD
        hook_y = 300
        ys = [render.resolve_caption_y(hook_y, 1380, pos) for pos in render.RANDOM_CAPTION_POSITIONS]
        self.assertTrue(all(y >= hook_y + 210 and y <= 1660 for y in ys), f"Unsafe Y coords: {ys}")
        self.assertEqual(ys, sorted(ys))

        # Check render_clip honors caption_pos in emitted .ass coordinates via mocked _render_in
        captured = {}
        def fake_render_in(work, src, out_dir, name, start, end, layout, fg_h, ass, **kw):
            captured["ass"] = ass
            return {"file": f"{name}.mp4", "cover": f"{name}.jpg", "layout": layout}

        with patch.object(render, "_render_in", side_effect=fake_render_in):
            render.render_clip(
                self.src, self.work / "out", "pos_top",
                {"start": 0.0, "end": 1.5, "layout": "crop", "style": "clean", "caption_pos": "top",
                 "captions": True, "hook": "HOOK"},
                [{"w": "Hello", "s": 0.1, "e": 0.6}], 640, 360,
            )
        m = re.search(r",Cap,,0,0,0,,\{\\an5\\pos\(\d+,(\d+)\)", captured["ass"])
        self.assertIsNotNone(m)
        self.assertLess(int(m.group(1)), 700)

        # UI contains toggle buttons & clip options wire random_captions + caption_pos
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="o_rand_cap_btn"', html)
        self.assertIn('data-act="randcap"', html)
        self.assertIn('id="o_caption_pos"', html)
        self.assertIn('id="s_rand_cap_btn"', html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
