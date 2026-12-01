"""Montage Edit Mode tests: DSP beat/energy analysis, hash invalidation, separation preview, planning, rendering & reuse."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["PEAKCUT_DATA"] = tempfile.mkdtemp(prefix="pc-montage-")
os.environ.update(
    DATABASE_URL="",
    PEAKCUT_ACCOUNTS="1",
    PEAKCUT_PUBLIC_URL="http://127.0.0.1:8765",
    PEAKCUT_VERIFY_EMAIL="0",
    PEAKCUT_AI_KEY="",
    PEAKCUT_AI_MODELS="",
)

from studio import auth, ctx, db, montage, render, server  # noqa: E402

db.init()


def _make_beat_wav(path: Path, dur: float = 20.0, bpm: float = 120.0, sr: int = 48000, with_dialogue: bool = False):
    """Synthesize clean stereo rhythmic track with dynamic quiet/loud contrast and strong accents."""
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    # Stereo synth pad (panned gently so Side channel is present)
    L = 0.08 * np.sin(2 * np.pi * 220.0 * t) + 0.05 * np.sin(2 * np.pi * 330.0 * t + 0.4)
    R = 0.08 * np.sin(2 * np.pi * 220.0 * t + 0.6) + 0.05 * np.sin(2 * np.pi * 440.0 * t)
    step = 60.0 / bpm
    for bi, bt in enumerate(np.arange(0.5, dur - 0.5, step)):
        i0 = int(bt * sr)
        n = min(int(0.18 * sr), len(t) - i0)
        if n <= 0:
            continue
        env = np.exp(-np.arange(n, dtype=np.float32) / (0.045 * sr))
        amp = 0.65 if (bi % 4 == 0) else 0.30
        # Quieter middle bridge between 6s and 9s
        if 6.0 <= bt <= 9.0:
            amp *= 0.25
        kick = amp * env * np.sin(2 * np.pi * (95.0 - 40.0 * (np.arange(n) / n)) * (np.arange(n) / sr))
        L[i0: i0 + n] += kick
        R[i0: i0 + n] += kick * 0.92
    if with_dialogue:
        # Centered mono speech-like bursts around 1kHz
        for st in (2.0, 10.0, 14.0):
            i0 = int(st * sr)
            n = min(int(1.2 * sr), len(t) - i0)
            speech = 0.35 * np.sin(2 * np.pi * 950.0 * np.arange(n) / sr)
            L[i0: i0 + n] += speech
            R[i0: i0 + n] += speech
    stereo = np.clip(np.stack([L, R], axis=1), -0.95, 0.95)
    sf.write(str(path), stereo, sr, subtype="PCM_16")


def _make_sample_video(path: Path, dur: float = 36.0):
    """Create 36s 1280x720 MP4 with audio so real ffmpeg montage rendering can be tested end-to-end."""
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=30:duration={dur}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", str(path),
    ]
    subprocess.run(cmd, check=True)


class MontageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uid = f"u_{uuid.uuid4().hex[:10]}"
        cls.user, _ = auth._create(f"{cls.uid}@example.com", "Montage Tester", password_hash="x")
        cls.uid = cls.user.id
        cls.client = TestClient(server.app, base_url="http://127.0.0.1:8765", follow_redirects=False)
        cls.client.cookies.set(auth.COOKIE, auth.start_session(cls.uid))
        cls.origin = {"Origin": "http://127.0.0.1:8765"}

    @classmethod
    def tearDownClass(cls):
        db.engine.dispose()
        shutil.rmtree(os.environ["PEAKCUT_DATA"], ignore_errors=True)

    def test_1_audio_analysis_and_hash_invalidation(self):
        tmp = Path(tempfile.mkdtemp(prefix="mt_an_"))
        try:
            w1 = tmp / "tune1.wav"
            w2 = tmp / "tune2.wav"
            _make_beat_wav(w1, dur=20.0, bpm=120.0)
            _make_beat_wav(w2, dur=18.0, bpm=136.0)
            with ctx.as_user(self.uid):
                shutil.copyfile(w1, montage.tune_path())
                an1 = montage.ensure_analysis()
                self.assertIsNotNone(an1)
                self.assertAlmostEqual(an1["duration"], 20.0, delta=0.1)
                self.assertTrue(80.0 <= an1["bpm"] <= 160.0)
                self.assertGreaterEqual(len(an1["beat_times"]), 15)
                self.assertGreaterEqual(len(an1["strong_accents"]), 2)
                self.assertTrue(len(an1["energy_rises"]) + len(an1["energy_falls"]) >= 1)
                self.assertGreaterEqual(len(an1["quieter_sections"]), 1)
                # Replacing tune file changes sha256 and automatically triggers fresh analysis
                shutil.copyfile(w2, montage.tune_path())
                an2 = montage.ensure_analysis()
                self.assertNotEqual(an1["audio_sha256"], an2["audio_sha256"])
                self.assertAlmostEqual(an2["duration"], 18.0, delta=0.1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_2_upload_mp4_separation_preview_and_reuse(self):
        tmp = Path(tempfile.mkdtemp(prefix="mt_up_"))
        try:
            mixed = tmp / "ref_mix.mp4"
            mix_wav = tmp / "mix.wav"
            _make_beat_wav(mix_wav, dur=16.0, bpm=120.0, with_dialogue=True)
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=black:s=320x240:r=24:d=16",
                "-i", str(mix_wav), "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "aac", "-shortest", str(mixed),
            ], check=True)

            with mixed.open("rb") as f:
                r = self.client.post("/api/montage/setup/upload",
                                     files={"file": ("reference.mp4", f, "video/mp4")},
                                     data={"kind": "mp4"}, headers=self.origin)
            self.assertEqual(r.status_code, 200)
            st = r.json()
            self.assertTrue(st["candidate"]["ready"])
            self.assertTrue(st["candidate"]["separated"])
            # Preview endpoints available before saving as default tune
            for k in ("candidate_raw", "candidate_music", "candidate_vocals"):
                ar = self.client.get(f"/api/montage/audio?kind={k}")
                self.assertEqual(ar.status_code, 200)
                self.assertGreater(len(ar.content), 1000)

            rs = self.client.post("/api/montage/setup/save", json={"use": "music"}, headers=self.origin)
            self.assertEqual(rs.status_code, 200)
            self.assertTrue(rs.json()["ready"])
            self.assertTrue(rs.json()["source"]["separated"])

            # Verify reuse: calling ensure_tune_for_job does NOT call setup_from_youtube again
            called = []
            orig_yt = montage.setup_from_youtube
            montage.setup_from_youtube = lambda *a, **k: called.append(1) or orig_yt(*a, **k)
            try:
                with ctx.as_user(self.uid):
                    tw, an = montage.ensure_tune_for_job()
                self.assertTrue(tw.is_file())
                self.assertEqual(called, [])
            finally:
                montage.setup_from_youtube = orig_yt
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_3_planner_beat_mapping_and_render(self):
        tmp = Path(tempfile.mkdtemp(prefix="mt_rnd_"))
        try:
            clean = tmp / "clean_tune.wav"
            _make_beat_wav(clean, dur=75.0, bpm=120.0)
            with clean.open("rb") as f:
                ru = self.client.post("/api/montage/setup/upload",
                                      files={"file": ("clean_tune.wav", f, "audio/wav")},
                                      data={"kind": "clean"}, headers=self.origin)
            self.assertEqual(ru.status_code, 200)
            an = self.client.get("/api/montage/analysis.json").json()

            vid = tmp / "long_src.mp4"
            _make_sample_video(vid, dur=36.0)
            words = [{"w": f"word{i}", "s": round(0.5 + i * 0.9, 2), "e": round(0.85 + i * 0.9, 2)} for i in range(38)]
            db_curve = np.full(36, -24.0, dtype=np.float32)
            for p in (5, 16, 28):
                db_curve[p] = -6.0

            plan, _ = montage.plan_montage(words, db_curve, 36.0, "Match VOD", "Tester", {"max_clips": 3}, an)
            self.assertTrue(2 <= len(plan["shots"]) <= 4)
            self.assertLessEqual(plan["total_duration"], 60.0)
            self.assertEqual(plan["music_gain"], 0.30)
            self.assertIn("music_start_seconds", plan)
            m0 = plan["music_start_seconds"]
            for cue in plan["cues"]:
                self.assertAlmostEqual(cue["output_beat_seconds"], round(cue["track_beat_seconds"] - m0, 3), places=3)

            m_words = montage.retime_words_for_montage(words, plan["shots"])
            self.assertGreater(len(m_words), 0)

            out_dir = tmp / "out"
            clip_meta = {"id": "clip01", "hook": "TEST MONTAGE", "title": "Test", "description": "D",
                         "style": "bounce", "layout": "blur", "captions": True, "highlight_words": ["word2"]}
            res = render.render_montage(
                [{"path": vid, "start": sh["src_start"], "end": sh["src_end"]} for sh in plan["shots"]],
                montage.tune_path(self.uid), m0, plan["total_duration"], out_dir, "clip01",
                clip_meta, m_words, 1280, 720, music_gain=0.30,
            )
            mp4 = out_dir / res["file"]
            self.assertTrue(mp4.is_file())
            self.assertTrue((out_dir / "clip01.ass").is_file())
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(mp4)
            ], text=True))
            v = next(s for s in probe["streams"] if s["codec_type"] == "video")
            self.assertEqual((int(v["width"]), int(v["height"])), (1080, 1920))
            self.assertLessEqual(float(probe["format"]["duration"]), 60.1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_4_montage_zero_speech_peak_fallback(self):
        tmp = Path(tempfile.mkdtemp(prefix="mt_nospeech_"))
        try:
            tune = tmp / "t.wav"
            _make_beat_wav(tune, dur=45.0, bpm=120.0)
            an = montage.analyze_audio(tune)
            db_curve = np.full(120, -28.0, dtype=np.float32)
            for p in (15, 55, 95):
                db_curve[p] = -5.0
            cands = montage.loudness_candidates(db_curve, 120.0, n=4, win_sec=16.0)
            self.assertGreaterEqual(len(cands), 2)
            plan, _ = montage.plan_montage([], db_curve, 120.0, "Action Scenes", "Movieclips", {"max_clips": 3}, an)
            self.assertTrue(2 <= len(plan["shots"]) <= 4)
            self.assertLessEqual(plan["total_duration"], 60.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_5_montage_always_uses_ai_even_without_words(self):
        from unittest.mock import patch
        from studio import brain
        tmp = Path(tempfile.mkdtemp(prefix="mt_ai_"))
        try:
            tune = tmp / "t.wav"
            _make_beat_wav(tune, dur=45.0, bpm=120.0)
            an = montage.analyze_audio(tune)
            db_curve = np.full(120, -28.0, dtype=np.float32)
            for p in (14, 52, 92):
                db_curve[p] = -4.0

            seen_prompts = []
            ai_clips = [
                {"start": 8.0, "end": 22.0, "payoff": 14.2, "score": 93, "category": "action",
                 "hook": "IMPOSSIBLE STUNT", "title": "Plane Hang Scene", "description": "Edge of seat clip",
                 "hashtags": ["mission", "stunt"], "reason": "Peak plane takeoff"},
                {"start": 45.0, "end": 60.0, "payoff": 52.0, "score": 91, "category": "climax",
                 "hook": "HALO JUMP", "title": "Lightning Drop", "description": "High energy freefall",
                 "hashtags": ["halo", "action"], "reason": "Freefall lightning payoff"},
                {"start": 84.0, "end": 99.0, "payoff": 92.1, "score": 89, "category": "reveal",
                 "hook": "FINAL ESCAPE", "title": "Cliff Jump", "description": "Motorcycle cliff jump",
                 "hashtags": ["cliff", "edit"], "reason": "Climax stunt"},
            ]

            def fake_ask(prompt, schema=None, purpose="AI call", timeout=None):
                seen_prompts.append((purpose, prompt))
                return ai_clips, "test-ai-model", 150

            with patch.object(brain, "ask_ai", side_effect=fake_ask):
                plan, ai_meta = montage.plan_montage([], db_curve, 120.0, "MI Action", "Paramount", {"max_clips": 3}, an)

            self.assertEqual(len(seen_prompts), 1)
            self.assertEqual(seen_prompts[0][0], "Montage: finding clips")
            self.assertEqual(ai_meta.get("model"), "test-ai-model")
            self.assertEqual(ai_meta.get("tokens"), 150)
            self.assertEqual(len(plan["shots"]), 3)
            self.assertEqual(plan["shots"][0]["hook"], "IMPOSSIBLE STUNT")
            self.assertEqual(plan["shots"][1]["title"], "Lightning Drop")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
