"""Clipping modes: viral, exam/study, and motivational must stay strictly on the selected task."""
import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np

os.environ["STWCUT_DATA"] = tempfile.mkdtemp(prefix="pc-modes-")
os.environ.update(
    DATABASE_URL="",
    STWCUT_ACCOUNTS="1",
    STWCUT_PUBLIC_URL="http://127.0.0.1:8765",
    STWCUT_VERIFY_EMAIL="0",
    STWCUT_AI_KEY="",
    STWCUT_AI_MODELS="",
)
sys.path.insert(0, ".")

from fastapi.testclient import TestClient  # noqa: E402
from studio import auth, brain, config, creators, ctx, db, hashtags, jobs, live, server  # noqa: E402

db.init()
fails = []


def check(name, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   got {got!r}"))
    if not ok:
        fails.append(name)


# 1. Option validation and creator inheritance
check("clean_options keeps viral", jobs.clean_options({"mode": "viral"}), {"mode": "viral"})
check("clean_options keeps exam", jobs.clean_options({"mode": "exam"}), {"mode": "exam"})
check("clean_options keeps motivational", jobs.clean_options({"mode": "motivational"}), {"mode": "motivational"})
check("clean_options normalizes unknown mode to viral", jobs.clean_options({"mode": "random"}), {"mode": "viral"})

u, _ = auth._create("modes@example.com", "Modes User", password_hash="x")
with ctx.as_user(u.id):
    c_exam = creators.create({"name": "Physics Class", "mode": "exam", "game": "GTA 6", "must_clip_min": 15, "min_score": 70})
    check("creator saves exam mode", c_exam["mode"], "exam")
    j_inherited = jobs.create({"type": "file", "path": "", "name": "lecture.mp4"}, {}, enqueue=False, creator=c_exam["id"])
    check("job inherits creator mode", j_inherited["options"]["mode"], "exam")
    j_override = jobs.create({"type": "file", "path": "", "name": "pep.mp4"}, {"mode": "motivational"}, enqueue=False, creator=c_exam["id"])
    check("job can override creator mode", j_override["options"]["mode"], "motivational")

# 2. Prompt isolation and strict task boundaries in brain.find_clips
words = [{"w": f"word{i}." if i % 5 == 4 else f"word{i}", "s": i * 0.5, "e": i * 0.5 + 0.4} for i in range(40)]
db_arr = np.zeros(25, dtype=np.float32)

seen_prompts = []


def fake_ask(prompt, schema=None, purpose="", timeout=None):
    seen_prompts.append(prompt)
    return ([{"start": 1.0, "end": 18.0, "score": 88, "category": "solution",
              "hook": "SOLVE QUADRATIC", "title": "Quadratic trick", "description": "Full solution",
              "hashtags": ["math", "exam"], "highlight_words": ["word2"], "reason": "Complete solved question"}],
            "fake-model", 100)


with patch.object(brain, "ask_ai", side_effect=fake_ask):
    clips_exam, _ = brain.find_clips(words, db_arr, 20.0, title="GTA 6 Math Class", max_clips=3, min_len=10, max_len=30,
                                     game="GTA 6", mode="exam")
check("exam prompt was sent", len(seen_prompts), 1)
check("exam prompt instructs exam/question task only",
      "educational clip editor" in seen_prompts[0] and "ONLY pick exam questions with full solutions" in seen_prompts[0])
check("exam prompt excludes viral gaming rules even if game is set",
      "This stream is Grand Theft Auto VI" not in seen_prompts[0] and "funny moments, fails, clutch plays" not in seen_prompts[0])
check("exam clip keeps exam category and excludes game hashtags",
      clips_exam and clips_exam[0]["category"] == "solution" and "GTA6" not in clips_exam[0]["hashtags"])

seen_prompts.clear()


def fake_ask_mot(prompt, schema=None, purpose="", timeout=None):
    seen_prompts.append(prompt)
    return ([{"start": 1.0, "end": 18.0, "score": 91, "category": "discipline",
              "hook": "KEEP GOING", "title": "Stay disciplined", "description": "Mindset advice",
              "hashtags": ["mindset"], "highlight_words": ["word3"], "reason": "Strong motivational lesson"}],
            "fake-model", 100)


with patch.object(brain, "ask_ai", side_effect=fake_ask_mot):
    clips_mot, _ = brain.find_clips(words, db_arr, 20.0, title="Morning Stream", max_clips=3, min_len=10, max_len=30,
                                    game="GTA 6", mode="motivational")
check("motivational prompt instructs motivational task only",
      "motivational short-form videos" in seen_prompts[0] and "ONLY pick genuinely motivational" in seen_prompts[0])
check("motivational prompt excludes gaming and exam rules",
      "This stream is Grand Theft Auto VI" not in seen_prompts[0] and "exam question" not in seen_prompts[0])
check("motivational clip keeps motivational category and excludes game tags",
      clips_mot and clips_mot[0]["category"] == "discipline" and "GTA6" not in clips_mot[0]["hashtags"])

# Cross-mode category check: a gaming category like 'rage' is rejected to 'other' in exam mode
with patch.object(brain, "ask_ai", return_value=([{"start": 1.0, "end": 18.0, "score": 85, "category": "rage",
                                                   "hook": "H", "title": "T", "description": "D", "hashtags": [], "reason": "R"}],
                                                  "fake-model", 10)):
    c_cross, _ = brain.find_clips(words, db_arr, 20.0, min_len=10, max_len=30, mode="exam")
check("invalid category for exam mode becomes 'other'", c_cross[0]["category"], "other")

# 3. No loudness fallback in exam or motivational mode when AI fails
with patch.object(brain, "ask_ai", side_effect=RuntimeError("AI down")):
    c_no_ai_exam, info_exam = brain.find_clips(words, db_arr, 20.0, min_len=10, max_len=30, mode="exam", log=lambda m: None)
    c_no_ai_mot, info_mot = brain.find_clips(words, db_arr, 20.0, min_len=10, max_len=30, mode="motivational", log=lambda m: None)
    c_no_ai_viral, info_viral = brain.find_clips(words, db_arr, 20.0, min_len=10, max_len=15, mode="viral", log=lambda m: None)
check("exam mode returns no random loudness clips when AI unavailable",
      len(c_no_ai_exam) == 0 and "Exam & Study" in info_exam["note"])
check("motivational mode returns no random loudness clips when AI unavailable",
      len(c_no_ai_mot) == 0 and "Motivational" in info_mot["note"])
check("viral mode still uses loudness fallback when AI unavailable",
      len(c_no_ai_viral) >= 1 and "loudness" in info_viral["note"])

# 4. Live session _ai_check respects selected mode (no shouting reaction gate for exam/motivational, no forced must-pick)
with ctx.as_user(u.id):
    live_job = jobs.create({"type": "live", "url": "https://www.youtube.com/@teacher/live", "name": "Live Class"},
                           {}, enqueue=False, creator=c_exam["id"], kind="live")
    sess = live.Session(live_job, c_exam)
    sess.words = words
    sess.t_done = 20.0
    sess.db = [-20.0] * 25
    sess.started_at = 0.0  # would trigger must=True in viral mode

    with patch.object(brain, "judge_transcript", return_value=([
        {"start": 1.0, "end": 18.0, "score": 82, "category": "topic", "hook": "OHM LAW",
         "title": "Ohm's Law", "description": "Explained", "hashtags": ["physics"], "highlight_words": [], "reason": "Core concept"}
    ], 50)) as jt, patch.object(brain, "judge_signals", side_effect=AssertionError("should not call reaction judge in exam mode")), \
         patch.object(sess, "_add_clip") as add_clip:
        sess._ai_check(window=(0.0, 20.0), why="periodic")
        check("live exam check calls judge_transcript with mode='exam', must=False, game=None",
              jt.call_args.kwargs["mode"] == "exam" and jt.call_args.kwargs["must"] is False and jt.call_args.kwargs["game"] is None)
        check("live exam check clips directly without requiring shouting reaction", add_clip.call_count, 1)

    c_mot = creators.create({"name": "Motivator", "mode": "motivational", "min_score": 70})
    live_mot = jobs.create({"type": "live", "url": "https://www.youtube.com/@mot/live", "name": "Talk Live"},
                           {}, enqueue=False, creator=c_mot["id"], kind="live")
    sess_mot = live.Session(live_mot, c_mot)
    sess_mot.words = words
    sess_mot.t_done = 20.0
    sess_mot.db = [-20.0] * 25
    with patch.object(brain, "judge_transcript", return_value=([], 30)) as jt_m, \
         patch.object(brain, "judge_signals") as js_m, \
         patch.object(sess_mot, "_add_clip") as add_m:
        sess_mot._ai_check(window=(0.0, 20.0), why="periodic")
        check("live motivational check uses motivational mode and clips nothing if nothing matches",
              jt_m.call_args.kwargs["mode"] == "motivational" and not js_m.called and add_m.call_count == 0)

# 5. API status and creator/job round-trip
cl = TestClient(server.app, base_url="http://127.0.0.1:8765", follow_redirects=False)
cl.cookies.set(auth.COOKIE, auth.start_session(u.id))
ORIGIN = {"Origin": "http://127.0.0.1:8765"}

st = cl.get("/api/status").json()
check("status exposes viral, exam, motivational, montage modes",
      set((st.get("modes") or {}).keys()), {"viral", "exam", "motivational", "montage"})
check("status exposes clip_defaults", st.get("clip_defaults"),
      {"mode": "viral", "style": "bounce", "caption_pos": "auto", "random_captions": False, "color_grade": False})

r_set = cl.put("/api/settings", json={"mode": "exam", "style": "hype"}, headers=ORIGIN)
check("PUT /api/settings saves default mode and style",
      r_set.status_code == 200 and r_set.json().get("mode") == "exam" and r_set.json().get("style") == "hype")
with ctx.as_user(u.id):
    j_def = jobs.create({"type": "file", "path": "", "name": "auto.mp4"}, {}, enqueue=False)
    check("job without creator inherits saved settings mode and style",
          j_def["options"]["mode"] == "exam" and j_def["options"]["style"] == "hype")
cl.put("/api/settings", json={"mode": "viral", "style": "bounce"}, headers=ORIGIN)

r_cr = cl.put(f"/api/creators/{c_exam['id']}", json={"mode": "motivational"}, headers=ORIGIN)
check("PUT creator updates clipping mode", r_cr.status_code == 200 and r_cr.json().get("mode") == "motivational")

r_job = cl.post("/api/jobs", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                                     "options": {"mode": "exam"}}, headers=ORIGIN)
check("POST /api/jobs saves chosen mode", r_job.status_code == 200 and r_job.json()["options"]["mode"] == "exam")

# 6. Hashtags cover exam & motivational categories
check("hashtags maps exam & motivational categories",
      "examquestions" in hashtags.make("x", category="question")
      and "motivation" in hashtags.make("x", category="advice"))

print("ALL PASSED" if not fails else f"{len(fails)} FAILED")
import shutil  # noqa: E402
db.engine.dispose()
shutil.rmtree(os.environ["STWCUT_DATA"], ignore_errors=True)
sys.exit(1 if fails else 0)
