"""Stop clipping button, POST /api/jobs/{jid}/stop, cooperative cancellation, subprocess termination, and permissions."""
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

os.environ["STWCUT_NO_DOTENV"] = "1"
os.environ["STWCUT_DATA"] = tempfile.mkdtemp(prefix="pc-stopjob-")
os.environ.update(DATABASE_URL="", STWCUT_ACCOUNTS="1", STWCUT_ALLOW_ANY_HOST="0", STWCUT_PUBLIC_URL="http://127.0.0.1:8765")
sys.path.insert(0, ".")

from fastapi.testclient import TestClient  # noqa: E402
from studio import auth, config, ctx, db, jobs, media, server  # noqa: E402

db.init()
fails = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra and not ok else ""))
    if not ok:
        fails.append(name)


BASE = "http://127.0.0.1:8765"
ORIGIN = {"Origin": BASE}
c = TestClient(server.app, base_url=BASE, follow_redirects=False)


def login(email):
    u, _ = auth._create(email, email.split("@")[0], password_hash="x")
    auth.mark_verified(u.id)
    tok = auth.start_session(u.id)
    return u, {auth.COOKIE: tok}


try:
    u1, ck1 = login("owner@example.com")
    u2, ck2 = login("other@example.com")

    # 1. Queued job stop: removed from queue, status -> done, stage -> Stopped by you, deletable immediately
    with ctx.as_user(u1.id):
        qjob = jobs.create({"type": "url", "url": "https://www.twitch.tv/videos/1", "name": "Queued vid"}, {}, enqueue=True)
        qid = qjob["id"]
        check("queued job sits in fair queue", qid in jobs._q.ahead(), repr(jobs._q.ahead()))

    r_other = c.post(f"/api/jobs/{qid}/stop", headers=ORIGIN, cookies=ck2)
    check("another user gets 404 stopping someone else's job", r_other.status_code == 404, r_other.status_code)

    r_stop = c.post(f"/api/jobs/{qid}/stop", headers=ORIGIN, cookies=ck1)
    check("owner stops queued job cleanly", r_stop.status_code == 200 and r_stop.json().get("ok") is True, r_stop.text)
    with ctx.as_user(u1.id):
        got = jobs.get(qid)
        check("queued job leaves busy state with Stopped by you",
              got["status"] == "done" and got["stage"] == "Stopped by you" and jobs.busy_count() == 0, repr(got))
        check("queued job was pulled from the fair queue", qid not in jobs._q.ahead(), repr(jobs._q.ahead()))

    r_twice = c.post(f"/api/jobs/{qid}/stop", headers=ORIGIN, cookies=ck1)
    check("stopping an already stopped job returns 409", r_twice.status_code == 409, r_twice.status_code)

    r_del = c.delete(f"/api/jobs/{qid}", headers=ORIGIN, cookies=ck1)
    check("stopped job can be deleted immediately", r_del.status_code == 200, r_del.text)

    # 2. Running job keeps done clips, marks unfinished clips stopped, and exits worker cleanly
    with ctx.as_user(u1.id):
        rjob = jobs.create({"type": "file", "path": str(Path(config.DATA_DIR) / "dummy.mp4"), "name": "Running vid"}, {}, enqueue=False)
        rid = rjob["id"]
        rjob["status"] = "running"
        rjob["clips"] = [
            {"id": "clip01", "status": "done", "file": "clip01.mp4", "title": "Done", "start": 0.0, "end": 10.0},
            {"id": "clip02", "status": "queued", "title": "Queued", "start": 10.0, "end": 20.0},
            {"id": "clip03", "status": "rendering", "title": "Rendering", "start": 20.0, "end": 30.0},
        ]
        jobs.save(rjob)

    started_evt = threading.Event()
    finished_evt = threading.Event()

    def slow_run():
        token = ctx._uid.set(u1.id)
        jid_tok = ctx._jid.set(rid)
        try:
            started_evt.set()
            media.run_capture([sys.executable, "-c", "import time; time.sleep(30)"], timeout=60)
        except media.JobStopped:
            pass
        finally:
            ctx._jid.reset(jid_tok)
            ctx._uid.reset(token)
            finished_evt.set()

    t0 = time.time()
    th = threading.Thread(target=slow_run, daemon=True)
    th.start()
    started_evt.wait(timeout=5)
    time.sleep(0.2)

    r_run_stop = c.post(f"/api/jobs/{rid}/stop", headers=ORIGIN, cookies=ck1)
    check("stopping running job returns 200", r_run_stop.status_code == 200, r_run_stop.text)
    check("active subprocess terminated promptly on stop", finished_evt.wait(timeout=5) and (time.time() - t0) < 5.0)
    with ctx.as_user(u1.id):
        rj = jobs.get(rid)
        statuses = {x["id"]: x["status"] for x in rj["clips"]}
        check("done clip kept, queued & rendering clips stopped",
              statuses == {"clip01": "done", "clip02": "error", "clip03": "error"} and rj["stage"] == "Stopped by you",
              repr(statuses))
        # Calling _set after stop must not revert stage or status
        jobs._set(rj, status="running", stage="Late stage")
        check("_set ignores updates after stop", rj["status"] == "done" and rj["stage"] == "Stopped by you", repr(rj))
        # Requesting a re-make on the kept clip clears stop state
        with patch.object(jobs._q, "put"):
            jobs.request_render(rid, "clip01", {"captions": False})
        check("re-making a kept clip clears stop flag", not jobs.is_stopped(rid))

    # 3. UI markup & handler verification
    html = (Path(config.ROOT) / "web" / "index.html").read_text(encoding="utf-8")
    check("web UI renders Stop button during busy state", 'data-act="stopjob"' in html and ">${ic(\"stop\")}Stop<" in html)
    check("web UI handles stopjob action", 'a === "stopjob"' in html and "/api/jobs/${d.j}/stop" in html)

finally:
    db.engine.dispose()
    shutil.rmtree(os.environ["STWCUT_DATA"], ignore_errors=True)

print("ALL PASSED" if not fails else f"{len(fails)} failed")
sys.exit(1 if fails else 0)
