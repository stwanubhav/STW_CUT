"""Tests for the India Standard Time (IST) clock and scheduled shorts uploading."""
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

os.environ["PEAKCUT_DATA"] = tempfile.mkdtemp(prefix="pc-ist-")
os.environ.update(
    DATABASE_URL="",
    PEAKCUT_ACCOUNTS="1",
    PEAKCUT_PUBLIC_URL="http://127.0.0.1:8765",
    PEAKCUT_VERIFY_EMAIL="0",
    PEAKCUT_AI_KEY="",
    PEAKCUT_AI_MODELS="",
)
sys.path.insert(0, ".")

from fastapi.testclient import TestClient
from studio import accounts, auth, config, ctx, db, jobs, posting, server

db.init()
fails = []


def check(n, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + n + ("" if ok else f"   got {got!r}"))
    if not ok:
        fails.append(n)


# Setup test user and client
u, _ = auth._create("creator@example.com", "creator", password_hash="x")
cl = TestClient(server.app, base_url="http://127.0.0.1:8765", follow_redirects=False)
cl.cookies.set(auth.COOKIE, auth.start_session(u.id))
ORIGIN = {"Origin": "http://127.0.0.1:8765"}

# Connect a test YouTube Shorts account
with ctx.as_user(u.id):
    acc = {
        "id": "yt_test_channel",
        "platform": "youtube",
        "name": "Test YT Shorts Channel",
        "added": time.time(),
        "refresh_token": "fake-refresh",
        "access_token": "fake-access",
        "expires": time.time() + 3600,
    }
    accounts._put(acc)
    saved_acc = accounts.get("yt_test_channel")
    check("YouTube account saved", saved_acc is not None, True)

# Create a mock job with a rendered clip
with ctx.as_user(u.id):
    j = jobs.create(
        {"type": "file", "path": "mock.mp4", "name": "mock.mp4"},
        {"captions": True},
        enqueue=False,
    )
    c = {"id": "clip_1", "status": "done", "file": "clip_1.mp4", "cover": "c1.jpg", "version": 1, "title": "Test Short"}
    j["clips"].append(c)
    jobs.save(j)
    check("Clip is done", jobs.get(j["id"])["clips"][0]["status"], "done")

# 1. Test scheduling a short with explicit future IST timestamp
future_ts = time.time() + 3600  # 1 hour from now
r = cl.post(
    "/api/posts",
    json={"job": j["id"], "clip": c["id"], "accounts": ["yt_test_channel"], "schedule_at": future_ts},
    headers=ORIGIN,
)
check("Schedule short via API succeeds", r.status_code, 200)
check("Post was queued", r.json().get("queued"), 1)

with ctx.as_user(u.id):
    my_posts = posting._mine()
    post = next((p for p in my_posts if p["clip"] == c["id"]), None)
    check("Post is in scheduled status", post and post["status"], "scheduled")
    check("Post has exact due_at timestamp", abs(post["due_at"] - future_ts) < 0.1, True)

# 2. Test past schedule time rejection
past_ts = time.time() - 3600
r_past = cl.post(
    "/api/posts",
    json={"job": j["id"], "clip": "new_clip", "accounts": ["yt_test_channel"], "schedule_at": past_ts},
    headers=ORIGIN,
)
# Clip doesn't exist, but test validation logic on valid clip:
with ctx.as_user(u.id):
    c2 = {"id": "clip_2", "status": "done", "file": "clip_2.mp4", "cover": "c2.jpg", "version": 1}
    j2 = jobs.get(j["id"])
    j2["clips"].append(c2)
    jobs.save(j2)

r_past = cl.post(
    "/api/posts",
    json={"job": j["id"], "clip": "clip_2", "accounts": ["yt_test_channel"], "schedule_at": past_ts},
    headers=ORIGIN,
)
check("Past schedule time is rejected with 400", r_past.status_code, 400)

# 3. Test scheduling with ISO string in IST (+05:30)
future_ist = datetime.now(timezone(timedelta(hours=5, minutes=30))) + timedelta(hours=2)
iso_str = future_ist.isoformat()
r_iso = cl.post(
    "/api/posts",
    json={"job": j["id"], "clip": "clip_2", "accounts": ["yt_test_channel"], "schedule_at": iso_str},
    headers=ORIGIN,
)
check("Schedule with IST ISO string succeeds", r_iso.status_code, 200)
with ctx.as_user(u.id):
    post2 = next((p for p in posting._mine() if p["clip"] == "clip_2"), None)
    check("ISO string properly parsed to unix timestamp", abs(post2["due_at"] - future_ist.timestamp()) < 1.0, True)

# 4. Test rescheduling
new_ts = time.time() + 7200
r_resched = cl.post(
    f"/api/posts/{post['id']}/reschedule",
    json={"schedule_at": new_ts},
    headers=ORIGIN,
)
check("Reschedule endpoint succeeds", r_resched.status_code, 200)
with ctx.as_user(u.id):
    post_updated = next((p for p in posting._mine() if p["id"] == post["id"]), None)
    check("Rescheduled due_at updated", abs(post_updated["due_at"] - new_ts) < 0.1, True)

# 5. Test cancelling scheduled short
r_cancel = cl.post(f"/api/posts/{post['id']}/cancel", headers=ORIGIN)
check("Cancel scheduled short succeeds", r_cancel.status_code, 200)
with ctx.as_user(u.id):
    post_cancelled = next((p for p in posting._mine() if p["id"] == post["id"]), None)
    check("Post status is cancelled", post_cancelled["status"], "cancelled")

# 6. Test that web/index.html includes IST clock header and scheduling controls
web_html = (config.ROOT / "web" / "index.html").read_text(encoding="utf-8")
check("web/index.html contains IST clock element in header", 'id="istClock"' in web_html, True)
check("web/index.html contains India Standard Time · IST text", "India Standard Time · IST" in web_html, True)
check("web/index.html contains UTC+5:30", "UTC+5:30" in web_html, True)
check("web/index.html contains Asia/Kolkata timezone ticker", "Asia/Kolkata" in web_html, True)
check("web/index.html contains postschedule action", 'data-act="postschedule"' in web_html, True)
check("web/index.html contains preschedule action", 'data-act="preschedule"' in web_html, True)
check("web/index.html contains schedDate and schedTime inputs", 'id="schedDate"' in web_html and 'id="schedTime"' in web_html, True)

print(f"\n{len(fails)} failures, {20 - len(fails)} passed.")
sys.exit(1 if fails else 0)
