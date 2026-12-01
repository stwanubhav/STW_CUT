"""Tests for the cookies.txt support for YouTube downloads."""
import io
import json
import os
import sys
import tempfile

os.environ["PEAKCUT_DATA"] = tempfile.mkdtemp(prefix="pc-cookies-")
os.environ.update(
    DATABASE_URL="",
    PEAKCUT_ACCOUNTS="1",
    PEAKCUT_PUBLIC_URL="http://127.0.0.1:8765",
    PEAKCUT_VERIFY_EMAIL="0",
    PEAKCUT_AI_KEY="",
    PEAKCUT_AI_MODELS="",
)
sys.path.insert(0, ".")

from pathlib import Path
from fastapi.testclient import TestClient
from studio import auth, config, db, media, server

db.init()
fails = []


def check(n, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + n + ("" if ok else f"   got {got!r}"))
    if not ok:
        fails.append(n)


# Setup admin user
admin_u, _ = auth._create("admin@example.com", "admin", password_hash="x")
with db.engine.begin() as c:
    c.execute(db.users.update().where(db.users.c.id == admin_u.id).values(is_admin=True))

cl = TestClient(server.app, base_url="http://127.0.0.1:8765", follow_redirects=False)
cl.cookies.set(auth.COOKIE, auth.start_session(admin_u.id))
ORIGIN = {"Origin": "http://127.0.0.1:8765"}

# Clean any existing cookies
for name in ("cookies.txt", "youtube_cookies.txt"):
    for base in (config.DATA_DIR, config.ROOT):
        (base / name).unlink(missing_ok=True)

# 1. Test initially no cookies file
check("Initially no cookies file", media.cookies_file(), None)
st = cl.get("/api/youtube/cookies").json()
check("GET /api/youtube/cookies shows inactive", st.get("configured"), False)

# 2. Test saving cookies via JSON
sample_cookies = """# Netscape HTTP Cookie File
.youtube.com\tTRUE\t/\tTRUE\t1799999999\tSID\tsample_sid_value
.youtube.com\tTRUE\t/\tTRUE\t1799999999\tHSID\tsample_hsid_value
.youtube.com\tTRUE\t/\tTRUE\t1799999999\tSSID\tsample_ssid_value
"""
r_save = cl.post("/api/youtube/cookies", json={"content": sample_cookies}, headers=ORIGIN)
check("POST /api/youtube/cookies saves cookies", r_save.status_code, 200)

cf = media.cookies_file()
check("media.cookies_file() finds saved cookies.txt", cf is not None, True)
check("cookies.txt exists in DATA_DIR", (config.DATA_DIR / "cookies.txt").is_file(), True)

st2 = cl.get("/api/youtube/cookies").json()
check("GET /api/youtube/cookies shows configured=True", st2.get("configured"), True)
check("Correct cookie count parsed (3 cookies)", st2.get("cookies"), 3)

# 3. Test _ydl includes cookiefile in options
ydl = media._ydl({})
check("yt-dlp has cookiefile option set", ydl.params.get("cookiefile"), str(cf))

# 4. Test uploading via multipart form
new_cookies = """# Netscape HTTP Cookie File
.youtube.com\tTRUE\t/\tTRUE\t1899999999\tLOGIN_INFO\tsample_login
"""
r_upload = cl.post(
    "/api/youtube/cookies",
    files={"file": ("cookies.txt", io.BytesIO(new_cookies.encode("utf-8")), "text/plain")},
    headers=ORIGIN,
)
check("POST /api/youtube/cookies multipart upload succeeds", r_upload.status_code, 200)

st3 = cl.get("/api/youtube/cookies").json()
check("New cookies loaded (1 cookie)", st3.get("cookies"), 1)

# 5. Test empty content rejection
r_empty = cl.post("/api/youtube/cookies", json={"content": "   "}, headers=ORIGIN)
check("Empty cookies rejected with 400", r_empty.status_code, 400)

# 6. Test deleting cookies
r_del = cl.delete("/api/youtube/cookies", headers=ORIGIN)
check("DELETE /api/youtube/cookies succeeds", r_del.status_code, 200)
check("media.cookies_file() returns None after delete", media.cookies_file(), None)

st4 = cl.get("/api/youtube/cookies").json()
check("GET /api/youtube/cookies shows configured=False after delete", st4.get("configured"), False)

# 7. Test web/index.html UI elements
web_html = (config.ROOT / "web" / "index.html").read_text(encoding="utf-8")
check("web/index.html contains cookies.txt section", "YouTube downloads (cookies.txt)" in web_html, True)
check("web/index.html contains cookieFile file input", 'id="cookieFile"' in web_html, True)
check("web/index.html contains pastecookies action", 'data-act="pastecookies"' in web_html, True)
check("web/index.html contains delcookies action", 'data-act="delcookies"' in web_html, True)

print(f"\n{len(fails)} failures, {16 - len(fails)} passed.")
sys.exit(1 if fails else 0)
