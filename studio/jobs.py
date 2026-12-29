"""Job pipeline: get video -> audio -> transcript -> AI picks -> rendered clips. One heavy task at a time."""
import collections
import json
import os
import math
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import brain, config, creators, ctx, facecam, fetch_model, games, hashtags, load, media, montage, quality, render, roman, safe, transcribe, usage

class _FairQueue:
    """Whose video is next. Each person has their own line and the lines take turns, so someone who adds ten
    videos does not make everyone else wait behind all ten. Small tasks (re-making one clip) go first."""

    def __init__(self):
        self.cv = threading.Condition()
        self.quick = collections.deque()
        self.lines = {}                       # user -> their waiting videos, oldest first
        self.turn = collections.deque()       # users with something waiting, in the order they will be served
        self.epoch = 0                        # goes up whenever the line moves
        self._pos = (0.0, {})
        self.running = 0                      # videos being worked on right now
        self.last_start = 0.0
        self.held = False                     # videos are waiting only because the machine is near full

    def _room(self) -> bool:
        """May one more video start? One always may. More only while the machine has room, and a few seconds
        after the last one started, so its weight is already showing in the measurements."""
        if self.running == 0:
            return True
        return self.running < config.JOB_WORKERS and time.time() - self.last_start > 6 and not load.busy()

    def done(self):
        with self.cv:
            self.running = max(0, self.running - 1)
            self.cv.notify_all()

    def put(self, item, user=None):
        with self.cv:
            if user is None:
                self.quick.append(item)
            else:
                if user not in self.lines:
                    self.lines[user] = collections.deque()
                    self.turn.append(user)
                self.lines[user].append(item)
            self.epoch += 1
            self.cv.notify()

    def get(self, quick_only=False):
        with self.cv:
            while True:
                if self.quick:
                    self.epoch += 1
                    return self.quick.popleft()
                if not quick_only and self.turn:
                    if self._room():
                        break
                    if not self.held:
                        self.held = True
                        self.epoch += 1
                elif self.held:
                    self.held = False
                    self.epoch += 1
                self.cv.wait(1.0)             # looked at again every second: the line moves the moment there is room
            self.epoch += 1
            self.held = False
            self.running += 1
            self.last_start = time.time()
            user = self.turn.popleft()
            item = self.lines[user].popleft()
            if self.lines[user]:
                self.turn.append(user)
            else:
                del self.lines[user]
            return item

    def remove(self, jid: str, user: str) -> bool:
        """Remove a queued job before a worker starts it."""
        with self.cv:
            q = self.lines.get(user)
            if not q:
                return False
            kept = collections.deque(item for item in q if not (item[0] == "job" and item[1] == jid))
            if len(kept) == len(q):
                return False
            if kept:
                self.lines[user] = kept
            else:
                del self.lines[user]
                try:
                    self.turn.remove(user)
                except ValueError:
                    pass
            self.epoch += 1
            self._pos = (0.0, {})
            self.cv.notify_all()
            return True

    def ahead(self) -> dict:
        """job id -> how many videos will start before it. Worked out at most once a second."""
        with self.cv:
            if time.time() - self._pos[0] < 1:
                return self._pos[1]
            out, lines, order, n = {}, {u: list(q) for u, q in self.lines.items()}, list(self.turn), 0
            depth = 0
            while order:
                nxt = []
                for u in order:
                    if depth < len(lines[u]):
                        out[lines[u][depth][1]] = n
                        n += 1
                        if depth + 1 < len(lines[u]):
                            nxt.append(u)
                order, depth = nxt, depth + 1
            self._pos = (time.time(), out)
            return out


_q = _FairQueue()
_live_q: "queue.Queue" = queue.Queue()   # live clips never wait behind a long video
_jobs: dict = {}
_by_user: dict = {}                       # user -> {job id: job}: listing one person's videos never scans everyone's
_stopped: set[str] = set()                # video jobs stopped by the user
_lock = threading.RLock()
on_clip_ready: list = []   # callbacks (job, clip), run once when a clip first finishes

DEFAULTS = {"max_clips": 6, "min_len": 15, "max_len": 60, "style": "bounce", "caption_pos": "auto",
            "layout": "blur", "quality": 720, "range_start": None, "range_end": None,
            "captions": True, "random_captions": False, "color_grade": False, "hook_text": "", "description_text": "",
            "lang": "en", "mode": "viral"}   # lang: spoken language; mode: viral | exam | motivational | montage


LIMITS = {"max_clips": (1, 20), "min_len": (5, 120), "max_len": (10, 180), "quality": (360, 1080)}


def clean_options(options) -> dict:
    """Only known settings, each inside its allowed range. Raises ValueError on nonsense."""
    out = {}
    for k, v in (options if isinstance(options, dict) else {}).items():
        if k in ("captions", "random_captions", "color_grade"):
            if not isinstance(v, bool):
                raise ValueError(f"{k.replace('_', ' ').title()} must be on or off.")
            out[k] = v
            continue
        if k in ("hook_text", "description_text"):     # kept even when empty: it clears the creator's own text for this video
            out[k] = creators.clean_hook(v) if k == "hook_text" else creators.clean_description(v)
            continue
        if k not in DEFAULTS or v in ("", None):
            continue
        if k in LIMITS:
            lo, hi = LIMITS[k]
            v = max(lo, min(hi, int(float(v))))
        elif k == "style":
            v = v if v in render.STYLES else DEFAULTS["style"]
        elif k == "caption_pos":
            v = v if v in render.CAPTION_POSITIONS else DEFAULTS["caption_pos"]
        elif k == "layout":
            v = v if v in render.LAYOUTS else DEFAULTS["layout"]
        elif k == "lang":
            v = v if fetch_model.known(v) else DEFAULTS["lang"]
        elif k == "mode":
            v = brain.mode_id(v)
        else:                                    # range_start, range_end: seconds into the video
            v = float(v)
            if not math.isfinite(v) or v < 0:
                raise ValueError("That part of the video isn't valid.")
        out[k] = v
    if out.get("range_end") is not None and out["range_end"] <= out.get("range_start", 0):
        raise ValueError("The end of the chosen part must be after its start.")
    return out


def job_dir(jid) -> Path:
    return Path(_jobs[jid]["dir"])


HIDDEN = ("dir", "user", "source_path", "recover")


def public(job) -> dict:
    """What the browser may see: no server paths, no owner id."""
    out = {k: v for k, v in job.items() if k not in HIDDEN}
    out["source"] = {k: v for k, v in job["source"].items() if k != "path"}
    out["clips"] = [{k: v for k, v in c.items() if k not in ("src", "fixed_words", "fixed_for")} for c in job["clips"]]
    ai = job.get("ai") or {}
    out["ai"] = {"tokens": ai.get("tokens", 0), "note": ai.get("note", ""), "used": bool(ai.get("model"))}   # never the model, never raw errors
    if job.get("status") == "queued":
        n = _q.ahead().get(job["id"])
        if n:
            out["stage"] = (f"High demand right now: {n} video{'s' if n != 1 else ''} ahead of yours" if _q.held else
                            f"Waiting in line: {n} video{'s' if n != 1 else ''} ahead of yours")
        elif n == 0 and _q.held:
            out["stage"] = "High demand right now: yours is next"
    return out


def save(job):
    with _lock:
        if job.get("id") not in _jobs:
            return
        ctx.bump(job.get("user"))
        d = Path(job["dir"])
        for _ in range(5):
            try:
                text = json.dumps(job, indent=1)
                break
            except RuntimeError:  # changed mid-dump by another thread
                time.sleep(0.05)
        else:
            return
        tmp = d / "job.json.tmp"
        tmp.write_text(text, encoding="utf-8")
        _put_in_place(tmp, d / "job.json")


def _put_in_place(tmp: Path, target: Path):
    """Move the freshly written job.json over the old one.

    Windows refuses this ("Access is denied") for a moment whenever anything else has the old file open: a virus
    scanner, the search indexer, or another part of STW Cut reading it. A download saves many times a second, so it
    happens, and it used to stop the whole video. So it is tried again a few times, and if the file is still busy
    it is written in place; as a last resort this save is skipped, because the next one carries the same news."""
    for i in range(8):
        try:
            tmp.replace(target)
            return
        except PermissionError:
            time.sleep(0.05 * (i + 1))
    try:
        target.write_text(tmp.read_text(encoding="utf-8"), encoding="utf-8")
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def _set(job, **kw):
    with _lock:
        if is_stopped(job.get("id")):
            return
        job.update(kw)
    save(job)


def _remap(path, folder: Path):
    """Paths saved before data moved into per-user folders (or on another machine): find the file by name."""
    if path and not Path(path).exists():
        cand = folder / Path(str(path).replace("\\", "/")).name
        if cand.exists():
            return str(cand.resolve())
    return str(Path(path).resolve()) if path else path


def _load_file(f: Path, uid: str):
    try:
        job = json.loads(f.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return
    job.update(dir=str(f.parent), user=uid)
    job.setdefault("kind", "video")
    job.setdefault("creator", None)
    job.setdefault("options", {}).setdefault("captions", True)
    job["options"].setdefault("color_grade", False)
    job["options"].setdefault("random_captions", False)
    job["options"].setdefault("caption_pos", "auto")
    if job.get("source_path"):
        job["source_path"] = _remap(job["source_path"], f.parent)
    if job.get("source", {}).get("path"):
        job["source"]["path"] = _remap(job["source"]["path"], f.parent)
    if job.get("status") in ("queued", "running") and job.get("kind") != "live":
        # Picked up again as soon as the server is back (jobs.start), from the last finished part of the transcript.
        job.update(status="queued", stage="Picking up where it stopped", error=None, resume=True)
    if job.get("status") == "live":
        job.update(status="done", stage="Recording paused by a server update", was_live=True)
    buffered = job.get("kind") == "live" and any((f.parent / "buffer").glob("*.ts"))
    for c in job.get("clips", []):
        c.setdefault("captions", job["options"]["captions"])
        c.setdefault("color_grade", job["options"]["color_grade"])
        c.setdefault("caption_pos", job["options"]["caption_pos"])
        if c.get("src"):
            c["src"] = _remap(c["src"], f.parent / "clips")
        if c.get("status") in ("rendering", "queued"):
            if buffered and not c.get("src"):
                c["status"] = "queued"  # the stream is still on disk: live.recover() finishes these
                job["recover"] = True
            elif job.get("resume"):
                c["status"] = "queued"  # the video is being picked up again: this clip is made then
            elif job.get("kind") != "live" and (f.parent / "words.json").is_file():
                c["status"] = "queued"  # a single clip being re-made: jobs.start() makes it again
                job.setdefault("remake", []).append(c["id"])
            else:
                c.update(status="error", error="Interrupted by a restart. Open it and press Save and re-make.")
    _jobs[job["id"]] = job
    _by_user.setdefault(uid, {})[job["id"]] = job


def load_user(uid: str):
    d = config.USERS_DIR / uid
    for f in list((d / "jobs").glob("*/job.json")) + list((d / "creators").glob("*/*/*/job.json")):
        _load_file(f, uid)


def load_all():
    for d in config.USERS_DIR.iterdir():
        if d.is_dir():
            load_user(d.name)


def all_jobs() -> list:
    """Every user's jobs. Only for background work; never send this to a browser."""
    with _lock:
        return list(_jobs.values())


def list_jobs():
    u = ctx.uid()
    with _lock:
        return sorted((dict(j) for j in _by_user.get(u, {}).values()), key=lambda j: -j["created"])


def get(jid):
    """The job, only if it belongs to whoever this code is running for."""
    job = _jobs.get(jid)
    return job if job and job["user"] == ctx.uid() else None


def busy_count() -> int:
    u = ctx.uid()
    return sum(1 for j in list(_by_user.get(u, {}).values()) if j["kind"] == "video" and j["status"] in ("queued", "running"))


def waiting_total() -> int:
    return sum(1 for j in list(_jobs.values()) if j["kind"] == "video" and j["status"] == "queued")


def queue_epoch() -> int:
    return _q.epoch


def running_now() -> int:
    return _q.running


def create(source: dict, options: dict, enqueue=True, creator=None, kind="video") -> dict:
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:10]
    c = creators.get(creator) if creator else None
    if c:
        d = creators.root(c["id"]) / ("live" if kind == "live" else "videos") / jid
        base = {**DEFAULTS, **{k: c[k] for k in ("max_clips", "min_len", "max_len", "style", "caption_pos", "layout", "captions", "random_captions", "color_grade", "lang", "mode") if k in c},
                "hook_text": creators.clean_hook(c.get("hook_text")),
                "description_text": creators.clean_description(c.get("description_text"))}
    else:
        from . import accounts
        s = accounts.settings()
        d, base, creator = config.user_dir(ctx.uid()) / "jobs" / jid, {**DEFAULTS, "mode": brain.mode_id(s.get("mode")),
                                                                      "style": s.get("style") if s.get("style") in render.STYLES else DEFAULTS["style"],
                                                                      "caption_pos": s.get("caption_pos") if s.get("caption_pos") in render.CAPTION_POSITIONS else DEFAULTS["caption_pos"],
                                                                      "random_captions": bool(s.get("random_captions")),
                                                                      "color_grade": bool(s.get("color_grade"))}, None
    opts = {**base, **clean_options(options)}
    if opts["min_len"] >= opts["max_len"]:
        opts["min_len"] = max(5, opts["max_len"] - 5)
    job = {"id": jid, "user": ctx.uid(), "kind": kind, "creator": creator, "dir": str(d), "created": time.time(), "source": source,
           "options": opts, "status": "queued", "stage": "Waiting", "progress": 0.0,
           "title": source.get("name", ""), "uploader": "", "duration": 0, "clips": [], "error": None, "ai": {}}
    d.mkdir(parents=True)
    with _lock:
        _jobs[jid] = job
        _by_user.setdefault(job["user"], {})[jid] = job
    save(job)
    if enqueue:
        _q.put(("job", jid, None), user=job["user"])
    return job


def enqueue(job):
    save(job)
    _q.put(("job", job["id"], None), user=job["user"])


def submit(fn):
    """Run any heavy task (a render, a cleanup) on the single worker, in order."""
    _q.put(("fn", ctx.bind(fn), None))


def submit_live(fn):
    """Live-stream renders and cleanups: their own worker, so a long video can never hold them up."""
    _live_q.put(ctx.bind(fn))


def _live_worker():
    while True:
        fn = _live_q.get()
        try:
            fn()
        except Exception:  # noqa: BLE001
            traceback.print_exc()


def delete(jid):
    with _lock:
        _stopped.discard(jid)
        job = _jobs.pop(jid, None)
        if job:
            _by_user.get(job["user"], {}).pop(jid, None)
    media.mark_stopped(jid)
    if job:
        ctx.bump(job["user"])
        shutil.rmtree(job["dir"], ignore_errors=True)
    return bool(job)


def is_stopped(jid: str | None = None) -> bool:
    j = jid or ctx.jid()
    if not j:
        return False
    with _lock:
        return j in _stopped or media.is_stopped(j)


def _check_stop(job):
    if is_stopped(job.get("id")):
        raise media.JobStopped("Stopped by you.")


def stop(jid: str) -> bool:
    """Stop a queued or running video job. Finished clips stay done; unfinished ones are marked stopped."""
    with _lock:
        job = _jobs.get(jid)
        if not job or job.get("kind") != "video" or job.get("status") not in ("queued", "running"):
            return False
        _stopped.add(jid)
        job.pop("resume", None)
        for c in job.get("clips", []):
            if c.get("status") in ("queued", "rendering"):
                c.update(status="error", error="Stopped by you.")
        job.update(status="done", stage="Stopped by you", error=None)
        uid = job["user"]
        creator = job.get("creator")
        title = job.get("title") or (job.get("source") or {}).get("name") or jid
    _q.remove(jid, uid)
    media.mark_stopped(jid)
    save(job)
    creators.log(creator, f"Video stopped by you: {title}")
    return True


def request_render(jid, cid, changes: dict):
    with _lock:
        _stopped.discard(jid)
    media.clear_stopped(jid)
    job = _jobs[jid]
    clip = next(c for c in job["clips"] if c["id"] == cid)
    new = dict(clip)
    if "captions" in changes:
        new.update(clean_options({"captions": changes["captions"]}))
    if "color_grade" in changes:
        new.update(clean_options({"color_grade": changes["color_grade"]}))
    for k in ("start", "end"):
        if k in changes:
            new[k] = round(float(changes[k]), 2)
    if "src_offset" in clip:  # live clip: can only move inside the saved piece of stream
        new["start"] = max(new["start"], clip["src_offset"])
        new["end"] = min(new["end"], clip["src_end"])
    if not (math.isfinite(new["start"]) and math.isfinite(new["end"])) or new["start"] < 0:
        raise ValueError("Those times aren't valid.")
    if not 3 <= new["end"] - new["start"] <= 180:
        raise ValueError("A clip can be 3 to 180 seconds long.")
    for k in ("hook", "title", "description", "style", "caption_pos", "layout"):
        if k in changes:
            new[k] = str(changes[k])[:{"hook": 60, "title": 100, "description": 2000}.get(k, 20)]
    if "hashtags" in changes:
        new["hashtags"] = clean_hashtags(changes["hashtags"])
    if new.get("style") not in render.STYLES:
        new["style"] = DEFAULTS["style"]
    if new.get("caption_pos") not in render.CAPTION_POSITIONS:
        new["caption_pos"] = DEFAULTS["caption_pos"]
    if new.get("layout") not in render.LAYOUTS:
        new["layout"] = DEFAULTS["layout"]
    clip.update(new, status="queued")
    save(job)
    _q.put(("clip", jid, cid))


def clean_hashtags(v) -> list:
    """Hashtags typed by a person ("#funny gaming") or sent by the page as a list: plain words, at most 8."""
    if isinstance(v, str):
        v = v.split()
    if not isinstance(v, list):
        raise ValueError("Hashtags must be words separated by spaces.")
    tags = [re.sub(r"\W", "", str(h))[:30] for h in v[:50] if isinstance(h, (str, int))]
    return [t for t in tags if t][:8]


def save_post_text(job, clip, changes: dict):
    """Change a clip's title, description and hashtags without making the clip again. Posting reads them
    from the clip when it uploads, so the next post (or one still waiting in the queue) uses the new text."""
    text = {k: str(changes[k] or "")[:{"title": 100, "description": 2000}[k]] for k in ("title", "description") if k in changes}
    if "hashtags" in changes:
        text["hashtags"] = clean_hashtags(changes["hashtags"])
    if clip.get("hashtags_in_description") and not clip.get("fixed_description") and text:
        # This clip's description ends with its hashtags, and posting does not add them again. So the
        # description is put back together from the Hashtags box: the words, then one line of tags.
        desc = hashtags._TAG_IN_TEXT.sub("", text.get("description", clip.get("description") or "")).strip()
        line = " ".join("#" + t for t in text.get("hashtags", clip.get("hashtags") or []))
        text["description"] = ((desc + "\n\n" + line).strip() if desc else line)[:2000]
    with _lock:
        clip.update(text)
    save(job)
    side = Path(job["dir"]) / "clips" / f"{clip['id']}.json"   # the copy that sits next to the video file
    try:
        if side.is_file():
            side.write_text(json.dumps({**json.loads(side.read_text(encoding="utf-8")), **text}, indent=1), encoding="utf-8")
    except (OSError, ValueError):
        pass


def spoken_in(job, clip) -> str:
    """What is said during a clip, from the video's transcript."""
    try:
        words = json.loads((Path(job["dir"]) / "words.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return " ".join(str(w.get("w", "")) for w in words
                    if isinstance(w, dict) and clip["start"] - 0.5 <= _f(w.get("s")) <= clip["end"] + 0.5)


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return -1.0


def _montage_shot_sources(job, d: Path, plan: dict, audio=None, whole_video=None, pieces: bool = False) -> list[dict]:
    """Return [{path, start, end}, ...] for each shot in plan['shots'], caching downloaded pieces on disk."""
    o = job["options"]
    src_obj = job["source"]
    whole = Path(job["source_path"]).resolve() if job.get("source_path") and Path(job["source_path"]).is_file() else None
    if whole is None and whole_video is not None and not pieces:
        got = whole_video()
        if got:
            whole = Path(got).resolve()
    out = []
    for sh in plan.get("shots") or []:
        cached = sh.get("piece_file")
        cp = (d / "clips" / cached) if cached else None
        if cp and cp.is_file():
            off = float(sh.get("piece_offset", 0.0))
            out.append({"path": cp, "start": max(0.0, sh["src_start"] - off), "end": max(0.2, sh["src_end"] - off)})
            continue
        if whole and whole.is_file():
            out.append({"path": whole, "start": sh["src_start"], "end": sh["src_end"]})
            continue
        if src_obj.get("type") == "url":
            want = max(0.0, float(sh["src_start"]) - PAD)
            piece = media.download_section(src_obj["url"], d / "clips", f"mshot_{sh['index']}", want,
                                           min(job["duration"], float(sh["src_end"]) + PAD), int(o["quality"]))
            meta = media.probe(piece)
            job.setdefault("width", meta["width"])
            job.setdefault("height", meta["height"])
            off = want
            if audio is not None:
                pwav = d / "clips" / f"mshot_{sh['index']}.wav"
                media.extract_audio(piece, pwav)
                part = media.load_audio(pwav)
                pwav.unlink(missing_ok=True)
                off = media.find_offset(audio, part, want)
            sh["piece_file"] = piece.name
            sh["piece_offset"] = round(off, 3)
            out.append({"path": piece, "start": max(0.0, sh["src_start"] - off), "end": max(0.2, sh["src_end"] - off)})
    return out


def _render_montage_clip(job, clip, words) -> dict:
    d = Path(job["dir"]).resolve()
    plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    music_wav = d / "clips" / "montage_tune.wav"
    if not music_wav.is_file():
        music_wav = montage.tune_path(job.get("user") or ctx.uid())
    shot_sources = _montage_shot_sources(job, d, plan)
    if (d / "montage_words.json").is_file():
        words = json.loads((d / "montage_words.json").read_text(encoding="utf-8"))
    span = [0.0, round(plan["total_duration"], 2), "en2"]
    if clip.get("fixed_for") == span and clip.get("fixed_words"):
        near = roman.words(clip["fixed_words"])
    else:
        near = _caption_words(job, dict(clip, start=0.0, end=plan["total_duration"]), words, 0.0) if clip.get("captions", True) else []
        clip.update(fixed_words=near, fixed_for=span)
    if not clip.get("captions", True):
        near = []
    local = dict(clip, hook=roman.to_roman(clip.get("hook") or ""))
    return render.render_montage(
        shot_sources, music_wav, plan["music_start_seconds"], plan["total_duration"],
        d / "clips", clip["id"], local, near, job["width"], job["height"],
        music_gain=plan.get("music_gain", montage.MUSIC_GAIN),
    )


def render_one(job, clip, words):
    d = Path(job["dir"]).resolve()
    if is_stopped(job.get("id")):
        clip.update(status="error", error="Stopped by you.")
        save(job)
        return
    clip["status"] = "rendering"
    save(job)
    try:
        if clip.get("is_montage"):
            out = _render_montage_clip(job, clip, words)
        else:
            src = Path(clip["src"]).resolve() if clip.get("src") else (Path(job["source_path"]).resolve() if job.get("source_path") else None)
            if not src or not src.is_file():
                _piece_again(job, clip)
                src = Path(clip["src"]).resolve()
            off = clip.get("src_offset", 0.0)
            if not clip.get("src"):
                clip["end"] = min(clip["end"], job["duration"])
            local = dict(clip, start=clip["start"] - off, end=clip["end"] - off, hook=roman.to_roman(clip.get("hook") or ""))
            near = _caption_words(job, clip, words, off) if clip.get("captions", True) else []
            out = render.render_clip(src, d / "clips", clip["id"], local, near, job["width"], job["height"])
        _check_stop(job)
        clip.update(out, status="done", version=clip.get("version", 0) + 1, error=None)
        post = {k: clip[k] for k in ("title", "description", "hashtags", "hook", "start", "end", "score")}
        (d / "clips" / f"{clip['id']}.json").write_text(json.dumps(post, indent=1), encoding="utf-8")
        if clip["version"] == 1:
            clip.setdefault("made_at", time.time())
            creators.log(job["creator"], f"Clip ready (score {clip['score']}): {clip['title'] or clip['hook']}")
            save(job)
            for fn in on_clip_ready:
                try:
                    fn(job, clip)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
    except media.JobStopped:
        clip.update(status="error", error="Stopped by you.")
    except Exception as e:  # noqa: BLE001
        if is_stopped(job.get("id")):
            clip.update(status="error", error="Stopped by you.")
        else:
            clip.update(status="error", error=safe.friendly(e, 400))
            creators.log(job["creator"], f"Clip failed: {safe.friendly(e, 200)}")
    save(job)


def _caption_words(job, clip, words, off):
    span = [round(clip["start"], 2), round(clip["end"], 2), "en2"]      # "en2": captions made always-English
    if clip.get("fixed_for") == span and clip.get("fixed_words") and not any(
            roman.needs_roman(w.get("w", "")) for w in clip["fixed_words"]):
        raw = clip["fixed_words"]          # already tidied for this exact span: no second AI call
    else:
        raw = [w for w in words if clip["start"] - 1 <= w["s"] <= clip["end"] + 1]
        try:
            usage.set_context(job.get("creator"), job.get("title") or "")
            raw = brain.english_captions(raw, job.get("lang") or "", job.get("title") or "",
                                         youtube_english=lambda: _english_part(job, clip))
            clip.update(fixed_words=raw, fixed_for=span)
        except Exception:  # noqa: BLE001 - captions still render with the words as heard
            pass
    # the last word on it: whatever was said, nothing is drawn in Hindi or Urdu script
    return [dict(w, s=w["s"] - off, e=w["e"] - off) for w in roman.words(raw)]


CLIP_MINUTES = float(config.env("STWCUT_CLIP_MINUTES", "20"))     # the longest one clip may take to make


def _wait_for_clips(job, futures, began, workers):
    """Wait for a video's clips, but not for ever. A clip that hangs (a download that stalls, an encoder that
    freezes) used to keep the whole video "in progress", and no other clip could be re-made. Now it is marked as
    failed after CLIP_MINUTES and the video finishes with the clips that did work."""
    left, given_up = list(futures), 0
    late = "This clip took too long and was stopped. Open it and press Save and re-make to try again."
    while left:
        if is_stopped(job.get("id")):
            for f, clip in left:
                f.cancel()
                if clip.get("status") != "done":
                    clip.update(status="error", error="Stopped by you.")
            save(job)
            raise media.JobStopped("Stopped by you.")
        still = []
        for f, clip in left:
            if f.done():
                f.result()
                continue
            t = began.get(clip["id"])
            if (t and time.time() - t > CLIP_MINUTES * 60) or (not t and given_up >= workers):
                given_up += 1
                clip.update(status="error", error=late)
                creators.log(job["creator"], f"Clip stopped after {CLIP_MINUTES:g} minutes: {clip.get('title') or clip.get('hook') or clip['id']}")
                save(job)
                continue
            still.append((f, clip))
        left = still
        if left:
            for _ in range(4):
                if is_stopped(job.get("id")):
                    break
                time.sleep(0.25)


def _english_part(job, clip):
    """YouTube's English captions for just this clip, for a video in another language. Fetched once per video."""
    if (job.get("source") or {}).get("type") != "url":
        return None
    f = Path(job["dir"]) / "words_en.json"
    if f.is_file():
        en = json.loads(f.read_text(encoding="utf-8"))
    else:
        try:
            en = media.youtube_english_words(job["source"]["url"]) or []
        except Exception:  # noqa: BLE001 - YouTube often refuses its translations: the AI translates instead
            en = []
        f.write_text(json.dumps(en), encoding="utf-8")       # asked once per video, refused or not
    return [w for w in en if clip["start"] - 0.5 <= w["s"] <= clip["end"] + 0.5]


LONG_VIDEO = 40 * 60   # above this, fetch only the pieces that become clips
PAD = 8                # seconds kept either side of a fetched piece, so clips can be re-trimmed


def _piece_again(job, clip):
    """Remaking a clip whose own piece of the video was never fetched (its first try failed) and whose whole video
    is not here: fetch the piece now, cut exactly at the asked time, so no sound matching is needed."""
    src = job.get("source") or {}
    if src.get("type") != "url" or not src.get("url"):
        raise RuntimeError("The original video is no longer here, so this clip can't be made again. Add the video again.")
    d = Path(job["dir"]).resolve()
    want = max(0.0, clip["start"] - PAD)
    until = clip["end"] + PAD if not job.get("duration") else min(job["duration"], clip["end"] + PAD)
    try:
        piece = media.download_section(src["url"], d / "clips", f"{clip['id']}.src", want, until,
                                       int(job["options"]["quality"]), exact=True)
        meta = media.probe(piece)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Could not fetch this part of the video: {safe.friendly(e, 250)}") from e
    clip.update(src=str(piece.resolve()), src_offset=round(want, 2), src_end=round(want + meta["duration"], 2))
    clip["end"] = min(clip["end"], clip["src_end"])
    job.setdefault("width", meta["width"])
    job.setdefault("height", meta["height"])


def _fetch_piece(job, clip, full_audio):
    """Long videos: download just this clip's stretch and pin down exactly where it starts."""
    d = Path(job["dir"])
    o = job["options"]
    try:
        want = max(0.0, clip["start"] - PAD)
        piece = media.download_section(job["source"]["url"], d / "clips", f"{clip['id']}.src", want,
                                       min(job["duration"], clip["end"] + PAD), int(o["quality"]))
        wav = d / "clips" / f"{clip['id']}.wav"
        media.extract_audio(piece, wav)
        part = media.load_audio(wav)
        wav.unlink(missing_ok=True)
        meta = media.probe(piece)
        off = media.find_offset(full_audio, part, want)
        clip.update(src=str(piece.resolve()), src_offset=round(off, 2), src_end=round(off + meta["duration"], 2))
        clip["start"], clip["end"] = max(clip["start"], clip["src_offset"]), min(clip["end"], clip["src_end"])
        job.setdefault("width", meta["width"])
        job.setdefault("height", meta["height"])
    except Exception as e:  # noqa: BLE001
        clip.update(status="error", error=f"Could not fetch this part of the video: {safe.friendly(e, 250)}")


BLOCK = 10 * 60         # long videos are transcribed and clipped one block at a time
PROGRESSIVE_FROM = 20 * 60


def _covers(words: list, start: float, end: float) -> bool:
    """Is a borrowed transcript good enough to find clips with? It has to reach the end of the part being clipped
    and have a normal amount of talking in it; otherwise our own model writes the transcript."""
    inside = [w for w in words if start <= w["s"] <= end]
    minutes = max(0.5, (end - start) / 60)
    return len(inside) >= 25 * minutes and inside[-1]["s"] >= start + 0.85 * (end - start)


def _facecam(job) -> list | None:
    """Where the webcam is in the source: once for the whole video, for every clip of it.

    Only a sure answer is used. A box that is a scoreboard drawn over the game would
    put a picture of a scoreboard in the corner of the clip. One frame is also shown to
    the AI, which tells a person from a game character better than any measurement can;
    what it says is measured again on the picture, so it cannot do any harm."""
    path = job.get("source_path")
    if not path or not Path(path).is_file():
        return None
    try:
        box = facecam.detect(path, ask=brain.look_for_facecam)
    except Exception:  # noqa: BLE001 - a missing facecam is not a failure
        return None
    if not box or box.get("conf") != "high":
        return None
    job["facecam"] = [box["x"], box["y"], box["w"], box["h"]]
    return job["facecam"]


def apply_caption_appearance(clip: dict, opts: dict, used_pairs: set | None = None):
    """Assign caption style and placement; randomize both per clip when opts['random_captions'] is enabled."""
    caps_on = opts.get("captions", True)
    if caps_on and opts.get("random_captions"):
        style, caption_pos = render.pick_random_captions(used_pairs)
        if used_pairs is not None:
            used_pairs.add((style, caption_pos))
    else:
        style = opts.get("style") if opts.get("style") in render.STYLES else DEFAULTS["style"]
        caption_pos = opts.get("caption_pos") if opts.get("caption_pos") in render.CAPTION_POSITIONS else DEFAULTS["caption_pos"]
    clip.update(style=style, caption_pos=caption_pos, captions=caps_on)


def _run_job(job):
    pools = []
    try:
        return _run_job_work(job, pools)
    finally:
        for p in pools:
            p.shutdown(wait=False, cancel_futures=True)


def _run_job_work(job, pools):
    import math
    from concurrent.futures import ThreadPoolExecutor
    d = Path(job["dir"])
    o = job["options"]
    src = job["source"]
    mode = brain.mode_id(o.get("mode"))
    # Which game this is: only relevant in Viral / Stream mode. Exam and Motivational modes stay strictly on-task.
    game = ""
    if mode == "viral":
        game = job.get("game") or ""
        if not game and job.get("creator"):
            try:
                game = (creators.get(job["creator"]) or {}).get("game") or ""
            except Exception:  # noqa: BLE001
                game = ""
        if not game:
            game = games.detect(job["title"], src.get("name"))[0] or ""
        if game and job.get("game") != game:
            job["game"] = game
    _check_stop(job)
    t0 = time.time()
    notes = []
    face = False       # where the webcam is in the source, found once; False means not looked for yet
    usage.set_context(job["creator"], job["title"] or src.get("name"))
    resuming = bool(job.pop("resume", False)) and (d / "words.json").is_file()
    if resuming:   # after a restart: keep the transcript parts, clips and AI answers already made, and carry on
        _set(job, status="running", stage="Picking up where it stopped", error=None)
    else:
        _set(job, status="running", stage="Getting the audio", progress=0.03, error=None, clips=[], ai={}, done_blocks=0)
    music_wav, music_analysis = (None, None)
    if mode == "montage":
        _check_stop(job)
        _set(job, stage="Preparing reusable montage audio")
        music_wav, music_analysis = montage.ensure_tune_for_job(job.get("user") or ctx.uid())
        _set(job, stage="Getting the audio")
    speech = o.get("lang") if fetch_model.known(o.get("lang")) else fetch_model.DEFAULT   # the language spoken
    if speech == fetch_model.DEFAULT and not transcribe.model_ready() and not transcribe.REMOTE:
        _check_stop(job)
        _set(job, stage="Getting the speech model (one time, about 480 MB)")
        fetch_model.ensure()
        _set(job, stage="Getting the audio")
    could_borrow = src["type"] == "url" and config.YT_TRANSCRIPT and media.is_youtube(src["url"])
    if speech != fetch_model.DEFAULT and not transcribe.REMOTE and not could_borrow and fetch_model.status(speech) == "missing":
        _check_stop(job)
        fetch_model.ensure(speech, start=False)      # says what to do, before any time is spent on the download
    fetch = ThreadPoolExecutor(1)
    pools.append(fetch)
    video = None
    _check_stop(job)
    if src["type"] == "url":
        meta = media.info(src["url"])
        _check_stop(job)
        if meta["kind"] != "video":
            raise RuntimeError("That link is a channel or playlist, not a single video. Paste the link of one video.")
        if ((o["range_end"] or meta["duration"]) - (o["range_start"] or 0)) > config.MAX_VIDEO_HOURS * 3600:
            raise RuntimeError(f"That is longer than {config.MAX_VIDEO_HOURS:g} hours. Choose a shorter part of it under Options.")
        if meta["is_live"]:
            raise RuntimeError("This link is a live stream, so it would never finish downloading. Open the creator, "
                               "put this link under Setup, and press Start recording instead.")
        _set(job, title=meta["title"], uploader=meta["uploader"], duration=meta["duration"])
        if not job.get("thumb") and media.save_thumb(d, url=src["url"]):
            _set(job, thumb=True)
        usage.set_context(job["creator"], meta["title"])
        span = (o["range_end"] or meta["duration"]) - (o["range_start"] or 0)
        pieces = span > LONG_VIDEO or meta["duration"] <= 0
        if not pieces:  # shorter video: fetch all of it in the background while the audio is worked on
            video = fetch.submit(ctx.bind(media.download), src["url"], d, int(o["quality"]))
        seen = [-1.0]

        def got(p):                       # the bar moves in whole percents: no need to save the file a hundred times a second
            if p - seen[0] >= 0.01 or p >= 1:
                seen[0] = p
                _set(job, progress=0.03 + 0.1 * p)

        audio_file = media.download_audio(src["url"], d, got)
    else:
        pieces, audio_file = False, Path(src["path"])
        info = media.probe(audio_file)
        if info["duration"] > config.MAX_VIDEO_HOURS * 3600:
            raise RuntimeError(f"That video is longer than {config.MAX_VIDEO_HOURS:g} hours, which is the limit.")
        _set(job, source_path=str(audio_file), width=info["width"], height=info["height"], duration=info["duration"])
        if not job.get("thumb") and media.save_thumb(d, video=audio_file):
            _set(job, thumb=True)
    _check_stop(job)
    wav = d / "audio.wav"
    media.extract_audio(audio_file, wav)
    _check_stop(job)
    audio = media.load_audio(wav)
    wav.unlink(missing_ok=True)
    if src["type"] == "url":
        audio_file.unlink(missing_ok=True)
    if not job["duration"]:
        job["duration"] = len(audio) / 16000
    lo = int((o["range_start"] or 0) * 16000)
    hi = min(len(audio), int(o["range_end"] * 16000)) if o["range_end"] else len(audio)
    span = (hi - lo) / 16000
    db = media.loudness_per_second(audio[lo:hi])

    vlock, vstate = threading.Lock(), {}

    def whole_video():
        """Wait for the background download once; retry it, or give up and use pieces."""
        _check_stop(job)
        with vlock:
            if "path" not in vstate:
                path = None
                try:
                    path = video.result()
                except media.JobStopped:
                    raise
                except Exception as e:  # noqa: BLE001 - sites sometimes refuse a download
                    _check_stop(job)
                    notes.append(f"Video download refused once ({str(e)[-80:]}), retrying")
                    try:
                        path = media.download(src["url"], d, int(o["quality"]))
                    except media.JobStopped:
                        raise
                    except Exception as e2:  # noqa: BLE001
                        notes.append(f"Whole-video download failed ({str(e2)[-80:]}), fetching clip parts instead")
                if path:
                    info = media.probe(path)
                    job.update(source_path=str(Path(path).resolve()), width=info["width"], height=info["height"])
                vstate["path"] = path
            return vstate["path"]

    exact = {}      # clip id -> (from, to, words): our own model's words for just that clip

    began = {}      # clip id -> when work on it started

    def make(clip, words_now):
        began[clip["id"]] = time.time()
        if is_stopped(job["id"]):
            clip.update(status="error", error="Stopped by you.")
            save(job)
            return
        if src["type"] == "url" and (pieces or not whole_video()):
            _fetch_piece(job, clip, audio)
        if clip["status"] != "error" and clip.get("captions", True) and yt_model and not is_stopped(job["id"]):
            # The clip was found with YouTube's transcript. What is shown on screen comes from our own model,
            # run on just this clip: full punctuation, nothing blanked out, timings to the word.
            a0, b0 = max(lo, int((clip["start"] - 1.5) * 16000)), min(hi, int((clip["end"] + 1.5) * 16000))
            try:
                tw = [dict(w, s=round(w["s"] + a0 / 16000, 2), e=round(w["e"] + a0 / 16000, 2))
                      for w in transcribe.transcribe(audio[a0:b0], lang=yt_model)]
            except Exception:  # noqa: BLE001 - the clip is still made, with YouTube's words
                tw = []
            if len(tw) >= 3:
                exact[clip["id"]] = (a0 / 16000, b0 / 16000, tw)
                words_now = tw
        if clip["status"] != "error":
            render_one(job, clip, words_now)

    cpus = os.cpu_count() or 4
    render_workers = int(config.env("STWCUT_RENDER_WORKERS") or (1 if cpus <= 4 else (2 if cpus < 8 else min(4, cpus // 6))))
    renders = ThreadPoolExecutor(max(1, render_workers))  # avoid saturating small CPUs with parallel libx264 encodes
    pools.append(renders)
    futures = []
    step = BLOCK * 16000 if span > PROGRESSIVE_FROM else hi - lo
    blocks = [(x, min(hi, x + step)) for x in range(lo, hi, step)] or [(lo, hi)]
    words, tokens, model = [], 0, None
    ai_note = ""
    done_blocks = 0
    yt = None
    if src["type"] == "url" and config.YT_TRANSCRIPT and media.is_youtube(src["url"]):
        try:
            yt = media.youtube_words(src["url"])
        except media.JobStopped:
            raise
        except Exception:  # noqa: BLE001 - no transcript to borrow: ours is written as usual
            yt = None
        if yt and not _covers(yt[0], lo / 16000, hi / 16000):
            yt = None
        job["transcript_from"] = "youtube" if yt else "own"
    _check_stop(job)
    # The language spoken decides the captions: YouTube's word for it when its transcript is used, else the choice made.
    job["lang"] = yt[1] if yt else speech
    # A clip found with YouTube's transcript gets its on-screen words from our own model, when there is one here
    # for the language YouTube says was spoken (English always; others once they are downloaded).
    yt_code = (yt[1].lower().split("-")[0] if yt else "")
    yt_model = yt_code if fetch_model.known(yt_code) and (yt_code == fetch_model.DEFAULT or fetch_model.ready(yt_code)) else ""
    if not yt and speech != fetch_model.DEFAULT and not transcribe.REMOTE and not fetch_model.ready(speech):
        if fetch_model.state[speech]["doing"]:
            _set(job, stage=f"Waiting for the {fetch_model.label(speech)} speech model to finish downloading")
        fetch_model.ensure(speech, start=False)      # waits for a download already running, else says what to do
    if resuming:
        try:
            words = json.loads((d / "words.json").read_text(encoding="utf-8"))
        except ValueError:
            words = []
        done_blocks = min(int(job.get("done_blocks", 0)), len(blocks)) if words else 0
        tokens, model = int((job.get("ai") or {}).get("tokens", 0)), (job.get("ai") or {}).get("model")
        if done_blocks < len(blocks):     # words past the last finished part are transcribed again
            cut = blocks[done_blocks][0] / 16000
            words = [w for w in words if w["s"] < cut]
        for c in job["clips"]:            # clips found before the restart that were not finished yet
            if c.get("status") not in ("done", "error"):
                c["status"] = "queued"
                futures.append((renders.submit(ctx.bind(make), c, list(words)), c))
        save(job)
    # The transcript of the next part is written while the AI is still reading this one (the AI is a wait on the
    # network, the transcript is work on this machine), so neither waits for the other.
    ahead = ThreadPoolExecutor(2, thread_name_prefix="ahead")
    pools.append(ahead)
    heard, now_on = {}, [done_blocks]

    def hear(i):
        if i < len(blocks) and i >= done_blocks and i not in heard:
            a_, b_ = blocks[i]
            last = [0.0]

            def tp(p, i=i, a_=a_, b_=b_):
                if now_on[0] == i and p - last[0] > 0.05:      # only the part being shown moves the bar
                    last[0] = p
                    _set(job, progress=max(job["progress"], 0.14 + 0.78 * ((a_ - lo) + p * (b_ - a_)) / max(1, hi - lo)))
            heard[i] = ahead.submit(ctx.bind(transcribe.transcribe), audio[a_:b_], tp, speech)

    # The ad breaks and static screens of the whole video, found once. It reads the video end to end,
    # so it is done here rather than for each clip, and only when asked for.
    _check_stop(job)
    statics = quality.static_ranges(job.get("source_path") or "") if config.SKIP_STATIC else []
    if mode == "montage" and not yt and span > 180:
        # Long video in Montage Edit without YouTube captions: scan loudness peaks first instead of burning
        # tens of minutes transcribing the whole movie, and transcribe only the candidate peak windows.
        _set(job, stage="Scanning video peaks for montage", progress=0.22)
        cands = montage.loudness_candidates(db, span, n=6, win_sec=20.0)
        for ci, (cs, ce) in enumerate(cands):
            _check_stop(job)
            _set(job, stage=f"Transcribing peak moment {ci + 1} of {len(cands)}",
                 progress=0.22 + 0.55 * (ci + 1) / max(1, len(cands)))
            a0 = max(lo, lo + int(cs * 16000))
            b0 = min(hi, lo + int(ce * 16000))
            if b0 - a0 < 16000:
                continue
            try:
                tw = transcribe.transcribe(audio[a0:b0], lang=speech)
                shift = a0 / 16000.0
                words += [dict(w, s=round(w["s"] + shift, 2), e=round(w["e"] + shift, 2)) for w in tw]
            except Exception as e:  # noqa: BLE001 - continue cleanly on action/peak moments if ASR unavailable
                notes.append(f"Speech model skipped peak {ci + 1} ({safe.friendly(e, 80)}); using acoustic peaks.")
                break
        if words:
            words.sort(key=lambda w: w["s"])
            (d / "words.json").write_text(json.dumps(words), encoding="utf-8")
        blocks = []
    for bi, (a, b) in enumerate(blocks):
        _check_stop(job)
        if bi < done_blocks:
            continue                      # transcribed and checked by the AI before the restart
        shift = a / 16000
        where = f" (minute {round((a - lo) / 16000 / 60)} of {round(span / 60)})" if len(blocks) > 1 else ""
        if yt:
            _set(job, stage="Reading the transcript" + where)
            bw = [dict(w, s=round(w["s"] - shift, 2), e=round(w["e"] - shift, 2)) for w in yt[0] if a / 16000 <= w["s"] < b / 16000]
        else:
            _set(job, stage="Writing the transcript" + where)
            now_on[0] = bi
            hear(bi)
            hear(bi + 1)
            try:
                bw = heard.pop(bi).result()
            except Exception as e:  # noqa: BLE001
                _check_stop(job)
                if mode == "montage":
                    notes.append(f"Speech model skipped ({safe.friendly(e, 80)}); using acoustic peaks.")
                    bw = []
                    break
                raise
        _check_stop(job)
        _set(job, progress=max(job["progress"], 0.14 + 0.78 * (b - lo) / max(1, hi - lo)))
        words += [dict(w, s=round(w["s"] + shift, 2), e=round(w["e"] + shift, 2)) for w in bw]
        (d / "words.json").write_text(json.dumps(words), encoding="utf-8")
        _set(job, stage="Finding the best moments" + where, word_count=len(words))
        if mode == "montage":
            job["done_blocks"] = bi + 1
            save(job)
            continue
        left = int(o["max_clips"]) - len(job["clips"])
        if left <= 0 or len(bw) < 8:
            job["done_blocks"] = bi + 1
            save(job)
            continue
        quota = max(1, math.ceil(left / (len(blocks) - bi)))
        s0 = int((a - lo) / 16000)
        found, ai = brain.find_clips(bw, db[s0: s0 + int((b - a) / 16000) + 1], (b - a) / 16000, job["title"],
                                     job["uploader"], quota, int(o["min_len"]), int(o["max_len"]), notes.append, game=game, mode=mode)
        _check_stop(job)
        tokens += ai.get("tokens", 0)
        model = ai.get("model") or model
        if ai.get("note"):
            ai_note = ai["note"]
            notes.append(ai["note"])
        if found and statics:
            # A commercial or a "be right back" slate is not a clip. Any clip that sits mostly inside one
            # is dropped.
            keep = []
            for c in found:
                a_s, b_s = c["start"] + shift, c["end"] + shift
                inside = quality.static_overlap(a_s, b_s, statics)
                if inside > 0.5 * max(1.0, b_s - a_s):
                    notes.append(f"A clip from {round(a_s)}s was left out: it sat in an ad break or a static screen.")
                else:
                    keep.append(c)
            found = keep
        for c in found:
            _check_stop(job)
            used_cap = {(k.get("style"), k.get("caption_pos")) for k in job["clips"]}
            c.update(id=f"clip{len(job['clips']) + 1:02d}", start=round(c["start"] + shift, 2),
                     end=round(c["end"] + shift, 2), layout=o["layout"],
                     color_grade=bool(o.get("color_grade", False)),
                     status="queued", version=0)
            apply_caption_appearance(c, o, used_cap)
            if o.get("hook_text"):        # the person's own big text, on every clip, in place of the AI's
                c["hook"] = o["hook_text"]
            if o.get("description_text"):  # ...and their own description, exactly as written
                c["description"], c["fixed_description"] = o["description_text"], True
            else:                          # no description of their own: 3 to 5 fitting hashtags go at the end of the AI's
                hashtags.apply(c, words, job["title"], job["uploader"], game)
            # Only the gameplay layout uses a webcam, so it is only looked for then, and only once: a
            # stream with no webcam is not looked for again on every clip of it.
            if o["layout"] == "gameplay" and face is False:
                face = _facecam(job)
            if face:
                c["facecam"] = face
            job["clips"].append(c)
            futures.append((renders.submit(ctx.bind(make), c, list(words)), c))
        job["ai"] = {"model": model, "tokens": tokens, "note": "", "log": notes[-5:]}
        job["done_blocks"] = bi + 1       # a restart from here on carries on with the next part
        save(job)
    _check_stop(job)
    if mode == "montage" and not job["clips"]:
        _set(job, stage="Planning beat-synced montage", progress=max(job["progress"], 0.85))
        lo_sec = lo / 16000.0
        plan_words = ([dict(w, s=max(0.0, round(w["s"] - lo_sec, 2)), e=max(0.0, round(w["e"] - lo_sec, 2)))
                       for w in words if w["e"] > lo_sec] if lo_sec > 0 else words)
        plan, ai = montage.plan_montage(
            plan_words, db, span, job["title"], job["uploader"],
            {**o, "max_clips": max(2, min(4, int(o.get("max_clips") or 3)))},
            music_analysis, log=notes.append,
        )
        _check_stop(job)
        tokens += ai.get("tokens", 0)
        model = ai.get("model") or model
        if ai.get("note"):
            ai_note = ai["note"]
            notes.append(ai["note"])
        if plan and plan.get("shots"):
            (d / "clips").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(music_wav, d / "clips" / "montage_tune.wav")
            (d / "clips" / "montage_analysis.json").write_text(json.dumps(music_analysis, indent=2), encoding="utf-8")
            # Shift shots by lo_sec when user asked for range_start
            if lo_sec > 0:
                for sh in plan["shots"]:
                    sh["src_start"] = round(sh["src_start"] + lo_sec, 3)
                    sh["src_end"] = round(sh["src_end"] + lo_sec, 3)
                    sh["payoff_src_seconds"] = round(sh["payoff_src_seconds"] + lo_sec, 3)
            _montage_shot_sources(job, d, plan, audio=audio, whole_video=whole_video, pieces=pieces)
            _check_stop(job)
            (d / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
            (d / "clips" / "montage_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

            m_words = montage.retime_words_for_montage(words, plan["shots"])
            (d / "montage_words.json").write_text(json.dumps(m_words), encoding="utf-8")
            first_shot = plan["shots"][0]
            mc = {
                "id": "clip01",
                "is_montage": True,
                "start": 0.0,
                "end": plan["total_duration"],
                "score": max((int(h.get("score") or 85) for h in plan["shots"]), default=88),
                "category": first_shot.get("category") or "action",
                "hook": o.get("hook_text") or first_shot.get("hook") or "MONTAGE EDIT",
                "title": first_shot.get("title") or (job["title"] + " · Montage Edit"),
                "description": o.get("description_text") or (
                    f"Beat-synced montage of {len(plan['shots'])} highlights at {plan['bpm']} BPM."
                ),
                "hashtags": ["montage", "edit", "shorts"],
                "highlight_words": [],
                "reason": f"{len(plan['shots'])} highlights cut on {plan['bpm']} BPM cues (start {plan['music_start_seconds']}s)",
                "style": o["style"],
                "caption_pos": o.get("caption_pos", "auto"),
                "layout": o["layout"],
                "captions": o.get("captions", True),
                "color_grade": bool(o.get("color_grade", False)),
                "status": "queued",
                "version": 0,
            }
            apply_caption_appearance(mc, o)
            if o.get("description_text"):
                mc["fixed_description"] = True
            else:
                hashtags.apply(mc, m_words, job["title"], job["uploader"], "")
            if o["layout"] == "gameplay" and face is False:
                face = _facecam(job)
            if face:
                mc["facecam"] = face
            job["montage"] = {
                "bpm": plan["bpm"],
                "audio_sha256": plan["audio_sha256"],
                "music_start_seconds": plan["music_start_seconds"],
                "music_end_seconds": plan["music_end_seconds"],
                "total_duration": plan["total_duration"],
                "music_gain": plan["music_gain"],
                "shots": plan["shots"],
                "cues": plan["cues"],
                "tune_file": "montage_tune.wav",
                "analysis_file": "montage_analysis.json",
                "plan_file": "montage_plan.json",
            }
            job["clips"].append(mc)
            futures.append((renders.submit(ctx.bind(render_one), job, mc, m_words), mc))
            save(job)
    if futures:
        _set(job, stage="Finishing the clips", progress=max(job["progress"], 0.92))
    _wait_for_clips(job, futures, began, renders._max_workers)
    if exact:           # keep our own words for the clips in the saved transcript, so editing a clip later uses them
        for a_s, b_s, tw in exact.values():
            words = [w for w in words if not a_s <= w["s"] < b_s] + tw
        words.sort(key=lambda w: w["s"])
        (d / "words.json").write_text(json.dumps(words), encoding="utf-8")
    _check_stop(job)
    del audio
    clips = job["clips"]
    job["ai"] = {"model": model, "tokens": tokens, "log": notes[-5:],
                 "note": ai_note if not model else ""}
    stage = "Done" if clips else "Done, but nothing clip-worthy was found"
    _set(job, status="done", stage=stage, progress=1.0, took=round(time.time() - t0))
    try:
        from . import notices
        name = job.get("title") or job["source"].get("name") or "your video"
        notices.add(job.get("user"), "clips", f"{len(clips)} clip{'s' if len(clips) != 1 else ''} ready" if clips else "Nothing clip-worthy found",
                    name, f"/app/creators/{job['creator']}" if job.get("creator") else "/app/videos")
    except Exception:  # noqa: BLE001
        pass
    creators.log(job["creator"], f"Video finished with {len(clips)} clips in {round(time.time() - t0)}s: {job['title']}")


def _worker(quick_only=False):
    while True:
        kind, a, cid = _q.get(quick_only)
        if kind == "fn":
            try:
                a()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            continue
        job = _jobs.get(a)
        if not job:
            if kind == "job":
                _q.done()
            continue
        token = ctx._uid.set(job["user"])  # everything this job does runs as its owner
        jid_tok = ctx._jid.set(a)
        try:
            if kind == "job":
                if is_stopped(a):
                    with _lock:
                        for c in job.get("clips", []):
                            if c.get("status") in ("queued", "rendering"):
                                c.update(status="error", error="Stopped by you.")
                        job.update(status="done", stage="Stopped by you", error=None)
                    save(job)
                else:
                    _run_job(job)
            else:
                clip = next(c for c in job["clips"] if c["id"] == cid)
                words = []
                if clip.get("captions", True):
                    wf = Path(job["dir"]) / ("montage_words.json" if clip.get("is_montage") and (Path(job["dir"]) / "montage_words.json").is_file() else "words.json")
                    if wf.is_file():
                        words = json.loads(wf.read_text(encoding="utf-8"))
                render_one(job, clip, words)
        except media.JobStopped:
            if kind == "job" and a in _jobs:
                with _lock:
                    for c in job.get("clips", []):
                        if c.get("status") in ("queued", "rendering"):
                            c.update(status="error", error="Stopped by you.")
                    job.update(status="done", stage="Stopped by you", error=None)
                save(job)
        except Exception as e:  # noqa: BLE001
            if kind == "job" and is_stopped(a) and a in _jobs:
                with _lock:
                    for c in job.get("clips", []):
                        if c.get("status") in ("queued", "rendering"):
                            c.update(status="error", error="Stopped by you.")
                    job.update(status="done", stage="Stopped by you", error=None)
                save(job)
            else:
                if a in _jobs:
                    (Path(job["dir"]) / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
                if kind == "job":
                    for c in job["clips"]:
                        if c.get("status") in ("queued", "rendering"):
                            c.update(status="error", error="The video stopped before this clip was made.")
                    _set(job, status="error", error=safe.friendly(e), stage="Stopped")
                    creators.log(job["creator"], f"Video failed: {safe.friendly(e)[:200]}")
        finally:
            ctx._jid.reset(jid_tok)
            ctx._uid.reset(token)
            if kind == "job":
                _q.done()


def _pick_up_after_restart():
    """Videos and single clips that were being made when the server stopped: queued again, oldest first."""
    waiting = sorted((j for j in all_jobs() if j.get("status") == "queued" and j.get("resume")), key=lambda j: j["created"])
    for j in waiting:
        _q.put(("job", j["id"], None), user=j["user"])
    for j in all_jobs():
        for cid in j.pop("remake", []):
            _q.put(("clip", j["id"], cid))
        if j.get("status") == "done":
            save(j)


def start():
    load.start()
    load_all()
    _pick_up_after_restart()
    for _ in range(max(1, config.JOB_WORKERS)):
        threading.Thread(target=_worker, daemon=True).start()
    threading.Thread(target=_worker, args=(True,), daemon=True).start()   # re-making a single clip never waits behind whole videos
    threading.Thread(target=_live_worker, daemon=True).start()
