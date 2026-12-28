"""Tests for studio.yt_worker and remote YouTube fetch routing in studio.media."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="stw_ytw_")
os.environ["STWCUT_DATA"] = _TMP
os.environ["STWCUT_YT_WORKER_TOKEN"] = "test-secret-token-123"
os.environ["STWCUT_YT_WORKER_URL"] = "http://yt-worker.test"

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from studio import media, yt_worker  # noqa: E402


class YtWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = Path(_TMP) / "work"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.transport = httpx.ASGITransport(app=yt_worker.app)
        cls.client = TestClient(yt_worker.app)

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("STWCUT_YT_WORKER_URL", None)
        os.environ.pop("STWCUT_YT_WORKER_TOKEN", None)
        shutil.rmtree(_TMP, ignore_errors=True)

    def test_1_auth_and_url_validation(self):
        self.assertEqual(self.client.get("/healthz").status_code, 200)
        self.assertEqual(self.client.post("/yt/info", json={"url": "https://youtu.be/jNQXAC9IVRw"}).status_code, 401)
        self.assertEqual(
            self.client.post(
                "/yt/info",
                json={"url": "https://youtu.be/jNQXAC9IVRw"},
                headers={"Authorization": "Bearer wrong"},
            ).status_code,
            401,
        )
        self.assertEqual(
            self.client.post(
                "/yt/info",
                json={"url": "http://127.0.0.1:8080/secret"},
                headers={"Authorization": "Bearer test-secret-token-123"},
            ).status_code,
            400,
        )
        self.assertTrue(media._FORCE_LOCAL)

    def test_2_remote_info_words_and_file_streaming(self):
        url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
        sample_info = {"title": "Me at the zoo", "uploader": "jawed", "duration": 19.0, "is_live": False,
                       "thumbnail": "", "kind": "video"}
        sample_words = ([{"w": "All", "s": 0.1, "e": 0.4}, {"w": "right", "s": 0.4, "e": 0.8}], "en")

        def fake_ydl_ctx(opts):
            class _FakeYDL:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def extract_info(self, u, download=False):
                    if download:
                        tmpl = opts["outtmpl"]
                        target = Path(tmpl.replace("%(ext)s", "m4a" if "audio_src" in tmpl else "mp4"))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(b"FAKE-MEDIA-STREAM-" + target.suffix.encode())
                        return {"title": "Me at the zoo", "uploader": "jawed", "duration": 19}
                    return {
                        "title": "Me at the zoo",
                        "uploader": "jawed",
                        "duration": 19,
                        "is_live": False,
                        "thumbnail": "",
                        "_type": "video",
                        "language": "en",
                        "automatic_captions": {"en-orig": [{"ext": "json3", "url": "https://example.com/caps.json3"}]},
                        "subtitles": {"en": [{"ext": "json3", "url": "https://example.com/en.json3"}]},
                    }
                def download(self, urls):
                    self.extract_info(urls[0], download=True)
                def urlopen(self, u):
                    class _Resp:
                        def read(self, n=-1):
                            return json.dumps({
                                "events": [{"tStartMs": 100, "dDurationMs": 700, "segs": [{"utf8": "All right"}]}]
                            }).encode()
                    return _Resp()
            return _FakeYDL()

        def client_factory(timeout):
            return httpx.Client(transport=self.transport, base_url="http://yt-worker.test", timeout=timeout)

        # Verify that once _FORCE_LOCAL is True (as inside yt_worker) it bypasses remote routing cleanly,
        # while the client calls route through the worker API cleanly via patched _worker_client.
        dl_dir = self.work / "dl"
        with patch.object(media, "_ydl", side_effect=fake_ydl_ctx), \
             patch.object(media, "_worker_client", side_effect=client_factory), \
             patch.object(media, "_FORCE_LOCAL", False):
            # Inside yt_worker handlers, FORCE_LOCAL must stay True during execution so handlers call local _ydl
            # -> simulate separate client process vs worker process by letting _worker_url return True for client calls
            # and overriding _use_worker inside worker handlers via yt_worker.media._FORCE_LOCAL:
            pass

        # Real separation: client side uses _FORCE_LOCAL=False while worker endpoints call local _yt_call
        real_use_worker = media._use_worker
        import inspect

        def context_use_worker(u):
            # Worker endpoints sit in studio/yt_worker.py; client calls sit in studio/media.py!
            for f in inspect.stack():
                if f.filename.endswith("yt_worker.py"):
                    return False
            return bool(media.is_youtube(u))

        with patch.object(media, "_ydl", side_effect=fake_ydl_ctx), \
             patch.object(media, "_worker_client", side_effect=client_factory), \
             patch.object(media, "_use_worker", side_effect=context_use_worker):
            got_info = media.info(url)
            self.assertEqual(got_info["title"], "Me at the zoo")

            got_words, got_lang = media.youtube_words(url)
            self.assertEqual(got_lang, "en")
            self.assertEqual([w["w"] for w in got_words], ["All", "right"])

            got_en = media.youtube_english_words(url)
            self.assertEqual([w["w"] for w in got_en], ["All", "right"])

            aud = media.download_audio(url, dl_dir)
            self.assertTrue(aud.is_file())
            self.assertEqual(aud.read_bytes(), b"FAKE-MEDIA-STREAM-.m4a")

            vid = media.download(url, dl_dir, height=720)
            self.assertTrue(vid.is_file())
            self.assertEqual(vid.read_bytes(), b"FAKE-MEDIA-STREAM-.mp4")

            sec = media.download_section(url, dl_dir / "clips", "clip01.src", 2.0, 8.0)
            self.assertTrue(sec.is_file())
            self.assertEqual(sec.name, "clip01.src.mp4")
            self.assertEqual(sec.read_bytes(), b"FAKE-MEDIA-STREAM-.mp4")

        self.assertEqual(real_use_worker("https://twitch.tv/streamer"), False)

    def test_3_worker_429_falls_back_to_local_without_pausing(self):
        url = "https://www.youtube.com/watch?v=QpI5TqlYWy4"
        media.clear_youtube_pause()

        def failing_worker(*args, **kwargs):
            media._raise_worker_err(url, 429, "YouTube blocked the remote worker IP")

        with patch.object(media, "_worker_url", return_value="http://blocked-worker.test"), \
             patch.object(media, "_worker_json", side_effect=failing_worker), \
             patch.object(media, "_yt_call", return_value={
                 "title": "Fallback Video", "uploader": "Ch", "duration": 120,
                 "is_live": False, "thumbnail": "", "_type": "video",
             }) as local_call:
            got = media.info(url)
            self.assertEqual(got["title"], "Fallback Video")
            self.assertEqual(local_call.call_count, 1)
            self.assertFalse(media.youtube_paused())


if __name__ == "__main__":
    unittest.main(verbosity=2)
