"""Tests for server hardware & usage telemetry (load.brief, load.server_info, /api/server, and UI)."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="stw_srvinfo_")
os.environ["STWCUT_DATA"] = _TMP
os.environ["STWCUT_ACCOUNTS"] = "1"
os.environ["STWCUT_PUBLIC_URL"] = "http://127.0.0.1:8765"

from fastapi.testclient import TestClient  # noqa: E402
from studio import auth, db, load, server  # noqa: E402


class ServerInfoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init()
        cls.admin_u, _ = auth._create("admin@example.com", "admin", password_hash="x")
        with db.engine.begin() as c:
            c.execute(db.users.update().where(db.users.c.id == cls.admin_u.id).values(is_admin=True))
        cls.user_u, _ = auth._create("user@example.com", "user", password_hash="x")
        cls.cl = TestClient(server.app, base_url="http://127.0.0.1:8765")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(_TMP, ignore_errors=True)

    def test_1_cpu_ram_storage_and_mocked_gpu_telemetry(self):
        # CPU-only path (nvidia-smi absent)
        load._gpu_cache.update(at=0.0, gpus=[])
        with patch("studio.load.shutil.which", return_value=None):
            b = load.brief()
            self.assertGreaterEqual(b["cpu_cores"], 1)
            self.assertGreater(b["ram_total_gb"], 0)
            self.assertGreaterEqual(b["ram_available_gb"], 0)
            self.assertIs(b["gpu_available"], False)

            s = load.server_info()
            self.assertEqual(s["gpu"]["gpus"], [])
            self.assertGreaterEqual(s["storage"]["total_gb"], s["storage"]["free_gb"])
            self.assertIn("x264_preset", s["runtime"])

        # NVIDIA GPU path (nvidia-smi present)
        load._gpu_cache.update(at=0.0, gpus=[])
        fake_proc = MagicMock(returncode=0, stdout="0, NVIDIA RTX 4090, 47, 4096, 24576, 20480, 62\n")
        with patch("studio.load.shutil.which", return_value="/usr/bin/nvidia-smi"), \
             patch("studio.load.subprocess.run", return_value=fake_proc):
            s_gpu = load.server_info()
            self.assertIs(s_gpu["gpu"]["available"], True)
            self.assertEqual(s_gpu["gpu"]["count"], 1)
            g = s_gpu["gpu"]["gpus"][0]
            self.assertEqual(g["name"], "NVIDIA RTX 4090")
            self.assertEqual(g["utilization_percent"], 47.0)
            self.assertEqual(g["memory_used_mb"], 4096.0)
            self.assertEqual(g["memory_total_mb"], 24576.0)
            self.assertEqual(g["temperature_c"], 62.0)

    def test_2_routes_permissions_and_ui_presence(self):
        # Standard user denied /api/server (admin routes return 404) and gets server=None in /api/status
        self.cl.cookies.set(auth.COOKIE, auth.start_session(self.user_u.id))
        self.assertIsNone(self.cl.get("/api/status").json()["server"])
        self.assertEqual(self.cl.get("/api/server").status_code, 404)

        # Admin user receives brief server summary in /api/status and full payload in /api/server
        self.cl.cookies.set(auth.COOKIE, auth.start_session(self.admin_u.id))
        st = self.cl.get("/api/status").json()
        self.assertIsInstance(st["server"], dict)
        self.assertIn("cpu_percent", st["server"])
        r = self.cl.get("/api/server")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        for sec in ("cpu", "gpu", "memory", "storage", "runtime"):
            self.assertIn(sec, body)

        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-v="server"', html)
        self.assertIn("Server info", html)
        self.assertIn("function drawServer()", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
