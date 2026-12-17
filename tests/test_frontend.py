"""Test frontend JS lewat harness jsdom (node:test + V8 coverage).

Halaman dirender oleh Flask test client ke direktori sementara, lalu harness DOM
menjalankan skrip halaman asli (`frontend/static/js/*.js`) dan memeriksa cakupan
baris non-komentar minimal 90% per berkas. Dilewati bila `node` atau `jsdom` tidak
tersedia di lingkungan test.
"""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
RUN_SCRIPT = FRONTEND_DIR / "run.mjs"
JSDOM_PKG = FRONTEND_DIR / "node_modules" / "jsdom" / "package.json"
NODE = shutil.which("node")
HALAMAN = ("dashboard", "inference", "labeling", "training")


def _alasan_skip():
    if not NODE:
        return "node tidak tersedia"
    if not JSDOM_PKG.exists():
        return "jsdom (tests/frontend/node_modules/jsdom) tidak tersedia"
    if not RUN_SCRIPT.exists():
        return "tests/frontend/run.mjs tidak tersedia"
    return ""


ALASAN_SKIP = _alasan_skip()


@unittest.skipIf(bool(ALASAN_SKIP), f"Frontend JS test dilewati: {ALASAN_SKIP}")
class TestFrontendJs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        helpers.reset_tree()
        cls.client = helpers.get_client()
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="dc_frontend_html_"))
        for nama in HALAMAN:
            resp = cls.client.get(f"/{nama}")
            if resp.status_code != 200:
                raise AssertionError(f"Render /{nama} gagal: status {resp.status_code}")
            (cls.temp_dir / f"{nama}.html").write_bytes(resp.get_data())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_semua_halaman_dan_cakupan_js_minimal_90_persen(self):
        proses = subprocess.run(
            [
                NODE,
                str(RUN_SCRIPT),
                "--html-dir",
                str(self.temp_dir),
                "--min",
                "90",
            ],
            cwd=str(helpers.REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        keluaran = (proses.stdout or "") + ("\n" + proses.stderr if proses.stderr else "")
        self.assertEqual(
            proses.returncode,
            0,
            msg=f"Test frontend JS / ambang cakupan gagal (exit {proses.returncode}):\n{keluaran}",
        )
        self.assertIn("OK   TOTAL", keluaran)
        self.assertIn("ambang 90%", keluaran)


if __name__ == "__main__":
    unittest.main()
