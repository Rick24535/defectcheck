"""Test ekstraksi frame video (src/extract_frames.py): validasi path, video rusak, dan pembagian frame.

Video uji dibuat sendiri dari frame numpy lalu ditulis dengan cv2.VideoWriter ke direktori sesi,
jadi test tidak membaca video asli milik repo. Batas "di dalam workspace" dihitung dari
`extract_frames.__file__`, jadi untuk jalur sukses modul itu di-patch ke direktori sesi.
"""

import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

import helpers
import extract_frames


def tulis_video(path: Path, jumlah_frame: int = 20, lebar: int = 64, tinggi: int = 48) -> Path:
    """Tulis video AVI kecil (MJPG) berisi frame warna berbeda supaya bisa diekstrak."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (lebar, tinggi))
    if not writer.isOpened():
        raise unittest.SkipTest("codec MJPG tidak tersedia di lingkungan ini")
    try:
        for i in range(jumlah_frame):
            frame = np.full((tinggi, lebar, 3), (i * 11) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


class BasisEkstraksi(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.video_dir = helpers.SESSION_ROOT / "video"
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.output = helpers.SESSION_ROOT / "output_frames"
        # Patch basis "workspace" ke direktori sesi: tanpa ini fungsi menolak path di luar repo.
        patcher = mock.patch.object(
            extract_frames, "__file__", str(helpers.SESSION_ROOT / "src" / "extract_frames.py")
        )
        patcher.start()
        self.addCleanup(patcher.stop)


class TestValidasiInput(BasisEkstraksi):
    def test_video_tidak_ada(self):
        self.assertEqual(extract_frames.extract_video_frames(str(self.video_dir / "hilang.mp4"), str(self.output)), (False, []))

    def test_tujuan_di_luar_workspace_ditolak(self):
        video = tulis_video(self.video_dir / "klip.avi")
        luar = Path(helpers.REPO_ROOT) / "storage" / "tidak-boleh"
        self.assertEqual(extract_frames.extract_video_frames(str(video), str(luar)), (False, []))
        self.assertFalse(luar.exists())

    def test_file_bukan_video(self):
        rusak = self.video_dir / "rusak.mp4"
        rusak.write_bytes(b"bukan video sama sekali" * 10)
        self.assertEqual(extract_frames.extract_video_frames(str(rusak), str(self.output)), (False, []))


class TestEkstraksiSukses(BasisEkstraksi):
    def test_frame_diambil_merata_sesuai_permintaan(self):
        video = tulis_video(self.video_dir / "inspeksi.avi", jumlah_frame=20)
        sukses, berkas = extract_frames.extract_video_frames(str(video), str(self.output), total_frames_needed=4)

        self.assertTrue(sukses)
        self.assertEqual(len(berkas), 4)
        self.assertEqual(
            sorted(Path(p).name for p in berkas),
            [f"inspeksi_frame_{i:03d}.jpg" for i in range(4)],
        )
        # Nilai piksel membuktikan frame yang diambil memang berselang 5 (0,5,10,15), bukan 4
        # frame pertama: interval yang salah tetap menghasilkan jumlah berkas yang sama.
        rata_rata = []
        for path in berkas:
            self.assertTrue(Path(path).exists())
            gambar = cv2.imread(path, cv2.IMREAD_COLOR)
            self.assertIsNotNone(gambar)
            self.assertEqual(gambar.shape[:2], (48, 64))
            rata_rata.append(float(gambar.mean()))
        self.assertEqual(len(rata_rata), 4)
        for nilai, indeks in zip(rata_rata, [0, 5, 10, 15]):
            self.assertAlmostEqual(nilai, (indeks * 11) % 255, delta=8, msg=f"frame indeks {indeks}")

    def test_permintaan_lebih_banyak_dari_jumlah_frame(self):
        video = tulis_video(self.video_dir / "pendek.avi", jumlah_frame=6)
        sukses, berkas = extract_frames.extract_video_frames(str(video), str(self.output), total_frames_needed=30)

        self.assertTrue(sukses)
        self.assertEqual(len(berkas), 6, "tidak boleh menggandakan frame melebihi isi video")

    def test_spasi_pada_nama_video_menjadi_underscore(self):
        video = tulis_video(self.video_dir / "video uji coba.avi", jumlah_frame=8)
        sukses, berkas = extract_frames.extract_video_frames(str(video), str(self.output), total_frames_needed=2)

        self.assertTrue(sukses)
        self.assertTrue(all(Path(p).name.startswith("video_uji_coba_frame_") for p in berkas))

    def test_output_dir_dibuat_otomatis(self):
        video = tulis_video(self.video_dir / "baru.avi", jumlah_frame=5)
        tujuan = helpers.SESSION_ROOT / "output_baru" / "nested"
        sukses, berkas = extract_frames.extract_video_frames(str(video), str(tujuan), total_frames_needed=1)
        self.assertTrue(sukses)
        self.assertTrue(tujuan.is_dir())
        self.assertEqual(len(berkas), 1)


class TestKegagalanSistem(BasisEkstraksi):
    def test_folder_tujuan_tidak_bisa_dibuat(self):
        video = tulis_video(self.video_dir / "klip.avi", jumlah_frame=4)
        with mock.patch.object(Path, "mkdir", side_effect=PermissionError("ditolak")):
            with self.assertLogs("extract_frames", level="ERROR") as log:
                hasil = extract_frames.extract_video_frames(str(video), str(self.output), total_frames_needed=1)
        self.assertEqual(hasil, (False, []))
        self.assertIn("Akses sistem ditolak", log.output[0])


class TestVideoCapturePalsu(BasisEkstraksi):
    """Cabang yang sulit dipicu video asli: jumlah frame 0, grab gagal, retrieve gagal, exception."""

    def setUp(self):
        super().setUp()
        self.berkas = self.video_dir / "palsu.mp4"
        self.berkas.write_bytes(b"x")

    def pasang_capture(self, capture):
        patcher = mock.patch.object(extract_frames.cv2, "VideoCapture", lambda _path: capture)
        patcher.start()
        self.addCleanup(patcher.stop)

    def capture(self, jumlah_frame=100, **ubah):
        capture = mock.MagicMock()
        capture.isOpened.return_value = True
        capture.get.return_value = jumlah_frame
        capture.grab.return_value = True
        capture.retrieve.return_value = (True, np.zeros((8, 8, 3), dtype=np.uint8))
        for kunci, nilai in ubah.items():
            setattr(capture, kunci, nilai)
        return capture

    def test_video_tanpa_frame_valid(self):
        self.pasang_capture(self.capture(jumlah_frame=0))
        with self.assertLogs("extract_frames", level="ERROR") as log:
            self.assertEqual(extract_frames.extract_video_frames(str(self.berkas), str(self.output)), (False, []))
        self.assertIn("tidak memiliki frame yang valid", log.output[0])

    def test_grab_gagal_menghentikan_loop_tanpa_error(self):
        capture = self.capture()
        capture.grab.return_value = False
        self.pasang_capture(capture)
        self.assertEqual(extract_frames.extract_video_frames(str(self.berkas), str(self.output)), (True, []))

    def test_retrieve_gagal_dilewati(self):
        capture = self.capture()
        capture.retrieve.return_value = (False, None)
        self.pasang_capture(capture)
        with self.assertLogs("extract_frames", level="WARNING") as log:
            self.assertEqual(extract_frames.extract_video_frames(str(self.berkas), str(self.output)), (True, []))
        self.assertIn("Gagal membaca frame", log.output[0])

    def test_interupsi_tak_terduga_mengembalikan_gagal(self):
        capture = self.capture()
        capture.get.side_effect = RuntimeError("codec meledak")
        self.pasang_capture(capture)
        with self.assertLogs("extract_frames", level="ERROR") as log:
            self.assertEqual(extract_frames.extract_video_frames(str(self.berkas), str(self.output)), (False, []))
        self.assertIn("kegagalan proses ekstraksi frame", log.output[-1])
        capture.release.assert_called_once()


class TestModeScript(BasisEkstraksi):
    """Blok `if __name__ == "__main__"` dieksekusi dengan __file__ diarahkan ke direktori sesi."""

    def jalankan_script(self):
        sumber = (helpers.SRC_DIR / "extract_frames.py").read_text(encoding="utf-8")
        namespace = {
            "__name__": "__main__",
            "__file__": str(helpers.SESSION_ROOT / "src" / "extract_frames.py"),
        }
        exec(compile(sumber, str(helpers.SRC_DIR / "extract_frames.py"), "exec"), namespace)
        return namespace

    def uploads(self) -> Path:
        return helpers.SESSION_ROOT / "storage" / "uploads"

    def test_direktori_sumber_tidak_ada(self):
        shutil.rmtree(self.uploads(), ignore_errors=True)
        with self.assertLogs("__main__", level="ERROR") as log:
            self.jalankan_script()
        self.assertIn("Direktori sumber video 'uploads' tidak ditemukan", log.output[0])

    def test_berkas_video_target_tidak_ada(self):
        self.uploads().mkdir(parents=True, exist_ok=True)
        with self.assertLogs("__main__", level="ERROR") as log:
            self.jalankan_script()
        self.assertIn("tidak ditemukan di 'uploads'", log.output[0])

    def test_ekstraksi_berjalan(self):
        self.uploads().mkdir(parents=True, exist_ok=True)
        video = tulis_video(self.uploads() / "20260719_234520.mp4", jumlah_frame=12)
        with self.assertLogs("__main__", level="INFO") as log:
            self.jalankan_script()
        output = helpers.SESSION_ROOT / "storage" / "outputs" / video.stem
        self.assertTrue(output.is_dir())
        self.assertTrue(list(output.glob("*.jpg")))
        self.assertTrue(any("Proses ekstraksi frame selesai" in baris for baris in log.output))


if __name__ == "__main__":
    unittest.main()
