"""Test augmentasi dataset (src/augment.py): backup, revert, pipeline transform, dan penulisan label.

Augmentasi dijalankan sungguhan (CPU, gambar 32x32) tetapi semua direktori data diarahkan ke
direktori sesi `helpers.SESSION_ROOT`, jadi dataset milik repo tidak pernah disentuh.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

import helpers
import augment


def gambar_asli(lebar: int = 32, tinggi: int = 32) -> np.ndarray:
    gambar = np.zeros((tinggi, lebar, 3), dtype=np.uint8)
    gambar[:, : lebar // 2] = (30, 120, 200)
    gambar[:, lebar // 2 :] = (200, 90, 40)
    return gambar


def tulis_gambar(path: Path, ext: str = ".jpg", lebar: int = 32, tinggi: int = 32) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(ext, gambar_asli(lebar, tinggi))
    if not ok:
        raise unittest.SkipTest(f"codec {ext} tidak tersedia")
    path.write_bytes(buffer.tobytes())
    return path


class BasisAugment(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.kategori = helpers.MENTAH_DIR / "Kapsul"
        self.bocor = self.kategori / "Bocor"
        for nama, nilai in (
            ("BASE_DIR", helpers.SESSION_ROOT),
            ("DATASETS_DIR", helpers.DENAH["DATASETS_DIR"]),
            ("MENTAH_DIR", helpers.MENTAH_DIR),
            ("BACKUP_DIR", helpers.BACKUP_DIR),
        ):
            patcher = mock.patch.object(augment, nama, nilai)
            patcher.start()
            self.addCleanup(patcher.stop)

    def siapkan_dataset(self, stems=("b1",)):
        for stem in stems:
            tulis_gambar(self.bocor / "images" / f"{stem}.jpg")
            (self.bocor / "labels").mkdir(parents=True, exist_ok=True)
            (self.bocor / "labels" / f"{stem}.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
        return self.kategori


class TestBackupDanRevert(BasisAugment):
    def test_backup_kategori_tidak_ada(self):
        hasil = augment.backup_original_dataset("TidakAda")
        self.assertFalse(hasil["success"])
        self.assertIn("tidak ditemukan", hasil["message"])

    def test_backup_menyalin_berkas_tanpa_aug(self):
        self.siapkan_dataset()
        (self.bocor / "images" / "b1_aug_0.jpg").write_bytes(b"augmentasi lama")

        hasil = augment.backup_original_dataset("Kapsul")
        self.assertTrue(hasil["success"])
        self.assertEqual(hasil["backed_up_files"], 2)
        backup = helpers.BACKUP_DIR / "Kapsul" / "Bocor"
        self.assertTrue((backup / "images" / "b1.jpg").exists())
        self.assertFalse((backup / "images" / "b1_aug_0.jpg").exists())

    def test_backup_kedua_tidak_menyalin_ulang_berkas_lama(self):
        self.siapkan_dataset()
        augment.backup_original_dataset("Kapsul")
        hasil = augment.backup_original_dataset("Kapsul")
        self.assertTrue(hasil["success"])
        self.assertEqual(hasil["backed_up_files"], 0)

    def test_revert_kategori_tidak_ada(self):
        hasil = augment.revert_augmented_dataset("TidakAda")
        self.assertFalse(hasil["success"])

    def test_revert_menghapus_aug_dan_mengembalikan_backup(self):
        self.siapkan_dataset()
        augment.backup_original_dataset("Kapsul")
        aug_img = self.bocor / "images" / "b1_aug_0.jpg"
        aug_img.write_bytes(b"augmentasi")
        (self.bocor / "labels" / "b1_aug_0.txt").write_text("0 0.1 0.1 0.1 0.1\n", encoding="utf-8")
        (self.bocor / "images" / "b1.jpg").unlink()

        hasil = augment.revert_augmented_dataset("Kapsul")
        self.assertTrue(hasil["success"])
        self.assertEqual(hasil["deleted_augmented"], 2)
        self.assertEqual(hasil["restored_files"], 1)
        self.assertTrue((self.bocor / "images" / "b1.jpg").exists())
        self.assertFalse(aug_img.exists())

    def test_revert_gagal_hapus_dicatat_tanpa_gagal_total(self):
        self.siapkan_dataset()
        aug_img = self.bocor / "images" / "b1_aug_0.jpg"
        aug_img.write_bytes(b"augmentasi")
        with mock.patch.object(Path, "unlink", side_effect=OSError("terkunci")):
            with self.assertLogs("augment", level="WARNING") as log:
                hasil = augment.revert_augmented_dataset("Kapsul")
        self.assertTrue(hasil["success"])
        self.assertEqual(hasil["deleted_augmented"], 0)
        self.assertIn("Gagal menghapus file augmentasi lama", log.output[0])


class TestAugmentDataset(BasisAugment):
    def test_augmentasi_default_menulis_gambar_dan_label(self):
        self.siapkan_dataset()

        hasil = augment.augment_dataset("Kapsul", 2)

        self.assertEqual(hasil["processed_pairs"], 1)
        self.assertEqual(hasil["augmented_generated"], 1)
        self.assertEqual(hasil["errors"], [])
        self.assertTrue(hasil["backup_status"]["success"])
        self.assertTrue((self.bocor / "images" / "b1_aug_0.jpg").exists())
        label = (self.bocor / "labels" / "b1_aug_0.txt").read_text(encoding="utf-8").strip()
        nomor, xc, yc, w, h = label.split()
        self.assertEqual(nomor, "0")
        for nilai in (xc, yc, w, h):
            self.assertGreaterEqual(float(nilai), 0.0)
            self.assertLessEqual(float(nilai), 1.0)

    def test_folder_normal_tanpa_label_tetap_diaugmentasi(self):
        self.siapkan_dataset()
        normal = self.kategori / "normal"
        tulis_gambar(normal / "images" / "n1.jpg")

        hasil = augment.augment_dataset("Kapsul", 2)

        self.assertEqual(hasil["processed_pairs"], 2)
        self.assertTrue((normal / "images" / "n1_aug_0.jpg").exists())
        self.assertEqual((normal / "labels" / "n1_aug_0.txt").read_text(encoding="utf-8"), "")

    def test_semua_transform_dimatikan_memakai_fallback_flip(self):
        self.siapkan_dataset()
        config = {
            "flip": False,
            "rotate_limit": 0,
            "brightness_limit": 0,
            "noise": False,
            "clahe": False,
            "blur": False,
            "gamma": False,
            "cutout": False,
            "rgb_shift": False,
        }

        hasil = augment.augment_dataset("Kapsul", 2, config=config)

        self.assertEqual(hasil["augmented_generated"], 1)

    def test_semua_transform_dinyalakan(self):
        # Gambar 128x128 dengan bbox 0.4: cutout (CoarseDropout) membuang bbox yang tertutup
        # penuh lubang 8-20 px, sehingga 32x32 + bbox 0.2 bisa hilang acak dan test jadi flaky.
        self.siapkan_dataset()
        tulis_gambar(self.bocor / "images" / "b1.jpg", lebar=128, tinggi=128)
        (self.bocor / "labels" / "b1.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        config = {
            "flip": True,
            "rotate_limit": 10,
            "brightness_limit": 0.3,
            "noise": True,
            "clahe": True,
            "blur": True,
            "gamma": True,
            "cutout": True,
            "rgb_shift": True,
        }

        hasil = augment.augment_dataset("Kapsul", 2, config=config)

        self.assertEqual(hasil["errors"], [])
        self.assertEqual(hasil["augmented_generated"], 1)

    def test_multiplier_tidak_valid_jadi_dua(self):
        self.siapkan_dataset()
        hasil = augment.augment_dataset("Kapsul", "banyak")
        self.assertEqual(hasil["augmented_generated"], 1)

    def test_multiplier_dibatasi_sepuluh(self):
        self.siapkan_dataset()
        hasil = augment.augment_dataset("Kapsul", 99)
        self.assertEqual(hasil["augmented_generated"], 9)
        self.assertTrue((self.bocor / "images" / "b1_aug_8.jpg").exists())

    def test_kategori_tidak_aman_ditolak(self):
        hasil = augment.augment_dataset("../evil", 2)
        self.assertEqual(hasil["processed_pairs"], 0)
        self.assertIn("tidak valid", hasil["errors"][0])

    def test_kategori_tidak_ditemukan(self):
        hasil = augment.augment_dataset("Hilang", 2)
        self.assertIn("tidak ditemukan", hasil["errors"][0])

    def test_label_tidak_bisa_dibaca_dicatat(self):
        tulis_gambar(self.bocor / "images" / "b1.jpg")
        (self.bocor / "labels" / "b1.txt").mkdir(parents=True)

        hasil = augment.augment_dataset("Kapsul", 2)

        self.assertEqual(hasil["processed_pairs"], 0)
        self.assertIn("Error reading b1.txt", hasil["errors"][0])

    def test_gambar_rusak_dilewati(self):
        (self.bocor / "images").mkdir(parents=True)
        (self.bocor / "images" / "rusak.jpg").write_bytes(helpers.JPEG_BYTES)

        hasil = augment.augment_dataset("Kapsul", 2)

        self.assertEqual(hasil["processed_pairs"], 0)
        self.assertEqual(hasil["augmented_generated"], 0)

    def test_ekstensi_webp_dan_png_ditulis_sesuai_format(self):
        (self.bocor / "labels").mkdir(parents=True, exist_ok=True)
        for stem, ext in (("w1", ".webp"), ("p1", ".png")):
            tulis_gambar(self.bocor / "images" / f"{stem}{ext}", ext=ext)
            (self.bocor / "labels" / f"{stem}.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )

        hasil = augment.augment_dataset("Kapsul", 2)

        self.assertEqual(hasil["augmented_generated"], 2)
        self.assertTrue((self.bocor / "images" / "w1_aug_0.webp").exists())
        self.assertTrue((self.bocor / "images" / "p1_aug_0.png").exists())

    def test_progress_callback_dipanggil_per_pasangan(self):
        self.siapkan_dataset()
        panggilan = []
        augment.augment_dataset(
            "Kapsul", 2, progress_callback=lambda *args: panggilan.append(args)
        )
        self.assertEqual(panggilan[0][:2], (0, 1))
        self.assertEqual(panggilan[-1][0], 1)
        self.assertEqual(panggilan[-1][1], 1)
        self.assertEqual(panggilan[-1][3], 1)


class TestModeScript(unittest.TestCase):
    def test_tanpa_argumen_mencetak_petunjuk(self):
        sumber = (helpers.SRC_DIR / "augment.py").read_text(encoding="utf-8")
        namespace = {
            "__name__": "__main__",
            "__file__": str(helpers.SESSION_ROOT / "src" / "augment.py"),
        }
        with mock.patch.object(sys, "argv", ["augment.py"]):
            exec(compile(sumber, str(helpers.SRC_DIR / "augment.py"), "exec"), namespace)


if __name__ == "__main__":
    unittest.main()
