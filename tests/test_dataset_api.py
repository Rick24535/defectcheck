"""Test API dataset training (src/dataset_routes.py): status dataset, label hilang, hapus, reset,
augmentasi + status + revert, unduh backup ZIP, dan route split YOLO (data selalu di temp)."""

import io
import sys
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

import helpers
import augment
import buat_dataset
import dataset_routes
import core


def tulis_gambar_jpeg(path: Path, ukuran=(64, 64)) -> None:
    """Gambar JPEG asli supaya cv2.imread/augmentasi benar-benar memprosesnya."""
    path.parent.mkdir(parents=True, exist_ok=True)
    gambar = np.zeros((ukuran[1], ukuran[0], 3), dtype=np.uint8)
    gambar[:, :, 0] = 120
    cv2.imwrite(str(path), gambar)


def patch_jalur_augment():
    """Arahkan augment.BASE_DIR/MENTAH_DIR/BACKUP_DIR (module global) ke direktori sesi."""
    patches = [
        mock.patch.object(augment, "BASE_DIR", helpers.SESSION_ROOT),
        mock.patch.object(augment, "DATASETS_DIR", helpers.SESSION_ROOT / "datasets"),
        mock.patch.object(augment, "MENTAH_DIR", helpers.MENTAH_DIR),
        mock.patch.object(
            augment, "BACKUP_DIR", helpers.SESSION_ROOT / "datasets" / "Backup" / "Mentah"
        ),
    ]
    for p in patches:
        p.start()
    return patches


class BasisDataset(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        dataset_routes.AUGMENT_PROGRESS.clear()
        self.client = helpers.get_client()

    def zip_isi(self, resp) -> dict[str, bytes]:
        with zipfile.ZipFile(io.BytesIO(resp.get_data())) as zf:
            return {nama: zf.read(nama) for nama in zf.namelist()}


class TestStatusDataset(BasisDataset):
    def test_refresh_memaksa_pindai_ulang(self):
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        self.assertEqual(len(self.client.get("/training/datasets").get_json()["datasets"]), 1)

        helpers.buat_dataset("Strip", [("Sobek", ["s1"])])
        self.assertEqual(len(self.client.get("/training/datasets").get_json()["datasets"]), 1,
                         "masih dari cache")

        segar = self.client.get("/training/datasets?refresh=1").get_json()["datasets"]
        self.assertEqual(sorted(d["name"] for d in segar), ["Kapsul", "Strip"])

    def test_folder_mentah_tidak_ada(self):
        import shutil

        shutil.rmtree(helpers.MENTAH_DIR)
        self.assertEqual(self.client.get("/training/datasets").get_json()["datasets"], [])

    def test_label_hilang_nama_tidak_valid_dan_dataset_hilang(self):
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        self.assertEqual(self.client.get("/training/datasets/bad*name/missing_labels").status_code, 400)
        resp = self.client.get("/training/datasets/Hilang/missing_labels")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.get_json()["message"], core.ERR_DATASET_NOT_FOUND)


class TestHapusDanReset(BasisDataset):
    def test_hapus_dataset_menghapus_mentah_dan_yolo(self):
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        (helpers.YOLO_DIR / "Kapsul").mkdir(parents=True)
        resp = self.client.delete("/training/datasets/Kapsul")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("berhasil dihapus", resp.get_json()["message"])
        self.assertFalse((helpers.MENTAH_DIR / "Kapsul").exists())
        self.assertFalse((helpers.YOLO_DIR / "Kapsul").exists())

    def test_hapus_nama_tidak_valid(self):
        resp = self.client.delete("/training/datasets/bad*name")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], core.ERR_INVALID_DATASET_NAME)

    def test_reset_partisi_yolo(self):
        (helpers.YOLO_DIR / "Kapsul" / "train" / "images").mkdir(parents=True)
        resp = self.client.post("/training/datasets/Kapsul/reset")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("berhasil di-reset", resp.get_json()["message"])
        self.assertFalse((helpers.YOLO_DIR / "Kapsul").exists())

        resp = self.client.post("/training/datasets/Kapsul/reset")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("tidak ditemukan", resp.get_json()["message"])

    def test_reset_nama_tidak_valid(self):
        self.assertEqual(self.client.post("/training/datasets/bad*name/reset").status_code, 400)


class TestAugmentasi(BasisDataset):
    def setUp(self):
        super().setUp()
        self.folder = helpers.MENTAH_DIR / "Kapsul" / "Bocor"
        tulis_gambar_jpeg(self.folder / "images" / "b1.jpg")
        (self.folder / "labels").mkdir(parents=True, exist_ok=True)
        (self.folder / "labels" / "b1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        self.patches = patch_jalur_augment()
        for p in self.patches:
            self.addCleanup(p.stop)

    def test_multiplier_tidak_valid(self):
        for nilai, pesan in [(0, "antara 1 dan 10"), (11, "antara 1 dan 10"), ("abc", "berupa angka")]:
            with self.subTest(nilai=nilai):
                resp = self.client.post("/training/datasets/Kapsul/augment", json={"multiplier": nilai})
                self.assertEqual(resp.status_code, 400)
                self.assertIn(pesan, resp.get_json()["message"])

    def test_dataset_tidak_ada_dan_nama_tidak_valid(self):
        self.assertEqual(self.client.post("/training/datasets/Hilang/augment", json={"multiplier": 2}).status_code, 404)
        self.assertEqual(self.client.post("/training/datasets/bad*name/augment", json={"multiplier": 2}).status_code, 400)

    def test_augmentasi_sukses_dan_status(self):
        resp = self.client.post("/training/datasets/Kapsul/augment", json={"multiplier": 3})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["summary"]["processed_pairs"], 1)
        self.assertGreaterEqual(data["summary"]["augmented_generated"], 1)
        self.assertEqual(data["summary"]["backup_status"]["success"], True)

        gambar = sorted(p.name for p in (self.folder / "images").iterdir())
        self.assertIn("b1.jpg", gambar)
        self.assertEqual(len([n for n in gambar if "_aug_" in n]), data["summary"]["augmented_generated"])
        label_aug = (self.folder / "labels" / "b1_aug_0.txt").read_text(encoding="utf-8")
        self.assertTrue(label_aug.startswith("0 "), "class id tetap setelah augmentasi")
        self.assertIn(f"{data['summary']['augmented_generated']} data baru", data["message"])

        status = self.client.get("/training/datasets/Kapsul/augment/status").get_json()
        self.assertFalse(status["running"])
        self.assertTrue(status["done"])
        self.assertEqual(status["percent"], 100)
        self.assertIn("selesai", status["message"].lower())

        cadangan = helpers.SESSION_ROOT / "datasets" / "Backup" / "Mentah" / "Kapsul" / "Bocor"
        self.assertTrue((cadangan / "images" / "b1.jpg").exists())

    def test_status_tanpa_proses(self):
        status = self.client.get("/training/datasets/Kapsul/augment/status").get_json()
        self.assertFalse(status["running"])
        self.assertIn("Tidak ada proses", status["message"])

    def test_revert_mengembalikan_data_asli(self):
        self.client.post("/training/datasets/Kapsul/augment", json={"multiplier": 2})
        self.assertTrue(list((self.folder / "images").glob("*_aug_*")))

        resp = self.client.post("/training/datasets/Kapsul/revert")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertGreaterEqual(data["deleted_augmented"], 1)
        self.assertFalse(list((self.folder / "images").glob("*_aug_*")))
        self.assertTrue((self.folder / "images" / "b1.jpg").exists())

        # Alias route /augment/revert harus memberi hasil sama.
        resp_alias = self.client.post("/training/datasets/Kapsul/augment/revert")
        self.assertEqual(resp_alias.status_code, 200)
        self.assertTrue(resp_alias.get_json()["success"])

    def test_revert_dataset_hilang_dan_nama_tidak_valid(self):
        self.assertEqual(self.client.post("/training/datasets/Hilang/revert").status_code, 404)
        self.assertEqual(self.client.post("/training/datasets/bad*name/revert").status_code, 400)

    def test_backup_bisa_diunduh_sebagai_zip(self):
        self.client.post("/training/datasets/Kapsul/augment", json={"multiplier": 2})
        resp = self.client.get("/training/datasets/Kapsul/backup/download")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["Content-Type"], "application/zip")
        self.assertIn("attachment", resp.headers["Content-Disposition"])
        isi = self.zip_isi(resp)
        self.assertIn("Bocor/images/b1.jpg", isi)
        self.assertIn("Bocor/labels/b1.txt", isi)
        self.assertFalse([nama for nama in isi if "_aug_" in nama], "backup hanya data asli")


class TestUnduhBackup(BasisDataset):
    def test_backup_lama_di_folder_backup(self):
        lama = helpers.SESSION_ROOT / "datasets" / "Backup" / "Kapsul"
        lama.mkdir(parents=True)
        (lama / "catatan.txt").write_text("backup lama", encoding="utf-8")
        resp = self.client.get("/training/datasets/Kapsul/download-backup")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(self.zip_isi(resp), {"catatan.txt": b"backup lama"})

    def test_fallback_mentah_menyaring_berkas_augmentasi(self):
        folder = helpers.MENTAH_DIR / "Kapsul" / "Bocor"
        (folder / "images").mkdir(parents=True)
        (folder / "images" / "b1.jpg").write_bytes(helpers.JPEG_BYTES)
        (folder / "images" / "b1_aug_0.jpg").write_bytes(helpers.JPEG_BYTES)
        (folder / "labels").mkdir()
        (folder / "labels" / "b1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        resp = self.client.get("/training/datasets/Kapsul/backup/download")
        self.assertEqual(resp.status_code, 200)
        isi = self.zip_isi(resp)
        self.assertIn("Bocor/images/b1.jpg", isi)
        self.assertNotIn("Bocor/images/b1_aug_0.jpg", isi)
        self.assertIn("Bocor/labels/b1.txt", isi)

    def test_tidak_ada_berkas_dan_nama_tidak_valid(self):
        helpers.buat_dataset("Kosong", None, classes=None)
        resp = self.client.get("/training/datasets/Kosong/backup/download")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("Tidak ada file backup", resp.get_json()["message"])

        resp = self.client.get("/training/datasets/Hilang/backup/download")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("tidak ditemukan", resp.get_json()["message"])
        self.assertEqual(self.client.get("/training/datasets/bad*name/backup/download").status_code, 400)


class TestSplitDataset(BasisDataset):
    """Split dijalankan sungguhan, tetapi base_dir buat_dataset diarahkan ke direktori sesi."""

    def setUp(self):
        super().setUp()
        self.folder = helpers.MENTAH_DIR / "Kapsul" / "Bocor"
        tulis_gambar_jpeg(self.folder / "images" / "b1.jpg")
        (self.folder / "labels").mkdir(parents=True)
        (self.folder / "labels" / "b1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        # Reload di route akan mengembalikan BASE_DIR ke repo, jadi reload dibuat no-op.
        self.reload_patch = mock.patch.object(dataset_routes.importlib, "reload", lambda modul: modul)
        self.reload_patch.start()
        self.addCleanup(self.reload_patch.stop)
        self.base_patch = mock.patch.object(buat_dataset, "BASE_DIR", helpers.SESSION_ROOT)
        self.base_patch.start()
        self.addCleanup(self.base_patch.stop)

    def test_split_satu_dataset(self):
        resp = self.client.post("/training/datasets/Kapsul/split", json={"force": True})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertIn("berhasil di-split", data["message"])
        self.assertEqual(data["summary"]["processed"][0]["name"], "Kapsul")
        self.assertTrue((helpers.YOLO_DIR / "Kapsul" / "data.yaml").exists())

    def test_split_dataset_tanpa_gambar_ditolak(self):
        helpers.buat_dataset("Kosong", None, classes=None)
        resp = self.client.post("/training/datasets/Kosong/split", json={"force": True})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Gagal split dataset 'Kosong'", resp.get_json()["message"])
        self.assertIn("empty or missing", resp.get_json()["message"])

    def test_split_dataset_hilang_dan_nama_tidak_valid(self):
        self.assertEqual(self.client.post("/training/datasets/Hilang/split", json={}).status_code, 404)
        self.assertEqual(self.client.post("/training/datasets/bad*name/split", json={}).status_code, 400)

    def test_error_tak_terduga_menjadi_500(self):
        with mock.patch.object(buat_dataset, "split_all_datasets", side_effect=RuntimeError("gagal")):
            resp = self.client.post("/training/datasets/Kapsul/split", json={})
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan internal", resp.get_json()["message"])

    def test_split_semua_dataset(self):
        resp = self.client.post("/training/split", json={"force": True})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["summary"]["processed"][0]["count"], 1)

    def test_split_semua_dataset_error(self):
        with mock.patch.object(buat_dataset, "split_all_datasets", side_effect=OSError("penuh")):
            resp = self.client.post("/training/split", json={})
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan internal", resp.get_json()["message"])


class TestPindaiPython(BasisDataset):
    """Jalur Python murni saat DLL Rust tidak tersedia (rust_accel mengembalikan None)."""

    def setUp(self):
        super().setUp()
        self.kapsul = helpers.buat_dataset(
            "Kapsul",
            [("Bocor", ["b1", "b2"]), ("normal", ["n1"])],
            root_images=["r1"],
            classes=["Defek"],
        )
        (self.kapsul / "Bocor" / "labels" / "b2.txt").unlink()

    def test_scan_satu_folder_menghitung_dan_menandai_hilang(self):
        with mock.patch.object(dataset_routes.rust_accel, "scan_dataset_folder", return_value=None):
            img, lbl, missing = dataset_routes._scan_dataset_folder(self.kapsul)
        self.assertEqual((img, lbl), (4, 3))
        self.assertEqual(missing, ["Bocor/b2.jpg"])

    def test_folder_normal_label_dihitung_sama_dengan_gambar(self):
        hasil = dataset_routes._scan_dir_stats_and_missing(
            self.kapsul / "normal" / "images",
            self.kapsul / "normal" / "labels",
            category="normal",
            is_normal=True,
        )
        self.assertEqual(hasil, (1, 1, []))

    def test_folder_tanpa_images_labels(self):
        kosong = helpers.MENTAH_DIR / "Kosong"
        kosong.mkdir(parents=True)
        hasil = dataset_routes._scan_dir_stats_and_missing(
            kosong / "images", kosong / "labels"
        )
        self.assertEqual(hasil, (0, 0, []))

    def test_build_training_datasets_status_semua_cabang(self):
        siap = helpers.buat_dataset("Siap", [("A", ["a1"])], classes=["Defek"])
        (siap / "A" / "labels" / "a1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        sebagian = helpers.buat_dataset("Sebagian", [("B", ["b1", "b2"])], classes=["Defek"])
        (sebagian / "B" / "labels" / "b2.txt").unlink()
        helpers.buat_dataset("TanpaLabel", [("C", ["c1"])], classes=None)
        for nama in ("TanpaLabel",):
            (helpers.MENTAH_DIR / nama / "C" / "labels" / "c1.txt").unlink()
        helpers.buat_dataset("Kosong", None, classes=None)

        with mock.patch.object(
            dataset_routes.rust_accel, "scan_all_datasets", return_value=None
        ), mock.patch.object(
            dataset_routes.rust_accel, "scan_dataset_folder", return_value=None
        ):
            hasil = dataset_routes._build_training_datasets()

        status = {d["name"]: d["status"] for d in hasil}
        self.assertEqual(status["Siap"], "ready_to_split")
        self.assertEqual(status["Sebagian"], "partially_labeled")
        self.assertEqual(status["TanpaLabel"], "unlabeled")
        self.assertNotIn("Kosong", status)

    def test_training_datasets_route_jalur_python(self):
        with mock.patch.object(
            dataset_routes.rust_accel, "scan_all_datasets", return_value=None
        ), mock.patch.object(
            dataset_routes.rust_accel, "scan_dataset_folder", return_value=None
        ):
            data = self.client.get("/training/datasets?refresh=1").get_json()
        self.assertIn("Kapsul", [d["name"] for d in data["datasets"]])

    def test_label_hilang_route_jalur_python(self):
        with mock.patch.object(dataset_routes.rust_accel, "scan_dataset_folder", return_value=None):
            data = self.client.get("/training/datasets/Kapsul/missing_labels").get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["missing"], ["Bocor/b2.jpg"])


class TestKesalahanInternal(BasisDataset):
    def test_hapus_dataset_gagal_500(self):
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        with mock.patch.object(dataset_routes.shutil, "rmtree", side_effect=OSError("terkunci")):
            with self.assertLogs("dataset_routes", level="ERROR"):
                resp = self.client.delete("/training/datasets/Kapsul")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan internal", resp.get_json()["message"])

    def test_reset_split_gagal_500(self):
        (helpers.YOLO_DIR / "Kapsul").mkdir(parents=True)
        with mock.patch.object(dataset_routes.shutil, "rmtree", side_effect=OSError("terkunci")):
            with self.assertLogs("dataset_routes", level="ERROR"):
                resp = self.client.post("/training/datasets/Kapsul/reset")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan internal", resp.get_json()["message"])

    def test_augmentasi_error_500(self):
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        with mock.patch.object(
            augment, "augment_dataset", side_effect=RuntimeError("disk penuh")
        ):
            with self.assertLogs("dataset_routes", level="ERROR"):
                resp = self.client.post("/training/datasets/Kapsul/augment", json={"multiplier": 2})
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan internal", resp.get_json()["message"])
        self.assertEqual(dataset_routes.AUGMENT_PROGRESS["Kapsul"]["message"], "Gagal augmentasi: disk penuh")

    def test_augmentasi_mencatat_error_per_gambar(self):
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        dipanggil = {}

        def augment_palsu(dataset, multiplier, config, progress_callback=None):
            progress_callback(1, 2, "b1.jpg", 1)
            dipanggil["status"] = dict(dataset_routes.AUGMENT_PROGRESS[dataset])
            return {
                "processed_pairs": 1,
                "augmented_generated": 1,
                "errors": ["b1.jpg: label rusak"],
                "backup_status": {"success": True},
            }

        with mock.patch.object(augment, "augment_dataset", side_effect=augment_palsu):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as keluaran:
                resp = self.client.post("/training/datasets/Kapsul/augment", json={"multiplier": 2})

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(dipanggil["status"]["percent"], 50)
        self.assertIn("Memproses gambar 1/2: b1.jpg", dipanggil["status"]["message"])
        self.assertIn("[AUGMENT ERROR] b1.jpg: label rusak", keluaran.getvalue())

    def test_revert_gagal_500(self):
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        with mock.patch.object(
            augment, "revert_augmented_dataset", side_effect=RuntimeError("gagal")
        ):
            with self.assertLogs("dataset_routes", level="ERROR"):
                resp = self.client.post("/training/datasets/Kapsul/revert")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("mengembalikan data asli", resp.get_json()["message"])

    def test_unduh_backup_gagal_zip_500(self):
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        with mock.patch.object(
            dataset_routes, "_build_dataset_zip", side_effect=OSError("zip gagal")
        ):
            with self.assertLogs("dataset_routes", level="ERROR"):
                resp = self.client.get("/training/datasets/Kapsul/backup/download")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("Gagal membuat file backup zip", resp.get_json()["message"])


if __name__ == "__main__":
    unittest.main()
