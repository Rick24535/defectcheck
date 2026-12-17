"""Test fitur halaman, /health, statistik dashboard, daftar dataset training, dan metrik model."""

import io
import sys
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers
import app as app_module

CSV_HEADER = "Timestamp,Model,Source,Class,Confidence(%)\n"


class BasisFitur(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.client = helpers.get_client()


class TestHalaman(BasisFitur):
    def test_root_redirect_ke_dashboard(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp.headers["Location"].endswith("/dashboard"))

    def test_halaman_utama_render(self):
        for url, marker in [
            ("/dashboard", "api/dashboard/stats"),
            ("/inference", "inference.js"),
            ("/training", "training-runner.js"),
            ("/labeling", "labeling.js"),
        ]:
            with self.subTest(url=url):
                resp = self.client.get(url)
                self.assertEqual(resp.status_code, 200)
                self.assertIn(marker, resp.get_data(as_text=True))

    def test_header_keamanan(self):
        resp = self.client.get("/dashboard")
        self.assertEqual(resp.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(resp.headers["X-Frame-Options"], "SAMEORIGIN")
        self.assertEqual(resp.headers["Referrer-Policy"], "strict-origin-when-cross-origin")
        self.assertIn("object-src 'none'", resp.headers["Content-Security-Policy"])

    def test_404_halaman_tidak_dikenal(self):
        self.assertEqual(self.client.get("/tidak-ada").status_code, 404)


class TestAsetStatis(BasisFitur):
    def test_favicon_dilayani(self):
        resp = self.client.get("/favicon.ico")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.mimetype, "image/svg+xml")
        self.assertIn(b"<svg", resp.get_data())

    def test_static_immutable_dan_api_no_store(self):
        css = self.client.get("/static/css/style.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("immutable", css.headers["Cache-Control"])
        self.assertIn("no-store", self.client.get("/health").headers["Cache-Control"])

    def test_asset_v_memakai_mtime_dan_fallback(self):
        asset_v = app_module.inject_asset_version()["asset_v"]
        self.assertTrue(asset_v("css/style.css").isdigit())
        self.assertEqual(asset_v("tidak/ada.js"), "1")

    def test_github_style_halaman_memuat_css_berversi(self):
        html = self.client.get("/dashboard").get_data(as_text=True)
        self.assertIn("style.css?v=", html)


class TestCsrfOrigin(BasisFitur):
    def test_origin_lain_ditolak(self):
        resp = self.client.post("/training/stop", headers={"Origin": "http://jahat.example"})
        self.assertEqual(resp.status_code, 403)
        self.assertIn("Cross-Origin", resp.get_json()["message"])

    def test_referer_lain_ditolak(self):
        resp = self.client.post("/training/stop", headers={"Referer": "http://jahat.example/halaman"})
        self.assertEqual(resp.status_code, 403)
        self.assertIn("Cross-Referer", resp.get_json()["message"])

    def test_origin_sama_diizinkan(self):
        resp = self.client.post("/training/stop", headers={"Origin": "http://localhost"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Tidak ada proses", resp.get_json()["message"])

    def test_get_tidak_diperiksa(self):
        self.assertEqual(
            self.client.get("/health", headers={"Origin": "http://jahat.example"}).status_code, 200
        )


class TestBerkasTerlaluBesar(BasisFitur):
    def test_413_memberi_pesan_indonesia(self):
        batas = app_module.app.config["MAX_CONTENT_LENGTH"]
        app_module.app.config["MAX_CONTENT_LENGTH"] = 10
        try:
            resp = self.client.post(
                "/upload", data=b"x" * 32, content_type="application/octet-stream"
            )
        finally:
            app_module.app.config["MAX_CONTENT_LENGTH"] = batas
        self.assertEqual(resp.status_code, 413)
        self.assertIn("terlalu besar", resp.get_json()["message"])


class TestStartupWorker(BasisFitur):
    def test_normalisasi_lalu_warmup_model(self):
        with mock.patch.object(app_module.core, "normalize_mentah_labels", return_value=2) as normal, \
                mock.patch.object(app_module.core, "invalidate_dataset_cache") as invalidate, \
                mock.patch.object(app_module.core, "ensure_model_loaded") as hangat:
            app_module._startup_init_worker()
        normal.assert_called_once()
        invalidate.assert_called_once()
        hangat.assert_called_once()

    def test_tanpa_rename_tetap_warmup(self):
        with mock.patch.object(app_module.core, "normalize_mentah_labels", return_value=0), \
                mock.patch.object(app_module.core, "invalidate_dataset_cache") as invalidate, \
                mock.patch.object(app_module.core, "ensure_model_loaded") as hangat:
            app_module._startup_init_worker()
        invalidate.assert_not_called()
        hangat.assert_called_once()

    def test_error_tidak_melempar_dan_training_aktif_tanpa_warmup(self):
        with mock.patch.object(app_module.core, "normalize_mentah_labels", side_effect=RuntimeError("x")), \
                mock.patch.dict(app_module.core.TRAINING_STATE, {"running": True}), \
                mock.patch.object(app_module.core, "ensure_model_loaded") as hangat:
            app_module._startup_init_worker()
        hangat.assert_not_called()


class TestHealth(BasisFitur):
    def test_isi_health(self):
        data = self.client.get("/health").get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("model", data)
        self.assertIsInstance(data["rust_accel"], bool)
        self.assertIn("device", data)
        self.assertIn("realtime_running", data)


class TestStatistikDashboard(BasisFitur):
    def test_statistik_dataset_dari_folder_mentah(self):
        helpers.buat_dataset("Kapsul", [("Asimetris", ["a1", "a2"])], root_images=["r1"])
        helpers.buat_dataset("Strip", [("Bocor", ["b1"])])
        data = self.client.get("/api/dashboard/stats").get_json()
        self.assertEqual(
            sorted((item["name"], item["count"]) for item in data["dataset_stats"]),
            [("Kapsul", 3), ("Strip", 1)],
        )

    def test_distribusi_defek_dari_log_deteksi(self):
        self.assertEqual(self.client.get("/api/dashboard/stats").get_json()["total_defects"], 0)

        log = helpers.core.DETECTION_LOG_CSV
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            CSV_HEADER
            + "2026-01-01 10:00:00,Kapsul,upload,Bocor,91.5\n"
            + "2026-01-01 10:00:01,Kapsul,upload,Bocor,88.0\n",
            encoding="utf-8",
        )
        data = self.client.get("/api/dashboard/stats").get_json()
        self.assertEqual(data["total_defects"], 2)
        self.assertEqual(data["defect_distribution"], {"Bocor": 2})

        with open(log, "a", encoding="utf-8") as f:
            f.write("2026-01-01 10:00:02,Kapsul,upload,Sobek,70.0\n")
        data = self.client.get("/api/dashboard/stats").get_json()
        self.assertEqual(data["total_defects"], 3)
        self.assertEqual(data["defect_distribution"], {"Bocor": 2, "Sobek": 1})

    def test_baris_terakhir_belum_lengkap_ditunda(self):
        log = helpers.core.DETECTION_LOG_CSV
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(CSV_HEADER + "t1,Kapsul,x,Bocor,90\nt2,Kapsul,x,Bocor", encoding="utf-8")
        self.assertEqual(self.client.get("/api/dashboard/stats").get_json()["total_defects"], 1)

        with open(log, "a", encoding="utf-8") as f:
            f.write(",88\n")
        data = self.client.get("/api/dashboard/stats").get_json()
        self.assertEqual(data["total_defects"], 2)
        self.assertEqual(data["defect_distribution"], {"Bocor": 2})

    def test_log_tidak_terbaca_tidak_mematikan_dashboard(self):
        log = helpers.core.DETECTION_LOG_CSV
        log.parent.mkdir(parents=True, exist_ok=True)
        log.mkdir()
        try:
            resp = self.client.get("/api/dashboard/stats")
            self.assertEqual(resp.status_code, 200)
            self.assertIsInstance(resp.get_json()["total_defects"], int)
        finally:
            log.rmdir()

    def test_log_di_replace_dihitung_ulang(self):
        log = helpers.core.DETECTION_LOG_CSV
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(CSV_HEADER + "t1,Kapsul,x,Bocor,90\nt2,Kapsul,x,Bocor,90\n", encoding="utf-8")
        self.assertEqual(self.client.get("/api/dashboard/stats").get_json()["total_defects"], 2)

        log.write_text(CSV_HEADER + "t3,Strip,x,Sobek,80\n", encoding="utf-8")
        data = self.client.get("/api/dashboard/stats").get_json()
        self.assertEqual(data["total_defects"], 1)
        self.assertEqual(data["defect_distribution"], {"Sobek": 1})


class TestTrainingDatasets(BasisFitur):
    def test_status_dataset(self):
        helpers.buat_dataset("Siap", [("Bocor", ["b1", "b2"])])
        helpers.buat_dataset("Sebagian", [("Bocor", ["b1", "b2"])])
        (helpers.MENTAH_DIR / "Sebagian" / "Bocor" / "labels" / "b2.txt").unlink()
        helpers.buat_dataset("Belum", [("Bocor", ["b1"])], classes=["Bocor"])
        (helpers.MENTAH_DIR / "Belum" / "Bocor" / "labels" / "b1.txt").unlink()

        data = self.client.get("/training/datasets").get_json()
        status = {item["name"]: item["status"] for item in data["datasets"]}
        self.assertEqual(status["Siap"], "ready_to_split")
        self.assertEqual(status["Sebagian"], "partially_labeled")
        self.assertEqual(status["Belum"], "unlabeled")
        self.assertFalse(any(item["yolo_ready"] for item in data["datasets"]))

    def test_yolo_ready_setelah_split_ada(self):
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        yolo = helpers.YOLO_DIR / "Kapsul"
        yolo.mkdir(parents=True)
        (yolo / "data.yaml").write_text("nc: 1\nnames: [Bocor]\n", encoding="utf-8")
        helpers.core.invalidate_dataset_cache()
        data = self.client.get("/training/datasets").get_json()
        self.assertTrue(data["datasets"][0]["yolo_ready"])

    def test_label_hilang_mengenali_nama_berbeda_dan_tanpa_salah_anggap(self):
        folder = helpers.MENTAH_DIR / "Kapsul" / "Bocor"
        helpers.tambah_gambar(folder, ["alpha_1", "beta_2"], box=None)
        lbl = folder / "labels"
        (lbl / "20250101_alpha_1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        data = self.client.get("/training/datasets/Kapsul/missing_labels").get_json()
        self.assertEqual(data["missing"], ["Bocor/beta_2.jpg"])

        (lbl / "beta_2.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        data = self.client.get("/training/datasets/Kapsul/missing_labels").get_json()
        self.assertEqual(data["missing"], [])


class TestUploadLabelBatch(BasisFitur):
    def _post(self, kategori, kategori_defect, files):
        data = {"kategori": kategori, "kategori_defect": kategori_defect}
        data["labels"] = files if len(files) > 1 else files[0]
        return self.client.post("/training/upload-labels-batch", data=data, content_type="multipart/form-data")

    def test_label_bernama_beda_disimpan_dengan_stem_gambar(self):
        folder = helpers.MENTAH_DIR / "Kapsul" / "Bocor"
        helpers.tambah_gambar(folder, ["20250101_frame_1"], box=None)
        resp = self._post(
            "Kapsul",
            "Bocor",
            [(io.BytesIO(b"0 0.5 0.5 0.2 0.2\n"), "frame_1.txt")],
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            sorted(p.name for p in (folder / "labels").iterdir()),
            ["20250101_frame_1.txt"],
        )
        self.assertTrue(resp.get_json()["message"].startswith("1 file label"))

    def test_berkas_bukan_txt_ditolak(self):
        resp = self._post("Kapsul", "Bocor", [(io.BytesIO(b"x"), "label.csv")])
        self.assertEqual(resp.status_code, 400)
        self.assertIn("bukan format .txt", resp.get_json()["message"])

    def test_kategori_tidak_aman_ditolak(self):
        resp = self._post("../..", "Bocor", [(io.BytesIO(b"0 0.5 0.5 0.2 0.2\n"), "a.txt")])
        self.assertEqual(resp.status_code, 400)
        self.assertFalse((helpers.MENTAH_DIR.parent / "labels").exists())

class TestImportZip(BasisFitur):
    def _zip(self, label_name="frame_1"):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("classes.txt", "Bocor\n")
            zf.writestr(f"labels/{label_name}.txt", "0 0.5 0.5 0.2 0.2\n")
        buffer.seek(0)
        return buffer

    def _kirim(self, buffer, konflik="replace"):
        return self.client.post(
            "/training/import-yolo-zip",
            data={
                "kategori": "Kapsul",
                "target_defect": "auto",
                "conflict_resolution": konflik,
                "zip_file": (buffer, "dataset.zip"),
            },
            content_type="multipart/form-data",
        )

    def test_label_zip_mengikuti_stem_gambar_yang_sudah_ada(self):
        folder = helpers.MENTAH_DIR / "Kapsul" / "Bocor"
        helpers.tambah_gambar(folder, ["20250101_frame_1"], box=None)
        resp = self._kirim(self._zip())
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["summary"]["labels_created"], 1)
        self.assertTrue((folder / "labels" / "20250101_frame_1.txt").exists())
        self.assertFalse((folder / "labels" / "frame_1.txt").exists())

    def test_impor_ulang_memicu_konflik_lalu_diganti(self):
        folder = helpers.MENTAH_DIR / "Kapsul" / "Bocor"
        helpers.tambah_gambar(folder, ["20250101_frame_1"], box=None)
        self.assertEqual(self._kirim(self._zip()).status_code, 200)

        konflik = self._kirim(self._zip(), konflik="prompt").get_json()
        self.assertTrue(konflik["has_conflict"])
        self.assertEqual(konflik["duplicate_files"], ["Bocor/labels/20250101_frame_1.txt"])

        diganti = self._kirim(self._zip(), konflik="replace").get_json()
        self.assertTrue(diganti["success"])
        self.assertEqual(diganti["summary"]["files_replaced"], 1)
        isi = (folder / "labels" / "20250101_frame_1.txt").read_text(encoding="utf-8").strip()
        self.assertEqual(isi, "0 0.5 0.5 0.2 0.2")

    def test_zip_tidak_aman_ditolak(self):
        self.assertEqual(self.client.post("/training/import-yolo-zip", data={}).status_code, 400)
        resp = self.client.post(
            "/training/import-yolo-zip",
            data={"kategori": "../..", "zip_file": (self._zip(), "x.zip")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("tidak valid", resp.get_json()["message"].lower())

class TestModelMetrics(BasisFitur):
    def test_ringkasan_metrik_dari_results_csv(self):
        run = helpers.MODELS_DIR / "train7"
        run.mkdir(parents=True)
        (run / "results.csv").write_text(
            "epoch,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),"
            "metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),"
            "val/box_loss,val/cls_loss,val/dfl_loss\n"
            "1,1.0,1.0,1.0,0.70,0.60,0.65,0.40,1.1,1.1,1.1\n"
            "2,0.8,0.8,0.8,0.80,0.70,0.75,0.50,0.9,0.9,0.9\n"
            "3,0.7,0.7,0.7,0.90,0.80,0.85,0.60,0.8,0.8,0.8\n",
            encoding="utf-8",
        )
        (run / "results.png").write_bytes(b"x")
        (run / "train_batch0.jpg").write_bytes(b"x")
        (run / "labels.jpg").write_bytes(b"x")

        data = self.client.get("/models/train7/metrics").get_json()
        self.assertTrue(data["success"])
        ringkas = data["summary"]
        self.assertEqual(ringkas["epochs"], 3)
        self.assertEqual(ringkas["precision"], 90.0)
        self.assertEqual(ringkas["recall"], 80.0)
        self.assertEqual(ringkas["map50"], 85.0)
        self.assertEqual(ringkas["map50_95"], 60.0)
        self.assertIn("status", ringkas)
        self.assertEqual(data["metrics"], ["results.png", "labels.jpg"], "train_batch tidak ditampilkan")

    def test_model_tidak_ada_dan_nama_tidak_valid(self):
        self.assertEqual(self.client.get("/models/hilang/metrics").status_code, 404)
        self.assertEqual(self.client.get("/models/..%2Fsrc/metrics").status_code, 404)
        self.assertEqual(self.client.get("/models/bad*name/metrics").status_code, 400)

    def test_daftar_model_staging(self):
        (helpers.PROD_MODELS_DIR / "kapsul.pt").write_bytes(b"x")
        data = self.client.get("/models").get_json()
        self.assertEqual([m["name"] for m in data["models"]], ["kapsul"])
        self.assertIn("current_model", data)
        self.assertEqual(self.client.get("/models/staging").get_json()["models"], [])


if __name__ == "__main__":
    unittest.main()
