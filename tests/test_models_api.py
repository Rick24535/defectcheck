"""Test fitur model (src/models_routes.py): daftar model, metrik run training, serve berkas,
hapus staging, deploy ke Inferensi, serta pembacaan results.csv dan status model."""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers
import models_routes


def ultralytics_palsu(kelas_yolo):
    """Modul ultralytics tiruan: impor aslinya (~4 detik CPU) tak dibutuhkan test ini."""
    return mock.patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=kelas_yolo)})

CSV_HEADER = (
    "epoch,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),"
    "metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),"
    "val/box_loss,val/cls_loss,val/dfl_loss\n"
)


def baris(epoch, map50, val_loss=1.0, presisi=0.9, recall=0.9):
    return f"{epoch},0.5,0.4,0.3,{presisi},{recall},{map50},0.4,{val_loss},{val_loss},{val_loss}\n"


class BasisModel(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.client = helpers.get_client()


class TestDaftarModel(BasisModel):
    def test_model_produksi_dan_staging(self):
        (helpers.PROD_MODELS_DIR / "kapsul.pt").write_bytes(b"x")
        (helpers.PROD_MODELS_DIR / "strip.onnx").write_bytes(b"x")
        run = helpers.MODELS_DIR / "run12" / "weights"
        run.mkdir(parents=True)
        (run / "best.pt").write_bytes(b"x")
        (helpers.MODELS_DIR / "tanpa-weights").mkdir(parents=True)

        data = self.client.get("/models").get_json()
        self.assertEqual(sorted(m["name"] for m in data["models"]), ["kapsul", "strip.onnx"])
        self.assertIn("current_model", data)

        staging = self.client.get("/models/staging").get_json()["models"]
        self.assertEqual([m["name"] for m in staging], ["run12"], "hanya run dengan best.pt")
        self.assertEqual(staging[0]["label"], "run12 (best.pt)")

    def test_folder_models_tidak_ada(self):
        self.assertEqual(models_routes.core.get_available_models(helpers.SESSION_ROOT / "hilang"), [])


class TestHapusStaging(BasisModel):
    def test_nama_tidak_valid(self):
        self.assertEqual(self.client.delete("/models/staging/bad*name").status_code, 400)
        self.assertEqual(self.client.delete("/models/staging/.").status_code, 400)

    def test_hapus_direktori_run(self):
        run = helpers.MODELS_DIR / "run3" / "weights"
        run.mkdir(parents=True)
        (run / "best.pt").write_bytes(b"x")
        resp = self.client.delete("/models/staging/run3")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("run3", resp.get_json()["message"])
        self.assertFalse((helpers.MODELS_DIR / "run3").exists())

    def test_hapus_berkas_pt(self):
        (helpers.MODELS_DIR / "model.pt").write_bytes(b"x")
        resp = self.client.post("/models/staging/model.pt")
        self.assertEqual(resp.status_code, 200)
        self.assertFalse((helpers.MODELS_DIR / "model.pt").exists())

    def test_hapus_berkas_bukan_pt(self):
        (helpers.MODELS_DIR / "catatan.bin").write_bytes(b"x")
        resp = self.client.delete("/models/staging/catatan.bin")
        self.assertEqual(resp.status_code, 200)
        self.assertFalse((helpers.MODELS_DIR / "catatan.bin").exists())

    def test_tidak_ditemukan(self):
        self.assertEqual(self.client.delete("/models/staging/hilang").status_code, 404)


class TestMetrikModel(BasisModel):
    def _run(self, nama, isi_csv):
        run = helpers.MODELS_DIR / nama
        run.mkdir(parents=True)
        if isi_csv is not None:
            (run / "results.csv").write_text(isi_csv, encoding="utf-8")
        return run

    def test_urutan_prioritas_dan_ringkasan(self):
        run = self._run(
            "run1",
            CSV_HEADER + baris(1, 0.60, 1.3) + baris(2, 0.72, 1.1) + baris(3, 0.80, 1.0),
        )
        for nama in ["R_curve.png", "results.png", "PR_curve.png", "val_batch2_pred.jpg", "train_batch1.jpg"]:
            (run / nama).write_bytes(b"x")

        data = self.client.get("/models/run1/metrics").get_json()
        self.assertEqual(data["metrics"], ["results.png", "PR_curve.png", "R_curve.png"])
        self.assertEqual(data["summary"]["epochs"], 3)
        self.assertEqual(data["summary"]["map50"], 80.0)
        self.assertEqual(data["summary"]["precision"], 90.0)

    def test_tanpa_results_csv_dan_csv_rusak(self):
        self._run("kosong", None)
        data = self.client.get("/models/kosong/metrics").get_json()
        self.assertEqual(data["metrics"], [])
        self.assertIsNone(data["summary"])

        kosong_csv = self._run("header-saja", CSV_HEADER)
        resp = self.client.get("/models/header-saja/metrics")
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(resp.get_json()["summary"])
        self.assertTrue(kosong_csv.is_dir())

    def test_nama_dan_model_tidak_valid(self):
        self.assertEqual(self.client.get("/models/bad*name/metrics").status_code, 400)
        self.assertEqual(self.client.get("/models/hilang/metrics").status_code, 404)
        self.assertEqual(self.client.get("/models/staging/model.pt/metrics").status_code, 404,
                         "berkas .pt bukan direktori run")


class TestServeBerkasModel(BasisModel):
    def test_kirim_berkas_metrik(self):
        run = helpers.MODELS_DIR / "run9"
        run.mkdir(parents=True)
        (run / "results.png").write_bytes(b"\x89PNG")
        resp = self.client.get("/models/run9/results.png")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_data(), b"\x89PNG")
        self.assertIn("private", resp.headers["Cache-Control"])

    def test_berkas_tidak_ada_dan_nama_tidak_valid(self):
        run = helpers.MODELS_DIR / "run9"
        run.mkdir(parents=True)
        self.assertEqual(self.client.get("/models/run9/hilang.png").status_code, 404)
        self.assertEqual(self.client.get("/models/hilang/results.png").status_code, 404)
        self.assertEqual(self.client.get("/models/bad*name/results.png").status_code, 400)
        self.assertEqual(self.client.get("/models/run9/bad*name.png").status_code, 400)


class TestDeployModel(BasisModel):
    def setUp(self):
        super().setUp()
        run = helpers.MODELS_DIR / "run7" / "weights"
        run.mkdir(parents=True)
        (run / "best.pt").write_bytes(b"BOBOT")
        self.sumber = str(run / "best.pt")

    def deploy(self, **payload):
        return self.client.post("/models/deploy", json=payload)

    def test_format_export_tidak_valid(self):
        resp = self.deploy(path=self.sumber, name="Kapsul", export_format="torchscript")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Format export", resp.get_json()["message"])

    def test_parameter_wajib_dan_nama_custom(self):
        self.assertEqual(self.deploy(path="", name="Kapsul").status_code, 400)
        self.assertEqual(self.deploy(path=self.sumber, name="").status_code, 400)
        resp = self.deploy(path=self.sumber, name="bad*name")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("karakter tidak valid", resp.get_json()["message"])

    def test_sumber_tidak_ada_di_staging(self):
        resp = self.deploy(path="models/tidak-ada.pt", name="Kapsul")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("tidak valid atau tidak ditemukan", resp.get_json()["message"])

    def test_sumber_bukan_pt(self):
        (helpers.MODELS_DIR / "model.onnx").write_bytes(b"x")
        sumber = str(helpers.MODELS_DIR / "model.onnx")
        resp = self.deploy(path=sumber, name="Kapsul", export_format="onnx")
        self.assertEqual(resp.status_code, 404)
        self.assertIn(".pt", resp.get_json()["message"])

    def test_deploy_pt_menyalin_berkas(self):
        resp = self.deploy(path=self.sumber, name="Kapsul V2")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertIn("Kapsul_V2.pt", data["message"])
        tujuan = helpers.PROD_MODELS_DIR / "Kapsul_V2.pt"
        self.assertEqual(tujuan.read_bytes(), b"BOBOT")

    def test_deploy_onnx_dengan_export_palsu(self):
        class YoloPalsu:
            def __init__(self, path):
                self.path = Path(path)

            def export(self, format, half, simplify):
                hasil = self.path.with_suffix(f".{format}")
                hasil.write_bytes(b"HASIL-EXPORT")
                return str(hasil)

        with ultralytics_palsu(YoloPalsu):
            resp = self.deploy(path=self.sumber, name="Kapsul Onnx", export_format="onnx")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual((helpers.PROD_MODELS_DIR / "Kapsul_Onnx.onnx").read_bytes(), b"HASIL-EXPORT")

    def test_export_tidak_menghasilkan_berkas(self):
        class YoloTanpaOutput:
            def __init__(self, path):
                pass

            def export(self, format, half, simplify):
                return ""

        with ultralytics_palsu(YoloTanpaOutput):
            resp = self.deploy(path=self.sumber, name="Gagal", export_format="onnx")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("gagal dibuat", resp.get_json()["message"])

    def test_ultralytics_tidak_tersedia(self):
        with mock.patch.dict(sys.modules, {"ultralytics": None}):
            resp = self.deploy(path=self.sumber, name="Tanpa Ultra", export_format="engine")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("Ultralytics tidak tersedia", resp.get_json()["message"])

    def test_export_butuh_runtime_tambahan(self):
        class YoloTanpaDependensi:
            def __init__(self, path):
                pass

            def export(self, format, half, simplify):
                raise ModuleNotFoundError("onnxruntime tidak ada")

        with ultralytics_palsu(YoloTanpaDependensi):
            resp = self.deploy(path=self.sumber, name="Tanpa Dep", export_format="onnx")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("belum terpasang", resp.get_json()["message"])


class TestHapusStagingCabangLain(BasisModel):
    def test_hapus_berkas_pt_tanpa_ekstensi_di_url(self):
        (helpers.MODELS_DIR / "model.pt").write_bytes(b"x")
        resp = self.client.delete("/models/staging/model")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("model", resp.get_json()["message"])
        self.assertFalse((helpers.MODELS_DIR / "model.pt").exists())

    def test_hapus_berkas_pt_gagal_500(self):
        (helpers.MODELS_DIR / "gagal.pt").write_bytes(b"x")
        with mock.patch.object(Path, "unlink", side_effect=OSError("terkunci")):
            with self.assertLogs("models_routes", level="ERROR"):
                resp = self.client.delete("/models/staging/gagal")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("Gagal menghapus file model", resp.get_json()["message"])

    def test_tolak_hapus_folder_models_itu_sendiri(self):
        with mock.patch.object(models_routes.core, "get_safe_subpath", return_value=helpers.MODELS_DIR):
            resp = self.client.delete("/models/staging/runx")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("tidak diizinkan", resp.get_json()["message"])

    def test_path_tidak_valid_saat_resolve(self):
        class PathPalsu:
            def exists(self):
                return True

            def resolve(self):
                raise ValueError("di luar models")

        with mock.patch.object(models_routes.core, "get_safe_subpath", return_value=PathPalsu()):
            resp = self.client.delete("/models/staging/runy")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Path tidak valid", resp.get_json()["message"])

    def test_hapus_direktori_gagal_500(self):
        (helpers.MODELS_DIR / "runz").mkdir(parents=True)
        with mock.patch.object(models_routes.shutil, "rmtree", side_effect=OSError("terkunci")):
            with self.assertLogs("models_routes", level="ERROR"):
                resp = self.client.delete("/models/staging/runz")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan saat menghapus model", resp.get_json()["message"])


class TestMetrikCabangLain(BasisModel):
    def test_subfolder_di_run_dilewati(self):
        run = helpers.MODELS_DIR / "run1"
        run.mkdir(parents=True)
        (run / "hasil.png").write_bytes(b"x")
        (run / "sub").mkdir()
        data = self.client.get("/models/run1/metrics").get_json()
        self.assertEqual(data["metrics"], ["hasil.png"])


class TestDeployCabangLain(TestDeployModel):
    def test_sumber_di_luar_models_ditolak(self):
        luar = helpers.SESSION_ROOT / "luar.pt"
        luar.write_bytes(b"x")
        with mock.patch.object(
            models_routes.core, "get_available_models", return_value=[{"path": str(luar)}]
        ):
            resp = self.deploy(path=str(luar), name="Kapsul")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("harus berada di dalam direktori models/", resp.get_json()["message"])

    def test_daftar_staging_error_400(self):
        def meledak():
            raise RuntimeError("scandir gagal")
            yield  # pragma: no cover

        with mock.patch.object(models_routes.core, "get_available_models", return_value=meledak()):
            resp = self.deploy(path=self.sumber, name="Kapsul")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Sumber model tidak valid", resp.get_json()["message"])

    def test_nama_aman_jadi_kosong_setelah_secure(self):
        with mock.patch.object(models_routes, "secure_filename", return_value=""):
            resp = self.deploy(path=self.sumber, name="Kapsul")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], models_routes.core.ERR_INVALID_MODEL_NAME)

    def test_tujuan_tidak_aman_400(self):
        with mock.patch.object(models_routes.core, "get_safe_subpath", return_value=None):
            resp = self.deploy(path=self.sumber, name="Kapsul")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Path tujuan tidak valid", resp.get_json()["message"])

    def test_penyalinan_gagal_500(self):
        with mock.patch.object(models_routes.shutil, "copy2", side_effect=OSError("disk penuh")):
            with self.assertLogs("models_routes", level="ERROR"):
                resp = self.deploy(path=self.sumber, name="Kapsul")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan internal pada server saat men-deploy", resp.get_json()["message"])


class TestParseResultsCsv(unittest.TestCase):
    def test_csv_kosong_atau_rusak_mengembalikan_none(self):
        folder = helpers.SESSION_ROOT / "parse"
        folder.mkdir(parents=True, exist_ok=True)
        kosong = folder / "kosong.csv"
        kosong.write_text("", encoding="utf-8")
        self.assertIsNone(models_routes._parse_results_csv(kosong))

        header = folder / "header.csv"
        header.write_text(CSV_HEADER, encoding="utf-8")
        self.assertIsNone(models_routes._parse_results_csv(header))

        rusak = folder / "rusak.csv"
        rusak.write_text(CSV_HEADER + "1,bukan-angka\n", encoding="utf-8")
        self.assertIsNone(models_routes._parse_results_csv(rusak))

    def test_nilai_dibulatkan_dan_status_dihitung(self):
        folder = helpers.SESSION_ROOT / "parse"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "ok.csv"
        path.write_text(
            CSV_HEADER
            + baris(1, 0.5000, 1.4)
            + baris(2, 0.6000, 1.2)
            + baris(3, 0.9000, 1.0, presisi=0.87654, recall=0.8123),
            encoding="utf-8",
        )
        ringkas = models_routes._parse_results_csv(path)
        self.assertEqual(ringkas["epochs"], 3)
        self.assertEqual(ringkas["map50"], 90.0)
        self.assertEqual(ringkas["precision"], 87.7)
        self.assertEqual(ringkas["recall"], 81.2)
        self.assertEqual(ringkas["train_loss"], 1.2)
        self.assertEqual(ringkas["status"], "HEALTHY")


class TestStatusModel(unittest.TestCase):
    def stat(self, **timpa):
        dasar = {
            "precision": 0.9,
            "recall": 0.9,
            "map50": 0.9,
            "train_loss": 1.0,
            "val_loss": 1.0,
            "epochs": 40,
            "val_loss_min": 1.0,
            "val_loss_last": 1.0,
            "val_loss_best_epoch_frac": 1.0,
            "map50_best": 0.9,
            "map50_last": 0.9,
        }
        dasar.update(timpa)
        return models_routes._determine_model_status(dasar)

    def test_healthy(self):
        status, judul, deskripsi, warna = self.stat()
        self.assertEqual((status, warna), ("HEALTHY", "success"))
        self.assertIn("90.0%", judul)
        self.assertIn("Recall 90.0%", deskripsi)

    def test_recognizing_moderat(self):
        status, judul, _, warna = self.stat(map50=0.80)
        self.assertEqual((status, warna), ("RECOGNIZING", "info"))
        self.assertIn("80.0%", judul)

    def test_recognizing_karena_precision_rendah(self):
        self.assertEqual(self.stat(precision=0.70)[0], "RECOGNIZING")

    def test_underfitting_map50_rendah(self):
        status, judul, _, warna = self.stat(map50=0.50, map50_last=0.5, map50_best=0.5)
        self.assertEqual((status, warna), ("UNDERFITTING", "warning"))
        self.assertIn("Belum Konvergen", judul)

    def test_underfitting_epoch_sedikit(self):
        self.assertEqual(self.stat(epochs=5, map50=0.70, map50_last=0.7, map50_best=0.7)[0], "UNDERFITTING")

    def test_underfitting_train_loss_tinggi(self):
        self.assertEqual(self.stat(train_loss=3.5)[0], "UNDERFITTING")

    def test_overfitting_loss_val_naik(self):
        status, judul, deskripsi, warna = self.stat(
            val_loss_min=1.0, val_loss_last=1.3, val_loss_best_epoch_frac=0.5
        )
        self.assertEqual((status, warna), ("OVERFITTING", "danger"))
        self.assertIn("Overfitting", judul)
        self.assertIn("1.3", deskripsi)

    def test_overfitting_map50_menurun(self):
        status, _, _, _ = self.stat(
            map50_best=0.95, map50_last=0.80, val_loss_min=1.0, val_loss_last=1.0
        )
        self.assertEqual(status, "OVERFITTING")

    def test_epoch_sedikit_belum_dianggap_overfitting(self):
        status, _, _, _ = self.stat(
            epochs=10, val_loss_min=1.0, val_loss_last=1.5, val_loss_best_epoch_frac=0.2
        )
        self.assertNotEqual(status, "OVERFITTING")


if __name__ == "__main__":
    unittest.main()
