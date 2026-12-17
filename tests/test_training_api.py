"""Test API training (src/training_routes.py): parsing hyperparameter, state/stop, SSE status,
validasi & peluncuran proses /training/start (Popen selalu di-stub agar training asli tak pernah jalan)."""

import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers
import core
import training_routes


class ProsesPalsu:
    """Pengganti subprocess.Popen: state proses tiruan tanpa benar-benar melatih model."""

    def __init__(self, returncode=None):
        self._returncode = returncode
        self.returncode = returncode
        self.diterminasi = False
        self.ditunggu = False

    def poll(self):
        return self._returncode

    def wait(self):
        self.ditunggu = True
        return self._returncode if self._returncode is not None else 0

    def terminate(self):
        self.diterminasi = True
        self._returncode = -15
        self.returncode = -15


class BasisTraining(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.client = helpers.get_client()
        self._simpan_state()
        self.log_file = None
        self.addCleanup(self._bersihkan_state)

    def _simpan_state(self):
        core.TRAINING_STATE.update(
            running=False, process=None, target=None, total_epochs=100, log_file=None
        )

    def _bersihkan_state(self):
        # Tutup log milik route dulu: handle yang tertinggal membuat reset_tree gagal menghapus di Windows.
        log_route = core.TRAINING_STATE.get("log_file")
        if log_route is not None and not getattr(log_route, "closed", True):
            log_route.close()
        # Proses/target dihapus lebih dulu supaya thread finalize (bila ada) tidak mengubah state test lain.
        self._simpan_state()
        if self.log_file is not None and not self.log_file.closed:
            self.log_file.close()

    def tulis_log(self, isi: str) -> Path:
        log = core.LOGS_DIR / "training_current.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(isi, encoding="utf-8")
        return log


class TestBatasParameter(unittest.TestCase):
    def test_mengambil_nilai_default(self):
        self.assertEqual(training_routes._bounded_float({}, "lr0", 0.01, 0.00001, 1.0), 0.01)
        self.assertEqual(training_routes._bounded_int({}, "workers", 2, 0, 16), 2)

    def test_nilai_bukan_angka(self):
        with self.assertRaises(ValueError) as ctx:
            training_routes._bounded_float({"lr0": "cepat"}, "lr0", 0.01, 0.00001, 1.0)
        self.assertIn("Parameter lr0 harus berupa angka", str(ctx.exception))

        with self.assertRaises(ValueError):
            training_routes._bounded_int({"workers": None}, "workers", 2, 0, 16)

    def test_nilai_di_luar_batas(self):
        with self.assertRaises(ValueError) as ctx:
            training_routes._bounded_float({"lr0": 2.0}, "lr0", 0.01, 0.00001, 1.0)
        self.assertIn("harus di antara 1e-05 dan 1.0", str(ctx.exception))

        with self.assertRaises(ValueError):
            training_routes._bounded_int({"workers": 17}, "workers", 2, 0, 16)

    def test_int_dari_float_string_dipotong(self):
        self.assertEqual(training_routes._bounded_int({"batch": "7.9"}, "batch", 16, 1, 128), 7)


class TestParseHyperParams(unittest.TestCase):
    def test_default_lengkap(self):
        hasil = training_routes._parse_hyper_params({})
        self.assertEqual(hasil["optimizer"], "auto")
        self.assertEqual(hasil["cache"], "auto")
        self.assertEqual(hasil["lr0"], 0.01)
        self.assertEqual(hasil["max_det"], 50)
        self.assertFalse(hasil["cos_lr"])
        self.assertEqual(hasil["workers"], 2 if training_routes.os.name == "nt" else 4)

    def test_optimizer_dan_cache_tidak_dikenal(self):
        with self.assertRaises(ValueError) as ctx:
            training_routes._parse_hyper_params({"optimizer": "Lion"})
        self.assertIn("Optimizer 'Lion' tidak dikenal", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            training_routes._parse_hyper_params({"cache": "floppy"})
        self.assertIn("Mode cache 'floppy' tidak valid", str(ctx.exception))

    def test_optimizer_dan_cache_dinormalkan(self):
        hasil = training_routes._parse_hyper_params({"optimizer": " AdamW ", "cache": "RAM", "cos_lr": True})
        self.assertEqual(hasil["optimizer"], "AdamW")
        self.assertEqual(hasil["cache"], "ram")
        self.assertTrue(hasil["cos_lr"])


class TestParseBaseTrainParams(unittest.TestCase):
    def test_default_dan_konversi(self):
        self.assertEqual(training_routes._parse_base_train_params({}), (100, 16, 640))
        self.assertEqual(
            training_routes._parse_base_train_params({"epochs": "5", "batch": "2", "imgsz": "320"}),
            (5, 2, 320),
        )

    def test_bukan_angka(self):
        with self.assertRaises(ValueError) as ctx:
            training_routes._parse_base_train_params({"epochs": "banyak"})
        self.assertIn("harus berupa angka", str(ctx.exception))

    def test_di_luar_batas(self):
        for payload, pesan in [
            ({"epochs": 0}, "epochs harus di antara 1 dan 1000"),
            ({"batch": 129}, "batch harus di antara 1 dan 128"),
            ({"imgsz": 16}, "imgsz harus di antara 32 dan 1536"),
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    training_routes._parse_base_train_params(payload)
                self.assertIn(pesan, str(ctx.exception))


class TestStateDanStop(BasisTraining):
    def test_state_tanpa_proses(self):
        data = self.client.get("/training/state").get_json()
        self.assertFalse(data["running"])
        self.assertIsNone(data["target"])
        self.assertEqual(data["total_epochs"], 100)

    def test_state_proses_masih_hidup(self):
        core.TRAINING_STATE.update(running=True, process=ProsesPalsu(), target="Kapsul", total_epochs=30)
        data = self.client.get("/training/state").get_json()
        self.assertTrue(data["running"])
        self.assertEqual(data["target"], "Kapsul")
        self.assertEqual(data["total_epochs"], 30)

    def test_state_proses_sudah_berhenti_dinormalkan(self):
        core.TRAINING_STATE.update(running=True, process=ProsesPalsu(returncode=0))
        data = self.client.get("/training/state").get_json()
        self.assertFalse(data["running"])
        self.assertFalse(core.TRAINING_STATE["running"])

    def test_stop_tanpa_proses(self):
        resp = self.client.post("/training/stop")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["message"], "Tidak ada proses training yang aktif.")

    def test_stop_menghentikan_proses_hidup(self):
        proses = ProsesPalsu()
        core.TRAINING_STATE.update(running=True, process=proses)
        resp = self.client.post("/training/stop")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(proses.diterminasi)
        self.assertFalse(core.TRAINING_STATE["running"])
        self.assertEqual(resp.get_json()["message"], "Proses training dihentikan.")

    def test_stop_proses_yang_sudah_selesai(self):
        core.TRAINING_STATE.update(running=False, process=ProsesPalsu(returncode=0))
        resp = self.client.post("/training/stop")
        self.assertEqual(resp.get_json()["message"], "Tidak ada proses training yang aktif.")


class TestStatusSse(BasisTraining):
    def _ambil(self):
        resp = self.client.get("/training/status")
        self.assertEqual(resp.headers["Content-Type"].split(";")[0], "text/event-stream")
        return resp.get_data(as_text=True)

    def test_tanpa_log(self):
        body = self._ambil()
        self.assertIn("Belum ada log training.", body)

    def test_log_dan_proses_tidak_aktif(self):
        self.tulis_log("Epoch 1/3\nEpoch 2/3\n")
        body = self._ambil()
        payload = [json.loads(line[len("data: "):]) for line in body.strip().split("\n\n")]
        self.assertEqual(payload[0], {"type": "log", "text": "Epoch 1/3"})
        self.assertEqual(payload[1], {"type": "log", "text": "Epoch 2/3"})
        self.assertEqual(payload[-1]["type"], "done")
        self.assertIsNone(payload[-1]["returncode"])
        self.assertIn("Tidak ada proses", payload[-1]["text"])

    def test_log_dan_proses_selesai(self):
        self.tulis_log("Epoch 1/1\n")
        core.TRAINING_STATE.update(running=True, process=ProsesPalsu(returncode=3))
        body = self._ambil()
        payload = [json.loads(line[len("data: "):]) for line in body.strip().split("\n\n")]
        self.assertEqual(payload[-1]["type"], "done")
        self.assertEqual(payload[-1]["returncode"], 3)
        self.assertIn("returncode 3", payload[-1]["text"])
        self.assertFalse(core.TRAINING_STATE["running"])


class TestStartTraining(BasisTraining):
    def setUp(self):
        super().setUp()
        self.yolo = helpers.YOLO_DIR / "Kapsul"
        self.yolo.mkdir(parents=True)
        self.unload = mock.patch.object(core, "unload_yolo_model", return_value=True)
        self.unload_mock = self.unload.start()
        self.addCleanup(self.unload.stop)

    def start(self, **payload):
        return self.client.post("/training/start", json=payload)

    def test_target_tidak_valid(self):
        for target in ["", "..", "bad*name"]:
            with self.subTest(target=target):
                resp = self.start(target=target)
                self.assertEqual(resp.status_code, 400)
                self.assertEqual(resp.get_json()["message"], "Target dataset tidak valid.")

    def test_base_model_tidak_valid(self):
        resp = self.start(target="Kapsul", base_model="../evil.pt")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], "Nama base model tidak valid.")

    def test_parameter_epochs_tidak_valid(self):
        resp = self.start(target="Kapsul", epochs="banyak")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("harus berupa angka", resp.get_json()["message"])

    def test_hyperparameter_tidak_valid(self):
        resp = self.start(target="Kapsul", optimizer="Lion")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Hyperparameter tidak valid", resp.get_json()["message"])
        self.assertIn("Lion", resp.get_json()["message"])

    def test_dataset_yolo_tidak_ada(self):
        resp = self.start(target="Strip")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("Dataset YOLO 'Strip' tidak ditemukan", resp.get_json()["message"])

    def test_training_sedang_berlangsung(self):
        core.TRAINING_STATE.update(running=True, process=ProsesPalsu())
        resp = self.start(target="Kapsul")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], "Proses training sedang berlangsung.")

    def test_training_sukses_meluncurkan_subprocess(self):
        proses = ProsesPalsu()
        with mock.patch.object(training_routes.subprocess, "Popen", return_value=proses) as popen, \
                mock.patch.object(core, "ensure_model_loaded") as dimuat:
            resp = self.start(
                target="Kapsul",
                base_model="yolov8n.pt",
                epochs=5,
                batch=4,
                imgsz=320,
                optimizer="Adam",
                cos_lr=True,
                cache="disk",
            )

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["message"], "Training 'Kapsul' dimulai di latar belakang.")
        self.assertEqual(core.TRAINING_STATE["target"], "Kapsul")
        self.assertEqual(core.TRAINING_STATE["total_epochs"], 5)
        self.assertTrue(core.TRAINING_STATE["process"] is proses)

        args = popen.call_args.args[0]
        self.assertEqual(args[0], sys.executable)
        self.assertTrue(args[1].endswith(str(Path("src") / "train.py")))
        self.assertIn("--target", args)
        self.assertEqual(args[args.index("--target") + 1], "Kapsul")
        self.assertEqual(args[args.index("--base_model") + 1], "yolov8n.pt")
        self.assertEqual(args[args.index("--epochs") + 1], "5")
        self.assertEqual(args[args.index("--cache") + 1], "disk")
        self.assertIn("--cos_lr", args)
        self.assertEqual(popen.call_args.kwargs["cwd"], str(core.BASE_DIR))
        self.assertEqual(self.unload_mock.call_count, 1)

        # Thread finalize menutup log dan melepas state tanpa mengganggu test lain.
        log_file = core.TRAINING_STATE["log_file"]
        self.assertTrue(log_file.name.endswith("training_current.log"))
        self.log_file = log_file

    def test_state_realtime_aktif_tidak_melepas_model(self):
        core.REALTIME_STATE["running"] = True
        self.addCleanup(core.REALTIME_STATE.update, running=False)
        with mock.patch.object(training_routes.subprocess, "Popen", return_value=ProsesPalsu()):
            resp = self.start(target="Kapsul")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(self.unload_mock.call_count, 0)

    def test_gagal_meluncurkan_subprocess(self):
        with mock.patch.object(training_routes.subprocess, "Popen", side_effect=OSError("tidak bisa")):
            resp = self.start(target="Kapsul")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan internal", resp.get_json()["message"])
        self.assertIsNone(core.TRAINING_STATE["log_file"])


class TestFinalizeTraining(BasisTraining):
    def setUp(self):
        super().setUp()
        core.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.log_file = open(core.LOGS_DIR / "training_current.log", "w", encoding="utf-8")
        core.TRAINING_STATE.update(running=True, log_file=self.log_file)

    def test_proses_aktif_menutup_log_dan_memuat_model(self):
        proses = ProsesPalsu()
        core.TRAINING_STATE["process"] = proses
        with mock.patch.object(core, "ensure_model_loaded") as dimuat:
            training_routes._finalize_training(proses)
        self.assertTrue(proses.ditunggu)
        self.assertFalse(core.TRAINING_STATE["running"])
        self.assertIsNone(core.TRAINING_STATE["log_file"])
        self.assertTrue(self.log_file.closed)
        dimuat.assert_called_once()

    def test_proses_lama_tidak_mengubah_state_baru(self):
        proses = ProsesPalsu()
        core.TRAINING_STATE["process"] = ProsesPalsu()
        with mock.patch.object(core, "ensure_model_loaded"):
            training_routes._finalize_training(proses)
        self.assertTrue(core.TRAINING_STATE["running"], "state milik proses baru tidak boleh diubah")

    def test_tutup_log_gagal_hanya_dicatat(self):
        log_palsu = mock.Mock()
        log_palsu.closed = False
        log_palsu.close.side_effect = OSError("sudah hilang")
        core.TRAINING_STATE["log_file"] = log_palsu
        training_routes._close_training_log()
        self.assertIsNone(core.TRAINING_STATE["log_file"])


if __name__ == "__main__":
    unittest.main()
