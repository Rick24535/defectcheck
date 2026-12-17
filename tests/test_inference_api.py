"""Test inferensi realtime & engine (src/inference_routes.py + src/inference_engine.py).

Kamera, model YOLO, dan worker realtime selalu di-stub; tidak ada kamera fisik, model .pt, atau
proses inferensi asli yang dijalankan. Vidio untuk `ThreadedCameraCapture` dibuat dari frame numpy.
"""

import io
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

import helpers
import core
import inference_engine
import inference_routes

LOG_HEADER = "Timestamp,Model,Source,Class,Confidence(%)\n"


class KotakPalsu:
    """Struktur minimal `results[0].boxes` Ultralytics."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = np.array(conf, dtype=float)
        self.cls = np.array(cls, dtype=float)

    def __len__(self):
        return len(self.xyxy)


class HasilPalsu:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names


class ModelPalsu:
    def __init__(self, hasil=None, error=None):
        self.hasil = hasil
        self.error = error
        self.panggilan = []

    def predict(self, frame, **kwargs):
        self.panggilan.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.hasil


def tulis_video(path: Path, jumlah_frame: int = 6) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    if not writer.isOpened():
        raise unittest.SkipTest("codec MJPG tidak tersedia")
    try:
        for i in range(jumlah_frame):
            writer.write(np.full((48, 64, 3), i * 20, dtype=np.uint8))
    finally:
        writer.release()
    return path


class BasisInferensi(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.client = helpers.get_client()
        self._simpan_core = {
            "LOADED_YOLO_MODEL": core.LOADED_YOLO_MODEL,
            "LOADED_MODEL_EXT": core.LOADED_MODEL_EXT,
            "CURRENT_MODEL_NAME": core.CURRENT_MODEL_NAME,
            "ACTIVE_DEVICE": core.ACTIVE_DEVICE,
            "ACTIVE_DEVICE_NAME": core.ACTIVE_DEVICE_NAME,
            "ACTIVE_HALF_PRECISION": core.ACTIVE_HALF_PRECISION,
        }
        self._simpan_realtime = dict(core.REALTIME_STATE)
        self._simpan_thread = inference_engine.REALTIME_THREAD
        self._simpan_capture = inference_engine.REALTIME_CAPTURE
        self.addCleanup(self._pulihkan)

    def _pulihkan(self):
        for nama, nilai in self._simpan_core.items():
            setattr(core, nama, nilai)
        inference_engine.REALTIME_THREAD = self._simpan_thread
        inference_engine.REALTIME_CAPTURE = self._simpan_capture
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.clear()
            core.REALTIME_STATE.update(self._simpan_realtime)


class TestHalamanInferensi(BasisInferensi):
    def test_daftar_video_upload_muncul(self):
        self.assertIn("-- Tidak ada video", self.client.get("/inference").get_data(as_text=True))
        (helpers.UPLOAD_DIR / "inspeksi.mp4").write_bytes(b"x")
        (helpers.UPLOAD_DIR / "abaikan.txt").write_text("x", encoding="utf-8")
        html = self.client.get("/inference").get_data(as_text=True)
        self.assertIn("inspeksi.mp4", html)
        self.assertNotIn("abaikan.txt", html)

    def test_tanpa_folder_mentah_tetap_render(self):
        self.assertEqual(self.client.get("/inference").status_code, 200)


class TestKonfigurasi(BasisInferensi):
    def setUp(self):
        super().setUp()
        with core.REALTIME_LOCK:
            core.REALTIME_STATE["conf"] = 0.25
            core.REALTIME_STATE["iou"] = 0.45

    def test_conf_dan_iou_valid(self):
        data = self.client.post("/realtime/config", json={"conf": 0.6, "iou": 0.3}).get_json()
        self.assertTrue(data["success"])
        self.assertEqual((data["conf"], data["iou"]), (0.6, 0.3))
        with core.REALTIME_LOCK:
            self.assertEqual(core.REALTIME_STATE["conf"], 0.6)
            self.assertEqual(core.REALTIME_STATE["iou"], 0.3)

    def test_conf_di_luar_batas_dan_bukan_angka(self):
        resp = self.client.post("/realtime/config", json={"conf": 0.001})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("0.01 dan 0.99", resp.get_json()["message"])

        resp = self.client.post("/realtime/config", json={"conf": "tinggi"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("harus berupa angka", resp.get_json()["message"])

    def test_iou_di_luar_batas_dan_bukan_angka(self):
        resp = self.client.post("/realtime/config", json={"iou": 1.2})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("IoU harus di antara", resp.get_json()["message"])

        resp = self.client.post("/realtime/config", json={"iou": "x"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Nilai IoU harus berupa angka", resp.get_json()["message"])

    def test_tanpa_kunci_tetap_mengembalikan_nilai_sekarang(self):
        data = self.client.post("/realtime/config", json={}).get_json()
        self.assertEqual((data["conf"], data["iou"]), (0.25, 0.45))


class TestStatusRealtime(BasisInferensi):
    def test_snapshot_status(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(
                running=True, camera_id=1, frames_processed=12, fps=9.5, detections=[{"class": "Bocor"}]
            )
        data = self.client.get("/realtime/status").get_json()
        self.assertTrue(data["running"])
        self.assertEqual(data["camera_id"], 1)
        self.assertEqual(data["frames_processed"], 12)
        self.assertEqual(data["detections"], [{"class": "Bocor"}])
        self.assertIn("model_name", data)
        self.assertIn("device", data)

    def test_stream_status_mengirim_satu_snapshot(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(running=False, frames_processed=0)
        resp = self.client.get("/realtime/stream-status")
        self.assertEqual(resp.mimetype, "text/event-stream")
        baris = next(iter(resp.response))
        resp.close()
        payload = json.loads(baris.decode("utf-8")[len("data: "):])
        self.assertIn("running", payload)
        self.assertIn("detections", payload)


class TestMulaiDanStop(BasisInferensi):
    def test_sumber_video_tidak_ada(self):
        resp = self.client.post("/realtime/start", data={"camera_id": "hilang.mp4"})
        self.assertEqual(resp.status_code, 404)
        self.assertIn("tidak ditemukan", resp.get_json()["message"])

    def test_stream_sudah_berjalan(self):
        with mock.patch.object(inference_routes, "start_realtime_worker", return_value="already_running"):
            resp = self.client.post("/realtime/start", data={"camera_id": "0"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("sudah berjalan", resp.get_json()["message"])

    def test_worker_sibuk_memakai_last_error(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE["last_error"] = "Kamera masih dipakai."
        with mock.patch.object(inference_routes, "start_realtime_worker", return_value="busy"):
            resp = self.client.post("/realtime/start", data={"camera_id": "0"})
        self.assertEqual(resp.status_code, 409)
        self.assertEqual(resp.get_json()["message"], "Kamera masih dipakai.")

        with core.REALTIME_LOCK:
            core.REALTIME_STATE["last_error"] = None
        with mock.patch.object(inference_routes, "start_realtime_worker", return_value="busy"):
            resp = self.client.post("/realtime/start", data={"camera_id": "0"})
        self.assertEqual(resp.status_code, 409)
        self.assertIn("Coba lagi", resp.get_json()["message"])

    def test_start_sukses_setelah_frame_pertama(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(frames_processed=1, last_error=None)
        with mock.patch.object(inference_routes, "start_realtime_worker", return_value="started") as worker:
            resp = self.client.post("/realtime/start", data={"camera_id": "0"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Stream dimulai", resp.get_json()["message"])
        worker.assert_called_once_with(camera_id=0)

    def test_start_gagal_membuka_sumber(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(frames_processed=0, last_error="Kamera tidak dapat dibuka.")
        with mock.patch.object(inference_routes, "start_realtime_worker", return_value="started"), \
                mock.patch.object(inference_routes, "stop_realtime_worker") as stop:
            resp = self.client.post("/realtime/start", data={"camera_id": "0"})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], "Kamera tidak dapat dibuka.")
        stop.assert_called_once()

    def test_start_dengan_nama_video_upload(self):
        (helpers.UPLOAD_DIR / "klip.mp4").write_bytes(b"x")
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(frames_processed=1, last_error=None)
        with mock.patch.object(inference_routes, "start_realtime_worker", return_value="started") as worker:
            resp = self.client.post("/realtime/start", data={"camera_id": "klip.mp4"})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(str(worker.call_args.kwargs["camera_id"]).endswith("klip.mp4"))

    def test_stop(self):
        with mock.patch.object(inference_routes, "stop_realtime_worker") as stop:
            resp = self.client.post("/realtime/stop")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["message"], "Kamera realtime dihentikan.")
        stop.assert_called_once()


class TestKameraDanStream(BasisInferensi):
    def test_daftar_kamera_menyertakan_kamera_aktif(self):
        class KameraPalsu:
            def __init__(self, idx, *args):
                self.idx = idx

            def isOpened(self):
                return self.idx == 1

            def release(self):
                pass

        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(running=True, camera_id=0)
        with mock.patch.object(inference_routes.cv2, "VideoCapture", KameraPalsu):
            data = self.client.get("/realtime/cameras").get_json()
        self.assertEqual(
            data["cameras"],
            [
                {"id": 0, "name": "Kamera Lokal (ID 0 - Sedang Aktif)"},
                {"id": 1, "name": "Kamera Lokal (ID 1)"},
            ],
        )

    def test_daftar_kamera_tanpa_perangkat(self):
        class KameraMati:
            def __init__(self, idx, *args):
                self.dilepas = 0

            def isOpened(self):
                return False

            def release(self):
                self.dilepas += 1

        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(running=False)
        with mock.patch.object(inference_routes.cv2, "VideoCapture", KameraMati):
            data = self.client.get("/realtime/cameras").get_json()
        self.assertEqual(data["cameras"], [])

    def test_video_feed_menolak_saat_kuota_penuh(self):
        slot = inference_routes.STREAM_SLOTS
        diperoleh = [slot.acquire(blocking=False) for _ in range(inference_engine.MAX_CONCURRENT_STREAMS)]
        try:
            resp = self.client.get("/video_feed")
            self.assertEqual(resp.status_code, 503)
            self.assertIn("Terlalu banyak stream", resp.get_json()["message"])
        finally:
            for ok in diperoleh:
                if ok:
                    slot.release()

    def test_video_feed_mengirim_frame_dan_melepas_slot(self):
        sebelum = inference_engine._ACTIVE_STREAM_CLIENTS
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(
                running=True, current_jpeg=b"\xff\xd8jpeg", frames_processed=5
            )
        resp = self.client.get("/video_feed", buffered=False)
        self.assertTrue(resp.mimetype.startswith("multipart/x-mixed-replace"))
        potongan = next(iter(resp.response))
        self.assertIn(b"--frame", potongan)
        self.assertIn(b"\xff\xd8jpeg", potongan)
        self.assertEqual(inference_engine._ACTIVE_STREAM_CLIENTS, sebelum + 1)

        resp.close()
        self.assertEqual(inference_engine._ACTIVE_STREAM_CLIENTS, sebelum)


class TestLogDeteksi(BasisInferensi):
    def setUp(self):
        super().setUp()
        core.DETECTION_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)

    def test_export_log(self):
        self.assertEqual(self.client.get("/realtime/export_log").status_code, 404)
        core.DETECTION_LOG_CSV.write_text(LOG_HEADER + "t,Kapsul,x,Bocor,90\n", encoding="utf-8")
        resp = self.client.get("/realtime/export_log")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("attachment", resp.headers["Content-Disposition"])
        self.assertIn(b"Bocor", resp.get_data())

    def test_clear_log(self):
        self.assertEqual(self.client.post("/realtime/clear_log").get_json()["message"], "Log deteksi sudah kosong.")
        core.DETECTION_LOG_CSV.write_text(LOG_HEADER, encoding="utf-8")
        resp = self.client.post("/realtime/clear_log")
        self.assertTrue(resp.get_json()["success"])
        self.assertFalse(core.DETECTION_LOG_CSV.exists())

    def test_clear_log_gagal(self):
        core.DETECTION_LOG_CSV.write_text(LOG_HEADER, encoding="utf-8")
        with mock.patch.object(Path, "unlink", side_effect=OSError("terkunci")):
            resp = self.client.post("/realtime/clear_log")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan internal", resp.get_json()["message"])


class TestPilihModel(BasisInferensi):
    def test_nama_kosong_dan_tidak_aman(self):
        resp = self.client.post("/model", json={"model_name": ""})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], "Nama model tidak boleh kosong.")

        resp = self.client.post("/model", json={"model_name": "../evil"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("karakter tidak valid", resp.get_json()["message"])

    def test_model_berhasil_dipilih(self):
        def muat(nama):
            core.CURRENT_MODEL_NAME = nama
            return True

        with mock.patch.object(core, "load_yolo_model", side_effect=muat):
            resp = self.client.post("/model", json={"model_name": "kapsul"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("'kapsul'", resp.get_json()["message"])
        self.assertEqual(resp.get_json()["model_name"], "kapsul")

    def test_model_gagal_dimuat(self):
        with mock.patch.object(core, "load_yolo_model", return_value=False):
            resp = self.client.post("/model", data={"model_name": "rusak"})
        self.assertEqual(resp.status_code, 500)
        self.assertIn("Gagal memuat model 'rusak'", resp.get_json()["message"])


class TestPrediksiGambar(BasisInferensi):
    def setUp(self):
        super().setUp()
        gambar = np.zeros((32, 32, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", gambar)
        self.jpeg = buf.tobytes() if ok else b""
        self.jpeg_valid = ok

    def kirim(self, nama="foto.jpg", isi=None):
        return self.client.post(
            "/realtime/predict-image",
            data={"image_file": (io.BytesIO(self.jpeg if isi is None else isi), nama)},
            content_type="multipart/form-data",
        )

    def test_berkas_tidak_ada_dan_nama_kosong(self):
        resp = self.client.post("/realtime/predict-image", data={}, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Pilih file gambar", resp.get_json()["message"])

        resp = self.kirim(nama="")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Nama file gambar kosong", resp.get_json()["message"])

    def test_format_tidak_didukung(self):
        resp = self.kirim(nama="foto.pdf")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("tidak didukung", resp.get_json()["message"])

    def test_byte_gambar_rusak(self):
        resp = self.kirim(isi=b"bukan gambar")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Gagal membaca", resp.get_json()["message"])

    def test_deteksi_sukses(self):
        if not self.jpeg_valid:
            self.skipTest("cv2.imencode tidak tersedia")
        core.LOADED_YOLO_MODEL = "model-tiruan"
        deteksi = [{"class": "Bocor", "confidence": 91.0}]
        with mock.patch.object(inference_routes, "_run_yolo_inference",
                               return_value=(deteksi, np.zeros((32, 32, 3), dtype=np.uint8))), \
                mock.patch.object(inference_routes, "enqueue_detection_log") as antre, \
                mock.patch.object(core, "ensure_model_loaded"):
            resp = self.kirim()
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["detections"], deteksi)
        self.assertTrue(data["image_base64"].startswith("data:image/jpeg;base64,"))
        self.assertIn("1 objek", data["message"])
        antre.assert_called_once()
        self.assertTrue(antre.call_args.args[2].startswith("image:"))

    def test_tanpa_objek_tidak_mencatat_log(self):
        if not self.jpeg_valid:
            self.skipTest("cv2.imencode tidak tersedia")
        with mock.patch.object(inference_routes, "_run_yolo_inference",
                               return_value=([], np.zeros((32, 32, 3), dtype=np.uint8))), \
                mock.patch.object(inference_routes, "enqueue_detection_log") as antre, \
                mock.patch.object(core, "ensure_model_loaded"):
            resp = self.kirim()
        self.assertEqual(resp.status_code, 200)
        self.assertIn("0 objek", resp.get_json()["message"])
        antre.assert_not_called()


class TestInferenceEngineLog(BasisInferensi):
    def setUp(self):
        super().setUp()
        core.DETECTION_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
        inference_engine.LOG_QUEUE.queue.clear()

    def test_draw_boxes_python_dan_telemetri(self):
        kotak = KotakPalsu([[1, 2, 20, 20], [5, 5, 30, 25]], [0.91, 0.55], [0, 2])
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        with mock.patch.object(inference_engine.rust_accel, "draw_boxes_bgr_inplace", return_value=False):
            deteksi = inference_engine._draw_boxes_inplace(frame, kotak, {0: "Bocor", 2: "Sobek"})
        self.assertEqual(deteksi, [{"class": "Bocor", "confidence": 91.0}, {"class": "Sobek", "confidence": 55.0}])
        self.assertNotEqual(frame.sum(), 0, "kotak/label digambar di frame")

        kosong = inference_engine._draw_boxes_inplace(frame, None, {})
        self.assertEqual(kosong, [])

    def test_draw_boxes_nama_tidak_dikenal(self):
        kotak = KotakPalsu([[0, 0, 10, 10]], [0.4], [9])
        deteksi = inference_engine._draw_boxes_inplace(np.zeros((20, 20, 3), dtype=np.uint8), kotak, {})
        self.assertEqual(deteksi[0]["class"], "Class 9")

    def test_tulis_csv_header_dan_append(self):
        inference_engine.log_detections_to_csv([], "m", "src")
        self.assertFalse(core.DETECTION_LOG_CSV.exists())

        inference_engine.log_detections_to_csv([{"class": "Bocor", "confidence": 90.0}], "m", "src")
        inference_engine.log_detections_to_csv([{"class": "Sobek", "confidence": 80.0}], "m", "src")
        isi = core.DETECTION_LOG_CSV.read_text(encoding="utf-8").splitlines()
        self.assertEqual(isi[0], "Timestamp,Model,Source,Class,Confidence(%)")
        self.assertEqual(len(isi), 3, "header hanya sekali")
        self.assertIn("Bocor", isi[1])
        self.assertIn("Sobek", isi[2])

    def test_enqueue_kosong_dan_pemrosesan_antrean(self):
        inference_engine.enqueue_detection_log([], "m", "src")
        inference_engine.enqueue_detection_log([{"class": "Bocor", "confidence": 77.0}], "m", "src")
        inference_engine.LOG_QUEUE.join()
        self.assertTrue(core.DETECTION_LOG_CSV.exists())
        self.assertIn("Bocor", core.DETECTION_LOG_CSV.read_text(encoding="utf-8"))

    def test_antrean_penuh_hanya_dicatat(self):
        with mock.patch.object(inference_engine.LOG_QUEUE, "put_nowait", side_effect=inference_engine.queue.Full):
            inference_engine.enqueue_detection_log([{"class": "Bocor", "confidence": 60.0}], "m", "src")

    def test_rotasi_log_dipangkas(self):
        dengan_header = LOG_HEADER + "".join(f"t,Kapsul,x,Kelas{i},90\n" for i in range(20))
        core.DETECTION_LOG_CSV.write_text(dengan_header, encoding="utf-8")
        with mock.patch.object(inference_engine, "MAX_LOG_BYTES", 10), \
                mock.patch.object(inference_engine, "LOG_KEEP_LINES", 5):
            inference_engine._rotate_log_if_needed()
        isi = core.DETECTION_LOG_CSV.read_text(encoding="utf-8").splitlines()
        self.assertEqual(isi[0], LOG_HEADER.strip(), "header dipertahankan sekali")
        self.assertEqual(len(isi), 6)
        self.assertIn("Kelas19", isi[-1])

    def test_rotasi_log_kecil_dan_file_kosong(self):
        core.DETECTION_LOG_CSV.write_text(LOG_HEADER + "t,Kapsul,x,Bocor,90\n", encoding="utf-8")
        inference_engine._rotate_log_if_needed()
        self.assertEqual(len(core.DETECTION_LOG_CSV.read_text(encoding="utf-8").splitlines()), 2)

        core.DETECTION_LOG_CSV.write_text("", encoding="utf-8")
        with mock.patch.object(inference_engine, "MAX_LOG_BYTES", -1):
            inference_engine._rotate_log_if_needed()
        self.assertEqual(core.DETECTION_LOG_CSV.read_text(encoding="utf-8"), "")

    def test_rotasi_log_error_hanya_dilaporkan(self):
        core.DETECTION_LOG_CSV.write_text(LOG_HEADER, encoding="utf-8")
        with mock.patch.object(Path, "read_text", side_effect=OSError("tidak bisa")):
            inference_engine._rotate_log_if_needed()
        self.assertTrue(core.DETECTION_LOG_CSV.exists())


class TestInferenceEngineModel(BasisInferensi):
    def setUp(self):
        super().setUp()
        gambar = np.zeros((32, 32, 3), dtype=np.uint8)
        self.frame = gambar
        core.LOADED_MODEL_EXT = ".pt"
        core.ACTIVE_DEVICE = "cpu"
        core.ACTIVE_DEVICE_NAME = "CPU"
        core.ACTIVE_HALF_PRECISION = False

    def hasil(self):
        return [HasilPalsu(KotakPalsu([[0, 0, 10, 10]], [0.9], [0]), {0: "Bocor"})]

    def test_inferensi_dengan_gambar_berkotak(self):
        model = ModelPalsu(hasil=self.hasil())
        core.LOADED_YOLO_MODEL = model
        deteksi, frame = inference_engine._run_yolo_inference(self.frame, 0.3, 0.5)
        self.assertEqual(deteksi, [{"class": "Bocor", "confidence": 90.0}])
        self.assertIsNot(frame, self.frame, "frame anotasi adalah salinan")
        self.assertEqual(model.panggilan[0]["conf"], 0.3)
        self.assertEqual(model.panggilan[0]["imgsz"], 320)

    def test_inferensi_tanpa_gambar_hasil(self):
        core.LOADED_YOLO_MODEL = ModelPalsu(hasil=[])
        deteksi, frame = inference_engine._run_yolo_inference(self.frame, 0.3, 0.5)
        self.assertEqual(deteksi, [])
        self.assertIs(frame, self.frame)

    def test_inferensi_draw_boxes_false(self):
        kotak = KotakPalsu([[0, 0, 10, 10]], [0.8], [0])
        core.LOADED_YOLO_MODEL = ModelPalsu(hasil=[HasilPalsu(kotak, {0: "Bocor"})])
        deteksi, frame = inference_engine._run_yolo_inference(self.frame, 0.3, 0.5, draw_boxes=False)
        self.assertEqual(deteksi, [{"class": "Bocor", "confidence": 80.0}])
        self.assertIs(frame, self.frame)
        self.assertEqual(self.frame.sum(), 0, "frame asli tidak diubah")

    def test_model_belum_dimuat(self):
        core.LOADED_YOLO_MODEL = None
        deteksi, frame = inference_engine._run_yolo_inference(self.frame, 0.3, 0.5)
        self.assertEqual(deteksi, [])
        self.assertIs(frame, self.frame)

    def test_error_inferensi_ditangkap(self):
        core.LOADED_YOLO_MODEL = ModelPalsu(error=RuntimeError("meledak"))
        deteksi, frame = inference_engine._run_yolo_inference(self.frame, 0.3, 0.5)
        self.assertEqual(deteksi, [])
        self.assertIs(frame, self.frame)

    def test_cuda_gagal_fallback_ke_cpu(self):
        panggilan = {"n": 0}

        class ModelCuda:
            def predict(self, frame, **kwargs):
                panggilan["n"] += 1
                if panggilan["n"] == 1:
                    raise RuntimeError("CUDA out of memory")
                return [HasilPalsu(KotakPalsu([[0, 0, 5, 5]], [0.9], [0]), {0: "Bocor"})]

            def to(self, device):
                panggilan["device"] = device

        core.ACTIVE_DEVICE = "cuda:0"
        core.LOADED_YOLO_MODEL = ModelCuda()
        with mock.patch.object(core, "is_cuda_available", return_value=True), \
                mock.patch.object(core, "set_active_device") as set_device:
            deteksi, _ = inference_engine._run_yolo_inference(self.frame, 0.3, 0.5)
        self.assertEqual(deteksi, [{"class": "Bocor", "confidence": 90.0}])
        self.assertEqual(panggilan["device"], "cpu")
        set_device.assert_called_once_with("cpu", "CPU (Fallback)", False)


class TestThreadedCamera(BasisInferensi):
    def tearDown(self):
        self.capture = getattr(self, "capture", None)
        if self.capture is not None:
            self.capture.release()

    def test_sumber_video_berkas(self):
        video = tulis_video(helpers.SESSION_ROOT / "kam" / "klip.avi")
        self.capture = inference_engine.ThreadedCameraCapture(str(video))
        self.assertTrue(self.capture.isOpened())
        self.assertTrue(self.capture.is_file_source)
        self.assertGreater(self.capture.frame_interval, 0)
        ok, frame = self.capture.read(timeout=2.0)
        self.assertTrue(ok)
        self.assertIsNotNone(frame)
        self.assertFalse(self.capture.is_finished())

    def test_sumber_tidak_bisa_dibuka(self):
        self.capture = inference_engine.ThreadedCameraCapture(str(helpers.SESSION_ROOT / "hilang.avi"))
        self.assertFalse(self.capture.isOpened())
        self.assertEqual(self.capture.read(timeout=0.05), (False, None))
        self.assertTrue(self.capture.is_finished())

    def test_kamera_integer_dan_release(self):
        class CapturePalsu:
            def __init__(self, *args):
                self.frames = 0
                self.props = []

            def isOpened(self):
                return True

            def read(self):
                self.frames += 1
                return True, np.zeros((8, 8, 3), dtype=np.uint8)

            def set(self, prop, value):
                self.props.append((prop, value))
                return True

            def get(self, prop):
                return 30.0

            def release(self):
                pass

        with mock.patch.object(inference_engine.cv2, "VideoCapture", CapturePalsu):
            self.capture = inference_engine.ThreadedCameraCapture(0)
            self.assertFalse(self.capture.is_file_source)
            ok, frame = self.capture.read(timeout=1.0)
            self.assertTrue(ok)
            self.assertIsNotNone(frame)

        self.capture.release()
        self.assertFalse(self.capture.running)
        self.assertEqual(self.capture.read(timeout=0.05), (False, None))

    def test_stream_mjpeg_berhenti_dari_idle(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(running=False, current_jpeg=None)
        with mock.patch.object(inference_engine, "STREAM_IDLE_TIMEOUT", 0):
            generator = inference_engine.generate_mjpeg_stream()
            with self.assertRaises(StopIteration):
                next(generator)

    def test_stream_mjpeg_mengirim_jpeg(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(running=True, current_jpeg=b"JPEG", frames_processed=2)
        generator = inference_engine.generate_mjpeg_stream()
        potongan = next(generator)
        self.assertIn(b"JPEG", potongan)
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(running=False)
        with mock.patch.object(inference_engine, "STREAM_IDLE_TIMEOUT", 0):
            with self.assertRaises(StopIteration):
                next(generator)


class TestWorkerRealtime(BasisInferensi):
    def setUp(self):
        super().setUp()
        inference_engine.REALTIME_THREAD = None
        inference_engine.REALTIME_CAPTURE = None
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.update(running=False, last_error=None)

    def test_sudah_berjalan(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE["running"] = True
        self.assertEqual(inference_engine.start_realtime_worker(0), "already_running")

    def test_start_lalu_stop(self):
        selesai = threading.Event()

        def loop_palsu(camera_id):
            with core.REALTIME_FRAME_COND:
                core.REALTIME_STATE["running"] = False
                core.REALTIME_FRAME_COND.notify_all()
            selesai.set()

        with mock.patch.object(inference_engine, "_realtime_loop", loop_palsu):
            self.assertEqual(inference_engine.start_realtime_worker(0), "started")
            self.assertTrue(selesai.wait(2.0))
            inference_engine.stop_realtime_worker()
        self.assertIsNone(inference_engine.REALTIME_THREAD)
        self.assertFalse(core.REALTIME_STATE["running"])

    def test_worker_lama_belum_berhenti_dan_gagal_dilepas(self):
        class ThreadMatiSuri:
            def is_alive(self):
                return True

            def join(self, timeout=None):
                pass

        class CapturePalsu:
            dilepas = 0

            def release(self):
                CapturePalsu.dilepas += 1

        inference_engine.REALTIME_THREAD = ThreadMatiSuri()
        inference_engine.REALTIME_CAPTURE = CapturePalsu()
        self.assertEqual(inference_engine.start_realtime_worker(1), "busy")
        self.assertEqual(CapturePalsu.dilepas, 1)
        self.assertIn("belum selesai dilepas", core.REALTIME_STATE["last_error"])
        self.assertFalse(core.REALTIME_STATE["running"])

    def test_stop_melepas_capture_bila_thread_bandel(self):
        class ThreadMatiSuri:
            def is_alive(self):
                return True

            def join(self, timeout=None):
                pass

        class CapturePalsu:
            dilepas = 0

            def release(self):
                CapturePalsu.dilepas += 1

        inference_engine.REALTIME_THREAD = ThreadMatiSuri()
        inference_engine.REALTIME_CAPTURE = CapturePalsu()
        self.assertTrue(inference_engine.stop_realtime_worker())
        self.assertEqual(CapturePalsu.dilepas, 1)
        self.assertIsNone(inference_engine.REALTIME_THREAD)


class TestStreamClients(unittest.TestCase):
    def test_hitung_klien_stream_tidak_negatif(self):
        awal = inference_engine._ACTIVE_STREAM_CLIENTS
        inference_engine.inc_stream_clients()
        self.assertEqual(inference_engine._ACTIVE_STREAM_CLIENTS, awal + 1)
        inference_engine.dec_stream_clients()
        inference_engine.dec_stream_clients()
        self.assertEqual(inference_engine._ACTIVE_STREAM_CLIENTS, awal)


if __name__ == "__main__":
    unittest.main()
