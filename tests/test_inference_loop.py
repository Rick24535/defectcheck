"""Test loop realtime, writer log, dan loop MJPEG di src/inference_engine.py.

Kamera/model selalu palsu: `ThreadedCameraCapture` diganti antrean frame numpy dan
`_run_yolo_inference` diganti fungsi stub, jadi tidak ada kamera fisik atau model .pt.
"""

import queue
import sys
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import helpers
import core
import inference_engine
from test_inference_api import HasilPalsu, KotakPalsu, ModelPalsu

FRAME = np.full((48, 64, 3), 120, dtype=np.uint8)


class CaptureAntrian:
    """Pengganti `ThreadedCameraCapture` yang mengembalikan frame dari antrean."""

    def __init__(self, frames=(), buka=True, selesai=False, berhenti_saat_habis=False):
        self.frames = deque(frames)
        self.buka = buka
        self.selesai = selesai
        self.berhenti_saat_habis = berhenti_saat_habis
        self.dilepas = False
        self.dibaca = 0

    def isOpened(self):
        return self.buka

    def is_finished(self):
        return self.selesai

    def read(self):
        self.dibaca += 1
        if self.frames:
            frame = self.frames.popleft()
            if not self.frames and self.berhenti_saat_habis:
                with core.REALTIME_LOCK:
                    core.REALTIME_STATE["running"] = False
            return frame
        return False, None

    def release(self):
        self.dilepas = True


class BasisLoop(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self._simpan_core = {
            nama: getattr(core, nama)
            for nama in (
                "LOADED_YOLO_MODEL",
                "LOADED_MODEL_EXT",
                "CURRENT_MODEL_NAME",
                "ACTIVE_DEVICE",
                "ACTIVE_DEVICE_NAME",
                "ACTIVE_HALF_PRECISION",
                "torch",
            )
        }
        self._simpan_realtime = dict(core.REALTIME_STATE)
        self._simpan_engine = {
            nama: getattr(inference_engine, nama)
            for nama in ("REALTIME_THREAD", "REALTIME_CAPTURE", "MAX_MISSED_FRAMES")
        }
        self.addCleanup(self.pulihkan)

    def pulihkan(self):
        for nama, nilai in self._simpan_core.items():
            setattr(core, nama, nilai)
        for nama, nilai in self._simpan_engine.items():
            setattr(inference_engine, nama, nilai)
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.clear()
            core.REALTIME_STATE.update(self._simpan_realtime)

    def jalankan_loop(self, capture, inferensi=None, timeout=5.0, camera_id="video.mp4"):
        """Jalankan `_realtime_loop` di thread lalu pastikan thread berhenti sendiri."""
        with core.REALTIME_LOCK:
            core.REALTIME_STATE["running"] = True
        inferensi = inferensi or (lambda *a, **k: ([], FRAME.copy()))
        with mock.patch.object(inference_engine, "ThreadedCameraCapture", return_value=capture):
            with mock.patch.object(inference_engine, "_run_yolo_inference", side_effect=inferensi):
                thread = threading.Thread(
                    target=inference_engine._realtime_loop, args=(camera_id,), daemon=True
                )
                thread.start()
                thread.join(timeout)
        self.assertFalse(thread.is_alive(), "loop realtime tidak berhenti sendiri")
        return capture


class TestRealtimeLoop(BasisLoop):
    def test_kamera_gagal_dibuka_mencatat_error(self):
        capture = self.jalankan_loop(CaptureAntrian(buka=False))

        self.assertFalse(capture.dilepas)
        with core.REALTIME_LOCK:
            self.assertFalse(core.REALTIME_STATE["running"])
            self.assertIn("tidak dapat dibuka", core.REALTIME_STATE["last_error"])

    def test_frame_dengan_deteksi_dilog_dan_state_diperbarui(self):
        deteksi = [{"class": "Bocor", "confidence": 91.5}]
        capture = CaptureAntrian(
            [(True, FRAME.copy()), (True, FRAME.copy())], berhenti_saat_habis=True
        )

        jam = iter([1000.0, 1000.5])
        with mock.patch.object(inference_engine, "enqueue_detection_log") as catat:
            # Waktu dipaksa naik agar FPS tidak nol saat dua frame jatuh di tick jam yang sama.
            with mock.patch.object(
                inference_engine.time, "time", side_effect=lambda: next(jam, 1001.0)
            ):
                self.jalankan_loop(capture, inferensi=lambda *a, **k: (deteksi, FRAME.copy()))

        self.assertTrue(capture.dilepas)
        self.assertEqual(catat.call_count, 1)
        self.assertEqual(catat.call_args[0][0], deteksi)
        with core.REALTIME_LOCK:
            self.assertEqual(core.REALTIME_STATE["frames_processed"], 2)
            self.assertEqual(core.REALTIME_STATE["detections"], deteksi)
            self.assertGreater(core.REALTIME_STATE["fps"], 0)
            self.assertIsNone(core.REALTIME_STATE["last_error"])

    def test_timestamp_kembar_tidak_mematikan_loop(self):
        # BUG-04: dua frame bisa berbagi time.time() yang sama (resolusi jam Windows).
        # Perhitungan FPS tidak boleh membagi nol sampai thread realtime mati diam-diam.
        capture = CaptureAntrian(
            [(True, FRAME.copy()), (True, FRAME.copy())], berhenti_saat_habis=True
        )

        with mock.patch.object(inference_engine, "enqueue_detection_log"):
            with mock.patch.object(inference_engine.time, "time", return_value=1000.0):
                self.jalankan_loop(capture)

        self.assertTrue(capture.dilepas)
        with core.REALTIME_LOCK:
            self.assertEqual(core.REALTIME_STATE["frames_processed"], 2)
            self.assertEqual(core.REALTIME_STATE["fps"], 0.0)
            self.assertIsNone(core.REALTIME_STATE["last_error"])

    def test_stream_klien_memakai_jpeg_cache_pada_frame_genap(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE["running"] = True
        capture = CaptureAntrian(
            [(True, FRAME.copy()) for _ in range(3)], berhenti_saat_habis=True
        )

        with mock.patch.object(inference_engine, "_ACTIVE_STREAM_CLIENTS", 1):
            with mock.patch.object(
                inference_engine, "_run_yolo_inference", return_value=([], FRAME.copy())
            ) as inferensi:
                with mock.patch.object(inference_engine, "ThreadedCameraCapture", return_value=capture):
                    thread = threading.Thread(
                        target=inference_engine._realtime_loop, args=("video.mp4",), daemon=True
                    )
                    thread.start()
                    thread.join(5)

        self.assertFalse(thread.is_alive())
        self.assertEqual(inferensi.call_count, 2, "frame genap memakai cache, bukan inferensi baru")
        with core.REALTIME_LOCK:
            self.assertEqual(core.REALTIME_STATE["frames_processed"], 3)

    def test_deteksi_hilang_direset_setelah_hysteresis(self):
        hasil = [([{"class": "Bocor", "confidence": 80.0}], FRAME.copy())] + [
            ([], FRAME.copy()) for _ in range(3)
        ]
        capture = CaptureAntrian(
            [(True, FRAME.copy()) for _ in range(4)], berhenti_saat_habis=True
        )
        urutan = iter(hasil)

        with mock.patch.object(inference_engine, "EMPTY_RESET_SECONDS", 0.0):
            with mock.patch.object(inference_engine, "enqueue_detection_log") as catat:
                self.jalankan_loop(capture, inferensi=lambda *a, **k: next(urutan))

        self.assertEqual(catat.call_count, 1, "objek yang sama tidak boleh dicatat berulang")

    def test_frame_tidak_tersedia_di_bawah_batas_dilewati(self):
        capture = CaptureAntrian()
        capture.selesai = False
        with core.REALTIME_LOCK:
            core.REALTIME_STATE["running"] = True

        def hentikan():
            for _ in range(200):
                if capture.dibaca >= 2:
                    break
                time.sleep(0.005)
            with core.REALTIME_LOCK:
                core.REALTIME_STATE["running"] = False

        with mock.patch.object(inference_engine, "ThreadedCameraCapture", return_value=capture):
            thread = threading.Thread(
                target=inference_engine._realtime_loop, args=("video.mp4",), daemon=True
            )
            thread.start()
            hentikan()
            thread.join(5)

        self.assertFalse(thread.is_alive())
        self.assertTrue(capture.dilepas)

    def test_batas_missed_frames_menghasilkan_stop_reason(self):
        capture = CaptureAntrian()
        capture.selesai = False
        with mock.patch.object(inference_engine, "MAX_MISSED_FRAMES", 1):
            self.jalankan_loop(capture)

        with core.REALTIME_LOCK:
            self.assertIn("Tidak ada frame baru", core.REALTIME_STATE["last_error"])

    def test_sumber_berhenti_mengirim_frame(self):
        capture = CaptureAntrian(selesai=True)
        self.jalankan_loop(capture)

        with core.REALTIME_LOCK:
            self.assertEqual(core.REALTIME_STATE["running"], False)
            self.assertIn("berhenti mengirim frame", core.REALTIME_STATE["last_error"])

    def test_cuda_pulih_dicoba_saat_model_cpu(self):
        core.ACTIVE_DEVICE = "cpu"
        capture = CaptureAntrian(buka=False)
        with mock.patch.object(core, "is_cuda_available", return_value=True):
            with mock.patch.object(core, "load_yolo_model") as muat:
                with mock.patch.object(
                    core, "get_loaded_model_tuple", return_value=(object(), "Kapsul_best")
                ):
                    with self.assertLogs("inference_engine", level="INFO") as log:
                        self.jalankan_loop(capture)
        self.assertTrue(muat.called)
        self.assertIn("CUDA tersedia kembali", log.output[0])


class TestWriterLog(BasisLoop):
    def test_worker_berhenti_pada_sentinel(self):
        # Antrean lokal: worker global dari test lain bisa mencuri sentinel bila memakai LOG_QUEUE asli.
        antrean = queue.Queue()
        antrean.put(None)
        with mock.patch.object(inference_engine, "LOG_QUEUE", antrean):
            worker = threading.Thread(target=inference_engine._log_writer_worker, daemon=True)
            worker.start()
            worker.join(2)
        self.assertFalse(worker.is_alive())

    def test_worker_mencatat_error_tanpa_mati(self):
        antrean = queue.Queue()
        antrean.put(([{"class": "Bocor", "confidence": 1.0}], "m", "s"))
        antrean.put(None)
        with mock.patch.object(
            inference_engine, "LOG_QUEUE", antrean
        ), mock.patch.object(
            inference_engine, "log_detections_to_csv", side_effect=RuntimeError("disk penuh")
        ):
            worker = threading.Thread(target=inference_engine._log_writer_worker, daemon=True)
            with self.assertLogs("inference_engine", level="ERROR") as log:
                worker.start()
                worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertIn("Gagal menulis log deteksi", log.output[0])

    def test_rotasi_mempertahankan_header(self):
        log = core.DETECTION_LOG_CSV
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "Timestamp,Model,Source,Class,Confidence(%)\n", encoding="utf-8"
        )
        with mock.patch.object(inference_engine, "MAX_LOG_BYTES", 0):
            with self.assertLogs("inference_engine", level="INFO") as catatan:
                inference_engine._rotate_log_if_needed()
        self.assertEqual(
            log.read_text(encoding="utf-8"), "Timestamp,Model,Source,Class,Confidence(%)\n"
        )
        self.assertIn("Log deteksi dirotasi", catatan.output[0])

    def test_rotasi_file_kosong_dilewati(self):
        log = core.DETECTION_LOG_CSV
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("", encoding="utf-8")
        with mock.patch.object(inference_engine, "MAX_LOG_BYTES", -1):
            inference_engine._rotate_log_if_needed()
        self.assertTrue(log.exists())

    def test_rotasi_gagal_dicatat(self):
        log = core.DETECTION_LOG_CSV
        log.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(inference_engine, "MAX_LOG_BYTES", -1):
            with self.assertLogs("inference_engine", level="ERROR") as catatan:
                inference_engine._rotate_log_if_needed()
        self.assertIn("Gagal merotasi log deteksi", catatan.output[0])

    def test_tulis_csv_gagal_dicatat(self):
        core.DETECTION_LOG_CSV.mkdir(parents=True, exist_ok=True)
        with self.assertLogs("inference_engine", level="ERROR") as catatan:
            inference_engine.log_detections_to_csv(
                [{"class": "Bocor", "confidence": 10.0}], "model", "video"
            )
        self.assertIn("Gagal menulis CSV deteksi", catatan.output[0])


class TestInferensiEngine(BasisLoop):
    def set_model(self, model, ext=".pt"):
        core.LOADED_YOLO_MODEL = model
        core.LOADED_MODEL_EXT = ext

    def test_quantize_dipakai_untuk_pt_cuda_half(self):
        model = ModelPalsu(hasil=[HasilPalsu(KotakPalsu([[1, 1, 5, 5]], [0.9], [0]), {0: "Bocor"})])
        self.set_model(model)
        core.ACTIVE_DEVICE = "cuda:0"
        core.ACTIVE_HALF_PRECISION = True
        with mock.patch.object(core, "is_cuda_available", return_value=True):
            _, frame = inference_engine._run_yolo_inference(FRAME.copy(), 0.3, 0.5, draw_boxes=False)

        self.assertEqual(model.panggilan[0]["quantize"], 16)
        self.assertEqual(model.panggilan[0]["imgsz"], 480)
        self.assertEqual(frame.shape, FRAME.shape)

    def test_tanpa_torch_memakai_nullcontext(self):
        model = ModelPalsu(hasil=[HasilPalsu(KotakPalsu([[1, 1, 5, 5]], [0.9], [0]), {0: "Bocor"})])
        self.set_model(model)
        core.torch = None

        deteksi, _ = inference_engine._run_yolo_inference(FRAME.copy(), 0.3, 0.5, draw_boxes=False)

        self.assertEqual(deteksi, [{"class": "Bocor", "confidence": 90.0}])

    def test_gagal_pindah_ke_cpu_tetap_fallback(self):
        model = ModelPalsu(hasil=[HasilPalsu(KotakPalsu([], [], []), {0: "Bocor"})])
        asli_predict = model.predict
        panggilan = {"n": 0}

        def predict(frame, **kwargs):
            panggilan["n"] += 1
            if panggilan["n"] == 1:
                raise RuntimeError("CUDA habis")
            return asli_predict(frame, **kwargs)

        model.predict = predict
        model.to = mock.Mock(side_effect=RuntimeError("tidak bisa pindah"))
        self.set_model(model)
        core.ACTIVE_DEVICE = "cuda:0"

        with mock.patch.object(core, "is_cuda_available", return_value=True):
            with mock.patch.object(core, "set_active_device") as set_device:
                with self.assertLogs("inference_engine", level="WARNING") as log:
                    deteksi, frame = inference_engine._run_yolo_inference(FRAME.copy(), 0.25, 0.45)

        self.assertTrue(any("Gagal memindahkan model ke CPU" in baris for baris in log.output))
        set_device.assert_called_once_with("cpu", "CPU (Fallback)", False)
        self.assertEqual(deteksi, [])
        self.assertEqual(frame.shape, FRAME.shape)

    def test_tanpa_kotak_memakai_frame_asli(self):
        model = ModelPalsu(hasil=[HasilPalsu(KotakPalsu([], [], []), {0: "Bocor"})])
        self.set_model(model, ext=".onnx")

        deteksi, frame = inference_engine._run_yolo_inference(FRAME.copy(), 0.25, 0.45)

        self.assertEqual(deteksi, [])
        self.assertEqual(frame.shape, FRAME.shape)


class TestMjpegStream(BasisLoop):
    def test_kirim_frame_lalu_idle_timeout(self):
        with core.REALTIME_LOCK:
            core.REALTIME_STATE["running"] = True
            core.REALTIME_STATE["current_jpeg"] = b"jpeg-uji"
            core.REALTIME_STATE["frames_processed"] = 1

        stream = inference_engine.generate_mjpeg_stream()
        pertama = next(stream)
        self.assertIn(b"jpeg-uji", pertama)

        def matikan():
            time.sleep(0.2)
            with core.REALTIME_LOCK:
                core.REALTIME_STATE["running"] = False

        threading.Thread(target=matikan, daemon=True).start()
        with mock.patch.object(inference_engine, "STREAM_IDLE_TIMEOUT", 0):
            sisa = list(stream)
        self.assertEqual(sisa, [])


if __name__ == "__main__":
    unittest.main()
