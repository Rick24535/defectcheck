import contextlib
import csv
import logging
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

import core
import rust_accel

logger = logging.getLogger(__name__)

REALTIME_THREAD = None
REALTIME_CAPTURE = None
# Jumlah kegagalan baca berturut-turut (~1 detik per percobaan) sebelum sumber dianggap mati.
MAX_MISSED_FRAMES = 10
# Lama sumber harus benar-benar kosong sebelum daftar kelas yang sudah tercatat di-reset.
# Tanpa jeda ini, deteksi yang berkedip 1-2 frame membuat objek yang sama tercatat
# ulang sebagai event baru (KPI dashboard jadi overcount).
EMPTY_RESET_SECONDS = 2.0
# Batas ukuran log deteksi sebelum dipangkas agar tidak tumbuh tanpa batas.
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_KEEP_LINES = 20000
# Antrean penulisan log: loop inference menyerahkan event ke thread penulis agar
# I/O file (termasuk rotasi) tidak memblokir akuisisi frame / inference.
LOG_QUEUE: "queue.Queue" = queue.Queue(maxsize=500)
_LOG_WRITER_LOCK = threading.Lock()
_LOG_WRITER_STARTED = False
# Batas generator MJPEG yang boleh hidup bersamaan, supaya start/stop berulang
# tidak menumpuk request/thread di server.
MAX_CONCURRENT_STREAMS = 4
# Generator MJPEG berhenti sendiri bila tidak ada frame baru selama ini (detik),
# sehingga koneksi klien ditutup dan thread server tidak menggantung.
STREAM_IDLE_TIMEOUT = 3.0
_STREAM_CLIENTS_LOCK = threading.Lock()
_ACTIVE_STREAM_CLIENTS = 0

_BOX_PALETTE = (
    (56, 56, 255),
    (56, 200, 56),
    (255, 160, 40),
    (0, 210, 255),
    (220, 70, 220),
    (255, 100, 100),
)


def _draw_boxes_inplace(frame, boxes, names: dict) -> list[dict]:
    """Gambar bounding box & label ringan memakai OpenCV dan kumpulkan list deteksi."""
    detections_list: list[dict] = []
    if boxes is None or len(boxes) == 0:
        return detections_list

    xyxy_arr = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
    conf_arr = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
    cls_arr = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

    img_h, img_w = frame.shape[:2]
    xyxy_i32 = xyxy_arr.astype(np.int32)
    cls_i32 = cls_arr.astype(np.int32)
    rust_drawn = rust_accel.draw_boxes_bgr_inplace(frame, xyxy_i32, cls_i32)

    for idx in range(len(xyxy_arr)):
        cls_id = int(cls_i32[idx])
        name = names.get(cls_id, f"Class {cls_id}") if isinstance(names, dict) else f"Class {cls_id}"
        conf_score = float(conf_arr[idx])
        detections_list.append({"class": name, "confidence": round(conf_score * 100, 1)})

        x1, y1, x2, y2 = (
            max(0, min(img_w - 1, int(xyxy_i32[idx][0]))),
            max(0, min(img_h - 1, int(xyxy_i32[idx][1]))),
            max(0, min(img_w - 1, int(xyxy_i32[idx][2]))),
            max(0, min(img_h - 1, int(xyxy_i32[idx][3]))),
        )
        color = _BOX_PALETTE[cls_id % len(_BOX_PALETTE)]
        if not rust_drawn:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf_score:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty_top = max(0, y1 - th - 6)
        cv2.rectangle(frame, (x1, ty_top), (min(img_w - 1, x1 + tw + 6), ty_top + th + 6), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 3, ty_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return detections_list


def _rotate_log_if_needed() -> None:
    """Pangkas log deteksi bila melebihi MAX_LOG_BYTES, sisakan LOG_KEEP_LINES baris terakhir."""
    try:
        if core.DETECTION_LOG_CSV.stat().st_size <= MAX_LOG_BYTES:
            return
        lines = core.DETECTION_LOG_CSV.read_text(encoding="utf-8").splitlines()
        if not lines:
            return
        header = lines[0]
        kept = lines[-LOG_KEEP_LINES:]
        if kept and kept[0].startswith("Timestamp"):
            kept = kept[1:]
        tmp_path = core.DETECTION_LOG_CSV.with_suffix(".csv.tmp")
        tmp_path.write_text("\n".join([header] + kept) + "\n", encoding="utf-8")
        tmp_path.replace(core.DETECTION_LOG_CSV)
        logger.info(
            f"Log deteksi dirotasi: disisakan {len(kept)} baris terakhir dari {len(lines) - 1} baris."
        )
    except Exception as e:
        logger.error(f"Gagal merotasi log deteksi: {core.sanitize_log(e)}")


def _log_writer_worker() -> None:
    """Menulis antrean log deteksi ke CSV di thread terpisah."""
    while True:
        item = LOG_QUEUE.get()
        try:
            if item is None:
                return
            detections_list, model_name, source = item
            log_detections_to_csv(detections_list, model_name, source)
        except Exception as e:
            logger.error(f"Gagal menulis log deteksi: {core.sanitize_log(e)}")
        finally:
            LOG_QUEUE.task_done()

def enqueue_detection_log(detections_list: list, model_name: str, source: str) -> None:
    """Masukkan event deteksi ke antrean log tanpa memblokir pemanggil."""
    global _LOG_WRITER_STARTED
    if not detections_list:
        return
    with _LOG_WRITER_LOCK:
        if not _LOG_WRITER_STARTED:
            threading.Thread(
                target=_log_writer_worker, daemon=True, name="detection-log-writer"
            ).start()
            _LOG_WRITER_STARTED = True
    try:
        LOG_QUEUE.put_nowait((list(detections_list), model_name, source))
    except queue.Full:
        logger.warning(
            "Antrean log deteksi penuh; sebagian event tidak dicatat ke CSV."
        )

def log_detections_to_csv(detections_list: list, model_name: str, source: str):
    if not detections_list:
        return
    file_exists = core.DETECTION_LOG_CSV.exists()
    try:
        with open(core.DETECTION_LOG_CSV, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(
                    ["Timestamp", "Model", "Source", "Class", "Confidence(%)"]
                )
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            for det in detections_list:
                writer.writerow(
                    [timestamp, model_name, source, det["class"], det["confidence"]]
                )
        _rotate_log_if_needed()
    except Exception as e:
        logger.error(f"Gagal menulis CSV deteksi: {core.sanitize_log(e)}")


def _run_yolo_inference(
    frame, conf_val: float, iou_val: float, draw_boxes: bool = True
) -> tuple[list, object]:
    """Run YOLO predict on a single frame; return (detections_list, annotated_frame)."""
    detections_list = []
    t0 = time.perf_counter()
    fallback_to_cpu = False
    try:
        use_cuda = core.ACTIVE_DEVICE.startswith("cuda") and core.is_cuda_available()
        is_pt_model = core.LOADED_MODEL_EXT == ".pt"
        device_target = 0 if use_cuda else "cpu"
        imgsz_target = 480 if use_cuda else 320
        quantize_target = 16 if (is_pt_model and use_cuda and core.ACTIVE_HALF_PRECISION) else None

        predict_kwargs = {
            "conf": conf_val,
            "iou": iou_val,
            "device": device_target,
            "imgsz": imgsz_target,
            "max_det": 50,
            "verbose": False,
        }
        if quantize_target is not None:
            predict_kwargs["quantize"] = quantize_target

        with core.MODEL_LOCK:
            if core.LOADED_YOLO_MODEL is None:
                return detections_list, frame
            infer_ctx = (
                core.torch.inference_mode()
                if core.torch is not None
                else contextlib.nullcontext()
            )
            with infer_ctx:
                try:
                    results = core.LOADED_YOLO_MODEL.predict(frame, **predict_kwargs)
                except Exception as cuda_infer_err:
                    if use_cuda:
                        logger.warning(
                            f"CUDA inference failed ({core.sanitize_log(cuda_infer_err)}), falling back to CPU."
                        )
                        if is_pt_model:
                            try:
                                core.LOADED_YOLO_MODEL.to("cpu")
                            except Exception as cpu_err:
                                logger.warning(
                                    f"Gagal memindahkan model ke CPU: {core.sanitize_log(cpu_err)}"
                                )
                        fallback_to_cpu = True
                        results = core.LOADED_YOLO_MODEL.predict(
                            frame,
                            conf=conf_val,
                            iou=iou_val,
                            device="cpu",
                            imgsz=320,
                            max_det=50,
                            verbose=False,
                        )
                    else:
                        raise

        if fallback_to_cpu:
            core.set_active_device("cpu", "CPU (Fallback)", False)

        if not results:
            return detections_list, frame

        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            if draw_boxes:
                annotated_frame = frame.copy()
                detections_list = _draw_boxes_inplace(annotated_frame, boxes, results[0].names)
            else:
                annotated_frame = frame
                names = results[0].names
                cls_arr = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)
                conf_arr = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
                for idx in range(len(cls_arr)):
                    cls_id = int(cls_arr[idx])
                    name = names.get(cls_id, f"Class {cls_id}") if isinstance(names, dict) else f"Class {cls_id}"
                    detections_list.append({"class": name, "confidence": round(float(conf_arr[idx]) * 100, 1)})
        else:
            annotated_frame = frame

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        with core.REALTIME_LOCK:
            core.REALTIME_STATE["inference_ms"] = infer_ms
            core.REALTIME_STATE["device"] = core.ACTIVE_DEVICE
            core.REALTIME_STATE["device_name"] = core.ACTIVE_DEVICE_NAME
            core.REALTIME_STATE["half"] = core.ACTIVE_HALF_PRECISION

        return detections_list, annotated_frame
    except Exception as infer_err:
        logger.error(f"Inference error: {core.sanitize_log(infer_err)}")
        return detections_list, frame


class ThreadedCameraCapture:
    """Decouples camera hardware acquisition from the main inference pipeline."""

    def __init__(self, camera_id: int | str):
        self.camera_id = camera_id
        self.is_file_source = isinstance(camera_id, str)
        self.frame_interval = 0.0
        if isinstance(camera_id, int):
            self.capture = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
            if not self.capture.isOpened():
                self.capture.release()
                self.capture = cv2.VideoCapture(camera_id)
        else:
            self.capture = cv2.VideoCapture(camera_id)

        if self.capture.isOpened():
            if self.is_file_source:
                # Berkas video dibaca sesuai FPS aslinya agar durasi tetap real time.
                source_fps = self.capture.get(cv2.CAP_PROP_FPS)
                if not source_fps or source_fps <= 1 or source_fps > 240:
                    source_fps = 30.0
                self.frame_interval = 1.0 / float(source_fps)
            else:
                self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                # DirectShow sering me-reset FOURCC/FPS saat resolusi diubah;
                # terapkan ulang MJPG & FPS setelah width/height agar tidak jatuh ke YUY2.
                self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.capture.set(cv2.CAP_PROP_FPS, 30)

        self.success, self.frame = self.capture.read() if self.capture.isOpened() else (False, None)
        self.running = self.capture.isOpened()
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.frame_id = 1 if (self.success and self.frame is not None) else 0
        self._last_frame_id = 0
        self.thread = threading.Thread(target=self._worker, daemon=True) if self.running else None
        if self.thread:
            self.thread.start()

    def _worker(self):
        while True:
            with self.cond:
                if not self.running:
                    break
            read_started = time.time()
            success, frame = self.capture.read()
            if not success and isinstance(self.camera_id, str):
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = self.capture.read()
            with self.cond:
                if not self.running:
                    break
                self.success = success
                if success and frame is not None:
                    self.frame = frame
                    self.frame_id += 1
                if not success:
                    self.running = False
                self.cond.notify_all()
            if not success:
                break
            if self.frame_interval:
                time.sleep(max(0.0, self.frame_interval - (time.time() - read_started)))
            else:
                time.sleep(0.001)

    def read(self, timeout: float = 1.0) -> tuple[bool, object]:
        """Return the next *new* frame using a condition wait so no frame is processed twice."""
        deadline = time.monotonic() + timeout
        with self.cond:
            while True:
                if self.frame_id != self._last_frame_id and self.frame is not None:
                    self._last_frame_id = self.frame_id
                    return self.success, self.frame
                if not self.running:
                    return False, None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, None
                self.cond.wait(timeout=remaining)

    def isOpened(self) -> bool:
        return bool(hasattr(self, "capture") and self.capture.isOpened())

    def is_finished(self) -> bool:
        """True bila thread pembaca sudah berhenti (kamera terputus / sumber habis)."""
        return not self.running

    def release(self):
        with self.cond:
            self.running = False
            self.cond.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=0.5)
        if hasattr(self, "capture"):
            self.capture.release()


def _realtime_loop(camera_id: int | str = 0) -> None:
    global REALTIME_CAPTURE

    core.ensure_model_loaded()
    model_ref, model_name = core.get_loaded_model_tuple()
    if model_ref is not None and core.ACTIVE_DEVICE == "cpu" and core.is_cuda_available():
        logger.info("CUDA tersedia kembali; mencoba memulihkan model aktif ke GPU...")
        core.load_yolo_model(model_name)

    capture = ThreadedCameraCapture(camera_id)
    REALTIME_CAPTURE = capture
    if not capture.isOpened():
        with core.REALTIME_FRAME_COND:
            core.REALTIME_STATE["running"] = False
            core.REALTIME_STATE["last_error"] = (
                f"Kamera/Video dengan ID/path '{camera_id}' tidak dapat dibuka."
            )
            core.REALTIME_FRAME_COND.notify_all()
        return

    frame_count = 0
    missed_frames = 0
    last_log_time = 0.0
    last_logged_classes: set[str] = set()
    empty_since: float | None = None
    recent_times: deque[float] = deque(maxlen=30)
    cached_detections: list = []
    cached_jpeg: bytes | None = None

    try:
        while True:
            with core.REALTIME_LOCK:
                if not core.REALTIME_STATE["running"]:
                    break

            now = time.time()
            success, frame = capture.read()
            if not success or frame is None:
                missed_frames += 1
                if capture.is_finished():
                    stop_reason = (
                        f"Sumber '{camera_id}' berhenti mengirim frame "
                        "(kamera terputus atau video selesai)."
                    )
                elif missed_frames >= MAX_MISSED_FRAMES:
                    stop_reason = (
                        f"Tidak ada frame baru dari '{camera_id}' selama beberapa detik terakhir."
                    )
                else:
                    time.sleep(0.01)
                    continue
                with core.REALTIME_FRAME_COND:
                    core.REALTIME_STATE["running"] = False
                    core.REALTIME_STATE["last_error"] = stop_reason
                    core.REALTIME_FRAME_COND.notify_all()
                break

            missed_frames = 0

            frame_count += 1
            recent_times.append(now)
            # Dua frame bisa punya timestamp sama pada resolusi jam Windows; jangan bagi nol.
            rentang = recent_times[-1] - recent_times[0] if len(recent_times) > 1 else 0.0
            fps = round((len(recent_times) - 1) / rentang, 1) if rentang > 0 else 0.0

            with core.REALTIME_LOCK:
                conf_val = core.REALTIME_STATE.get("conf", 0.25)
                iou_val = core.REALTIME_STATE.get("iou", 0.45)

            with _STREAM_CLIENTS_LOCK:
                has_stream_clients = _ACTIVE_STREAM_CLIENTS > 0

            should_infer = (
                core.ACTIVE_DEVICE.startswith("cuda")
                or (frame_count % 2 == 1)
                or (has_stream_clients and cached_jpeg is None)
            )
            if should_infer:
                detections_list, annotated_frame = _run_yolo_inference(
                    frame, conf_val, iou_val, draw_boxes=has_stream_clients
                )
                cached_detections = detections_list
            else:
                detections_list = cached_detections
                annotated_frame = None

            # Catat hanya event baru (kelas yang sebelumnya tidak terlihat) agar 1 objek diam
            # tidak terhitung ratusan kali pada KPI dashboard.
            current_classes = {d["class"] for d in detections_list}
            if not current_classes:
                # Reset hanya bila frame benar-benar kosong cukup lama (hysteresis),
                # supaya deteksi yang berkedip tidak dihitung sebagai objek baru lagi.
                if empty_since is None:
                    empty_since = now
                elif now - empty_since >= EMPTY_RESET_SECONDS and last_logged_classes:
                    last_logged_classes = set()
                    empty_since = None
            else:
                empty_since = None
                new_events = [
                    d for d in detections_list if d["class"] not in last_logged_classes
                ]
                if new_events and now - last_log_time >= 1.0:
                    enqueue_detection_log(
                        new_events, core.CURRENT_MODEL_NAME, str(camera_id)
                    )
                    last_log_time = now
                    last_logged_classes = current_classes

            if not has_stream_clients:
                jpeg_bytes = None
                cached_jpeg = None
            elif should_infer and annotated_frame is not None:
                ret, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                jpeg_bytes = buffer.tobytes() if ret else None
                cached_jpeg = jpeg_bytes
            else:
                jpeg_bytes = cached_jpeg

            with core.REALTIME_FRAME_COND:
                core.REALTIME_STATE["frames_processed"] = frame_count
                core.REALTIME_STATE["fps"] = fps
                core.REALTIME_STATE["detections"] = detections_list
                core.REALTIME_STATE["current_jpeg"] = jpeg_bytes
                core.REALTIME_STATE["last_error"] = None
                core.REALTIME_STATE["device"] = core.ACTIVE_DEVICE
                core.REALTIME_STATE["device_name"] = core.ACTIVE_DEVICE_NAME
                core.REALTIME_STATE["half"] = core.ACTIVE_HALF_PRECISION
                core.REALTIME_FRAME_COND.notify_all()
    finally:
        capture.release()
        REALTIME_CAPTURE = None
        with core.REALTIME_FRAME_COND:
            core.REALTIME_STATE["running"] = False
            core.REALTIME_STATE["current_jpeg"] = None
            core.REALTIME_FRAME_COND.notify_all()


def start_realtime_worker(camera_id: int | str = 0) -> str:
    """Start the realtime worker. Returns 'started', 'already_running' or 'busy'."""
    global REALTIME_THREAD
    with core.REALTIME_LOCK:
        if core.REALTIME_STATE["running"]:
            return "already_running"
        core.REALTIME_STATE["running"] = True
        core.REALTIME_STATE["camera_id"] = camera_id
        core.REALTIME_STATE["frames_processed"] = 0
        core.REALTIME_STATE["fps"] = 0
        core.REALTIME_STATE["inference_ms"] = 0.0
        core.REALTIME_STATE["detections"] = []
        core.REALTIME_STATE["current_jpeg"] = None
        core.REALTIME_STATE["last_error"] = None

    if REALTIME_THREAD is not None and REALTIME_THREAD.is_alive():
        # Worker lama belum benar-benar berhenti (kamera masih dipegang).
        if REALTIME_CAPTURE is not None:
            REALTIME_CAPTURE.release()
        REALTIME_THREAD.join(timeout=2.0)
        if REALTIME_THREAD.is_alive():
            with core.REALTIME_FRAME_COND:
                core.REALTIME_STATE["running"] = False
                core.REALTIME_STATE["last_error"] = (
                    "Kamera sebelumnya belum selesai dilepas. Coba mulai lagi sesaat lagi."
                )
                core.REALTIME_FRAME_COND.notify_all()
            return "busy"

    REALTIME_THREAD = threading.Thread(
        target=_realtime_loop, args=(camera_id,), daemon=True
    )
    REALTIME_THREAD.start()
    return "started"


def stop_realtime_worker():
    global REALTIME_THREAD
    with core.REALTIME_FRAME_COND:
        core.REALTIME_STATE["running"] = False
        core.REALTIME_FRAME_COND.notify_all()
    if REALTIME_THREAD is not None:
        REALTIME_THREAD.join(timeout=1.5)
        if REALTIME_THREAD.is_alive() and REALTIME_CAPTURE is not None:
            # Lepas perangkat dari sini agar read() yang sedang blokir ikut berhenti.
            REALTIME_CAPTURE.release()
            REALTIME_THREAD.join(timeout=1.0)
        REALTIME_THREAD = None
    return True


def generate_mjpeg_stream():
    idle_since = None
    last_sent_frame = -1
    while True:
        with core.REALTIME_FRAME_COND:
            while True:
                running = core.REALTIME_STATE["running"]
                jpeg_data = core.REALTIME_STATE["current_jpeg"]
                frame_num = core.REALTIME_STATE["frames_processed"]

                if not running or jpeg_data is None:
                    break
                if frame_num != last_sent_frame:
                    break
                core.REALTIME_FRAME_COND.wait(timeout=0.5)

            if not running or jpeg_data is None:
                # Tidak ada stream aktif: akhiri generator setelah beberapa detik agar
                # koneksi klien ditutup dan thread server tidak menggantung selamanya.
                last_sent_frame = -1
                if idle_since is None:
                    idle_since = time.time()
                elif time.time() - idle_since >= STREAM_IDLE_TIMEOUT:
                    return
                core.REALTIME_FRAME_COND.wait(timeout=0.05)
                continue

        idle_since = None
        last_sent_frame = frame_num
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg_data + b"\r\n"



STREAM_SLOTS = threading.Semaphore(MAX_CONCURRENT_STREAMS)


def inc_stream_clients() -> None:
    global _ACTIVE_STREAM_CLIENTS
    with _STREAM_CLIENTS_LOCK:
        _ACTIVE_STREAM_CLIENTS += 1


def dec_stream_clients() -> None:
    global _ACTIVE_STREAM_CLIENTS
    with _STREAM_CLIENTS_LOCK:
        _ACTIVE_STREAM_CLIENTS = max(0, _ACTIVE_STREAM_CLIENTS - 1)


def build_realtime_status_snapshot() -> dict:
    with core.REALTIME_LOCK:
        return {
            "running": core.REALTIME_STATE["running"],
            "camera_id": core.REALTIME_STATE["camera_id"],
            "frames_processed": core.REALTIME_STATE["frames_processed"],
            "fps": core.REALTIME_STATE["fps"],
            "inference_ms": core.REALTIME_STATE.get("inference_ms", 0.0),
            "conf": core.REALTIME_STATE.get("conf", 0.25),
            "iou": core.REALTIME_STATE.get("iou", 0.45),
            "detections": core.REALTIME_STATE["detections"],
            "last_error": core.REALTIME_STATE["last_error"],
            "model_name": core.CURRENT_MODEL_NAME,
            **core.get_device_info(),
        }
