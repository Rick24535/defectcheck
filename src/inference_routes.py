import base64
import json
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

import core
import inference_engine
from inference_engine import (
    STREAM_SLOTS,
    _run_yolo_inference,
    build_realtime_status_snapshot,
    enqueue_detection_log,
    generate_mjpeg_stream,
    start_realtime_worker,
    stop_realtime_worker,
)

logger = logging.getLogger(__name__)

inference_bp = Blueprint("inference", __name__)
_build_realtime_status_snapshot = build_realtime_status_snapshot

@inference_bp.route("/inference")
def inference():
    models = core.get_available_models()
    upload_names = []
    with os.scandir(core.UPLOAD_DIR) as entries:
        upload_names = [
            entry.name
            for entry in entries
            if entry.is_file()
            and os.path.splitext(entry.name)[1].lower() in {'.mp4', '.avi', '.mov', '.mkv'}
        ]
    uploads = sorted(upload_names)
    raw_categories = (
        core.list_subdir_names(core.DATASETS_DIR / "Mentah")
        if (core.DATASETS_DIR / "Mentah").exists()
        else ["Strip"]
    )

    return render_template(
        "inference.html",
        active_page="inference",
        uploads=uploads,
        models=models,
        current_model=core.CURRENT_MODEL_NAME,
        categories=raw_categories,
    )


@inference_bp.route("/video_feed")
def video_feed():
    # Tolak stream tambahan saat kuota habis (mis. start/stop berulang tanpa
    # koneksi lama ditutup) daripada menumpuk thread tanpa batas.
    if not STREAM_SLOTS.acquire(blocking=False):
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terlalu banyak stream aktif. Muat ulang halaman terlebih dahulu.",
                }
            ),
            503,
        )

    def stream_with_slot():
        inference_engine.inc_stream_clients()
        try:
            yield from generate_mjpeg_stream()
        finally:
            inference_engine.dec_stream_clients()
            STREAM_SLOTS.release()

    return Response(
        stream_with_slot(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@inference_bp.route("/realtime/start", methods=["POST"])
def start_realtime():
    camera_id = request.form.get("camera_id", "0").strip()

    if camera_id.isdigit():
        camera_id_value = int(camera_id)
    else:
        video_path = core.UPLOAD_DIR / secure_filename(camera_id)
        if not video_path.exists():
            return (
                jsonify(
                    {
                        "success": False,
                        "message": f"File video '{camera_id}' tidak ditemukan.",
                    }
                ),
                404,
            )
        camera_id_value = str(video_path)

    start_status = start_realtime_worker(camera_id=camera_id_value)
    if start_status == "already_running":
        return jsonify(
            {
                "success": True,
                "message": f"Stream sudah berjalan (Sumber: {camera_id}).",
                "camera_id": camera_id,
            }
        )
    if start_status == "busy":
        with core.REALTIME_LOCK:
            busy_message = core.REALTIME_STATE["last_error"] or (
                "Kamera sebelumnya masih dalam proses berhenti. Coba lagi sesaat lagi."
            )
        return jsonify({"success": False, "message": busy_message}), 409

    # Tunggu sebentar agar kegagalan membuka kamera/video bisa dilaporkan ke klien.
    deadline = time.time() + 3.0
    while time.time() < deadline:
        with core.REALTIME_LOCK:
            last_error = core.REALTIME_STATE["last_error"]
            frames_processed = core.REALTIME_STATE["frames_processed"]
        if last_error:
            stop_realtime_worker()
            return jsonify({"success": False, "message": last_error}), 400
        if frames_processed > 0:
            break
        time.sleep(0.1)

    return jsonify(
        {
            "success": True,
            "message": f"Stream dimulai (Sumber: {camera_id}).",
            "camera_id": camera_id,
        }
    )


@inference_bp.route("/realtime/stop", methods=["POST"])
def stop_realtime():
    stop_realtime_worker()
    return jsonify({"success": True, "message": "Kamera realtime dihentikan."})


@inference_bp.route("/realtime/predict-image", methods=["POST"])
def predict_single_image():
    if "image_file" not in request.files:
        return jsonify({"success": False, "message": "Pilih file gambar terlebih dahulu."}), 400
    uploaded = request.files["image_file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"success": False, "message": "Nama file gambar kosong."}), 400
    ext = Path(uploaded.filename).suffix.lower()
    if ext not in core.ALLOWED_IMAGE_EXT:
        return jsonify({"success": False, "message": f"Format gambar '{ext}' tidak didukung."}), 400

    with core.REALTIME_LOCK:
        conf_val = core.REALTIME_STATE.get("conf", 0.25)
        iou_val = core.REALTIME_STATE.get("iou", 0.45)

    raw_bytes = uploaded.read()
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"success": False, "message": "Gagal membaca file gambar."}), 400

    core.ensure_model_loaded()
    detections_list, annotated_frame = _run_yolo_inference(frame, conf_val, iou_val)
    if detections_list:
        safe_name = secure_filename(uploaded.filename) or "uploaded_image"
        enqueue_detection_log(detections_list, core.CURRENT_MODEL_NAME, f"image:{safe_name}")

    ret, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ret:
        return jsonify({"success": False, "message": "Gagal mengenkode gambar hasil deteksi."}), 500
    b64_img = base64.b64encode(buffer.tobytes()).decode("ascii")
    with core.REALTIME_LOCK:
        infer_ms = core.REALTIME_STATE.get("inference_ms", 0.0)
    return jsonify({
        "success": True,
        "message": f"Deteksi gambar selesai ({len(detections_list)} objek ditemukan).",
        "detections": detections_list,
        "image_base64": f"data:image/jpeg;base64,{b64_img}",
        "model_name": core.CURRENT_MODEL_NAME,
        "conf": conf_val,
        "inference_ms": infer_ms,
        **core.get_device_info(),
    })


@inference_bp.route("/realtime/status")
def realtime_status():
    return jsonify(_build_realtime_status_snapshot())


@inference_bp.route("/realtime/stream-status")
def stream_realtime_status():
    """Alirkan pembaruan status/deteksi realtime via SSE agar klien tidak polling terus-menerus."""
    def event_stream():
        last_sent = 0.0
        last_running = None
        while True:
            payload = _build_realtime_status_snapshot()
            now = time.monotonic()
            state_changed = payload["running"] != last_running
            if last_sent == 0.0 or state_changed or (now - last_sent >= 0.25):
                yield f"data: {json.dumps(payload)}\n\n"
                last_sent = now
                last_running = payload["running"]
            with core.REALTIME_FRAME_COND:
                core.REALTIME_FRAME_COND.wait(timeout=0.5)

    return Response(
        event_stream(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@inference_bp.route("/realtime/config", methods=["POST"])
def config_realtime():
    data = request.get_json() or request.form.to_dict()
    with core.REALTIME_LOCK:
        if "conf" in data:
            try:
                c = float(data["conf"])
                if 0.01 <= c <= 0.99:
                    core.REALTIME_STATE["conf"] = c
                else:
                    return (
                        jsonify(
                            {
                                "success": False,
                                "message": "Threshold confidence harus di antara 0.01 dan 0.99.",
                            }
                        ),
                        400,
                    )
            except (ValueError, TypeError):
                return (
                    jsonify(
                        {
                            "success": False,
                            "message": "Nilai confidence harus berupa angka.",
                        }
                    ),
                    400,
                )
        if "iou" in data:
            try:
                i = float(data["iou"])
                if 0.01 <= i <= 0.99:
                    core.REALTIME_STATE["iou"] = i
                else:
                    return (
                        jsonify(
                            {
                                "success": False,
                                "message": "Threshold IoU harus di antara 0.01 dan 0.99.",
                            }
                        ),
                        400,
                    )
            except (ValueError, TypeError):
                return (
                    jsonify(
                        {
                            "success": False,
                            "message": "Nilai IoU harus berupa angka.",
                        }
                    ),
                    400,
                )
        conf_val = core.REALTIME_STATE["conf"]
        iou_val = core.REALTIME_STATE["iou"]
    return jsonify(
        {
            "success": True,
            "message": "Konfigurasi threshold diperbarui.",
            "conf": conf_val,
            "iou": iou_val,
        }
    )


@inference_bp.route("/realtime/cameras")
def list_cameras():
    with core.REALTIME_LOCK:
        is_running = bool(core.REALTIME_STATE.get("running", False))
        active_cam_id = core.REALTIME_STATE.get("camera_id")

    cameras = []
    for idx in range(4):
        if is_running and isinstance(active_cam_id, int) and active_cam_id == idx:
            cameras.append({"id": idx, "name": f"Kamera Lokal (ID {idx} - Sedang Aktif)"})
            continue
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cameras.append({"id": idx, "name": f"Kamera Lokal (ID {idx})"})
        cap.release()
    return jsonify({"cameras": cameras})


@inference_bp.route("/realtime/export_log")
def export_detection_log():
    if not core.DETECTION_LOG_CSV.exists():
        return (
            jsonify(
                {"success": False, "message": "Belum ada log deteksi yang tersimpan."}
            ),
            404,
        )
    return send_from_directory(
        directory=core.DETECTION_LOG_CSV.parent,
        path=core.DETECTION_LOG_CSV.name,
        as_attachment=True,
        download_name=f"detections_log_{int(time.time())}.csv",
    )


@inference_bp.route("/realtime/clear_log", methods=["POST"])
def clear_detection_log():
    if core.DETECTION_LOG_CSV.exists():
        try:
            core.DETECTION_LOG_CSV.unlink()
            return jsonify(
                {"success": True, "message": "Log deteksi CSV berhasil dibersihkan."}
            )
        except Exception as e:
            logger.error(f"Gagal menghapus log CSV: {core.sanitize_log(e)}")
            return (
                jsonify(
                    {
                        "success": False,
                        "message": "Terjadi kesalahan internal pada server saat membersihkan log.",
                    }
                ),
                500,
            )
    return jsonify({"success": True, "message": "Log deteksi sudah kosong."})


@inference_bp.route("/model", methods=["POST"])
def select_model():
    model_name = (
        request.form.get("model_name", "").strip()
        or (request.get_json() or {}).get("model_name", "").strip()
    )

    if not model_name:
        return (
            jsonify({"success": False, "message": "Nama model tidak boleh kosong."}),
            400,
        )

    if not core.is_safe_name(model_name):
        return (
            jsonify({"success": False, "message": "Nama model mengandung karakter tidak valid."}),
            400,
        )

    success = core.load_yolo_model(model_name)
    if success:
        return jsonify(
            {
                "success": True,
                "message": f"Model berhasil diubah ke '{core.CURRENT_MODEL_NAME}'.",
                "model_name": core.CURRENT_MODEL_NAME,
                **core.get_device_info(),
            }
        )
    return (
        jsonify(
            {"success": False, "message": f"Gagal memuat model '{model_name}'."}
        ),
        500,
    )
