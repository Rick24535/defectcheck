import json
import logging
import os
import subprocess
import sys
import threading
import time

from flask import Blueprint, Response, jsonify, render_template, request

import core

logger = logging.getLogger(__name__)

training_bp = Blueprint("training", __name__)

# Melindungi TRAINING_STATE agar dua request start/stop tidak bisa balapan.
TRAINING_LOCK = threading.Lock()


@training_bp.route("/training")
def training():
    has_gpu = False
    gpu_name = ""
    try:
        if core.torch and core.torch.cuda.is_available():
            has_gpu = True
            gpu_name = core.torch.cuda.get_device_name(0)
    except Exception as exc:
        logger.debug(f"GPU tidak terdeteksi saat membuka halaman training: {core.sanitize_log(exc)}")

    raw_categories = (
        core.list_subdir_names(core.DATASETS_DIR / "Mentah")
        if (core.DATASETS_DIR / "Mentah").exists()
        else ["Strip", "Kapsul", "Botol"]
    )

    return render_template(
        "training.html",
        active_page="training",
        has_gpu=has_gpu,
        gpu_name=gpu_name,
        categories=raw_categories,
    )


def _bounded_float(data: dict, key: str, default: float, low: float, high: float) -> float:
    try:
        value = float(data.get(key, default))
    except (ValueError, TypeError):
        raise ValueError(f"Parameter {key} harus berupa angka.")
    if not (low <= value <= high):
        raise ValueError(f"Parameter {key} harus di antara {low} dan {high}.")
    return value


def _bounded_int(data: dict, key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(float(data.get(key, default)))
    except (ValueError, TypeError):
        raise ValueError(f"Parameter {key} harus berupa angka.")
    if not (low <= value <= high):
        raise ValueError(f"Parameter {key} harus di antara {low} dan {high}.")
    return value


def _parse_hyper_params(data: dict) -> dict:
    optimizer_val = str(data.get("optimizer", "auto")).strip()
    if optimizer_val not in ["auto", "SGD", "Adam", "AdamW", "RMSProp"]:
        raise ValueError(f"Optimizer '{optimizer_val}' tidak dikenal.")

    cache_val = str(data.get("cache", "auto")).strip().lower()
    if cache_val not in {"auto", "ram", "disk", "false", "true"}:
        raise ValueError(f"Mode cache '{cache_val}' tidak valid (gunakan auto, ram, disk, atau false).")

    default_workers = 2 if os.name == "nt" else 4
    return {
        "lr0": _bounded_float(data, "lr0", 0.01, 0.00001, 1.0),
        "lrf": _bounded_float(data, "lrf", 0.01, 0.0001, 1.0),
        "warmup_epochs": _bounded_float(data, "warmup_epochs", 3.0, 0.0, 20.0),
        "optimizer": optimizer_val,
        "cos_lr": bool(data.get("cos_lr", False)),
        "close_mosaic": _bounded_int(data, "close_mosaic", 10, 0, 100),
        "patience": _bounded_int(data, "patience", 100, 1, 1000),
        "weight_decay": _bounded_float(data, "weight_decay", 0.0005, 0.0, 0.1),
        "dropout": _bounded_float(data, "dropout", 0.0, 0.0, 0.9),
        "box": _bounded_float(data, "box", 7.5, 0.0, 30.0),
        "cls": _bounded_float(data, "cls", 0.5, 0.0, 20.0),
        "dfl": _bounded_float(data, "dfl", 1.5, 0.0, 20.0),
        "mixup": _bounded_float(data, "mixup", 0.0, 0.0, 1.0),
        "degrees": _bounded_float(data, "degrees", 15.0, 0.0, 180.0),
        "scale": _bounded_float(data, "scale", 0.15, 0.0, 1.0),
        "translate": _bounded_float(data, "translate", 0.1, 0.0, 1.0),
        "fliplr": _bounded_float(data, "fliplr", 0.5, 0.0, 1.0),
        "hsv_h": _bounded_float(data, "hsv_h", 0.015, 0.0, 1.0),
        "hsv_s": _bounded_float(data, "hsv_s", 0.7, 0.0, 1.0),
        "hsv_v": _bounded_float(data, "hsv_v", 0.4, 0.0, 1.0),
        "mosaic": _bounded_float(data, "mosaic", 1.0, 0.0, 1.0),
        "erasing": _bounded_float(data, "erasing", 0.0, 0.0, 1.0),
        "cache": cache_val,
        "workers": _bounded_int(data, "workers", default_workers, 0, 16),
        "max_det": _bounded_int(data, "max_det", 50, 1, 300),
    }


def _parse_base_train_params(data: dict) -> tuple[int, int, int]:
    try:
        epochs_val = int(data.get("epochs", 100))
        batch_val = int(data.get("batch", 16))
        imgsz_val = int(data.get("imgsz", 640))
    except (ValueError, TypeError):
        raise ValueError("Parameter epochs, batch, dan imgsz harus berupa angka.")

    if not (1 <= epochs_val <= 1000):
        raise ValueError("Parameter epochs harus di antara 1 dan 1000.")
    if not (1 <= batch_val <= 128):
        raise ValueError("Parameter batch harus di antara 1 dan 128.")
    if not (32 <= imgsz_val <= 1536):
        raise ValueError("Parameter imgsz harus di antara 32 dan 1536.")

    return epochs_val, batch_val, imgsz_val


@training_bp.route("/training/start", methods=["POST"])
def start_training():
    data = request.get_json() or request.form.to_dict()
    target = data.get("target", "").strip()

    if not target or not core.is_safe_name(target):
        return (
            jsonify({"success": False, "message": "Target dataset tidak valid."}),
            400,
        )

    base_model = str(data.get("base_model", "yolov8n.pt")).strip()
    if not core.is_safe_name(base_model):
        return (
            jsonify({"success": False, "message": "Nama base model tidak valid."}),
            400,
        )

    try:
        epochs_val, batch_val, imgsz_val = _parse_base_train_params(data)
    except ValueError as e:
        return jsonify({"success": False, "message": str(e)}), 400

    try:
        hyperparams = _parse_hyper_params(data)
    except (ValueError, TypeError) as e:
        return (
            jsonify(
                {
                    "success": False,
                    "message": f"Hyperparameter tidak valid: {e}",
                }
            ),
            400,
        )

    target_yolo_dir = core.get_safe_subpath(core.DATASETS_DIR / "YOLO", target)
    if target_yolo_dir is None or not target_yolo_dir.exists():
        return (
            jsonify({"success": False, "message": f"Dataset YOLO '{target}' tidak ditemukan."}),
            404,
        )

    log_path = core.LOGS_DIR / "training_current.log"

    args = [
        sys.executable,
        str(core.BASE_DIR / "src" / "train.py"),
        "--target", target,
        "--base_model", base_model,
        "--epochs", str(epochs_val),
        "--batch", str(batch_val),
        "--imgsz", str(imgsz_val),
        "--device", str(data.get("device", "auto")),
        "--lr0", str(hyperparams["lr0"]),
        "--lrf", str(hyperparams["lrf"]),
        "--close_mosaic", str(hyperparams["close_mosaic"]),
        "--patience", str(hyperparams["patience"]),
        "--weight_decay", str(hyperparams["weight_decay"]),
        "--dropout", str(hyperparams["dropout"]),
        "--box", str(hyperparams["box"]),
        "--cls", str(hyperparams["cls"]),
        "--dfl", str(hyperparams["dfl"]),
        "--warmup_epochs", str(hyperparams["warmup_epochs"]),
        "--optimizer", hyperparams["optimizer"],
        "--degrees", str(hyperparams["degrees"]),
        "--scale", str(hyperparams["scale"]),
        "--translate", str(hyperparams["translate"]),
        "--fliplr", str(hyperparams["fliplr"]),
        "--hsv_h", str(hyperparams["hsv_h"]),
        "--hsv_s", str(hyperparams["hsv_s"]),
        "--hsv_v", str(hyperparams["hsv_v"]),
        "--mosaic", str(hyperparams["mosaic"]),
        "--mixup", str(hyperparams["mixup"]),
        "--erasing", str(hyperparams["erasing"]),
        "--cache", str(hyperparams["cache"]),
        "--workers", str(hyperparams["workers"]),
        "--max_det", str(hyperparams["max_det"]),
    ]

    if hyperparams["cos_lr"]:
        args.append("--cos_lr")

    try:
        with TRAINING_LOCK:
            active_process = core.TRAINING_STATE.get("process")
            if (
                core.TRAINING_STATE["running"]
                and active_process is not None
                and active_process.poll() is None
            ):
                return (
                    jsonify(
                        {"success": False, "message": "Proses training sedang berlangsung."}
                    ),
                    400,
                )

            with core.REALTIME_LOCK:
                rt_running = bool(core.REALTIME_STATE.get("running"))
            if not rt_running:
                core.unload_yolo_model()

            _close_training_log()

            log_file = open(log_path, "w", encoding="utf-8")
            try:
                proc = subprocess.Popen(
                    args,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    cwd=str(core.BASE_DIR),
                )
            except Exception:
                log_file.close()
                raise

            core.TRAINING_STATE["running"] = True
            core.TRAINING_STATE["process"] = proc
            core.TRAINING_STATE["target"] = target
            core.TRAINING_STATE["total_epochs"] = epochs_val
            core.TRAINING_STATE["log_file"] = log_file
            threading.Thread(
                target=_finalize_training, args=(proc,), daemon=True
            ).start()

        return jsonify(
            {
                "success": True,
                "message": f"Training '{target}' dimulai di latar belakang.",
            }
        )
    except Exception as e:
        logger.error(f"Gagal memulai training YOLO untuk target {core.sanitize_log(target)}: {core.sanitize_log(e)}")
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terjadi kesalahan internal pada server saat memulai proses training.",
                }
            ),
            500,
        )


@training_bp.route("/training/stop", methods=["POST"])
def stop_training():
    with TRAINING_LOCK:
        process = core.TRAINING_STATE.get("process")
        if process is not None and process.poll() is None:
            process.terminate()
            core.TRAINING_STATE["running"] = False
            _close_training_log()
            return jsonify({"success": True, "message": "Proses training dihentikan."})
    return jsonify(
        {"success": False, "message": "Tidak ada proses training yang aktif."}
    )


def _close_training_log() -> None:
    """Tutup file log training aktif; kegagalan tutup hanya dicatat di log."""
    log_file = core.TRAINING_STATE.get("log_file")
    if log_file and not log_file.closed:
        try:
            log_file.close()
        except Exception as exc:
            logger.warning(f"Gagal menutup file log training: {core.sanitize_log(exc)}")
        core.TRAINING_STATE["log_file"] = None


def _finalize_training(proc: subprocess.Popen) -> None:
    """Tunggu proses training selesai, lalu tutup log dan lepaskan state."""
    try:
        proc.wait()
    except Exception as exc:
        logger.warning(f"Gagal menunggu proses training berhenti: {core.sanitize_log(exc)}")
    with TRAINING_LOCK:
        # Jangan sentuh state bila proses ini sudah digantikan proses training baru.
        if core.TRAINING_STATE.get("process") is not proc:
            return
        core.TRAINING_STATE["running"] = False
        _close_training_log()
    core.ensure_model_loaded()


def _emit_training_done() -> str:
    """Mark training complete, close log file, return SSE done payload string."""
    with TRAINING_LOCK:
        process = core.TRAINING_STATE.get("process")
        code = process.returncode if process is not None else None
        core.TRAINING_STATE["running"] = False
        _close_training_log()
    payload = {"type": "done", "returncode": code, "text": f"Training selesai dengan returncode {code}."}
    return f"data: {json.dumps(payload)}\n\n"


@training_bp.route("/training/state")
def get_training_state():
    with TRAINING_LOCK:
        process = core.TRAINING_STATE.get("process")
        running = bool(
            core.TRAINING_STATE.get("running")
            and process is not None
            and process.poll() is None
        )
        if not running and core.TRAINING_STATE.get("running"):
            core.TRAINING_STATE["running"] = False
        return jsonify(
            {
                "running": running,
                "target": core.TRAINING_STATE.get("target"),
                "total_epochs": core.TRAINING_STATE.get("total_epochs", 100),
            }
        )


@training_bp.route("/training/status")
def training_status_sse():
    def generate_sse():
        log_path = core.LOGS_DIR / "training_current.log"
        if not log_path.exists():
            yield "data: " + json.dumps({"type": "info", "text": "Belum ada log training."}) + "\n\n"
            return

        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            while True:
                line = f.readline()
                if line:
                    payload = {"type": "log", "text": line.strip()}
                    yield f"data: {json.dumps(payload)}\n\n"
                    continue
                process = core.TRAINING_STATE["process"]
                if process is None:
                    if not core.TRAINING_STATE["running"]:
                        payload = {
                            "type": "done",
                            "returncode": None,
                            "text": "Tidak ada proses training aktif.",
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                        return
                elif process.poll() is not None:
                    yield _emit_training_done()
                    return
                time.sleep(0.5)

    return Response(generate_sse(), mimetype="text/event-stream")
