import csv
import logging
import os
import shutil
import tempfile
from pathlib import Path

from flask import Blueprint, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

import core

logger = logging.getLogger(__name__)

models_bp = Blueprint("models", __name__)


@models_bp.route("/models")
def list_models():
    return jsonify(
        {
            "models": core.get_available_models(core.PROD_MODELS_DIR),
            "current_model": core.CURRENT_MODEL_NAME,
        }
    )


@models_bp.route("/models/staging")
def list_staging_models():
    return jsonify({"models": core.get_available_models(core.MODELS_DIR)})


@models_bp.route("/models/staging/<model_name>", methods=["DELETE", "POST"])
def delete_staging_model(model_name):
    if not core.is_safe_name(model_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_MODEL_NAME}), 400

    target_dir = core.get_safe_subpath(core.MODELS_DIR, model_name)
    if target_dir is None or not target_dir.exists():
        target_file = core.get_safe_subpath(core.MODELS_DIR, f"{model_name}.pt")
        if target_file is not None and target_file.exists() and target_file.is_file():
            try:
                target_file.unlink(missing_ok=True)
                return jsonify(
                    {"success": True, "message": f"Model '{model_name}' berhasil dihapus."}
                )
            except Exception as e:
                logger.error(f"Gagal menghapus file model {core.sanitize_log(target_file)}: {core.sanitize_log(e)}")
                return jsonify({"success": False, "message": "Gagal menghapus file model."}), 500
        return jsonify({"success": False, "message": "Model tidak ditemukan."}), 404

    try:
        rel = target_dir.resolve().relative_to(core.MODELS_DIR.resolve())
        if str(rel) in [".", ""]:
            return jsonify({"success": False, "message": "Operasi tidak diizinkan."}), 400
    except Exception:
        return jsonify({"success": False, "message": "Path tidak valid."}), 400

    try:
        if target_dir.is_dir():
            shutil.rmtree(target_dir)
        elif target_dir.is_file():
            target_dir.unlink(missing_ok=True)
        return jsonify(
            {"success": True, "message": f"Model staging '{model_name}' berhasil dihapus."}
        )
    except Exception as e:
        logger.error(f"Gagal menghapus direktori staging model {core.sanitize_log(target_dir)}: {core.sanitize_log(e)}")
        return (
            jsonify({"success": False, "message": "Terjadi kesalahan saat menghapus model."}),
            500,
        )


def _determine_model_status(stats: dict) -> tuple[str, str, str, str]:
    """Tentukan status model dari tren loss/mAP, bukan sekadar membandingkan val vs train loss."""
    precision = stats["precision"]
    recall = stats["recall"]
    map50 = stats["map50"]
    train_loss = stats["train_loss"]
    val_loss = stats["val_loss"]
    epochs = stats["epochs"]

    # Overfitting = val loss/mAP50 sudah lewat titik terbaiknya lalu memburuk.
    # Perbandingan "val loss > train loss" tidak dipakai karena train loss YOLO selalu
    # lebih tinggi (dihitung dengan augmentasi/mosaic).
    val_loss_min = stats.get("val_loss_min", val_loss)
    val_loss_last = stats.get("val_loss_last", val_loss)
    best_epoch_frac = stats.get("val_loss_best_epoch_frac", 1.0)
    map50_best = stats.get("map50_best", map50)
    map50_last = stats.get("map50_last", map50)

    val_rising = (
        val_loss_min > 0
        and val_loss_last > val_loss_min * 1.10
        and best_epoch_frac <= 0.70
    )
    map_declining = map50_best > 0 and map50_last < map50_best * 0.95

    is_overfitting = epochs >= 15 and (val_rising or map_declining)
    is_underfitting = (map50 < 0.60) or (epochs < 20 and map50 < 0.75) or (train_loss > 3.0)

    if is_overfitting:
        return (
            "OVERFITTING",
            "Overfitting Terdeteksi (Generalisasi Rendah)",
            (
                f"Loss validasi naik dari nilai terbaiknya ({round(val_loss_min, 3)}) menjadi "
                f"{round(val_loss_last, 3)} pada epoch-epoch akhir, sementara mAP50 bergerak dari "
                f"{round(map50_best * 100, 1)}% ke {round(map50_last * 100, 1)}%. "
                "Model cenderung menghafal data latih."
            ),
            "danger",
        )
    if is_underfitting:
        return (
            "UNDERFITTING",
            "Underfitting Terdeteksi (Belum Konvergen)",
            f"Akurasi mAP50 ({round(map50*100, 1)}%) berada di bawah ambang batas minimum atau jumlah iterasi pelatihan ({epochs} Epochs) belum memadai untuk mencapai konvergensi representasi fitur defek.",
            "warning",
        )
    if map50 < 0.85 or precision < 0.80 or recall < 0.80:
        return (
            "RECOGNIZING",
            f"Performa Moderat (mAP50: {round(map50*100, 1)}%)",
            f"Model mendeteksi defek umum dengan mAP50 {round(map50*100, 1)}%, namun memerlukan penambahan variasi sampel untuk mencapai stabilitas performa tinggi (>85%).",
            "info",
        )
    return (
        "HEALTHY",
        f"Model Optimal (Generalisasi Tinggi: {round(map50*100, 1)}%)",
        f"Akurasi mAP50 mencapai {round(map50*100, 1)}% dengan Recall {round(recall*100, 1)}% dan Precision {round(precision*100, 1)}%. Kurva loss validasi dan pelatihan konvergen secara seimbang.",
        "success",
    )


def _parse_results_csv(csv_file: Path) -> dict | None:
    """Parse YOLO results.csv and return training summary dict, or None on failure."""
    try:
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if not rows:
            return None

        last_row = rows[-1]
        clean_row = {k.strip(): v.strip() for k, v in last_row.items() if k and v}

        precision = float(clean_row.get("metrics/precision(B)", 0))
        recall = float(clean_row.get("metrics/recall(B)", 0))
        map50 = float(clean_row.get("metrics/mAP50(B)", 0))
        map50_95 = float(clean_row.get("metrics/mAP50-95(B)", 0))

        train_box = float(clean_row.get("train/box_loss", 0))
        train_cls = float(clean_row.get("train/cls_loss", 0))
        train_dfl = float(clean_row.get("train/dfl_loss", 0))
        train_loss = round(train_box + train_cls + train_dfl, 3)

        val_box = float(clean_row.get(core.VAL_BOX_LOSS, 0))
        val_cls = float(clean_row.get(core.VAL_CLS_LOSS, 0))
        val_dfl = float(clean_row.get(core.VAL_DFL_LOSS, 0))
        val_loss = round(val_box + val_cls + val_dfl, 3)
        epochs = len(rows)

        train_losses = []
        val_losses = []
        map50_values = []
        for r in rows:
            c_r = {k.strip(): v.strip() for k, v in r.items() if k and v}
            train_losses.append(
                float(c_r.get("train/box_loss", 0))
                + float(c_r.get("train/cls_loss", 0))
                + float(c_r.get("train/dfl_loss", 0))
            )
            val_losses.append(
                float(c_r.get(core.VAL_BOX_LOSS, 0))
                + float(c_r.get(core.VAL_CLS_LOSS, 0))
                + float(c_r.get(core.VAL_DFL_LOSS, 0))
            )
            map50_values.append(float(c_r.get("metrics/mAP50(B)", 0)))

        tail = max(1, min(3, epochs))
        val_loss_min = min(val_losses)
        best_epoch_frac = (val_losses.index(val_loss_min) + 1) / epochs

        status, status_title, status_desc, status_color = _determine_model_status(
            {
                "precision": precision,
                "recall": recall,
                "map50": map50,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "epochs": epochs,
                "val_loss_min": val_loss_min,
                "val_loss_last": sum(val_losses[-tail:]) / tail,
                "val_loss_best_epoch_frac": best_epoch_frac,
                "map50_best": max(map50_values),
                "map50_last": sum(map50_values[-tail:]) / tail,
            }
        )

        return {
            "epochs": epochs,
            "precision": round(precision * 100, 1),
            "recall": round(recall * 100, 1),
            "map50": round(map50 * 100, 1),
            "map50_95": round(map50_95 * 100, 1),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "status": status,
            "status_title": status_title,
            "status_desc": status_desc,
            "status_color": status_color,
        }
    except Exception as e:
        logger.error(f"Error parsing results.csv: {core.sanitize_log(e)}")
        return None


@models_bp.route("/models/<model_name>/metrics")
def get_model_metrics(model_name):
    if not core.is_safe_name(model_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_MODEL_NAME}), 400

    model_dir = core.get_safe_subpath(core.MODELS_DIR, model_name)
    if model_dir is None or not model_dir.exists() or not model_dir.is_dir():
        return jsonify({"success": False, "message": "Model tidak ditemukan."}), 404

    metrics = []
    with os.scandir(model_dir) as entries:
        for entry in entries:
            if not entry.is_file():
                continue
            if os.path.splitext(entry.name)[1].lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            fn_lower = entry.name.lower()
            if "train_batch" in fn_lower or "val_batch" in fn_lower:
                continue
            metrics.append(entry.name)

    priority_files = [
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxF1_curve.png",
        "BoxPR_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
        "F1_curve.png",
        "PR_curve.png",
        "P_curve.png",
        "R_curve.png",
        "labels.jpg",
        "labels.png",
    ]
    metrics.sort(key=lambda x: (priority_files.index(x) if x in priority_files else 99, x))

    csv_file = model_dir / "results.csv"
    summary = _parse_results_csv(csv_file) if csv_file.exists() else None
    if summary is None and csv_file.exists():
        logger.error(f"Error parsing results.csv for model {core.sanitize_log(model_name)}")

    return jsonify({"success": True, "metrics": metrics, "summary": summary})


@models_bp.route("/models/<model_name>/<filename>")
def serve_model_file(model_name, filename):
    if not core.is_safe_name(model_name) or not core.is_safe_name(filename):
        return jsonify({"success": False, "message": "Nama model atau file tidak valid."}), 400

    target_dir = core.get_safe_subpath(core.MODELS_DIR, model_name)
    if target_dir is None or not target_dir.exists():
        return jsonify({"success": False, "message": "Direktori model tidak ditemukan."}), 404

    target_file = core.get_safe_subpath(target_dir, filename)
    if target_file is None or not target_file.exists() or not target_file.is_file():
        return jsonify({"success": False, "message": "File tidak ditemukan."}), 404

    return send_from_directory(target_dir, filename)


@models_bp.route("/models/deploy", methods=["POST"])
def deploy_model():
    data = request.get_json() or request.form.to_dict()
    source_path = data.get("path", "").strip()
    custom_name = data.get("name", "").strip()
    export_format = str(data.get("export_format", "pt")).strip().lower() or "pt"

    if export_format not in ("pt", "onnx", "engine"):
        return (
            jsonify(
                {"success": False, "message": "Format export model harus 'pt', 'onnx', atau 'engine'."}
            ),
            400,
        )

    if not source_path or not custom_name:
        return (
            jsonify(
                {"success": False, "message": "Path model dan nama custom wajib diisi."}
            ),
            400,
        )

    if not core.is_safe_name(custom_name):
        return (
            jsonify(
                {"success": False, "message": "Nama custom model mengandung karakter tidak valid."}
            ),
            400,
        )

    try:
        staging_models = core.get_available_models(core.MODELS_DIR)
        matched_model = next((m for m in staging_models if m["path"] == source_path), None)
        if not matched_model:
            return jsonify({"success": False, "message": "Model sumber tidak valid atau tidak ditemukan."}), 404

        src_file = Path(matched_model["path"]).resolve()
        src_file.relative_to(core.MODELS_DIR.resolve())
    except ValueError:
        return (
            jsonify(
                {"success": False, "message": "Sumber model harus berada di dalam direktori models/."}
            ),
            400,
        )
    except Exception:
        return (
            jsonify({"success": False, "message": "Sumber model tidak valid."}),
            400,
        )

    if not src_file.exists() or not src_file.is_file() or src_file.suffix.lower() != ".pt":
        return (
            jsonify(
                {"success": False, "message": "File model sumber (.pt) tidak ditemukan atau tidak valid."}
            ),
            404,
        )

    ext_map = {"pt": ".pt", "onnx": ".onnx", "engine": ".engine"}
    target_ext = ext_map[export_format]
    safe_name = secure_filename(f"{custom_name}{target_ext}")
    if not safe_name or not core.is_safe_name(safe_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_MODEL_NAME}), 400

    dest_file = core.get_safe_subpath(core.PROD_MODELS_DIR, safe_name)
    if dest_file is None:
        return jsonify({"success": False, "message": "Path tujuan tidak valid."}), 400

    try:
        if export_format == "pt":
            shutil.copy2(src_file, dest_file)
        else:
            try:
                from ultralytics import YOLO
            except ImportError as imp_err:
                return (
                    jsonify(
                        {
                            "success": False,
                            "message": f"Ultralytics tidak tersedia untuk export {export_format}: {imp_err}",
                        }
                    ),
                    500,
                )

            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_pt = Path(tmp_dir) / src_file.name
                    shutil.copy2(src_file, tmp_pt)
                    yolo_model = YOLO(str(tmp_pt))
                    exported = yolo_model.export(
                        format=export_format,
                        half=(export_format == "engine"),
                        simplify=True,
                    )
                    exported_path = Path(exported) if exported else tmp_pt.with_suffix(target_ext)
                    if not exported_path.exists():
                        return (
                            jsonify(
                                {
                                    "success": False,
                                    "message": f"Output export ({target_ext}) gagal dibuat.",
                                }
                            ),
                            500,
                        )
                    shutil.copy2(exported_path, dest_file)
            except (ImportError, ModuleNotFoundError) as dep_err:
                logger.warning(
                    f"Runtime export '{export_format}' belum tersedia: {core.sanitize_log(dep_err)}"
                )
                return (
                    jsonify(
                        {
                            "success": False,
                            "message": f"Runtime export '{export_format}' belum terpasang: {dep_err}",
                        }
                    ),
                    400,
                )

        return jsonify(
            {
                "success": True,
                "message": f"Model berhasil dideploy sebagai '{safe_name}' ke Inferensi.",
            }
        )
    except Exception as e:
        logger.error(f"Gagal men-deploy model ke {core.sanitize_log(dest_file)}: {core.sanitize_log(e)}")
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terjadi kesalahan internal pada server saat men-deploy model.",
                }
            ),
            500,
        )
