import importlib
import io
import logging
import os
import shutil
import zipfile
from pathlib import Path

from flask import Blueprint, jsonify, request, send_file

import core
import rust_accel

logger = logging.getLogger(__name__)

dataset_bp = Blueprint("dataset", __name__)
AUGMENT_PROGRESS: dict = {}


def _scan_dir_stats_and_missing(
    img_dir: Path, lbl_dir: Path, category: str = "", is_normal: bool = False
) -> tuple[int, int, list[str]]:
    """Pindai satu pasangan folder images/labels sekali jalan dengan os.scandir."""
    img_entries: list[tuple[str, str]] = []
    if img_dir.exists():
        with os.scandir(img_dir) as entries:
            for entry in entries:
                if entry.is_file():
                    stem, ext = os.path.splitext(entry.name)
                    if ext.lower() in core.ALLOWED_IMAGE_EXT:
                        img_entries.append((entry.name, stem))

    img_count = len(img_entries)
    if is_normal:
        return img_count, img_count, []

    lbl_stems: list[str] = []
    if lbl_dir.exists():
        with os.scandir(lbl_dir) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.lower().endswith(".txt"):
                    lbl_stems.append(entry.name[:-4])

    lbl_count = len(lbl_stems)
    lbl_stems_set = set(lbl_stems)
    # Indeks per token terakhir: tanpa itu tiap gambar memindai semua label (O(n x m)).
    label_index = core.label_match_index(lbl_stems)
    missing: list[str] = []
    for fname, fstem in img_entries:
        if fstem in lbl_stems_set:
            continue
        if not core.image_has_matching_label(fstem, label_index):
            missing.append(f"{category}/{fname}" if category else fname)
    return img_count, lbl_count, missing


def _scan_dataset_folder(prod_folder: Path) -> tuple[int, int, list[str]]:
    """Hitung jumlah gambar, label, dan label yang hilang dalam satu kali traversal."""
    rust_res = rust_accel.scan_dataset_folder(prod_folder)
    if rust_res is not None:
        return rust_res
    total_img, total_lbl, missing = _scan_dir_stats_and_missing(
        prod_folder / "images", prod_folder / "labels"
    )
    with os.scandir(prod_folder) as entries:
        for entry in entries:
            if entry.is_dir() and entry.name not in core.DATA_FOLDER_NAMES:
                sub = Path(entry.path)
                sub_img, sub_lbl, sub_missing = _scan_dir_stats_and_missing(
                    sub / "images",
                    sub / "labels",
                    category=entry.name,
                    is_normal=(entry.name.lower() == core.NO_DEFECT_FOLDER),
                )
                total_img += sub_img
                total_lbl += sub_lbl
                missing.extend(sub_missing)
    return total_img, total_lbl, missing


def _build_training_datasets() -> list[dict]:
    mentah_dir = core.DATASETS_DIR / "Mentah"
    yolo_dir = core.DATASETS_DIR / "YOLO"
    result = []

    if not mentah_dir.exists():
        return result

    rust_all = rust_accel.scan_all_datasets(mentah_dir, yolo_dir)
    if rust_all is not None and isinstance(rust_all.get("training"), list):
        return rust_all["training"]

    with os.scandir(mentah_dir) as entries:
        prod_entries = [e for e in entries if e.is_dir()]

    for prod_entry in prod_entries:
        prod_folder = Path(prod_entry.path)
        dataset_name = prod_entry.name
        img_count, lbl_count, missing = _scan_dataset_folder(prod_folder)

        if img_count == 0:
            continue

        yolo_target = yolo_dir / dataset_name
        yolo_ready = yolo_target.exists() and (yolo_target / "data.yaml").exists()

        if img_count > 0 and len(missing) == 0 and lbl_count >= img_count:
            status = "ready_to_split"
        elif lbl_count > 0:
            status = "partially_labeled"
        else:
            status = "unlabeled"

        result.append(
            {
                "name": dataset_name,
                "img_count": img_count,
                "label_count": lbl_count,
                "yolo_ready": yolo_ready,
                "status": status,
            }
        )

    return result


@dataset_bp.route("/training/datasets")
def get_training_datasets():
    force_refresh = request.args.get("refresh") == "1"
    datasets = core.get_cached_training_datasets(
        _build_training_datasets, force_refresh=force_refresh
    )
    return jsonify({"datasets": datasets})


def _collect_missing_labels(prod_folder: Path) -> list[str]:
    _, _, missing = _scan_dataset_folder(prod_folder)
    return missing


@dataset_bp.route("/training/datasets/<dataset_name>/missing_labels")
def get_missing_labels(dataset_name):
    if not core.is_safe_name(dataset_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_DATASET_NAME}), 400

    prod_folder = core.get_safe_subpath(core.DATASETS_DIR / "Mentah", dataset_name)
    if prod_folder is None or not prod_folder.exists():
        return jsonify({"success": False, "message": core.ERR_DATASET_NOT_FOUND}), 404

    core.normalize_mentah_labels(core.DATASETS_DIR / "Mentah")
    missing = _collect_missing_labels(prod_folder)
    return jsonify({"success": True, "missing": missing})


@dataset_bp.route("/training/datasets/<dataset_name>", methods=["DELETE"])
def delete_dataset(dataset_name):
    if not core.is_safe_name(dataset_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_DATASET_NAME}), 400

    mentah_dir = core.get_safe_subpath(core.DATASETS_DIR / "Mentah", dataset_name)
    yolo_dir = core.get_safe_subpath(core.DATASETS_DIR / "YOLO", dataset_name)

    if mentah_dir is None or yolo_dir is None:
        return jsonify({"success": False, "message": "Path dataset tidak valid."}), 400

    try:
        if mentah_dir.exists():
            shutil.rmtree(mentah_dir)
        if yolo_dir.exists():
            shutil.rmtree(yolo_dir)
        core.invalidate_dataset_cache()
        return jsonify(
            {
                "success": True,
                "message": f"Dataset {dataset_name} berhasil dihapus keseluruhan.",
            }
        )
    except Exception as e:
        logger.error(f"Gagal menghapus keseluruhan dataset {core.sanitize_log(dataset_name)}: {core.sanitize_log(e)}")
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terjadi kesalahan internal pada server saat menghapus dataset.",
                }
            ),
            500,
        )


@dataset_bp.route("/training/datasets/<dataset_name>/reset", methods=["POST"])
def reset_dataset_split(dataset_name):
    if not core.is_safe_name(dataset_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_DATASET_NAME}), 400

    yolo_dir = core.get_safe_subpath(core.DATASETS_DIR / "YOLO", dataset_name)
    if yolo_dir is None:
        return jsonify({"success": False, "message": "Path dataset tidak valid."}), 400

    try:
        if yolo_dir.exists():
            shutil.rmtree(yolo_dir)
            core.invalidate_dataset_cache()
            return jsonify(
                {
                    "success": True,
                    "message": f"Partisi YOLO {dataset_name} berhasil di-reset. Silakan split ulang.",
                }
            )
        return jsonify(
            {
                "success": True,
                "message": f"Partisi YOLO {dataset_name} tidak ditemukan.",
            }
        )
    except Exception as e:
        logger.error(f"Gagal me-reset split YOLO untuk {core.sanitize_log(dataset_name)}: {core.sanitize_log(e)}")
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terjadi kesalahan internal pada server saat me-reset dataset.",
                }
            ),
            500,
        )


@dataset_bp.route("/training/datasets/<dataset_name>/augment", methods=["POST"])
def augment_dataset_route(dataset_name):
    if not core.is_safe_name(dataset_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_DATASET_NAME}), 400

    data = request.get_json(silent=True) or {}
    try:
        multiplier = int(data.get("multiplier", 2))
        if multiplier < 1 or multiplier > 10:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": "Multiplier augmentasi harus di antara 1 dan 10.",
                    }
                ),
                400,
            )
    except (ValueError, TypeError):
        return (
            jsonify({"success": False, "message": "Multiplier harus berupa angka."}),
            400,
        )

    mentah_dir = core.get_safe_subpath(core.DATASETS_DIR / "Mentah", dataset_name)
    if mentah_dir is None or not mentah_dir.exists():
        return jsonify({"success": False, "message": core.ERR_DATASET_NOT_FOUND}), 404

    config = data.get("config", {})

    AUGMENT_PROGRESS[dataset_name] = {
        "running": True,
        "current": 0,
        "total": 0,
        "percent": 0,
        "current_file": "Menyiapkan data...",
        "augmented_generated": 0,
        "done": False,
        "message": "Menyiapkan augmentasi & backup...",
    }

    def on_progress(current, total, current_file, generated):
        percent = int((current / total) * 100) if total > 0 else 0
        AUGMENT_PROGRESS[dataset_name] = {
            "running": True,
            "current": current,
            "total": total,
            "percent": percent,
            "current_file": current_file,
            "augmented_generated": generated,
            "done": False,
            "message": f"Memproses gambar {current}/{total}: {current_file}",
        }

    try:
        from augment import augment_dataset

        summary = augment_dataset(
            dataset_name, multiplier, config, progress_callback=on_progress
        )
        AUGMENT_PROGRESS[dataset_name] = {
            "running": False,
            "current": summary.get("processed_pairs", 0),
            "total": summary.get("processed_pairs", 0),
            "percent": 100,
            "current_file": "Selesai",
            "augmented_generated": summary.get("augmented_generated", 0),
            "done": True,
            "message": f"Augmentasi selesai. Berhasil membuat {summary.get('augmented_generated', 0)} data baru.",
        }
        if summary.get("errors"):
            for err in summary["errors"]:
                print(f"[AUGMENT ERROR] {err}")
        core.invalidate_dataset_cache()
        return jsonify(
            {
                "success": True,
                "message": f"Augmentasi selesai. Berhasil membuat {summary.get('augmented_generated', 0)} data baru (Backup tersimpan).",
                "summary": summary,
            }
        )
    except Exception as e:
        AUGMENT_PROGRESS[dataset_name] = {
            "running": False,
            "done": True,
            "error": str(e),
            "message": f"Gagal augmentasi: {e}",
        }
        logger.error(f"Gagal melakukan augmentasi {core.sanitize_log(dataset_name)}: {core.sanitize_log(e)}")
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terjadi kesalahan internal pada server saat melakukan augmentasi.",
                }
            ),
            500,
        )


@dataset_bp.route("/training/datasets/<dataset_name>/augment/status", methods=["GET"])
def augment_dataset_status(dataset_name):
    if not core.is_safe_name(dataset_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_DATASET_NAME}), 400
    status = AUGMENT_PROGRESS.get(
        dataset_name,
        {
            "running": False,
            "current": 0,
            "total": 0,
            "percent": 0,
            "current_file": "",
            "augmented_generated": 0,
            "done": False,
            "message": "Tidak ada proses augmentasi aktif.",
        },
    )
    return jsonify(status)


@dataset_bp.route("/training/datasets/<dataset_name>/augment/revert", methods=["POST"])
@dataset_bp.route("/training/datasets/<dataset_name>/revert", methods=["POST"])
def revert_dataset_augment(dataset_name):
    if not core.is_safe_name(dataset_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_DATASET_NAME}), 400

    mentah_dir = core.get_safe_subpath(core.DATASETS_DIR / "Mentah", dataset_name)
    if mentah_dir is None or not mentah_dir.exists():
        return jsonify({"success": False, "message": core.ERR_DATASET_NOT_FOUND}), 404

    try:
        from augment import revert_augmented_dataset

        res = revert_augmented_dataset(dataset_name)
        core.invalidate_dataset_cache()
        return jsonify(res)
    except Exception as e:
        logger.error(f"Gagal me-revert augmentasi dataset {core.sanitize_log(dataset_name)}: {core.sanitize_log(e)}")
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terjadi kesalahan internal saat mengembalikan data asli.",
                }
            ),
            500,
        )


def _build_dataset_zip(source_dir: Path, filter_aug: bool) -> io.BytesIO | None:
    """Build an in-memory ZIP of source_dir; return BytesIO or None if no files found."""
    memory_file = io.BytesIO()
    has_files = False
    with zipfile.ZipFile(memory_file, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(source_dir):
            for f in files:
                if f.startswith(".") or (filter_aug and "_aug_" in f):
                    continue
                file_path = Path(root) / f
                zf.write(file_path, file_path.relative_to(source_dir))
                has_files = True
    if not has_files:
        return None
    memory_file.seek(0)
    return memory_file


@dataset_bp.route("/training/datasets/<dataset_name>/backup/download", methods=["GET"])
@dataset_bp.route("/training/datasets/<dataset_name>/download-backup", methods=["GET"])
def download_dataset_backup(dataset_name):
    if not core.is_safe_name(dataset_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_DATASET_NAME}), 400

    # Backup augmentasi disimpan di datasets/Backup/Mentah/<dataset> (lihat src/augment.py).
    backup_dir = core.get_safe_subpath(
        core.DATASETS_DIR / "Backup" / "Mentah", dataset_name
    )
    if backup_dir is None or not backup_dir.exists():
        backup_dir = core.get_safe_subpath(core.DATASETS_DIR / "Backup", dataset_name)
    mentah_dir = core.get_safe_subpath(core.DATASETS_DIR / "Mentah", dataset_name)

    if backup_dir is not None and backup_dir.exists():
        source_dir = backup_dir
        filter_aug = False
    elif mentah_dir is not None and mentah_dir.exists():
        source_dir = mentah_dir
        filter_aug = True
    else:
        return jsonify({"success": False, "message": "Dataset atau backup tidak ditemukan."}), 404

    try:
        memory_file = _build_dataset_zip(source_dir, filter_aug)
        if memory_file is None:
            return jsonify({"success": False, "message": "Tidak ada file backup yang dapat diunduh."}), 404
        return send_file(
            memory_file,
            mimetype="application/zip",
            as_attachment=True,
            download_name=f"backup_{dataset_name}.zip",
        )
    except Exception as e:
        logger.error(f"Gagal membuat zip backup {core.sanitize_log(dataset_name)}: {core.sanitize_log(e)}")
        return jsonify({"success": False, "message": "Gagal membuat file backup zip."}), 500


@dataset_bp.route("/training/datasets/<dataset_name>/split", methods=["POST"])
def split_single_dataset_route(dataset_name):
    if not core.is_safe_name(dataset_name):
        return jsonify({"success": False, "message": core.ERR_INVALID_DATASET_NAME}), 400

    data = request.get_json(silent=True) or request.form.to_dict() or {}
    force = bool(data.get("force", True))

    mentah_dir = core.get_safe_subpath(core.DATASETS_DIR / "Mentah", dataset_name)
    if mentah_dir is None or not mentah_dir.exists():
        return (
            jsonify(
                {
                    "success": False,
                    "message": f"Dataset mentah '{dataset_name}' tidak ditemukan.",
                }
            ),
            404,
        )

    try:
        import buat_dataset

        importlib.reload(buat_dataset)
        summary = buat_dataset.split_all_datasets(force=force, target_name=dataset_name)
        core.invalidate_dataset_cache()
        if summary.get("processed"):
            count = summary["processed"][0].get("count", 0)
            return jsonify(
                {
                    "success": True,
                    "message": f"Dataset '{dataset_name}' berhasil di-split ke format YOLO ({count} gambar).",
                    "summary": summary,
                }
            )
        reason = "Data mentah atau label belum lengkap."
        if summary.get("skipped"):
            item = summary["skipped"][0]
            if isinstance(item, dict):
                reason = item.get("reason", reason)
        return (
            jsonify(
                {
                    "success": False,
                    "message": f"Gagal split dataset '{dataset_name}': {reason}",
                    "summary": summary,
                }
            ),
            400,
        )
    except Exception as e:
        logger.error(f"Gagal membagi dataset YOLO {core.sanitize_log(dataset_name)}: {core.sanitize_log(e)}")
        return (
            jsonify(
                {
                    "success": False,
                    "message": f"Terjadi kesalahan internal saat membagi dataset '{dataset_name}'.",
                }
            ),
            500,
        )


@dataset_bp.route("/training/split", methods=["POST"])
def split_dataset_route():
    data = request.get_json() or request.form.to_dict() or {}
    force = bool(data.get("force", False))
    try:
        import buat_dataset

        importlib.reload(buat_dataset)
        summary = buat_dataset.split_all_datasets(force=force)
        core.invalidate_dataset_cache()
        return jsonify(
            {
                "success": True,
                "message": "Proses split dataset selesai.",
                "summary": summary,
            }
        )
    except Exception as e:
        logger.error(f"Gagal membagi dataset YOLO: {core.sanitize_log(e)}")
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terjadi kesalahan internal pada server saat membagi dataset.",
                }
            ),
            500,
        )
