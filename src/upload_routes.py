import io
import logging
import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

import core
from extract_frames import extract_video_frames

logger = logging.getLogger(__name__)

upload_bp = Blueprint("upload", __name__)

# Jalur berkas yang baru dibuat oleh server pada sesi ini dan boleh dibatalkan (undo).
_UNDO_ALLOWLIST: set[str] = set()
_UNDO_ALLOWLIST_MAX = 20000


def _remember_undoable(paths: list) -> None:
    """Catat path hasil upload agar endpoint /undo-upload hanya menghapus berkas milik sesi ini."""
    for raw_path in paths:
        try:
            _UNDO_ALLOWLIST.add(Path(raw_path).resolve().as_posix())
        except OSError as exc:
            logger.debug(f"Path upload dilewati dari allowlist undo: {core.sanitize_log(exc)}")
            continue
    while len(_UNDO_ALLOWLIST) > _UNDO_ALLOWLIST_MAX:
        _UNDO_ALLOWLIST.pop()


@upload_bp.route("/api/categories")
def get_categories():
    raw_dir = core.DATASETS_DIR / "Mentah"
    if not raw_dir.exists():
        return jsonify({"categories": []})
    cats = sorted(core.list_subdir_names(raw_dir))
    return jsonify({"categories": cats})


@upload_bp.route("/api/defect-categories")
def get_defect_categories():
    kategori = request.args.get("kategori", "").strip()
    if not kategori or not core.is_safe_name(kategori):
        return jsonify({"categories": []})

    cat_dir = core.get_safe_subpath(core.DATASETS_DIR / "Mentah", kategori)
    if cat_dir is None or not cat_dir.exists():
        return jsonify({"categories": []})

    with os.scandir(cat_dir) as entries:
        defect_names = [
            entry.name
            for entry in entries
            if entry.is_dir() and entry.name not in core.DATA_FOLDER_NAMES
        ]
    defects = sorted(defect_names)
    return jsonify({"categories": defects})


@upload_bp.route("/uploads/list")
def list_uploads():
    files = []
    try:
        with os.scandir(core.UPLOAD_DIR) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue
                if os.path.splitext(entry.name)[1].lower() not in core.ALLOWED_VIDEO_EXT:
                    continue
                files.append(
                    {
                        "filename": entry.name,
                        "size_mb": round(entry.stat().st_size / (1024 * 1024), 2),
                    }
                )
    except OSError:
        files = []
    return jsonify({"uploads": files})


@upload_bp.route("/uploads/<filename>", methods=["DELETE"])
def delete_upload_file(filename):
    if not core.is_safe_name(filename):
        return jsonify({"success": False, "message": "Nama file tidak valid."}), 400

    target_file = core.get_safe_subpath(core.UPLOAD_DIR, filename)
    if target_file is not None and target_file.exists() and target_file.is_file():
        try:
            target_file.unlink()
            return jsonify(
                {"success": True, "message": f"File '{filename}' berhasil dihapus."}
            )
        except Exception as e:
            logger.error(f"Gagal menghapus file '{core.sanitize_log(filename)}': {core.sanitize_log(e)}")
            return (
                jsonify(
                    {
                        "success": False,
                        "message": "Terjadi kesalahan internal pada server saat menghapus file.",
                    }
                ),
                500,
            )
    return jsonify({"success": False, "message": "File tidak ditemukan."}), 404


@upload_bp.route("/upload", methods=["POST"])
def upload_video():
    kategori = request.form.get("kategori", "").strip()
    kategori_defect = request.form.get("kategori_defect", "").strip()
    try:
        frame_count = int(request.form.get("frame_count", 50))
        if frame_count < 1 or frame_count > 500:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": "Jumlah frame ekstraksi harus di antara 1 dan 500.",
                    }
                ),
                400,
            )
    except (ValueError, TypeError):
        return (
            jsonify({"success": False, "message": "frame_count harus berupa angka."}),
            400,
        )

    if not kategori or not kategori_defect:
        return (
            jsonify({"success": False, "message": core.ERR_INVALID_CATEGORY}),
            400,
        )

    if not core.is_safe_name(kategori) or not core.is_safe_name(kategori_defect):
        return (
            jsonify({"success": False, "message": core.ERR_INVALID_CATEGORY_CHARS}),
            400,
        )

    if "video_file" not in request.files:
        return jsonify({"success": False, "message": "File video belum dipilih."}), 400

    uploaded_file = request.files["video_file"]
    if uploaded_file.filename == "":
        return jsonify({"success": False, "message": "Nama file kosong."}), 400

    ext = Path(uploaded_file.filename).suffix.lower()
    if ext not in core.ALLOWED_VIDEO_EXT:
        return (
            jsonify(
                {
                    "success": False,
                    "message": f"Format file '{ext}' tidak didukung. Gunakan video: {', '.join(core.ALLOWED_VIDEO_EXT)}",
                }
            ),
            400,
        )

    safe_name = secure_filename(uploaded_file.filename)
    if not safe_name or not core.is_safe_name(safe_name):
        return jsonify({"success": False, "message": "Nama file tidak valid."}), 400

    source_path = core.UPLOAD_DIR / safe_name
    uploaded_file.save(source_path)

    target_mentah_img_dir = core.get_safe_subpath(
        core.DATASETS_DIR / "Mentah", kategori, kategori_defect, "images"
    )
    target_mentah_lbl_dir = core.get_safe_subpath(
        core.DATASETS_DIR / "Mentah", kategori, kategori_defect, "labels"
    )

    if target_mentah_img_dir is None or target_mentah_lbl_dir is None:
        return (
            jsonify({"success": False, "message": core.ERR_INVALID_DEST_PATH}),
            400,
        )

    target_mentah_img_dir.mkdir(parents=True, exist_ok=True)
    target_mentah_lbl_dir.mkdir(parents=True, exist_ok=True)

    success, extracted_files = extract_video_frames(
        source_video_path=str(source_path),
        destination_folder=str(target_mentah_img_dir),
        total_frames_needed=frame_count,
    )

    if not success:
        return (
            jsonify({"success": False, "message": "Gagal memproses video upload."}),
            500,
        )

    _remember_undoable(extracted_files)
    core.invalidate_dataset_cache()

    return jsonify(
        {
            "success": True,
            "message": f"Video berhasil diupload dan {len(extracted_files)} frame diekstraksi ke datasets/Mentah/{kategori}/{kategori_defect}/images/.",
            "uploaded_files": extracted_files,
        }
    )


@upload_bp.route("/upload-images", methods=["POST"])
def upload_images_batch():
    kategori = request.form.get("kategori", "").strip()
    kategori_defect = request.form.get("kategori_defect", "").strip()
    if not kategori or not kategori_defect:
        return (
            jsonify({"success": False, "message": core.ERR_INVALID_CATEGORY}),
            400,
        )

    if not core.is_safe_name(kategori) or not core.is_safe_name(kategori_defect):
        return (
            jsonify({"success": False, "message": core.ERR_INVALID_CATEGORY_CHARS}),
            400,
        )

    if "images" not in request.files:
        return (
            jsonify({"success": False, "message": "Tidak ada gambar yang dipilih."}),
            400,
        )

    uploaded_files = request.files.getlist("images")
    if not uploaded_files or uploaded_files[0].filename == "":
        return (
            jsonify(
                {"success": False, "message": "Tidak ada gambar valid yang dipilih."}
            ),
            400,
        )

    invalid_files = [
        f.filename
        for f in uploaded_files
        if Path(f.filename).suffix.lower() not in core.ALLOWED_IMAGE_EXT
    ]
    if invalid_files:
        return (
            jsonify(
                {
                    "success": False,
                    "message": f"Beberapa file bukan format gambar yang didukung ({', '.join(core.ALLOWED_IMAGE_EXT)}): {', '.join(invalid_files[:3])}",
                }
            ),
            400,
        )

    target_mentah_img_dir = core.get_safe_subpath(
        core.DATASETS_DIR / "Mentah", kategori, kategori_defect, "images"
    )
    target_mentah_lbl_dir = core.get_safe_subpath(
        core.DATASETS_DIR / "Mentah", kategori, kategori_defect, "labels"
    )

    if target_mentah_img_dir is None or target_mentah_lbl_dir is None:
        return (
            jsonify({"success": False, "message": core.ERR_INVALID_DEST_PATH}),
            400,
        )

    target_mentah_img_dir.mkdir(parents=True, exist_ok=True)
    target_mentah_lbl_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []
    for f in uploaded_files:
        safe_name = secure_filename(f.filename)
        if safe_name and core.is_safe_name(safe_name):
            unique_name = f"{int(time.time()*1000)}_{safe_name}"
            dest = target_mentah_img_dir / unique_name
            saved = False
            try:
                raw_bytes = f.read()
                if raw_bytes:
                    arr = np.frombuffer(raw_bytes, np.uint8)
                    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img_bgr is not None:
                        saved = core.save_normalized_image(
                            img_bgr, dest, max_dim=1280, jpeg_quality=85
                        )
            except Exception as exc:
                logger.debug(f"Normalisasi gambar upload dilewati: {core.sanitize_log(exc)}")
                saved = False
            if not saved:
                f.seek(0)
                f.save(dest)
            saved_files.append(str(dest.as_posix()))

    _remember_undoable(saved_files)
    core.invalidate_dataset_cache()

    return jsonify(
        {
            "success": True,
            "message": f"{len(saved_files)} gambar berhasil diupload ke datasets/Mentah/{kategori}/{kategori_defect}/images/.",
            "uploaded_files": saved_files,
        }
    )


def _save_label_files(
    uploaded_files: list,
    target_lbl_dir: Path,
    target_defect_dir: Path,
    matcher: core.StemMatcher | None,
) -> list[str]:
    """Save uploaded label .txt files to target_lbl_dir, matching stems to existing images."""
    saved = []
    for f in uploaded_files:
        safe_name = secure_filename(f.filename)
        if not safe_name or not core.is_safe_name(safe_name):
            continue
        if safe_name.lower() == core.CLASSES_TXT:
            dest = target_defect_dir / core.CLASSES_TXT
        else:
            raw_stem = Path(safe_name).stem
            matched_stem = matcher.match(raw_stem) if matcher is not None else None
            dest = target_lbl_dir / f"{matched_stem if matched_stem else raw_stem}.txt"
        f.save(dest)
        saved.append(str(dest.as_posix()))
    return saved


@upload_bp.route("/training/upload-labels-batch", methods=["POST"])
def upload_labels_batch():
    kategori = request.form.get("kategori", "").strip()
    kategori_defect = request.form.get("kategori_defect", "").strip()
    if not kategori or not kategori_defect:
        return (
            jsonify({"success": False, "message": core.ERR_INVALID_CATEGORY}),
            400,
        )

    if not core.is_safe_name(kategori) or not core.is_safe_name(kategori_defect):
        return (
            jsonify({"success": False, "message": core.ERR_INVALID_CATEGORY_CHARS}),
            400,
        )

    if "labels" not in request.files:
        return (
            jsonify(
                {"success": False, "message": "Tidak ada file label yang dipilih."}
            ),
            400,
        )

    uploaded_files = request.files.getlist("labels")
    if not uploaded_files or uploaded_files[0].filename == "":
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Tidak ada file label valid yang dipilih.",
                }
            ),
            400,
        )

    invalid_files = [
        f.filename for f in uploaded_files if Path(f.filename).suffix.lower() != ".txt"
    ]
    if invalid_files:
        return (
            jsonify(
                {
                    "success": False,
                    "message": f"Beberapa file bukan format .txt: {', '.join(invalid_files[:3])}",
                }
            ),
            400,
        )

    target_defect_dir = core.get_safe_subpath(
        core.DATASETS_DIR / "Mentah", kategori, kategori_defect
    )
    if target_defect_dir is None:
        return (
            jsonify({"success": False, "message": core.ERR_INVALID_DEST_PATH}),
            400,
        )

    target_mentah_lbl_dir = target_defect_dir / "labels"
    target_mentah_lbl_dir.mkdir(parents=True, exist_ok=True)

    target_img_dir = target_defect_dir / "images"
    saved_files = _save_label_files(
        uploaded_files,
        target_mentah_lbl_dir,
        target_defect_dir,
        core.folder_stem_matcher(target_img_dir),
    )
    _remember_undoable(saved_files)
    core.invalidate_dataset_cache()

    return jsonify(
        {
            "success": True,
            "message": f"{len(saved_files)} file label (.txt) berhasil diupload ke datasets/Mentah/{kategori}/{kategori_defect}/labels/.",
            "uploaded_files": saved_files,
        }
    )


from zip_importer import (
    _build_import_ops,
    _execute_import_operations,
    _gather_zip_entries,
    _resolve_classes_map,
    _validate_zip_constraints,
)


@upload_bp.route("/training/import-yolo-zip", methods=["POST"], strict_slashes=False)
@upload_bp.route("/training/import-labelstudio-zip", methods=["POST"], strict_slashes=False)
def import_yolo_zip():
    kategori = request.form.get("kategori", "").strip()
    target_defect = request.form.get("target_defect", "").strip()
    conflict_resolution = (
        request.form.get("conflict_resolution", "prompt").strip().lower()
    )

    if not kategori or not core.is_safe_name(kategori):
        return (
            jsonify({"success": False, "message": "Nama kategori produk tidak valid."}),
            400,
        )

    if target_defect and target_defect != "auto" and not core.is_safe_name(target_defect):
        return (
            jsonify({"success": False, "message": "Nama target defect tidak valid."}),
            400,
        )

    if "zip_file" not in request.files:
        return (
            jsonify({"success": False, "message": "File .zip tidak ditemukan dalam form."}),
            400,
        )

    zip_upload = request.files["zip_file"]
    if (
        not zip_upload
        or zip_upload.filename == ""
        or not zip_upload.filename.lower().endswith(".zip")
    ):
        return jsonify({"success": False, "message": "File harus berformat .zip."}), 400

    try:
        zip_bytes = zip_upload.read()
        zip_buffer = io.BytesIO(zip_bytes)
        with zipfile.ZipFile(zip_buffer, "r") as zf:
            is_valid, msg = _validate_zip_constraints(zf)
            if not is_valid:
                return jsonify({"success": False, "message": msg}), 400

            namelist = zf.namelist()
            classes_map = _resolve_classes_map(zf, namelist, target_defect)
            label_files, image_files, duplicate_entries = _gather_zip_entries(zf, namelist)

            if not label_files and not image_files:
                return (
                    jsonify(
                        {
                            "success": False,
                            "message": "Tidak ditemukan file label (.txt) atau gambar valid dalam file .zip.",
                        }
                    ),
                    400,
                )

            base_kategori_dir = core.DATASETS_DIR / "Mentah" / kategori
            operations, duplicate_files, boxes_skipped = _build_import_ops(
                label_files, image_files, base_kategori_dir, classes_map, target_defect
            )

            if not operations:
                return (
                    jsonify(
                        {
                            "success": False,
                            "message": "Tidak ada data yang cocok dengan kriteria filter yang dipilih.",
                        }
                    ),
                    400,
                )

            if conflict_resolution == "prompt" and duplicate_files:
                return jsonify(
                    {
                        "success": True,
                        "has_conflict": True,
                        "duplicate_count": len(duplicate_files),
                        "total_operations": len(operations),
                        "duplicate_files": duplicate_files[:20],
                        "classes_detected": sorted({op["defect"] for op in operations}),
                        "boxes_skipped_by_class_filter": boxes_skipped,
                        "duplicate_zip_entries": duplicate_entries,
                        "message": (
                            f"Ditemukan {len(duplicate_files)} file yang sudah ada di folder target."
                            f" {boxes_skipped} box dilewati karena kelasnya bukan '{target_defect}'."
                        ),
                    }
                )

            c_labels, c_images, s_dups, r_files = _execute_import_operations(
                zf, operations, conflict_resolution, base_kategori_dir
            )
            core.invalidate_dataset_cache()

            return jsonify(
                {
                    "success": True,
                    "has_conflict": False,
                    "message": (
                        f"Impor ZIP berhasil. {c_labels} label dan {c_images} gambar ditambahkan. "
                        f"{boxes_skipped} box dilewati karena kelasnya bukan target, "
                        f"{duplicate_entries} entri duplikat diabaikan."
                    ),
                    "summary": {
                        "labels_created": c_labels,
                        "images_created": c_images,
                        "duplicates_skipped": s_dups,
                        "files_replaced": r_files,
                        "classes_imported": sorted({op["defect"] for op in operations}),
                        "boxes_skipped_by_class_filter": boxes_skipped,
                        "duplicate_zip_entries": duplicate_entries,
                    },
                }
            )

    except zipfile.BadZipFile:
        return (
            jsonify({"success": False, "message": "File ZIP rusak atau tidak valid."}),
            400,
        )
    except Exception as e:
        logger.error(f"Gagal mengimpor ZIP dataset: {core.sanitize_log(e)}")
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terjadi kesalahan saat memproses file ZIP.",
                }
            ),
            500,
        )


@upload_bp.route("/undo-upload", methods=["POST"])
def undo_upload():
    data = request.get_json()
    if not data or "files" not in data:
        return (
            jsonify({"success": False, "message": "Daftar file tidak ditemukan."}),
            400,
        )

    files_to_delete = data.get("files", [])
    if not isinstance(files_to_delete, list):
        return (
            jsonify({"success": False, "message": "Daftar file tidak valid."}),
            400,
        )

    deleted_count = 0
    skipped_count = 0

    for file_path in files_to_delete:
        try:
            p = Path(file_path).resolve()
            mentah_resolved = (core.DATASETS_DIR / "Mentah").resolve()
            p.relative_to(mentah_resolved)
            key = p.as_posix()
            # Hanya berkas yang benar-benar dibuat lewat upload di sesi ini yang boleh dihapus.
            if key not in _UNDO_ALLOWLIST:
                skipped_count += 1
                continue
            _UNDO_ALLOWLIST.discard(key)
            if p.exists() and p.is_file():
                p.unlink()
                deleted_count += 1
        except Exception as exc:
            logger.warning(f"Berkas undo dilewati: {core.sanitize_log(exc)}")
            skipped_count += 1

    if deleted_count > 0:
        core.invalidate_dataset_cache()

    message = f"{deleted_count} file berhasil dibatalkan (dihapus)."
    if skipped_count:
        message += f" {skipped_count} file dilewati karena bukan hasil upload sesi ini."
    return jsonify({"success": True, "message": message})
