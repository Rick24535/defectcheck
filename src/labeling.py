import contextlib
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import yaml
from flask import Blueprint, jsonify, render_template, request, send_file

import core
import rust_accel

logger = logging.getLogger(__name__)

ALLOWED_IMAGE_EXT = core.ALLOWED_IMAGE_EXT
_is_safe_name = core.is_safe_name
_get_safe_subpath = core.get_safe_subpath


NO_DEFECT_FOLDER = core.NO_DEFECT_FOLDER

_SCAN_CACHE_LOCK = threading.Lock()
_SCAN_CACHE_TTL = 15.0
_SCAN_CACHE = {"version": -1, "ts": 0.0, "datasets": None}


def _resolve_classes(prod_folder: Path, subfolder: str = "") -> list[str]:
    """Urutan nama kelas dataset, sama dengan yang dipakai saat split ke YOLO."""
    return core.resolve_dataset_classes(prod_folder, subfolder)


def _resolve_target_folder(mentah_dir: Path, dataset: str, subfolder: str = "") -> Path | None:
    if not _is_safe_name(dataset):
        return None
    if subfolder:
        return _get_safe_subpath(mentah_dir, dataset, subfolder)
    return _get_safe_subpath(mentah_dir, dataset)


def _resolve_request_folders(
    mentah_dir: Path, dataset: str, subfolder: str = ""
) -> tuple[Path, Path] | None:
    """Pasangan (folder dataset, folder target) untuk request API labeling."""
    if not _is_safe_name(dataset):
        return None
    prod_folder = _get_safe_subpath(mentah_dir, dataset)
    target_folder = _resolve_target_folder(mentah_dir, dataset, subfolder)
    if prod_folder is None or target_folder is None:
        return None
    return prod_folder, target_folder


def _parse_conf(data: dict) -> float:
    try:
        return max(0.05, min(0.95, float(data.get("conf", 0.25))))
    except (TypeError, ValueError):
        return 0.25


def _parse_active_class_id(data: dict) -> int:
    try:
        return max(0, int(data.get("active_class_id", 0)))
    except (TypeError, ValueError):
        return 0


def _count_folder(folder: Path) -> tuple[int, int]:
    img_dir = folder / "images"
    lbl_dir = folder / "labels"
    return _count_image_entries(img_dir), _count_label_entries(lbl_dir)


def _count_image_entries(img_dir: Path) -> int:
    """Hitung gambar via os.scandir: Path.is_file() per entri menambah satu stat (~90 us)."""
    total = 0
    try:
        with os.scandir(img_dir) as entries:
            for entry in entries:
                if entry.is_file() and os.path.splitext(entry.name)[1].lower() in ALLOWED_IMAGE_EXT:
                    total += 1
    except OSError:
        return 0
    return total


def _count_label_entries(lbl_dir: Path) -> int:
    total = 0
    try:
        with os.scandir(lbl_dir) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.lower().endswith(".txt"):
                    total += 1
    except OSError:
        return 0
    return total


def _scan_labeling_datasets(mentah_dir: Path) -> list[dict]:
    """Daftar dataset + hitungan berkas, di-cache karena memindai ratusan gambar."""
    if not mentah_dir.exists():
        return []
    version = core.get_dataset_cache_version()
    with _SCAN_CACHE_LOCK:
        if (
            _SCAN_CACHE["datasets"] is not None
            and _SCAN_CACHE["version"] == version
            and (time.monotonic() - _SCAN_CACHE["ts"]) < _SCAN_CACHE_TTL
        ):
            return _SCAN_CACHE["datasets"]

    datasets = _build_labeling_datasets(mentah_dir)
    with _SCAN_CACHE_LOCK:
        _SCAN_CACHE.update(version=version, ts=time.monotonic(), datasets=datasets)
    return datasets

def _build_labeling_datasets(mentah_dir: Path) -> list[dict]:
    datasets = []
    with os.scandir(mentah_dir) as entries:
        prod_dirs = sorted(
            (Path(entry.path) for entry in entries if entry.is_dir()),
            key=lambda p: p.name.lower(),
        )
    for prod_folder in prod_dirs:
        subfolders = []
        total_imgs = 0
        total_lbls = 0

        if (prod_folder / "images").is_dir():
            ic, lc = _count_folder(prod_folder)
            total_imgs += ic
            total_lbls += lc
            subfolders.append({"name": "", "label": "(Root)", "img_count": ic, "label_count": lc})

        with os.scandir(prod_folder) as entries:
            sub_dirs = sorted(
                (
                    Path(entry.path)
                    for entry in entries
                    if entry.is_dir()
                    and entry.name not in core.DATA_FOLDER_NAMES
                    and not entry.name.startswith(".")
                ),
                key=lambda p: p.name.lower(),
            )
        for sub in sub_dirs:
            if (sub / "images").is_dir():
                ic, lc = _count_folder(sub)
                total_imgs += ic
                total_lbls += lc
                subfolders.append({"name": sub.name, "label": sub.name, "img_count": ic, "label_count": lc})

        if total_imgs == 0 and not subfolders:
            continue

        datasets.append({
            "name": prod_folder.name,
            "img_count": total_imgs,
            "label_count": total_lbls,
            "subfolders": subfolders,
            "classes": _resolve_classes(prod_folder),
        })
    return datasets


def _label_info(lbl_dir: Path, stem: str) -> tuple[bool, int]:
    try:
        with open(lbl_dir / f"{stem}.txt", "rb") as handle:
            return True, sum(1 for line in handle if line.strip())
    except FileNotFoundError:
        return False, 0
    except OSError:
        return True, 0


def _scan_images_fallback(
    img_dir: Path, lbl_dir: Path, dataset: str, subfolder: str
) -> list[dict]:
    """Daftar gambar + hitung box tanpa Rust: satu scandir, lalu baca label paralel.

    Open file label ~0.2 ms/berkas di Windows, jadi pembacaan disebar ke beberapa thread
    (I/O melepas GIL) alih-alih menambah stat per gambar.
    """
    try:
        with os.scandir(img_dir) as entries:
            items = sorted(
                (
                    (entry.name, os.path.splitext(entry.name)[0])
                    for entry in entries
                    if entry.is_file()
                    and os.path.splitext(entry.name)[1].lower() in ALLOWED_IMAGE_EXT
                ),
                key=lambda item: (item[0].lower(), item[0]),
            )
    except OSError:
        return []
    if not items:
        return []

    stems = [stem for _, stem in items]
    workers = min(8, (os.cpu_count() or 2), len(stems))
    if workers > 1 and len(stems) >= 64:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            label_info = list(pool.map(lambda s: _label_info(lbl_dir, s), stems))
    else:
        label_info = [_label_info(lbl_dir, stem) for stem in stems]

    url_prefix = f"/api/labeling/image/{dataset}/{subfolder}" if subfolder else f"/api/labeling/image/{dataset}"
    return [
        {
            "filename": name,
            "stem": stem,
            "has_label": has_label,
            "box_count": box_count,
            "url": f"{url_prefix}/{name}",
        }
        for (name, stem), (has_label, box_count) in zip(items, label_info)
    ]


_IMAGES_CACHE_LOCK = threading.Lock()
_IMAGES_CACHE_TTL = 15.0
_IMAGES_CACHE_MAX = 32
_IMAGES_CACHE: dict[tuple, tuple[float, list[dict]]] = {}


def _list_images_cached(img_dir: Path, lbl_dir: Path, dataset: str, subfolder: str) -> list[dict]:
    """Daftar isi folder gambar dengan cache per versi data.

    Pemindaian 2000 gambar butuh ~60 ms (Rust) / ~80 ms (Python); isi folder tidak berubah
    selama tidak ada upload/label baru, dan setiap mutasi menaikkan versi cache dataset.
    """
    key = (core.get_dataset_cache_version(), dataset, subfolder)
    now = time.monotonic()
    with _IMAGES_CACHE_LOCK:
        cached = _IMAGES_CACHE.get(key)
    if cached is not None and (now - cached[0]) < _IMAGES_CACHE_TTL:
        return cached[1]

    images = rust_accel.scan_labeling_images(img_dir, lbl_dir, dataset, subfolder)
    if images is None:
        images = _scan_images_fallback(img_dir, lbl_dir, dataset, subfolder)
    with _IMAGES_CACHE_LOCK:
        if len(_IMAGES_CACHE) >= _IMAGES_CACHE_MAX:
            _IMAGES_CACHE.clear()
        _IMAGES_CACHE[key] = (time.monotonic(), images)
    return images

def _read_text_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            return handle.read()
    except OSError:
        return ""


def _count_boxes_per_class_in_dir(label_dir: Path) -> dict[int, int]:
    """Hitung jumlah bounding box per class_id di satu folder label."""
    counts: dict[int, int] = {}
    try:
        with os.scandir(label_dir) as entries:
            label_paths = [
                entry.path
                for entry in entries
                if entry.is_file() and entry.name.lower().endswith(".txt")
            ]
    except OSError:
        return counts
    if not label_paths:
        return counts
    for label_path in label_paths:
        for line in _read_text_file(label_path).splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                class_id = int(float(parts[0]))
            except ValueError:
                continue
            counts[class_id] = counts.get(class_id, 0) + 1
    return counts


def _count_boxes_per_class(prod_folder: Path) -> dict[int, int]:
    """Hitung jumlah bounding box per class_id di seluruh folder label produk ini."""
    label_dirs = []
    if (prod_folder / "labels").is_dir():
        label_dirs.append(prod_folder / "labels")
    try:
        with os.scandir(prod_folder) as entries:
            sub_dirs = [
                Path(entry.path)
                for entry in entries
                if entry.is_dir() and entry.name not in core.DATA_FOLDER_NAMES
            ]
    except OSError:
        sub_dirs = []
    label_dirs.extend(sub / "labels" for sub in sub_dirs if (sub / "labels").is_dir())

    counts: dict[int, int] = {}
    for label_dir in label_dirs:
        for cid, cnt in _count_boxes_per_class_in_dir(label_dir).items():
            counts[cid] = counts.get(cid, 0) + cnt
    return counts


def _read_yolo_boxes(lbl_path: Path) -> list[dict]:
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append({"class_id": cls_id, "x": cx, "y": cy, "w": w, "h": h})
        except ValueError:
            continue
    return boxes


def _compute_iou(box_a: dict, box_b: dict) -> float:
    """Compute Intersection-over-Union (IoU) for two normalized YOLO boxes {x, y, w, h}."""
    ax1 = box_a["x"] - box_a["w"] / 2.0
    ay1 = box_a["y"] - box_a["h"] / 2.0
    ax2 = box_a["x"] + box_a["w"] / 2.0
    ay2 = box_a["y"] + box_a["h"] / 2.0

    bx1 = box_b["x"] - box_b["w"] / 2.0
    by1 = box_b["y"] - box_b["h"] / 2.0
    bx2 = box_b["x"] + box_b["w"] / 2.0
    by2 = box_b["y"] + box_b["h"] / 2.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _extract_predicted_boxes(
    results,
    target_classes: list[str],
    fallback_cls_id: int = 0,
) -> list[dict]:
    """Convert Ultralytics prediction results into normalized YOLO boxes with name-based class mapping."""
    if not results or results[0].boxes is None or not target_classes:
        return []

    res = results[0]
    raw_names = getattr(res, "names", {}) or {}
    target_map = {c.strip().lower(): idx for idx, c in enumerate(target_classes) if c.strip()}
    if isinstance(raw_names, dict):
        model_names_list = [str(v) for v in raw_names.values()]
    else:
        model_names_list = [str(v) for v in raw_names]
    has_name_overlap = any(n.strip().lower() in target_map for n in model_names_list)
    safe_fallback = fallback_cls_id if 0 <= fallback_cls_id < len(target_classes) else 0

    strict_boxes: list[dict] = []
    fallback_boxes: list[dict] = []

    for b in res.boxes:
        raw_cls_id = int(b.cls[0].item())
        conf_val = round(float(b.conf[0].item()), 4) if getattr(b, "conf", None) is not None else None
        if isinstance(raw_names, dict):
            pred_name = str(raw_names.get(raw_cls_id, "")).strip()
        elif 0 <= raw_cls_id < len(raw_names):
            pred_name = str(raw_names[raw_cls_id]).strip()
        else:
            pred_name = ""

        cx, cy, w, h = [float(v) for v in b.xywhn[0].tolist()]
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))
        if w <= 0.0 or h <= 0.0:
            continue

        pred_key = pred_name.lower()
        if pred_key in target_map:
            mapped_cls_id = target_map[pred_key]
        elif not has_name_overlap:
            mapped_cls_id = (
                raw_cls_id
                if (len(target_classes) > 1 and 0 <= raw_cls_id < len(target_classes))
                else safe_fallback
            )
        else:
            mapped_cls_id = None

        if mapped_cls_id is not None:
            strict_boxes.append({
                "class_id": mapped_cls_id,
                "x": cx,
                "y": cy,
                "w": w,
                "h": h,
                "conf": conf_val,
                "pred_label": pred_name,
            })

        fallback_boxes.append({
            "class_id": mapped_cls_id if mapped_cls_id is not None else safe_fallback,
            "x": cx,
            "y": cy,
            "w": w,
            "h": h,
            "conf": conf_val,
            "pred_label": pred_name,
        })

    return strict_boxes if strict_boxes else fallback_boxes


def _build_predict_kwargs(conf: float) -> tuple[dict, bool]:
    """Build Ultralytics predict kwargs with proper .pt vs .onnx/.engine FP16 guard."""
    use_cuda = core.ACTIVE_DEVICE.startswith("cuda") and core.is_cuda_available()
    is_pt_model = core.LOADED_MODEL_EXT == ".pt"
    device_target = 0 if use_cuda else "cpu"
    quantize_target = 16 if (is_pt_model and use_cuda and core.ACTIVE_HALF_PRECISION) else None
    kwargs = {
        "conf": conf,
        "device": device_target,
        "verbose": False,
    }
    if quantize_target is not None:
        kwargs["quantize"] = quantize_target
    return kwargs, is_pt_model


def _prepare_labeling_model(
    get_loaded_model: Callable[[], tuple[object, str]] | None,
    requested_model: str = "",
) -> tuple[object | None, str]:
    """Load requested model (if valid and not active) or ensure default model is loaded."""
    if get_loaded_model is None:
        return None, ""
    if requested_model:
        available_names = {m["name"] for m in core.get_available_models(core.PROD_MODELS_DIR)}
        if requested_model in available_names and (
            core.CURRENT_MODEL_NAME != requested_model or core.LOADED_YOLO_MODEL is None
        ):
            core.load_yolo_model(requested_model)
        else:
            core.ensure_model_loaded()
    else:
        core.ensure_model_loaded()
    return get_loaded_model()


def create_labeling_blueprint(
    datasets_dir: Path,
    get_loaded_model: Callable[[], tuple[object, str]] | None = None,
) -> Blueprint:
    """Create the inbuilt YOLO bounding-box labeling Blueprint."""
    bp = Blueprint("labeling", __name__)
    mentah_dir = datasets_dir / "Mentah"

    _register_dataset_routes(bp, mentah_dir)
    _register_image_routes(bp, mentah_dir)
    _register_class_routes(bp, mentah_dir)
    _register_predict_routes(bp, mentah_dir, get_loaded_model)

    return bp


def _register_dataset_routes(bp: Blueprint, mentah_dir: Path) -> None:
    @bp.route("/labeling")
    def labeling_page():
        return render_template("labeling.html", active_page="labeling")

    @bp.route("/api/labeling/datasets")
    def list_labeling_datasets():
        if core.CURRENT_MODEL_NAME == core.NO_MODEL_NAME:
            core.prepopulate_initial_model_state()

        available_models = []
        seen_models = set()
        for m in core.get_available_models(core.PROD_MODELS_DIR):
            if m["name"] not in seen_models:
                seen_models.add(m["name"])
                available_models.append(m["name"])
        active_model = "" if core.CURRENT_MODEL_NAME == core.NO_MODEL_NAME else core.CURRENT_MODEL_NAME

        if not mentah_dir.exists():
            return jsonify({
                "success": True,
                "datasets": [],
                "models": available_models,
                "active_model": active_model,
            })

        return jsonify({
            "success": True,
            "datasets": _scan_labeling_datasets(mentah_dir),
            "models": available_models,
            "active_model": active_model,
        })


def _register_image_routes(bp: Blueprint, mentah_dir: Path) -> None:
    @bp.route("/api/labeling/images")
    def list_labeling_images():
        dataset = request.args.get("dataset", "").strip()
        subfolder = request.args.get("subfolder", "").strip()

        folders = _resolve_request_folders(mentah_dir, dataset, subfolder)
        if folders is None or not folders[1].exists():
            return jsonify({"success": False, "message": "Dataset atau subfolder tidak ditemukan."}), 404
        prod_folder, target_folder = folders

        img_dir = target_folder / "images"
        lbl_dir = target_folder / "labels"
        images = []

        if img_dir.exists():
            images = _list_images_cached(img_dir, lbl_dir, dataset, subfolder)

        return jsonify({
            "success": True,
            "images": images,
            "classes": _resolve_classes(prod_folder, subfolder),
        })

    @bp.route("/api/labeling/image/<dataset>/<filename>")
    @bp.route("/api/labeling/image/<dataset>/<subfolder>/<filename>")
    def serve_labeling_image(dataset: str, filename: str, subfolder: str = ""):
        folders = _resolve_request_folders(mentah_dir, dataset, subfolder)
        if folders is None:
            return jsonify({"success": False, "message": "Path tidak valid."}), 400
        target_folder = folders[1]
        img_path = _get_safe_subpath(target_folder / "images", filename)
        if img_path is None or not img_path.is_file():
            return jsonify({"success": False, "message": "Gambar tidak ditemukan."}), 404
        return send_file(img_path)

    @bp.route("/api/labeling/annotations", methods=["GET", "POST", "DELETE"])
    def handle_annotations():
        if request.method == "GET":
            dataset = request.args.get("dataset", "").strip()
            subfolder = request.args.get("subfolder", "").strip()
            filename = request.args.get("filename", "").strip()
        else:
            data = request.get_json(silent=True) or {}
            dataset = str(data.get("dataset", "")).strip()
            subfolder = str(data.get("subfolder", "")).strip()
            filename = str(data.get("filename", "")).strip()

        folders = _resolve_request_folders(mentah_dir, dataset, subfolder)
        if folders is None or not _is_safe_name(filename):
            return jsonify({"success": False, "message": "Parameter dataset atau file tidak valid."}), 400
        prod_folder, target_folder = folders

        img_path = _get_safe_subpath(target_folder / "images", filename)
        if img_path is None or not img_path.is_file():
            return jsonify({"success": False, "message": "File gambar tidak ditemukan."}), 404

        lbl_dir = target_folder / "labels"
        lbl_path = lbl_dir / f"{img_path.stem}.txt"

        if request.method == "GET":
            return jsonify({
                "success": True,
                "boxes": _read_yolo_boxes(lbl_path),
                "has_label": lbl_path.exists(),
                "classes": _resolve_classes(prod_folder, subfolder),
            })

        if request.method == "DELETE":
            if lbl_path.exists():
                lbl_path.unlink()
            core.invalidate_dataset_cache()
            return jsonify({"success": True, "message": "Label berhasil dihapus."})

        # POST: save boxes
        raw_boxes = data.get("boxes", [])
        if not isinstance(raw_boxes, list):
            return jsonify({"success": False, "message": "Format boxes tidak valid."}), 400

        lines = []
        for b in raw_boxes:
            try:
                cls_id = int(b["class_id"])
                cx = float(b["x"])
                cy = float(b["y"])
                w = float(b["w"])
                h = float(b["h"])
            except (KeyError, TypeError, ValueError):
                return jsonify({"success": False, "message": "Koordinat bounding box tidak valid."}), 400

            if cls_id < 0 or not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                return jsonify({"success": False, "message": "Nilai koordinat YOLO harus berada di rentang [0, 1]."}), 400

            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        lbl_dir.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        core.invalidate_dataset_cache()

        return jsonify({
            "success": True,
            "message": f"Label disimpan ({len(lines)} box).",
            "box_count": len(lines),
        })


def _register_class_routes(bp: Blueprint, mentah_dir: Path) -> None:
    @bp.route("/api/labeling/classes", methods=["POST"])
    def update_classes():
        data = request.get_json(silent=True) or {}
        dataset = str(data.get("dataset", "")).strip()
        subfolder = str(data.get("subfolder", "")).strip()
        classes = data.get("classes", [])

        if not _is_safe_name(dataset) or not isinstance(classes, list) or not classes:
            return jsonify({"success": False, "message": "Dataset atau daftar kelas tidak valid."}), 400

        prod_folder = _get_safe_subpath(mentah_dir, dataset)
        if prod_folder is None or not prod_folder.exists():
            return jsonify({"success": False, "message": "Dataset tidak ditemukan."}), 404

        target_folder = prod_folder
        if subfolder:
            target_folder = _resolve_target_folder(mentah_dir, dataset, subfolder)
            if target_folder is None:
                return jsonify({"success": False, "message": "Subfolder tidak valid."}), 400
            if not target_folder.exists():
                return jsonify({"success": False, "message": "Subfolder tidak ditemukan."}), 404

        clean_classes = [str(c).strip() for c in classes if str(c).strip()]
        if not clean_classes:
            return jsonify({"success": False, "message": "Minimal 1 kelas diperlukan."}), 400

        # Menambah/mengganti nama kelas aman; mengurangi jumlah kelas tidak boleh
        # dilakukan tanpa sadar karena label dengan class_id >= nc menjadi tidak valid.
        boxes_per_class = (
            _count_boxes_per_class_in_dir(target_folder / "labels")
            if subfolder
            else _count_boxes_per_class(prod_folder)
        )
        invalid_ids = sorted(cid for cid in boxes_per_class if cid >= len(clean_classes))
        if invalid_ids and not bool(data.get("force", False)):
            affected = sum(boxes_per_class[cid] for cid in invalid_ids)
            return (
                jsonify(
                    {
                        "success": False,
                        "message": (
                            f"{affected} bounding box memakai class id {invalid_ids} yang tidak ada "
                            f"pada daftar {len(clean_classes)} kelas baru. Perbaiki/hapus label tersebut "
                            "terlebih dahulu, atau kirim ulang dengan force=true."
                        ),
                        "invalid_class_ids": invalid_ids,
                        "affected_boxes": affected,
                    }
                ),
                409,
            )

        if subfolder:
            (target_folder / "classes.txt").write_text("\n".join(clean_classes) + "\n", encoding="utf-8")
        else:
            yaml_path = prod_folder / "data.yaml"
            if yaml_path.exists():
                try:
                    loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
                    if not isinstance(loaded, dict):
                        loaded = {}
                    loaded["nc"] = len(clean_classes)
                    loaded["names"] = clean_classes
                    yaml_path.write_text(yaml.safe_dump(loaded, sort_keys=False), encoding="utf-8")
                except Exception as e:
                    return jsonify({"success": False, "message": f"Gagal memperbarui data.yaml: {e}"}), 500
            else:
                (prod_folder / "classes.txt").write_text("\n".join(clean_classes) + "\n", encoding="utf-8")

        core.invalidate_dataset_cache()
        return jsonify({"success": True, "classes": clean_classes, "message": "Daftar kelas diperbarui."})


def _register_predict_routes(bp: Blueprint, mentah_dir: Path, get_loaded_model) -> None:
    @bp.route("/api/labeling/auto-predict", methods=["POST"])
    def auto_predict_boxes():
        if get_loaded_model is None:
            return jsonify({"success": False, "message": "Model inference tidak tersedia."}), 400

        data = request.get_json(silent=True) or {}
        dataset = str(data.get("dataset", "")).strip()
        subfolder = str(data.get("subfolder", "")).strip()
        filename = str(data.get("filename", "")).strip()
        requested_model = str(data.get("model_name", "")).strip()
        conf = _parse_conf(data)
        active_class_id = _parse_active_class_id(data)

        if subfolder and subfolder.lower() == NO_DEFECT_FOLDER:
            return jsonify({
                "success": True,
                "boxes": [],
                "model": requested_model or core.CURRENT_MODEL_NAME,
                "message": "Folder Normal merupakan baseline tanpa defek (tidak memakai bounding box).",
            })

        folders = _resolve_request_folders(mentah_dir, dataset, subfolder)
        if folders is None or not _is_safe_name(filename):
            return jsonify({"success": False, "message": "Parameter tidak valid."}), 400
        prod_folder, target_folder = folders

        img_path = _get_safe_subpath(target_folder / "images", filename)
        if img_path is None or not img_path.is_file():
            return jsonify({"success": False, "message": "Gambar tidak ditemukan."}), 404

        model, model_name = _prepare_labeling_model(get_loaded_model, requested_model)
        if model is None:
            return jsonify({
                "success": False,
                "message": "Belum ada model YOLO yang dimuat. Deploy/muat model terlebih dahulu.",
            }), 400

        target_classes = _resolve_classes(prod_folder, subfolder)

        try:
            predict_kwargs, _ = _build_predict_kwargs(conf)
            infer_ctx = (
                core.torch.inference_mode()
                if core.torch is not None
                else contextlib.nullcontext()
            )
            with core.MODEL_LOCK:
                with infer_ctx:
                    results = model.predict(str(img_path), **predict_kwargs)
            boxes = _extract_predicted_boxes(
                results,
                target_classes,
                fallback_cls_id=active_class_id,
            )
            return jsonify({
                "success": True,
                "boxes": boxes,
                "model": model_name,
                "message": f"Auto-predict ({model_name}, conf≥{int(conf * 100)}%) menemukan {len(boxes)} objek.",
            })
        except Exception as e:
            logger.error(f"Auto-predict error: {e}")
            return jsonify({"success": False, "message": "Gagal menjalankan auto-predict pada gambar."}), 500

    @bp.route("/api/labeling/auto-predict-batch", methods=["POST"])
    def auto_predict_batch():
        if get_loaded_model is None:
            return jsonify({"success": False, "message": "Model inference tidak tersedia."}), 400

        data = request.get_json(silent=True) or {}
        dataset = str(data.get("dataset", "")).strip()
        subfolder = str(data.get("subfolder", "")).strip()
        requested_model = str(data.get("model_name", "")).strip()
        only_unlabeled = bool(data.get("only_unlabeled", True))
        merge_mode = str(data.get("merge_mode", "smart")).strip().lower()
        conf = _parse_conf(data)
        active_class_id = _parse_active_class_id(data)

        if subfolder and subfolder.lower() == NO_DEFECT_FOLDER:
            return jsonify({
                "success": False,
                "message": "Folder Normal merupakan baseline tanpa defek (tidak memerlukan auto-predict).",
            }), 400

        folders = _resolve_request_folders(mentah_dir, dataset, subfolder)
        if folders is None or not folders[1].exists():
            return jsonify({"success": False, "message": "Dataset atau subfolder tidak valid."}), 400
        prod_folder, target_folder = folders

        img_dir = target_folder / "images"
        lbl_dir = target_folder / "labels"
        if not img_dir.exists():
            return jsonify({"success": False, "message": "Folder images tidak ditemukan."}), 404

        with os.scandir(img_dir) as entries:
            all_imgs = sorted(
                (
                    Path(entry.path)
                    for entry in entries
                    if entry.is_file() and os.path.splitext(entry.name)[1].lower() in ALLOWED_IMAGE_EXT
                ),
                key=lambda p: p.name.lower(),
            )
        if only_unlabeled:
            existing_labels: dict[str, int] = {}
            try:
                with os.scandir(lbl_dir) as entries:
                    for entry in entries:
                        if entry.is_file():
                            existing_labels[entry.name.lower()] = entry.stat().st_size
            except OSError:
                existing_labels = {}
            candidates = [p for p in all_imgs if existing_labels.get(f"{p.stem}.txt".lower(), 0) == 0]
        else:
            candidates = all_imgs

        if not candidates:
            return jsonify({
                "success": True,
                "processed": 0,
                "labeled_files": 0,
                "total_boxes": 0,
                "model": requested_model or core.CURRENT_MODEL_NAME,
                "message": "Tidak ada gambar yang perlu dilabel otomatis.",
            })

        model, model_name = _prepare_labeling_model(get_loaded_model, requested_model)
        if model is None:
            return jsonify({
                "success": False,
                "message": "Belum ada model YOLO yang dimuat. Deploy/muat model terlebih dahulu.",
            }), 400

        target_classes = _resolve_classes(prod_folder, subfolder)
        labeled_files = 0
        total_boxes = 0

        try:
            predict_kwargs, is_pt_model = _build_predict_kwargs(conf)
            chunk_size = 8 if is_pt_model else 1
            infer_ctx = (
                core.torch.inference_mode()
                if core.torch is not None
                else contextlib.nullcontext()
            )

            for i in range(0, len(candidates), chunk_size):
                chunk = candidates[i : i + chunk_size]
                with core.MODEL_LOCK:
                    with infer_ctx:
                        try:
                            chunk_results = model.predict(
                                [str(p) for p in chunk] if len(chunk) > 1 else str(chunk[0]),
                                **predict_kwargs,
                            )
                        except Exception:
                            if len(chunk) <= 1:
                                raise
                            chunk_results = []
                            for img_p in chunk:
                                single_res = model.predict(str(img_p), **predict_kwargs)
                                chunk_results.extend(single_res)

                for img_p, res in zip(chunk, chunk_results):
                    pred_boxes = _extract_predicted_boxes(
                        [res],
                        target_classes,
                        fallback_cls_id=active_class_id,
                    )
                    lbl_path = lbl_dir / f"{img_p.stem}.txt"
                    if merge_mode != "replace" and lbl_path.exists():
                        existing = _read_yolo_boxes(lbl_path)
                        final_boxes = list(existing)
                        for nb in pred_boxes:
                            if all(_compute_iou(eb, nb) < 0.5 for eb in existing):
                                final_boxes.append(nb)
                    else:
                        final_boxes = pred_boxes

                    if not final_boxes:
                        continue

                    lines = []
                    for b in final_boxes:
                        cls_id = int(b["class_id"])
                        cx = max(0.0, min(1.0, float(b["x"])))
                        cy = max(0.0, min(1.0, float(b["y"])))
                        w = float(b["w"])
                        h = float(b["h"])
                        if cls_id >= 0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0:
                            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

                    if lines:
                        lbl_dir.mkdir(parents=True, exist_ok=True)
                        lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                        labeled_files += 1
                        total_boxes += len(lines)

            if labeled_files > 0:
                core.invalidate_dataset_cache()

            return jsonify({
                "success": True,
                "processed": len(candidates),
                "labeled_files": labeled_files,
                "total_boxes": total_boxes,
                "model": model_name,
                "message": f"Batch Auto-Predict ({model_name}) selesai: {labeled_files}/{len(candidates)} gambar dilabel ({total_boxes} box).",
            })
        except Exception as e:
            logger.error(f"Batch auto-predict error: {e}")
            return jsonify({"success": False, "message": "Gagal menjalankan batch auto-predict."}), 500

