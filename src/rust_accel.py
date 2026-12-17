import ctypes
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_DLL_PATH = _ROOT_DIR / "crates" / "defectcheck_rs" / "target" / "release" / "defectcheck_rs.dll"

_LIB = None
RUST_AVAILABLE = False


def _load_native_lib() -> None:
    global _LIB, RUST_AVAILABLE
    if not _DEFAULT_DLL_PATH.exists():
        return
    try:
        lib = ctypes.CDLL(str(_DEFAULT_DLL_PATH))

        lib.dc_free_string.argtypes = [ctypes.c_void_p]
        lib.dc_free_string.restype = None

        lib.dc_scan_dataset_folder.argtypes = [ctypes.c_char_p]
        lib.dc_scan_dataset_folder.restype = ctypes.c_void_p

        lib.dc_scan_all_datasets.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.dc_scan_all_datasets.restype = ctypes.c_void_p

        lib.dc_scan_labeling_images.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.dc_scan_labeling_images.restype = ctypes.c_void_p

        lib.dc_normalize_mentah_labels.argtypes = [ctypes.c_char_p, ctypes.c_int32]
        lib.dc_normalize_mentah_labels.restype = ctypes.c_void_p

        lib.dc_draw_boxes_bgr.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        lib.dc_draw_boxes_bgr.restype = ctypes.c_int32

        _LIB = lib
        RUST_AVAILABLE = True
        logger.info("Loaded native Rust accelerator: %s", _DEFAULT_DLL_PATH)
    except Exception as exc:
        logger.warning("Gagal memuat defectcheck_rs.dll, fallback ke Python: %s", exc)
        _LIB = None
        RUST_AVAILABLE = False


_load_native_lib()


def _consume_json_ptr(ptr: int | None):
    """Read UTF-8 JSON from Rust-allocated CString pointer and free it deterministically."""
    if not ptr or _LIB is None:
        return None
    try:
        raw_bytes = ctypes.c_char_p(ptr).value
        if raw_bytes is None:
            return None
        return json.loads(raw_bytes.decode("utf-8"))
    finally:
        _LIB.dc_free_string(ctypes.c_void_p(ptr))


def scan_dataset_folder(prod_folder: Path) -> tuple[int, int, list[str]] | None:
    """Pindai satu folder produk via Rust; mengembalikan (img_count, lbl_count, missing) atau None."""
    if not RUST_AVAILABLE or _LIB is None:
        return None
    try:
        ptr = _LIB.dc_scan_dataset_folder(str(prod_folder).encode("utf-8"))
        data = _consume_json_ptr(ptr)
        if not isinstance(data, dict):
            return None
        return (
            int(data.get("img_count", 0)),
            int(data.get("lbl_count", 0)),
            list(data.get("missing", [])),
        )
    except Exception as exc:
        logger.warning("Rust scan_dataset_folder fallback ke Python: %s", exc)
        return None


def scan_all_datasets(mentah_dir: Path, yolo_dir: Path) -> dict | None:
    """Pindai seluruh datasets/Mentah secara paralel via Rust; mengembalikan {'stats': ..., 'training': ...}."""
    if not RUST_AVAILABLE or _LIB is None:
        return None
    try:
        ptr = _LIB.dc_scan_all_datasets(
            str(mentah_dir).encode("utf-8"),
            str(yolo_dir).encode("utf-8"),
        )
        data = _consume_json_ptr(ptr)
        if not isinstance(data, dict):
            return None
        return data
    except Exception as exc:
        logger.warning("Rust scan_all_datasets fallback ke Python: %s", exc)
        return None


def normalize_mentah_labels(mentah_dir: Path, dry_run: bool = False) -> dict | None:
    """Normalisasi nama label Mentah/ ke stem gambar via Rust (rename paralel).

    Mengembalikan {'renamed': int, 'plan': [(folder, dari, ke), ...]} atau None bila DLL tidak ada.
    "plan" hanya terisi saat dry_run (dipakai uji diferensial terhadap jalur Python).
    """
    if not RUST_AVAILABLE or _LIB is None:
        return None
    try:
        ptr = _LIB.dc_normalize_mentah_labels(
            str(mentah_dir).encode("utf-8"),
            1 if dry_run else 0,
        )
        data = _consume_json_ptr(ptr)
        if not isinstance(data, dict):
            return None
        plan = [tuple(item) for item in data.get("plan", []) if isinstance(item, list)]
        return {"renamed": int(data.get("renamed", 0)), "plan": plan}
    except Exception as exc:
        logger.warning("Rust normalize_mentah_labels fallback ke Python: %s", exc)
        return None


def scan_labeling_images(
    img_dir: Path, lbl_dir: Path, dataset: str, subfolder: str = ""
) -> list[dict] | None:
    """Daftar gambar + hitung baris label paralel via Rust; mengembalikan list item atau None."""
    if not RUST_AVAILABLE or _LIB is None:
        return None
    try:
        ptr = _LIB.dc_scan_labeling_images(
            str(img_dir).encode("utf-8"),
            str(lbl_dir).encode("utf-8"),
            dataset.encode("utf-8"),
            subfolder.encode("utf-8"),
        )
        data = _consume_json_ptr(ptr)
        if not isinstance(data, list):
            return None
        return data
    except Exception as exc:
        logger.warning("Rust scan_labeling_images fallback ke Python: %s", exc)
        return None


def draw_boxes_bgr_inplace(frame: np.ndarray, xyxy_i32: np.ndarray, cls_ids_i32: np.ndarray) -> bool:
    """Gambar kotak batas & tint transparan langsung pada buffer numpy BGR tanpa Python GIL."""
    if not RUST_AVAILABLE or _LIB is None or frame is None:
        return False
    if (
        frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or frame.strides[2] != 1
        or frame.strides[1] != 3
    ):
        return False
    count = int(len(cls_ids_i32))
    if count <= 0:
        return True
    try:
        xyxy_c = np.ascontiguousarray(xyxy_i32, dtype=np.int32)
        cls_c = np.ascontiguousarray(cls_ids_i32, dtype=np.int32)
        h, w = int(frame.shape[0]), int(frame.shape[1])
        stride = int(frame.strides[0])
        rc = _LIB.dc_draw_boxes_bgr(
            frame.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
            stride,
            xyxy_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cls_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            count,
        )
        return rc == 0
    except Exception as exc:
        logger.warning("Rust draw_boxes_bgr_inplace fallback ke OpenCV: %s", exc)
        return False
