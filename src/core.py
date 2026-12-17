import functools
import gc
import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import yaml

import rust_accel

logger = logging.getLogger(__name__)

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    CV2_AVAILABLE = False

try:
    import torch

    TORCH_CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    torch = None
    TORCH_CUDA_AVAILABLE = False


def is_cuda_available() -> bool:
    """Evaluate CUDA availability dynamically and refresh TORCH_CUDA_AVAILABLE."""
    global TORCH_CUDA_AVAILABLE
    available = bool(torch is not None and torch.cuda.is_available())
    TORCH_CUDA_AVAILABLE = available
    return available


def get_gpu_device_name() -> str:
    """Return active CUDA device name or 'CPU' when unavailable."""
    if is_cuda_available():
        try:
            return str(torch.cuda.get_device_name(0))
        except Exception as exc:
            logger.debug(f"Nama GPU CUDA tidak terbaca: {sanitize_log(exc)}")
            return "CUDA GPU"
    return "CPU"

# `ultralytics` baru diimpor saat model benar-benar dimuat: impor di sini memakan ~4 detik CPU
# dan memperlambat start Flask serta seluruh suite test, padahal banyak jalur tidak butuh YOLO.
YOLO = None
ULTRALYTICS_AVAILABLE = True
_ULTRALYTICS_DIMUAT = False


def _ensure_ultralytics() -> bool:
    """Muat kelas YOLO sekali saat dipakai; kembalikan False bila paketnya tidak terpasang."""
    global YOLO, ULTRALYTICS_AVAILABLE, _ULTRALYTICS_DIMUAT
    if YOLO is not None:
        return True
    if _ULTRALYTICS_DIMUAT:
        return ULTRALYTICS_AVAILABLE
    _ULTRALYTICS_DIMUAT = True
    try:
        from ultralytics import YOLO as kelas_yolo
    except ImportError:
        ULTRALYTICS_AVAILABLE = False
    else:
        YOLO = kelas_yolo
        ULTRALYTICS_AVAILABLE = True
    return ULTRALYTICS_AVAILABLE

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "storage" / "uploads"
OUTPUT_DIR = BASE_DIR / "storage" / "outputs"
MODELS_DIR = BASE_DIR / "models"
PROD_MODELS_DIR = BASE_DIR / "storage" / "models"
LOGS_DIR = BASE_DIR / "logs"
DATASETS_DIR = BASE_DIR / "datasets"
DETECTION_LOG_CSV = OUTPUT_DIR / "detections_log.csv"

SAFE_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_\-\. ]+$")

# Allowed extensions & string constants
ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
EXT_JPEG = ".jpeg"
EXT_WEBP = ".webp"
GLOB_TXT = "*.txt"
CLASSES_TXT = "classes.txt"
NO_DEFECT_FOLDER = "normal"
# Folder pendukung dataset, bukan kelas defek.
META_FOLDER_NAMES = frozenset({"images", "labels", "backup"})
# Folder data gambar/label; dibuang saat mencari subfolder kelas.
DATA_FOLDER_NAMES = frozenset({"images", "labels"})
NO_MODEL_NAME = "Belum Ada Model"
VAL_BOX_LOSS = "val/box_loss"
VAL_CLS_LOSS = "val/cls_loss"
VAL_DFL_LOSS = "val/dfl_loss"
ERR_INVALID_MODEL_NAME = "Nama model tidak valid."
ERR_INVALID_DATASET_NAME = "Nama dataset tidak valid."
ERR_DATASET_NOT_FOUND = "Dataset tidak ditemukan."
ERR_INVALID_CATEGORY = "Kategori produk dan defect wajib diisi."
ERR_INVALID_CATEGORY_CHARS = "Nama kategori atau defect mengandung karakter tidak valid."
ERR_INVALID_DEST_PATH = "Path tujuan dataset tidak valid."

for directory in [
    UPLOAD_DIR,
    OUTPUT_DIR,
    MODELS_DIR,
    PROD_MODELS_DIR,
    LOGS_DIR,
    DATASETS_DIR / "Mentah",
    DATASETS_DIR / "YOLO",
]:
    directory.mkdir(parents=True, exist_ok=True)


def is_safe_name(name: str) -> bool:
    """Verify that a directory or file name does not contain path traversal characters or control bytes."""
    if not name or not isinstance(name, str):
        return False
    name = name.strip()
    if not name or name in {".", ".."}:
        return False
    if ".." in name or "/" in name or "\\" in name or "\x00" in name:
        return False
    return bool(SAFE_NAME_PATTERN.match(name))


def sanitize_log(val: object) -> str:
    """Neutralize CRLF and control characters to prevent log forging (CWE-117)."""
    s = str(val) if val is not None else ""
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", s)[:200]


_RESOLVED_BASE_LOCK = threading.Lock()
_RESOLVED_BASE_CACHE: dict[str, Path] = {}


def _resolved_base(base_dir: Path) -> Path:
    """Cache hasil resolve direktori basis (Path.resolve ~400 us di Windows, dipanggil tiap request)."""
    key = str(base_dir)
    with _RESOLVED_BASE_LOCK:
        cached = _RESOLVED_BASE_CACHE.get(key)
    if cached is not None:
        return cached
    resolved = base_dir.resolve()
    with _RESOLVED_BASE_LOCK:
        if len(_RESOLVED_BASE_CACHE) > 64:
            _RESOLVED_BASE_CACHE.clear()
        _RESOLVED_BASE_CACHE[key] = resolved
    return resolved


_RESOLVED_PATH_LOCK = threading.Lock()
_RESOLVED_PATH_CACHE: dict[tuple[str, tuple[str, ...]], Path] = {}
_RESOLVED_PATH_MAX = 2048


def get_safe_subpath(base_dir: Path, *subpaths: str) -> Path | None:
    """Resolve subpaths within base_dir and guarantee resolved path is strictly contained within base_dir."""
    try:
        for part in subpaths:
            if not is_safe_name(str(part)):
                return None
        # Path.resolve() memanggil nt._getfinalpathname (~230 us). Nama yang lolos is_safe_name
        # tidak bisa keluar dari base_dir tanpa symlink, jadi hasil resolve yang sudah lolos
        # verifikasi relatif aman di-cache. Asumsi threat model: single-user localhost, tidak ada
        # pihak lain yang membuat symlink; cache ini dibuang di invalidate_dataset_cache() setiap
        # kali data berubah, sehingga symlink yang muncul belakangan tidak dilayani dari cache.
        # Tanpa cache, membuka berkas tetap mengikuti symlink di disk pada saat dibuka.
        cache_key = (str(base_dir), subpaths)
        with _RESOLVED_PATH_LOCK:
            cached = _RESOLVED_PATH_CACHE.get(cache_key)
        if cached is not None:
            return cached
        base_resolved = _resolved_base(base_dir)
        candidate = (base_dir.joinpath(*subpaths)).resolve()
        try:
            candidate.relative_to(base_resolved)
        except ValueError:
            return None
        with _RESOLVED_PATH_LOCK:
            if len(_RESOLVED_PATH_CACHE) >= _RESOLVED_PATH_MAX:
                _RESOLVED_PATH_CACHE.clear()
            _RESOLVED_PATH_CACHE[cache_key] = candidate
        return candidate
    except Exception as exc:
        logger.debug(f"Path tidak dapat divalidasi: {sanitize_log(exc)}")
        return None


def count_image_files(directory: Path) -> int:
    """Hitung berkas gambar valid di sebuah folder memakai os.scandir agar minim syscall."""
    if not directory or not directory.exists():
        return 0
    count = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file():
                _, ext = os.path.splitext(entry.name)
                if ext.lower() in ALLOWED_IMAGE_EXT:
                    count += 1
    return count


def list_subdir_names(directory: Path) -> list[str]:
    """Nama subfolder satu level; os.scandir memberi tipe entri tanpa stat tambahan per entri."""
    if not directory or not directory.exists():
        return []
    with os.scandir(directory) as entries:
        return [entry.name for entry in entries if entry.is_dir()]


def fast_link_or_copy(src: Path, dst: Path) -> None:
    """Buat hardlink jika di filesystem yang sama (instan & 0 byte ekstra), fallback ke copy2."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if os.path.samefile(src, dst):
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def resize_bgr_if_needed(img_bgr: np.ndarray, max_dim: int = 1280) -> np.ndarray:
    """Downscale gambar secara proporsional jika sisi terpanjang melebihi max_dim."""
    if img_bgr is None or not CV2_AVAILABLE or max_dim <= 0:
        return img_bgr
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img_bgr
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def save_normalized_image(
    img_bgr: np.ndarray,
    dst_path: Path,
    max_dim: int = 1280,
    jpeg_quality: int = 85,
) -> bool:
    """Simpan gambar BGR setelah normalisasi ukuran maks & kompresi JPEG/WebP."""
    if not CV2_AVAILABLE or img_bgr is None:
        return False
    resized = resize_bgr_if_needed(img_bgr, max_dim=max_dim)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    ext = dst_path.suffix.lower()
    params = []
    if ext in {".jpg", EXT_JPEG}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    elif ext == EXT_WEBP:
        params = [int(cv2.IMWRITE_WEBP_QUALITY), int(jpeg_quality)]
    return bool(cv2.imwrite(str(dst_path), resized, params))


@functools.lru_cache(maxsize=131072)
def extract_core_stem(stem: str) -> str:
    """Extract base image identifier by stripping hash prefixes and folder prefixes."""
    s = re.sub(r"^[0-9a-fA-F]{8,36}[-_]+", "", stem)
    s = re.sub(r"^(?:.*5[cC]|.*[/\\])", "", s)
    s = re.sub(r"^(?:images|labels|mentah|kapsul|strip)[-_]*", "", s, flags=re.IGNORECASE)
    return s


_TOKEN_SEPARATORS = "_-./\\ "
_TIMESTAMP_PREFIX_RE = re.compile(r"^\d{13}[_-]")


@functools.lru_cache(maxsize=131072)
def _strip_timestamp_prefix(stem: str) -> str:
    """Buang prefix timestamp 13 digit; di-cache karena dipanggil untuk semua stem di setiap folder."""
    return _TIMESTAMP_PREFIX_RE.sub("", stem)


def _is_token_suffix(shorter: str, longer: str) -> bool:
    """True bila `shorter` identik dengan `longer` atau menjadi akhiran `longer` pada batas token.

    Batas token mencegah pencocokan salah seperti 'frame_001' pada 'frame_0011'.
    """
    if not shorter or not longer:
        return False
    if shorter == longer:
        return True
    if not longer.endswith(shorter):
        return False
    boundary = longer[-len(shorter) - 1]
    return boundary in _TOKEN_SEPARATORS or not boundary.isalnum()


@functools.lru_cache(maxsize=131072)
def _last_token(value: str) -> str:
    """Token alfanumerik terakhir; dua stem hanya bisa cocok sebagai akhiran bila token ini sama."""
    for index in range(len(value) - 1, -1, -1):
        if not value[index].isalnum():
            return value[index + 1:]
    return value


def _match_stem_in_order(lbl_stem: str, candidates) -> str | None:
    """Aturan pencocokan stem label ke stem gambar: exact, akhiran token, stem inti, tanpa timestamp."""
    for stem in candidates:
        if stem == lbl_stem:
            return stem
    for stem in candidates:
        if _is_token_suffix(stem, lbl_stem):
            return stem
    core_lbl = extract_core_stem(lbl_stem)
    if not core_lbl:
        return None
    for stem in candidates:
        core_stem = extract_core_stem(stem)
        if _is_token_suffix(core_stem, core_lbl) or _is_token_suffix(core_lbl, core_stem):
            return stem
    no_ts_lbl = _strip_timestamp_prefix(lbl_stem)
    if no_ts_lbl != lbl_stem:
        for stem in candidates:
            no_ts_stem = _strip_timestamp_prefix(stem)
            if _is_token_suffix(no_ts_stem, no_ts_lbl) or _is_token_suffix(no_ts_lbl, no_ts_stem):
                return stem
    return None


class StemMatcher:
    """Indeks stem gambar per token terakhir agar pencocokan tidak memindai seluruh folder.

    Pemindaian O(n) per label membuat normalisasi/upload ribuan label menjadi kuadratik; cocok
    akhiran selalu berbagi token terakhir, jadi kandidat bisa dipersempit tanpa mengubah hasil
    (urutan asli tetap menentukan pemenang pertama).
    """

    __slots__ = ("_exact", "_raw", "_core", "_no_ts")

    def __init__(self, img_stems) -> None:
        self._exact = set(img_stems)
        self._raw: dict[str, list[tuple[str, str]]] = {}
        self._core: dict[str, list[tuple[str, str]]] = {}
        self._no_ts: dict[str, list[tuple[str, str]]] = {}
        for stem in img_stems:
            self._raw.setdefault(_last_token(stem), []).append((stem, stem))
            core_stem = extract_core_stem(stem)
            if core_stem:
                self._core.setdefault(_last_token(core_stem), []).append((stem, core_stem))
            no_ts_stem = _strip_timestamp_prefix(stem)
            if no_ts_stem:
                self._no_ts.setdefault(_last_token(no_ts_stem), []).append((stem, no_ts_stem))

    @staticmethod
    def _first(candidates, predicate) -> str | None:
        if not candidates:
            return None
        for stem, value in candidates:
            if predicate(value):
                return stem
        return None

    def match(self, lbl_stem: str) -> str | None:
        if lbl_stem in self._exact:
            return lbl_stem
        hit = self._first(
            self._raw.get(_last_token(lbl_stem)), lambda value: _is_token_suffix(value, lbl_stem)
        )
        if hit is not None:
            return hit
        core_lbl = extract_core_stem(lbl_stem)
        if not core_lbl:
            return None
        hit = self._first(
            self._core.get(_last_token(core_lbl)),
            lambda value: _is_token_suffix(value, core_lbl) or _is_token_suffix(core_lbl, value),
        )
        if hit is not None:
            return hit
        no_ts_lbl = _strip_timestamp_prefix(lbl_stem)
        if no_ts_lbl == lbl_stem:
            return None
        return self._first(
            self._no_ts.get(_last_token(no_ts_lbl)),
            lambda value: _is_token_suffix(value, no_ts_lbl) or _is_token_suffix(no_ts_lbl, value),
        )


def find_matching_image_stem(lbl_stem: str, existing_img_stems) -> str | None:
    """Cocokkan stem label ke stem gambar secara konservatif (exact → akhiran token).

    Pemanggil yang mencocokkan banyak label ke daftar stem yang sama memakai StemMatcher langsung
    agar tidak memindai ulang seluruh daftar untuk setiap label.
    """
    return _match_stem_in_order(lbl_stem, existing_img_stems)


_STEM_INDEX_LOCK = threading.Lock()
_STEM_INDEX_MAX = 128
_STEM_INDEX_CACHE: dict[str, tuple[tuple, tuple[str, ...], StemMatcher]] = {}


def _dir_signature(directory: Path) -> tuple | None:
    """Sidik jari isi direktori: satu os.stat, berubah saat berkas dibuat/rename/dihapus."""
    try:
        info = os.stat(directory)
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_ctime_ns)


def _folder_stem_index(image_dir: Path) -> tuple[tuple[str, ...], StemMatcher] | None:
    """Daftar stem gambar + indeks pencocokannya, di-cache selama sidik jari folder sama.

    Membangun indeks 2.000 stem ~5 ms dan 10.000 stem ~37 ms, sementara satu os.stat ~10 us.
    Upload label dan impor ZIP berulang ke folder yang sama tidak perlu membangun ulang indeks.
    """
    signature = _dir_signature(image_dir)
    if signature is None:
        return None
    key = str(image_dir)
    with _STEM_INDEX_LOCK:
        cached = _STEM_INDEX_CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1], cached[2]

    stems: list[str] = []
    try:
        with os.scandir(image_dir) as entries:
            for entry in entries:
                if entry.is_file():
                    stem, ext = os.path.splitext(entry.name)
                    if ext.lower() in ALLOWED_IMAGE_EXT:
                        stems.append(stem)
    except OSError:
        return None
    # Urutan nama membuat pemenang "kecocokan pertama" deterministik antar pemanggilan.
    stems.sort()
    matcher = StemMatcher(stems)
    with _STEM_INDEX_LOCK:
        if len(_STEM_INDEX_CACHE) >= _STEM_INDEX_MAX:
            _STEM_INDEX_CACHE.clear()
        _STEM_INDEX_CACHE[key] = (signature, tuple(stems), matcher)
    return tuple(stems), matcher


def folder_stem_matcher(image_dir: Path) -> StemMatcher | None:
    """Indeks stem gambar sebuah folder gambar (dipakai upload label & impor ZIP)."""
    cached = _folder_stem_index(image_dir)
    return cached[1] if cached is not None else None


def folder_image_stems(image_dir: Path) -> tuple[str, ...]:
    """Stem gambar sebuah folder tanpa memindai ulang bila isinya belum berubah."""
    cached = _folder_stem_index(image_dir)
    return cached[0] if cached is not None else ()


def label_match_index(lbl_stems) -> dict[str, list[str]]:
    """Indeks label per token terakhir untuk pencocokan arah balik (gambar → label).

    Tanpa indeks, pengecekan label hilang memindai semua label untuk setiap gambar (O(n x m)).
    Kunci diambil dari tiga tingkat pencocokan find_matching_image_stem, jadi hanya kandidat yang
    benar-benar mungkin cocok yang diuji ulang dengan aturan aslinya.
    """
    index: dict[str, list[str]] = {}
    for lbl_stem in lbl_stems:
        keys = {_last_token(lbl_stem)}
        core_lbl = extract_core_stem(lbl_stem)
        if core_lbl:
            keys.add(_last_token(core_lbl))
            no_ts_lbl = _strip_timestamp_prefix(lbl_stem)
            if no_ts_lbl != lbl_stem:
                keys.add(_last_token(no_ts_lbl))
        for key in keys:
            index.setdefault(key, []).append(lbl_stem)
    return index


def image_has_matching_label(img_stem: str, index: dict[str, list[str]]) -> bool:
    """True bila salah satu label di indeks cocok dengan stem gambar ini."""
    keys = [_last_token(img_stem)]
    core_img = extract_core_stem(img_stem)
    if core_img:
        keys.append(_last_token(core_img))
    no_ts_img = _strip_timestamp_prefix(img_stem)
    if no_ts_img:
        keys.append(_last_token(no_ts_img))
    for key in keys:
        for lbl_stem in index.get(key, ()):
            if find_matching_image_stem(lbl_stem, [img_stem]) == img_stem:
                return True
    return False


def _normalize_folder_labels(lbl_dir: Path, img_stems: list[str]) -> int:
    """Rename label files in lbl_dir to match corresponding image stems."""
    renamed = 0
    with os.scandir(lbl_dir) as entries:
        label_names = [
            entry.name
            for entry in entries
            if entry.is_file() and entry.name.lower().endswith(".txt")
        ]
    if not label_names:
        return 0
    img_stem_set = set(img_stems)
    matcher = StemMatcher(img_stems)
    for label_name in label_names:
        lbl_file = lbl_dir / label_name
        if lbl_file.stem in img_stem_set:
            continue
        matched = matcher.match(lbl_file.stem)
        if not matched:
            continue
        target_path = lbl_dir / f"{matched}.txt"
        if not target_path.exists():
            lbl_file.rename(target_path)
            renamed += 1
        # Bila target sudah ada, berkas label dibiarkan apa adanya (tidak dihapus otomatis).
    return renamed


_CLASS_CACHE_LOCK = threading.Lock()
_CLASS_CACHE_MAX = 256
# Signature berbasis mtime/ukuran bisa identik untuk suntingan luar aplikasi berukuran sama
# di dalam granularitas mtime NTFS (~15 ms); TTL pendek membatasi umur data basi seperti itu.
_CLASS_CACHE_TTL = 1.0
_CLASS_CACHE: dict[tuple[str, str], tuple[tuple, list[str], float]] = {}


def _classes_signature(prod_folder: Path, subfolder: str) -> tuple | None:
    """Satu scandir: nama subfolder + mtime/ukuran berkas kelas yang jadi sumber kebenaran.

    Path.resolve & stat berdiri sendiri ~100 us di Windows; DirEntry memberi ukuran/mtime
    gratis dari enumerasi folder, jadi signature ini jauh lebih murah dari pembacaan ulang
    data.yaml. Perubahan berkas terdeteksi lewat signature, dan TTL di pemanggil menutup
    suntingan berukuran sama yang jatuh di dalam granularitas mtime.
    """
    if subfolder and not is_safe_name(subfolder):
        return None
    folder = prod_folder / subfolder if subfolder else prod_folder
    signature: list[tuple] = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                name = entry.name
                if entry.is_file() and name in {"data.yaml", CLASSES_TXT}:
                    stat = entry.stat()
                    signature.append((name, stat.st_mtime_ns, stat.st_size))
                elif entry.is_dir():
                    signature.append((name, -1))
    except OSError:
        return None
    signature.sort()
    return tuple(signature)


def resolve_dataset_classes(prod_folder: Path, subfolder: str = "") -> list[str]:
    """Urutan nama kelas dataset: data.yaml -> classes.txt -> subfolder defek.

    Satu sumber kebenaran untuk UI labeling dan split YOLO, supaya class id pada label
    mentah tidak tertukar kelas saat dikonversi ke format YOLO. Hasil di-cache per
    signature berkas karena fungsi ini dipanggil di setiap muat gambar anotasi.
    """
    key = (str(prod_folder), subfolder)
    signature = _classes_signature(prod_folder, subfolder)
    now = time.monotonic()
    if signature is not None:
        with _CLASS_CACHE_LOCK:
            cached = _CLASS_CACHE.get(key)
        if (
            cached is not None
            and cached[0] == signature
            and (now - cached[2]) < _CLASS_CACHE_TTL
        ):
            return list(cached[1])

    names = _read_dataset_classes(prod_folder, subfolder)
    if signature is not None:
        with _CLASS_CACHE_LOCK:
            if len(_CLASS_CACHE) >= _CLASS_CACHE_MAX:
                _CLASS_CACHE.clear()
            _CLASS_CACHE[key] = (signature, names, time.monotonic())
    return list(names)


def _read_dataset_classes(prod_folder: Path, subfolder: str = "") -> list[str]:
    if subfolder:
        sub_classes = get_safe_subpath(prod_folder, subfolder, CLASSES_TXT)
        if sub_classes is not None and sub_classes.exists():
            try:
                lines = [
                    line.strip()
                    for line in sub_classes.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except OSError:
                lines = []
            if lines:
                return lines
        if subfolder.lower() == NO_DEFECT_FOLDER:
            return []
        return [subfolder]

    yaml_path = prod_folder / "data.yaml"
    if yaml_path.exists():
        try:
            loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Gagal membaca %s: %s", yaml_path.name, sanitize_log(exc))
            loaded = None
        if isinstance(loaded, dict):
            raw = loaded.get("names")
            if isinstance(raw, list):
                names = [str(name) for name in raw if str(name).strip()]
                if names:
                    return names
            elif isinstance(raw, dict):
                try:
                    keys = sorted(raw.keys(), key=lambda key: int(key))
                except (TypeError, ValueError):
                    keys = list(raw.keys())
                names = [str(raw[key]) for key in keys if str(raw[key]).strip()]
                if names:
                    return names

    root_classes = prod_folder / CLASSES_TXT
    if root_classes.exists():
        try:
            lines = [
                line.strip()
                for line in root_classes.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except OSError:
            lines = []
        if lines:
            return lines

    try:
        with os.scandir(prod_folder) as entries:
            defect_dirs = sorted(
                entry.name
                for entry in entries
                if entry.is_dir()
                and not entry.name.startswith(".")
                and entry.name.lower() not in META_FOLDER_NAMES
                and entry.name.lower() != NO_DEFECT_FOLDER
            )
    except OSError:
        defect_dirs = []
    if defect_dirs:
        return defect_dirs
    return ["defect"]


def normalize_mentah_labels(base_mentah_dir: Path | None = None) -> int:
    """Auto-detect label naming mismatches in Mentah/ and normalize them to original image stems."""
    base_dir = DATASETS_DIR / "Mentah" if base_mentah_dir is None else Path(base_mentah_dir)
    if not base_dir.exists():
        return 0
    # Rename di Windows ~0,5 ms/berkas; jalur Rust menyebar rename ke beberapa thread sehingga
    # normalisasi ribuan label tidak lagi menjadi fase startup terlama.
    result = rust_accel.normalize_mentah_labels(base_dir)
    if result is not None:
        return int(result.get("renamed", 0))
    return _normalize_mentah_labels_python(base_dir)


def _normalize_mentah_labels_python(base_mentah_dir: Path) -> int:
    """Jalur cadangan saat DLL Rust tidak tersedia."""
    renamed_count = 0
    _img_exts = {".jpg", EXT_JPEG, ".png", ".bmp", EXT_WEBP}
    with os.scandir(base_mentah_dir) as prod_entries:
        prod_paths = [Path(entry.path) for entry in prod_entries if entry.is_dir()]
    for prod_folder in prod_paths:
        with os.scandir(prod_folder) as sub_entries:
            sub_paths = [
                Path(entry.path)
                for entry in sub_entries
                if entry.is_dir() and entry.name not in DATA_FOLDER_NAMES
            ]
        subfolders = [prod_folder] + sub_paths
        for folder in subfolders:
            img_dir = folder / "images"
            lbl_dir = folder / "labels"
            if not img_dir.exists() or not lbl_dir.exists():
                continue
            with os.scandir(img_dir) as img_entries:
                img_stems = [
                    os.path.splitext(entry.name)[0]
                    for entry in img_entries
                    if entry.is_file() and os.path.splitext(entry.name)[1].lower() in _img_exts
                ]
            if not img_stems:
                continue
            renamed_count += _normalize_folder_labels(lbl_dir, img_stems)
    return renamed_count


# ── Dataset Stats In-Memory Cache ─────────────────────────────────────────────

_DATASET_CACHE_LOCK = threading.Lock()
_DATASET_CACHE_TTL = 15.0
_DATASET_CACHE_VERSION = 0
_DATASET_CACHE = {
    "stats": None,
    "stats_ts": 0.0,
    "training_datasets": None,
    "training_datasets_ts": 0.0,
}


def invalidate_dataset_cache() -> None:
    """Kosongkan cache statistik dataset setelah operasi upload/augment/split/label/hapus."""
    global _DATASET_CACHE_VERSION
    with _DATASET_CACHE_LOCK:
        _DATASET_CACHE["stats"] = None
        _DATASET_CACHE["stats_ts"] = 0.0
        _DATASET_CACHE["training_datasets"] = None
        _DATASET_CACHE["training_datasets_ts"] = 0.0
        _DATASET_CACHE_VERSION += 1
    # Indeks stem folder ikut dibuang: mtime direktori hanya bergranularitas ~15 ms, jadi berkas
    # yang baru ditambahkan bisa belum mengubah sidik jari folder saat impor berikutnya berjalan.
    with _STEM_INDEX_LOCK:
        _STEM_INDEX_CACHE.clear()
    # Cache kelas dan path hasil resolve juga bergantung pada isi folder yang baru berubah.
    with _CLASS_CACHE_LOCK:
        _CLASS_CACHE.clear()
    with _RESOLVED_PATH_LOCK:
        _RESOLVED_PATH_CACHE.clear()

def get_dataset_cache_version() -> int:
    """Nomor versi data dataset; berubah setiap ada perubahan lewat aplikasi."""
    with _DATASET_CACHE_LOCK:
        return _DATASET_CACHE_VERSION


def get_cached_dataset_stats() -> list[dict]:
    """Hitung statistik dataset Mentah/ dengan in-memory cache + TTL."""
    now = time.monotonic()
    with _DATASET_CACHE_LOCK:
        cached = _DATASET_CACHE["stats"]
        if cached is not None and (now - _DATASET_CACHE["stats_ts"]) < _DATASET_CACHE_TTL:
            return [dict(item) for item in cached]

        raw_datasets_dir = DATASETS_DIR / "Mentah"
        yolo_dir = DATASETS_DIR / "YOLO"
        dataset_stats: list[dict] = []
        if raw_datasets_dir.exists():
            rust_all = rust_accel.scan_all_datasets(raw_datasets_dir, yolo_dir)
            if rust_all is not None and isinstance(rust_all.get("stats"), list):
                dataset_stats = [
                    {"name": item["name"], "count": int(item["count"])}
                    for item in rust_all["stats"]
                ]
            else:
                with os.scandir(raw_datasets_dir) as entries:
                    prod_dirs = [Path(e.path) for e in entries if e.is_dir()]
                for d in prod_dirs:
                    img_count = count_image_files(d / "images")
                    with os.scandir(d) as sub_entries:
                        for sub in sub_entries:
                            if sub.is_dir() and sub.name not in DATA_FOLDER_NAMES:
                                img_count += count_image_files(Path(sub.path) / "images")
                    dataset_stats.append({"name": d.name, "count": img_count})

        _DATASET_CACHE["stats"] = dataset_stats
        _DATASET_CACHE["stats_ts"] = time.monotonic()
        return [dict(item) for item in dataset_stats]


def get_cached_training_datasets(builder_fn, force_refresh: bool = False) -> list[dict]:
    """Ambil daftar dataset training dari cache, atau bangun ulang lewat builder_fn."""
    now = time.monotonic()
    with _DATASET_CACHE_LOCK:
        cached = _DATASET_CACHE["training_datasets"]
        if (
            not force_refresh
            and cached is not None
            and (now - _DATASET_CACHE["training_datasets_ts"]) < _DATASET_CACHE_TTL
        ):
            return [dict(item) for item in cached]

        data = builder_fn()
        _DATASET_CACHE["training_datasets"] = data
        _DATASET_CACHE["training_datasets_ts"] = time.monotonic()
        return [dict(item) for item in data]


# ── Shared Runtime State ──────────────────────────────────────────────────────

SUPPORTED_MODEL_EXT = (".engine", ".onnx", ".pt")
LOADED_YOLO_MODEL = None
LOADED_MODEL_EXT = ".pt"
CURRENT_MODEL_NAME = NO_MODEL_NAME
LAST_MODEL_NAME = None
ACTIVE_DEVICE = "cuda:0" if TORCH_CUDA_AVAILABLE else "cpu"
ACTIVE_DEVICE_NAME = get_gpu_device_name() if TORCH_CUDA_AVAILABLE else "CPU"
ACTIVE_HALF_PRECISION = bool(TORCH_CUDA_AVAILABLE)

REALTIME_STATE = {
    "running": False,
    "camera_id": 0,
    "frames_processed": 0,
    "fps": 0,
    "conf": 0.25,
    "iou": 0.45,
    "last_error": None,
    "detections": [],
    "current_jpeg": None,
    "device": ACTIVE_DEVICE,
    "device_name": ACTIVE_DEVICE_NAME,
    "half": ACTIVE_HALF_PRECISION,
    "inference_ms": 0.0,
}
REALTIME_LOCK = threading.Lock()
REALTIME_FRAME_COND = threading.Condition(REALTIME_LOCK)
MODEL_LOCK = threading.Lock()

TRAINING_STATE = {
    "running": False,
    "process": None,
    "target": None,
    "total_epochs": 100,
    "log_file": None,
}


def get_device_info() -> dict:
    """Return active inference device metadata for UI and telemetry endpoints."""
    return {
        "device": ACTIVE_DEVICE,
        "device_name": ACTIVE_DEVICE_NAME,
        "cuda_available": TORCH_CUDA_AVAILABLE,
        "half": ACTIVE_HALF_PRECISION,
    }


def set_active_device(device: str, device_name: str, half: bool) -> None:
    """Update active inference device globals and sync REALTIME_STATE without holding MODEL_LOCK."""
    global ACTIVE_DEVICE, ACTIVE_DEVICE_NAME, ACTIVE_HALF_PRECISION
    ACTIVE_DEVICE = device
    ACTIVE_DEVICE_NAME = device_name
    ACTIVE_HALF_PRECISION = bool(half)
    with REALTIME_LOCK:
        REALTIME_STATE["device"] = ACTIVE_DEVICE
        REALTIME_STATE["device_name"] = ACTIVE_DEVICE_NAME
        REALTIME_STATE["half"] = ACTIVE_HALF_PRECISION


def get_loaded_model_tuple():
    with MODEL_LOCK:
        return LOADED_YOLO_MODEL, CURRENT_MODEL_NAME


def get_available_models(directory: Path = None) -> list:
    """Scan folder models/ for .engine, .onnx, .pt files and run subdirectories.

    Satu pass os.scandir menggantikan 4 glob: Path.glob men-stat setiap entri (~90 us),
    sedangkan DirEntry sudah membawa tipe berkas dari enumerasi folder.
    """
    if directory is None:
        directory = PROD_MODELS_DIR

    found = []
    try:
        with os.scandir(directory) as entries:
            items = sorted(entries, key=lambda entry: entry.name)
    except OSError:
        return found

    files_by_ext: dict[str, list] = {ext: [] for ext in SUPPORTED_MODEL_EXT}
    run_dirs = []
    for entry in items:
        if entry.is_file():
            suffix = os.path.splitext(entry.name)[1].lower()
            if suffix in files_by_ext:
                files_by_ext[suffix].append(entry)
        elif entry.is_dir():
            run_dirs.append(entry)

    for ext in SUPPORTED_MODEL_EXT:
        for entry in files_by_ext[ext]:
            model_name = os.path.splitext(entry.name)[0] if ext == ".pt" else entry.name
            found.append({"name": model_name, "label": entry.name, "path": entry.path})

    for entry in run_dirs:
        weights_dir = os.path.join(entry.path, "weights")
        has_best = False
        try:
            with os.scandir(weights_dir) as weights:
                has_best = any(w.name == "best.pt" and w.is_file() for w in weights)
        except OSError:
            has_best = False
        if not has_best:
            continue
        best_pt = os.path.join(weights_dir, "best.pt")
        run_name = entry.name
        found.append({"name": run_name, "label": f"{run_name} (best.pt)", "path": best_pt})
    return found


def unload_yolo_model() -> bool:
    """Lepas model inferensi dari memori & bersihkan cache CUDA sebelum proses training dimulai."""
    global LOADED_YOLO_MODEL, LOADED_MODEL_EXT, CURRENT_MODEL_NAME, LAST_MODEL_NAME
    unloaded = False
    with MODEL_LOCK:
        if LOADED_YOLO_MODEL is not None:
            if CURRENT_MODEL_NAME and CURRENT_MODEL_NAME not in {NO_MODEL_NAME, "Gagal Memuat Model"}:
                LAST_MODEL_NAME = CURRENT_MODEL_NAME
            LOADED_YOLO_MODEL = None
            LOADED_MODEL_EXT = ".pt"
            CURRENT_MODEL_NAME = NO_MODEL_NAME
            unloaded = True
    gc.collect()
    if torch is not None and is_cuda_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    if unloaded:
        logger.info("Model inferensi dilepas sementara dari VRAM untuk memberi ruang training.")
    return unloaded


def prepopulate_initial_model_state() -> None:
    """Isi metadata nama model & perangkat awal secara instan tanpa memuat bobot ke VRAM."""
    global CURRENT_MODEL_NAME, LAST_MODEL_NAME
    cuda_ok = is_cuda_available()
    default_dev = "cuda:0" if cuda_ok else "cpu"
    default_name = get_gpu_device_name() if cuda_ok else "CPU"
    set_active_device(default_dev, default_name, bool(cuda_ok))
    with MODEL_LOCK:
        if CURRENT_MODEL_NAME == NO_MODEL_NAME:
            models = get_available_models()
            if models:
                CURRENT_MODEL_NAME = models[0]["name"]
                LAST_MODEL_NAME = models[0]["name"]


def ensure_model_loaded() -> bool:
    """Pastikan model inferensi dimuat kembali bila sebelumnya dilepas untuk training."""
    with MODEL_LOCK:
        if LOADED_YOLO_MODEL is not None:
            return True
        target = LAST_MODEL_NAME
    if target and load_yolo_model(target):
        return True
    return load_yolo_model()


def _pick_model(models: list, model_identifier: str | None) -> tuple[str, str] | None:
    """Pilih path+nama model sesuai identifier; model pertama bila tidak diminta."""
    if model_identifier:
        for m in models:
            if (
                m["name"] == model_identifier
                or m["label"] == model_identifier
                or m["path"] == model_identifier
            ):
                return m["path"], m["name"]
        logger.warning(
            f"Model identifier '{sanitize_log(model_identifier)}' tidak ditemukan di daftar model yang sah."
        )
        return None
    return models[0]["path"], models[0]["name"]


def _warmup_pt_model(model, dummy, cuda_ok: bool) -> tuple[str, str, bool]:
    """Warmup model .pt: FP16 -> FP32 -> CPU; kembalikan (device, nama device, half)."""
    if not cuda_ok:
        return "cpu", "CPU", False
    try:
        model.to("cuda")
        gpu_label = get_gpu_device_name()
        try:
            with torch.inference_mode():
                model.predict(dummy, device=0, imgsz=480, quantize=16, verbose=False)
            logger.info(
                f"YOLO model loaded and warmed up on CUDA FP16 ({sanitize_log(gpu_label)})."
            )
            return "cuda:0", gpu_label, True
        except Exception as half_err:
            logger.warning(
                f"CUDA FP16 warmup gagal, fallback ke CUDA FP32: {sanitize_log(half_err)}"
            )
            with torch.inference_mode():
                model.predict(dummy, device=0, imgsz=480, quantize=None, verbose=False)
            logger.info(
                f"YOLO model loaded and warmed up on CUDA FP32 ({sanitize_log(gpu_label)})."
            )
            return "cuda:0", gpu_label, False
    except Exception as cuda_err:
        logger.warning(
            f"Failed to transfer model to CUDA, falling back to CPU: {sanitize_log(cuda_err)}"
        )
        try:
            model.to("cpu")
        except Exception as cpu_err:
            logger.warning(f"Failed to move model to CPU: {sanitize_log(cpu_err)}")
        return "cpu", "CPU (CUDA Fallback)", False


def _warmup_exported_model(model, dummy, ext: str, cuda_ok: bool) -> tuple[str, str, bool]:
    """Warmup model ekspor (.engine/.onnx) tanpa memanggil .to("cuda")."""
    infer_device = 0 if (ext == ".engine" or cuda_ok) else "cpu"
    try:
        model.predict(dummy, device=infer_device, imgsz=480, verbose=False)
    except Exception as export_warmup_err:
        if infer_device == "cpu":
            raise
        logger.warning(
            f"Warmup {ext} di GPU gagal, fallback CPU: {sanitize_log(export_warmup_err)}"
        )
        infer_device = "cpu"
        model.predict(dummy, device="cpu", imgsz=480, verbose=False)
    suffix = ext.lstrip(".").upper()
    if infer_device == 0:
        return "cuda:0", f"{get_gpu_device_name()} [{suffix}]", ext == ".engine"
    return "cpu", f"CPU [{suffix}]", False

def _clear_loaded_model(model_name: str) -> None:
    """Kosongkan state model aktif tanpa menyentuh info device."""
    global LOADED_YOLO_MODEL, LOADED_MODEL_EXT, CURRENT_MODEL_NAME
    LOADED_YOLO_MODEL = None
    LOADED_MODEL_EXT = ".pt"
    CURRENT_MODEL_NAME = model_name


def _load_model_locked(target_path: str, selected_name: str, cuda_ok: bool) -> tuple[bool, str, str, bool]:
    """Muat + warmup model terpilih; kembalikan (ok, device, nama device, half)."""
    global LOADED_YOLO_MODEL, LOADED_MODEL_EXT, CURRENT_MODEL_NAME, LAST_MODEL_NAME
    try:
        ext = Path(target_path).suffix.lower()
        is_pt = ext == ".pt"
        logger.info(f"Loading YOLO model from: {sanitize_log(target_path)}")
        model = YOLO(target_path) if is_pt else YOLO(target_path, task="detect")
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)

        if is_pt:
            device, device_name, half = _warmup_pt_model(model, dummy, cuda_ok)
        else:
            device, device_name, half = _warmup_exported_model(model, dummy, ext, cuda_ok)
            logger.info(f"Exported YOLO model loaded ({ext}) on {sanitize_log(device_name)}.")

        LOADED_YOLO_MODEL = model
        LOADED_MODEL_EXT = ext
        CURRENT_MODEL_NAME = selected_name
        LAST_MODEL_NAME = selected_name
        return True, device, device_name, half
    except Exception as e:
        logger.error(
            f"Failed to load YOLO model from '{sanitize_log(target_path)}': {sanitize_log(e)}"
        )
        _clear_loaded_model("Gagal Memuat Model")
        return False, "cpu", "CPU", False


def load_yolo_model(model_identifier: str = None):
    cuda_ok = is_cuda_available()
    new_device, new_device_name, new_half = (
        ("cuda:0", get_gpu_device_name(), True) if cuda_ok else ("cpu", "CPU", False)
    )
    loaded_ok = False

    with MODEL_LOCK:
        if not _ensure_ultralytics():
            logger.warning("Ultralytics package is not available.")
            _clear_loaded_model(NO_MODEL_NAME)
            new_device, new_device_name, new_half = "cpu", "CPU", False
        else:
            models = get_available_models()
            if not models:
                logger.info("Folder models/ kosong. Belum ada model tersedia.")
                _clear_loaded_model(NO_MODEL_NAME)
            else:
                picked = _pick_model(models, model_identifier)
                if picked is None:
                    return False
                loaded_ok, new_device, new_device_name, new_half = _load_model_locked(
                    picked[0], picked[1], cuda_ok
                )

    set_active_device(new_device, new_device_name, new_half)
    return loaded_ok
