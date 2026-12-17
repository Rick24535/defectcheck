"""Perkakas bersama test DefectCheck: direktori sementara, klien Flask, dan pembuat dataset.

Semua path `core.*` diarahkan ke SATU direktori sementara sejak modul ini diimpor, jadi test
tidak pernah membaca atau menulis datasets/, storage/, models/, atau logs/ milik repo.
"""

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
TEMPLATE_DIR = REPO_ROOT / "frontend" / "templates"
STATIC_DIR = REPO_ROOT / "frontend" / "static"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Test tidak menjalankan inferensi asli, jadi thread pool BLAS/torch dibatasi sebelum `core`
# mengimpor torch: tanpa ini satu operasi numpy/torch kecil bisa memakai semua core dan
# pemakaian CPU melonjak ke 100% selama suite (terutama di mesin 16 core).
for _var_thread in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var_thread] = "1"

# `import torch` sendiri memakan ~3 detik CPU plus probe CUDA, padahal semua model dan hasil
# inferensi di suite ini palsu. Modul tiruan ringan dipasang lebih dulu supaya CPU test turun.
# Pakai DEFECTCHECK_REAL_TORCH=1 bila suatu saat perlu memverifikasi integrasi torch asli.
if os.environ.get("DEFECTCHECK_REAL_TORCH") != "1" and "torch" not in sys.modules:
    import contextlib
    import types

    class _CudaPalsu:
        def is_available(self):
            return False

        def device_count(self):
            return 0

        def get_device_name(self, index=0):
            return "GPU Uji"

        def empty_cache(self):
            return None

        def synchronize(self):
            return None

    _torch_palsu = types.ModuleType("torch")
    _torch_palsu.cuda = _CudaPalsu()
    _torch_palsu.inference_mode = contextlib.nullcontext
    _torch_palsu.no_grad = contextlib.nullcontext
    _torch_palsu.set_num_threads = lambda jumlah: None
    _torch_palsu.float16 = "float16"
    sys.modules["torch"] = _torch_palsu

import subprocess  # noqa: E402

# Jaring pengaman: perubahan kode yang membuat test mencapai jalur peluncuran training tidak
# boleh benar-benar menjalankan `src/train.py` (pernah terjadi lewat mutan guard, CPU penuh).
_POPEN_ASLI = subprocess.Popen


def _popen_aman(*args, **kwargs):
    perintah = args[0] if args else kwargs.get("args", "")
    teks = " ".join(map(str, perintah)) if isinstance(perintah, (list, tuple)) else str(perintah)
    if "train.py" in teks:
        raise RuntimeError(f"Test dilarang meluncurkan training asli: {teks[:120]}")
    return _POPEN_ASLI(*args, **kwargs)


subprocess.Popen = _popen_aman

import core  # noqa: E402

if core.torch is not None and os.environ.get("DEFECTCHECK_REAL_TORCH") == "1":
    core.torch.set_num_threads(1)
if core.cv2 is not None:
    core.cv2.setNumThreads(1)

SESSION_ROOT = Path(tempfile.mkdtemp(prefix="defectcheck_tests_"))
atexit.register(lambda: shutil.rmtree(SESSION_ROOT, ignore_errors=True))

DENAH = {
    "UPLOAD_DIR": SESSION_ROOT / "storage" / "uploads",
    "OUTPUT_DIR": SESSION_ROOT / "storage" / "outputs",
    "MODELS_DIR": SESSION_ROOT / "models",
    "PROD_MODELS_DIR": SESSION_ROOT / "storage" / "models",
    "LOGS_DIR": SESSION_ROOT / "logs",
    "DATASETS_DIR": SESSION_ROOT / "datasets",
    "DETECTION_LOG_CSV": SESSION_ROOT / "storage" / "outputs" / "detections_log.csv",
}
for _nama, _path in DENAH.items():
    setattr(core, _nama, _path)

MENTAH_DIR = DENAH["DATASETS_DIR"] / "Mentah"
YOLO_DIR = DENAH["DATASETS_DIR"] / "YOLO"
BACKUP_DIR = DENAH["DATASETS_DIR"] / "Backup"
UPLOAD_DIR = DENAH["UPLOAD_DIR"]
MODELS_DIR = DENAH["MODELS_DIR"]
PROD_MODELS_DIR = DENAH["PROD_MODELS_DIR"]

JPEG_BYTES = b"\xff\xd8\xff\xe0" + bytes(64)


def reset_tree() -> None:
    """Kosongkan direktori sesi supaya setiap test mulai dari data bersih.

    Direktori yang sudah kosong dilewati: `rmtree` + `mkdir` delapan direktori per test
    menghabiskan ~4 ms CPU, sementara kebanyakan test hanya menulis ke satu-dua direktori.
    """
    for path in (
        MENTAH_DIR,
        YOLO_DIR,
        BACKUP_DIR,
        UPLOAD_DIR,
        DENAH["OUTPUT_DIR"],
        MODELS_DIR,
        PROD_MODELS_DIR,
        DENAH["LOGS_DIR"],
    ):
        if path.exists():
            try:
                with os.scandir(path) as isi:
                    kosong = next(isi, None) is None
            except OSError:
                kosong = False
            if kosong:
                continue
            shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, exist_ok=True)
    core.invalidate_dataset_cache()


def tulis_yaml_classes(prod_folder: Path, classes: list[str]) -> None:
    import yaml

    prod_folder.mkdir(parents=True, exist_ok=True)
    (prod_folder / "data.yaml").write_text(
        yaml.safe_dump({"nc": len(classes), "names": classes}, sort_keys=False), encoding="utf-8"
    )


def tambah_gambar(folder: Path, stems, box: str | None = "0 0.5 0.5 0.2 0.2", ext: str = ".jpg") -> None:
    """Tulis gambar palsu (byte JPEG) + label opsional ke folder dataset/subfolder."""
    img_dir = folder / "images"
    lbl_dir = folder / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        (img_dir / f"{stem}{ext}").write_bytes(JPEG_BYTES)
        if box is not None:
            (lbl_dir / f"{stem}.txt").write_text(box + "\n", encoding="utf-8")


def buat_dataset(
    name: str,
    subfolders: list[tuple[str, list[str]]] | None = None,
    root_images: list[str] | None = None,
    classes: list[str] | None = ("Defek",),
) -> Path:
    """Buat dataset di datasets/Mentah/<name> lengkap dengan data.yaml dan isi subfolder."""
    prod = MENTAH_DIR / name
    prod.mkdir(parents=True, exist_ok=True)
    if classes:
        tulis_yaml_classes(prod, list(classes))
    if root_images:
        tambah_gambar(prod, root_images)
    for sub, stems in subfolders or []:
        tambah_gambar(prod / sub, stems)
    return prod


_APP = None


def get_client():
    """Klien Flask dari app produksi (`src/app.py`) dengan thread startup dimatikan."""
    global _APP
    if _APP is None:
        os.environ["DEFECTCHECK_SKIP_STARTUP"] = "1"
        import importlib

        app_module = importlib.import_module("app")
        app_module.app.config.update(TESTING=True)
        _APP = app_module.app.test_client()
    return _APP


class _Tensor:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value

    def tolist(self):
        return list(self._value)


class _Box:
    def __init__(self, cls_id: int, conf: float, xywhn):
        self.cls = [_Tensor(cls_id)]
        self.conf = [_Tensor(conf)]
        self.xywhn = [_Tensor(xywhn)]


class _Result:
    def __init__(self, names, boxes):
        self.names = names
        self.boxes = boxes


def hasil_prediksi(names, boxes):
    """Objek mirip hasil Ultralytics: boxes = [(cls_id, conf, (cx, cy, w, h))]."""
    return [_Result(names, [_Box(cls_id, conf, xywhn) for cls_id, conf, xywhn in boxes])]


def model_palsu():
    """Getter model tiruan agar route auto-predict lewat pemeriksaan model."""
    return (object(), ".pt", "cpu")
