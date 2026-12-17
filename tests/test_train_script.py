"""Test skrip pelatihan `src/train.py` tanpa pernah menjalankan training sungguhan.

`train.py` dijalankan sebagai subprocess oleh aplikasi, jadi modulnya dimuat di sini dengan
`ultralytics` palsu agar parsing argumen, pemilihan device/cache, dan perakitan kwargs teruji.
"""

import contextlib
import importlib.util
import io
import os
import runpy
import shutil
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers

TRAIN_PATH = helpers.SRC_DIR / "train.py"


class YoloPalsu:
    """Pengganti ultralytics.YOLO yang hanya merekam base model dan kwargs training."""

    instans: list["YoloPalsu"] = []

    def __init__(self, base_model):
        self.base_model = base_model
        self.train_kwargs = None
        YoloPalsu.instans.append(self)

    def train(self, **kwargs):
        self.train_kwargs = kwargs


def muat_train():
    """Muat src/train.py sebagai modul terpisah dengan modul `ultralytics` palsu."""
    palsu = mock.MagicMock()
    palsu.YOLO = YoloPalsu
    with mock.patch.dict(sys.modules, {"ultralytics": palsu}):
        spec = importlib.util.spec_from_file_location("dc_train_uji", TRAIN_PATH)
        modul = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modul)
    return modul


TRAIN = muat_train()


def args(**ubahan):
    """Namespace argumen seperti hasil parse_args, dipakai untuk memanggil run_training."""
    dasar = dict(
        target="Kapsul",
        epochs=100,
        batch=16,
        imgsz=640,
        device="auto",
        base_model="yolov8n.pt",
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3.0,
        optimizer="auto",
        degrees=15.0,
        scale=0.15,
        translate=0.1,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=1.0,
        cos_lr=False,
        close_mosaic=10,
        patience=100,
        weight_decay=0.0005,
        dropout=0.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        mixup=0.0,
        erasing=0.0,
        cache="auto",
        workers=2,
        max_det=50,
    )
    dasar.update(ubahan)
    return Namespace(**dasar)


class TestParseArgs(unittest.TestCase):
    def parse(self, argv):
        with mock.patch.object(sys, "argv", ["train.py", *argv]):
            return TRAIN.parse_args()

    def test_default_sesuai_rencana_training(self):
        hasil = self.parse(["--target", "Kapsul"])
        self.assertEqual(hasil.target, "Kapsul")
        self.assertEqual(hasil.epochs, 100)
        self.assertEqual(hasil.batch, 16)
        self.assertEqual(hasil.imgsz, 640)
        self.assertEqual(hasil.device, "auto")
        self.assertEqual(hasil.base_model, "yolov8n.pt")
        self.assertEqual(hasil.lr0, 0.01)
        self.assertEqual(hasil.lrf, 0.01)
        self.assertEqual(hasil.warmup_epochs, 3.0)
        self.assertEqual(hasil.optimizer, "auto")
        self.assertEqual(hasil.degrees, 15.0)
        self.assertEqual(hasil.scale, 0.15)
        self.assertEqual(hasil.translate, 0.1)
        self.assertEqual(hasil.fliplr, 0.5)
        self.assertEqual(hasil.hsv_h, 0.015)
        self.assertEqual(hasil.hsv_s, 0.7)
        self.assertEqual(hasil.hsv_v, 0.4)
        self.assertEqual(hasil.mosaic, 1.0)
        self.assertFalse(hasil.cos_lr)
        self.assertEqual(hasil.close_mosaic, 10)
        self.assertEqual(hasil.patience, 100)
        self.assertEqual(hasil.weight_decay, 0.0005)
        self.assertEqual(hasil.dropout, 0.0)
        self.assertEqual(hasil.box, 7.5)
        self.assertEqual(hasil.cls, 0.5)
        self.assertEqual(hasil.dfl, 1.5)
        self.assertEqual(hasil.mixup, 0.0)
        self.assertEqual(hasil.erasing, 0.0)
        self.assertEqual(hasil.cache, "auto")
        self.assertEqual(hasil.workers, 2 if os.name == "nt" else 4)
        self.assertEqual(hasil.max_det, 50)

    def test_nilai_kustom_terbaca(self):
        hasil = self.parse(
            [
                "--target", "Sobek",
                "--epochs", "7",
                "--batch", "4",
                "--imgsz", "320",
                "--device", "cpu",
                "--base_model", "yolo11n.pt",
                "--lr0", "0.001",
                "--lrf", "0.05",
                "--warmup_epochs", "1.5",
                "--optimizer", "AdamW",
                "--degrees", "5",
                "--scale", "0.3",
                "--translate", "0.2",
                "--fliplr", "0.2",
                "--hsv_h", "0.01",
                "--hsv_s", "0.5",
                "--hsv_v", "0.3",
                "--mosaic", "0.5",
                "--cos_lr",
                "--close_mosaic", "3",
                "--patience", "5",
                "--weight_decay", "0.001",
                "--dropout", "0.1",
                "--box", "5.0",
                "--cls", "0.4",
                "--dfl", "1.0",
                "--mixup", "0.2",
                "--erasing", "0.1",
                "--cache", "disk",
                "--workers", "8",
                "--max_det", "10",
            ]
        )
        self.assertEqual(hasil.target, "Sobek")
        self.assertEqual(hasil.epochs, 7)
        self.assertEqual(hasil.batch, 4)
        self.assertEqual(hasil.imgsz, 320)
        self.assertEqual(hasil.device, "cpu")
        self.assertEqual(hasil.optimizer, "AdamW")
        self.assertTrue(hasil.cos_lr)
        self.assertEqual(hasil.cache, "disk")
        self.assertEqual(hasil.workers, 8)
        self.assertEqual(hasil.max_det, 10)

    def test_target_wajib(self):
        with mock.patch.object(sys, "argv", ["train.py"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    TRAIN.parse_args()


class TestResolveDevice(unittest.TestCase):
    def test_auto_pakai_gpu_bila_cuda_tersedia(self):
        torch_palsu = mock.MagicMock()
        torch_palsu.cuda.is_available.return_value = True
        with mock.patch.dict(sys.modules, {"torch": torch_palsu}):
            self.assertEqual(TRAIN.resolve_device("auto"), 0)

    def test_auto_jatuh_ke_cpu_tanpa_cuda(self):
        torch_palsu = mock.MagicMock()
        torch_palsu.cuda.is_available.return_value = False
        with mock.patch.dict(sys.modules, {"torch": torch_palsu}):
            self.assertEqual(TRAIN.resolve_device("auto"), "cpu")

    def test_auto_atau_kosong_sama(self):
        torch_palsu = mock.MagicMock()
        torch_palsu.cuda.is_available.return_value = False
        with mock.patch.dict(sys.modules, {"torch": torch_palsu}):
            self.assertEqual(TRAIN.resolve_device(""), "cpu")
            self.assertEqual(TRAIN.resolve_device("  AUTO "), "cpu")

    def test_torch_error_dianggap_cpu(self):
        torch_rusak = mock.MagicMock()
        torch_rusak.cuda.is_available.side_effect = RuntimeError("tanpa torch")
        with mock.patch.dict(sys.modules, {"torch": torch_rusak}):
            self.assertEqual(TRAIN.resolve_device("auto"), "cpu")

    def test_nilai_eksplisit_dihormati(self):
        torch_palsu = mock.MagicMock()
        torch_palsu.cuda.is_available.return_value = True
        with mock.patch.dict(sys.modules, {"torch": torch_palsu}):
            self.assertEqual(TRAIN.resolve_device("0"), 0)
            self.assertEqual(TRAIN.resolve_device("1"), 1)
            self.assertEqual(TRAIN.resolve_device("cpu"), "cpu")
            self.assertEqual(TRAIN.resolve_device("cuda:0"), "cuda:0")


class ScandirPalsu:
    """Pengganti os.scandir yang menyajikan entri berukuran tertentu."""

    def __init__(self, entries):
        self._entries = entries

    def __enter__(self):
        return iter(self._entries)

    def __exit__(self, *exc):
        return False


def entri_berukuran(ukuran: int):
    return type(
        "Entri",
        (),
        {
            "is_file": lambda self: True,
            "stat": lambda self: type("Stat", (), {"st_size": ukuran})(),
        },
    )()


class TestResolveCacheMode(unittest.TestCase):
    def setUp(self):
        self.yaml = helpers.SESSION_ROOT / "cache" / "data.yaml"
        self.yaml.parent.mkdir(parents=True, exist_ok=True)
        self.yaml.write_text("train: train/images\n", encoding="utf-8")

    def test_nilai_eksplisit_diteruskan(self):
        self.assertEqual(TRAIN.resolve_cache_mode("ram", self.yaml), "ram")
        self.assertEqual(TRAIN.resolve_cache_mode("DISK", self.yaml), "disk")
        self.assertEqual(TRAIN.resolve_cache_mode(" true ", self.yaml), True)
        for nilai in ("false", "0", "none", "no", "off", "OFF"):
            self.assertIs(TRAIN.resolve_cache_mode(nilai, self.yaml), False, nilai)

    def test_kosong_dianggap_auto(self):
        with mock.patch.object(TRAIN.os, "scandir", lambda _path: ScandirPalsu([])):
            self.assertEqual(TRAIN.resolve_cache_mode("", self.yaml), "ram")
            self.assertEqual(TRAIN.resolve_cache_mode(None, self.yaml), "ram")

    def test_dataset_ringan_pakai_ram(self):
        (self.yaml.parent / "train" / "images").mkdir(parents=True, exist_ok=True)
        (self.yaml.parent / "val" / "images").mkdir(parents=True, exist_ok=True)
        entri = [entri_berukuran(1024), entri_berukuran(2048)]
        with mock.patch.object(TRAIN.os, "scandir", lambda _path: ScandirPalsu(entri)):
            self.assertEqual(TRAIN.resolve_cache_mode("auto", self.yaml), "ram")

    def test_dataset_besar_pakai_disk(self):
        (self.yaml.parent / "train" / "images").mkdir(parents=True, exist_ok=True)
        besar = int(0.8 * 1024 * 1024 * 1024)
        with mock.patch.object(TRAIN.os, "scandir", lambda _path: ScandirPalsu([entri_berukuran(besar), entri_berukuran(besar)])):
            self.assertEqual(TRAIN.resolve_cache_mode("auto", self.yaml), "disk")


class TestRunTraining(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.base = helpers.SESSION_ROOT / "latih"
        shutil.rmtree(self.base, ignore_errors=True)
        self.base.mkdir(parents=True, exist_ok=True)
        self.yaml = self.base / "datasets" / "YOLO" / "Kapsul" / "data.yaml"
        self.yaml.parent.mkdir(parents=True, exist_ok=True)
        self.yaml.write_text("train: train/images\n", encoding="utf-8")
        YoloPalsu.instans.clear()
        patch_base = mock.patch.object(TRAIN, "BASE_DIR", self.base)
        patch_base.start()
        self.addCleanup(patch_base.stop)
        patch_yolo = mock.patch.object(TRAIN, "YOLO", YoloPalsu)
        patch_yolo.start()
        self.addCleanup(patch_yolo.stop)
        self.addCleanup(YoloPalsu.instans.clear)

    def jalankan(self, **ubahan):
        """Jalankan run_training dengan argumen kustom, kembalikan model palsu yang dipakai."""
        with mock.patch.object(TRAIN, "parse_args", lambda: args(**ubahan)):
            with contextlib.redirect_stdout(io.StringIO()) as keluaran:
                TRAIN.run_training()
        self.keluaran = keluaran.getvalue()
        return YoloPalsu.instans[-1]

    def test_dataset_tidak_ada_membatalkan_training(self):
        with mock.patch.object(TRAIN, "parse_args", lambda: args(target="Hilang")):
            keluaran = io.StringIO()
            with contextlib.redirect_stdout(keluaran):
                with self.assertRaises(SystemExit) as ctx:
                    TRAIN.run_training()
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("Dataset 'Hilang' tidak ditemukan", keluaran.getvalue())
        self.assertEqual(YoloPalsu.instans, [], "YOLO tidak boleh dimuat")

    def test_kwargs_training_lengkap(self):
        model = self.jalankan(epochs=3, batch=2, imgsz=320, device="cpu", cache="ram", workers=-4, max_det=0)

        self.assertIn("Memulai training", self.keluaran)
        self.assertIsInstance(model.base_model, str)
        kw = model.train_kwargs
        self.assertEqual(kw["data"], str(self.yaml))
        self.assertEqual(kw["epochs"], 3)
        self.assertEqual(kw["imgsz"], 320)
        self.assertEqual(kw["batch"], 2)
        self.assertEqual(kw["device"], "cpu")
        self.assertEqual(kw["cache"], "ram")
        self.assertEqual(kw["workers"], 0, "workers negatif dijepit ke 0")
        self.assertEqual(kw["max_det"], 1, "max_det minimal 1")
        self.assertFalse(kw["amp"], "amp dimatikan di CPU")
        self.assertEqual(kw["project"], str(self.base / "models"))
        self.assertEqual(kw["name"], "run_kapsul_check")
        self.assertNotIn("optimizer", kw, "optimizer 'auto' tidak dikirim")
        for kunci in (
            "lr0", "lrf", "cos_lr", "close_mosaic", "patience", "weight_decay", "dropout",
            "box", "cls", "dfl", "warmup_epochs", "degrees", "scale", "translate", "fliplr",
            "hsv_h", "hsv_s", "hsv_v", "mosaic", "mixup", "erasing",
        ):
            self.assertIn(kunci, kw)
        self.assertIn("Device training: cpu | cache=ram | workers=0 | max_det=1", self.keluaran)
        self.assertIn("[BERHASIL] Training 'Kapsul' selesai", self.keluaran)

    def test_optimizer_eksplisit_dikirim(self):
        model = self.jalankan(optimizer=" AdamW ")
        self.assertEqual(model.train_kwargs["optimizer"], "AdamW")

    def test_gpu_menyalakan_amp(self):
        model = self.jalankan(device="0")
        self.assertEqual(model.train_kwargs["device"], 0)
        self.assertTrue(model.train_kwargs["amp"])

    def test_base_model_di_cwd(self):
        lokal = helpers.SESSION_ROOT / "yolov8n.pt"
        lokal.write_bytes(b"x")
        model = self.jalankan(base_model=str(lokal))
        self.assertEqual(model.base_model, str(lokal))

    def test_base_model_di_base_dir(self):
        (self.base / "kustom.pt").write_bytes(b"x")
        model = self.jalankan(base_model="kustom.pt")
        self.assertEqual(model.base_model, str(self.base / "kustom.pt"))

    def test_base_model_di_models_dir(self):
        (self.base / "models").mkdir(parents=True, exist_ok=True)
        (self.base / "models" / "staging.pt").write_bytes(b"x")
        model = self.jalankan(base_model="staging.pt")
        self.assertEqual(model.base_model, str(self.base / "models" / "staging.pt"))

    def test_fallback_yolo26n_lalu_yolo11n_lalu_yolov8n(self):
        (self.base / "yolo26n.pt").write_bytes(b"x")
        self.assertEqual(self.jalankan(base_model="tidak-ada.pt").base_model, str(self.base / "yolo26n.pt"))

        (self.base / "yolo26n.pt").unlink()
        (self.base / "models").mkdir(parents=True, exist_ok=True)
        (self.base / "models" / "yolo11n.pt").write_bytes(b"x")
        self.assertEqual(self.jalankan(base_model="tidak-ada.pt").base_model, str(self.base / "models" / "yolo11n.pt"))

        (self.base / "models" / "yolo11n.pt").unlink()
        (self.base / "models" / "yolov8n.pt").write_bytes(b"x")
        self.assertEqual(self.jalankan(base_model="tidak-ada.pt").base_model, str(self.base / "models" / "yolov8n.pt"))

    def test_tanpa_kandidat_nama_asli_dipakai(self):
        model = self.jalankan(base_model="tidak-ada.pt")
        self.assertEqual(model.base_model, "tidak-ada.pt")

    def test_folder_models_dibuat(self):
        self.jalankan()
        self.assertTrue((self.base / "models").is_dir())


class TestMainGuard(unittest.TestCase):
    def test_modul_bisa_dijalankan_sebagai_script(self):
        palsu = mock.MagicMock()
        palsu.YOLO = YoloPalsu
        unik = "dataset-tidak-ada-uji-script"
        keluaran = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": palsu}):
            with mock.patch.object(sys, "argv", ["train.py", "--target", unik]):
                with contextlib.redirect_stdout(keluaran):
                    with self.assertRaises(SystemExit) as ctx:
                        runpy.run_path(str(TRAIN_PATH), run_name="__main__")
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn(unik, keluaran.getvalue())


if __name__ == "__main__":
    unittest.main()
