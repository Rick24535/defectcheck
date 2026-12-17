"""Test logika inti di src/core.py: keamanan path, kelas dataset, cache, dan daftar model."""

import os
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers
import core


class TestIsolasiData(unittest.TestCase):
    def test_semua_path_core_di_direktori_sementara(self):
        for nama in helpers.DENAH:
            path = str(getattr(helpers.core, nama))
            self.assertTrue(path.startswith(str(helpers.SESSION_ROOT)), f"{nama} = {path}")


class TestIsSafeName(unittest.TestCase):
    def test_nama_valid(self):
        for name in ["Kapsul", "Asimetris_1", "Strip 2", "a.b", "dataset-2024", "1"]:
            self.assertTrue(core.is_safe_name(name), name)

    def test_nama_berbahaya_ditolak(self):
        for name in ["", " ", "..", ".", "a/../b", "../etc", "a\\b", "a..b", "img.jpg\x00.txt"]:
            self.assertFalse(core.is_safe_name(name), repr(name))

    def test_karakter_tidak_diizinkan(self):
        for name in ["a;b", "a|b", "a*b", "a>b", "naïve", "a\nb"]:
            self.assertFalse(core.is_safe_name(name), repr(name))

    def test_bukan_string(self):
        for value in [None, 123, ["a"], b"Kapsul"]:
            self.assertFalse(core.is_safe_name(value), repr(value))


class TestGetSafeSubpath(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_subpath_valid(self):
        target = helpers.MENTAH_DIR / "Kapsul" / "Asimetris"
        target.mkdir(parents=True)
        hasil = core.get_safe_subpath(helpers.MENTAH_DIR, "Kapsul", "Asimetris")
        self.assertEqual(hasil, target.resolve())

    def test_traversal_ditolak(self):
        self.assertIsNone(core.get_safe_subpath(helpers.MENTAH_DIR, ".."))
        self.assertIsNone(core.get_safe_subpath(helpers.MENTAH_DIR, "Kapsul", "..", ".."))
        self.assertIsNone(core.get_safe_subpath(helpers.MENTAH_DIR, "../.."))
        self.assertIsNone(core.get_safe_subpath(helpers.MENTAH_DIR, "Kapsul/images/../../.."))

    def test_separator_ditolak(self):
        self.assertIsNone(core.get_safe_subpath(helpers.MENTAH_DIR, "Kapsul/Asimetris"))
        self.assertIsNone(core.get_safe_subpath(helpers.MENTAH_DIR, "/abs"))
        self.assertIsNone(core.get_safe_subpath(helpers.MENTAH_DIR, "C:\\Windows"))

    def test_hasil_resolve_yang_keluar_basis_ditolak(self):
        # Symlink tidak bisa dibuat tanpa hak admin di Windows, jadi resolve palsu dipakai untuk
        # membuktikan pengecekan containment tetap menolak path hasil resolve di luar base_dir.
        base = helpers.MENTAH_DIR / "Kapsul"
        base.mkdir(parents=True)
        luar = helpers.SESSION_ROOT / "luar"
        luar.mkdir()
        resolve_asli = Path.resolve

        def resolve_palsu(path, *args, **kwargs):
            if str(path) == str(base / "Asimetris"):
                return luar / "Asimetris"
            return resolve_asli(path, *args, **kwargs)

        core.invalidate_dataset_cache()
        with mock.patch.object(Path, "resolve", resolve_palsu), mock.patch.object(
            core, "_resolved_base", lambda basis: basis
        ):
            self.assertIsNone(core.get_safe_subpath(base, "Asimetris"))


class TestSanitizeLog(unittest.TestCase):
    def test_crlf_dan_kontrol_dibuang(self):
        self.assertEqual(core.sanitize_log("baris1\r\nbaris2"), "baris1  baris2")
        self.assertNotIn("\x1b", core.sanitize_log("warna\x1b[31m"))
        self.assertNotIn("\x00", core.sanitize_log("a\x00b"))

    def test_dipotong_200_karakter(self):
        hasil = core.sanitize_log("x" * 500)
        self.assertEqual(len(hasil), 200)

    def test_none_dan_objek(self):
        self.assertEqual(core.sanitize_log(None), "")
        self.assertEqual(core.sanitize_log(ValueError("gagal")), "gagal")


class TestResolveDatasetClasses(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_dari_data_yaml_list(self):
        prod = helpers.MENTAH_DIR / "Kapsul"
        prod.mkdir(parents=True)
        helpers.tulis_yaml_classes(prod, ["Asimetris", "Bocor", "Normal"])
        self.assertEqual(core.resolve_dataset_classes(prod), ["Asimetris", "Bocor", "Normal"])

    def test_dari_data_yaml_dict_terurut(self):
        prod = helpers.MENTAH_DIR / "Kapsul"
        prod.mkdir(parents=True)
        (prod / "data.yaml").write_text(
            "nc: 3\nnames:\n  2: Ketiga\n  0: Pertama\n  1: Kedua\n", encoding="utf-8"
        )
        self.assertEqual(core.resolve_dataset_classes(prod), ["Pertama", "Kedua", "Ketiga"])

    def test_fallback_classes_txt(self):
        prod = helpers.MENTAH_DIR / "Strip"
        prod.mkdir(parents=True)
        (prod / "classes.txt").write_text("Bocor\nNempel\n", encoding="utf-8")
        self.assertEqual(core.resolve_dataset_classes(prod), ["Bocor", "Nempel"])

    def test_subfolder_classes_txt_menang(self):
        prod = helpers.MENTAH_DIR / "Kapsul"
        (prod / "Asimetris").mkdir(parents=True)
        helpers.tulis_yaml_classes(prod, ["Asimetris", "Bocor"])
        (prod / "Asimetris" / "classes.txt").write_text("Bocor\n", encoding="utf-8")
        self.assertEqual(core.resolve_dataset_classes(prod, "Asimetris"), ["Bocor"])

    def test_folder_normal_tanpa_kelas(self):
        prod = helpers.MENTAH_DIR / "Kapsul"
        (prod / "normal").mkdir(parents=True)
        self.assertEqual(core.resolve_dataset_classes(prod, "normal"), [])
        self.assertEqual(core.resolve_dataset_classes(prod, "Normal"), [])

    def test_subfolder_biasa_jadi_kelas_tunggal(self):
        prod = helpers.MENTAH_DIR / "Kapsul"
        (prod / "Sobek").mkdir(parents=True)
        self.assertEqual(core.resolve_dataset_classes(prod, "Sobek"), ["Sobek"])

    def test_yaml_rusak_tidak_melempar(self):
        prod = helpers.MENTAH_DIR / "Rusak"
        prod.mkdir(parents=True)
        (prod / "data.yaml").write_text("names: [buka: -\n", encoding="utf-8")
        self.assertIsInstance(core.resolve_dataset_classes(prod), list)

    def test_sunting_ukuran_sama_terbaca_setelah_invalidasi(self):
        prod = helpers.MENTAH_DIR / "Kapsul"
        prod.mkdir(parents=True)
        classes_path = prod / "classes.txt"
        classes_path.write_text("Bocor\n", encoding="utf-8")
        self.assertEqual(core.resolve_dataset_classes(prod), ["Bocor"])

        # Nama dan ukuran byte sama + mtime dikembalikan: signature cache identik, jadi hanya
        # invalidate_dataset_cache() yang bisa membuat kelas baru terbaca.
        stat = classes_path.stat()
        classes_path.write_text("Retak\n", encoding="utf-8")
        os.utime(classes_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        core.invalidate_dataset_cache()

        self.assertEqual(core.resolve_dataset_classes(prod), ["Retak"])

    def test_sunting_ukuran_sama_terbaca_setelah_ttl(self):
        prod = helpers.MENTAH_DIR / "Kapsul"
        prod.mkdir(parents=True)
        classes_path = prod / "classes.txt"
        ttl_asli = core._CLASS_CACHE_TTL
        core._CLASS_CACHE_TTL = 0.05
        try:
            classes_path.write_text("Bocor\n", encoding="utf-8")
            self.assertEqual(core.resolve_dataset_classes(prod), ["Bocor"])

            stat = classes_path.stat()
            classes_path.write_text("Retak\n", encoding="utf-8")
            os.utime(classes_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            time.sleep(0.06)

            self.assertEqual(core.resolve_dataset_classes(prod), ["Retak"])
        finally:
            core._CLASS_CACHE_TTL = ttl_asli


class TestCacheDataset(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_statistik_dataset_dan_invalidasi(self):
        helpers.buat_dataset("Kapsul", [("Asimetris", ["a1", "a2"])], root_images=["r1"])
        stats = core.get_cached_dataset_stats()
        self.assertEqual(stats, [{"name": "Kapsul", "count": 3}])

        helpers.buat_dataset("Strip", [("Bocor", ["b1"])])
        self.assertEqual(core.get_cached_dataset_stats(), stats, "masih cache sebelum invalidate")

        core.invalidate_dataset_cache()
        baru = core.get_cached_dataset_stats()
        self.assertEqual({item["name"] for item in baru}, {"Kapsul", "Strip"})

    def test_versi_cache_naik_saat_invalidasi(self):
        versi = core.get_dataset_cache_version()
        core.invalidate_dataset_cache()
        self.assertEqual(core.get_dataset_cache_version(), versi + 1)

    def test_statistik_folda_images_labels_tidak_dihitung_dataset(self):
        prod = helpers.MENTAH_DIR / "Kapsul"
        helpers.tambah_gambar(prod, ["a1"])
        (prod / "Catatan").mkdir()
        self.assertEqual(core.get_cached_dataset_stats(), [{"name": "Kapsul", "count": 1}])

    def test_statistik_dibangun_ulang_setelah_ttl_tanpa_invalidasi(self):
        # Perubahan dari luar aplikasi (tanpa invalidate_dataset_cache) hanya terlihat setelah TTL;
        # TTL adalah jaring pengaman pola BUG-03, jadi jangan sampai cache menjawab selamanya.
        prod = helpers.MENTAH_DIR / "Kapsul"
        helpers.tambah_gambar(prod, ["a1"])
        self.assertEqual(core.get_cached_dataset_stats(), [{"name": "Kapsul", "count": 1}])

        helpers.tambah_gambar(prod, ["a2"])
        self.assertEqual(
            core.get_cached_dataset_stats(), [{"name": "Kapsul", "count": 1}], "masih dari cache"
        )

        kedaluwarsa = time.monotonic() + core._DATASET_CACHE_TTL + 1
        with mock.patch.object(core.time, "monotonic", return_value=kedaluwarsa):
            self.assertEqual(core.get_cached_dataset_stats(), [{"name": "Kapsul", "count": 2}])
        core.invalidate_dataset_cache()


class TestAvailableModels(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_file_dan_run_directory(self):
        (helpers.PROD_MODELS_DIR / "kapsul.pt").write_bytes(b"x")
        (helpers.PROD_MODELS_DIR / "yolo11.onnx").write_bytes(b"x")
        best = helpers.PROD_MODELS_DIR / "train52" / "weights"
        best.mkdir(parents=True)
        (best / "best.pt").write_bytes(b"x")

        nama = [m["name"] for m in core.get_available_models(helpers.PROD_MODELS_DIR)]
        self.assertIn("kapsul", nama)
        self.assertIn("yolo11.onnx", nama)
        self.assertIn("train52", nama)

    def test_folder_kosong(self):
        self.assertEqual(core.get_available_models(helpers.PROD_MODELS_DIR), [])


class TestCountImageFiles(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_hanya_ekstensi_gambar(self):
        folder = helpers.SESSION_ROOT / "hitung"
        folder.mkdir(parents=True, exist_ok=True)
        for nama in ["a.jpg", "b.PNG", "c.webp", "d.txt", "e.mp4"]:
            (folder / nama).write_bytes(b"x")
        (folder / "subdir.jpg").mkdir()
        self.assertEqual(core.count_image_files(folder), 3)
        self.assertEqual(core.count_image_files(folder / "tidak-ada"), 0)


class TestStemMatcher(unittest.TestCase):
    def test_indeks_token_sama_dengan_pencarian_linear(self):
        stems = [
            "frame_00001",
            "1787276509923_20260820_063633",
            "cam1_frame_00002",
            "Kapsul_aug_0_frame_00002",
            "lain_00003",
        ]
        matcher = core.StemMatcher(stems)
        for lbl in [
            "frame_00001",
            "1787276509923_20260820_063633",
            "a1b2c3d4_20260820_063633",
            "frame_00002",
            "20260820_063633",
            "tidak_ada",
        ]:
            self.assertEqual(matcher.match(lbl), core.find_matching_image_stem(lbl, stems), lbl)

    def test_stem_duplikat_dan_daftar_kosong(self):
        self.assertIsNone(core.StemMatcher([]).match("apa_saja"))
        matcher = core.StemMatcher(["a_1", "b_a_1"])
        self.assertEqual(matcher.match("x_a_1"), core.find_matching_image_stem("x_a_1", ["a_1", "b_a_1"]))

class TestFolderStemIndex(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.folder = helpers.MENTAH_DIR / "Kapsul" / "Bocor"
        self.img_dir = self.folder / "images"

    def test_hanya_berkas_gambar(self):
        helpers.tambah_gambar(self.folder, ["20250101_frame_1", "frame_2"], box=None)
        (self.img_dir / "catatan.txt").write_bytes(b"x")
        self.assertEqual(core.folder_image_stems(self.img_dir), ("20250101_frame_1", "frame_2"))
        matcher = core.folder_stem_matcher(self.img_dir)
        assert matcher is not None
        self.assertEqual(matcher.match("frame_1"), "20250101_frame_1")

    def test_folder_tidak_ada(self):
        kosong = helpers.MENTAH_DIR / "Tidak" / "Bocor" / "images"
        self.assertIsNone(core.folder_stem_matcher(kosong))
        self.assertEqual(core.folder_image_stems(kosong), ())

    def test_cache_dipakai_dan_dibuang_saat_dataset_berubah(self):
        helpers.tambah_gambar(self.folder, ["frame_1"], box=None)
        pertama = core.folder_stem_matcher(self.img_dir)
        self.assertIs(core.folder_stem_matcher(self.img_dir), pertama, "panggilan kedua harus dari cache")
        helpers.tambah_gambar(self.folder, ["frame_2"], box=None)
        core.invalidate_dataset_cache()
        self.assertIsNot(core.folder_stem_matcher(self.img_dir), pertama)
        self.assertEqual(core.folder_image_stems(self.img_dir), ("frame_1", "frame_2"))

class TestLabelMatchIndex(unittest.TestCase):
    def test_indeks_sama_dengan_pencarian_linear(self):
        lbl_stems = [
            "frame_00001",
            "1787276509923_20260820_063633",
            "Kapsul_aug_0_frame_00002",
            "lain_00003",
        ]
        img_stems = [
            "frame_00001",
            "20260820_063633",
            "cap_1_frame_00002",
            "lain_00003",
            "x_00009",
            "frame_00005",
            "cap_5",
        ]
        index = core.label_match_index(lbl_stems)
        for stem in img_stems:
            harapan = any(core.find_matching_image_stem(lbl, [stem]) == stem for lbl in lbl_stems)
            self.assertEqual(core.image_has_matching_label(stem, index), harapan, stem)

    def test_tanpa_label(self):
        self.assertFalse(core.image_has_matching_label("frame_1", core.label_match_index([])))

class TestNormalizeMentahLabels(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.root = helpers.MENTAH_DIR
        img = self.root / "Kapsul" / "images"
        lbl = self.root / "Kapsul" / "labels"
        img.mkdir(parents=True)
        lbl.mkdir(parents=True)
        for stem, label in [("20250101_a", "frame_a"), ("b", "1787276509923_b")]:
            (img / f"{stem}.jpg").write_bytes(b"x")
            (lbl / f"{label}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        self.lbl = lbl

    def _nama_label(self):
        return sorted(p.name for p in self.lbl.iterdir())

    def test_rename_ke_stem_gambar_dan_idempoten(self):
        self.assertEqual(core.normalize_mentah_labels(self.root), 2)
        self.assertEqual(self._nama_label(), ["20250101_a.txt", "b.txt"])
        self.assertEqual(core.normalize_mentah_labels(self.root), 0)
        self.assertEqual(self._nama_label(), ["20250101_a.txt", "b.txt"])

    def test_jalur_cadangan_python_memberi_hasil_sama(self):
        jumlah_python = core._normalize_mentah_labels_python(self.root)
        self.assertEqual(jumlah_python, 2)
        self.assertEqual(self._nama_label(), ["20250101_a.txt", "b.txt"])

    def test_folder_tidak_ada(self):
        self.assertEqual(core.normalize_mentah_labels(self.root / "TidakAda"), 0)


class TestListSubdirNames(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_hanya_nama_folder(self):
        akar = helpers.SESSION_ROOT / "induk"
        (akar / "Kapsul" / "images").mkdir(parents=True)
        (akar / "Strip").mkdir()
        (akar / "catatan.txt").write_text("x", encoding="utf-8")
        self.assertEqual(sorted(core.list_subdir_names(akar)), ["Kapsul", "Strip"])

    def test_folder_tidak_ada(self):
        self.assertEqual(core.list_subdir_names(helpers.SESSION_ROOT / "hilang"), [])


class TestStemHelpers(unittest.TestCase):
    def test_extract_core_stem(self):
        self.assertEqual(core.extract_core_stem("deadbeef_frame_00001"), "frame_00001")
        self.assertEqual(core.extract_core_stem("images_frame_1"), "frame_1")
        self.assertEqual(core.extract_core_stem("frame_1"), "frame_1")

    def test_strip_timestamp_prefix(self):
        self.assertEqual(core._strip_timestamp_prefix("1787276509923_frame_1"), "frame_1")
        self.assertEqual(core._strip_timestamp_prefix("20250101_frame_1"), "20250101_frame_1")

    def test_is_token_suffix(self):
        self.assertTrue(core._is_token_suffix("frame_1", "frame_1"))
        self.assertTrue(core._is_token_suffix("frame_1", "kapsul_frame_1"))
        self.assertFalse(core._is_token_suffix("frame_1", "kapsul_frame_11"))
        self.assertFalse(core._is_token_suffix("", "frame_1"))
        self.assertFalse(core._is_token_suffix("frame_1", ""))

    def test_last_token(self):
        self.assertEqual(core._last_token("a_b-c"), "c")
        self.assertEqual(core._last_token("abc"), "abc")
        self.assertEqual(core._last_token("abc_"), "")

    def test_match_stem_in_order(self):
        self.assertEqual(core._match_stem_in_order("frame_2", ["x_frame_2"]), "x_frame_2")
        self.assertIsNone(core._match_stem_in_order("frame_2", ["x_frame_9"]))


class TestGambarDanBerkas(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_resize_bgr_if_needed(self):
        kecil = np.zeros((10, 20, 3), dtype=np.uint8)
        self.assertIs(core.resize_bgr_if_needed(kecil, max_dim=100), kecil)

        besar = np.zeros((1000, 2000, 3), dtype=np.uint8)
        hasil = core.resize_bgr_if_needed(besar, max_dim=500)
        self.assertEqual(hasil.shape[:2], (250, 500))
        self.assertIs(core.resize_bgr_if_needed(besar, max_dim=0), besar)
        self.assertIsNone(core.resize_bgr_if_needed(None))

    def test_save_normalized_image_jpeg_dan_folder_dibuat(self):
        gambar = np.full((40, 80, 3), 128, dtype=np.uint8)
        tujuan = core.OUTPUT_DIR / "sub" / "foto.jpg"
        self.assertTrue(core.save_normalized_image(gambar, tujuan, max_dim=20))
        self.assertTrue(tujuan.exists())
        hasil = core.cv2.imread(str(tujuan))
        self.assertEqual(hasil.shape[:2], (10, 20))

    def test_save_normalized_image_ext_lain_dan_gagal(self):
        gambar = np.zeros((8, 8, 3), dtype=np.uint8)
        tujuan = core.OUTPUT_DIR / "foto.bmp"
        self.assertTrue(core.save_normalized_image(gambar, tujuan))
        self.assertTrue(tujuan.exists())
        self.assertFalse(core.save_normalized_image(None, core.OUTPUT_DIR / "x.jpg"))

    def test_fast_link_or_copy_salin_dan_ganti(self):
        sumber = helpers.UPLOAD_DIR / "sumber.jpg"
        sumber.parent.mkdir(parents=True, exist_ok=True)
        sumber.write_bytes(b"baru")
        tujuan = core.OUTPUT_DIR / "dalam" / "tujuan.jpg"
        core.fast_link_or_copy(sumber, tujuan)
        self.assertEqual(tujuan.read_bytes(), b"baru")

        tujuan.unlink()  # lepaskan hardlink dulu agar isi berbeda
        tujuan.write_bytes(b"lama")
        core.fast_link_or_copy(sumber, tujuan)
        self.assertEqual(tujuan.read_bytes(), b"baru")

        with mock.patch.object(core.os, "link", side_effect=OSError("lintas disk")):
            tujuan.unlink()
            core.fast_link_or_copy(sumber, tujuan)
        self.assertEqual(tujuan.read_bytes(), b"baru")

    def test_fast_link_or_copy_sumber_sama_tidak_menghapus(self):
        sumber = helpers.UPLOAD_DIR / "sama.jpg"
        sumber.parent.mkdir(parents=True, exist_ok=True)
        sumber.write_bytes(b"isi")
        core.fast_link_or_copy(sumber, sumber)
        self.assertEqual(sumber.read_bytes(), b"isi")


class TestCacheTrainingDatasets(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        core.invalidate_dataset_cache()
        core._DATASET_CACHE["training_datasets"] = None

    def test_builder_dipanggil_sekali_dan_force_refresh(self):
        panggilan = []

        def builder():
            panggilan.append(1)
            return [{"name": "Kapsul", "count": 1}]

        self.assertEqual(core.get_cached_training_datasets(builder), [{"name": "Kapsul", "count": 1}])
        self.assertEqual(core.get_cached_training_datasets(builder), [{"name": "Kapsul", "count": 1}])
        self.assertEqual(len(panggilan), 1)

        core.get_cached_training_datasets(builder, force_refresh=True)
        self.assertEqual(len(panggilan), 2)


class YoloPalsu:
    """Pengganti `ultralytics.YOLO`; tidak memuat bobot dan tidak menyentuh GPU."""

    instansi = []

    def __init__(self, path, task=None):
        YoloPalsu.instansi.append(self)
        self.path = path
        self.task = task
        self.to_device = None
        self.prediksi = []

    def to(self, device):
        self.to_device = device

    def predict(self, frame, **kwargs):
        self.prediksi.append(kwargs)


class BasisStateModel(unittest.TestCase):
    """Menyimpan & memulihkan state model/device; tanpa test agar tidak diwariskan."""

    GLOBAL = (
        "LOADED_YOLO_MODEL",
        "LOADED_MODEL_EXT",
        "CURRENT_MODEL_NAME",
        "LAST_MODEL_NAME",
        "ACTIVE_DEVICE",
        "ACTIVE_DEVICE_NAME",
        "ACTIVE_HALF_PRECISION",
        "TORCH_CUDA_AVAILABLE",
    )

    def setUp(self):
        helpers.reset_tree()
        self._simpan = {nama: getattr(core, nama) for nama in self.GLOBAL}
        self._simpan_state = dict(core.REALTIME_STATE)
        self.addCleanup(self._pulihkan)

    def _pulihkan(self):
        for nama, nilai in self._simpan.items():
            setattr(core, nama, nilai)
        with core.REALTIME_LOCK:
            core.REALTIME_STATE.clear()
            core.REALTIME_STATE.update(self._simpan_state)


class TestPerangkatDanModelState(BasisStateModel):
    def test_set_device_dan_info(self):
        core.set_active_device("cuda:0", "GPU Uji", True)
        info = core.get_device_info()
        self.assertEqual(info["device"], "cuda:0")
        self.assertEqual(info["device_name"], "GPU Uji")
        self.assertTrue(info["half"])
        self.assertEqual(core.REALTIME_STATE["device"], "cuda:0")
        self.assertEqual(core.REALTIME_STATE["device_name"], "GPU Uji")
        self.assertTrue(core.REALTIME_STATE["half"])

    def test_get_loaded_model_tuple(self):
        core.LOADED_YOLO_MODEL = "model"
        core.CURRENT_MODEL_NAME = "kapsul"
        self.assertEqual(core.get_loaded_model_tuple(), ("model", "kapsul"))

    def test_unload_model(self):
        core.LOADED_YOLO_MODEL = object()
        core.CURRENT_MODEL_NAME = "kapsul"
        core.LOADED_MODEL_EXT = ".onnx"
        # gc.collect() penuh makan ~0.15 s karena torch memuat ratusan ribu objek; yang diuji
        # perilaku unload, bukan pengumpulan sampah, jadi GC nyata diganti mock.
        with mock.patch.object(core, "is_cuda_available", return_value=True), \
                mock.patch.object(core.torch.cuda, "empty_cache") as empty, \
                mock.patch.object(core.gc, "collect") as collect:
            self.assertTrue(core.unload_yolo_model())
        empty.assert_called_once()
        collect.assert_called_once()
        self.assertIsNone(core.LOADED_YOLO_MODEL)
        self.assertEqual(core.LOADED_MODEL_EXT, ".pt")
        self.assertEqual(core.CURRENT_MODEL_NAME, core.NO_MODEL_NAME)
        self.assertEqual(core.LAST_MODEL_NAME, "kapsul")
        self.assertFalse(core.unload_yolo_model())

    def test_unload_model_cache_cuda_error_diabaikan(self):
        core.LOADED_YOLO_MODEL = object()
        with mock.patch.object(core, "is_cuda_available", return_value=True), \
                mock.patch.object(core.torch.cuda, "empty_cache", side_effect=RuntimeError("x")), \
                mock.patch.object(core.gc, "collect"):
            self.assertTrue(core.unload_yolo_model())

    def test_ensure_model_loaded(self):
        core.LOADED_YOLO_MODEL = object()
        self.assertTrue(core.ensure_model_loaded())

        core.LOADED_YOLO_MODEL = None
        core.LAST_MODEL_NAME = "kapsul"
        with mock.patch.object(core, "load_yolo_model", return_value=True) as muat:
            self.assertTrue(core.ensure_model_loaded())
        muat.assert_called_once_with("kapsul")

        core.LAST_MODEL_NAME = None
        with mock.patch.object(core, "load_yolo_model", return_value=True) as muat:
            self.assertTrue(core.ensure_model_loaded())
        muat.assert_called_once_with()
        with mock.patch.object(core, "load_yolo_model", return_value=False):
            self.assertFalse(core.ensure_model_loaded())

    def test_pick_model(self):
        daftar = [
            {"name": "kapsul", "label": "kapsul.pt", "path": "C:/m/kapsul.pt"},
            {"name": "strip", "label": "best.pt", "path": "C:/m/run/weights/best.pt"},
        ]
        self.assertEqual(core._pick_model(daftar, None), ("C:/m/kapsul.pt", "kapsul"))
        self.assertEqual(core._pick_model(daftar, "strip"), ("C:/m/run/weights/best.pt", "strip"))
        self.assertEqual(core._pick_model(daftar, "best.pt"), ("C:/m/run/weights/best.pt", "strip"))
        self.assertEqual(
            core._pick_model(daftar, "C:/m/kapsul.pt"), ("C:/m/kapsul.pt", "kapsul")
        )
        self.assertIsNone(core._pick_model(daftar, "tidak-ada"))

    def test_prepopulate_state_model_pertama(self):
        (helpers.PROD_MODELS_DIR / "kapsul.pt").write_bytes(b"x")
        core.CURRENT_MODEL_NAME = core.NO_MODEL_NAME
        core.LAST_MODEL_NAME = None
        with mock.patch.object(core, "is_cuda_available", return_value=False):
            core.prepopulate_initial_model_state()
        self.assertEqual(core.CURRENT_MODEL_NAME, "kapsul")
        self.assertEqual(core.LAST_MODEL_NAME, "kapsul")
        self.assertEqual(core.ACTIVE_DEVICE, "cpu")
        self.assertEqual(core.ACTIVE_DEVICE_NAME, "CPU")
        self.assertFalse(core.ACTIVE_HALF_PRECISION)

    def test_prepopulate_tanpa_model_tetap_cpu(self):
        core.CURRENT_MODEL_NAME = core.NO_MODEL_NAME
        with mock.patch.object(core, "is_cuda_available", return_value=False):
            core.prepopulate_initial_model_state()
        self.assertEqual(core.CURRENT_MODEL_NAME, core.NO_MODEL_NAME)
        self.assertEqual(core.ACTIVE_DEVICE, "cpu")


class TestLoadModelTiruan(BasisStateModel):
    def setUp(self):
        super().setUp()
        self.model_pt = helpers.PROD_MODELS_DIR / "kapsul.pt"
        self.model_pt.parent.mkdir(parents=True, exist_ok=True)
        self.model_pt.write_bytes(b"x")
        self.model_onnx = helpers.PROD_MODELS_DIR / "kapsul.onnx"
        self.model_onnx.write_bytes(b"x")
        self.model_pt.write_bytes(b"x")
        core.LOADED_YOLO_MODEL = None
        core.CURRENT_MODEL_NAME = core.NO_MODEL_NAME
        core.LAST_MODEL_NAME = None
        YoloPalsu.instansi = []

    def muat(self, identifier=None, cuda=False):
        with mock.patch.object(core, "ULTRALYTICS_AVAILABLE", True), \
                mock.patch.object(core, "is_cuda_available", return_value=cuda), \
                mock.patch.object(core, "get_gpu_device_name", return_value="GPU Uji"), \
                mock.patch.object(core, "YOLO", YoloPalsu):
            return core.load_yolo_model(identifier)

    def test_muat_pt_di_cpu(self):
        self.assertTrue(self.muat("kapsul"))
        self.assertEqual(core.CURRENT_MODEL_NAME, "kapsul")
        self.assertEqual(core.LOADED_MODEL_EXT, ".pt")
        self.assertIsInstance(core.LOADED_YOLO_MODEL, YoloPalsu)
        self.assertEqual(core.ACTIVE_DEVICE, "cpu")
        self.assertEqual(core.ACTIVE_HALF_PRECISION, False)

    def test_muat_pt_di_cuda_fp16(self):
        self.assertTrue(self.muat("kapsul", cuda=True))
        self.assertEqual(core.ACTIVE_DEVICE, "cuda:0")
        self.assertEqual(core.ACTIVE_DEVICE_NAME, "GPU Uji")
        self.assertTrue(core.ACTIVE_HALF_PRECISION)
        self.assertEqual(core.LOADED_YOLO_MODEL.prediksi[0]["quantize"], 16)

    def test_muat_pt_cuda_fp16_gagal_lalu_fp32(self):
        class ModelSetengahGagal(YoloPalsu):
            def predict(self, frame, **kwargs):
                super().predict(frame, **kwargs)
                if kwargs.get("quantize"):
                    raise RuntimeError("FP16 tidak didukung")

        with mock.patch.object(core, "ULTRALYTICS_AVAILABLE", True), \
                mock.patch.object(core, "is_cuda_available", return_value=True), \
                mock.patch.object(core, "get_gpu_device_name", return_value="GPU Uji"), \
                mock.patch.object(core, "YOLO", ModelSetengahGagal):
            self.assertTrue(core.load_yolo_model("kapsul"))
        self.assertEqual(core.ACTIVE_DEVICE, "cuda:0")
        self.assertFalse(core.ACTIVE_HALF_PRECISION)
        self.assertEqual(core.LOADED_YOLO_MODEL.prediksi[1]["quantize"], None)

    def test_muat_pt_cuda_tidak_bisa_dipindah(self):
        class ModelTanpaCuda(YoloPalsu):
            def to(self, device):
                super().to(device)
                if device == "cuda":
                    raise RuntimeError("tanpa GPU")

        with mock.patch.object(core, "ULTRALYTICS_AVAILABLE", True), \
                mock.patch.object(core, "is_cuda_available", return_value=True), \
                mock.patch.object(core, "get_gpu_device_name", return_value="GPU Uji"), \
                mock.patch.object(core, "YOLO", ModelTanpaCuda):
            self.assertTrue(core.load_yolo_model("kapsul"))
        self.assertEqual(core.ACTIVE_DEVICE, "cpu")
        self.assertEqual(core.ACTIVE_DEVICE_NAME, "CPU (CUDA Fallback)")

    def test_muat_onnx_dan_engine(self):
        self.assertTrue(self.muat("kapsul.onnx"))
        self.assertEqual(core.LOADED_MODEL_EXT, ".onnx")
        self.assertEqual(core.ACTIVE_DEVICE, "cpu")
        self.assertEqual(core.ACTIVE_DEVICE_NAME, "CPU [ONNX]")
        self.assertEqual(core.LOADED_YOLO_MODEL.task, "detect")

    def test_onnx_gpu_gagal_fallback_cpu(self):
        class OnnxGagalGpu(YoloPalsu):
            def predict(self, frame, **kwargs):
                super().predict(frame, **kwargs)
                if kwargs.get("device") == 0:
                    raise RuntimeError("GPU tidak mendukung")

        with mock.patch.object(core, "ULTRALYTICS_AVAILABLE", True), \
                mock.patch.object(core, "is_cuda_available", return_value=True), \
                mock.patch.object(core, "get_gpu_device_name", return_value="GPU Uji"), \
                mock.patch.object(core, "YOLO", OnnxGagalGpu):
            self.assertTrue(core.load_yolo_model(None))
        self.assertEqual(core.ACTIVE_DEVICE, "cpu")
        self.assertEqual(core.ACTIVE_DEVICE_NAME, "CPU [ONNX]")

    def test_model_gagal_dibuat(self):
        class YoloError:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("berkas rusak")

        with mock.patch.object(core, "ULTRALYTICS_AVAILABLE", True), \
                mock.patch.object(core, "YOLO", YoloError):
            self.assertFalse(core.load_yolo_model("kapsul"))
        self.assertEqual(core.CURRENT_MODEL_NAME, "Gagal Memuat Model")
        self.assertEqual(core.ACTIVE_DEVICE, "cpu")

    def test_tanpa_ultralytics_dan_tanpa_model(self):
        with mock.patch.object(core, "YOLO", None), \
                mock.patch.object(core, "_ULTRALYTICS_DIMUAT", False), \
                mock.patch.object(core, "ULTRALYTICS_AVAILABLE", True), \
                mock.patch.dict(sys.modules, {"ultralytics": None}):
            self.assertFalse(core.load_yolo_model())
        self.assertEqual(core.CURRENT_MODEL_NAME, core.NO_MODEL_NAME)

        for berkas in helpers.PROD_MODELS_DIR.iterdir():
            berkas.unlink()
        self.assertFalse(self.muat())
        self.assertEqual(core.CURRENT_MODEL_NAME, core.NO_MODEL_NAME)

    def test_identifier_tidak_dikenal(self):
        core.CURRENT_MODEL_NAME = "kapsul"
        self.assertFalse(self.muat("tidak-ada"))
        self.assertEqual(core.CURRENT_MODEL_NAME, "kapsul")


class TestImporMalasUltralytics(unittest.TestCase):
    """`ultralytics` diimpor saat model dimuat, bukan saat core dimuat (~4 detik CPU)."""

    def setUp(self):
        self.asli = (core.YOLO, core.ULTRALYTICS_AVAILABLE, core._ULTRALYTICS_DIMUAT)
        core.YOLO = None
        core.ULTRALYTICS_AVAILABLE = True
        core._ULTRALYTICS_DIMUAT = False
        self.addCleanup(self._pulihkan)

    def _pulihkan(self):
        core.YOLO, core.ULTRALYTICS_AVAILABLE, core._ULTRALYTICS_DIMUAT = self.asli

    def test_kelas_dimuat_sekali_lalu_di_cache(self):
        palsu = types.SimpleNamespace(YOLO=YoloPalsu)
        with mock.patch.dict(sys.modules, {"ultralytics": palsu}):
            self.assertTrue(core._ensure_ultralytics())
        self.assertIs(core.YOLO, YoloPalsu)
        self.assertTrue(core.ULTRALYTICS_AVAILABLE)

        with mock.patch.dict(sys.modules, {"ultralytics": None}):
            self.assertTrue(core._ensure_ultralytics(), "sudah di-cache, tidak impor ulang")

    def test_paket_tidak_terpasang_hanya_dicoba_sekali(self):
        with mock.patch.dict(sys.modules, {"ultralytics": None}):
            self.assertFalse(core._ensure_ultralytics())
        self.assertFalse(core.ULTRALYTICS_AVAILABLE)
        self.assertIsNone(core.YOLO)

        with mock.patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=YoloPalsu)}):
            self.assertFalse(core._ensure_ultralytics(), "kegagalan di-cache, tidak retry impor")
        self.assertIsNone(core.YOLO)


if __name__ == "__main__":
    unittest.main()
