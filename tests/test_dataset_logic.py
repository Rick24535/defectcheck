"""Test logika split YOLO, augmentasi, dan impor ZIP — semuanya di direktori sementara."""

import contextlib
import io
import shutil
import sys
import unittest
from unittest import mock
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers
import augment
import buat_dataset
import zip_importer


def pasangan(stems, folder=None):
    folder = folder or Path(".")
    return [(Path(folder) / f"{stem}.jpg", Path(folder) / f"{stem}.txt", 0) for stem in stems]


class TestSourceGroupKey(unittest.TestCase):
    def test_frame_dan_augment_digabung(self):
        self.assertEqual(buat_dataset.source_group_key("video_frame_001"), "video")
        self.assertEqual(buat_dataset.source_group_key("video-frame-12"), "video")
        self.assertEqual(buat_dataset.source_group_key("foto_aug_3"), "foto")
        self.assertEqual(buat_dataset.source_group_key("biasa"), "biasa")
        self.assertEqual(buat_dataset.source_group_key("-frame-1"), "-frame-1")


class TestGroupAwareSplit(unittest.TestCase):
    def test_semua_sampel_terbagi_dan_grup_tidak_bocor(self):
        stems = []
        for grup in range(10):
            stems.extend([f"g{grup}_frame_00{i}" for i in range(3)])
        pairs = pasangan(stems)
        hasil = buat_dataset.group_aware_split(pairs)

        total = sum(len(v) for v in hasil.values())
        self.assertEqual(total, len(pairs), "tidak ada sampel hilang")
        self.assertGreater(len(hasil["train"]), len(hasil["val"]))
        self.assertTrue(hasil["val"] and hasil["test"])

        grup_per_split = {
            nama: {buat_dataset.source_group_key(p[0].stem) for p in daftar}
            for nama, daftar in hasil.items()
        }
        self.assertFalse(grup_per_split["train"] & grup_per_split["val"])
        self.assertFalse(grup_per_split["train"] & grup_per_split["test"])
        self.assertFalse(grup_per_split["val"] & grup_per_split["test"])

    def test_hasil_deterministik(self):
        pairs = pasangan([f"g{i}_frame_001" for i in range(12)])
        pertama = {k: [p[0].stem for p in v] for k, v in buat_dataset.group_aware_split(pairs).items()}
        kedua = {k: [p[0].stem for p in v] for k, v in buat_dataset.group_aware_split(pairs).items()}
        self.assertEqual(pertama, kedua, "random.seed(42) membuat split stabil")

    def test_kurang_dari_tiga_grup_tetap_membagi_semua(self):
        pairs = pasangan(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"])
        hasil = buat_dataset.group_aware_split(pairs)
        self.assertEqual(sum(len(v) for v in hasil.values()), 10)
        self.assertTrue(hasil["val"] and hasil["test"])


class TestProcessKategori(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.base = helpers.SESSION_ROOT / "splitbase"
        shutil.rmtree(self.base, ignore_errors=True)
        self.kategori = self.base / "Mentah" / "Kapsul"
        (self.base / "YOLO").mkdir(parents=True, exist_ok=True)
        helpers.tulis_yaml_classes(self.kategori, ["Bocor", "Asimetris"])

        helpers.tambah_gambar(self.kategori, ["root1"], box="0 0.1 0.1 0.1 0.1")
        helpers.tambah_gambar(self.kategori / "Bocor", ["b1", "b2"], box="0 0.5 0.5 0.2 0.2")
        helpers.tambah_gambar(self.kategori / "Asimetris", ["a1"], box="0 0.3 0.3 0.2 0.2")
        helpers.tambah_gambar(self.kategori / "normal", ["n1"], box=None)

    def proses(self, force=False):
        summary = {"processed": [], "skipped": []}
        buat_dataset._process_kategori(self.kategori, "Kapsul", self.base, summary, force)
        return summary

    def semua_berkas(self, folder: str, sub: str) -> list[str]:
        yolo = self.base / "YOLO" / "Kapsul"
        return sorted(
            f.name for split in ("train", "val", "test") for f in (yolo / split / sub).glob("*.*")
        )

    def test_membuat_partisi_dan_data_yaml(self):
        summary = self.proses()
        self.assertEqual(summary["processed"], [{"name": "Kapsul", "count": 5}])
        self.assertEqual(len(self.semua_berkas("", "images")), 5)
        self.assertEqual(len(self.semua_berkas("", "labels")), 5)
        self.assertEqual(
            [Path(n).stem for n in self.semua_berkas("", "images")],
            [Path(n).stem for n in self.semua_berkas("", "labels")],
        )

        yaml_text = (self.base / "YOLO" / "Kapsul" / "data.yaml").read_text(encoding="utf-8")
        self.assertIn("train: train/images", yaml_text)
        self.assertIn("val: val/images", yaml_text)
        self.assertIn("test: test/images", yaml_text)
        self.assertIn("  0: Bocor", yaml_text)
        self.assertIn("  1: Asimetris", yaml_text)

    def test_class_id_diremap_sesuai_urutan_kelas(self):
        self.proses()
        yolo = self.base / "YOLO" / "Kapsul"
        asimetris = [p for p in yolo.glob("*/labels/a1.txt")]
        self.assertEqual(len(asimetris), 1)
        self.assertTrue(asimetris[0].read_text(encoding="utf-8").startswith("1 "), "Asimetris = kelas 1")

        bocor = [p for p in yolo.glob("*/labels/b1.txt")]
        self.assertEqual(len(bocor), 1)
        self.assertTrue(bocor[0].read_text(encoding="utf-8").startswith("0 "), "Bocor = kelas 0")

    def test_folder_normal_tanpa_label(self):
        self.proses()
        yolo = self.base / "YOLO" / "Kapsul"
        normal_label = [p for p in yolo.glob("*/labels/n1.txt")]
        self.assertEqual(len(normal_label), 1)
        self.assertEqual(normal_label[0].read_text(encoding="utf-8"), "")

    def test_skip_tanpa_force_lalu_tulis_ulang_dengan_force(self):
        self.proses()
        summary = self.proses()
        self.assertEqual(summary["processed"], [])
        self.assertEqual(summary["skipped"][0]["name"], "Kapsul")

        summary = self.proses(force=True)
        self.assertEqual(summary["processed"], [{"name": "Kapsul", "count": 5}])

    def test_tanpa_gambar_dilewati(self):
        kosong = self.base / "Mentah" / "Kosong"
        (kosong / "images").mkdir(parents=True)
        summary = {"processed": [], "skipped": []}
        buat_dataset._process_kategori(kosong, "Kosong", self.base, summary, False)
        self.assertEqual(summary["skipped"][0]["reason"], "Mentah images/labels empty or missing")


class TestProcessKategoriKasusKhusus(unittest.TestCase):
    """Cabang langka `_process_kategori`: kelas baru, label cocok akhiran, nama bentrok, label rusak."""

    def setUp(self):
        helpers.reset_tree()
        self.base = helpers.SESSION_ROOT / "splitkhusus"
        shutil.rmtree(self.base, ignore_errors=True)
        self.kategori = self.base / "Mentah" / "Kapsul"
        (self.base / "YOLO").mkdir(parents=True, exist_ok=True)

    def proses(self, force=False):
        summary = {"processed": [], "skipped": []}
        buat_dataset._process_kategori(self.kategori, "Kapsul", self.base, summary, force)
        return summary

    def yolo(self) -> Path:
        return self.base / "YOLO" / "Kapsul"

    def test_subfolder_belum_terdaftar_mendapat_kelas_baru(self):
        helpers.tulis_yaml_classes(self.kategori, ["Bocor"])
        helpers.tambah_gambar(self.kategori / "Sobek", ["s1"], box="0 0.5 0.5 0.2 0.2")

        self.proses()
        yaml_text = (self.yolo() / "data.yaml").read_text(encoding="utf-8")
        self.assertIn("  0: Bocor", yaml_text)
        self.assertIn("  1: Sobek", yaml_text, "subfolder tak terdaftar tetap dipetakan ke kelas baru")
        label = next(self.yolo().glob("*/labels/s1.txt"))
        self.assertTrue(label.read_text(encoding="utf-8").startswith("1 "))

    def test_label_cocok_lewat_akhiran_stem(self):
        helpers.tulis_yaml_classes(self.kategori, ["Bocor"])
        helpers.tambah_gambar(self.kategori / "Bocor", ["b1"], box=None)
        (self.kategori / "Bocor" / "labels" / "video1_b1.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )

        self.proses()
        label = next(self.yolo().glob("*/labels/b1.txt"))
        self.assertEqual(label.read_text(encoding="utf-8"), "0 0.5 0.5 0.2 0.2\n")

    def test_stem_sama_dari_folder_berbeda_tidak_saling_menimpa(self):
        helpers.tulis_yaml_classes(self.kategori, ["Bocor"])
        helpers.tambah_gambar(self.kategori, ["b1", "r1", "r2"], box="0 0.5 0.5 0.2 0.2")
        helpers.tambah_gambar(self.kategori / "Bocor", ["b1"], box="0 0.4 0.4 0.2 0.2")

        self.proses()
        nama_gambar = sorted(p.name for p in self.yolo().glob("*/images/*.jpg"))
        split_b1 = {p.parent.parent.name for p in self.yolo().glob("*/images/b1*.jpg")}
        self.assertEqual(len(nama_gambar), 4)
        self.assertEqual(len(split_b1), 1, "grup sumber sama wajib satu split")
        self.assertIn("b1__c0.jpg", nama_gambar)

    def test_label_tidak_utf8_disalin_apa_adanya(self):
        helpers.tulis_yaml_classes(self.kategori, ["Bocor"])
        helpers.tambah_gambar(self.kategori / "Bocor", ["b1"], box=None)
        (self.kategori / "Bocor" / "labels" / "b1.txt").write_bytes(b"\xff\xfe bukan utf-8")

        summary = self.proses()
        self.assertEqual(summary["processed"], [{"name": "Kapsul", "count": 1}])
        label = next(self.yolo().glob("*/labels/b1.txt"))
        self.assertEqual(label.read_bytes(), b"\xff\xfe bukan utf-8")

    def test_dataset_tanpa_kelas_memakai_nama_dataset(self):
        helpers.tambah_gambar(self.kategori, ["root1"], box="0 0.5 0.5 0.2 0.2")

        with mock.patch.object(buat_dataset, "resolve_dataset_classes", return_value=[]):
            self.proses()
        yaml_text = (self.yolo() / "data.yaml").read_text(encoding="utf-8")
        self.assertIn("  0: Kapsul", yaml_text)

    def test_dataset_tanpa_sampel_dilewati(self):
        empty = self.base / "Mentah" / "Kosong"
        empty.mkdir(parents=True, exist_ok=True)
        summary = {"processed": [], "skipped": []}
        buat_dataset._process_kategori(empty, "Kosong", self.base, summary, False)
        self.assertEqual(summary["processed"], [])
        self.assertEqual(summary["skipped"][0]["name"], "Kosong")


class TestSplitAllDatasets(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def jalankan_modul(self):
        """Eksekusi buat_dataset.py sebagai __main__ dengan BASE_DIR diarahkan ke sesi."""
        sumber = (helpers.SRC_DIR / "buat_dataset.py").read_text(encoding="utf-8")
        namespace = {
            "__name__": "__main__",
            "__file__": str(helpers.SESSION_ROOT / "src" / "buat_dataset.py"),
        }
        exec(compile(sumber, str(helpers.SRC_DIR / "buat_dataset.py"), "exec"), namespace)
        return namespace

    def test_tanpa_folder_mentah_mengembalikan_skipped(self):
        namespace = self.jalankan_modul()
        shutil.rmtree(helpers.MENTAH_DIR, ignore_errors=True)
        keluaran = io.StringIO()
        with contextlib.redirect_stdout(keluaran):
            hasil = namespace["split_all_datasets"](force=True)
        self.assertIn("Folder datasets/Mentah tidak ditemukan", keluaran.getvalue())
        self.assertEqual(hasil, {"processed": [], "skipped": ["Folder datasets/Mentah tidak ditemukan"]})
        self.assertIn("_process_kategori", namespace)

    def test_target_tidak_ada_dicatat(self):
        with contextlib.redirect_stdout(io.StringIO()):
            namespace = self.jalankan_modul()
        hasil = namespace["split_all_datasets"](target_name="tidak-ada")
        self.assertEqual(hasil["processed"], [])
        self.assertIn("tidak-ada", hasil["skipped"][0]["reason"])

    def test_target_ada_diproses(self):
        with contextlib.redirect_stdout(io.StringIO()):
            namespace = self.jalankan_modul()
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1", "b2"])])
        namespace["BASE_DIR"] = helpers.SESSION_ROOT
        with contextlib.redirect_stdout(io.StringIO()):
            hasil = namespace["split_all_datasets"](target_name="Kapsul")
        self.assertEqual(hasil["processed"], [{"name": "Kapsul", "count": 2}])

    def test_semua_dataset_diproses_tanpa_target(self):
        with contextlib.redirect_stdout(io.StringIO()):
            namespace = self.jalankan_modul()
        helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])
        helpers.buat_dataset("Sobek", [("Sobek", ["s1"])])
        namespace["BASE_DIR"] = helpers.SESSION_ROOT
        with contextlib.redirect_stdout(io.StringIO()):
            hasil = namespace["split_all_datasets"]()
        self.assertEqual(sorted(item["name"] for item in hasil["processed"]), ["Kapsul", "Sobek"])


class TestCollectAugmentPairs(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_mengumpulkan_pasangan_dan_melewati_salinan_augmentasi(self):
        helpers.buat_dataset(
            "Kapsul",
            [("Bocor", ["b1", "b2"]), ("normal", ["n1"])],
            root_images=["root1"],
        )
        (helpers.MENTAH_DIR / "Kapsul" / "Bocor" / "images" / "b1_aug_1.jpg").write_bytes(helpers.JPEG_BYTES)

        pairs = augment._collect_augment_pairs(helpers.MENTAH_DIR / "Kapsul")
        stems = sorted(p[0].stem for p in pairs)
        self.assertEqual(stems, ["b1", "b2", "n1", "root1"])
        self.assertTrue(all(len(p) == 4 for p in pairs))

        normal = next(p for p in pairs if p[0].stem == "n1")
        self.assertIsNone(normal[1], "folder normal tidak punya label")

    def test_tanpa_direktori_images(self):
        folder = helpers.MENTAH_DIR / "TanpaGambar"
        folder.mkdir(parents=True)
        self.assertEqual(augment._collect_augment_pairs(folder), [])


class TestZipImporterHelpers(unittest.TestCase):
    def test_extract_name_pairs(self):
        self.assertEqual(zip_importer._extract_name_pairs(["Bocor", " Sobek "]), [(0, "Bocor"), (1, "Sobek")])
        self.assertEqual(zip_importer._extract_name_pairs({0: "Bocor"}), [(0, "Bocor")])
        self.assertEqual(zip_importer._extract_name_pairs("bukan list"), [])

    def test_parse_kelas_dari_yaml_dan_txt(self):
        yaml_text = "names: [Bocor, 'Asimetris']\n"
        self.assertEqual(zip_importer._parse_yaml_classes(yaml_text), {0: "Bocor", 1: "Asimetris"})
        self.assertEqual(zip_importer._parse_yaml_classes("bocor: ["), {})

        self.assertEqual(zip_importer._parse_txt_classes("Bocor\n\nSobek\n"), {0: "Bocor", 2: "Sobek"})

    def test_nama_kelas_tidak_aman_dibuang(self):
        self.assertEqual(zip_importer._parse_yaml_classes("names: ['../evil', Bocor]\n"), {1: "Bocor"})

    def buat_zip(self, isi: dict[str, str]):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            for nama, data in isi.items():
                zf.writestr(nama, data)
        return zipfile.ZipFile(io.BytesIO(buffer.getvalue()))

    def test_resolve_classes_map_prioritas_yaml(self):
        zf = self.buat_zip(
            {
                "data.yaml": "names: [Bocor]\n",
                "classes.txt": "Sobek\n",
                "labels/a.txt": "0 0.5 0.5 0.2 0.2\n",
            }
        )
        self.assertEqual(zip_importer._resolve_classes_map(zf, zf.namelist(), "auto"), {0: "Bocor"})

    def test_resolve_classes_map_fallback_classes_txt(self):
        zf = self.buat_zip({"classes.txt": "Sobek\nNempel\n"})
        self.assertEqual(
            zip_importer._resolve_classes_map(zf, zf.namelist(), "Bocor"),
            {0: "Sobek", 1: "Nempel"},
        )

    def test_resolve_classes_map_default(self):
        zf = self.buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        self.assertEqual(
            zip_importer._resolve_classes_map(zf, zf.namelist(), "Bocor"), {0: "Bocor"}
        )
        self.assertEqual(
            zip_importer._resolve_classes_map(zf, zf.namelist(), "auto"), {0: "Default_Defect"}
        )

    def test_gather_zip_entries(self):
        zf = self.buat_zip(
            {
                "images/a.jpg": "x",
                "labels/a.txt": "0 0.5 0.5 0.2 0.2\n",
                "train/images/a.jpg": "x",
                "classes.txt": "Bocor\n",
                "__MACOSX/._a.jpg": "x",
                "catatan.png": "x",
            }
        )
        labels, images, duplicates = zip_importer._gather_zip_entries(zf, zf.namelist())
        self.assertEqual(sorted(labels), ["a"])
        self.assertEqual(labels["a"][1], ["0 0.5 0.5 0.2 0.2"])
        self.assertEqual(sorted(images), ["a", "catatan"])
        self.assertEqual(duplicates, 1, "a.jpg dari dua folder dihitung duplikat")

    def test_process_label_lines_remap_dan_filter(self):
        stats = {}
        grouped = zip_importer._process_label_lines(
            ["0 0.5 0.5 0.2 0.2", "1 0.1 0.1 0.1 0.1", "rusak", "2 0.1 0.2"],
            {0: "Bocor", 1: "Sobek"},
            "Bocor",
            stats,
        )
        self.assertEqual(grouped, {"Bocor": ["0 0.5 0.5 0.2 0.2"]})
        self.assertEqual(stats["boxes_skipped"], 1)

    def test_validasi_batas_zip(self):
        zf = self.buat_zip({"a.txt": "x"})
        self.assertEqual(zip_importer._validate_zip_constraints(zf), (True, ""))

    def test_write_import_entry_menolak_path_di_luar_basis(self):
        zf = self.buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        base = helpers.SESSION_ROOT / "zipbase"
        base.mkdir(parents=True, exist_ok=True)
        luar = helpers.SESSION_ROOT / "luar.txt"
        zip_importer._write_import_entry(zf, {"type": "label", "content": "0 0.5 0.5 0.2 0.2\n"}, luar, base)
        self.assertFalse(luar.exists(), "path di luar folder dataset tidak boleh ditulis")

        dalam = base / "Bocor" / "labels" / "a.txt"
        dalam.parent.mkdir(parents=True, exist_ok=True)
        zip_importer._write_import_entry(
            zf, {"type": "label", "content": "0 0.5 0.5 0.2 0.2\n"}, dalam, base
        )
        self.assertEqual(dalam.read_text(encoding="utf-8"), "0 0.5 0.5 0.2 0.2\n")


if __name__ == "__main__":
    unittest.main()
