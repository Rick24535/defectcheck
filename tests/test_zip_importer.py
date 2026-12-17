"""Test lanjutan impor ZIP (src/zip_importer.py): entri duplikat, path tidak aman, dan konflik nama.

Semua berkas ditulis ke direktori sesi sementara lewat `helpers.SESSION_ROOT`.
"""

import io
import shutil
import sys
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers
import zip_importer


def buat_zip(isi: dict[str, str | bytes]) -> zipfile.ZipFile:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for nama, data in isi.items():
            zf.writestr(nama, data)
    return zipfile.ZipFile(io.BytesIO(buffer.getvalue()))


class BasisZip(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.base = helpers.SESSION_ROOT / "zip_kapsul"
        shutil.rmtree(self.base, ignore_errors=True)
        self.base.mkdir(parents=True, exist_ok=True)

    def defect_dir(self, nama: str = "Bocor") -> Path:
        folder = self.base / nama
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        return folder


class TestParsingKelas(BasisZip):
    def test_yaml_bukan_dict_diabaikan(self):
        self.assertEqual(zip_importer._parse_yaml_classes("cuma teks biasa"), {})

    def test_yaml_valid_dipakai(self):
        self.assertEqual(
            zip_importer._parse_yaml_classes("names: {0: Bocor, 1: Sobek}\n"),
            {0: "Bocor", 1: "Sobek"},
        )

    def test_resolve_lewati_folder_macosx(self):
        zf = buat_zip({"__MACOSX/classes.txt": "Salah\n", "classes.txt": "Bocor\n"})
        self.assertEqual(
            zip_importer._resolve_classes_map(zf, zf.namelist(), "auto"), {0: "Bocor"}
        )

    def test_resolve_pakai_yaml_sebelum_classes_txt(self):
        zf = buat_zip({"data.yml": "names: [Sobek]\n", "classes.txt": "Bocor\n"})
        self.assertEqual(
            zip_importer._resolve_classes_map(zf, zf.namelist(), "auto"), {0: "Sobek"}
        )


class TestGatherEntries(BasisZip):
    def test_stem_tidak_aman_dilewati(self):
        zf = buat_zip({"images/###.jpg": "x", "labels/.txt": "x"})
        label_files, image_files, duplikat = zip_importer._gather_zip_entries(zf, zf.namelist())
        self.assertEqual(label_files, {})
        self.assertEqual(image_files, {})
        self.assertEqual(duplikat, 0)

    def test_label_dengan_nama_sama_dihitung_duplikat(self):
        zf = buat_zip({"train/a.txt": "0 0.5 0.5 0.2 0.2\n", "val/a.txt": "0 0.1 0.1 0.1 0.1\n"})
        label_files, _, duplikat = zip_importer._gather_zip_entries(zf, zf.namelist())
        self.assertEqual(duplikat, 1)
        self.assertEqual(label_files["a"][0], "train/a.txt")

    def test_label_gagal_dibaca_dilewati(self):
        zf = buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        with mock.patch.object(zf, "read", side_effect=RuntimeError("zip rusak")):
            with self.assertLogs("zip_importer", level="WARNING") as log:
                label_files, _, _ = zip_importer._gather_zip_entries(zf, zf.namelist())
        self.assertEqual(label_files, {})
        self.assertIn("dilewati saat impor ZIP", log.output[0])


class TestProcessLabelLines(BasisZip):
    def test_koordinat_bukan_angka_dilewati(self):
        stats = {}
        hasil = zip_importer._process_label_lines(
            ["0 a b c d", "0 0.1 0.1 0.1 0.1"], {0: "Bocor"}, "Bocor", stats
        )
        self.assertEqual(hasil, {"Bocor": ["0 0.1 0.1 0.1 0.1"]})
        self.assertNotIn("boxes_skipped", stats)

    def test_kelas_tidak_dikenal_memakai_nama_default(self):
        stats = {}
        hasil = zip_importer._process_label_lines(["7 0.1 0.1 0.1 0.1"], {}, "auto", stats)
        self.assertEqual(hasil, {"Class_7": ["0 0.1 0.1 0.1 0.1"]})


class TestAppendOps(BasisZip):
    def test_find_target_stem_tanpa_folder(self):
        self.assertEqual(zip_importer._find_target_stem(self.base / "tidak-ada", "a"), "a")

    def test_label_nama_kosong_dilewati(self):
        operations: list = []
        duplikat: list = []
        zip_importer._append_label_op(self.defect_dir(), "///", "///", ["0 0.5 0.5 0.2 0.2"], operations, duplikat)
        self.assertEqual(operations, [])
        self.assertEqual(duplikat, [])

    def test_label_tanpa_path_aman_dilewati(self):
        operations: list = []
        with mock.patch.object(zip_importer.core, "get_safe_subpath", return_value=None):
            zip_importer._append_label_op(self.defect_dir(), "Bocor", "a", ["0 0.5 0.5 0.2 0.2"], operations, [])
        self.assertEqual(operations, [])

    def test_label_dan_gambar_duplikat_dicatat(self):
        folder = self.defect_dir()
        (folder / "labels" / "a.txt").write_text("lama\n", encoding="utf-8")
        (folder / "images" / "a.jpg").write_bytes(helpers.JPEG_BYTES)
        operations: list = []
        duplikat: list = []
        zip_importer._append_label_op(folder, "Bocor", "a", ["0 0.5 0.5 0.2 0.2"], operations, duplikat)
        zip_importer._append_image_op(folder, "Bocor", "a", "images/a.jpg", ".jpg", operations, duplikat)
        self.assertEqual(duplikat, ["Bocor/labels/a.txt", "Bocor/images/a.jpg"])
        self.assertTrue(all(op["is_duplicate"] for op in operations))
        self.assertEqual(operations[1]["zip_name"], "images/a.jpg")
        self.assertEqual(operations[0]["content"], "0 0.5 0.5 0.2 0.2\n")

    def test_gambar_nama_kosong_dilewati(self):
        operations: list = []
        zip_importer._append_image_op(self.defect_dir(), "///", "///", "a.jpg", ".jpg", operations, [])
        self.assertEqual(operations, [])

    def test_gambar_tanpa_path_aman_dilewati(self):
        operations: list = []
        with mock.patch.object(zip_importer.core, "get_safe_subpath", return_value=None):
            zip_importer._append_image_op(self.defect_dir(), "Bocor", "a", "a.jpg", ".jpg", operations, [])
        self.assertEqual(operations, [])


class TestBuildImportOps(BasisZip):
    def test_label_dengan_gambar_menghasilkan_dua_operasi(self):
        operations, duplikat, dilewati = zip_importer._build_import_ops(
            {"a": ("labels/a.txt", ["0 0.5 0.5 0.2 0.2"])},
            {"a": ("images/a.jpg", ".jpg")},
            self.base,
            {0: "Bocor"},
            "auto",
        )
        self.assertEqual([op["type"] for op in operations], ["label", "image"])
        self.assertEqual(duplikat, [])
        self.assertEqual(dilewati, 0)

    def test_gambar_tanpa_label_masuk_ke_target(self):
        operations, _, _ = zip_importer._build_import_ops(
            {}, {"b": ("images/b.jpg", ".jpg")}, self.base, {0: "Bocor"}, "Bocor"
        )
        self.assertEqual(len(operations), 1)
        self.assertEqual(operations[0]["defect"], "Bocor")
        self.assertEqual(operations[0]["type"], "image")

    def test_target_auto_tidak_menyalin_gambar_tanpa_label(self):
        operations, _, _ = zip_importer._build_import_ops(
            {}, {"b": ("images/b.jpg", ".jpg")}, self.base, {0: "Bocor"}, "auto"
        )
        self.assertEqual(operations, [])

    def test_kelas_tidak_aman_dilewati(self):
        operations, _, _ = zip_importer._build_import_ops(
            {"a": ("labels/a.txt", ["0 0.5 0.5 0.2 0.2"])}, {}, self.base, {0: "../evil"}, "auto"
        )
        self.assertEqual(operations, [])

    def test_defect_dir_tidak_aman_dilewati(self):
        with mock.patch.object(zip_importer.core, "get_safe_subpath", return_value=None):
            operations, _, _ = zip_importer._build_import_ops(
                {"a": ("labels/a.txt", ["0 0.5 0.5 0.2 0.2"])}, {}, self.base, {0: "Bocor"}, "auto"
            )
        self.assertEqual(operations, [])


class TestValidateConstraints(BasisZip):
    def test_batas_jumlah_berkas(self):
        zf = buat_zip({"a.txt": "x"})
        # Objek ringan, bukan 10.001 mock.Mock: test ini hanya butuh len(infolist) > 10.000.
        palsu = [types.SimpleNamespace(file_size=1)] * 10001
        with mock.patch.object(zf, "infolist", return_value=palsu):
            ok, pesan = zip_importer._validate_zip_constraints(zf)
        self.assertFalse(ok)
        self.assertIn("10,000 file", pesan)

    def test_batas_ukuran_dekompresi(self):
        zf = buat_zip({"a.txt": "x"})
        palsu = [mock.Mock(file_size=1_500_000_000)]
        with mock.patch.object(zf, "infolist", return_value=palsu):
            ok, pesan = zip_importer._validate_zip_constraints(zf)
        self.assertFalse(ok)
        self.assertIn("melebihi batas 1 GB", pesan)


class TestWriteImportEntry(BasisZip):
    def test_path_bukan_pathlib_dilewati(self):
        zf = buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        zip_importer._write_import_entry(zf, {"type": "label", "content": "x"}, str(self.base / "a.txt"), self.base)
        self.assertFalse((self.base / "a.txt").exists())

    def test_nama_berkas_tidak_aman_dilewati(self):
        zf = buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        target = self.base / "a b.txt"
        zip_importer._write_import_entry(zf, {"type": "label", "content": "x"}, target, self.base)
        self.assertFalse(target.exists())

    def test_gambar_ditulis_dari_zip(self):
        zf = buat_zip({"images/a.jpg": helpers.JPEG_BYTES})
        target = self.base / "a.jpg"
        zip_importer._write_import_entry(zf, {"type": "image", "zip_name": "images/a.jpg"}, target, self.base)
        self.assertEqual(target.read_bytes(), helpers.JPEG_BYTES)

    def test_zip_name_berbahaya_ditolak(self):
        zf = buat_zip({"images/a.jpg": helpers.JPEG_BYTES})
        target = self.base / "a.jpg"
        zip_importer._write_import_entry(zf, {"type": "image", "zip_name": "../evil.jpg"}, target, self.base)
        self.assertFalse(target.exists())

    def test_tipe_tidak_dikenal_tidak_menulis(self):
        zf = buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        target = self.base / "a.txt"
        zip_importer._write_import_entry(zf, {"type": "lain"}, target, self.base)
        self.assertFalse(target.exists())


class TestExecuteSingleOp(BasisZip):
    def test_nama_defect_tidak_aman_ditolak(self):
        zf = buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        counters = {"labels": 0, "images": 0, "skipped": 0, "replaced": 0}
        zip_importer._execute_single_op(
            zf, {"type": "label", "defect": "///", "filename": "a.txt"}, "replace", self.base, counters
        )
        self.assertEqual(sum(counters.values()), 0)

    def test_path_tidak_aman_ditolak(self):
        zf = buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        counters = {"labels": 0, "images": 0, "skipped": 0, "replaced": 0}
        with mock.patch.object(zip_importer.core, "get_safe_subpath", return_value=None):
            zip_importer._execute_single_op(
                zf, {"type": "label", "defect": "Bocor", "filename": "a.txt"}, "replace", self.base, counters
            )
        self.assertEqual(sum(counters.values()), 0)

    def test_konflik_skip_tidak_menimpa(self):
        folder = self.defect_dir()
        target = folder / "labels" / "a.txt"
        target.write_text("lama\n", encoding="utf-8")
        zf = buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        counters = {"labels": 0, "images": 0, "skipped": 0, "replaced": 0}
        zip_importer._execute_single_op(
            zf,
            {"type": "label", "defect": "Bocor", "filename": "a.txt", "content": "baru\n", "is_duplicate": True},
            "skip",
            self.base,
            counters,
        )
        self.assertEqual(counters["skipped"], 1)
        self.assertEqual(target.read_text(encoding="utf-8"), "lama\n")

    def test_konflik_replace_menimpa(self):
        folder = self.defect_dir()
        target = folder / "labels" / "a.txt"
        target.write_text("lama\n", encoding="utf-8")
        zf = buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n"})
        counters = {"labels": 0, "images": 0, "skipped": 0, "replaced": 0}
        zip_importer._execute_single_op(
            zf,
            {"type": "label", "defect": "Bocor", "filename": "a.txt", "content": "baru\n", "is_duplicate": True},
            "replace",
            self.base,
            counters,
        )
        self.assertEqual(counters["replaced"], 1)
        self.assertEqual(target.read_text(encoding="utf-8"), "baru\n")

    def test_gambar_baru_dihitung(self):
        zf = buat_zip({"images/a.jpg": helpers.JPEG_BYTES})
        counters = {"labels": 0, "images": 0, "skipped": 0, "replaced": 0}
        zip_importer._execute_single_op(
            zf,
            {"type": "image", "defect": "Bocor", "filename": "a.jpg", "zip_name": "images/a.jpg"},
            "replace",
            self.base,
            counters,
        )
        self.assertEqual(counters["images"], 1)
        self.assertEqual((self.base / "Bocor" / "images" / "a.jpg").read_bytes(), helpers.JPEG_BYTES)

    def test_execute_import_operations_meringkas_counter(self):
        zf = buat_zip({"labels/a.txt": "0 0.5 0.5 0.2 0.2\n", "images/b.jpg": helpers.JPEG_BYTES})
        operations = [
            {"type": "label", "defect": "Bocor", "filename": "a.txt", "content": "0 0.5 0.5 0.2 0.2\n"},
            {"type": "image", "defect": "Bocor", "filename": "b.jpg", "zip_name": "images/b.jpg"},
        ]
        hasil = zip_importer._execute_import_operations(zf, operations, "replace", self.base)
        self.assertEqual(hasil, (1, 1, 0, 0))


if __name__ == "__main__":
    unittest.main()
