"""Test logika labeling: hitungan berkas, parsing label, IoU, mapping kelas prediksi, dan cache."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers
import labeling


class TestCountFolder(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_hitung_gambar_dan_label(self):
        folder = helpers.SESSION_ROOT / "hitung" / "Asimetris"
        helpers.tambah_gambar(folder, ["a", "b"])
        (folder / "images" / "catatan.txt").write_text("x", encoding="utf-8")
        (folder / "labels" / "a.png").write_text("x", encoding="utf-8")
        self.assertEqual(labeling._count_folder(folder), (2, 2))

    def test_folder_kosong(self):
        folder = helpers.SESSION_ROOT / "kosong"
        folder.mkdir(parents=True, exist_ok=True)
        self.assertEqual(labeling._count_folder(folder), (0, 0))


class TestReadYoloBoxes(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_baca_label_valid_dan_abaikan_baris_rusak(self):
        lbl = helpers.LABEL_CONTOH if hasattr(helpers, "LABEL_CONTOH") else helpers.SESSION_ROOT / "a.txt"
        lbl.write_text(
            "0 0.5 0.5 0.2 0.3\n"
            "\n"
            "1 0.1 0.2\n"
            "dua 0.1 0.2 0.3 0.4\n"
            "2 0.25 0.75 0.5 0.5\n",
            encoding="utf-8",
        )
        boxes = labeling._read_yolo_boxes(lbl)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0], {"class_id": 0, "x": 0.5, "y": 0.5, "w": 0.2, "h": 0.3})
        self.assertEqual(boxes[1]["class_id"], 2)

    def test_file_tidak_ada(self):
        self.assertEqual(labeling._read_yolo_boxes(helpers.SESSION_ROOT / "nope.txt"), [])


class TestComputeIou(unittest.TestCase):
    def test_kotak_identik(self):
        kotak = {"x": 0.5, "y": 0.5, "w": 0.2, "h": 0.2}
        self.assertAlmostEqual(labeling._compute_iou(kotak, dict(kotak)), 1.0)

    def test_tidak_bersinggungan(self):
        a = {"x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}
        b = {"x": 0.8, "y": 0.8, "w": 0.1, "h": 0.1}
        self.assertEqual(labeling._compute_iou(a, b), 0.0)

    def test_separuh_tumpang_tindih(self):
        a = {"x": 0.25, "y": 0.5, "w": 0.5, "h": 0.5}
        b = {"x": 0.5, "y": 0.5, "w": 0.5, "h": 0.5}
        self.assertAlmostEqual(labeling._compute_iou(a, b), 1.0 / 3.0, places=6)

    def test_kotak_nol(self):
        self.assertEqual(labeling._compute_iou({"x": 0, "y": 0, "w": 0, "h": 0}, {"x": 0, "y": 0, "w": 0, "h": 0}), 0.0)


class TestParseParams(unittest.TestCase):
    def test_conf_default_dan_clamp(self):
        self.assertEqual(labeling._parse_conf({}), 0.25)
        self.assertEqual(labeling._parse_conf({"conf": 0.0}), 0.05)
        self.assertEqual(labeling._parse_conf({"conf": 5}), 0.95)
        self.assertEqual(labeling._parse_conf({"conf": "0.5"}), 0.5)
        self.assertEqual(labeling._parse_conf({"conf": "abc"}), 0.25)

    def test_active_class_id(self):
        self.assertEqual(labeling._parse_active_class_id({}), 0)
        self.assertEqual(labeling._parse_active_class_id({"active_class_id": 3}), 3)
        self.assertEqual(labeling._parse_active_class_id({"active_class_id": -2}), 0)
        self.assertEqual(labeling._parse_active_class_id({"active_class_id": "x"}), 0)


class TestResolveFolders(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()

    def test_dataset_dan_subfolder_valid(self):
        helpers.buat_dataset("Kapsul", [("Asimetris", ["a1"])])
        hasil = labeling._resolve_request_folders(helpers.MENTAH_DIR, "Kapsul", "Asimetris")
        self.assertIsNotNone(hasil)
        prod, target = hasil
        self.assertEqual(prod.name, "Kapsul")
        self.assertEqual(target.name, "Asimetris")

    def test_traversal_ditolak(self):
        self.assertIsNone(labeling._resolve_request_folders(helpers.MENTAH_DIR, "..", ""))
        self.assertIsNone(labeling._resolve_request_folders(helpers.MENTAH_DIR, "Kapsul", ".."))


class TestScanLabelingDatasets(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        labeling._SCAN_CACHE.update(version=-1, ts=0.0, datasets=None)
        labeling._SCAN_CACHE_TTL = 15.0

    def test_daftar_dataset_isi_dan_urut(self):
        helpers.buat_dataset(
            "Kapsul",
            [("Asimetris", ["a1", "a2"]), ("Bocor", ["b1"])],
            root_images=["r1"],
            classes=["Asimetris", "Bocor"],
        )
        helpers.buat_dataset("Strip", [("Sobek", ["s1"])], classes=["Sobek"])
        (helpers.MENTAH_DIR / "Kosong").mkdir(parents=True)

        datasets = labeling._scan_labeling_datasets(helpers.MENTAH_DIR)
        self.assertEqual([d["name"] for d in datasets], ["Kapsul", "Strip"], "folder kosong dilewati")

        kapsul = datasets[0]
        self.assertEqual(kapsul["img_count"], 4)
        self.assertEqual(kapsul["label_count"], 4)
        self.assertEqual([s["name"] for s in kapsul["subfolders"]], ["", "Asimetris", "Bocor"])
        self.assertEqual(kapsul["subfolders"][0]["label"], "(Root)")
        self.assertEqual(kapsul["classes"], ["Asimetris", "Bocor"])

    def test_cache_dipakai_lalu_segar_setelah_invalidasi(self):
        helpers.buat_dataset("Kapsul", [("Asimetris", ["a1"])])
        pertama = labeling._scan_labeling_datasets(helpers.MENTAH_DIR)

        helpers.buat_dataset("Strip", [("Bocor", ["b1"])])
        self.assertIs(labeling._scan_labeling_datasets(helpers.MENTAH_DIR), pertama, "memakai cache")

        labeling.core.invalidate_dataset_cache()
        segar = labeling._scan_labeling_datasets(helpers.MENTAH_DIR)
        self.assertEqual([d["name"] for d in segar], ["Kapsul", "Strip"])

    def test_ttl_habis_memindai_ulang(self):
        helpers.buat_dataset("Kapsul", [("Asimetris", ["a1"])])
        labeling._scan_labeling_datasets(helpers.MENTAH_DIR)
        helpers.buat_dataset("Strip", [("Bocor", ["b1"])])
        labeling._SCAN_CACHE_TTL = 0.0
        self.assertEqual(len(labeling._scan_labeling_datasets(helpers.MENTAH_DIR)), 2)

    def test_folder_mentah_tidak_ada(self):
        self.assertEqual(labeling._scan_labeling_datasets(helpers.SESSION_ROOT / "tidak-ada"), [])


class TestExtractPredictedBoxes(unittest.TestCase):
    def test_mapping_berdasarkan_nama_kelas(self):
        hasil = helpers.hasil_prediksi({0: "Bocor", 1: "Asimetris"}, [(1, 0.9, (0.5, 0.5, 0.2, 0.2))])
        boxes = labeling._extract_predicted_boxes(hasil, ["Asimetris", "Bocor"])
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["class_id"], 0, "Asimetris ada di indeks 0 pada daftar target")
        self.assertEqual(boxes[0]["pred_label"], "Asimetris")
        self.assertEqual(boxes[0]["conf"], 0.9)

    def test_nama_tidak_cocok_pakai_class_id_model(self):
        hasil = helpers.hasil_prediksi({0: "defect_a", 1: "defect_b"}, [(1, 0.8, (0.4, 0.4, 0.1, 0.1))])
        boxes = labeling._extract_predicted_boxes(hasil, ["Bocor", "Sobek"])
        self.assertEqual(boxes[0]["class_id"], 1)

    def test_kelas_tunggal_pakai_fallback(self):
        hasil = helpers.hasil_prediksi({0: "defect_a"}, [(0, 0.7, (0.5, 0.5, 0.2, 0.2))])
        boxes = labeling._extract_predicted_boxes(hasil, ["Normal"], fallback_cls_id=0)
        self.assertEqual(boxes[0]["class_id"], 0)

    def test_koordinat_di_clamp_dan_kotak_nol_dibuang(self):
        hasil = helpers.hasil_prediksi(
            {0: "Bocor"},
            [(0, 0.5, (1.4, -0.3, 0.2, 0.2)), (0, 0.5, (0.5, 0.5, 0.0, 0.2))],
        )
        boxes = labeling._extract_predicted_boxes(hasil, ["Bocor"])
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["x"], 1.0)
        self.assertEqual(boxes[0]["y"], 0.0)

    def test_hasil_kosong(self):
        self.assertEqual(labeling._extract_predicted_boxes(None, ["Bocor"]), [])
        self.assertEqual(labeling._extract_predicted_boxes(helpers.hasil_prediksi({}, []), ["Bocor"]), [])
        self.assertEqual(labeling._extract_predicted_boxes(helpers.hasil_prediksi({0: "Bocor"}, []), []), [])


if __name__ == "__main__":
    unittest.main()
