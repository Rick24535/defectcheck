"""Test jalur Python murni labeling.py + route auto-predict (single & batch).

Model YOLO selalu palsu (`helpers.hasil_prediksi`); tidak ada bobot .pt/ONNX yang dimuat dan
tidak ada inferensi asli. Cache gambar di-reset tiap test agar tidak bocor antar kasus.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers
import core
import labeling

ASIMETRIS_BOX = (0.5, 0.5, 0.2, 0.2)


class ModelPalsu:
    """Model dengan `predict` yang mencatat panggilan; bisa gagal pada panggilan tertentu."""

    def __init__(self, hasil=None, gagal_pada=(), error=None):
        self.hasil = hasil
        self.gagal_pada = set(gagal_pada)
        self.error = error or RuntimeError("inferensi gagal")
        self.panggilan = []

    def predict(self, sumber, **kwargs):
        self.panggilan.append((sumber, kwargs))
        if len(self.panggilan) in self.gagal_pada:
            raise self.error
        if callable(self.hasil):
            return self.hasil(sumber)
        return self.hasil


class Basis(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        labeling._IMAGES_CACHE.clear()
        self.client = helpers.get_client()
        self.prod = helpers.buat_dataset(
            "Kapsul",
            [("Asimetris", ["a1", "a2"]), ("normal", ["n1"])],
            classes=["Asimetris", "Bocor"],
        )
        # a1 berlabel, a2 belum -> kandidat hanya_unlabeled = a2.
        (self.prod / "Asimetris" / "labels" / "a2.txt").unlink()
        self.addCleanup(labeling._IMAGES_CACHE.clear)

    def post(self, url, payload):
        resp = self.client.post(url, json=payload)
        return resp, resp.get_json()

    def pakai_model(self, model, ext=".pt", device="cpu", half=False, cuda=False):
        self._patch = mock.patch.multiple(
            core,
            LOADED_YOLO_MODEL=model,
            CURRENT_MODEL_NAME="uji.pt",
            LOADED_MODEL_EXT=ext,
            ACTIVE_DEVICE=device,
            ACTIVE_HALF_PRECISION=half,
        )
        self._patch.start()
        self.addCleanup(self._patch.stop)
        p1 = mock.patch.object(core, "ensure_model_loaded")
        p1.start()
        self.addCleanup(p1.stop)
        p2 = mock.patch.object(core, "is_cuda_available", return_value=cuda)
        p2.start()
        self.addCleanup(p2.stop)
        p3 = mock.patch.object(core, "torch", None)
        p3.start()
        self.addCleanup(p3.stop)

    # ------------------------------------------------------------------ scan

class TestScanPython(Basis):
    def test_scan_kecil_dan_isi_label(self):
        daftar = labeling._scan_images_fallback(
            self.prod / "Asimetris" / "images",
            self.prod / "Asimetris" / "labels",
            "Kapsul",
            "Asimetris",
        )
        self.assertEqual([i["filename"] for i in daftar], ["a1.jpg", "a2.jpg"])
        self.assertEqual(
            daftar[0]["url"], "/api/labeling/image/Kapsul/Asimetris/a1.jpg"
        )
        self.assertTrue(daftar[0]["has_label"])
        self.assertEqual(daftar[0]["box_count"], 1)
        self.assertFalse(daftar[1]["has_label"])

    def test_scan_root_tanpa_subfolder_dan_ekstensi_asing(self):
        helpers.tambah_gambar(self.prod, ["akar"])
        (self.prod / "images" / "catatan.txt").write_text("x", encoding="utf-8")
        daftar = labeling._scan_images_fallback(
            self.prod / "images", self.prod / "labels", "Kapsul", ""
        )
        self.assertEqual([i["filename"] for i in daftar], ["akar.jpg"])
        self.assertEqual(daftar[0]["url"], "/api/labeling/image/Kapsul/akar.jpg")

    def test_scan_banyak_gambar_memakai_pool_thread(self):
        for i in range(70):
            helpers.tambah_gambar(self.prod / "Asimetris", [f"b{i:02d}"], box=None)
        daftar = labeling._scan_images_fallback(
            self.prod / "Asimetris" / "images",
            self.prod / "Asimetris" / "labels",
            "Kapsul",
            "Asimetris",
        )
        self.assertEqual(len(daftar), 72)
        self.assertTrue(any(i["stem"].startswith("b") and not i["has_label"] for i in daftar))

    def test_scan_folder_hilang_dan_kosong(self):
        kosong = self.prod / "Kosong"
        self.assertEqual(
            labeling._scan_images_fallback(kosong / "images", kosong / "labels", "Kapsul", "Kosong"),
            [],
        )
        (kosong / "images").mkdir(parents=True)
        self.assertEqual(
            labeling._scan_images_fallback(kosong / "images", kosong / "labels", "Kapsul", "Kosong"),
            [],
        )

    def test_label_info_galat_io_dianggap_ada(self):
        with mock.patch("builtins.open", side_effect=OSError("izin ditolak")):
            self.assertEqual(
                labeling._label_info(self.prod / "Asimetris" / "labels", "a1"), (True, 0)
            )

    def test_cache_gambar_dipakai_dan_diisi_ulang(self):
        img_dir = self.prod / "Asimetris" / "images"
        lbl_dir = self.prod / "Asimetris" / "labels"
        hasil = [{"filename": "a1.jpg"}]
        with mock.patch.object(labeling.rust_accel, "scan_labeling_images", return_value=hasil) as scan:
            pertama = labeling._list_images_cached(img_dir, lbl_dir, "Kapsul", "Asimetris")
            kedua = labeling._list_images_cached(img_dir, lbl_dir, "Kapsul", "Asimetris")
        self.assertEqual(pertama, hasil)
        self.assertEqual(kedua, hasil)
        self.assertEqual(scan.call_count, 1, "panggilan kedua harus kena cache")

    def test_cache_none_jatuh_ke_python_dan_penuh_dibersihkan(self):
        img_dir = self.prod / "Asimetris" / "images"
        lbl_dir = self.prod / "Asimetris" / "labels"
        with mock.patch.object(labeling.rust_accel, "scan_labeling_images", return_value=None):
            with mock.patch.object(labeling, "_IMAGES_CACHE_MAX", 0):
                daftar = labeling._list_images_cached(img_dir, lbl_dir, "Kapsul", "Asimetris")
                lagi = labeling._list_images_cached(img_dir, lbl_dir, "Kapsul", "Asimetris")
        self.assertEqual([i["filename"] for i in daftar], ["a1.jpg", "a2.jpg"])
        self.assertEqual(daftar, lagi)
        self.assertLessEqual(len(labeling._IMAGES_CACHE), 1)

    def test_subfolder_tidak_aman(self):
        self.assertIsNone(labeling._resolve_target_folder(helpers.MENTAH_DIR, "Kapsul", ".."))


class TestHitungKelas(Basis):
    def test_hitung_box_per_kelas_abai_baris_rusak(self):
        lbl = self.prod / "Asimetris" / "labels"
        (lbl / "rusak.txt").write_text(
            "0 0.1 0.1 0.2 0.2\nbukan_angka 0.1 0.1 0.2 0.2\n0.1 0.2\n", encoding="utf-8"
        )
        (lbl / "kosong.txt").write_text("", encoding="utf-8")
        self.assertEqual(labeling._count_boxes_per_class_in_dir(lbl), {0: 2})

    def test_folder_label_hilang_dan_kosong(self):
        self.assertEqual(
            labeling._count_boxes_per_class_in_dir(self.prod / "TanpaLabels"), {}
        )
        kosong = self.prod / "Kosong" / "labels"
        kosong.mkdir(parents=True)
        self.assertEqual(labeling._count_boxes_per_class_in_dir(kosong), {})

    def test_hitung_semua_kelas_produk(self):
        helpers.tambah_gambar(self.prod, ["akar"])
        (self.prod / "labels" / "akar.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        self.assertEqual(labeling._count_boxes_per_class(self.prod), {0: 2, 1: 1})

    def test_scandir_produk_gagal(self):
        with mock.patch.object(labeling.os, "scandir", side_effect=OSError("ditolak")):
            self.assertEqual(labeling._count_boxes_per_class(self.prod), {})

    def test_baca_teks_gagal_dianggap_kosong(self):
        self.assertEqual(labeling._read_text_file(str(self.prod / "hilang.txt")), "")


class TestPemetaanKotak(unittest.TestCase):
    def panggil(self, names, kotak, classes, fallback=0):
        return labeling._extract_predicted_boxes(
            helpers.hasil_prediksi(names, kotak), classes, fallback_cls_id=fallback
        )

    def test_nama_list_bukan_dict(self):
        hasil = self.panggil(["Bocor"], [(0, 0.9, ASIMETRIS_BOX)], ["Bocor"])
        self.assertEqual(hasil[0]["class_id"], 0)
        self.assertEqual(hasil[0]["pred_label"], "Bocor")
        self.assertAlmostEqual(hasil[0]["conf"], 0.9)

    def test_id_di_luar_daftar_nama_jadi_kosong(self):
        hasil = self.panggil(["Bocor"], [(5, 0.9, ASIMETRIS_BOX)], ["Bocor", "Asimetris"], fallback=1)
        self.assertEqual(hasil[0]["pred_label"], "")
        self.assertEqual(hasil[0]["class_id"], 1)

    def test_nama_tumpang_tindih_tapi_tidak_cocok_dilewati(self):
        hasil = self.panggil(
            {0: "Asimetris", 1: "Lain"},
            [(1, 0.8, ASIMETRIS_BOX)],
            ["Bocor", "Asimetris"],
        )
        self.assertEqual(hasil[0]["class_id"], 0, "pakai safe_fallback")
        self.assertEqual(hasil[0]["pred_label"], "Lain")

    def test_kotak_nol_dilewati_dan_tanpa_kelas_kosong(self):
        self.assertEqual(self.panggil({"0": "Bocor"}, [(0, 0.9, (0.5, 0.5, 0.0, 0.2))], ["Bocor"]), [])
        self.assertEqual(self.panggil({"0": "Bocor"}, [(0, 0.9, ASIMETRIS_BOX)], []), [])
        self.assertEqual(labeling._extract_predicted_boxes([], ["Bocor"]), [])


class TestAutoPredictTunggal(Basis):
    URL = "/api/labeling/auto-predict"

    def payload(self, filename="a2.jpg", **tambahan):
        data = {"dataset": "Kapsul", "subfolder": "Asimetris", "filename": filename}
        data.update(tambahan)
        return data

    def test_sukses_mengembalikan_box(self):
        model = ModelPalsu(helpers.hasil_prediksi({0: "Asimetris"}, [(0, 0.9, ASIMETRIS_BOX)]))
        self.pakai_model(model)
        resp, data = self.post(self.URL, self.payload())
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(data["success"])
        self.assertEqual(len(data["boxes"]), 1)
        self.assertEqual(data["boxes"][0]["class_id"], 0)
        self.assertEqual(data["model"], "uji.pt")
        self.assertIn("Auto-predict", data["message"])
        self.assertTrue(
            os.path.samefile(
                model.panggilan[0][0], self.prod / "Asimetris" / "images" / "a2.jpg"
            )
        )

    def test_cuda_half_mengirim_quantize(self):
        model = ModelPalsu(helpers.hasil_prediksi({0: "Asimetris"}, [(0, 0.9, ASIMETRIS_BOX)]))
        self.pakai_model(model, ext=".pt", device="cuda:0", half=True, cuda=True)
        resp, _ = self.post(self.URL, self.payload())
        self.assertEqual(resp.status_code, 200)
        kwargs = model.panggilan[0][1]
        self.assertEqual(kwargs["quantize"], 16)
        self.assertEqual(kwargs["device"], 0)

    def test_tanpa_model_ditolak(self):
        self.pakai_model(None)
        resp, data = self.post(self.URL, self.payload())
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Belum ada model YOLO", data["message"])

    def test_inferensi_galat_500(self):
        model = ModelPalsu(gagal_pada={1})
        self.pakai_model(model)
        with self.assertLogs("labeling", level="ERROR") as log:
            resp, data = self.post(self.URL, self.payload())
        self.assertEqual(resp.status_code, 500)
        self.assertIn("Gagal menjalankan auto-predict", data["message"])
        self.assertIn("Auto-predict error", log.output[0])

    def test_gambar_hilang_404(self):
        model = ModelPalsu(helpers.hasil_prediksi({}, []))
        self.pakai_model(model)
        resp, _ = self.post(self.URL, self.payload(filename="hilang.jpg"))
        self.assertEqual(resp.status_code, 404)

    def test_filename_tidak_aman_400(self):
        model = ModelPalsu(helpers.hasil_prediksi({}, []))
        self.pakai_model(model)
        resp, _ = self.post(self.URL, self.payload(filename="../app.py"))
        self.assertEqual(resp.status_code, 400)


class TestAutoPredictBatch(Basis):
    URL = "/api/labeling/auto-predict-batch"

    def payload(self, **tambahan):
        data = {"dataset": "Kapsul", "subfolder": "Asimetris"}
        data.update(tambahan)
        return data

    def test_sukses_menulis_label_dan_invalidasi(self):
        model = ModelPalsu(helpers.hasil_prediksi({0: "Asimetris"}, [(0, 0.9, ASIMETRIS_BOX)]))
        self.pakai_model(model, ext=".onnx")
        with mock.patch.object(core, "invalidate_dataset_cache") as invalidasi:
            resp, data = self.post(self.URL, self.payload())
        self.assertEqual(resp.status_code, 200)
        self.assertEqual((data["processed"], data["labeled_files"], data["total_boxes"]), (1, 1, 1))
        self.assertEqual(
            (self.prod / "Asimetris" / "labels" / "a2.txt").read_text(encoding="utf-8"),
            "0 0.500000 0.500000 0.200000 0.200000\n",
        )
        self.assertTrue(invalidasi.called)

    def test_tanpa_kandidat_tidak_memuat_model(self):
        helpers.tambah_gambar(self.prod / "Asimetris", ["a2"])
        resp, data = self.post(self.URL, self.payload())
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["processed"], 0)
        self.assertEqual(data["message"], "Tidak ada gambar yang perlu dilabel otomatis.")

    def test_tanpa_model_ditolak(self):
        self.pakai_model(None)
        resp, data = self.post(self.URL, self.payload(only_unlabeled=False))
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Belum ada model YOLO", data["message"])

    def test_galat_total_500(self):
        model = ModelPalsu(gagal_pada={1})
        self.pakai_model(model, ext=".onnx")
        with self.assertLogs("labeling", level="ERROR") as log:
            resp, data = self.post(self.URL, self.payload())
        self.assertEqual(resp.status_code, 500)
        self.assertIn("Gagal menjalankan batch auto-predict", data["message"])
        self.assertIn("Batch auto-predict error", log.output[0])

    def test_chunk_batch_gagal_dipecah_per_gambar(self):
        (self.prod / "Asimetris" / "labels" / "a1.txt").unlink()
        model = ModelPalsu(helpers.hasil_prediksi({0: "Asimetris"}, [(0, 0.9, ASIMETRIS_BOX)]))
        model.gagal_pada = {1}
        self.pakai_model(model, ext=".pt")
        resp, data = self.post(self.URL, self.payload())
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["labeled_files"], 2)
        self.assertEqual(len(model.panggilan), 3, "1 batch gagal + 2 gambar satu per satu")
        self.assertIsInstance(model.panggilan[0][0], list)

    def test_merge_smart_mempertahankan_box_lama(self):
        model = ModelPalsu(helpers.hasil_prediksi({0: "Asimetris"}, [(0, 0.9, (0.1, 0.1, 0.1, 0.1))]))
        self.pakai_model(model, ext=".onnx")
        resp, data = self.post(self.URL, self.payload(only_unlabeled=False, merge_mode="smart"))
        self.assertEqual(resp.status_code, 200)
        a1 = (self.prod / "Asimetris" / "labels" / "a1.txt").read_text(encoding="utf-8")
        self.assertEqual(len(a1.strip().splitlines()), 2, "box lama + box baru tanpa IoU")

    def test_merge_replace_menimpa_box_lama(self):
        model = ModelPalsu(helpers.hasil_prediksi({0: "Asimetris"}, [(0, 0.9, ASIMETRIS_BOX)]))
        self.pakai_model(model, ext=".onnx")
        resp, data = self.post(self.URL, self.payload(only_unlabeled=False, merge_mode="replace"))
        self.assertEqual(resp.status_code, 200)
        a1 = (self.prod / "Asimetris" / "labels" / "a1.txt").read_text(encoding="utf-8")
        self.assertEqual(len(a1.strip().splitlines()), 1)

    def test_prediksi_kosong_tidak_menulis_label(self):
        model = ModelPalsu(helpers.hasil_prediksi({0: "Asimetris"}, []))
        self.pakai_model(model, ext=".onnx")
        resp, data = self.post(self.URL, self.payload())
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["labeled_files"], 0)
        self.assertFalse((self.prod / "Asimetris" / "labels" / "a2.txt").exists())


class TestPenyiapanModel(Basis):
    def test_tanpa_getter_mengembalikan_kosong(self):
        self.assertEqual(labeling._prepare_labeling_model(None), (None, ""))

    def test_model_diminta_tersedia_dan_berbeda(self):
        model = ModelPalsu()
        with mock.patch.object(
            core, "get_available_models", return_value=[{"name": "lain.pt"}]
        ):
            with mock.patch.object(core, "load_yolo_model") as muat:
                hasil = labeling._prepare_labeling_model(
                    lambda: (model, "lain.pt"), "lain.pt"
                )
        self.assertEqual(hasil, (model, "lain.pt"))
        muat.assert_called_once_with("lain.pt")

    def test_model_diminta_tidak_tersedia_pakai_default(self):
        model = ModelPalsu()
        with mock.patch.object(core, "get_available_models", return_value=[]):
            with mock.patch.object(core, "ensure_model_loaded") as siapkan:
                hasil = labeling._prepare_labeling_model(lambda: (model, "aktif.pt"), "hilang.pt")
        self.assertEqual(hasil, (model, "aktif.pt"))
        self.assertTrue(siapkan.called)

    def test_build_kwargs_cuda_pt_half(self):
        with mock.patch.object(core, "ACTIVE_DEVICE", "cuda:0"), mock.patch.object(
            core, "LOADED_MODEL_EXT", ".pt"
        ), mock.patch.object(core, "ACTIVE_HALF_PRECISION", True), mock.patch.object(
            core, "is_cuda_available", return_value=True
        ):
            kwargs, is_pt = labeling._build_predict_kwargs(0.4)
        self.assertTrue(is_pt)
        self.assertEqual(kwargs["quantize"], 16)
        self.assertEqual(kwargs["device"], 0)

    def test_build_kwargs_onnx_cpu(self):
        with mock.patch.object(core, "ACTIVE_DEVICE", "cpu"), mock.patch.object(
            core, "LOADED_MODEL_EXT", ".onnx"
        ):
            kwargs, is_pt = labeling._build_predict_kwargs(0.4)
        self.assertFalse(is_pt)
        self.assertNotIn("quantize", kwargs)
        self.assertEqual(kwargs["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
