"""Test fitur API labeling lewat Flask test client: daftar dataset, gambar, anotasi, dan kelas."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers
import core
import labeling


_SCANDIR_ASLI = os.scandir


class ScandirPerekam:
    """Bungkus `os.scandir` asli dan catat apakah handle ditutup lewat `with` (BUG-01)."""

    def __init__(self, path):
        # Simpan referensi asli: `os.scandir` sedang di-patch saat kelas ini dipakai.
        self._entries = _SCANDIR_ASLI(path)
        self.ditutup = False

    def __enter__(self):
        return self._entries

    def __exit__(self, *exc):
        self.ditutup = True
        self._entries.close()
        return False

    def __iter__(self):
        return iter(self._entries)


class LabelingApiTest(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.client = helpers.get_client()
        self.prod = helpers.buat_dataset(
            "Kapsul",
            [("Asimetris", ["a1", "a2"]), ("normal", ["n1"])],
            classes=["Asimetris", "Bocor"],
        )
        (self.prod / "Asimetris" / "labels" / "a2.txt").unlink()

    def json_get(self, url):
        resp = self.client.get(url)
        return resp, resp.get_json()

    def json_post(self, url, payload):
        resp = self.client.post(url, json=payload)
        return resp, resp.get_json()


class TestHalamanLabeling(LabelingApiTest):
    def test_halaman_render(self):
        resp = self.client.get("/labeling")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("labeling.js", html)
        self.assertIn("data-theme", html)


class TestDaftarDataset(LabelingApiTest):
    def test_isi_daftar_dataset(self):
        resp, data = self.json_get("/api/labeling/datasets")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(data["success"])
        self.assertIn("models", data)
        self.assertIn("active_model", data)

        self.assertEqual([d["name"] for d in data["datasets"]], ["Kapsul"])
        kapsul = data["datasets"][0]
        self.assertEqual(kapsul["img_count"], 3)
        self.assertEqual(kapsul["label_count"], 2)
        self.assertEqual([s["name"] for s in kapsul["subfolders"]], ["Asimetris", "normal"])
        self.assertEqual(kapsul["classes"], ["Asimetris", "Bocor"])

    def test_folder_kosong_tidak_muncul(self):
        (helpers.MENTAH_DIR / "Kosong").mkdir(parents=True)
        _, data = self.json_get("/api/labeling/datasets")
        self.assertEqual([d["name"] for d in data["datasets"]], ["Kapsul"])


class TestDaftarGambar(LabelingApiTest):
    def test_gambar_subfolder(self):
        resp, data = self.json_get("/api/labeling/images?dataset=Kapsul&subfolder=Asimetris")
        self.assertEqual(resp.status_code, 200)
        nama = [img["filename"] for img in data["images"]]
        self.assertEqual(nama, ["a1.jpg", "a2.jpg"])
        a1 = data["images"][0]
        self.assertTrue(a1["has_label"])
        self.assertEqual(a1["box_count"], 1)
        self.assertEqual(a1["url"], "/api/labeling/image/Kapsul/Asimetris/a1.jpg")
        self.assertFalse(data["images"][1]["has_label"])
        self.assertEqual(data["classes"], ["Asimetris"])

    def test_gambar_root_dataset(self):
        _, data = self.json_get("/api/labeling/images?dataset=Kapsul")
        self.assertEqual(data["images"], [])
        self.assertEqual(data["classes"], ["Asimetris", "Bocor"])

    def test_dataset_tidak_ada_dan_traversal(self):
        self.assertEqual(self.client.get("/api/labeling/images?dataset=Hilang").status_code, 404)
        self.assertEqual(self.client.get("/api/labeling/images?dataset=..").status_code, 404)


class TestAnotasi(LabelingApiTest):
    URL = "/api/labeling/annotations"

    def url(self, filename, subfolder="Asimetris"):
        return f"{self.URL}?dataset=Kapsul&subfolder={subfolder}&filename={filename}"

    def test_get_anotasi_berlabel(self):
        resp, data = self.json_get(self.url("a1.jpg"))
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(data["has_label"])
        self.assertEqual(data["boxes"], [{"class_id": 0, "x": 0.5, "y": 0.5, "w": 0.2, "h": 0.2}])
        self.assertEqual(data["classes"], ["Asimetris"])

    def test_get_anotasi_tanpa_label(self):
        _, data = self.json_get(self.url("a2.jpg"))
        self.assertFalse(data["has_label"])
        self.assertEqual(data["boxes"], [])

    def test_parameter_tidak_valid(self):
        self.assertEqual(self.client.get(self.URL).status_code, 400)
        self.assertEqual(self.client.get(self.url("../app.py")).status_code, 400)
        self.assertEqual(self.client.get(self.url("a1.jpg", subfolder="..")).status_code, 400)

    def test_gambar_tidak_ada(self):
        self.assertEqual(self.client.get(self.url("tidak-ada.jpg")).status_code, 404)

    def test_simpan_label_menulis_file_yolo(self):
        boxes = [
            {"class_id": 0, "x": 0.5, "y": 0.5, "w": 0.25, "h": 0.125},
            {"class_id": 1, "x": 0.1234567, "y": 0.2, "w": 0.3, "h": 0.4},
        ]
        resp, data = self.json_post(
            self.URL, {"dataset": "Kapsul", "subfolder": "Asimetris", "filename": "a2.jpg", "boxes": boxes}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(data["success"])
        self.assertEqual(data["box_count"], 2)

        isi = (self.prod / "Asimetris" / "labels" / "a2.txt").read_text(encoding="utf-8")
        self.assertEqual(isi, "0 0.500000 0.500000 0.250000 0.125000\n1 0.123457 0.200000 0.300000 0.400000\n")

    def test_simpan_label_lalu_daftar_dataset_segar(self):
        self.json_post(
            self.URL,
            {"dataset": "Kapsul", "subfolder": "Asimetris", "filename": "a2.jpg",
             "boxes": [{"class_id": 0, "x": 0.5, "y": 0.5, "w": 0.2, "h": 0.2}]},
        )
        _, data = self.json_get("/api/labeling/datasets")
        self.assertEqual(data["datasets"][0]["label_count"], 3, "cache invalidate setelah simpan label")

    def test_simpan_label_kosong_menghapus_isi(self):
        resp, data = self.json_post(
            self.URL, {"dataset": "Kapsul", "subfolder": "Asimetris", "filename": "a1.jpg", "boxes": []}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["box_count"], 0)
        self.assertEqual((self.prod / "Asimetris" / "labels" / "a1.txt").read_text(encoding="utf-8"), "")

    def test_tolak_koordinat_di_luar_rentang(self):
        box = {"class_id": 0, "x": 1.5, "y": 0.5, "w": 0.2, "h": 0.2}
        resp, data = self.json_post(
            self.URL, {"dataset": "Kapsul", "subfolder": "Asimetris", "filename": "a1.jpg", "boxes": [box]}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertFalse(data["success"])

    def test_tolak_box_tanpa_kunci_dan_format_salah(self):
        for payload in (
            {"boxes": [{"class_id": 0, "x": 0.5}]},
            {"boxes": [{"class_id": 0, "x": 0.5, "y": 0.5, "w": 0, "h": 0.2}]},
            {"boxes": "bukan list"},
        ):
            resp, _ = self.json_post(
                self.URL, {"dataset": "Kapsul", "subfolder": "Asimetris", "filename": "a1.jpg", **payload}
            )
            self.assertEqual(resp.status_code, 400, payload)

    def test_hapus_label(self):
        resp = self.client.delete(
            self.URL, json={"dataset": "Kapsul", "subfolder": "Asimetris", "filename": "a1.jpg"}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.get_json()["success"])
        self.assertFalse((self.prod / "Asimetris" / "labels" / "a1.txt").exists())
        self.assertEqual(
            self.client.delete(
                self.URL, json={"dataset": "Kapsul", "subfolder": "Asimetris", "filename": "a1.jpg"}
            ).status_code,
            200,
        )


class TestDaftarKelas(LabelingApiTest):
    URL = "/api/labeling/classes"

    def test_simpan_kelas_subfolder(self):
        resp, data = self.json_post(self.URL, {"dataset": "Kapsul", "subfolder": "Asimetris", "classes": ["Bocor", "Sobek"]})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["classes"], ["Bocor", "Sobek"])
        isi = (self.prod / "Asimetris" / "classes.txt").read_text(encoding="utf-8")
        self.assertEqual(isi, "Bocor\nSobek\n")

    def test_simpan_kelas_root_memperbarui_data_yaml(self):
        resp, data = self.json_post(self.URL, {"dataset": "Kapsul", "classes": ["Satu", "Dua", "Tiga"]})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["classes"], ["Satu", "Dua", "Tiga"])
        self.assertEqual(helpers.core.resolve_dataset_classes(self.prod), ["Satu", "Dua", "Tiga"])

    def test_simpan_kelas_menyegarkan_daftar_dataset(self):
        _, data = self.json_get("/api/labeling/datasets")
        self.assertEqual(data["datasets"][0]["classes"], ["Asimetris", "Bocor"])

        resp, _ = self.json_post(self.URL, {"dataset": "Kapsul", "classes": ["Satu", "Dua"]})
        self.assertEqual(resp.status_code, 200)

        _, data = self.json_get("/api/labeling/datasets")
        self.assertEqual(data["datasets"][0]["classes"], ["Satu", "Dua"])

    def test_tolak_kelas_kosong_dan_dataset_tidak_ada(self):
        self.assertEqual(self.json_post(self.URL, {"dataset": "Kapsul", "classes": []})[0].status_code, 400)
        self.assertEqual(self.json_post(self.URL, {"dataset": "..", "classes": ["A"]})[0].status_code, 400)
        self.assertEqual(self.json_post(self.URL, {"dataset": "Hilang", "classes": ["A"]})[0].status_code, 404)

    def test_mengurangi_kelas_butuh_force(self):
        (self.prod / "Asimetris" / "labels" / "a2.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        resp, data = self.json_post(
            self.URL,
            {"dataset": "Kapsul", "subfolder": "Asimetris", "classes": ["Kelas Baru"]},
        )
        self.assertEqual(resp.status_code, 409, "class id 1 masih dipakai label a2")
        self.assertEqual(data["invalid_class_ids"], [1])
        self.assertEqual(data["affected_boxes"], 1)

        resp, _ = self.json_post(
            self.URL,
            {"dataset": "Kapsul", "subfolder": "Asimetris", "classes": ["Kelas Baru"], "force": True},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            (self.prod / "Asimetris" / "classes.txt").read_text(encoding="utf-8"), "Kelas Baru\n"
        )


class TestBytesGambar(LabelingApiTest):
    def test_kirim_gambar(self):
        resp = self.client.get("/api/labeling/image/Kapsul/Asimetris/a1.jpg")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["Content-Type"], "image/jpeg")
        self.assertEqual(resp.get_data(), helpers.JPEG_BYTES)

    def test_gambar_tidak_ada_dan_traversal(self):
        self.assertEqual(self.client.get("/api/labeling/image/Kapsul/Asimetris/hilang.jpg").status_code, 404)
        self.assertEqual(self.client.get("/api/labeling/image/Kapsul/Asimetris/..%2F..%2Fapp.py").status_code, 404)


class TestAutoPredictFolderNormal(LabelingApiTest):
    def test_normal_ditolak_di_batch(self):
        resp, data = self.json_post(
            "/api/labeling/auto-predict-batch",
            {"dataset": "Kapsul", "subfolder": "normal"},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertFalse(data["success"])

    def test_normal_tanpa_box_di_predict_tunggal(self):
        resp, data = self.json_post(
            "/api/labeling/auto-predict",
            {"dataset": "Kapsul", "subfolder": "normal", "filename": "n1.jpg"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["boxes"], [])
        self.assertIn("baseline", data["message"].lower())

    def test_only_unlabeled_abaikan_label_beda_kapitalisasi(self):
        (self.prod / "Asimetris" / "labels" / "A2.TXT").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )

        resp, data = self.json_post(
            "/api/labeling/auto-predict-batch",
            {"dataset": "Kapsul", "subfolder": "Asimetris", "only_unlabeled": True},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["processed"], 0)
        self.assertEqual(data["labeled_files"], 0)

    def test_handle_scandir_ditutup_setelah_pindai(self):
        # BUG-01: scandir tanpa `with` menahan handle direktori Windows sampai GC.
        perekam = []

        def scandir_palsu(path):
            pembungkus = ScandirPerekam(path)
            perekam.append(pembungkus)
            return pembungkus

        model = mock.Mock()
        model.predict.return_value = helpers.hasil_prediksi([], [])
        with mock.patch.multiple(
            core,
            LOADED_YOLO_MODEL=model,
            CURRENT_MODEL_NAME="uji.pt",
            LOADED_MODEL_EXT=".pt",
            ACTIVE_DEVICE="cpu",
            ACTIVE_HALF_PRECISION=False,
        ), mock.patch.object(core, "ensure_model_loaded"), mock.patch.object(
            core, "torch", None
        ), mock.patch.object(labeling.os, "scandir", side_effect=scandir_palsu):
            resp, _ = self.json_post(
                "/api/labeling/auto-predict-batch",
                {"dataset": "Kapsul", "subfolder": "Asimetris", "only_unlabeled": True},
            )

        self.assertEqual(resp.status_code, 200)
        self.assertGreaterEqual(len(perekam), 2)
        self.assertTrue(all(p.ditutup for p in perekam), "semua handle scandir harus ditutup")

    def test_dataset_tidak_valid(self):
        resp, _ = self.json_post("/api/labeling/auto-predict-batch", {"dataset": "..", "subfolder": ""})
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
