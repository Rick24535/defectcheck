"""Test unggahan (src/upload_routes.py): daftar kategori, daftar/hapus berkas upload,
unggah video (ekstraksi di-stub), unggah gambar batch, dan pembatalan (undo) hasil upload."""

import io
import sys
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

import helpers
import upload_routes

JPEG_ASLI = None


def jpeg_asli() -> bytes:
    """JPEG valid dari cv2 supaya jalur normalisasi `save_normalized_image` benar-benar jalan."""
    global JPEG_ASLI
    if JPEG_ASLI is None:
        gambar = np.zeros((40, 60, 3), dtype=np.uint8)
        gambar[:, :, 1] = 200
        ok, buffer = cv2.imencode(".jpg", gambar)
        assert ok
        JPEG_ASLI = buffer.tobytes()
    return JPEG_ASLI


class BasisUpload(unittest.TestCase):
    def setUp(self):
        helpers.reset_tree()
        self.client = helpers.get_client()
        self.prod = helpers.buat_dataset("Kapsul", [("Bocor", ["b1"])])

    def post(self, url, data):
        return self.client.post(url, data=data, content_type="multipart/form-data")


class TestKategori(BasisUpload):
    def test_daftar_kategori(self):
        helpers.buat_dataset("Strip", [("Sobek", ["s1"])])
        self.assertEqual(self.client.get("/api/categories").get_json()["categories"], ["Kapsul", "Strip"])

    def test_tanpa_folder_mentah(self):
        import shutil

        shutil.rmtree(helpers.MENTAH_DIR)
        self.assertEqual(self.client.get("/api/categories").get_json(), {"categories": []})

    def test_daftar_defect(self):
        data = self.client.get("/api/defect-categories?kategori=Kapsul").get_json()
        self.assertEqual(data["categories"], ["Bocor"])

    def test_defect_tidak_valid_atau_hilang(self):
        for url in ["/api/defect-categories", "/api/defect-categories?kategori=..", "/api/defect-categories?kategori=Hilang"]:
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).get_json(), {"categories": []})


class TestDaftarUpload(BasisUpload):
    def test_hanya_berkas_video(self):
        helpers.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        (helpers.UPLOAD_DIR / "inspeksi.mp4").write_bytes(b"x" * 1024 * 1024)
        (helpers.UPLOAD_DIR / "catatan.txt").write_text("x", encoding="utf-8")
        data = self.client.get("/uploads/list").get_json()
        self.assertEqual([f["filename"] for f in data["uploads"]], ["inspeksi.mp4"])
        self.assertEqual(data["uploads"][0]["size_mb"], 1.0)

    def test_folder_upload_belum_ada(self):
        import shutil

        shutil.rmtree(helpers.UPLOAD_DIR, ignore_errors=True)
        self.assertEqual(self.client.get("/uploads/list").get_json()["uploads"], [])

    def test_hapus_berkas(self):
        target = helpers.UPLOAD_DIR / "hapus.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
        resp = self.client.delete("/uploads/hapus.mp4")
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(target.exists())

    def test_hapus_nama_tidak_valid_dan_hilang(self):
        self.assertEqual(self.client.delete("/uploads/bad*name.mp4").status_code, 400)
        self.assertEqual(self.client.delete("/uploads/hilang.mp4").status_code, 404)


class TestUploadVideo(BasisUpload):
    @staticmethod
    def berkas_video():
        """BytesIO baru setiap request: stream multipart menutup berkas setelah dipakai."""
        return {"video_file": (io.BytesIO(b"video"), "inspeksi.mp4")}

    def kirim(self, **lebih):
        data = {"kategori": "Kapsul", "kategori_defect": "Bocor", "frame_count": "10"}
        data.update(self.berkas_video())
        data.update(lebih)
        return self.post("/upload", data)

    def test_validasi_frame_count(self):
        for nilai, pesan in [("0", "antara 1 dan 500"), ("501", "antara 1 dan 500"), ("abc", "berupa angka")]:
            with self.subTest(nilai=nilai):
                resp = self.kirim(frame_count=nilai)
                self.assertEqual(resp.status_code, 400)
                self.assertIn(pesan, resp.get_json()["message"])

    def test_kategori_kosong_atau_tidak_aman(self):
        resp = self.kirim(kategori="")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], upload_routes.core.ERR_INVALID_CATEGORY)

        resp = self.kirim(kategori="..")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], upload_routes.core.ERR_INVALID_CATEGORY_CHARS)

    def test_berkas_tidak_ada_dan_ekstensi_salah(self):
        resp = self.post("/upload", {"kategori": "Kapsul", "kategori_defect": "Bocor"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("belum dipilih", resp.get_json()["message"])

        resp = self.post(
            "/upload",
            {"kategori": "Kapsul", "kategori_defect": "Bocor", "video_file": (io.BytesIO(b"x"), "foto.jpg")},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("tidak didukung", resp.get_json()["message"])

        resp = self.post(
            "/upload",
            {"kategori": "Kapsul", "kategori_defect": "Bocor", "video_file": (io.BytesIO(b"x"), "")},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Nama file kosong", resp.get_json()["message"])

    def test_ekstraksi_gagal(self):
        with mock.patch.object(upload_routes, "extract_video_frames", return_value=(False, [])):
            resp = self.kirim()
        self.assertEqual(resp.status_code, 500)
        self.assertIn("Gagal memproses video", resp.get_json()["message"])

    def test_ekstraksi_sukses_menyimpan_frame_dan_bisa_di_undo(self):
        frame = helpers.MENTAH_DIR / "Kapsul" / "Bocor" / "images" / "inspeksi_frame_000.jpg"
        frame.parent.mkdir(parents=True, exist_ok=True)
        frame.write_bytes(helpers.JPEG_BYTES)

        with mock.patch.object(
            upload_routes, "extract_video_frames", return_value=(True, [str(frame)])
        ) as extractor:
            resp = self.kirim(frame_count="7")

        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["uploaded_files"], [str(frame)])
        self.assertIn("1 frame", data["message"])
        self.assertEqual(extractor.call_args.kwargs["total_frames_needed"], 7)
        self.assertTrue((helpers.UPLOAD_DIR / "inspeksi.mp4").exists(), "video sumber disimpan")

        undo = self.client.post("/undo-upload", json={"files": [str(frame)]})
        self.assertEqual(undo.status_code, 200)
        self.assertFalse(frame.exists())


class TestUploadGambar(BasisUpload):
    def kirim(self, files, **lebih):
        data = {"kategori": "Kapsul", "kategori_defect": "Bocor"}
        data.update(lebih)
        data["images"] = files if len(files) > 1 else files[0]
        return self.post("/upload-images", data)

    def test_validasi_kategori_dan_berkas(self):
        resp = self.post("/upload-images", {"kategori": "", "kategori_defect": "Bocor"})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], upload_routes.core.ERR_INVALID_CATEGORY)

        resp = self.post("/upload-images", {"kategori": "Kapsul", "kategori_defect": "../x"})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], upload_routes.core.ERR_INVALID_CATEGORY_CHARS)

        resp = self.post("/upload-images", {"kategori": "Kapsul", "kategori_defect": "Bocor"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Tidak ada gambar", resp.get_json()["message"])

        resp = self.kirim([(io.BytesIO(b"x"), "catatan.pdf")])
        self.assertEqual(resp.status_code, 400)
        self.assertIn("bukan format gambar", resp.get_json()["message"])

    def test_gambar_valid_dinormalisasi_dan_disenitisasi_namanya(self):
        resp = self.kirim(
            [(io.BytesIO(jpeg_asli()), "foto asli.jpeg"), (io.BytesIO(b"rusak"), "kedua.jpg")],
            kategori_defect="Bocor",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(len(data["uploaded_files"]), 2)

        tujuan = helpers.MENTAH_DIR / "Kapsul" / "Bocor" / "images"
        nama = sorted(p.name for p in tujuan.iterdir() if "foto_asli" in p.name or "kedua" in p.name)
        self.assertEqual(len(nama), 2)
        for berkas in nama:
            self.assertTrue(berkas.startswith(tuple("0123456789")))
        pertama = next(p for p in tujuan.iterdir() if "foto_asli" in p.name)
        self.assertIsNotNone(cv2.imread(str(pertama)), "gambar valid ditulis ulang sebagai JPEG")
        kedua = next(p for p in tujuan.iterdir() if "kedua" in p.name)
        self.assertEqual(kedua.read_bytes(), b"rusak", "byte tidak terbaca disimpan apa adanya")

    def test_undo_hanya_menghapus_berkas_hasil_upload(self):
        lain = helpers.MENTAH_DIR / "Kapsul" / "Bocor" / "images" / "bukan_upload.jpg"
        lain.write_bytes(helpers.JPEG_BYTES)

        resp = self.kirim([(io.BytesIO(jpeg_asli()), "baru.jpg")]).get_json()
        dibuat = resp["uploaded_files"]

        hasil = self.client.post(
            "/undo-upload", json={"files": dibuat + [str(lain), str(helpers.SESSION_ROOT / "luar.jpg")]}
        )
        self.assertEqual(hasil.status_code, 200)
        data = hasil.get_json()
        self.assertIn("1 file berhasil dibatalkan", data["message"])
        self.assertIn("2 file dilewati", data["message"])
        self.assertFalse(Path(dibuat[0]).exists())
        self.assertTrue(lain.exists(), "berkas yang bukan hasil upload sesi ini tidak boleh dihapus")

    def test_undo_payload_tidak_valid(self):
        self.assertEqual(self.client.post("/undo-upload", json={}).status_code, 400)
        self.assertEqual(self.client.post("/undo-upload", json={"files": "bukan-list"}).status_code, 400)


class TestCabangUndoDanDaftar(BasisUpload):
    def test_ingat_undo_path_gagal_resolve(self):
        with mock.patch.object(upload_routes.Path, "resolve", side_effect=OSError("path rusak")):
            upload_routes._remember_undoable([str(helpers.SESSION_ROOT / "x.jpg")])

    def test_ingat_undo_allowlist_penuh_dibuang(self):
        with mock.patch.object(upload_routes, "_UNDO_ALLOWLIST_MAX", 0):
            upload_routes._remember_undoable([str(self.prod / "Bocor" / "images" / "b1.jpg")])
        self.assertEqual(len(upload_routes._UNDO_ALLOWLIST), 0)

    def test_folder_di_uploads_dilewati(self):
        (helpers.UPLOAD_DIR / "folder.mp4").mkdir(parents=True)
        self.assertEqual(self.client.get("/uploads/list").get_json()["uploads"], [])

    def test_hapus_berkas_gagal_500(self):
        target = helpers.UPLOAD_DIR / "gagal.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
        with mock.patch.object(upload_routes.Path, "unlink", side_effect=OSError("terkunci")):
            with self.assertLogs("upload_routes", level="ERROR"):
                resp = self.client.delete("/uploads/gagal.mp4")
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan internal", resp.get_json()["message"])


class TestUploadVideoCabangLain(TestUploadVideo):
    def test_nama_setelah_sanitasi_tidak_aman(self):
        with mock.patch.object(upload_routes, "secure_filename", return_value=""):
            resp = self.kirim()
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], "Nama file tidak valid.")

    def test_tujuan_tidak_aman_400(self):
        with mock.patch.object(upload_routes.core, "get_safe_subpath", return_value=None):
            resp = self.kirim()
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], upload_routes.core.ERR_INVALID_DEST_PATH)


class TestUploadGambarCabangLain(BasisUpload):
    def kirim(self, files, **lebih):
        data = {"kategori": "Kapsul", "kategori_defect": "Bocor"}
        data.update(lebih)
        data["images"] = files[0] if len(files) == 1 else files
        return self.post("/upload-images", data)

    def test_nama_kosong_ditolak(self):
        resp = self.post(
            "/upload-images",
            {
                "kategori": "Kapsul",
                "kategori_defect": "Bocor",
                "images": (io.BytesIO(b""), ""),
            },
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Tidak ada gambar valid", resp.get_json()["message"])

    def test_tujuan_tidak_aman_400(self):
        with mock.patch.object(upload_routes.core, "get_safe_subpath", return_value=None):
            resp = self.kirim([(io.BytesIO(jpeg_asli()), "a.jpg")])
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], upload_routes.core.ERR_INVALID_DEST_PATH)

    def test_normalisasi_galat_simpan_apa_adanya(self):
        with mock.patch.object(
            upload_routes.core, "save_normalized_image", side_effect=RuntimeError("codec")
        ):
            resp = self.kirim([(io.BytesIO(jpeg_asli()), "mentah.jpg")])
        self.assertEqual(resp.status_code, 200)
        tujuan = helpers.MENTAH_DIR / "Kapsul" / "Bocor" / "images"
        berkas = next(p for p in tujuan.iterdir() if "mentah" in p.name)
        self.assertEqual(berkas.read_bytes(), jpeg_asli())


class TestUploadLabelBatch(BasisUpload):
    URL = "/training/upload-labels-batch"

    def kirim(self, files, **lebih):
        data = {"kategori": "Kapsul", "kategori_defect": "Bocor"}
        data.update(lebih)
        data["labels"] = files
        return self.post(self.URL, data)

    def test_validasi_form(self):
        resp = self.post(self.URL, {"kategori": "", "kategori_defect": "Bocor"})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], upload_routes.core.ERR_INVALID_CATEGORY)

        resp = self.post(self.URL, {"kategori": "Kapsul", "kategori_defect": ".."})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], upload_routes.core.ERR_INVALID_CATEGORY_CHARS)

        resp = self.post(self.URL, {"kategori": "Kapsul", "kategori_defect": "Bocor"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Tidak ada file label", resp.get_json()["message"])

        resp = self.kirim([(io.BytesIO(b"0 0.5 0.5 0.2 0.2"), "b1.txt"), (io.BytesIO(b"x"), "catatan.csv")])
        self.assertEqual(resp.status_code, 400)
        self.assertIn("bukan format .txt", resp.get_json()["message"])

    def test_nama_kosong_ditolak(self):
        resp = self.kirim([(io.BytesIO(b""), "")])
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Tidak ada file label valid", resp.get_json()["message"])

    def test_tujuan_tidak_aman_400(self):
        with mock.patch.object(upload_routes.core, "get_safe_subpath", return_value=None):
            resp = self.kirim([(io.BytesIO(b"0 0.1 0.1 0.2 0.2"), "b1.txt")])
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], upload_routes.core.ERR_INVALID_DEST_PATH)

    def test_simpan_label_dan_classes_abaikan_nama_kosong(self):
        def sanitasi(nama):
            return "" if nama == "tanpa-nama.txt" else nama

        with mock.patch.object(upload_routes, "secure_filename", side_effect=sanitasi):
            resp = self.kirim(
                [
                    (io.BytesIO(b"0 0.5 0.5 0.2 0.2"), "b1.txt"),
                    (io.BytesIO(b"Defek\n"), "classes.txt"),
                    (io.BytesIO(b"0 0.1 0.1 0.2 0.2"), "tanpa-nama.txt"),
                ]
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        root = helpers.MENTAH_DIR / "Kapsul" / "Bocor"
        self.assertEqual(
            sorted(Path(p).name for p in data["uploaded_files"]), ["b1.txt", "classes.txt"]
        )
        self.assertTrue(all(Path(p).is_file() for p in data["uploaded_files"]))
        self.assertEqual(len(data["uploaded_files"]), 2, "nama yang jadi kosong dilewati")
        self.assertEqual((root / "labels" / "b1.txt").read_text(encoding="utf-8"), "0 0.5 0.5 0.2 0.2")


class TestImporZip(BasisUpload):
    URL = "/training/import-yolo-zip"

    def buat_zip(self, entri=None):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for nama, isi in (entri or {"baca.txt": b"x"}).items():
                zf.writestr(nama, isi)
        buf.seek(0)
        return buf

    def kirim(self, zip_file=None, **lebih):
        data = {"kategori": "Kapsul"}
        data.update(lebih)
        data["zip_file"] = zip_file or (self.buat_zip(), "dataset.zip")
        return self.post(self.URL, data)

    def test_validasi_form(self):
        resp = self.post(self.URL, {"kategori": "", "zip_file": (self.buat_zip(), "a.zip")})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("kategori produk tidak valid", resp.get_json()["message"])

        resp = self.kirim(target_defect="../x")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("target defect tidak valid", resp.get_json()["message"])

        resp = self.post(self.URL, {"kategori": "Kapsul"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("tidak ditemukan dalam form", resp.get_json()["message"])

        resp = self.kirim((io.BytesIO(b"bukan zip"), "data.rar"))
        self.assertEqual(resp.status_code, 400)
        self.assertIn("harus berformat .zip", resp.get_json()["message"])

    def test_zip_rusak_dan_terlalu_besar(self):
        resp = self.kirim((io.BytesIO(b"bukan zip"), "data.zip"))
        self.assertEqual(resp.status_code, 400)
        self.assertIn("ZIP rusak", resp.get_json()["message"])

        with mock.patch.object(
            upload_routes, "_validate_zip_constraints", return_value=(False, "ZIP terlalu besar.")
        ):
            resp = self.kirim()
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["message"], "ZIP terlalu besar.")

    def test_tanpa_label_dan_gambar(self):
        resp = self.kirim((self.buat_zip({"catatan.md": b"x"}), "dataset.zip"))
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Tidak ditemukan file label", resp.get_json()["message"])

    def test_tanpa_operasi_cocok(self):
        with mock.patch.object(upload_routes, "_gather_zip_entries", return_value=(["a.txt"], [], 0)):
            with mock.patch.object(upload_routes, "_build_import_ops", return_value=([], [], 0)):
                resp = self.kirim()
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Tidak ada data yang cocok", resp.get_json()["message"])

    def test_konflik_prompt_dikembalikan(self):
        operasi = [{"defect": "Bocor", "image_dest": "a.jpg", "label_dest": "a.txt"}]
        with mock.patch.object(
            upload_routes, "_gather_zip_entries", return_value=(["a.txt"], ["a.jpg"], 2)
        ), mock.patch.object(
            upload_routes, "_build_import_ops", return_value=(operasi, [{"file": "a.jpg"}], 4)
        ):
            resp = self.kirim()
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["has_conflict"])
        self.assertEqual(data["duplicate_count"], 1)
        self.assertEqual(data["boxes_skipped_by_class_filter"], 4)
        self.assertEqual(data["classes_detected"], ["Bocor"])

    def test_impor_sukses_mengeksekusi_operasi(self):
        operasi = [{"defect": "Bocor", "image_dest": "a.jpg", "label_dest": "a.txt"}]
        with mock.patch.object(
            upload_routes, "_gather_zip_entries", return_value=(["a.txt"], ["a.jpg"], 1)
        ), mock.patch.object(
            upload_routes, "_build_import_ops", return_value=(operasi, [], 2)
        ), mock.patch.object(
            upload_routes, "_execute_import_operations", return_value=(1, 1, 0, 3)
        ) as eksekusi:
            resp = self.kirim(conflict_resolution="replace")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertFalse(data["has_conflict"])
        self.assertEqual(
            data["summary"],
            {
                "labels_created": 1,
                "images_created": 1,
                "duplicates_skipped": 0,
                "files_replaced": 3,
                "classes_imported": ["Bocor"],
                "boxes_skipped_by_class_filter": 2,
                "duplicate_zip_entries": 1,
            },
        )
        self.assertTrue(eksekusi.called)

    def test_galat_tak_terduga_500(self):
        with mock.patch.object(
            upload_routes, "_resolve_classes_map", side_effect=RuntimeError("data.yaml rusak")
        ):
            with self.assertLogs("upload_routes", level="ERROR"):
                resp = self.kirim()
        self.assertEqual(resp.status_code, 500)
        self.assertIn("kesalahan saat memproses file ZIP", resp.get_json()["message"])


if __name__ == "__main__":
    unittest.main()
