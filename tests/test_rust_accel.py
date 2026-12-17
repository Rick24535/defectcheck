"""Test jembatan ctypes `src/rust_accel.py`, terutama jalur fallback bila DLL Rust tidak siap.

DLL asli boleh ada di mesin ini, jadi setiap test memasang `_LIB` palsu dan memulihkannya kembali.
"""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers  # noqa: F401  (menyiapkan path src/ dan direktori sesi)
import rust_accel


class BasisLibPalsu(unittest.TestCase):
    def setUp(self):
        self.lib_asli = rust_accel._LIB
        self.rust_asli = rust_accel.RUST_AVAILABLE
        self.addCleanup(self.pulihkan)

    def pulihkan(self):
        rust_accel._LIB = self.lib_asli
        rust_accel.RUST_AVAILABLE = self.rust_asli

    def pasang_lib(self, lib, tersedia=True):
        rust_accel._LIB = lib
        rust_accel.RUST_AVAILABLE = tersedia


class TestLoadNativeLib(BasisLibPalsu):
    def test_dll_tidak_ada_langsung_kembali(self):
        self.pasang_lib(None, tersedia=False)
        with mock.patch.object(rust_accel, "_DEFAULT_DLL_PATH", helpers.SESSION_ROOT / "tidak-ada.dll"):
            rust_accel._load_native_lib()
        self.assertIsNone(rust_accel._LIB)
        self.assertFalse(rust_accel.RUST_AVAILABLE)

    def test_dll_rusak_memicu_fallback_python(self):
        self.pasang_lib(mock.MagicMock(), tersedia=True)
        berkas = helpers.SESSION_ROOT / "rusak.dll"
        berkas.write_bytes(b"bukan dll")
        with mock.patch.object(rust_accel, "_DEFAULT_DLL_PATH", berkas):
            with mock.patch.object(rust_accel.ctypes, "CDLL", side_effect=OSError("bukan dll")):
                with self.assertLogs("rust_accel", level="WARNING") as log:
                    rust_accel._load_native_lib()
        self.assertIsNone(rust_accel._LIB)
        self.assertFalse(rust_accel.RUST_AVAILABLE)
        self.assertIn("Gagal memuat defectcheck_rs.dll", log.output[0])


class TestConsumeJsonPtr(BasisLibPalsu):
    def test_pointer_kosong_atau_lib_tidak_ada(self):
        self.pasang_lib(None, tersedia=False)
        self.assertIsNone(rust_accel._consume_json_ptr(None))
        self.assertIsNone(rust_accel._consume_json_ptr(0))
        self.pasang_lib(mock.MagicMock())
        self.assertIsNone(rust_accel._consume_json_ptr(None))

    def test_pointer_null_mengembalikan_none_dan_membebaskan_memori(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        with mock.patch.object(rust_accel.ctypes, "c_char_p", return_value=mock.Mock(value=None)):
            self.assertIsNone(rust_accel._consume_json_ptr(1234))
        lib.dc_free_string.assert_called_once()

    def test_json_valid_dibaca_dan_dibebaskan(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        mentah = mock.Mock(value=json.dumps({"a": 1}).encode("utf-8"))
        with mock.patch.object(rust_accel.ctypes, "c_char_p", return_value=mentah):
            self.assertEqual(rust_accel._consume_json_ptr(99), {"a": 1})
        lib.dc_free_string.assert_called_once()


class TestScanDatasetFolder(BasisLibPalsu):
    def test_tanpa_dll_mengembalikan_none(self):
        self.pasang_lib(None, tersedia=False)
        self.assertIsNone(rust_accel.scan_dataset_folder(Path("x")))

    def test_hasil_dict_dikonversi_ke_tuple(self):
        lib = mock.MagicMock()
        lib.dc_scan_dataset_folder.return_value = 5
        self.pasang_lib(lib)
        data = {"img_count": "3", "lbl_count": 2, "missing": ["Bocor/a.jpg"]}
        with mock.patch.object(rust_accel, "_consume_json_ptr", return_value=data):
            hasil = rust_accel.scan_dataset_folder(Path("x"))
        self.assertEqual(hasil, (3, 2, ["Bocor/a.jpg"]))

    def test_bukan_dict_mengembalikan_none(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        with mock.patch.object(rust_accel, "_consume_json_ptr", return_value=["bukan dict"]):
            self.assertIsNone(rust_accel.scan_dataset_folder(Path("x")))

    def test_error_di_dll_memicu_fallback(self):
        lib = mock.MagicMock()
        lib.dc_scan_dataset_folder.side_effect = OSError("dll hilang")
        self.pasang_lib(lib)
        with self.assertLogs("rust_accel", level="WARNING") as log:
            self.assertIsNone(rust_accel.scan_dataset_folder(Path("x")))
        self.assertIn("Rust scan_dataset_folder fallback", log.output[0])


class TestScanAllDatasets(BasisLibPalsu):
    def test_tanpa_dll_mengembalikan_none(self):
        self.pasang_lib(None, tersedia=False)
        self.assertIsNone(rust_accel.scan_all_datasets(Path("m"), Path("y")))

    def test_dict_diteruskan_apa_adanya(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        data = {"stats": {}, "training": [{"name": "Kapsul"}]}
        with mock.patch.object(rust_accel, "_consume_json_ptr", return_value=data):
            self.assertEqual(rust_accel.scan_all_datasets(Path("m"), Path("y")), data)

    def test_bukan_dict_mengembalikan_none(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        with mock.patch.object(rust_accel, "_consume_json_ptr", return_value=None):
            self.assertIsNone(rust_accel.scan_all_datasets(Path("m"), Path("y")))

    def test_error_di_dll_memicu_fallback(self):
        lib = mock.MagicMock()
        lib.dc_scan_all_datasets.side_effect = RuntimeError("penuh")
        self.pasang_lib(lib)
        with self.assertLogs("rust_accel", level="WARNING") as log:
            self.assertIsNone(rust_accel.scan_all_datasets(Path("m"), Path("y")))
        self.assertIn("Rust scan_all_datasets fallback", log.output[0])


class TestNormalizeMentahLabels(BasisLibPalsu):
    def test_tanpa_dll_mengembalikan_none(self):
        self.pasang_lib(None, tersedia=False)
        self.assertIsNone(rust_accel.normalize_mentah_labels(Path("m")))

    def test_plan_dinormalisasi_ke_tuple(self):
        lib = mock.MagicMock()
        lib.dc_normalize_mentah_labels.return_value = 7
        self.pasang_lib(lib)
        data = {"renamed": "2", "plan": [["Bocor", "a (1).txt", "a.txt"], "bukan list"]}
        with mock.patch.object(rust_accel, "_consume_json_ptr", return_value=data):
            hasil = rust_accel.normalize_mentah_labels(Path("m"), dry_run=True)
        self.assertEqual(hasil, {"renamed": 2, "plan": [("Bocor", "a (1).txt", "a.txt")]})
        lib.dc_normalize_mentah_labels.assert_called_once_with(str(Path("m")).encode("utf-8"), 1)

    def test_dry_run_false_mengirim_flag_nol(self):
        lib = mock.MagicMock()
        lib.dc_normalize_mentah_labels.return_value = 8
        self.pasang_lib(lib)
        with mock.patch.object(rust_accel, "_consume_json_ptr", return_value={"renamed": 0}):
            self.assertEqual(rust_accel.normalize_mentah_labels(Path("m")), {"renamed": 0, "plan": []})
        lib.dc_normalize_mentah_labels.assert_called_once_with(str(Path("m")).encode("utf-8"), 0)

    def test_bukan_dict_mengembalikan_none(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        with mock.patch.object(rust_accel, "_consume_json_ptr", return_value=[]):
            self.assertIsNone(rust_accel.normalize_mentah_labels(Path("m")))

    def test_error_di_dll_memicu_fallback(self):
        lib = mock.MagicMock()
        lib.dc_normalize_mentah_labels.side_effect = OSError("dll hilang")
        self.pasang_lib(lib)
        with self.assertLogs("rust_accel", level="WARNING") as log:
            self.assertIsNone(rust_accel.normalize_mentah_labels(Path("m")))
        self.assertIn("Rust normalize_mentah_labels fallback", log.output[0])


class TestScanLabelingImages(BasisLibPalsu):
    def test_tanpa_dll_mengembalikan_none(self):
        self.pasang_lib(None, tersedia=False)
        self.assertIsNone(rust_accel.scan_labeling_images(Path("i"), Path("l"), "Kapsul"))

    def test_list_diteruskan_apa_adanya(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        data = [{"name": "a.jpg"}]
        with mock.patch.object(rust_accel, "_consume_json_ptr", return_value=data):
            self.assertEqual(rust_accel.scan_labeling_images(Path("i"), Path("l"), "Kapsul", "Bocor"), data)
        lib.dc_scan_labeling_images.assert_called_once_with(
            str(Path("i")).encode("utf-8"),
            str(Path("l")).encode("utf-8"),
            b"Kapsul",
            b"Bocor",
        )

    def test_bukan_list_mengembalikan_none(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        with mock.patch.object(rust_accel, "_consume_json_ptr", return_value={"bukan": "list"}):
            self.assertIsNone(rust_accel.scan_labeling_images(Path("i"), Path("l"), "Kapsul"))

    def test_error_di_dll_memicu_fallback(self):
        lib = mock.MagicMock()
        lib.dc_scan_labeling_images.side_effect = OSError("dll hilang")
        self.pasang_lib(lib)
        with self.assertLogs("rust_accel", level="WARNING") as log:
            self.assertIsNone(rust_accel.scan_labeling_images(Path("i"), Path("l"), "Kapsul"))
        self.assertIn("Rust scan_labeling_images fallback", log.output[0])


class TestDrawBoxesBgrInplace(BasisLibPalsu):
    def bingkai(self, shape=(8, 8, 3), dtype=np.uint8):
        return np.zeros(shape, dtype=dtype)

    def xyxy(self):
        return np.array([[1, 1, 5, 5]], dtype=np.int32)

    def test_tanpa_dll_atau_frame_none(self):
        self.pasang_lib(None, tersedia=False)
        self.assertFalse(rust_accel.draw_boxes_bgr_inplace(self.bingkai(), self.xyxy(), np.array([0], dtype=np.int32)))
        self.pasang_lib(mock.MagicMock())
        self.assertFalse(rust_accel.draw_boxes_bgr_inplace(None, self.xyxy(), np.array([0], dtype=np.int32)))

    def test_bingkai_tidak_kompatibel_ditolak(self):
        self.pasang_lib(mock.MagicMock())
        xyxy = self.xyxy()
        cls = np.array([0], dtype=np.int32)
        self.assertFalse(rust_accel.draw_boxes_bgr_inplace(self.bingkai(shape=(8, 8, 4)), xyxy, cls))
        self.assertFalse(rust_accel.draw_boxes_bgr_inplace(self.bingkai(shape=(8, 8)), xyxy, cls))
        self.assertFalse(rust_accel.draw_boxes_bgr_inplace(self.bingkai(dtype=np.float32), xyxy, cls))

    def test_tanpa_kotak_dianggap_berhasil(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        hasil = rust_accel.draw_boxes_bgr_inplace(self.bingkai(), np.zeros((0, 4), dtype=np.int32), np.zeros(0, dtype=np.int32))
        self.assertTrue(hasil)
        lib.dc_draw_boxes_bgr.assert_not_called()

    def test_kode_kembalian_dll_diteruskan(self):
        lib = mock.MagicMock()
        self.pasang_lib(lib)
        lib.dc_draw_boxes_bgr.return_value = 0
        self.assertTrue(
            rust_accel.draw_boxes_bgr_inplace(self.bingkai(), self.xyxy(), np.array([2], dtype=np.int32))
        )
        lib.dc_draw_boxes_bgr.return_value = 3
        self.assertFalse(
            rust_accel.draw_boxes_bgr_inplace(self.bingkai(), self.xyxy(), np.array([2], dtype=np.int32))
        )

    def test_error_di_dll_memicu_fallback(self):
        lib = mock.MagicMock()
        lib.dc_draw_boxes_bgr.side_effect = OSError("dll hilang")
        self.pasang_lib(lib)
        with self.assertLogs("rust_accel", level="WARNING") as log:
            self.assertFalse(
                rust_accel.draw_boxes_bgr_inplace(self.bingkai(), self.xyxy(), np.array([0], dtype=np.int32))
            )
        self.assertIn("Rust draw_boxes_bgr_inplace fallback", log.output[0])


if __name__ == "__main__":
    unittest.main()
