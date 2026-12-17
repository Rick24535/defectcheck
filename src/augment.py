import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2
import albumentations as A

import core
from core import ALLOWED_IMAGE_EXT, extract_core_stem, find_matching_image_stem  # noqa: F401

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
MENTAH_DIR = DATASETS_DIR / "Mentah"
BACKUP_DIR = DATASETS_DIR / "Backup" / "Mentah"


def backup_original_dataset(kategori_name: str) -> dict:
    """
    Backs up all original (non-augmented) images and labels of a given Kategori.
    """
    mentah_kategori = (MENTAH_DIR / kategori_name).resolve()
    if not mentah_kategori.exists():
        return {"success": False, "message": f"Kategori {kategori_name} tidak ditemukan."}

    backup_kategori = (BACKUP_DIR / kategori_name).resolve()
    backup_kategori.mkdir(parents=True, exist_ok=True)

    backed_up_files = 0
    for root, _, files in os.walk(mentah_kategori):
        rel_root = Path(root).relative_to(mentah_kategori)
        target_root = backup_kategori / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        for f in files:
            if "_aug_" not in f and not f.startswith("."):
                src_file = Path(root) / f
                dst_file = target_root / f
                if not dst_file.exists() or src_file.stat().st_mtime > dst_file.stat().st_mtime:
                    core.fast_link_or_copy(src_file, dst_file)
                    backed_up_files += 1

    return {"success": True, "backed_up_files": backed_up_files, "backup_path": str(backup_kategori)}


def revert_augmented_dataset(kategori_name: str) -> dict:
    """
    Removes all augmented files (_aug_) and restores missing originals from backup if available.
    """
    mentah_kategori = (MENTAH_DIR / kategori_name).resolve()
    if not mentah_kategori.exists():
        return {"success": False, "message": f"Kategori {kategori_name} tidak ditemukan."}

    deleted_augmented = 0
    for root, _, files in os.walk(mentah_kategori):
        for f in files:
            if "_aug_" in f:
                try:
                    (Path(root) / f).unlink()
                    deleted_augmented += 1
                except OSError as exc:
                    logger.warning(f"Gagal menghapus file augmentasi lama {f}: {core.sanitize_log(exc)}")

    backup_kategori = (BACKUP_DIR / kategori_name).resolve()
    restored_files = 0
    if backup_kategori.exists():
        for root, _, files in os.walk(backup_kategori):
            rel_root = Path(root).relative_to(backup_kategori)
            target_root = mentah_kategori / rel_root
            target_root.mkdir(parents=True, exist_ok=True)
            for f in files:
                dst_file = target_root / f
                if not dst_file.exists():
                    core.fast_link_or_copy(Path(root) / f, dst_file)
                    restored_files += 1

    return {
        "success": True,
        "deleted_augmented": deleted_augmented,
        "restored_files": restored_files,
        "message": f"Berhasil menghapus {deleted_augmented} data augmentasi dan mengembalikan ke dataset asli.",
    }


def _collect_augment_pairs(mentah_dir):
    target_folders = []
    if (mentah_dir / "images").exists() and (mentah_dir / "labels").exists():
        target_folders.append(mentah_dir)

    for defect_folder in [
        d
        for d in mentah_dir.iterdir()
        if d.is_dir() and d.name not in core.DATA_FOLDER_NAMES
    ]:
        if (defect_folder / "images").exists() and (
            (defect_folder / "labels").exists()
            or defect_folder.name.lower() == core.NO_DEFECT_FOLDER
        ):
            target_folders.append(defect_folder)

    all_pairs = []
    for folder in target_folders:
        mentah_img = folder / "images"
        mentah_lbl = folder / "labels"
        is_normal = folder.name.lower() == core.NO_DEFECT_FOLDER
        img_files = [
            img
            for img in mentah_img.glob("*.*")
            if img.suffix.lower() in ALLOWED_IMAGE_EXT
            and "_aug_" not in img.stem
        ]
        lbl_files = list(mentah_lbl.glob("*.txt")) if mentah_lbl.exists() else []
        lbl_by_stem = {f.stem: f for f in lbl_files}

        img_files.sort()
        used_lbl_stems: set[str] = set()

        pairs = []
        for img in img_files:
            if is_normal:
                pairs.append((img, None, mentah_img, mentah_lbl))
                continue
            if img.stem in lbl_by_stem:
                pairs.append((img, lbl_by_stem[img.stem], mentah_img, mentah_lbl))
                used_lbl_stems.add(img.stem)
            else:
                for lbl in lbl_files:
                    # Satu berkas label tidak boleh dipakai dua gambar berbeda.
                    if lbl.stem in used_lbl_stems:
                        continue
                    if find_matching_image_stem(lbl.stem, [img.stem]) == img.stem:
                        used_lbl_stems.add(lbl.stem)
                        pairs.append((img, lbl, mentah_img, mentah_lbl))
                        break
        all_pairs.extend(pairs)

    return all_pairs


def augment_dataset(
    kategori_name: str,
    multiplier: int,
    config: dict = None,
    progress_callback: callable = None,
) -> dict:
    """
    Augments all images in all defect subfolders of a given Kategori.
    """
    if config is None:
        config = {}

    try:
        multiplier = max(1, min(10, int(multiplier)))
    except (ValueError, TypeError):
        multiplier = 2

    summary = {
        "processed_pairs": 0,
        "augmented_generated": 0,
        "errors": [],
        "backup_status": None,
    }

    base_mentah = (BASE_DIR / "datasets" / "Mentah").resolve()
    try:
        mentah_dir = (base_mentah / kategori_name).resolve()
        mentah_dir.relative_to(base_mentah)
    except Exception as exc:
        logger.warning(f"Kategori {kategori_name} tidak valid: {core.sanitize_log(exc)}")
        summary["errors"].append(f"Kategori {kategori_name} tidak valid.")
        return summary

    if not mentah_dir.exists():
        summary["errors"].append(f"Kategori {kategori_name} tidak ditemukan.")
        return summary

    # Backup original raw dataset before augmenting
    try:
        backup_res = backup_original_dataset(kategori_name)
        summary["backup_status"] = backup_res
    except Exception as e:
        summary["backup_status"] = {"success": False, "error": str(e)}

    # Bersihkan file augmentasi lama agar hasil augmentasi ulang tidak menumpuk
    for root, _, files in os.walk(mentah_dir):
        for f in files:
            if "_aug_" in f:
                try:
                    (Path(root) / f).unlink()
                except OSError as exc:
                    logger.warning(f"Gagal menghapus file augmentasi lama {f}: {core.sanitize_log(exc)}")

    enable_flip = bool(config.get("flip", True))
    rotate_limit = float(config.get("rotate_limit", 15))
    brightness_limit = float(config.get("brightness_limit", 0.2))
    enable_noise = bool(config.get("noise", True))
    enable_clahe = bool(config.get("clahe", False))
    enable_blur = bool(config.get("blur", False))
    enable_gamma = bool(config.get("gamma", False))
    enable_cutout = bool(config.get("cutout", False))
    enable_rgb_shift = bool(config.get("rgb_shift", False))

    # Bangun pipeline per worker thread agar state RNG Albumentations tetap aman saat paralel.
    def _build_transform():
        geometric_transforms = []
        if enable_flip:
            geometric_transforms.append(A.HorizontalFlip(p=1.0))
        if rotate_limit > 0:
            geometric_transforms.append(
                A.Affine(
                    scale=(0.95, 1.05),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-rotate_limit, rotate_limit),
                    p=1.0,
                )
            )

        photometric_transforms = []
        if enable_clahe:
            photometric_transforms.append(
                A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0)
            )
        if enable_blur:
            photometric_transforms.append(A.MotionBlur(blur_limit=5, p=1.0))
        if enable_gamma:
            photometric_transforms.append(A.RandomGamma(gamma_limit=(80, 120), p=1.0))
        if enable_rgb_shift:
            photometric_transforms.append(
                A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=1.0)
            )
        if brightness_limit > 0:
            photometric_transforms.append(
                A.RandomBrightnessContrast(
                    p=1.0,
                    brightness_limit=brightness_limit,
                    contrast_limit=brightness_limit,
                )
            )
        if enable_noise:
            photometric_transforms.append(A.GaussNoise(p=1.0))
        if enable_cutout:
            try:
                photometric_transforms.append(
                    A.CoarseDropout(
                        num_holes_range=(1, 6),
                        hole_height_range=(8, 20),
                        hole_width_range=(8, 20),
                        p=1.0,
                    )
                )
            except Exception as exc:
                logger.debug(f"CoarseDropout parameter baru tidak didukung, pakai fallback: {core.sanitize_log(exc)}")
                photometric_transforms.append(
                    A.CoarseDropout(max_holes=6, max_height=20, max_width=20, p=1.0)
                )

        transforms_list = []
        if geometric_transforms:
            transforms_list.append(A.OneOf(geometric_transforms, p=1.0))
        if photometric_transforms:
            transforms_list.append(A.OneOf(photometric_transforms, p=1.0))
        if not transforms_list:
            transforms_list.append(A.HorizontalFlip(p=1.0))

        return A.Compose(
            transforms_list,
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
                min_area=10,
                min_visibility=0.1,
            ),
        )

    all_pairs = _collect_augment_pairs(mentah_dir)
    total_pairs = len(all_pairs)
    if progress_callback:
        progress_callback(0, total_pairs, "Menyiapkan...", 0)

    state_lock = threading.Lock()
    completed_count = 0
    thread_local = threading.local()

    def _get_thread_transform():
        local_transform = getattr(thread_local, "transform", None)
        if local_transform is None:
            local_transform = _build_transform()
            thread_local.transform = local_transform
        return local_transform

    def _process_pair(item):
        img_path, lbl_path, mentah_img, mentah_lbl = item
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            return
        img_bgr = core.resize_bgr_if_needed(img_bgr, max_dim=1280)
        image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        bboxes = []
        class_labels = []
        if lbl_path is not None and lbl_path.exists():
            try:
                with open(lbl_path, "r") as f:
                    lines = f.readlines()
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            xc, yc, w, h = map(float, parts[1:5])
                            xmin = max(0.0, min(1.0, xc - w / 2.0))
                            ymin = max(0.0, min(1.0, yc - h / 2.0))
                            xmax = max(0.0, min(1.0, xc + w / 2.0))
                            ymax = max(0.0, min(1.0, yc + h / 2.0))
                            w_clamped = max(1e-4, xmax - xmin)
                            h_clamped = max(1e-4, ymax - ymin)
                            xc_clamped = xmin + w_clamped / 2.0
                            yc_clamped = ymin + h_clamped / 2.0
                            bboxes.append([xc_clamped, yc_clamped, w_clamped, h_clamped])
                            class_labels.append(class_id)
            except Exception as e:
                with state_lock:
                    summary["errors"].append(f"Error reading {lbl_path.name}: {e}")
                return

        mentah_lbl.mkdir(parents=True, exist_ok=True)
        local_transform = _get_thread_transform()
        local_generated = 0
        local_errors = []

        for i in range(multiplier - 1):
            try:
                augmented = local_transform(
                    image=image, bboxes=bboxes, class_labels=class_labels
                )
                aug_image = augmented["image"]
                aug_bboxes = augmented["bboxes"]
                aug_labels = augmented["class_labels"]

                if len(aug_bboxes) == 0 and len(bboxes) > 0:
                    continue

                new_img_name = f"{img_path.stem}_aug_{i}{img_path.suffix}"
                new_img_path = mentah_img / new_img_name
                aug_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                ext_lower = img_path.suffix.lower()
                if ext_lower in (".jpg", ".jpeg"):
                    cv2.imwrite(str(new_img_path), aug_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                elif ext_lower == ".webp":
                    cv2.imwrite(str(new_img_path), aug_bgr, [int(cv2.IMWRITE_WEBP_QUALITY), 85])
                else:
                    cv2.imwrite(str(new_img_path), aug_bgr)

                # Nama label wajib mengikuti nama gambar hasil augmentasi, karena nama file
                # label asli bisa berbeda (hasil pencocokan fuzzy) sehingga pasangannya hilang.
                new_lbl_name = f"{img_path.stem}_aug_{i}.txt"
                new_lbl_path = mentah_lbl / new_lbl_name
                with open(new_lbl_path, "w") as f:
                    for bbox, cls_id in zip(aug_bboxes, aug_labels):
                        xc = min(max(bbox[0], 0.0), 1.0)
                        yc = min(max(bbox[1], 0.0), 1.0)
                        w = min(max(bbox[2], 0.0), 1.0)
                        h = min(max(bbox[3], 0.0), 1.0)
                        f.write(
                            f"{int(cls_id)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n"
                        )

                local_generated += 1
            except Exception as e:
                local_errors.append(f"Error augmenting {img_path.name}: {e}")

        with state_lock:
            summary["processed_pairs"] += 1
            summary["augmented_generated"] += local_generated
            if local_errors:
                summary["errors"].extend(local_errors)

    max_workers = min(8, max(1, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_pair, item): item[0].name for item in all_pairs}
        for future in as_completed(futures):
            img_name = futures[future]
            try:
                future.result()
            except Exception as e:
                with state_lock:
                    summary["errors"].append(f"Error augmenting {img_name}: {e}")
            with state_lock:
                completed_count += 1
                aug_total = summary["augmented_generated"]
            if progress_callback:
                progress_callback(completed_count, total_pairs, img_name, aug_total)

    core.invalidate_dataset_cache()
    return summary


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2:
        res = augment_dataset(sys.argv[1], int(sys.argv[2]))
        print(res)
    else:
        print("Usage: python augment.py <Kategori> <Multiplier>")
