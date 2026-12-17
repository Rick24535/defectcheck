import logging
import os
import random
import re
import shutil
from pathlib import Path

from core import (  # noqa: F401
    META_FOLDER_NAMES,
    NO_DEFECT_FOLDER,
    extract_core_stem,
    fast_link_or_copy,
    find_matching_image_stem,
    invalidate_dataset_cache,
    resolve_dataset_classes,
    sanitize_log,
)

logger = logging.getLogger(__name__)

def _scandir_dirs(path: Path) -> list[os.DirEntry]:
    with os.scandir(path) as entries:
        return [entry for entry in entries if entry.is_dir()]

BASE_DIR = Path(__file__).resolve().parent.parent


_AUG_SUFFIX_RE = re.compile(r"_aug_\d+$")
_FRAME_SUFFIX_RE = re.compile(r"[_-]frame[_-]?\d+.*$")


def source_group_key(stem: str) -> str:
    """Group key so frames of one video and augmented copies of one image stay together."""
    key = _AUG_SUFFIX_RE.sub("", stem)
    key = _FRAME_SUFFIX_RE.sub("", key)
    return key or stem


def group_aware_split(pairs: list) -> dict:
    """Split pairs (train/val/test) per source group to avoid data leakage."""
    groups: dict[str, list] = {}
    for pair in pairs:
        groups.setdefault(source_group_key(pair[0].stem), []).append(pair)

    random.seed(42)
    group_order = list(groups)
    random.shuffle(group_order)

    if len(group_order) < 3:
        # Not enough independent sources: split per image and warn.
        print(
            "[WARN] Sumber data kurang dari 3 grup; val/test dapat memuat frame dari sumber yang sama."
        )
        shuffled = list(pairs)
        random.shuffle(shuffled)
        t, v = int(len(shuffled) * 0.8), int(len(shuffled) * 0.1)
        return {
            "train": shuffled[:t],
            "val": shuffled[t : t + v],
            "test": shuffled[t + v :],
        }

    # Grup terbesar dipakai untuk train, grup terkecil untuk val/test agar proporsi mendekati 80/10/10.
    group_order.sort(key=lambda g: len(groups[g]), reverse=True)

    n_test = max(1, round(len(group_order) * 0.1))
    n_val = max(1, round(len(group_order) * 0.1))
    if n_test + n_val >= len(group_order):
        n_test = n_val = 1

    n_train = len(group_order) - n_test - n_val
    return {
        "train": [p for g in group_order[:n_train] for p in groups[g]],
        "val": [p for g in group_order[n_train : n_train + n_val] for p in groups[g]],
        "test": [p for g in group_order[n_train + n_val :] for p in groups[g]],
    }


def _process_kategori(kategori_folder, dataset_name, base_dir, summary, force):
    yolo_dir = base_dir / "YOLO" / dataset_name

    existing_partitions = False
    if yolo_dir.exists():
        with os.scandir(yolo_dir) as entries:
            existing_partitions = any(True for _ in entries)
    if existing_partitions and not force:
        print(
            f"[SKIP] Direktori partisi YOLO '{dataset_name}' sudah ada di YOLO/, "
            "tidak disentuh."
        )
        summary["skipped"].append(
            {"name": dataset_name, "reason": "YOLO folder already exists"}
        )
        return

    pairs = []
    with os.scandir(kategori_folder) as entries:
        defect_classes = [
            entry.name
            for entry in entries
            if entry.is_dir()
            and not entry.name.startswith(".")
            and entry.name.lower() not in META_FOLDER_NAMES
            and entry.name.lower() != NO_DEFECT_FOLDER
        ]

    # Class id wajib mengikuti urutan nama yang dipakai UI labeling
    # (data.yaml -> classes.txt -> subfolder), bukan urutan abjad subfolder,
    # supaya label mentah tidak tertukar kelas saat di-remap di bawah.
    class_names = {
        idx: name for idx, name in enumerate(resolve_dataset_classes(kategori_folder))
    }
    name_to_id = {name: idx for idx, name in class_names.items()}

    defect_class_to_id = {}
    next_class_id = (max(class_names) + 1) if class_names else 0
    for name in sorted(defect_classes):
        if name in name_to_id:
            defect_class_to_id[name] = name_to_id[name]
        else:
            # Subfolder yang belum terdaftar di metadata tetap ikut, tidak dibuang
            # diam-diam dan tidak memakai class id di luar jumlah kelas.
            defect_class_to_id[name] = next_class_id
            class_names[next_class_id] = name
            name_to_id[name] = next_class_id
            next_class_id += 1

    def gather_from(folder_path, defect_id=None):
        mentah_img = folder_path / "images"
        mentah_lbl = folder_path / "labels"

        if mentah_img.exists():
            img_files = [
                img
                for img in mentah_img.glob("*.*")
                if img.suffix.lower() in {
                    ".jpg",
                    ".png",
                    ".jpeg",
                    ".bmp",
                    ".webp",
                }
            ]
            lbl_files = (
                list(mentah_lbl.glob("*.txt")) if mentah_lbl.exists() else []
            )
            lbl_files_by_stem = {f.stem: f for f in lbl_files}

            # Folder 'normal' adalah baseline tanpa defek: labelnya tidak boleh ikut ke YOLO
            # agar class id di dalamnya tidak bertabrakan dengan kelas defek lain.
            no_defect = folder_path.name.lower() == NO_DEFECT_FOLDER

            img_files.sort()
            used_lbl_stems: set[str] = set()

            folder_pairs = []
            for img in img_files:
                if no_defect:
                    folder_pairs.append((img, None, None))
                    continue
                if img.stem in lbl_files_by_stem:
                    folder_pairs.append((img, lbl_files_by_stem[img.stem], defect_id))
                    used_lbl_stems.add(img.stem)
                else:
                    matched_lbl = None
                    for lbl in lbl_files:
                        # Satu berkas label tidak boleh dipakai dua gambar berbeda.
                        if lbl.stem in used_lbl_stems:
                            continue
                        if find_matching_image_stem(lbl.stem, [img.stem]) == img.stem:
                            matched_lbl = lbl
                            break
                    if matched_lbl:
                        used_lbl_stems.add(matched_lbl.stem)
                        folder_pairs.append((img, matched_lbl, defect_id))

            pairs.extend(folder_pairs)

    if (kategori_folder / "images").exists():
        gather_from(kategori_folder, defect_id=None)

    for defect_folder in [
        kategori_folder / entry.name
        for entry in _scandir_dirs(kategori_folder)
        if entry.name.lower() not in META_FOLDER_NAMES
    ]:
        c_id = defect_class_to_id.get(defect_folder.name)
        gather_from(defect_folder, defect_id=c_id)

    if not pairs:
        print(
            f"[SKIP] Dataset '{dataset_name}' dilewati: berkas citra atau label "
            "pada sumber data mentah belum lengkap."
        )
        summary["skipped"].append(
            {
                "name": dataset_name,
                "reason": "Mentah images/labels empty or missing",
            }
        )
        return

    if yolo_dir.exists() and force:
        shutil.rmtree(yolo_dir)

    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            (yolo_dir / split / sub).mkdir(parents=True, exist_ok=True)

    splits = group_aware_split(pairs)
    print(
        f"[INFO] Split per grup sumber: train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}."
    )

    for split, files in splits.items():
        for img, lbl, defect_id in files:
            # Nama sama dari folder defek berbeda tidak boleh saling menimpa.
            out_stem = img.stem
            target_img_path = yolo_dir / split / "images" / f"{out_stem}{img.suffix}"
            if target_img_path.exists():
                out_stem = f"{img.stem}__c{defect_id if defect_id is not None else 'root'}"
                target_img_path = yolo_dir / split / "images" / f"{out_stem}{img.suffix}"
            fast_link_or_copy(img, target_img_path)
            target_lbl_path = yolo_dir / split / "labels" / f"{out_stem}.txt"
            if lbl is None:
                target_lbl_path.write_text("", encoding="utf-8")
            elif defect_id is not None:
                try:
                    lines = lbl.read_text(encoding="utf-8").splitlines()
                    remapped = []
                    for l in lines:
                        parts = l.strip().split()
                        if len(parts) >= 5:
                            remapped.append(f"{defect_id} {' '.join(parts[1:])}")
                    target_lbl_path.write_text("\n".join(remapped) + ("\n" if remapped else ""), encoding="utf-8")
                except Exception as exc:
                    logger.warning(f"Label {lbl.name} disalin apa adanya: {sanitize_log(exc)}")
                    shutil.copy2(lbl, target_lbl_path)
            else:
                shutil.copy2(lbl, target_lbl_path)

    if not class_names:
        class_names[0] = dataset_name

    # 'path' sengaja tidak ditulis: Ultralytics memakai folder data.yaml sebagai root,
    # sehingga dataset tetap valid walau folder proyek dipindah/di-rename.
    yaml_content = "train: train/images\nval: val/images\ntest: test/images\n\nnames:\n"
    yaml_content += (
        "\n".join([f"  {cid}: {cname}" for cid, cname in sorted(class_names.items(), key=lambda x: int(x[0]))])
        + "\n"
    )
    (yolo_dir / "data.yaml").write_text(yaml_content, encoding="utf-8")

    print(
        f"[INFO] Dataset '{dataset_name}' ({len(pairs)} sampel) berhasil dikonversi "
        f"dan dipartisi ke YOLO/{dataset_name}."
    )
    summary["processed"].append({"name": dataset_name, "count": len(pairs)})


def split_all_datasets(force: bool = False, target_name: str | None = None) -> dict:
    base_dir = BASE_DIR / "datasets"
    mentah_dir = base_dir / "Mentah"

    summary = {"processed": [], "skipped": []}

    if not mentah_dir.exists():
        print("[ERROR] Folder datasets/Mentah tidak ditemukan.")
        summary["skipped"].append("Folder datasets/Mentah tidak ditemukan")
        return summary

    if target_name:
        target_folder = mentah_dir / target_name
        if target_folder.exists() and target_folder.is_dir():
            _process_kategori(target_folder, target_name, base_dir, summary, force)
        else:
            summary["skipped"].append(
                {"name": target_name, "reason": f"Folder {target_name} tidak ditemukan di datasets/Mentah"}
            )
    else:
        for prod_name in [entry.name for entry in _scandir_dirs(mentah_dir)]:
            _process_kategori(mentah_dir / prod_name, prod_name, base_dir, summary, force)

    invalidate_dataset_cache()
    return summary


if __name__ == "__main__":
    split_all_datasets(force=True)
