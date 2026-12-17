import logging
from pathlib import Path

import yaml
from werkzeug.utils import secure_filename

import core

logger = logging.getLogger(__name__)


def _extract_name_pairs(raw_names: list | dict) -> list[tuple[int, str]]:
    if isinstance(raw_names, list):
        return [(idx, str(cname).strip()) for idx, cname in enumerate(raw_names)]
    if isinstance(raw_names, dict):
        return [(int(cid), str(cname).strip()) for cid, cname in raw_names.items()]
    return []


def _parse_yaml_classes(yaml_content: str) -> dict[int, str]:
    classes_map = {}
    try:
        yaml_data = yaml.safe_load(yaml_content)
        if not isinstance(yaml_data, dict):
            return classes_map
        for cid, cname_str in _extract_name_pairs(yaml_data.get("names", [])):
            if cname_str and core.is_safe_name(cname_str):
                classes_map[cid] = cname_str
    except Exception as e:
        logger.warning(f"Gagal parse data.yaml dari zip: {core.sanitize_log(e)}")
    return classes_map


def _parse_txt_classes(txt_content: str) -> dict[int, str]:
    classes_map = {}
    for idx, line in enumerate(txt_content.splitlines()):
        cname = line.strip()
        if cname and core.is_safe_name(cname):
            classes_map[idx] = cname
    return classes_map


def _resolve_classes_map(zf, namelist: list, target_defect: str) -> dict[int, str]:
    """Build class-id-to-name map from data.yaml or classes.txt inside zip."""
    classes_filename = None
    yaml_filename = None
    for name in namelist:
        if name.startswith("__MACOSX"):
            continue
        fname = Path(name).name.lower()
        if fname == core.CLASSES_TXT:
            classes_filename = name
        elif fname in ("data.yaml", "data.yml"):
            yaml_filename = name

    classes_map = {}
    if yaml_filename:
        yaml_content = zf.read(yaml_filename).decode("utf-8", errors="ignore")
        classes_map = _parse_yaml_classes(yaml_content)

    if not classes_map and classes_filename:
        classes_content = zf.read(classes_filename).decode("utf-8", errors="ignore")
        classes_map = _parse_txt_classes(classes_content)

    if not classes_map:
        classes_map[0] = target_defect if (target_defect and target_defect != "auto") else "Default_Defect"
    return classes_map


def _gather_zip_entries(zf, namelist: list) -> tuple[dict, dict, int]:
    """Return (label_files, image_files, duplicate_entries) keyed by sanitized stem."""
    _img_exts = {".jpg", core.EXT_JPEG, ".png", ".bmp", core.EXT_WEBP}
    label_files: dict = {}
    image_files: dict = {}
    duplicate_entries = 0
    for name in namelist:
        if name.startswith("__MACOSX") or name.endswith("/"):
            continue
        p = Path(name)
        ext = p.suffix.lower()
        stem = secure_filename(p.stem)
        if not stem or not core.is_safe_name(stem):
            continue
        if ext == ".txt" and p.name.lower() != core.CLASSES_TXT:
            try:
                content = zf.read(name).decode("utf-8", errors="ignore")
                lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
                if stem in label_files:
                    # Nama sama dari folder lain (mis. train/ dan val/): jangan timpa diam-diam.
                    duplicate_entries += 1
                    continue
                label_files[stem] = (name, lines)
            except Exception as exc:
                logger.warning(f"Label {name} dilewati saat impor ZIP: {core.sanitize_log(exc)}")
        elif ext in _img_exts:
            if stem in image_files:
                duplicate_entries += 1
                continue
            image_files[stem] = (name, ext)
    return label_files, image_files, duplicate_entries


def _process_label_lines(
    lines: list, classes_map: dict[int, str], target_defect: str, stats: dict
) -> dict[str, list]:
    grouped_lines: dict[str, list] = {}
    for line in lines:
        parts = line.split()
        if not parts or not parts[0].isdigit() or len(parts) < 5:
            continue
        try:
            for coord in parts[1:]:
                float(coord)
        except ValueError:
            continue

        cid = int(parts[0])
        cname = classes_map.get(cid, f"Class_{cid}")
        if target_defect and target_defect != "auto" and cname.lower() != target_defect.lower():
            stats["boxes_skipped"] = stats.get("boxes_skipped", 0) + 1
            continue
        grouped_lines.setdefault(cname, []).append(f"0 {' '.join(parts[1:])}")
    return grouped_lines


def _find_target_stem(defect_dir: Path, stem: str) -> str:
    """Stem gambar yang cocok di folder tujuan; indeks folder dipakai ulang antar impor."""
    matcher = core.folder_stem_matcher(defect_dir / "images")
    if matcher is None:
        return stem
    matched = matcher.match(stem)
    return matched if matched else stem


def _append_label_op(
    defect_dir: Path,
    cname: str,
    target_stem: str,
    c_lines: list,
    operations: list,
    duplicate_files: list,
) -> None:
    safe_cname = secure_filename(cname)
    safe_stem = secure_filename(target_stem)
    if not safe_cname or not safe_stem:
        return
    lbl_filename = f"{safe_stem}.txt"
    lbl_dest = core.get_safe_subpath(defect_dir, "labels", lbl_filename)
    if not lbl_dest:
        return
    is_dup = lbl_dest.exists()
    if is_dup:
        duplicate_files.append(f"{safe_cname}/labels/{lbl_filename}")
    operations.append(
        {
            "type": "label",
            "defect": safe_cname,
            "filename": lbl_filename,
            "dest_path": lbl_dest,
            "content": "\n".join(c_lines) + "\n",
            "is_duplicate": is_dup,
        }
    )


def _append_image_op(
    defect_dir: Path,
    cname: str,
    stem: str,
    img_zip_name: str,
    img_ext: str,
    operations: list,
    duplicate_files: list,
) -> None:
    safe_cname = secure_filename(cname)
    safe_stem = secure_filename(stem)
    if not safe_cname or not safe_stem:
        return
    img_filename = f"{safe_stem}{img_ext}"
    img_dest = core.get_safe_subpath(defect_dir, "images", img_filename)
    if not img_dest:
        return
    img_dup = img_dest.exists()
    dup_rel = f"{safe_cname}/images/{img_filename}"
    if img_dup and dup_rel not in duplicate_files:
        duplicate_files.append(dup_rel)
    operations.append(
        {
            "type": "image",
            "defect": safe_cname,
            "filename": img_filename,
            "dest_path": img_dest,
            "zip_name": img_zip_name,
            "is_duplicate": img_dup,
        }
    )


def _build_label_and_image_ops(
    stem: str,
    lines: list,
    image_files: dict,
    base_kategori_dir: Path,
    classes_map: dict[int, str],
    target_defect: str,
    operations: list,
    duplicate_files: list,
    stats: dict,
) -> None:
    grouped_lines = _process_label_lines(lines, classes_map, target_defect, stats)

    for cname, c_lines in grouped_lines.items():
        if not core.is_safe_name(cname):
            continue
        defect_dir = core.get_safe_subpath(base_kategori_dir, cname)
        if not defect_dir:
            continue

        target_stem = _find_target_stem(defect_dir, stem)
        _append_label_op(defect_dir, cname, target_stem, c_lines, operations, duplicate_files)

        if stem in image_files:
            img_zip_name, img_ext = image_files[stem]
            _append_image_op(
                defect_dir, cname, stem, img_zip_name, img_ext, operations, duplicate_files
            )


def _build_unlabeled_image_ops(
    image_files: dict,
    label_files: dict,
    base_kategori_dir: Path,
    target_defect: str,
    operations: list,
    duplicate_files: list,
) -> None:
    if not target_defect or target_defect == "auto":
        return
    defect_dir = core.get_safe_subpath(base_kategori_dir, target_defect)
    if not defect_dir:
        return
    for stem, (img_zip_name, img_ext) in image_files.items():
        if stem not in label_files:
            _append_image_op(
                defect_dir, target_defect, stem, img_zip_name, img_ext, operations, duplicate_files
            )


def _build_import_ops(
    label_files: dict,
    image_files: dict,
    base_kategori_dir: Path,
    classes_map: dict[int, str],
    target_defect: str,
) -> tuple[list, list, int]:
    """Build list of import operations, duplicate-file paths, and skipped-box count."""
    operations: list = []
    duplicate_files: list = []
    stats: dict = {"boxes_skipped": 0}

    for stem, (_zip_name, lines) in label_files.items():
        _build_label_and_image_ops(
            stem,
            lines,
            image_files,
            base_kategori_dir,
            classes_map,
            target_defect,
            operations,
            duplicate_files,
            stats,
        )

    _build_unlabeled_image_ops(
        image_files,
        label_files,
        base_kategori_dir,
        target_defect,
        operations,
        duplicate_files,
    )

    return operations, duplicate_files, stats["boxes_skipped"]


def _validate_zip_constraints(zf) -> tuple[bool, str]:
    infolist = zf.infolist()
    if len(infolist) > 10000:
        return False, "File ZIP melebihi batas maksimum 10,000 file."
    total_uncompressed = sum(info.file_size for info in infolist)
    if total_uncompressed > 1_000_000_000:
        return False, "Ukuran dekompresi file ZIP melebihi batas 1 GB."
    return True, ""


def _write_import_entry(zf, op: dict, safe_path: Path, base_kategori_dir: Path) -> None:
    if not isinstance(safe_path, Path):
        return
    try:
        safe_path.resolve().relative_to(base_kategori_dir.resolve())
    except ValueError:
        return

    safe_name = secure_filename(safe_path.name)
    if not safe_name or safe_name != safe_path.name:
        return

    final_path = safe_path.parent / safe_name

    if op.get("type") == "label":
        final_path.write_text(op.get("content", ""), encoding="utf-8")
    elif op.get("type") == "image":
        zip_name = str(op.get("zip_name", ""))
        clean_zip_name = secure_filename(Path(zip_name).name)
        if not clean_zip_name or ".." in zip_name or zip_name.startswith(("/", "\\")):
            return
        final_path.write_bytes(zf.read(zip_name))


def _execute_single_op(
    zf,
    op: dict,
    conflict_resolution: str,
    base_kategori_dir: Path,
    counters: dict[str, int],
) -> None:
    safe_defect = secure_filename(str(op.get("defect", "")))
    safe_file = secure_filename(str(op.get("filename", "")))
    if (
        not safe_defect
        or not safe_file
        or not core.is_safe_name(safe_defect)
        or not core.is_safe_name(safe_file)
    ):
        return

    sub_folder = "labels" if op.get("type") == "label" else "images"
    safe_path = core.get_safe_subpath(
        base_kategori_dir,
        safe_defect,
        sub_folder,
        safe_file,
    )
    if safe_path is None:
        return

    is_dup = op.get("is_duplicate", False)
    if is_dup:
        if conflict_resolution == "skip":
            counters["skipped"] += 1
            return
        counters["replaced"] += 1

    safe_path.parent.mkdir(parents=True, exist_ok=True)
    _write_import_entry(zf, op, safe_path, base_kategori_dir)

    if not is_dup:
        if op.get("type") == "label":
            counters["labels"] += 1
        else:
            counters["images"] += 1


def _execute_import_operations(
    zf, operations: list, conflict_resolution: str, base_kategori_dir: Path
) -> tuple[int, int, int, int]:
    counters = {"labels": 0, "images": 0, "skipped": 0, "replaced": 0}
    for op in operations:
        _execute_single_op(zf, op, conflict_resolution, base_kategori_dir, counters)
    return counters["labels"], counters["images"], counters["skipped"], counters["replaced"]


