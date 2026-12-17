use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::fs;
use std::io::{BufRead, BufReader};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::slice;

const ALLOWED_IMAGE_EXT: [&str; 5] = ["jpg", "jpeg", "png", "bmp", "webp"];
const DATA_FOLDER_NAMES: [&str; 2] = ["images", "labels"];
const NO_DEFECT_FOLDER: &str = "normal";
const BOX_PALETTE_BGR: [[u8; 3]; 6] = [
    [56, 56, 255],
    [56, 200, 56],
    [255, 160, 40],
    [0, 210, 255],
    [220, 70, 220],
    [255, 100, 100],
];

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    CStr::from_ptr(ptr).to_str().ok()
}

fn to_cstring_ptr(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn dc_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

fn json_escape(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn is_allowed_image_name(name: &str) -> bool {
    match name.rsplit_once('.') {
        Some((_, ext)) => ALLOWED_IMAGE_EXT
            .iter()
            .any(|allowed| ext.eq_ignore_ascii_case(allowed)),
        None => false,
    }
}

fn stem_of(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => name,
    }
}

fn extract_core_stem(stem: &str) -> String {
    // 1. Strip leading ^[0-9a-fA-F]{8,36}[-_]+
    let bytes = stem.as_bytes();
    let mut hex_len = 0usize;
    while hex_len < bytes.len() && hex_len < 36 && bytes[hex_len].is_ascii_hexdigit() {
        hex_len += 1;
    }
    let mut s = stem;
    if hex_len >= 8 {
        let mut sep_end = hex_len;
        while sep_end < bytes.len() && (bytes[sep_end] == b'-' || bytes[sep_end] == b'_') {
            sep_end += 1;
        }
        if sep_end > hex_len {
            s = &stem[sep_end..];
        }
    }

    // 2. Strip ^(?:.*5[cC]|.*[/\\]) using rightmost match (greedy .*)
    let mut cut_idx = 0usize;
    if let Some(pos) = s.rfind(['/', '\\']) {
        cut_idx = cut_idx.max(pos + 1);
    }
    for pat in ["5c", "5C"] {
        if let Some(pos) = s.rfind(pat) {
            cut_idx = cut_idx.max(pos + 2);
        }
    }
    s = &s[cut_idx..];

    // 3. Strip ^(?:images|labels|mentah|kapsul|strip)[-_]* (case-insensitive)
    for prefix in ["images", "labels", "mentah", "kapsul", "strip"] {
        if s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
            let mut rest = &s[prefix.len()..];
            while let Some(first) = rest.as_bytes().first() {
                if *first == b'-' || *first == b'_' {
                    rest = &rest[1..];
                } else {
                    break;
                }
            }
            s = rest;
            break;
        }
    }

    s.to_string()
}

fn is_token_suffix(shorter: &str, longer: &str) -> bool {
    if shorter.is_empty() || longer.is_empty() {
        return false;
    }
    if shorter == longer {
        return true;
    }
    if !longer.ends_with(shorter) {
        return false;
    }
    let prefix = &longer[..longer.len() - shorter.len()];
    match prefix.chars().next_back() {
        Some(ch) => matches!(ch, '_' | '-' | '.' | '/' | '\\' | ' ') || !ch.is_alphanumeric(),
        None => true,
    }
}

fn strip_ts_prefix(s: &str) -> &str {
    let mut chars = s.char_indices();
    for _ in 0..13 {
        match chars.next() {
            Some((_, ch)) if ch.is_ascii_digit() => {}
            _ => return s,
        }
    }
    match chars.next() {
        Some((idx, ch)) if ch == '_' || ch == '-' => &s[idx + 1..],
        _ => s,
    }
}

fn label_matches_image_stem(
    lbl_stem: &str,
    core_lbl: &str,
    lbl_no_ts: &str,
    img_stem: &str,
) -> bool {
    if lbl_stem == img_stem {
        return true;
    }
    if is_token_suffix(img_stem, lbl_stem) {
        return true;
    }
    // Sama dengan find_matching_image_stem di Python: stem inti kosong menghentikan pencocokan
    // (tahap tanpa-timestamp tidak dijalankan), supaya hitungan Rust dan fallback Python identik.
    if core_lbl.is_empty() {
        return false;
    }
    let core_img = extract_core_stem(img_stem);
    if is_token_suffix(&core_img, core_lbl) || is_token_suffix(core_lbl, &core_img) {
        return true;
    }
    if lbl_no_ts != lbl_stem {
        let img_no_ts = strip_ts_prefix(img_stem);
        if is_token_suffix(img_no_ts, lbl_no_ts) || is_token_suffix(lbl_no_ts, img_no_ts) {
            return true;
        }
    }
    false
}

fn scan_dir_stats_and_missing(
    img_dir: &Path,
    lbl_dir: &Path,
    category: Option<&str>,
    is_normal: bool,
) -> (usize, usize, Vec<String>) {
    let mut img_entries: Vec<(String, String)> = Vec::new();
    if let Ok(read_dir) = fs::read_dir(img_dir) {
        for entry in read_dir.flatten() {
            if let Ok(ft) = entry.file_type() {
                if ft.is_file() {
                    if let Ok(name) = entry.file_name().into_string() {
                        if is_allowed_image_name(&name) {
                            let st = stem_of(&name).to_string();
                            img_entries.push((name, st));
                        }
                    }
                }
            }
        }
    }

    let img_count = img_entries.len();
    if is_normal {
        return (img_count, img_count, Vec::new());
    }

    let mut lbl_stems: Vec<String> = Vec::new();
    let mut lbl_set: HashSet<String> = HashSet::new();
    if let Ok(read_dir) = fs::read_dir(lbl_dir) {
        for entry in read_dir.flatten() {
            if let Ok(ft) = entry.file_type() {
                if ft.is_file() {
                    if let Ok(name) = entry.file_name().into_string() {
                        if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".txt") {
                            let st = name[..name.len() - 4].to_string();
                            lbl_set.insert(st.clone());
                            lbl_stems.push(st);
                        }
                    }
                }
            }
        }
    }

    let lbl_count = lbl_stems.len();
    let label_index = LabelIndex::build(&lbl_stems);

    let mut missing = Vec::new();
    for (fname, fstem) in img_entries {
        if lbl_set.contains(&fstem) {
            continue;
        }
        if !label_index.any_matches(&fstem) {
            if let Some(cat) = category {
                missing.push(format!("{cat}/{fname}"));
            } else {
                missing.push(fname);
            }
        }
    }

    (img_count, lbl_count, missing)
}

fn scan_dataset_folder_inner(prod_folder: &Path) -> (usize, usize, Vec<String>) {
    let mut sub_tasks: Vec<(PathBuf, PathBuf, String, bool)> = Vec::new();
    if let Ok(read_dir) = fs::read_dir(prod_folder) {
        for entry in read_dir.flatten() {
            if let Ok(ft) = entry.file_type() {
                if ft.is_dir() {
                    if let Ok(name) = entry.file_name().into_string() {
                        if !DATA_FOLDER_NAMES.contains(&name.as_str()) {
                            let sub_path = entry.path();
                            let is_normal = name.eq_ignore_ascii_case(NO_DEFECT_FOLDER);
                            sub_tasks.push((
                                sub_path.join("images"),
                                sub_path.join("labels"),
                                name,
                                is_normal,
                            ));
                        }
                    }
                }
            }
        }
    }

    let (mut total_img, mut total_lbl, mut missing) = scan_dir_stats_and_missing(
        &prod_folder.join("images"),
        &prod_folder.join("labels"),
        None,
        false,
    );

    if sub_tasks.len() <= 1 {
        for (img_d, lbl_d, cat, is_normal) in sub_tasks {
            let (si, sl, sm) = scan_dir_stats_and_missing(&img_d, &lbl_d, Some(&cat), is_normal);
            total_img += si;
            total_lbl += sl;
            missing.extend(sm);
        }
    } else {
        let mut results: Vec<(usize, usize, Vec<String>)> = Vec::with_capacity(sub_tasks.len());
        std::thread::scope(|s| {
            let handles: Vec<_> = sub_tasks
                .iter()
                .map(|(img_d, lbl_d, cat, is_normal)| {
                    s.spawn(move || {
                        scan_dir_stats_and_missing(img_d, lbl_d, Some(cat.as_str()), *is_normal)
                    })
                })
                .collect();
            for h in handles {
                if let Ok(res) = h.join() {
                    results.push(res);
                }
            }
        });
        for (si, sl, sm) in results {
            total_img += si;
            total_lbl += sl;
            missing.extend(sm);
        }
    }

    (total_img, total_lbl, missing)
}

#[no_mangle]
pub extern "C" fn dc_scan_dataset_folder(folder_utf8: *const c_char) -> *mut c_char {
    let Some(folder_str) = (unsafe { cstr_to_str(folder_utf8) }) else {
        return std::ptr::null_mut();
    };
    let (img_count, lbl_count, missing) = scan_dataset_folder_inner(Path::new(folder_str));
    let mut out = String::with_capacity(64 + missing.len() * 32);
    out.push_str("{\"img_count\":");
    out.push_str(&img_count.to_string());
    out.push_str(",\"lbl_count\":");
    out.push_str(&lbl_count.to_string());
    out.push_str(",\"missing\":[");
    for (i, item) in missing.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_escape(&mut out, item);
    }
    out.push_str("]}");
    to_cstring_ptr(out)
}

#[no_mangle]
pub extern "C" fn dc_scan_all_datasets(
    mentah_utf8: *const c_char,
    yolo_utf8: *const c_char,
) -> *mut c_char {
    let Some(mentah_str) = (unsafe { cstr_to_str(mentah_utf8) }) else {
        return std::ptr::null_mut();
    };
    let Some(yolo_str) = (unsafe { cstr_to_str(yolo_utf8) }) else {
        return std::ptr::null_mut();
    };
    let mentah_dir = Path::new(mentah_str);
    let yolo_dir = Path::new(yolo_str);

    let mut prod_dirs: Vec<(String, PathBuf)> = Vec::new();
    if let Ok(read_dir) = fs::read_dir(mentah_dir) {
        for entry in read_dir.flatten() {
            if let Ok(ft) = entry.file_type() {
                if ft.is_dir() {
                    if let Ok(name) = entry.file_name().into_string() {
                        prod_dirs.push((name, entry.path()));
                    }
                }
            }
        }
    }

    struct ProdScan {
        name: String,
        img_count: usize,
        lbl_count: usize,
        missing_count: usize,
        yolo_ready: bool,
    }

    let scan_one = |name: &str, path: &Path| -> ProdScan {
        let (img_count, lbl_count, missing) = scan_dataset_folder_inner(path);
        let yolo_target = yolo_dir.join(name);
        let yolo_ready = yolo_target.is_dir() && yolo_target.join("data.yaml").exists();
        ProdScan {
            name: name.to_string(),
            img_count,
            lbl_count,
            missing_count: missing.len(),
            yolo_ready,
        }
    };

    let scanned: Vec<ProdScan> = if prod_dirs.len() <= 1 {
        prod_dirs
            .iter()
            .map(|(n, p)| scan_one(n, p))
            .collect()
    } else {
        std::thread::scope(|s| {
            let handles: Vec<_> = prod_dirs
                .iter()
                .map(|(n, p)| s.spawn(move || scan_one(n, p)))
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        })
    };

    let mut out = String::with_capacity(256 + scanned.len() * 160);
    out.push_str("{\"stats\":[");
    for (i, item) in scanned.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        json_escape(&mut out, &item.name);
        out.push_str(",\"count\":");
        out.push_str(&item.img_count.to_string());
        out.push('}');
    }
    out.push_str("],\"training\":[");
    let mut first_training = true;
    for item in &scanned {
        if item.img_count == 0 {
            continue;
        }
        if !first_training {
            out.push(',');
        }
        first_training = false;
        let status = if item.img_count > 0
            && item.missing_count == 0
            && item.lbl_count >= item.img_count
        {
            "ready_to_split"
        } else if item.lbl_count > 0 {
            "partially_labeled"
        } else {
            "unlabeled"
        };
        out.push_str("{\"name\":");
        json_escape(&mut out, &item.name);
        out.push_str(",\"img_count\":");
        out.push_str(&item.img_count.to_string());
        out.push_str(",\"label_count\":");
        out.push_str(&item.lbl_count.to_string());
        out.push_str(",\"yolo_ready\":");
        out.push_str(if item.yolo_ready { "true" } else { "false" });
        out.push_str(",\"status\":\"");
        out.push_str(status);
        out.push_str("\"}");
    }
    out.push_str("]}");
    to_cstring_ptr(out)
}

fn count_non_empty_lines(path: &Path) -> (bool, usize) {
    let Ok(file) = fs::File::open(path) else {
        return (false, 0);
    };
    let mut reader = BufReader::with_capacity(8192, file);
    let mut line = String::new();
    let mut count = 0usize;
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                if !line.trim().is_empty() {
                    count += 1;
                }
            }
            Err(_) => break,
        }
    }
    (true, count)
}

#[no_mangle]
pub extern "C" fn dc_scan_labeling_images(
    img_dir_utf8: *const c_char,
    lbl_dir_utf8: *const c_char,
    dataset_utf8: *const c_char,
    subfolder_utf8: *const c_char,
) -> *mut c_char {
    let Some(img_dir_str) = (unsafe { cstr_to_str(img_dir_utf8) }) else {
        return std::ptr::null_mut();
    };
    let Some(lbl_dir_str) = (unsafe { cstr_to_str(lbl_dir_utf8) }) else {
        return std::ptr::null_mut();
    };
    let Some(dataset) = (unsafe { cstr_to_str(dataset_utf8) }) else {
        return std::ptr::null_mut();
    };
    let subfolder = unsafe { cstr_to_str(subfolder_utf8) }.unwrap_or("");

    let img_dir = Path::new(img_dir_str);
    let lbl_dir = Path::new(lbl_dir_str);

    let mut files: Vec<(String, String, String)> = Vec::new();
    if let Ok(read_dir) = fs::read_dir(img_dir) {
        for entry in read_dir.flatten() {
            if let Ok(ft) = entry.file_type() {
                if ft.is_file() {
                    if let Ok(name) = entry.file_name().into_string() {
                        if is_allowed_image_name(&name) {
                            let lower = name.to_lowercase();
                            let stem = stem_of(&name).to_string();
                            files.push((lower, name, stem));
                        }
                    }
                }
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);

    let label_counts: Vec<(bool, usize)> = if files.len() < 32 || n_threads == 1 {
        files
            .iter()
            .map(|(_, _, stem)| count_non_empty_lines(&lbl_dir.join(format!("{stem}.txt"))))
            .collect()
    } else {
        let chunk_size = (files.len() + n_threads - 1) / n_threads;
        let mut results = vec![(false, 0usize); files.len()];
        std::thread::scope(|s| {
            let mut res_slices: Vec<&mut [(bool, usize)]> =
                results.chunks_mut(chunk_size).collect();
            for (chunk_idx, slice_out) in res_slices.drain(..).enumerate() {
                let start = chunk_idx * chunk_size;
                let end = (start + slice_out.len()).min(files.len());
                let slice_in = &files[start..end];
                s.spawn(move || {
                    for (i, (_, _, stem)) in slice_in.iter().enumerate() {
                        slice_out[i] = count_non_empty_lines(&lbl_dir.join(format!("{stem}.txt")));
                    }
                });
            }
        });
        results
    };

    let mut out = String::with_capacity(64 + files.len() * 140);
    out.push('[');
    for (idx, ((_, name, stem), (has_label, box_count))) in
        files.iter().zip(label_counts.iter()).enumerate()
    {
        if idx > 0 {
            out.push(',');
        }
        let url = if subfolder.is_empty() {
            format!("/api/labeling/image/{dataset}/{name}")
        } else {
            format!("/api/labeling/image/{dataset}/{subfolder}/{name}")
        };
        out.push_str("{\"filename\":");
        json_escape(&mut out, name);
        out.push_str(",\"stem\":");
        json_escape(&mut out, stem);
        out.push_str(",\"has_label\":");
        out.push_str(if *has_label { "true" } else { "false" });
        out.push_str(",\"box_count\":");
        out.push_str(&box_count.to_string());
        out.push_str(",\"url\":");
        json_escape(&mut out, &url);
        out.push('}');
    }
    out.push(']');
    to_cstring_ptr(out)
}

#[no_mangle]
pub extern "C" fn dc_draw_boxes_bgr(
    frame_ptr: *mut u8,
    width: i32,
    height: i32,
    stride: i32,
    boxes_xyxy_ptr: *const i32,
    cls_ids_ptr: *const i32,
    count: i32,
) -> i32 {
    if frame_ptr.is_null()
        || boxes_xyxy_ptr.is_null()
        || cls_ids_ptr.is_null()
        || width <= 0
        || height <= 0
        || stride < width * 3
        || count < 0
    {
        return -1;
    }
    if count == 0 {
        return 0;
    }

    let w = width as usize;
    let h = height as usize;
    let st = stride as usize;
    let total_bytes = st * h;

    let frame = unsafe { slice::from_raw_parts_mut(frame_ptr, total_bytes) };
    let boxes = unsafe { slice::from_raw_parts(boxes_xyxy_ptr, (count as usize) * 4) };
    let cls_ids = unsafe { slice::from_raw_parts(cls_ids_ptr, count as usize) };

    const THICKNESS: i32 = 2;

    for i in 0..(count as usize) {
        let base = i * 4;
        let x1 = boxes[base].clamp(0, width - 1);
        let y1 = boxes[base + 1].clamp(0, height - 1);
        let x2 = boxes[base + 2].clamp(0, width - 1);
        let y2 = boxes[base + 3].clamp(0, height - 1);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }

        let cls = cls_ids[i].rem_euclid(BOX_PALETTE_BGR.len() as i32) as usize;
        let [cb, cg, cr] = BOX_PALETTE_BGR[cls];

        // Translucent interior tint (alpha = 0.12 => ~31/256)
        let ix1 = (x1 + THICKNESS).min(x2) as usize;
        let ix2 = (x2 - THICKNESS).max(ix1 as i32) as usize;
        let iy1 = (y1 + THICKNESS).min(y2) as usize;
        let iy2 = (y2 - THICKNESS).max(iy1 as i32) as usize;
        let tint_b = (cb as u32) * 31;
        let tint_g = (cg as u32) * 31;
        let tint_r = (cr as u32) * 31;
        for y in iy1..iy2 {
            let row = &mut frame[y * st..y * st + w * 3];
            for x in ix1..ix2 {
                let p = x * 3;
                row[p] = (((row[p] as u32) * 225 + tint_b) >> 8) as u8;
                row[p + 1] = (((row[p + 1] as u32) * 225 + tint_g) >> 8) as u8;
                row[p + 2] = (((row[p + 2] as u32) * 225 + tint_r) >> 8) as u8;
            }
        }

        // 2px solid border around (x1..=x2, y1..=y2)
        let bx1 = x1 as usize;
        let bx2 = (x2 as usize).min(w - 1);
        let by1 = y1 as usize;
        let by2 = (y2 as usize).min(h - 1);

        let top_end = (by1 + THICKNESS as usize).min(by2 + 1);
        let bot_start = (by2 + 1).saturating_sub(THICKNESS as usize).max(by1);
        for y in by1..top_end {
            let row = &mut frame[y * st..y * st + w * 3];
            for x in bx1..=bx2 {
                let p = x * 3;
                row[p] = cb;
                row[p + 1] = cg;
                row[p + 2] = cr;
            }
        }
        for y in bot_start..=by2 {
            let row = &mut frame[y * st..y * st + w * 3];
            for x in bx1..=bx2 {
                let p = x * 3;
                row[p] = cb;
                row[p + 1] = cg;
                row[p + 2] = cr;
            }
        }

        let left_end = (bx1 + THICKNESS as usize).min(bx2 + 1);
        let right_start = (bx2 + 1).saturating_sub(THICKNESS as usize).max(bx1);
        for y in top_end..bot_start {
            let row = &mut frame[y * st..y * st + w * 3];
            for x in bx1..left_end {
                let p = x * 3;
                row[p] = cb;
                row[p + 1] = cg;
                row[p + 2] = cr;
            }
            for x in right_start..=bx2 {
                let p = x * 3;
                row[p] = cb;
                row[p + 1] = cg;
                row[p + 2] = cr;
            }
        }
    }

    0
}

fn last_token(value: &str) -> &str {
    // Dua stem hanya bisa cocok sebagai akhiran token bila token terakhirnya sama, jadi token ini
    // dipakai sebagai kunci indeks (lihat _last_token di core.py).
    for (idx, ch) in value.char_indices().rev() {
        if !ch.is_alphanumeric() {
            return &value[idx + ch.len_utf8()..];
        }
    }
    value
}

struct StemIndex {
    exact: HashMap<String, usize>,
    raw: HashMap<String, Vec<(usize, String)>>,
    core: HashMap<String, Vec<(usize, String)>>,
    no_ts: HashMap<String, Vec<(usize, String)>>,
}

impl StemIndex {
    fn build(stems: &[String]) -> Self {
        let mut index = StemIndex {
            exact: HashMap::with_capacity(stems.len()),
            raw: HashMap::with_capacity(stems.len()),
            core: HashMap::with_capacity(stems.len()),
            no_ts: HashMap::with_capacity(stems.len()),
        };
        for (position, stem) in stems.iter().enumerate() {
            index.exact.entry(stem.clone()).or_insert(position);
            index
                .raw
                .entry(last_token(stem).to_string())
                .or_default()
                .push((position, stem.clone()));
            let core_stem = extract_core_stem(stem);
            if !core_stem.is_empty() {
                index
                    .core
                    .entry(last_token(&core_stem).to_string())
                    .or_default()
                    .push((position, core_stem));
            }
            let no_ts_stem = strip_ts_prefix(stem).to_string();
            if !no_ts_stem.is_empty() {
                index
                    .no_ts
                    .entry(last_token(&no_ts_stem).to_string())
                    .or_default()
                    .push((position, no_ts_stem));
            }
        }
        index
    }

    fn first_match(
        bucket: Option<&Vec<(usize, String)>>,
        predicate: impl Fn(&str) -> bool,
    ) -> Option<usize> {
        let bucket = bucket?;
        bucket
            .iter()
            .find(|(_, value)| predicate(value))
            .map(|(position, _)| *position)
    }

    /// Stem gambar pertama (urutan folder) yang cocok dengan stem label; setara StemMatcher Python.
    fn find(&self, lbl_stem: &str) -> Option<usize> {
        if let Some(position) = self.exact.get(lbl_stem) {
            return Some(*position);
        }
        if let Some(position) =
            Self::first_match(self.raw.get(last_token(lbl_stem)), |value| {
                is_token_suffix(value, lbl_stem)
            })
        {
            return Some(position);
        }
        let core_lbl = extract_core_stem(lbl_stem);
        if core_lbl.is_empty() {
            return None;
        }
        if let Some(position) = Self::first_match(self.core.get(last_token(&core_lbl)), |value| {
            is_token_suffix(value, &core_lbl) || is_token_suffix(&core_lbl, value)
        }) {
            return Some(position);
        }
        let no_ts_lbl = strip_ts_prefix(lbl_stem);
        if no_ts_lbl == lbl_stem {
            return None;
        }
        Self::first_match(self.no_ts.get(last_token(no_ts_lbl)), |value| {
            is_token_suffix(value, no_ts_lbl) || is_token_suffix(no_ts_lbl, value)
        })
    }
}

struct LabelIndex {
    entries: Vec<(String, String, String)>,
    buckets: HashMap<String, Vec<usize>>,
}

impl LabelIndex {
    /// Indeks arah balik (gambar -> label) supaya pengecekan "label hilang" tidak O(n x m).
    fn build(lbl_stems: &[String]) -> Self {
        let mut entries = Vec::with_capacity(lbl_stems.len());
        let mut buckets: HashMap<String, Vec<usize>> = HashMap::with_capacity(lbl_stems.len());
        for lbl_stem in lbl_stems {
            let core_lbl = extract_core_stem(lbl_stem);
            let no_ts_lbl = strip_ts_prefix(lbl_stem).to_string();
            let position = entries.len();
            let mut keys: Vec<&str> = vec![last_token(lbl_stem)];
            if !core_lbl.is_empty() {
                keys.push(last_token(&core_lbl));
                if no_ts_lbl != *lbl_stem {
                    keys.push(last_token(&no_ts_lbl));
                }
            }
            for key in keys {
                let bucket = buckets.entry(key.to_string()).or_default();
                if bucket.last() != Some(&position) {
                    bucket.push(position);
                }
            }
            entries.push((lbl_stem.clone(), core_lbl, no_ts_lbl));
        }
        LabelIndex { entries, buckets }
    }

    fn any_matches(&self, img_stem: &str) -> bool {
        let core_img = extract_core_stem(img_stem);
        let no_ts_img = strip_ts_prefix(img_stem);
        let mut probes: Vec<&str> = vec![last_token(img_stem)];
        if !core_img.is_empty() {
            probes.push(last_token(&core_img));
        }
        if !no_ts_img.is_empty() {
            probes.push(last_token(no_ts_img));
        }
        for probe in probes {
            if let Some(positions) = self.buckets.get(probe) {
                for position in positions {
                    let (lbl_stem, core_lbl, no_ts_lbl) = &self.entries[*position];
                    if label_matches_image_stem(lbl_stem, core_lbl, no_ts_lbl, img_stem) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

fn label_stem_of(name: &str) -> &str {
    // Path.stem Python: berkas bernama persis ".txt" tetap memakai nama penuh sebagai stem.
    let base = &name[..name.len() - 4];
    if base.is_empty() {
        name
    } else {
        base
    }
}

fn plan_folder_renames(folder: &Path) -> Vec<(String, String)> {
    let img_dir = folder.join("images");
    let lbl_dir = folder.join("labels");
    if !img_dir.is_dir() || !lbl_dir.is_dir() {
        return Vec::new();
    }

    let mut img_stems: Vec<String> = Vec::new();
    if let Ok(read_dir) = fs::read_dir(&img_dir) {
        for entry in read_dir.flatten() {
            if let Ok(ft) = entry.file_type() {
                if ft.is_file() {
                    if let Ok(name) = entry.file_name().into_string() {
                        if is_allowed_image_name(&name) {
                            img_stems.push(stem_of(&name).to_string());
                        }
                    }
                }
            }
        }
    }
    if img_stems.is_empty() {
        return Vec::new();
    }

    let mut label_names: Vec<String> = Vec::new();
    let mut present: HashSet<String> = HashSet::new();
    if let Ok(read_dir) = fs::read_dir(&lbl_dir) {
        for entry in read_dir.flatten() {
            if let Ok(name) = entry.file_name().into_string() {
                present.insert(name.to_lowercase());
                if name.to_lowercase().ends_with(".txt")
                    && entry.file_type().map(|ft| ft.is_file()).unwrap_or(false)
                {
                    label_names.push(name);
                }
            }
        }
    }
    if label_names.is_empty() {
        return Vec::new();
    }

    let stem_set: HashSet<&str> = img_stems.iter().map(|stem| stem.as_str()).collect();
    let index = StemIndex::build(&img_stems);
    let mut plan: Vec<(String, String)> = Vec::new();
    for label_name in &label_names {
        let lbl_stem = label_stem_of(label_name);
        if stem_set.contains(lbl_stem) {
            continue;
        }
        let Some(position) = index.find(lbl_stem) else {
            continue;
        };
        let target = format!("{}.txt", img_stems[position]);
        let target_key = target.to_lowercase();
        // Simulasi urutan rename Python: target yang masih ada dilewati, bukan ditimpa.
        if present.contains(&target_key) {
            continue;
        }
        present.remove(&label_name.to_lowercase());
        present.insert(target_key);
        plan.push((label_name.clone(), target));
    }
    plan
}

fn execute_renames(lbl_dir: &Path, plan: &[(String, String)]) -> usize {
    if plan.is_empty() {
        return 0;
    }
    let threads = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .min(8);
    // Rantai rename (target satu entri = sumber entri lain) harus berurutan: NTFS membandingkan
    // nama tanpa peduli kapitalisasi, jadi rename target yang dijalankan lebih dulu bisa menimpa
    // sumber yang belum sempat dipindahkan.
    let from_keys: HashSet<String> = plan.iter().map(|(from, _)| from.to_lowercase()).collect();
    let has_chain = plan.iter().any(|(from, to)| {
        let target_key = to.to_lowercase();
        target_key != from.to_lowercase() && from_keys.contains(&target_key)
    });
    // Rename di Windows didominasi latensi filter filesystem (~0,5 ms/berkas); beberapa thread
    // menumpuk latensi itu tanpa mengubah hasil karena setiap target sudah unik di dalam plan.
    if threads <= 1 || plan.len() < 32 || has_chain {
        let mut done = 0;
        for (from, to) in plan {
            if fs::rename(lbl_dir.join(from), lbl_dir.join(to)).is_ok() {
                done += 1;
            }
        }
        return done;
    }
    let shard_size = plan.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let handles: Vec<_> = plan
            .chunks(shard_size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut done = 0;
                    for (from, to) in chunk {
                        if fs::rename(lbl_dir.join(from), lbl_dir.join(to)).is_ok() {
                            done += 1;
                        }
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|handle| handle.join().ok())
            .sum()
    })
}

#[no_mangle]
pub extern "C" fn dc_normalize_mentah_labels(
    root_utf8: *const c_char,
    dry_run: i32,
) -> *mut c_char {
    let Some(root_str) = (unsafe { cstr_to_str(root_utf8) }) else {
        return std::ptr::null_mut();
    };
    let root = Path::new(root_str);

    // Meniru normalize_mentah_labels Python: folder produk + subfolder satu level (kecuali images/labels).
    let mut folders: Vec<PathBuf> = Vec::new();
    if let Ok(read_dir) = fs::read_dir(root) {
        for entry in read_dir.flatten() {
            if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                continue;
            }
            let prod_path = entry.path();
            folders.push(prod_path.clone());
            if let Ok(sub_dir) = fs::read_dir(&prod_path) {
                for sub in sub_dir.flatten() {
                    if !sub.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                        continue;
                    }
                    if let Ok(name) = sub.file_name().into_string() {
                        if !DATA_FOLDER_NAMES.contains(&name.as_str()) {
                            folders.push(sub.path());
                        }
                    }
                }
            }
        }
    }

    let mut renamed = 0usize;
    let mut plan_out: Vec<(String, String, String)> = Vec::new();
    for folder in &folders {
        let plan = plan_folder_renames(folder);
        if plan.is_empty() {
            continue;
        }
        if dry_run != 0 {
            let dir_name = folder
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("")
                .to_string();
            for (from, to) in plan {
                plan_out.push((dir_name.clone(), from, to));
            }
        } else {
            renamed += execute_renames(&folder.join("labels"), &plan);
        }
    }

    let mut out = String::with_capacity(64 + plan_out.len() * 48);
    out.push_str("{\"renamed\":");
    out.push_str(&renamed.to_string());
    out.push_str(",\"folders\":");
    out.push_str(&folders.len().to_string());
    out.push_str(",\"plan\":[");
    for (i, (dir_name, from, to)) in plan_out.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        json_escape(&mut out, dir_name);
        out.push(',');
        json_escape(&mut out, from);
        out.push(',');
        json_escape(&mut out, to);
        out.push(']');
    }
    out.push_str("]}");
    to_cstring_ptr(out)
}
