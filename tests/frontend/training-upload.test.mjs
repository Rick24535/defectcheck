import test from "node:test";
import assert from "node:assert/strict";
import { createEnv } from "./harness.mjs";

const htmlDir = process.env.DC_HTML_DIR;

async function basePage(extra = {}) {
  const routes = new Map([
    ["/training/datasets", { datasets: [] }],
    ["/models/staging", { models: [] }],
    ["/training/state", { running: false }],
    ["/api/categories", { categories: ["Produk A", "Produk B"] }],
    [/\/api\/defect-categories\?kategori=/, { categories: ["Baret", "Penyok"] }],
    ["/undo-upload", { success: true, message: "Upload dibatalkan" }],
  ]);
  if (extra.routes) {
    for (const [k, v] of extra.routes) routes.set(k, v);
  }
  const env = await createEnv("training", { htmlDir, routes });
  await env.settle();
  return env;
}

function setFiles(input, files) {
  Object.defineProperty(input, "files", {
    configurable: true,
    value: Array.isArray(files) ? files : [files],
  });
}

async function submitAndRespond(env, form, status, payload) {
  env.fire(form, "submit");
  await env.settle();
  const xhr = env.xhrs.at(-1);
  assert.ok(xhr, "XHR unggahan harus dibuat");
  xhr.respond(status, payload);
  await env.settle();
  return xhr;
}

test("tab switcher Step 1 dan Step 3", async () => {
  const env = await basePage();
  try {
    env.call("switchStep1Tab", "image");
    assert.equal(env.$("tab-image").classList.contains("active"), true);
    assert.equal(env.$("tab-video").classList.contains("active"), false);
    assert.equal(env.$("content-image").style.display, "block");
    assert.equal(env.$("content-video").style.display, "none");

    env.call("switchStep1Tab", "video");
    assert.equal(env.$("tab-video").classList.contains("active"), true);
    assert.equal(env.$("content-video").style.display, "block");
    assert.equal(env.$("content-image").style.display, "none");

    env.call("switchStep1Tab", "tidak-ada");
    assert.equal(env.$("tab-video").classList.contains("active"), false);
    assert.equal(env.$("tab-image").classList.contains("active"), false);
    assert.equal(env.$("content-video").style.display, "none");
    assert.equal(env.$("content-image").style.display, "none");

    env.call("switchStep3Tab", "txt");
    assert.equal(env.$("tab-step3-txt").classList.contains("active"), true);
    assert.equal(env.$("tab-step3-zip").classList.contains("active"), false);
    assert.equal(env.$("content-step3-txt").style.display, "block");
    assert.equal(env.$("content-step3-zip").style.display, "none");

    env.call("switchStep3Tab", "zip");
    assert.equal(env.$("tab-step3-zip").classList.contains("active"), true);
    assert.equal(env.$("content-step3-zip").style.display, "block");
    assert.equal(env.$("content-step3-txt").style.display, "none");

    env.call("switchStep3Tab", "ngawur");
    assert.equal(env.$("tab-step3-zip").classList.contains("active"), false);
    assert.equal(env.$("tab-step3-txt").classList.contains("active"), false);
    assert.equal(env.$("content-step3-zip").style.display, "none");
    assert.equal(env.$("content-step3-txt").style.display, "none");
  } finally {
    env.close();
  }
});

test("combobox kategori & defect: preview path, fetch opsi, error, parent kosong, zip & label", async () => {
  const env = await basePage();
  try {
    const catVideo = env.$("input-kategori-video");
    const defVideo = env.$("input-defect-video");
    const ddCatVideo = env.$("kategori-dropdown-video");
    const ddDefVideo = env.$("defect-dropdown-video");

    // input trusted membuka dropdown hanya kalau sudah ada opsi
    env.input(catVideo, "Produk A", { trusted: true });
    assert.equal(env.$("preview-path-video").textContent, "datasets/Mentah/Produk A/Defect/images/");
    assert.equal(ddCatVideo.style.display, "none");

    // klik kategori -> fetch /api/categories lalu tampilkan opsi
    env.click(catVideo);
    await env.settle();
    assert.equal(ddCatVideo.style.display, "block");
    assert.equal(ddCatVideo.querySelectorAll(".combobox-option").length, 2);
    assert.equal(ddCatVideo.querySelector(".combobox-option").textContent, "Produk A");

    // opsi trusted membuka dropdown yang sudah berisi
    env.input(catVideo, "Produk A", { trusted: true });
    assert.equal(ddCatVideo.style.display, "block");
    // input sintetis (untrusted) tidak membuka dropdown
    ddCatVideo.style.display = "none";
    env.input(catVideo, "Produk A");
    assert.equal(ddCatVideo.style.display, "none");

    // pilih opsi kategori -> input, preview, change memicu dependent defect
    env.click(ddCatVideo.querySelector(".combobox-option"));
    await env.settle();
    assert.equal(catVideo.value, "Produk A");
    assert.equal(ddCatVideo.style.display, "none");
    assert.equal(defVideo.disabled, false);
    assert.equal(defVideo.placeholder, "Pilih atau ketik baru...");
    assert.equal(ddDefVideo.querySelectorAll(".combobox-option").length, 2);
    assert.equal(env.$("preview-path-video").textContent, "datasets/Mentah/Produk A/Defect/images/");

    // input defect memperbarui preview
    env.input(defVideo, "Baret");
    assert.equal(env.$("preview-path-video").textContent, "datasets/Mentah/Produk A/Baret/images/");
    env.click(defVideo);
    await env.settle();
    assert.equal(ddDefVideo.style.display, "block");
    env.click(ddDefVideo.querySelectorAll(".combobox-option")[1]);
    assert.equal(defVideo.value, "Penyok");
    assert.equal(ddDefVideo.style.display, "none");
    assert.equal(env.$("preview-path-video").textContent, "datasets/Mentah/Produk A/Penyok/images/");

    // blur parent -> checkParent setelah 250ms
    const defectFetchesBefore = env.fetchCalls.filter((c) => c.url.startsWith("/api/defect-categories")).length;
    env.fire(catVideo, "blur");
    env.advance(250);
    await env.settle();
    const defectFetchesAfter = env.fetchCalls.filter((c) => c.url.startsWith("/api/defect-categories")).length;
    assert.equal(defectFetchesAfter, defectFetchesBefore + 1);

    // input parent kosong -> checkParent langsung
    env.input(catVideo, "");
    await env.settle();
    assert.equal(defVideo.disabled, true);
    assert.equal(defVideo.value, "");
    assert.equal(defVideo.placeholder, "Pilih Kategori Produk...");
    assert.equal(ddDefVideo.children.length, 0);

    // change parent kosong via event change
    env.change(catVideo, "");
    await env.settle();
    assert.equal(defVideo.disabled, true);

    // fetch defect categories gagal -> log error
    env.routes.set("/api/defect-categories?kategori=Produk%20A", new Error("defect gagal"));
    env.change(catVideo, "Produk A");
    await env.settle();
    assert.ok(env.logs.error.some((m) => m.includes("Failed to fetch defect categories")));
    env.routes.delete("/api/defect-categories?kategori=Produk%20A");

    // fetch categories gagal -> log error
    env.routes.set("/api/categories", new Error("kategori gagal"));
    env.click(env.$("input-kategori-image"));
    await env.settle();
    assert.ok(env.logs.error.some((m) => m.includes("Failed to fetch categories")));

    // pulihkan route defect untuk zip
    env.routes.set(/\/api\/defect-categories\?kategori=/, { categories: ["Baret", "Penyok"] });

    // tab ZIP: dependent menambah opsi Auto-Split dan preview khusus
    const catZip = env.$("input-kategori-zip");
    const defZip = env.$("input-defect-zip");
    const ddDefZip = env.$("defect-dropdown-zip");
    env.change(catZip, "Produk A");
    await env.settle();
    assert.equal(defZip.disabled, false);
    assert.equal(defZip.placeholder, "Otomatis Split Semua Kelas");
    assert.equal(ddDefZip.children.length, 3);
    assert.match(ddDefZip.children[0].textContent, /Auto-Split/);
    assert.match(env.$("preview-path-zip-text").textContent, /Auto-Split ke masing-masing Defect/);

    env.input(defZip, "Baret");
    assert.match(env.$("preview-path-zip-text").textContent, /Hanya ekstrak kelas Baret/);
    env.input(defZip, "Otomatis");
    assert.match(env.$("preview-path-zip-text").textContent, /Auto-Split/);
    env.input(defZip, "");
    assert.match(env.$("preview-path-zip-text").textContent, /Auto-Split/);

    // tab label: preview folder labels/
    const catLabel = env.$("input-kategori-label");
    env.input(catLabel, "Produk A", { trusted: true });
    assert.equal(env.$("preview-path-lbl").textContent, "datasets/Mentah/Produk A/Defect/labels/");
    env.input(env.$("input-defect-label"), "Baret");
    assert.equal(env.$("preview-path-lbl").textContent, "datasets/Mentah/Produk A/Baret/labels/");

    // parent label kosong lewat change
    env.change(catLabel, "");
    await env.settle();
    assert.equal(env.$("input-defect-label").disabled, true);
    assert.equal(env.$("preview-path-lbl").textContent, "datasets/Mentah/Kategori/Defect/labels/");
  } finally {
    env.close();
  }
});

test("keyboard combobox dan static combobox Step 5: navigasi, pilih, Escape, Tab, klik luar", async () => {
  const env = await basePage();
  try {
    const input = env.$("input-imgsz");
    const dd = env.$("imgsz-dropdown");
    const hidden = env.$("select-imgsz");
    const options = () => Array.from(dd.querySelectorAll(".combobox-option"));

    // buka via ArrowDown saat tertutup -> fokus opsi pertama
    env.key(input, "ArrowDown");
    await env.settle();
    assert.equal(dd.style.display, "block");
    assert.equal(input.getAttribute("aria-haspopup"), "listbox");
    assert.equal(dd.getAttribute("role"), "listbox");
    await env.settle();
    assert.equal(input.getAttribute("aria-expanded"), "true");
    assert.equal(options()[0].classList.contains("is-active"), true);
    assert.equal(options()[0].getAttribute("role"), "option");

    env.key(input, "ArrowDown");
    assert.equal(options()[1].classList.contains("is-active"), true);
    assert.equal(options()[0].classList.contains("is-active"), false);
    env.key(input, "ArrowUp");
    assert.equal(options()[0].classList.contains("is-active"), true);
    // dari indeks -1 (tidak ada aktif) ArrowUp memilih opsi terakhir
    options().forEach((o) => o.classList.remove("is-active"));
    env.key(input, "ArrowUp");
    assert.equal(options().at(-1).classList.contains("is-active"), true);

    // Enter memilih opsi aktif (klik sintetis)
    env.key(input, "ArrowDown"); // buka? sudah terbuka -> next wrap
    await env.settle();
    // pastikan ada opsi aktif lalu Enter
    const active = options().find((o) => o.classList.contains("is-active")) || options()[0];
    active.classList.add("is-active");
    env.key(input, "Enter");
    await env.settle();
    assert.equal(dd.style.display, "none");
    const expectedVal = active.dataset.value || active.textContent.trim();
    assert.equal(hidden.value, expectedVal);
    assert.equal(input.value, active.textContent.trim());

    // buka lagi via Enter saat tertutup
    env.key(input, "Enter");
    await env.settle();
    assert.equal(dd.style.display, "block");
    // Enter saat terbuka tanpa opsi aktif -> tidak error / tidak memilih
    options().forEach((o) => o.classList.remove("is-active"));
    env.key(input, "Enter");
    assert.equal(dd.style.display, "block");

    // Escape menutup dropdown
    env.key(input, "Escape");
    assert.equal(dd.style.display, "none");
    // Escape saat tertutup -> langsung return
    env.key(input, "Escape");
    assert.equal(dd.style.display, "none");

    // Tab saat tertutup return; Tab saat terbuka menutup
    env.key(input, "Tab");
    env.key(input, "Enter");
    await env.settle();
    assert.equal(dd.style.display, "block");
    env.key(input, "Tab");
    assert.equal(dd.style.display, "none");

    // klik static input membuka & menutup
    env.click(input);
    assert.equal(dd.style.display, "block");
    env.click(input);
    assert.equal(dd.style.display, "none");

    // opsi tanpa data-value memakai textContent
    const manualOpt = env.doc.createElement("div");
    manualOpt.className = "combobox-option";
    manualOpt.textContent = "Manual";
    dd.appendChild(manualOpt);
    env.click(input);
    env.click(manualOpt);
    await env.settle();
    assert.equal(hidden.value, "Manual");
    assert.equal(input.value, "Manual");
    assert.equal(dd.style.display, "none");

    // klik di dalam .custom-combobox tidak menutup; klik luar menutup
    env.click(input);
    env.click(input.closest(".custom-combobox"));
    assert.equal(dd.style.display, "block");
    env.click(env.doc.body);
    assert.equal(dd.style.display, "none");

    // panah saat dropdown statis tertutup -> openFn static
    env.key(env.$("input-base-model"), "ArrowDown");
    await env.settle();
    assert.equal(env.$("base-model-dropdown").style.display, "block");
    assert.equal(
      env.$("base-model-dropdown").querySelector(".combobox-option").classList.contains("is-active"),
      true,
    );
  } finally {
    env.close();
  }
});

test("showUndoToast: tombol batalkan sukses, gagal, dan auto-hide", async () => {
  const env = await basePage({
    routes: new Map([
      ["/undo-upload", { success: true, message: "Upload dibatalkan" }],
    ]),
  });
  try {
    const container = env.$("toast-container");
    env.call("showUndoToast", "Upload sukses", ["a.jpg", "b.jpg"]);
    let toast = [...container.querySelectorAll(".toast")].at(-1);
    assert.ok(toast);
    assert.match(toast.textContent, /Upload sukses/);
    assert.match(toast.textContent, /Batalkan Tindakan/);
    env.tick(0);
    assert.equal(toast.classList.contains("show"), true);

    const undoBtn = toast.querySelector("button");
    env.click(undoBtn);
    await env.settle();
    const call = env.fetchCalls.filter((c) => c.url === "/undo-upload").at(-1);
    assert.equal(call.options.method, "POST");
    assert.deepEqual(JSON.parse(call.options.body), { files: ["a.jpg", "b.jpg"] });
    assert.match(container.textContent, /Upload dibatalkan/);

    // error saat undo
    env.routes.set("/undo-upload", new Error("undo rusak"));
    env.call("showUndoToast", "Upload kedua", ["c.jpg"]);
    toast = [...container.querySelectorAll(".toast")].at(-1);
    env.click(toast.querySelector("button"));
    await env.settle();
    assert.match(container.textContent, /Gagal membatalkan: undo rusak/);

    // auto hide 8 detik lalu hapus elemen 300ms kemudian
    env.routes.set("/undo-upload", { success: true, message: "OK" });
    env.call("showUndoToast", "Akan hilang", ["d.jpg"]);
    toast = [...container.querySelectorAll(".toast")].at(-1);
    env.tick(0);
    assert.equal(toast.classList.contains("show"), true);
    env.tick(8000);
    assert.equal(toast.classList.contains("show"), false);
    env.tick(300);
    assert.equal(env.doc.contains(toast), false);

    // tombol undo pada toast yang sudah tidak show tetap tervalidasi? cukup pastikan tidak error
    env.$("toast-container").remove();
    env.call("showUndoToast", "Tanpa container", ["e.jpg"]);
  } finally {
    env.close();
  }
});

test("form video: validasi, batal confirm, sukses undo, tanpa file undo, gagal XHR", async () => {
  const env = await basePage();
  try {
    const form = env.$("form-upload-video");
    const fileInput = env.$("input-video-file");
    const catInput = env.$("input-kategori-video");
    const btn = env.$("btn-upload-submit");
    const toast = () => env.$("toast-container").textContent;
    const originalText = btn.textContent;

    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Pilih berkas video terlebih dahulu\./);
    assert.equal(env.xhrs.length, 0);

    setFiles(fileInput, env.makeFile("video.mp4", "video/mp4"));
    catInput.value = "  ";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Kategori Produk \(Direktori Utama\) wajib diisi\./);
    assert.equal(env.xhrs.length, 0);

    catInput.value = "Produk A";
    env.confirmResult = false;
    env.fire(form, "submit");
    await env.settle();
    assert.equal(env.xhrs.length, 0);

    env.confirmResult = true;
    env.fire(form, "submit");
    await env.settle();
    let xhr = env.xhrs.at(-1);
    assert.equal(xhr.url, "/upload");
    assert.equal(btn.disabled, true);
    assert.equal(btn.textContent, "Mengekstrak Frame Citra...");
    const datasetCallsBefore = env.fetchCalls.filter((c) => c.url === "/training/datasets").length;
    xhr.respond(200, {
      success: true,
      message: "Ekstraksi selesai",
      uploaded_files: ["f1.jpg", "f2.jpg"],
    });
    await env.settle();
    assert.match(toast(), /Ekstraksi selesai/);
    assert.match(toast(), /Batalkan Tindakan/);
    assert.equal(btn.disabled, false);
    assert.equal(btn.textContent, originalText);
    assert.ok(env.fetchCalls.filter((c) => c.url === "/training/datasets").length > datasetCallsBefore);

    // sukses tanpa uploaded_files -> showToast biasa
    setFiles(fileInput, env.makeFile("video2.mp4", "video/mp4"));
    catInput.value = "Produk A";
    xhr = await submitAndRespond(env, form, 200, { success: true, message: "Selesai tanpa file" });
    assert.equal(xhr.url, "/upload");
    assert.match(toast(), /Selesai tanpa file/);

    // server menolak via status non-2xx
    setFiles(fileInput, env.makeFile("video3.mp4", "video/mp4"));
    catInput.value = "Produk A";
    await submitAndRespond(env, form, 500, { message: "Server error video" });
    assert.match(toast(), /Gagal mengunggah video: Server error video/);
    assert.equal(btn.disabled, false);

    // XHR error
    setFiles(fileInput, env.makeFile("video4.mp4", "video/mp4"));
    catInput.value = "Produk A";
    env.fire(form, "submit");
    await env.settle();
    xhr = env.xhrs.at(-1);
    xhr.fail();
    await env.settle();
    assert.match(toast(), /Gagal mengunggah video: Koneksi terputus saat mengunggah\./);
    assert.equal(btn.disabled, false);
    assert.equal(btn.textContent, originalText);
  } finally {
    env.close();
  }
});

test("form gambar: validasi, batal confirm, sukses undo, gagal, XHR error", async () => {
  const env = await basePage();
  try {
    const form = env.$("form-upload-image");
    const fileInput = env.$("input-image-files");
    const catInput = env.$("input-kategori-image");
    const btn = env.$("btn-upload-image-submit");
    const toast = () => env.$("toast-container").textContent;
    const originalText = btn.textContent;

    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Pilih berkas citra terlebih dahulu\./);
    assert.equal(env.xhrs.length, 0);

    setFiles(fileInput, [env.makeFile("1.jpg"), env.makeFile("2.jpg")]);
    catInput.value = "";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Kategori Produk \(Direktori Utama\) wajib diisi\./);
    assert.equal(env.xhrs.length, 0);

    catInput.value = "Produk A";
    env.confirmResult = false;
    env.fire(form, "submit");
    await env.settle();
    assert.equal(env.xhrs.length, 0);

    env.confirmResult = true;
    env.fire(form, "submit");
    await env.settle();
    let xhr = env.xhrs.at(-1);
    assert.equal(xhr.url, "/upload-images");
    assert.equal(btn.disabled, true);
    assert.equal(btn.textContent, "Mengunggah Citra...");
    xhr.respond(200, { success: true, message: "2 citra diunggah", uploaded_files: ["1.jpg", "2.jpg"] });
    await env.settle();
    assert.match(toast(), /2 citra diunggah/);
    assert.match(toast(), /Batalkan Tindakan/);
    assert.equal(btn.disabled, false);
    assert.equal(btn.textContent, originalText);

    // tanpa uploaded_files
    setFiles(fileInput, env.makeFile("3.jpg"));
    catInput.value = "Produk A";
    await submitAndRespond(env, form, 200, { success: true, message: "Citra selesai" });
    assert.match(toast(), /Citra selesai/);

    // success false
    setFiles(fileInput, env.makeFile("4.jpg"));
    catInput.value = "Produk A";
    await submitAndRespond(env, form, 200, { success: false, message: "Format tidak didukung" });
    assert.match(toast(), /Format tidak didukung/);

    // XHR error
    setFiles(fileInput, env.makeFile("5.jpg"));
    catInput.value = "Produk A";
    env.fire(form, "submit");
    await env.settle();
    xhr = env.xhrs.at(-1);
    xhr.fail();
    await env.settle();
    assert.match(toast(), /Gagal mengunggah citra: Koneksi terputus saat mengunggah\./);
    assert.equal(btn.disabled, false);
    assert.equal(btn.textContent, originalText);
  } finally {
    env.close();
  }
});

test("form label batch: validasi, batal confirm, sukses undo, tanpa file, error XHR, ikon akhir", async () => {
  const env = await basePage();
  try {
    const form = env.$("form-upload-label");
    const fileInput = env.$("input-label-files");
    const catInput = env.$("input-kategori-label");
    const defInput = env.$("input-defect-label");
    const btn = env.$("btn-upload-label-submit");
    const toast = () => env.$("toast-container").textContent;

    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Pilih file label \(\.txt\) terlebih dahulu\./);

    setFiles(fileInput, env.makeFile("1.txt", "text/plain"));
    catInput.value = "";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Kategori Produk \(Folder Utama\) wajib diisi\./);

    catInput.value = "Produk A";
    defInput.value = "";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Defect wajib diisi\./);

    defInput.value = "Baret";
    env.confirmResult = false;
    env.fire(form, "submit");
    await env.settle();
    assert.equal(env.xhrs.length, 0);

    env.confirmResult = true;
    env.fire(form, "submit");
    await env.settle();
    let xhr = env.xhrs.at(-1);
    assert.equal(xhr.url, "/training/upload-labels-batch");
    assert.equal(btn.disabled, true);
    assert.equal(btn.textContent, "Mengunggah Label...");
    xhr.respond(200, { success: true, message: "Label diunggah", uploaded_files: ["1.txt"] });
    await env.settle();
    assert.match(toast(), /Label diunggah/);
    assert.match(toast(), /Batalkan Tindakan/);
    assert.equal(btn.disabled, false);
    assert.match(btn.textContent, /Unggah Batch Label/);
    assert.ok(btn.querySelector(".material-symbols-outlined"));

    // tanpa uploaded_files
    setFiles(fileInput, env.makeFile("2.txt", "text/plain"));
    catInput.value = "Produk A";
    defInput.value = "Baret";
    xhr = await submitAndRespond(env, form, 200, { success: true, message: "Label selesai" });
    assert.equal(xhr.url, "/training/upload-labels-batch");
    assert.match(toast(), /Label selesai/);

    // success false
    setFiles(fileInput, env.makeFile("3.txt", "text/plain"));
    catInput.value = "Produk A";
    defInput.value = "Baret";
    await submitAndRespond(env, form, 200, { success: false, message: "Label ditolak" });
    assert.match(toast(), /Label ditolak/);

    // XHR error
    setFiles(fileInput, env.makeFile("4.txt", "text/plain"));
    catInput.value = "Produk A";
    defInput.value = "Baret";
    env.fire(form, "submit");
    await env.settle();
    xhr = env.xhrs.at(-1);
    xhr.fail();
    await env.settle();
    assert.match(toast(), /Gagal upload label: Koneksi terputus saat mengunggah\./);
    assert.equal(btn.disabled, false);
    assert.match(btn.textContent, /Unggah Batch Label/);
  } finally {
    env.close();
  }
});

test("form ZIP: validasi, target_defect auto/spesifik, konflik skip/replace/cancel/close, sukses & error", async () => {
  const env = await basePage();
  try {
    const form = env.$("form-import-zip");
    const fileInput = env.$("input-zip-file");
    const catInput = env.$("input-kategori-zip");
    const defInput = env.$("input-defect-zip");
    const btn = env.$("btn-import-zip-submit");
    const toast = () => env.$("toast-container").textContent;

    // tombol konflik tanpa pending -> tidak melakukan apa-apa
    env.click(env.$("btn-conflict-skip"));
    env.click(env.$("btn-conflict-replace"));
    await env.settle();
    assert.equal(env.xhrs.length, 0);

    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Pilih file export \.zip terlebih dahulu\./);

    setFiles(fileInput, env.makeFile("ekspor.zip", "application/zip"));
    catInput.value = "";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Kategori Produk wajib diisi\./);
    assert.equal(env.xhrs.length, 0);

    // defect kosong -> target_defect auto
    catInput.value = "Produk A";
    defInput.value = "";
    env.fire(form, "submit");
    await env.settle();
    let xhr = env.xhrs.at(-1);
    assert.equal(xhr.url, "/training/import-yolo-zip");
    assert.equal(xhr.body.get("target_defect"), "auto");
    assert.equal(xhr.body.get("conflict_resolution"), "prompt");
    assert.equal(btn.disabled, true);
    assert.match(btn.textContent, /Memproses ZIP\.\.\./);
    xhr.respond(200, {
      success: true,
      has_conflict: true,
      duplicate_count: 2,
      total_operations: 5,
      duplicate_files: ["a.jpg", "b.jpg"],
    });
    await env.settle();
    assert.equal(env.dialogOpen("modal-zip-conflict"), true);
    assert.match(env.$("zip-conflict-desc").textContent, /Ditemukan 2 file.*dari total 5 item/);
    assert.equal(env.$("zip-conflict-list").children.length, 2);
    assert.match(env.$("zip-conflict-list").textContent, /\[DUPLIKAT\] a\.jpg/);
    assert.match(btn.textContent, /Import ZIP/);
    assert.equal(btn.disabled, false);

    // klik skip -> kirim ulang conflict_resolution=skip, sukses, modal tertutup, reset
    env.click(env.$("btn-conflict-skip"));
    await env.settle();
    xhr = env.xhrs.at(-1);
    assert.equal(xhr.body.get("conflict_resolution"), "skip");
    assert.equal(xhr.body.get("target_defect"), "auto");
    xhr.respond(200, { success: true, message: "Impor lewat skip" });
    await env.settle();
    assert.equal(env.dialogOpen("modal-zip-conflict"), false);
    assert.match(toast(), /Impor lewat skip/);
    const datasetCallsAfterSkip = env.fetchCalls.filter((c) => c.url === "/training/datasets").length;

    // target_defect spesifik dan konflik -> replace
    setFiles(fileInput, env.makeFile("ekspor2.zip", "application/zip"));
    catInput.value = "Produk A";
    defInput.value = "Baret";
    env.fire(form, "submit");
    await env.settle();
    xhr = env.xhrs.at(-1);
    assert.equal(xhr.body.get("target_defect"), "Baret");
    xhr.respond(200, {
      has_conflict: true,
      duplicate_count: 1,
      total_operations: 2,
      duplicate_files: ["b.jpg"],
    });
    await env.settle();
    assert.equal(env.dialogOpen("modal-zip-conflict"), true);
    env.click(env.$("btn-conflict-replace"));
    await env.settle();
    xhr = env.xhrs.at(-1);
    assert.equal(xhr.body.get("conflict_resolution"), "replace");
    assert.equal(xhr.body.get("target_defect"), "Baret");
    xhr.respond(200, { success: true, message: "Impor lewat replace" });
    await env.settle();
    assert.equal(env.dialogOpen("modal-zip-conflict"), false);
    assert.match(toast(), /Impor lewat replace/);

    // konflik -> cancel
    setFiles(fileInput, env.makeFile("ekspor3.zip", "application/zip"));
    catInput.value = "Produk A";
    defInput.value = "pemisahan Otomatis";
    env.fire(form, "submit");
    await env.settle();
    xhr = env.xhrs.at(-1);
    assert.equal(xhr.body.get("target_defect"), "auto");
    xhr.respond(200, {
      has_conflict: true,
      duplicate_count: 1,
      total_operations: 1,
      duplicate_files: [],
    });
    await env.settle();
    assert.equal(env.$("zip-conflict-list").children.length, 0);
    env.click(env.$("btn-conflict-cancel"));
    assert.equal(env.dialogOpen("modal-zip-conflict"), false);
    assert.match(toast(), /Impor ZIP dibatalkan\./);
    const xhrCountAfterCancel = env.xhrs.length;
    env.click(env.$("btn-conflict-skip"));
    await env.settle();
    assert.equal(env.xhrs.length, xhrCountAfterCancel);

    // konflik -> close tanpa toast tambahan
    setFiles(fileInput, env.makeFile("ekspor4.zip", "application/zip"));
    catInput.value = "Produk A";
    defInput.value = "auto";
    env.fire(form, "submit");
    await env.settle();
    xhr = env.xhrs.at(-1);
    assert.equal(xhr.body.get("target_defect"), "auto");
    xhr.respond(200, { has_conflict: true, duplicate_count: 0, total_operations: 0, duplicate_files: [] });
    await env.settle();
    env.click(env.$("btn-conflict-close"));
    assert.equal(env.dialogOpen("modal-zip-conflict"), false);
    env.click(env.$("btn-conflict-cancel"));
    await env.settle();

    // sukses tanpa konflik
    setFiles(fileInput, env.makeFile("ekspor5.zip", "application/zip"));
    catInput.value = "Produk A";
    defInput.value = "Baret";
    env.fire(form, "submit");
    await env.settle();
    xhr = env.xhrs.at(-1);
    assert.equal(xhr.body.get("target_defect"), "Baret");
    xhr.respond(200, { success: true, message: "Impor selesai" });
    await env.settle();
    assert.match(toast(), /Impor selesai/);
    assert.ok(env.fetchCalls.filter((c) => c.url === "/training/datasets").length > datasetCallsAfterSkip);

    // sukses false tanpa konflik
    setFiles(fileInput, env.makeFile("ekspor6.zip", "application/zip"));
    catInput.value = "Produk A";
    defInput.value = "Baret";
    env.fire(form, "submit");
    await env.settle();
    env.xhrs.at(-1).respond(200, { success: false, message: "ZIP rusak" });
    await env.settle();
    assert.match(toast(), /ZIP rusak/);

    // XHR error
    setFiles(fileInput, env.makeFile("ekspor7.zip", "application/zip"));
    catInput.value = "Produk A";
    defInput.value = "Baret";
    env.fire(form, "submit");
    await env.settle();
    env.xhrs.at(-1).fail();
    await env.settle();
    assert.match(toast(), /Gagal memproses ZIP: Koneksi terputus saat mengunggah\./);
    assert.match(btn.textContent, /Import ZIP/);
    assert.equal(btn.disabled, false);
  } finally {
    env.close();
  }
});

test("ZIP konflik tanpa elemen modal tetap aman dan tombol konflik tidak error", async () => {
  const env = await basePage();
  try {
    const form = env.$("form-import-zip");
    setFiles(env.$("input-zip-file"), env.makeFile("x.zip", "application/zip"));
    env.$("input-kategori-zip").value = "Produk A";
    env.$("input-defect-zip").value = "";
    env.$("modal-zip-conflict").remove();
    env.fire(form, "submit");
    await env.settle();
    env.xhrs.at(-1).respond(200, {
      has_conflict: true,
      duplicate_count: 1,
      total_operations: 1,
      duplicate_files: ["x.jpg"],
    });
    await env.settle();
    env.$("input-kategori-zip").value = "Produk A";
    env.fire(form, "submit");
    await env.settle();
    env.xhrs.at(-1).respond(200, { success: true, message: "Lanjut impor" });
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Lanjut impor/);

  } finally {
    env.close();
  }
});
