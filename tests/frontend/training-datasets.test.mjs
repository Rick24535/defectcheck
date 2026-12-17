import test from "node:test";
import assert from "node:assert/strict";
import { createEnv } from "./harness.mjs";

const htmlDir = process.env.DC_HTML_DIR;

async function basePage(extra = {}) {
  const routes = new Map([
    ["/training/datasets", { datasets: [] }],
    ["/models/staging", { models: [] }],
    ["/training/state", { running: false }],
  ]);
  if (extra.routes) {
    for (const [k, v] of extra.routes) routes.set(k, v);
  }
  const env = await createEnv("training", { htmlDir, routes });
  await env.settle();
  return env;
}

const SAMPLE_DATASETS = {
  datasets: [
    { name: "Mentah", img_count: 10, label_count: 5, status: "ready_to_split", yolo_ready: true },
    { name: "Produk", img_count: "7", label_count: "2", status: "partially_labeled", yolo_ready: false },
    { name: "Kosong", status: "unlabeled" },
  ],
};

test("loadDatasets: tabel tiga status, badge, dan dropdown target kosong", async () => {
  const env = await basePage({ routes: new Map([["/training/datasets", SAMPLE_DATASETS]]) });
  try {
    const tbody = env.$("dataset-table-body");
    const rows = tbody.querySelectorAll("tr");
    assert.equal(rows.length, 3);
    assert.match(rows[0].textContent, /Mentah/);
    assert.match(rows[0].textContent, /10 gambar/);
    assert.match(rows[0].textContent, /5 label \(\.txt\)/);
    assert.match(rows[0].textContent, /Siap Split/);
    assert.match(rows[0].textContent, /READY \(data\.yaml Ada\)/);
    assert.match(rows[1].textContent, /Label Belum Lengkap/);
    assert.match(rows[1].textContent, /Cek Detail/);
    assert.match(rows[1].textContent, /Belum Diproses/);
    assert.match(rows[1].textContent, /7 gambar/);
    assert.match(rows[2].textContent, /Belum Dilabeli/);
    assert.match(rows[2].textContent, /0 gambar/);
    assert.equal(rows[2].querySelector(".badge-warning").textContent, "Belum Dilabeli");

    // dropdown target: hanya dataset yolo_ready
    const dropdown = env.$("target-dataset-dropdown");
    assert.equal(dropdown.querySelectorAll(".combobox-option").length, 1);
    assert.equal(dropdown.querySelector(".combobox-option").dataset.value, "Mentah");
    assert.match(dropdown.querySelector(".combobox-option").textContent, /Mentah \(10 data\)/);
    assert.equal(env.$("input-target-dataset").placeholder, "-- Pilih Dataset Terproses --");

    // belum ada dataset siap training
    env.routes.set("/training/datasets", {
      datasets: [{ name: "X", img_count: 1, label_count: 0, yolo_ready: false }],
    });
    await env.call("loadDatasets");
    assert.equal(env.$("select-target-dataset").value, "");
    assert.equal(env.$("input-target-dataset").value, "");
    assert.equal(env.$("input-target-dataset").placeholder, "-- Belum ada dataset YOLO (Format data.yaml) --");
    assert.equal(env.$("target-dataset-dropdown").querySelector(".combobox-option").textContent, "Belum ada dataset siap training di folder YOLO/");
  } finally {
    env.close();
  }
});

test("loadDatasets: daftar kosong menampilkan empty state dan error memuat", async () => {
  const env = await basePage();
  try {
    assert.match(env.$("dataset-table-body").textContent, /Belum ada dataset/);

    env.routes.set("/training/datasets", new Error("server mati"));
    await env.call("loadDatasets");
    assert.match(env.$("dataset-table-body").textContent, /Gagal memuat dataset: server mati/);
  } finally {
    env.close();
  }
});

test("fillTargetDatasetDropdown: pilihan aktif yang ada dan yang hilang", async () => {
  const env = await basePage();
  try {
    env.$("select-target-dataset").value = "Mentah";
    env.call("fillTargetDatasetDropdown", SAMPLE_DATASETS.datasets);
    assert.equal(env.$("input-target-dataset").value, "Mentah (10 data)");

    env.$("select-target-dataset").value = "Hilang";
    env.call("fillTargetDatasetDropdown", SAMPLE_DATASETS.datasets);
    assert.equal(env.$("select-target-dataset").value, "");
    assert.equal(env.$("input-target-dataset").value, "");

    // elemen dropdown hilang -> fungsi aman
    env.$("target-dataset-dropdown").remove();
    env.call("fillTargetDatasetDropdown", SAMPLE_DATASETS.datasets);
  } finally {
    env.close();
  }
});

test("aksi baris: dropdown menu, split, augment, reset, hapus, revert, backup, cek label", async () => {
  const env = await basePage({
    routes: new Map([
      ["/training/datasets", SAMPLE_DATASETS],
      ["/training/datasets/Mentah/split", { success: true, message: "Split selesai" }],
      ["/training/datasets/Mentah/reset", { success: true, message: "Reset selesai" }],
      ["/training/datasets/Produk", { success: true, message: "Dihapus" }],
      ["/training/datasets/Mentah", { success: true, message: "Dihapus" }],
      ["/training/datasets/Produk/augment/revert", { success: true, message: "Revert selesai" }],
      ["/training/datasets/Mentah/augment/revert", { success: true, message: "Revert selesai" }],
      ["/training/datasets/Mentah/missing_labels", { success: true, missing: ["a.txt", "b.txt"] }],
      ["/training/datasets/Produk/missing_labels", { success: true, missing: ["a.txt", "b.txt"] }],
    ]),
  });
  try {
    const rows = () => env.$("dataset-table-body").querySelectorAll("tr");

    // dropdown menu buka/tutup dan tutup saat klik luar
    const moreBtn = rows()[0].querySelector(".action-dropdown > button");
    env.click(moreBtn);
    assert.equal(rows()[0].querySelector(".action-dropdown-menu").classList.contains("show"), true);
    env.click(env.doc.body);
    assert.equal(rows()[0].querySelector(".action-dropdown-menu").classList.contains("show"), false);
    env.click(moreBtn);
    // menu lain yang terbuka ditutup saat buka menu berbeda
    const moreBtn2 = rows()[1].querySelector(".action-dropdown > button");
    const menu1 = rows()[0].querySelector(".action-dropdown-menu");
    env.click(moreBtn2);
    assert.equal(menu1.classList.contains("show"), false);
    assert.equal(rows()[1].querySelector(".action-dropdown-menu").classList.contains("show"), true);

    // item menu: backup, revert, reset, delete (stopPropagation + close menu)
    const menu0 = rows()[0].querySelector(".action-dropdown-menu");
    const menuItems = (menu) => menu.querySelectorAll(".action-dropdown-item");
    env.click(menuItems(menu0)[0]); // backup
    assert.equal(menu0.classList.contains("show"), false);

    // split: confirm false lalu true
    env.confirmResult = false;
    env.click(rows()[0].querySelector(".btn-primary"));
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/training/datasets/Mentah/split").length, 0);
    env.confirmResult = true;
    env.click(rows()[0].querySelector(".btn-primary"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Split selesai/);
    assert.equal(env.fetchCalls.some((c) => c.url === "/training/datasets/Mentah/split" && c.options.method === "POST"), true);

    // reset
    env.click(menuItems(menu0)[2]);
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Reset selesai/);
    // revert
    env.click(menuItems(menu0)[1]);
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Revert selesai/);

    // delete dataset
    env.click(menuItems(menu0)[3]);
    await env.settle();
    assert.equal(env.fetchCalls.some((c) => c.url === "/training/datasets/Mentah" && c.options.method === "DELETE"), true);
    assert.match(env.$("toast-container").textContent, /Dihapus/);

    // tombol augment membuka modal
    env.click(rows()[0].querySelectorAll(".action-group > button")[1]);
    assert.equal(env.dialogOpen("modal-augment"), true);
    assert.equal(env.$("modal-augment-dataset-name").textContent, "Mentah");
    assert.equal(env.$("augment-progress-container").style.display, "none");
    assert.equal(env.$("augment-progress-bar").style.width, "0%");
    env.click(env.$("btn-cancel-augment"));
    assert.equal(env.dialogOpen("modal-augment"), false);

    // cek label: ada missing, tidak ada missing, gagal, error
    env.click(rows()[1].querySelector("td:nth-child(4) button"));
    await env.settle();
    assert.equal(env.dialogOpen("modal-missing-labels"), true);
    const list = env.$("missing-labels-list");
    assert.equal(list.style.display, "block");
    assert.match(list.textContent, /\[MISSING\] a\.txt/);
    assert.match(list.textContent, /\[MISSING\] b\.txt/);

    env.routes.set("/training/datasets/Produk/missing_labels", { success: true, missing: [] });
    await env.call("checkMissingLabels", "Produk");
    assert.match(list.textContent, /Semua gambar sudah dianotasi!/);

    env.routes.set("/training/datasets/Produk/missing_labels", { success: false, message: "Folder tidak ada" });
    await env.call("checkMissingLabels", "Produk");
    assert.match(list.textContent, /Gagal: Folder tidak ada/);

    env.routes.set("/training/datasets/Produk/missing_labels", { success: false });
    await env.call("checkMissingLabels", "Produk");
    assert.match(list.textContent, /Gagal: Terjadi kesalahan\./);

    env.routes.set("/training/datasets/Produk/missing_labels", new Error("timeout"));
    await env.call("checkMissingLabels", "Produk");
    assert.match(list.textContent, /Error memuat data: timeout/);

    // elemen modal hilang -> return
    env.$("modal-missing-labels").remove();
    await env.call("checkMissingLabels", "Produk");
  } finally {
    env.close();
  }
});

test("aksi dataset: konfirmasi batal dan error jaringan untuk split, reset, delete, revert", async () => {
  const env = await basePage({
    routes: new Map([
      ["/training/datasets", SAMPLE_DATASETS],
      ["/training/datasets/Mentah/split", new Error("split rusak")],
      ["/training/datasets/Mentah/reset", new Error("reset rusak")],
      ["/training/datasets/Mentah", new Error("hapus rusak")],
      ["/training/datasets/Mentah/augment/revert", new Error("revert rusak")],
    ]),
  });
  try {
    // downloadDatasetBackup tanpa nama
    env.call("downloadDatasetBackup", "");
    env.call("downloadDatasetBackup", "Mentah");

    env.confirmResult = false;
    await env.call("splitSingleDataset", "Mentah");
    await env.call("resetDatasetSplit", "Mentah");
    await env.call("deleteDatasetFull", "Mentah");
    await env.call("revertAugmentDataset", "Mentah");
    assert.equal(env.fetchCalls.filter((c) => ["/training/datasets/Mentah/split", "/training/datasets/Mentah/reset", "/training/datasets/Mentah"].includes(c.url)).length, 0);

    env.confirmResult = true;
    await env.call("splitSingleDataset", "Mentah");
    assert.match(env.$("toast-container").textContent, /Gagal split dataset: split rusak/);
    await env.call("resetDatasetSplit", "Mentah");
    assert.match(env.$("toast-container").textContent, /Gagal me-reset split dataset: reset rusak/);
    await env.call("deleteDatasetFull", "Mentah");
    assert.match(env.$("toast-container").textContent, /Gagal menghapus dataset: hapus rusak/);
    await env.call("revertAugmentDataset", "Mentah");
    assert.match(env.$("toast-container").textContent, /Gagal revert augmentasi: revert rusak/);

    // friendlyErrorMessage atau fallback message saat non-Error
    env.routes.set("/training/datasets/Mentah/split", { __ok: false, __status: 400, __body: { success: false, message: "Ditolak" } });
    await env.call("splitSingleDataset", "Mentah");
    assert.match(env.$("toast-container").textContent, /Ditolak/);
  } finally {
    env.close();
  }
});

test("triggerSplitDatasets: normal, force batal, force sukses, error, tombol refresh", async () => {
  const env = await basePage({
    routes: new Map([
      ["/training/datasets", SAMPLE_DATASETS],
      ["/training/split", { success: true, message: "Semua dibagi" }],
    ]),
  });
  try {
    env.confirmResult = false;
    env.click(env.$("btn-split-datasets-force"));
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/training/split").length, 0);

    env.confirmResult = true;
    env.click(env.$("btn-split-datasets-force"));
    await env.settle();
    const forceCall = env.fetchCalls.filter((c) => c.url === "/training/split").at(-1);
    assert.equal(JSON.parse(forceCall.options.body).force, true);
    assert.match(env.$("toast-container").textContent, /Semua dibagi/);
    assert.equal(env.$("btn-split-datasets").disabled, false);
    assert.equal(env.$("btn-split-datasets-force").disabled, false);

    env.click(env.$("btn-split-datasets"));
    await env.settle();
    const normalCall = env.fetchCalls.filter((c) => c.url === "/training/split").at(-1);
    assert.equal(JSON.parse(normalCall.options.body).force, false);

    env.routes.set("/training/split", new Error("split error"));
    env.click(env.$("btn-split-datasets"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Gagal split dataset: split error/);

    env.click(env.$("btn-refresh-datasets"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Daftar dataset diperbarui\./);
  } finally {
    env.close();
  }
});

test("modal augmentasi: revert/backup tanpa target, tombol download, dan submit sukses dengan polling", async () => {
  let resolvePost;
  const postDeferred = new Promise((resolve) => (resolvePost = resolve));
  const env = await basePage({
    routes: new Map([
      ["/training/datasets", SAMPLE_DATASETS],
      ["/training/datasets/Mentah/augment/status", { percent: 50, current: 5, total: 10, current_file: "a.jpg" }],
      ["/training/datasets/Mentah/augment", () => postDeferred],
      ["/training/datasets/Mentah/augment/revert", { success: true, message: "Revert ok" }],
    ]),
  });
  try {
    // klik tombol modal saat augmentTargetDataset kosong -> tidak melakukan apa-apa
    env.click(env.$("btn-revert-augment-modal"));
    env.click(env.$("btn-download-backup-modal"));
    assert.equal(env.fetchCalls.filter((c) => c.url.includes("/revert")).length, 0);

    // buka modal lalu tombol backup modal mengunduh dataset target
    env.call("openAugmentModal", "Mentah");
    assert.equal(env.$("modal-augment-dataset-name").textContent, "Mentah");
    env.click(env.$("btn-download-backup-modal"));
    assert.equal(env.dialogOpen("modal-augment"), true);

    // tombol revert modal menutup modal lalu memanggil revert
    env.call("openAugmentModal", "Mentah");
    env.click(env.$("btn-revert-augment-modal"));
    await env.settle();
    assert.equal(env.dialogOpen("modal-augment"), false);
    assert.match(env.$("toast-container").textContent, /Revert ok/);

    // submit augmentasi: POST tertunda, interval polling 250ms memperbarui progres
    env.call("openAugmentModal", "Mentah");
    env.$("input-augment-multiplier").value = "3";
    env.click(env.$("btn-submit-augment"));
    await env.settle();
    assert.equal(env.$("btn-submit-augment").disabled, true);
    assert.equal(env.$("augment-progress-container").style.display, "block");
    assert.match(env.$("augment-progress-text").textContent, /Menyiapkan data & backup/);
    await env.tick(250);
    await env.settle();
    assert.equal(env.$("augment-progress-bar").style.width, "50%");
    assert.equal(env.$("augment-progress-percent").textContent, "50%");
    assert.match(env.$("augment-progress-text").textContent, /Memproses gambar 5\/10/);
    assert.equal(env.$("augment-current-file").textContent, "a.jpg");

    const body = JSON.parse(env.fetchCalls.filter((c) => c.url === "/training/datasets/Mentah/augment").at(-1).options.body);
    assert.equal(body.multiplier, 3);
    assert.equal(body.config.flip, true);
    assert.equal(body.config.noise, true);
    assert.equal(body.config.clahe, false);
    assert.equal(body.config.rotate_limit, 15);
    assert.equal(body.config.brightness_limit, 0.2);

    resolvePost({ success: true, message: "Augmentasi berhasil" });
    await env.settle();
    assert.equal(env.$("augment-progress-percent").textContent, "100%");
    assert.equal(env.$("augment-progress-text").textContent, "Augmentasi selesai!");
    assert.match(env.$("toast-container").textContent, /Augmentasi berhasil/);
    assert.equal(env.$("btn-submit-augment").disabled, false);
    assert.match(env.$("btn-submit-augment").textContent, /Mulai Augmentasi/);
    await env.tick(500);
    await env.settle();
    assert.equal(env.dialogOpen("modal-augment"), false);
  } finally {
    env.close();
  }
});

test("submit augmentasi: respons success false dan error jaringan", async () => {
  const env = await basePage({
    routes: new Map([
      ["/training/datasets", SAMPLE_DATASETS],
      [
        "/training/datasets/Mentah/augment/status",
        { percent: 150, current: 1, total: 0, current_file: "" },
      ],
      ["/training/datasets/Mentah/augment", { success: false, message: "Kuota penuh" }],
    ]),
  });
  try {
    env.call("openAugmentModal", "Mentah");
    env.click(env.$("btn-submit-augment"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Kuota penuh/);
    assert.equal(env.$("btn-submit-augment").disabled, false);
    // polling status dengan percent > 100 di-clamp dan total 0 tidak mengubah teks
    await env.tick(250);
    await env.settle();
    assert.equal(env.$("augment-progress-bar").style.width, "100%");

    env.routes.set("/training/datasets/Mentah/augment", new Error("augment rusak"));
    await env.call("openAugmentModal", "Mentah");
    env.click(env.$("btn-submit-augment"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Gagal augmentasi data: augment rusak/);

    // status polling error diabaikan
    env.routes.set("/training/datasets/Mentah/augment/status", new Error("status rusak"));
    env.routes.set("/training/datasets/Mentah/augment", { success: true, message: "Selesai" });
    env.click(env.$("btn-submit-augment"));
    await env.settle();
  } finally {
    env.close();
  }
});
