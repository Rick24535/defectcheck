import test from "node:test";
import assert from "node:assert/strict";
import { createEnv } from "./harness.mjs";

const htmlDir = process.env.DC_HTML_DIR;

async function basePage(extra = {}) {
  const routes = new Map([
    ["/training/datasets", { datasets: [] }],
    ["/models/staging", { models: [] }],
    ["/training/state", { running: false }],
    ["/models/deploy", { success: true, message: "Model dideploy" }],
    ["/models/staging/ModelA", { success: true, message: "Model dihapus" }],
  ]);
  if (extra.routes) {
    for (const [k, v] of extra.routes) routes.set(k, v);
  }
  const env = await createEnv("training", { htmlDir, routes });
  await env.settle();
  return env;
}

const STAGING_MODELS = {
  models: [
    { name: "ModelA", path: "models/ModelA/weights/best.pt" },
    { name: "Model B", path: "models/Model B/weights/best.pt" },
  ],
};

const SAMPLE_RESULT = {
  success: true,
  summary: {
    status: "OVERFITTING",
    status_title: "Overfitting Berat",
    status_desc: "Val loss meningkat.",
    map50: 55,
    map50_95: 40,
    recall: 55,
    precision: 55,
    train_loss: 4,
    val_loss: 5,
    epochs: 10,
  },
  metrics: [
    "results.png",
    "confusion_matrix_normalized.png",
    "confusion_matrix.png",
    "f1_curve.png",
    "pr_curve.png",
    "p_curve.png",
    "r_curve.png",
    "labels.jpg",
    "lain.png",
  ],
};

test("loadStagingModels: daftar kosong, isi baris dan tombol, refresh, error", async () => {
  const env = await basePage();
  try {
    assert.match(env.$("staging-models-table-body").textContent, /Belum ada model di staging/);

    env.click(env.$("btn-refresh-staging-models"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Daftar model staging diperbarui/);

    env.routes.set("/models/staging", STAGING_MODELS);
    await env.call("loadStagingModels");
    const rows = env.$("staging-models-table-body").querySelectorAll("tr");
    assert.equal(rows.length, 2);
    assert.match(rows[0].textContent, /ModelA/);
    assert.match(rows[0].textContent, /models\/ModelA\/weights\/best\.pt/);
    assert.equal(rows[0].querySelectorAll("select option").length, 3);
    assert.equal(rows[0].querySelector("select").value, "pt");

    env.routes.set("/models/staging", new Error("staging rusak"));
    await env.call("loadStagingModels");
    assert.match(env.$("staging-models-table-body").textContent, /Gagal memuat list staging model/);

    // tbody hilang -> return tanpa fetch
    const tbody = env.$("staging-models-table-body");
    tbody.remove();
    const before = env.fetchCalls.length;
    await env.call("loadStagingModels");
    assert.equal(env.fetchCalls.length, before);
  } finally {
    env.close();
  }
});

test("deleteStagingModel: batal, sukses reload, gagal tanpa reload, dan error", async () => {
  const env = await basePage({ routes: new Map([["/models/staging", STAGING_MODELS]]) });
  try {
    env.confirmResult = false;
    await env.call("deleteStagingModel", "ModelA");
    assert.equal(env.fetchCalls.filter((c) => c.url === "/models/staging/ModelA").length, 0);

    env.confirmResult = true;
    await env.call("deleteStagingModel", "ModelA");
    const del = env.fetchCalls.filter((c) => c.url === "/models/staging/ModelA").at(-1);
    assert.equal(del.options.method, "DELETE");
    assert.match(env.$("toast-container").textContent, /Model dihapus/);
    assert.ok(env.fetchCalls.filter((c) => c.url === "/models/staging").length >= 2);

    env.routes.set("/models/staging/ModelA", { success: false, message: "Gagal hapus" });
    const reloads = env.fetchCalls.filter((c) => c.url === "/models/staging").length;
    await env.call("deleteStagingModel", "ModelA");
    assert.equal(env.fetchCalls.filter((c) => c.url === "/models/staging").length, reloads);
    assert.match(env.$("toast-container").textContent, /Gagal hapus/);

    env.routes.set("/models/staging/ModelA", new Error("hapus putus"));
    await env.call("deleteStagingModel", "ModelA");
    assert.match(env.$("toast-container").textContent, /Gagal menghapus model: hapus putus/);
  } finally {
    env.close();
  }
});

test("deployModel: batal prompt, format non-pt, sukses, gagal, error, dan tombol loading", async () => {
  const env = await basePage({ routes: new Map([["/models/staging", STAGING_MODELS]]) });
  try {
    await env.call("loadStagingModels");
    const row = env.$("staging-models-table-body").querySelector("tr");

    // prompt kosong -> tidak ada POST
    env.promptResult = "";
    await env.call("deployModel", "models/ModelA/weights/best.pt", "ModelA", "pt");
    assert.equal(env.fetchCalls.filter((c) => c.url === "/models/deploy").length, 0);

    // klik tombol deploy asli dengan format onnx
    env.promptResult = "NamaBaru";
    const select = row.querySelector("select");
    select.value = "onnx";
    select.dispatchEvent(new env.win.Event("change"));
    const btnDeploy = row.querySelector(".btn-primary");
    env.click(btnDeploy);
    await env.settle();
    const call = env.fetchCalls.filter((c) => c.url === "/models/deploy").at(-1);
    assert.equal(call.options.method, "POST");
    const body = JSON.parse(call.options.body);
    assert.deepEqual(body, {
      path: "models/ModelA/weights/best.pt",
      name: "NamaBaru",
      export_format: "onnx",
    });
    assert.match(env.$("toast-container").textContent, /format \.onnx/);
    assert.match(env.$("toast-container").textContent, /Model dideploy/);
    assert.equal(btnDeploy.disabled, false);

    // respons success false
    env.routes.set("/models/deploy", { success: false, message: "Deploy ditolak" });
    await env.call("deployModel", "p", "d", "engine");
    assert.match(env.$("toast-container").textContent, /Deploy ditolak/);

    // error jaringan + tombol loading
    env.routes.set("/models/deploy", new Error("deploy putus"));
    const btn = env.$("btn-refresh-staging-models");
    await env.call("deployModel", "p", "d", "pt", btn);
    assert.match(env.$("toast-container").textContent, /Gagal deploy model: deploy putus/);
    assert.equal(btn.disabled, false);
  } finally {
    env.close();
  }
});

test("getStatusBadgeColors dan getChartGuide: semua cabang status dan jenis grafik", async () => {
  const env = await basePage();
  try {
    for (const [status, bg, color] of [
      ["OVERFITTING", "#fee2e2", "#991b1b"],
      ["UNDERFITTING", "#fef3c7", "#92400e"],
      ["RECOGNIZING", "#e0f2fe", "#075985"],
      ["SEHAT", "#dcfce7", "#166534"],
    ]) {
      const out = env.call("getStatusBadgeColors", status);
      assert.equal(out.bg, bg);
      assert.equal(out.color, color);
    }

    const s = SAMPLE_RESULT.summary;
    // results.png: overfitting, underfitting, sehat, tanpa summary
    assert.match(env.call("getChartGuide", "results.png", s).desc, /indikasi overfitting/i);
    assert.match(env.call("getChartGuide", "results.png", { ...s, status: "UNDERFITTING" }).desc, /belum cukup konvergen/i);
    assert.match(env.call("getChartGuide", "results.png", { ...s, status: "SEHAT" }).desc, /konvergen seimbang/i);
    assert.match(env.call("getChartGuide", "results.png", null).desc, /tren penurunan fungsi loss/i);

    const kinds = [
      ["confusion_matrix_normalized.png", /Matriks ternormalisasi|Menampilkan rasio persentase/],
      ["confusion_matrix.png", /Distribusi kuantitas|Diagonal utama/],
      ["f1_curve.png", /Rata-rata harmonik|Merepresentasikan keseimbangan harmonik/],
      ["boxf1_curve.png", /Rata-rata harmonik|Merepresentasikan keseimbangan harmonik/],
      ["pr_curve.png", /Area di bawah kurva|Mengilustrasikan trade-off/],
      ["boxpr_curve.png", /Area di bawah kurva|Mengilustrasikan trade-off/],
      ["p_curve.png", /Tingkat presisi|Menunjukkan nilai presisi/],
      ["boxp_curve.png", /Tingkat presisi|Menunjukkan nilai presisi/],
      ["r_curve.png", /cakupan sensitivitas|Menunjukkan sensitivitas/],
      ["boxr_curve.png", /cakupan sensitivitas|Menunjukkan sensitivitas/],
    ];
    for (const [file, pattern] of kinds) {
      assert.match(env.call("getChartGuide", file, s).desc, pattern);
      assert.ok(env.call("getChartGuide", file, null).desc.length > 10);
    }
    assert.match(env.call("getChartGuide", "labels.jpg", s).title, /Distribusi/);
    assert.match(env.call("getChartGuide", "aneh.png", s).desc, /status performa/);
    assert.match(env.call("getChartGuide", "aneh.png", null).desc, /Grafik metrik kuantitatif/);
  } finally {
    env.close();
  }
});

test("viewMetrics: summary semua tingkat, galeri gambar, kosong, gagal, error, dan abort", async () => {
  const env = await basePage();
  try {
    // gagal (success false)
    env.routes.set("/models/M1/metrics", { success: false, message: "Metrik hilang" });
    await env.call("viewMetrics", "M1");
    assert.equal(env.dialogOpen("metrics-modal"), true);
    assert.equal(env.$("metrics-title").textContent, "Analisis & Metrik Model: M1");
    assert.match(env.$("metrics-container").textContent, /Metrik hilang/);

    env.routes.set("/models/M1/metrics", { success: false });
    await env.call("viewMetrics", "M1");
    assert.match(env.$("metrics-container").textContent, /Gagal memuat metrik\./);

    // error jaringan
    env.routes.set("/models/M1/metrics", new Error("db error"));
    await env.call("viewMetrics", "M1");
    assert.match(env.$("metrics-container").textContent, /Gagal memuat metrik: db error/);

    // AbortError -> tetap menampilkan loading, tanpa pesan error
    const abortErr = new Error("aborted");
    abortErr.name = "AbortError";
    env.routes.set("/models/M1/metrics", abortErr);
    await env.call("viewMetrics", "M1");
    assert.match(env.$("metrics-container").textContent, /Memuat analisis & metrik model/);

    // sukses 1: overfitting + seluruh galeri
    env.routes.set("/models/M1/metrics", SAMPLE_RESULT);
    await env.call("viewMetrics", "M1");
    const c = env.$("metrics-container");
    assert.match(c.textContent, /Status Evaluasi & Diagnostik Model/);
    assert.match(c.textContent, /Overfitting Berat/);
    assert.match(c.textContent, /Val loss meningkat/);
    assert.match(c.textContent, /Rendah \/ Kurang/);
    assert.match(c.textContent, /Kritis \(Banyak Lolos\)/);
    assert.match(c.textContent, /Rendah \(Banyak False Alarm\)/);
    assert.match(c.textContent, /Indikasi Overfitting/);
    const badge = c.querySelector(".badge");
    assert.match(badge.className, /badge-danger/);
    assert.match(badge.textContent, /Overfitting Berat/);
    const imgs = c.querySelectorAll("img");
    assert.equal(imgs.length, 9);
    assert.equal(imgs[0].getAttribute("src"), "/models/M1/results.png");
    assert.equal(imgs[0].alt, "results.png");

    // sukses 2: underfitting, threshold moderat
    env.routes.set("/models/M2/metrics", {
      success: true,
      summary: {
        status: "UNDERFITTING",
        status_title: "Underfitting",
        status_desc: "Terlalu singkat.",
        map50: 70,
        map50_95: 50,
        recall: 70,
        precision: 70,
        train_loss: 4,
        val_loss: 4.1,
        epochs: 5,
      },
      metrics: ["results.png"],
    });
    await env.call("viewMetrics", "M2");
    assert.match(c.textContent, /Moderat \(Perlu Data\)/);
    assert.match(c.textContent, /Cukup \(Ada Lolos\)/);
    assert.match(c.textContent, /Moderat \(Ada False Alarm\)/);
    assert.match(c.textContent, /Indikasi Underfitting/);
    assert.match(c.querySelector(".badge").className, /badge-warning/);

    // sukses 3: recognizing, threshold 80-90, loss default
    env.routes.set("/models/M3/metrics", {
      success: true,
      summary: {
        status: "RECOGNIZING",
        status_title: "Sedang Belajar",
        map50: 85,
        map50_95: 60,
        recall: 85,
        precision: 85,
        train_loss: 1,
        val_loss: 1.1,
        epochs: 20,
      },
      metrics: [],
    });
    await env.call("viewMetrics", "M3");
    assert.match(c.textContent, /Standar Industri Baik/);
    assert.match(c.textContent, /Baik & Stabil/);
    assert.match(c.textContent, /Akurat & Terpercaya/);
    assert.match(c.textContent, /Konvergen Stabil/);
    assert.match(c.querySelector(".badge").className, /badge-info/);
    assert.equal(c.querySelectorAll("img").length, 0);

    // sukses 4: sehat, threshold >=90, konvergen moderat
    env.routes.set("/models/M4/metrics", {
      success: true,
      summary: {
        status: "SEHAT",
        status_title: "Sempurna",
        status_desc: "",
        map50: 95,
        map50_95: 80,
        recall: 95,
        precision: 95,
        train_loss: 1,
        val_loss: 2,
        epochs: 50,
      },
    });
    await env.call("viewMetrics", "M4");
    assert.match(c.textContent, /Sangat Optimal/);
    assert.match(c.textContent, /Sangat Tinggi/);
    assert.match(c.textContent, /Sangat Murni/);
    assert.match(c.textContent, /Konvergen Moderat/);
    assert.match(c.querySelector(".badge").className, /badge-success/);

    // sukses 5: status non-overfit tetapi train_loss > 3 (underfit branch kedua)
    env.routes.set("/models/M5/metrics", {
      success: true,
      summary: {
        status: "SEHAT",
        status_title: "Evaluasi",
        map50: 80,
        map50_95: 70,
        recall: 80,
        precision: 80,
        train_loss: 3.5,
        val_loss: 3.6,
        epochs: 30,
      },
    });
    await env.call("viewMetrics", "M5");
    assert.match(c.textContent, /Indikasi Underfitting/);

    // sukses tanpa summary dan tanpa metrik -> pesan kosong
    env.routes.set("/models/M6/metrics", { success: true });
    await env.call("viewMetrics", "M6");
    assert.match(c.textContent, /Tidak ada gambar metrik atau data CSV/);
  } finally {
    env.close();
  }
});

test("export laporan PDF: tanpa data, dengan grafik, tanpa ringkasan, dan print gagal", async () => {
  const env = await basePage();
  try {
    // belum ada metrik
    env.click(env.$("btn-export-metrics-pdf"));
    assert.match(env.$("toast-container").textContent, /Data metrik belum selesai dimuat/);
    assert.equal(env.doc.querySelector("iframe"), null);

    // muat ringkasan + grafik
    env.routes.set("/models/M1/metrics", SAMPLE_RESULT);
    await env.call("viewMetrics", "M1");
    env.click(env.$("btn-export-metrics-pdf"));
    assert.match(env.$("toast-container").textContent, /Menyiapkan dokumen laporan PDF/);
    const iframe = env.doc.querySelector("iframe");
    assert.ok(iframe);
    assert.match(iframe.contentWindow.document.documentElement.innerHTML, /Overfitting Berat/);
    assert.match(iframe.contentWindow.document.documentElement.innerHTML, /LAPORAN EVALUASI/);

    // picu onload -> print, tunggu 500ms lalu 3000ms hapus iframe
    iframe.onload();
    await env.tick(500);
    await env.tick(3000);
    assert.equal(env.doc.contains(iframe), false);

    // print gagal -> log error dan tetap hapus iframe
    env.routes.set("/models/M2/metrics", {
      success: true,
      summary: { status: "SEHAT" },
      metrics: [],
    });
    await env.call("viewMetrics", "M2");
    env.click(env.$("btn-export-metrics-pdf"));
    const iframe2 = env.doc.querySelector("iframe");
    assert.ok(iframe2);
    assert.match(iframe2.contentWindow.document.documentElement.innerHTML, /Evaluasi Model/);
    iframe2.contentWindow.print = () => {
      throw new Error("print dilarang");
    };
    iframe2.onload();
    await env.tick(500);
    assert.ok(env.logs.error.some((m) => m.includes("Print failed")));
    await env.tick(3000);
    assert.equal(env.doc.contains(iframe2), false);

    // iframe sudah dilepas manual sebelum timer hapus -> bersih tanpa error
    env.click(env.$("btn-export-metrics-pdf"));
    const iframe3 = env.doc.querySelector("iframe");
    iframe3.onload();
    await env.tick(500);
    iframe3.remove();
    await env.tick(3000);
    assert.equal(env.doc.querySelector("iframe"), null);

    // metrik ringkasan kosong (s = {}) -> cabang fallback "-" dieksekusi
    env.routes.set("/models/M3/metrics", { success: true, summary: {}, metrics: [] });
    await env.call("viewMetrics", "M3");
    env.click(env.$("btn-export-metrics-pdf"));
    const iframe4 = env.doc.querySelector("iframe");
    assert.ok(iframe4);
    iframe4.onload();
    await env.tick(500);
    await env.tick(3000);
    assert.equal(env.doc.contains(iframe4), false);
  } finally {
    env.close();
  }
});

test("tombol tutup modal metrik", async () => {
  const env = await basePage();
  try {
    env.call("viewMetrics", "M1");
    env.routes.set("/models/M1/metrics", { success: true });
    await env.settle();
    env.click(env.$("metrics-modal-close"));
    assert.equal(env.dialogOpen("metrics-modal"), false);
  } finally {
    env.close();
  }
});
