import test from "node:test";
import assert from "node:assert/strict";
import { createEnv } from "./harness.mjs";

const htmlDir = process.env.DC_HTML_DIR;

function initFetch(env) {
  env.onFetch = async (url) => {
    if (url.startsWith("/realtime/status")) {
      return { running: false, fps: 0, device: "cpu", device_name: "CPU", detections: [], conf: 0.25 };
    }
    if (url.startsWith("/realtime/cameras")) return { cameras: [] };
    return { success: true, message: "OK" };
  };
}

function page(extra = {}) {
  return createEnv("inference", {
    htmlDir,
    routes: new Map([
      ["/realtime/status", { running: false, fps: 0, device: "cpu", device_name: "CPU", detections: [], conf: 0.25 }],
    ]),
    ...extra,
  });
}

test("toggleSourceInput menampilkan grup sesuai sumber dan fallback webcam", async () => {
  const env = await page();
  try {
    const radios = env.$$('input[name="source_type"]');
    assert.ok(radios.length >= 3);
    const setSource = (value) => {
      radios.forEach((r) => (r.checked = r.value === value));
      env.call("toggleSourceInput");
    };
    setSource("video");
    assert.equal(env.$("group-video-input").style.display, "block");
    assert.equal(env.$("group-webcam-input").style.display, "none");
    assert.equal(env.$("btn-start-cam").textContent, "Mulai Stream");
    setSource("image");
    assert.equal(env.$("group-image-input").style.display, "block");
    assert.equal(env.$("btn-start-cam").textContent, "Deteksi Gambar");
    radios.forEach((r) => (r.checked = false));
    env.call("toggleSourceInput");
    assert.equal(env.$("group-webcam-input").style.display, "block");
    assert.equal(env.$("btn-start-cam").textContent, "Mulai Stream");

    // elemen grup dihapus -> tidak melempar
    env.$("group-webcam-input").remove();
    env.$("group-video-input").remove();
    env.$("group-image-input").remove();
    env.$("btn-start-cam").remove();
    setSource("image");
  } finally {
    env.close();
  }
});

test("updateDeviceBadge: CUDA FP16, CPU, tanpa data, dan DOM hilang", async () => {
  const env = await page();
  try {
    const badge = env.$("cam-device-badge");
    env.call("updateDeviceBadge", null);
    env.call("updateDeviceBadge", {});
    env.call("updateDeviceBadge", { device: "cuda:0", device_name: "NVIDIA GeForce RTX 4060 Laptop GPU", half: true });
    assert.equal(badge.textContent, "GPU: RTX 4060 (FP16)");
    assert.equal(badge.className, "badge badge-success");
    assert.match(badge.title, /NVIDIA GeForce RTX 4060 Laptop GPU \(FP16\)/);
    // teks sama -> tidak ditulis ulang; half false FP32
    env.call("updateDeviceBadge", { device: "cuda", device_name: "NVIDIA", half: false });
    assert.equal(badge.textContent, "GPU: NVIDIA (FP32)");
    env.call("updateDeviceBadge", { device: "cuda", half: false });
    assert.equal(badge.textContent, "GPU: CUDA GPU (FP32)");
    env.call("updateDeviceBadge", { device: "cpu", device_name: "Intel i7", half: false });
    assert.equal(badge.textContent, "CPU MODE (Lambat)");
    assert.equal(badge.className, "badge badge-warning");
    assert.match(badge.title, /Intel i7/);
    env.call("updateDeviceBadge", { device: "cpu", half: true });
    assert.equal(badge.textContent, "CPU MODE (Lambat)");

    badge.remove();
    env.call("updateDeviceBadge", { device: "cpu" });
  } finally {
    env.close();
  }
});

test("ganti model: sukses memperbarui badge dan gagal menampilkan toast", async () => {
  const env = await page({
    onFetch: async (url) => {
      if (url.startsWith("/realtime/status")) return { running: false, device: "cpu", detections: [], conf: 0.25 };
      if (url === "/model") {
        return { success: true, message: "Model aktif diganti", device: "cuda:0", device_name: "NVIDIA RTX 3050", half: true };
      }
      return { success: true, message: "OK" };
    },
  });
  try {
    const select = env.$("select-model");
    env.change(select, "yolo11n.pt");
    await env.settle();
    assert.equal(env.$("cam-device-badge").textContent, "GPU: RTX 3050 (FP16)");
    assert.match(env.$("toast-container").textContent, /Model aktif diganti/);
    const call = env.fetchCalls.find((c) => c.url === "/model");
    assert.equal(call.options.method, "POST");
    assert.ok(call.options.body instanceof env.win.FormData);

    env.onFetch = async () => new Error("putus");
    env.change(select, "yolo11s.pt");
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Gagal mengubah model: putus/);
  } finally {
    env.close();
  }
});

test("scanCameras: daftar kamera, kosong, error, dan select hilang", async () => {
  const env = await page();
  try {
    env.routes.set("/realtime/cameras", { cameras: [{ id: 0, name: "Kamera A" }, { id: 1, name: "Kamera B" }] });
    await env.call("scanCameras");
    const select = env.$("select-camera-device");
    assert.equal(select.options.length, 2);
    assert.match(select.innerHTML, /Kamera A/);
    assert.match(env.$("toast-container").textContent, /Ditemukan 2 perangkat kamera/);

    env.routes.set("/realtime/cameras", { cameras: [] });
    await env.call("scanCameras");
    assert.match(select.innerHTML, /Kamera 0 \(Default USB Cam\)/);
    assert.match(env.$("toast-container").textContent, /Tidak ada perangkat kamera baru/);

    env.onFetch = async () => new Error("kamera error");
    await env.call("scanCameras");
    assert.ok(env.logs.warn.some((l) => l.includes("Gagal scan kamera")));
    assert.equal(env.$("btn-scan-cameras").disabled, false);

    select.remove();
    await env.call("scanCameras");
  } finally {
    env.close();
  }
});

test("threshold confidence/IoU: debounce 250ms, label, save angka, dan error", async () => {
  const env = await page();
  try {
    const conf = env.$("input-conf-threshold");
    const iou = env.$("input-iou-threshold");
    conf.value = "0.55";
    iou.value = "0.7";
    env.input(conf);
    env.input(iou);
    assert.equal(env.$("conf-val-display").textContent, "55%");
    assert.equal(env.$("iou-val-display").textContent, "70%");
    await env.tick(100);
    assert.equal(env.fetchCalls.filter((c) => c.url === "/realtime/config").length, 0);
    // ubah lagi -> timer sebelumnya dibatalkan
    conf.value = "0.6";
    env.input(conf);
    await env.tick(250);
    const configCalls = env.fetchCalls.filter((c) => c.url === "/realtime/config");
    assert.equal(configCalls.length, 1);
    const body = JSON.parse(configCalls[0].options.body);
    assert.equal(body.conf, 0.6);
    assert.equal(body.iou, 0.7);

    env.onFetch = async (url) => {
      if (url === "/realtime/config") throw new Error("config gagal");
      return { running: false, device: "cpu", detections: [], conf: 0.25 };
    };
    conf.value = "0.7";
    env.input(conf);
    await env.tick(250);
    assert.ok(env.logs.warn.some((l) => l.includes("Gagal update config")));

    conf.remove();
    iou.value = "0.8";
    env.call("updateThresholds");
  } finally {
    env.close();
  }
});

test("ekspor log CSV: sukses, HTTP error JSON/non-JSON, dan error jaringan", async () => {
  const env = await page();
  try {
    env.onFetch = async (url) => {
      if (url === "/realtime/export_log") {
        return { ok: true, status: 200, blob: async () => new Blob(["a,b\n"]) };
      }
      return { running: false, device: "cpu", detections: [], conf: 0.25 };
    };
    env.click(env.$("btn-export-log"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Log deteksi berhasil diunduh/);
    assert.equal(env.$("btn-export-log").disabled, false);

    env.onFetch = async (url) => {
      if (url === "/realtime/export_log") return { __ok: false, __status: 404, message: "Log belum ada" };
      return { running: false, device: "cpu", detections: [], conf: 0.25 };
    };
    env.click(env.$("btn-export-log"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Log belum ada/);

    env.onFetch = async (url) => {
      if (url === "/realtime/export_log") return { __ok: false, __status: 500, __body: {}, message: "" };
      return { running: false, device: "cpu", detections: [], conf: 0.25 };
    };
    env.click(env.$("btn-export-log"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /HTTP Error 500/);

    env.onFetch = async (url) => {
      if (url === "/realtime/export_log") throw new Error("jaringan mati");
      return { running: false, device: "cpu", detections: [], conf: 0.25 };
    };
    env.click(env.$("btn-export-log"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Gagal mengekspor log: jaringan mati/);
  } finally {
    env.close();
  }
});

test("hapus log: konfirmasi ditolak, sukses, dan gagal", async () => {
  const env = await page();
  try {
    env.confirmResult = false;
    env.click(env.$("btn-clear-log"));
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/realtime/clear_log").length, 0);

    env.confirmResult = true;
    env.routes.set("/realtime/clear_log", { success: true, message: "Log dibersihkan" });
    env.click(env.$("btn-clear-log"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Log dibersihkan/);
    const call = env.fetchCalls.find((c) => c.url === "/realtime/clear_log");
    assert.equal(call.options.method, "POST");

    env.onFetch = async (url) => {
      if (url === "/realtime/clear_log") throw new Error("gagal hapus");
      return { running: false, device: "cpu", detections: [], conf: 0.25 };
    };
    env.click(env.$("btn-clear-log"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Gagal membersihkan log: gagal hapus/);
  } finally {
    env.close();
  }
});

test("hapus video terpilih: validasi, batal, sukses hapus option, gagal", async () => {
  const env = await page();
  try {
    const select = env.$("input-video-file");
    env.click(env.$("btn-delete-selected-video"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Pilih berkas video/);

    const opt = env.doc.createElement("option");
    opt.value = "video satu.mp4";
    opt.textContent = "video satu.mp4";
    select.appendChild(opt);
    select.value = "video satu.mp4";

    env.confirmResult = false;
    env.click(env.$("btn-delete-selected-video"));
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url.startsWith("/uploads/")).length, 0);
    assert.ok(select.querySelector('option[value="video dua.mp4"]') || select.querySelector('option[value="video satu.mp4"]'));

    env.confirmResult = true;
    env.routes.set("/uploads/video%20satu.mp4", { success: true, message: "Video dihapus" });
    env.click(env.$("btn-delete-selected-video"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Video dihapus/);
    assert.equal(select.querySelector('option[value="video satu.mp4"]'), null);

    // sukses false -> option tetap
    opt.value = "video dua.mp4";
    opt.textContent = "video dua.mp4";
    select.appendChild(opt);
    select.value = "video dua.mp4";
    env.routes.set("/uploads/video%20dua.mp4", { success: false, message: "Tidak boleh" });
    env.click(env.$("btn-delete-selected-video"));
    await env.settle();
    assert.ok(select.querySelector("option"));

    env.onFetch = async (url) => {
      if (url.startsWith("/uploads/")) throw new Error("delete gagal");
      return { running: false, device: "cpu", detections: [], conf: 0.25 };
    };
    env.click(env.$("btn-delete-selected-video"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Gagal menghapus video: delete gagal/);

    select.remove();
    env.click(env.$("btn-delete-selected-video"));
    await env.settle();
  } finally {
    env.close();
  }
});

test("runImageInference: tanpa file, sukses GPU + stop stream lama, varian CPU/tanpa ms, error", async () => {
  const env = await page();
  try {
    await env.call("runImageInference");
    assert.match(env.$("toast-container").textContent, /Pilih berkas gambar terlebih dahulu/);

    const fileInput = env.$("input-inference-image");
    const file = env.makeFile("contoh.jpg", "image/jpeg");
    Object.defineProperty(fileInput, "files", { configurable: true, value: [file] });

    env.eval("realtimeRunning = true");
    env.routes.set("/realtime/stop", { success: true, message: "stop" });
    env.routes.set("/realtime/predict-image", () => ({
      success: true,
      message: "1 cacat ditemukan",
      image_base64: "data:image/jpeg;base64,AAA",
      device: "cuda:0",
      device_name: "NVIDIA RTX 3050",
      half: true,
      inference_ms: 42,
      model_name: "yolo11n.pt",
      conf: 0.4,
      detections: [
        { class: "Bocor", confidence: 91 },
        { class: "Bocor", confidence: 60 },
        { class: "Retak", confidence: 55 },
      ],
    }));
    await env.call("runImageInference");
    assert.equal(env.$("mjpeg-stream").style.display, "block");
    assert.equal(env.$("mjpeg-stream").getAttribute("src"), "data:image/jpeg;base64,AAA");
    assert.equal(env.$("mjpeg-placeholder").style.display, "none");
    assert.equal(env.$("cam-status-badge").textContent, "IMAGE");
    assert.equal(env.$("cam-status-badge").className, "badge badge-info");
    assert.equal(env.$("cam-fps").textContent, "STATIC · 42 ms");
    assert.match(env.$("detection-meta").textContent, /Model: yolo11n\.pt · GPU \(NVIDIA RTX 3050\) · 42 ms/);
    assert.match(env.$("detection-meta").textContent, /Ambang conf: 40%/);
    assert.match(env.$("detection-meta").textContent, /Gambar: contoh\.jpg/);
    assert.match(env.$("detections-table-body").textContent, /Bocor/);
    assert.match(env.$("toast-container").textContent, /1 cacat ditemukan/);
    assert.equal(env.eval("realtimeRunning"), false);
    // stream lama dihentikan
    assert.equal(env.fetchCalls.some((c) => c.url === "/realtime/stop"), true);

    // CPU, tanpa inference_ms, tanpa model/base64
    env.routes.set("/realtime/predict-image", {
      success: true,
      message: "Selesai",
      device: "cpu",
      device_name: "",
      conf: 0,
      detections: [],
    });
    env.eval("realtimeRunning = false");
    await env.call("runImageInference");
    assert.equal(env.$("cam-fps").textContent, "STATIC");
    assert.match(env.$("detection-meta").textContent, /Model: - · CPU · Ambang conf: 25% · Gambar: contoh\.jpg/);

    // error jaringan
    env.onFetch = async () => new Error("predict putus");
    await env.call("runImageInference");
    assert.match(env.$("toast-container").textContent, /Gagal mendeteksi gambar: predict putus/);

    // stop lama gagal tetap lanjut prediksi
    env.onFetch = async (url) => {
      if (url === "/realtime/stop") return new Error("stop error");
      return { success: true, message: "ok", detections: [] };
    };
    env.eval("realtimeRunning = true");
    await env.call("runImageInference");
  } finally {
    env.close();
  }
});

test("tombol start kamera/video: validasi sumber, sukses, gagal, dan error", async () => {
  const env = await page();
  try {
    const btn = env.$("btn-start-cam");
    const radios = env.$$('input[name="source_type"]');
    const setSource = (value) => radios.forEach((r) => (r.checked = r.value === value));

    // image -> delegasi ke runImageInference tanpa file
    setSource("image");
    env.click(btn);
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Pilih berkas gambar terlebih dahulu/);

    // video tanpa file
    setSource("video");
    env.$("input-video-file").value = "";
    env.click(btn);
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Silakan pilih berkas video terlebih dahulu/);

    // video dengan file
    const opt = env.doc.createElement("option");
    opt.value = "video1.mp4";
    opt.textContent = "video1.mp4";
    env.$("input-video-file").appendChild(opt);
    env.$("input-video-file").value = "video1.mp4";
    env.routes.set("/realtime/start", { success: true, message: "Stream mulai" });
    env.click(btn);
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Stream mulai/);
    assert.match(env.$("mjpeg-stream").getAttribute("src"), /\/video_feed\?t=/);
    assert.equal(env.$("cam-status-badge").textContent, "ONLINE");
    assert.ok(env.eventSources.length >= 1);
    const startCall = env.fetchCalls.filter((c) => c.url === "/realtime/start").at(-1);
    assert.equal(startCall.options.body.get("camera_id"), "video1.mp4");

    // webcam memakai select camera
    setSource("webcam");
    env.$("select-camera-device").innerHTML = '<option value="2">Cam 2</option>';
    env.$("select-camera-device").value = "2";
    env.routes.set("/realtime/start", { success: false, message: "Kamera sibuk" });
    env.click(btn);
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Kamera sibuk/);
    const camCall = env.fetchCalls.filter((c) => c.url === "/realtime/start").at(-1);
    assert.equal(camCall.options.body.get("camera_id"), "2");

    // select camera tanpa value -> default 0
    env.$("select-camera-device").innerHTML = "";
    env.routes.set("/realtime/start", { success: false, message: "Wow" });
    env.click(btn);
    await env.settle();
    const camCall0 = env.fetchCalls.filter((c) => c.url === "/realtime/start").at(-1);
    assert.equal(camCall0.options.body.get("camera_id"), "0");

    // error
    env.onFetch = async () => new Error("start gagal");
    env.click(btn);
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Gagal memulai kamera: start gagal/);

    // stop sukses & error
    env.onFetch = async (url) => {
      if (url === "/realtime/stop") return { success: true, message: "Dihentikan" };
      return { running: false, device: "cpu", detections: [], conf: 0.25 };
    };
    env.click(env.$("btn-stop-cam"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Dihentikan/);
    assert.equal(env.$("cam-status-badge").textContent, "OFFLINE");

    env.onFetch = async (url) => {
      if (url === "/realtime/stop") return new Error("stop gagal");
      return { running: false, device: "cpu", detections: [], conf: 0.25 };
    };
    env.click(env.$("btn-stop-cam"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Gagal menghentikan kamera: stop gagal/);
  } finally {
    env.close();
  }
});

test("startMJPEGStream tanpa EventSource memakai polling, startRealtimeStatusSSE menangani error/throw", async () => {
  const env = await page();
  try {
    env.win.EventSource = undefined;
    env.call("startMJPEGStream");
    assert.equal(env.eval("realtimeRunning"), true);
    assert.ok(env.eval("statusPollInterval"));
    assert.equal(env.$("cam-status-badge").textContent, "ONLINE");
    // panggil lagi: interval tidak digandakan
    const intervalId = env.eval("statusPollInterval");
    env.call("startMJPEGStream");
    assert.equal(env.eval("statusPollInterval"), intervalId);

    env.call("stopMJPEGStream");
    assert.equal(env.eval("statusPollInterval"), null);
    assert.equal(env.eval("realtimeRunning"), false);
    assert.equal(env.$("mjpeg-stream").style.display, "none");
    assert.equal(env.$("mjpeg-placeholder").style.display, "block");
    assert.equal(env.$("mjpeg-stream").hasAttribute("src"), false);
    assert.equal(env.$("cam-status-badge").textContent, "OFFLINE");
    assert.equal(env.$("cam-fps").textContent, "0.0 FPS");
  } finally {
    env.close();
  }

  // EventSource konstruksi melempar -> fallback polling
  const env2 = await page();
  try {
    env2.win.EventSource = class {
      constructor() {
        throw new Error("SSE mati");
      }
    };
    env2.eval("realtimeRunning = true");
    env2.call("startRealtimeStatusSSE");
    assert.equal(env2.eval("statusEventSource"), null);
    assert.ok(env2.eval("statusPollInterval"));
    env2.call("stopMJPEGStream");
  } finally {
    env2.close();
  }

  // EventSource: onmessage, hidden, JSON rusak, onerror -> polling
  const env3 = await page();
  try {
    env3.call("startMJPEGStream");
    assert.equal(env3.eventSources.length, 1);
    const es = env3.eventSources[0];
    env3.routes.set("/realtime/status", {
      running: true,
      fps: 12.5,
      inference_ms: 30,
      device: "cpu",
      device_name: "Intel",
      model_name: "yolo11n.pt",
      conf: 0.3,
      detections: [{ class: "Bocor", confidence: 90 }],
    });
    // data kosong diabaikan
    es.onmessage({});
    es.onmessage({ data: "" });
    es.emitMessage("bukan json");
    assert.ok(env3.logs.warn.some((l) => l.includes("Gagal parse SSE status realtime")));
    // hidden + running true -> diabaikan
    env3.hidden = true;
    es.emitMessage({ running: true, fps: 1 });
    assert.notEqual(env3.$("cam-fps").textContent, "1 FPS");
    // hidden + running false -> diterapkan
    es.emitMessage({ running: false, fps: 2 });
    assert.equal(env3.$("cam-status-badge").textContent, "OFFLINE");
    env3.hidden = false;
    env3.call("startMJPEGStream");
    assert.equal(env3.eventSources.length, 2);
    const es2 = env3.eventSources[1];
    env3.eval("realtimeRunning = true");
    es2.emitMessage({
      running: true,
      fps: 12.5,
      inference_ms: 30,
      device: "cpu",
      device_name: "Intel",
      model_name: "yolo11n.pt",
      conf: 0.3,
      detections: [{ class: "Bocor", confidence: 90 }, { class: "Bocor", confidence: 50 }],
    });
    assert.equal(env3.$("cam-fps").textContent, "12.5 FPS · 30 ms");
    assert.equal(env3.$("cam-status-badge").textContent, "ONLINE");
    assert.match(env3.$("detection-meta").textContent, /Model: yolo11n\.pt · Intel · 30 ms · Ambang conf: 30%/);
    assert.match(env3.$("detection-meta").textContent, /Diperbarui/);
    assert.match(env3.$("detections-table-body").textContent, /Bocor/);
    // onerror menutup SSE dan mulai polling
    es2.onerror();
    assert.equal(es2.closed, true);
    assert.equal(env3.eval("statusEventSource"), null);
    assert.ok(env3.eval("statusPollInterval"));
    // onerror kedua saat source sudah null tidak menggandakan
    es2.onerror();
    env3.call("stopMJPEGStream");
  } finally {
    env3.close();
  }
});

test("applyRealtimeStatusData: berhenti dengan last_error, CPU/CUDA, tanpa data, dan elemen hilang", async () => {
  const env = await page();
  try {
    env.call("applyRealtimeStatusData", { running: false, last_error: "Kamera dicabut" });
    assert.match(env.$("toast-container").textContent, /Kamera dicabut/);
    assert.equal(env.$("cam-status-badge").textContent, "OFFLINE");

    env.eval("realtimeRunning = true");
    env.call("applyRealtimeStatusData", {
      running: true,
      fps: 8,
      device: "cuda:0",
      device_name: "NVIDIA RTX",
      half: true,
      model_name: "",
      conf: 0,
      detections: [],
    });
    assert.equal(env.$("cam-status-badge").textContent, "ONLINE");
    assert.equal(env.$("cam-status-badge").className, "badge badge-success");
    assert.equal(env.$("cam-fps").textContent, "8 FPS");
    assert.match(env.$("detection-meta").textContent, /Model: - · GPU \(NVIDIA RTX\) · Ambang conf: 25%/);
    assert.match(env.$("detections-table-body").textContent, /Tidak ada objek defek terdeteksi/);

    // badge sudah ONLINE + meta sama -> tidak ditulis ulang
    env.call("applyRealtimeStatusData", { running: true, fps: 8, device: "cuda:0", device_name: "NVIDIA RTX", model_name: "", conf: 0, detections: [] });
    assert.equal(env.$("cam-status-badge").textContent, "ONLINE");

    // device_name kosong pada cuda
    env.call("applyRealtimeStatusData", { running: true, fps: 0, device: "cuda", model_name: "m", conf: 0.5, detections: [] });
    assert.match(env.$("detection-meta").textContent, /GPU \(CUDA\)/);
    // device_name kosong pada cpu
    env.call("applyRealtimeStatusData", { running: true, fps: 0, device: "cpu", model_name: "m", detections: [] });
    assert.match(env.$("detection-meta").textContent, /CPU/);

    // elemen hilang -> aman
    env.$("cam-status-badge").remove();
    env.$("cam-fps").remove();
    env.$("detection-meta").remove();
    env.call("applyRealtimeStatusData", { running: true, device: "cpu", detections: [] });
    env.$("detections-table-body").remove();
    env.call("updateDetectionsTable", [{ class: "X", confidence: 80 }]);
  } finally {
    env.close();
  }
});

test("pollRealtimeStatus: tab tersembunyi, sukses, dan gagal menandai TERPUTUS", async () => {
  const env = await page();
  try {
    env.hidden = true;
    await env.call("pollRealtimeStatus");
    assert.equal(env.fetchCalls.filter((c) => c.url === "/realtime/status").length, 1);

    env.hidden = false;
    env.routes.set("/realtime/status", { running: true, fps: 5, device: "cpu", detections: [], conf: 0.25 });
    await env.call("pollRealtimeStatus");
    assert.equal(env.$("cam-status-badge").textContent, "ONLINE");
    assert.equal(env.$("cam-fps").textContent, "5 FPS");

    env.onFetch = async (url) => {
      if (url === "/realtime/status") throw new Error("server mati");
      return { success: true };
    };
    await env.call("pollRealtimeStatus");
    assert.equal(env.$("cam-status-badge").textContent, "TERPUTUS");
    assert.equal(env.$("cam-status-badge").className, "badge badge-danger");
    assert.ok(env.logs.warn.some((l) => l.includes("Error polling status")));

    env.$("cam-status-badge").remove();
    await env.call("pollRealtimeStatus");
  } finally {
    env.close();
  }
});

test("visibilitychange: poll saat kembali aktif sesuai kondisi stream", async () => {
  const env = await page();
  try {
    env.routes.set("/realtime/status", { running: true, fps: 5, device: "cpu", detections: [], conf: 0.25 });
    env.eval("realtimeRunning = true");
    env.hidden = false;
    env.doc.dispatchEvent(new env.win.Event("visibilitychange"));
    await env.settle();
    const callsBefore = env.fetchCalls.filter((c) => c.url === "/realtime/status").length;
    // tanpa interval & dengan statusEventSource -> tidak poll
    env.eval("statusEventSource = { close() {} }");
    env.eval("statusPollInterval = null");
    env.doc.dispatchEvent(new env.win.Event("visibilitychange"));
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/realtime/status").length, callsBefore);
    // ada interval -> poll
    env.eval("statusPollInterval = 123");
    env.doc.dispatchEvent(new env.win.Event("visibilitychange"));
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/realtime/status").length, callsBefore + 1);
    // tab hidden -> tidak poll
    env.hidden = true;
    env.doc.dispatchEvent(new env.win.Event("visibilitychange"));
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/realtime/status").length, callsBefore + 1);
    env.eval("statusEventSource = null; statusPollInterval = null");
  } finally {
    env.close();
  }
});

test("tabel deteksi: group, badge konfidensi, baris tunggal/ganda, dedupe, dan empty state", async () => {
  const env = await page();
  try {
    const groups = env.call("groupDetectionsByClass", [
      { class: "Bocor", confidence: 80 },
      { class: "Bocor", confidence: 40 },
      { class: "Retak", confidence: 90 },
      { class: "TanpaConf" },
    ]);
    // hasil vm array/objek: periksa lewat eval
    const result = env.eval(
      "JSON.stringify(groupDetectionsByClass([{class:'Bocor',confidence:80},{class:'Bocor',confidence:40},{class:'Retak',confidence:90},{class:'TanpaConf'}]))",
    );
    const arr = JSON.parse(result);
    assert.equal(arr[0].label, "Retak");
    assert.equal(arr[0].maxConf, 90);
    assert.equal(arr[1].label, "Bocor");
    assert.equal(arr[1].count, 2);
    assert.equal(arr[1].minConf, 40);
    assert.equal(arr[2].label, "TanpaConf");
    assert.equal(arr[2].minConf, 0);
    assert.equal(groups.length, 3);

    const badge = (min, max, pct) => JSON.parse(env.eval(`JSON.stringify(getConfidenceBadge(${min}, ${max}, ${pct}))`));
    assert.equal(badge(40, 60, 50).statusClass, "badge-info");
    assert.equal(badge(60, 80, 50).statusLabel, "Defek Terkonfirmasi");
    assert.equal(badge(60, 60, 50).statusLabel, "Defek Potensial");
    assert.equal(badge(60, 40, 50).statusLabel, "Di Bawah Ambang Keyakinan");
    assert.equal(badge(10, 20, 50).statusLabel, "Sebagian di Bawah Ambang");
    assert.equal(badge(60, 30, 50).statusLabel, "Di Bawah Ambang Keyakinan");

    const rowSingle = env.call("buildDetectionRow", { label: "A<B", count: 1, minConf: 80, maxConf: 85 }, 50);
    assert.match(rowSingle, /A&lt;B/);
    assert.ok(!rowSingle.includes("count-pill"));
    const rowMulti = env.call("buildDetectionRow", { label: "Bocor", count: 3, minConf: 30, maxConf: 90 }, 50);
    assert.match(rowMulti, /count-pill/);
    assert.match(rowMulti, /terendah 30%/);

    env.eval("realtimeRunning = false");
    env.call("updateDetectionsTable", [], 0.5);
    assert.equal(env.$("detection-count-badge").textContent, "0 Terdeteksi");
    assert.match(env.$("detections-table-body").textContent, /Belum ada data deteksi/);
    // key sama -> tidak render ulang
    env.$("detections-table-body").innerHTML = '<tr><td id="marker"></td></tr>';
    env.call("updateDetectionsTable", [], 0.5);
    assert.ok(env.$("marker"));
    // key beda conf -> render ulang
    env.call("updateDetectionsTable", [], 0.6);
    assert.ok(!env.$("marker"));

    env.eval("realtimeRunning = true");
    env.call("updateDetectionsTable", [], 0.6);
    assert.match(env.$("detections-table-body").textContent, /Tidak ada objek defek terdeteksi/);
    env.call("updateDetectionsTable", [
      { class: "Bocor", confidence: 91 },
      { class: "Bocor", confidence: 60 },
      { class: "Retak", confidence: 55 },
    ], 0.5);
    assert.equal(env.$("detection-count-badge").textContent, "3 objek · 2 kelas");
    assert.equal(env.$("detections-table-body").querySelectorAll("tr").length, 2);
    assert.match(env.$("detections-table-body").textContent, /Defek Terkonfirmasi/);
  } finally {
    env.close();
  }
});

test("DOMContentLoaded sinkronisasi status: stream berjalan dan error", async () => {
  const env = await createEnv("inference", {
    htmlDir,
    routes: new Map([
      [
        "/realtime/status",
        () => ({
          running: true,
          fps: 10,
          inference_ms: 25,
          device: "cpu",
          device_name: "Intel",
          model_name: "yolo11n.pt",
          conf: 0.25,
          detections: [{ class: "Bocor", confidence: 88 }],
        }),
      ],
    ]),
  });
  try {
    assert.equal(env.$("cam-status-badge").textContent, "ONLINE");
    assert.match(env.$("mjpeg-stream").getAttribute("src"), /\/video_feed\?t=/);
    assert.equal(env.eval("realtimeRunning"), true);
    assert.match(env.$("detections-table-body").textContent, /Bocor/);
    assert.equal(env.eventSources.length, 1);
    env.call("stopMJPEGStream");
  } finally {
    env.close();
  }

  const env2 = await createEnv("inference", {
    htmlDir,
    onFetch: async (url) => {
      if (url.startsWith("/realtime/status")) {
        return { running: false, fps: 3, device: "cpu", detections: [], conf: 0.25 };
      }
      return { success: true };
    },
  });
  try {
    assert.equal(env2.$("cam-fps").textContent, "3 FPS");
    assert.equal(env2.$("cam-status-badge").textContent, "OFFLINE");
  } finally {
    env2.close();
  }

  const env3 = await createEnv("inference", {
    htmlDir,
    onFetch: async () => new Error("status mati"),
  });
  try {
    assert.ok(env3.logs.warn.some((l) => l.includes("Gagal sinkronisasi status realtime")));
  } finally {
    env3.close();
  }
});
