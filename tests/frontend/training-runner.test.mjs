import test from "node:test";
import assert from "node:assert/strict";
import { createEnv } from "./harness.mjs";

const htmlDir = process.env.DC_HTML_DIR;

async function basePage(extra = {}) {
  const routes = new Map([
    ["/training/datasets", { datasets: [] }],
    ["/models/staging", { models: [] }],
    ["/training/state", { running: false }],
    ["/training/start", { success: true, message: "Training dimulai" }],
    ["/training/stop", { success: true, message: "Training dihentikan" }],
  ]);
  if (extra.routes) {
    for (const [k, v] of extra.routes) routes.set(k, v);
  }
  const env = await createEnv("training", {
    htmlDir,
    routes,
    ...extra.options,
  });
  await env.settle();
  return env;
}

function setValidTrainingForm(env) {
  env.$("select-target-dataset").value = "Mentah";
  env.$("input-epochs").value = "20";
  env.$("input-batch").value = "4";
  env.$("select-imgsz").value = "640";
  env.$("val-lr0").value = "0.001";
  env.$("val-lrf").value = "0.01";
}

test("kalibrasi LR: syncLr0Range/Input, syncLrfRange/Input, batas clamp dan elemen hilang", async () => {
  const env = await basePage();
  try {
    env.call("syncLr0Range", "0");
    assert.equal(env.$("val-lr0").value, "0.00001");
    env.call("syncLr0Range", "500");
    assert.equal(env.$("val-lr0").value, "0.00100");
    env.call("syncLr0Range", "1000");
    assert.equal(env.$("val-lr0").value, "0.1000");
    env.call("syncLr0Range", "1500");
    assert.equal(env.$("val-lr0").value, "0.1000");
    env.call("syncLr0Range", "abc");
    assert.equal(env.$("val-lr0").value, "");

    env.call("syncLr0Input", "0.001");
    assert.equal(env.$("input-lr0").value, "500");
    env.call("syncLr0Input", "0.5");
    assert.equal(env.$("input-lr0").value, "1000");
    env.call("syncLr0Input", "0.000001");
    assert.equal(env.$("input-lr0").value, "0");
    env.call("syncLr0Input", "abc");
    assert.equal(env.$("input-lr0").value, "0");
    env.call("syncLr0Input", "-1");
    assert.equal(env.$("input-lr0").value, "0");

    env.call("syncLrfRange", "0");
    assert.equal(env.$("val-lrf").value, "0.0001");
    env.call("syncLrfRange", "500");
    assert.equal(env.$("val-lrf").value, "0.0100");
    env.call("syncLrfRange", "1000");
    assert.equal(env.$("val-lrf").value, "1.000");

    env.call("syncLrfInput", "0.01");
    assert.equal(env.$("input-lrf").value, "500");
    env.call("syncLrfInput", "2");
    assert.equal(env.$("input-lrf").value, "1000");
    env.call("syncLrfInput", "0.00001");
    assert.equal(env.$("input-lrf").value, "0");
    env.call("syncLrfInput", "xyz");
    assert.equal(env.$("input-lrf").value, "0");

    // elemen val hilang -> tidak error
    const valLr0 = env.$("val-lr0");
    const valLrf = env.$("val-lrf");
    const inputLr0 = env.$("input-lr0");
    const inputLrf = env.$("input-lrf");
    valLr0.remove();
    valLrf.remove();
    inputLr0.remove();
    inputLrf.remove();
    env.call("syncLr0Range", "500");
    env.call("syncLr0Input", "0.001");
    env.call("syncLrfRange", "500");
    env.call("syncLrfInput", "0.01");
  } finally {
    env.close();
  }
});

test("setLr0Preset dan setComboboxValue: opsi cocok, tanpa opsi, dan elemen hilang", async () => {
  const env = await basePage();
  try {
    env.eval("var state_changes = 0");
    env.$("select-optimizer").addEventListener("change", () => {
      env.eval("state_changes = state_changes + 1");
    });
    env.call("setLr0Preset", 0.001, "AdamW");
    assert.equal(env.$("val-lr0").value, "0.00100");
    assert.equal(env.$("input-lr0").value, "500");
    assert.equal(env.$("select-optimizer").value, "AdamW");
    assert.equal(env.$("input-optimizer").value, "AdamW");

    env.call("setLr0Preset", 0.5);
    assert.equal(env.$("val-lr0").value, "0.5000");
    assert.equal(env.$("input-lr0").value, "1000");

    // setComboboxValue tanpa opsi yang cocok -> input.value = value
    env.call("setComboboxValue", "select-optimizer", "input-optimizer", "optimizer-dropdown", "TidakAda");
    assert.equal(env.$("select-optimizer").value, "TidakAda");
    assert.equal(env.$("input-optimizer").value, "TidakAda");
    assert.equal(env.eval("state_changes"), 2);

    // setComboboxValue untuk elemen hilang
    env.call("setComboboxValue", "x", "y", "z", "v");

    // preset dengan elemen lr hilang
    const val = env.$("val-lr0");
    const slider = env.$("input-lr0");
    val.remove();
    slider.remove();
    env.call("setLr0Preset", 0.001, "SGD");
    assert.equal(env.$("select-optimizer").value, "SGD");
  } finally {
    env.close();
  }
});

test("applyTrainingProfile: keempat profil mengisi field dan toast", async () => {
  const env = await basePage();
  try {
    const profiles = [
      ["max_acc", "1024", "8.50", "0.60", "1.80", "0.10", "0.0005", "Presisi Maksimal", true],
      ["micro", "1280", "9.00", "0.50", "2.00", "0.00", "0.0005", "Defek Mikro", true],
      ["fast", "640", "7.50", "0.50", "1.50", "0.00", "0.0005", "Iterasi Cepat", false],
      ["balanced", "640", "7.50", "0.50", "1.50", "0.00", "0.0005", "Standar Seimbang", true],
    ];
    for (const [profile, imgsz, box, cls, dfl, mixup, wd, toastText, cos] of profiles) {
      env.call("applyTrainingProfile", profile);
      assert.equal(env.$("select-imgsz").value, imgsz);
      assert.equal(env.$("val-box").textContent, box);
      assert.equal(env.$("val-cls").textContent, cls);
      assert.equal(env.$("val-dfl").textContent, dfl);
      assert.equal(env.$("val-mixup").textContent, mixup);
      assert.equal(env.$("val-weight_decay").textContent, wd);
      assert.equal(env.$("input-cos_lr").checked, cos);
      assert.match(env.$("toast-container").textContent, new RegExp(toastText));
    }
  } finally {
    env.close();
  }
});

test("reset form training: nilai combobox kembali ke default setelah 50ms", async () => {
  const env = await basePage();
  try {
    env.$("input-base-model").value = "custom.pt";
    env.$("select-base-model").value = "custom";
    env.$("input-imgsz").value = "1280";
    env.$("select-imgsz").value = "1280";
    env.$("select-device").value = "cuda";
    env.$("input-device").value = "CUDA";
    env.$("select-optimizer").value = "SGD";
    env.$("input-optimizer").value = "SGD";
    env.$("select-target-dataset").value = "Mentah";
    env.$("input-target-dataset").value = "Mentah (3 data)";
    env.fire(env.$("form-training"), "reset");
    await env.tick(50);
    assert.equal(env.$("select-base-model").value, "yolov8n.pt");
    assert.equal(env.$("select-imgsz").value, "640");
    assert.equal(env.$("select-device").value, "cpu");
    assert.equal(env.$("select-optimizer").value, "auto");
    assert.equal(env.$("select-target-dataset").value, "");
    assert.equal(env.$("input-target-dataset").value, "");
  } finally {
    env.close();
  }
});

test("submit form training: validasi target, epoch, batch, imgsz, lr0, lrf", async () => {
  const env = await basePage();
  try {
    const form = env.$("form-training");
    const toast = () => env.$("toast-container").textContent;

    setValidTrainingForm(env);
    env.$("select-target-dataset").value = "";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Pilih target dataset YOLO terlebih dahulu/);

    setValidTrainingForm(env);
    env.$("input-epochs").value = "";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Epochs harus berupa angka minimal 1/);

    setValidTrainingForm(env);
    env.$("input-epochs").value = "0";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Epochs harus berupa angka minimal 1/);

    setValidTrainingForm(env);
    env.$("input-batch").value = "";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Batch Size harus berupa angka minimal 1/);

    setValidTrainingForm(env);
    env.$("input-batch").value = "0";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Batch Size harus berupa angka minimal 1/);

    setValidTrainingForm(env);
    env.$("select-imgsz").value = "10";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Image Size \(px\) harus berupa angka minimal 32/);

    setValidTrainingForm(env);
    env.$("val-lr0").value = "";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Initial Learning Rate \(lr0\)/);

    setValidTrainingForm(env);
    env.$("val-lr0").value = "2";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Initial Learning Rate \(lr0\)/);

    setValidTrainingForm(env);
    env.$("val-lrf").value = "";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Final LR Factor \(lrf\)/);

    setValidTrainingForm(env);
    env.$("val-lrf").value = "2";
    env.fire(form, "submit");
    await env.settle();
    assert.match(toast(), /Final LR Factor \(lrf\)/);

    assert.equal(env.fetchCalls.filter((c) => c.url === "/training/start").length, 0);
  } finally {
    env.close();
  }
});

test("submit form training valid: POST, badge RUNNING, SSE, respons gagal dan error jaringan", async () => {
  const env = await basePage();
  try {
    setValidTrainingForm(env);
    env.$("input-cos_lr").checked = true;
    env.fire(env.$("form-training"), "submit");
    await env.settle();
    const call = env.fetchCalls.filter((c) => c.url === "/training/start").at(-1);
    assert.equal(call.options.method, "POST");
    const body = JSON.parse(call.options.body);
    assert.equal(body.target, "Mentah");
    assert.equal(body.epochs, "20");
    assert.equal(body.batch, "4");
    assert.equal(body.cos_lr, true);
    assert.equal(env.$("btn-start-training").disabled, true);
    assert.equal(env.$("btn-start-training").classList.contains("is-loading"), false);
    assert.equal(env.$("btn-stop-training").disabled, false);
    assert.equal(env.$("training-badge").textContent, "RUNNING (Mentah)");
    assert.equal(env.$("training-badge").className, "badge badge-success");
    assert.equal(env.eventSources.at(-1).url, "/training/status");
    assert.match(env.$("toast-container").textContent, /Training dimulai/);

    // respons success false -> tombol start aktif kembali
    env.routes.set("/training/start", { success: false, message: "Gagal mulai" });
    env.fire(env.$("form-training"), "submit");
    await env.settle();
    assert.equal(env.$("btn-start-training").disabled, false);
    assert.match(env.$("toast-container").textContent, /Gagal mulai/);

    // error jaringan
    env.routes.set("/training/start", new Error("koneksi putus"));
    env.fire(env.$("form-training"), "submit");
    await env.settle();
    assert.equal(env.$("btn-start-training").disabled, false);
    assert.match(env.$("toast-container").textContent, /Gagal memulai training: koneksi putus/);
  } finally {
    env.close();
  }
});

test("tombol stop training dan bersihkan log", async () => {
  const env = await basePage();
  try {
    env.call("startSSELogs");
    assert.equal(env.eventSources.length, 1);
    env.click(env.$("btn-stop-training"));
    await env.settle();
    assert.equal(env.$("btn-stop-training").classList.contains("is-loading"), false);
    assert.equal(env.eventSources[0].closed, true);
    assert.match(env.$("toast-container").textContent, /Training dihentikan/);

    env.routes.set("/training/stop", new Error("stop gagal"));
    env.click(env.$("btn-stop-training"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Gagal menghentikan training: stop gagal/);

    env.$("terminal-output").innerHTML = "<div>log lama</div>";
    env.click(env.$("btn-clear-log"));
    assert.match(env.$("terminal-output").textContent, /Terminal dibersihkan/);
  } finally {
    env.close();
  }
});

test("syncTrainingState: running true, tanpa target, idle, dan gagal", async () => {
  const env = await basePage();
  try {
    env.routes.set("/training/state", { running: true, target: "Produk" });
    await env.call("syncTrainingState");
    assert.equal(env.$("btn-start-training").disabled, true);
    assert.equal(env.$("btn-stop-training").disabled, false);
    assert.equal(env.$("training-badge").textContent, "RUNNING (Produk)");
    assert.equal(env.eventSources.at(-1).url, "/training/status");

    env.routes.set("/training/state", { running: true });
    await env.call("syncTrainingState");
    assert.equal(env.$("training-badge").textContent, "RUNNING (YOLO)");
    assert.equal(env.eventSources.at(-2).closed, true);
    assert.equal(env.eventSources.at(-1).closed, false);

    env.routes.set("/training/state", { running: false });
    await env.call("syncTrainingState");

    env.routes.set("/training/state", new Error("state rusak"));
    await env.call("syncTrainingState");
    assert.ok(env.logs.warn.some((m) => m.includes("Gagal sinkronisasi status training")));
  } finally {
    env.close();
  }
});

test("SSE log: kelas error/success/netral, pesan done, JSON rusak, error SSE", async () => {
  const env = await basePage();
  try {
    env.call("stopSSELogs");
    env.call("startSSELogs");
    const es = env.eventSources.at(-1);
    const box = env.$("terminal-output");
    assert.match(box.textContent, /Mendengarkan log streaming/);

    es.emitMessage({ text: "[ERROR] rusak" });
    es.emitMessage({ text: "Epoch 3 selesai" });
    es.emitMessage({ text: "[BERHASIL] selesai" });
    es.emitMessage({ text: "baris netral" });
    es.emitMessage({ text: "" });
    const entries = Array.from(box.querySelectorAll(".terminal-log-entry"));
    assert.equal(entries.at(-4).className, "terminal-log-entry error");
    assert.equal(entries.at(-3).className, "terminal-log-entry success");
    assert.equal(entries.at(-2).className, "terminal-log-entry success");
    assert.equal(entries.at(-1).className, "terminal-log-entry");

    es.emitMessage("bukan json");
    assert.ok(env.logs.error.some((m) => m.includes("Error parsing SSE data")));

    // start ulang menutup EventSource lama
    env.call("startSSELogs");
    assert.equal(es.closed, true);
    const es2 = env.eventSources.at(-1);
    es2.emitError(new Error("putus"));
    assert.ok(env.logs.warn.some((m) => m.includes("SSE EventSource error")));

    // selesai: hentikan SSE, muat ulang staging, toast
    env.routes.set("/models/staging", { models: [] });
    es2.emitMessage({ type: "done", text: "Selesai total" });
    assert.equal(es2.closed, true);
    assert.equal(env.$("training-badge").textContent, "IDLE");
    assert.equal(env.$("btn-start-training").disabled, false);
    assert.equal(env.$("btn-stop-training").disabled, true);
    assert.match(env.$("toast-container").textContent, /Selesai total/);
    await env.settle();

    // done tanpa text -> default
    env.call("startSSELogs");
    env.eventSources.at(-1).emitMessage({ type: "done" });
    assert.match(env.$("toast-container").textContent, /Training selesai\./);
  } finally {
    env.close();
  }
});
