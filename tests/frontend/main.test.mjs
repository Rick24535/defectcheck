import test from "node:test";
import assert from "node:assert/strict";
import { createEnv, makeResponse } from "./harness.mjs";

const htmlDir = process.env.DC_HTML_DIR;

function page(name = "dashboard", extra = {}) {
  return createEnv(name, { htmlDir, ...extra });
}

test("escapeHTML dan helper pesan", async () => {
  const env = await page();
  try {
    assert.equal(env.call("escapeHTML", null), "");
    assert.equal(env.call("escapeHTML", undefined), "");
    assert.equal(
      env.call("escapeHTML", `<a href="x">'&`),
      "&lt;a href=&quot;x&quot;&gt;&#039;&amp;",
    );
    const btn = env.doc.createElement("button");
    env.call("setBtnLoading", null, true);
    env.call("setBtnLoading", btn, true);
    assert.equal(btn.disabled, true);
    assert.ok(btn.classList.contains("is-loading"));
    env.call("setBtnLoading", btn, false);
    assert.equal(btn.disabled, false);
    assert.ok(!btn.classList.contains("is-loading"));

    assert.match(
      env.call("friendlyErrorMessage", new TypeError("Failed to fetch")),
      /Koneksi ke server gagal/,
    );
    assert.match(
      env.call("friendlyErrorMessage", { message: "NetworkError x" }),
      /Koneksi jaringan terputus/,
    );
    assert.equal(env.call("friendlyErrorMessage", { message: "Pesan lain" }), "Pesan lain");
    assert.equal(env.call("friendlyErrorMessage", {}), "Terjadi kesalahan sistem.");
  } finally {
    env.close();
  }
});

test("showToast sukses, gagal, tutup manual, dan auto hilang", async () => {
  const env = await page();
  try {
    const container = env.$("toast-container");
    env.call("showToast", "Berhasil disimpan", true);
    await env.tick(0);
    let toasts = container.querySelectorAll(".toast");
    assert.equal(toasts.length, 1);
    assert.ok(toasts[0].classList.contains("success"));
    assert.ok(toasts[0].classList.contains("show"));
    assert.equal(toasts[0].querySelector("span").textContent, "Berhasil disimpan");
    toasts[0].querySelector(".toast-close").click();
    assert.ok(!toasts[0].classList.contains("show"));
    await env.tick(301);
    assert.equal(container.querySelectorAll(".toast").length, 0);

    env.call("showToast", "Gagal", false);
    await env.tick(0);
    toasts = container.querySelectorAll(".toast");
    assert.equal(toasts.length, 1);
    assert.ok(toasts[0].classList.contains("error"));
    await env.tick(3001);
    await env.tick(300);
    assert.equal(container.querySelectorAll(".toast").length, 0);

    // container tidak ada -> aman
    container.remove();
    env.call("showToast", "Tanpa container", true);
  } finally {
    env.close();
  }
});

test("apiFetch: JSON, header, error HTTP, respons rusak, FormData, dan network error", async () => {
  const env = await page();
  try {
    env.onFetch = async () => ({ success: true, value: 42 });
    const ok = await env.call("apiFetch", "/api/x");
    assert.equal(ok.success, true);
    assert.equal(ok.value, 42);

    env.onFetch = async (url, opts) => {
      assert.equal(opts.headers["Content-Type"], "application/json");
      assert.equal(opts.headers["X-Custom"], "1");
      return { success: true };
    };
    await env.call("apiFetch", "/api/kirim", {
      method: "POST",
      body: JSON.stringify({ a: 1 }),
      headers: { "X-Custom": "1" },
    });

    const fd = env.makeFormData({ a: "1" });
    env.onFetch = async (_url, opts) => {
      assert.equal(opts.headers && opts.headers["Content-Type"], undefined);
      return { success: true };
    };
    await env.call("apiFetch", "/api/form", { method: "POST", body: fd });

    env.onFetch = async () => ({ __ok: false, __status: 400, success: false, message: "Data salah" });
    await assert.rejects(env.call("apiFetch", "/api/gagal"), /Data salah/);

    env.onFetch = async () => ({ __ok: false, __status: 500, __body: {} });
    await assert.rejects(env.call("apiFetch", "/api/gagal2"), /HTTP Error 500/);

    env.onFetch = async () => ({
      ok: true,
      status: 200,
      json: async () => {
        throw new Error("bukan json");
      },
    });
    const broken = await env.call("apiFetch", "/api/rusak");
    assert.equal(Object.keys(broken).length, 0);

    env.onFetch = async () => new Error("putus");
    await assert.rejects(env.call("apiFetch", "/api/putus"), /putus/);
    assert.ok(env.logs.error.some((line) => line.includes("API Fetch Error")));
  } finally {
    env.close();
  }
});

test("health badge memperbarui GPU/CPU, offline, dedupe, dan tanpa badge", async () => {
  const env = await page("dashboard", {
    routes: new Map([
      [
        /\/health/,
        () => ({ status: "ok", device: "cuda:0", model: "YOLO11" }),
      ],
    ]),
  });
  try {
    const badge = env.$("server-badge");
    assert.match(badge.textContent, /Server OK · GPU \(YOLO11\)/);
    assert.equal(badge.style.color, "");
    // status sama tidak menulis ulang DOM
    const firstDot = badge.querySelector(".status-dot");
    await env.tick(5000);
    assert.equal(badge.querySelector(".status-dot"), firstDot);

    env.onFetch = async () => new Error("mati");
    await env.tick(5000);
    assert.match(badge.textContent, /Offline/);
    assert.equal(badge.style.color, "var(--accent-danger)");

    env.onFetch = async () => ({ status: "ok", device: "cpu", model: "" });
    await env.tick(5000);
    assert.match(badge.textContent, /Server OK · CPU \(Standby\)/);

    env.onFetch = async () => ({ __ok: false, __status: 503, __body: {} });
    await env.tick(5000);
    assert.match(badge.textContent, /Offline/);

    const bare = await page("dashboard", {
      routes: new Map([[ /\/health/, () => ({ status: "ok", device: "cpu" }) ]]),
      htmlDir,
    });
    try {
      bare.$("server-badge").remove();
      await bare.call("updateServerHealthBadge");
    } finally {
      bare.close();
    }
  } finally {
    env.close();
  }
});

test("sidebar mobile drawer buka/tutup lewat toggle, overlay, Escape, nav item", async () => {
  const env = await page();
  try {
    const toggle = env.$("sidebar-toggle");
    const sidebar = env.$("app-sidebar");
    const overlay = env.$("sidebar-overlay");
    env.click(toggle);
    assert.ok(sidebar.classList.contains("open"));
    assert.ok(overlay.classList.contains("show"));
    assert.ok(env.doc.body.classList.contains("nav-open"));
    assert.equal(toggle.getAttribute("aria-expanded"), "true");
    env.click(toggle);
    assert.ok(!sidebar.classList.contains("open"));
    assert.equal(toggle.getAttribute("aria-expanded"), "false");

    env.click(toggle);
    env.click(overlay);
    assert.ok(!sidebar.classList.contains("open"));

    env.click(toggle);
    env.key(env.doc, "Escape");
    assert.ok(!sidebar.classList.contains("open"));

    env.click(toggle);
    env.click(sidebar.querySelector(".nav-item"));
    assert.ok(!sidebar.classList.contains("open"));

    // tombol lain tidak memicu
    env.key(env.doc, "Enter");
    assert.ok(!sidebar.classList.contains("open"));
  } finally {
    env.close();
  }
});

test("uploadWithProgress sukses: progres file, multi-file, modal tertutup", async () => {
  const env = await page();
  try {
    const fd = env.makeFormData({
      video: env.makeFile("a.mp4", "video/mp4"),
      extra: env.makeFile("b.jpg", "image/jpeg"),
    });
    const promise = env.call("uploadWithProgress", "/upload", fd);
    await env.tick(0);
    const overlay = env.$("upload-progress-modal-overlay");
    assert.ok(overlay.classList.contains("show"));
    assert.ok(env.dialogOpen("upload-progress-modal-overlay"));
    assert.equal(env.$("upload-modal-filename").textContent, "2 file sedang diproses");
    const xhr = env.xhrs.at(-1);
    assert.equal(xhr.method, "POST");
    assert.equal(xhr.url, "/upload");

    xhr.progress(1024 * 1024, 2 * 1024 * 1024, true);
    assert.equal(env.$("upload-modal-percent").textContent, "50%");
    assert.equal(env.$("upload-modal-bar").style.width, "50%");
    assert.match(env.$("upload-modal-status").textContent, /Mengunggah \(1\.0 MB\)/);
    xhr.progress(0, 0, false);

    xhr.respond(200, { success: true, message: "Unggah selesai" });
    const result = await promise;
    assert.equal(result.message, "Unggah selesai");
    await env.tick(500);
    assert.ok(!overlay.classList.contains("show"));
    assert.ok(!env.dialogOpen("upload-progress-modal-overlay"));
    assert.equal(env.$("btn-cancel-upload").disabled, true);
    // onload kedua tidak menggandakan hasil
    xhr.onload();
    assert.ok(env.$("upload-modal-status").textContent.length > 0);

    // tanpa file -> teks generik, overlay dipakai ulang
    const promise2 = env.call("uploadWithProgress", "/upload-images", env.makeFormData({ a: "b" }));
    await env.tick(0);
    const overlay2 = env.$("upload-progress-modal-overlay");
    assert.equal(overlay2, overlay);
    assert.equal(env.$("upload-modal-filename").textContent, "Memproses data...");
    env.xhrs.at(-1).respond(200, { success: true });
    await promise2;
  } finally {
    env.close();
  }
});

test("uploadWithProgress: gagal HTTP, JSON rusak, koneksi putus", async () => {
  const env = await page();
  try {
    let p = env.call("uploadWithProgress", "/upload", env.makeFormData({}));
    await env.tick(0);
    env.xhrs.at(-1).respond(400, { success: false, message: "Format salah" });
    await assert.rejects(p, /Format salah/);

    p = env.call("uploadWithProgress", "/upload", env.makeFormData({}));
    await env.tick(0);
    env.xhrs.at(-1).respond(503, "<html>error</html>");
    await assert.rejects(p, /HTTP Error 503/);

    p = env.call("uploadWithProgress", "/upload", env.makeFormData({}));
    await env.tick(0);
    env.xhrs.at(-1).respond(500, {});
    await assert.rejects(p, /HTTP Error 500/);

    p = env.call("uploadWithProgress", "/upload", env.makeFormData({}));
    await env.tick(0);
    env.xhrs.at(-1).respond(200, "bukan json");
    await assert.rejects(p, /Respons server tidak dapat dibaca/);

    p = env.call("uploadWithProgress", "/upload", env.makeFormData({}));
    await env.tick(0);
    env.xhrs.at(-1).fail();
    await assert.rejects(p, /Koneksi terputus/);
  } finally {
    env.close();
  }
});

test("uploadWithProgress: batal manual, idle timeout, dan dialog cancel dicegah", async () => {
  const env = await page();
  try {
    const p = env.call("uploadWithProgress", "/upload", env.makeFormData({}));
    await env.tick(0);
    const overlay = env.$("upload-progress-modal-overlay");
    const cancelEv = new env.win.Event("cancel", { cancelable: true });
    overlay.dispatchEvent(cancelEv);
    assert.equal(cancelEv.defaultPrevented, true);

    env.click(env.$("btn-cancel-upload"));
    await assert.rejects(p, /Unggahan dibatalkan/);
    assert.match(env.$("upload-modal-status").textContent, /Membatalkan unggahan/);
    const xhr = env.xhrs.at(-1);
    assert.equal(xhr.aborted, true);

    // idle timeout 90 detik tanpa progres
    const p2 = env.call("uploadWithProgress", "/upload", env.makeFormData({}));
    await env.tick(0);
    const xhr2 = env.xhrs.at(-1);
    const p2Result = assert.rejects(p2, /Unggahan dibatalkan/);
    await env.tick(90000);
    await p2Result;
    assert.equal(xhr2.aborted, true);
    assert.match(env.$("upload-modal-status").textContent, /Tidak ada progres/);

    // xhr.abort melempar -> tetap gagal dengan pesan batal
    const p3 = env.call("uploadWithProgress", "/upload", env.makeFormData({}));
    await env.tick(0);
    const xhr3 = env.xhrs.at(-1);
    xhr3.abort = () => {
      throw new Error("tidak bisa abort");
    };
    env.click(env.$("btn-cancel-upload"));
    await assert.rejects(p3, /Unggahan dibatalkan/);
  } finally {
    env.close();
  }
});

test("openModalLayer menutup dialog lain dan dialog existing", async () => {
  const env = await page("labeling", { scripts: ["main.js"] });
  try {
    const confirmDialog = env.$("modal-confirm");
    const addDialog = env.$("modal-add-class");
    env.call("openModalLayer", null);
    confirmDialog.showModal();
    assert.ok(env.dialogOpen("modal-confirm"));
    env.call("openModalLayer", addDialog);
    assert.ok(!env.dialogOpen("modal-confirm"));
    assert.ok(env.dialogOpen("modal-add-class"));
    // sudah terbuka -> showModal tidak dipanggil lagi
    env.call("openModalLayer", addDialog);
    assert.ok(env.dialogOpen("modal-add-class"));
  } finally {
    env.close();
  }
});

test("polyfill closedBy: klik di luar dialog menutup, di dalam tidak", async () => {
  const env = await page("labeling", { scripts: ["main.js"] });
  try {
    const dialog = env.$("modal-confirm");
    dialog.showModal();
    dialog.setAttribute("open", "");
    env.fire(dialog, "click", { clientX: 100, clientY: 100 });
    assert.ok(env.dialogOpen("modal-confirm"));
    dialog.__rect = { top: 100, left: 100, width: 200, height: 200, right: 300, bottom: 300 };
    env.fire(dialog, "click", { clientX: 500, clientY: 500 });
    assert.ok(!env.dialogOpen("modal-confirm"));

    // klik pada anak dialog diabaikan
    dialog.showModal();
    const child = dialog.querySelector("button") || env.doc.createElement("span");
    if (!child.isConnected) dialog.appendChild(child);
    env.fire(child, "click", { clientX: 500, clientY: 500 });
    assert.ok(env.dialogOpen("modal-confirm"));
  } finally {
    env.close();
  }
});
