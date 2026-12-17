import test from "node:test";
import assert from "node:assert/strict";
import { createEnv } from "./harness.mjs";

const htmlDir = process.env.DC_HTML_DIR;

function makeImages() {
  return [
    { filename: "a.jpg", url: "/img/a.jpg", has_label: false, box_count: 0 },
    { filename: "b.jpg", url: "/img/b.jpg", has_label: true, box_count: 2 },
    { filename: "normal.jpg", url: "/img/normal.jpg", has_label: false, box_count: 0 },
  ];
}

function makeDatasets() {
  return {
    datasets: [
      {
        name: "Mentah",
        img_count: 3,
        label_count: 1,
        subfolders: [
          { name: "Retak", label: "Retak", label_count: 1, img_count: 2 },
          { name: "normal", label: "Normal", label_count: 0, img_count: 1 },
        ],
      },
      {
        name: "Produk",
        img_count: 0,
        label_count: 0,
        subfolders: [],
      },
    ],
    models: ["Mentah.pt", "Lain.pt"],
    active_model: "Mentah.pt",
  };
}

async function basePage(extra = {}) {
  const env = await createEnv("labeling", {
    htmlDir,
    routes: new Map([
      ["/api/labeling/datasets", { datasets: [], models: [], active_model: "" }],
      [/^\/api\/labeling\/images/, { images: [], classes: [] }],
      [/^\/api\/labeling\/annotations\?/, { boxes: [], classes: [] }],
      ["/api/labeling/annotations", { success: true, message: "Label disimpan" }],
      ["/api/labeling/classes", { success: true, message: "Kelas ditambah" }],
      ["/api/labeling/auto-predict", { success: true, message: "AI selesai", boxes: [] }],
      ["/api/labeling/auto-predict-batch", { success: true, message: "Batch selesai" }],
    ]),
    ...extra,
  });
  await env.settle();
  return env;
}

async function loadedPage(overrides = {}) {
  const env = await createEnv("labeling", {
    htmlDir,
    routes: new Map([
      ["/api/labeling/datasets", overrides.datasets || makeDatasets()],
      [
        /^\/api\/labeling\/images/,
        overrides.imagesResp || { images: makeImages(), classes: ["Retak", "Gores"] },
      ],
      [
        /^\/api\/labeling\/annotations\?/,
        overrides.annotations || {
          boxes: [
            { class_id: 0, x: 0.5, y: 0.5, w: 0.25, h: 0.25, conf: 0.87 },
            { class_id: 5, x: 0.2, y: 0.2, w: 0.1, h: 0.1 },
          ],
          classes: ["Retak", "Gores"],
        },
      ],
      ["/api/labeling/annotations", { success: true, message: "Label disimpan" }],
      ["/api/labeling/classes", { success: true, message: "Kelas ditambah" }],
      ["/api/labeling/auto-predict", { success: true, message: "AI selesai", boxes: [] }],
      ["/api/labeling/auto-predict-batch", { success: true, message: "Batch selesai" }],
    ]),
  });
  await env.settle();
  return env;
}

async function loadCurrentImage(env) {
  const img = env.images.at(-1);
  await img.triggerLoad();
  await env.settle();
}

test("halaman tanpa dataset: elemen kosong, filter default, canvas, indikator", async () => {
  const env = await basePage();
  try {
    assert.equal(env.$("lbl-select-dataset").innerHTML, '<option value="">Belum ada dataset Mentah</option>');
    assert.equal(env.$("lbl-select-model").innerHTML, '<option value="">Belum ada model</option>');
    assert.equal(env.$("btn-auto-predict").disabled, true);
    assert.equal(env.$("btn-batch-auto-predict").disabled, true);
    assert.equal(env.$("btn-prev-img").disabled, true);
    assert.equal(env.$("btn-next-img").disabled, true);
    assert.equal(env.$("btn-undo-box").disabled, true);
    assert.equal(env.$("btn-delete-box").disabled, true);
    assert.equal(env.$("btn-clear-all").disabled, true);
    assert.equal(env.$("btn-save-labels").disabled, true);
    assert.equal(env.$("image-position").style.display, "none");
    assert.equal(env.$("labeling-progress-badge").textContent, "0 / 0 Terlabel");
    assert.match(env.$("image-queue").textContent, /Tidak ada gambar/);
    assert.equal(env.$("lbl-filter-status").options[0].textContent, "Semua Gambar (0)");
    assert.equal(env.$("lbl-filter-status").options[1].textContent, "Belum Dilabel (0)");
    assert.equal(env.$("lbl-filter-status").options[2].textContent, "Sudah Dilabel (0)");
    assert.equal(env.$("current-image-label").textContent, "Tidak ada gambar pada filter ini");
    assert.equal(env.eval("state.classes.length"), 1);
    assert.match(env.$("class-chip-list").textContent, /1\. defect/);
    assert.match(env.$("box-list").textContent, /Belum ada bounding box/);
    assert.ok(env.$("annotator-canvas").width >= 300);
    assert.ok(env.$("annotator-bg-canvas").height >= 300);

    env.call("drawBgCanvas");
    env.call("drawCanvas");
    env.call("resetZoom");
    assert.equal(env.$("btn-reset-zoom").textContent, "100%");

    env.call("setDirty", true);
    assert.equal(env.$("dirty-indicator").style.display, "inline-flex");
    env.call("setDirty", false, true);
    assert.equal(env.$("dirty-indicator").style.display, "none");
    assert.equal(env.$("saved-indicator").style.display, "inline-flex");
    env.call("setDirty", false, false);
    assert.equal(env.$("saved-indicator").style.display, "none");
  } finally {
    env.close();
  }
});

test("loadDatasets dan loadImages: model, subfolder, antrean, gambar onload, box + conf badge", async () => {
  const env = await loadedPage();
  try {
    const ds = env.$("lbl-select-dataset");
    assert.equal(ds.options.length, 2);
    assert.equal(ds.options[0].textContent, "Mentah (1/3)");
    assert.equal(ds.value, "Mentah");
    const sub = env.$("lbl-select-subfolder");
    assert.equal(sub.options.length, 2);
    assert.equal(sub.options[0].textContent, "Retak (1/2)");
    assert.equal(sub.options[1].textContent, "Normal (0/1)");
    assert.equal(env.$("lbl-select-model").value, "Mentah.pt");
    assert.equal(env.$("btn-auto-predict").disabled, false);

    assert.equal(env.eval("state.images.length"), 3);
    assert.equal(env.eval("state.filteredImages.length"), 3);
    assert.equal(env.eval("state.currentIndex"), 0);
    assert.equal(env.$("current-image-label").textContent, "a.jpg");
    assert.equal(env.$("image-position").style.display, "inline-block");
    assert.equal(env.$("image-position").textContent, "1 / 3");
    assert.equal(env.$("labeling-progress-badge").textContent, "0 / 0 Terlabel");

    await loadCurrentImage(env);
    assert.equal(env.$("labeling-progress-badge").textContent, "1 / 3 Terlabel");
    assert.equal(env.$("lbl-filter-status").options[1].textContent, "Belum Dilabel (2)");
    const queueItems = env.$$(".queue-item");
    assert.equal(queueItems.length, 3);
    assert.match(queueItems[1].innerHTML, /queue-item-count/);
    assert.match(queueItems[1].getAttribute("aria-label"), /box/);
    assert.equal(queueItems[0].querySelector(".queue-item-status").textContent, "radio_button_unchecked");
    assert.equal(queueItems[1].querySelector(".queue-item-status").textContent, "check_circle");
    assert.equal(env.eval("state.boxes.length"), 2);
    assert.equal(env.$("box-count-label").textContent, "2");
    assert.equal(env.$("btn-clear-all").disabled, false);
    assert.equal(env.$("btn-undo-box").disabled, true);
    assert.match(env.$("box-list").textContent, /AI 87%/);
    assert.match(env.$("box-list").textContent, /class_5/);
    assert.equal(env.$("class-chip-list").querySelectorAll(".class-chip").length, 2);
    assert.ok(env.$("annotator-canvas").width > 0);
  } finally {
    env.close();
  }
});

test("loadDatasets: model aktif tak dikenal, dataset tanpa subfolder, classes kosong + clamp activeClassId", async () => {
  const env = await basePage({
    routes: new Map([
      [
        "/api/labeling/datasets",
        {
          datasets: [
            { name: "Kosong", img_count: 0, label_count: 0 },
            { name: "Produk", img_count: 1, label_count: 0, subfolders: [{ name: "Satu", label: "Satu", label_count: 0, img_count: 1 }] },
          ],
          models: ["produk.pt"],
          active_model: "TidakAda.pt",
        },
      ],
      [/^\/api\/labeling\/images/, { images: [{ filename: "x.jpg", url: "/x.jpg", has_label: false, box_count: 0 }] }],
      [/^\/api\/labeling\/annotations\?/, { boxes: [], classes: [] }],
    ]),
  });
  try {
    assert.equal(env.$("lbl-select-model").value, "produk.pt");
    assert.equal(env.eval("state.datasets.length"), 2);
    assert.equal(env.eval("state.subfolder"), "");
    assert.equal(env.eval("state.images.length"), 1);
    assert.equal(env.eval("state.classes.length"), 0);

    // classes kosong mempertahankan state.classes; activeClassId di-clamp
    env.eval("state.classes = ['A', 'B']; state.activeClassId = 7");
    await env.call("loadImages");
    assert.equal(env.eval("state.activeClassId"), 0);
    assert.equal(env.eval("state.classes.length"), 0);

    // dataset tidak ditemukan -> subfolder dibersihkan dan berhenti
    env.eval("state.datasets = []");
    env.$("lbl-select-dataset").innerHTML = '<option value="Hilang">Hilang</option>';
    env.$("lbl-select-dataset").value = "Hilang";
    env.eval("state.dirty = false");
    await env.call("onDatasetChange");
    assert.equal(env.eval("state.subfolder"), "");
  } finally {
    env.close();
  }
});

test("error jaringan loadDatasets/loadImages dan tanpa dataset", async () => {
  const env = await basePage();
  try {
    env.onFetch = async (url) => {
      if (url === "/api/labeling/datasets") throw new Error("dataset putus");
      return { success: true };
    };
    await env.call("loadDatasets");
    assert.match(env.$("toast-container").textContent, /dataset putus/);

    env.eval("state.dataset = ''");
    await env.call("loadImages");
    env.eval("state.dataset = 'Mentah'");
    env.onFetch = async (url) => {
      if (url.startsWith("/api/labeling/images")) throw new Error("gambar putus");
      return { success: true };
    };
    await env.call("loadImages");
    assert.match(env.$("toast-container").textContent, /gambar putus/);
  } finally {
    env.close();
  }
});

test("dataset dengan model cocok prefix; filter dan perpindahan gambar dengan konfirmasi simpan", async () => {
  const env = await loadedPage({
    datasets: {
      datasets: [
        {
          name: "Mentah",
          img_count: 3,
          label_count: 1,
          subfolders: [{ name: "Retak", label: "Retak", label_count: 1, img_count: 3 }],
        },
      ],
      models: ["mentah.pt", "lain.pt"],
      active_model: "lain.pt",
    },
  });
  try {
    assert.equal(env.$("lbl-select-model").value, "mentah.pt");
    assert.equal(env.eval("state.images.length"), 3);

    const filter = env.$("lbl-filter-status");
    filter.value = "unlabeled";
    await env.call("applyFilter");
    assert.equal(env.eval("state.filteredImages.length"), 2);
    assert.equal(env.eval("state.currentIndex"), 0);
    filter.value = "labeled";
    await env.call("applyFilter");
    assert.equal(env.eval("state.filteredImages.length"), 1);
    filter.value = "all";
    await env.call("applyFilter");
    assert.equal(env.eval("state.filteredImages.length"), 3);

    // dirty + simpan gagal -> filter dan subfolder dibatalkan
    env.eval("state.dirty = true; state.currentIndex = 0");
    env.routes.set("/api/labeling/annotations", new Error("simpan gagal"));
    filter.value = "unlabeled";
    await env.call("applyFilter");
    assert.equal(filter.value, "all");
    assert.equal(env.eval("state.filterMode"), "all");
    assert.match(env.$("toast-container").textContent, /Perpindahan dibatalkan karena label belum tersimpan/);

    env.$("lbl-select-subfolder").appendChild(
      Object.assign(env.doc.createElement("option"), { value: "normal", textContent: "Normal" }),
    );
    env.$("lbl-select-subfolder").value = "normal";
    await env.fire(env.$("lbl-select-subfolder"), "change");
    await env.settle();
    assert.equal(env.$("lbl-select-subfolder").value, "Retak");
    assert.equal(env.eval("state.subfolder"), "Retak");

    // dirty + simpan sukses -> perubahan diterapkan
    env.routes.set("/api/labeling/annotations", { success: true, message: "Tersimpan" });
    env.eval("state.dirty = true; state.currentIndex = 0");
    filter.value = "unlabeled";
    await env.fire(filter, "change");
    await env.settle();
    assert.equal(env.eval("state.filterMode"), "unlabeled");
    assert.equal(env.eval("state.filteredImages.length"), 1);
    assert.equal(env.eval("state.images[0].has_label"), true);
    assert.equal(env.eval("state.dirty"), false);

    // subfolder berubah sukses memicu loadImages
    env.$("lbl-select-subfolder").value = "normal";
    await env.fire(env.$("lbl-select-subfolder"), "change");
    await env.settle();
    assert.equal(env.eval("state.subfolder"), "normal");

    // dataset change: batal karena dirty simpan gagal
    env.eval("state.dirty = true; state.currentIndex = 0; state.subfolder = 'Retak'");
    env.$("lbl-select-dataset").appendChild(
      Object.assign(env.doc.createElement("option"), { value: "Produk", textContent: "Produk" }),
    );
    env.$("lbl-select-dataset").value = "Produk";
    env.routes.set("/api/labeling/annotations", new Error("gagal simpan"));
    await env.fire(env.$("lbl-select-dataset"), "change");
    await env.settle();
    assert.equal(env.$("lbl-select-dataset").value, "Mentah");
  } finally {
    env.close();
  }
});

test("selectImageByIndex, prev/next, loadImageAt invalid, gambar onload error & onerror", async () => {
  const env = await loadedPage();
  try {
    await env.call("selectImageByIndex", -1);
    await env.call("selectImageByIndex", 99);
    assert.equal(env.eval("state.currentIndex"), 0);

    env.click(env.$("btn-next-img"));
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 1);
    assert.equal(env.$("current-image-label").textContent, "b.jpg");
    env.click(env.$("btn-prev-img"));
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 0);
    env.$("btn-prev-img").disabled = false;
    env.click(env.$("btn-prev-img"));
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 0);
    env.eval("state.currentIndex = state.filteredImages.length - 1");
    env.$("btn-next-img").disabled = false;
    env.click(env.$("btn-next-img"));
    await env.settle();

    await env.call("loadImageAt", 2);
    assert.equal(env.$("current-image-label").textContent, "normal.jpg");
    await env.call("loadImageAt", 99);
    assert.equal(env.$("current-image-label").textContent, "normal.jpg");

    // onload gagal ambil anotasi
    env.onFetch = async (url) => {
      if (url.startsWith("/api/labeling/annotations?")) throw new Error("anotasi rusak");
      return { success: true };
    };
    await env.call("loadImageAt", 0);
    await loadCurrentImage(env);
    assert.equal(env.eval("state.boxes.length"), 0);
    assert.match(env.$("toast-container").textContent, /anotasi rusak/);

    // onerror gambar
    const before = env.images.length;
    await env.call("loadImageAt", 1);
    assert.equal(env.images.length, before + 1);
    env.images.at(-1).triggerError();
    await env.settle();
    assert.equal(env.eval("state.imgObj"), null);
    assert.equal(env.$("current-image-label").textContent, "b.jpg (gagal dimuat)");
    assert.match(env.$("toast-container").textContent, /Gambar "b\.jpg" gagal dimuat/);
  } finally {
    env.close();
  }
});

test("saveCurrentAnnotations: simpan, default message, silent, folder normal, error, tombol simpan", async () => {
  const env = await loadedPage();
  try {
    await loadCurrentImage(env);
    env.eval("state.boxes = [{class_id:0,x:0.5,y:0.5,w:0.2,h:0.2}, {class_id:1,x:0.2,y:0.2,w:0.1,h:0.1}]");
    env.eval("state.currentIndex = 0");
    env.click(env.$("btn-save-labels"));
    await env.settle();
    assert.equal(env.$("btn-save-labels").disabled, false);
    assert.equal(env.$("dirty-indicator").style.display, "none");
    assert.equal(env.$("saved-indicator").style.display, "inline-flex");
    assert.match(env.$("toast-container").textContent, /Label disimpan/);
    assert.equal(env.eval("state.images[0].has_label"), true);
    assert.equal(env.eval("state.images[0].box_count"), 2);
    assert.equal(env.eval("state.filteredImages[0].box_count"), 2);
    const post = env.fetchCalls.filter((c) => c.url === "/api/labeling/annotations").at(-1);
    assert.equal(post.options.method, "POST");
    assert.equal(JSON.parse(post.options.body).filename, "a.jpg");

    // tanpa message di respons: default "Label disimpan."
    env.routes.set("/api/labeling/annotations", { success: true });
    await env.call("saveCurrentAnnotations", false);
    assert.match(env.$("toast-container").textContent, /Label disimpan\./);

    // silent tidak menambah toast; folder normal + boxes -> peringatan
    const toastCount = env.$("toast-container").querySelectorAll(".toast").length;
    env.eval("state.subfolder = 'normal'");
    await env.call("saveCurrentAnnotations", true);
    const texts = Array.from(env.$("toast-container").querySelectorAll(".toast")).map((t) => t.textContent);
    assert.ok(texts.some((t) => t.includes("baseline tanpa cacat")));
    assert.equal(env.$("toast-container").querySelectorAll(".toast").length, toastCount + 1);

    // error
    env.routes.set("/api/labeling/annotations", new Error("server sibuk"));
    const result = await env.call("saveCurrentAnnotations", false);
    assert.equal(result, false);
    assert.match(env.$("toast-container").textContent, /server sibuk/);

    // tanpa item aktif
    env.eval("state.filteredImages = []; state.currentIndex = -1");
    assert.equal(await env.call("saveCurrentAnnotations", true), false);

    // ensureSavedBeforeSwitch
    env.eval("state.dirty = false; state.currentIndex = 0");
    assert.equal(await env.call("ensureSavedBeforeSwitch"), true);
    env.eval("state.dirty = true; state.currentIndex = -1");
    assert.equal(await env.call("ensureSavedBeforeSwitch"), true);
  } finally {
    env.close();
  }
});

test("tambah kelas: normal ditolak, modal, validasi, sukses, error API, close data-close", async () => {
  const env = await loadedPage();
  try {
    await loadCurrentImage(env);
    env.eval("state.subfolder = 'normal'");
    env.click(env.$("btn-add-class"));
    assert.equal(env.dialogOpen("modal-add-class"), false);
    assert.match(env.$("toast-container").textContent, /baseline tanpa cacat/);

    env.eval("state.subfolder = 'Retak'");
    env.click(env.$("btn-add-class"));
    assert.equal(env.dialogOpen("modal-add-class"), true);
    await env.tick(0);
    env.$("modal-add-class").querySelector("[data-close]").click();
    assert.equal(env.dialogOpen("modal-add-class"), false);

    env.click(env.$("btn-add-class"));
    const form = env.$("form-add-class");
    env.$("input-new-class").value = "   ";
    env.fire(form, "submit");
    await env.settle();
    assert.equal(env.$("add-class-error").textContent, "Nama kelas tidak boleh kosong.");

    env.$("input-new-class").value = "retak";
    env.fire(form, "submit");
    await env.settle();
    assert.equal(env.$("add-class-error").textContent, 'Kelas "retak" sudah ada di daftar.');

    env.routes.set("/api/labeling/classes", { success: true, classes: ["Retak", "Gores", "Penyok"], message: "ok" });
    env.$("input-new-class").value = "Penyok";
    env.fire(form, "submit");
    await env.settle();
    assert.equal(env.dialogOpen("modal-add-class"), false);
    assert.equal(env.eval("state.classes.length"), 3);
    assert.equal(env.eval("state.activeClassId"), 2);
    assert.match(env.$("toast-container").textContent, /Kelas 'Penyok' ditambahkan/);
    const call = env.fetchCalls.filter((c) => c.url === "/api/labeling/classes").at(-1);
    assert.equal(JSON.parse(call.options.body).classes.at(-1), "Penyok");
    assert.equal(env.$("btn-add-class-submit").disabled, false);

    // respons tanpa classes memakai daftar lokal; API gagal -> error modal
    env.routes.set("/api/labeling/classes", { success: true, message: "ok" });
    env.click(env.$("btn-add-class"));
    env.$("input-new-class").value = "Las";
    env.fire(form, "submit");
    await env.settle();
    assert.equal(env.eval("state.classes.length"), 4);

    env.click(env.$("btn-add-class"));
    env.$("input-new-class").value = "Cat";
    env.routes.set("/api/labeling/classes", new Error("kelas ditolak"));
    env.fire(form, "submit");
    await env.settle();
    assert.equal(env.$("add-class-error").textContent, "kelas ditolak");
    assert.equal(env.dialogOpen("modal-add-class"), true);
    env.$("modal-add-class").querySelector("[data-close]").click();
  } finally {
    env.close();
  }
});

test("chip kelas dan angka 1-9: ganti kelas aktif, ubah kelas box terpilih, undo", async () => {
  const env = await loadedPage();
  try {
    await loadCurrentImage(env);
    const chips = env.$$(".class-chip");
    assert.equal(chips.length, 2);

    env.eval("state.boxes = [{class_id:1,x:0.5,y:0.5,w:0.2,h:0.2}]; state.selectedBoxIdx = 0");
    env.call("renderBoxList");
    chips[0].click();
    assert.equal(env.eval("state.activeClassId"), 0);
    assert.equal(env.eval("state.boxes[0].class_id"), 0);
    assert.equal(env.eval("state.dirty"), true);
    assert.equal(env.eval("state.undoStack.length"), 1);
    assert.equal(env.$$(".class-chip")[0].classList.contains("active"), true);
    assert.equal(env.$$(".class-chip")[0].getAttribute("aria-pressed"), "true");

    // klik chip tanpa box terpilih
    env.eval("state.selectedBoxIdx = -1");
    env.$$(".class-chip")[1].click();
    assert.equal(env.eval("state.activeClassId"), 1);

    // keyboard angka memilih kelas & box terpilih
    env.eval("state.selectedBoxIdx = 0");
    env.key(env.doc.body, "1");
    assert.equal(env.eval("state.activeClassId"), 0);
    assert.equal(env.eval("state.boxes[0].class_id"), 0);
    env.key(env.doc.body, "9");
    assert.equal(env.eval("state.activeClassId"), 0);
    env.eval("state.selectedBoxIdx = -1");
    env.key(env.doc.body, "2");
    assert.equal(env.eval("state.activeClassId"), 1);

    // input confidence dan tombol reset zoom
    env.input(env.$("lbl-input-conf"), "55");
    assert.equal(env.$("lbl-conf-val").textContent, "55%");
    env.eval("state.zoom = 2; state.pan = {x: 10, y: 20}");
    env.click(env.$("btn-reset-zoom"));
    assert.equal(env.eval("state.zoom"), 1);
    assert.equal(env.eval("state.pan.x"), 0);
    assert.equal(env.$("btn-reset-zoom").textContent, "100%");
  } finally {
    env.close();
  }
});

test("konfirmasi modal: clear all batal/tutup/ok, undo, delete box, fallback window.confirm", async () => {
  const env = await loadedPage();
  try {
    await loadCurrentImage(env);
    // tanpa box -> tidak membuka modal
    env.eval("state.boxes = []; state.selectedBoxIdx = -1");
    env.click(env.$("btn-clear-all"));
    assert.equal(env.dialogOpen("modal-confirm"), false);
    assert.equal(env.$("btn-delete-box").disabled, true);

    env.eval("state.boxes = [{class_id:0,x:0.5,y:0.5,w:0.2,h:0.2},{class_id:1,x:0.2,y:0.2,w:0.1,h:0.1}]");
    env.call("renderBoxList");

    // buka lalu tutup lewat data-close -> batal
    env.click(env.$("btn-clear-all"));
    assert.equal(env.dialogOpen("modal-confirm"), true);
    assert.equal(env.$("confirm-title").textContent, "Kosongkan Semua Box?");
    assert.match(env.$("confirm-desc").textContent, /2 bounding box/);
    assert.equal(env.$("btn-confirm-ok").textContent, "Kosongkan");
    assert.equal(env.$("btn-confirm-ok").className, "btn btn-danger");
    env.$("modal-confirm").querySelector("[data-close]").click();
    await env.settle();
    assert.equal(env.dialogOpen("modal-confirm"), false);
    assert.equal(env.eval("state.boxes.length"), 2);

    // buka lalu panggil close() -> resolve false
    const pCancel = env.call("askConfirm", { message: "Pesan" });
    assert.equal(env.$("confirm-title").textContent, "Konfirmasi");
    assert.equal(env.$("btn-confirm-ok").className, "btn btn-primary");
    env.$("modal-confirm").close();
    assert.equal(await pCancel, false);

    // setuju -> kosongkan, undo mengembalikan
    env.click(env.$("btn-clear-all"));
    env.$("btn-confirm-ok").click();
    await env.settle();
    assert.equal(env.eval("state.boxes.length"), 0);
    assert.equal(env.eval("state.dirty"), true);
    assert.equal(env.eval("state.undoStack.length"), 1);
    assert.equal(env.$("btn-undo-box").disabled, false);
    env.click(env.$("btn-undo-box"));
    assert.equal(env.eval("state.boxes.length"), 2);
    assert.equal(env.eval("state.selectedBoxIdx"), -1);

    // tombol hapus box: tanpa pilihan tidak melakukan apa-apa; dengan pilihan menghapus
    env.click(env.$("btn-delete-box"));
    assert.equal(env.eval("state.boxes.length"), 2);
    env.eval("state.selectedBoxIdx = 1");
    env.click(env.$("btn-delete-box"));
    assert.equal(env.eval("state.boxes.length"), 1);
    assert.equal(env.eval("state.selectedBoxIdx"), -1);

    // popUndo saat stack kosong
    env.eval("state.undoStack = []");
    env.call("popUndo");
    assert.equal(env.eval("state.boxes.length"), 1);
  } finally {
    env.close();
  }
});

test("daftar box: pilih, hapus inline dengan fokus, fallback kelas, scrollItemIntoView", async () => {
  const env = await loadedPage();
  try {
    await loadCurrentImage(env);
    env.eval(
      "state.boxes = [\n" +
        "  {class_id:0,x:0.5,y:0.5,w:0.2,h:0.2,conf:0.9},\n" +
        "  {class_id:9,x:0.3,y:0.3,w:0.1,h:0.1},\n" +
        "  {class_id:1,x:0.7,y:0.7,w:0.1,h:0.1}\n" +
        "]",
    );
    env.call("renderBoxList");
    const items = env.$$(".box-item");
    assert.equal(items.length, 3);
    assert.match(items[0].textContent, /AI 90%/);
    assert.match(items[1].textContent, /class_9/);

    itemSelect(items, 1);

    // pilih via klik saat fokus di dalam daftar
    const selectBtn = env.$$(".box-item-select")[1];
    selectBtn.focus();
    selectBtn.click();
    assert.equal(env.eval("state.selectedBoxIdx"), 1);
    assert.equal(env.$$(".box-item")[1].classList.contains("active"), true);

    // hapus inline saat fokus pada tombol hapus -> fokus pindah ke tombol berikutnya
    const delBtns = env.$$(".btn-del-inline");
    delBtns[1].focus();
    delBtns[1].click();
    assert.equal(env.eval("state.boxes.length"), 2);
    assert.equal(env.eval("state.selectedBoxIdx"), -1);
    assert.equal(env.doc.activeElement, env.$$(".box-item-select")[1]);

    // hapus elemen terakhir -> fokus ke box list
    env.$$(".btn-del-inline")[1].click();
    assert.equal(env.eval("state.boxes.length"), 1);

    // hapus tanpa fokus pada tombol
    env.$$(".btn-del-inline")[0].click();
    assert.equal(env.eval("state.boxes.length"), 0);

    // scrollItemIntoView
    const container = env.doc.createElement("div");
    const item = env.doc.createElement("div");
    container.__rect = { top: 100, bottom: 200, left: 0, right: 100 };
    item.__rect = { top: 50, bottom: 80, left: 0, right: 100 };
    container.scrollTop = 0;
    env.call("scrollItemIntoView", container, item);
    assert.equal(container.scrollTop, -50);
    item.__rect = { top: 250, bottom: 300, left: 0, right: 100 };
    env.call("scrollItemIntoView", container, item);
    assert.equal(container.scrollTop, 50);
    item.__rect = { top: 120, bottom: 180, left: 0, right: 100 };
    env.call("scrollItemIntoView", container, item);
    assert.equal(container.scrollTop, 50);
    env.call("scrollItemIntoView", null, item);
    env.call("scrollItemIntoView", container, null);

    // antrean: keyboard Enter/Spasi/klik, fokus dipulihkan
    env.eval("state.filteredImages = [{filename:'a.jpg',url:'/a.jpg',has_label:false,box_count:0},{filename:'b.jpg',url:'/b.jpg',has_label:true,box_count:1}]; state.images = [...state.filteredImages]; state.currentIndex = 0; state.dirty = false");
    env.call("renderQueue");
    const qItems = env.$$(".queue-item");
    qItems[0].focus();
    env.key(qItems[0], "x");
    qItems[0].click();
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 0);
    const qItems2 = env.$$(".queue-item");
    env.key(qItems2[1], "Enter");
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 1);
    const qItems3 = env.$$(".queue-item");
    env.key(qItems3[0], " ");
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 0);
    assert.equal(env.eval("state.dirty"), false);
  } finally {
    env.close();
  }
});

function itemSelect(items, idx) {
  const btn = items[idx].querySelector(".box-item-select");
  btn.click();
}

test("geometri: drawRect, zoom/pan, norm/px, handles, hit test, IoU", async () => {
  const env = await basePage();
  try {
    // tanpa gambar
    env.call("computeImageRect");
    assert.equal(JSON.parse(env.eval("JSON.stringify(state.drawRect)")).w, 0);

    env.eval("state.imgObj = {naturalWidth: 800, naturalHeight: 600, width: 800, height: 600}");
    env.call("computeImageRect");
    let rect = JSON.parse(env.eval("JSON.stringify(state.drawRect)"));
    assert.equal(rect.x, 0);
    assert.equal(rect.y, 0);
    assert.equal(rect.w, 800);
    assert.equal(rect.h, 600);

    // ukuran nol -> drawRect lama dipertahankan
    env.eval("state.imgObj = {naturalWidth: 0, naturalHeight: 0, width: 0, height: 0}");
    env.call("computeImageRect");
    assert.equal(JSON.parse(env.eval("JSON.stringify(state.drawRect)")).w, 800);

    // fallback width/height, zoom dan pan
    env.eval("state.imgObj = {width: 100, height: 50}; state.zoom = 2; state.pan = {x: 10, y: 5}");
    env.call("computeImageRect");
    rect = JSON.parse(env.eval("JSON.stringify(state.drawRect)"));
    assert.ok(rect.w > 0);

    env.call("resetZoom");
    env.eval("state.imgObj = {naturalWidth: 800, naturalHeight: 600, width: 800, height: 600}");
    env.call("computeImageRect");

    const px = JSON.parse(env.eval("JSON.stringify(normToPx({x:0.5,y:0.5,w:0.25,h:0.25}))"));
    assert.equal(px.x1, 300);
    assert.equal(px.y1, 225);
    assert.equal(px.x2, 500);
    assert.equal(px.y2, 375);

    const norm = JSON.parse(env.eval("JSON.stringify(pxToNorm(300, 225, 500, 375))"));
    assert.equal(norm.x, 0.5);
    assert.equal(norm.w, 0.25);
    // clamp di luar batas gambar
    const clamp = JSON.parse(env.eval("JSON.stringify(pxToNorm(-100, -100, 2000, 2000))"));
    assert.equal(clamp.x, 0.5);
    assert.equal(clamp.w, 1);

    const handles = JSON.parse(env.eval("JSON.stringify(getHandles({x1:300,y1:225,x2:500,y2:375}))"));
    assert.equal(handles.length, 8);
    const cursors = handles.map((h) => h.cursor);
    assert.ok(cursors.includes("nwse-resize"));
    assert.ok(cursors.includes("ns-resize"));
    assert.ok(cursors.includes("nesw-resize"));
    assert.ok(cursors.includes("ew-resize"));

    assert.equal(env.eval("hitTestHandle({x1:300,y1:225,x2:500,y2:375}, 303, 226).id"), "nw");
    assert.equal(env.eval("hitTestHandle({x1:300,y1:225,x2:500,y2:375}, 400, 300)"), null);

    env.eval("state.boxes = [\n" +
      " {class_id:0,x:0.5,y:0.5,w:0.5,h:0.5},\n" +
      " {class_id:0,x:0.5,y:0.5,w:0.2,h:0.2},\n" +
      " {class_id:0,x:0.1,y:0.1,w:0.05,h:0.05}\n" +
      "]");
    assert.equal(env.eval("hitTestBox(400, 300)"), 1);
    assert.equal(env.eval("hitTestBox(10, 10)"), -1);
    assert.equal(env.eval("hitTestBox(80, 60)"), 2);

    const iou = (a, b) => env.eval(`JSON.stringify(computeBoxIoU(${JSON.stringify(a)}, ${JSON.stringify(b)}))`);
    assert.equal(JSON.parse(iou({ x: 0.5, y: 0.5, w: 0.2, h: 0.2 }, { x: 0.5, y: 0.5, w: 0.2, h: 0.2 })), 1);
    assert.equal(JSON.parse(iou({ x: 0.1, y: 0.1, w: 0.1, h: 0.1 }, { x: 0.9, y: 0.9, w: 0.1, h: 0.1 })), 0);
    assert.equal(JSON.parse(iou({ x: 0.5, y: 0.5, w: 0, h: 0 }, { x: 0.5, y: 0.5, w: 0, h: 0 })), 0);
    const half = JSON.parse(iou({ x: 0.5, y: 0.5, w: 0.2, h: 0.2 }, { x: 0.6, y: 0.5, w: 0.2, h: 0.2 }));
    assert.ok(half > 0 && half < 1);
  } finally {
    env.close();
  }
});

test("gambar kanvas: box terpilih/handle/conf/fallback, preview, crosshair, bg", async () => {
  const env = await basePage();
  try {
    env.call("drawBgCanvas");
    env.call("drawCanvas");
    env.eval("state.imgObj = {naturalWidth: 800, naturalHeight: 600, width: 800, height: 600}");
    env.call("computeImageRect");
    env.eval("state.classes = ['Retak', 'Gores']");
    env.eval("state.boxes = [\n" +
      " {class_id:0,x:0.5,y:0.5,w:0.2,h:0.2,conf:0.9},\n" +
      " {class_id:7,x:0.05,y:0.02,w:0.1,h:0.1},\n" +
      " {class_id:1,x:0.8,y:0.8,w:0.1,h:0.1}\n" +
      "]");
    env.eval("state.selectedBoxIdx = 0; state.previewBox = {x:10,y:10,w:50,h:50}; state.activeClassId = 1");
    env.eval("state.mousePos = {x:400,y:300,inside:true}; state.interaction = {mode:'draw'}");
    env.call("drawBgCanvas");
    env.call("drawCanvas");
    // preview + crosshair di luar gambar
    env.eval("state.mousePos = {x:-10,y:-10,inside:true}; state.interaction = null");
    env.call("drawCanvas");
    env.eval("state.mousePos = {x:400,y:300,inside:false}; state.interaction = {mode:'move'}");
    env.call("drawCanvas");
    env.eval("state.previewBox = null; state.selectedBoxIdx = -1; state.interaction = null; state.mousePos = {x:0,y:0,inside:false}");
    env.call("drawCanvas");

    // tombol reset zoom memiliki listener
    env.eval("state.zoom = 3");
    env.click(env.$("btn-reset-zoom"));
    assert.equal(env.eval("state.zoom"), 1);
  } finally {
    env.close();
  }
});

test("wheel zoom, contextmenu, mouseleave", async () => {
  const env = await basePage();
  try {
    // tanpa gambar: wheel diabaikan
    env.fire(env.$("annotator-canvas"), "wheel", { deltaY: -100, clientX: 100, clientY: 100 });
    assert.equal(env.eval("state.zoom"), 1);

    env.eval("state.imgObj = {naturalWidth: 800, naturalHeight: 600, width: 800, height: 600}");
    env.call("computeImageRect");
    const canvas = env.$("annotator-canvas");
    const evZoomIn = env.fire(canvas, "wheel", { deltaY: -100, clientX: 200, clientY: 150 });
    assert.equal(evZoomIn.defaultPrevented, true);
    assert.ok(env.eval("state.zoom") > 1);
    assert.equal(env.$("btn-reset-zoom").textContent, `${Math.round(env.eval("state.zoom") * 100)}%`);
    assert.ok(env.eval("state.pan.x") !== 0 || env.eval("state.pan.y") !== 0);

    // zoom sampai batas 5
    for (let i = 0; i < 15; i++) {
      env.fire(canvas, "wheel", { deltaY: -100, clientX: 300, clientY: 200 });
    }
    assert.equal(env.eval("state.zoom"), 5);
    // zoom keluar sampai 100%
    for (let i = 0; i < 30; i++) {
      env.fire(canvas, "wheel", { deltaY: 100, clientX: 300, clientY: 200 });
    }
    assert.equal(env.eval("state.zoom"), 1);
    assert.equal(env.eval("state.pan.x"), 0);
    assert.equal(env.$("btn-reset-zoom").textContent, "100%");

    // zoom pada gambar dengan ukuran nol
    env.eval("state.imgObj = {naturalWidth: 0, naturalHeight: 0, width: 0, height: 0}");
    env.fire(canvas, "wheel", { deltaY: -100, clientX: 100, clientY: 100 });
    env.call("resetZoom");
    env.eval("state.imgObj = {naturalWidth: 800, naturalHeight: 600, width: 800, height: 600}");
    env.call("computeImageRect");

    const ctxEv = env.fire(canvas, "contextmenu");
    assert.equal(ctxEv.defaultPrevented, true);

    // mouseleave
    env.eval("state.mousePos = {x:10,y:10,inside:false}");
    env.fire(canvas, "mouseleave");
    env.eval("state.mousePos = {x:10,y:10,inside:true}");
    env.fire(canvas, "mouseleave");
    assert.equal(env.eval("state.mousePos.inside"), false);
  } finally {
    env.close();
  }
});

test("mouse: pan, gambar box, pindah, resize handle, hover cursor, clamp", async () => {
  const env = await basePage();
  try {
    const canvas = env.$("annotator-canvas");
    // semua handler mouse tanpa gambar -> return
    env.fire(canvas, "mousedown", { clientX: 100, clientY: 100 });
    env.fire(env.win, "mousemove", { clientX: 100, clientY: 100 });
    env.fire(env.win, "mouseup");
    assert.equal(env.eval("state.interaction"), null);

    env.eval("state.imgObj = {naturalWidth: 800, naturalHeight: 600, width: 800, height: 600}");
    env.call("computeImageRect");
    env.eval("state.classes = ['Retak', 'Gores']");

    // tombol selain kiri/tengah/kanan
    env.fire(canvas, "mousedown", { clientX: 50, clientY: 50, button: 3 });
    assert.equal(env.eval("state.interaction"), null);

    // pan dengan tombol tengah
    env.fire(canvas, "mousedown", { clientX: 100, clientY: 100, button: 1 });
    assert.equal(env.eval("state.interaction.mode"), "pan");
    assert.equal(canvas.style.cursor, "grabbing");
    env.fire(env.win, "mousemove", { clientX: 130, clientY: 120, target: canvas });
    assert.equal(env.eval("state.pan.x"), 30);
    assert.equal(env.eval("state.pan.y"), 20);
    env.fire(env.win, "mouseup", { target: canvas });
    assert.equal(env.eval("state.interaction"), null);
    assert.equal(canvas.style.cursor, "crosshair");
    env.eval("state.pan = {x:0,y:0}");
    env.call("computeImageRect");

    // tanpa kelas -> toast baseline dan tidak mulai interaksi
    env.eval("state.classes = []");
    env.fire(canvas, "mousedown", { clientX: 100, clientY: 100 });
    assert.equal(env.eval("state.interaction"), null);
    assert.match(env.$("toast-container").textContent, /tidak memiliki kelas defek/);
    env.eval("state.classes = ['Retak', 'Gores']");

    // menggambar box baru
    env.fire(canvas, "mousedown", { clientX: 100, clientY: 100 });
    assert.equal(env.eval("state.interaction.mode"), "draw");
    assert.ok(env.eval("state.previewBox"));
    env.fire(env.win, "mousemove", { clientX: 250, clientY: 220, target: canvas });
    assert.equal(env.eval("state.previewBox.w"), 150);
    env.fire(env.win, "mousemove", { clientX: -50, clientY: -50, target: canvas });
    assert.equal(env.eval("state.previewBox.w"), 100);
    env.fire(env.win, "mouseup", { target: canvas });
    assert.equal(env.eval("state.boxes.length"), 1);
    assert.equal(env.eval("state.selectedBoxIdx"), 0);
    assert.equal(env.eval("state.dirty"), true);
    assert.equal(env.eval("state.boxes[0].class_id"), 0);

    // gambar box sangat kecil -> dibuang
    env.eval("state.dirty = false");
    env.fire(canvas, "mousedown", { clientX: 100, clientY: 100 });
    env.fire(env.win, "mousemove", { clientX: 102, clientY: 103, target: canvas });
    env.fire(env.win, "mouseup", { target: canvas });
    assert.equal(env.eval("state.boxes.length"), 1);

    // hover tanpa interaksi: atas box -> move, handle -> cursor handle, luar -> crosshair
    const boxPx = JSON.parse(env.eval("JSON.stringify(normToPx(state.boxes[0]))"));
    env.eval("state.selectedBoxIdx = -1");
    env.fire(canvas, "mousemove", { clientX: (boxPx.x1 + boxPx.x2) / 2, clientY: (boxPx.y1 + boxPx.y2) / 2, target: canvas });
    assert.equal(canvas.style.cursor, "move");
    env.eval("state.selectedBoxIdx = 0");
    env.fire(canvas, "mousemove", { clientX: boxPx.x1, clientY: boxPx.y1, target: canvas });
    assert.ok(canvas.style.cursor.endsWith("resize"));
    env.fire(canvas, "mousemove", { clientX: 790, clientY: 590, target: canvas });
    assert.equal(canvas.style.cursor, "crosshair");
    assert.equal(env.eval("state.mousePos.inside"), true);
    // keluar dari canvas (target != canvas)
    env.fire(env.win, "mousemove", { clientX: 790, clientY: 590, target: env.doc.body });
    assert.equal(env.eval("state.mousePos.inside"), false);

    // pindah box yang ada (move)
    env.eval("state.selectedBoxIdx = 0; state.dirty = false; state.undoStack = []");
    const centerX = (boxPx.x1 + boxPx.x2) / 2;
    const centerY = (boxPx.y1 + boxPx.y2) / 2;
    env.fire(canvas, "mousedown", { clientX: centerX, clientY: centerY });
    assert.equal(env.eval("state.interaction.mode"), "move");
    env.fire(env.win, "mousemove", { clientX: centerX + 50, clientY: centerY + 30, target: canvas });
    assert.equal(env.eval("state.dirty"), true);
    // geser melewati batas kanan -> di-clamp
    env.fire(env.win, "mousemove", { clientX: 2000, clientY: 2000, target: canvas });
    env.fire(env.win, "mouseup", { target: canvas });
    assert.equal(env.eval("state.interaction"), null);

    // resize handle tenggara (se)
    const newBox = JSON.parse(env.eval("JSON.stringify(normToPx(state.boxes[0]))"));
    env.fire(canvas, "mousedown", { clientX: newBox.x2, clientY: newBox.y2 });
    assert.equal(env.eval("state.interaction.mode"), "resize");
    assert.equal(env.eval("state.interaction.handle"), "se");
    env.fire(env.win, "mousemove", { clientX: newBox.x2 - 20, clientY: newBox.y2 - 20, target: canvas });
    env.fire(env.win, "mouseup", { target: canvas });

    // resize handle barat laut (nw) melewati batas minimum 6px
    const after = JSON.parse(env.eval("JSON.stringify(normToPx(state.boxes[0]))"));
    env.eval("state.selectedBoxIdx = 0");
    env.fire(canvas, "mousedown", { clientX: after.x1, clientY: after.y1 });
    assert.equal(env.eval("state.interaction.handle"), "nw");
    env.fire(env.win, "mousemove", { clientX: after.x2 + 100, clientY: after.y2 + 100, target: canvas });
    env.fire(env.win, "mouseup", { target: canvas });

    // resize handle n dan w
    const after2 = JSON.parse(env.eval("JSON.stringify(normToPx(state.boxes[0]))"));
    env.eval("state.selectedBoxIdx = 0");
    const nHandle = JSON.parse(env.eval(`JSON.stringify(getHandles(normToPx(state.boxes[0])).find(h => h.id === 'n'))`));
    env.fire(canvas, "mousedown", { clientX: nHandle.x, clientY: nHandle.y });
    if (env.eval("state.interaction && state.interaction.mode") === "resize") {
      env.fire(env.win, "mousemove", { clientX: nHandle.x, clientY: nHandle.y + 30, target: canvas });
      env.fire(env.win, "mouseup", { target: canvas });
    }
    env.eval("state.selectedBoxIdx = 0");
    const wHandle = JSON.parse(env.eval(`JSON.stringify(getHandles(normToPx(state.boxes[0])).find(h => h.id === 'w'))`));
    env.fire(canvas, "mousedown", { clientX: wHandle.x, clientY: wHandle.y });
    if (env.eval("state.interaction && state.interaction.mode") === "resize") {
      env.fire(env.win, "mousemove", { clientX: wHandle.x + 20, clientY: wHandle.y, target: canvas });
      env.fire(env.win, "mouseup", { target: canvas });
    }
    assert.ok(after2.x1 >= 0);

    // mouseup tanpa interaksi
    env.fire(env.win, "mouseup", { target: canvas });
  } finally {
    env.close();
  }
});

test("auto-predict gambar aktif: model, smart merge (baru/sudah ada), replace, kosong, error, shortcut E", async () => {
  const env = await loadedPage();
  try {
    await loadCurrentImage(env);
    env.eval("state.boxes = []; state.selectedBoxIdx = -1; state.dirty = false; state.undoStack = []");
    env.input(env.$("lbl-input-conf"), "50");
    assert.equal(env.eval("parseInt(elConf.value, 10)"), 50);

    // tanpa item aktif -> return
    env.eval("state.currentIndex = -1");
    await env.call("runAutoPredictCurrent");
    env.eval("state.currentIndex = 0");

    // smart merge: 1 box baru, 1 tumpang tindih, model baru
    env.eval("state.boxes = [{class_id:0,x:0.5,y:0.5,w:0.2,h:0.2}]");
    env.routes.set("/api/labeling/auto-predict", {
      success: true,
      message: "AI selesai",
      model: "AI_Baru.pt",
      boxes: [
        { class_id: 0, x: 0.5, y: 0.5, w: 0.2, h: 0.2, conf: 0.9 },
        { class_id: 1, x: 0.2, y: 0.2, w: 0.1, h: 0.1, conf: 0.8 },
      ],
    });
    env.click(env.$("btn-auto-predict"));
    await env.settle();
    assert.equal(env.eval("state.activeModel"), "AI_Baru.pt");
    assert.equal(env.eval("state.boxes.length"), 2);
    assert.match(env.$("toast-container").textContent, /\+1 box baru/);
    assert.equal(env.eval("state.selectedBoxIdx"), 1);
    assert.equal(env.$("btn-auto-predict").disabled, false);
    const call = env.fetchCalls.filter((c) => c.url === "/api/labeling/auto-predict").at(-1);
    assert.equal(JSON.parse(call.options.body).conf, 0.5);
    assert.equal(JSON.parse(call.options.body).model_name, "Mentah.pt");

    // semua box sudah ada (IoU >= 0.5)
    env.routes.set("/api/labeling/auto-predict", {
      success: true,
      message: "AI selesai",
      model: "Mentah.pt",
      boxes: [{ class_id: 0, x: 0.5, y: 0.5, w: 0.2, h: 0.2 }],
    });
    env.eval("state.boxes = [{class_id:0,x:0.5,y:0.5,w:0.2,h:0.2}]");
    await env.call("runAutoPredictCurrent");
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Semua box sudah ada di anotasi/);
    assert.equal(env.eval("state.boxes.length"), 1);

    // mode replace
    env.$("lbl-select-merge").value = "replace";
    env.routes.set("/api/labeling/auto-predict", {
      success: true,
      message: "Diganti",
      boxes: [{ class_id: 0, x: 0.3, y: 0.3, w: 0.1, h: 0.1 }],
    });
    await env.call("runAutoPredictCurrent");
    await env.settle();
    assert.equal(env.eval("state.boxes.length"), 1);
    assert.equal(env.eval("state.selectedBoxIdx"), -1);
    assert.equal(env.eval("state.boxes[0].x"), 0.3);
    assert.match(env.$("toast-container").textContent, /Diganti/);
    env.$("lbl-select-merge").value = "smart";

    // tanpa box
    env.routes.set("/api/labeling/auto-predict", { success: true, message: "Tidak ada cacat", boxes: [] });
    await env.call("runAutoPredictCurrent");
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Tidak ada cacat/);

    // error + shortcut E
    env.routes.set("/api/labeling/auto-predict", new Error("model belum siap"));
    await env.call("runAutoPredictCurrent");
    await env.settle();
    assert.match(env.$("toast-container").textContent, /model belum siap/);
    env.eval("state.selectedBoxIdx = -1");
    env.key(env.doc.body, "e");
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/api/labeling/auto-predict").length >= 5, true);
  } finally {
    env.close();
  }
});

test("batch auto-predict: tanpa dataset, semua terlabel, batal, sukses, error", async () => {
  const env = await loadedPage();
  try {
    env.eval("state.dataset = ''");
    env.click(env.$("btn-batch-auto-predict"));
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/api/labeling/auto-predict-batch").length, 0);

    env.eval("state.dataset = 'Mentah'; state.images.forEach(i => i.has_label = true)");
    env.click(env.$("btn-batch-auto-predict"));
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Semua gambar di folder ini sudah dilabel/);

    env.eval("state.images[0].has_label = false; state.images = state.images.slice(0, 2); state.filteredImages = [...state.images]");
    env.click(env.$("btn-batch-auto-predict"));
    assert.equal(env.dialogOpen("modal-confirm"), true);
    assert.equal(env.$("btn-confirm-ok").textContent, "Jalankan");
    assert.match(env.$("confirm-desc").textContent, /1 gambar yang belum dilabel/);
    env.$("modal-confirm").querySelector("[data-close]").click();
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/api/labeling/auto-predict-batch").length, 0);

    env.routes.set("/api/labeling/auto-predict-batch", { success: true, message: "Batch selesai" });
    env.routes.set("/api/labeling/auto-predict", { success: true, message: "AI", boxes: [] });
    env.click(env.$("btn-batch-auto-predict"));
    env.$("btn-confirm-ok").click();
    await env.settle();
    assert.match(env.$("toast-container").textContent, /Batch selesai/);
    const call = env.fetchCalls.filter((c) => c.url === "/api/labeling/auto-predict-batch").at(-1);
    const body = JSON.parse(call.options.body);
    assert.equal(body.only_unlabeled, true);
    assert.equal(body.merge_mode, "smart");
    assert.equal(body.conf, 0.25);
    assert.equal(env.$("btn-batch-auto-predict").disabled, false);

    env.routes.set("/api/labeling/auto-predict-batch", new Error("batch gagal"));
    env.click(env.$("btn-batch-auto-predict"));
    env.$("btn-confirm-ok").click();
    await env.settle();
    assert.match(env.$("toast-container").textContent, /batch gagal/);
  } finally {
    env.close();
  }
});

test("shortcut keyboard, target input/modal, beforeunload, resize", async () => {
  const env = await loadedPage();
  try {
    await loadCurrentImage(env);
    env.eval("state.boxes = [{class_id:0,x:0.5,y:0.5,w:0.2,h:0.2}]; state.selectedBoxIdx = 0; state.undoStack = [JSON.stringify([{class_id:0,x:0.1,y:0.1,w:0.1,h:0.1}])]; state.dirty = true; state.currentIndex = 0; state.filteredImages = [{filename:'a.jpg',url:'/a.jpg',has_label:false,box_count:0},{filename:'b.jpg',url:'/b.jpg',has_label:false,box_count:0}]");
    env.call("renderAll");

    // target input/select/textarea dan contentEditable diabaikan
    env.key(env.$("lbl-input-conf"), "Delete");
    const editable = env.doc.createElement("div");
    Object.defineProperty(editable, "isContentEditable", { value: true });
    env.doc.body.appendChild(editable);
    env.key(editable, "Delete");
    assert.equal(env.eval("state.boxes.length"), 1);

    // modal terbuka -> shortcut diabaikan
    env.click(env.$("btn-add-class"));
    env.key(env.doc.body, "e");
    await env.settle();
    assert.equal(env.fetchCalls.filter((c) => c.url === "/api/labeling/auto-predict").length, 0);
    env.$("modal-add-class").querySelector("[data-close]").click();

    // Ctrl+S
    env.$("modal-add-class").close();
    const evS = env.key(env.doc.body, "s", { ctrlKey: true });
    await env.settle();
    assert.equal(evS.defaultPrevented, true);
    assert.equal(env.fetchCalls.some((c) => c.url === "/api/labeling/annotations" && c.options.method === "POST"), true);
    // Ctrl+Z
    env.key(env.doc.body, "z", { metaKey: true });
    assert.equal(env.eval("state.boxes[0].x"), 0.1);
    // R reset zoom
    env.eval("state.zoom = 2");
    const evR = env.key(env.doc.body, "R");
    assert.equal(evR.defaultPrevented, true);
    assert.equal(env.eval("state.zoom"), 1);
    // Delete/Backspace
    env.eval("state.selectedBoxIdx = 0");
    const evDel = env.key(env.doc.body, "Delete");
    assert.equal(evDel.defaultPrevented, true);
    assert.equal(env.eval("state.boxes.length"), 0);
    env.eval("state.selectedBoxIdx = -1");
    env.key(env.doc.body, "Backspace");
    assert.equal(env.eval("state.boxes.length"), 0);

    // panah kiri/kanan & A/D
    env.eval("state.currentIndex = 0; state.dirty = false");
    env.key(env.doc.body, "ArrowRight");
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 1);
    env.key(env.doc.body, "ArrowLeft");
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 0);
    env.key(env.doc.body, "d");
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 1);
    env.key(env.doc.body, "a");
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 0);
    env.eval("state.currentIndex = 0");
    env.key(env.doc.body, "ArrowLeft");
    await env.settle();
    assert.equal(env.eval("state.currentIndex"), 0);
    env.eval("state.currentIndex = state.filteredImages.length - 1");
    env.key(env.doc.body, "ArrowRight");
    await env.settle();
    env.key(env.doc.body, "d");
    await env.settle();

    // beforeunload
    const evUnload1 = new env.win.Event("beforeunload", { cancelable: true });
    env.eval("state.dirty = false");
    env.win.dispatchEvent(evUnload1);
    assert.equal(evUnload1.defaultPrevented, false);
    env.eval("state.dirty = true");
    const evUnload2 = new env.win.Event("beforeunload", { cancelable: true });
    env.win.dispatchEvent(evUnload2);
    assert.equal(evUnload2.defaultPrevented, true);

    // resize
    env.win.dispatchEvent(new env.win.Event("resize"));
    assert.ok(env.$("annotator-canvas").width >= 300);

    // digit di luar jangkauan
    env.key(env.doc.body, "0");
    env.key(env.doc.body, "9");
  } finally {
    env.close();
  }
});
