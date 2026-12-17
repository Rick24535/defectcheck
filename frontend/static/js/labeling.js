/* Inbuilt HTML5 Canvas YOLO Bounding Box Annotator */

const PALETTE = [
  "#3b82f6",
  "#ef4444",
  "#10b981",
  "#f59e0b",
  "#8b5cf6",
  "#ec4899",
  "#06b6d4",
  "#84cc16",
  "#f97316",
];

/* Selaras dengan core.NO_DEFECT_FOLDER di backend. */
const NO_DEFECT_FOLDER = "normal";

const state = {
  datasets: [],
  dataset: "",
  subfolder: "",
  images: [],
  filteredImages: [],
  filterMode: "all",
  currentIndex: -1,
  classes: ["defect"],
  activeClassId: 0,
  boxes: [], // [{ class_id, x, y, w, h, conf? }] normalized 0..1
  selectedBoxIdx: -1,
  undoStack: [],
  dirty: false,
  imgObj: null,
  drawRect: { x: 0, y: 0, w: 0, h: 0 }, // rendered image bounds inside canvas
  interaction: null, // { mode: 'draw'|'move'|'resize'|'pan', handle, startX, startY, origPx, origPan }
  previewBox: null,
  models: [],
  activeModel: "",
  zoom: 1.0,
  pan: { x: 0, y: 0 },
  mousePos: { x: 0, y: 0, inside: false },
};

const bgCanvas = document.getElementById("annotator-bg-canvas");
const bgCtx = bgCanvas ? bgCanvas.getContext("2d") : null;
const canvas = document.getElementById("annotator-canvas");
const ctx = canvas.getContext("2d");
const stage = document.getElementById("canvas-stage");

const elDataset = document.getElementById("lbl-select-dataset");
const elSubfolder = document.getElementById("lbl-select-subfolder");
const elFilter = document.getElementById("lbl-filter-status");
const elModel = document.getElementById("lbl-select-model");
const elConf = document.getElementById("lbl-input-conf");
const elConfVal = document.getElementById("lbl-conf-val");
const elMerge = document.getElementById("lbl-select-merge");
const elResetZoom = document.getElementById("btn-reset-zoom");
const elClassChips = document.getElementById("class-chip-list");
const elBoxList = document.getElementById("box-list");
const elBoxCount = document.getElementById("box-count-label");
const elQueue = document.getElementById("image-queue");
const elQueueCount = document.getElementById("queue-count-label");
const elProgress = document.getElementById("labeling-progress-badge");
const elImageLabel = document.getElementById("current-image-label");
const elDirty = document.getElementById("dirty-indicator");
const elSaved = document.getElementById("saved-indicator");
const elImagePos = document.getElementById("image-position");
const elPrevImg = document.getElementById("btn-prev-img");
const elNextImg = document.getElementById("btn-next-img");
const elUndoBtn = document.getElementById("btn-undo-box");
const elDeleteBoxBtn = document.getElementById("btn-delete-box");
const elClearAllBtn = document.getElementById("btn-clear-all");
const elAutoPredictBtn = document.getElementById("btn-auto-predict");
const elBatchPredictBtn = document.getElementById("btn-batch-auto-predict");
const elClassModal = document.getElementById("modal-add-class");
const elNewClassInput = document.getElementById("input-new-class");
const elNewClassError = document.getElementById("add-class-error");
const elConfirmModal = document.getElementById("modal-confirm");

function classColor(clsId) {
  return PALETTE[Math.abs(clsId) % PALETTE.length];
}

function setDirty(flag, showSaved = false) {
  state.dirty = flag;
  if (elDirty) elDirty.style.display = flag ? "inline-flex" : "none";
  if (elSaved) elSaved.style.display = !flag && showSaved ? "inline-flex" : "none";
}

function updateActionState() {
  if (elPrevImg) elPrevImg.disabled = state.currentIndex <= 0;
  if (elNextImg) {
    elNextImg.disabled =
      state.currentIndex < 0 || state.currentIndex >= state.filteredImages.length - 1;
  }
  if (elUndoBtn) elUndoBtn.disabled = !state.undoStack.length;
  if (elDeleteBoxBtn) elDeleteBoxBtn.disabled = state.selectedBoxIdx < 0;
  if (elClearAllBtn) elClearAllBtn.disabled = !state.boxes.length;
  const saveBtn = document.getElementById("btn-save-labels");
  if (saveBtn) saveBtn.disabled = state.currentIndex < 0;
  if (elImagePos) {
    const hasPosition = state.currentIndex >= 0 && state.filteredImages.length > 0;
    elImagePos.style.display = hasPosition ? "inline-block" : "none";
    if (hasPosition) {
      elImagePos.textContent = `${state.currentIndex + 1} / ${state.filteredImages.length}`;
    }
  }
}

function scrollItemIntoView(container, item) {
  if (!container || !item) return;
  const box = container.getBoundingClientRect();
  const target = item.getBoundingClientRect();
  if (target.top < box.top) container.scrollTop += target.top - box.top;
  else if (target.bottom > box.bottom) container.scrollTop += target.bottom - box.bottom;
}

let confirmResolve = null;

function settleConfirm(value) {
  const resolve = confirmResolve;
  confirmResolve = null;
  if (resolve) resolve(value);
}

function askConfirm({ title, message, confirmLabel = "Lanjutkan", danger = false } = {}) {
  if (!elConfirmModal) return Promise.resolve(window.confirm(message || title));
  document.getElementById("confirm-title").textContent = title || "Konfirmasi";
  document.getElementById("confirm-desc").textContent = message || "";
  const okBtn = document.getElementById("btn-confirm-ok");
  okBtn.textContent = confirmLabel;
  okBtn.className = `btn ${danger ? "btn-danger" : "btn-primary"}`;
  settleConfirm(false);
  const promise = new Promise((resolve) => {
    confirmResolve = resolve;
  });
  openModalLayer(elConfirmModal);
  return promise;
}

if (elConfirmModal) {
  elConfirmModal.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => elConfirmModal.close());
  });
  document.getElementById("btn-confirm-ok").addEventListener("click", () => {
    settleConfirm(true);
    elConfirmModal.close();
  });
  elConfirmModal.addEventListener("close", () => settleConfirm(false));
}

if (elClassModal) {
  elClassModal.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => elClassModal.close());
  });
}

function resetZoom() {
  state.zoom = 1.0;
  state.pan = { x: 0, y: 0 };
  if (elResetZoom) elResetZoom.textContent = "100%";
  computeImageRect();
  drawBgCanvas();
  drawCanvas();
}

function pushUndo() {
  state.undoStack.push(JSON.stringify(state.boxes));
  if (state.undoStack.length > 40) state.undoStack.shift();
}

function popUndo() {
  if (!state.undoStack.length) return;
  state.boxes = JSON.parse(state.undoStack.pop());
  state.selectedBoxIdx = -1;
  setDirty(true);
  renderAll();
}

function fitCanvasToStage() {
  if (!stage || !canvas) return;
  const rect = stage.getBoundingClientRect();
  const w = Math.max(300, Math.floor(rect.width));
  const h = Math.max(300, Math.floor(rect.height));
  canvas.width = w;
  canvas.height = h;
  if (bgCanvas) {
    bgCanvas.width = w;
    bgCanvas.height = h;
  }
  computeImageRect();
  drawBgCanvas();
  drawCanvas();
}

function computeImageRect() {
  if (!state.imgObj) {
    state.drawRect = { x: 0, y: 0, w: 0, h: 0 };
    return;
  }
  const cw = canvas.width;
  const ch = canvas.height;
  const iw = state.imgObj.naturalWidth || state.imgObj.width;
  const ih = state.imgObj.naturalHeight || state.imgObj.height;
  if (!iw || !ih) return;
  const baseScale = Math.min(cw / iw, ch / ih);
  const w = iw * baseScale * state.zoom;
  const h = ih * baseScale * state.zoom;
  state.drawRect = {
    x: (cw - w) / 2 + state.pan.x,
    y: (ch - h) / 2 + state.pan.y,
    w,
    h,
  };
}

function normToPx(b) {
  const r = state.drawRect;
  const bw = b.w * r.w;
  const bh = b.h * r.h;
  const x1 = r.x + b.x * r.w - bw / 2;
  const y1 = r.y + b.y * r.h - bh / 2;
  return { x1, y1, x2: x1 + bw, y2: y1 + bh, w: bw, h: bh };
}

function pxToNorm(x1, y1, x2, y2) {
  const r = state.drawRect;
  const minX = Math.max(r.x, Math.min(x1, x2));
  const maxX = Math.min(r.x + r.w, Math.max(x1, x2));
  const minY = Math.max(r.y, Math.min(y1, y2));
  const maxY = Math.min(r.y + r.h, Math.max(y1, y2));
  const w = (maxX - minX) / r.w;
  const h = (maxY - minY) / r.h;
  const x = (minX - r.x) / r.w + w / 2;
  const y = (minY - r.y) / r.h + h / 2;
  return { x, y, w, h };
}

function getHandles(px) {
  const mx = (px.x1 + px.x2) / 2;
  const my = (px.y1 + px.y2) / 2;
  return [
    { id: "nw", x: px.x1, y: px.y1, cursor: "nwse-resize" },
    { id: "n", x: mx, y: px.y1, cursor: "ns-resize" },
    { id: "ne", x: px.x2, y: px.y1, cursor: "nesw-resize" },
    { id: "e", x: px.x2, y: my, cursor: "ew-resize" },
    { id: "se", x: px.x2, y: px.y2, cursor: "nwse-resize" },
    { id: "s", x: mx, y: px.y2, cursor: "ns-resize" },
    { id: "sw", x: px.x1, y: px.y2, cursor: "nesw-resize" },
    { id: "w", x: px.x1, y: my, cursor: "ew-resize" },
  ];
}

function drawBgCanvas() {
  if (!bgCanvas || !bgCtx) return;
  bgCtx.clearRect(0, 0, bgCanvas.width, bgCanvas.height);
  if (!state.imgObj) {
    bgCtx.fillStyle = "#8d96a0";
    bgCtx.font = "14px 'IBM Plex Sans', sans-serif";
    bgCtx.textAlign = "center";
    bgCtx.fillText("Tidak ada gambar untuk ditampilkan", bgCanvas.width / 2, bgCanvas.height / 2);
    return;
  }
  const r = state.drawRect;
  bgCtx.drawImage(state.imgObj, r.x, r.y, r.w, r.h);
}

function drawCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!state.imgObj) {
    if (!bgCtx) {
      ctx.fillStyle = "#8d96a0";
      ctx.font = "14px 'IBM Plex Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Tidak ada gambar untuk ditampilkan", canvas.width / 2, canvas.height / 2);
    }
    return;
  }

  if (!bgCtx) {
    const r = state.drawRect;
    ctx.drawImage(state.imgObj, r.x, r.y, r.w, r.h);
  }

  state.boxes.forEach((b, idx) => {
    const px = normToPx(b);
    const color = classColor(b.class_id);
    const selected = idx === state.selectedBoxIdx;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = selected ? 2.5 : 2;
    ctx.fillStyle = color + (selected ? "33" : "1c");
    ctx.fillRect(px.x1, px.y1, px.w, px.h);
    ctx.strokeRect(px.x1, px.y1, px.w, px.h);

    const clsName = state.classes[b.class_id] || `class_${b.class_id}`;
    const confStr = typeof b.conf === "number" ? ` ${Math.round(b.conf * 100)}%` : "";
    const tagText = `${clsName}${confStr}`;
    ctx.font = "600 11px 'IBM Plex Sans', sans-serif";
    const textW = ctx.measureText(tagText).width + 10;
    const tagY = px.y1 > 20 ? px.y1 - 18 : px.y1;
    ctx.fillStyle = color;
    ctx.fillRect(px.x1, tagY, textW, 18);
    ctx.fillStyle = "#ffffff";
    ctx.textBaseline = "middle";
    ctx.fillText(tagText, px.x1 + 5, tagY + 9);

    if (selected) {
      getHandles(px).forEach((h) => {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.fillRect(h.x - 4, h.y - 4, 8, 8);
        ctx.strokeRect(h.x - 4, h.y - 4, 8, 8);
      });
    }
    ctx.restore();
  });

  if (state.previewBox) {
    const p = state.previewBox;
    const color = classColor(state.activeClassId);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 2;
    ctx.strokeRect(p.x, p.y, p.w, p.h);
    ctx.restore();
  }

  if (
    state.mousePos.inside &&
    (!state.interaction || state.interaction.mode === "draw")
  ) {
    const r = state.drawRect;
    const gx = state.mousePos.x;
    const gy = state.mousePos.y;
    if (gx >= r.x && gx <= r.x + r.w && gy >= r.y && gy <= r.y + r.h) {
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(gx, r.y);
      ctx.lineTo(gx, r.y + r.h);
      ctx.moveTo(r.x, gy);
      ctx.lineTo(r.x + r.w, gy);
      ctx.stroke();
      ctx.restore();
    }
  }
}

function renderClasses() {
  elClassChips.replaceChildren();
  if (!state.classes.length) {
    elClassChips.innerHTML = `
      <div class="empty-state" style="padding: 12px 4px;">
        <span class="material-symbols-outlined">label_off</span>
        <div class="empty-state-title">Belum ada kelas defek</div>
        <div class="empty-state-hint">Folder ini baseline Normal. Gunakan tombol "+ Kelas" untuk menambah kelas.</div>
      </div>
    `;
    return;
  }
  state.classes.forEach((name, idx) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `class-chip ${state.activeClassId === idx ? "active" : ""}`;
    chip.setAttribute("aria-pressed", state.activeClassId === idx ? "true" : "false");
    chip.innerHTML = `<span class="class-dot" style="background:${classColor(idx)}"></span><span>${idx + 1}. ${escapeHTML(name)}</span>`;
    chip.addEventListener("click", () => {
      state.activeClassId = idx;
      if (state.selectedBoxIdx >= 0 && state.boxes[state.selectedBoxIdx]) {
        pushUndo();
        state.boxes[state.selectedBoxIdx].class_id = idx;
        setDirty(true);
        renderBoxList();
      }
      // Cukup update state chip + canvas. renderAll() di sini membuat seluruh
      // daftar gambar (queue) dan chip dibangun ulang tiap klik -> berkedip.
      elClassChips.querySelectorAll(".class-chip").forEach((c, i) => {
        c.classList.toggle("active", i === idx);
        c.setAttribute("aria-pressed", i === idx ? "true" : "false");
      });
      drawCanvas();
    });
    elClassChips.appendChild(chip);
  });
}

function renderBoxList() {
  elBoxCount.textContent = String(state.boxes.length);
  updateActionState();
  elBoxList.replaceChildren();
  if (!state.boxes.length) {
    elBoxList.innerHTML = `
      <div class="empty-state" style="padding: 12px 4px;">
        <span class="material-symbols-outlined" aria-hidden="true">select</span>
        <div class="empty-state-title">Belum ada bounding box</div>
        <div class="empty-state-hint">Tarik pada gambar untuk membuat box baru.</div>
      </div>
    `;
    return;
  }
  state.boxes.forEach((b, idx) => {
    const item = document.createElement("div");
    const isSelected = idx === state.selectedBoxIdx;
    item.className = `box-item ${isSelected ? "active" : ""}`;
    item.setAttribute("role", "group");
    const clsName = state.classes[b.class_id] || `class_${b.class_id}`;
    const confBadge =
      typeof b.conf === "number"
        ? `<span class="badge badge-info" style="font-size:0.625rem; padding:1px 5px;">AI ${Math.round(b.conf * 100)}%</span>`
        : "";
    item.innerHTML = `
      <button type="button" class="box-item-select" aria-pressed="${isSelected ? "true" : "false"}" aria-label="Pilih bounding box ${idx + 1}, kelas ${escapeHTML(clsName)}">
        <span class="class-dot" style="background:${classColor(b.class_id)}"></span>
        <span>${escapeHTML(clsName)}</span>
        ${confBadge}
      </button>
      <button type="button" class="btn-del-inline" aria-label="Hapus bounding box ${idx + 1}" title="Hapus">&times;</button>
    `;
    item.querySelector(".box-item-select").addEventListener("click", () => selectBox(idx));
    item.querySelector(".btn-del-inline").addEventListener("click", (e) => {
      const hadFocus = document.activeElement === e.currentTarget;
      pushUndo();
      state.boxes.splice(idx, 1);
      state.selectedBoxIdx = -1;
      setDirty(true);
      renderBoxList();
      drawCanvas();
      if (hadFocus) {
        const btns = elBoxList.querySelectorAll(".box-item-select");
        const next = btns[Math.min(idx, btns.length - 1)];
        if (next) next.focus();
        else elBoxList.focus();
      }
    });
    elBoxList.appendChild(item);
    if (isSelected) scrollItemIntoView(elBoxList, item);
  });
}

function selectBox(idx) {
  const hadFocus = elBoxList.contains(document.activeElement);
  state.selectedBoxIdx = idx;
  renderBoxList();
  drawCanvas();
  if (hadFocus) {
    const btns = elBoxList.querySelectorAll(".box-item-select");
    if (btns[idx]) btns[idx].focus();
  }
}

function renderQueue() {
  const restoreFocus = elQueue.contains(document.activeElement);
  const totalLabeled = state.images.filter((i) => i.has_label).length;
  elProgress.textContent = `${totalLabeled} / ${state.images.length} Terlabel`;
  elQueueCount.textContent = String(state.filteredImages.length);
  if (elFilter && elFilter.options.length >= 3) {
    elFilter.options[0].textContent = `Semua Gambar (${state.images.length})`;
    elFilter.options[1].textContent = `Belum Dilabel (${state.images.length - totalLabeled})`;
    elFilter.options[2].textContent = `Sudah Dilabel (${totalLabeled})`;
  }

  elQueue.replaceChildren();
  if (!state.filteredImages.length) {
    elQueue.innerHTML = `
      <div class="empty-state" style="padding: 12px 4px;">
        <span class="material-symbols-outlined" aria-hidden="true">image_not_supported</span>
        <div class="empty-state-title">Tidak ada gambar</div>
        <div class="empty-state-hint">Pilih dataset lain atau ubah filter gambar.</div>
      </div>
    `;
    updateActionState();
    return;
  }
  const activeItem = state.filteredImages[state.currentIndex];
  state.filteredImages.forEach((img, idx) => {
    const div = document.createElement("div");
    const isActive = !!activeItem && activeItem.filename === img.filename;
    div.className = `queue-item ${isActive ? "active" : ""}`;
    div.tabIndex = 0;
    div.setAttribute("role", "button");
    div.setAttribute("aria-current", isActive ? "true" : "false");
    const statusLabel = img.has_label ? "sudah dilabel" : "belum dilabel";
    const countLabel = img.box_count > 0 ? `, ${img.box_count} box` : "";
    div.setAttribute("aria-label", `${img.filename}, ${statusLabel}${countLabel}`);
    const statusIcon = img.has_label
      ? '<span class="material-symbols-outlined queue-item-status is-labeled" aria-hidden="true" title="Sudah dilabel">check_circle</span>'
      : '<span class="material-symbols-outlined queue-item-status" aria-hidden="true" title="Belum dilabel">radio_button_unchecked</span>';
    const countBadge =
      img.box_count > 0
        ? `<span class="queue-item-count" title="Jumlah bounding box">${img.box_count}</span>`
        : "";
    div.innerHTML = `
      <span class="queue-item-name" title="${escapeHTML(img.filename)}">${statusIcon} ${escapeHTML(img.filename)}</span>
      ${countBadge}
    `;
    div.addEventListener("click", () => selectImageByIndex(idx));
    div.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      selectImageByIndex(idx);
    });
    elQueue.appendChild(div);
    if (isActive) scrollItemIntoView(elQueue, div);
  });
  if (restoreFocus) {
    const active = elQueue.querySelector('.queue-item[aria-current="true"]');
    if (active) active.focus();
  }
  updateActionState();
}

function renderAll() {
  renderClasses();
  renderBoxList();
  renderQueue();
  drawCanvas();
}

async function loadDatasets() {
  try {
    const res = await apiFetch("/api/labeling/datasets");
    state.datasets = res.datasets || [];
    state.models = res.models || [];
    state.activeModel = res.active_model || "";
    if (elModel) {
      elModel.replaceChildren();
      if (!state.models.length) {
        elModel.innerHTML = '<option value="">Belum ada model</option>';
      } else {
        state.models.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m;
          opt.textContent = m;
          elModel.appendChild(opt);
        });
        if (state.activeModel && state.models.includes(state.activeModel)) {
          elModel.value = state.activeModel;
        }
      }
    }
    if (elAutoPredictBtn) elAutoPredictBtn.disabled = !state.models.length;
    if (elBatchPredictBtn) elBatchPredictBtn.disabled = !state.models.length;

    elDataset.replaceChildren();
    if (!state.datasets.length) {
      elDataset.innerHTML = '<option value="">Belum ada dataset Mentah</option>';
      elSubfolder.replaceChildren();
      state.images = [];
      applyFilter();
      return;
    }

    state.datasets.forEach((ds) => {
      const opt = document.createElement("option");
      opt.value = ds.name;
      opt.textContent = `${ds.name} (${ds.label_count}/${ds.img_count})`;
      elDataset.appendChild(opt);
    });

    const params = new URLSearchParams(window.location.search);
    const requestedDs = params.get("dataset");
    if (requestedDs && state.datasets.some((d) => d.name === requestedDs)) {
      elDataset.value = requestedDs;
    }
    onDatasetChange();
  } catch (err) {
    showToast(friendlyErrorMessage(err), false);
  }
}

async function onDatasetChange() {
  if (!(await ensureSavedBeforeSwitch())) {
    elDataset.value = state.dataset;
    return;
  }
  state.dataset = elDataset.value;
  resetZoom();
  const dsLower = (state.dataset || "").toLowerCase();
  if (elModel && dsLower && state.models.length) {
    const matchedModel = state.models.find(
      (m) => m.toLowerCase() === dsLower || m.toLowerCase().startsWith(`${dsLower}.`),
    );
    if (matchedModel) elModel.value = matchedModel;
  }

  const ds = state.datasets.find((d) => d.name === state.dataset);
  elSubfolder.replaceChildren();
  if (!ds) return;
  (ds.subfolders || []).forEach((sub) => {
    const opt = document.createElement("option");
    opt.value = sub.name;
    opt.textContent = `${sub.label} (${sub.label_count}/${sub.img_count})`;
    elSubfolder.appendChild(opt);
  });
  state.subfolder = elSubfolder.value || "";
  loadImages();
}

async function loadImages() {
  if (!state.dataset) return;
  try {
    const q = new URLSearchParams({ dataset: state.dataset, subfolder: state.subfolder });
    const res = await apiFetch(`/api/labeling/images?${q.toString()}`);
    state.images = res.images || [];
    state.classes = res.classes || [];
    if (state.activeClassId >= state.classes.length) state.activeClassId = 0;
    applyFilter();
  } catch (err) {
    showToast(friendlyErrorMessage(err), false);
  }
}

async function applyFilter() {
  const mode = elFilter.value;
  if (mode !== state.filterMode && !(await ensureSavedBeforeSwitch())) {
    elFilter.value = state.filterMode;
    return;
  }
  state.filterMode = mode;
  if (mode === "unlabeled") {
    state.filteredImages = state.images.filter((i) => !i.has_label);
  } else if (mode === "labeled") {
    state.filteredImages = state.images.filter((i) => i.has_label);
  } else {
    state.filteredImages = [...state.images];
  }

  if (state.filteredImages.length > 0) {
    loadImageAt(0);
    updateActionState();
  } else {
    state.currentIndex = -1;
    state.imgObj = null;
    state.boxes = [];
    state.selectedBoxIdx = -1;
    elImageLabel.textContent = "Tidak ada gambar pada filter ini";
    setDirty(false);
    drawBgCanvas();
    renderAll();
  }
}

async function selectImageByIndex(idx) {
  if (idx < 0 || idx >= state.filteredImages.length) return;
  if (!(await ensureSavedBeforeSwitch())) return;
  await loadImageAt(idx);
}

async function ensureSavedBeforeSwitch() {
  if (!state.dirty || state.currentIndex < 0) return true;
  const saved = await saveCurrentAnnotations(true);
  if (!saved) showToast("Perpindahan dibatalkan karena label belum tersimpan.", false);
  return saved;
}

async function loadImageAt(idx) {
  const item = state.filteredImages[idx];
  if (!item) return;
  state.currentIndex = idx;
  state.selectedBoxIdx = -1;
  state.undoStack = [];
  state.zoom = 1.0;
  state.pan = { x: 0, y: 0 };
  if (elResetZoom) elResetZoom.textContent = "100%";
  setDirty(false, false);
  elImageLabel.textContent = item.filename;
  updateActionState();

  const img = new Image();
  img.onload = async () => {
    state.imgObj = img;
    computeImageRect();
    drawBgCanvas();
    try {
      const q = new URLSearchParams({
        dataset: state.dataset,
        subfolder: state.subfolder,
        filename: item.filename,
      });
      const res = await apiFetch(`/api/labeling/annotations?${q.toString()}`);
      state.boxes = res.boxes || [];
      if (res.classes && res.classes.length) state.classes = res.classes;
    } catch (err) {
      state.boxes = [];
      showToast(friendlyErrorMessage(err), false);
    }
    renderAll();
  };
  img.onerror = () => {
    state.imgObj = null;
    state.boxes = [];
    state.selectedBoxIdx = -1;
    elImageLabel.textContent = `${item.filename} (gagal dimuat)`;
    setDirty(false);
    drawBgCanvas();
    renderAll();
    showToast(`Gambar "${item.filename}" gagal dimuat.`, false);
  };
  img.src = item.url;
}

async function saveCurrentAnnotations(silent = false) {
  const item = state.filteredImages[state.currentIndex];
  if (!item) return false;
  try {
    const res = await apiFetch("/api/labeling/annotations", {
      method: "POST",
      body: JSON.stringify({
        dataset: state.dataset,
        subfolder: state.subfolder,
        filename: item.filename,
        boxes: state.boxes,
      }),
    });
    item.has_label = true;
    item.box_count = state.boxes.length;
    const orig = state.images.find((i) => i.filename === item.filename);
    if (orig) {
      orig.has_label = true;
      orig.box_count = state.boxes.length;
    }
    setDirty(false, true);
    renderQueue();
    if (!silent) showToast(res.message || "Label disimpan.", true);
    if (state.subfolder.toLowerCase() === NO_DEFECT_FOLDER && state.boxes.length > 0) {
      showToast(
        "Perhatian: folder 'Normal' dipakai sebagai baseline tanpa cacat, bounding box di sini diabaikan saat split dataset.",
        false,
      );
    }
    return true;
  } catch (err) {
    showToast(friendlyErrorMessage(err), false);
    return false;
  }
}

function getCanvasCoords(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (canvas.width / rect.width),
    y: (e.clientY - rect.top) * (canvas.height / rect.height),
  };
}

function hitTestHandle(px, mx, my) {
  for (const h of getHandles(px)) {
    if (Math.abs(mx - h.x) <= 6 && Math.abs(my - h.y) <= 6) return h;
  }
  return null;
}

function hitTestBox(mx, my) {
  let bestIdx = -1;
  let bestArea = Infinity;
  state.boxes.forEach((b, idx) => {
    const px = normToPx(b);
    if (mx >= px.x1 && mx <= px.x2 && my >= px.y1 && my <= px.y2) {
      const area = px.w * px.h;
      if (area < bestArea) {
        bestArea = area;
        bestIdx = idx;
      }
    }
  });
  return bestIdx;
}

canvas.addEventListener("contextmenu", (e) => e.preventDefault());

canvas.addEventListener(
  "wheel",
  (e) => {
    if (!state.imgObj) return;
    e.preventDefault();
    const { x: mx, y: my } = getCanvasCoords(e);
    const oldR = state.drawRect;
    const normX = oldR.w > 0 ? (mx - oldR.x) / oldR.w : 0.5;
    const normY = oldR.h > 0 ? (my - oldR.y) / oldR.h : 0.5;

    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const newZoom = Math.max(1.0, Math.min(5.0, state.zoom * factor));
    if (newZoom <= 1.01) {
      state.zoom = 1.0;
      state.pan = { x: 0, y: 0 };
    } else {
      state.zoom = newZoom;
      const cw = canvas.width;
      const ch = canvas.height;
      const iw = state.imgObj.naturalWidth || state.imgObj.width;
      const ih = state.imgObj.naturalHeight || state.imgObj.height;
      if (iw && ih) {
        const baseScale = Math.min(cw / iw, ch / ih);
        const newW = iw * baseScale * state.zoom;
        const newH = ih * baseScale * state.zoom;
        state.pan.x = mx - (cw - newW) / 2 - normX * newW;
        state.pan.y = my - (ch - newH) / 2 - normY * newH;
      }
    }
    if (elResetZoom) elResetZoom.textContent = `${Math.round(state.zoom * 100)}%`;
    computeImageRect();
    drawBgCanvas();
    drawCanvas();
  },
  { passive: false },
);

canvas.addEventListener("mouseleave", () => {
  if (state.mousePos.inside) {
    state.mousePos.inside = false;
    drawCanvas();
  }
});

canvas.addEventListener("mousedown", (e) => {
  if (!state.imgObj) return;
  const { x, y } = getCanvasCoords(e);

  if (e.button === 1 || e.button === 2) {
    e.preventDefault();
    state.interaction = {
      mode: "pan",
      startX: x,
      startY: y,
      origPan: { ...state.pan },
    };
    canvas.style.cursor = "grabbing";
    return;
  }
  if (e.button !== 0) return;

  if (!state.classes.length) {
    showToast(
      "Folder ini tidak memiliki kelas defek. Simpan gambar tanpa bounding box sebagai baseline Normal.",
      false,
    );
    return;
  }

  if (state.selectedBoxIdx >= 0 && state.boxes[state.selectedBoxIdx]) {
    const selPx = normToPx(state.boxes[state.selectedBoxIdx]);
    const handle = hitTestHandle(selPx, x, y);
    if (handle) {
      pushUndo();
      state.interaction = {
        mode: "resize",
        handle: handle.id,
        origPx: { ...selPx },
      };
      return;
    }
  }

  const hitIdx = hitTestBox(x, y);
  if (hitIdx >= 0) {
    state.selectedBoxIdx = hitIdx;
    pushUndo();
    state.interaction = {
      mode: "move",
      startX: x,
      startY: y,
      origPx: normToPx(state.boxes[hitIdx]),
    };
    renderAll();
    return;
  }

  // Start drawing new box inside image bounds
  const r = state.drawRect;
  const cx = Math.max(r.x, Math.min(r.x + r.w, x));
  const cy = Math.max(r.y, Math.min(r.y + r.h, y));
  state.selectedBoxIdx = -1;
  state.interaction = { mode: "draw", startX: cx, startY: cy };
  state.previewBox = { x: cx, y: cy, w: 0, h: 0 };
  renderAll();
});

window.addEventListener("mousemove", (e) => {
  if (!state.imgObj) return;
  const { x, y } = getCanvasCoords(e);
  const r = state.drawRect;
  const prevInside = state.mousePos.inside;
  const isInside = e.target === canvas && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;
  state.mousePos = { x, y, inside: isInside };

  if (!state.interaction) {
    // Update hover cursor & crosshair guides
    let nextCursor = hitTestBox(x, y) >= 0 ? "move" : "crosshair";
    if (state.selectedBoxIdx >= 0 && state.boxes[state.selectedBoxIdx]) {
      const h = hitTestHandle(normToPx(state.boxes[state.selectedBoxIdx]), x, y);
      if (h) nextCursor = h.cursor;
    }
    canvas.style.cursor = nextCursor;
    if (isInside || prevInside) drawCanvas();
    return;
  }

  if (state.interaction.mode === "pan") {
    state.pan.x = state.interaction.origPan.x + (x - state.interaction.startX);
    state.pan.y = state.interaction.origPan.y + (y - state.interaction.startY);
    computeImageRect();
    drawBgCanvas();
    drawCanvas();
    return;
  }

  const cx = Math.max(r.x, Math.min(r.x + r.w, x));
  const cy = Math.max(r.y, Math.min(r.y + r.h, y));

  if (state.interaction.mode === "draw") {
    const sx = state.interaction.startX;
    const sy = state.interaction.startY;
    state.previewBox = {
      x: Math.min(sx, cx),
      y: Math.min(sy, cy),
      w: Math.abs(cx - sx),
      h: Math.abs(cy - sy),
    };
    drawCanvas();
  } else if (state.interaction.mode === "move") {
    const dx = cx - state.interaction.startX;
    const dy = cy - state.interaction.startY;
    const op = state.interaction.origPx;
    let nx1 = Math.max(r.x, Math.min(r.x + r.w - op.w, op.x1 + dx));
    let ny1 = Math.max(r.y, Math.min(r.y + r.h - op.h, op.y1 + dy));
    const norm = pxToNorm(nx1, ny1, nx1 + op.w, ny1 + op.h);
    state.boxes[state.selectedBoxIdx] = {
      class_id: state.boxes[state.selectedBoxIdx].class_id,
      ...norm,
    };
    setDirty(true);
    drawCanvas();
  } else if (state.interaction.mode === "resize") {
    const op = { ...state.interaction.origPx };
    const hid = state.interaction.handle;
    if (hid.includes("w")) op.x1 = Math.min(cx, op.x2 - 6);
    if (hid.includes("e")) op.x2 = Math.max(cx, op.x1 + 6);
    if (hid.includes("n")) op.y1 = Math.min(cy, op.y2 - 6);
    if (hid.includes("s")) op.y2 = Math.max(cy, op.y1 + 6);
    const norm = pxToNorm(op.x1, op.y1, op.x2, op.y2);
    state.boxes[state.selectedBoxIdx] = {
      class_id: state.boxes[state.selectedBoxIdx].class_id,
      ...norm,
    };
    setDirty(true);
    drawCanvas();
  }
});

window.addEventListener("mouseup", () => {
  if (!state.interaction) return;
  const mode = state.interaction.mode;
  if (mode === "draw" && state.previewBox) {
    const p = state.previewBox;
    if (p.w >= 6 && p.h >= 6) {
      pushUndo();
      const norm = pxToNorm(p.x, p.y, p.x + p.w, p.y + p.h);
      state.boxes.push({ class_id: state.activeClassId, ...norm });
      state.selectedBoxIdx = state.boxes.length - 1;
      setDirty(true);
    }
    state.previewBox = null;
  }
  state.interaction = null;
  if (mode === "pan") {
    canvas.style.cursor = "crosshair";
    drawCanvas();
    return;
  }
  renderAll();
});

// Event Listeners
elDataset.addEventListener("change", onDatasetChange);
elSubfolder.addEventListener("change", async () => {
  if (!(await ensureSavedBeforeSwitch())) {
    elSubfolder.value = state.subfolder;
    return;
  }
  state.subfolder = elSubfolder.value || "";
  loadImages();
});
elFilter.addEventListener("change", applyFilter);

document.getElementById("btn-prev-img").addEventListener("click", () => {
  if (state.currentIndex > 0) selectImageByIndex(state.currentIndex - 1);
});
document.getElementById("btn-next-img").addEventListener("click", () => {
  if (state.currentIndex < state.filteredImages.length - 1) selectImageByIndex(state.currentIndex + 1);
});
document.getElementById("btn-save-labels").addEventListener("click", async () => {
  const btn = document.getElementById("btn-save-labels");
  setBtnLoading(btn, true);
  try {
    await saveCurrentAnnotations(false);
  } finally {
    setBtnLoading(btn, false);
  }
});
document.getElementById("btn-undo-box").addEventListener("click", popUndo);

document.getElementById("btn-delete-box").addEventListener("click", () => {
  if (state.selectedBoxIdx < 0) return;
  pushUndo();
  state.boxes.splice(state.selectedBoxIdx, 1);
  state.selectedBoxIdx = -1;
  setDirty(true);
  renderAll();
});

document.getElementById("btn-clear-all").addEventListener("click", async () => {
  if (!state.boxes.length) return;
  const confirmed = await askConfirm({
    title: "Kosongkan Semua Box?",
    message: `${state.boxes.length} bounding box pada gambar ini akan dihapus. Undo (Ctrl+Z) masih bisa mengembalikannya selama label belum disimpan.`,
    confirmLabel: "Kosongkan",
    danger: true,
  });
  if (!confirmed) return;
  pushUndo();
  state.boxes = [];
  state.selectedBoxIdx = -1;
  setDirty(true);
  renderAll();
});

document.getElementById("btn-add-class").addEventListener("click", () => {
  if (state.subfolder.toLowerCase() === NO_DEFECT_FOLDER) {
    showToast(
      "Folder 'Normal' adalah baseline tanpa cacat: tidak perlu kelas maupun bounding box di sini (label di folder ini diabaikan saat split).",
      false,
    );
    return;
  }
  if (!elClassModal) return;
  if (elNewClassError) elNewClassError.textContent = "";
  if (elNewClassInput) elNewClassInput.value = "";
  openModalLayer(elClassModal);
  requestAnimationFrame(() => elNewClassInput?.focus());
});

document.getElementById("form-add-class")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const clean = (elNewClassInput?.value || "").trim();
  if (!clean) {
    elNewClassError.textContent = "Nama kelas tidak boleh kosong.";
    elNewClassInput?.focus();
    return;
  }
  if (state.classes.some((name) => name.toLowerCase() === clean.toLowerCase())) {
    elNewClassError.textContent = `Kelas "${clean}" sudah ada di daftar.`;
    elNewClassInput?.focus();
    return;
  }
  elNewClassError.textContent = "";
  const submitBtn = document.getElementById("btn-add-class-submit");
  setBtnLoading(submitBtn, true);
  try {
    const updated = [...state.classes, clean];
    const res = await apiFetch("/api/labeling/classes", {
      method: "POST",
      body: JSON.stringify({
        dataset: state.dataset,
        subfolder: state.subfolder,
        classes: updated,
      }),
    });
    state.classes = res.classes || updated;
    state.activeClassId = state.classes.length - 1;
    elClassModal.close();
    renderAll();
    showToast(`Kelas '${clean}' ditambahkan.`, true);
    const chips = elClassChips.querySelectorAll(".class-chip");
    if (chips.length) chips[chips.length - 1].focus();
  } catch (err) {
    elNewClassError.textContent = friendlyErrorMessage(err);
  } finally {
    setBtnLoading(submitBtn, false);
  }
});

function computeBoxIoU(a, b) {
  const ax1 = a.x - a.w / 2;
  const ay1 = a.y - a.h / 2;
  const ax2 = a.x + a.w / 2;
  const ay2 = a.y + a.h / 2;
  const bx1 = b.x - b.w / 2;
  const by1 = b.y - b.h / 2;
  const bx2 = b.x + b.w / 2;
  const by2 = b.y + b.h / 2;
  const iw = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const ih = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

if (elConf) {
  elConf.addEventListener("input", () => {
    if (elConfVal) elConfVal.textContent = `${elConf.value}%`;
  });
}

if (elResetZoom) {
  elResetZoom.addEventListener("click", resetZoom);
}

async function runAutoPredictCurrent() {
  const item = state.filteredImages[state.currentIndex];
  if (!item) return;
  const btn = document.getElementById("btn-auto-predict");
  const confRatio = elConf ? parseInt(elConf.value, 10) / 100 : 0.25;
  const selectedModel = elModel ? elModel.value : "";
  const mergeMode = elMerge ? elMerge.value : "smart";

  setBtnLoading(btn, true);
  try {
    const res = await apiFetch("/api/labeling/auto-predict", {
      method: "POST",
      body: JSON.stringify({
        dataset: state.dataset,
        subfolder: state.subfolder,
        filename: item.filename,
        conf: confRatio,
        model_name: selectedModel,
        active_class_id: state.activeClassId,
      }),
    });
    if (res.model) {
      state.activeModel = res.model;
      if (elModel && state.models.includes(res.model)) elModel.value = res.model;
    }
    if (res.boxes && res.boxes.length) {
      if (mergeMode === "smart" && state.boxes.length > 0) {
        const added = res.boxes.filter((nb) =>
          state.boxes.every((eb) => computeBoxIoU(eb, nb) < 0.5),
        );
        if (added.length) {
          pushUndo();
          state.boxes = [...state.boxes, ...added];
          state.selectedBoxIdx = state.boxes.length - 1;
          setDirty(true);
          renderAll();
          showToast(`${res.message} (+${added.length} box baru)`, true);
        } else {
          showToast(`${res.message} (Semua box sudah ada di anotasi.)`, true);
        }
      } else {
        pushUndo();
        state.boxes = res.boxes;
        state.selectedBoxIdx = -1;
        setDirty(true);
        renderAll();
        showToast(res.message, true);
      }
    } else {
      showToast(res.message, true);
    }
  } catch (err) {
    showToast(friendlyErrorMessage(err), false);
  } finally {
    setBtnLoading(btn, false);
  }
}

document.getElementById("btn-auto-predict").addEventListener("click", runAutoPredictCurrent);

document.getElementById("btn-batch-auto-predict")?.addEventListener("click", async () => {
  if (!state.dataset) return;
  const unlabeled = state.images.filter((i) => !i.has_label).length;
  if (!unlabeled) {
    showToast("Semua gambar di folder ini sudah dilabel.", true);
    return;
  }
  const confirmed = await askConfirm({
    title: "Jalankan Batch Auto-Predict?",
    message: `Model akan memberi box otomatis pada ${unlabeled} gambar yang belum dilabel di folder ini. Label yang sudah ada tidak ditimpa.`,
    confirmLabel: "Jalankan",
  });
  if (!confirmed) return;
  const btn = document.getElementById("btn-batch-auto-predict");
  const confRatio = elConf ? parseInt(elConf.value, 10) / 100 : 0.25;
  const selectedModel = elModel ? elModel.value : "";
  const mergeMode = elMerge ? elMerge.value : "smart";

  setBtnLoading(btn, true);
  try {
    const res = await apiFetch("/api/labeling/auto-predict-batch", {
      method: "POST",
      body: JSON.stringify({
        dataset: state.dataset,
        subfolder: state.subfolder,
        conf: confRatio,
        model_name: selectedModel,
        only_unlabeled: true,
        merge_mode: mergeMode,
        active_class_id: state.activeClassId,
      }),
    });
    showToast(res.message, true);
    await loadImages();
  } catch (err) {
    showToast(friendlyErrorMessage(err), false);
  } finally {
    setBtnLoading(btn, false);
  }
});

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
  if (e.target.isContentEditable) return;
  if (document.querySelector("dialog.modal-layer[open]")) return;

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
    e.preventDefault();
    saveCurrentAnnotations(false);
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    popUndo();
    return;
  }
  if (e.key.toLowerCase() === "e" && !e.ctrlKey && !e.metaKey) {
    e.preventDefault();
    runAutoPredictCurrent();
    return;
  }
  if (e.key.toLowerCase() === "r" && !e.ctrlKey && !e.metaKey) {
    e.preventDefault();
    resetZoom();
    return;
  }
  if (e.key === "Delete" || e.key === "Backspace") {
    if (state.selectedBoxIdx >= 0) {
      e.preventDefault();
      pushUndo();
      state.boxes.splice(state.selectedBoxIdx, 1);
      state.selectedBoxIdx = -1;
      setDirty(true);
      renderAll();
    }
    return;
  }
  if (e.key === "ArrowLeft" || e.key.toLowerCase() === "a") {
    if (state.currentIndex > 0) selectImageByIndex(state.currentIndex - 1);
    return;
  }
  if (e.key === "ArrowRight" || e.key.toLowerCase() === "d") {
    if (state.currentIndex < state.filteredImages.length - 1) selectImageByIndex(state.currentIndex + 1);
    return;
  }
  if (/^[1-9]$/.test(e.key)) {
    const idx = parseInt(e.key, 10) - 1;
    if (idx < state.classes.length) {
      state.activeClassId = idx;
      if (state.selectedBoxIdx >= 0 && state.boxes[state.selectedBoxIdx]) {
        pushUndo();
        state.boxes[state.selectedBoxIdx].class_id = idx;
        setDirty(true);
      }
      renderAll();
    }
  }
});

window.addEventListener("resize", fitCanvasToStage);
window.addEventListener("beforeunload", (e) => {
  if (!state.dirty) return;
  e.preventDefault();
  e.returnValue = "";
});
document.addEventListener("DOMContentLoaded", () => {
  fitCanvasToStage();
  loadDatasets();
});
