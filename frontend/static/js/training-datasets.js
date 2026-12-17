// Step 3: Load & Display Datasets
async function loadDatasets() {
  const tbody = document.getElementById("dataset-table-body");
  const targetSelect = document.getElementById("select-target-dataset");

  try {
    const data = await apiFetch("/training/datasets");
    const datasets = data.datasets || [];

    if (tbody) {
      tbody.textContent = "";
      if (datasets.length === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 6;
        td.innerHTML = `
          <div class="empty-state">
            <span class="material-symbols-outlined">folder_off</span>
            <div class="empty-state-title">Belum ada dataset</div>
            <div class="empty-state-hint">Ekstrak frame video atau unggah ZIP gambar pada Step 1, lalu buat dataset pada Step 2.</div>
          </div>
        `;
        tr.appendChild(td);
        tbody.appendChild(tr);
      } else {
        datasets.forEach((d) => tbody.appendChild(buildDatasetRow(d)));
      }
    }

    fillTargetDatasetDropdown(datasets);
  } catch (err) {
    console.error(err);
    if (tbody) {
      tbody.textContent = "";
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 6;
      td.style.textAlign = "center";
      td.style.color = "var(--accent-danger)";
      td.textContent = `Gagal memuat dataset: ${err.message}`;
      tr.appendChild(td);
      tbody.appendChild(tr);
    }
  }
}

function buildDatasetRow(d) {
  const tr = document.createElement("tr");

  const tdName = document.createElement("td");
  const strongName = document.createElement("strong");
  strongName.style.color = "var(--accent-primary)";
  strongName.textContent = d.name;
  tdName.appendChild(strongName);
  tr.appendChild(tdName);

  const tdImg = document.createElement("td");
  tdImg.textContent = `${Number(d.img_count) || 0} gambar`;
  tr.appendChild(tdImg);

  const tdLbl = document.createElement("td");
  tdLbl.textContent = `${Number(d.label_count) || 0} label (.txt)`;
  tr.appendChild(tdLbl);

  const tdStatus = document.createElement("td");
  if (d.status === "ready_to_split") {
    const badge = document.createElement("span");
    badge.className = "badge badge-success";
    badge.textContent = "Siap Split";
    tdStatus.appendChild(badge);
  } else if (d.status === "partially_labeled") {
    const wrap = document.createElement("div");
    wrap.style.display = "flex";
    wrap.style.flexDirection = "column";
    wrap.style.gap = "4px";
    wrap.style.alignItems = "center";

    const badge = document.createElement("span");
    badge.className = "badge badge-warning";
    badge.textContent = "Label Belum Lengkap";

    const btnCheck = document.createElement("button");
    btnCheck.style.cssText =
      "background:transparent; border:1px solid var(--accent-warning); color:var(--accent-warning); font-size:0.625rem; font-weight:700; text-transform:uppercase; letter-spacing:0.4px; padding:3px 8px; border-radius:2px; cursor:pointer; display:flex; align-items:center; gap:4px;";
    const icon = document.createElement("span");
    icon.className = "material-symbols-outlined";
    icon.style.fontSize = "0.875rem";
    icon.textContent = "manage_search";
    btnCheck.appendChild(icon);
    btnCheck.appendChild(document.createTextNode(" Cek Detail"));
    btnCheck.addEventListener("click", () => checkMissingLabels(d.name));

    wrap.appendChild(badge);
    wrap.appendChild(btnCheck);
    tdStatus.appendChild(wrap);
  } else {
    const badge = document.createElement("span");
    badge.className = "badge badge-warning";
    badge.textContent = "Belum Dilabeli";
    tdStatus.appendChild(badge);
  }
  tr.appendChild(tdStatus);

  const tdYolo = document.createElement("td");
  const yBadge = document.createElement("span");
  yBadge.className = d.yolo_ready ? "badge badge-success" : "badge badge-warning";
  yBadge.textContent = d.yolo_ready ? "READY (data.yaml Ada)" : "Belum Diproses";
  tdYolo.appendChild(yBadge);
  tr.appendChild(tdYolo);

  const tdActions = document.createElement("td");
  const actWrap = document.createElement("div");
  actWrap.className = "action-group";

  // 1. Tombol Utama: Split Dataset
  const btnSplit = document.createElement("button");
  btnSplit.type = "button";
  btnSplit.className = "btn btn-primary btn-sm has-tooltip";
  const iconSplit = document.createElement("span");
  iconSplit.className = "material-symbols-outlined";
  iconSplit.style.fontSize = "0.875rem";
  iconSplit.style.verticalAlign = "middle";
  iconSplit.style.marginRight = "4px";
  iconSplit.textContent = "bolt";
  btnSplit.appendChild(iconSplit);
  btnSplit.appendChild(document.createTextNode("Split"));
  const tipSplit = document.createElement("span");
  tipSplit.className = "tooltip-text";
  tipSplit.textContent = `Bagi dataset '${d.name}' ke format YOLO (80/10/10)`;
  btnSplit.appendChild(tipSplit);
  btnSplit.addEventListener("click", () => splitSingleDataset(d.name));
  actWrap.appendChild(btnSplit);

  // 2. Tombol Utama: Augmentasi Studio
  const btnAug = document.createElement("button");
  btnAug.type = "button";
  btnAug.className = "btn btn-secondary btn-sm has-tooltip";
  btnAug.style.borderColor = "var(--accent-primary)";
  btnAug.style.color = "var(--accent-primary)";
  btnAug.style.fontWeight = "600";
  const iconAug = document.createElement("span");
  iconAug.className = "material-symbols-outlined";
  iconAug.style.fontSize = "0.875rem";
  iconAug.style.verticalAlign = "middle";
  iconAug.style.marginRight = "4px";
  iconAug.textContent = "auto_fix_high";
  btnAug.appendChild(iconAug);
  btnAug.appendChild(document.createTextNode("Augmentasi"));
  const tipAug = document.createElement("span");
  tipAug.className = "tooltip-text";
  tipAug.textContent = `Studio Augmentasi dataset '${d.name}'`;
  btnAug.appendChild(tipAug);
  btnAug.addEventListener("click", () => openAugmentModal(d.name));
  actWrap.appendChild(btnAug);

  // 3. Dropdown Menu Aksi Tambahan
  const dropWrap = document.createElement("div");
  dropWrap.className = "action-dropdown";

  const btnMore = document.createElement("button");
  btnMore.type = "button";
  btnMore.className = "btn btn-secondary btn-sm has-tooltip";
  const iconMore = document.createElement("span");
  iconMore.className = "material-symbols-outlined";
  iconMore.style.fontSize = "1rem";
  iconMore.style.verticalAlign = "middle";
  iconMore.textContent = "more_vert";
  btnMore.appendChild(iconMore);
  const tipMore = document.createElement("span");
  tipMore.className = "tooltip-text";
  tipMore.textContent = "Opsi aksi lainnya (Cadangkan, Pulihkan, Reset, Hapus)";
  btnMore.appendChild(tipMore);

  const menu = document.createElement("div");
  menu.className = "action-dropdown-menu";

  // Cadangkan Data Asli (ZIP)
  const itemDownload = document.createElement("button");
  itemDownload.type = "button";
  itemDownload.className = "action-dropdown-item";
  itemDownload.innerHTML = `<span class="material-symbols-outlined" style="font-size:1rem;">download</span> Cadangkan Data Asli`;
  itemDownload.addEventListener("click", (e) => {
    e.stopPropagation();
    menu.classList.remove("show");
    downloadDatasetBackup(d.name);
  });
  menu.appendChild(itemDownload);

  // Pulihkan Data Asli
  const itemRevert = document.createElement("button");
  itemRevert.type = "button";
  itemRevert.className = "action-dropdown-item";
  itemRevert.innerHTML = `<span class="material-symbols-outlined" style="font-size:1rem;">history</span> Pulihkan Data Asli`;
  itemRevert.addEventListener("click", (e) => {
    e.stopPropagation();
    menu.classList.remove("show");
    revertAugmentDataset(d.name);
  });
  menu.appendChild(itemRevert);

  // Reset Partisi YOLO
  const itemReset = document.createElement("button");
  itemReset.type = "button";
  itemReset.className = "action-dropdown-item";
  itemReset.innerHTML = `<span class="material-symbols-outlined" style="font-size:1rem;">restart_alt</span> Reset Partisi YOLO`;
  itemReset.addEventListener("click", (e) => {
    e.stopPropagation();
    menu.classList.remove("show");
    resetDatasetSplit(d.name);
  });
  menu.appendChild(itemReset);

  // Divider
  const divSep = document.createElement("div");
  divSep.className = "action-dropdown-divider";
  menu.appendChild(divSep);

  // Hapus Dataset
  const itemDelete = document.createElement("button");
  itemDelete.type = "button";
  itemDelete.className = "action-dropdown-item text-danger";
  itemDelete.innerHTML = `<span class="material-symbols-outlined" style="font-size:1rem;">delete</span> Hapus Dataset`;
  itemDelete.addEventListener("click", (e) => {
    e.stopPropagation();
    menu.classList.remove("show");
    deleteDatasetFull(d.name);
  });
  menu.appendChild(itemDelete);

  btnMore.addEventListener("click", (e) => {
    e.stopPropagation();
    document.querySelectorAll(".action-dropdown-menu.show").forEach((m) => {
      if (m !== menu) m.classList.remove("show");
    });
    menu.classList.toggle("show");
  });

  dropWrap.appendChild(btnMore);
  dropWrap.appendChild(menu);
  actWrap.appendChild(dropWrap);

  tdActions.appendChild(actWrap);
  tr.appendChild(tdActions);

  return tr;
}

function fillTargetDatasetDropdown(datasets) {
  const targetHidden = document.getElementById("select-target-dataset");
  const targetInput = document.getElementById("input-target-dataset");
  const targetDropdown = document.getElementById("target-dataset-dropdown");

  if (targetDropdown && targetHidden && targetInput) {
    const readyOptions = datasets.filter((d) => d.yolo_ready);
    targetDropdown.textContent = "";

    if (readyOptions.length === 0) {
      targetHidden.value = "";
      targetInput.value = "";
      targetInput.placeholder = "-- Belum ada dataset YOLO (Format data.yaml) --";

      const emptyOpt = document.createElement("div");
      emptyOpt.className = "combobox-option";
      emptyOpt.style.color = "var(--text-muted)";
      emptyOpt.textContent = "Belum ada dataset siap training di folder YOLO/";
      targetDropdown.appendChild(emptyOpt);
    } else {
      targetInput.placeholder = "-- Pilih Dataset Terproses --";
      readyOptions.forEach((d) => {
        const opt = document.createElement("div");
        opt.className = "combobox-option";
        opt.dataset.value = d.name;
        opt.textContent = `${d.name} (${Number(d.img_count) || 0} data)`;
        targetDropdown.appendChild(opt);
      });

      if (targetHidden.value) {
        const currentOpt = targetDropdown.querySelector(
          `.combobox-option[data-value="${targetHidden.value}"]`,
        );
        if (currentOpt) {
          targetInput.value = currentOpt.textContent.trim();
        } else {
          targetHidden.value = "";
          targetInput.value = "";
        }
      }
    }
  }
}


// Check Missing Labels Function
window.checkMissingLabels = async function (datasetName) {
  const modal = document.getElementById("modal-missing-labels");
  const loading = document.getElementById("missing-labels-loading");
  const list = document.getElementById("missing-labels-list");

  if (!modal || !loading || !list) return;

  openModalLayer(modal);
  loading.style.display = "block";
  list.replaceChildren();
  list.style.display = "none";

  try {
    const res = await apiFetch(
      `/training/datasets/${encodeURIComponent(datasetName)}/missing_labels`,
    );
    loading.style.display = "none";
    list.style.display = "block";

    if (res.success) {
      list.textContent = "";
      if (res.missing && res.missing.length > 0) {
        res.missing.forEach((m) => {
          const item = document.createElement("div");
          const tag = document.createElement("span");
          tag.style.color = "var(--text-muted)";
          tag.textContent = "[MISSING] ";
          item.appendChild(tag);
          item.appendChild(document.createTextNode(m));
          list.appendChild(item);
        });
      } else {
        const okDiv = document.createElement("div");
        okDiv.style.color = "var(--accent-success)";
        okDiv.textContent = "Semua gambar sudah dianotasi!";
        list.appendChild(okDiv);
      }
    } else {
      list.textContent = "";
      const errDiv = document.createElement("div");
      errDiv.style.color = "var(--accent-danger)";
      errDiv.textContent = `Gagal: ${res.message || "Terjadi kesalahan."}`;
      list.appendChild(errDiv);
    }
  } catch (err) {
    loading.style.display = "none";
    list.style.display = "block";
    list.textContent = "";
    const errDiv = document.createElement("div");
    errDiv.style.color = "var(--accent-danger)";
    errDiv.textContent = `Error memuat data: ${err.message}`;
    list.appendChild(errDiv);
  }
};

document
  .getElementById("btn-refresh-datasets")
  ?.addEventListener("click", () => {
    loadDatasets();
    showToast("Daftar dataset diperbarui.");
  });

// Dataset Management Actions
window.splitSingleDataset = async function (datasetName) {
  if (
    !confirm(
      `Bagi dataset "${datasetName}" ke format YOLO (Train 80%, Val 10%, Test 10%)?`,
    )
  )
    return;
  try {
    const res = await apiFetch(
      `/training/datasets/${encodeURIComponent(datasetName)}/split`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force: true }),
      },
    );
    showToast(res.message, res.success);
    loadDatasets();
  } catch (err) {
    showToast("Gagal split dataset: " + (friendlyErrorMessage ? friendlyErrorMessage(err) : (err.message || err)), false);
  }
};

window.resetDatasetSplit = async function (datasetName) {
  if (
    !confirm(
      `Konfirmasi Reset: Partisi YOLO untuk dataset "${datasetName}" akan dihapus dan disiapkan untuk pemartisian ulang. Data mentah asli tidak akan terhapus. Lanjutkan?`,
    )
  )
    return;
  try {
    const res = await apiFetch(
      `/training/datasets/${encodeURIComponent(datasetName)}/reset`,
      {
        method: "POST",
      },
    );
    showToast(res.message, res.success);
    loadDatasets();
  } catch (err) {
    showToast("Gagal me-reset split dataset: " + friendlyErrorMessage(err), false);
  }
};

window.deleteDatasetFull = async function (datasetName) {
  if (
    !confirm(
      `Konfirmasi Penghapusan Permanen: Seluruh data mentah dan partisi YOLO untuk dataset "${datasetName}" akan dihapus secara permanen. Tindakan ini tidak dapat dibatalkan. Lanjutkan?`,
    )
  )
    return;
  try {
    const res = await apiFetch(
      `/training/datasets/${encodeURIComponent(datasetName)}`,
      {
        method: "DELETE",
      },
    );
    showToast(res.message, res.success);
    loadDatasets();
  } catch (err) {
    showToast("Gagal menghapus dataset: " + friendlyErrorMessage(err), false);
  }
};

// Step 3: Split Datasets & Force Split
async function triggerSplitDatasets(force = false) {
  const btnNormal = document.getElementById("btn-split-datasets");
  const btnForce = document.getElementById("btn-split-datasets-force");

  if (
    force &&
    !confirm(
      "Paksa split ulang akan menimpa seluruh folder partisi YOLO/ dengan data Mentah terbaru. Lanjutkan?",
    )
  )
    return;

  try {
    if (btnNormal) btnNormal.disabled = true;
    if (btnForce) btnForce.disabled = true;

    const res = await apiFetch("/training/split", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force }),
    });
    showToast(res.message, res.success);
    loadDatasets();
  } catch (err) {
    showToast("Gagal split dataset: " + err.message, false);
  } finally {
    if (btnNormal) btnNormal.disabled = false;
    if (btnForce) btnForce.disabled = false;
  }
}

document
  .getElementById("btn-split-datasets")
  ?.addEventListener("click", () => triggerSplitDatasets(false));
document
  .getElementById("btn-split-datasets-force")
  ?.addEventListener("click", () => triggerSplitDatasets(true));

let augmentTargetDataset = "";

window.openAugmentModal = function (datasetName) {
  augmentTargetDataset = datasetName;
  document.getElementById("modal-augment-dataset-name").textContent =
    datasetName;
  const progressBox = document.getElementById("augment-progress-container");
  if (progressBox) progressBox.style.display = "none";
  const pBar = document.getElementById("augment-progress-bar");
  if (pBar) pBar.style.width = "0%";
  const pPercent = document.getElementById("augment-progress-percent");
  if (pPercent) pPercent.textContent = "0%";
  const pText = document.getElementById("augment-progress-text");
  if (pText) pText.textContent = "Memproses gambar 0/0...";
  const pFile = document.getElementById("augment-current-file");
  if (pFile) pFile.textContent = "";
  openModalLayer(document.getElementById("modal-augment"));
};

document.getElementById("btn-cancel-augment")?.addEventListener("click", () => {
  document.getElementById("modal-augment").close();
});

window.revertAugmentDataset = async function (datasetName) {
  if (
    !confirm(
      `Apakah Anda yakin ingin menghapus seluruh data augmentasi pada dataset "${datasetName}" dan mengembalikan ke data mentah asli?`,
    )
  ) {
    return;
  }

  try {
    const res = await apiFetch(
      `/training/datasets/${encodeURIComponent(datasetName)}/augment/revert`,
      {
        method: "POST",
      },
    );
    showToast(res.message, res.success);
    loadDatasets();
  } catch (err) {
    showToast("Gagal revert augmentasi: " + friendlyErrorMessage(err), false);
  }
};

window.downloadDatasetBackup = function (datasetName) {
  if (!datasetName) return;
  window.location.href = `/training/datasets/${encodeURIComponent(datasetName)}/backup/download`;
};

document
  .getElementById("btn-revert-augment-modal")
  ?.addEventListener("click", () => {
    if (augmentTargetDataset) {
      document.getElementById("modal-augment").close();
      revertAugmentDataset(augmentTargetDataset);
    }
  });

document
  .getElementById("btn-download-backup-modal")
  ?.addEventListener("click", () => {
    if (augmentTargetDataset) {
      downloadDatasetBackup(augmentTargetDataset);
    }
  });

document
  .getElementById("btn-submit-augment")
  ?.addEventListener("click", async () => {
    const multiplier = document.getElementById(
      "input-augment-multiplier",
    ).value;
    const flip = document.getElementById("chk-aug-flip")?.checked ?? true;
    const clahe = document.getElementById("chk-aug-clahe")?.checked ?? false;
    const blur = document.getElementById("chk-aug-blur")?.checked ?? false;
    const noise = document.getElementById("chk-aug-noise")?.checked ?? true;
    const gamma = document.getElementById("chk-aug-gamma")?.checked ?? false;
    const cutout = document.getElementById("chk-aug-cutout")?.checked ?? false;
    const rgbShift = document.getElementById("chk-aug-rgb")?.checked ?? false;
    const rotateLimit =
      document.getElementById("slider-aug-rotate")?.value ?? 15;
    const brightnessLimit =
      document.getElementById("slider-aug-brightness")?.value ?? 0.2;

    const btn = document.getElementById("btn-submit-augment");
    const originalText = btn.innerHTML;
    const progressBox = document.getElementById("augment-progress-container");
    const pBar = document.getElementById("augment-progress-bar");
    const pPercent = document.getElementById("augment-progress-percent");
    const pText = document.getElementById("augment-progress-text");
    const pFile = document.getElementById("augment-current-file");

    let pollInterval = null;

    try {
      if (btn) {
        btn.disabled = true;
        btn.textContent = "";
        const icon = document.createElement("span");
        icon.className = "material-symbols-outlined";
        icon.style.fontSize = "1rem";
        icon.style.marginRight = "4px";
        icon.style.verticalAlign = "middle";
        icon.style.animation = "spin 1s linear infinite";
        icon.textContent = "sync";
        btn.appendChild(icon);
        btn.appendChild(document.createTextNode(" Memproses..."));
      }

      if (progressBox) progressBox.style.display = "block";
      if (pBar) pBar.style.width = "0%";
      if (pPercent) pPercent.textContent = "0%";
      if (pText) pText.textContent = "Menyiapkan data & backup...";
      if (pFile) pFile.textContent = "";

      pollInterval = setInterval(async () => {
        try {
          const status = await apiFetch(
            `/training/datasets/${encodeURIComponent(augmentTargetDataset)}/augment/status`,
          );
          if (status) {
            const pct = Math.max(0, Math.min(100, status.percent || 0));
            if (pBar) pBar.style.width = `${pct}%`;
            if (pPercent) pPercent.textContent = `${pct}%`;
            if (pText && status.total > 0) {
              pText.textContent = `Memproses gambar ${status.current}/${status.total}...`;
            }
            if (pFile && status.current_file) {
              pFile.textContent = status.current_file;
            }
          }
        } catch (e) {
          // ignore polling errors
        }
      }, 250);

      const res = await apiFetch(
        `/training/datasets/${encodeURIComponent(augmentTargetDataset)}/augment`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            multiplier: parseInt(multiplier),
            config: {
              flip: flip,
              clahe: clahe,
              blur: blur,
              noise: noise,
              gamma: gamma,
              cutout: cutout,
              rgb_shift: rgbShift,
              rotate_limit: parseFloat(rotateLimit),
              brightness_limit: parseFloat(brightnessLimit),
            },
          }),
        },
      );

      if (pollInterval) clearInterval(pollInterval);

      if (pBar) pBar.style.width = "100%";
      if (pPercent) pPercent.textContent = "100%";
      if (pText) pText.textContent = "Augmentasi selesai!";

      if (res.success) {
        showToast(res.message, true);
        setTimeout(() => {
          document.getElementById("modal-augment").close();
          loadDatasets();
        }, 500);
      } else {
        showToast(res.message, false);
      }
    } catch (err) {
      if (pollInterval) clearInterval(pollInterval);
      showToast("Gagal augmentasi data: " + friendlyErrorMessage(err), false);
    } finally {
      if (pollInterval) clearInterval(pollInterval);
      if (btn) {
        btn.disabled = false;
        btn.textContent = "";
        const icon = document.createElement("span");
        icon.className = "material-symbols-outlined";
        icon.style.fontSize = "1rem";
        icon.style.marginRight = "4px";
        icon.style.verticalAlign = "middle";
        icon.textContent = "auto_fix_high";
        btn.appendChild(icon);
        btn.appendChild(document.createTextNode(" Mulai Augmentasi"));
      }
    }
  });
