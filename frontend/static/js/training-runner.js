// Synchronization helpers for Learning Rate & Factor (Logarithmic Scale)
window.syncLr0Range = function (val) {
  const p = Math.max(0, Math.min(1000, parseFloat(val))) / 1000;
  // Map 0 -> 1e-5 (0.00001) and 1 -> 1e-1 (0.1000)
  const lr = Math.pow(10, -5 + 4 * p);
  const valEl = document.getElementById("val-lr0");
  if (valEl) {
    let formatted;
    if (lr >= 0.01) {
      formatted = (Math.round(lr * 10000) / 10000).toFixed(4);
    } else {
      formatted = (Math.round(lr * 100000) / 100000).toFixed(5);
    }
    valEl.value = formatted;
  }
};

window.syncLr0Input = function (val) {
  const num = parseFloat(val);
  const slider = document.getElementById("input-lr0");
  if (slider && !isNaN(num) && num > 0) {
    const clamped = Math.max(0.00001, Math.min(0.1, num));
    const p = (Math.log10(clamped) + 5) / 4;
    slider.value = Math.round(p * 1000);
  }
};

window.syncLrfRange = function (val) {
  const p = Math.max(0, Math.min(1000, parseFloat(val))) / 1000;
  // Map 0 -> 1e-4 (0.0001) and 1 -> 1e0 (1.0)
  const lrf = Math.pow(10, -4 + 4 * p);
  const valEl = document.getElementById("val-lrf");
  if (valEl) {
    let formatted;
    if (lrf >= 0.1) {
      formatted = (Math.round(lrf * 1000) / 1000).toFixed(3);
    } else {
      formatted = (Math.round(lrf * 10000) / 10000).toFixed(4);
    }
    valEl.value = formatted;
  }
};

window.syncLrfInput = function (val) {
  const num = parseFloat(val);
  const slider = document.getElementById("input-lrf");
  if (slider && !isNaN(num) && num > 0) {
    const clamped = Math.max(0.0001, Math.min(1.0, num));
    const p = (Math.log10(clamped) + 4) / 4;
    slider.value = Math.round(p * 1000);
  }
};

// Preset helper for Learning Rate
window.setLr0Preset = function (lr, opt) {
  const lrSlider = document.getElementById("input-lr0");
  const lrVal = document.getElementById("val-lr0");
  const optSelect = document.getElementById("select-optimizer");
  const num = parseFloat(lr);

  if (lrVal) {
    lrVal.value = num >= 0.01 ? num.toFixed(4) : num.toFixed(5);
  }
  if (lrSlider && !isNaN(num) && num > 0) {
    const clamped = Math.max(0.00001, Math.min(0.1, num));
    const p = (Math.log10(clamped) + 5) / 4;
    lrSlider.value = Math.round(p * 1000);
  }
  if (opt) {
    window.setComboboxValue(
      "select-optimizer",
      "input-optimizer",
      "optimizer-dropdown",
      opt,
    );
  }
};

// Helper for Programmatic Combobox Value Synchronization
window.setComboboxValue = function (hiddenId, inputId, dropdownId, value) {
  const hidden = document.getElementById(hiddenId);
  const input = document.getElementById(inputId);
  const dropdown = document.getElementById(dropdownId);
  if (hidden) {
    hidden.value = value;
    hidden.dispatchEvent(new Event("change"));
  }
  if (dropdown && input) {
    const opt = dropdown.querySelector(
      `.combobox-option[data-value="${value}"]`,
    );
    if (opt) {
      input.value = opt.textContent.trim();
    } else {
      input.value = value;
    }
    input.dispatchEvent(new Event("change"));
  }
};

// 1-Click Training Profiles for Maximizing mAP & Detection Accuracy
window.applyTrainingProfile = function (profile) {
  const cosLr = document.getElementById("input-cos_lr");
  const closeMosaic = document.getElementById("input-close_mosaic");
  const valCloseMosaic = document.getElementById("val-close_mosaic");
  const box = document.getElementById("input-box");
  const valBox = document.getElementById("val-box");
  const cls = document.getElementById("input-cls");
  const valCls = document.getElementById("val-cls");
  const dfl = document.getElementById("input-dfl");
  const valDfl = document.getElementById("val-dfl");
  const weightDecay = document.getElementById("input-weight_decay");
  const valWeightDecay = document.getElementById("val-weight_decay");
  const mixup = document.getElementById("input-mixup");
  const valMixup = document.getElementById("val-mixup");

  if (profile === "max_acc") {
    window.setComboboxValue("select-imgsz", "input-imgsz", "imgsz-dropdown", "1024");
    setLr0Preset(0.001, "AdamW");
    if (cosLr) cosLr.checked = true;
    if (closeMosaic) { closeMosaic.value = 15; if (valCloseMosaic) valCloseMosaic.textContent = "15"; }
    if (box) { box.value = 8.5; if (valBox) valBox.textContent = "8.50"; }
    if (cls) { cls.value = 0.6; if (valCls) valCls.textContent = "0.60"; }
    if (dfl) { dfl.value = 1.8; if (valDfl) valDfl.textContent = "1.80"; }
    if (weightDecay) { weightDecay.value = 0.0005; if (valWeightDecay) valWeightDecay.textContent = "0.0005"; }
    if (mixup) { mixup.value = 0.1; if (valMixup) valMixup.textContent = "0.10"; }
    showToast("Profil 'Presisi Maksimal (Inspeksi Defek)' diterapkan (1024 px, Cosine LR, AdamW, Box Loss 8.50).", true);
  } else if (profile === "micro") {
    window.setComboboxValue("select-imgsz", "input-imgsz", "imgsz-dropdown", "1280");
    setLr0Preset(0.0005, "AdamW");
    if (cosLr) cosLr.checked = true;
    if (closeMosaic) { closeMosaic.value = 15; if (valCloseMosaic) valCloseMosaic.textContent = "15"; }
    if (box) { box.value = 9.0; if (valBox) valBox.textContent = "9.00"; }
    if (cls) { cls.value = 0.5; if (valCls) valCls.textContent = "0.50"; }
    if (dfl) { dfl.value = 2.0; if (valDfl) valDfl.textContent = "2.00"; }
    if (weightDecay) { weightDecay.value = 0.0005; if (valWeightDecay) valWeightDecay.textContent = "0.0005"; }
    if (mixup) { mixup.value = 0.0; if (valMixup) valMixup.textContent = "0.00"; }
    showToast("Profil 'Defek Mikro (Ultra HD)' diterapkan (1280 px, Cosine LR, DFL Loss 2.00, Box Loss 9.00).", true);
  } else if (profile === "fast") {
    window.setComboboxValue("select-imgsz", "input-imgsz", "imgsz-dropdown", "640");
    setLr0Preset(0.01, "SGD");
    if (cosLr) cosLr.checked = false;
    if (closeMosaic) { closeMosaic.value = 10; if (valCloseMosaic) valCloseMosaic.textContent = "10"; }
    if (box) { box.value = 7.5; if (valBox) valBox.textContent = "7.50"; }
    if (cls) { cls.value = 0.5; if (valCls) valCls.textContent = "0.50"; }
    if (dfl) { dfl.value = 1.5; if (valDfl) valDfl.textContent = "1.50"; }
    if (weightDecay) { weightDecay.value = 0.0005; if (valWeightDecay) valWeightDecay.textContent = "0.0005"; }
    if (mixup) { mixup.value = 0.0; if (valMixup) valMixup.textContent = "0.00"; }
    showToast("Profil 'Iterasi Cepat' diterapkan (640 px, SGD 0.010, augmentasi standar).", true);
  } else {
    // Balanced
    window.setComboboxValue("select-imgsz", "input-imgsz", "imgsz-dropdown", "640");
    setLr0Preset(0.001, "AdamW");
    if (cosLr) cosLr.checked = true;
    if (closeMosaic) { closeMosaic.value = 10; if (valCloseMosaic) valCloseMosaic.textContent = "10"; }
    if (box) { box.value = 7.5; if (valBox) valBox.textContent = "7.50"; }
    if (cls) { cls.value = 0.5; if (valCls) valCls.textContent = "0.50"; }
    if (dfl) { dfl.value = 1.5; if (valDfl) valDfl.textContent = "1.50"; }
    if (weightDecay) { weightDecay.value = 0.0005; if (valWeightDecay) valWeightDecay.textContent = "0.0005"; }
    if (mixup) { mixup.value = 0.0; if (valMixup) valMixup.textContent = "0.00"; }
    showToast("Profil 'Standar Seimbang' diterapkan (640 px, AdamW 0.001, Cosine LR).", true);
  }
};

// Reset Form Parameter Handler
document.getElementById("form-training")?.addEventListener("reset", () => {
  setTimeout(() => {
    window.setComboboxValue("select-base-model", "input-base-model", "base-model-dropdown", "yolov8n.pt");
    window.setComboboxValue("select-imgsz", "input-imgsz", "imgsz-dropdown", "640");
    const defaultDev = document.querySelector("#device-dropdown .combobox-option")?.dataset?.value || "cpu";
    window.setComboboxValue("select-device", "input-device", "device-dropdown", defaultDev);
    window.setComboboxValue("select-optimizer", "input-optimizer", "optimizer-dropdown", "auto");
    const targetHidden = document.getElementById("select-target-dataset");
    const targetInput = document.getElementById("input-target-dataset");
    if (targetHidden) targetHidden.value = "";
    if (targetInput) targetInput.value = "";
  }, 50);
});

// Step 4: Start Training Form Submission
document
  .getElementById("form-training")
  ?.addEventListener("submit", async function (e) {
    e.preventDefault();

    const target = document.getElementById("select-target-dataset").value;
    if (!target) {
      showToast("Pilih target dataset YOLO terlebih dahulu.", false);
      return;
    }

    const epochs = document.getElementById("input-epochs").value;
    if (!epochs || isNaN(epochs) || epochs < 1) {
      showToast("Epochs harus berupa angka minimal 1.", false);
      return;
    }

    const batchSize = document.getElementById("input-batch").value;
    if (!batchSize || isNaN(batchSize) || batchSize < 1) {
      showToast("Batch Size harus berupa angka minimal 1.", false);
      return;
    }

    const imgSizeEl =
      document.getElementById("select-imgsz") ||
      document.getElementById("input-imgsz");
    const imgSize = imgSizeEl ? imgSizeEl.value : "";
    if (!imgSize || isNaN(imgSize) || Number(imgSize) < 32) {
      showToast("Image Size (px) harus berupa angka minimal 32.", false);
      return;
    }

    const lr0Val =
      document.getElementById("val-lr0")?.value ??
      document.getElementById("input-lr0")?.value;
    if (
      !lr0Val ||
      isNaN(lr0Val) ||
      Number(lr0Val) < 0.00001 ||
      Number(lr0Val) > 1.0
    ) {
      showToast(
        "Initial Learning Rate (lr0) harus berupa angka di antara 0.00001 dan 1.0.",
        false
      );
      return;
    }

    const lrfVal =
      document.getElementById("val-lrf")?.value ??
      document.getElementById("input-lrf")?.value;
    if (
      !lrfVal ||
      isNaN(lrfVal) ||
      Number(lrfVal) < 0.0001 ||
      Number(lrfVal) > 1.0
    ) {
      showToast(
        "Final LR Factor (lrf) harus berupa angka di antara 0.0001 dan 1.0.",
        false
      );
      return;
    }

    const formData = new FormData(this);
    const jsonBody = Object.fromEntries(formData.entries());
    jsonBody.cos_lr = document.getElementById("input-cos_lr")?.checked ?? false;

    const btnStart = document.getElementById("btn-start-training");
    const btnStop = document.getElementById("btn-stop-training");
    const badge = document.getElementById("training-badge");

    try {
      btnStart.disabled = true;
      btnStart.classList.add("is-loading");
      const res = await apiFetch("/training/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(jsonBody),
      });

      showToast(res.message, res.success);

      if (res.success) {
        btnStart.classList.remove("is-loading");
        btnStop.disabled = false;
        if (badge) {
          badge.textContent = "RUNNING (" + jsonBody.target + ")";
          badge.className = "badge badge-success";
        }
        startSSELogs();
      } else {
        btnStart.disabled = false;
        btnStart.classList.remove("is-loading");
      }
    } catch (err) {
      showToast("Gagal memulai training: " + err.message, false);
      btnStart.disabled = false;
      btnStart.classList.remove("is-loading");
    }
  });

// Step 4: Stop Training
document
  .getElementById("btn-stop-training")
  ?.addEventListener("click", async () => {
    const btn = document.getElementById("btn-stop-training");
    btn?.classList.add("is-loading");
    try {
      const res = await apiFetch("/training/stop", { method: "POST" });
      showToast(res.message, res.success);
      stopSSELogs();
    } catch (err) {
      showToast("Gagal menghentikan training: " + err.message, false);
    } finally {
      btn?.classList.remove("is-loading");
    }
  });

// Clear Terminal Output
document.getElementById("btn-clear-log")?.addEventListener("click", () => {
  const box = document.getElementById("terminal-output");
  if (box)
    box.innerHTML =
      '<div class="terminal-log-entry">[INFO] Terminal dibersihkan.</div>';
});

async function syncTrainingState() {
  try {
    const state = await apiFetch("/training/state");
    if (state && state.running) {
      const btnStart = document.getElementById("btn-start-training");
      const btnStop = document.getElementById("btn-stop-training");
      const badge = document.getElementById("training-badge");
      if (btnStart) btnStart.disabled = true;
      if (btnStop) btnStop.disabled = false;
      if (badge) {
        badge.textContent = "RUNNING (" + (state.target || "YOLO") + ")";
        badge.className = "badge badge-success";
      }
      startSSELogs();
    }
  } catch (err) {
    console.warn("Gagal sinkronisasi status training:", err);
  }
}

// SSE Log Listening
function startSSELogs() {
  if (eventSource) {
    eventSource.close();
  }

  const box = document.getElementById("terminal-output");
  if (box) {
    box.innerHTML =
      '<div class="terminal-log-entry success">[INFO] Mendengarkan log streaming real-time...</div>';
  }

  eventSource = new EventSource("/training/status");

  eventSource.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (box && data.text) {
        const div = document.createElement("div");
        div.className = "terminal-log-entry";
        if (data.text.includes("[ERROR]") || data.text.includes("Error")) {
          div.className += " error";
        } else if (
          data.text.includes("[BERHASIL]") ||
          data.text.includes("Epoch")
        ) {
          div.className += " success";
        }
        div.textContent = data.text;
        box.appendChild(div);
        box.scrollTop = box.scrollHeight;
      }

      if (data.type === "done") {
        stopSSELogs();
        loadStagingModels();
        showToast(data.text || "Training selesai.");
      }
    } catch (e) {
      console.error("Error parsing SSE data:", e);
    }
  };

  eventSource.onerror = (err) => {
    console.warn("SSE EventSource error:", err);
  };
}

function stopSSELogs() {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
  const btnStart = document.getElementById("btn-start-training");
  const btnStop = document.getElementById("btn-stop-training");
  const badge = document.getElementById("training-badge");

  if (btnStart) btnStart.disabled = false;
  if (btnStop) btnStop.disabled = true;
  if (badge) {
    badge.textContent = "IDLE";
    badge.className = "badge badge-info";
  }
}

