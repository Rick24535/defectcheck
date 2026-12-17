/* Logic for Inference Page: Camera stream, Model Switching, and Live Polling */

let statusPollInterval = null;
let statusEventSource = null;

function toggleSourceInput() {
  const sourceType =
    document.querySelector('input[name="source_type"]:checked')?.value ||
    "webcam";
  const webcamGroup = document.getElementById("group-webcam-input");
  const videoGroup = document.getElementById("group-video-input");
  const imageGroup = document.getElementById("group-image-input");
  const startBtn = document.getElementById("btn-start-cam");

  if (webcamGroup)
    webcamGroup.style.display = sourceType === "webcam" ? "block" : "none";
  if (videoGroup)
    videoGroup.style.display = sourceType === "video" ? "block" : "none";
  if (imageGroup)
    imageGroup.style.display = sourceType === "image" ? "block" : "none";
  if (startBtn) {
    startBtn.textContent =
      sourceType === "image" ? "Deteksi Gambar" : "Mulai Stream";
  }
}

// Format & tampilkan badge perangkat komputasi (GPU CUDA vs CPU)
function updateDeviceBadge(data) {
  const devBadge = document.getElementById("cam-device-badge");
  if (!devBadge || !data || !data.device) return;

  const isCuda = String(data.device).toLowerCase().startsWith("cuda");
  const fullName = String(data.device_name || (isCuda ? "CUDA GPU" : "CPU"));
  const precision = data.half ? "FP16" : "FP32";

  if (isCuda) {
    const shortName = fullName
      .replace(/^NVIDIA\s+/i, "")
      .replace(/^GeForce\s+/i, "")
      .replace(/\s+Laptop\s+GPU$/i, "")
      .trim();
    const label = `GPU: ${shortName || "CUDA"} (${precision})`;
    if (devBadge.textContent !== label) devBadge.textContent = label;
    devBadge.className = "badge badge-success";
    devBadge.title = `Berjalan di ${fullName} (${precision})`;
  } else {
    const label = "CPU MODE (Lambat)";
    if (devBadge.textContent !== label) devBadge.textContent = label;
    devBadge.className = "badge badge-warning";
    devBadge.title = `Berjalan di ${fullName} — inferensi akan lebih lambat dari GPU`;
  }
}

// Switch YOLO model
document
  .getElementById("select-model")
  ?.addEventListener("change", async (e) => {
    const modelName = e.target.value;
    try {
      const formData = new FormData();
      formData.append("model_name", modelName);
      const res = await apiFetch("/model", { method: "POST", body: formData });
      updateDeviceBadge(res);
      showToast(res.message, res.success);
    } catch (err) {
      showToast("Gagal mengubah model: " + friendlyErrorMessage(err), false);
    }
  });

// Scan local cameras
async function scanCameras() {
  const select = document.getElementById("select-camera-device");
  if (!select) return;
  const btn = document.getElementById("btn-scan-cameras");
  setBtnLoading(btn, true);
  try {
    const data = await apiFetch("/realtime/cameras");
    if (data.cameras && data.cameras.length > 0) {
      select.innerHTML = data.cameras
        .map((c) => `<option value="${c.id}">${c.name}</option>`)
        .join("");
      showToast(`Ditemukan ${data.cameras.length} perangkat kamera.`, true);
    } else {
      select.innerHTML =
        '<option value="0">Kamera 0 (Default USB Cam)</option>';
      showToast("Tidak ada perangkat kamera baru terdeteksi.", false);
    }
  } catch (err) {
    console.warn("Gagal scan kamera:", err);
  } finally {
    setBtnLoading(btn, false);
  }
}

document
  .getElementById("btn-scan-cameras")
  ?.addEventListener("click", scanCameras);

// Live update confidence & IoU threshold
let thresholdSaveTimer = null;

async function pushThresholdsToServer(confInput, iouInput) {
  try {
    await apiFetch("/realtime/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        conf: parseFloat(confInput.value),
        iou: parseFloat(iouInput.value),
      }),
    });
  } catch (err) {
    console.warn("Gagal update config:", err);
  }
}

function updateThresholds() {
  const confInput = document.getElementById("input-conf-threshold");
  const iouInput = document.getElementById("input-iou-threshold");
  const confDisp = document.getElementById("conf-val-display");
  const iouDisp = document.getElementById("iou-val-display");

  if (confInput && confDisp)
    confDisp.textContent = `${Math.round(confInput.value * 100)}%`;
  if (iouInput && iouDisp)
    iouDisp.textContent = `${Math.round(iouInput.value * 100)}%`;

  if (confInput && iouInput) {
    if (thresholdSaveTimer) clearTimeout(thresholdSaveTimer);
    thresholdSaveTimer = setTimeout(() => {
      thresholdSaveTimer = null;
      pushThresholdsToServer(confInput, iouInput);
    }, 250);
  }
}

document
  .getElementById("input-conf-threshold")
  ?.addEventListener("input", updateThresholds);
document
  .getElementById("input-iou-threshold")
  ?.addEventListener("input", updateThresholds);

// Export Log CSV
// Ditangani lewat fetch (bukan link biasa) supaya kegagalan seperti "log belum ada"
// tampil sebagai toast, bukan halaman JSON mentah.
document
  .getElementById("btn-export-log")
  ?.addEventListener("click", async () => {
    const btn = document.getElementById("btn-export-log");
    setBtnLoading(btn, true);
    try {
      const response = await fetch("/realtime/export_log");
      if (!response.ok) {
        let message = `HTTP Error ${response.status}`;
        try {
          const data = await response.json();
          message = data.message || message;
        } catch (e) {
          /* respons bukan JSON */
        }
        showToast(message, false);
        return;
      }

      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `detections_log_${Date.now()}.csv`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      showToast("Log deteksi berhasil diunduh.", true);
    } catch (err) {
      showToast("Gagal mengekspor log: " + friendlyErrorMessage(err), false);
    } finally {
      setBtnLoading(btn, false);
    }
  });

// Clean Log CSV
document
  .getElementById("btn-clear-log")
  ?.addEventListener("click", async () => {
    if (
      !confirm("Konfirmasi: Seluruh riwayat log deteksi CSV akan dihapus. Lanjutkan?")
    )
      return;
    try {
      const res = await apiFetch("/realtime/clear_log", { method: "POST" });
      showToast(res.message, res.success);
    } catch (err) {
      showToast("Gagal membersihkan log: " + friendlyErrorMessage(err), false);
    }
  });

// Delete Selected Video
document
  .getElementById("btn-delete-selected-video")
  ?.addEventListener("click", async () => {
    const select = document.getElementById("input-video-file");
    const filename = select?.value;
    if (!filename) {
      showToast("Pilih berkas video yang ingin dihapus terlebih dahulu.", false);
      return;
    }
    if (!confirm(`Konfirmasi: Hapus berkas video '${filename}' dari direktori penyimpanan?`)) return;

    try {
      const res = await apiFetch(`/uploads/${encodeURIComponent(filename)}`, {
        method: "DELETE",
      });
      showToast(res.message, res.success);
      if (res.success) {
        // Remove option from select
        const opt = select.querySelector(
          `option[value="${CSS.escape(filename)}"]`,
        );
        if (opt) opt.remove();
      }
    } catch (err) {
      showToast("Gagal menghapus video: " + friendlyErrorMessage(err), false);
    }
  });

async function runImageInference() {
  const fileInput = document.getElementById("input-inference-image");
  const file = fileInput?.files?.[0];
  if (!file) {
    showToast("Pilih berkas gambar terlebih dahulu.", false);
    return;
  }

  const btn = document.getElementById("btn-start-cam");
  setBtnLoading(btn, true);
  try {
    if (realtimeRunning) {
      await apiFetch("/realtime/stop", { method: "POST" }).catch(() => {});
      stopMJPEGStream();
    }

    const formData = new FormData();
    formData.append("image_file", file);
    const res = await apiFetch("/realtime/predict-image", {
      method: "POST",
      body: formData,
    });

    const streamImg = document.getElementById("mjpeg-stream");
    const placeholder = document.getElementById("mjpeg-placeholder");
    const badge = document.getElementById("cam-status-badge");
    const fpsEl = document.getElementById("cam-fps");
    const metaEl = document.getElementById("detection-meta");

    if (streamImg && placeholder && res.image_base64) {
      streamImg.src = res.image_base64;
      streamImg.style.display = "block";
      placeholder.style.display = "none";
    }
    if (badge) {
      badge.textContent = "IMAGE";
      badge.className = "badge badge-info";
    }
    updateDeviceBadge(res);
    const inferMs = Number(res.inference_ms);
    const hasMs = Number.isFinite(inferMs) && inferMs > 0;
    if (fpsEl) {
      fpsEl.textContent = hasMs ? `STATIC \u00b7 ${inferMs} ms` : "STATIC";
    }
    if (metaEl) {
      const devLabel = String(res.device || "").startsWith("cuda")
        ? `GPU (${res.device_name || "CUDA"})`
        : res.device_name || "CPU";
      const msPart = hasMs ? ` \u00b7 ${inferMs} ms` : "";
      metaEl.textContent = `Model: ${res.model_name || "-"} \u00b7 ${devLabel}${msPart} \u00b7 Ambang conf: ${Math.round(
        (Number(res.conf) || 0.25) * 100,
      )}% \u00b7 Gambar: ${file.name}`;
    }

    const prevRunning = realtimeRunning;
    realtimeRunning = true;
    updateDetectionsTable(res.detections || [], res.conf);
    realtimeRunning = prevRunning;
    showToast(res.message, res.success);
  } catch (err) {
    showToast("Gagal mendeteksi gambar: " + friendlyErrorMessage(err), false);
  } finally {
    setBtnLoading(btn, false);
  }
}

// Start Camera / Image Inference
document
  .getElementById("btn-start-cam")
  ?.addEventListener("click", async () => {
    const sourceType =
      document.querySelector('input[name="source_type"]:checked')?.value ||
      "webcam";
    if (sourceType === "image") {
      await runImageInference();
      return;
    }

    const isVideo = sourceType === "video";
    const cameraId = isVideo
      ? document.getElementById("input-video-file").value
      : document.getElementById("select-camera-device").value || "0";

    if (isVideo && !cameraId) {
      showToast("Silakan pilih berkas video terlebih dahulu.", false);
      return;
    }

    const formData = new FormData();
    formData.append("camera_id", cameraId);

    const btn = document.getElementById("btn-start-cam");
    setBtnLoading(btn, true);
    try {
      const res = await apiFetch("/realtime/start", {
        method: "POST",
        body: formData,
      });
      showToast(res.message, res.success);
      if (res.success) {
        startMJPEGStream();
      }
    } catch (err) {
      showToast("Gagal memulai kamera: " + friendlyErrorMessage(err), false);
    } finally {
      setBtnLoading(btn, false);
    }
  });

// Stop Camera
document.getElementById("btn-stop-cam")?.addEventListener("click", async () => {
  const btn = document.getElementById("btn-stop-cam");
  setBtnLoading(btn, true);
  try {
    const res = await apiFetch("/realtime/stop", { method: "POST" });
    showToast(res.message, res.success);
    stopMJPEGStream();
  } catch (err) {
    showToast("Gagal menghentikan kamera: " + friendlyErrorMessage(err), false);
  } finally {
    setBtnLoading(btn, false);
  }
});

function startMJPEGStream() {
  const streamImg = document.getElementById("mjpeg-stream");
  const placeholder = document.getElementById("mjpeg-placeholder");
  const badge = document.getElementById("cam-status-badge");

  if (streamImg && placeholder) {
    streamImg.src = "/video_feed?t=" + Date.now();
    streamImg.style.display = "block";
    placeholder.style.display = "none";
  }

  realtimeRunning = true;

  if (badge) {
    badge.textContent = "ONLINE";
    badge.className = "badge badge-success";
  }

  if (typeof EventSource !== "undefined") {
    startRealtimeStatusSSE();
  } else if (!statusPollInterval) {
    statusPollInterval = setInterval(pollRealtimeStatus, 500);
  }
}

function startRealtimeStatusSSE() {
  if (statusEventSource) return;
  try {
    statusEventSource = new EventSource("/realtime/stream-status");
    statusEventSource.onmessage = (evt) => {
      if (!evt || !evt.data) return;
      try {
        const data = JSON.parse(evt.data);
        if (!document.hidden || !data.running) {
          applyRealtimeStatusData(data);
        }
      } catch (e) {
        console.warn("Gagal parse SSE status realtime:", e);
      }
    };
    statusEventSource.onerror = () => {
      if (statusEventSource) {
        statusEventSource.close();
        statusEventSource = null;
      }
      if (realtimeRunning && !statusPollInterval) {
        statusPollInterval = setInterval(pollRealtimeStatus, 500);
      }
    };
  } catch (e) {
    statusEventSource = null;
    if (!statusPollInterval) {
      statusPollInterval = setInterval(pollRealtimeStatus, 500);
    }
  }
}

function stopMJPEGStream() {
  const streamImg = document.getElementById("mjpeg-stream");
  const placeholder = document.getElementById("mjpeg-placeholder");
  const badge = document.getElementById("cam-status-badge");

  if (streamImg && placeholder) {
    // Jangan set src = "" (memicu request ke URL halaman); lepas atributnya saja.
    streamImg.removeAttribute("src");
    streamImg.style.display = "none";
    placeholder.style.display = "block";
  }

  if (badge) {
    badge.textContent = "OFFLINE";
    badge.className = "badge badge-info";
  }

  const fpsEl = document.getElementById("cam-fps");
  if (fpsEl) {
    fpsEl.textContent = "0.0 FPS";
  }

  realtimeRunning = false;

  if (statusEventSource) {
    statusEventSource.close();
    statusEventSource = null;
  }

  if (statusPollInterval) {
    clearInterval(statusPollInterval);
    statusPollInterval = null;
  }

  updateDetectionsTable([]);
}

function applyRealtimeStatusData(data) {
  const badge = document.getElementById("cam-status-badge");
  updateDeviceBadge(data);
  const fpsEl = document.getElementById("cam-fps");
  const fpsVal = data.fps || 0.0;
  const inferMs = Number(data.inference_ms);
  const hasMs = Number.isFinite(inferMs) && inferMs > 0;
  if (fpsEl) {
    fpsEl.textContent = hasMs
      ? `${fpsVal} FPS \u00b7 ${inferMs} ms`
      : `${fpsVal} FPS`;
  }

  if (!data.running) {
    stopMJPEGStream();
    if (data.last_error) {
      showToast(data.last_error, false);
    }
    return;
  }

  // Status aktif kembali: kembalikan badge ke ONLINE.
  if (badge && badge.textContent !== "ONLINE") {
    badge.textContent = "ONLINE";
    badge.className = "badge badge-success";
  }

  const metaEl = document.getElementById("detection-meta");
  if (metaEl) {
    const devLabel = String(data.device || "").startsWith("cuda")
      ? `GPU (${data.device_name || "CUDA"})`
      : data.device_name || "CPU";
    const msPart = hasMs ? ` \u00b7 ${inferMs} ms` : "";
    const metaText = `Model: ${data.model_name || "-"} \u00b7 ${devLabel}${msPart} \u00b7 Ambang conf: ${Math.round(
      (Number(data.conf) || 0.25) * 100,
    )}% \u00b7 Diperbarui ${new Date().toLocaleTimeString("id-ID")}`;
    if (metaEl.textContent !== metaText) metaEl.textContent = metaText;
  }

  updateDetectionsTable(data.detections || [], data.conf);
}

async function pollRealtimeStatus() {
  // Hemat request: jangan polling saat tab tidak terlihat.
  if (document.hidden) return;

  const badge = document.getElementById("cam-status-badge");
  try {
    const data = await apiFetch("/realtime/status");
    applyRealtimeStatusData(data);
  } catch (err) {
    console.warn("Error polling status:", err);
    // Server tidak merespons: jangan biarkan badge tetap ONLINE.
    if (badge) {
      badge.textContent = "TERPUTUS";
      badge.className = "badge badge-danger";
    }
  }
}

// Saat tab kembali aktif, langsung ambil status sekali supaya tabel tidak
// menampilkan data basi sampai interval berikutnya.
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && realtimeRunning && (statusPollInterval || !statusEventSource)) {
    pollRealtimeStatus();
  }
});

let lastDetectionsKey = null;
// Status stream dipakai untuk membedakan "belum pernah mulai" dan "sudah jalan tapi
// tidak ada objek", supaya teks empty state-nya tepat.
let realtimeRunning = false;

// Sinkronkan UI dengan kondisi backend saat halaman dibuka / di-refresh,
// supaya stream yang sudah berjalan langsung tampil (tidak perlu klik ulang).
document.addEventListener("DOMContentLoaded", async () => {
  try {
    const data = await apiFetch("/realtime/status");
    updateDeviceBadge(data);
    const fpsEl = document.getElementById("cam-fps");
    const fpsVal = data.fps || 0.0;
    const inferMs = Number(data.inference_ms);
    if (fpsEl) {
      fpsEl.textContent =
        Number.isFinite(inferMs) && inferMs > 0
          ? `${fpsVal} FPS \u00b7 ${inferMs} ms`
          : `${fpsVal} FPS`;
    }
    if (data.running) {
      startMJPEGStream();
      updateDetectionsTable(data.detections || [], data.conf);
    }
  } catch (err) {
    console.warn("Gagal sinkronisasi status realtime:", err);
  }
});

function buildEmptyDetectionsRow() {
  const emptyIcon = realtimeRunning ? "search_off" : "inbox";
  const emptyTitle = realtimeRunning
    ? "Tidak ada objek defek terdeteksi"
    : "Belum ada data deteksi";
  const emptyHint = realtimeRunning
    ? "Objek akan muncul di sini begitu model menemukan cacat pada frame."
    : "Mulai stream kamera atau pilih file video melalui panel kontrol.";
  return `
      <tr>
        <td colspan="3">
          <div class="empty-state">
            <span class="material-symbols-outlined">${emptyIcon}</span>
            <div class="empty-state-title">${emptyTitle}</div>
            <div class="empty-state-hint">${emptyHint}</div>
          </div>
        </td>
      </tr>
    `;
}

// Gabungkan per kelas: satu baris = satu kelas + jumlah objeknya, diurutkan
// dari konfidensi tertinggi agar posisi baris stabil antar polling.
function groupDetectionsByClass(detections) {
  const groups = new Map();
  detections.forEach((d) => {
    const conf = Number(d.confidence) || 0;
    const group = groups.get(d.class) || {
      label: d.class,
      count: 0,
      maxConf: 0,
      minConf: 100,
    };
    group.count += 1;
    group.maxConf = Math.max(group.maxConf, conf);
    group.minConf = Math.min(group.minConf, conf);
    groups.set(d.class, group);
  });
  return [...groups.values()].sort((a, b) => b.maxConf - a.maxConf);
}

// Status mengikuti ambang konfidensi yang sedang aktif, bukan angka tetap,
// sehingga tidak menyesatkan saat user mengubah slider confidence.
function getConfidenceBadge(minConf, maxConf, confPct) {
  if (minConf < confPct) {
    return { statusClass: "badge-info", statusLabel: "Sebagian di Bawah Ambang" };
  }
  if (maxConf >= 75) {
    return { statusClass: "badge-danger", statusLabel: "Defek Terkonfirmasi" };
  }
  if (maxConf >= 50) {
    return { statusClass: "badge-warning", statusLabel: "Defek Potensial" };
  }
  return { statusClass: "badge-info", statusLabel: "Di Bawah Ambang Keyakinan" };
}

function buildDetectionRow(g, confPct) {
  const { statusClass, statusLabel } = getConfidenceBadge(g.minConf, g.maxConf, confPct);
  const countPill =
    g.count > 1 ? `<span class="count-pill">&times;${g.count}</span>` : "";
  const rangeNote =
    g.count > 1
      ? `<span class="conf-range">(terendah ${g.minConf}%)</span>`
      : "";

  return `
      <tr>
        <td><strong>${escapeHTML(g.label)}</strong>${countPill}</td>
        <td>
          <div class="conf-bar-row">
            <div class="conf-bar">
              <div class="conf-bar-fill" style="width:${g.maxConf}%"></div>
            </div>
            <span class="conf-value">${g.maxConf}%</span>${rangeNote}
          </div>
        </td>
        <td><span class="badge ${statusClass}">${statusLabel}</span></td>
      </tr>
    `;
}

function updateDetectionsTable(detections, confThreshold) {
  const tbody = document.getElementById("detections-table-body");
  const badge = document.getElementById("detection-count-badge");

  if (!tbody) return;

  // Data deteksi di-poll tiap 500ms. Kalau isinya sama, jangan render ulang
  // tabelnya: rebuild DOM terus-menerus membuat baris berkedip & hover hilang.
  // Ambang conf & status stream ikut jadi bagian key agar baris/empty state ikut
  // diperbarui saat slider diubah atau stream baru dimulai/dihentikan.
  const confPct = Math.round((Number(confThreshold) || 0.25) * 100);
  const key = JSON.stringify(detections) + "|" + confPct + "|" + realtimeRunning;
  if (key === lastDetectionsKey) return;
  lastDetectionsKey = key;

  if (detections.length === 0) {
    if (badge) badge.textContent = "0 Terdeteksi";
    tbody.innerHTML = buildEmptyDetectionsRow();
    return;
  }

  const rows = groupDetectionsByClass(detections);

  if (badge) {
    badge.textContent = `${detections.length} objek \u00b7 ${rows.length} kelas`;
  }

  tbody.innerHTML = rows.map((g) => buildDetectionRow(g, confPct)).join("");
}
