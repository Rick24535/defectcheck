/* Shared Utility Functions & Application Global Script */

function escapeHTML(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function showToast(message, isSuccess = true) {
  const container = document.getElementById("toast-container");
  if (!container) return;

  const toast = document.createElement("div");
  toast.className = `toast ${isSuccess ? "success" : "error"}`;

  const text = document.createElement("span");
  text.textContent = message;
  toast.appendChild(text);

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "toast-close";
  closeBtn.setAttribute("aria-label", "Tutup notifikasi");
  closeBtn.textContent = "\u00d7";
  toast.appendChild(closeBtn);

  container.appendChild(toast);

  let hideTimer = null;
  const dismiss = () => {
    if (hideTimer) clearTimeout(hideTimer);
    toast.classList.remove("show");
    setTimeout(() => {
      if (toast.parentNode) {
        toast.parentNode.removeChild(toast);
      }
    }, 300);
  };
  closeBtn.addEventListener("click", dismiss);

  requestAnimationFrame(() => {
    toast.classList.add("show");
  });

  hideTimer = setTimeout(dismiss, 3000);
}

// Menampilkan indikator proses pada tombol dan menonaktifkannya sementara
function setBtnLoading(btn, isLoading) {
  if (!btn) return;
  btn.classList.toggle("is-loading", !!isLoading);
  btn.disabled = !!isLoading;
}

function friendlyErrorMessage(err) {
  if (err.message === "Failed to fetch" || err.name === "TypeError") {
    return "Koneksi ke server gagal. Pastikan server Python masih berjalan.";
  }
  if (err.message && err.message.includes("NetworkError")) {
    return "Koneksi jaringan terputus. Coba lagi.";
  }
  return err.message || "Terjadi kesalahan sistem.";
}

async function apiFetch(url, options = {}) {
  try {
    const fetchOptions = { ...options };
    if (
      fetchOptions.body &&
      typeof fetchOptions.body === "string" &&
      !(fetchOptions.body instanceof FormData)
    ) {
      fetchOptions.headers = {
        "Content-Type": "application/json",
        ...(fetchOptions.headers || {}),
      };
    }
    const response = await fetch(url, fetchOptions);
    let data;
    try {
      data = await response.json();
    } catch (e) {
      data = {};
    }
    if (!response.ok) {
      throw new Error(data.message || `HTTP Error ${response.status}`);
    }
    return data;
  } catch (error) {
    console.error(`API Fetch Error (${url}):`, error);
    throw error;
  }
}

// Server Health Monitoring
// Catatan: badge hanya di-update kalau statusnya berubah. Sebelumnya DOM badge
// dihapus & dibuat ulang tiap 5 detik sehingga sidebar terlihat berkedip.
let lastServerHealthKey = null;

function renderServerBadge(badgeEl, text, isOnline) {
  const key = isOnline ? "ok:" + text : "offline";
  if (key === lastServerHealthKey) return;
  lastServerHealthKey = key;

  badgeEl.textContent = "";
  const dot = document.createElement("span");
  dot.className = "status-dot";
  if (!isOnline) {
    dot.style.background = "var(--accent-danger)";
    dot.style.boxShadow = "0 0 8px var(--accent-danger)";
  }
  badgeEl.appendChild(dot);
  badgeEl.appendChild(document.createTextNode(" " + text));
  badgeEl.className = "status-pill";
  badgeEl.style.color = isOnline ? "" : "var(--accent-danger)";
}

async function updateServerHealthBadge() {
  const badgeEl = document.getElementById("server-badge");
  if (!badgeEl) return;

  try {
    const response = await fetch("/health?_t=" + Date.now(), {
      signal: AbortSignal.timeout(3000),
    });

    if (!response.ok) throw new Error("Server status " + response.status);
    const data = await response.json();

    if (data.status === "ok") {
      const devTag = String(data.device || "").toLowerCase().startsWith("cuda")
        ? "GPU"
        : "CPU";
      renderServerBadge(
        badgeEl,
        `Server OK \u00b7 ${devTag} (${data.model || "Standby"})`,
        true,
      );
    }
  } catch (err) {
    renderServerBadge(badgeEl, "Offline", false);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  updateServerHealthBadge();
  setInterval(updateServerHealthBadge, 5000);

  // Mobile sidebar drawer (hanya aktif di layar kecil, lihat CSS)
  const toggle = document.getElementById("sidebar-toggle");
  const sidebar = document.getElementById("app-sidebar");
  const overlay = document.getElementById("sidebar-overlay");

  if (toggle && sidebar && overlay) {
    const setOpen = (open) => {
      sidebar.classList.toggle("open", open);
      overlay.classList.toggle("show", open);
      document.body.classList.toggle("nav-open", open);
      toggle.setAttribute("aria-expanded", String(open));
    };

    toggle.addEventListener("click", () => {
      setOpen(!sidebar.classList.contains("open"));
    });
    overlay.addEventListener("click", () => setOpen(false));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") setOpen(false);
    });
    sidebar.querySelectorAll(".nav-item").forEach((link) => {
      link.addEventListener("click", () => setOpen(false));
    });
  }
});

const UPLOAD_PROGRESS_MODAL_HTML = `
  <div class="upload-progress-modal">
    <div style="display:flex; align-items:center; gap:12px; margin-bottom: 4px;">
      <div style="width:40px; height:40px; border-radius:10px; background:rgba(29, 78, 216, 0.15); color:var(--accent-primary); display:flex; align-items:center; justify-content:center;">
        <span class="material-symbols-outlined">cloud_upload</span>
      </div>
      <div>
        <h4 style="font-size:1rem; font-weight:600; color:var(--text-primary); margin:0;">Mengunggah File...</h4>
        <p style="font-size:0.75rem; color:var(--text-secondary); margin:0;" id="upload-modal-filename">Menyiapkan data</p>
      </div>
    </div>
    <div>
      <div style="display:flex; justify-content:space-between; font-size:0.75rem; font-weight:600; margin-bottom:6px;">
        <span id="upload-modal-status" style="color:var(--text-secondary);">Proses...</span>
        <span id="upload-modal-percent" style="color:var(--accent-primary);">0%</span>
      </div>
      <div style="width:100%; height:8px; background:var(--bg-tertiary); border-radius:4px; overflow:hidden; border:1px solid var(--border-subtle);">
        <div id="upload-modal-bar" style="width:0%; height:100%; background:var(--accent-primary); transition:width 0.15s ease;"></div>
      </div>
    </div>
    <div style="display:flex; justify-content:flex-end; margin-top:4px;">
      <button type="button" id="btn-cancel-upload" class="btn btn-secondary">Batal Unggah</button>
    </div>
  </div>
`;

function ensureUploadProgressModal() {
  let overlay = document.getElementById("upload-progress-modal-overlay");
  if (overlay) return overlay;
  overlay = document.createElement("dialog");
  overlay.setAttribute("closedby", "none");
  overlay.addEventListener("cancel", (e) => e.preventDefault());
  overlay.id = "upload-progress-modal-overlay";
  overlay.className = "progress-modal-overlay";
  overlay.innerHTML = UPLOAD_PROGRESS_MODAL_HTML;
  document.body.appendChild(overlay);
  return overlay;
}

// Global Function for Uploading with UI Progress Bar
function uploadWithProgress(url, formData) {
  return new Promise((resolve, reject) => {
    const overlay = ensureUploadProgressModal();

    const statusEl = document.getElementById("upload-modal-status");
    const percentEl = document.getElementById("upload-modal-percent");
    const barEl = document.getElementById("upload-modal-bar");
    const filenameEl = document.getElementById("upload-modal-filename");
    const cancelBtn = document.getElementById("btn-cancel-upload");

    // Check if it's multiple files
    let fileCount = 0;
    for (let [key, value] of formData.entries()) {
      if (value instanceof File && value.name) fileCount++;
    }
    filenameEl.textContent =
      fileCount > 0 ? `${fileCount} file sedang diproses` : "Memproses data...";

    statusEl.textContent = "Memulai...";
    percentEl.textContent = "0%";
    barEl.style.width = "0%";

    // Show Modal
    requestAnimationFrame(() => {
      if (!overlay.open) overlay.showModal();
      overlay.classList.add("show");
    });

    const xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);

    const IDLE_LIMIT_MS = 90000;
    let idleTimer = null;
    let finished = false;
    let settled = false;

    const armIdleTimer = () => {
      if (idleTimer) clearTimeout(idleTimer);
      idleTimer = setTimeout(() => {
        if (finished) return;
        statusEl.textContent = "Tidak ada progres, unggahan dibatalkan.";
        xhr.abort();
      }, IDLE_LIMIT_MS);
    };

    const stopIdleTimer = () => {
      if (idleTimer) clearTimeout(idleTimer);
      idleTimer = null;
    };

    const closeModal = () => {
      finished = true;
      stopIdleTimer();
      if (cancelBtn) cancelBtn.disabled = true;
      overlay.classList.remove("show");
      if (overlay.open) overlay.close();
    };

    const settleFail = (message) => {
      if (settled) return;
      settled = true;
      closeModal();
      reject(new Error(message));
    };

    const settleOk = (result) => {
      if (settled) return;
      settled = true;
      resolve(result);
    };

    if (cancelBtn) {
      cancelBtn.disabled = false;
      cancelBtn.onclick = () => {
        statusEl.textContent = "Membatalkan unggahan...";
        try {
          xhr.abort();
        } catch (err) {}
        settleFail("Unggahan dibatalkan.");
      };
    }

    armIdleTimer();

    xhr.upload.onprogress = function (e) {
      armIdleTimer();
      if (e.lengthComputable) {
        const percentComplete = Math.round((e.loaded / e.total) * 100);
        percentEl.textContent = percentComplete + "%";
        barEl.style.width = percentComplete + "%";
        statusEl.textContent =
          "Mengunggah (" + (e.loaded / 1024 / 1024).toFixed(1) + " MB)";
      }
    };

    xhr.onload = function () {
      // Hide modal after a short delay
      setTimeout(closeModal, 500);

      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          settleOk(JSON.parse(xhr.responseText));
        } catch (e) {
          settleFail("Respons server tidak dapat dibaca.");
        }
      } else {
        try {
          const res = JSON.parse(xhr.responseText);
          settleFail(res.message || `HTTP Error ${xhr.status}`);
        } catch (e) {
          settleFail(`HTTP Error ${xhr.status}`);
        }
      }
    };

    xhr.onerror = function () {
      settleFail("Koneksi terputus saat mengunggah.");
    };

    xhr.onabort = function () {
      settleFail("Unggahan dibatalkan.");
    };

    xhr.send(formData);
  });
}

window.openModalLayer = function (dialog) {
  if (!dialog) return;
  document.querySelectorAll("dialog.modal-layer[open]").forEach((other) => {
    if (other !== dialog) other.close();
  });
  if (!dialog.open) dialog.showModal();
};

if (!("closedBy" in HTMLDialogElement.prototype)) {
  document.querySelectorAll("dialog.modal-layer").forEach((dialog) => {
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) dialog.close();
    });
  });
}
