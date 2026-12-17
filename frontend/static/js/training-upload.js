/* Logic for Training Page: Video Upload, Dataset Management, Augmentation Sliders, SSE Logs, & Subprocess Control */

let eventSource = null;
let metricsAbortController = null;

document.addEventListener("DOMContentLoaded", () => {
  loadDatasets();
  loadStagingModels();
  syncTrainingState();

  // Close all action dropdown menus on outside click
  document.addEventListener("click", () => {
    document.querySelectorAll(".action-dropdown-menu.show").forEach((m) => {
      m.classList.remove("show");
    });
  });

  // Keyboard & ARIA untuk semua combobox kustom (sebelumnya hanya bisa mouse)
  const highlightComboboxOption = (dropdown, index) => {
    const options = Array.from(dropdown.querySelectorAll(".combobox-option"));
    options.forEach((opt) => {
      opt.classList.remove("is-active");
      if (!opt.hasAttribute("role")) opt.setAttribute("role", "option");
    });
    if (!options.length) return;
    const idx = ((index % options.length) + options.length) % options.length;
    options[idx].classList.add("is-active");
    options[idx].scrollIntoView({ block: "nearest" });
  };

  const enableComboboxKeys = (input, dropdown, openFn) => {
    if (!input || !dropdown) return;
    dropdown.setAttribute("role", "listbox");
    input.setAttribute("aria-haspopup", "listbox");
    input.setAttribute("aria-expanded", "false");

    const syncExpanded = () => {
      input.setAttribute(
        "aria-expanded",
        dropdown.style.display === "block" ? "true" : "false",
      );
    };
    new MutationObserver(syncExpanded).observe(dropdown, {
      attributes: true,
      attributeFilter: ["style"],
    });

    const openWithHighlight = () => {
      Promise.resolve(openFn()).then(() => {
        syncExpanded();
        if (dropdown.style.display === "block") {
          highlightComboboxOption(dropdown, 0);
        }
      });
    };

    input.addEventListener("keydown", (e) => {
      const isOpen = dropdown.style.display === "block";
      const options = Array.from(dropdown.querySelectorAll(".combobox-option"));
      const activeIdx = options.findIndex((o) =>
        o.classList.contains("is-active"),
      );

      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        if (!isOpen) {
          openWithHighlight();
          return;
        }
        const step = e.key === "ArrowDown" ? 1 : -1;
        highlightComboboxOption(
          dropdown,
          activeIdx === -1 ? (step === 1 ? 0 : -1) : activeIdx + step,
        );
      } else if (e.key === "Enter") {
        if (isOpen && activeIdx >= 0) {
          e.preventDefault();
          options[activeIdx].dispatchEvent(
            new MouseEvent("click", { bubbles: true }),
          );
        } else if (!isOpen) {
          e.preventDefault();
          openWithHighlight();
        }
      } else if (e.key === "Escape" || e.key === "Tab") {
        if (!isOpen) return;
        dropdown.style.display = "none";
        if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
        }
      }
    });
  };

  // Custom Combobox Logic & Live Path Preview
  const setupCombobox = (
    inputId,
    dropdownId,
    previewId,
    isDefect = false,
    parentInputId = null,
  ) => {
    const input = document.getElementById(inputId);
    const dropdown = document.getElementById(dropdownId);
    const preview = document.getElementById(previewId);

    const updatePreview = () => {
      if (preview) {
        let cat = "Kategori";
        let def = "Defect";

        if (isDefect && parentInputId) {
          const parentInput = document.getElementById(parentInputId);
          cat = parentInput.value.trim() || "Kategori";
          def = input.value.trim() || "Defect";
        } else if (!isDefect && input) {
          cat = input.value.trim() || "Kategori";
          const defectInputId = inputId.replace("kategori", "defect");
          const defectInput = document.getElementById(defectInputId);
          if (defectInput) {
            def = defectInput.value.trim() || "Defect";
          }
        }

        if (previewId === "preview-path-zip-text") {
          const defectInput = document.getElementById("input-defect-zip");
          const defectVal = defectInput ? defectInput.value.trim() : "";
          if (
            !defectVal ||
            defectVal.toLowerCase() === "auto" ||
            defectVal.includes("Otomatis")
          ) {
            preview.textContent = `datasets/Mentah/${cat}/(Auto-Split ke masing-masing Defect)/`;
          } else {
            preview.textContent = `datasets/Mentah/${cat}/${defectVal}/ (Hanya ekstrak kelas ${defectVal}, kelas lain otomatis diabaikan)`;
          }
        } else {
          const subDir =
            previewId === "preview-path-lbl" ? "labels/" : "images/";
          preview.textContent = `datasets/Mentah/${cat}/${def}/${subDir}`;
        }
      }
    };

    if (input) {
      input.addEventListener("input", (e) => {
        updatePreview();
        // Hanya buka dropdown saat user benar-benar mengetik. Event input
        // sintetis (refresh preview path) tidak boleh memunculkan dropdown,
        // karena membuat dropdown muncul/berkedip sendiri.
        if (e.isTrusted && dropdown && dropdown.children.length > 0) {
          dropdown.style.display = "block";
        }
      });
    }

    if (input && dropdown) {
      const openDropdown = async () => {
        if (!isDefect) {
          try {
            const res = await apiFetch("/api/categories");
            if (res.categories) {
              dropdown.textContent = "";
              res.categories.forEach((cat) => {
                const opt = document.createElement("div");
                opt.className = "combobox-option";
                opt.textContent = cat;
                dropdown.appendChild(opt);
              });
            }
          } catch (e) {
            console.error("Failed to fetch categories", e);
          }
        }
        document.querySelectorAll(".combobox-dropdown").forEach((d) => {
          if (d !== dropdown) d.style.display = "none";
        });
        if (dropdown.children.length > 0) {
          dropdown.style.display = "block";
        }
      };

      // Cukup satu handler: click. Sebelumnya click + focus sama-sama memanggil
      // openDropdown() sehingga dropdown di-clear & diisi ulang dua kali (kedip).
      input.addEventListener("click", (e) => {
        e.stopPropagation();
        openDropdown();
      });

      enableComboboxKeys(input, dropdown, openDropdown);

      dropdown.addEventListener("click", (e) => {
        e.stopPropagation();
        const opt = e.target.closest(".combobox-option");
        if (opt) {
          input.value = opt.textContent.trim();
          dropdown.style.display = "none";
          updatePreview();
          input.dispatchEvent(new Event("change"));
        }
      });
    }
  };

  const setupDependentDefect = (
    parentInputId,
    defectInputId,
    defectDropdownId,
    isZipTab = false,
  ) => {
    const parentInput = document.getElementById(parentInputId);
    const defectInput = document.getElementById(defectInputId);
    const defectDropdown = document.getElementById(defectDropdownId);

    const checkParent = async () => {
      const val = parentInput.value.trim();
      if (val) {
        defectInput.disabled = false;
        defectInput.placeholder = isZipTab
          ? "Otomatis Split Semua Kelas"
          : "Pilih atau ketik baru...";

        try {
          const res = await apiFetch(
            `/api/defect-categories?kategori=${encodeURIComponent(val)}`,
          );
          defectDropdown.textContent = "";
          if (isZipTab) {
            const autoOpt = document.createElement("div");
            autoOpt.className = "combobox-option";
            autoOpt.style.fontWeight = "600";
            autoOpt.style.color = "var(--accent-primary)";
            autoOpt.textContent = "Pemisahan Otomatis Seluruh Kelas (Auto-Split)";
            defectDropdown.appendChild(autoOpt);
          }
          if (res.categories) {
            res.categories.forEach((cat) => {
              const opt = document.createElement("div");
              opt.className = "combobox-option";
              opt.textContent = cat;
              defectDropdown.appendChild(opt);
            });
          }
        } catch (e) {
          console.error("Failed to fetch defect categories", e);
        }
      } else {
        defectInput.disabled = true;
        defectInput.value = "";
        defectInput.placeholder = "Pilih Kategori Produk...";
        defectDropdown.replaceChildren();
      }

      defectInput.dispatchEvent(new Event("input"));
    };

    if (parentInput && defectInput) {
      parentInput.addEventListener("change", checkParent);
      parentInput.addEventListener("blur", () => setTimeout(checkParent, 250));
      parentInput.addEventListener("input", () => {
        if (!parentInput.value.trim()) checkParent();
      });
    }
  };

  setupCombobox(
    "input-kategori-video",
    "kategori-dropdown-video",
    "preview-path-video",
  );
  setupCombobox(
    "input-kategori-image",
    "kategori-dropdown-image",
    "preview-path-img",
  );
  setupCombobox(
    "input-kategori-zip",
    "kategori-dropdown-zip",
    "preview-path-zip-text",
  );
  setupCombobox(
    "input-kategori-label",
    "kategori-dropdown-label",
    "preview-path-lbl",
  );

  setupCombobox(
    "input-defect-video",
    "defect-dropdown-video",
    "preview-path-video",
    true,
    "input-kategori-video",
  );
  setupCombobox(
    "input-defect-image",
    "defect-dropdown-image",
    "preview-path-img",
    true,
    "input-kategori-image",
  );
  setupCombobox(
    "input-defect-zip",
    "defect-dropdown-zip",
    "preview-path-zip-text",
    true,
    "input-kategori-zip",
  );
  setupCombobox(
    "input-defect-label",
    "defect-dropdown-label",
    "preview-path-lbl",
    true,
    "input-kategori-label",
  );

  setupDependentDefect(
    "input-kategori-video",
    "input-defect-video",
    "defect-dropdown-video",
  );
  setupDependentDefect(
    "input-kategori-image",
    "input-defect-image",
    "defect-dropdown-image",
  );
  setupDependentDefect(
    "input-kategori-zip",
    "input-defect-zip",
    "defect-dropdown-zip",
    true,
  );
  setupDependentDefect(
    "input-kategori-label",
    "input-defect-label",
    "defect-dropdown-label",
  );

  // Static Custom Combobox Handler for Step 5 Dropdowns
  const setupStaticCombobox = (
    hiddenId,
    inputId,
    dropdownId,
    onChange = null,
  ) => {
    const hidden = document.getElementById(hiddenId);
    const input = document.getElementById(inputId);
    const dropdown = document.getElementById(dropdownId);

    if (!input || !dropdown) return;

    input.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = dropdown.style.display === "block";
      document.querySelectorAll(".combobox-dropdown").forEach((d) => {
        d.style.display = "none";
      });
      dropdown.style.display = isOpen ? "none" : "block";
    });

    enableComboboxKeys(input, dropdown, () => {
      document.querySelectorAll(".combobox-dropdown").forEach((d) => {
        if (d !== dropdown) d.style.display = "none";
      });
      dropdown.style.display = "block";
    });

    dropdown.addEventListener("click", (e) => {
      e.stopPropagation();
      const opt = e.target.closest(".combobox-option");
      if (opt) {
        const val =
          opt.dataset.value !== undefined
            ? opt.dataset.value
            : opt.textContent.trim();
        const label = opt.textContent.trim();
        if (hidden) {
          hidden.value = val;
          hidden.dispatchEvent(new Event("change"));
        }
        input.value = label;
        dropdown.style.display = "none";
        input.dispatchEvent(new Event("change"));
        if (onChange) onChange(val, label);
      }
    });
  };

  // Close all combobox dropdowns when clicking outside
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".custom-combobox")) {
      document.querySelectorAll(".combobox-dropdown").forEach((d) => {
        d.style.display = "none";
      });
    }
  });

  setupStaticCombobox(
    "select-target-dataset",
    "input-target-dataset",
    "target-dataset-dropdown",
  );
  setupStaticCombobox(
    "select-base-model",
    "input-base-model",
    "base-model-dropdown",
  );
  setupStaticCombobox("select-imgsz", "input-imgsz", "imgsz-dropdown");
  setupStaticCombobox("select-device", "input-device", "device-dropdown");
  setupStaticCombobox(
    "select-optimizer",
    "input-optimizer",
    "optimizer-dropdown",
  );
});

// Step 1 Tab Switcher Logic
window.switchStep1Tab = function (tabId) {
  document.getElementById("tab-video")?.classList.remove("active");
  document.getElementById("tab-image")?.classList.remove("active");
  const activeTab = document.getElementById(`tab-${tabId}`);
  if (activeTab) activeTab.classList.add("active");

  const videoContent = document.getElementById("content-video");
  const imageContent = document.getElementById("content-image");
  if (videoContent) videoContent.style.display = tabId === "video" ? "block" : "none";
  if (imageContent) imageContent.style.display = tabId === "image" ? "block" : "none";
};

// Step 3 Tab Switcher Logic
window.switchStep3Tab = function (tabId) {
  document.getElementById("tab-step3-zip")?.classList.remove("active");
  document.getElementById("tab-step3-txt")?.classList.remove("active");
  const activeTab = document.getElementById(`tab-step3-${tabId}`);
  if (activeTab) activeTab.classList.add("active");

  const zipContent = document.getElementById("content-step3-zip");
  const txtContent = document.getElementById("content-step3-txt");
  if (zipContent) zipContent.style.display = tabId === "zip" ? "block" : "none";
  if (txtContent) txtContent.style.display = tabId === "txt" ? "block" : "none";
};

// Undo Toast Notification Feature
function showUndoToast(message, filesToUndo) {
  const container = document.getElementById("toast-container");
  if (!container) return;

  const toast = document.createElement("div");
  toast.className = `toast success`;
  toast.style.display = "flex";
  toast.style.justifyContent = "space-between";
  toast.style.alignItems = "center";
  toast.style.gap = "12px";
  toast.style.pointerEvents = "auto"; // allow clicking button

  const textSpan = document.createElement("span");
  textSpan.textContent = message;

  const undoBtn = document.createElement("button");
  undoBtn.textContent = "Batalkan Tindakan";
  undoBtn.className = "btn btn-sm btn-danger";
  undoBtn.style.padding = "4px 8px";
  undoBtn.style.fontSize = "0.75rem";
  undoBtn.onclick = async () => {
    toast.classList.remove("show");
    try {
      const res = await apiFetch("/undo-upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ files: filesToUndo }),
      });
      showToast(res.message, res.success);
      loadDatasets();
    } catch (err) {
      showToast("Gagal membatalkan: " + err.message, false);
    }
  };

  toast.appendChild(textSpan);
  toast.appendChild(undoBtn);
  container.appendChild(toast);

  requestAnimationFrame(() => {
    toast.classList.add("show");
  });

  setTimeout(() => {
    if (toast.classList.contains("show")) {
      toast.classList.remove("show");
      setTimeout(() => {
        if (toast.parentNode) toast.parentNode.removeChild(toast);
      }, 300);
    }
  }, 8000); // 8 seconds to allow undo
}

// Step 1: Video Upload & Frame Extraction Form Handler
document
  .getElementById("form-upload-video")
  ?.addEventListener("submit", async function (e) {
    e.preventDefault();

    const fileInput = document.getElementById("input-video-file");
    if (!fileInput.files.length) {
      showToast("Pilih berkas video terlebih dahulu.", false);
      return;
    }
    const kategori = document
      .getElementById("input-kategori-video")
      .value.trim();
    if (!kategori) {
      showToast("Kategori Produk (Direktori Utama) wajib diisi.", false);
      return;
    }
    const pathTarget = `datasets/Mentah/${kategori}/images/`;
    if (
      !confirm(
        `Konfirmasi Ekstraksi: Ekstrak frame citra video ke kategori "${kategori}"?\n\nDirektori Target: ${pathTarget}\n\nLanjutkan?`,
      )
    )
      return;

    const btn = document.getElementById("btn-upload-submit");
    const originalText = btn.textContent;

    try {
      btn.disabled = true;
      btn.textContent = "Mengekstrak Frame Citra...";

      const formData = new FormData(this);
      const res = await uploadWithProgress("/upload", formData);

      if (res.success && res.uploaded_files && res.uploaded_files.length > 0) {
        showUndoToast(res.message, res.uploaded_files);
      } else {
        showToast(res.message, res.success);
      }

      this.reset();
      loadDatasets();
    } catch (err) {
      showToast("Gagal mengunggah video: " + friendlyErrorMessage(err), false);
    } finally {
      btn.disabled = false;
      btn.textContent = originalText;
    }
  });

// Step 1: Batch Image Upload Form Handler
document
  .getElementById("form-upload-image")
  ?.addEventListener("submit", async function (e) {
    e.preventDefault();

    const fileInput = document.getElementById("input-image-files");
    const fileCount = fileInput.files.length;
    if (fileCount === 0) {
      showToast("Pilih berkas citra terlebih dahulu.", false);
      return;
    }
    const kategori = document
      .getElementById("input-kategori-image")
      .value.trim();
    if (!kategori) {
      showToast("Kategori Produk (Direktori Utama) wajib diisi.", false);
      return;
    }
    const pathTarget = `datasets/Mentah/${kategori}/images/`;

    if (
      !confirm(
        `Konfirmasi Pengunggahan: Unggah ${fileCount} berkas citra ke kategori "${kategori}"?\n\nDirektori Target: ${pathTarget}\n\nLanjutkan?`,
      )
    )
      return;

    const btn = document.getElementById("btn-upload-image-submit");
    const originalText = btn.textContent;

    try {
      btn.disabled = true;
      btn.textContent = "Mengunggah Citra...";

      const formData = new FormData(this);
      const res = await uploadWithProgress("/upload-images", formData);

      if (res.success && res.uploaded_files && res.uploaded_files.length > 0) {
        showUndoToast(res.message, res.uploaded_files);
      } else {
        showToast(res.message, res.success);
      }

      this.reset();
      loadDatasets();
    } catch (err) {
      showToast("Gagal mengunggah citra: " + friendlyErrorMessage(err), false);
    } finally {
      btn.disabled = false;
      btn.textContent = originalText;
    }
  });

// Step 3: ZIP Importer & Conflict Resolution Logic
let pendingZipFormData = null;

async function executeZipImport(formData, conflictResolution = "prompt") {
  const btn = document.getElementById("btn-import-zip-submit");

  try {
    if (btn) {
      btn.disabled = true;
      btn.textContent = "";
      const icon = document.createElement("span");
      icon.className = "material-symbols-outlined";
      icon.style.animation = "spin 1s linear infinite";
      icon.style.verticalAlign = "middle";
      icon.style.marginRight = "4px";
      icon.textContent = "sync";
      btn.appendChild(icon);
      btn.appendChild(document.createTextNode(" Memproses ZIP..."));
    }

    formData.set("conflict_resolution", conflictResolution);

    const res = await uploadWithProgress(
      "/training/import-yolo-zip",
      formData,
    );

    if (res.has_conflict) {
      pendingZipFormData = formData;
      const modal = document.getElementById("modal-zip-conflict");
      const desc = document.getElementById("zip-conflict-desc");
      const list = document.getElementById("zip-conflict-list");

      if (modal && desc && list) {
        desc.textContent = `Ditemukan ${res.duplicate_count} file yang sudah ada di folder tujuan dari total ${res.total_operations} item. Silakan tentukan tindakan:`;
        list.textContent = "";
        (res.duplicate_files || []).forEach((f) => {
          const item = document.createElement("div");
          const tag = document.createElement("span");
          tag.style.color = "var(--accent-warning)";
          tag.textContent = "[DUPLIKAT] ";
          item.appendChild(tag);
          item.appendChild(document.createTextNode(f));
          list.appendChild(item);
        });
        openModalLayer(modal);
      }
      return;
    }

    const conflictModal = document.getElementById("modal-zip-conflict");
    if (conflictModal && conflictModal.open) conflictModal.close();
    pendingZipFormData = null;

    showToast(res.message, res.success);
    if (res.success) {
      document.getElementById("form-import-zip")?.reset();
      loadDatasets();
    }
  } catch (err) {
    showToast("Gagal memproses ZIP: " + friendlyErrorMessage(err), false);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "";
      const icon = document.createElement("span");
      icon.className = "material-symbols-outlined";
      icon.style.fontSize = "1rem";
      icon.style.verticalAlign = "middle";
      icon.style.marginRight = "4px";
      icon.textContent = "unarchive";
      btn.appendChild(icon);
      btn.appendChild(document.createTextNode(" Import ZIP"));
    }
  }
}

document
  .getElementById("form-import-zip")
  ?.addEventListener("submit", async function (e) {
    e.preventDefault();

    const fileInput = document.getElementById("input-zip-file");
    if (!fileInput.files || fileInput.files.length === 0) {
      showToast("Pilih file export .zip terlebih dahulu.", false);
      return;
    }

    const kategori = document.getElementById("input-kategori-zip").value.trim();
    if (!kategori) {
      showToast("Kategori Produk wajib diisi.", false);
      return;
    }

    const formData = new FormData(this);
    const defectVal = document.getElementById("input-defect-zip")?.value.trim();
    if (
      !defectVal ||
      defectVal.toLowerCase() === "auto" ||
      defectVal.includes("Otomatis")
    ) {
      formData.set("target_defect", "auto");
    } else {
      formData.set("target_defect", defectVal);
    }

    await executeZipImport(formData, "prompt");
  });

document
  .getElementById("btn-conflict-skip")
  ?.addEventListener("click", async () => {
    if (pendingZipFormData) {
      await executeZipImport(pendingZipFormData, "skip");
    }
  });

document
  .getElementById("btn-conflict-replace")
  ?.addEventListener("click", async () => {
    if (pendingZipFormData) {
      await executeZipImport(pendingZipFormData, "replace");
    }
  });

document
  .getElementById("btn-conflict-cancel")
  ?.addEventListener("click", () => {
    const modal = document.getElementById("modal-zip-conflict");
    if (modal && modal.open) modal.close();
    pendingZipFormData = null;
    showToast("Impor ZIP dibatalkan.");
  });

document
  .getElementById("btn-conflict-close")
  ?.addEventListener("click", () => {
    const modal = document.getElementById("modal-zip-conflict");
    if (modal && modal.open) modal.close();
    pendingZipFormData = null;
  });

// Step 3: Batch Label Upload Form Handler
document
  .getElementById("form-upload-label")
  ?.addEventListener("submit", async function (e) {
    e.preventDefault();

    const fileInput = document.getElementById("input-label-files");
    const fileCount = fileInput.files.length;
    if (fileCount === 0) {
      showToast("Pilih file label (.txt) terlebih dahulu.", false);
      return;
    }
    const kategori = document
      .getElementById("input-kategori-label")
      .value.trim();
    if (!kategori) {
      showToast("Kategori Produk (Folder Utama) wajib diisi.", false);
      return;
    }
    const defect = document.getElementById("input-defect-label").value.trim();
    if (!defect) {
      showToast("Defect wajib diisi.", false);
      return;
    }
    const pathTarget = `datasets/Mentah/${kategori}/${defect}/labels/`;

    if (
      !confirm(
        `Anda akan mengunggah ${fileCount} file label (.txt) ke: "${kategori.toUpperCase()} / ${defect.toUpperCase()}".\n\n📁 Lokasi Penyimpanan: ${pathTarget}\n\nApakah Anda yakin?`,
      )
    )
      return;

    const btn = document.getElementById("btn-upload-label-submit");

    try {
      if (btn) {
        btn.disabled = true;
        btn.textContent = "Mengunggah Label...";
      }

      const formData = new FormData(this);
      const res = await uploadWithProgress(
        "/training/upload-labels-batch",
        formData,
      );

      if (res.success && res.uploaded_files && res.uploaded_files.length > 0) {
        showUndoToast(res.message, res.uploaded_files);
      } else {
        showToast(res.message, res.success);
      }

      this.reset();
      loadDatasets();
    } catch (err) {
      showToast("Gagal upload label: " + friendlyErrorMessage(err), false);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "";
        const icon = document.createElement("span");
        icon.className = "material-symbols-outlined";
        icon.style.fontSize = "1rem";
        icon.style.verticalAlign = "middle";
        icon.style.marginRight = "4px";
        icon.textContent = "upload";
        btn.appendChild(icon);
        btn.appendChild(document.createTextNode(" Unggah Batch Label"));
      }
    }
  });

