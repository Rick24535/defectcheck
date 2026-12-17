// Step 5: Load Staging Models & Deploy
async function loadStagingModels() {
  const tbody = document.getElementById("staging-models-table-body");
  if (!tbody) return;

  try {
    const data = await apiFetch("/models/staging");
    const models = data.models || [];

    tbody.textContent = "";
    if (models.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 3;
      td.innerHTML = `
        <div class="empty-state">
          <span class="material-symbols-outlined">model_training</span>
          <div class="empty-state-title">Belum ada model di staging</div>
          <div class="empty-state-hint">Jalankan training pada Step 4; model hasil training akan muncul di sini.</div>
        </div>
      `;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    models.forEach((m) => {
      const tr = document.createElement("tr");

      const tdName = document.createElement("td");
      const strongName = document.createElement("strong");
      strongName.textContent = m.name;
      tdName.appendChild(strongName);
      tr.appendChild(tdName);

      const tdPath = document.createElement("td");
      const smallPath = document.createElement("small");
      smallPath.style.color = "var(--text-secondary)";
      smallPath.textContent = m.path;
      tdPath.appendChild(smallPath);
      tr.appendChild(tdPath);

      const tdActions = document.createElement("td");
      const actWrap = document.createElement("div");
      actWrap.style.display = "flex";
      actWrap.style.gap = "8px";
      actWrap.style.alignItems = "center";
      actWrap.style.flexWrap = "wrap";

      const btnMetrics = document.createElement("button");
      btnMetrics.className = "btn btn-sm btn-secondary";
      btnMetrics.textContent = "Lihat Metrik";
      btnMetrics.addEventListener("click", () => viewMetrics(m.name));
      actWrap.appendChild(btnMetrics);

      const selectFormat = document.createElement("select");
      selectFormat.className = "form-control";
      selectFormat.style.width = "auto";
      selectFormat.style.padding = "4px 8px";
      selectFormat.style.fontSize = "0.75rem";
      selectFormat.style.height = "auto";
      selectFormat.title = "Format bobot model saat dideploy ke Inferensi";
      [
        { value: "pt", label: "PyTorch (.pt)" },
        { value: "onnx", label: "ONNX (.onnx)" },
        { value: "engine", label: "TensorRT (.engine)" },
      ].forEach((optCfg) => {
        const opt = document.createElement("option");
        opt.value = optCfg.value;
        opt.textContent = optCfg.label;
        selectFormat.appendChild(opt);
      });
      actWrap.appendChild(selectFormat);

      const btnDeploy = document.createElement("button");
      btnDeploy.className = "btn btn-sm btn-primary";
      btnDeploy.textContent = "Deploy ke Inferensi";
      btnDeploy.addEventListener("click", () =>
        deployModel(m.path, m.name, selectFormat.value, btnDeploy),
      );
      actWrap.appendChild(btnDeploy);

      const btnDelete = document.createElement("button");
      btnDelete.className = "btn btn-sm btn-danger";
      btnDelete.style.display = "inline-flex";
      btnDelete.style.alignItems = "center";
      btnDelete.style.gap = "2px";
      btnDelete.innerHTML = '<span class="material-symbols-outlined" style="font-size: 0.9375rem;">delete</span>Hapus';
      btnDelete.addEventListener("click", () => deleteStagingModel(m.name));
      actWrap.appendChild(btnDelete);

      tdActions.appendChild(actWrap);
      tr.appendChild(tdActions);

      tbody.appendChild(tr);
    });
  } catch (err) {
    tbody.textContent = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 3;
    td.style.textAlign = "center";
    td.style.color = "var(--accent-danger)";
    td.textContent = "Gagal memuat list staging model";
    tr.appendChild(td);
    tbody.appendChild(tr);
  }
}

document
  .getElementById("btn-refresh-staging-models")
  ?.addEventListener("click", () => {
    loadStagingModels();
    showToast("Daftar model staging diperbarui.");
  });

window.deleteStagingModel = async function (modelName) {
  if (
    !confirm(
      `Apakah Anda yakin ingin menghapus model staging '${modelName}' beserta seluruh file bobot dan metriknya?`
    )
  ) {
    return;
  }

  try {
    const res = await apiFetch(`/models/staging/${encodeURIComponent(modelName)}`, {
      method: "DELETE",
    });
    showToast(res.message, res.success);
    if (res.success) {
      loadStagingModels();
    }
  } catch (err) {
    showToast("Gagal menghapus model: " + err.message, false);
  }
};

window.deployModel = async function (
  path,
  defaultName,
  exportFormat = "pt",
  btnEl = null,
) {
  const customName = prompt(
    "Masukkan nama untuk model ini saat di Inferensi:",
    defaultName,
  );
  if (!customName) return;

  if (btnEl) setBtnLoading(btnEl, true);
  if (exportFormat !== "pt") {
    showToast(
      `Mengekspor & men-deploy model ke format .${exportFormat} (harap tunggu)...`,
      true,
    );
  }
  try {
    const res = await apiFetch("/models/deploy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        path: path,
        name: customName,
        export_format: exportFormat,
      }),
    });
    showToast(res.message, res.success);
    if (res.success) {
      loadStagingModels();
    }
  } catch (err) {
    showToast("Gagal deploy model: " + err.message, false);
  } finally {
    if (btnEl) setBtnLoading(btnEl, false);
  }
};

let currentLoadedMetrics = null;

// Helper to generate dynamic chart explanations based on filename and training summary
function getChartGuide(filename, s) {
  const fn = filename.toLowerCase();

  if (fn.includes("results")) {
    let convergenceDesc = `Pelatihan selesai dalam ${s ? s.epochs : "beberapa"} epoch. `;
    if (s) {
      convergenceDesc += `Tren metrik akhir mencatat Akurasi mAP@50 sebesar ${s.map50}%, Precision ${s.precision}%, dan Recall ${s.recall}%. `;
      if (s.status === "OVERFITTING") {
        convergenceDesc += `Terjadi indikasi overfitting: Val Loss (${s.val_loss}) mulai memburuk dari titik terbaiknya atau mAP@50 menurun di epoch-epoch akhir.`;
      } else if (s.status === "UNDERFITTING") {
        convergenceDesc += `Kurva loss (${s.train_loss}) masih tinggi, menunjukkan iterasi latihan belum cukup konvergen.`;
      } else {
        convergenceDesc += `Penurunan Box/Cls/Dfl loss berlangsung stabil dan konvergen seimbang antara data latih (${s.train_loss}) dan validasi (${s.val_loss}).`;
      }
    } else {
      convergenceDesc +=
        "Grafik ini merefleksikan tren penurunan fungsi loss serta peningkatan performa metrik sepanjang epoch pelatihan.";
    }
    return {
      icon: "show_chart",
      title: `Kurva Konvergensi & Riwayat Pelatihan (${filename})`,
      desc: convergenceDesc,
    };
  }

  if (fn.includes("confusion_matrix_normalized")) {
    const accDesc = s
      ? `Matriks ternormalisasi (0.0 - 1.0) dengan rata-rata Recall ${s.recall}% dan Presisi ${s.precision}%. Diagonal utama menunjukkan rasio keberhasilan deteksi per kelas, dan nilai di luar diagonal mengukur tingkat kesalahan klasifikasi.`
      : "Menampilkan rasio persentase akurasi klasifikasi per kelas defek dalam rentang 0.00 s/d 1.00 untuk mengevaluasi akurasi bersyarat.";
    return {
      icon: "percent",
      title: `Matriks Konfusi Ternormalisasi (${filename})`,
      desc: accDesc,
    };
  }

  if (fn.includes("confusion_matrix")) {
    const cmDesc = s
      ? `Distribusi kuantitas sampel uji terhadap prediksi model. Dengan sensitivitas ${s.recall}%, diagonal utama memetakan jumlah objek True Positive per kategori cacat.`
      : "Diagonal utama merepresentasikan jumlah sampel yang terklasifikasi secara benar (True Positive). Elemen di luar diagonal merepresentasikan salah klasifikasi.";
    return {
      icon: "grid_on",
      title: `Matriks Konfusi Klasifikasi (${filename})`,
      desc: cmDesc,
    };
  }

  if (fn.includes("f1_curve") || fn.includes("boxf1_curve")) {
    const f1Desc = s
      ? `Rata-rata harmonik Precision (${s.precision}%) dan Recall (${s.recall}%). Puncak kurva menunjukkan confidence threshold ideal untuk meminimalkan false alarm sekaligus mencegah cacat lolos.`
      : "Merepresentasikan keseimbangan harmonik antara Precision dan Recall pada berbagai ambang batas konfidensi.";
    return {
      icon: "balance",
      title: `Kurva F1-Score (${filename})`,
      desc: f1Desc,
    };
  }

  if (fn.includes("pr_curve") || fn.includes("boxpr_curve")) {
    const prDesc = s
      ? `Area di bawah kurva (AUC) merepresentasikan mAP@50 sebesar ${s.map50}% (mAP@50-95: ${s.map50_95}%). Kurva yang mendekati sudut kanan atas menandakan trade-off Precision-Recall yang prima.`
      : "Mengilustrasikan trade-off antara presisi dan cakupan deteksi (recall). Area di bawah kurva (AUC) merefleksikan mAP.";
    return {
      icon: "ads_click",
      title: `Kurva Precision-Recall (${filename})`,
      desc: prDesc,
    };
  }

  if (fn.includes("p_curve") || fn.includes("boxp_curve")) {
    const pDesc = s
      ? `Tingkat presisi model saat ini ${s.precision}%. Kurva menunjukkan peningkatan kepastian prediksi positif seiring naiknya ambang batas konfidensi deteksi.`
      : "Menunjukkan nilai presisi (ketepatan deteksi positif) pada variasi ambang batas konfidensi.";
    return {
      icon: "verified_user",
      title: `Kurva Precision (${filename})`,
      desc: pDesc,
    };
  }

  if (fn.includes("r_curve") || fn.includes("boxr_curve")) {
    const rDesc = s
      ? `Tingkat cakupan sensitivitas tangkapan cacat sebesar ${s.recall}%. Kurva memperlihatkan seberapa baik cacat tetap terdeteksi pada berbagai level confidence threshold.`
      : "Menunjukkan sensitivitas deteksi defek terhadap variasi ambang batas konfidensi.";
    return {
      icon: "find_in_page",
      title: `Kurva Recall (${filename})`,
      desc: rDesc,
    };
  }

  if (fn.includes("labels")) {
    return {
      icon: "label",
      title: `Distribusi & Korelogram Label Dataset (${filename})`,
      desc: "Visualisasi sebaran spasial bounding box, rasio aspek objek, dan distribusi frekuensi kelas defek pada dataset yang digunakan dalam pelatihan ini.",
    };
  }

  return {
    icon: "analytics",
    title: `Grafik Metrik Evaluasi Model (${filename})`,
    desc: s
      ? `Grafik evaluasi model pada status performa ${s.status_title} (mAP@50: ${s.map50}%).`
      : "Grafik metrik kuantitatif untuk evaluasi performa model deteksi objek.",
  };
}

const REPORT_PRINT_CSS = `
@page {
  size: A4 portrait;
  margin: 12mm 15mm;
}
* {
  box-sizing: border-box;
  -webkit-print-color-adjust: exact !important;
  print-color-adjust: exact !important;
}
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
  color: #111827;
  background: #ffffff;
  margin: 0;
  padding: 0;
  font-size: 0.8125rem;
  line-height: 1.5;
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  border-bottom: 2px solid #1d4ed8;
  padding-bottom: 12px;
  margin-bottom: 18px;
}
.header-left h1 {
  font-size: 1.125rem;
  font-weight: 700;
  color: #1e3a5f;
  margin: 0 0 4px 0;
  letter-spacing: -0.3px;
}
.header-left p {
  font-size: 0.75rem;
  color: #4b5563;
  margin: 0;
}
.header-right {
  text-align: right;
  font-size: 0.6875rem;
  color: #6b7280;
}
.header-right strong {
  color: #111827;
}
.diag-box {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 4px solid #1d4ed8;
  border-radius: 6px;
  padding: 12px 14px;
  margin-bottom: 16px;
}
.diag-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 6px;
}
.diag-title {
  font-size: 0.8125rem;
  font-weight: 700;
  color: #1e293b;
}
.badge {
  display: inline-block;
  font-size: 0.6875rem;
  font-weight: 700;
  padding: 3px 8px;
  border-radius: 4px;
}
.diag-desc {
  font-size: 0.75rem;
  color: #334155;
  margin: 0;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 10px;
  margin-bottom: 20px;
}
.kpi-card {
  background: #ffffff;
  border: 1px solid #d1d5db;
  border-top: 3px solid #1d4ed8;
  border-radius: 6px;
  padding: 10px 12px;
}
.kpi-label {
  font-size: 0.625rem;
  font-weight: 700;
  color: #6b7280;
  text-transform: uppercase;
  margin-bottom: 4px;
}
.kpi-val {
  font-size: 1.25rem;
  font-weight: 700;
  color: #0f172a;
  line-height: 1.2;
  margin-bottom: 4px;
}
.kpi-sub {
  font-size: 0.625rem;
  color: #4b5563;
  line-height: 1.3;
}
.section-title {
  font-size: 0.875rem;
  font-weight: 700;
  color: #1e3a5f;
  border-bottom: 1px solid #e5e7eb;
  padding-bottom: 6px;
  margin: 20px 0 14px 0;
}
.chart-card {
  border: 1px solid #e5e7eb;
  border-radius: 6px;
  padding: 14px;
  margin-bottom: 20px;
  background: #ffffff;
  page-break-inside: avoid;
}
.chart-header {
  font-size: 0.8125rem;
  font-weight: 700;
  color: #1e293b;
  margin-bottom: 6px;
}
.chart-desc {
  font-size: 0.6875rem;
  color: #475569;
  background: #f1f5f9;
  border-left: 3px solid #3b82f6;
  padding: 6px 10px;
  border-radius: 4px;
  margin-bottom: 10px;
}
.chart-img-wrap {
  text-align: center;
}
.chart-img {
  max-width: 100%;
  max-height: 380px;
  height: auto;
  border-radius: 4px;
  border: 1px solid #cbd5e1;
  display: inline-block;
}
.footer {
  margin-top: 24px;
  padding-top: 8px;
  border-top: 1px solid #e5e7eb;
  display: flex;
  justify-content: space-between;
  font-size: 0.625rem;
  color: #9ca3af;
}
`;

function getStatusBadgeColors(status) {
  if (status === "OVERFITTING") return { bg: "#fee2e2", color: "#991b1b" };
  if (status === "UNDERFITTING") return { bg: "#fef3c7", color: "#92400e" };
  if (status === "RECOGNIZING") return { bg: "#e0f2fe", color: "#075985" };
  return { bg: "#dcfce7", color: "#166534" };
}

function buildReportChartsHtml(modelName, metrics, s) {
  return metrics
    .map((filename) => {
      const guide = getChartGuide(filename, s);
      const imgUrl = `/models/${encodeURIComponent(modelName)}/${encodeURIComponent(filename)}`;
      return `
        <div class="chart-card">
          <div class="chart-header">
            <strong>${escapeHTML(guide.title)}</strong>
          </div>
          <div class="chart-desc">${escapeHTML(guide.desc)}</div>
          <div class="chart-img-wrap">
            <img src="${imgUrl}" alt="${escapeHTML(filename)}" class="chart-img" />
          </div>
        </div>
      `;
    })
    .join("");
}

function printHtmlViaIframe(printHtml) {
  const iframe = document.createElement("iframe");
  iframe.style.position = "fixed";
  iframe.style.right = "0";
  iframe.style.bottom = "0";
  iframe.style.width = "0";
  iframe.style.height = "0";
  iframe.style.border = "0";
  document.body.appendChild(iframe);

  const doc = iframe.contentWindow.document;
  doc.open();
  doc.write(printHtml);
  doc.close();

  iframe.onload = () => {
    setTimeout(() => {
      try {
        iframe.contentWindow.focus();
        iframe.contentWindow.print();
      } catch (printErr) {
        console.error("Print failed:", printErr);
      } finally {
        setTimeout(() => {
          if (document.body.contains(iframe)) {
            document.body.removeChild(iframe);
          }
        }, 3000);
      }
    }, 500);
  };
}

function exportMetricsReportToPDF() {
  if (!currentLoadedMetrics || !currentLoadedMetrics.res || !currentLoadedMetrics.res.success) {
    showToast("Data metrik belum selesai dimuat.", false);
    return;
  }

  showToast("Menyiapkan dokumen laporan PDF...", true);

  const { modelName, res } = currentLoadedMetrics;
  const s = res.summary || {};
  const metrics = res.metrics || [];
  const nowStr = new Date().toLocaleString("id-ID", {
    dateStyle: "full",
    timeStyle: "medium",
  });

  const { bg: badgeBg, color: badgeColor } = getStatusBadgeColors(s.status);

  const chartsHtml = metrics.length > 0 ? buildReportChartsHtml(modelName, metrics, s) : "";

  const printHtml = `
    <!DOCTYPE html>
    <html lang="id">
    <head>
      <meta charset="utf-8">
      <title>Laporan Metrik Evaluasi - ${escapeHTML(modelName)}</title>
      <style>
      ${REPORT_PRINT_CSS}
      </style>
    </head>
    <body>
      <div class="header">
        <div class="header-left">
          <h1>LAPORAN EVALUASI & METRIK MODEL YOLO</h1>
          <p>Sistem Deteksi Defek Real-Time &bull; Model: <strong>${escapeHTML(modelName)}</strong></p>
        </div>
        <div class="header-right">
          <div>Tanggal Ekspor: <strong>${escapeHTML(nowStr)}</strong></div>
          <div>Status Model: <strong>${escapeHTML(s.status_title || "Evaluasi Model")}</strong></div>
        </div>
      </div>

      <div class="diag-box">
        <div class="diag-header">
          <span class="diag-title">Status Evaluasi & Diagnostik Model</span>
          <span class="badge" style="background:${badgeBg}; color:${badgeColor};">${escapeHTML(s.status_title || "")}</span>
        </div>
        <p class="diag-desc">${escapeHTML(s.status_desc || "Evaluasi model hasil training.")}</p>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card" style="border-top-color:#16a34a;">
          <div class="kpi-label">Akurasi (mAP@50)</div>
          <div class="kpi-val">${s.map50 !== undefined ? s.map50 + "%" : "-"}</div>
          <div class="kpi-sub">mAP@50-95: ${s.map50_95 !== undefined ? s.map50_95 + "%" : "-"}</div>
        </div>
        <div class="kpi-card" style="border-top-color:#0284c7;">
          <div class="kpi-label">Sensitivitas (Recall)</div>
          <div class="kpi-val">${s.recall !== undefined ? s.recall + "%" : "-"}</div>
          <div class="kpi-sub">Tingkat tangkapan cacat</div>
        </div>
        <div class="kpi-card" style="border-top-color:#7c3aed;">
          <div class="kpi-label">Presisi (Precision)</div>
          <div class="kpi-val">${s.precision !== undefined ? s.precision + "%" : "-"}</div>
          <div class="kpi-sub">Kepastian deteksi positif</div>
        </div>
        <div class="kpi-card" style="border-top-color:#d97706;">
          <div class="kpi-label">Loss (Train / Val)</div>
          <div class="kpi-val">${s.train_loss || "-"} / ${s.val_loss || "-"}</div>
          <div class="kpi-sub">Total Epoch: ${s.epochs || "-"}</div>
        </div>
      </div>

      ${chartsHtml ? `<div class="section-title">Galeri Grafik & Kurva Evaluasi</div>${chartsHtml}` : ""}

      <div class="footer">
        <span>DefectCheck System &bull; Laporan Resmi Evaluasi AI</span>
        <span>Dokumen ini digenerate secara otomatis untuk keperluan audit kualitas</span>
      </div>
    </body>
    </html>
  `;

  printHtmlViaIframe(printHtml);
}

window.viewMetrics = async function (modelName) {
  const modal = document.getElementById("metrics-modal");
  const container = document.getElementById("metrics-container");
  const title = document.getElementById("metrics-title");

  currentLoadedMetrics = null;

  if (metricsAbortController) {
    metricsAbortController.abort();
  }
  metricsAbortController = new AbortController();

  container.textContent = "";
  const loadingP = document.createElement("p");
  loadingP.style.textAlign = "center";
  loadingP.style.padding = "20px";
  loadingP.style.color = "var(--text-muted)";
  loadingP.textContent = "Memuat analisis & metrik model...";
  container.appendChild(loadingP);

  title.textContent = `Analisis & Metrik Model: ${modelName}`;
  openModalLayer(modal);

  try {
    const res = await apiFetch(
      `/models/${encodeURIComponent(modelName)}/metrics`,
      {
        signal: metricsAbortController.signal,
      },
    );
    if (res.success) {
      currentLoadedMetrics = { modelName, res };
      container.textContent = "";

      // 1. KPI Cards & Health Diagnosis Badge
      if (res.summary) {
        const s = res.summary;
        let badgeClass = "badge-success";
        let badgeIcon = "verified";
        if (s.status === "OVERFITTING") {
          badgeClass = "badge-danger";
          badgeIcon = "warning";
        } else if (s.status === "UNDERFITTING") {
          badgeClass = "badge-warning";
          badgeIcon = "hourglass_empty";
        } else if (s.status === "RECOGNIZING") {
          badgeClass = "badge-info";
          badgeIcon = "psychology";
        }

        const diagBox = document.createElement("div");
        diagBox.style.cssText =
          "background: var(--bg-card); border: 1px solid var(--border-normal); border-radius: 4px; padding: 18px 20px; margin-bottom: 16px; box-shadow: var(--shadow-card);";

        const diagHeader = document.createElement("div");
        diagHeader.style.cssText =
          "display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom: 10px;";

        const diagTitle = document.createElement("span");
        diagTitle.style.cssText =
          "font-size: 0.9375rem; font-weight: 700; color: var(--text-primary);";
        diagTitle.textContent = "Status Evaluasi & Diagnostik Model:";

        const diagBadge = document.createElement("span");
        diagBadge.className = `badge ${badgeClass}`;
        diagBadge.style.cssText =
          "font-size: 0.8125rem; padding: 6px 12px; display:flex; align-items:center; gap:4px;";

        const badgeIconEl = document.createElement("span");
        badgeIconEl.className = "material-symbols-outlined";
        badgeIconEl.style.fontSize = "1rem";
        badgeIconEl.textContent = badgeIcon;

        diagBadge.appendChild(badgeIconEl);
        diagBadge.appendChild(
          document.createTextNode(` ${s.status_title || ""}`),
        );

        diagHeader.appendChild(diagTitle);
        diagHeader.appendChild(diagBadge);

        const diagDesc = document.createElement("p");
        diagDesc.style.cssText =
          "font-size: 0.8125rem; color: var(--text-primary); line-height: 1.6; margin: 0;";
        diagDesc.textContent = s.status_desc || "";

        diagBox.appendChild(diagHeader);
        diagBox.appendChild(diagDesc);
        container.appendChild(diagBox);

        // Dynamic KPI Card Grid
        const kpiGrid = document.createElement("div");
        kpiGrid.style.cssText =
          "display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 20px;";

        const createKpiCard = (
          titleText,
          valText,
          evalBadge,
          evalDesc,
          accentColor,
        ) => {
          const card = document.createElement("div");
          card.style.cssText = `background: var(--bg-card); border: 1px solid var(--border-normal); border-top: 3px solid ${accentColor}; border-radius: 4px; padding: 16px; display: flex; flex-direction: column; justify-content: space-between; box-shadow: var(--shadow-card);`;

          const topEl = document.createElement("div");

          const tEl = document.createElement("div");
          tEl.style.cssText =
            "font-size: 0.6875rem; font-weight: 700; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px;";
          tEl.textContent = titleText;

          const vEl = document.createElement("div");
          vEl.style.cssText =
            "font-size: 1.625rem; font-weight: 700; color: var(--text-primary); line-height: 1.2; margin-bottom: 6px;";
          vEl.textContent = valText;

          topEl.appendChild(tEl);
          topEl.appendChild(vEl);

          const bottomEl = document.createElement("div");
          bottomEl.style.cssText =
            "margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border-subtle);";

          const tagEl = document.createElement("div");
          tagEl.style.cssText = `font-size: 0.6875rem; font-weight: 600; color: ${accentColor}; margin-bottom: 4px; display: flex; align-items: center; gap: 4px;`;
          tagEl.textContent = `• ${evalBadge}`;

          const descEl = document.createElement("div");
          descEl.style.cssText =
            "font-size: 0.75rem; color: var(--text-secondary); line-height: 1.45;";
          descEl.textContent = evalDesc;

          bottomEl.appendChild(tagEl);
          bottomEl.appendChild(descEl);

          card.appendChild(topEl);
          card.appendChild(bottomEl);
          return card;
        };

        // 1. Dynamic Akurasi (mAP@50)
        let mapStatus = "Sangat Optimal";
        let mapDesc = `Akurasi deteksi bounding box & klasifikasi cacat sangat presisi (${s.map50}%).`;
        let mapColor = "var(--accent-success)";
        if (s.map50 < 60) {
          mapStatus = "Rendah / Kurang";
          mapDesc = `Model belum optimal melokalisasi batas objek cacat (${s.map50}%).`;
          mapColor = "var(--accent-danger)";
        } else if (s.map50 < 80) {
          mapStatus = "Moderat (Perlu Data)";
          mapDesc = `Akurasi cukup (${s.map50}%), disarankan penambahan variasi data augmentasi.`;
          mapColor = "var(--accent-warning)";
        } else if (s.map50 < 90) {
          mapStatus = "Standar Industri Baik";
          mapDesc = `Memenuhi standar kelayakan deteksi cacat industri (ambang batas >=80%).`;
          mapColor = "var(--accent-primary)";
        }
        kpiGrid.appendChild(
          createKpiCard("Akurasi (mAP@50)", `${s.map50}%`, mapStatus, mapDesc, mapColor),
        );

        // 2. Dynamic Recall
        let recallStatus = "Sangat Tinggi";
        let recallDesc = `Hampir seluruh produk cacat berhasil terjaring tanpa terlewat (${s.recall}%).`;
        let recallColor = "var(--accent-success)";
        if (s.recall < 60) {
          recallStatus = "Kritis (Banyak Lolos)";
          recallDesc = `Sensitivitas rendah (${s.recall}%). Berisiko meloloskan produk cacat ke konsumen.`;
          recallColor = "var(--accent-danger)";
        } else if (s.recall < 80) {
          recallStatus = "Cukup (Ada Lolos)";
          recallDesc = `Sensitivitas moderat (${s.recall}%). Masih ada kemungkinan cacat halus luput.`;
          recallColor = "var(--accent-warning)";
        } else if (s.recall < 90) {
          recallStatus = "Baik & Stabil";
          recallDesc = `Tingkat tangkapan cacat stabil (${s.recall}%). False Negative sangat minim.`;
          recallColor = "var(--accent-primary)";
        }
        kpiGrid.appendChild(
          createKpiCard("Sensitivitas (Recall)", `${s.recall}%`, recallStatus, recallDesc, recallColor),
        );

        // 3. Dynamic Precision
        let precStatus = "Sangat Murni";
        let precDesc = `Tingkat alarm palsu / False Positive pada produk normal mendekati 0 (${s.precision}%).`;
        let precColor = "var(--accent-success)";
        if (s.precision < 60) {
          precStatus = "Rendah (Banyak False Alarm)";
          precDesc = `Presisi rendah (${s.precision}%). Produk normal kerap terdeteksi cacat.`;
          precColor = "var(--accent-danger)";
        } else if (s.precision < 80) {
          precStatus = "Moderat (Ada False Alarm)";
          precDesc = `Presisi cukup (${s.precision}%). Sesekali memicu alarm palsu pada area normal.`;
          precColor = "var(--accent-warning)";
        } else if (s.precision < 90) {
          precStatus = "Akurat & Terpercaya";
          precDesc = `Presisi stabil (${s.precision}%). Hasil deteksi cacat dapat diandalkan.`;
          precColor = "var(--accent-primary)";
        }
        kpiGrid.appendChild(
          createKpiCard("Presisi (Precision)", `${s.precision}%`, precStatus, precDesc, precColor),
        );

        // 4. Dynamic Loss & Convergence
        let lossStatus = "Konvergen Stabil";
        let lossDesc = `Pelatihan ${s.epochs} epoch konvergen optimal (Loss: ${s.train_loss} / ${s.val_loss}).`;
        let lossColor = "var(--accent-success)";
        if (s.status === "OVERFITTING") {
          lossStatus = "Indikasi Overfitting";
          lossDesc = `Val Loss (${s.val_loss}) naik dari titik terbaiknya atau mAP@50 menurun di epoch akhir (Train/Val: ${s.train_loss} / ${s.val_loss}).`;
          lossColor = "var(--accent-danger)";
        } else if (s.status === "UNDERFITTING" || s.train_loss > 3.0) {
          lossStatus = "Indikasi Underfitting";
          lossDesc = `Loss masih tinggi (${s.train_loss} / ${s.val_loss}). Model butuh tambahan epoch latihan.`;
          lossColor = "var(--accent-warning)";
        } else if (s.val_loss > s.train_loss * 1.25) {
          lossStatus = "Konvergen Moderat";
          lossDesc = `Selesai ${s.epochs} epoch dengan selisih loss wajar (${s.train_loss} / ${s.val_loss}).`;
          lossColor = "var(--accent-primary)";
        }
        kpiGrid.appendChild(
          createKpiCard("Loss (Train / Val)", `${s.train_loss} / ${s.val_loss}`, lossStatus, lossDesc, lossColor),
        );

        container.appendChild(kpiGrid);
      }

      // 2. Render PNG / JPG Gallery with Material Symbols Icons & Guides
      if (res.metrics && res.metrics.length > 0) {
        const galleryHeader = document.createElement("div");
        galleryHeader.style.cssText =
          "display:flex; align-items:center; gap:8px; margin-top:16px; margin-bottom:12px;";

        const gIcon = document.createElement("span");
        gIcon.className = "material-symbols-outlined";
        gIcon.style.cssText = "color:var(--accent-primary); font-size:1.375rem;";
        gIcon.textContent = "photo_library";

        const gTitle = document.createElement("h3");
        gTitle.style.cssText =
          "font-size:0.9375rem; font-weight:600; color:var(--text-primary); margin:0;";
        gTitle.textContent = "Galeri Grafik Metrik YOLO:";

        galleryHeader.appendChild(gIcon);
        galleryHeader.appendChild(gTitle);
        container.appendChild(galleryHeader);

        res.metrics.forEach((filename) => {
          const guide = getChartGuide(filename, res.summary);

          const card = document.createElement("div");
          card.style.cssText =
            "margin-bottom:24px; background: var(--bg-card); border-radius:10px; padding:20px; border:1px solid var(--border-normal); box-shadow: var(--shadow-card);";

          const header = document.createElement("div");
          header.style.cssText =
            "display:flex; align-items:center; gap:8px; margin-bottom:12px;";

          const hIcon = document.createElement("span");
          hIcon.className = "material-symbols-outlined";
          hIcon.style.cssText = "color:var(--accent-primary); font-size:1.25rem;";
          hIcon.textContent = guide.icon;

          const hTitle = document.createElement("h4");
          hTitle.style.cssText =
            "color:var(--text-primary); margin:0; font-size:0.875rem; font-weight:700;";
          hTitle.textContent = guide.title;

          header.appendChild(hIcon);
          header.appendChild(hTitle);
          card.appendChild(header);

          const guideBox = document.createElement("div");
          guideBox.style.cssText =
            "font-size:0.8125rem; color:var(--text-primary); line-height:1.6; margin-bottom:16px; background: rgba(29, 78, 216, 0.04); border: 1px solid rgba(29, 78, 216, 0.15); border-left: 4px solid var(--accent-primary); padding: 12px 16px; border-radius:6px; display:flex; align-items:flex-start; gap:10px;";

          const helpIcon = document.createElement("span");
          helpIcon.className = "material-symbols-outlined";
          helpIcon.style.cssText =
            "color:var(--accent-primary); font-size:1.125rem; margin-top:2px; flex-shrink:0;";
          helpIcon.textContent = "insights";

          const descEl = document.createElement("div");
          descEl.style.cssText = "color:var(--text-primary); font-weight: 400;";
          descEl.textContent = guide.desc;

          guideBox.appendChild(helpIcon);
          guideBox.appendChild(descEl);
          card.appendChild(guideBox);

          const img = document.createElement("img");
          img.src = `/models/${encodeURIComponent(modelName)}/${encodeURIComponent(filename)}`;
          img.style.cssText =
            "width:100%; border-radius:6px; border:1px solid var(--border-normal); background:#ffffff; display:block;";
          img.alt = filename;

          card.appendChild(img);
          container.appendChild(card);
        });
      } else if (!res.summary) {
        const emptyP = document.createElement("p");
        emptyP.style.cssText = "text-align:center; color:var(--text-muted);";
        emptyP.textContent =
          "Tidak ada gambar metrik atau data CSV yang ditemukan untuk model ini.";
        container.appendChild(emptyP);
      }
    } else {
      container.textContent = "";
      const p = document.createElement("p");
      p.style.textAlign = "center";
      p.style.color = "var(--accent-danger)";
      p.textContent = res.message || "Gagal memuat metrik.";
      container.appendChild(p);
    }
  } catch (err) {
    if (err.name === "AbortError") return;
    container.textContent = "";
    const p = document.createElement("p");
    p.style.textAlign = "center";
    p.style.color = "var(--accent-danger)";
    p.textContent = `Gagal memuat metrik: ${err.message}`;
    container.appendChild(p);
  }
};

document
  .getElementById("btn-export-metrics-pdf")
  ?.addEventListener("click", exportMetricsReportToPDF);

document
  .getElementById("metrics-modal-close")
  ?.addEventListener("click", () => {
    document.getElementById("metrics-modal").close();
  });

