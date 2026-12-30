const API_BASE = "/api/v1";

const state = {
  mode: "upload",
  selectedFile: null,
  sourceType: "upload",
  cameraStream: null,
  previewUrl: null,
};

const els = {
  statusPill: document.getElementById("system-status"),
  statusText: document.getElementById("status-text"),
  tabUpload: document.getElementById("tab-upload"),
  tabCamera: document.getElementById("tab-camera"),
  panelUpload: document.getElementById("panel-upload"),
  panelCamera: document.getElementById("panel-camera"),
  dropZone: document.getElementById("drop-zone"),
  fileInput: document.getElementById("file-input"),
  cameraVideo: document.getElementById("camera-video"),
  cameraCanvas: document.getElementById("camera-canvas"),
  cameraPlaceholder: document.getElementById("camera-placeholder"),
  btnStartCamera: document.getElementById("btn-start-camera"),
  btnCapture: document.getElementById("btn-capture"),
  btnStopCamera: document.getElementById("btn-stop-camera"),
  previewSection: document.getElementById("preview-section"),
  previewImg: document.getElementById("preview-img"),
  btnClearImage: document.getElementById("btn-clear-image"),
  inputError: document.getElementById("input-error"),
  btnPredict: document.getElementById("btn-predict"),
  predictBtnText: document.getElementById("predict-btn-text"),
  inferenceMeta: document.getElementById("inference-meta"),
  resultEmpty: document.getElementById("result-empty"),
  resultLoading: document.getElementById("result-loading"),
  resultContent: document.getElementById("result-content"),
  resultBanner: document.getElementById("result-banner"),
  resultBadge: document.getElementById("result-badge"),
  resultTitle: document.getElementById("result-title"),
  resultScientific: document.getElementById("result-scientific"),
  resultMessage: document.getElementById("result-message"),
  confidenceValue: document.getElementById("confidence-value"),
  confidenceBar: document.getElementById("confidence-bar"),
  thresholdNote: document.getElementById("threshold-note"),
  top3List: document.getElementById("top3-list"),
  vegetableInfo: document.getElementById("vegetable-info"),
  vegGroup: document.getElementById("veg-group"),
  vegFeatures: document.getElementById("veg-features"),
  vegNutrition: document.getElementById("veg-nutrition"),
  vegUses: document.getElementById("veg-uses"),
  historyEmpty: document.getElementById("history-empty"),
  historyGrid: document.getElementById("history-grid"),
  btnRefreshHistory: document.getElementById("btn-refresh-history"),
  vegCountBadge: document.getElementById("veg-count-badge"),
  vegetableCatalog: document.getElementById("vegetable-catalog"),
  activeModelBadge: document.getElementById("active-model-badge"),
  modelComparisonBox: document.getElementById("model-comparison-box"),
};

function showInputError(msg) {
  els.inputError.textContent = msg;
  els.inputError.classList.remove("hidden");
}

function clearInputError() {
  els.inputError.textContent = "";
  els.inputError.classList.add("hidden");
}

function setSelectedImage(fileOrBlob, filename, sourceType) {
  clearInputError();
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }
  const file =
    fileOrBlob instanceof File
      ? fileOrBlob
      : new File([fileOrBlob], filename, { type: "image/jpeg" });

  state.selectedFile = file;
  state.sourceType = sourceType;
  state.previewUrl = URL.createObjectURL(file);

  els.previewImg.src = state.previewUrl;
  els.previewSection.classList.remove("hidden");
  els.btnPredict.disabled = false;
}

function clearSelectedImage() {
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }
  state.selectedFile = null;
  els.fileInput.value = "";
  els.previewImg.src = "";
  els.previewSection.classList.add("hidden");
  els.btnPredict.disabled = true;
}

function switchMode(mode) {
  state.mode = mode;
  clearInputError();
  if (mode === "upload") {
    els.tabUpload.classList.add("active");
    els.tabCamera.classList.remove("active");
    els.panelUpload.classList.remove("hidden");
    els.panelCamera.classList.add("hidden");
    stopCamera();
  } else {
    els.tabCamera.classList.add("active");
    els.tabUpload.classList.remove("active");
    els.panelCamera.classList.remove("hidden");
    els.panelUpload.classList.add("hidden");
  }
}

async function startCamera() {
  clearInputError();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showInputError("Trình duyệt không hỗ trợ truy cập Camera WebRTC (hoặc cần chạy trên localhost/HTTPS).");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    state.cameraStream = stream;
    els.cameraVideo.srcObject = stream;
    els.cameraPlaceholder.classList.add("hidden");
    els.btnCapture.disabled = false;
    els.btnStopCamera.disabled = false;
    els.btnStartCamera.disabled = true;
  } catch (err) {
    showInputError(`Không thể mở Camera: ${err.message}`);
  }
}

function stopCamera() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((track) => track.stop());
    state.cameraStream = null;
  }
  els.cameraVideo.srcObject = null;
  els.cameraPlaceholder.classList.remove("hidden");
  els.btnCapture.disabled = true;
  els.btnStopCamera.disabled = true;
  els.btnStartCamera.disabled = false;
}

function captureFromCamera() {
  if (!state.cameraStream || !els.cameraVideo.videoWidth) {
    showInputError("Luồng camera chưa sẵn sàng để chụp.");
    return;
  }
  const canvas = els.cameraCanvas;
  canvas.width = els.cameraVideo.videoWidth;
  canvas.height = els.cameraVideo.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(els.cameraVideo, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(
    (blob) => {
      if (!blob) {
        showInputError("Không thể trích xuất ảnh từ camera.");
        return;
      }
      setSelectedImage(blob, `camera_${Date.now()}.jpg`, "camera");
    },
    "image/jpeg",
    0.92
  );
}

function renderPredictionResult(data) {
  els.resultEmpty.classList.add("hidden");
  els.resultLoading.classList.add("hidden");
  els.resultContent.classList.remove("hidden");

  els.inferenceMeta.textContent = `${data.model_name} • ${data.inference_time_ms.toFixed(1)} ms`;
  els.inferenceMeta.classList.remove("hidden");

  els.resultBanner.className = `result-banner ${data.is_confident ? "recognized" : "uncertain"}`;
  els.resultBadge.textContent = data.is_confident
    ? "Nhận diện thành công"
    : "Không đủ tự tin / Ngoài phạm vi";
  els.resultTitle.textContent = data.predicted_name_vi;
  els.resultScientific.textContent = data.vegetable?.scientific_name || "";
  els.resultMessage.textContent = data.message;

  const pct = (data.confidence * 100).toFixed(1);
  els.confidenceValue.textContent = `${pct}%`;
  els.confidenceBar.style.width = `${Math.min(100, Math.max(0, data.confidence * 100))}%`;
  els.confidenceBar.className = `progress-fill ${data.is_confident ? "" : "low"}`;
  els.thresholdNote.textContent = `Ngưỡng tin cậy áp dụng: ${(data.confidence_threshold * 100).toFixed(0)}%`;

  els.top3List.innerHTML = "";
  (data.top_predictions || []).forEach((item, idx) => {
    const itemPct = (item.confidence * 100).toFixed(1);
    const li = document.createElement("li");
    li.className = "top3-item";
    li.innerHTML = `
      <div class="top3-label-row">
        <span>#${idx + 1} ${item.name_vi}</span>
        <strong>${itemPct}%</strong>
      </div>
      <div class="top3-bar-track">
        <div class="top3-bar-fill" style="width: ${itemPct}%"></div>
      </div>
    `;
    els.top3List.appendChild(li);
  });

  if (data.is_confident && data.vegetable) {
    els.vegGroup.textContent = data.vegetable.vegetable_group || "Đang cập nhật";
    els.vegFeatures.textContent = data.vegetable.identifying_features;
    els.vegNutrition.textContent = data.vegetable.nutrition_info;
    els.vegUses.textContent = data.vegetable.common_uses;
    els.vegetableInfo.classList.remove("hidden");
  } else {
    els.vegetableInfo.classList.add("hidden");
  }
}

async function runPrediction() {
  if (!state.selectedFile) return;
  clearInputError();

  els.btnPredict.disabled = true;
  els.predictBtnText.textContent = "Đang nhận diện...";
  els.resultEmpty.classList.add("hidden");
  els.resultContent.classList.add("hidden");
  els.resultLoading.classList.remove("hidden");

  const formData = new FormData();
  formData.append("file", state.selectedFile);
  formData.append("source_type", state.sourceType);

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      body: formData,
    });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload.detail || "Không thể xử lý ảnh.");
    }
    renderPredictionResult(payload);
    await loadHistory();
  } catch (err) {
    els.resultLoading.classList.add("hidden");
    els.resultEmpty.classList.remove("hidden");
    showInputError(`Lỗi nhận diện: ${err.message}`);
  } finally {
    els.btnPredict.disabled = !state.selectedFile;
    els.predictBtnText.textContent = "Nhận diện loại rau";
  }
}

async function loadHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();
    if (data.model_loaded && data.database_connected) {
      els.statusPill.className = "status-pill status-ok";
      els.statusText.textContent = `Sẵn sàng • ${data.model_name} (${data.num_classes} lớp) • MySQL OK`;
    } else {
      els.statusPill.className = "status-pill status-error";
      els.statusText.textContent = `Model: ${data.model_loaded ? "OK" : "Chưa nạp"} | MySQL: ${data.database_connected ? "OK" : "Lỗi"}`;
    }
  } catch {
    els.statusPill.className = "status-pill status-error";
    els.statusText.textContent = "Không kết nối được Backend API";
  }
}

async function loadHistory() {
  try {
    const res = await fetch(`${API_BASE}/history?limit=12`);
    if (!res.ok) return;
    const items = await res.json();
    els.historyGrid.innerHTML = "";
    if (!items.length) {
      els.historyEmpty.classList.remove("hidden");
      return;
    }
    els.historyEmpty.classList.add("hidden");

    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "history-card";
      const pct = (item.confidence * 100).toFixed(1);
      const timeStr = new Date(item.created_at).toLocaleString("vi-VN");
      const sourceLabel = item.source_type === "camera" ? "Camera" : "Tải lên";
      card.innerHTML = `
        <img class="history-thumb" src="${item.image_url}" alt="${item.predicted_name_vi}" />
        <div class="history-body">
          <div class="history-title-row">
            <strong>${item.predicted_name_vi}</strong>
            <span class="meta-chip">${pct}%</span>
          </div>
          <div class="history-meta">${sourceLabel} • ${item.model_name}</div>
          <div class="history-meta">${timeStr}</div>
          <div class="history-actions">
            <button type="button" class="btn-link" data-delete-id="${item.id}">Xóa</button>
          </div>
        </div>
      `;
      els.historyGrid.appendChild(card);
    });
  } catch {
    // Bỏ qua lỗi tạm thời khi DB chưa sẵn sàng
  }
}

async function deleteHistory(id) {
  try {
    const res = await fetch(`${API_BASE}/history/${id}`, { method: "DELETE" });
    if (res.ok) {
      await loadHistory();
    }
  } catch {
    // ignore
  }
}

async function loadVegetables() {
  try {
    const res = await fetch(`${API_BASE}/vegetables`);
    if (!res.ok) return;
    const items = await res.json();
    els.vegCountBadge.textContent = `${items.length} loại`;
    els.vegetableCatalog.innerHTML = "";
    items.forEach((veg) => {
      const div = document.createElement("div");
      div.className = "catalog-item";
      div.innerHTML = `
        <strong>${veg.name_vi}</strong>
        <span>${veg.scientific_name || ""}</span>
      `;
      els.vegetableCatalog.appendChild(div);
    });
  } catch {
    // ignore
  }
}

async function loadModelComparison() {
  try {
    const res = await fetch(`${API_BASE}/model-info`);
    if (!res.ok) return;
    const data = await res.json();
    const activeName = data.inference_config?.model_name;
    if (activeName) {
      els.activeModelBadge.textContent = `Đang dùng: ${activeName}`;
    }

    const rows = data.comparison || [];
    if (!rows.length) {
      els.modelComparisonBox.innerHTML = `<p class="muted">Chưa có bảng so sánh mô hình.</p>`;
      return;
    }

    const tableRows = rows
      .map(
        (r) => `
        <tr>
          <td><strong>${r.model_name}</strong></td>
          <td>${(r.accuracy * 100).toFixed(2)}%</td>
          <td>${(r.precision_macro * 100).toFixed(2)}%</td>
          <td>${(r.recall_macro * 100).toFixed(2)}%</td>
          <td>${(r.f1_macro * 100).toFixed(2)}%</td>
          <td>${r.avg_inference_ms.toFixed(1)} ms</td>
          <td>${r.model_size_mb.toFixed(1)} MB</td>
        </tr>`
      )
      .join("");

    els.modelComparisonBox.innerHTML = `
      <table class="cmp-table">
        <thead>
          <tr>
            <th>Mô hình</th>
            <th>Accuracy</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1-Macro</th>
            <th>Tốc độ</th>
            <th>Kích thước</th>
          </tr>
        </thead>
        <tbody>${tableRows}</tbody>
      </table>
    `;
  } catch {
    els.modelComparisonBox.innerHTML = `<p class="muted">Không tải được thông tin so sánh mô hình.</p>`;
  }
}

// Event bindings
els.tabUpload.addEventListener("click", () => switchMode("upload"));
els.tabCamera.addEventListener("click", () => switchMode("camera"));

els.fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) {
    setSelectedImage(file, file.name, "upload");
  }
});

els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("dragover");
});

els.dropZone.addEventListener("dragleave", () => {
  els.dropZone.classList.remove("dragover");
});

els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) {
    setSelectedImage(file, file.name, "upload");
  }
});

els.btnStartCamera.addEventListener("click", startCamera);
els.btnStopCamera.addEventListener("click", stopCamera);
els.btnCapture.addEventListener("click", captureFromCamera);
els.btnClearImage.addEventListener("click", clearSelectedImage);
els.btnPredict.addEventListener("click", runPrediction);
els.btnRefreshHistory.addEventListener("click", loadHistory);

els.historyGrid.addEventListener("click", (e) => {
  const target = e.target.closest("[data-delete-id]");
  if (target) {
    deleteHistory(target.getAttribute("data-delete-id"));
  }
});

// Init
loadHealth();
loadHistory();
loadVegetables();
loadModelComparison();
