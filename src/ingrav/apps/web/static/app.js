"use strict";

const state = {
  cameras: [],
  selectedId: null,
  idsKey: "",
  streamCameraId: null,
  retryTimer: null,
  lastHealth: null,
  anprEnabled: false,
  plates: [],
  plateCursor: null,
  plateRequestId: 0,
  platesTimer: null,
  plateMessageTimer: null,
  plateStream: null,
  plateRecord: null,
};

const MIN_SIZE = 0.05;
const roi = {
  cameraId: null,
  version: 0,
  active: null,
  defaultRoi: null,
  frame: { width: null, height: null },
  draft: null,
  editing: false,
  busy: false,
  drag: null,
  messageTimer: null,
};

const $ = (id) => document.getElementById(id);
const CAMERA_STATES = ["connected", "connecting", "reconnecting", "down", "stopped"];

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

function cloneRoi(value) {
  return value ? JSON.parse(JSON.stringify(value)) : null;
}

function setText(id, value) {
  const node = $(id);
  if (node) node.textContent = value;
}

function setInputValue(id, value) {
  const node = $(id);
  if (node) node.value = value;
}

function cameraById(id) {
  return state.cameras.find((camera) => camera.id === id) || null;
}

function selectedCamera() {
  return cameraById(state.selectedId) || state.cameras[0] || null;
}

function formatApiError(payload, fallback) {
  const detail = payload && payload.detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((item) => {
      const location = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : "";
      return `${location ? `${location}: ` : ""}${item.msg || "invalid value"}`;
    });
    if (parts.length) return parts.join("; ");
  }
  if (typeof detail === "string") return detail;
  return fallback || "Request failed";
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  let payload = null;
  try {
    payload = await response.json();
  } catch (_error) {
    payload = null;
  }
  if (!response.ok) {
    throw new Error(formatApiError(payload, `${url} returned ${response.status}`));
  }
  return payload;
}

async function getJson(url) {
  return requestJson(url);
}

function applyState(node, value) {
  if (!node) return;
  node.classList.remove(...CAMERA_STATES);
  if (CAMERA_STATES.includes(value)) node.classList.add(value);
}

/* ---------------------------------------------------------------- tabs */

function renderTabs() {
  const tabs = $("camera-tabs");
  tabs.replaceChildren();
  for (const camera of state.cameras) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "camera-tab";
    button.dataset.cameraId = camera.id;
    button.textContent = camera.name;
    button.addEventListener("click", () => selectCamera(camera.id));
    tabs.appendChild(button);
  }
  updateTabSelection();
}

function updateTabSelection() {
  for (const button of $("camera-tabs").querySelectorAll(".camera-tab")) {
    button.classList.toggle("selected", button.dataset.cameraId === state.selectedId);
  }
}

function selectCamera(cameraId) {
  if (!cameraById(cameraId)) return;
  const changed = state.selectedId !== cameraId;
  if (changed && roi.editing) {
    roi.editing = false;
    roi.drag = null;
    roi.draft = cloneRoi(roi.active);
  }
  state.selectedId = cameraId;
  try {
    localStorage.setItem("industrialVision.camera", cameraId);
  } catch (_error) {
    /* localStorage can be blocked; selection still works for this page. */
  }
  updateTabSelection();
  updateCameraDetails();
  if (changed || state.streamCameraId !== cameraId) startStream();
  if (changed || roi.cameraId !== cameraId) loadRoi(cameraId);
}

/* -------------------------------------------------------------- stream */

function startStream() {
  const camera = selectedCamera();
  if (!camera) return;
  if (state.retryTimer) {
    clearTimeout(state.retryTimer);
    state.retryTimer = null;
  }
  state.streamCameraId = camera.id;
  const fallback = $("video-fallback");
  fallback.hidden = true;
  const image = $("stream");
  image.onload = () => {
    fallback.hidden = true;
    if (!roi.frame.width && image.naturalWidth) {
      roi.frame = { width: image.naturalWidth, height: image.naturalHeight };
      if (roi.editing) layoutCanvas();
    }
  };
  image.onerror = () => {
    if (state.selectedId !== camera.id) return;
    $("video-fallback-message").textContent =
      "The MJPEG stream is not reachable. Retrying in 3 seconds…";
    fallback.hidden = false;
    if (state.retryTimer) clearTimeout(state.retryTimer);
    state.retryTimer = setTimeout(() => {
      if (state.selectedId === camera.id) startStream();
    }, 3000);
  };
  const params = new URLSearchParams({ t: String(Date.now()) });
  if (roi.editing) params.set("overlay", "0");
  image.src = `${camera.stream_url}?${params.toString()}`;
}

/* ----------------------------------------------------------- camera UI */

function updateCameras(cameras) {
  state.cameras = cameras;
  if (!cameras.length) {
    $("camera-tabs").replaceChildren();
    setText("status-text", "no cameras");
    return;
  }

  const idsKey = cameras.map((camera) => camera.id).join("|");
  if (idsKey !== state.idsKey) {
    state.idsKey = idsKey;
    let stored = null;
    try {
      stored = localStorage.getItem("industrialVision.camera");
    } catch (_error) {
      stored = null;
    }
    const candidate =
      stored && cameras.some((camera) => camera.id === stored) ? stored : null;
    state.selectedId = candidate || cameras[0].id;
    renderTabs();
    startStream();
  } else {
    updateTabSelection();
  }

  if (!cameraById(state.selectedId)) {
    state.selectedId = cameras[0].id;
    updateTabSelection();
    startStream();
  }
  updateCameraDetails();
  syncFrameSizeFromCamera();
  if (roi.cameraId !== state.selectedId) {
    loadRoi(state.selectedId);
  }
  updateRoiMetrics();
}

function syncFrameSizeFromCamera() {
  const camera = selectedCamera();
  if (!camera || !camera.width || !camera.height) return;
  if (roi.cameraId !== camera.id) return;
  if (roi.frame.width === camera.width && roi.frame.height === camera.height) return;
  roi.frame = { width: camera.width, height: camera.height };
  if (roi.editing) layoutCanvas();
}

function updateCameraDetails() {
  const camera = selectedCamera();
  if (!camera) return;
  setText("source", camera.source);
  updateDetectionPanel(camera);
}

function updateDetectionPanel(camera) {
  const status = camera.detection ? camera.detection.status : "unknown";
  setText("detection-status", status || "unknown");
  $("detection-status").classList.toggle(
    "active",
    status === "running" || status === "loading",
  );
  setText("detection-note", camera.detection_note || "Waiting for detection.");

  const tracked = (camera.detection && camera.detection.detections) || [];
  setText("tracked-count", String(tracked.length));

  const list = $("detection-list");
  const empty = $("detection-empty");
  const detections = Array.isArray(tracked) ? tracked : [];
  if (!detections.length) {
    list.hidden = true;
    empty.hidden = false;
    setText("detection-empty-text", status === "error" ? "Detection failed." : "No live detections yet.");
    return;
  }
  list.hidden = false;
  empty.hidden = true;
  list.replaceChildren();
  for (const item of detections) {
    const li = document.createElement("li");
    li.className = "detection-item";
    const box = Array.isArray(item.box) ? item.box : [];
    li.innerHTML = `<span class="track">#${item.track_id ?? "?"}</span> <span class="cls">${item.class_name || "—"} · ${(item.conf ?? 0).toFixed(2)}</span>` +
      `<span class="meta">${box.length ? `x ${Number(box[0]).toFixed(0)}-${Number(box[2]).toFixed(0)} · y ${Number(box[1]).toFixed(0)}-${Number(box[3]).toFixed(0)}` : ""}</span>`;
    list.appendChild(li);
  }

  const monitor = camera.monitor;
  setInputValue("monitor-classes", Array.isArray(monitor && monitor.classes) ? monitor.classes.join(", ") : "");
  const conf = monitor && typeof monitor.conf === "number" ? monitor.conf : 0.1;
  setInputValue("monitor-conf", String(conf));
  setText("monitor-conf-value", String(conf.toFixed(2)));
}

function updateRoiMetrics() {
  const camera = selectedCamera();
  const imgsz = camera && camera.roi_imgsz ? String(camera.roi_imgsz) : "—";
  setText("roi-imgsz", imgsz);
}

function updateHealth(health) {
  state.lastHealth = health;
  const camera = selectedCamera();
  const cameraHealth = camera ? health.cameras[camera.id] : null;

  const stateValue = cameraHealth ? cameraHealth.state : "stopped";
  setText("status-text", stateValue);
  applyState($("status-pill"), stateValue);

  if (cameraHealth) {
    const frames = cameraHealth.frames_captured || 0;
    const age = cameraHealth.last_frame_age_s;
    let streamText = "waiting for frames";
    if (cameraHealth.connected && frames > 0) {
      streamText = age === null ? "receiving" : `frame age ${Math.round(age * 1000)} ms`;
    } else if (stateValue === "reconnecting") {
      streamText = "reconnecting";
    } else if (stateValue === "down") {
      streamText = "source down";
    }
    setText("stream-text", streamText);

    const resolution =
      cameraHealth.width && cameraHealth.height
        ? `${cameraHealth.width} × ${cameraHealth.height}`
        : "—";
    setText("resolution", resolution);
    setText("fps", cameraHealth.fps ? cameraHealth.fps.toFixed(1) : "—");
    setText("frame-age", age === null ? "—" : `${Math.round(age * 1000)} ms`);
    setText("reconnects", String(cameraHealth.reconnect_attempts));
    setText("dropped", String(cameraHealth.frames_dropped));

    const liveTag = $("live-tag");
    liveTag.textContent = cameraHealth.connected
      ? "LIVE"
      : stateValue === "reconnecting"
        ? "RECONNECTING"
        : "OFFLINE";
    liveTag.classList.toggle("offline", !cameraHealth.connected);

    $("frame-age").classList.toggle("warn", age !== null && age > 2);

    const error = $("last-error");
    if (cameraHealth.last_error) {
      error.textContent = cameraHealth.last_error;
      error.hidden = false;
    } else {
      error.hidden = true;
    }
    setText("corner-meta", `${camera.id} · ${stateValue}`);
  }

  setText("engine-version", health.version || "—");
  setText("uptime", formatDuration(health.uptime_s || 0));
  setText("last-update", new Date().toLocaleTimeString());
  setText("stage-badge", `Stage ${health.stage || "S3"}`);
  setText("engine-status", health.status || "unknown");
  $("engine-status").classList.toggle("active", health.status === "ok");
  updateAnprPanel(health.anpr);
}

/* ------------------------------------------------------------ ROI data */

async function loadRoi(cameraId) {
  if (!cameraId) return;
  try {
    const data = await requestJson(`/api/cameras/${encodeURIComponent(cameraId)}/roi`);
    if (state.selectedId !== cameraId) return;
    roi.cameraId = cameraId;
    roi.version = data.version;
    roi.active = data.roi;
    roi.defaultRoi = data.default_roi;
    if (data.frame && data.frame.width && data.frame.height) {
      roi.frame = data.frame;
    }
    roi.draft = cloneRoi(data.roi);
    roi.editing = false;
    roi.drag = null;
    renderRoi();
    updateRoiMetrics();
  } catch (error) {
    showRoiMessage(String(error.message || error), "error");
  }
}

function currentRoiView() {
  return roi.editing && roi.draft ? roi.draft : roi.active;
}

function showRoiMessage(text, kind) {
  const node = $("roi-message");
  if (roi.messageTimer) {
    clearTimeout(roi.messageTimer);
    roi.messageTimer = null;
  }
  if (!text) {
    node.hidden = true;
    node.textContent = "";
    node.classList.remove("error", "success");
    return;
  }
  node.textContent = text;
  node.hidden = false;
  node.classList.toggle("error", kind === "error");
  node.classList.toggle("success", kind === "success");
  roi.messageTimer = setTimeout(
    () => {
      node.hidden = true;
    },
    kind === "error" ? 8000 : 4000,
  );
}

function renderRoi() {
  const view = currentRoiView();
  const hasRoi = Boolean(view);

  setText("roi-version", roi.version ? `v${roi.version}` : "v—");
  setText(
    "roi-saved",
    roi.active ? (roi.active.enabled ? "armed" : "disarmed") : "—",
  );

  const disabled = !roi.editing || roi.busy;
  for (const id of [
    "roi-input-x",
    "roi-input-y",
    "roi-input-w",
    "roi-input-h",
    "roi-input-pad",
    "roi-input-enter-box",
    "roi-input-enter-zone",
    "roi-input-exit-box",
    "roi-input-exit-zone",
  ]) {
    $(id).disabled = disabled;
  }

  $("roi-edit").hidden = roi.editing;
  $("roi-save").hidden = !roi.editing;
  $("roi-cancel").hidden = !roi.editing;
  $("roi-edit").disabled = !hasRoi || roi.busy;
  $("roi-save").disabled = roi.busy || !hasRoi;
  $("roi-cancel").disabled = roi.busy;
  $("roi-reset").disabled = roi.busy || !hasRoi;
  $("roi-arm").disabled = roi.busy || roi.editing || !hasRoi;
  $("roi-arm").textContent = view && view.enabled ? "Disarm" : "Arm";
  $("roi-hint").textContent = roi.editing
    ? "Drag inside the zone to move it, drag a handle to resize, or drag outside to draw a new zone."
    : "Edit the zone on the live view. Saving creates a new persisted version; Reset restores the configured default.";
  $("video-shell").classList.toggle("editing", roi.editing);

  if (view) {
    syncRoiInputs(view);
    updateRoiDiagram(view);
  }
  layoutCanvas();
}

function syncRoiInputs(view) {
  setInputValue("roi-input-x", (view.x * 100).toFixed(1));
  setInputValue("roi-input-y", (view.y * 100).toFixed(1));
  setInputValue("roi-input-w", (view.w * 100).toFixed(1));
  setInputValue("roi-input-h", (view.h * 100).toFixed(1));
  $("roi-input-pad").value = String(Math.round(view.pad_pct * 100));
  setText("roi-pad-value", `${Math.round(view.pad_pct * 100)}%`);
  setInputValue("roi-input-enter-box", (view.enter_box_overlap * 100).toFixed(0));
  setInputValue("roi-input-enter-zone", (view.enter_zone_cover * 100).toFixed(0));
  setInputValue("roi-input-exit-box", (view.exit_box_overlap * 100).toFixed(0));
  setInputValue("roi-input-exit-zone", (view.exit_zone_cover * 100).toFixed(0));
}

function updateRoiDiagram(view) {
  if (!view) return;
  const pct = (value) => `${(value * 100).toFixed(2)}%`;
  const rect = $("roi-rect");
  rect.style.left = pct(view.x);
  rect.style.top = pct(view.y);
  rect.style.width = pct(view.w);
  rect.style.height = pct(view.h);
}

/* ------------------------------------------------------ canvas editing */

function imageDisplayRect() {
  const shell = $("video-shell");
  const shellWidth = shell.clientWidth;
  const shellHeight = shell.clientHeight;
  const image = $("stream");
  const frameWidth = Number(roi.frame.width) || image.naturalWidth || 16;
  const frameHeight = Number(roi.frame.height) || image.naturalHeight || 9;
  if (!shellWidth || !shellHeight || !frameWidth || !frameHeight) return null;
  const scale = Math.min(shellWidth / frameWidth, shellHeight / frameHeight);
  const width = frameWidth * scale;
  const height = frameHeight * scale;
  return {
    left: (shellWidth - width) / 2,
    top: (shellHeight - height) / 2,
    width,
    height,
  };
}

function layoutCanvas() {
  const canvas = $("roi-canvas");
  if (!roi.editing) {
    canvas.hidden = true;
    return;
  }
  const rect = imageDisplayRect();
  if (!rect) {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;
  canvas.style.left = `${rect.left}px`;
  canvas.style.top = `${rect.top}px`;
  canvas.style.width = `${rect.width}px`;
  canvas.style.height = `${rect.height}px`;
  const dpr = window.devicePixelRatio || 1;
  const pixelWidth = Math.max(1, Math.round(rect.width * dpr));
  const pixelHeight = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  drawCanvas();
}

function handlePoints(rect) {
  return [
    { id: "nw", x: rect.x, y: rect.y },
    { id: "n", x: rect.x + rect.w / 2, y: rect.y },
    { id: "ne", x: rect.x + rect.w, y: rect.y },
    { id: "e", x: rect.x + rect.w, y: rect.y + rect.h / 2 },
    { id: "se", x: rect.x + rect.w, y: rect.y + rect.h },
    { id: "s", x: rect.x + rect.w / 2, y: rect.y + rect.h },
    { id: "sw", x: rect.x, y: rect.y + rect.h },
    { id: "w", x: rect.x, y: rect.y + rect.h / 2 },
  ];
}

function drawCanvas() {
  const canvas = $("roi-canvas");
  if (canvas.hidden || !roi.draft) return;
  const context = canvas.getContext("2d");
  if (!context) return;
  const dpr = window.devicePixelRatio || 1;
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  context.clearRect(0, 0, width, height);
  if (!width || !height) return;

  const draft = roi.draft;
  const x = draft.x * width;
  const y = draft.y * height;
  const w = draft.w * width;
  const h = draft.h * height;

  context.fillStyle = "rgba(4, 8, 12, 0.50)";
  context.fillRect(0, 0, width, y);
  context.fillRect(0, y + h, width, height - y - h);
  context.fillRect(0, y, x, h);
  context.fillRect(x + w, y, width - x - w, h);

  const padX = clamp(draft.pad_pct * draft.w, 0, 1);
  const padY = clamp(draft.pad_pct * draft.h, 0, 1);
  const cropX0 = clamp(draft.x - padX, 0, 1);
  const cropY0 = clamp(draft.y - padY, 0, 1);
  const cropX1 = clamp(draft.x + draft.w + padX, 0, 1);
  const cropY1 = clamp(draft.y + draft.h + padY, 0, 1);
  context.save();
  context.setLineDash([7, 5]);
  context.strokeStyle = "rgba(0, 170, 255, 0.95)";
  context.lineWidth = 1.5;
  context.strokeRect(
    cropX0 * width,
    cropY0 * height,
    (cropX1 - cropX0) * width,
    (cropY1 - cropY0) * height,
  );
  context.restore();

  context.fillStyle = "rgba(53, 211, 154, 0.16)";
  context.fillRect(x, y, w, h);
  context.strokeStyle = "#35d39a";
  context.lineWidth = 2;
  context.strokeRect(x, y, w, h);

  const label =
    `${(draft.x * 100).toFixed(1)}, ${(draft.y * 100).toFixed(1)} · ` +
    `${(draft.w * 100).toFixed(1)} × ${(draft.h * 100).toFixed(1)} %`;
  context.font = "11px SFMono-Regular, Consolas, monospace";
  const textWidth = context.measureText(label).width;
  context.fillStyle = "rgba(5, 8, 12, 0.78)";
  context.fillRect(x + 4, y + 4, textWidth + 10, 18);
  context.fillStyle = "#d7f7ea";
  context.fillText(label, x + 9, y + 17);

  for (const point of handlePoints({ x, y, w, h })) {
    context.fillStyle = "#eafff7";
    context.strokeStyle = "#0b0e13";
    context.lineWidth = 1.5;
    context.fillRect(point.x - 4, point.y - 4, 8, 8);
    context.strokeRect(point.x - 4, point.y - 4, 8, 8);
  }
}

function canvasPoint(event) {
  const canvas = $("roi-canvas");
  const rect = canvas.getBoundingClientRect();
  const px = event.clientX - rect.left;
  const py = event.clientY - rect.top;
  return {
    px,
    py,
    nx: clamp(px / Math.max(1, rect.width), 0, 1),
    ny: clamp(py / Math.max(1, rect.height), 0, 1),
  };
}

function hitTest(point) {
  if (!roi.draft) return null;
  const canvas = $("roi-canvas");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const rect = {
    x: roi.draft.x * width,
    y: roi.draft.y * height,
    w: roi.draft.w * width,
    h: roi.draft.h * height,
  };
  const tolerance = 11;
  for (const handle of handlePoints(rect)) {
    if (
      Math.abs(point.px - handle.x) <= tolerance &&
      Math.abs(point.py - handle.y) <= tolerance
    ) {
      return { mode: "resize", handle: handle.id };
    }
  }
  const inside =
    point.nx >= roi.draft.x &&
    point.nx <= roi.draft.x + roi.draft.w &&
    point.ny >= roi.draft.y &&
    point.ny <= roi.draft.y + roi.draft.h;
  return inside ? { mode: "move", handle: null } : { mode: "draw", handle: null };
}

function rectFromCorners(ax, ay, bx, by) {
  let x0 = clamp(Math.min(ax, bx), 0, 1);
  let x1 = clamp(Math.max(ax, bx), 0, 1);
  let y0 = clamp(Math.min(ay, by), 0, 1);
  let y1 = clamp(Math.max(ay, by), 0, 1);
  if (x1 - x0 < MIN_SIZE) {
    if (x0 + MIN_SIZE <= 1) x1 = x0 + MIN_SIZE;
    else x0 = Math.max(0, x1 - MIN_SIZE);
  }
  if (y1 - y0 < MIN_SIZE) {
    if (y0 + MIN_SIZE <= 1) y1 = y0 + MIN_SIZE;
    else y0 = Math.max(0, y1 - MIN_SIZE);
  }
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

function setDraftRect(rect) {
  if (!roi.draft) return;
  roi.draft = {
    ...roi.draft,
    x: rect.x,
    y: rect.y,
    w: rect.w,
    h: rect.h,
  };
  applyDraft();
}

function applyDraft() {
  if (!roi.draft) return;
  syncRoiInputs(roi.draft);
  updateRoiDiagram(roi.draft);
  drawCanvas();
}

function resizeCursor(handle) {
  if (handle === "n" || handle === "s") return "ns-resize";
  if (handle === "e" || handle === "w") return "ew-resize";
  if (handle === "nw" || handle === "se") return "nwse-resize";
  return "nesw-resize";
}

function updateCanvasCursor(point) {
  const canvas = $("roi-canvas");
  if (!roi.editing || roi.busy || !roi.draft || !point) {
    canvas.style.cursor = "crosshair";
    return;
  }
  const hit = hitTest(point);
  if (hit.mode === "move") {
    canvas.style.cursor = "move";
  } else if (hit.mode === "resize") {
    canvas.style.cursor = resizeCursor(hit.handle);
  } else {
    canvas.style.cursor = "crosshair";
  }
}

function onCanvasPointerDown(event) {
  if (!roi.editing || roi.busy || !roi.draft) return;
  event.preventDefault();
  const point = canvasPoint(event);
  const hit = hitTest(point);
  if (hit.mode === "draw") {
    const rect = rectFromCorners(point.nx, point.ny, point.nx, point.ny);
    setDraftRect(rect);
  }
  roi.drag = {
    mode: hit.mode,
    handle: hit.handle,
    start: cloneRoi(roi.draft),
    anchorX: point.nx,
    anchorY: point.ny,
  };
  const canvas = $("roi-canvas");
  canvas.setPointerCapture(event.pointerId);
  updateCanvasCursor(point);
}

function onCanvasPointerMove(event) {
  if (!roi.editing || !roi.draft) return;
  const point = canvasPoint(event);
  if (!roi.drag) {
    updateCanvasCursor(point);
    return;
  }
  event.preventDefault();
  const drag = roi.drag;
  if (drag.mode === "draw") {
    setDraftRect(rectFromCorners(drag.anchorX, drag.anchorY, point.nx, point.ny));
    return;
  }
  if (drag.mode === "move") {
    const dx = point.nx - drag.anchorX;
    const dy = point.ny - drag.anchorY;
    setDraftRect({
      x: clamp(drag.start.x + dx, 0, 1 - drag.start.w),
      y: clamp(drag.start.y + dy, 0, 1 - drag.start.h),
      w: drag.start.w,
      h: drag.start.h,
    });
    return;
  }

  let left = drag.start.x;
  let right = drag.start.x + drag.start.w;
  let top = drag.start.y;
  let bottom = drag.start.y + drag.start.h;
  if (drag.handle.includes("w")) left = clamp(point.nx, 0, right - MIN_SIZE);
  if (drag.handle.includes("e")) right = clamp(point.nx, left + MIN_SIZE, 1);
  if (drag.handle.includes("n")) top = clamp(point.ny, 0, bottom - MIN_SIZE);
  if (drag.handle.includes("s")) bottom = clamp(point.ny, top + MIN_SIZE, 1);
  setDraftRect({ x: left, y: top, w: right - left, h: bottom - top });
}

function onCanvasPointerUp(event) {
  if (!roi.drag) return;
  roi.drag = null;
  const canvas = $("roi-canvas");
  if (canvas.hasPointerCapture(event.pointerId)) {
    canvas.releasePointerCapture(event.pointerId);
  }
  updateCanvasCursor(canvasPoint(event));
}

/* --------------------------------------------------------- ROI actions */

function onGeometryInput() {
  if (!roi.editing || !roi.draft) return;
  let x = Number($("roi-input-x").value) / 100;
  let y = Number($("roi-input-y").value) / 100;
  let w = Number($("roi-input-w").value) / 100;
  let h = Number($("roi-input-h").value) / 100;
  if (![x, y, w, h].every(Number.isFinite)) return;
  w = clamp(w, MIN_SIZE, 1);
  h = clamp(h, MIN_SIZE, 1);
  x = clamp(x, 0, 1 - w);
  y = clamp(y, 0, 1 - h);
  setDraftRect({ x, y, w, h });
}

function onPadInput() {
  if (!roi.editing || !roi.draft) return;
  const pad = clamp(Number($("roi-input-pad").value) / 100, 0, 0.5);
  roi.draft = { ...roi.draft, pad_pct: pad };
  setText("roi-pad-value", `${Math.round(pad * 100)}%`);
  drawCanvas();
}

function onThresholdInput() {
  if (!roi.editing || !roi.draft) return;
  const enterBox = clamp(Number($("roi-input-enter-box").value) / 100, 0, 1);
  const enterZone = clamp(Number($("roi-input-enter-zone").value) / 100, 0, 1);
  let exitBox = clamp(Number($("roi-input-exit-box").value) / 100, 0, 1);
  let exitZone = clamp(Number($("roi-input-exit-zone").value) / 100, 0, 1);
  if (![enterBox, enterZone, exitBox, exitZone].every(Number.isFinite)) return;
  exitBox = Math.min(exitBox, enterBox);
  exitZone = Math.min(exitZone, enterZone);
  roi.draft = {
    ...roi.draft,
    enter_box_overlap: enterBox,
    enter_zone_cover: enterZone,
    exit_box_overlap: exitBox,
    exit_zone_cover: exitZone,
  };
  syncRoiInputs(roi.draft);
}

function enterRoiEdit() {
  if (!roi.active || roi.busy) return;
  if (roi.cameraId !== state.selectedId) {
    loadRoi(state.selectedId);
    return;
  }
  roi.draft = cloneRoi(roi.active);
  roi.editing = true;
  showRoiMessage("", null);
  startStream();
  renderRoi();
}

function cancelRoiEdit(notify) {
  roi.editing = false;
  roi.drag = null;
  roi.draft = cloneRoi(roi.active);
  startStream();
  renderRoi();
  if (notify) showRoiMessage("Changes discarded.", null);
}

function applyRoiResponse(payload, action) {
  roi.version = payload.version;
  roi.active = payload.roi;
  if (payload.default_roi) roi.defaultRoi = payload.default_roi;
  if (payload.frame) roi.frame = payload.frame;
  roi.draft = cloneRoi(payload.roi);
  roi.editing = false;
  roi.drag = null;
  startStream();
  renderRoi();
  updateRoiMetrics();
  refresh();
  showRoiMessage(`${action} as version ${payload.version}.`, "success");
}

async function saveRoi() {
  if (!roi.draft || roi.busy || !roi.cameraId) return;
  roi.busy = true;
  renderRoi();
  try {
    const payload = await requestJson(
      `/api/cameras/${encodeURIComponent(roi.cameraId)}/roi`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(roi.draft),
      },
    );
    applyRoiResponse(payload, "Saved");
  } catch (error) {
    showRoiMessage(String(error.message || error), "error");
  } finally {
    roi.busy = false;
    renderRoi();
  }
}

async function resetRoi() {
  if (roi.busy || !roi.cameraId) return;
  roi.busy = true;
  renderRoi();
  try {
    const payload = await requestJson(
      `/api/cameras/${encodeURIComponent(roi.cameraId)}/roi/reset`,
      { method: "POST" },
    );
    applyRoiResponse(payload, "Reset");
  } catch (error) {
    showRoiMessage(String(error.message || error), "error");
  } finally {
    roi.busy = false;
    renderRoi();
  }
}

async function toggleArm() {
  if (roi.busy || !roi.cameraId || roi.editing) return;
  const target = !(roi.active && roi.active.enabled);
  roi.busy = true;
  renderRoi();
  try {
    const payload = await requestJson(
      `/api/cameras/${encodeURIComponent(roi.cameraId)}/${target ? "arm" : "disarm"}`,
      { method: "POST" },
    );
    roi.version = payload.version;
    roi.active = payload.roi;
    roi.draft = cloneRoi(payload.roi);
    renderRoi();
    refresh();
    showRoiMessage(
      `Detection ${target ? "armed" : "disarmed"} (version ${payload.version}).`,
      "success",
    );
  } catch (error) {
    showRoiMessage(String(error.message || error), "error");
  } finally {
    roi.busy = false;
    renderRoi();
  }
}

/* -------------------------------------------------------- monitoring */

async function saveMonitoring() {
  const camera = selectedCamera();
  if (!camera || !camera.id) return;
  const classesText = $("monitor-classes").value;
  const classes = classesText
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean);
  const conf = Number($("monitor-conf").value);
  const safeConf = Number.isFinite(conf) ? Math.min(1, Math.max(0, conf)) : 0.1;
  if (classes.length === 0) {
    $("monitor-classes").classList.add("error");
    return;
  }
  try {
    await requestJson(`/api/cameras/${encodeURIComponent(camera.id)}/monitor`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ classes, conf: safeConf }),
    });
    showRoiMessage(`Monitoring set to ${classes.join(", ")}.`, "success");
    await refresh();
  } catch (error) {
    showRoiMessage(String(error.message || error), "error");
  } finally {
    $("monitor-classes").classList.remove("error");
  }
}

$("monitor-save").addEventListener("click", saveMonitoring);
$("monitor-classes").addEventListener("input", (event) => {
  event.currentTarget.classList.toggle("error", !event.currentTarget.value.trim());
});

/* -------------------------------------------------------------- plates */

function setPlateMessage(text, kind) {
  const node = $("plates-message");
  if (!node) return;
  if (state.plateMessageTimer) {
    clearTimeout(state.plateMessageTimer);
    state.plateMessageTimer = null;
  }
  if (!text) {
    node.hidden = true;
    node.textContent = "";
    node.classList.remove("error", "success");
    return;
  }
  node.textContent = text;
  node.hidden = false;
  node.classList.toggle("error", kind === "error");
  node.classList.toggle("success", kind === "success");
  if (kind !== "error") {
    state.plateMessageTimer = setTimeout(() => {
      node.hidden = true;
    }, 5000);
  }
}

function updateAnprPanel(anpr) {
  const enabled = Boolean(anpr && anpr.enabled);
  if (enabled === state.anprEnabled) return;
  state.anprEnabled = enabled;
  $("plates-panel").hidden = !enabled;
  if (!enabled) {
    stopPlateStream();
    state.plates = [];
    state.plateCursor = null;
    return;
  }
  loadPlates(true);
  startPlateStream();
}

function formatDateTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleString([], {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function plateFilterParams() {
  const params = new URLSearchParams({ limit: "50" });
  const query = $("plates-search").value.trim();
  if (query) params.set("q", query);
  const status = $("plates-status").value;
  if (status) params.set("status", status);
  const from = $("plates-from").value;
  if (from) params.set("from", new Date(`${from}T00:00:00`).toISOString());
  const to = $("plates-to").value;
  if (to) params.set("to", new Date(`${to}T23:59:59.999`).toISOString());
  return params;
}

async function loadPlates(reset) {
  if (!state.anprEnabled) return;
  const params = plateFilterParams();
  if (!reset) {
    if (!state.plateCursor) return;
    params.set("before", String(state.plateCursor));
  }
  const requestId = ++state.plateRequestId;
  try {
    const payload = await requestJson(`/api/plates?${params.toString()}`);
    if (requestId !== state.plateRequestId) return;
    const items = Array.isArray(payload.items) ? payload.items : [];
    state.plates = reset ? items : state.plates.concat(items);
    state.plateCursor = payload.next_before_plate_id ?? null;
    setPlateMessage("", null);
    renderPlates();
  } catch (error) {
    if (requestId !== state.plateRequestId) return;
    setPlateMessage(String(error.message || error), "error");
  }
}

function cropThumb(url, label) {
  if (!url) {
    const empty = document.createElement("span");
    empty.className = "thumb-empty";
    empty.textContent = "—";
    return empty;
  }
  const image = document.createElement("img");
  image.className = "plate-thumb";
  image.src = `${url}?t=${Date.now()}`;
  image.alt = label;
  image.loading = "lazy";
  return image;
}

function plateRow(record) {
  const row = document.createElement("tr");
  row.className = `plate-row status-${record.status || "unknown"}`;
  row.tabIndex = 0;
  row.title = "Open plate detail";
  row.addEventListener("click", () => openPlateDialog(record.plate_id));
  row.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openPlateDialog(record.plate_id);
    }
  });

  const seen = document.createElement("td");
  seen.className = "plate-seen";
  seen.textContent = formatDateTime(record.last_seen);
  row.appendChild(seen);

  const text = document.createElement("td");
  text.className = "plate-text";
  text.textContent = record.text_final || "unreadable";
  if (record.possible_duplicate_of) {
    const flag = document.createElement("span");
    flag.className = "dup-flag";
    flag.textContent = `≈ #${record.possible_duplicate_of}`;
    flag.title = "Possible duplicate; review before merging";
    text.appendChild(flag);
  }
  row.appendChild(text);

  const statusCell = document.createElement("td");
  const badge = document.createElement("span");
  badge.className = `plate-badge status-${record.status || "unknown"}`;
  badge.textContent = record.status || "unknown";
  statusCell.appendChild(badge);
  row.appendChild(statusCell);

  const confidence = document.createElement("td");
  confidence.className = "plate-confidence";
  confidence.textContent =
    typeof record.confidence === "number" ? `${Math.round(record.confidence * 100)}%` : "—";
  row.appendChild(confidence);

  const vehicleClass = document.createElement("td");
  vehicleClass.textContent = record.vehicle_class || "—";
  row.appendChild(vehicleClass);

  const sightings = document.createElement("td");
  sightings.className = "plate-sightings";
  sightings.textContent = String(record.sightings ?? 1);
  row.appendChild(sightings);

  const crops = document.createElement("td");
  crops.className = "plate-crops";
  crops.appendChild(cropThumb(record.plate_crop_url, "Plate crop"));
  crops.appendChild(cropThumb(record.vehicle_crop_url, "Vehicle crop"));
  row.appendChild(crops);

  return row;
}

function renderPlates() {
  const body = $("plates-body");
  body.replaceChildren();
  for (const record of state.plates) {
    body.appendChild(plateRow(record));
  }
  const more = state.plateCursor ? "+" : "";
  setText("plates-count", `${state.plates.length}${more} row${state.plates.length === 1 ? "" : "s"}`);
  $("plates-empty").hidden = state.plates.length > 0;
  const tableWrap = body.closest(".plate-table-wrap");
  if (tableWrap) tableWrap.hidden = state.plates.length === 0;
  $("plates-more").hidden = !state.plateCursor;
}

function setEvidenceImage(id, url) {
  const image = $(id);
  if (!image) return;
  if (url) {
    image.src = `${url}?t=${Date.now()}`;
    image.hidden = false;
  } else {
    image.removeAttribute("src");
    image.hidden = true;
  }
}

async function openPlateDialog(plateId) {
  try {
    const record = await requestJson(`/api/plates/${plateId}`);
    state.plateRecord = record;
    setText("plate-dialog-title", `Plate #${record.plate_id}`);
    setText("plate-dialog-status", record.status || "unknown");
    setText("plate-dialog-first", formatDateTime(record.first_seen));
    setText("plate-dialog-last", formatDateTime(record.last_seen));
    setText("plate-dialog-camera", record.camera_id || "—");
    setText("plate-dialog-sightings", String(record.sightings ?? 1));
    setText("plate-dialog-auto", record.text_auto || "—");
    setText(
      "plate-dialog-duplicate",
      record.possible_duplicate_of ? `#${record.possible_duplicate_of}` : "—",
    );
    $("plate-unmerge").hidden = !record.merged_into;
    setEvidenceImage("plate-dialog-plate", record.plate_crop_url);
    setEvidenceImage("plate-dialog-vehicle", record.vehicle_crop_url);

    const alternatives = Array.isArray(record.alternatives) ? record.alternatives : [];
    const field = $("plate-alternatives-field");
    const container = $("plate-alternatives");
    container.replaceChildren();
    field.hidden = alternatives.length === 0;
    for (const alternative of alternatives.slice(0, 3)) {
      const label = document.createElement("label");
      label.className = "plate-alt";
      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "plate-alternative";
      radio.value = alternative.text;
      radio.addEventListener("change", () => {
        if (radio.checked) setInputValue("plate-edit-text", alternative.text);
      });
      const text = document.createElement("span");
      text.textContent = `${alternative.text} · ${Math.round((alternative.confidence ?? 0) * 100)}%`;
      label.append(radio, text);
      container.appendChild(label);
    }

    setInputValue("plate-edit-text", record.text_final || "");
    setInputValue("plate-edit-note", "");
    setInputValue("plate-merge-into", "");

    const audit = $("plate-audit");
    audit.replaceChildren();
    for (const entry of Array.isArray(record.audit) ? record.audit : []) {
      const item = document.createElement("li");
      item.textContent = `${formatDateTime(entry.ts)} · ${entry.action} · ${entry.actor}`;
      if (entry.new_value) item.textContent += ` → ${entry.new_value}`;
      audit.appendChild(item);
    }

    const dialog = $("plate-dialog");
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
  } catch (error) {
    setPlateMessage(String(error.message || error), "error");
  }
}

function closePlateDialog() {
  const dialog = $("plate-dialog");
  if (typeof dialog.close === "function") dialog.close();
  else dialog.removeAttribute("open");
  state.plateRecord = null;
}

async function savePlateCorrection() {
  const record = state.plateRecord;
  if (!record) return;
  const text = $("plate-edit-text").value.trim();
  if (!text) {
    setPlateMessage("Enter a corrected plate text.", "error");
    return;
  }
  try {
    await requestJson(`/api/plates/${record.plate_id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text_final: text,
        note: $("plate-edit-note").value.trim() || null,
      }),
    });
    closePlateDialog();
    await loadPlates(true);
    setPlateMessage(`Plate #${record.plate_id} corrected.`, "success");
  } catch (error) {
    setPlateMessage(String(error.message || error), "error");
  }
}

async function mergePlate() {
  const record = state.plateRecord;
  if (!record) return;
  const target = Number($("plate-merge-into").value);
  if (!Number.isInteger(target) || target < 1 || target === record.plate_id) {
    setPlateMessage("Enter a different target plate id to merge into.", "error");
    return;
  }
  try {
    await requestJson(`/api/plates/${record.plate_id}/merge`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ into: target }),
    });
    closePlateDialog();
    await loadPlates(true);
    setPlateMessage(`Plate #${record.plate_id} merged into #${target}.`, "success");
  } catch (error) {
    setPlateMessage(String(error.message || error), "error");
  }
}

async function unmergePlate() {
  const record = state.plateRecord;
  if (!record) return;
  try {
    await requestJson(`/api/plates/${record.plate_id}/unmerge`, { method: "POST" });
    closePlateDialog();
    await loadPlates(true);
    setPlateMessage(`Plate #${record.plate_id} unmerged.`, "success");
  } catch (error) {
    setPlateMessage(String(error.message || error), "error");
  }
}

function schedulePlateRefresh() {
  if (state.platesTimer) return;
  state.platesTimer = setTimeout(() => {
    state.platesTimer = null;
    loadPlates(true);
  }, 500);
}

function startPlateStream() {
  if (state.plateStream || !state.anprEnabled || typeof EventSource === "undefined") return;
  const source = new EventSource("/api/stream/plates");
  source.addEventListener("plate.updated", schedulePlateRefresh);
  source.addEventListener("plate.confirmed", schedulePlateRefresh);
  state.plateStream = source;
}

function stopPlateStream() {
  if (!state.plateStream) return;
  state.plateStream.close();
  state.plateStream = null;
}

$("plates-refresh").addEventListener("click", () => loadPlates(true));
$("plates-more").addEventListener("click", () => loadPlates(false));
$("plates-status").addEventListener("change", () => loadPlates(true));
$("plates-from").addEventListener("change", () => loadPlates(true));
$("plates-to").addEventListener("change", () => loadPlates(true));
$("plates-search").addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    loadPlates(true);
  }
});
$("plates-search").addEventListener("search", () => loadPlates(true));
$("plates-export-csv").addEventListener("click", () => {
  window.location.href = `/api/plates/export.csv?t=${Date.now()}`;
});
$("plates-export-jsonl").addEventListener("click", () => {
  window.location.href = `/api/plates/export.jsonl?t=${Date.now()}`;
});

$("plate-save").addEventListener("click", savePlateCorrection);
$("plate-merge").addEventListener("click", mergePlate);
$("plate-unmerge").addEventListener("click", unmergePlate);
$("plate-dialog-close").addEventListener("click", closePlateDialog);
$("plate-form").addEventListener("submit", (event) => {
  event.preventDefault();
  savePlateCorrection();
});
$("plate-dialog").addEventListener("close", () => {
  state.plateRecord = null;
});
$("plate-dialog").addEventListener("click", (event) => {
  if (event.target === $("plate-dialog")) closePlateDialog();
});

/* --------------------------------------------------------------- poll */

function formatDuration(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) return `${hours}h ${minutes}m ${secs}s`;
  if (minutes > 0) return `${minutes}m ${secs}s`;
  return `${secs}s`;
}

async function refresh() {
  try {
    const [cameras, health] = await Promise.all([
      getJson("/api/cameras"),
      getJson("/api/health"),
    ]);
    updateCameras(cameras);
    updateHealth(health);
  } catch (error) {
    setText("status-text", "offline");
    applyState($("status-pill"), "down");
    setText("stream-text", "server unreachable");
    setText("engine-status", "offline");
    $("engine-status").classList.remove("active");
    $("live-tag").textContent = "OFFLINE";
    $("live-tag").classList.add("offline");
    $("last-error").textContent = String(error && error.message ? error.message : error);
    $("last-error").hidden = false;
    $("video-fallback-message").textContent = "Cannot reach the application server.";
    $("video-fallback").hidden = false;
  }
}

function updateClock() {
  const now = new Date();
  setText(
    "clock",
    now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
  );
}

/* -------------------------------------------------------------- wiring */

$("roi-edit").addEventListener("click", enterRoiEdit);
$("roi-save").addEventListener("click", saveRoi);
$("roi-cancel").addEventListener("click", () => cancelRoiEdit(true));
$("roi-reset").addEventListener("click", resetRoi);
$("roi-arm").addEventListener("click", toggleArm);

for (const id of ["roi-input-x", "roi-input-y", "roi-input-w", "roi-input-h"]) {
  $(id).addEventListener("change", onGeometryInput);
}
for (const id of [
  "roi-input-enter-box",
  "roi-input-enter-zone",
  "roi-input-exit-box",
  "roi-input-exit-zone",
]) {
  $(id).addEventListener("change", onThresholdInput);
}
$("roi-input-pad").addEventListener("input", onPadInput);

const canvas = $("roi-canvas");
canvas.addEventListener("pointerdown", onCanvasPointerDown);
canvas.addEventListener("pointermove", onCanvasPointerMove);
canvas.addEventListener("pointerup", onCanvasPointerUp);
canvas.addEventListener("pointercancel", onCanvasPointerUp);
canvas.addEventListener("pointerleave", (event) => {
  if (!roi.drag) updateCanvasCursor(canvasPoint(event));
});

window.addEventListener("resize", layoutCanvas);
if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => layoutCanvas()).observe($("video-shell"));
}

updateClock();
setInterval(updateClock, 1000);
refresh();
setInterval(refresh, 2000);
