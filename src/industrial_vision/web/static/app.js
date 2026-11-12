"use strict";

const state = {
  cameras: [],
  selectedId: null,
  idsKey: "",
  streamCameraId: null,
  retryTimer: null,
  lastHealth: null,
};

const $ = (id) => document.getElementById(id);
const CAMERA_STATES = ["connected", "connecting", "reconnecting", "down", "stopped"];

function setText(id, value) {
  const node = $(id);
  if (node) node.textContent = value;
}

function cameraById(id) {
  return state.cameras.find((camera) => camera.id === id) || null;
}

async function getJson(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(`${url} returned ${response.status}`);
  return response.json();
}

function selectedCamera() {
  return cameraById(state.selectedId) || state.cameras[0] || null;
}

function applyState(node, value) {
  if (!node) return;
  node.classList.remove(...CAMERA_STATES);
  if (CAMERA_STATES.includes(value)) node.classList.add(value);
}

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
  state.selectedId = cameraId;
  try {
    localStorage.setItem("industrialVision.camera", cameraId);
  } catch (_error) {
    /* localStorage can be blocked; selection still works for this page. */
  }
  updateTabSelection();
  updateRoi();
  updateCameraDetails();
  if (changed || state.streamCameraId !== cameraId) startStream();
}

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
  image.src = `${camera.stream_url}?t=${Date.now()}`;
}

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
    const candidate = stored && cameras.some((camera) => camera.id === stored) ? stored : null;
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
  updateRoi();
  updateCameraDetails();
}

function updateRoi() {
  const camera = selectedCamera();
  const roi = camera && camera.roi;
  if (!roi) return;
  const pct = (value) => `${(value * 100).toFixed(1)}%`;
  setText("roi-x", pct(roi.x));
  setText("roi-y", pct(roi.y));
  setText("roi-w", pct(roi.w));
  setText("roi-h", pct(roi.h));
  setText("roi-pad", pct(roi.pad_pct));
  setText("roi-imgsz", camera.roi_imgsz ? String(camera.roi_imgsz) : "—");

  const rect = $("roi-rect");
  rect.style.left = pct(roi.x);
  rect.style.top = pct(roi.y);
  rect.style.width = pct(roi.w);
  rect.style.height = pct(roi.h);
}

function updateCameraDetails() {
  const camera = selectedCamera();
  if (!camera) return;
  setText("source", camera.source);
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
  setText("stage-badge", `Stage ${health.stage || "S1"}`);
  setText("engine-status", health.status || "unknown");
  $("engine-status").classList.toggle("active", health.status === "ok");
}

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

updateClock();
setInterval(updateClock, 1000);
refresh();
setInterval(refresh, 2000);
