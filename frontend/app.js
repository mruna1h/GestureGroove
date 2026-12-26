(() => {
  "use strict";

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  const GESTURE_META = {
    open_palm:   { label: "Open Palm",   action: "play_pause",  actionText: "Play / Pause",   icon: "✋" },
    thumbs_up:   { label: "Thumbs Up",   action: "like",        actionText: "Like Song",      icon: "👍" },
    two_fingers: { label: "Two Fingers", action: "next",        actionText: "Next Track",     icon: "✌️" },
    swipe_left:  { label: "Swipe Left",  action: "previous",    actionText: "Previous Track", icon: "👈" },
    pinch:       { label: "Pinch",       action: "mute_unmute", actionText: "Mute / Unmute",  icon: "🤏" },
    neutral:     { label: "Neutral",     action: "none",        actionText: "Idle / Reset",   icon: "✊" },
  };

  const STATIC_CLASSES = ["open_palm", "thumbs_up", "two_fingers", "pinch", "neutral"];

  const CONFIDENCE_THRESHOLD = 0.80;
  const WINDOW_SIZE = 7;
  const MIN_VOTES = 4;
  const COOLDOWN_MS = 1800;
  const LOOP_INTERVAL_MS = 95;

  const SWIPE_WINDOW_MS = 850;
  const SWIPE_MIN_DURATION_MS = 100;
  const SWIPE_MIN_SAMPLES = 3;
  const SWIPE_THRESHOLD = 0.15;
  const SWIPE_MOTION_GUARD = 0.06;
  const MAX_MISSED_FRAMES = 3;

  const els = {
    modelBadge: document.getElementById("modelBadge"),
    spotifyStatusPill: document.getElementById("spotifyStatusPill"),
    spotifyStatusDot: document.getElementById("spotifyStatusDot"),
    spotifyStatusText: document.getElementById("spotifyStatusText"),
    userAvatar: document.getElementById("userAvatar"),
    connectSpotifyBtn: document.getElementById("connectSpotifyBtn"),
    switchAccountBtn: document.getElementById("switchAccountBtn"),
    disconnectSpotifyBtn: document.getElementById("disconnectSpotifyBtn"),
    alertBanner: document.getElementById("alertBanner"),
    alertBannerText: document.getElementById("alertBannerText"),
    dismissAlertBtn: document.getElementById("dismissAlertBtn"),

    toggleCameraBtn: document.getElementById("toggleCameraBtn"),
    cameraMeta: document.getElementById("cameraMeta"),
    webcamVideo: document.getElementById("webcamVideo"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    captureCanvas: document.getElementById("captureCanvas"),
    cameraPlaceholder: document.getElementById("cameraPlaceholder"),
    handBadge: document.getElementById("handBadge"),
    latencyBadge: document.getElementById("latencyBadge"),
    actionToast: document.getElementById("actionToast"),
    actionToastIcon: document.getElementById("actionToastIcon"),
    actionToastText: document.getElementById("actionToastText"),

    controlEnabledToggle: document.getElementById("controlEnabledToggle"),
    controlModeHint: document.getElementById("controlModeHint"),
    landmarksToggle: document.getElementById("landmarksToggle"),

    gestureIcon: document.getElementById("gestureIcon"),
    gestureName: document.getElementById("gestureName"),
    gestureActionLabel: document.getElementById("gestureActionLabel"),
    confidenceValue: document.getElementById("confidenceValue"),
    confidenceFill: document.getElementById("confidenceFill"),
    cooldownValue: document.getElementById("cooldownValue"),
    cooldownFill: document.getElementById("cooldownFill"),
    smoothingStatus: document.getElementById("smoothingStatus"),
    probabilityBars: document.getElementById("probabilityBars"),

    refreshTrackBtn: document.getElementById("refreshTrackBtn"),
    playerNotice: document.getElementById("playerNotice"),
    albumArt: document.getElementById("albumArt"),
    albumPlaceholder: document.getElementById("albumPlaceholder"),
    playStateBadge: document.getElementById("playStateBadge"),
    deviceNameLabel: document.getElementById("deviceNameLabel"),
    trackTitle: document.getElementById("trackTitle"),
    trackArtists: document.getElementById("trackArtists"),
    trackAlbum: document.getElementById("trackAlbum"),
    progressElapsed: document.getElementById("progressElapsed"),
    progressDuration: document.getElementById("progressDuration"),
    progressFill: document.getElementById("progressFill"),
    playPauseIcon: document.getElementById("playPauseIcon"),
    deviceSelect: document.getElementById("deviceSelect"),
    volumeFooter: document.getElementById("volumeFooter"),

    activityLog: document.getElementById("activityLog"),
    clearLogBtn: document.getElementById("clearLogBtn"),
  };

  const overlayCtx = els.overlayCanvas.getContext("2d");
  const captureCtx = els.captureCanvas.getContext("2d");

  const state = {
    spotifyConnected: false,
    spotifyUser: null,
    devices: [],
    selectedDeviceId: null,
    cameraRunning: false,
    mediaStream: null,
    loopTimer: null,
    isProcessingFrame: false,

    predictionBuffer: [],
    wristHistory: [],
    missedFrames: 0,
    lastActionAt: 0,
    lastEmittedGesture: null,
    toastTimer: null,
    noticeTimer: null,

    currentTrack: null,
    trackUpdatedAt: 0,
  };

  function showAlert(message, type = "warn") {
    els.alertBannerText.textContent = message;
    els.alertBanner.className = "alert-banner";
    if (type === "error") els.alertBanner.classList.add("alert-error");
    if (type === "success") els.alertBanner.classList.add("alert-success");
  }

  function hideAlert() {
    els.alertBanner.classList.add("hidden");
  }

  function showPlayerNotice(message, type = "warn", autoHideMs = 0) {
    if (!message) {
      els.playerNotice.classList.add("hidden");
      return;
    }
    els.playerNotice.textContent = message;
    els.playerNotice.className = "player-notice";
    if (type === "error") els.playerNotice.classList.add("notice-error");
    if (type === "ok") els.playerNotice.classList.add("notice-ok");

    if (state.noticeTimer) clearTimeout(state.noticeTimer);
    if (autoHideMs > 0) {
      state.noticeTimer = setTimeout(() => {
        els.playerNotice.classList.add("hidden");
      }, autoHideMs);
    }
  }

  function addLog(message, level = "info") {
    const li = document.createElement("li");
    li.className = `log-entry log-${level}`;
    const now = new Date();
    const ts = now.toTimeString().slice(0, 8);
    li.innerHTML = `<span class="log-time">${ts}</span><span></span>`;
    li.lastElementChild.textContent = message;

    els.activityLog.prepend(li);
    while (els.activityLog.children.length > 20) {
      els.activityLog.removeChild(els.activityLog.lastElementChild);
    }
  }

  function showToast(icon, text) {
    els.actionToastIcon.textContent = icon;
    els.actionToastText.textContent = text;
    els.actionToast.classList.remove("hidden");

    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      els.actionToast.classList.add("hidden");
    }, 2200);
  }

  function formatMs(ms) {
    const totalSec = Math.max(0, Math.floor((ms || 0) / 1000));
    const m = Math.floor(totalSec / 60);
    const s = totalSec % 60;
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  function highlightGuide(gestureKey) {
    document.querySelectorAll(".guide-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.guide === gestureKey);
    });
  }

  function initProbabilityBars() {
    els.probabilityBars.innerHTML = "";
    STATIC_CLASSES.forEach((cls) => {
      const cell = document.createElement("div");
      cell.className = "prob-cell";
      cell.dataset.cls = cls;
      cell.innerHTML = `
        <div class="prob-cell-head">
          <span class="prob-cell-name">${GESTURE_META[cls].label}</span>
          <span class="prob-cell-pct">0%</span>
        </div>
        <div class="prob-mini-bar">
          <div class="prob-mini-fill" style="width: 0%"></div>
        </div>
      `;
      els.probabilityBars.appendChild(cell);
    });
  }

  function updateProbabilityBars(probabilities, topGesture) {
    STATIC_CLASSES.forEach((cls) => {
      const cell = els.probabilityBars.querySelector(`[data-cls="${cls}"]`);
      if (!cell) return;
      const pct = Math.round(((probabilities && probabilities[cls]) || 0) * 100);
      cell.querySelector(".prob-cell-pct").textContent = `${pct}%`;
      cell.querySelector(".prob-mini-fill").style.width = `${pct}%`;
      cell.classList.toggle("is-top", cls === topGesture && pct >= 50);
    });
  }

  function updateSpotifyBadge(connected, user = null) {
    state.spotifyConnected = connected;
    if (user) state.spotifyUser = user;
    if (!connected) state.spotifyUser = null;

    if (connected) {
      els.spotifyStatusPill.className = "pill pill-ok";
      const displayName = state.spotifyUser && state.spotifyUser.display_name;
      els.spotifyStatusText.textContent = displayName
        ? `Connected: ${displayName}`
        : "Spotify Connected";

      if (state.spotifyUser && state.spotifyUser.avatar) {
        els.userAvatar.src = state.spotifyUser.avatar;
        els.userAvatar.classList.remove("hidden");
        els.spotifyStatusDot.classList.add("hidden");
      } else {
        els.userAvatar.classList.add("hidden");
        els.spotifyStatusDot.classList.remove("hidden");
      }

      els.connectSpotifyBtn.classList.add("hidden");
      els.switchAccountBtn.classList.remove("hidden");
      els.disconnectSpotifyBtn.classList.remove("hidden");
    } else {
      els.spotifyStatusPill.className = "pill pill-warn";
      els.spotifyStatusText.textContent = "Spotify Disconnected";
      els.userAvatar.classList.add("hidden");
      els.spotifyStatusDot.classList.remove("hidden");
      els.connectSpotifyBtn.classList.remove("hidden");
      els.switchAccountBtn.classList.add("hidden");
      els.disconnectSpotifyBtn.classList.add("hidden");
    }
  }

  function renderDevices(devices) {
    state.devices = Array.isArray(devices) ? devices : [];
    const sel = els.deviceSelect;
    sel.innerHTML = "";

    if (!state.spotifyConnected) {
      sel.disabled = true;
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Connect Spotify to detect devices";
      sel.appendChild(opt);
      state.selectedDeviceId = null;
      return;
    }

    if (state.devices.length === 0) {
      sel.disabled = true;
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No open Spotify app found — open Spotify & press play";
      sel.appendChild(opt);
      state.selectedDeviceId = null;
      return;
    }

    sel.disabled = false;
    const active = state.devices.find((d) => d.is_active);
    const keepSelected = state.devices.find((d) => d.id === state.selectedDeviceId);
    const currentId = (active && active.id) || (keepSelected && keepSelected.id) || state.devices[0].id;
    state.selectedDeviceId = currentId;

    state.devices.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d.id;
      opt.textContent = `${d.name} (${d.type})${d.is_active ? " • Active" : ""}`;
      if (d.id === currentId) opt.selected = true;
      sel.appendChild(opt);
    });
  }

  function renderTrack(track) {
    state.currentTrack = track || null;
    state.trackUpdatedAt = Date.now();

    if (!track) {
      els.albumArt.classList.add("hidden");
      els.albumPlaceholder.classList.remove("hidden");
      els.playStateBadge.textContent = state.spotifyConnected ? "Idle" : "Disconnected";
      els.playStateBadge.className = "mini-badge";

      const readyDevice = state.devices[0];
      if (!state.spotifyConnected) {
        els.deviceNameLabel.textContent = "No active device";
        els.trackArtists.textContent = "Connect Spotify to view and control playback";
      } else if (readyDevice) {
        els.deviceNameLabel.textContent = `Ready: ${readyDevice.name}`;
        els.trackArtists.textContent = "Spotify device detected — press Play or start a song in Spotify";
      } else {
        els.deviceNameLabel.textContent = "No open Spotify player";
        els.trackArtists.textContent = "Open Spotify Desktop, Web Player, or Mobile and play a song";
      }

      els.trackTitle.textContent = "Nothing Playing";
      els.trackTitle.removeAttribute("href");
      els.trackAlbum.textContent = "";
      els.progressElapsed.textContent = "0:00";
      els.progressDuration.textContent = "0:00";
      els.progressFill.style.width = "0%";
      els.volumeFooter.textContent = "Volume: --";
      els.playPauseIcon.innerHTML = '<path d="M8 5v14l11-7z"/>';
      return;
    }

    if (track.album_art) {
      els.albumArt.src = track.album_art;
      els.albumArt.classList.remove("hidden");
      els.albumPlaceholder.classList.add("hidden");
    } else {
      els.albumArt.classList.add("hidden");
      els.albumPlaceholder.classList.remove("hidden");
    }

    els.playStateBadge.textContent = track.is_playing ? "Playing" : "Paused";
    els.playStateBadge.className = track.is_playing ? "mini-badge playing" : "mini-badge";
    els.deviceNameLabel.textContent = track.device_name || "Active Spotify Device";

    els.trackTitle.textContent = track.name || "Unknown Track";
    if (track.external_url) {
      els.trackTitle.href = track.external_url;
    } else {
      els.trackTitle.removeAttribute("href");
    }
    els.trackArtists.textContent = (track.artists || []).join(", ") || "Unknown Artist";
    els.trackAlbum.textContent = track.album || "";

    els.playPauseIcon.innerHTML = track.is_playing
      ? '<path d="M6 5h4v14H6zm8 0h4v14h-4z"/>'
      : '<path d="M8 5v14l11-7z"/>';

    if (track.volume_percent !== null && track.volume_percent !== undefined) {
      els.volumeFooter.textContent = track.is_muted
        ? "Volume: Muted (0%)"
        : `Volume: ${track.volume_percent}%${track.supports_volume ? "" : " (read-only device)"}`;
    } else {
      els.volumeFooter.textContent = "Volume: Unavailable on this device";
    }

    updateProgressDisplay();
  }

  function updateProgressDisplay() {
    const track = state.currentTrack;
    if (!track || !track.duration_ms) return;
    let elapsed = track.progress_ms || 0;
    if (track.is_playing) {
      elapsed += Date.now() - state.trackUpdatedAt;
    }
    elapsed = Math.min(elapsed, track.duration_ms);
    const pct = Math.min(100, (elapsed / track.duration_ms) * 100);
    els.progressElapsed.textContent = formatMs(elapsed);
    els.progressDuration.textContent = formatMs(track.duration_ms);
    els.progressFill.style.width = `${pct.toFixed(1)}%`;
  }

  async function fetchStatus() {
    try {
      const res = await fetch("/spotify/status", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      els.modelBadge.textContent = `Model: ${data.model_name || "Loaded"}`;
      updateSpotifyBadge(Boolean(data.connected), data.user || null);

      if (!data.credentials_configured) {
        showAlert(
          "Spotify credentials are missing from .env — add SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET to enable Spotify login.",
          "warn"
        );
      }
      if (data.connected) {
        await fetchCurrentTrack();
      } else {
        renderDevices([]);
        renderTrack(null);
      }
    } catch (err) {
      showAlert(`Could not reach FastAPI backend: ${err.message}`, "error");
    }
  }

  async function fetchCurrentTrack() {
    try {
      const res = await fetch("/spotify/current-track", { cache: "no-store" });
      const data = await res.json();

      if (!res.ok) {
        const msg = typeof data.detail === "string" ? data.detail : `Spotify API error (HTTP ${res.status})`;
        if (res.status === 401) {
          updateSpotifyBadge(false, null);
          renderDevices([]);
          renderTrack(null);
        }
        showPlayerNotice(msg, "error");
        return;
      }

      updateSpotifyBadge(Boolean(data.connected), data.user || null);
      renderDevices(data.devices || []);
      renderTrack(data.current_track);

      if (data.error) {
        showPlayerNotice(`Spotify API: ${data.error}`, "error");
      } else {
        showPlayerNotice("");
      }
    } catch (err) {
      // Quietly ignore transient network glitches during polling
    }
  }

  async function transferDevice(deviceId) {
    if (!deviceId || !state.spotifyConnected) return;
    try {
      const res = await fetch("/spotify/transfer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ device_id: deviceId, play: false }),
      });
      const data = await res.json();
      if (!res.ok) {
        const msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        showPlayerNotice(msg, "error", 5000);
        addLog(`Device switch failed: ${msg}`, "err");
        return;
      }
      renderDevices(data.devices || []);
      renderTrack(data.current_track);
      showPlayerNotice("Switched active Spotify device.", "ok", 2500);
      addLog("Switched active Spotify device.", "ok");
    } catch (err) {
      showPlayerNotice(`Device switch error: ${err.message}`, "error", 4000);
    }
  }

  async function triggerSpotifyControl(gesture, source = "gesture") {
    const meta = GESTURE_META[gesture];
    if (!meta) return;

    const liveEnabled = els.controlEnabledToggle.checked;
    if (source === "gesture" && !liveEnabled) {
      showToast(meta.icon, `[Dry Run] ${meta.label} → ${meta.actionText}`);
      addLog(`[Dry Run] Recognized ${meta.label} (${meta.actionText})`, "info");
      return;
    }

    if (!state.spotifyConnected) {
      const msg = "Connect Spotify first to run playback commands.";
      showToast("⚠️", msg);
      showPlayerNotice(msg, "warn", 4000);
      addLog(`Skipped ${meta.actionText}: Spotify is not connected.`, "warn");
      return;
    }

    try {
      const payload = { gesture, action: meta.action };
      if (state.selectedDeviceId) {
        payload.device_id = state.selectedDeviceId;
      }

      const res = await fetch("/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();

      if (!res.ok) {
        const msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        showToast("⚠️", msg);
        showPlayerNotice(msg, "error", 6000);
        addLog(`Spotify error (${meta.actionText}): ${msg}`, "err");
        return;
      }

      showToast(meta.icon, data.message || meta.actionText);
      showPlayerNotice(data.message || meta.actionText, "ok", 2200);
      addLog(`${meta.label} → ${data.message}`, "ok");
      if (data.current_track !== undefined) {
        renderTrack(data.current_track);
      } else {
        fetchCurrentTrack();
      }
    } catch (err) {
      showPlayerNotice(`Control request failed: ${err.message}`, "error", 5000);
      addLog(`Control request failed: ${err.message}`, "err");
    }
  }

  function clearOverlay() {
    overlayCtx.clearRect(0, 0, els.overlayCanvas.width, els.overlayCanvas.height);
  }

  function drawHandOverlay(landmarks) {
    const videoW = els.webcamVideo.videoWidth || 640;
    const videoH = els.webcamVideo.videoHeight || 480;
    if (els.overlayCanvas.width !== videoW || els.overlayCanvas.height !== videoH) {
      els.overlayCanvas.width = videoW;
      els.overlayCanvas.height = videoH;
    }
    clearOverlay();

    if (!els.landmarksToggle.checked || !landmarks || landmarks.length !== 21) {
      return;
    }

    if (state.wristHistory.length > 1) {
      overlayCtx.beginPath();
      state.wristHistory.forEach((pt, idx) => {
        const px = pt.x * videoW;
        const py = (pt.y !== undefined ? pt.y : landmarks[0].y) * videoH;
        if (idx === 0) overlayCtx.moveTo(px, py);
        else overlayCtx.lineTo(px, py);
      });
      overlayCtx.strokeStyle = "rgba(250, 204, 21, 0.55)";
      overlayCtx.lineWidth = 3;
      overlayCtx.stroke();
    }

    overlayCtx.strokeStyle = "#1ed760";
    overlayCtx.lineWidth = 2.5;
    overlayCtx.lineCap = "round";
    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = landmarks[startIdx];
      const b = landmarks[endIdx];
      overlayCtx.beginPath();
      overlayCtx.moveTo(a.x * videoW, a.y * videoH);
      overlayCtx.lineTo(b.x * videoW, b.y * videoH);
      overlayCtx.stroke();
    }

    landmarks.forEach((lm, idx) => {
      const x = lm.x * videoW;
      const y = lm.y * videoH;
      overlayCtx.beginPath();
      overlayCtx.arc(x, y, idx === 0 ? 6 : 4, 0, Math.PI * 2);
      overlayCtx.fillStyle = idx === 0 ? "#f97316" : "#ffffff";
      overlayCtx.fill();
      overlayCtx.lineWidth = 1.5;
      overlayCtx.strokeStyle = "#0b0e13";
      overlayCtx.stroke();
    });
  }

  function getStablePrediction(buffer) {
    if (buffer.length < WINDOW_SIZE) return null;
    const counts = {};
    for (const item of buffer) {
      if (item !== null) {
        counts[item] = (counts[item] || 0) + 1;
      }
    }
    let bestGesture = null;
    let bestCount = 0;
    for (const [gesture, count] of Object.entries(counts)) {
      if (count > bestCount) {
        bestGesture = gesture;
        bestCount = count;
      }
    }
    return bestCount >= MIN_VOTES ? bestGesture : null;
  }

  function resetGestureBuffers() {
    state.predictionBuffer = [];
    state.wristHistory = [];
    state.missedFrames = 0;
    state.lastEmittedGesture = null;
    els.smoothingStatus.textContent = `Buffer: 0/${WINDOW_SIZE}`;
  }

  function updateCooldownMeter() {
    const elapsed = Date.now() - state.lastActionAt;
    if (elapsed >= COOLDOWN_MS) {
      els.cooldownValue.textContent = "Ready";
      els.cooldownFill.style.width = "0%";
    } else {
      const remaining = (COOLDOWN_MS - elapsed) / 1000;
      const pct = ((COOLDOWN_MS - elapsed) / COOLDOWN_MS) * 100;
      els.cooldownValue.textContent = `${remaining.toFixed(1)}s`;
      els.cooldownFill.style.width = `${pct.toFixed(1)}%`;
    }
  }

  async function processSingleFrame() {
    if (!state.cameraRunning || state.isProcessingFrame) return;
    if (els.webcamVideo.readyState < 2) return;

    state.isProcessingFrame = true;
    const t0 = performance.now();

    try {
      const cw = els.captureCanvas.width;
      const ch = els.captureCanvas.height;
      captureCtx.save();
      captureCtx.translate(cw, 0);
      captureCtx.scale(-1, 1);
      captureCtx.drawImage(els.webcamVideo, 0, 0, cw, ch);
      captureCtx.restore();

      const frameDataUrl = els.captureCanvas.toDataURL("image/jpeg", 0.72);

      const detectRes = await fetch("/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: frameDataUrl }),
      });

      if (!detectRes.ok) {
        throw new Error(`Detect API error (${detectRes.status})`);
      }

      const detectData = await detectRes.json();
      const roundtripMs = Math.round(performance.now() - t0);
      els.latencyBadge.textContent = `${roundtripMs} ms`;

      if (!detectData.hand_detected || !detectData.landmarks || detectData.landmarks.length !== 21) {
        clearOverlay();
        state.missedFrames += 1;
        // Grace period: preserve wristHistory across 1-2 motion-blurred frames during a fast swipe
        if (state.missedFrames >= MAX_MISSED_FRAMES) {
          resetGestureBuffers();
          els.handBadge.textContent = "No Hand";
          els.handBadge.className = "hud-pill hud-idle";
          els.gestureIcon.textContent = "🖐️";
          els.gestureName.textContent = "No Hand Detected";
          els.gestureActionLabel.textContent = "Raise your hand in front of the webcam";
          els.confidenceValue.textContent = "0%";
          els.confidenceFill.style.width = "0%";
          updateProbabilityBars({}, null);
          highlightGuide(null);
        }
        return;
      }

      state.missedFrames = 0;
      const landmarks = detectData.landmarks;
      els.handBadge.textContent = "Hand Detected";
      els.handBadge.className = "hud-pill hud-active";

      // Track palm center (average of wrist 0 and middle MCP 9) for steadier swipe tracking
      const now = Date.now();
      const palmX = (landmarks[0].x + landmarks[9].x) * 0.5;
      const palmY = (landmarks[0].y + landmarks[9].y) * 0.5;
      state.wristHistory.push({ x: palmX, y: palmY, t: now });
      state.wristHistory = state.wristHistory.filter((pt) => now - pt.t <= SWIPE_WINDOW_MS);

      drawHandOverlay(landmarks);

      const predictRes = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          landmarks: landmarks.map((lm) => ({ x: lm.x, y: lm.y })),
        }),
      });

      if (!predictRes.ok) {
        throw new Error(`Predict API error (${predictRes.status})`);
      }

      const pred = await predictRes.json();
      const confidencePct = Math.round((pred.confidence || 0) * 100);
      els.confidenceValue.textContent = `${confidencePct}%`;
      els.confidenceFill.style.width = `${confidencePct}%`;
      updateProbabilityBars(pred.metadata && pred.metadata.probabilities, pred.gesture);

      if (pred.accepted && pred.confidence >= CONFIDENCE_THRESHOLD) {
        state.predictionBuffer.push(pred.gesture);
      } else {
        state.predictionBuffer.push(null);
      }
      if (state.predictionBuffer.length > WINDOW_SIZE) {
        state.predictionBuffer.shift();
      }
      els.smoothingStatus.textContent = `Buffer: ${state.predictionBuffer.length}/${WINDOW_SIZE}`;

      const cooldownReady = now - state.lastActionAt >= COOLDOWN_MS;
      let swipeTriggered = false;
      let swipeInProgress = false;

      // Measure peak-to-current leftward motion so slight end-frame pauses don't cancel a swipe
      if (state.wristHistory.length >= 2) {
        const newest = state.wristHistory[state.wristHistory.length - 1];
        let peak = state.wristHistory[0];
        for (const pt of state.wristHistory) {
          if (pt.x > peak.x) peak = pt;
        }
        const dt = newest.t - peak.t;
        const dx = newest.x - peak.x;
        const dy = newest.y - peak.y;
        const mostlyHorizontal = Math.abs(dx) > Math.abs(dy) * 1.35;

        if (dx < -SWIPE_MOTION_GUARD && mostlyHorizontal) {
          swipeInProgress = true;
        }

        if (
          state.wristHistory.length >= SWIPE_MIN_SAMPLES &&
          cooldownReady &&
          dt >= SWIPE_MIN_DURATION_MS &&
          dx < -SWIPE_THRESHOLD &&
          mostlyHorizontal
        ) {
          swipeTriggered = true;
          state.lastActionAt = now;
          state.wristHistory = [];
          state.predictionBuffer = [];
          state.lastEmittedGesture = null;

          const meta = GESTURE_META.swipe_left;
          els.gestureIcon.textContent = meta.icon;
          els.gestureName.textContent = meta.label;
          els.gestureActionLabel.textContent = `Action: ${meta.actionText}`;
          highlightGuide("swipe_left");

          await triggerSpotifyControl("swipe_left", "gesture");
        }
      }

      // Pause static gesture triggering while a leftward swipe is actively underway
      if (!swipeTriggered && !swipeInProgress) {
        const stableGesture = getStablePrediction(state.predictionBuffer);

        if (stableGesture) {
          const meta = GESTURE_META[stableGesture];
          els.gestureIcon.textContent = meta.icon;
          els.gestureName.textContent = meta.label;
          els.gestureActionLabel.textContent = `Action: ${meta.actionText}`;
          highlightGuide(stableGesture);

          if (stableGesture === "neutral") {
            state.lastEmittedGesture = null;
          } else if (stableGesture !== state.lastEmittedGesture && cooldownReady) {
            state.lastActionAt = now;
            state.lastEmittedGesture = stableGesture;
            await triggerSpotifyControl(stableGesture, "gesture");
          }
        } else {
          els.gestureIcon.textContent = "⏳";
          els.gestureName.textContent = "Stabilizing...";
          els.gestureActionLabel.textContent = `Raw: ${pred.gesture} (${confidencePct}%)`;
          highlightGuide(null);
        }
      } else if (swipeInProgress && !swipeTriggered) {
        els.gestureIcon.textContent = "👈";
        els.gestureName.textContent = "Swiping Left...";
        els.gestureActionLabel.textContent = "Keep moving left to trigger Previous Track";
      }
    } catch (err) {
      els.cameraMeta.textContent = `Vision pipeline error: ${err.message}`;
    } finally {
      state.isProcessingFrame = false;
    }
  }

  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });

      state.mediaStream = stream;
      state.cameraRunning = true;
      els.webcamVideo.srcObject = stream;
      await els.webcamVideo.play();

      const vw = els.webcamVideo.videoWidth || 640;
      const vh = els.webcamVideo.videoHeight || 480;
      els.captureCanvas.width = 320;
      els.captureCanvas.height = Math.max(120, Math.round(320 * (vh / vw)));
      els.overlayCanvas.width = vw;
      els.overlayCanvas.height = vh;
      const stage = els.webcamVideo.parentElement;
      if (stage) stage.style.aspectRatio = `${vw} / ${vh}`;

      els.cameraPlaceholder.classList.add("hidden");
      els.toggleCameraBtn.textContent = "Stop Camera";
      els.toggleCameraBtn.className = "btn btn-danger";
      els.cameraMeta.textContent = "Live — MediaPipe backend extracting 21 landmarks";
      addLog("Webcam started.", "info");

      resetGestureBuffers();
      state.loopTimer = setInterval(processSingleFrame, LOOP_INTERVAL_MS);
    } catch (err) {
      showAlert(
        `Webcam access failed (${err.message}). Allow camera permissions in your browser and ensure no other app is locking the webcam.`,
        "error"
      );
      addLog(`Camera error: ${err.message}`, "err");
    }
  }

  function stopCamera() {
    state.cameraRunning = false;
    if (state.loopTimer) {
      clearInterval(state.loopTimer);
      state.loopTimer = null;
    }
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((track) => track.stop());
      state.mediaStream = null;
    }
    els.webcamVideo.srcObject = null;
    clearOverlay();
    resetGestureBuffers();

    els.cameraPlaceholder.classList.remove("hidden");
    els.toggleCameraBtn.textContent = "Start Camera";
    els.toggleCameraBtn.className = "btn btn-primary";
    els.cameraMeta.textContent = "Camera idle — click Start Camera to begin";
    els.handBadge.textContent = "No Hand";
    els.handBadge.className = "hud-pill hud-idle";
    els.latencyBadge.textContent = "-- ms";
    els.gestureIcon.textContent = "🖐️";
    els.gestureName.textContent = "Waiting for hand...";
    els.gestureActionLabel.textContent = "Start camera to recognize gestures";
    els.confidenceValue.textContent = "0%";
    els.confidenceFill.style.width = "0%";
    updateProbabilityBars({}, null);
    highlightGuide(null);
    addLog("Webcam stopped.", "info");
  }

  els.toggleCameraBtn.addEventListener("click", () => {
    if (state.cameraRunning) stopCamera();
    else startCamera();
  });

  els.controlEnabledToggle.addEventListener("change", () => {
    const enabled = els.controlEnabledToggle.checked;
    els.controlModeHint.textContent = enabled
      ? "Gestures trigger live playback"
      : "Dry Run — gestures logged only";
    addLog(enabled ? "Spotify gesture control enabled." : "Switched to Dry Run mode.", "info");
  });

  els.landmarksToggle.addEventListener("change", () => {
    if (!els.landmarksToggle.checked) clearOverlay();
  });

  els.disconnectSpotifyBtn.addEventListener("click", async () => {
    await fetch("/logout", { method: "POST" });
    updateSpotifyBadge(false, null);
    renderDevices([]);
    renderTrack(null);
    showPlayerNotice("Disconnected locally. Click Connect Spotify to sign in or switch accounts.", "warn", 4000);
    addLog("Disconnected from Spotify.", "warn");
  });

  els.deviceSelect.addEventListener("change", () => {
    const selectedId = els.deviceSelect.value;
    state.selectedDeviceId = selectedId || null;
    if (selectedId) {
      transferDevice(selectedId);
    }
  });

  els.refreshTrackBtn.addEventListener("click", () => {
    fetchCurrentTrack();
  });

  els.dismissAlertBtn.addEventListener("click", hideAlert);

  els.clearLogBtn.addEventListener("click", () => {
    els.activityLog.innerHTML = "";
    addLog("Activity log cleared.", "info");
  });

  document.querySelectorAll(".ctrl-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const gesture = btn.dataset.gesture;
      triggerSpotifyControl(gesture, "manual");
    });
  });

  const params = new URLSearchParams(window.location.search);
  if (params.get("connected") === "1") {
    showAlert("Spotify connected! Open any Spotify player to see your track and control playback.", "success");
    addLog("Spotify OAuth connected.", "ok");
    window.history.replaceState({}, document.title, "/");
  } else if (params.get("error")) {
    showAlert(`Spotify authorization failed: ${params.get("error")}`, "error");
    window.history.replaceState({}, document.title, "/");
  }

  initProbabilityBars();
  fetchStatus();

  setInterval(updateCooldownMeter, 100);
  setInterval(updateProgressDisplay, 1000);
  setInterval(() => {
    if (state.spotifyConnected) fetchCurrentTrack();
  }, 4000);
})();
