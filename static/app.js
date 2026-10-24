/* PathAware front end: camera capture, frame upload, rendering, voice.
   Shared by the dashboard (index.html) and the phone page (camera.html). */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const PAGE = document.body.dataset.page;
  const REGION_COLORS = { left: '#2f6fed', center: '#e8590c', right: '#12894f' };

  const state = {
    config: { capture_fps: 2, capture_width: 640, jpeg_quality: 0.7, voice_cooldown_s: 12 },
    fps: 2,
    width: 640,
    running: false,
    timer: null,
    stream: null,
    watching: false,
    watchTimer: null,
    lastSeq: -1,
    lastSeqChange: 0,
    remoteUrl: null,
    lastResult: null,
    serverOk: false,
    modelMessage: '',
    errorMessage: '',
    cameraMessage: '',
    voiceOn: false,
    lastKey: '',
    lastSpokenAt: 0,
  };

  const video = $('video');
  // The phone page has no remote-feed image; a detached element keeps the shared code simple.
  const remoteImg = $('remoteImg') || document.createElement('img');
  const canvas = $('overlay');
  const stage = $('stage');
  const ctx = canvas.getContext('2d');
  const grab = document.createElement('canvas');

  // ---------------------------------------------------------------- small helpers
  function store(key, value) {
    try { localStorage.setItem('pathaware.' + key, String(value)); } catch (e) { /* storage may be blocked */ }
  }
  function recall(key) {
    try { return localStorage.getItem('pathaware.' + key); } catch (e) { return null; }
  }
  function setBadge(id, text, level) {
    const b = $(id);
    if (!b) return;
    b.textContent = text;
    b.dataset.level = level;
  }
  function refreshAlert() {
    const box = $('alert');
    if (!box) return;
    const msgs = [state.modelMessage, state.cameraMessage, state.errorMessage].filter(Boolean);
    box.replaceChildren();
    for (const m of msgs) {
      const p = document.createElement('p');
      p.textContent = m;
      box.appendChild(p);
    }
    box.classList.toggle('hidden', msgs.length === 0);
  }

  // ---------------------------------------------------------------- server health
  async function pollHealth() {
    try {
      const r = await fetch('/api/health', { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const h = await r.json();
      state.serverOk = true;
      setBadge('badgeServer', 'Server: connected', 'ok');
      const m = h.model || {};
      if (m.state === 'ready') {
        setBadge('badgeModel', 'Model: ' + m.model + ' ready', 'ok');
        state.modelMessage = '';
      } else if (m.state === 'missing') {
        setBadge('badgeModel', 'Model: missing', 'bad');
        state.modelMessage = m.message || 'Model file not found.';
      } else {
        setBadge('badgeModel', 'Model: error', 'bad');
        state.modelMessage = m.message || 'Model could not be loaded.';
      }
    } catch (e) {
      state.serverOk = false;
      setBadge('badgeServer', 'Server: disconnected', 'bad');
      state.modelMessage = 'Cannot reach the PathAware server on the laptop. Is it still running, and are you on the same Wi-Fi?';
    }
    refreshAlert();
  }

  // ---------------------------------------------------------------- rendering
  function sizeCanvas() {
    const r = stage.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
    return dpr;
  }

  // The media element uses object-fit: contain, so work out where the picture really sits.
  function contentRect(srcW, srcH) {
    const cw = canvas.width, ch = canvas.height;
    if (!srcW || !srcH) return { x: 0, y: 0, w: cw, h: ch };
    const scale = Math.min(cw / srcW, ch / srcH);
    const w = srcW * scale, h = srcH * scale;
    return { x: (cw - w) / 2, y: (ch - h) / 2, w, h };
  }

  function drawOverlay(result) {
    const dpr = sizeCanvas();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!result || !result.image) return;
    const rect = contentRect(result.image.width, result.image.height);

    ctx.save();
    ctx.setLineDash([6 * dpr, 6 * dpr]);
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 1 * dpr;
    for (const f of [1 / 3, 2 / 3]) {
      const x = rect.x + rect.w * f;
      ctx.beginPath(); ctx.moveTo(x, rect.y); ctx.lineTo(x, rect.y + rect.h); ctx.stroke();
    }
    ctx.restore();

    ctx.font = `${Math.round(13 * dpr)}px system-ui, sans-serif`;
    ctx.textBaseline = 'top';
    for (const d of result.detections || []) {
      const b = d.box_norm;
      const x = rect.x + b.x1 * rect.w, y = rect.y + b.y1 * rect.h;
      const w = (b.x2 - b.x1) * rect.w, h = (b.y2 - b.y1) * rect.h;
      const color = REGION_COLORS[d.region] || '#ffffff';
      ctx.lineWidth = 3 * dpr;
      ctx.strokeStyle = color;
      ctx.strokeRect(x, y, w, h);
      const label = `${d.label} ${Math.round(d.confidence * 100)}%`;
      const tw = ctx.measureText(label).width + 8 * dpr;
      const th = 18 * dpr;
      const ly = y - th >= rect.y ? y - th : y;
      ctx.fillStyle = color;
      ctx.fillRect(x, ly, tw, th);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, x + 4 * dpr, ly + 2 * dpr);
    }
  }

  function renderLists(result) {
    for (const region of ['left', 'center', 'right']) {
      const ul = $('list-' + region);
      if (!ul) continue;
      ul.replaceChildren();
      const items = (result.regions && result.regions[region]) || [];
      if (items.length === 0) {
        const li = document.createElement('li');
        li.className = 'empty';
        li.textContent = 'none detected';
        ul.appendChild(li);
        continue;
      }
      for (const d of items) {
        const li = document.createElement('li');
        const name = document.createElement('span');
        name.textContent = d.label;
        const pct = document.createElement('span');
        pct.className = 'pct';
        pct.textContent = Math.round(d.confidence * 100) + '%';
        li.append(name, pct);
        ul.appendChild(li);
      }
    }
    const list = $('descriptions');
    const empty = $('emptyMsg');
    list.replaceChildren();
    for (const text of result.descriptions || []) {
      const li = document.createElement('li');
      li.textContent = text;
      list.appendChild(li);
    }
    empty.textContent = result.message || '';
    empty.classList.toggle('hidden', !result.message);
  }

  function render(result) {
    state.lastResult = result;
    drawOverlay(result);
    renderLists(result);
    const n = (result.detections || []).length;
    setBadge('badgeInference', `Inference: ${result.inference_ms} ms, ${n} object${n === 1 ? '' : 's'}`, 'ok');
    maybeAnnounce(result);
  }

  window.addEventListener('resize', () => { if (state.lastResult) drawOverlay(state.lastResult); });

  // ---------------------------------------------------------------- voice
  const voiceSupported = 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window;

  function speak(text) {
    if (!voiceSupported) return;
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = 'en-US';
      u.rate = 1;
      window.speechSynthesis.speak(u);
    } catch (e) { /* speech failures must never break detection */ }
  }

  function maybeAnnounce(result) {
    if (!state.voiceOn || !voiceSupported || !result.speech) return;
    const now = Date.now();
    const same = result.speech_key === state.lastKey;
    const minGap = same ? state.config.voice_cooldown_s * 1000 : 3000;
    if (now - state.lastSpokenAt < minGap) return;
    if (same && window.speechSynthesis.speaking) return;
    state.lastKey = result.speech_key;
    state.lastSpokenAt = now;
    speak(result.speech);
  }

  function initVoice() {
    const toggle = $('voiceToggle');
    const note = $('voiceNote');
    if (!voiceSupported) {
      toggle.disabled = true;
      note.textContent = 'Spoken feedback is not supported in this browser. The visual results still work.';
      note.classList.remove('hidden');
      return;
    }
    toggle.checked = recall('voice') === '1';
    state.voiceOn = toggle.checked;
    toggle.addEventListener('change', () => {
      state.voiceOn = toggle.checked;
      store('voice', toggle.checked ? '1' : '0');
      if (state.voiceOn) {
        // Speaking from a click lets mobile browsers allow later announcements.
        state.lastSpokenAt = Date.now() - 1500; // lets the first detection be announced after ~1.5 s
        speak('Voice feedback on.');
      } else {
        window.speechSynthesis.cancel();
      }
    });
  }

  // ---------------------------------------------------------------- camera + frame upload
  function describeCameraError(e) {
    const name = e && e.name;
    if (!window.isSecureContext) {
      return 'The browser blocked the camera because this page is not a secure context. Use https:// (see the Quickstart) or open http://127.0.0.1:8000 on the laptop itself.';
    }
    if (name === 'NotAllowedError' || name === 'SecurityError') {
      return 'Camera permission was denied. Allow camera access for this site in the browser settings, then press Start Camera again.';
    }
    if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No suitable camera was found on this device.';
    if (name === 'NotReadableError') return 'The camera is in use by another app or could not be started.';
    return 'Could not start the camera: ' + ((e && e.message) || name || 'unknown error');
  }

  async function startCamera() {
    state.cameraMessage = '';
    state.errorMessage = '';
    if (state.watching) stopWatching();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      state.cameraMessage = window.isSecureContext
        ? 'This browser does not support camera access.'
        : 'Camera access is unavailable because this page is not a secure context. Use https:// (see the Quickstart) or http://127.0.0.1:8000 on the laptop.';
      setBadge('badgeCamera', 'Camera: unavailable', 'bad');
      refreshAlert();
      return;
    }
    setBadge('badgeCamera', 'Camera: starting…', 'warn');
    $('btnStart').disabled = true;
    try {
      const wanted = { audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } } };
      try {
        state.stream = await navigator.mediaDevices.getUserMedia(wanted);
      } catch (e) {
        if (e && e.name === 'OverconstrainedError') {
          state.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
        } else { throw e; }
      }
      video.srcObject = state.stream;
      remoteImg.classList.add('hidden');
      video.classList.remove('hidden');
      await video.play();
      $('placeholder').classList.add('hidden');
      if (video.videoWidth) stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
      const track = state.stream.getVideoTracks()[0];
      const facing = track && track.getSettings ? track.getSettings().facingMode : '';
      setBadge('badgeCamera', 'Camera: on' + (facing ? ` (${facing})` : ''), 'ok');
      state.running = true;
      $('btnStop').disabled = false;
      loop();
    } catch (e) {
      state.cameraMessage = describeCameraError(e);
      setBadge('badgeCamera', 'Camera: error', 'bad');
      $('btnStart').disabled = false;
      stopTracks();
    }
    refreshAlert();
  }

  function stopTracks() {
    if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); state.stream = null; }
    video.srcObject = null;
  }

  function stopCamera() {
    state.running = false;
    clearTimeout(state.timer);
    stopTracks();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    $('placeholder').classList.remove('hidden');
    $('btnStart').disabled = false;
    $('btnStop').disabled = true;
    setBadge('badgeCamera', 'Camera: off', 'idle');
    setBadge('badgeInference', 'Inference: –', 'idle');
  }

  class ApiError extends Error {}

  async function sendFrame() {
    if (video.readyState < 2 || !video.videoWidth) return;
    const w = Math.min(video.videoWidth, state.width);
    const h = Math.round((video.videoHeight * w) / video.videoWidth);
    grab.width = w;
    grab.height = h;
    grab.getContext('2d').drawImage(video, 0, 0, w, h);
    const blob = await new Promise((res) => grab.toBlob(res, 'image/jpeg', state.config.jpeg_quality));
    if (!blob) throw new ApiError('Could not capture a frame from the camera.');

    const ctl = new AbortController();
    const timeout = setTimeout(() => ctl.abort(), 10000);
    let resp;
    try {
      resp = await fetch('/api/detect', { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob, signal: ctl.signal });
    } catch (e) {
      throw new ApiError(e.name === 'AbortError'
        ? 'The laptop took too long to answer (over 10 s).'
        : 'Cannot reach the laptop server. Check that it is running and that you are on the same Wi-Fi.');
    } finally { clearTimeout(timeout); }

    let data = null;
    try { data = await resp.json(); } catch (e) { /* not JSON */ }
    if (!resp.ok || !data || data.ok !== true) {
      const err = data && data.error;
      if (err && err.code === 'model_missing') setBadge('badgeInference', 'Inference: no model', 'bad');
      throw new ApiError(err ? err.message : `Server returned HTTP ${resp.status}.`);
    }
    state.errorMessage = '';
    state.serverOk = true;
    render(data);
  }

  async function loop() {
    if (!state.running) return;
    const t0 = performance.now();
    let failed = false;
    try {
      await sendFrame();
    } catch (e) {
      failed = true;
      state.errorMessage = e.message || String(e);
      if (!(e instanceof ApiError)) state.errorMessage = 'Unexpected error: ' + state.errorMessage;
      setBadge('badgeInference', 'Inference: error', 'bad');
    }
    refreshAlert();
    if (!state.running) return;
    const wait = Math.max(0, 1000 / state.fps - (performance.now() - t0));
    state.timer = setTimeout(loop, failed ? Math.max(wait, 2000) : wait);
  }

  // ---------------------------------------------------------------- dashboard: watch the phone feed
  async function pollLatest() {
    if (!state.watching) return;
    try {
      const r = await fetch('/api/latest', { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const cur = await r.json();
      const now = Date.now();
      if (cur.has_frame && cur.seq !== state.lastSeq) {
        const fr = await fetch('/api/latest/frame', { cache: 'no-store' });
        if (fr.ok) {
          const blob = await fr.blob();
          const old = state.remoteUrl;
          state.remoteUrl = URL.createObjectURL(blob);
          remoteImg.src = state.remoteUrl;
          if (old) URL.revokeObjectURL(old);
          if (cur.result && cur.result.image) stage.style.aspectRatio = `${cur.result.image.width} / ${cur.result.image.height}`;
          $('placeholder').classList.add('hidden');
          state.lastSeq = cur.seq;
          state.lastSeqChange = now;
          state.errorMessage = '';
          if (cur.result) render(cur.result);
          setBadge('badgeCamera', 'Phone feed: live', 'ok');
        }
      } else if (!cur.has_frame) {
        setBadge('badgeCamera', 'Phone feed: waiting', 'warn');
        $('placeholder').textContent = 'Waiting for the phone to send frames. Open /camera on the phone and press Start Camera.';
        $('placeholder').classList.remove('hidden');
      } else if (now - state.lastSeqChange > 5000) {
        setBadge('badgeCamera', 'Phone feed: stale (no new frames)', 'warn');
      }
    } catch (e) {
      state.errorMessage = 'Lost connection while watching the phone feed.';
    }
    refreshAlert();
    if (state.watching) state.watchTimer = setTimeout(pollLatest, 700);
  }

  function startWatching() {
    if (state.running) stopCamera();
    state.watching = true;
    state.lastSeq = -1;
    state.lastSeqChange = Date.now();
    video.classList.add('hidden');
    remoteImg.classList.remove('hidden');
    $('btnWatch').textContent = 'Stop Watching';
    $('btnStart').disabled = true;
    setBadge('badgeCamera', 'Phone feed: waiting', 'warn');
    pollLatest();
  }

  function stopWatching() {
    state.watching = false;
    clearTimeout(state.watchTimer);
    if (state.remoteUrl) { URL.revokeObjectURL(state.remoteUrl); state.remoteUrl = null; }
    remoteImg.removeAttribute('src');
    remoteImg.classList.add('hidden');
    video.classList.remove('hidden');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    $('btnWatch').textContent = 'Watch Phone Feed';
    $('btnStart').disabled = false;
    $('placeholder').textContent = 'Camera is off. Press Start Camera, or Watch Phone Feed.';
    $('placeholder').classList.remove('hidden');
    setBadge('badgeCamera', 'Camera: off', 'idle');
    setBadge('badgeInference', 'Inference: –', 'idle');
  }

  // ---------------------------------------------------------------- init
  async function init() {
    try {
      const r = await fetch('/api/config', { cache: 'no-store' });
      if (r.ok) Object.assign(state.config, await r.json());
    } catch (e) { /* defaults are fine; health poll will report the problem */ }

    state.fps = parseFloat(recall('fps')) || state.config.capture_fps;
    state.width = parseInt(recall('width'), 10) || state.config.capture_width;
    const fpsSel = $('fpsSelect'), widthSel = $('widthSelect');
    if (![...fpsSel.options].some((o) => parseFloat(o.value) === state.fps)) fpsSel.add(new Option(String(state.fps), String(state.fps)));
    if (![...widthSel.options].some((o) => parseInt(o.value, 10) === state.width)) widthSel.add(new Option(state.width + ' px', String(state.width)));
    fpsSel.value = String(state.fps);
    widthSel.value = String(state.width);
    fpsSel.addEventListener('change', () => { state.fps = parseFloat(fpsSel.value); store('fps', state.fps); });
    widthSel.addEventListener('change', () => { state.width = parseInt(widthSel.value, 10); store('width', state.width); });

    $('btnStart').addEventListener('click', startCamera);
    $('btnStop').addEventListener('click', stopCamera);
    if (PAGE === 'dashboard') {
      $('btnWatch').addEventListener('click', () => (state.watching ? stopWatching() : startWatching()));
    }
    initVoice();
    pollHealth();
    setInterval(pollHealth, 4000);
  }

  init();
})();
