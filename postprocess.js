import { asciiFromCanvas } from "./ascii.js";

let videoEl  = null;
let offCanvas = null;
let offCtx   = null;
let asciiPre  = null;
let stageW   = 480;
let stageH   = 480;
let pixelSize = 8;
let enabled   = true;

const CHAR_ASPECT = 0.6; // monospace char width ÷ font size

function computeGrid() {
  const cols = Math.max(8, Math.round(stageW / (pixelSize * CHAR_ASPECT)));
  const rows = Math.max(4, Math.round(stageH / pixelSize));
  return { cols, rows };
}

function syncOffCanvas() {
  if (!offCanvas) return;
  const { cols, rows } = computeGrid();
  offCanvas.width  = cols;
  offCanvas.height = rows * 2; // ascii.js skips every other row → need 2× sample rows
}

function syncPreStyle() {
  if (!asciiPre) return;
  const { cols, rows } = computeGrid();
  asciiPre.style.fontSize   = pixelSize + "px";
  asciiPre.style.lineHeight = pixelSize + "px";
  // Scale to fill stage exactly, correcting for CHAR_ASPECT approximation
  const scaleX = stageW / (cols * pixelSize * CHAR_ASPECT);
  const scaleY = stageH / (rows * pixelSize);
  asciiPre.style.transform = `scale(${scaleX}, ${scaleY})`;
}

export function initPostProcess(video, stage) {
  videoEl = video;
  stageW  = stage.clientWidth  || 480;
  stageH  = stage.clientHeight || 480;

  offCanvas = document.createElement("canvas");
  offCtx    = offCanvas.getContext("2d");

  asciiPre = document.createElement("pre");
  asciiPre.className = "ascii-output";
  stage.appendChild(asciiPre);

  syncOffCanvas();
  syncPreStyle();
  videoEl.style.display = enabled ? "none" : "";
}

export function setPixelSize(size) {
  pixelSize = size;
  syncOffCanvas();
  syncPreStyle();
}

export function setEnabled(on) {
  enabled = on;
  if (asciiPre) asciiPre.style.display = on ? "" : "none";
  if (videoEl)  videoEl.style.display  = on ? "none" : "";
}

export function renderPostProcess() {
  if (!enabled || !videoEl?.videoWidth) return;
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  const crop = Math.min(vw, vh);
  const sx   = (vw - crop) / 2;
  const sy   = (vh - crop) / 2;
  // Mirror to match CSS scaleX(-1) on the video element
  offCtx.save();
  offCtx.translate(offCanvas.width, 0);
  offCtx.scale(-1, 1);
  offCtx.drawImage(videoEl, sx, sy, crop, crop, 0, 0, offCanvas.width, offCanvas.height);
  offCtx.restore();
  asciiFromCanvas(offCanvas, {
    contrast: 128,
    callback: (str) => { asciiPre.textContent = str; },
  });
}

export function resizePostProcess(w, h) {
  stageW = w;
  stageH = h;
  syncOffCanvas();
  syncPreStyle();
}
