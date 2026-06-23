const CHARACTER_SETS = {
  standard: " .:-=+*#%@",
  blocks: " ░▒▓█",
  detailed: " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
  minimal: " ·░█",
  binary: " 01",
  "letters-alphabet": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
  "letters-lowercase": "abcdefghijklmnopqrstuvwxyz",
  "letters-mixed": "AaBbCcDdEeFfGgHhIiJjKkLlMmNnOoPpQqRrSsTtUuVvWwXxYyZz",
  "letters-symbols": "@#$%&*+=-<>~",
};
const CHAR_ASPECT = 0.6; // monospace char width ÷ font size
const DEFAULT_OPTIONS = {
  brightness: 0,
  contrast: 1,
  invert: false,
  charset: "standard",
  customCharset: "",
  colorMode: "grayscale",
  customColor: "#ffffff",
  charOpacity: 0.9,
  charSpacingX: 1,
  charSpacingY: 1,
  maskAsAscii: false,
};

let videoEl     = null;
let offCanvas   = null;
let offCtx      = null;
let cameraCanvas = null;
let cameraCtx    = null;
let overlayCanvas = null;
let asciiCanvas = null;
let asciiCtx    = null;
let stageW      = 480;
let stageH      = 480;
let pixelSize   = 12;
let enabled     = true;
let options     = { ...DEFAULT_OPTIONS };

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function normalizeBrightness(value) {
  return clamp(Number(value) || 0, -100, 100);
}

function parseHexColor(hex) {
  const fallback = [255, 255, 255];
  if (typeof hex !== "string" || !/^#[0-9a-f]{6}$/i.test(hex)) {
    return fallback;
  }

  return [
    Number.parseInt(hex.slice(1, 3), 16),
    Number.parseInt(hex.slice(3, 5), 16),
    Number.parseInt(hex.slice(5, 7), 16),
  ];
}

function getActiveChars() {
  const raw = options.charset === "custom"
    ? options.customCharset
    : CHARACTER_SETS[options.charset];
  const chars = Array.from(raw || CHARACTER_SETS.standard);
  return chars.length > 0 ? chars : Array.from(CHARACTER_SETS.standard);
}

function processLuminance(r, g, b) {
  let luminance = 0.299 * r + 0.587 * g + 0.114 * b;
  luminance = (luminance - 128) * options.contrast + 128;
  luminance += options.brightness * 2;
  luminance = clamp(luminance, 0, 255);
  return options.invert ? 255 - luminance : luminance;
}

function resolveCharColor(r, g, b, luminance) {
  if (options.colorMode === "custom") {
    const [cr, cg, cb] = parseHexColor(options.customColor);
    const amount = luminance / 255;
    return `rgb(${Math.round(cr * amount)},${Math.round(cg * amount)},${Math.round(cb * amount)})`;
  }

  if (options.colorMode === "color") {
    return `rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
  }

  const gray = Math.round(luminance);
  return `rgb(${gray},${gray},${gray})`;
}

function computeGrid() {
  const cellW = pixelSize * CHAR_ASPECT * options.charSpacingX;
  const cellH = pixelSize * options.charSpacingY;
  const cols  = Math.max(8, Math.ceil(stageW / cellW));
  const rows  = Math.max(4, Math.ceil(stageH / cellH));
  return { cols, rows, cellW, cellH };
}

function syncOffCanvas() {
  if (!offCanvas) return;
  const { cols, rows } = computeGrid();
  offCanvas.width  = cols;
  offCanvas.height = rows;
  cameraCanvas.width = cols;
  cameraCanvas.height = rows;
}

function syncAsciiCanvas() {
  if (!asciiCanvas) return;
  asciiCanvas.width  = stageW;
  asciiCanvas.height = stageH;
}

function syncSourceVisibility() {
  if (asciiCanvas) {
    asciiCanvas.style.display = enabled ? "" : "none";
  }
  if (videoEl) {
    videoEl.style.display = enabled ? "none" : "";
  }
  if (overlayCanvas) {
    overlayCanvas.style.opacity = enabled && options.maskAsAscii ? "0" : "";
  }
}

export function initPostProcess(video, stage, overlay = null) {
  videoEl = video;
  overlayCanvas = overlay;
  stageW  = stage.clientWidth  || 480;
  stageH  = stage.clientHeight || 480;

  offCanvas = document.createElement("canvas");
  offCtx    = offCanvas.getContext("2d");
  cameraCanvas = document.createElement("canvas");
  cameraCtx    = cameraCanvas.getContext("2d");

  asciiCanvas    = document.createElement("canvas");
  asciiCanvas.id = "asciiCanvas";
  stage.appendChild(asciiCanvas);
  asciiCtx = asciiCanvas.getContext("2d");

  syncOffCanvas();
  syncAsciiCanvas();
  syncSourceVisibility();
}

export function setEnabled(on) {
  enabled = on;
  syncSourceVisibility();
}

export function setPixelSize(size) {
  pixelSize = size;
  syncOffCanvas();
}

export function setPostProcessOptions(nextOptions) {
  const nextContrast = Number(nextOptions.contrast ?? options.contrast);
  const nextOpacity = Number(nextOptions.charOpacity ?? options.charOpacity);
  const nextSpacingX = Number(nextOptions.charSpacingX ?? options.charSpacingX);
  const nextSpacingY = Number(nextOptions.charSpacingY ?? options.charSpacingY);

  options = {
    ...options,
    ...nextOptions,
    brightness: normalizeBrightness(nextOptions.brightness ?? options.brightness),
    contrast: clamp(Number.isFinite(nextContrast) ? nextContrast : 1, 0, 3),
    charOpacity: clamp(Number.isFinite(nextOpacity) ? nextOpacity : 0.9, 0, 1),
    charSpacingX: clamp(Number.isFinite(nextSpacingX) ? nextSpacingX : 1, 0.4, 2),
    charSpacingY: clamp(Number.isFinite(nextSpacingY) ? nextSpacingY : 1, 0.5, 2),
  };
  syncOffCanvas();
  syncSourceVisibility();
}

export function renderPostProcess() {
  if (!enabled || !videoEl?.videoWidth) return;

  const vw   = videoEl.videoWidth;
  const vh   = videoEl.videoHeight;
  const crop = Math.min(vw, vh);
  const sx   = (vw - crop) / 2;
  const sy   = (vh - crop) / 2;

  cameraCtx.clearRect(0, 0, cameraCanvas.width, cameraCanvas.height);
  cameraCtx.save();
  cameraCtx.translate(cameraCanvas.width, 0);
  cameraCtx.scale(-1, 1);
  cameraCtx.drawImage(videoEl, sx, sy, crop, crop, 0, 0, cameraCanvas.width, cameraCanvas.height);
  cameraCtx.restore();

  if (options.maskAsAscii && overlayCanvas) {
    cameraCtx.drawImage(overlayCanvas, 0, 0, cameraCanvas.width, cameraCanvas.height);
  }

  const { cols, rows, cellW, cellH } = computeGrid();
  const cameraPixels = cameraCtx.getImageData(0, 0, cols, rows).data;

  asciiCtx.fillStyle = "#0c0a08";
  asciiCtx.fillRect(0, 0, stageW, stageH);
  asciiCtx.font         = `${pixelSize}px monospace`;
  asciiCtx.textBaseline = "top";
  asciiCtx.globalAlpha  = options.charOpacity;
  const chars = getActiveChars();

  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const i = (row * cols + col) * 4;
      const r = cameraPixels[i];
      const g = cameraPixels[i + 1];
      const b = cameraPixels[i + 2];
      const luminance = processLuminance(r, g, b);
      const brightness = luminance / 255;
      const charIdx = Math.round(brightness * (chars.length - 1));

      asciiCtx.fillStyle = resolveCharColor(r, g, b, luminance);
      asciiCtx.globalAlpha = options.charOpacity;
      asciiCtx.fillText(chars[charIdx], col * cellW, row * cellH);
    }
  }

  asciiCtx.globalAlpha = 1;
}

export function resizePostProcess(w, h) {
  stageW = w;
  stageH = h;
  syncOffCanvas();
  syncAsciiCanvas();
}
