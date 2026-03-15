// ascii.js
// Adapted from ascii-camera by Andrei Gheorghe
// https://github.com/idevelop/ascii-camera
// License: MIT

const CHARS = " .,:;i1tfLCG08@".split("");

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function asciiFromCanvas(canvas, options = {}) {
  const contrast = options.contrast ?? 128;
  const callback = options.callback ?? (() => {});

  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const factor = (259 * (contrast + 255)) / (255 * (259 - contrast));
  const pixels = ctx.getImageData(0, 0, w, h).data;

  let out = "";
  for (let y = 0; y < h; y += 2) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const r = clamp(Math.floor((pixels[i]     - 128) * factor) + 128, 0, 255);
      const g = clamp(Math.floor((pixels[i + 1] - 128) * factor) + 128, 0, 255);
      const b = clamp(Math.floor((pixels[i + 2] - 128) * factor) + 128, 0, 255);
      const brightness = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
      out += CHARS[(CHARS.length - 1) - Math.round(brightness * (CHARS.length - 1))];
    }
    out += "\n";
  }

  callback(out);
}
