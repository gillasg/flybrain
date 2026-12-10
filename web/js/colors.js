// Scientific intensity ramp: silent cool slate → warm amber → white.
// No rainbow, no neon. Values are the real export_frame intensities in [0, 1].

const STOPS = [
  [0.00, [40, 50, 64]],
  [0.30, [82, 100, 122]],
  [0.55, [152, 134, 106]],
  [0.75, [210, 160, 88]],
  [0.90, [240, 196, 132]],
  [1.00, [255, 250, 240]],
];

const GAMMA = 1.15;
export const MUTED_RGB = [0.055, 0.065, 0.082];
export const SPIKE_THRESHOLD = 0.995;

export function intensityRamp(value) {
  let t = Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
  t = Math.pow(t, GAMMA);
  let lo = STOPS[0];
  let hi = STOPS[STOPS.length - 1];
  for (let i = 1; i < STOPS.length; i += 1) {
    if (t <= STOPS[i][0]) {
      lo = STOPS[i - 1];
      hi = STOPS[i];
      break;
    }
  }
  const span = hi[0] - lo[0] || 1;
  const k = (t - lo[0]) / span;
  const out = [0, 0, 0];
  for (let c = 0; c < 3; c += 1) {
    out[c] = (lo[1][c] + (hi[1][c] - lo[1][c]) * k) / 255;
  }
  return out;
}

// ---------- SAE functional assemblies ----------
// Muted categorical palette for colour-by-top-SAE-feature. Colours are
// derived deterministically from the feature id (Knuth-hash hue at capped
// saturation/lightness) so the same feature always gets the same
// muted colour without storing a 3,584-entry table. Features with no
// dominant super-class / cell-type label in the Track 5 metadata (the
// engaged-neuron purity set is empty for them) get a neutral slate grey so
// they never masquerade as a labelled assembly; the legend and inspector
// say so explicitly.
export const SAE_UNLABELLED_RGB = [0.36, 0.39, 0.45];

function hslToRgb(h, s, l) {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let r = 0, g = 0, b = 0;
  if (h < 60) { r = c; g = x; }
  else if (h < 120) { r = x; g = c; }
  else if (h < 180) { g = c; b = x; }
  else if (h < 240) { g = x; b = c; }
  else if (h < 300) { r = x; b = c; }
  else { r = c; b = x; }
  return [r + m, g + m, b + m];
}

export function saeFeatureRgb(featureId, labelled = true) {
  if (!labelled || !Number.isFinite(featureId)) return [...SAE_UNLABELLED_RGB];
  const id = Math.trunc(featureId);
  // Knuth multiplicative hash → hue: golden-angle walks cluster badly for
  // consecutive-ish ids, which is exactly the large-assignment regime here.
  const hue = ((Math.imul(id + 0x9e37, 2654435761) >>> 0) % 3600) / 10;
  const sat = 0.34 + ((id * 37) % 10) * 0.018; // 0.34–0.50, muted
  const lig = 0.54 + ((id * 53) % 10) * 0.014; // 0.54–0.666, muted
  return hslToRgb(hue, Math.min(0.5, sat), Math.min(0.67, lig));
}

export function saeFeatureCss(featureId, labelled = true) {
  const [r, g, b] = saeFeatureRgb(featureId, labelled);
  return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
}

export function rampCss(value) {
  const [r, g, b] = intensityRamp(value);
  return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
}
