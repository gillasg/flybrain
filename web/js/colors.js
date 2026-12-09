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

export function rampCss(value) {
  const [r, g, b] = intensityRamp(value);
  return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
}
