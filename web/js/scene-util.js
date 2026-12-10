// Shared 3D helpers for the LoopScope and Continuous-SLM scenes.
// Pure presentation helpers: no data lives here.

import * as THREE from 'three';

export function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

export function lerp(a, b, k) {
  return a + (b - a) * k;
}

export function textSprite(text, { color = '#cfd8e6', size = 30, scale = 1.6, weight = 500 } = {}) {
  const pad = 16;
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  const font = `${weight} ${size}px Inter, system-ui, -apple-system, "Segoe UI", sans-serif`;
  ctx.font = font;
  const w = Math.ceil(ctx.measureText(text).width) + pad * 2;
  const h = size + pad * 2;
  c.width = w;
  c.height = h;
  const g = c.getContext('2d');
  g.font = font;
  g.textBaseline = 'middle';
  g.fillStyle = color;
  g.fillText(text, pad, h / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  const aspect = w / h;
  sprite.scale.set(scale, scale / aspect, 1);
  sprite.renderOrder = 10;
  return sprite;
}

export function dotTexture() {
  const c = document.createElement('canvas');
  c.width = 32;
  c.height = 32;
  const ctx = c.getContext('2d');
  const grd = ctx.createRadialGradient(16, 16, 0, 16, 16, 15);
  grd.addColorStop(0, 'rgba(255,255,255,1)');
  grd.addColorStop(0.45, 'rgba(255,255,255,.95)');
  grd.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = grd;
  ctx.fillRect(0, 0, 32, 32);
  return new THREE.CanvasTexture(c);
}

export function ringTexture(rgb = '223,161,74', width = 3) {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  ctx.strokeStyle = `rgba(${rgb},0.95)`;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.arc(32, 32, 26, 0, Math.PI * 2);
  ctx.stroke();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// Deep-slate → steel → amber → white-hot. Perceptually ordered, no rainbow.
const RAMP = [
  [0.13, 0.21, 0.32],
  [0.30, 0.43, 0.58],
  [0.67, 0.60, 0.40],
  [0.87, 0.63, 0.30],
  [0.97, 0.80, 0.52],
  [1.00, 0.96, 0.88],
];

export function rampRgb(t, out = [0, 0, 0]) {
  const x = clamp(t, 0, 1) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  const k = x - i;
  const a = RAMP[i];
  const b = RAMP[i + 1];
  out[0] = lerp(a[0], b[0], k);
  out[1] = lerp(a[1], b[1], k);
  out[2] = lerp(a[2], b[2], k);
  return out;
}

export function rampColor(t) {
  const [r, g, b] = rampRgb(t);
  return new THREE.Color(r, g, b);
}
