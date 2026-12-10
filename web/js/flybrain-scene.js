// Scene 1 — Flybrain: 5,000 real FlyWire neurons, intensity-ramped point cloud.
// Positions come from reports/sample-frames.json (Springer soma xyz, native nm),
// centred on the subsample centroid and scaled to a unit view volume.

import * as THREE from 'three';
import { intensityRamp, MUTED_RGB, SPIKE_THRESHOLD, saeFeatureRgb } from './colors.js';

const Z_EXAGGERATION = 8; // display-only; noted in the source line

function pointTexture() {
  const c = document.createElement('canvas');
  c.width = 32;
  c.height = 32;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(16, 16, 0, 16, 16, 15);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.55, 'rgba(255,255,255,0.9)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 32, 32);
  return new THREE.CanvasTexture(c);
}

function ringTexture() {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  ctx.strokeStyle = 'rgba(223,161,74,0.95)';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(32, 32, 26, 0, Math.PI * 2);
  ctx.stroke();
  ctx.strokeStyle = 'rgba(255,246,232,0.7)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(32, 32, 31, 0, Math.PI * 2);
  ctx.stroke();
  return new THREE.CanvasTexture(c);
}

export class FlybrainScene {
  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x090b10);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.raycaster = new THREE.Raycaster();
    this.raycaster.params.Points.threshold = 0.014;
    this.muted = new Set();
    // Colour mode: 'regions' (intensity ramp, the shipped behaviour) or
    // 'sae' (categorical colour by each neuron's top SAE feature).
    this.colorMode = 'regions';
    this.sae = null; // attached later via attachSae(); null = no SAE data
    this.mutedFeatures = new Set();
    this.selected = -1;
    this.frameIndex = 0;
    this.views = {
      reset: { pos: [1.35, 1.02, 1.78], target: [0, 0, 0] },
      top: { pos: [0, 2.75, 0.001], target: [0, 0, 0] },
      side: { pos: [2.65, 0.22, 0], target: [0, 0, 0] },
      front: { pos: [0, 0.22, 2.65], target: [0, 0, 0] },
    };
    this.minDistance = 0.55;
    this.maxDistance = 8;
    this.info = null;
  }

  build(payload) {
    const { data } = payload;
    this.data = data;
    const s = data.subsample;
    const n = s.positions_xyz.length;
    this.n = n;
    this.rootIds = s.root_ids;
    this.regions = s.cell_types;
    this.positions = new Float32Array(n * 3);
    this.colors = new Float32Array(n * 3);

    const xs = new Float32Array(n);
    const ys = new Float32Array(n);
    const zs = new Float32Array(n);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < n; i += 1) {
      const p = s.positions_xyz[i];
      const x = Number(p[0]);
      const y = Number(p[1]);
      const z = Number(p[2]);
      xs[i] = x; ys[i] = y; zs[i] = z;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const cz = (minZ + maxZ) / 2;
    const scale = 2 / Math.max(maxX - minX, maxY - minY, 1e-6);
    // World mapping: x lateral, z anterior→depth, z native vertical→up (exaggerated).
    for (let i = 0; i < n; i += 1) {
      this.positions[i * 3] = (xs[i] - cx) * scale;
      this.positions[i * 3 + 1] = (zs[i] - cz) * scale * Z_EXAGGERATION;
      this.positions[i * 3 + 2] = -(ys[i] - cy) * scale;
    }

    this.regionCounts = new Map();
    for (const r of this.regions) this.regionCounts.set(r, (this.regionCounts.get(r) || 0) + 1);

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    this.colorAttr = new THREE.BufferAttribute(this.colors, 3);
    geo.setAttribute('color', this.colorAttr);
    geo.computeBoundingSphere();

    this.material = new THREE.PointsMaterial({
      size: 0.015,
      vertexColors: true,
      sizeAttenuation: true,
      map: pointTexture(),
      transparent: true,
      alphaTest: 0.06,
      depthWrite: true,
      opacity: 0.98,
    });
    this.points = new THREE.Points(geo, this.material);
    this.points.frustumCulled = false;
    this.group.add(this.points);

    const selTex = ringTexture();
    this.selection = new THREE.Sprite(new THREE.SpriteMaterial({
      map: selTex,
      transparent: true,
      depthTest: false,
      opacity: 0.95,
    }));
    this.selection.scale.set(0.055, 0.055, 1);
    this.selection.visible = false;
    this.selection.renderOrder = 5;
    this.scene.add(this.selection);

    this.info = {
      n,
      frames: data.frames.length,
      zExaggeration: Z_EXAGGERATION,
      schema: data.schema,
    };
    this.setFrame(0);
    return this;
  }

  regionRows() {
    return [...this.regionCounts.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([name, count]) => ({ name, count, muted: this.muted.has(name) }));
  }

  // ---------- SAE functional assemblies ----------
  // The sae payload is already joined to the viewer's 5,000 neurons by
  // exact root_id (see loadSae in data.js): perNeuron[i] is null when the
  // neuron has no SAE assignment, otherwise { featureId, loading,
  // contribution }. Attaching is cheap and never rebuilds the cloud.
  attachSae(sae) {
    this.sae = sae || null;
    if (!this.sae) {
      if (this.colorMode === 'sae') this.colorMode = 'regions';
      this.mutedFeatures.clear();
      this._paint();
      return null;
    }
    this.featureCounts = new Map();
    for (const p of this.sae.perNeuron) {
      if (!p) continue;
      this.featureCounts.set(p.featureId, (this.featureCounts.get(p.featureId) || 0) + 1);
    }
    this._paint();
    return this.sae;
  }

  hasSae() {
    return Boolean(this.sae);
  }

  setColorMode(mode) {
    if (mode === 'sae' && !this.sae) mode = 'regions';
    this.colorMode = mode === 'sae' ? 'sae' : 'regions';
    // Slightly larger points in SAE mode: 83 similar-muted categorical
    // hues need the pixels to stay legible. Intensity mode keeps the
    // shipped size. Picking threshold is unaffected (raycast, not pixels).
    if (this.material) this.material.size = this.colorMode === 'sae' ? 0.021 : 0.015;
    this._paint();
    return this.colorMode;
  }

  featureMeta(featureId) {
    return this.sae ? this.sae.featureById.get(featureId) || null : null;
  }

  featureLabelled(featureId) {
    const m = this.featureMeta(featureId);
    return Boolean(m && (m.dominant_cell_type || m.dominant_super_class));
  }

  featureRows() {
    if (!this.sae) return [];
    return [...this.featureCounts.entries()]
      .sort((a, b) => (b[1] - a[1]) || (a[0] - b[0]))
      .map(([featureId, count]) => {
        const meta = this.featureMeta(featureId);
        return {
          featureId,
          count,
          muted: this.mutedFeatures.has(featureId),
          labelled: this.featureLabelled(featureId),
          dominantCellType: meta?.dominant_cell_type ?? null,
          dominantSuperClass: meta?.dominant_super_class ?? null,
          purity: meta?.purity_super_class ?? null,
          weightedPurity: meta?.weighted_purity_super_class ?? null,
          meanActivation: meta?.mean_activation ?? null,
        };
      });
  }

  setFeatureMuted(featureId, muted) {
    if (muted) this.mutedFeatures.add(featureId);
    else this.mutedFeatures.delete(featureId);
    this._paint();
  }

  isFeatureMuted(featureId) {
    return this.mutedFeatures.has(featureId);
  }

  mutedFeatureCount() {
    let total = 0;
    for (const f of this.mutedFeatures) total += this.featureCounts?.get(f) || 0;
    return total;
  }

  clearFeatureMutes() {
    this.mutedFeatures.clear();
    this._paint();
  }

  saeForNeuron(i) {
    if (!this.sae) return null;
    const p = this.sae.perNeuron[i];
    if (!p) return null;
    const meta = this.featureMeta(p.featureId);
    return {
      ...p,
      labelled: this.featureLabelled(p.featureId),
      dominantCellType: meta?.dominant_cell_type ?? null,
      dominantSuperClass: meta?.dominant_super_class ?? null,
      purity: meta?.purity_super_class ?? null,
      weightedPurity: meta?.weighted_purity_super_class ?? null,
      monosemanticity: meta?.monosemanticity ?? null,
      meanActivation: meta?.mean_activation ?? null,
      featureMuted: this.mutedFeatures.has(p.featureId),
    };
  }

  setMuted(region, muted) {
    if (muted) this.muted.add(region);
    else this.muted.delete(region);
    this._paint();
  }

  isMuted(region) {
    return this.muted.has(region);
  }

  mutedCount() {
    let total = 0;
    for (const r of this.muted) total += this.regionCounts.get(r) || 0;
    return total;
  }

  mutedActiveCount() {
    if (!this.muted.size && !this.mutedFeatures.size) return 0;
    const inten = this.data.frames[this.frameIndex].intensities;
    let total = 0;
    for (let i = 0; i < this.n; i += 1) {
      const regionMuted = this.muted.has(this.regions[i]);
      const p = this.sae?.perNeuron[i];
      const featureMuted = Boolean(p && this.mutedFeatures.has(p.featureId));
      if ((regionMuted || featureMuted) && inten[i] >= SPIKE_THRESHOLD) total += 1;
    }
    return total;
  }

  setFrame(index) {
    this.frameIndex = Math.max(0, Math.min(index, this.data.frames.length - 1));
    this._paint();
  }

  _paint() {
    const inten = this.data.frames[this.frameIndex].intensities;
    const col = this.colors;
    const saeMode = this.colorMode === 'sae' && this.sae;
    for (let i = 0; i < this.n; i += 1) {
      let r;
      let g;
      let b;
      const p = saeMode ? this.sae.perNeuron[i] : null;
      const featureMuted = Boolean(p && this.mutedFeatures.has(p.featureId));
      if (this.muted.has(this.regions[i]) || featureMuted) {
        // Lesioned in either colouring. In SAE mode a region mute reads
        // slightly dimmer than a feature mute so the two stay tellable
        // apart in the legend counts; both are near-black slate.
        [r, g, b] = MUTED_RGB;
        if (saeMode && featureMuted && !this.muted.has(this.regions[i])) {
          r *= 0.45; g *= 0.45; b *= 0.45;
        }
      } else if (saeMode) {
        // Static per-neuron assembly colour; intensity no longer drives
        // colour in this mode (the inspector still shows it). Neurons
        // with no SAE assignment fall back to the dim intensity slate.
        if (p) {
          [r, g, b] = saeFeatureRgb(p.featureId, this.featureLabelled(p.featureId));
        } else {
          [r, g, b] = intensityRamp(inten[i]);
          r *= 0.45; g *= 0.45; b *= 0.45;
        }
      } else {
        [r, g, b] = intensityRamp(inten[i]);
      }
      col[i * 3] = r;
      col[i * 3 + 1] = g;
      col[i * 3 + 2] = b;
    }
    this.colorAttr.needsUpdate = true;
    this._placeSelection();
  }

  _placeSelection() {
    if (this.selected < 0 || this.selected >= this.n) {
      this.selection.visible = false;
      return;
    }
    this.selection.visible = true;
    this.selection.position.set(
      this.positions[this.selected * 3],
      this.positions[this.selected * 3 + 1],
      this.positions[this.selected * 3 + 2]
    );
  }

  selectNeuron(index) {
    this.selected = index >= 0 && index < this.n ? index : -1;
    this._placeSelection();
    return this.neuronInfo();
  }

  neuronInfo() {
    if (this.selected < 0) return null;
    const i = this.selected;
    const frame = this.data.frames[this.frameIndex];
    const value = Number(frame.intensities[i]);
    const sae = this.saeForNeuron(i);
    return {
      index: i,
      rootId: String(this.rootIds[i]),
      region: this.regions[i],
      intensity: value,
      active: value >= SPIKE_THRESHOLD,
      frame: this.frameIndex,
      frameStep: frame.step,
      muted: this.muted.has(this.regions[i]) || Boolean(sae?.featureMuted),
      regionMuted: this.muted.has(this.regions[i]),
      featureMuted: Boolean(sae?.featureMuted),
      sae,
    };
  }

  pick(ndcX, ndcY, camera) {
    this.raycaster.setFromCamera({ x: ndcX, y: ndcY }, camera);
    const hits = this.raycaster.intersectObject(this.points, false);
    if (!hits.length) return -1;
    return hits[0].index;
  }

  frameSummary() {
    const f = this.data.frames[this.frameIndex];
    return {
      index: this.frameIndex,
      total: this.data.frames.length,
      step: f.step,
      wall: f.wall_s,
      spikes: f.n_spikes_step,
      activeFraction: f.active_fraction_step,
    };
  }

  update() {}
}
