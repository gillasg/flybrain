// Scene 2 — Neural Twins: two layered model towers and the routed latent bridge.
// Layer counts, routed layers, gates, margins and probe scores are read from the
// real neural-twins l4-run2 / l4-run3 metrics artifacts at runtime.

import * as THREE from 'three';

const ARCH_FALLBACK = {
  'Qwen/Qwen3-4B': 36,
  'google/gemma-3-4b-it': 34,
  'microsoft/Phi-4-mini-instruct': 32,
};

const H = 4.4;
const A_X = -1.5;
const B_X = 1.5;
const LINK_COLOR = new THREE.Color(0xd9a95e);
const CUT_COLOR = new THREE.Color(0x6d7583);
const DONOR_COLOR = new THREE.Color(0xf0c07a);

function textSprite(text, { color = '#cfd8e6', size = 34, scale = 2.6, weight = 500 } = {}) {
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

function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

function num(v) {
  return Number.isFinite(Number(v)) ? Number(v) : null;
}

function layerCount(info, model, key) {
  const direct = num(info?.[key]);
  if (direct) return { count: direct, fallback: false };
  const arch = ARCH_FALLBACK[model];
  return { count: arch || 32, fallback: true };
}

export class TwinsScene {
  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x090b10);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.views = {
      reset: { pos: [5.3, 3.4, 7.1], target: [0, 2.2, 0] },
      top: { pos: [0, 8.6, 0.02], target: [0, 2.2, 0] },
      side: { pos: [8.4, 2.5, 0], target: [0, 2.2, 0] },
      front: { pos: [0, 2.5, 8.6], target: [0, 2.2, 0] },
    };
    this.minDistance = 3.2;
    this.maxDistance = 20;
    this.state = 'link';
    this.mix = { cut: 0, donor: 0 };
    this.target = { cut: 0, donor: 0 };
    this.arcs = [];
    this.marks = [];
    this.highlights = [];
    this.notes = [];
  }

  _clear() {
    const kill = (obj) => {
      obj.traverse?.((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) {
          const mats = Array.isArray(o.material) ? o.material : [o.material];
          for (const m of mats) {
            if (m.map) m.map.dispose();
            m.dispose();
          }
        }
      });
    };
    kill(this.group);
    this.group.clear();
    this.arcs = [];
    this.marks = [];
    this.highlights = [];
    this.notes = [];
  }

  build(entry) {
    this._clear();
    const run = entry.data;
    const key = entry.key;
    const info = run.load_info || {};
    const bridge = run.bridge || {};
    const a = layerCount(info, info.twin_a, 'n_layers_a');
    const b = layerCount(info, info.twin_b, 'n_layers_b');
    const nA = Math.round(a.count);
    const nB = Math.round(b.count);
    const hA = num(info.hidden_a) || bridge.d_a || 2560;
    const hB = num(info.hidden_b) || bridge.d_b || 2560;
    const routed = Array.isArray(bridge.routed_layers) && bridge.routed_layers.length
      ? bridge.routed_layers.map(Number)
      : [21, 27];
    const gates = Array.isArray(run.gates_final) ? run.gates_final.map(Number) : [0.05, 0.05, 0.05, 0.05];
    const loraLayers = new Set((run.lora?.layers || []).map(Number));
    const dmargin = num(run.mean_delta_margin_last50) ?? num(run.suite4_readability?.mean_delta_margin_link_on) ?? 0;

    const wA = clamp(0.94 * Math.sqrt(hA / 2560), 0.78, 1.12);
    const wB = clamp(0.94 * Math.sqrt(hB / 2560), 0.78, 1.12);
    const depth = 1.02;
    const baseY = 0.14;
    const layerY = (n, layer) => baseY + ((layer + 0.5) / n) * H;

    const shortModel = (m) => String(m || '').replace(/^(Qwen|google|microsoft)\//, '');

    const addTower = (n, hidden, x, width, warm) => {
      const edges = new THREE.Color(warm ? 0xc7a97d : 0x8fa2bb);
      const spacing = H / n;
      const thick = spacing * 0.66;
      const baseFill = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.03, depthWrite: false });
      const loraFill = new THREE.MeshBasicMaterial({ color: 0xd9b070, transparent: true, opacity: 0.045, depthWrite: false });
      const routedFill = new THREE.MeshBasicMaterial({ color: 0xdfa14a, transparent: true, opacity: 0.08, depthWrite: false });
      const baseLine = new THREE.LineBasicMaterial({ color: edges, transparent: true, opacity: 0.13 });
      const loraLine = new THREE.LineBasicMaterial({ color: 0xb8925a, transparent: true, opacity: 0.42 });
      const routedLine = new THREE.LineBasicMaterial({ color: 0xdfa14a, transparent: true, opacity: 0.9 });
      const corners = [
        [-width / 2, -depth / 2],
        [width / 2, -depth / 2],
        [width / 2, depth / 2],
        [-width / 2, depth / 2],
      ];
      for (let i = 0; i < n; i += 1) {
        const y = baseY + (i + 0.5) * spacing;
        const isRouted = routed.includes(i);
        const isLora = loraLayers.has(i);
        const box = new THREE.BoxGeometry(width, thick, depth);
        const mesh = new THREE.Mesh(box, isRouted ? routedFill : (isLora ? loraFill : baseFill));
        mesh.position.set(x, y, 0);
        this.group.add(mesh);

        const yTop = y + thick / 2 + 0.002;
        const plate = new THREE.BufferGeometry().setFromPoints(
          corners.map(([cx, cz]) => new THREE.Vector3(x + cx, yTop, cz))
        );
        const outline = new THREE.LineLoop(plate, isRouted ? routedLine : (isLora ? loraLine : baseLine));
        this.group.add(outline);
      }
      // corner rails + base plate outline
      const railPts = [];
      for (const [cx, cz] of corners) {
        railPts.push(new THREE.Vector3(x + cx, baseY, cz), new THREE.Vector3(x + cx, baseY + H, cz));
      }
      const railGeo = new THREE.BufferGeometry().setFromPoints(railPts);
      this.group.add(new THREE.LineSegments(railGeo, new THREE.LineBasicMaterial({
        color: edges, transparent: true, opacity: 0.1,
      })));
      const baseGeo = new THREE.BufferGeometry().setFromPoints(
        corners.map(([cx, cz]) => new THREE.Vector3(x + cx, baseY, cz))
      );
      this.group.add(new THREE.LineLoop(baseGeo, new THREE.LineBasicMaterial({
        color: edges, transparent: true, opacity: 0.2,
      })));
    };

    addTower(nA, hA, A_X, wA, false);
    addTower(nB, hB, B_X, wB, true);

    const labelA = textSprite(`TWIN A · ${shortModel(info.twin_a) || 'Qwen3-4B'} · ${nA}L`, {
      color: '#cfd8e6', scale: 1.85, size: 27,
    });
    labelA.position.set(A_X, baseY + H + 0.36, 0);
    this.group.add(labelA);
    const loraTag = loraLayers.size ? ' + LoRA' : '';
    const labelB = textSprite(`TWIN B · ${shortModel(info.twin_b) || 'Gemma-3-4B'}${loraTag} · ${nB}L`, {
      color: '#e6cfa8', scale: 2.2, size: 27,
    });
    labelB.position.set(B_X, baseY + H + 0.36, 0);
    this.group.add(labelB);

    // routed-layer tick labels
    for (const layer of routed) {
      if (layer >= nA) continue;
      const t = textSprite(`L${layer}`, { color: '#77839a', scale: 0.36, size: 24 });
      t.position.set(A_X - wA / 2 - 0.34, layerY(nA, layer), 0);
      this.group.add(t);
    }

    // bridge arcs
    const dmNorm = clamp(Math.log1p(Math.abs(dmargin)) / Math.log1p(30), 0.08, 1);
    const radius = 0.014 + 0.042 * dmNorm;
    for (let i = 0; i < routed.length; i += 1) {
      const layer = routed[i];
      if (layer >= nA || layer >= nB) continue;
      const yA = layerY(nA, layer);
      const yB = layerY(nB, layer);
      for (let dir = 0; dir < 2; dir += 1) {
        const gate = Math.abs(gates[i * 2 + dir] ?? 0.05);
        const aToB = dir === 0;
        const sx = aToB ? A_X + wA / 2 : B_X - wB / 2;
        const ex = aToB ? B_X - wB / 2 : A_X + wA / 2;
        const sy = aToB ? yA : yB;
        const ey = aToB ? yB : yA;
        const z = (aToB ? -0.075 : 0.075);
        const start = new THREE.Vector3(sx, sy, z);
        const end = new THREE.Vector3(ex, ey, z);
        const archY = Math.max(sy, ey) + 0.72 + 0.18 * i;
        const cp1 = new THREE.Vector3((sx + ex) / 2, archY, z * 2.2);
        const cp2 = new THREE.Vector3((sx + ex) / 2, archY, z * 2.2);
        const curve = new THREE.CubicBezierCurve3(start, cp1, cp2, end);
        const g = new THREE.TubeGeometry(curve, 46, radius, 8, false);
        const base = aToB ? LINK_COLOR.clone() : new THREE.Color(0x9aa8ba);
        const mat = new THREE.MeshBasicMaterial({
          color: base.clone(),
          transparent: true,
          opacity: 0.2 + 0.66 * clamp(gate / 0.45, 0, 1),
          depthWrite: false,
        });
        const tube = new THREE.Mesh(g, mat);
        tube.renderOrder = 2;
        this.group.add(tube);

        const cone = new THREE.ConeGeometry(0.038, 0.11, 8);
        const coneMat = new THREE.MeshBasicMaterial({ color: base.clone(), transparent: true, opacity: 0.8, depthWrite: false });
        const arrow = new THREE.Mesh(cone, coneMat);
        const t = 0.86;
        arrow.position.copy(curve.getPoint(t));
        const tan = curve.getTangent(t).normalize();
        arrow.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tan);
        arrow.renderOrder = 3;
        this.group.add(arrow);

        const mark = new THREE.Group();
        const p = curve.getPoint(0.5);
        const s = 0.085;
        const mg = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(p.x - s, p.y - s, p.z + 0.01),
          new THREE.Vector3(p.x + s, p.y + s, p.z + 0.01),
          new THREE.Vector3(p.x - s, p.y + s, p.z + 0.01),
          new THREE.Vector3(p.x + s, p.y - s, p.z + 0.01),
        ]);
        const mm = new THREE.LineBasicMaterial({ color: 0xd98a7a, transparent: true, opacity: 0 });
        const cross = new THREE.LineSegments(mg, mm);
        cross.renderOrder = 4;
        mark.add(cross);
        mark.visible = false;
        this.group.add(mark);

        this.arcs.push({
          layer,
          dir,
          aToB,
          gate,
          tube,
          arrow,
          mark,
          baseColor: base,
          baseOpacity: mat.opacity,
          z,
          phase: i * 0.8 + dir * 1.7,
        });
        this.marks.push(mark);
      }
    }

    // donor highlight cages
    for (const [x, w] of [[A_X, wA], [B_X, wB]]) {
      const box = new THREE.BoxGeometry(w + 0.14, H + 0.2, depth + 0.14);
      const cage = new THREE.LineSegments(
        new THREE.EdgesGeometry(box),
        new THREE.LineBasicMaterial({ color: 0xf0c07a, transparent: true, opacity: 0 })
      );
      cage.position.set(x, baseY + H / 2, 0);
      cage.visible = false;
      this.group.add(cage);
      this.highlights.push(cage);
    }

    const fallback = a.fallback || b.fallback;
    this.notes = {
      fallback,
      fallbackText: fallback ? 'layer count from documented model architecture (metrics lacked n_layers)' : '',
      layersA: nA,
      layersB: nB,
      hiddenA: hA,
      hiddenB: hB,
      routed,
      gates,
      dmargin,
      loraCount: loraLayers.size,
    };
    this.entry = entry;
    this.applyState(true);
    return this;
  }

  setState(state) {
    this.state = state;
    this.target.cut = state === 'cut' ? 1 : 0;
    this.target.donor = state === 'donor' ? 1 : 0;
    this.applyState(false);
  }

  applyState(instant = false) {
    if (instant) {
      this.mix.cut = this.target.cut;
      this.mix.donor = this.target.donor;
    }
    this._paintArcs();
  }

  _paintArcs() {
    const { cut, donor } = this.mix;
    const tmp = new THREE.Color();
    for (const arc of this.arcs) {
      const mat = arc.tube.material;
      // donor swap: lanes trade sides, brightness rises
      const lane = arc.z * (1 - 2 * donor);
      arc.tube.position.z = lane - arc.z;
      arc.arrow.position.z = lane - arc.z;
      arc.mark.position.z = lane - arc.z;

      tmp.copy(arc.baseColor).lerp(CUT_COLOR, cut).lerp(DONOR_COLOR, donor * 0.8);
      mat.color.copy(tmp);
      arc.arrow.material.color.copy(tmp);

      const o = arc.baseOpacity * (1 - 0.9 * cut) * (1 + 0.28 * donor);
      mat.opacity = clamp(o, 0.02, 0.98);
      arc.arrow.material.opacity = clamp((0.55 + 0.35 * donor) * (1 - 0.92 * cut), 0.02, 0.98);

      arc.mark.visible = cut > 0.02;
      arc.mark.children[0].material.opacity = clamp(cut * 0.95, 0, 0.95);
    }
    for (const cage of this.highlights) {
      cage.visible = donor > 0.02;
      cage.material.opacity = clamp(donor * 0.55, 0, 0.55);
    }
  }

  update(dt) {
    let changed = false;
    for (const key of ['cut', 'donor']) {
      const delta = this.target[key] - this.mix[key];
      if (Math.abs(delta) > 0.001) {
        this.mix[key] += delta * (1 - Math.exp(-dt * 7));
        changed = true;
      } else if (this.mix[key] !== this.target[key]) {
        this.mix[key] = this.target[key];
        changed = true;
      }
    }
    if (changed) this._paintArcs();
  }
}
