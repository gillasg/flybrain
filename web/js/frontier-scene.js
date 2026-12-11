// Scene 5 — LoopScope Phase 5: the loop-count wall, adaptive per-token
// halting and the accuracy-vs-speed frontier.
//
// Every number on screen is read from loopscope/reports/phase5-metrics.json
// (compact payload: loopscope/reports/phase5-frontier-frames.json). Nothing is
// synthesised; the only schematic element is the panel layout itself.
//
//  - left panel:   held-out n=100 contains per condition, bars + 95% CI
//  - middle panel: selection-set halting sweep, exit rate and contains vs the
//                  loop-1 entropy threshold (H2 / H3 toggled in the dock)
//  - right panel:  held-out accuracy vs measured wall clock, with the
//                  stock-loop-2 "beat both axes" crosshair
//  - bottom:       caveat HUD (preregistered protocol + honest negatives)

import * as THREE from 'three';
import { clamp, textSprite } from './scene-util.js';

const PANEL_W = 1.9;
const PANEL_H = 1.42;
// Offset left so the wall clears the right-hand readout panel and the dock.
const PANELS = [-2.6, -0.63, 1.34];

function hexColor(v, fallback = 0x74b39a) {
  if (typeof v === 'number') return v;
  if (typeof v === 'string' && v.startsWith('#')) return new THREE.Color(v).getHex();
  return fallback;
}

function pct(v) {
  return Number.isFinite(Number(v)) ? `${(Number(v) * 100).toFixed(0)}%` : '—';
}

export class FrontierScene {
  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x090b10);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.views = {
      reset: { pos: [-0.63, 0.36, 6.3], target: [-0.63, -0.06, 0] },
      top: { pos: [-0.63, 6.4, 0.01], target: [-0.63, 0, 0] },
      side: { pos: [5.7, 0.9, 0.01], target: [-0.63, 0, 0] },
      front: { pos: [-0.63, 0.36, 6.3], target: [-0.63, -0.06, 0] },
    };
    this.minDistance = 2.4;
    this.maxDistance = 13;
    this.policy = 'H2';
    this.tauIndex = 1;
    this.wall = [];
    this.halt = null;
    this.notes = null;
    this.haltGroups = {};
    this.cursor = null;
    this.cursorLabel = null;
    this.scatterPoints = [];
    this.phase = 0;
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
    this.haltGroups = {};
    this.scatterPoints = [];
    this.cursor = null;
  }

  _panelFrame(cx, title, subtitle) {
    const g = new THREE.Group();
    const border = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(PANEL_W, PANEL_H)),
      new THREE.LineBasicMaterial({ color: 0x243040, transparent: true, opacity: 0.95 })
    );
    border.position.set(cx, 0, 0);
    g.add(border);
    const bg = new THREE.Mesh(
      new THREE.PlaneGeometry(PANEL_W, PANEL_H),
      new THREE.MeshBasicMaterial({ color: 0x0c1018, transparent: true, opacity: 0.72, depthWrite: false })
    );
    bg.position.set(cx, 0, -0.01);
    const t = textSprite(title, { color: '#e6edf7', size: 26, scale: 0.72 });
    t.position.set(cx - PANEL_W / 2 + 0.05, PANEL_H / 2 - 0.09, 0.02);
    t.center.set(0, 0.5);
    const s = textSprite(subtitle, { color: '#7f8ea6', size: 22, scale: 0.56 });
    s.position.set(cx - PANEL_W / 2 + 0.06, PANEL_H / 2 - 0.29, 0.02);
    s.center.set(0, 0.5);
    g.add(bg, t, s);
    this.group.add(g);
    return g;
  }

  _axisFrame(cx, x0, y0, w, h, xticks, yticks, xr, yr, xlab, ylab, fmtx, fmty) {
    const g = new THREE.Group();
    const line = (a, b, color = 0x26303e) => {
      const geo = new THREE.BufferGeometry().setFromPoints([a, b]);
      return new THREE.Line(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 }));
    };
    const bx = cx + x0;
    g.add(line(new THREE.Vector3(bx, y0, 0.01), new THREE.Vector3(bx + w, y0, 0.01)));
    g.add(line(new THREE.Vector3(bx, y0, 0.01), new THREE.Vector3(bx, y0 + h, 0.01)));
    const mapx = (v) => bx + (v - xr[0]) / (xr[1] - xr[0]) * w;
    const mapy = (v) => y0 + (v - yr[0]) / (yr[1] - yr[0]) * h;
    for (const t of xticks) {
      const x = mapx(t);
      g.add(line(new THREE.Vector3(x, y0, 0.01), new THREE.Vector3(x, y0 - 0.03, 0.01)));
      const s = textSprite(fmtx(t), { color: '#6f7f95', size: 20, scale: 0.34 });
      s.position.set(x, y0 - 0.09, 0.02);
      g.add(s);
    }
    for (const t of yticks) {
      const y = mapy(t);
      g.add(line(new THREE.Vector3(bx - 0.03, y, 0.01), new THREE.Vector3(bx, y, 0.01)));
      g.add(line(new THREE.Vector3(bx, y, 0.0), new THREE.Vector3(bx + w, y, 0.0), 0x1a2230));
      const s = textSprite(fmty(t), { color: '#6f7f95', size: 20, scale: 0.34 });
      s.position.set(bx - 0.15, y, 0.02);
      g.add(s);
    }
    if (xlab) {
      const xl = textSprite(xlab, { color: '#7f8ea6', size: 20, scale: 0.38 });
      xl.position.set(bx + w / 2, y0 - 0.2, 0.02);
      g.add(xl);
    }
    // y-axis units live in the panel subtitle: a rotated label at bx-0.5
    // bled into the neighbouring panel at this panel width.
    this.group.add(g);
    return { group: g, mapx, mapy };
  }

  build(entry) {
    this._clear();
    const frames = entry.frames || entry;
    const wall = Array.isArray(frames.wall) ? frames.wall : [];
    const halt = frames.halt || null;
    if (!wall.length && !halt) throw new Error('phase-5 frontier artifacts are empty');
    this.frames = frames;
    this.wall = wall;
    this.halt = halt;
    this.loop2 = Number(frames.loop2);
    this.notes = {
      model: frames.model,
      loop2: this.loop2,
      verdict: frames.verdict || null,
      honesty: frames.honesty || [],
      prereg: frames.preregistration || null,
      halt: halt?.verdict || null,
    };
    this._buildWall();
    this._buildHalt();
    this._buildScatter();
    this._buildHud();
    this.setPolicy(this.policy);
    return this;
  }

  _buildWall() {
    const cx = PANELS[0];
    this._panelFrame(cx, 'Loop-count wall · selection set n=100',
      'contains per condition · stock loop 2 dashed');
    const x0 = -PANEL_W / 2 + 0.16;
    const y0 = -PANEL_H / 2 + 0.34;
    const w = PANEL_W - 0.26;
    const h = PANEL_H - 0.72;
    const { mapy } = this._axisFrame(cx, x0, y0, w, h,
      [], [0, 0.25, 0.5, 0.75, 1],
      [-0.5, this.wall.length - 0.5], [0, 1],
      '', 'contains', (t) => `${t}`, (t) => `${Math.round(t * 100)}%`);
    const n = this.wall.length;
    const step = w / n;
    const bw = clamp(step * 0.62, 0.03, 0.14);
    this.wall.forEach((c, i) => {
      const x = cx + x0 + step * (i + 0.5);
      const yTop = mapy(c.contains);
      const height = Math.max(0.004, yTop - y0);
      const col = hexColor(c.color);
      const bar = new THREE.Mesh(
        new THREE.PlaneGeometry(bw, height),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.72, depthWrite: false })
      );
      bar.position.set(x, y0 + height / 2, 0.005);
      const ci = c.ci95 || [c.contains, c.contains];
      const hi = mapy(ci[1]);
      const lo = mapy(ci[0]);
      const wh = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(x, hi, 0.02), new THREE.Vector3(x, lo, 0.02)]);
      const whisk = new THREE.Line(wh, new THREE.LineBasicMaterial({
        color: 0xe6edf7, transparent: true, opacity: 0.85 }));
      const capA = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(x - 0.018, hi, 0.02), new THREE.Vector3(x + 0.018, hi, 0.02)]);
      const capB = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(x - 0.018, lo, 0.02), new THREE.Vector3(x + 0.018, lo, 0.02)]);
      const capMat = new THREE.LineBasicMaterial({ color: 0xe6edf7, transparent: true, opacity: 0.85 });
      this.group.add(bar, whisk, new THREE.Line(capA, capMat),
        new THREE.Line(capB, capMat));
      const tick = (c.name === 'stock1' || c.name === 'stock2' ||
                    c.name === 'lra3_b10');
      if (tick) {
        const lab = textSprite(c.label || c.name, { color: '#8fa2bb', size: 19, scale: 0.3 });
        lab.position.set(x, y0 - 0.1, 0.03);
        lab.material.rotation = -0.55;
        this.group.add(lab);
      }
    });
    if (Number.isFinite(this.loop2)) {
      const y = mapy(this.loop2);
      const ref = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(cx + x0, y, 0.015),
        new THREE.Vector3(cx + x0 + w, y, 0.015)]);
      const dash = new THREE.Line(ref, new THREE.LineDashedMaterial({
        color: 0xdfa14a, dashSize: 0.045, gapSize: 0.035, transparent: true, opacity: 0.9 }));
      dash.computeLineDistances();
      const lab = textSprite(`stock loop 2 · ${pct(this.loop2)}`, {
        color: '#dfa14a', size: 20, scale: 0.42 });
      lab.position.set(cx + x0 + w - 0.34, y + 0.07, 0.03);
      this.group.add(dash, lab);
    }
  }

  _buildHalt() {
    const cx = PANELS[1];
    const measured = (this.halt?.curve || []).length > 0;
    this._panelFrame(cx, 'Adaptive per-token halting',
      measured ? 'selection-set sweep · halt if H(loop 1) ≤ τ'
               : 'not measured — the held-out decode runs were cut by the compute cap');
    const x0 = -PANEL_W / 2 + 0.2;
    const y0 = -PANEL_H / 2 + 0.34;
    const w = PANEL_W - 0.3;
    const h = PANEL_H - 0.74;
    const { mapx, mapy } = this._axisFrame(cx, x0, y0, w, h,
      [0, 0.25, 0.5, 0.75, 1], [0, 0.25, 0.5, 0.75, 1],
      [0, 1], [0, 1], '', 'rate', (t) => `${Math.round(t * 100)}%`,
      (t) => `${Math.round(t * 100)}%`);
    const curve = this.halt?.curve || [];
    const build = (policy) => {
      const g = new THREE.Group();
      const rows = curve.filter((c) => c.policy === policy)
        .sort((a, b) => a.q - b.q);
      if (!rows.length) return g;
      const mk = (series, color) => {
        const pts = rows.map((r) => new THREE.Vector3(
          mapx(r.q), mapy(series(r)), 0.02));
        if (pts.length > 1) {
          g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
            new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9 })));
        }
        for (const p of pts) {
          const dot = new THREE.Mesh(new THREE.CircleGeometry(0.016, 12),
            new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.95 }));
          dot.position.copy(p);
          g.add(dot);
        }
      };
      mk((r) => r.exit_rate_loop1, 0x74b39a);
      mk((r) => r.contains, 0xdfa14a);
      return g;
    };
    for (const pol of ['H2', 'H3']) {
      const g = build(pol);
      this.group.add(g);
      this.haltGroups[pol] = g;
    }
    const leg = [
      ['exit rate at loop 1', '#a9d3bd'],
      ['contains', '#e6cfa8'],
    ];
    leg.forEach(([txt, col], i) => {
      const s = textSprite(txt, { color: col, size: 19, scale: 0.34 });
      s.position.set(cx - PANEL_W / 2 + 0.14, PANEL_H / 2 - 0.44 - i * 0.1, 0.03);
      s.center.set(0, 0.5);
      this.group.add(s);
    });
    if (!measured) {
      const note = textSprite('no threshold sweep run', {
        color: '#8b97a8', size: 22, scale: 0.46 });
      note.position.set(cx, y0 + h / 2 + 0.02, 0.03);
      const note2 = textSprite('per-token cascade unit-checked on CPU',
        { color: '#6f7f95', size: 19, scale: 0.4 });
      note2.position.set(cx, y0 + h / 2 - 0.14, 0.03);
      this.group.add(note, note2);
    }
    // threshold cursor (moves with the dock slider)
    this.cursor = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, y0, 0.03), new THREE.Vector3(0, y0 + h, 0.03)]),
      new THREE.LineBasicMaterial({ color: 0x9ecbe6, transparent: true, opacity: 0.7 }));
    this.cursorLabel = textSprite('', { color: '#9ecbe6', size: 20, scale: 0.42 });
    this.group.add(this.cursor, this.cursorLabel);
    this._haltGeom = { cx, x0, y0, w, h, mapx };
  }

  _buildScatter() {
    const cx = PANELS[2];
    const hasRun = Boolean(this.halt?.heldout && Object.keys(this.halt.heldout).length);
    this._panelFrame(cx, 'Accuracy vs measured wall clock',
      hasRun ? 'held-out n=100 · whole-decode timer, cuda-synchronised'
             : 'held-out baselines measured · the speed benchmark was not run');
    const x0 = -PANEL_W / 2 + 0.22;
    const y0 = -PANEL_H / 2 + 0.34;
    const w = PANEL_W - 0.32;
    const h = PANEL_H - 0.74;
    const pts = this.halt?.heldout || {};
    const rows = Object.entries(pts)
      .filter(([, v]) => Number.isFinite(v.mean_wall_s) && Number.isFinite(v.contains));
    if (!rows.length) {
      const ho = this.frames?.heldout || {};
      const lines = [
        ['no wall-clock benchmark run', '#8b97a8', 0.44],
        [`held-out: stock 1 ${pct(ho.stock1)}`, '#c98f84', 0.44],
        [`held-out: stock 2 ${pct(ho.stock2)}`, '#dfa14a', 0.44],
        ['variants + halting: not measured', '#6f7f95', 0.42],
      ];
      lines.forEach(([txt, col, sc], i) => {
        const sp = textSprite(txt, { color: col, size: 20, scale: sc });
        sp.position.set(cx - PANEL_W / 2 + 0.1, 0.16 - i * 0.2, 0.03);
        sp.center.set(0, 0.5);
        this.group.add(sp);
      });
      return;
    }
    const speeds = rows.map(([, v]) => v.mean_wall_s);
    const xr = [Math.min(...speeds) * 0.9, Math.max(...speeds) * 1.08];
    const { mapx, mapy } = this._axisFrame(cx, x0, y0, w, h,
      [xr[0], xr[0] + (xr[1] - xr[0]) / 2, xr[1]], [0, 0.25, 0.5, 0.75, 1],
      xr, [0, 1], 's / prompt', 'contains',
      (t) => `${Number(t).toFixed(2)}`, (t) => `${Math.round(t * 100)}%`);
    const stock2 = pts.stock2 || null;
    const stock1 = pts.stock1 || null;
    if (stock2) {
      const x = mapx(stock2.mean_wall_s);
      const y = mapy(stock2.contains);
      const v = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(x, y0, 0.01), new THREE.Vector3(x, y0 + h, 0.01)]);
      const hz = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(cx + x0, y, 0.01), new THREE.Vector3(cx + x0 + w, y, 0.01)]);
      const mat = new THREE.LineDashedMaterial({
        color: 0xdfa14a, dashSize: 0.04, gapSize: 0.03, transparent: true, opacity: 0.55 });
      const l1 = new THREE.Line(v, mat);
      const l2 = new THREE.Line(hz, mat.clone());
      l1.computeLineDistances();
      l2.computeLineDistances();
      const tag = textSprite('beat both axes ↖', { color: '#dfa14a', size: 20, scale: 0.4 });
      tag.position.set(cx + x0 + 0.36, y + 0.09, 0.03);
      this.group.add(l1, l2, tag);
    }
    const labels = {
      stock1: ['stock 1 loop', '#7f8ea6'],
      stock2: ['stock 2 loops', '#dfa14a'],
    };
    for (const [name, v] of rows) {
      const label = name.startsWith('held_')
        ? `halting ${name.replace('held_', '').replace(/_.*/, '')}`
        : (labels[name]?.[0] || name);
      const col = labels[name]?.[1] || (name.startsWith('held_') ? '#74b39a' : '#8fa2bb');
      const x = mapx(v.mean_wall_s);
      const y = mapy(v.contains);
      const dot = new THREE.Mesh(new THREE.CircleGeometry(0.021, 14),
        new THREE.MeshBasicMaterial({ color: hexColor(col), transparent: true, opacity: 0.95 }));
      dot.position.set(x, y, 0.03);
      const s = textSprite(`${label} ${pct(v.contains)}`, { color: col, size: 19, scale: 0.4 });
      s.position.set(x + 0.1, y + 0.055, 0.04);
      s.center.set(0, 0.5);
      this.group.add(dot, s);
      this.scatterPoints.push(dot);
    }
  }

  _buildHud() {
    const lines = [];
    lines.push('PREREGISTERED · select on the Phase 1-3 set, evaluate the held-out 100 once');
    const cohort = this.frames?.cohort;
    if (cohort) lines.push(`bars: ${cohort} · held-out variant sweep NOT measured`);
    const v = this.notes?.verdict;
    if (v) {
      const l3 = v.best_loop3 ? `best loop 3 ${v.best_loop3}` : 'no loop-3 variant';
      const l4 = v.best_loop4 ? `best loop 4 ${v.best_loop4}` : 'no loop-4 variant';
      lines.push(`${l3} · ${l4} · stock loop 2 ${pct(v.loop2_reference)} · ` +
        `loop-3 beats loop-2: ${v.any_loop3_beats_loop2 ? 'yes' : 'NO'} · ` +
        `loop-4 beats loop-2: ${v.any_loop4_beats_loop2 ? 'yes' : 'NO'}`);
    }
    const hv = this.notes?.halt || {};
    for (const pol of ['H2', 'H3']) {
      const r = hv[pol];
      if (!r?.ran) continue;
      lines.push(`${pol} τ=${Number(r.tau_h).toFixed(2)} · contains ${pct(r.contains)} · ` +
        `${Number(r.mean_wall_s).toFixed(2)}s/prompt · stock 2 ${pct(r.stock2_contains)} ` +
        `@ ${Number(r.stock2_wall_s).toFixed(2)}s · beats both: ${r.beats_both ? 'yes' : 'NO'}`);
    }
    for (const n of (this.notes?.honesty || []).slice(0, 2)) {
      const words = String(n).split(' ');
      let cur = '';
      for (const w of words) {
        if ((cur + ' ' + w).length > 62) { lines.push(cur.trim()); cur = w; }
        else cur += ' ' + w;
      }
      if (cur.trim()) lines.push(cur.trim());
    }
    lines.slice(0, 8).forEach((txt, i) => {
      const sp = textSprite(txt, {
        color: i === 0 ? '#9ecbe6' : i <= 2 ? '#cfd8e6' : '#8b97a8',
        size: 19, scale: 0.46 });
      sp.position.set(-2.62, -0.86 - i * 0.105, 0.12);
      sp.center.set(0, 0.5);
      this.group.add(sp);
    });
  }

  setPolicy(policy) {
    this.policy = policy === 'H3' ? 'H3' : 'H2';
    for (const [pol, g] of Object.entries(this.haltGroups)) {
      g.visible = pol === this.policy;
    }
    this.setTauIndex(this.tauIndex);
    return this.policy;
  }

  setTauIndex(index) {
    const curve = this.halt?.curve || [];
    const rows = curve.filter((c) => c.policy === this.policy)
      .sort((a, b) => a.q - b.q);
    if (!rows.length || !this.cursor) return null;
    this.tauIndex = clamp(index, 0, rows.length - 1);
    const r = rows[this.tauIndex];
    const g = this._haltGeom;
    const x = g.mapx(r.q);
    this.cursor.position.x = x;
    this.cursorLabel.text = '';
    this.cursorLabel.position.set(x, g.y0 + g.h + 0.08, 0.05);
    if (this.cursorLabel.material.map) {
      this.cursorLabel.material.map.dispose();
    }
    const label = textSprite(
      `q ${Math.round(r.q * 100)}% · τ ${Number(r.tau_h).toFixed(1)} nats · ` +
      `${pct(r.exit_rate_loop1)} exit@1 · wall ${Number(r.mean_wall_s).toFixed(2)}s`,
      { color: '#9ecbe6', size: 20, scale: 0.44 });
    label.position.copy(this.cursorLabel.position);
    label.material.rotation = 0;
    this.group.remove(this.cursorLabel);
    this.cursorLabel = label;
    this.group.add(label);
    this.activeRow = r;
    return r;
  }

  policyInfo() {
    return {
      policy: this.policy,
      row: this.activeRow || null,
      rowCount: (this.halt?.curve || []).filter((c) => c.policy === this.policy).length,
    };
  }

  update(dt) {
    this.phase += dt;
    if (this.cursor) {
      this.cursor.material.opacity = 0.5 + 0.25 * Math.sin(this.phase * 2.4);
    }
  }
}
