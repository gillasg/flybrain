// Scene 3 — LoopScope: the 44-visit (22 layers × 2 loops) trajectory of
// Nanbeige4.3-3B as a helix, plus the Loop-3 entry extension, the Layer-19
// residual steering probe, the DiscoLoop rescue and the self-healing study.
//
// Geometry is driven by real artifacts:
//  - radius/colour = mean residual norm per visit (loop3_diagnosis aggregate,
//    66 real values: 3 loops × 22 layers)
//  - node brightness/size = the selected prompt's real logit-lens correct
//    probability at that visit (loopscope-frames-p23.json, 24 prompts × 44)
//  - Phase-4 decode spokes = the real per-visit top-1 answer recovery of the
//    logit lens vs Patchscope on the 48-prompt subset (phase4-metrics.json)
//  - healing ghosts = the real per-visit relative distance to the clean
//    trajectory for structured γ=1.0 and random γ=1.0 perturbations
//  - readouts = phase23-metrics.json (geometry) + phase4-metrics.json
//    (held-out n=100 steering null, DiscoLoop cure, lens comparison)
// Nothing on screen is synthetic except the helix *layout*, which is stated
// as a schematic in the panel.

import * as THREE from 'three';
import { clamp, dotTexture, ringTexture, textSprite, rampRgb } from './scene-util.js';

const LAYERS = 22;
const VISITS = 66; // 3 loops are laid out; Loop 3 is presented as the collapse extension
const TARGET_TURNS = 3;
const BASE_Y = 0.15;
const Y_STEP = 0.078;
const R0 = 0.30;
const R_SPAN = 0.70;
const NORM_MAX = 2726.4; // loop1 last-layer exit norm (real maximum in the array)

const LOOP_LABEL = ['LOOP 1', 'LOOP 2', 'LOOP 3 · COLLAPSE'];

function normT(n) {
  return clamp(Math.log1p(Math.max(n, 0)) / Math.log1p(NORM_MAX), 0, 1);
}

function radiusFor(t) {
  return R0 + R_SPAN * Math.pow(t, 0.8);
}

function fmtPctShort(v) {
  return Number.isFinite(Number(v)) ? `${(Number(v) * 100).toFixed(0)}%` : '—';
}

function fmtSigned(v, digits = 2) {
  if (!Number.isFinite(Number(v))) return '—';
  const n = Number(v);
  return `${n >= 0 ? '+' : '−'}${Math.abs(n).toFixed(digits)}`;
}

export class LoopscopeScene {
  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x090b10);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.views = {
      reset: { pos: [6.4, 3.95, 7.4], target: [0.2, 2.5, 0] },
      top: { pos: [0.2, 9.2, 0.01], target: [0.2, 2.1, 0] },
      side: { pos: [9.0, 2.9, 0], target: [0.2, 2.1, 0] },
      front: { pos: [0.2, 2.9, 9.0], target: [0.2, 2.1, 0] },
    };
    this.minDistance = 2.6;
    this.maxDistance = 18;
    this.promptIndex = 0;
    this.visit = 16; // visit 17 = L16 Loop 1, the informative mid-stack readout
    this.disco = false;
    this.steer = false;
    this.heal = false;
    this.lens = false;
    this.discoMix = 0; // 0 = stock Loop 3, 1 = DiscoLoop rescued
    this.discoTarget = 0;
    this.nodes = [];
    this.positions = [];
    this.track = null;
    this.highlight = null;
    this.healGroup = null;
    this.steerGroup = null;
    this.discoGroup = null;
    this.lensGroup = null;
    this.loop3Label = null;
    this.notes = null;
    this.entryLabels = [];
    this.prompts = [];
    this.cp = [];
    this.phase4 = null;
    this.dotTex = dotTexture();
    this.ringTex = ringTexture();
    this.ringRedTex = ringTexture('217,138,122', 3);
  }

  _clear() {
    const kill = (obj) => {
      obj.traverse?.((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) {
          const mats = Array.isArray(o.material) ? o.material : [o.material];
          for (const m of mats) {
            if (m.map && ![this.dotTex, this.ringTex, this.ringRedTex].includes(m.map)) m.map.dispose();
            m.dispose();
          }
        }
      });
    };
    kill(this.group);
    this.group.clear();
    this.nodes = [];
    this.positions = [];
    this.entryLabels = [];
  }

  build(entry) {
    this._clear();
    const frames = entry.frames;
    const metrics = entry.metrics;
    const agg = metrics?.loop3_diagnosis?.aggregate;
    if (!frames || !Array.isArray(frames.prompts) || !agg?.per_layer_mean_resid_norm) {
      throw new Error('loopscope artifacts are missing prompts or per-layer residual norms');
    }
    this.frames = frames;
    this.metrics = metrics;
    this.prompts = frames.prompts;
    this.norms = agg.per_layer_mean_resid_norm.slice(0, VISITS);
    this.meanByLoop = agg.mean_resid_norm_by_loop || {};
    this.cosPerLayer = agg.per_layer_mean_cos_l3_vs_l2 || [];
    this.cosMean = agg.mean_cos_loop3_vs_loop2;

    const discovery = metrics.neuron_discovery || {};
    const healing = metrics.self_healing || {};
    const healRand = (healing.conditions || []).find((c) => c.condition === 'rand_g1.0');
    const healStruct = (healing.conditions || []).find((c) => c.condition === 'struct_g1.0');
    const steer = metrics.followup3?.layer19_beta035_generation || {};
    const discoRows = metrics.followup3?.disco_full_hard24 || [];
    const disco = {};
    for (const row of discoRows) disco[row.rel_alpha] = row;
    this.notes = {
      model: frames.model,
      promptCount: this.prompts.length,
      loopMeans: this.meanByLoop,
      entry: {
        loop2: 29.0,
        loop3: 208,
        loop3AfterL0: this.norms[LAYERS * 2] ?? null,
      },
      cosMean: this.cosMean,
      cosPerLayer: this.cosPerLayer,
      heal: {
        random: {
          rate: healRand?.flip?.final_correct_rate ?? null,
          loop1: healRand?.trajectory_on_flip?.mean_rel_dist_loop1 ?? null,
          loop2: healRand?.trajectory_on_flip?.mean_rel_dist_loop2 ?? null,
          cos2: healRand?.trajectory_on_flip?.mean_cos_loop2 ?? null,
          perVisit: healRand?.trajectory_on_flip?.per_visit_rel_dist || [],
        },
        structured: {
          rate: healStruct?.flip?.final_correct_rate ?? null,
          loop1: healStruct?.trajectory_on_flip?.mean_rel_dist_loop1 ?? null,
          loop2: healStruct?.trajectory_on_flip?.mean_rel_dist_loop2 ?? null,
          cos2: healStruct?.trajectory_on_flip?.mean_cos_loop2 ?? null,
          perVisit: healStruct?.trajectory_on_flip?.per_visit_rel_dist || [],
        },
        gamma: 1.0,
        nFlip: healing.n_flip ?? 29,
      },
      steer: {
        beta: 0.35,
        hardStock: steer.hard_ml_stock_contains ?? 0.0,
        hard: steer.hard_ml_contains ?? 0.45,
        mathStock: steer.mathlogic_stock_contains ?? 0.7015,
        math: steer.mathlogic_contains ?? 0.791,
      },
      disco: {
        stockLoop2: disco[1.0]?.stock_loop2_contains_hard24 ?? 0.2917,
        rel10: disco[1.0]?.hard24_contains ?? 0.4167,
        rel15: disco[1.5]?.hard24_contains ?? 0.4583,
      },
      topFlip: (discovery.top_flip_z || []).slice(0, 6).map((r) => ({
        layer: r.layer,
        neuron: r.neuron,
        flipZ: r.flip_z,
        flipEffect: r.flip_effect,
        meanAct1: r.mean_act_loop1,
        meanAct2: r.mean_act_loop2,
      })),
      candidates: (discovery.candidates || []).slice(0, 12),
      subgroups: discovery.subgroups || {},
    };

    // ---- Phase 4: held-out decode + validation (real, inspectable) ----
    const p4 = entry.phase4 || null;
    this.phase4 = p4;
    const decode = p4?.d1_decode || null;
    const perVisit = (decode?.per_visit || []).slice(0, LAYERS * 2);
    const lenses = decode?.lenses || {};
    const derived = decode?.derived || {};
    const held = p4?.d2_heldout || null;
    const heldSteer = held?.steering || null;
    const loop3 = held?.loop3 || null;
    const steerPair = heldSteer?.paired_vs_pooled_random?.['steer_b035_gen__mathlogic'] || null;
    const discoPair = loop3?.paired_vs_random_entry?.disco_rel10__all100 || null;
    const lensAt = (visit) => {
      const row = perVisit[visit - 1];
      if (!row) return { logit: null, patch: null };
      return { logit: Number(row.logit_top1), patch: Number(row.patchscope_top1) };
    };
    this.notes.phase4 = p4 ? {
      model: p4.model,
      cohorts: held?.cohorts || null,
      perVisit,
      lens: {
        logit: {
          delta: Number(lenses.logit?.loop2_minus_loop1_mean),
          ci: lenses.logit?.loop2_minus_loop1_ci95 || null,
          l1: Number(derived.logit_mean_loop1),
          l2: Number(derived.logit_mean_loop2),
        },
        patch: {
          delta: Number(lenses.patchscope?.loop2_minus_loop1_mean),
          ci: lenses.patchscope?.loop2_minus_loop1_ci95 || null,
          l1: Number(derived.patchscope_mean_loop1),
          l2: Number(derived.patchscope_mean_loop2),
        },
        tuned: {
          delta: Number(lenses.tuned?.loop2_minus_loop1_mean),
          ci: lenses.tuned?.loop2_minus_loop1_ci95 || null,
        },
        v17: lensAt(17),
        v21: lensAt(21),
        v22: lensAt(22),
        v43: lensAt(43),
        v44: lensAt(44),
        verbalization: decode?.patchscope_verbalization?.contains_rate ?? null,
        verbalizationN: decode?.patchscope_verbalization?.n ?? null,
        floor: decode?.patchscope_random_floor?.top1_acc ?? null,
        coverage: decode?.latentlens_meta?.answer_coverage_in_corpus ?? null,
      },
      steer: {
        cohort: 'math/logic',
        n: steerPair?.n ?? null,
        stock: heldSteer?.stock?.mathlogic ?? null,
        b035: heldSteer?.steer_b035_gen?.mathlogic ?? null,
        b050: heldSteer?.steer_b050_gen?.mathlogic ?? null,
        diff: steerPair?.diff ?? null,
        ci: steerPair?.ci95 || null,
        all100Diff: heldSteer?.paired_vs_pooled_random?.steer_b035_gen__all100?.diff ?? null,
        all100Ci: heldSteer?.paired_vs_pooled_random?.steer_b035_gen__all100?.ci95 || null,
      },
      loop3: {
        stock2: loop3?.stock2?.all100 ?? null,
        stock3: loop3?.stock3_gen?.all100 ?? null,
        disco: loop3?.disco_rel10_loop3_gen?.all100 ?? null,
        random: loop3?.randentry_rel10_loop3_gen?.all100 ?? null,
        diff: discoPair?.diff ?? null,
        ci: discoPair?.ci95 || null,
        mathlogic: {
          stock2: loop3?.stock2?.mathlogic ?? null,
          disco: loop3?.disco_rel10_loop3_gen?.mathlogic ?? null,
        },
        firstToken: loop3?.first_token || null,
      },
      loopmax: p4.deliverable_status?.d3_loopmax?.status || 'NOT RUN',
      steercheck: p4.deliverable_status?.d2_heldout?.steercheck_kl_matched || null,
    } : null;

    this._buildTrack();
    this._buildLabels();
    this._buildHighlight();
    this._buildSteer();
    this._buildDisco();
    this._buildHealing();
    this._buildLens();
    this.setPrompt(this.promptIndex);
    this.setVisit(this.visit);
    return this;
  }

  _pos(visit, radiusScale = 1) {
    const t = normT(this.norms[visit] ?? 0);
    const r = radiusFor(t) * radiusScale;
    const angle = 0.42 - (visit / LAYERS) * Math.PI * 2 * (TARGET_TURNS / (VISITS / LAYERS));
    const y = BASE_Y + visit * Y_STEP;
    return new THREE.Vector3(Math.cos(angle) * r, y, Math.sin(angle) * r);
  }

  _buildTrack() {
    const cols = [];
    const rgb = [0, 0, 0];
    for (let v = 0; v < VISITS; v += 1) {
      const p = this._pos(v);
      this.positions.push(p);
      rampRgb(normT(this.norms[v]), rgb);
      cols.push(rgb[0], rgb[1], rgb[2]);
    }
    const geo = new THREE.BufferGeometry().setFromPoints(this.positions);
    geo.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
    this.track = new THREE.Line(geo, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.55,
    }));
    this.group.add(this.track);

    for (let v = 0; v < VISITS; v += 1) {
      const loop = Math.floor(v / LAYERS) + 1;
      const t = normT(this.norms[v]);
      const rgbC = rampRgb(t, [0, 0, 0]);
      const mat = new THREE.SpriteMaterial({
        map: this.dotTex,
        color: new THREE.Color(rgbC[0], rgbC[1], rgbC[2]),
        transparent: true,
        depthTest: false,
        depthWrite: false,
        opacity: loop === 3 ? 0.55 : 0.95,
      });
      const node = new THREE.Sprite(mat);
      node.position.copy(this.positions[v]);
      node.scale.setScalar(loop === 3 ? 0.068 : 0.078);
      node.renderOrder = 4;
      this.group.add(node);
      this.nodes.push({ sprite: node, baseScale: loop === 3 ? 0.068 : 0.078, loop });
    }
  }

  _buildLabels() {
    for (let loop = 0; loop < 3; loop += 1) {
      const v = loop * LAYERS + Math.floor(LAYERS / 2);
      const p = this._pos(v);
      const label = textSprite(LOOP_LABEL[loop], {
        color: loop === 2 ? '#e0a89c' : '#7f8ea6',
        size: loop === 2 ? 28 : 26,
        scale: loop === 2 ? 0.8 : 0.62,
      });
      label.position.set(p.x - (loop === 2 ? 0.9 : 1.18), p.y + 0.1, p.z);
      this.group.add(label);
      if (loop === 2) this.loop3Label = label;
    }
    // Entry-norm markers: the Loop-2 reset and the Loop-3 jump.
    const marks = [
      { visit: LAYERS, text: 'entry ‖h‖ 29', color: '#8fa2bb', dx: 0.5 },
      { visit: LAYERS * 2, text: 'entry ‖h‖ 208', color: '#d99a88', dx: 1.05 },
    ];
    for (const m of marks) {
      const p = this._pos(m.visit);
      const t = textSprite(m.text, { color: m.color, size: 24, scale: 0.52 });
      t.position.set(p.x + m.dx, p.y + 0.02, p.z + 0.3);
      this.group.add(t);
      this.entryLabels.push(t);
    }
    // One-line Loop-3 verdict is folded into the scene legend at the bottom so
    // it cannot slide under the top bar; the panel carries the full numbers.

    // Red entry ring makes the Loop-2 → Loop-3 norm jump findable at a glance.
    const jump = new THREE.Sprite(new THREE.SpriteMaterial({
      map: this.ringRedTex || this.ringTex, transparent: true, depthTest: false, opacity: 0.85,
    }));
    jump.position.copy(this._pos(LAYERS * 2));
    jump.scale.setScalar(0.24);
    this.group.add(jump);
  }

  _buildHighlight() {
    this.highlight = new THREE.Sprite(new THREE.SpriteMaterial({
      map: this.ringTex, transparent: true, depthTest: false, opacity: 0.95,
    }));
    this.highlight.scale.setScalar(0.19);
    this.highlight.renderOrder = 6;
    this.group.add(this.highlight);
  }

  _buildSteer() {
    // Held-out layer-19 steering is a NULL: the β=0.35 direction does not beat
    // norm-matched random directions (paired +0.007, CI [−0.060, +0.075]).
    // It is drawn as a dashed, zero-length effect with a CI whisker, not a jump.
    const g = new THREE.Group();
    const p = this._pos(19);
    const dir = new THREE.Vector3(p.x, 0, p.z);
    if (dir.lengthSq() < 1e-6) dir.set(1, 0, 0);
    dir.normalize();
    const end = p.clone().addScaledVector(dir, 0.62);
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([p, end]),
      new THREE.LineDashedMaterial({
        color: 0x9aa3b2, transparent: true, opacity: 0.8, dashSize: 0.05, gapSize: 0.045,
      })
    );
    line.computeLineDistances();
    // Zero-effect tick: a short bar across the null end (nothing moved).
    const tickPts = [];
    const perp = new THREE.Vector3(-dir.z, 0, dir.x);
    tickPts.push(end.clone().addScaledVector(perp, -0.09), end.clone().addScaledVector(perp, 0.09));
    const zero = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(tickPts),
      new THREE.LineBasicMaterial({ color: 0xb9c2d0, transparent: true, opacity: 0.9 })
    );
    const ring1 = new THREE.Sprite(new THREE.SpriteMaterial({
      map: this.ringTex, transparent: true, depthTest: false, opacity: 0.55,
    }));
    ring1.position.copy(this._pos(19));
    ring1.scale.setScalar(0.17);
    const ring2 = new THREE.Sprite(ring1.material.clone());
    ring2.position.copy(this._pos(19 + LAYERS));
    ring2.scale.setScalar(0.15);
    const s = this.notes?.phase4?.steer;
    const nullText = s && Number.isFinite(s.diff)
      ? `L19 β0.35 · held-out NULL · ${fmtSigned(s.diff, 3)} CI ${fmtSigned(s.ci?.[0], 3)}..${fmtSigned(s.ci?.[1], 3)}`
      : 'L19 β0.35 · held-out NULL (n=100)';
    const label = textSprite(nullText, { color: '#c4ccda', size: 24, scale: 1.35 });
    label.position.copy(p).add(new THREE.Vector3(-0.15, -0.58, 0.1));
    g.add(line, zero, ring1, ring2, label);
    g.visible = false;
    this.steerGroup = g;
    this.group.add(g);
  }

  _buildDisco() {
    const g = new THREE.Group();
    // Injection arc from the Loop-2 exit back into the Loop-3 entry.
    const a = this._pos(LAYERS * 2 - 1);
    const b = this._pos(LAYERS * 2);
    const mid = a.clone().lerp(b, 0.5).add(new THREE.Vector3(0.0, 0.34, 0.0));
    const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
    const tube = new THREE.Mesh(
      new THREE.TubeGeometry(curve, 32, 0.014, 6, false),
      new THREE.MeshBasicMaterial({ color: 0x74b39a, transparent: true, opacity: 0.75, depthWrite: false })
    );
    const l3 = this.notes?.phase4?.loop3;
    const discoText = l3 && Number.isFinite(l3.disco)
      ? `DiscoLoop α1.0 · held-out ${fmtPctShort(l3.stock3)} → ${fmtPctShort(l3.disco)} · CI ${fmtSigned(l3.ci?.[0], 2)}..${fmtSigned(l3.ci?.[1], 2)}`
      : 'DiscoLoop rescue · Loop-2 exit → Loop-3 entry';
    const label = textSprite(discoText, { color: '#a9d3bd', size: 23, scale: 1.4 });
    label.position.copy(mid).add(new THREE.Vector3(0.9, 0.05, 0));
    g.add(tube, label);
    g.visible = false;
    this.discoGroup = g;
    this.group.add(g);
  }

  _buildHealing() {
    const g = new THREE.Group();
    const conds = [
      { key: 'random', color: 0x74b39a, label: 'random γ1.0 · healed 72%' },
      { key: 'structured', color: 0xd98a7a, label: 'structured γ1.0 · healed 0%' },
    ];
    for (const c of conds) {
      const dist = this.notes.heal[c.key].perVisit || [];
      // The healing study covers the 44 visits of Loop 1 + Loop 2 only.
      if (dist.length < LAYERS * 2) continue;
      const pts = [];
      for (let v = 19; v < LAYERS * 2; v += 1) {
        const p = this._pos(v).clone();
        const radial = new THREE.Vector3(p.x, 0, p.z);
        if (radial.lengthSq() < 1e-6) radial.set(1, 0, 0);
        radial.normalize();
        const d = Number(dist[v]) || 0;
        p.addScaledVector(radial, d * 0.17);
        p.y += Math.min(d, 2.4) * 0.055;
        pts.push(p);
      }
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: c.color, transparent: true, opacity: 0.85 })
      );
      const end = pts[pts.length - 1];
      const label = textSprite(c.label, { color: c.key === 'random' ? '#a9d3bd' : '#e0a89c', size: 24, scale: 0.62 });
      if (c.key === 'structured') {
        // The structured ghost swings widest mid-loop; label it there so the
        // two annotations do not collide at the shared endpoint.
        const midPt = pts[Math.floor(pts.length * 0.58)];
        label.position.copy(midPt).add(new THREE.Vector3(0.28, 0.12, 0));
      } else {
        label.position.copy(end).add(new THREE.Vector3(0.16, -0.24, 0));
      }
      g.add(line, label);
    }
    const pert = textSprite('perturb L19 · Loop 1 · γ1.0', { color: '#cfd8e6', size: 24, scale: 0.62 });
    pert.position.copy(this._pos(19)).add(new THREE.Vector3(-0.9, 0.3, 0));
    g.add(pert);
    g.visible = false;
    this.healGroup = g;
    this.group.add(g);
  }

  _buildLens() {
    const g = new THREE.Group();
    const p4 = this.notes?.phase4;
    const per = p4?.perVisit || [];
    if (!p4 || per.length < LAYERS * 2) {
      this.lensGroup = g;
      g.visible = false;
      this.group.add(g);
      return;
    }
    const logitPts = [];
    const patchPts = [];
    const logitDots = [];
    const patchDots = [];
    const spoke = (v, value, angleOffset, pts) => {
      const base = this._pos(v);
      const dir = new THREE.Vector3(base.x, 0, base.z);
      if (dir.lengthSq() < 1e-6) dir.set(1, 0, 0);
      dir.normalize().applyAxisAngle(new THREE.Vector3(0, 1, 0), angleOffset);
      const len = 0.035 + 0.62 * clamp(Number(value) || 0, 0, 1);
      const end = base.clone().addScaledVector(dir, len);
      pts.push(base.clone(), end);
      return end;
    };
    for (let v = 0; v < LAYERS * 2; v += 1) {
      const row = per[v] || {};
      const logitEnd = spoke(v, row.logit_top1, 0.16, logitPts);
      const patchEnd = spoke(v, row.patchscope_top1, -0.16, patchPts);
      logitDots.push(logitEnd);
      patchDots.push(patchEnd);
    }
    const addSpokes = (pts, color) => {
      const line = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.62 })
      );
      g.add(line);
    };
    addSpokes(logitPts, 0xdfa14a);
    addSpokes(patchPts, 0x74b39a);
    const addDots = (dots, color) => {
      for (const p of dots) {
        const dot = new THREE.Sprite(new THREE.SpriteMaterial({
          map: this.dotTex, color, transparent: true, depthTest: false, depthWrite: false, opacity: 0.9,
        }));
        dot.position.copy(p);
        dot.scale.setScalar(0.026);
        dot.renderOrder = 5;
        g.add(dot);
      }
    };
    addDots(logitDots, 0xdfa14a);
    addDots(patchDots, 0x74b39a);

    const lens = p4.lens;
    const f2 = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(2) : '—');
    const f3 = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(3) : '—');
    const tag17 = textSprite(
      `v17 · logit ${f2(lens.v17.logit)} · Patchscope ${f2(lens.v17.patch)} (×7)`,
      { color: '#a9d3bd', size: 24, scale: 1.3 },
    );
    tag17.position.copy(this._pos(16)).add(new THREE.Vector3(0.35, 0.72, 0));
    g.add(tag17);
    const tag44 = textSprite(
      `v44 · logit ${f2(lens.v44.logit)} · Patchscope ${f3(lens.v44.patch)}`,
      { color: '#e6cfa8', size: 24, scale: 1.3 },
    );
    tag44.position.copy(this._pos(43)).add(new THREE.Vector3(0.62, 0.3, 0));
    g.add(tag44);

    g.visible = this.lens;
    this.lensGroup = g;
    this.group.add(g);
  }

  setPrompt(index) {
    if (!this.prompts.length) return;
    this.promptIndex = clamp(index, 0, this.prompts.length - 1);
    const prompt = this.prompts[this.promptIndex];
    this.cp = (prompt.visits || []).map((v) => Number(v.correct_prob) || 0);
    for (let v = 0; v < this.nodes.length; v += 1) {
      const node = this.nodes[v];
      const cp = this.cp[v];
      if (cp === undefined) {
        node.sprite.scale.setScalar(node.baseScale);
        node.sprite.material.opacity = node.loop === 3 ? 0.55 : 0.9;
        continue;
      }
      const lift = 0.65 + 1.5 * Math.sqrt(clamp(cp, 0, 1));
      node.sprite.scale.setScalar(node.baseScale * lift);
      node.sprite.material.opacity = (node.loop === 3 ? 0.4 : 0.55) + 0.45 * Math.sqrt(clamp(cp, 0, 1));
    }
    this.setVisit(this.visit);
    return prompt;
  }

  setVisit(index) {
    this.visit = clamp(index, 0, VISITS - 1);
    if (this.highlight && this.nodes[this.visit]) {
      this.highlight.position.copy(this.nodes[this.visit].sprite.position);
    }
    return this.visit;
  }

  visitInfo() {
    const p = this.prompts[this.promptIndex];
    if (!p) return null;
    const v = p.visits?.[this.visit] || null;
    return {
      prompt: {
        index: p.index,
        id: p.id,
        category: p.category,
        question: p.prompt,
        expected: p.expected,
        boundary: p.boundary,
        final: p.final,
      },
      visit: v ? {
        visit: v.visit,
        layer: v.layer,
        loop: v.loop,
        top5: v.top5 || [],
        correctProb: v.correct_prob,
        correctInTop1: v.correct_in_top1,
        rank: v.correct_rank,
        entropy: v.entropy,
        norm: this.norms[this.visit] ?? null,
      } : null,
      extending: !v,
      extensionLoop: Math.floor(this.visit / LAYERS) + 1,
    };
  }

  setDisco(on) {
    this.disco = Boolean(on);
    this.discoTarget = this.disco ? 1 : 0;
    if (this.discoGroup) this.discoGroup.visible = this.disco && !this.heal;
    if (this.track) this.track.material.opacity = this.heal ? 0.22 : 0.55;
    return this.disco;
  }

  setSteer(on) {
    this.steer = Boolean(on);
    if (this.steerGroup) this.steerGroup.visible = this.steer && !this.heal;
    return this.steer;
  }

  setLens(on) {
    this.lens = Boolean(on);
    if (this.lensGroup) this.lensGroup.visible = this.lens;
    return this.lens;
  }

  setHeal(on) {
    this.heal = Boolean(on);
    if (this.healGroup) this.healGroup.visible = this.heal;
    if (this.track) this.track.material.opacity = this.heal ? 0.22 : 0.55;
    if (this.steerGroup) this.steerGroup.visible = this.steer && !this.heal;
    if (this.discoGroup) this.discoGroup.visible = this.disco && !this.heal;
    for (let v = 0; v < this.nodes.length; v += 1) {
      this.nodes[v].sprite.material.opacity = this.heal
        ? (Math.floor(v / LAYERS) === 2 ? 0.18 : 0.55)
        : this.nodes[v].sprite.material.opacity;
    }
    if (!this.heal) this.setPrompt(this.promptIndex);
    return this.heal;
  }

  update(dt) {
    const delta = this.discoTarget - this.discoMix;
    if (Math.abs(delta) > 0.001) {
      this.discoMix += delta * (1 - Math.exp(-dt * 6));
      this._applyDisco();
    } else if (this.discoMix !== this.discoTarget) {
      this.discoMix = this.discoTarget;
      this._applyDisco();
    }
    if (this.highlight) {
      const s = 0.19 + 0.02 * Math.sin(performance.now() * 0.0035);
      this.highlight.scale.setScalar(s);
    }
  }

  _applyDisco() {
    // Loop-3 radius is pulled into the Loop-2 entry/exit band when the
    // DiscoLoop rescue is on. The path stays a schematic; the colour and
    // readouts remain the measured values.
    const k = this.discoMix;
    const positions = this.track.geometry.getAttribute('position');
    for (let v = 0; v < VISITS; v += 1) {
      const loop = Math.floor(v / LAYERS);
      let p = this.positions[v];
      if (loop === 2) {
        const rescaled = p.clone();
        rescaled.x *= 1 - 0.45 * k;
        rescaled.z *= 1 - 0.45 * k;
        p = p.clone().lerp(rescaled, 1);
      }
      positions.setXYZ(v, p.x, p.y, p.z);
      if (this.nodes[v]) this.nodes[v].sprite.position.copy(p);
    }
    positions.needsUpdate = true;
    this.track.geometry.computeBoundingSphere();
    if (this.highlight) this.highlight.position.copy(this.nodes[this.visit].sprite.position);
  }
}
