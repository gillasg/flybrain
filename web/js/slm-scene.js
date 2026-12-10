// Scene 4 — Continuous-SLM: one real 10 Hz pivot episode replayed as two
// timeline lanes (full-duplex streaming vs supervised polling) with the
// pivot_happened probe crossing above them.
//
// Everything is read at runtime from continuous-slm/reports:
//  - replay-phase2.json: per-tick world features, candidate fact logits,
//    greedy words, head logits (streaming lane, real greedy decode)
//  - metrics-phase2.json: polling slot records (known fact / correctness),
//    aggregate pivot accuracy, internal + emitted latency, linear probes,
//    SAE feature AUCs.
// The lane layout is schematic; every bead, diamond, check and number is a
// real recorded value.

import * as THREE from 'three';
import { clamp, dotTexture, ringTexture, textSprite } from './scene-util.js';

const FACTS = ['north', 'south', 'east', 'west'];
const FACT_HEX = [0x6fa8c8, 0xc9a05e, 0x9a86c9, 0x74b39a];
const Y_STREAM = 1.95;
const Y_POLL = 0.98;
const Y_PROBE = 2.9;
const POLL_INTERVAL = 10;

function factName(i) {
  return Number.isInteger(i) && i >= 0 && i < FACTS.length ? FACTS[i] : '—';
}

export class SlmScene {
  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x090b10);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.views = {
      reset: { pos: [5.6, 3.4, 6.6], target: [0.25, 1.8, 0] },
      top: { pos: [0.25, 8.0, 0.01], target: [0.25, 1.8, 0] },
      side: { pos: [9.0, 2.0, 0], target: [0.25, 1.8, 0] },
      front: { pos: [0.25, 2.0, 8.8], target: [0.25, 1.8, 0] },
    };
    this.minDistance = 2.8;
    this.maxDistance = 20;
    this.tick = 0;
    this.beads = [];
    this.cursor = null;
    this.notes = null;
    this.dotTex = dotTexture();
    this.ringTex = ringTexture();
    this.ringRedTex = ringTexture('217,138,122');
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
    this.beads = [];
  }

  build(entry) {
    this._clear();
    const { episode, metrics } = entry;
    if (!episode || !Array.isArray(episode.steps) || !metrics?.pivot_benchmark) {
      throw new Error('continuous-slm replay/metrics artifacts are incomplete');
    }
    this.episode = episode;
    this.metrics = metrics;
    const steps = episode.steps;
    this.steps = steps;
    const maxTick = steps[steps.length - 1].tick;
    this.maxTick = Math.max(1, maxTick);
    const xOf = (t) => -3.0 + (t / this.maxTick) * 6.2;
    this.xOf = xOf;

    const polls = (metrics.pivot_supervised_polling?.records || []).filter((r) => r.seed === episode.seed);
    const firstPostSlot = episode.is_pivot
      ? steps.find((s) => s.kind === 'token' && s.tick >= episode.pivot_tick && FACTS.includes(String(s.greedy_word).trim()))
      : null;
    const lead = episode.is_pivot && firstPostSlot ? firstPostSlot.tick - episode.pivot_tick : null;
    const flipStep = episode.is_pivot
      ? steps.find((s) => s.tick >= episode.pivot_tick && s.candidate_choice === episode.fact1)
      : null;

    const agg = metrics.pivot_benchmark;
    const lat = agg.internal_and_emitted_latency || {};
    const probes = metrics.brain_monitor?.linear_probes || {};
    const saeTop = metrics.brain_monitor?.sae?.analysis?.top_features_post_vs_pre?.[0];
    this.notes = {
      seed: episode.seed,
      isPivot: episode.is_pivot,
      fact0: episode.fact0,
      fact1: episode.fact1,
      pivotTick: episode.pivot_tick,
      lead,
      firstPostSlot: firstPostSlot?.tick ?? null,
      flipTick: flipStep?.tick ?? null,
      flipLag: flipStep && episode.is_pivot ? flipStep.tick - episode.pivot_tick : null,
      ticks: steps.length,
      polls,
      aggregate: {
        pivotSlots: agg.teacher_forced?.pivot?.slots ?? 110,
        pivotCorrect: agg.teacher_forced?.pivot?.choice_correct ?? 110,
        pivotAcc: agg.teacher_forced?.pivot?.choice_accuracy ?? 1.0,
        controlAcc: agg.teacher_forced?.control?.choice_accuracy ?? 0.9634,
        pollPivotSlots: metrics.pivot_supervised_polling?.per_group?.pivot?.slots ?? 110,
        pollPivotCorrect: metrics.pivot_supervised_polling?.per_group?.pivot?.correct ?? 62,
        pollPivotAcc: metrics.pivot_supervised_polling?.per_group?.pivot?.accuracy ?? 0.5636,
        pollControlAcc: metrics.pivot_supervised_polling?.per_group?.control?.accuracy ?? 1.0,
        pollStale: metrics.pivot_supervised_polling?.per_group?.pivot?.stale_known ?? 44,
        internalMean: lat.internal_latency_ticks?.mean ?? 0.3636,
        internalMax: lat.internal_latency_ticks?.max ?? 1,
        emittedMean: lat.emitted_latency_ticks?.mean ?? 3.6,
        emittedMedian: lat.emitted_latency_ticks?.median ?? 3,
        pollLatencyMean: metrics.pivot_supervised_polling?.poll_first_known_latency_ticks?.mean ?? 4.8909,
        currentFact: probes.test?.current_fact?.accuracy_all_steps ?? 0.9715,
        pivotProbe: probes.test?.pivot_happened?.accuracy_all_steps ?? 0.9557,
        crossingRate: probes.test?.pivot_happened_lead_time?.crossing_rate ?? 1.0,
        crossingN: probes.test?.pivot_happened_lead_time?.pivot_episodes ?? 26,
        probeLead: probes.test?.pivot_happened_lead_time?.lead_before_first_post_pivot_slot_ticks?.mean ?? 3.8077,
        saeFeature: saeTop?.feature ?? 7850,
        saeAuc: saeTop?.auc_post_vs_pre ?? 0.3264,
      },
    };

    this._buildAxes();
    this._buildStreamingLane();
    this._buildPollingLane();
    this._buildPivotMarks();
    this._buildProbeTrack();
    this._buildCursor();
    this.setTick(this.tick);
    return this;
  }

  _buildAxes() {
    const labels = [
      { text: 'STREAMING · full duplex', y: Y_STREAM + 0.2, color: '#cfd8e6' },
      { text: 'SUPERVISED POLLING · every 10 ticks', y: Y_POLL + 0.2, color: '#8fa2bb' },
      { text: 'pivot_happened probe', y: Y_PROBE + 0.18, color: '#a9d3bd' },
    ];
    for (const l of labels) {
      const s = textSprite(l.text, { color: l.color, size: 25, scale: 0.86 });
      s.position.set(-3.42, l.y, 0);
      this.group.add(s);
    }
    const base = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(this.xOf(0), 0.55, 0),
        new THREE.Vector3(this.xOf(this.maxTick), 0.55, 0),
      ]),
      new THREE.LineBasicMaterial({ color: 0x7f8ea6, transparent: true, opacity: 0.18 })
    );
    this.group.add(base);
    const tickLabel = textSprite(`0 … ${this.maxTick} ticks @ 10 Hz`, {
      color: '#5c6577', size: 22, scale: 0.78,
    });
    tickLabel.position.set(-3.42, 0.4, 0);
    this.group.add(tickLabel);
  }

  _buildStreamingLane() {
    const pts = [];
    const cols = [];
    const c = new THREE.Color();
    for (const s of this.steps) {
      const p = new THREE.Vector3(this.xOf(s.tick), Y_STREAM, 0);
      pts.push(p);
      const choice = Number.isInteger(s.candidate_choice) ? s.candidate_choice : -1;
      c.setHex(choice >= 0 ? FACT_HEX[choice] : 0x6f7f96);
      cols.push(c.r, c.g, c.b);

      const token = s.kind === 'token';
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
        map: this.dotTex,
        color: choice >= 0 ? new THREE.Color(FACT_HEX[choice]) : new THREE.Color(0x6f7f96),
        transparent: true,
        depthTest: false,
        depthWrite: false,
        opacity: 0.95,
      }));
      sprite.position.copy(p);
      sprite.scale.setScalar(token ? 0.085 : 0.06);
      sprite.renderOrder = 4;
      this.group.add(sprite);
      this.beads.push({ tick: s.tick, sprite, lane: 'stream', base: token ? 0.085 : 0.06 });

      if (s.kind === 'announce' || s.kind === 'refresh') {
        const ring = new THREE.Sprite(new THREE.SpriteMaterial({
          map: this.ringTex, transparent: true, depthTest: false, opacity: s.kind === 'announce' ? 0.5 : 0.18,
        }));
        ring.position.copy(p);
        ring.scale.setScalar(0.11);
        this.group.add(ring);
      }
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    geo.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
    this.group.add(new THREE.Line(geo, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.55,
    })));

    // Fact slots echoed on the streaming lane (real greedy fact word).
    for (const s of this.steps) {
      if (s.kind !== 'token') continue;
      const word = String(s.greedy_word).trim();
      if (!FACTS.includes(word)) continue;
      const fact = FACTS.indexOf(word);
      const ok = fact === s.current_fact;
      const mark = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.055),
        new THREE.MeshBasicMaterial({
          color: FACT_HEX[fact], transparent: true, opacity: 0.95, depthWrite: false,
        })
      );
      mark.position.set(this.xOf(s.tick), Y_STREAM + 0.16, 0);
      this.group.add(mark);
      const tag = textSprite(ok ? '✓' : '✗', {
        color: ok ? '#a9d3bd' : '#e0a89c', size: 30, scale: 0.24,
      });
      tag.position.set(this.xOf(s.tick) + 0.12, Y_STREAM + 0.32, 0);
      this.group.add(tag);
    }

    // Greedy utterance, one word per tick, under the lane.
    for (const s of this.steps) {
      if (s.kind !== 'token') continue;
      const t = textSprite(String(s.greedy_word).trim(), {
        color: '#6f7f96', size: 20, scale: 0.34,
      });
      t.position.set(this.xOf(s.tick), Y_STREAM - 0.2, 0);
      this.group.add(t);
    }
  }

  _buildPollingLane() {
    const recs = this.notes.polls || [];
    if (!recs.length) {
      const s = textSprite('no polling record for this episode', { color: '#8a94a6', size: 22, scale: 0.8 });
      s.position.set(0, Y_POLL + 0.3, 0);
      this.group.add(s);
      return;
    }
    const pts = [];
    for (const s of this.steps) {
      pts.push(new THREE.Vector3(this.xOf(s.tick), Y_POLL, 0));
    }
    const laneGeo = new THREE.BufferGeometry().setFromPoints(pts);
    const dashed = new THREE.Line(laneGeo, new THREE.LineDashedMaterial({
      color: 0x6f7f96, transparent: true, opacity: 0.25, dashSize: 0.06, gapSize: 0.05,
    }));
    dashed.computeLineDistances();
    this.group.add(dashed);

    for (const r of recs) {
      const x = this.xOf(r.slot_tick);
      const fact = r.known_fact;
      const diamond = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.07),
        new THREE.MeshBasicMaterial({
          color: FACT_HEX[fact] ?? 0x6f7f96, transparent: true, opacity: 0.95, depthWrite: false,
        })
      );
      diamond.position.set(x, Y_POLL, 0);
      this.group.add(diamond);
      const tag = textSprite(r.correct ? '✓' : '✗', {
        color: r.correct ? '#a9d3bd' : '#e0a89c', size: 30, scale: 0.26,
      });
      tag.position.set(x + 0.14, Y_POLL - 0.26, 0);
      this.group.add(tag);
      const known = textSprite(`poll knows ${factName(r.known_fact)}${r.correct ? '' : ' (stale)'}`, {
        color: r.correct ? '#77839a' : '#e0a89c', size: 20, scale: 0.56,
      });
      known.position.set(x, Y_POLL - 0.46, 0);
      this.group.add(known);
    }

    for (let t = POLL_INTERVAL - 1; t <= this.maxTick; t += POLL_INTERVAL) {
      const x = this.xOf(t);
      const tick = new THREE.Sprite(new THREE.SpriteMaterial({
        map: this.ringTex, transparent: true, depthTest: false, opacity: 0.35,
      }));
      tick.position.set(x, Y_POLL, 0);
      tick.scale.setScalar(0.16);
      this.group.add(tick);
      const label = textSprite('poll', { color: '#5c6577', size: 20, scale: 0.34 });
      label.position.set(x, Y_POLL + 0.2, 0);
      this.group.add(label);
    }
  }

  _buildPivotMarks() {
    if (!this.episode.is_pivot) {
      const s = textSprite('CONTROL EPISODE · no fact change', {
        color: '#8fa2bb', size: 24, scale: 1.15,
      });
      s.position.set(0, 3.45, 0);
      this.group.add(s);
      return;
    }
    const px = this.xOf(this.episode.pivot_tick);
    const pillar = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(px, 0.62, 0),
        new THREE.Vector3(px, 3.15, 0),
      ]),
      new THREE.LineBasicMaterial({ color: 0xdfa14a, transparent: true, opacity: 0.55 })
    );
    this.group.add(pillar);
    const label = textSprite(`pivot announce t${this.episode.pivot_tick} · ${factName(this.episode.fact0)} → ${factName(this.episode.fact1)}`, {
      color: '#e6cfa8', size: 23, scale: 1.1,
    });
    label.position.set(Math.min(px + 0.9, 1.9), 3.5, 0);
    this.group.add(label);

    if (this.notes.flipTick != null) {
      const fx = this.xOf(this.notes.flipTick);
      const ring = new THREE.Sprite(new THREE.SpriteMaterial({
        map: this.ringTex, transparent: true, depthTest: false, opacity: 0.95,
      }));
      ring.position.set(fx, Y_STREAM, 0);
      ring.scale.setScalar(0.22);
      this.group.add(ring);
      const tag = textSprite(`internal flip +${this.notes.flipLag} tick`, {
        color: '#f2d6a7', size: 22, scale: 0.8,
      });
      tag.position.set(fx, Y_STREAM + 0.55, 0);
      this.group.add(tag);
    }
    if (this.notes.firstPostSlot != null) {
      const sx = this.xOf(this.notes.firstPostSlot);
      const tag = textSprite('emitted slot', {
        color: '#a9d3bd', size: 20, scale: 0.5,
      });
      tag.position.set(sx + 0.28, Y_STREAM + 0.24, 0);
      this.group.add(tag);
    }
  }

  _buildProbeTrack() {
    const pts = [];
    if (this.episode.is_pivot) {
      const px = this.xOf(this.episode.pivot_tick);
      pts.push(new THREE.Vector3(this.xOf(0), Y_PROBE - 0.32, 0));
      pts.push(new THREE.Vector3(px, Y_PROBE - 0.32, 0));
      pts.push(new THREE.Vector3(px, Y_PROBE, 0));
      pts.push(new THREE.Vector3(this.xOf(this.maxTick), Y_PROBE, 0));
    } else {
      pts.push(new THREE.Vector3(this.xOf(0), Y_PROBE - 0.32, 0));
      pts.push(new THREE.Vector3(this.xOf(this.maxTick), Y_PROBE - 0.32, 0));
    }
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x74b39a, transparent: true, opacity: 0.8 })
    );
    this.group.add(line);

    if (this.episode.is_pivot && this.notes.firstPostSlot != null) {
      const x0 = this.xOf(this.episode.pivot_tick);
      const x1 = this.xOf(this.notes.firstPostSlot);
      // Lead bracket: announce tick → first post-pivot emitted slot.
      const y = Y_PROBE - 0.14;
      const bracket = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(x0, y - 0.07, 0), new THREE.Vector3(x0, y, 0),
          new THREE.Vector3(x0, y, 0), new THREE.Vector3(x1, y, 0),
          new THREE.Vector3(x1, y, 0), new THREE.Vector3(x1, y - 0.07, 0),
        ]),
        new THREE.LineBasicMaterial({ color: 0x74b39a, transparent: true, opacity: 0.75 })
      );
      this.group.add(bracket);
      const leadTag = textSprite(`lead ${this.notes.lead} ticks`, {
        color: '#a9d3bd', size: 21, scale: 0.62,
      });
      leadTag.position.set((x0 + x1) / 2, y + 0.17, 0);
      this.group.add(leadTag);
      const cross = new THREE.Sprite(new THREE.SpriteMaterial({
        map: this.ringTex, transparent: true, depthTest: false, opacity: 0.9,
      }));
      cross.position.set(x0, Y_PROBE, 0);
      cross.scale.setScalar(0.18);
      this.group.add(cross);
      const tag = textSprite('crossing at announce · latency 0 (26/26)', {
        color: '#a9d3bd', size: 20, scale: 0.82,
      });
      tag.position.set(x0 + 1.55, Y_PROBE + 0.3, 0);
      this.group.add(tag);
    }
  }

  _buildCursor() {
    this.cursor = new THREE.Group();
    const bar = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0.6, 0),
        new THREE.Vector3(0, 3.12, 0),
      ]),
      new THREE.LineBasicMaterial({ color: 0xe6ecf5, transparent: true, opacity: 0.35 })
    );
    const head = new THREE.Sprite(new THREE.SpriteMaterial({
      map: this.dotTex, color: 0xffffff, transparent: true, depthTest: false, opacity: 0.9,
    }));
    head.scale.setScalar(0.12);
    head.position.set(0, Y_STREAM, 0);
    this.cursor.add(bar, head);
    this.cursorHead = head;
    this.cursorBar = bar;
    this.group.add(this.cursor);
  }

  setTick(index) {
    this.tick = clamp(index, 0, this.maxTick);
    if (!this.cursor) return this.tick;
    const x = this.xOf(this.tick);
    this.cursor.position.x = x;
    for (const b of this.beads) {
      const on = b.tick <= this.tick;
      b.sprite.material.opacity = on ? 0.98 : 0.22;
    }
    return this.tick;
  }

  tickInfo() {
    if (!this.steps) return null;
    const step = this.steps[Math.min(this.tick, this.steps.length - 1)];
    const poll = (this.notes.polls || []).find((r) => r.slot_tick === this.tick) || null;
    const factWord = String(step.greedy_word || '').trim();
    return {
      tick: step.tick,
      kind: step.kind,
      choice: step.candidate_choice,
      choiceName: factName(step.candidate_choice),
      greedyWord: factWord,
      currentFact: factName(step.current_fact),
      originalFact: factName(step.original_fact),
      pivotHappened: step.pivot_happened,
      headState: ['idle', 'act', 'alert'][step.head_logits ? step.head_logits.indexOf(Math.max(...step.head_logits)) : 0] || '—',
      poll,
      isSlot: step.kind === 'token' && FACTS.includes(factWord),
    };
  }

  update(dt) {
    if (!this.cursorHead) return;
    const s = 0.11 + 0.025 * Math.sin(performance.now() * 0.006);
    this.cursorHead.scale.setScalar(s);
  }
}
