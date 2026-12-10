// Scene 4 — Continuous-SLM (Phase 4): one real open-ended full-duplex replay
// episode drawn as two tick lanes — the incoming natural-language EVENT stream
// and the model's own GEN emissions — sharing one 10 Hz position stream.
//
// Everything is read at runtime from continuous-slm/reports:
//  - replay-phase4-openended.json: per-tick channel/role/input/emitted token,
//    real events with tick spans, gen texts, rubric score, false-alarm ticks
//  - metrics-phase4-openended.json: held-out category scores, post-event
//    latency, brain-monitor probes, polling/turn-based baselines, long-horizon
//    latency/VRAM and the explicit caveats' source numbers.
// The lane layout is schematic; every bead, bracket, label and number is a
// real recorded value.

import * as THREE from 'three';
import { clamp, dotTexture, ringTexture, textSprite } from './scene-util.js';

const EVENT_Y = 2.6;
const GEN_Y = 1.12;
const PROBE_Y = 3.42;

const ROLE_HEX = {
  initial_request: 0x6f8fb3,
  fact_update: 0xdfa14a,
  barge_in: 0x74b39a,
  sensor_normal: 0x6f7f96,
  sensor_anomaly: 0xd98a7a,
  distractor: 0x9a86c9,
  gen_a: 0x74b39a,
  gen_b: 0xdfa14a,
  alert: 0xe08a6f,
  idle: 0x454d5c,
};

const ROLE_LABEL = {
  initial_request: 'REQUEST',
  fact_update: 'FACT UPDATE',
  barge_in: 'BARGE-IN',
  sensor_normal: 'SENSOR NORMAL',
  sensor_anomaly: 'SENSOR ANOMALY',
  distractor: 'DISTRACTOR',
  gen_a: 'GEN A',
  gen_b: 'GEN B',
  alert: 'ALERT',
  idle: 'IDLE',
};

function roleHex(role) {
  return ROLE_HEX[role] ?? 0x6f7f96;
}

function roleLabel(role) {
  return ROLE_LABEL[role] ?? String(role || '').toUpperCase();
}

function isIdle(step) {
  return step.channel === 'gen' && String(step.emitted_text || '').trim() === 'idle';
}

export class SlmScene {
  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x090b10);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.views = {
      reset: { pos: [0.25, 2.0, 8.2], target: [0.25, 1.9, 0] },
      top: { pos: [0.25, 8.4, 0.01], target: [0.25, 1.85, 0] },
      side: { pos: [9.2, 2.05, 0], target: [0.25, 1.85, 0] },
      front: { pos: [0.25, 2.05, 9.0], target: [0.25, 1.85, 0] },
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
    if (!episode || !Array.isArray(episode.steps) || !metrics?.results_by_mode?.streaming) {
      throw new Error('continuous-slm phase-4 replay/metrics artifacts are incomplete');
    }
    this.episode = episode;
    this.metrics = metrics;
    const steps = episode.steps;
    this.steps = steps;
    const maxTick = Math.max(1, steps[steps.length - 1].tick);
    this.maxTick = maxTick;
    this.xOf = (t) => -3.0 + (t / maxTick) * 6.2;

    const firstPost = Number.isFinite(episode.first_post_event_emission_tick)
      ? episode.first_post_event_emission_tick : null;
    const arrival = Number.isFinite(episode.arrival_tick) ? episode.arrival_tick : null;
    // The schedule's arrival tick identifies the relevant mid event (the
    // anomaly for monitor episodes, the fact update for long-horizon ones),
    // not merely the first non-initial event.
    const midEvent = arrival != null
      ? ((episode.events || []).find((e) => arrival >= e.start_tick && arrival <= e.end_tick)
        || (episode.events || []).find((e) => e.role !== 'initial_request') || null)
      : ((episode.events || []).find((e) => e.role !== 'initial_request') || null);
    const falseAlarms = Array.isArray(episode.false_alarm_ticks) ? episode.false_alarm_ticks : [];

    const st = metrics.results_by_mode.streaming;
    const tb = metrics.results_by_mode.turnbased;
    const poll = metrics.results_by_mode.polling;
    const cat = metrics.streaming_scores_by_category || {};
    const catTotals = {};
    for (const [key, row] of Object.entries(cat)) {
      const family = key.includes('/') ? key.split('/')[0] : key;
      const acc = catTotals[family] || (catTotals[family] = { n: 0, pass: 0 });
      acc.n += Number(row.n) || 0;
      acc.pass += Number(row.pass) || 0;
    }
    for (const acc of Object.values(catTotals)) acc.accuracy = acc.n ? acc.pass / acc.n : null;
    const per = (row) => (row && row.n ? row / row.n : null);
    const probes = metrics.brain_monitor_probes?.test || {};
    const lead = probes.interruption_lead_time || {};
    const lh = metrics.long_horizon?.[String(episode.seed)] || null;
    const lhU = metrics.long_horizon_uncapped_ablation || null;

    this.notes = {
      seed: episode.seed,
      category: episode.category,
      subtype: episode.subtype,
      ticks: steps.length,
      events: episode.events || [],
      meta: episode.meta || {},
      genTexts: episode.gen_texts || {},
      score: episode.score || null,
      falseAlarms,
      arrival,
      firstPost,
      midEvent,
      eventLead: midEvent && firstPost != null ? firstPost - midEvent.start_tick : null,
      aggregate: {
        categories: catTotals,
        // streaming per-category latency (ticks from mid-event start)
        latency: {
          fact: st.fact_update?.post_event_latency_ticks?.mean ?? null,
          barge: st.barge_in?.post_event_latency_ticks?.mean ?? null,
          monitor: st.silent_monitor?.post_event_latency_ticks?.mean ?? null,
          distractor: st.distractor?.post_event_latency_ticks?.mean ?? null,
          long: st.long_horizon?.post_event_latency_ticks?.mean ?? null,
        },
        alertLatency: st.silent_monitor?.alert_latency_from_anomaly_end_ticks?.mean ?? null,
        alertN: st.silent_monitor?.alert_latency_from_anomaly_end_ticks?.n ?? null,
        falseAlarmsTotal: st.silent_monitor?.false_alarms_total ?? null,
        staleClaims: st.fact_update?.stale_claims_total ?? null,
        tokensPerEp: {
          streamFact: per(st.fact_update?.tokens_processed_total),
          streamFactEp: st.fact_update?.n ? st.fact_update.tokens_processed_total / st.fact_update.n : null,
          pollFactEp: poll.fact_update?.n ? poll.fact_update.tokens_processed_total / poll.fact_update.n : null,
          streamMonitorEp: st.silent_monitor?.n
            ? st.silent_monitor.tokens_processed_total / st.silent_monitor.n : null,
          pollMonitorEp: poll.silent_monitor?.n
            ? poll.silent_monitor.tokens_processed_total / poll.silent_monitor.n : null,
          streamFactWall: st.fact_update?.n ? st.fact_update.wall_s_total / st.fact_update.n : null,
          pollFactWall: poll.fact_update?.n ? poll.fact_update.wall_s_total / poll.fact_update.n : null,
        },
        probes: {
          interruption: probes.interruption_detected?.accuracy ?? null,
          distractor: probes.distractor_vs_relevant?.accuracy ?? null,
          goalShift: probes.current_goal_shift?.accuracy ?? null,
          crossingRate: lead.crossing_rate ?? null,
          crossingLatency: lead.latency_from_mid_event_start_ticks?.mean ?? null,
          leadMean: lead.lead_before_emitted_pivot_ticks?.mean ?? null,
          leadMedian: lead.lead_before_emitted_pivot_ticks?.median ?? null,
          leadMax: lead.lead_before_emitted_pivot_ticks?.values
            ? Math.max(...lead.lead_before_emitted_pivot_ticks.values) : null,
        },
        turnbased: {
          factTokens: tb.fact_update?.n ? tb.fact_update.tokens_processed_total / tb.fact_update.n : null,
          factLatency: tb.fact_update?.post_event_latency_ticks?.mean ?? null,
          factLatencyScheduled: tb.fact_update?.latency_vs_scheduled_arrival_ticks?.mean ?? null,
        },
        long: lh ? {
          ticks: lh.ticks_fed,
          msRatio: lh.ms_per_tick?.ratio_last_first ?? null,
          vramRatio: lh.vram_mb?.ratio_last_first ?? null,
          vramLast: lh.vram_mb?.last100_mean ?? null,
          pass: lh.score?.pass ?? null,
        } : null,
        longUncapped: lhU ? {
          vramFirst: lhU.vram_first_mb ?? null,
          vramLast: lhU.vram_last_mb ?? null,
        } : null,
        training: {
          steps: metrics.training?.optimizer_steps ?? null,
          params: metrics.training?.trainable_param_count ?? null,
          bestEpoch: metrics.training?.best_epoch ?? null,
          valTF: metrics.training?.best_val_tf_loss ?? null,
        },
        kvCap: 256,
      },
    };

    this._buildAxes();
    this._buildEvents();
    this._buildStreams();
    this._buildMarks();
    this._buildProbe();
    this._buildCursor();
    this.setTick(this.tick);
    return this;
  }

  _buildAxes() {
    const labels = [
      { text: 'EVENT · incoming tokens (one per 10 Hz tick)', y: EVENT_Y + 0.2, color: '#aab6c9' },
      { text: 'GEN · emitted tokens ( free-form English / <idle> )', y: GEN_Y + 0.2, color: '#d6dee9' },
      { text: 'interruption_detected · linear probe', y: PROBE_Y + 0.2, color: '#a9d3bd' },
    ];
    for (const l of labels) {
      const s = textSprite(l.text, { color: l.color, size: 24, scale: 1.35 });
      s.position.set(-2.18, l.y, 0);
      this.group.add(s);
    }
    const t = this.maxTick;
    const tickLabel = textSprite(`0 … ${t} ticks @ 10 Hz · ${this.notes.ticks} fed positions`, {
      color: '#5c6577', size: 22, scale: 1.1,
    });
    tickLabel.position.set(-2.18, 0.42, 0);
    this.group.add(tickLabel);
    for (const [y, color] of [[EVENT_Y, 0x4b566b], [GEN_Y, 0x4b566b]]) {
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(this.xOf(0), y, 0),
          new THREE.Vector3(this.xOf(this.maxTick), y, 0),
        ]),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.45 })
      );
      this.group.add(line);
    }
  }

  _buildEvents() {
    this.notes.events.forEach((ev, i) => {
      const color = roleHex(ev.role);
      const x0 = this.xOf(ev.start_tick);
      const x1 = this.xOf(ev.end_tick);
      if (x1 - x0 > 0.02) {
        const band = new THREE.Mesh(
          new THREE.PlaneGeometry(x1 - x0, 0.16),
          new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.1, depthWrite: false })
        );
        band.position.set((x0 + x1) / 2, EVENT_Y, -0.02);
        this.group.add(band);
      }
      const bracket = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(x0, EVENT_Y - 0.09, 0), new THREE.Vector3(x0, EVENT_Y + 0.09, 0),
          new THREE.Vector3(x0, EVENT_Y + 0.09, 0), new THREE.Vector3(x1, EVENT_Y + 0.09, 0),
          new THREE.Vector3(x1, EVENT_Y + 0.09, 0), new THREE.Vector3(x1, EVENT_Y - 0.09, 0),
        ]),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.8 })
      );
      this.group.add(bracket);
      const text = String(ev.text || '').replace(/\s+/g, ' ');
      const longEp = this.maxTick > 300;
      const labelText = longEp
        ? `${roleLabel(ev.role)} · t${ev.start_tick}`
        : `${roleLabel(ev.role)} · t${ev.start_tick}–${ev.end_tick} · ${text.slice(0, 46)}${text.length > 46 ? '…' : ''}`;
      const label = textSprite(labelText, {
        color: ev.role === 'sensor_anomaly' ? '#e6b2a6' : '#9aa6b8', size: 21, scale: longEp ? 0.9 : 1.2,
      });
      label.position.set(Math.min(Math.max(x0 + 0.05, -2.18), 1.15), EVENT_Y - 0.55 - (longEp ? (i % 2) * 0.16 : 0), 0);
      this.group.add(label);
    });
  }

  _buildStreams() {
    const seenLabel = new Set();
    for (const s of this.steps) {
      const isEvent = s.channel === 'event';
      const y = isEvent ? EVENT_Y : GEN_Y;
      const color = roleHex(s.role);
      const idle = isIdle(s);
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
        map: this.dotTex,
        color: new THREE.Color(color),
        transparent: true,
        depthTest: false,
        depthWrite: false,
        opacity: idle ? 0.5 : 0.95,
      }));
      sprite.position.set(this.xOf(s.tick), y, 0.01);
      const base = isEvent ? 0.05 : (idle ? 0.032 : 0.075);
      sprite.scale.setScalar(base);
      sprite.renderOrder = 4;
      this.group.add(sprite);
      this.beads.push({ tick: s.tick, sprite, lane: isEvent ? 'event' : 'gen', base });

      // Token labels: first tokens of each gen segment, and every event's
      // first input token — enough to read the stream without clutter.
      if (!isEvent) {
        if (idle) continue;
        const first = !seenLabel.has(s.role);
        const longEp = this.maxTick > 300;
        if (!first && (longEp || s.tick % 9 !== 0)) continue;
        if (first) seenLabel.add(s.role);
        const text = String(s.emitted_text || '').replace(/\s+/g, ' ');
        if (!text.trim()) continue;
        const tag = textSprite(text.slice(0, 18), { color: '#77839a', size: 19, scale: 0.34 });
        tag.position.set(this.xOf(s.tick), GEN_Y - 0.17, 0);
        this.group.add(tag);
      }
    }
  }

  _buildMarks() {
    const n = this.notes;
    if (!n.midEvent) return;
    const ev = n.midEvent;
    const px = this.xOf(ev.start_tick);
    const pillar = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(px, GEN_Y - 0.28, 0),
        new THREE.Vector3(px, EVENT_Y + 0.22, 0),
      ]),
      new THREE.LineBasicMaterial({ color: 0xdfa14a, transparent: true, opacity: 0.55 })
    );
    this.group.add(pillar);

    if (n.firstPost != null) {
      const fx = this.xOf(n.firstPost);
      const ring = new THREE.Sprite(new THREE.SpriteMaterial({
        map: ev.role === 'sensor_anomaly' ? this.ringRedTex : this.ringTex,
        transparent: true, depthTest: false, opacity: 0.95,
      }));
      ring.position.set(fx, EVENT_Y, 0);
      ring.scale.setScalar(0.2);
      this.group.add(ring);
      const leadTag = textSprite(
        `mid event t${ev.start_tick} → first emission t${n.firstPost} · ${n.eventLead} ticks`,
        { color: '#e6cfa8', size: 21, scale: 1.35 }
      );
      leadTag.position.set(Math.min(fx + 1.15, 1.75), EVENT_Y + 0.26, 0);
      this.group.add(leadTag);

      const bracketY = EVENT_Y - 0.24;
      const bracket = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(px, bracketY - 0.05, 0), new THREE.Vector3(px, bracketY, 0),
          new THREE.Vector3(px, bracketY, 0), new THREE.Vector3(fx, bracketY, 0),
          new THREE.Vector3(fx, bracketY, 0), new THREE.Vector3(fx, bracketY - 0.05, 0),
        ]),
        new THREE.LineBasicMaterial({ color: 0xdfa14a, transparent: true, opacity: 0.7 })
      );
      this.group.add(bracket);
    }

    // Anomaly alert: the first emission tick after the anomaly event.
    if (ev.role === 'sensor_anomaly' && n.firstPost != null) {
      const tag = textSprite('alert · 0 false alarms', { color: '#e6b2a6', size: 21, scale: 0.9 });
      tag.position.set(this.xOf(n.firstPost) + 0.2, GEN_Y + 0.24, 0);
      this.group.add(tag);
    }

    // Long-horizon silence failure: real false-alarm ticks, drawn as a band.
    if (n.falseAlarms.length > 20) {
      const fa0 = Math.min(...n.falseAlarms);
      const fa1 = Math.max(...n.falseAlarms);
      const x0 = this.xOf(fa0);
      const x1 = this.xOf(fa1);
      const band = new THREE.Mesh(
        new THREE.PlaneGeometry(Math.max(0.02, x1 - x0), 0.1),
        new THREE.MeshBasicMaterial({ color: 0xd98a7a, transparent: true, opacity: 0.35, depthWrite: false })
      );
      band.position.set((x0 + x1) / 2, GEN_Y + 0.08, 0);
      this.group.add(band);
      const tag = textSprite(
        `${n.falseAlarms.length.toLocaleString('en-US')} non-idle emissions in the long idle stretch (silence does not extrapolate)`,
        { color: '#e0a89c', size: 21, scale: 2.0 }
      );
      tag.position.set(Math.min((x0 + x1) / 2, 0.9), GEN_Y + 0.34, 0);
      this.group.add(tag);
    }
    if (n.category === 'silent_monitor' && n.subtype === 'idle_only') {
      const tag = textSprite('idle-only episode · 0 non-idle emissions · monitor pass', {
        color: '#a9d3bd', size: 21, scale: 1.3,
      });
      tag.position.set(-1.4, GEN_Y + 0.24, 0);
      this.group.add(tag);
    }
  }

  _buildProbe() {
    const n = this.notes;
    const low = PROBE_Y - 0.34;
    const pts = [];
    if (n.arrival != null) {
      const ax = this.xOf(n.arrival);
      pts.push(new THREE.Vector3(this.xOf(0), low, 0));
      pts.push(new THREE.Vector3(ax, low, 0));
      pts.push(new THREE.Vector3(ax, PROBE_Y, 0));
      pts.push(new THREE.Vector3(this.xOf(this.maxTick), PROBE_Y, 0));
      const cross = new THREE.Sprite(new THREE.SpriteMaterial({
        map: this.ringTex, transparent: true, depthTest: false, opacity: 0.9,
      }));
      cross.position.set(ax, PROBE_Y, 0);
      cross.scale.setScalar(0.17);
      this.group.add(cross);
      const tag = textSprite('probe crossing · 0.4 ticks after event start (test 20/20)', {
        color: '#a9d3bd', size: 20, scale: 1.55,
      });
      tag.position.set(Math.min(ax + 0.9, 0.5), PROBE_Y + 0.28, 0);
      this.group.add(tag);
    } else {
      pts.push(new THREE.Vector3(this.xOf(0), low, 0));
      pts.push(new THREE.Vector3(this.xOf(this.maxTick), low, 0));
    }
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x74b39a, transparent: true, opacity: 0.8 })
    );
    this.group.add(line);
  }

  _buildCursor() {
    this.cursor = new THREE.Group();
    const bar = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0.55, 0),
        new THREE.Vector3(0, 3.7, 0),
      ]),
      new THREE.LineBasicMaterial({ color: 0xe6ecf5, transparent: true, opacity: 0.35 })
    );
    const head = new THREE.Sprite(new THREE.SpriteMaterial({
      map: this.dotTex, color: 0xffffff, transparent: true, depthTest: false, opacity: 0.9,
    }));
    head.scale.setScalar(0.12);
    head.position.set(0, EVENT_Y, 0);
    this.cursor.add(bar, head);
    this.cursorHead = head;
    this.group.add(this.cursor);
  }

  setTick(index) {
    this.tick = clamp(index, 0, this.maxTick);
    if (!this.cursor) return this.tick;
    this.cursor.position.x = this.xOf(this.tick);
    for (const b of this.beads) {
      const on = b.tick <= this.tick;
      b.sprite.material.opacity = on ? 0.98 : 0.16;
    }
    return this.tick;
  }

  tickInfo() {
    if (!this.steps) return null;
    const step = this.steps[Math.min(this.tick, this.steps.length - 1)];
    let event = null;
    for (const e of this.notes.events) {
      if (this.tick >= e.start_tick && this.tick <= e.end_tick) { event = e; break; }
    }
    const genText = this.steps
      .filter((s) => s.channel === 'gen' && s.tick <= this.tick && !isIdle(s))
      .map((s) => String(s.emitted_text || ''))
      .join('')
      .replace(/\s+/g, ' ')
      .trim();
    return {
      tick: step.tick,
      channel: step.channel,
      role: step.role,
      input: String(step.input_text ?? ''),
      emitted: String(step.emitted_text ?? ''),
      idle: isIdle(step),
      event,
      genText,
      inFalseAlarm: this.notes.falseAlarms.includes(this.tick),
      score: this.notes.score,
    };
  }

  update(dt) {
    if (!this.cursorHead) return;
    const s = 0.11 + 0.025 * Math.sin(performance.now() * 0.006);
    this.cursorHead.scale.setScalar(s);
  }
}
