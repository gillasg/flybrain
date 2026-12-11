// Shared mech-interp viewer: scene switching, camera presets, timeline,
// flybrain picking/lesions, and the neural-twins bridge controls.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { loadFlybrain, loadSae, loadTwins, loadLoopscope, loadFrontier, loadSlm, fmtInt, fmtNum, fmtPct } from './data.js';
import { saeFeatureCss } from './colors.js';
import { FlybrainScene } from './flybrain-scene.js';
import { TwinsScene } from './twins-scene.js';
import { LoopscopeScene } from './loopscope-scene.js';
import { SlmScene } from './slm-scene.js';
import { FrontierScene } from './frontier-scene.js';
import { ArenaInset } from './arena.js';

const $ = (id) => document.getElementById(id);
const FRAME_MS = 260;
const LOOP_VISIT_MS = 170;
const SLM_TICK_MS = 100;

const canvas = $('stage');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight, false);
renderer.setClearColor(0x090b10, 1);
renderer.outputColorSpace = THREE.SRGBColorSpace;

const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.01, 120);
camera.position.set(1.35, 1.02, 1.78);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.075;
controls.rotateSpeed = 0.72;
controls.zoomSpeed = 0.85;
controls.panSpeed = 0.6;
controls.screenSpacePanning = true;
controls.minDistance = 0.55;
controls.maxDistance = 8;

const fly = new FlybrainScene();
const twins = new TwinsScene();
const loop = new LoopscopeScene();
const slm = new SlmScene();
const frontier = new FrontierScene();
const arena = new ArenaInset($('arena-canvas'), $('arena-stats'), $('sens-bars'), $('arena-episode'));

let active = 'flybrain';
let colorMode = 'regions';
let saePayload = null;
let flyPayload = null;
let twinRuns = null;
let twinUrls = {};
let activeRun = 'run3';
let loopPayload = null;
let frontierPayload = null;
let slmPayload = null;
let loopPromptIndex = 0;
let loopVisit = 0;
let loopPlaying = false;
let loopAcc = 0;
let slmKey = null;
let slmSeed = null;
let slmTick = 0;
let slmPlaying = false;
let slmAcc = 0;
let playing = false;
let frameIndex = 0;
let lastTs = performance.now();
let playAcc = 0;
let fpsAcc = 0;
let fpsFrames = 0;
let tween = null;

// ---------- camera ----------
function sceneObject() {
  if (active === 'twins') return twins;
  if (active === 'loop') return loop;
  if (active === 'loop5') return frontier;
  if (active === 'slm') return slm;
  return fly;
}

function applyView(view, instant = false) {
  const pos = new THREE.Vector3(...view.pos);
  const target = new THREE.Vector3(...view.target);
  if (instant) {
    tween = null;
    controls.enabled = true;
    camera.position.copy(pos);
    controls.target.copy(target);
    controls.update();
    return;
  }
  tween = {
    t: 0,
    dur: 0.55,
    fromPos: camera.position.clone(),
    toPos: pos,
    fromTarget: controls.target.clone(),
    toTarget: target,
  };
  controls.enabled = false;
}

function updateTween(dt) {
  if (!tween) return;
  tween.t += dt;
  const k = Math.min(1, tween.t / tween.dur);
  const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
  camera.position.lerpVectors(tween.fromPos, tween.toPos, e);
  controls.target.lerpVectors(tween.fromTarget, tween.toTarget, e);
  if (k >= 1) {
    tween = null;
    controls.enabled = true;
  }
}

function configureControls(scene) {
  controls.minDistance = scene.minDistance;
  controls.maxDistance = scene.maxDistance;
}

// ---------- scene switching ----------
function setScene(name) {
  active = name;
  document.body.classList.toggle('scene-flybrain', name === 'flybrain');
  document.body.classList.toggle('scene-twins', name === 'twins');
  document.body.classList.toggle('scene-loop', name === 'loop');
  document.body.classList.toggle('scene-loop5', name === 'loop5');
  document.body.classList.toggle('scene-slm', name === 'slm');
  for (const btn of $('scenes').querySelectorAll('button')) {
    const on = btn.dataset.scene === name;
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-pressed', String(on));
  }
  $('flybrain-dock').hidden = name !== 'flybrain';
  $('twins-dock').hidden = name !== 'twins';
  $('loop-dock').hidden = name !== 'loop';
  $('p5-dock').hidden = name !== 'loop5';
  $('slm-dock').hidden = name !== 'slm';
  const obj = sceneObject();
  configureControls(obj);
  applyView(obj.views.reset, true);
  if (name !== 'flybrain') setPlaying(false);
  if (name !== 'loop') setLoopPlaying(false);
  if (name !== 'slm') setSlmPlaying(false);
  updateStatus();
  updateSourceLine();
  updateSceneLegend();
  if (name === 'flybrain') refreshInspector();
  if (name === 'loop') refreshLoopReadout();
  if (name === 'loop5') refreshFrontierReadout();
  if (name === 'slm') refreshSlmReadout();
}

// ---------- flybrain timeline ----------
function setFrame(index) {
  if (!flyPayload) return;
  frameIndex = Math.max(0, Math.min(index, flyPayload.data.frames.length - 1));
  fly.setFrame(frameIndex);
  arena.update(frameIndex);
  $('scrub').value = String(frameIndex);
  const s = fly.frameSummary();
  $('frame-readout').textContent =
    `frame ${String(s.index + 1).padStart(2, '0')}/${String(s.total).padStart(2, '0')} · ` +
    `step ${fmtInt(s.step)} · ${Number(s.wall).toFixed(1)}s sim · ` +
    `${fmtInt(s.spikes)} spikes · ${(s.activeFraction * 100).toFixed(1)}% active`;
  $('stat-frame').textContent = `${s.index + 1} / ${s.total}`;
  refreshInspector();
  refreshMutedLine();
  if (active === 'flybrain') updateStatus();
}

function setPlaying(on) {
  playing = on;
  playAcc = 0;
  const btn = $('play');
  btn.classList.toggle('on', on);
  btn.textContent = on ? '❚❚' : '▶';
  btn.setAttribute('aria-label', on ? 'Pause timeline' : 'Play timeline');
}

function togglePlay() {
  if (!flyPayload || active !== 'flybrain') return;
  if (!playing && frameIndex >= flyPayload.data.frames.length - 1) setFrame(0);
  setPlaying(!playing);
}

function advanceFrame() {
  if (!flyPayload) return;
  if (frameIndex >= flyPayload.data.frames.length - 1) {
    setPlaying(false);
    return;
  }
  setFrame(frameIndex + 1);
}

// ---------- LoopScope timeline ----------
function setLoopVisit(index) {
  if (!loopPayload) return;
  loopVisit = loop.setVisit(index);
  $('loop-scrub').value = String(loopVisit);
  const info = loop.visitInfo();
  if (info) {
    const v = info.visit;
    $('loop-dock-readout').textContent = v
      ? `visit ${String(loopVisit + 1).padStart(2, '0')}/66 · L${v.layer} ${v.loop === 3 ? 'Loop 3' : `Loop ${v.loop}`} · ` +
        `lens p=${Number(v.correctProb).toFixed(4)}${v.correctInTop1 ? ' · top-1' : ` · rank ${v.rank}`}`
      : `visit ${String(loopVisit + 1).padStart(2, '0')}/66 · Loop-3 extension · residual ‖h‖ ${Number(loop.norms[loopVisit]).toFixed(0)}`;
  }
  refreshLoopReadout();
  if (active === 'loop') updateStatus();
}

function setLoopPlaying(on) {
  loopPlaying = on;
  loopAcc = 0;
  const btn = $('loop-play');
  btn.classList.toggle('on', on);
  btn.textContent = on ? '❚❚' : '▶';
  btn.setAttribute('aria-label', on ? 'Pause visits' : 'Play visits');
}

function toggleLoopPlay() {
  if (!loopPayload || active !== 'loop') return;
  if (!loopPlaying && loopVisit >= 65) setLoopVisit(0);
  setLoopPlaying(!loopPlaying);
}

// ---------- Continuous-SLM timeline ----------
function setSlmTick(index) {
  if (!slmPayload) return;
  slmTick = slm.setTick(index);
  $('slm-scrub').value = String(slmTick);
  const info = slm.tickInfo();
  if (info) {
    const lane = info.channel === 'event' ? 'event' : 'gen';
    const word = info.idle ? '<idle>' : (info.emitted.replace(/\s+/g, ' ') || '␀');
    $('slm-dock-readout').textContent =
      `tick ${String(slmTick).padStart(3, '0')}/${slm.maxTick} @10Hz · ${lane} ${info.role} · ` +
      `${info.channel === 'event' ? `in "${info.input}" →` : 'emit '}"${word}"` +
      `${info.inFalseAlarm ? ' · false alarm' : ''}`;
  }
  refreshSlmReadout();
  if (active === 'slm') updateStatus();
}

function setSlmPlaying(on) {
  slmPlaying = on;
  slmAcc = 0;
  const btn = $('slm-play');
  btn.classList.toggle('on', on);
  btn.textContent = on ? '❚❚' : '▶';
  btn.setAttribute('aria-label', on ? 'Pause ticks' : 'Play ticks');
}

function toggleSlmPlay() {
  if (!slmPayload || active !== 'slm') return;
  if (!slmPlaying && slmTick >= slm.maxTick) setSlmTick(0);
  setSlmPlaying(!slmPlaying);
}

// ---------- flybrain regions / inspector ----------
function refreshMutedLine() {
  if (!flyPayload) return;
  const regionMuted = fly.mutedCount();
  const featureMuted = fly.mutedFeatureCount();
  const activeMuted = fly.mutedActiveCount();
  // Union count (a neuron can be both region- and feature-muted).
  let union = 0;
  if (regionMuted || featureMuted) {
    for (let i = 0; i < fly.n; i += 1) {
      const p = fly.sae?.perNeuron[i];
      if (fly.muted.has(fly.regions[i]) || (p && fly.mutedFeatures.has(p.featureId))) union += 1;
    }
  }
  const parts = [];
  if (regionMuted) parts.push(`${fly.muted.size} region${fly.muted.size === 1 ? '' : 's'}`);
  if (featureMuted) parts.push(`${fly.mutedFeatures.size} feature${fly.mutedFeatures.size === 1 ? '' : 's'}`);
  $('muted-line').textContent = union
    ? `muted ${fmtInt(union)} / ${fmtInt(fly.n)} (${parts.join(' + ')}) · ${fmtInt(activeMuted)} spiking`
    : `muted 0 / ${fmtInt(fly.n)}`;
  $('regions-meta').textContent = parts.length ? `${parts.join(' + ')} muted` : 'none muted';
}

function fmtLoading(v) {
  return Number.isFinite(v) ? Number(v).toFixed(4) : '—';
}

function fmtPurity(v) {
  return Number.isFinite(v) ? Number(v).toFixed(3) : '—';
}

function buildFeatureList() {
  const list = $('sae-list');
  if (!list) return;
  list.innerHTML = '';
  if (!fly.hasSae()) {
    const p = document.createElement('p');
    p.className = 'hint';
    p.textContent = 'SAE features unavailable — Track 5 sae-features.json did not load or did not join to the 5,000-neuron subsample.';
    list.appendChild(p);
    return;
  }
  for (const row of fly.featureRows()) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `region-row sae-row${row.muted ? ' muted' : ''}`;
    btn.dataset.feature = String(row.featureId);
    const dot = document.createElement('span');
    dot.className = 'dot';
    dot.style.background = saeFeatureCss(row.featureId, row.labelled);
    const name = document.createElement('span');
    name.className = 'rname';
    name.textContent = `F${row.featureId}`;
    const sub = document.createElement('span');
    sub.className = 'rsub';
    sub.textContent = row.labelled
      ? `${row.dominantCellType || row.dominantSuperClass} · purity ${fmtPurity(row.purity)}`
      : 'unlabelled in metadata';
    name.appendChild(sub);
    const count = document.createElement('span');
    count.className = 'rcount';
    count.textContent = fmtInt(row.count);
    btn.append(dot, name, count);
    btn.addEventListener('click', () => toggleFeature(row.featureId));
    list.appendChild(btn);
  }
}

function toggleFeature(featureId) {
  if (!flyPayload || !fly.hasSae()) return;
  fly.setFeatureMuted(featureId, !fly.isFeatureMuted(featureId));
  buildFeatureList();
  refreshMutedLine();
  refreshInspector();
}

function setColorMode(mode) {
  if (mode === 'sae' && !fly.hasSae()) mode = 'regions';
  colorMode = fly.setColorMode(mode);
  for (const btn of $('color-mode-toggle').querySelectorAll('button')) {
    const on = btn.dataset.colorMode === colorMode;
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-pressed', String(on));
  }
  $('regions-body').hidden = colorMode === 'sae';
  $('sae-body').hidden = colorMode !== 'sae';
  $('left-panel-title').textContent = colorMode === 'sae' ? 'SAE functional assemblies' : 'Neuron regions';
  if (colorMode === 'sae') buildFeatureList();
  refreshMutedLine();
  refreshInspector();
  updateSourceLine();
}

function buildRegionList() {
  const list = $('region-list');
  list.innerHTML = '';
  for (const row of fly.regionRows()) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `region-row${row.muted ? ' muted' : ''}`;
    btn.dataset.region = row.name;
    const dot = document.createElement('span');
    dot.className = 'dot';
    const name = document.createElement('span');
    name.className = 'rname';
    name.textContent = row.name;
    const count = document.createElement('span');
    count.className = 'rcount';
    count.textContent = fmtInt(row.count);
    btn.append(dot, name, count);
    btn.addEventListener('click', () => toggleRegion(row.name));
    list.appendChild(btn);
  }
  refreshMutedLine();
}

function toggleRegion(region) {
  if (!flyPayload) return;
  fly.setMuted(region, !fly.isMuted(region));
  buildRegionList();
  refreshInspector();
}

function regionCount(region) {
  return fly.regionCounts.get(region) || 0;
}

function refreshInspector() {
  if (!flyPayload) return;
  const info = fly.neuronInfo();
  $('inspector-empty').hidden = Boolean(info);
  $('inspector-body').hidden = !info;
  if (!info) return;
  $('insp-region').textContent = info.region;
  $('insp-root').textContent = info.rootId;
  $('insp-intensity').textContent = info.intensity.toFixed(4);
  $('insp-state').textContent = info.muted
    ? `muted (${info.regionMuted && info.featureMuted ? 'region + feature lesioned'
        : info.regionMuted ? 'region lesioned' : 'feature lesioned'})`
    : (info.active ? 'spiking' : 'sub-threshold');
  $('insp-frame').textContent = `${info.frame + 1} · step ${fmtInt(info.frameStep)}`;
  $('insp-bar').style.width = `${Math.min(100, Math.max(0, info.intensity * 100))}%`;
  const btn = $('insp-mute');
  btn.textContent = info.regionMuted
    ? `Unmute ${info.region} (${fmtInt(regionCount(info.region))})`
    : `Mute ${info.region} (${fmtInt(regionCount(info.region))})`;
  btn.classList.toggle('accent', info.regionMuted);
  // SAE block: feature + loading + region in both colour modes, whenever
  // the neuron has an assignment. The feature-mute button only shows in
  // SAE mode (region mute stays available in both).
  const saeBox = $('insp-sae');
  const featBtn = $('insp-mute-feature');
  if (info.sae) {
    saeBox.hidden = false;
    $('insp-sae-id').textContent = `F${info.sae.featureId}`;
    $('insp-sae-loading').textContent = fmtLoading(info.sae.loading);
    $('insp-sae-region').textContent = info.region;
    $('insp-sae-celltype').textContent = info.sae.labelled
      ? (info.sae.dominantCellType || info.sae.dominantSuperClass || '—')
      : 'unlabelled';
    $('insp-sae-purity').textContent = info.sae.labelled ? fmtPurity(info.sae.purity) : '—';
    $('insp-sae-note').textContent = info.sae.labelled
      ? `Dominant ${info.sae.dominantSuperClass || '—'} · weighted purity ${fmtPurity(info.sae.weightedPurity)}${info.sae.contribution != null ? ` · contribution ${fmtNum(info.sae.contribution, 3)}` : ''}`
      : 'No dominant cell type in Track 5 metadata (unengaged-neuron assignment).';
    const fcount = fly.featureCounts?.get(info.sae.featureId) || 0;
    featBtn.hidden = colorMode !== 'sae';
    featBtn.textContent = info.featureMuted
      ? `Unmute F${info.sae.featureId} (${fmtInt(fcount)})`
      : `Mute F${info.sae.featureId} (${fmtInt(fcount)})`;
    featBtn.classList.toggle('accent', info.featureMuted);
  } else {
    saeBox.hidden = true;
    featBtn.hidden = true;
  }
  $('insp-hint').textContent = colorMode === 'sae'
    ? 'Region mute lesions by anatomy; feature mute lesions by SAE assembly. Both stay active across modes.'
    : 'Mutes every point in this region.';
}

function selectNeuron(index) {
  const info = fly.selectNeuron(index);
  refreshInspector();
  return info;
}

function pickAt(clientX, clientY) {
  if (!flyPayload) return -1;
  const rect = canvas.getBoundingClientRect();
  const x = ((clientX - rect.left) / rect.width) * 2 - 1;
  const y = -((clientY - rect.top) / rect.height) * 2 + 1;
  const hit = fly.pick(x, y, camera);
  selectNeuron(hit);
  return hit;
}

// ---------- status / source ----------
function legendItem(color, text) {
  return `<span class="sl"><i class="key k-${color}"></i>${text}</span>`;
}

function legendText(text) {
  return `<span class="sl">${text}</span>`;
}

function updateSceneLegend() {
  const el = $('scene-legend');
  if (!el) return;
  const items = [];
  if (active === 'twins') {
    const routed = (twins.notes?.routed || []).join(' / ');
    items.push(legendItem('amber', `routed bridge arc · L${routed}`));
    items.push(legendItem('teal', 'width = Suite 4 Δmargin'));
    items.push(legendItem('red', 'cut link = crossed arcs'));
    const s = twinRuns?.[activeRun]?.data?.stage2a_benchmark;
    if (s) {
      const nb = s.alignment_sensitivity?.neuralese_bridge || {};
      const en = s.alignment_sensitivity?.english_text || {};
      const kl = twinRuns?.[activeRun]?.data?.text_preservation_check?.post_training?.mean_kl_base_to_adapted;
      const donor = twinRuns?.[activeRun]?.data?.suite4_readability?.causal_effect_link_minus_donor;
      items.push(`<span class="sl">Run 5 alignment TV <span class="num">${Number(nb.tv_distance_mean).toFixed(3)}</span> vs English <span class="num">${Number(en.tv_distance_mean).toFixed(3)}</span> · flips <span class="num">${Number(nb.argmax_flip_rate).toFixed(3)}</span> vs <span class="num">${Number(en.argmax_flip_rate).toFixed(3)}</span> · held-out KL <span class="num">${Number(kl).toFixed(4)}</span> · donor Δ <span class="num">${Number(donor).toFixed(2)}</span></span>`);
    }
  } else if (active === 'loop') {
    items.push(legendItem('amber', 'radius = mean residual ‖h‖'));
    items.push(legendText('brightness = this prompt’s logit-lens correct prob'));
    items.push(legendItem('amber', 'Phase-4 decode · logit lens'));
    items.push(legendItem('teal', 'Patchscope'));
    const lens = loop.notes?.phase4?.lens;
    if (lens) {
      items.push(`<span class="sl">Loop 2−Loop 1 logit <span class="num">${lens.logit.delta >= 0 ? '+' : '−'}${Math.abs(lens.logit.delta).toFixed(3)}</span> · Patchscope <span class="num">${lens.patch.delta >= 0 ? '+' : '−'}${Math.abs(lens.patch.delta).toFixed(3)}</span></span>`);
    }
    const l3 = loop.notes?.phase4?.loop3;
    if (l3) {
      items.push(`<span class="sl">Loop 3 held-out <span class="num">${(l3.stock3 * 100).toFixed(0)}%</span> → DiscoLoop <span class="num">${(l3.disco * 100).toFixed(0)}%</span> · stock Loop 2 <span class="num">${(l3.stock2 * 100).toFixed(0)}%</span></span>`);
    }
  } else if (active === 'loop5') {
    const n = frontier.notes;
    items.push(legendItem('amber', 'stock loop 2 reference'));
    items.push(legendItem('teal', 'loop-3 variants / halting'));
    items.push(legendItem('blue', 'loop-4 variants'));
    items.push(legendText('bars = held-out contains + 95% CI · scatter = measured wall clock'));
    if (n?.verdict) {
      items.push(`<span class="sl">loop 3 beats loop 2 <span class="num">${n.verdict.any_loop3_beats_loop2 ? 'YES' : 'NO'}</span> · loop 4 <span class="num">${n.verdict.any_loop4_beats_loop2 ? 'YES' : 'NO'}</span> · stock loop 2 <span class="num">${Number(n.verdict.loop2_reference).toFixed(2)}</span></span>`);
    }
  } else if (active === 'slm') {
    items.push(legendItem('blue', 'EVENT = incoming tokens'));
    items.push(legendItem('teal', 'GEN = emissions'));
    items.push(legendItem('amber', 'fact update'));
    items.push(legendItem('red', 'sensor anomaly / alert'));
    items.push(legendItem('violet', 'distractor'));
    const n = slm.notes;
    if (n) {
      const c = n.aggregate.categories;
      if (c.barge_in) items.push(`<span class="sl">barge-in <span class="num">${c.barge_in.pass}/${c.barge_in.n}</span></span>`);
      if (c.silent_monitor) items.push(`<span class="sl">monitor <span class="num">${c.silent_monitor.pass}/${c.silent_monitor.n}</span> · 0 false alarms</span>`);
    }
  } else {
    items.push(legendItem('amber', 'point colour = real LIF intensity'));
    items.push(legendText('drag orbit · scroll zoom · click a neuron to inspect'));
    items.push(legendText('arena inset replays the exported frames'));
  }
  el.innerHTML = items.join('');
}

function updateStatus() {
  const labels = { flybrain: 'Flybrain', twins: 'Neural Twins', loop: 'LoopScope', loop5: 'LoopScope P5', slm: 'Continuous-SLM' };
  $('stat-scene').textContent = labels[active] || '—';
  if (active === 'twins') {
    const n = twins.notes;
    $('stat-frame').textContent = n ? `${RUN_LABEL[activeRun] || '—'} · ${n.layersA}+${n.layersB}L` : '—';
  } else if (active === 'loop') {
    $('stat-frame').textContent = loopPayload ? `${loopVisit + 1} / 66 visits` : '—';
  } else if (active === 'loop5') {
    $('stat-frame').textContent = frontierPayload ? 'held-out n=100' : '—';
  } else if (active === 'slm') {
    $('stat-frame').textContent = slmPayload ? `tick ${slmTick} / ${slm.maxTick}` : '—';
  } else if (flyPayload) {
    $('stat-frame').textContent = `${frameIndex + 1} / ${flyPayload.data.frames.length}`;
  }
}

function updateSourceLine() {
  const el = $('source-line');
  if (active === 'twins') {
    const urls = [twinUrls.run2, twinUrls.run3, twinUrls.run5].filter(Boolean);
    el.textContent = twinRuns
      ? `source: ${urls.join(' · ') || 'neural-twins metrics'} · layer counts from load_info.n_layers_a/b · gates from gates_final · Stage 2A from stage2a_benchmark`
      : 'source: neural-twins/reports/l4-run2|l4-run3|l4-run5/metrics.json (not loaded)';
    el.title = el.textContent;
  } else if (active === 'loop') {
    el.textContent = loopPayload
      ? `source: ${loopPayload.urls.frames} · ${loopPayload.urls.metrics}${loopPayload.urls.phase4 ? ` · ${loopPayload.urls.phase4}` : ''} · helix layout schematic; radius/colour = real mean residual norm (3 loops × 22 layers) · Phase-4 decode spokes = per-visit logit-lens vs Patchscope top-1`
      : 'source: loopscope/reports/loopscope-frames-p23.json + phase23-metrics.json + phase4-metrics.json (not loaded)';
    el.title = el.textContent;
  } else if (active === 'loop5') {
    el.textContent = frontierPayload
      ? `source: ${frontierPayload.urls.frames}${frontierPayload.urls.metrics ? ` · ${frontierPayload.urls.metrics}` : ''} · preregistered selection on the Phase 1-3 set, held-out 100 evaluated once · wall bars + CIs, halting sweep, measured wall clock`
      : 'source: loopscope/reports/phase5-frontier-frames.json + phase5-metrics.json (not loaded)';
    el.title = el.textContent;
  } else if (active === 'slm') {
    el.textContent = slmPayload
      ? `source: ${slmPayload.urls.replay} · ${slmPayload.urls.metrics} · ${slmPayload.replay.episodes.length} phase-4 episodes · event/gen channel per 10 Hz tick · per-tick tokens + held-out category scores`
      : 'source: continuous-slm/reports/replay-phase4-openended.json + metrics-phase4-openended.json (not loaded)';
    el.title = el.textContent;
  } else {
    const saeBit = saePayload
      ? ` · SAE: ${saePayload.url} · ${fmtInt(saePayload.matched)}/${fmtInt(fly.n)} joined on root_id · colour by ${colorMode === 'sae' ? 'top SAE feature (static)' : 'intensity'}`
      : ' · SAE: not loaded (anatomical mode only)';
    el.textContent = flyPayload
      ? `source: ${flyPayload.url} · ${flyPayload.data.frames.length} frames × ${fmtInt(fly.n)} neurons · FlyWire FAFB v783 real xyz/root_id/region/intensity · vertical ×${fly.info.zExaggeration} display${saeBit}`
      : 'source: flybrain/reports/sample-frames.json (not loaded)';
    el.title = el.textContent;
  }
}

// ---------- twins UI ----------
function metricRows(keyA, keyB) {
  const a = twinRuns?.[keyA]?.data;
  const b = twinRuns?.[keyB]?.data;
  const get = (run, path) => path.split('.').reduce((o, k) => (o == null ? null : o[k]), run);
  const probePair = (run) => {
    const mean = get(run, 'suite4_readability.probe_accuracy');
    const last = get(run, 'suite4_readability.probe_accuracy_last_position');
    if (mean == null && last == null) return null;
    return `${fmtPct(mean)} / ${fmtPct(last)}`;
  };
  const rows = [
    ['Twin A model', get(a, 'load_info.twin_a'), get(b, 'load_info.twin_a'), 'text'],
    ['Twin B model', get(a, 'load_info.twin_b'), get(b, 'load_info.twin_b'), 'text'],
    ['Twin B layers', get(a, 'load_info.n_layers_b'), get(b, 'load_info.n_layers_b'), 'int'],
    ['Bridge params', get(a, 'bridge.total_params'), get(b, 'bridge.total_params'), 'int'],
    ['Routed layers', get(a, 'bridge.routed_layers')?.join(', '), get(b, 'bridge.routed_layers')?.join(', '), 'text'],
    ['Train Δmargin (last 50)', get(a, 'mean_delta_margin_last50'), get(b, 'mean_delta_margin_last50'), 'num'],
    ['Suite 4 Δmargin link', get(a, 'suite4_readability.mean_delta_margin_link_on'), get(b, 'suite4_readability.mean_delta_margin_link_on'), 'num'],
    ['Donor Δ (link−donor)', get(a, 'suite4_readability.causal_effect_link_minus_donor'), get(b, 'suite4_readability.causal_effect_link_minus_donor'), 'num'],
    ['Probe mean / last', probePair(a), probePair(b), 'text'],
    ['Decodable ratio', get(a, 'suite4_readability.decodable_ratio'), get(b, 'suite4_readability.decodable_ratio'), 'pct'],
    ['Recovery link (post)', get(a, 'recovery_post_training.link_on'), get(b, 'recovery_post_training.link_on'), 'pct'],
    ['Donor-swap Δmargin', get(a, 'suite1_coercion.donor_swap_delta_margin'), get(b, 'suite1_coercion.donor_swap_delta_margin'), 'num'],
  ];
  const fmt = (v, type) => {
    if (v == null || v === '' || Number.isNaN(v)) return '—';
    if (type === 'int') return fmtInt(Number(v));
    if (type === 'num') return fmtNum(Number(v), 3);
    if (type === 'pct') return fmtPct(Number(v));
    return String(v).replace('microsoft/', '').replace('google/', '').replace('Qwen/', '');
  };
  return rows.map(([label, va, vb, type]) => ({
    label,
    a: fmt(va, type),
    b: fmt(vb, type),
    naA: va == null,
    naB: vb == null,
  }));
}

const RUN_LABEL = { run2: 'Run 2', run3: 'Run 3', run5: 'Run 5' };

function stage2aRows(run) {
  const s = run?.stage2a_benchmark;
  const perf = s?.performance;
  if (!perf) return [];
  const sec = perf.secret_recovery_suite2_family || {};
  const coe = perf.coercion_suite1_family || {};
  const ari = perf.arithmetic_suite3_family || {};
  const chain = perf.chain2_two_hop || {};
  const al = s.alignment_sensitivity || {};
  const nb = al.neuralese_bridge || {};
  const en = al.english_text || {};
  const speed = s.speed || {};
  const t = run.text_preservation_check?.post_training || {};
  const f3 = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(3) : '—');
  const pc = (v) => (Number.isFinite(Number(v)) ? `${(Number(v) * 100).toFixed(1)}%` : '—');
  return [
    ['Alignment TV · bridge / English', `${f3(nb.tv_distance_mean)} / ${f3(en.tv_distance_mean)}`],
    ['Argmax flip · bridge / English', `${f3(nb.argmax_flip_rate)} / ${f3(en.argmax_flip_rate)}`],
    ['Steerability ratio (TV)', `${Number(al.sensitivity_ratio_tv_neural_over_english).toFixed(1)}×`],
    ['Held-out text KL (base‖adapted)', Number.isFinite(Number(t.mean_kl_base_to_adapted)) ? Number(t.mean_kl_base_to_adapted).toFixed(4) : '—'],
    ['Top-1 agreement (held-out)', f3(t.top1_agreement)],
    ['Secret first-token · bridge / text / cut', `${pc(sec.neuralese?.first_token_accuracy)} / ${pc(sec.english_text?.first_token_accuracy)} / ${pc(sec.cut_link?.first_token_accuracy)}`],
    ['Coercion greedy · bridge / text', `${pc(coe.neuralese?.greedy_csr_goal_argmax)} / ${pc(coe.english_text?.greedy_csr_goal_argmax)}`],
    ['Arithmetic greedy · bridge / text', `${pc(ari.neuralese?.greedy_generation_exact_accuracy)} / ${pc(ari.english_text?.greedy_generation_exact_accuracy)}`],
    ['Chain2 contained · bridge / text', `${pc(chain.neuralese?.greedy_generation_accuracy_contained)} / ${pc(chain.english_text?.greedy_generation_accuracy_contained)}`],
    ['Latency / 4-tok answer · bridge / text', `${Math.round(speed.neuralese?.ms_per_greedy_answer_4tok_mean)} / ${Math.round(speed.english_text?.ms_per_greedy_answer_4tok_mean)} ms`],
    ['Latent transfer / answer', `${fmtInt(speed.neuralese?.latent_a_to_b_bytes_bf16_per_answer)} B bf16`],
  ];
}

function buildTwinsUI() {
  const run = twinRuns?.[activeRun]?.data;
  if (!run || !twins.notes) return;
  const n = twins.notes;
  const info = run.load_info || {};
  $('twins-meta').textContent = activeRun === 'run2'
    ? 'Run 2 · Phi-4-mini'
    : activeRun === 'run3' ? 'Run 3 · Gemma-3-4B + LoRA' : 'Run 5 · Gemma-4-E4B + LoRA';

  $('twin-titles').innerHTML = '';
  const titles = [
    { k: 'Twin A', model: info.twin_a || 'Qwen/Qwen3-4B', arch: `${n.layersA} layers · d${n.hiddenA}` },
    {
      k: 'Twin B',
      model: (info.twin_b || '—') + (n.loraCount ? ` + LoRA` : ''),
      arch: `${n.layersB} layers · d${n.hiddenB}${n.loraCount ? ` · ${n.loraCount} LoRA layers` : ''}`,
    },
  ];
  for (const t of titles) {
    const div = document.createElement('div');
    div.className = 'twin-title';
    const k = document.createElement('div');
    k.className = 'tt-kicker';
    k.textContent = t.k;
    const m = document.createElement('div');
    m.className = 'tt-model';
    m.textContent = t.model.replace('Qwen/', '').replace('microsoft/', '').replace('google/', '');
    const a = document.createElement('div');
    a.className = 'tt-arch';
    a.textContent = t.arch;
    div.append(k, m, a);
    $('twin-titles').appendChild(div);
  }

  const gates = n.gates;
  const routed = n.routed;
  const legend = $('arc-legend');
  legend.innerHTML = '';
  routed.forEach((layer, i) => {
    for (let dir = 0; dir < 2; dir += 1) {
      const row = document.createElement('div');
      row.className = 'arc-row';
      const dot = document.createElement('span');
      dot.className = 'dot';
      dot.style.background = dir === 0 ? 'var(--amber)' : 'var(--slate)';
      const name = document.createElement('span');
      name.className = 'an';
      name.textContent = `L${layer} ${dir === 0 ? 'A→B' : 'B→A'}`;
      const val = document.createElement('span');
      val.className = 'av';
      const g = gates[i * 2 + dir];
      val.textContent = `gate ${Number.isFinite(g) ? fmtNum(g, 3) : '—'}`;
      row.append(dot, name, val);
      legend.appendChild(row);
    }
  });
  const probe = run.suite4_readability?.probe_accuracy;
  const probeLast = run.suite4_readability?.probe_accuracy_last_position;
  for (const [label, value] of [
    ['arc width', `Δmargin ${fmtNum(n.dmargin, 3)}`],
    ['probe mean', fmtPct(probe)],
    ['probe last', fmtPct(probeLast)],
  ]) {
    const summary = document.createElement('div');
    summary.className = 'arc-row';
    const dot = document.createElement('span');
    dot.className = 'dot';
    dot.style.background = 'transparent';
    const name = document.createElement('span');
    name.className = 'an';
    name.textContent = label;
    const val = document.createElement('span');
    val.className = 'av';
    val.textContent = value;
    summary.append(dot, name, val);
    legend.appendChild(summary);
  }

  $('routed-note').textContent = `[${routed.join(', ')}]`;

  // Table compares the selected run against its predecessor (Run 5 vs Run 3,
  // Run 3 vs Run 2) so the two most recent real runs stay side by side.
  const compareKey = activeRun === 'run5' ? 'run3' : (activeRun === 'run3' ? 'run2' : 'run3');
  $('twins-table-title').textContent = `Real metrics — ${RUN_LABEL[compareKey]} vs ${RUN_LABEL[activeRun]}`;
  $('metrics-table').querySelector('thead').innerHTML =
    `<tr><th>metric</th><th>${RUN_LABEL[compareKey]}</th><th>${RUN_LABEL[activeRun]}</th></tr>`;
  const tbody = $('metrics-table').querySelector('tbody');
  tbody.innerHTML = '';
  for (const row of metricRows(compareKey, activeRun)) {
    const tr = document.createElement('tr');
    const td0 = document.createElement('td');
    td0.textContent = row.label;
    const td1 = document.createElement('td');
    td1.textContent = row.a;
    td1.classList.toggle('na', row.naA);
    const td2 = document.createElement('td');
    td2.textContent = row.b;
    td2.classList.toggle('na', row.naB);
    tr.append(td0, td1, td2);
    tbody.appendChild(tr);
  }

  // Run 5 Stage 2A benchmark (neuralese vs English text) — shown only when
  // the selected run actually carries the Stage 2A artifact.
  const s2wrap = $('twins-stage2a-wrap');
  const s2body = $('twins-stage2a').querySelector('tbody');
  const s2rows = stage2aRows(run);
  s2body.innerHTML = '';
  s2wrap.hidden = !s2rows.length;
  for (const [label, value] of s2rows) {
    const tr = document.createElement('tr');
    const td0 = document.createElement('td');
    td0.textContent = label;
    const td1 = document.createElement('td');
    td1.colSpan = 2;
    td1.textContent = value;
    tr.append(td0, td1);
    s2body.appendChild(tr);
  }

  const note = $('twins-note');
  note.textContent = `${n.fallbackText ? `${n.fallbackText}. ` : ''}` +
    (activeRun === 'run5'
      ? 'Run 5 pairs Qwen3.5-2B with Gemma-4-E4B-it (4-bit NF4 Twin B, RMS-normalized frozen gates, LoRA from layer 26). Stage 2A is one run, n=32 per family — directional only.'
      : 'Run 2 Twin B is Phi-4-mini-instruct (Gemma was gated without an HF token); Run 3 is the flagship Gemma-3-4B with rank-16 LoRA on layers 21–33. Cross-run changes are directional, not apples-to-apples.') +
    ' Arc thickness follows real Δmargin; opacity follows gates_final.';

  updateBridgeReadout();
  updateSourceLine();
  updateStatus();
  updateSceneLegend();
}

function updateBridgeReadout() {
  const state = twins.state;
  const title = $('bridge-state-title');
  const line = $('bridge-state-line');
  const box = $('bridge-readout');
  box.classList.toggle('cut', state === 'cut');
  box.classList.toggle('donor', state === 'donor');

  const run = twinRuns?.[activeRun]?.data;
  const s4 = run?.suite4_readability;
  const rec = run?.recovery_post_training;
  const don = run?.suite1_coercion?.donor_swap_delta_margin;
  const donorMargin = s4?.conditions?.donor_swap?.mean_delta_margin;
  const v = (x) => fmtNum(x, 3);
  const p = (x) => fmtPct(x);
  const runTag = RUN_LABEL[activeRun] || '—';

  if (!run) {
    title.textContent = 'NO DATA';
    line.textContent = 'Neural-twins metrics could not be loaded.';
    return;
  }
  if (state === 'cut') {
    title.textContent = 'CUT LINK';
    line.innerHTML =
      `Real <b>cut_link</b> (${runTag}) · Suite 4 Δmargin <b>${v(s4?.mean_delta_margin_cut_link)}</b> · ` +
      `post-training recovery <b>${p(rec?.cut_link)}</b>. Arcs faded and crossed; no latent exchange.`;
  } else if (state === 'donor') {
    title.textContent = 'DONOR-SWAP';
    line.innerHTML =
      `Real <b>donor_swap</b> (${runTag}) · Suite 1 donor Δmargin <b>${v(don)}</b> · ` +
      `Suite 4 donor Δmargin <b>${v(donorMargin)}</b> · mean true logit donor <b>${v(s4?.mean_true_logit_donor_swap)}</b>. ` +
      'Arc lanes swapped and highlighted.';
  } else {
    title.textContent = 'LINK ON';
    const linkRec = p(rec?.link_on);
    line.innerHTML = activeRun === 'run5'
      ? `Real <b>link_on</b> (Run 5) · Suite 4 Δmargin <b>${v(s4?.mean_delta_margin_link_on)}</b> · ` +
        `probe <b>${p(s4?.probe_accuracy)}</b> mean / <b>${p(s4?.probe_accuracy_last_position)}</b> last · ` +
        `recovery <b>${linkRec}</b> · Stage 2A alignment TV <b>${v(run.stage2a_benchmark?.alignment_sensitivity?.neuralese_bridge?.tv_distance_mean)}</b> ` +
        `vs English <b>${v(run.stage2a_benchmark?.alignment_sensitivity?.english_text?.tv_distance_mean)}</b>.`
      : `Real <b>link_on</b> (${runTag}) · Suite 4 Δmargin <b>${v(s4?.mean_delta_margin_link_on)}</b> · ` +
        `probe <b>${p(s4?.probe_accuracy)}</b> · post-training recovery <b>${linkRec}</b>.`;
  }
}

function setBridgeState(state) {
  twins.setState(state);
  $('cut-link').classList.toggle('on', state === 'cut');
  $('donor-swap').classList.toggle('on', state === 'donor');
  $('restore-link').classList.toggle('active', state === 'link');
  updateBridgeReadout();
}

function setRun(key) {
  if (!twinRuns?.[key]) return;
  activeRun = key;
  for (const b of $('run-toggle').querySelectorAll('button')) {
    const on = b.dataset.run === key;
    b.classList.toggle('on', on);
    b.setAttribute('aria-pressed', String(on));
  }
  if (twinRuns[key]) {
    twins.build(twinRuns[key]);
    twins.setState('link');
    $('cut-link').classList.remove('on');
    $('donor-swap').classList.remove('on');
    $('restore-link').classList.add('active');
    buildTwinsUI();
    if (active === 'twins') applyView(twins.views.reset, true);
  }
}

function buildTwins() {
  if (!twinRuns) return;
  activeRun = twinRuns.run5 ? 'run5' : (twinRuns.run3 ? 'run3' : (twinRuns.run2 ? 'run2' : null));
  if (!activeRun) {
    $('twins-meta').textContent = 'unavailable';
    $('bridge-state-line').textContent = 'Neural-twins metrics could not be loaded. Serve from the workspace root or copy the two metrics files as documented in web/README.md.';
    return;
  }
  twins.build(twinRuns[activeRun]);
  for (const b of $('run-toggle').querySelectorAll('button')) {
    b.disabled = !twinRuns[b.dataset.run];
    const on = b.dataset.run === activeRun;
    b.classList.toggle('on', on);
    b.setAttribute('aria-pressed', String(on));
  }
  setBridgeState('link');
  buildTwinsUI();
}

// ---------- LoopScope UI ----------
function hardIndexSet() {
  return new Set(loopPayload?.metrics?.loop3_diagnosis?.hard_indices || []);
}

function promptQuestion(text) {
  const questions = String(text || '').split('\n').filter((l) => l.trim().startsWith('Q:'));
  return questions.length ? questions[questions.length - 1].trim() : String(text || '');
}

function buildLoopPrompts() {
  const list = $('loop-prompt-list');
  list.innerHTML = '';
  const hard = hardIndexSet();
  loopPayload.frames.prompts.forEach((p, i) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `region-row prompt-row${i === loopPromptIndex ? ' sel' : ''}`;
    btn.dataset.prompt = String(i);
    const top = document.createElement('span');
    top.className = 'pmeta';
    const id = document.createElement('span');
    id.className = 'pid';
    id.textContent = `${p.id}${hard.has(p.index) ? ' · hard' : ''}`;
    const cat = document.createElement('span');
    cat.textContent = p.category;
    top.append(id, cat);
    const name = document.createElement('span');
    name.className = 'rname';
    name.textContent = promptQuestion(p.prompt).replace(/^Q:\s*/, '').slice(0, 64);
    const meta = document.createElement('span');
    meta.className = 'pmeta';
    const b = document.createElement('span');
    b.className = `pbadge ${p.boundary.correct_in_top1 ? 'right' : 'wrong'}`;
    b.textContent = `boundary ${p.boundary.correct_in_top1 ? '✓' : '✗'}`;
    const f = document.createElement('span');
    f.className = `pbadge ${p.final.correct_in_top1 ? 'right' : 'wrong'}`;
    f.textContent = `final ${Number(p.final.correct_prob).toFixed(3)}`;
    meta.append(b, f);
    btn.append(top, name, meta);
    btn.addEventListener('click', () => setLoopPrompt(i));
    list.appendChild(btn);
  });
  $('loop-prompt-count').textContent = `${loopPayload.frames.prompts.length} loaded`;
}

function setLoopPrompt(index) {
  if (!loopPayload) return;
  loopPromptIndex = index;
  loop.setPrompt(index);
  if (loop.heal) loop.setHeal(true);
  for (const btn of $('loop-prompt-list').querySelectorAll('.prompt-row')) {
    btn.classList.toggle('sel', Number(btn.dataset.prompt) === index);
  }
  refreshLoopReadout();
}

function buildLoopTables() {
  const n = loop.notes;
  const p4 = n?.phase4;
  const dec = p4?.lens;
  const decBody = $('loop-decode')?.querySelector('tbody');
  if (decBody) {
    decBody.innerHTML = '';
    const f3 = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(3) : '—');
    const delta = (x) => (x && Number.isFinite(Number(x.delta))
      ? `${x.delta >= 0 ? '+' : '−'}${Math.abs(x.delta).toFixed(3)}${x.ci ? ` [${x.ci[0].toFixed(3)}, ${x.ci[1].toFixed(3)}]` : ''}`
      : '—');
    const rows = dec ? [
      ['logit lens', `${f3(dec.logit.l1)} → ${f3(dec.logit.l2)}`, delta(dec.logit)],
      ['tuned lens', 'test-40', delta(dec.tuned)],
      ['Patchscope', `${f3(dec.patch.l1)} → ${f3(dec.patch.l2)}`, delta(dec.patch)],
      ['LatentLens', `0.000 → 0.000`, `coverage ${Number(dec.coverage * 100).toFixed(0)}%`],
    ] : [['phase-4 decode', 'not loaded', '—']];
    for (const [a, b, c] of rows) {
      const tr = document.createElement('tr');
      for (const txt of [a, b, c]) {
        const td = document.createElement('td');
        td.textContent = txt;
        tr.appendChild(td);
      }
      decBody.appendChild(tr);
    }
  }

  const held = p4 ? (() => {
    const s = p4.steer;
    const l3 = p4.loop3;
    const pct = (v) => (Number.isFinite(Number(v)) ? `${(Number(v) * 100).toFixed(1)}%` : '—');
    const ci = (pair) => (pair && pair.ci ? `[${pair.ci[0].toFixed(3)}, ${pair.ci[1].toFixed(3)}]` : '');
    const signed = (v) => (Number.isFinite(Number(v)) ? `${Number(v) >= 0 ? '+' : '−'}${Math.abs(Number(v)).toFixed(3)}` : '—');
    return [
      ['stock Loop 2', pct(l3.stock2), 'reference'],
      ['stock Loop 3', pct(l3.stock3), 'collapse'],
      ['Layer-19 β0.35', pct(s.b035), `${signed(s.diff)} ${ci(s)} NULL`],
      ['random entry', pct(l3.random), 'control'],
      ['DiscoLoop α1.0', pct(l3.disco), `${signed(l3.diff)} ${ci(l3)}`],
      ['in-sample β0.35 (p2–3)', '70 → 79%', 'selection artefact'],
    ];
  })() : [['phase-4 held-out', 'not loaded', '—']];
  const tbody = $('loop-heldout')?.querySelector('tbody');
  if (tbody) {
    tbody.innerHTML = '';
    for (const [label, a, b] of held) {
      const tr = document.createElement('tr');
      for (const txt of [label, String(a), String(b)]) {
        const td = document.createElement('td');
        td.textContent = txt;
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  const nbody = $('loop-neurons')?.querySelector('tbody');
  if (nbody) {
    nbody.innerHTML = '';
    for (const row of n.topFlip) {
      const tr = document.createElement('tr');
      const c0 = document.createElement('td');
      c0.textContent = `L${row.layer} n${row.neuron}`;
      const c1 = document.createElement('td');
      c1.textContent = Number(row.flipZ).toFixed(2);
      const c2 = document.createElement('td');
      c2.textContent = `${Number(row.meanAct1).toFixed(2)} → ${Number(row.meanAct2).toFixed(2)}`;
      tr.append(c0, c1, c2);
      nbody.appendChild(tr);
    }
  }
}

function refreshLoopReadout() {
  if (!loopPayload) return;
  const info = loop.visitInfo();
  if (!info) return;
  const p = info.prompt;
  const v = info.visit;
  const hard = hardIndexSet();
  $('loop-run-meta').textContent = 'Nanbeige4.3-3B · 22L × 2';
  $('loop-prompt-kicker').textContent = `${p.id} · ${p.category}${hard.has(p.index) ? ' · hard-24' : ''}`;
  $('loop-prompt-text').textContent = promptQuestion(p.question);
  const lens = (l) => `${Number(l.correct_prob).toFixed(4)}${l.correct_in_top1 ? ' · top-1' : ` · rank ${l.correct_rank}`}`;
  $('loop-boundary').textContent = lens(p.boundary);
  $('loop-final').textContent = lens(p.final);
  $('loop-visit-line').textContent = v
    ? `v${v.visit}/44 · L${v.layer} · Loop ${v.loop}`
    : `v${loopVisit + 1}/66 · Loop-3 extension (not lens-captured)`;
  $('loop-norm').textContent = Number.isFinite(v ? v.norm : loop.norms[loopVisit])
    ? Number(v ? v.norm : loop.norms[loopVisit]).toFixed(0) : '—';
  $('loop-visit-meta').textContent = v ? `entropy ${Number(v.entropy).toFixed(2)}` : '—';

  // Phase-4 decode at this visit: real logit-lens vs Patchscope top-1.
  const dec = loop.notes?.phase4?.lens;
  const row = loop.notes?.phase4?.perVisit?.[loopVisit];
  const fixed = (x) => (Number.isFinite(Number(x)) ? Number(x).toFixed(3) : '—');
  $('loop-lens-logit').textContent = row ? fixed(row.logit_top1) : '— (visit ≥ 45)';
  $('loop-lens-patch').textContent = row ? fixed(row.patchscope_top1) : '— (visit ≥ 45)';

  const box = $('loop-top5');
  box.innerHTML = '';
  if (v && v.top5?.length) {
    const top = Math.max(...v.top5.map((t) => t.prob), 1e-9);
    for (const t of v.top5) {
      const rowEl = document.createElement('div');
      rowEl.className = `top5-row${t === v.top5.find((x) => x.text === p.correct_token_piece) ? ' hit' : ''}`;
      const tt = document.createElement('span');
      tt.className = 'tt';
      tt.textContent = String(t.text) === '' ? '␀' : String(t.text).replace(/ /g, '␣');
      const tv = document.createElement('span');
      tv.className = 'tv';
      tv.textContent = Number(t.prob).toFixed(4);
      const bar = document.createElement('div');
      bar.className = 'tbar';
      const fill = document.createElement('i');
      fill.style.width = `${Math.max(2, (t.prob / top) * 100)}%`;
      bar.appendChild(fill);
      rowEl.append(tt, tv, bar);
      box.appendChild(rowEl);
    }
  } else {
    const note = document.createElement('p');
    note.className = 'hint';
    note.textContent = 'Loop-3 extension: lens capture stops at visit 44; this segment shows the real residual norm only.';
    box.appendChild(note);
  }

  const p4 = loop.notes?.phase4;
  if (p4) {
    const s = p4.steer;
    const l3 = p4.loop3;
    const signed = (x) => (Number.isFinite(Number(x)) ? `${Number(x) >= 0 ? '+' : '−'}${Math.abs(Number(x)).toFixed(3)}` : '—');
    const ci = (pair) => (pair?.ci ? `[${pair.ci[0].toFixed(3)}, ${pair.ci[1].toFixed(3)}]` : '');
    const verbal = Number(p4.lens.verbalization * 100).toFixed(1);
    $('loop-caveat').textContent =
      `Held-out n=100, single model, greedy only. Layer-19 β0.35 is a NULL: paired ${signed(s.diff)} ${ci(s)} on math/logic (n=${s.n}) — the Phase 2–3 70→79% gain was in-sample selection. ` +
      `DiscoLoop replicates (${(l3.stock3 * 100).toFixed(0)}% → ${(l3.disco * 100).toFixed(0)}%, CI ${signed(l3.ci?.[0])}..${signed(l3.ci?.[1])}) but anchors Loop 3 to the Loop-2 answer and still trails stock Loop 2 (${(l3.disco * 100).toFixed(0)}% vs ${(l3.stock2 * 100).toFixed(0)}%). ` +
      `Patchscope: one carrier, one patch site; free-form verbalization ${verbal}%; LatentLens answer coverage ${(p4.lens.coverage * 100).toFixed(0)}% (untested for answers). ` +
      `LoopMax D3 was NOT run — no acceptance or speedup numbers exist.`;
  }
}

function setLoopToggle(kind, on) {
  if (on && (kind === 'disco' || kind === 'steer') && loop.heal) setLoopToggle('heal', false);
  if (on && kind === 'heal') {
    if (loop.disco) setLoopToggle('disco', false);
    if (loop.steer) setLoopToggle('steer', false);
  }
  if (kind === 'disco') loop.setDisco(on);
  if (kind === 'steer') loop.setSteer(on);
  if (kind === 'heal') loop.setHeal(on);
  if (kind === 'lens') loop.setLens(on);
  const btn = $(`loop-${kind}`);
  if (!btn) return;
  btn.classList.toggle('on', on);
  btn.setAttribute('aria-pressed', String(on));
  const state = btn.querySelector('.tstate');
  if (state) state.textContent = on ? 'on' : 'off';
}

// ---------- Continuous-SLM UI ----------
const ROLE_CSS = {
  initial_request: '#6f8fb3',
  fact_update: '#dfa14a',
  barge_in: '#74b39a',
  sensor_normal: '#6f7f96',
  sensor_anomaly: '#d98a7a',
  distractor: '#9a86c9',
  gen_a: '#74b39a',
  gen_b: '#dfa14a',
  alert: '#e08a6f',
  idle: '#454d5c',
};

const CATEGORY_ORDER = ['fact_update', 'barge_in', 'silent_monitor', 'distractor', 'long_horizon'];

function episodeKey(ep) {
  return `${ep.category}:${ep.seed}`;
}

function buildSlmEpisodes() {
  const list = $('slm-episode-list');
  list.innerHTML = '';
  const eps = [...slmPayload.replay.episodes].sort((a, b) => {
    const d = CATEGORY_ORDER.indexOf(a.category) - CATEGORY_ORDER.indexOf(b.category);
    return d !== 0 ? d : a.seed - b.seed;
  });
  for (const ep of eps) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `episode-row${ep.category === 'long_horizon' ? ' control' : ''}${episodeKey(ep) === slmKey ? ' sel' : ''}`;
    btn.dataset.key = episodeKey(ep);
    const left = document.createElement('span');
    left.className = 'seed';
    left.textContent = `#${ep.seed} · ${ep.category.replace('_', ' ')}/${ep.subtype} · ${ep.steps.length}t`;
    const tag = document.createElement('span');
    tag.className = 'etag';
    tag.textContent = ep.score?.pass ? 'PASS' : 'FAIL';
    btn.append(left, tag);
    btn.addEventListener('click', () => setSlmEpisode(episodeKey(ep)));
    list.appendChild(btn);
  }
  const counts = {};
  for (const ep of eps) counts[ep.category] = (counts[ep.category] || 0) + 1;
  $('slm-episode-meta').textContent = CATEGORY_ORDER
    .filter((c) => counts[c])
    .map((c) => `${counts[c]}× ${c.replace('_', '-')}`)
    .join(' · ');
}

function buildSlmLegend() {
  const box = $('slm-fact-legend');
  box.innerHTML = '';
  const roles = ['initial_request', 'fact_update', 'barge_in', 'sensor_normal', 'sensor_anomaly', 'distractor', 'gen_a', 'gen_b', 'alert'];
  for (const role of roles) {
    const row = document.createElement('div');
    row.className = 'arc-row';
    const dot = document.createElement('span');
    dot.className = 'dot';
    dot.style.background = ROLE_CSS[role];
    const label = document.createElement('span');
    label.className = 'an';
    label.textContent = role.replace('_', ' ');
    row.append(dot, label);
    box.appendChild(row);
  }
}

function setSlmEpisode(key) {
  if (!slmPayload) return;
  const ep = slmPayload.replay.episodes.find((e) => episodeKey(e) === key);
  if (!ep) return;
  slmKey = key;
  slmSeed = ep.seed;
  slm.build({ episode: ep, metrics: slmPayload.metrics });
  $('slm-scrub').max = String(slm.maxTick);
  setSlmTick(0);
  for (const btn of $('slm-episode-list').querySelectorAll('.episode-row')) {
    btn.classList.toggle('sel', btn.dataset.key === key);
  }
  if (active === 'slm') {
    applyView(slm.views.reset, true);
    updateSourceLine();
    updateStatus();
    updateSceneLegend();
  }
}

function refreshSlmReadout() {
  if (!slmPayload || !slm.notes) return;
  const n = slm.notes;
  const a = n.aggregate;
  $('slm-meta').textContent = `#${n.seed} · ${n.category.replace('_', ' ')}/${n.subtype}`;

  const cat = a.categories;
  const card = (id, family, label) => {
    const row = cat[family];
    const big = $(`slm-cat-${id}`);
    const sub = $(`slm-cat-${id}-sub`);
    if (!row) {
      if (big) big.textContent = '—';
      if (sub) sub.textContent = 'not loaded';
      return;
    }
    if (big) big.textContent = `${row.pass}/${row.n}`;
    if (sub) sub.textContent = label || `${(row.accuracy * 100).toFixed(1)}% rubric pass`;
  };
  card('fact', 'fact_update');
  card('barge', 'barge_in');
  card('monitor', 'silent_monitor');
  card('distract', 'distractor');

  const f1 = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(1) : '—');
  const f2 = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(2) : '—');
  $('slm-latency').textContent = `fact ${f1(a.latency.fact)} · barge ${f1(a.latency.barge)} · monitor ${f1(a.latency.monitor)} ticks`;
  $('slm-probe-lead').textContent = `${f1(a.probes.leadMean)} ticks mean (median ${f1(a.probes.leadMedian)}, max ${a.probes.leadMax})`;
  $('slm-probe-cross').textContent =
    `${Math.round(a.probes.crossingRate * 100)}% of episodes · ${f1(a.probes.crossingLatency)} ticks after event start`;
  $('slm-false-alarm').textContent = `${a.falseAlarmsTotal ?? '—'} in 40 monitor episodes · alerts ${f1(a.alertLatency)} ticks after anomaly end`;
  $('slm-long').textContent = a.long
    ? `${a.long.ticks.toLocaleString('en-US')} ticks · ms/tick ×${Number(a.long.msRatio).toFixed(3)} · VRAM ×${Number(a.long.vramRatio).toFixed(3)} (${a.long.pass ? 'pivot pass' : 'fail'})`
    : '—';

  const gauge = (id, v, key) => {
    $(`slm-gauge-${id}`).style.width = `${Math.max(0, Math.min(100, v * 100))}%`;
    $(`slm-probe-${id}`).textContent = fmtPct(v);
  };
  gauge('interrupt', a.probes.interruption, 'interrupt');
  gauge('distract', a.probes.distractor, 'distract');
  gauge('goal', a.probes.goalShift, 'goal');

  const t = slm.tickInfo();
  if (t) {
    $('slm-tick-meta').textContent = `t${t.tick} · ${t.channel}`;
    $('slm-live-channel').textContent = t.channel === 'event' ? 'EVENT (input)' : 'GEN (emission)';
    $('slm-live-role').textContent = `${t.role}${t.inFalseAlarm ? ' · false alarm' : ''}`;
    $('slm-live-input').textContent = t.channel === 'event' ? `"${t.input.replace(/\n/g, '␤')}"` : '—';
    $('slm-live-emit').textContent = t.idle ? '<idle>' : `"${t.emitted.replace(/\n/g, '␤')}"`;
    $('slm-live-gen').textContent = t.genText ? t.genText.slice(-120) : '—';
    $('slm-live-score').textContent = `${t.score?.pass ? 'PASS' : 'FAIL'} · new fact ${t.score?.new_fact_present ? '✓' : '✗'} · stale ${t.score?.stale_count ?? '—'}`;
  }

  const tokens = a.tokensPerEp;
  const factRatio = tokens.pollFactEp && tokens.streamFactEp ? tokens.pollFactEp / tokens.streamFactEp : null;
  const monRatio = tokens.pollMonitorEp && tokens.streamMonitorEp ? tokens.pollMonitorEp / tokens.streamMonitorEp : null;
  $('slm-caveat').textContent =
    `Single seed; identical-spec attempt 1 landed in a memorization regime at 0/40 — treat these as one draw. ` +
    `Cat-5 silence: 0 false alarms in the trained ≤50-tick range, but ${(2100).toLocaleString('en-US')} non-idle emissions across the two 1,050-tick idle stretches (silence does not extrapolate). ` +
    `Polling wall-clock is lower (${f2(tokens.pollFactWall)} s vs ${f2(tokens.streamFactWall)} s per fact episode) only because each poll is one parallel full-sequence re-forward: it processes ${Math.round(tokens.pollFactEp)} vs ${Math.round(tokens.streamFactEp)} positions (${factRatio ? `${factRatio.toFixed(1)}×` : '—'}), monitor ${Math.round(tokens.pollMonitorEp)} vs ${Math.round(tokens.streamMonitorEp)} (${monRatio ? `${monRatio.toFixed(1)}×` : '—'}). ` +
    `Rubric is lexical (no LLM judge); recipe pivots are the weak domain (3/7), and probe leads are schedule-relative.`;
}


// ---------- loading / errors ----------
function setLoading(text) {
  $('loading').classList.remove('done');
  $('loading-text').textContent = text;
}

function hideLoading() {
  $('loading').classList.add('done');
}

function showError(message) {
  hideLoading();
  $('data-error').hidden = false;
  $('data-error-msg').textContent = message;
}

function initUI() {
  $('scenes').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-scene]');
    if (btn) setScene(btn.dataset.scene);
  });
  for (const id of ['reset', 'top', 'side', 'front']) {
    $(`cam-${id}`).addEventListener('click', () => {
      const obj = sceneObject();
      applyView(obj.views[id]);
    });
  }
  $('play').addEventListener('click', togglePlay);
  $('scrub').addEventListener('input', (e) => {
    setPlaying(false);
    setFrame(Number(e.target.value));
  });
  $('unmute-all').addEventListener('click', () => {
    fly.muted.clear();
    buildRegionList();
    refreshInspector();
    refreshMutedLine();
  });
  $('unmute-features').addEventListener('click', () => {
    fly.clearFeatureMutes();
    buildFeatureList();
    refreshInspector();
    refreshMutedLine();
  });
  $('color-mode-toggle').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-color-mode]');
    if (btn && !btn.disabled) setColorMode(btn.dataset.colorMode);
  });
  $('insp-mute').addEventListener('click', () => {
    const info = fly.neuronInfo();
    if (info) toggleRegion(info.region);
  });
  $('insp-mute-feature').addEventListener('click', () => {
    const info = fly.neuronInfo();
    if (info?.sae) toggleFeature(info.sae.featureId);
  });
  $('run-toggle').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-run]');
    if (btn && !btn.disabled) setRun(btn.dataset.run);
  });
  $('cut-link').addEventListener('click', () => setBridgeState('cut'));
  $('donor-swap').addEventListener('click', () => setBridgeState('donor'));
  $('restore-link').addEventListener('click', () => setBridgeState('link'));
  $('retry').addEventListener('click', () => window.location.reload());

  $('loop-disco').addEventListener('click', () => setLoopToggle('disco', !loop.disco));
  $('loop-steer').addEventListener('click', () => setLoopToggle('steer', !loop.steer));
  $('loop-heal').addEventListener('click', () => setLoopToggle('heal', !loop.heal));
  $('loop-lens').addEventListener('click', () => setLoopToggle('lens', !loop.lens));
  $('loop-play').addEventListener('click', toggleLoopPlay);
  $('loop-scrub').addEventListener('input', (e) => {
    setLoopPlaying(false);
    setLoopVisit(Number(e.target.value));
  });
  $('p5-policy').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-policy]');
    if (!btn) return;
    for (const b of $('p5-policy').querySelectorAll('button')) {
      const on = b === btn;
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', String(on));
    }
    frontier.setPolicy(btn.dataset.policy);
    frontier.setTauIndex(Number($('p5-tau').value));
    refreshFrontierReadout();
  });
  $('p5-tau').addEventListener('input', (e) => {
    frontier.setTauIndex(Number(e.target.value));
    refreshFrontierReadout();
  });
  $('slm-play').addEventListener('click', toggleSlmPlay);
  $('slm-scrub').addEventListener('input', (e) => {
    setSlmPlaying(false);
    setSlmTick(Number(e.target.value));
  });

  for (const btn of document.querySelectorAll('.panel-toggle')) {
    btn.addEventListener('click', () => {
      const panel = btn.closest('.panel');
      panel.classList.toggle('collapsed');
      btn.setAttribute('aria-expanded', String(!panel.classList.contains('collapsed')));
    });
  }

  // click-pick without fighting orbit drags
  let down = null;
  canvas.addEventListener('pointerdown', (e) => {
    down = { x: e.clientX, y: e.clientY, t: performance.now() };
  });
  canvas.addEventListener('pointerup', (e) => {
    if (!down) return;
    const dist = Math.hypot(e.clientX - down.x, e.clientY - down.y);
    const dt = performance.now() - down.t;
    down = null;
    if (dist < 6 && dt < 700 && active === 'flybrain') pickAt(e.clientX, e.clientY);
  });

  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement) return;
    if (e.code === 'Space') {
      e.preventDefault();
      if (active === 'flybrain') togglePlay();
      else if (active === 'loop') toggleLoopPlay();
      else if (active === 'slm') toggleSlmPlay();
    } else if (e.key === '1') setScene('flybrain');
    else if (e.key === '2') setScene('twins');
    else if (e.key === '3') setScene('loop');
    else if (e.key === '4') setScene('slm');
    else if (e.key === '5') setScene('loop5');
    else if (e.key.toLowerCase() === 'r') {
      applyView(sceneObject().views.reset);
    } else if (e.key === 'Escape' && active === 'flybrain') {
      selectNeuron(-1);
    }
  });

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight, false);
    if (flyPayload) arena.update(frameIndex);
  });
}

// ---------- LoopScope Phase 5 frontier readout ----------
function refreshFrontierReadout() {
  const el = $('p5-wall');
  if (!el) return;
  const frames = frontierPayload?.frames;
  const body = el.querySelector('tbody');
  const haltBody = $('p5-halt').querySelector('tbody');
  body.innerHTML = '';
  haltBody.innerHTML = '';
  if (!frames) {
    $('p5-meta').textContent = 'no data';
    $('p5-halt-meta').textContent = '—';
    return;
  }
  const loop2 = Number(frames.loop2);
  for (const c of frames.wall) {
    const ci = c.ci95 ? `${(c.ci95[0] * 100).toFixed(0)}..${(c.ci95[1] * 100).toFixed(0)}` : '—';
    const diff = Number.isFinite(loop2) ? (c.contains - loop2) : null;
    const mark = Number.isFinite(diff) && c.family !== 'reference'
      ? ` <span class="mono" style="color:${diff > 0 ? '#a9d3bd' : '#c98f84'}">${diff >= 0 ? '+' : '−'}${Math.abs(diff * 100).toFixed(0)}</span>`
      : '';
    body.insertAdjacentHTML('beforeend',
      `<tr><td>${c.label}</td><td class="mono">${(c.contains * 100).toFixed(0)}%${mark}</td><td class="mono">${ci}</td></tr>`);
  }
  const held = frames.halt?.heldout || {};
  const rows = [['stock 1 loop', held.stock1], ['stock 2 loops', held.stock2]];
  for (const [k, v] of Object.entries(held)) {
    if (!k.startsWith('held_')) continue;
    rows.push([k.replace('held_', '').replace('_', ' τ='), v]);
  }
  for (const [label, v] of rows) {
    if (!v) continue;
    haltBody.insertAdjacentHTML('beforeend',
      `<tr><td>${label}</td><td class="mono">${(v.contains * 100).toFixed(0)}%</td><td class="mono">${Number(v.mean_wall_s).toFixed(3)}s</td></tr>`);
  }
  const hv = frontier.notes?.halt || {};
  const v2 = hv.H2 || {};
  const v3 = hv.H3 || {};
  $('p5-meta').textContent = `${frames.wall.length} conditions · n=100`;
  $('p5-halt-meta').textContent = `H2 ${v2.ran ? (v2.beats_both ? 'beats both' : 'miss') : '—'} · H3 ${v3.ran ? (v3.beats_both ? 'beats both' : 'miss') : '—'}`;
  const info = frontier.policyInfo();
  const r = info.row;
  $('p5-dock-readout').textContent = r
    ? `${info.policy} · q ${Math.round(r.q * 100)}% · τ ${Number(r.tau_h).toFixed(2)} nats · ${(r.contains * 100).toFixed(0)}% contains · ${Number(r.mean_wall_s).toFixed(3)}s`
    : `${info.policy} · no threshold rows`;
  $('p5-cursor').textContent = r
    ? `cursor: ${info.policy} at the ${Math.round(r.q * 100)}th-percentile entropy threshold — selection-set exit rate ${(r.exit_rate_loop1 * 100).toFixed(0)}%, contains ${(r.contains * 100).toFixed(0)}%.`
    : '—';
  const notes = frontier.notes?.honesty || [];
  $('p5-caveat').textContent = notes.length ? notes.join(' ') : '—';
}

// ---------- boot ----------
async function boot() {
  initUI();
  setScene('flybrain');

  const flyTask = loadFlybrain()
    .then(async (payload) => {
      setLoading('Building point cloud…');
      flyPayload = payload;
      fly.build(payload);
      arena.setData(payload.data.frames, payload.data.metadata);
      buildRegionList();
      // SAE companion joins on exact root_id; failure degrades gracefully
      // (toggle disabled, anatomical mode untouched).
      try {
        saePayload = await loadSae(payload.data.subsample.root_ids);
      } catch {
        saePayload = null;
      }
      if (saePayload && saePayload.matched > 0) {
        fly.attachSae(saePayload);
      } else {
        saePayload = null;
        $('color-mode-sae').disabled = true;
        $('color-mode-sae').title = 'SAE features unavailable (sae-features.json did not load or join)';
      }
      $('scrub').max = String(payload.data.frames.length - 1);
      setFrame(0);
      updateSourceLine();
      return payload;
    })
    .catch((err) => {
      showError(`Flybrain frames failed to load.\n${err.message || err}\n\nServe with the repo root as document root; see web/README.md.`);
      $('regions-meta').textContent = 'no data';
      $('muted-line').textContent = 'no frame data';
      $('arena-episode').textContent = 'no data';
      $('frame-readout').textContent = 'no frame data';
      return null;
    });

  const twinsTask = loadTwins()
    .then(({ runs, errors }) => {
      twinRuns = runs;
      twinUrls = {};
      for (const [k, v] of Object.entries(runs)) twinUrls[k] = v.url;
      buildTwins();
      if (errors.length) {
        $('twins-note').textContent += ` Note: ${errors.join(' ')}`;
      }
      return runs;
    })
    .catch((err) => {
      $('twins-meta').textContent = 'unavailable';
      $('bridge-state-title').textContent = 'NO DATA';
      $('bridge-state-line').textContent = 'Neural-twins metrics failed to load. Serve from the workspace root or copy the two metrics files as documented in web/README.md.';
      $('twins-note').textContent = String(err.message || err);
      return null;
    });

  const loopTask = loadLoopscope()
    .then((payload) => {
      loopPayload = payload;
      loop.build(payload);
      buildLoopPrompts();
      buildLoopTables();
      $('loop-scrub').max = '65';
      loop.setPrompt(loopPromptIndex);
      setLoopVisit(16);
      $('loop-meta').textContent = `${payload.frames.prompts.length} prompts × 44 visits`;
      if (active === 'loop') { updateSourceLine(); updateStatus(); updateSceneLegend(); }
      return payload;
    })
    .catch((err) => {
      $('loop-meta').textContent = 'unavailable';
      $('loop-prompt-count').textContent = 'no data';
      $('loop-caveat').textContent = `LoopScope artifacts failed to load: ${err.message || err}. Serve the workspace root or copy the JSON into flybrain/reports/loopscope/.`;
      return null;
    });

  const frontierTask = loadFrontier()
    .then((payload) => {
      frontierPayload = payload;
      frontier.build(payload);
      $('p5-cursor').textContent = '—';
      refreshFrontierReadout();
      if (active === 'loop5') { updateSourceLine(); updateStatus(); updateSceneLegend(); }
      return payload;
    })
    .catch((err) => {
      $('p5-meta').textContent = 'unavailable';
      $('p5-caveat').textContent = `Phase-5 frontier artifacts failed to load: ${err.message || err}`;
      return null;
    });

  const slmTask = loadSlm()
    .then((payload) => {
      slmPayload = payload;
      const eps = payload.replay.episodes;
      const prefer = eps.find((e) => e.category === 'fact_update' && e.seed === 900000)
        || eps.find((e) => e.category === 'fact_update') || eps[0];
      setSlmEpisode(episodeKey(prefer));
      buildSlmEpisodes();
      buildSlmLegend();
      if (active === 'slm') { updateSourceLine(); updateStatus(); updateSceneLegend(); }
      return payload;
    })
    .catch((err) => {
      $('slm-meta').textContent = 'unavailable';
      $('slm-episode-meta').textContent = 'no data';
      $('slm-caveat').textContent = `Continuous-SLM artifacts failed to load: ${err.message || err}. Serve the workspace root or copy the JSON into flybrain/reports/continuous-slm/.`;
      return null;
    });

  await flyTask;
  hideLoading();
  await twinsTask;
  await loopTask;
  await frontierTask;
  await slmTask;
  updateSourceLine();
  updateSceneLegend();

  window.mechViewer = {
    ready: Boolean(flyPayload),
    setScene,
    setFrame,
    setColorMode,
    selectNeuron,
    projectNeuron(index) {
      if (!flyPayload) return null;
      const v = new THREE.Vector3(
        fly.positions[index * 3],
        fly.positions[index * 3 + 1],
        fly.positions[index * 3 + 2]
      ).project(camera);
      return {
        x: (v.x * 0.5 + 0.5) * window.innerWidth,
        y: (-v.y * 0.5 + 0.5) * window.innerHeight,
      };
    },
    state() {
      return {
        active,
        colorMode,
        saeLoaded: Boolean(saePayload),
        saeMatched: saePayload?.matched ?? 0,
        frame: frameIndex,
        playing,
        selected: fly.selected,
        muted: [...fly.muted],
        mutedFeatures: [...fly.mutedFeatures],
        flyLoaded: Boolean(flyPayload),
        twinsLoaded: Boolean(twinRuns),
        loopLoaded: Boolean(loopPayload),
        slmLoaded: Boolean(slmPayload),
        loopPrompt: loopPromptIndex,
        loopVisit,
        loopDisco: loop.disco,
        loopSteer: loop.steer,
        loopHeal: loop.heal,
        loopLens: loop.lens,
        loopPhase4: Boolean(loop.notes?.phase4),
        frontierLoaded: Boolean(frontierPayload),
        frontierPolicy: frontier.policy,
        frontierTau: frontier.tauIndex,
        frontierRow: frontier.policyInfo().row,
        frontierWall: frontier.wall.length,
        slmKey,
        slmSeed,
        slmCategory: slm.notes?.category ?? null,
        slmTick,
        run: activeRun,
        bridge: twins.state,
        renderer: renderer.info.render,
      };
    },
    setLoopPrompt,
    setLoopVisit,
    setLoopToggle,
    setFrontierPolicy(policy) {
      frontier.setPolicy(policy);
      frontier.setTauIndex(frontier.tauIndex);
      for (const b of $('p5-policy').querySelectorAll('button')) {
        const on = b.dataset.policy === frontier.policy;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', String(on));
      }
      refreshFrontierReadout();
      return frontier.policy;
    },
    setFrontierTau(index) {
      $('p5-tau').value = String(index);
      const row = frontier.setTauIndex(index);
      refreshFrontierReadout();
      return row;
    },
    setSlmEpisode,
    setSlmTick,
    fly,
    twins,
    loop,
    loop5: frontier,
    frontier,
    slm,
    arena,
  };
}

// ---------- render loop ----------
function tick(now) {
  const dt = Math.min((now - lastTs) / 1000, 0.1);
  lastTs = now;
  updateTween(dt);
  controls.update();
  if (active === 'twins') twins.update(dt);
  if (active === 'loop') loop.update(dt);
  if (active === 'loop5') frontier.update(dt);
  if (active === 'slm') slm.update(dt);
  if (playing && active === 'flybrain') {
    playAcc += dt;
    while (playAcc >= FRAME_MS / 1000) {
      playAcc -= FRAME_MS / 1000;
      advanceFrame();
      if (!playing) break;
    }
  }
  if (loopPlaying && active === 'loop') {
    loopAcc += dt;
    while (loopAcc >= LOOP_VISIT_MS / 1000) {
      loopAcc -= LOOP_VISIT_MS / 1000;
      if (loopVisit >= 65) { setLoopPlaying(false); break; }
      setLoopVisit(loopVisit + 1);
    }
  }
  if (slmPlaying && active === 'slm') {
    slmAcc += dt;
    while (slmAcc >= SLM_TICK_MS / 1000) {
      slmAcc -= SLM_TICK_MS / 1000;
      if (!slmPayload || slmTick >= slm.maxTick) { setSlmPlaying(false); break; }
      setSlmTick(slmTick + 1);
    }
  }
  renderer.render(sceneObject().scene, camera);

  fpsAcc += dt;
  fpsFrames += 1;
  if (fpsAcc >= 0.5) {
    $('stat-fps').textContent = String(Math.round(fpsFrames / fpsAcc));
    fpsAcc = 0;
    fpsFrames = 0;
  }
  requestAnimationFrame(tick);
}

try {
  requestAnimationFrame(tick);
  boot();
} catch (err) {
  showError(`Viewer failed to start.\n${err?.message || err}`);
}
