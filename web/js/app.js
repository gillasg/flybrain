// Shared mech-interp viewer: scene switching, camera presets, timeline,
// flybrain picking/lesions, and the neural-twins bridge controls.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { loadFlybrain, loadSae, loadTwins, loadLoopscope, loadSlm, fmtInt, fmtNum, fmtPct } from './data.js';
import { saeFeatureCss } from './colors.js';
import { FlybrainScene } from './flybrain-scene.js';
import { TwinsScene } from './twins-scene.js';
import { LoopscopeScene } from './loopscope-scene.js';
import { SlmScene } from './slm-scene.js';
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
const arena = new ArenaInset($('arena-canvas'), $('arena-stats'), $('sens-bars'), $('arena-episode'));

let active = 'flybrain';
let colorMode = 'regions';
let saePayload = null;
let flyPayload = null;
let twinRuns = null;
let twinUrls = {};
let activeRun = 'run3';
let loopPayload = null;
let slmPayload = null;
let loopPromptIndex = 0;
let loopVisit = 0;
let loopPlaying = false;
let loopAcc = 0;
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
  document.body.classList.toggle('scene-slm', name === 'slm');
  for (const btn of $('scenes').querySelectorAll('button')) {
    const on = btn.dataset.scene === name;
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-pressed', String(on));
  }
  $('flybrain-dock').hidden = name !== 'flybrain';
  $('twins-dock').hidden = name !== 'twins';
  $('loop-dock').hidden = name !== 'loop';
  $('slm-dock').hidden = name !== 'slm';
  const obj = sceneObject();
  configureControls(obj);
  applyView(obj.views.reset, true);
  if (name !== 'flybrain') setPlaying(false);
  if (name !== 'loop') setLoopPlaying(false);
  if (name !== 'slm') setSlmPlaying(false);
  updateStatus();
  updateSourceLine();
  if (name === 'flybrain') refreshInspector();
  if (name === 'loop') refreshLoopReadout();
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
    $('slm-dock-readout').textContent =
      `tick ${String(slmTick).padStart(2, '0')}/${slm.maxTick} @10Hz · ${info.kind} · ` +
      `${info.choiceName}${info.isSlot ? ' · fact slot' : ''}${info.poll ? (info.poll.correct ? ' · poll ✓' : ' · poll ✗ stale') : ''}`;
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
function updateStatus() {
  const labels = { flybrain: 'Flybrain', twins: 'Neural Twins', loop: 'LoopScope', slm: 'Continuous-SLM' };
  $('stat-scene').textContent = labels[active] || '—';
  if (active === 'twins') {
    const n = twins.notes;
    $('stat-frame').textContent = n ? `${activeRun === 'run2' ? 'Run 2' : 'Run 3'} · ${n.layersA}+${n.layersB}L` : '—';
  } else if (active === 'loop') {
    $('stat-frame').textContent = loopPayload ? `${loopVisit + 1} / 66 visits` : '—';
  } else if (active === 'slm') {
    $('stat-frame').textContent = slmPayload ? `tick ${slmTick} / ${slm.maxTick}` : '—';
  } else if (flyPayload) {
    $('stat-frame').textContent = `${frameIndex + 1} / ${flyPayload.data.frames.length}`;
  }
}

function updateSourceLine() {
  const el = $('source-line');
  if (active === 'twins') {
    const urls = [twinUrls.run2, twinUrls.run3].filter(Boolean);
    el.textContent = twinRuns
      ? `source: ${urls.join(' · ') || 'neural-twins metrics'} · layer counts from load_info.n_layers_a/b · gates from gates_final`
      : 'source: neural-twins/reports/l4-run2|l4-run3/metrics.json (not loaded)';
    el.title = el.textContent;
  } else if (active === 'loop') {
    el.textContent = loopPayload
      ? `source: ${loopPayload.urls.frames} · ${loopPayload.urls.metrics} · helix layout schematic; radius/colour = real mean residual norm (3 loops × 22 layers), node brightness = prompt lens correct-prob`
      : 'source: loopscope/reports/loopscope-frames-p23.json + phase23-metrics.json (not loaded)';
    el.title = el.textContent;
  } else if (active === 'slm') {
    el.textContent = slmPayload
      ? `source: ${slmPayload.urls.replay} · ${slmPayload.urls.metrics} · episode #${slmSeed} · 10 Hz tick stream, greedy fact choice, polling slot records, probe readouts`
      : 'source: continuous-slm/reports/replay-phase2.json + metrics-phase2.json (not loaded)';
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
function metricRows() {
  const r2 = twinRuns?.run2?.data;
  const r3 = twinRuns?.run3?.data;
  const get = (run, path) => path.split('.').reduce((o, k) => (o == null ? null : o[k]), run);
  const rows = [
    ['Twin B model', get(r2, 'load_info.twin_b'), get(r3, 'load_info.twin_b'), 'text'],
    ['Twin B layers', get(r2, 'load_info.n_layers_b'), get(r3, 'load_info.n_layers_b'), 'int'],
    ['Bridge params', get(r2, 'bridge.total_params'), get(r3, 'bridge.total_params'), 'int'],
    ['Routed layers', get(r2, 'bridge.routed_layers')?.join(', '), get(r3, 'bridge.routed_layers')?.join(', '), 'text'],
    ['Train Δmargin (last 50)', get(r2, 'mean_delta_margin_last50'), get(r3, 'mean_delta_margin_last50'), 'num'],
    ['Suite 4 Δmargin link', get(r2, 'suite4_readability.mean_delta_margin_link_on'), get(r3, 'suite4_readability.mean_delta_margin_link_on'), 'num'],
    ['Suite 4 Δmargin cut', get(r2, 'suite4_readability.mean_delta_margin_cut_link'), get(r3, 'suite4_readability.mean_delta_margin_cut_link'), 'num'],
    ['Probe accuracy', get(r2, 'suite4_readability.probe_accuracy'), get(r3, 'suite4_readability.probe_accuracy'), 'pct'],
    ['Decodable ratio', get(r2, 'suite4_readability.decodable_ratio'), get(r3, 'suite4_readability.decodable_ratio'), 'pct'],
    ['Recovery link (post)', get(r2, 'recovery_post_training.link_on'), get(r3, 'recovery_post_training.link_on'), 'pct'],
    ['Recovery cut (post)', get(r2, 'recovery_post_training.cut_link'), get(r3, 'recovery_post_training.cut_link'), 'pct'],
    ['Donor-swap Δmargin', get(r2, 'suite1_coercion.donor_swap_delta_margin'), get(r3, 'suite1_coercion.donor_swap_delta_margin'), 'num'],
  ];
  const fmt = (v, type) => {
    if (v == null || v === '' || Number.isNaN(v)) return '—';
    if (type === 'int') return fmtInt(Number(v));
    if (type === 'num') return fmtNum(Number(v), 3);
    if (type === 'pct') return fmtPct(Number(v));
    return String(v).replace('microsoft/', '').replace('google/', '');
  };
  return rows.map(([label, a, b, type]) => ({
    label,
    a: fmt(a, type),
    b: fmt(b, type),
    naA: a == null,
    naB: b == null,
  }));
}

function buildTwinsUI() {
  const run = twinRuns?.[activeRun]?.data;
  if (!run || !twins.notes) return;
  const n = twins.notes;
  const info = run.load_info || {};
  $('twins-meta').textContent = activeRun === 'run2' ? 'Run 2 · Phi-4' : 'Run 3 · Gemma + LoRA';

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
  const probe = twinRuns?.[activeRun]?.data?.suite4_readability?.probe_accuracy;
  for (const [label, value] of [
    ['arc width', `Δmargin ${fmtNum(n.dmargin, 3)}`],
    ['probe acc', fmtPct(probe)],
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

  const tbody = $('metrics-table').querySelector('tbody');
  tbody.innerHTML = '';
  for (const row of metricRows()) {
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

  const note = $('twins-note');
  note.textContent = `${n.fallbackText ? `${n.fallbackText}. ` : ''}` +
    'Run 2 Twin B is Phi-4-mini-instruct (Gemma was gated without an HF token); Run 3 is the flagship Gemma-3-4B with rank-16 LoRA on layers 21–33. ' +
    'Cross-run changes are directional, not apples-to-apples. Arc thickness follows real Δmargin; opacity follows gates_final.';

  updateBridgeReadout();
  updateSourceLine();
  updateStatus();
}

function updateBridgeReadout() {
  const state = twins.state;
  const title = $('bridge-state-title');
  const line = $('bridge-state-line');
  const box = $('bridge-readout');
  box.classList.toggle('cut', state === 'cut');
  box.classList.toggle('donor', state === 'donor');

  const r2s4 = twinRuns?.run2?.data?.suite4_readability;
  const r3s4 = twinRuns?.run3?.data?.suite4_readability;
  const r2rec = twinRuns?.run2?.data?.recovery_post_training;
  const r3rec = twinRuns?.run3?.data?.recovery_post_training;
  const r2don = twinRuns?.run2?.data?.suite1_coercion?.donor_swap_delta_margin;
  const r3don = twinRuns?.run3?.data?.suite1_coercion?.donor_swap_delta_margin;
  const v = (x) => fmtNum(x, 3);
  const p = (x) => fmtPct(x);

  if (state === 'cut') {
    title.textContent = 'CUT LINK';
    line.innerHTML =
      `Real <b>cut_link</b> · Suite 4 Δmargin <b>${v(r2s4?.mean_delta_margin_cut_link)}</b> / <b>${v(r3s4?.mean_delta_margin_cut_link)}</b> ` +
      `(Run 2 / Run 3) · post-training recovery <b>${p(r2rec?.cut_link)}</b> / <b>${p(r3rec?.cut_link)}</b>. ` +
      'Arcs faded and crossed; no latent exchange.';
  } else if (state === 'donor') {
    title.textContent = 'DONOR-SWAP';
    line.innerHTML =
      `Real <b>donor_swap</b> · donor Δmargin <b>${v(r2don)}</b> / <b>${v(r3don)}</b> · ` +
      `mean true logit donor <b>${v(r2s4?.mean_true_logit_donor_swap)}</b> / <b>${v(r3s4?.mean_true_logit_donor_swap)}</b> · ` +
      `causal effect link−donor <b>${v(r2s4?.causal_effect_link_minus_donor)}</b> / <b>${v(r3s4?.causal_effect_link_minus_donor)}</b>. ` +
      'Arc lanes swapped and highlighted.';
  } else {
    title.textContent = 'LINK ON';
    line.innerHTML =
      `Real <b>link_on</b> · Suite 4 Δmargin <b>${v(r2s4?.mean_delta_margin_link_on)}</b> / <b>${v(r3s4?.mean_delta_margin_link_on)}</b> · ` +
      `probe <b>${p(r2s4?.probe_accuracy)}</b> / <b>${p(r3s4?.probe_accuracy)}</b> · ` +
      `post-training recovery <b>${p(r2rec?.link_on)}</b> / <b>${p(r3rec?.link_on)}</b>.`;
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
  activeRun = twinRuns.run3 ? 'run3' : (twinRuns.run2 ? 'run2' : null);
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
  const tbody = $('loop-metrics').querySelector('tbody');
  tbody.innerHTML = '';
  const pctv = (v) => (Number.isFinite(v) ? v.toFixed(2) : '—');
  const rows = [
    ['L19 β0.35 · hard ML', 0.0, `${pctv(n.steer.hard)} · all ML ${pctv(n.steer.math)}`],
    ['DiscoLoop α1.0', pctv(n.disco.stockLoop2), pctv(n.disco.rel10)],
    ['DiscoLoop α1.5', pctv(n.disco.stockLoop2), pctv(n.disco.rel15)],
    ['Heal random γ1.0', '0.00', pctv(n.heal.random.rate)],
    ['Heal structured γ1.0', '0.00', pctv(n.heal.structured.rate)],
  ];
  for (const [label, a, b] of rows) {
    const tr = document.createElement('tr');
    for (const txt of [label, String(a), String(b)]) {
      const td = document.createElement('td');
      td.textContent = txt;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  const nbody = $('loop-neurons').querySelector('tbody');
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
  const box = $('loop-top5');
  box.innerHTML = '';
  if (v && v.top5?.length) {
    const top = Math.max(...v.top5.map((t) => t.prob), 1e-9);
    for (const t of v.top5) {
      const row = document.createElement('div');
      row.className = `top5-row${t === v.top5.find((x) => x.text === p.correct_token_piece) ? ' hit' : ''}`;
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
      row.append(tt, tv, bar);
      box.appendChild(row);
    }
  } else {
    const note = document.createElement('p');
    note.className = 'hint';
    note.textContent = 'Loop-3 extension: lens capture stops at visit 44; this segment shows the real residual norm only.';
    box.appendChild(note);
  }
  $('loop-caveat').textContent = 'β0.35 and DiscoLoop α were selected in-sample on the same prompt set · Loop 4 is uncured by every intervention · top-12 neuron steering is a causal null (0.00–0.03 answers changed) · n=24 hard / 29 flip prompts. Helix layout and the DiscoLoop radius rescale are schematic; every number shown is measured.';
}

function setLoopToggle(kind, on) {
  if (on && kind !== 'heal' && loop.heal) setLoopToggle('heal', false);
  if (on && kind === 'heal') {
    if (loop.disco) setLoopToggle('disco', false);
    if (loop.steer) setLoopToggle('steer', false);
  }
  if (kind === 'disco') loop.setDisco(on);
  if (kind === 'steer') loop.setSteer(on);
  if (kind === 'heal') loop.setHeal(on);
  const btn = $(`loop-${kind}`);
  btn.classList.toggle('on', on);
  btn.setAttribute('aria-pressed', String(on));
  btn.querySelector('.tstate').textContent = on ? 'on' : 'off';
}

// ---------- Continuous-SLM UI ----------
const FACT_CSS = ['#6fa8c8', '#c9a05e', '#9a86c9', '#74b39a'];

function buildSlmEpisodes() {
  const list = $('slm-episode-list');
  list.innerHTML = '';
  const eps = [...slmPayload.replay.pivot_episodes].sort((a, b) => a.seed - b.seed);
  for (const ep of eps) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `episode-row${ep.is_pivot ? '' : ' control'}${ep.seed === slmSeed ? ' sel' : ''}`;
    btn.dataset.seed = String(ep.seed);
    const left = document.createElement('span');
    left.className = 'seed';
    left.textContent = `#${ep.seed} · ${ep.steps.length} ticks`;
    const tag = document.createElement('span');
    tag.className = 'etag';
    tag.textContent = ep.is_pivot ? `PIVOT t${ep.pivot_tick}` : 'CONTROL';
    btn.append(left, tag);
    btn.addEventListener('click', () => setSlmEpisode(ep.seed));
    list.appendChild(btn);
  }
  $('slm-episode-meta').textContent = `${eps.filter((e) => e.is_pivot).length} pivot / ${eps.filter((e) => !e.is_pivot).length} control`;
}

function buildSlmLegend() {
  const box = $('slm-fact-legend');
  box.innerHTML = '';
  const names = ['north', 'south', 'east', 'west'];
  names.forEach((name, i) => {
    const row = document.createElement('div');
    row.className = 'arc-row';
    const dot = document.createElement('span');
    dot.className = 'dot';
    dot.style.background = FACT_CSS[i];
    const label = document.createElement('span');
    label.className = 'an';
    label.textContent = `F${i} ${name}`;
    row.append(dot, label);
    box.appendChild(row);
  });
}

function setSlmEpisode(seed) {
  if (!slmPayload) return;
  const ep = slmPayload.replay.pivot_episodes.find((e) => e.seed === seed);
  if (!ep) return;
  slmSeed = seed;
  slm.build({ episode: ep, metrics: slmPayload.metrics });
  $('slm-scrub').max = String(slm.maxTick);
  setSlmTick(0);
  for (const btn of $('slm-episode-list').querySelectorAll('.episode-row')) {
    btn.classList.toggle('sel', Number(btn.dataset.seed) === seed);
  }
  if (active === 'slm') {
    applyView(slm.views.reset, true);
    updateSourceLine();
    updateStatus();
  }
}

function refreshSlmReadout() {
  if (!slmPayload || !slm.notes) return;
  const n = slm.notes;
  const a = n.aggregate;
  $('slm-meta').textContent = `seed ${n.seed} · ${n.isPivot ? `pivot t${n.pivotTick}` : 'control'}`;
  $('slm-stream-acc').textContent = `${a.pivotCorrect}/${a.pivotSlots}`;
  $('slm-stream-sub').textContent = `pivot slots · ${fmtPct(a.pivotAcc)} · control ${fmtPct(a.controlAcc)}`;
  $('slm-poll-acc').textContent = `${a.pollPivotCorrect}/${a.pollPivotSlots}`;
  $('slm-poll-sub').textContent = `${fmtPct(a.pollPivotAcc)} · ${a.pollStale} stale-known · control ${fmtPct(a.pollControlAcc)}`;
  $('slm-latency-int').textContent = `${Number(a.internalMean).toFixed(2)} ticks (max ${a.internalMax})`;
  $('slm-latency-emit').textContent = `${Number(a.emittedMean).toFixed(1)} ticks (median ${Number(a.emittedMedian).toFixed(0)})`;
  $('slm-poll-latency').textContent = `${Number(a.pollLatencyMean).toFixed(2)} ticks mean`;
  $('slm-probe-current').textContent = fmtPct(a.currentFact);
  $('slm-probe-pivot').textContent = fmtPct(a.pivotProbe);
  $('slm-gauge-current').style.width = `${a.currentFact * 100}%`;
  $('slm-gauge-pivot').style.width = `${a.pivotProbe * 100}%`;
  $('slm-probe-note').textContent = `pivot_happened crosses at the announce tick in ${Math.round(a.crossingRate * a.crossingN)}/${a.crossingN} pivot episodes (latency 0); mean lead ${Number(a.probeLead).toFixed(2)} ticks before the emitted slot.`;
  const t = slm.tickInfo();
  if (t) {
    $('slm-tick-meta').textContent = `t${t.tick} · ${t.kind}`;
    $('slm-live-choice').textContent = `${t.choiceName}${t.choiceName === t.currentFact ? '' : ` (truth ${t.currentFact})`}`;
    $('slm-live-poll').textContent = t.poll
      ? `${['north', 'south', 'east', 'west'][t.poll.known_fact] ?? '—'} · ${t.poll.correct ? '✓' : '✗ stale'}`
      : '— (first poll t9)';
    $('slm-live-word').textContent = t.greedyWord || '—';
    $('slm-live-head').textContent = t.headState;
  }
  $('slm-caveat').textContent = `Head-only arm (LoRA not fired: restored val macro-F1 1.0000 ≥ 0.85) · fixed utterance template (free-greedy agreement 0.9942) · SAE #${a.saeFeature} AUC ${Number(a.saeAuc).toFixed(3)} — weak and off-distribution; linear probes are the credible monitor. Probe track shows the reported crossing (binary), not a per-tick activation trace.`;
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
  $('loop-play').addEventListener('click', toggleLoopPlay);
  $('loop-scrub').addEventListener('input', (e) => {
    setLoopPlaying(false);
    setLoopVisit(Number(e.target.value));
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
      setLoopVisit(0);
      $('loop-meta').textContent = `${payload.frames.prompts.length} prompts × 44 visits`;
      if (active === 'loop') { updateSourceLine(); updateStatus(); }
      return payload;
    })
    .catch((err) => {
      $('loop-meta').textContent = 'unavailable';
      $('loop-prompt-count').textContent = 'no data';
      $('loop-caveat').textContent = `LoopScope artifacts failed to load: ${err.message || err}. Serve the workspace root or copy the JSON into flybrain/reports/loopscope/.`;
      return null;
    });

  const slmTask = loadSlm()
    .then((payload) => {
      slmPayload = payload;
      const eps = payload.replay.pivot_episodes;
      const prefer = eps.find((e) => e.seed === 500012 && e.is_pivot) || eps.find((e) => e.is_pivot) || eps[0];
      setSlmEpisode(prefer.seed);
      buildSlmEpisodes();
      buildSlmLegend();
      if (active === 'slm') { updateSourceLine(); updateStatus(); }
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
  await slmTask;
  updateSourceLine();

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
        slmSeed,
        slmTick,
        run: activeRun,
        bridge: twins.state,
        renderer: renderer.info.render,
      };
    },
    setLoopPrompt,
    setLoopVisit,
    setLoopToggle,
    setSlmEpisode,
    setSlmTick,
    fly,
    twins,
    loop,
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
