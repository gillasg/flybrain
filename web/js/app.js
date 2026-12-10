// Shared mech-interp viewer: scene switching, camera presets, timeline,
// flybrain picking/lesions, and the neural-twins bridge controls.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { loadFlybrain, loadSae, loadTwins, fmtInt, fmtNum, fmtPct } from './data.js';
import { saeFeatureCss } from './colors.js';
import { FlybrainScene } from './flybrain-scene.js';
import { TwinsScene } from './twins-scene.js';
import { ArenaInset } from './arena.js';

const $ = (id) => document.getElementById(id);
const FRAME_MS = 260;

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
const arena = new ArenaInset($('arena-canvas'), $('arena-stats'), $('sens-bars'), $('arena-episode'));

let active = 'flybrain';
let colorMode = 'regions';
let saePayload = null;
let flyPayload = null;
let twinRuns = null;
let twinUrls = {};
let activeRun = 'run3';
let playing = false;
let frameIndex = 0;
let lastTs = performance.now();
let playAcc = 0;
let fpsAcc = 0;
let fpsFrames = 0;
let tween = null;

// ---------- camera ----------
function sceneObject() {
  return active === 'twins' ? twins : fly;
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
  for (const btn of $('scenes').querySelectorAll('button')) {
    const on = btn.dataset.scene === name;
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-pressed', String(on));
  }
  const obj = sceneObject();
  configureControls(obj);
  applyView(obj.views.reset, true);
  updateStatus();
  updateSourceLine();
  if (name === 'flybrain') refreshInspector();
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
  $('stat-scene').textContent = active === 'twins' ? 'Neural Twins' : 'Flybrain';
  if (active === 'twins') {
    const n = twins.notes;
    $('stat-frame').textContent = n ? `${activeRun === 'run2' ? 'Run 2' : 'Run 3'} · ${n.layersA}+${n.layersB}L` : '—';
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
      togglePlay();
    } else if (e.key === '1') setScene('flybrain');
    else if (e.key === '2') setScene('twins');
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

  await flyTask;
  hideLoading();
  await twinsTask;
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
        run: activeRun,
        bridge: twins.state,
        renderer: renderer.info.render,
      };
    },
    fly,
    twins,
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
  if (playing && active === 'flybrain') {
    playAcc += dt;
    while (playAcc >= FRAME_MS / 1000) {
      playAcc -= FRAME_MS / 1000;
      advanceFrame();
      if (!playing) break;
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
