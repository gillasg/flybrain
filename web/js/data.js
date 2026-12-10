// Data loading for the shared viewer.
// Everything displayed comes from the real exported artifacts; nothing is synthesised.

const FLYBRAIN_PATHS = [
  '../reports/sample-frames.json',
  'reports/sample-frames.json',
  'data/sample-frames.json',
];

const SAE_PATHS = [
  '../reports/sae-features.json',
  'reports/sae-features.json',
  'data/sae-features.json',
];

const LOOP_PATHS = {
  frames: [
    '../../loopscope/reports/loopscope-frames-p23.json',
    '../reports/loopscope/loopscope-frames-p23.json',
    'data/loopscope-frames-p23.json',
  ],
  metrics: [
    '../../loopscope/reports/phase23-metrics.json',
    '../reports/loopscope/phase23-metrics.json',
    'data/phase23-metrics.json',
  ],
};

const SLM_PATHS = {
  replay: [
    '../../continuous-slm/reports/replay-phase2.json',
    '../reports/continuous-slm/replay-phase2.json',
    'data/replay-phase2.json',
  ],
  metrics: [
    '../../continuous-slm/reports/metrics-phase2.json',
    '../reports/continuous-slm/metrics-phase2.json',
    'data/metrics-phase2.json',
  ],
};

const TWIN_PATHS = {
  run2: [
    '../../neural-twins/reports/l4-run2/metrics.json',
    '../reports/twins/l4-run2.json',
    '../reports/l4-run2/metrics.json',
    'data/l4-run2.json',
  ],
  run3: [
    '../../neural-twins/reports/l4-run3/metrics.json',
    '../reports/twins/l4-run3.json',
    '../reports/l4-run3/metrics.json',
    'data/l4-run3.json',
  ],
};

async function fetchText(path, timeoutMs = 20000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(path, { cache: 'no-store', signal: ctrl.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.text();
  } finally {
    clearTimeout(timer);
  }
}

async function fetchFirst(paths) {
  const errors = [];
  for (const path of paths) {
    try {
      return { url: path, text: await fetchText(path) };
    } catch (err) {
      errors.push(`${path} → ${err.message || err}`);
    }
  }
  throw new Error(errors.join('\n'));
}

function exactRootIds(raw) {
  // root_id values exceed Number.MAX_SAFE_INTEGER; recover the digits verbatim.
  const m = raw.match(/"root_ids"\s*:\s*\[([^\]]*)\]/);
  if (!m) return null;
  return m[1]
    .split(',')
    .map((s) => s.trim().replace(/^"|"$/g, ''))
    .filter(Boolean);
}

export async function loadFlybrain() {
  const { url, text } = await fetchFirst(FLYBRAIN_PATHS);
  const data = JSON.parse(text);
  if (!data || !Array.isArray(data.frames) || !data.subsample) {
    throw new Error(`${url} is not a flybrain sample-frames artifact`);
  }
  const s = data.subsample;
  const n = (s.positions_xyz || []).length;
  if (!n || !Array.isArray(data.frames[0]?.intensities)) {
    throw new Error(`${url} has no neuron positions/intensities`);
  }
  const ids = exactRootIds(text);
  if (ids && ids.length === n) s.root_ids = ids;
  for (const frame of data.frames) {
    if (!Array.isArray(frame.intensities) || frame.intensities.length !== n) {
      throw new Error(`${url} frame ${frame.step} intensity length mismatch`);
    }
  }
  return { data, url };
}

// Track 5 TopK SAE companion (flybrain.track5_sae_features.v1). The full
// artifact covers all 139,255 neurons; the viewer joins the 5,000-neuron
// subsample on exact root_id digits. root_id values exceed
// Number.MAX_SAFE_INTEGER, so — like the frame loader — ids are recovered
// from the raw text and never passed through Number(). Returns null when
// the artifact is absent or malformed so the viewer degrades to the
// anatomical mode instead of failing blank.
export async function loadSae(viewerRootIds) {
  let url;
  let text;
  try {
    // The 5.6 MB artifact needs a longer budget than the 20 s frame-data
    // default on a loaded dev box; fetchFirst's default stays for frames.
    const res = await fetch(SAE_PATHS[0], { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    url = SAE_PATHS[0];
    text = await res.text();
  } catch {
    try {
      ({ url, text } = await fetchFirst(SAE_PATHS.slice(1)));
    } catch {
      return null;
    }
  }
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    return null;
  }
  if (!data || data.schema !== 'flybrain.track5_sae_features.v1'
    || !Array.isArray(data.root_ids) || !Array.isArray(data.top_feature)
    || !Array.isArray(data.top_loading) || !Array.isArray(data.features)) {
    return null;
  }
  const n = viewerRootIds.length;
  const match = text.match(/"root_ids"\s*:\s*\[([^\]]*)\]/);
  const saeIds = match
    ? match[1].split(',').map((s) => s.trim().replace(/^"|"$/g, '')).filter(Boolean)
    : data.root_ids.map(String);
  if (saeIds.length !== data.top_feature.length) return null;
  const indexByRootId = new Map(saeIds.map((id, i) => [id, i]));
  const perNeuron = new Array(n).fill(null);
  let matched = 0;
  for (let i = 0; i < n; i += 1) {
    const j = indexByRootId.get(String(viewerRootIds[i]));
    if (j === undefined) continue;
    matched += 1;
    perNeuron[i] = {
      featureId: data.top_feature[j],
      loading: data.top_loading[j],
      contribution: Array.isArray(data.top_contribution) ? data.top_contribution[j] : null,
    };
  }
  const featureById = new Map();
  for (const f of data.features) {
    if (f && Number.isFinite(f.feature_id)) featureById.set(f.feature_id, f);
  }
  return {
    url,
    schema: data.schema,
    nTotal: data.n_neurons_total ?? data.n_neurons ?? saeIds.length,
    nFeatures: data.n_features ?? data.features.length,
    kTrained: data.k_trained ?? null,
    matched,
    perNeuron,
    featureById,
  };
}

// LoopScope Phases 2-3 (24 prompts × 44 visits + full metrics) and the
// Continuous-SLM phase-2 replay/metrics. Both are validated shape-first so a
// wrong file never renders as silent nonsense. The scene degrades to a
// readable panel message when the artifacts are missing.
export async function loadLoopscope() {
  const [frameSrc, metricSrc] = await Promise.all([
    fetchFirst(LOOP_PATHS.frames),
    fetchFirst(LOOP_PATHS.metrics),
  ]);
  const frames = JSON.parse(frameSrc.text);
  const metrics = JSON.parse(metricSrc.text);
  if (!frames || !Array.isArray(frames.prompts) || !frames.prompts.length
    || !Array.isArray(frames.prompts[0]?.visits) || frames.prompts[0].visits.length !== 44) {
    throw new Error(`${frameSrc.url} is not a LoopScope phases-2/3 frames artifact`);
  }
  if (!metrics?.loop3_diagnosis?.aggregate?.per_layer_mean_resid_norm
    || !metrics?.neuron_discovery || !metrics?.self_healing) {
    throw new Error(`${metricSrc.url} is not a LoopScope phases-2/3 metrics artifact`);
  }
  return {
    frames,
    metrics,
    urls: { frames: frameSrc.url, metrics: metricSrc.url },
  };
}

export async function loadSlm() {
  const [replaySrc, metricSrc] = await Promise.all([
    fetchFirst(SLM_PATHS.replay),
    fetchFirst(SLM_PATHS.metrics),
  ]);
  const replay = JSON.parse(replaySrc.text);
  const metrics = JSON.parse(metricSrc.text);
  if (!replay || !Array.isArray(replay.pivot_episodes) || !replay.pivot_episodes.length) {
    throw new Error(`${replaySrc.url} is not a Continuous-SLM phase-2 replay artifact`);
  }
  if (!metrics?.pivot_benchmark || !metrics?.pivot_supervised_polling
    || !metrics?.brain_monitor?.linear_probes) {
    throw new Error(`${metricSrc.url} is not a Continuous-SLM phase-2 metrics artifact`);
  }
  return {
    replay,
    metrics,
    urls: { replay: replaySrc.url, metrics: metricSrc.url },
  };
}

export async function loadTwins() {
  const results = await Promise.allSettled(
    Object.entries(TWIN_PATHS).map(async ([key, paths]) => {
      const { url, text } = await fetchFirst(paths);
      const data = JSON.parse(text);
      if (!data || !data.load_info || !data.bridge) {
        throw new Error(`${url} is not a neural-twins metrics artifact`);
      }
      return { key, url, data };
    })
  );
  const runs = {};
  const errors = [];
  results.forEach((r, i) => {
    const key = Object.keys(TWIN_PATHS)[i];
    if (r.status === 'fulfilled') runs[r.value.key] = r.value;
    else errors.push(`${key}:\n${r.reason?.message || r.reason}`);
  });
  if (!Object.keys(runs).length) throw new Error(errors.join('\n\n'));
  return { runs, errors };
}

// ---------- formatting ----------
export function fmtInt(v) {
  return Number.isFinite(v) ? Math.round(v).toLocaleString('en-US') : '—';
}

export function fmtNum(v, digits = 3) {
  return Number.isFinite(v) ? v.toFixed(digits) : '—';
}

export function fmtPct(v, digits = 1) {
  return Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : '—';
}

export function fmtCompact(v) {
  if (!Number.isFinite(v)) return '—';
  return v.toLocaleString('en-US', { maximumSignificantDigits: 4 });
}
