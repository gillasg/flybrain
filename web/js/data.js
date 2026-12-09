// Data loading for the shared viewer.
// Everything displayed comes from the real exported artifacts; nothing is synthesised.

const FLYBRAIN_PATHS = [
  '../reports/sample-frames.json',
  'reports/sample-frames.json',
  'data/sample-frames.json',
];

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
