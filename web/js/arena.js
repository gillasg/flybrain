// 2D arena inset, driven by the exported per-frame arena state.
// Layout constants are the documented VirtualArena defaults (10x10,
// goal 9,5 r0.5, obstacles 5,3 / 5,7, three odor sources).

const W = 10;
const H = 10;
const GOAL = { x: 9, y: 5, r: 0.5 };
const OBSTACLES = [
  { x: 5, y: 3, r: 0.7 },
  { x: 5, y: 7, r: 0.7 },
];
const ODORS = [
  { x: 9, y: 5, r: 2.0, label: 'food_a' },
  { x: 5, y: 9, r: 2.0, label: 'food_b' },
  { x: 5, y: 1, r: 2.0, label: 'food_c' },
];
const SENS = [
  ['odor_0', 0],
  ['odor_1', 1],
  ['odor_2', 2],
  ['goal_gradient', 9],
  ['visual_looming', 3],
];

export class ArenaInset {
  constructor(canvas, statsEl, barsEl, episodeEl) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.statsEl = statsEl;
    this.barsEl = barsEl;
    this.episodeEl = episodeEl;
    this.frames = [];
    this.meta = null;
    this.index = 0;
    this.mins = new Array(10).fill(0);
    this.maxs = new Array(10).fill(1);
    this._buildBars();
  }

  _buildBars() {
    this.barsEl.innerHTML = '';
    this.barNodes = SENS.map(([label, ch]) => {
      const row = document.createElement('div');
      row.className = `sens-row${label === 'visual_looming' ? ' loom' : ''}`;
      const sl = document.createElement('span');
      sl.className = 'sl';
      sl.textContent = label.replace('visual_', '');
      const sb = document.createElement('span');
      sb.className = 'sb';
      const fill = document.createElement('i');
      sb.appendChild(fill);
      const sv = document.createElement('span');
      sv.className = 'sv';
      row.append(sl, sb, sv);
      this.barsEl.appendChild(row);
      return { label, ch, fill, sv };
    });
  }

  setData(frames, meta) {
    this.frames = frames;
    this.meta = meta || null;
    if (frames.length) {
      for (let ch = 0; ch < 10; ch += 1) {
        let lo = Infinity;
        let hi = -Infinity;
        for (const f of frames) {
          const v = f.arena?.sensory_input?.[ch];
          if (Number.isFinite(v)) {
            lo = Math.min(lo, v);
            hi = Math.max(hi, v);
          }
        }
        this.mins[ch] = lo === Infinity ? 0 : lo;
        this.maxs[ch] = hi === -Infinity ? 1 : hi;
      }
    }
    this.update(0);
  }

  _scale() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = this.canvas.clientWidth || 272;
    const px = Math.round(cssW * dpr);
    if (this.canvas.width !== px) {
      this.canvas.width = px;
      this.canvas.height = px;
    }
    const size = px - 20 * dpr;
    return { dpr, pad: 10 * dpr, size };
  }

  update(index) {
    this.index = Math.max(0, Math.min(index, this.frames.length - 1));
    const ctx = this.ctx;
    const { dpr, pad, size } = this._scale();
    const u = size / W;
    const sx = (x) => pad + x * u;
    const sy = (y) => pad + (H - y) * u;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    // grid
    ctx.strokeStyle = 'rgba(255,255,255,0.045)';
    ctx.lineWidth = 1 * dpr;
    for (let i = 1; i < W; i += 1) {
      ctx.beginPath();
      ctx.moveTo(sx(i), sy(0));
      ctx.lineTo(sx(i), sy(H));
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(sx(0), sy(i));
      ctx.lineTo(sx(W), sy(i));
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(255,255,255,0.13)';
    ctx.strokeRect(sx(0), sy(H), W * u, H * u);

    // odor plumes
    for (const o of ODORS) {
      const grad = ctx.createRadialGradient(sx(o.x), sy(o.y), 0, sx(o.x), sy(o.y), o.r * u);
      grad.addColorStop(0, 'rgba(223,161,74,0.085)');
      grad.addColorStop(1, 'rgba(223,161,74,0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(sx(o.x), sy(o.y), o.r * u, 0, Math.PI * 2);
      ctx.fill();
    }

    // obstacles
    for (const ob of OBSTACLES) {
      ctx.fillStyle = 'rgba(255,255,255,0.05)';
      ctx.strokeStyle = 'rgba(255,255,255,0.2)';
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.arc(sx(ob.x), sy(ob.y), ob.r * u, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // goal ring + crosshair
    ctx.strokeStyle = 'rgba(223,161,74,0.85)';
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath();
    ctx.arc(sx(GOAL.x), sy(GOAL.y), GOAL.r * u, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = 'rgba(223,161,74,0.35)';
    ctx.beginPath();
    ctx.moveTo(sx(GOAL.x) - 5 * dpr, sy(GOAL.y));
    ctx.lineTo(sx(GOAL.x) + 5 * dpr, sy(GOAL.y));
    ctx.moveTo(sx(GOAL.x), sy(GOAL.y) - 5 * dpr);
    ctx.lineTo(sx(GOAL.x), sy(GOAL.y) + 5 * dpr);
    ctx.stroke();

    ctx.font = `${7.5 * dpr}px ui-monospace, Menlo, monospace`;
    ctx.fillStyle = 'rgba(138,148,166,0.9)';
    ctx.fillText('goal', sx(GOAL.x) - 27 * dpr, sy(GOAL.y) - 6 * dpr);

    // trail up to the current frame
    if (this.frames.length) {
      ctx.strokeStyle = 'rgba(150,172,200,0.38)';
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      const last = Math.min(this.index, this.frames.length - 1);
      for (let i = 0; i <= last; i += 1) {
        const p = this.frames[i].arena?.position;
        if (!Array.isArray(p)) continue;
        const px = sx(p[0]);
        const py = sy(p[1]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    const frame = this.frames[this.index];
    const ar = frame?.arena;
    if (!ar || !Array.isArray(ar.position)) {
      this.statsEl.textContent = 'no arena state';
      return;
    }
    const [fx, fy] = ar.position;
    const heading = Number(ar.heading) || 0;
    const px = sx(fx);
    const py = sy(fy);

    // heading line
    ctx.strokeStyle = 'rgba(223,161,74,0.7)';
    ctx.lineWidth = 1.1 * dpr;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px + Math.cos(heading) * 1.3 * u, py - Math.sin(heading) * 1.3 * u);
    ctx.stroke();

    // fly triangle
    const r = 5 * dpr;
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(-heading);
    ctx.fillStyle = '#f0e4ce';
    ctx.strokeStyle = '#0a0c10';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(r * 1.25, 0);
    ctx.lineTo(-r * 0.8, r * 0.7);
    ctx.lineTo(-r * 0.35, 0);
    ctx.lineTo(-r * 0.8, -r * 0.7);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    if (ar.looming_active) {
      ctx.strokeStyle = 'rgba(223,161,74,0.9)';
      ctx.setLineDash([2 * dpr, 3 * dpr]);
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.arc(px, py, 11 * dpr, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(223,161,74,0.95)';
      ctx.font = `${8 * dpr}px ui-monospace, Menlo, monospace`;
      ctx.fillText('looming', px + 13 * dpr, py - 11 * dpr);
    }

    // numeric readouts
    const eps = this.meta?.arena;
    const goalTxt = Number.isFinite(eps?.episodes_reached_goal)
      ? `${eps.episodes_reached_goal}/${eps.episodes_completed ?? '—'}`
      : '—';
    this.statsEl.innerHTML =
      `<span>pos <b>${fx.toFixed(2)}, ${fy.toFixed(2)}</b></span>` +
      `<span>hdg <b>${heading.toFixed(2)}</b></span>` +
      `<span>ep <b>${ar.episode ?? '—'}</b></span>` +
      `<span>reward <b>${Number(ar.cumulative_reward).toFixed(2)}</b></span>` +
      `<span>goal <b>${goalTxt}</b> eps</span>`;
    this.episodeEl.textContent = `episode ${ar.episode ?? '—'} · step ${frame.step}`;

    for (const bar of this.barNodes) {
      const v = Number(ar.sensory_input?.[bar.ch]) || 0;
      const lo = this.mins[bar.ch];
      const hi = this.maxs[bar.ch];
      const t = hi > lo ? (v - lo) / (hi - lo) : 0;
      bar.fill.style.width = `${Math.max(0, Math.min(1, t)) * 100}%`;
      bar.sv.textContent = v.toFixed(4);
    }
  }
}
