# Flybrain first real 139,255-neuron FlyWire v783 run

Date: 2026-12-09 · GPU: Colab **NVIDIA L4** (24 GB, sm89) · Account:
`YOUR_COLAB_ACCOUNT` · Session: `flybrain-139k` (terminated, verified below)

This is the first end-to-end run of the Flybrain engine on the real
139,255-neuron FAFB v783 connectome (not synthetic). Headline result
(run 2, the run behind `sample-frames.json`): **306.96 steps/s wall**
sustained over a 75.0 s timed loop (23,023 LIF steps at dt = 1 ms),
mean firing rate 76.64 Hz (strongly bimodal — see spike stats),
51.2% of neurons ever active, peak VRAM 373 MB. The closed-loop arena
fly moves but never reaches the goal (details and limitations below).
A first attempt (run 1) at a saturated gain with a broken motor
readout is documented in the appendix; its timing rate (306.79 Hz)
independently corroborates run 2.

## 1. Account / GPU choice

Checked first, both accounts, before launching anything:

| Account | Balance before | Active assignments | Sessions | Verdict |
|---|---|---|---|---|
| `YOUR_COLAB_ACCOUNT` (this VPS) | 189.55 CU | **0** | none | **chosen — idle L4** |
| `YOUR_COLAB_ACCOUNT` (via `ssh user@macbook`) | 397.36 CU | **1** | `d1sweepB2` L4 (`gpu-l4-s-ass1b0-3gqja6z5y6w8s`) | busy — not touched |

So the run used `YOUR_COLAB_ACCOUNT` L4 (`colab new -s flybrain-139k --gpu L4`,
shape Standard). No T4 fallback was needed. In-VM software: Python
3.13.18, torch 2.14.1+cu130, pandas 2.2.3, pyarrow 23.0.1. The repo
test suite ran inside the VM before the benchmark: **26 passed**.
Local prep on this dev VM was limited to a pinned single-core
`py_compile` (no heavy local compute, no torch installed locally).

## 2. Data provenance (all downloaded inside the Colab VM)

| File | Source | Size (bytes) | SHA-256 |
|---|---|---|---|
| `connections.parquet` | HF `SLOP011/flywire-fafb-connectome` (CC-BY-4.0, `gated: false`) | 473,692,168 | `2b9993bc1c8cac8e99431defafc4c2c890a00d02425621bfe416afd80ea4e15f` |
| `nodes.parquet` | same HF dataset | 2,900,707 | `415990519cf2d0e0f86e51e7458441416fed5f6dc7c7d6bc9f90fdf6d536a947` |
| `labels.tsv` | Springer MOESM5 supplementary TSV, DOI 10.1038/s41586-024-07686-5 (the labels source HF itself cites) | 27,015,208 | `30be6c73975a70c56d930e27911f36455d3886e15abf383b78edd2a5d679e0b6` |
| `meta.json` | same HF dataset (recorded, not used by the loader) | 1,811 | `78546b3d5d4ba3f31359a9e8bff6b5aec32906c8be8ae019f07c3f5291ddf044` |

No auth/token was needed for any file. Verified in-VM before the run:

- `nodes.parquet`: exactly **139,255** rows; columns are `root_id,
  flow, super_class, cell_class, cell_sub_class, cell_type,
  hemibrain_type, ito_lee_hemilineage, hartenstein_hemilineage,
  top_nt, top_nt_conf, side, nerve, vfb_id, fbbt_id` — **no xyz
  columns** (this corrects the kickoff assumption; see
  `docs/upstream.md` §4).
- `labels.tsv`: exactly 139,255 rows, **100% of node root_ids match**
  (139,255/139,255); carries real `pos_x/y/z` and `soma_x/y/z`.
- `connections.parquet`: **15,091,983** directed pairs; columns
  `pre, post` (root_ids), `syn_count`, and NT probabilities
  `gaba, ach, glut, oct, ser, da`. `syn_count`: mean 3.61, max 2,405,
  total ≈ 54.49M synapses. Sampled `pre` ids are 100% in nodes.

No connectome data was committed to git (only the 1.36 MB sample
artifact in `reports/`).

## 3. Methods

Code: `scripts/colab_run_full.py --benchmark` (new mode; legacy
skeleton mode unchanged), plus a loader fix in
`src/flybrain/connectome.py` (`_load_hf_snapshot` now merges
`pos`/`soma` xyz from a sibling `labels.tsv` by root_id, zeros +
warning otherwise; numpy-only merge helper `_positions_by_root_id`
unit-tested).

1. **Load** (6.46 s incl. labels merge; hashing the 3 input files
   separately took 1.43 s): read `nodes.parquet` (`root_id`,
   `super_class`), merge Springer `pos_x/y/z` (soma fallback per
   coordinate) onto root_id order — nonzero xyz for **100%** of
   neurons. Read connections columns `[pre, post, syn_count, gaba]`
   only, map root_ids → dense 0..139254 by `searchsorted` (all ids
   verified present).
2. **Weights**: `w = syn_count × 0.275 mV × (1 − 2·gaba_prob) ×
   multiplier`. 0.275 mV/synapse is philshiu/Drosophila_brain_model's
   per-synapse weight (`w_syn`); the `(1 − 2·gaba)` factor signs edges
   by predicted GABA probability (80.9% of pairs excitatory-signed,
   19.1% inhibitory-signed; `gaba` mean 0.217). The global
   `multiplier` is a benchmark gain calibration, picked by pilot
   (below), not a fitted biological parameter.
3. **Pilot gain calibration** (200 steps each, initial arena sensory
   drive held constant, seed 0):

   | Multiplier | Mean active fraction/step | Mean rate (Hz) |
   |---:|---:|---:|
   | 1.0 | 0.1954 | 195.4 |
   | 0.3 | 0.1436 | 143.6 |
   | 0.1 | **0.0678** | **67.8** |
   | 0.03 | 0.0205 | 20.5 |
   | 0.01 | 0.0010 | 1.0 |

   Rule: largest multiplier with mean active fraction ≤ 0.10 →
   **0.1 chosen** (1.0 and 0.3 exceed the target).
4. **Engine**: `ConnectomeEngine` LIF, dt 1 ms, tau_m 20 ms,
   tau_syn 5 ms, rest/reset −52 mV, threshold −45 mV, refractory
   2.2 ms (→ 3 refractory steps; max sustained rate 250 Hz/neuron).
   One coalesced sparse matmul (139,255 × 139,255, 15.09M nnz) per
   step on CUDA. Built in 0.34 s; 100 warmup steps untimed, then
   reset for clean stats; peak-memory stats reset before timing.
5. **Arena closed loop**: `VirtualArena` 10×10, start (1, 5),
   heading 0, goal (9, 5) r=0.5, default 3 odor sources, obstacles
   (5, 3) r=0.7 and (5, 7) r=0.7, episode cap 500 arena steps. Every
   10 engine steps the arena advances one step. Sensory vector
   (10 named channels) is scattered onto 256 seeded neurons per
   channel (pools by `super_class`: sensory/optic/central) at
   **8 mV** gain, held constant between arena steps. Odor/goal
   navigation runs throughout; a looming burst (8 arena steps) is
   triggered once per episode at arena step 150 (5 bursts total).
6. **Motor readout**: descending+motor pool (1,409 neurons) randomly
   partitioned into the 5 motor channels. Action =
   differential readout `(subset spike rate − across-channel mean)
   × 20`, clipped to [−1, 1], **plus a documented innate reflex**:
   forward +0.25, turn += 0.15 × visual_motion_*, and stop = 1 only
   on a strong stop differential (≥0.8) or while looming is active.
   (Run 1 used an absolute-rate readout and the stop channel
   saturated at 1.0 forever — see appendix.)
7. **Timing**: per-step wall time measured around the whole
   iteration with a synchronous per-step spike-count sync (so Hz is
   true synchronous-step wall Hz, including arena stepping every
   10 steps and frame capture on capture steps). Loop ran until
   75.0 s wall (≥60 s sustained requirement), cap 60,000 steps.

## 4. Timing results (real measured, run 2)

| Metric | Value |
|---|---:|
| Timed-loop wall time | 75.003 s |
| LIF steps completed | 23,023 |
| Simulated time | 23.023 s (dt = 1 ms) |
| **Hz (steps / wall)** | **306.96** |
| **Hz p50 (1-second buckets, 75 buckets)** | **307.0** |
| Hz mean (1-second buckets) | 306.96 |
| Hz p50 (per-step dt) | 324.5 |
| Mean step time | 3.256 ms |
| p50 step time | 3.081 ms |
| Input hashing (3 files, 503 MB) | 1.43 s |
| Load (nodes+labels+connections+map+weights) | 6.46 s |
| Engine sparse build | 0.34 s |
| Warmup (untimed) | 100 steps |
| Total VM wall for benchmark process | ~89 s (run 1; run 2 same shape) |

Run 1 (different gain/readout, same engine and data) measured
306.79 steps/s over 75.0 s — timing is insensitive to weight values
as expected for a dense-vector sparse matmul, which cross-checks the
rate. Peak VRAM: **372.9 MB allocated** (1,168 MB reserved peak;
309 MB allocated at end). The sparse matrix itself (15.09M nnz:
int64 indices ≈ 241 MB + float32 values ≈ 60 MB) accounts for
essentially all of it — the full 139k LIF state is tiny by comparison.

## 5. Spike statistics (run 2)

| Metric | Value |
|---|---:|
| Total spikes | 245,717,186 |
| Mean firing rate (per neuron, per simulated second) | 76.64 Hz |
| Per-neuron rate: mean / median | 76.64 Hz / 1.82 Hz |
| Per-neuron rate: p90 / p99 / max | 249.8 / 250.0 / 250.0 Hz |
| Neurons ever active | 51.24% |
| Neurons silent for the whole run | 48.76% |
| Active fraction per step: mean / median / p90 | 7.66% / 7.70% / 7.99% |

Interpretation (important): the distribution is strongly bimodal.
The median neuron fires at 1.8 Hz, but more than 10% of neurons sit
at the 250 Hz refractory cap (p90 ≈ p99 ≈ max), which pulls the mean
to 76.6 Hz. So "mean firing rate 76.6 Hz" must not be read as
typical-neuron activity — it is a saturated subpopulation plus a
mostly-quiet majority. About half the connectome never fires at all
under this drive/gain. Any viewer or downstream analysis should use
the per-neuron distribution, not the mean.

## 6. Arena outcome

- Episodes completed: **4** (5th in progress at loop end, 302/500
  arena steps); **0 reached the goal**; every completed episode was
  truncated at the 500-step cap.
- Cumulative reward: **−31.20** over 2,302 arena steps (includes the
  −0.01/step cost and looming penalties; shaping rewards early
  approach then wall-scraping).
- Looming bursts triggered: 5 (one per episode inside the window).
- Trajectory: in every episode the fly turns north within the first
  ~50 arena steps, reaches the north wall (y = 10), and slides along
  it. Per-episode x-range max 2.06–2.98 (goal at x = 9), all episodes
  end at y = 10. Final position (1.71, 10.0), heading 1.53 rad.
- One captured frame (step 21,507) shows the looming state:
  `visual_looming = 1.0`, stop reflex active, position (1.50, 10.0).

So the loop is genuinely closed (arena ↔ connectome ↔ motor readout)
and the fly locomotes, but steering is **not goal-directed** in this
configuration — see limitations. The connectome state is not reset
between episodes (only the arena resets), so episodes are not
independent trials; the repeated north-wall pattern partly reflects
one continuing network trajectory re-driven from the same start.

## 7. Artifact: `reports/sample-frames.json`

- Size: **1,357,458 bytes (1.3 MB)** — under the 10 MB cap.
- **38 frames** (≤50 required), engine steps 0 … 22,735, roughly
  every 610 steps (~2 s wall).
- Neuron subsample: **5,000 neurons**, stratified-proportional by
  `super_class` with a 25-per-class floor (seed 0): optic 2,734;
  central 1,163; sensory 607; visual_projection 289; ascending 85;
  descending 47; visual_centrifugal 25; motor 25; endocrine 25.
- Top-level `subsample` (constant across frames, hoisted to keep the
  JSON small): `neuron_indices`, `root_ids`, real `positions_xyz`
  (Springer pos_x/y/z, rounded to 1 dp; subsample ranges x
  23,187–223,532, y 16,165–109,128, z 64–6,959, native nm units),
  `cell_types`, and `colors_rgb` from `export_frame`'s deterministic
  per-region palette.
- Per frame: `step`, `wall_s`, `n_spikes_step`,
  `active_fraction_step`, `intensities` (5,000 values, the
  `export_frame` voltage-scaled intensities rounded to 4 dp;
  observed range 0–1, mean ≈ 0.25), and `arena` state (position,
  heading, 10-channel sensory input, cumulative reward, episode,
  looming flag).
- `metadata` embeds the full provenance (file sizes + SHA-256),
  connection stats, pilot table, chosen multiplier, timing table,
  spike stats, arena summary, VRAM, and software versions — the JSON
  is self-describing without this report.
- Contract note: per-frame fields mirror `src/flybrain/export.py`
  (`FRAME_VERSION = 1`); positions/colors/regions are identical in
  every `export_frame` call for a fixed subsample, so they are stored
  once at top level instead of repeated 38×. Schema string:
  `flybrain.sample_frames_subsampled.v1`.

Validation performed locally after download: JSON parses; 38 frames
× 5,000 intensities; no NaNs; position/index/color arrays all length
5,000; the values above match the in-VM metrics file.

## 8. Teardown verification

Session `flybrain-139k` stopped from this VPS after downloading both
artifacts. Verified twice, identical both times:

```
Current balance: 189.55 compute units
Usage rate: 0.00/hr
Active assignments: 0
```

and `sessions` → "No active sessions found on server."
CU delta as displayed: **189.55 → 189.55 = 0.00 CU** (balance shown
to 2 dp; this may reflect rounding/billing lag — the session was
alive roughly ten minutes including setup, downloads, two benchmark
runs, and artifact retrieval).

## 9. Limitations

1. **Weight signing is an approximation.** `(1 − 2·gaba_prob)` treats
   ach/glut/oct/ser/da edges as excitatory; glutamatergic inhibition
   (GluCl) is ignored. Edges are unsigned `syn_count` from HF, not
   philshiu's pre-signed excitatory-connectivity counts.
2. **No synaptic delay** (philshiu uses 1.8 ms) and **no
   spike-triggered synaptic-current reset** (Brian resets `g = 0` on
   spike; `ConnectomeEngine` does not) — dynamics differ from the
   upstream Brian 2 model beyond the sparse-vs-event implementation.
3. **Global gain calibration ≠ biology.** Multiplier 0.1 was picked
   only to keep mean active fraction ≤10% in a 200-step pilot. Even
   so, >10% of neurons saturate at the 250 Hz refractory cap while
   ~49% never fire. Strong pairs (max `syn_count` 2,405 → ±66 mV at
   multiplier 1.0, ±6.6 mV at 0.1) guarantee post-synaptic spikes.
4. **Sensory drive is stylised**: constant 8 mV into fixed random
   256-neuron samples per channel drawn from super_class pools — not
   anatomically mapped input neurons, no Poisson opto-style drive.
5. **Motor readout has no anatomical left/right mapping.** The five
   motor subsets are random fifths of the descending+motor pool
   (the nodes `side` column was not used), so their differentials
   carry no systematic steering signal; locomotion direction is
   dominated by the documented reflex terms and network noise. This
   is the main reason the goal is never reached. A side-split
   readout is the obvious next experiment.
6. **Episodes are not independent** (connectome state carries over
   arena resets).
7. **Hz definition**: synchronous-step wall Hz including per-step
   spike-count sync, arena stepping, and frame capture — not a pure
   cuSPARSE kernel rate (an async/pipelined loop would measure
   higher; a kernel-only micro-benchmark would be higher still).
   Frame *rendering* cost included is the subsample
   `export_frame` intensity scaling only; rendering all 139,255
   neurons to a viewer each step would cost more.
8. **Positions** are Springer `pos_x/y/z` (soma fallback per
   coordinate). Coverage is 100% nonzero in this snapshot, but
   `pos` is a point on the neuron, not necessarily the soma —
   viewers should treat it as "a representative point", exact
   semantics per the Springer table.
9. CU delta displayed as 0.00 (see §8) — treat the true charge as
   ≤ the displayed precision, not proven zero.

## 10. Viewer-integration notes (Neural Twins / Flybrain 3D)

- **Load once, animate intensities.** `subsample.positions_xyz`
  (5,000 × 3, nm units) + `colors_rgb` never change; per frame only
  `intensities[5000]` + `arena` change. Map `intensities` (0–1,
  1 = spiked this step, else voltage-scaled) directly to point
  brightness/size. Order is the shuffled stratified order in
  `neuron_indices` — join on `root_ids` to full annotations;
  do not assume index order.
- **Axis scales.** Native FAFB nm coordinates are wildly anisotropic
  in the subsample (x span ~200k, y ~93k, z ~7k). A viewer must
  either scale axes independently or accept a flat brain; z-thin
  views will look like a point cloud pancake without per-axis
  normalization. Full-brain ranges are wider than this subsample's.
- **Class balance.** Proportional subsampling makes optic neurons
  55% of points and motor/endocrine only the 25-neuron floor.
  Legends/percentages must use `per_class_counts`, not point counts.
- **Arena overlay**: `frames[].arena.position` is in 10×10 arena
  units (x, y), `heading` in radians, `sensory_input` follows
  `SENSOR_CHANNELS` order (odor_0..2, visual_looming,
  visual_motion_left/right, proprio_heading_sin/cos, touch,
  goal_gradient). The looming frame is flagged
  (`looming_active: true`, sensory index 3 = 1.0).
- **Scaling to full 139k playback**: JSON will not scale (139,255
  float intensities × 38 frames ≈ 100 MB+ as text). Use the
  existing binary contract instead — `export_frame` →
  `pack_frame` (npz) per frame streamed to the viewer, positions
  sent once (1.7 MB float32), intensities as float16/uint8 per
  frame. `FRAME_VERSION` must bump if field semantics change.
- **Honesty in playback**: the saturated 250 Hz subpopulation will
  appear as permanently-lit points in every frame (intensity 1.0
  whenever they spike, which is every 4th step). That is a property
  of this gain setting, not a viewer bug — consider rendering
  per-neuron rate percentiles (in artifact metadata: median 1.8 Hz
  vs cap 250 Hz) or a log intensity scale.

## Appendix: run 1 (superseded, same session/data)

First benchmark attempt before fixing the motor readout and pilot
target: multiplier **1.0** (pilot active fraction 0.195 ≤ the then
target 0.30), absolute-rate motor readout ×10 clipped. Results:
306.79 Hz over 75.0 s (23,010 steps), mean rate 202.65 Hz, median
249.9 Hz (majority at/near the 250 Hz cap), 87.7% of neurons ever
active, active fraction/step ≈ 20.3%. Arena: the stop subset clipped
to 1.0 every arena step, so the fly **never moved** (position fixed
at (1.0, 5.0), reward −27.01 from shaping/step costs alone, 0 goals).
Peak VRAM identical (372.9 MB). Run 1 artifacts were downloaded and
inspected but superseded by run 2 above; only run 2's artifact is
committed. The identical Hz across two very different activity
regimes confirms timing measures the sparse-step cost, not spike
volume.

## Main-thread ping (fallback text)

Ping to main thread `import:5f96ecd77ac65ff4b22bfb3b61949145`
(mode auto) was attempted after push on both this environment and
linked environments; the harness returned `thread_not_found` in all
cases, so this section is the fallback copy of that ping:

- Hz measured: 306.96 steps/s sustained 75.0 s (p50 buckets 307.0)
- Spike stats: mean 76.64 Hz bimodal (median 1.82 Hz, p90 at 250 Hz
  cap), 51.2% ever active, active fraction/step 7.66%
- CU used: 189.55 → 189.55 displayed (delta 0.00, 2 dp)
- Assignments-0 proof: verified twice (`Active assignments: 0` ×2,
  no sessions)
- Artifacts: `reports/first-139k-run.md`,
  `reports/sample-frames.json` (1.36 MB, 38 frames × 5,000 neurons)
- Commit: flybrain `12f549c` (this fallback section added in the
  follow-up docs commit)
