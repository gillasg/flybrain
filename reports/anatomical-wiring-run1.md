# Flybrain anatomical L/R sensory & motor wiring — run 1

Date: 2026-12-10 · GPU: Colab **NVIDIA L4** (24 GB) · Account:
`YOUR_COLAB_ACCOUNT` · Session: `flybrain-anatomical` (terminated, verified below)

Run 1 replaces the first-139k run's random channel partitions with
**anatomically grounded wiring built only from real FlyWire annotation
columns** (`src/flybrain/anatomical.py`, integrated into
`src/flybrain/arena.py` as `mode="anatomical"`, the new default;
`mode="random"` remains selectable as the matched baseline). On matched
closed-loop episodes (20/arm, identical specs/seeds/readout), the
anatomical bundle **reaches the goal in 2/20 episodes vs 0/20 random**,
ends much closer to the goal (mean final distance 4.52 vs 8.71 units),
scores far higher shaped reward (+5.19 vs −4.05 mean/episode), steers
with smoother control (mean |Δaction| 0.032 vs 0.150) — at the cost of
9 obstacle collisions vs 0 (the anatomical fly actually traverses the
arena centre where the obstacles are; the random fly mostly ends at a
wall/corner). Goal-attainment difference alone is not significant at
n=20 (Fisher exact two-sided p≈0.49); see §5 for paired statistics.

## 1. Account / GPU choice (idle-first, both accounts)

Checked first, both accounts, before launching anything:

| Account | Balance before | Active assignments | Verdict |
|---|---:|---:|---|
| `YOUR_COLAB_ACCOUNT` (this VPS) | 189.50 CU | **0** | **chosen — idle L4** |
| `YOUR_COLAB_ACCOUNT` (via `ssh user@macbook`, `colab-acct usage-all`) | 397.23 CU | **0** | also idle — not touched |

So the run used `YOUR_COLAB_ACCOUNT` L4 (`colab new -s flybrain-anatomical
--gpu L4`). In-VM confirmed: `NVIDIA L4`, torch 2.14.1+cu130. The repo
test suite ran inside the VM before the benchmark: **37 passed**
(26 pre-existing + 11 new anatomical; see §6).

## 2. Annotations first: provenance and column inspection

Annotation-first prep was done twice — on a Linux VPS (`vps`, astronomy
venv, pandas 3.1.2) and again in-VM on Colab (identical downloads,
identical coverage; §3 numbers are from the real builder run in-VM).
Nothing was wired before the columns below were inspected.

| File | Source | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `nodes.parquet` | HF `SLOP011/flywire-fafb-connectome` (CC-BY-4.0, `gated: false`) | 2,900,707 | `415990519cf2d0e0f86e51e7458441416fed5f6dc7c7d6bc9f90fdf6d536a947` |
| `meta.json` | same HF dataset | 1,811 | `78546b3d5d4ba3f31359a9e8bff6b5aec32906c8be8ae019f07c3f5291ddf044` |
| `labels.tsv` | Springer MOESM5, DOI 10.1038/s41586-024-07686-5 | 27,015,208 | `30be6c73975a70c56d930e27911f36455d3886e15abf383b78edd2a5d679e0b6` |
| `connections.parquet` | same HF dataset | 473,692,168 | `2b9993bc1c8cac8e99431defafc4c2c890a00d02425621bfe416afd80ea4e15f` |

All four were downloaded **inside the Colab VM** for the benchmark
(hashes identical to the first-139k run). The Linux prep copy is
scratch only and is **not** in git (repo rule 1: no connectome data in
git; only the frame artifacts in `reports/`).

### 2.1 Columns actually present (139,255 rows)

`nodes.parquet` (15 cols): `root_id, flow, super_class, cell_class,
cell_sub_class, cell_type, hemibrain_type, ito_lee_hemilineage,
hartenstein_hemilineage, top_nt, top_nt_conf, side, nerve, vfb_id,
fbbt_id`. Springer `labels.tsv` (27 cols) carries the same annotation
columns plus `pos_x/y/z`, `soma_x/y/z`, `morphology_group`, `known_nt`.
Key cardinalities: `super_class` 9 classes; `cell_class` 47;
`cell_sub_class` 69; **`cell_type` 5,634 distinct values** (28,165
NaN); `hemibrain_type` 3,553 distinct (109,491 NaN); `side`
{left 69,959; right 69,093; center 173; na 28; NaN 2};
`top_nt` {acetylcholine 86,194; glutamate 24,880; gaba 19,174;
dopamine 5,909; serotonin 2,281; octopamine 216; NaN 601};
`flow` {intrinsic 118,501; afferent 19,265; efferent 1,489}.

### 2.2 philshiu repo check (negative result)

`philshiu/Drosophila_brain_model` `Completeness_783.csv` (3.2 MB,
downloaded on a Linux host) has **no cell-type columns at all**: 138,639
rows of just `{root_id, Completed: bool}`. It cannot supply finer
types. The finer types used here (`cell_type`, `hemibrain_type`,
`cell_class`, `side`) all come from the SLOP011/Springer tables above.

### 2.3 Fine-type searches (real hits only)

- **Descending neurons**: `cell_type` starting `DN` → 1,208 neurons
  (1,200 `super_class=descending`, 600 left / 600 right / 8 center);
  `hemibrain_type` starting `DN` → 167. Union ∩ descending = **1,297
  of 1,303** descending neurons (left 643, right 646, center 8). The
  6 remaining descending neurons are `oviDN*` egg-laying types
  (name contains `DN` but does not start with it) → they fall in the
  non-steering pool, by rule, not by omission.
- **Named steering DNs** `DNa01`/`DNa02`/`DNp09`: by `cell_type`
  {DNa01: 2, DNa02: 0, DNp09: 0}; by `hemibrain_type` {DNa01: 2,
  DNa02: 2, DNp09: 4}; **union = 10 neurons (5 left / 5 right),
  overlap between the two columns = 0**. So the fine names *do* exist
  in the annotations — no fallback to substrings was needed for the
  named subset (the builder still reports both columns separately).
  (The 4 `hemibrain_type == MDN` moonwalker neurons carry
  `cell_type == DNp50`, so they sit inside the DN pool — see the
  backward-channel note in §3.2.)
- **Optic lobe**: `super_class=optic` = 77,536 (left 39,060 / right
  38,476, all `flow=intrinsic`); retinal inputs
  `cell_class=visual` = 11,391 sensory afferents (left 5,865 / right
  5,450 / center 76), including photoreceptors `cell_type=R1-6`
  (8,452) and `R7`/`R8` (2,667). The literal strings "lamina/medulla/
  lobula" do not occur; optic-lobe subdivision is encoded instead in
  `cell_class` values such as `LA`, `ME>LO`, `LO>LOP` (counts in the
  prep dump; the coarse `super_class=optic` pool is what run 1 wires).
- **Olfactory**: projection neurons are `cell_class=ALPN` = **685**
  central neurons (left 341 / right 344; `cell_sub_class`
  uniglomerular 277 / multiglomerular 400 / NaN 8). Only 45 of them
  carry `PN` in `cell_type` (e.g. `VC3_adPN`) — the rest carry
  catalogue ids (`CB…`), so `cell_class` is the reliable field.
  Receptor stage: `cell_class=olfactory` = 2,281 ORNs (`hemibrain_type`
  `ORN_*`), reported in coverage but not wired (see §3.1).
- **DAN / mushroom body**: `cell_class=DAN` = **331** (left 166 /
  right 165; `top_nt=dopamine` 330/331; hemibrain types `PAM*` 304,
  `PPL*` 24, `PPM*` 16, `PAL*` 6 — overlapping sets). Kenyon cells
  `cell_class=Kenyon_Cell` = 5,177 (5,172 of them `top_nt=dopamine` —
  Kenyon cells are *not* DANs; grouping by `top_nt` alone would
  conflate them, which is why the DAN pool is defined by `cell_class`).
  `cell_class=MBON` = 96 (48/48), `MBIN` = 4.
- **Others**: central complex `cell_class=CX` = 2,869 (columnar /
  tangential / ring neurons — the closest real substrate for the
  arena's heading `sin`/`cos` channels); mechanosensory
  `cell_class=mechanosensory` = 2,648 (eye/head bristles, Johnston's
  organ `JO-*`, auditory — the touch pool); `super_class=motor` = 106
  (52 left / 54 right); `super_class=visual_projection` = 8,053
  (LC types etc., reported context only in run 1).

## 3. Wiring spec (`src/flybrain/anatomical.py`)

`build_anatomical_wiring(annotations, seed, max_per_channel,
max_per_motor, named_steering_only)` returns an `AnatomicalWiring`
with capped wiring maps **and** full uncapped pools + a coverage dict.
`flybrain.arena.build_wiring_maps(n, mode="anatomical", ...)` (the new
**default**) wraps it; `mode="random"` reproduces the original
first-139k partitions exactly (seeded samples from
sensory/optic/central `super_class` pools, 256/channel; descending+
motor pool split 5 ways). Missing annotation columns read as empty —
nothing is fabricated; empty groups are returned empty and counted 0.

### 3.1 Sensory channels (full-pool coverage → benchmark wiring size)

| Channel | Anatomical rule (real fields) | Full pool | Wired (cap 256) |
|---|---|---:|---:|
| `odor_0` | `cell_class=ALPN & side=left` | 341 | 256 |
| `odor_1` | `cell_class=ALPN & side=right` | 344 | 256 |
| `odor_2` | `cell_class=ALPN` (both sides) | 685 | 256 |
| `visual_looming` | `(super_class=optic \| cell_class=visual)`, both sides | 88,927 | 256 |
| `visual_motion_left` | same optic/visual union, `side=left` | 44,925 | 256 |
| `visual_motion_right` | same, `side=right` | 43,926 | 256 |
| `proprio_heading_sin` | `cell_class=CX` | 2,869 | 256 |
| `proprio_heading_cos` | `cell_class=CX` (same pool; arena encodes two components of one heading population) | 2,869 | 256 |
| `touch` | `cell_class=mechanosensory` | 2,648 | 256 |
| `goal_gradient` | `cell_class=MBON` (mushroom-body output — closest real value substrate) | 96 | **96** (pool exhausted) |

Caps are deterministic seeded subsamples *within* the anatomical pool
(stable per-channel seeding), so the anatomical constraint is the pool
restriction itself (side/type), at matched drive budget vs random.
Context pools reported but not wired: ORNs 2,281 (receptor stage;
wiring both ORN+ALPN would double-drive two stages of one pathway),
photoreceptors R1-6 8,452 / R7+R8 2,667 (already inside the visual
union), visual afferents left 5,865 / right 5,450 / all 11,391.

### 3.2 Motor channels

| Channel | Anatomical rule | Full pool | Wired (cap 282) |
|---|---|---:|---:|
| `turn_left` | `super_class=descending & side=left & (cell_type\|hemibrain_type startswith DN)` | 643 | 282 |
| `turn_right` | same, `side=right` | 646 | 282 |
| `forward` | `super_class=motor` ∪ (descending & not DN-named) | 106 + 6 = 112 | 112 |
| `backward` | **EMPTY — reported empty** | 0 | 0 |
| `stop` | **EMPTY — reported empty** | 0 | 0 |

Notes, all deliberate: (i) DN steering neurons drive **only** the turn
channels (unit-tested, §6) — ipsilateral convention (left DN → turn
left), documented as a convention since the annotation `side` column
does not encode turn direction. (ii) The 8 center-side DNs are in no
motor map. (iii) `backward`/`stop` are empty because **no annotation
column encodes movement direction or stopping**; wiring the 4 MDN
neurons to `backward` on literature grounds alone, or splitting the
106 motor neurons into invented forward/backward/stop subtypes, would
be fabrication. In the benchmark both arms share the identical
documented reflex (loom→stop, forward bias), so `stop` behaviour is
matched. (iv) `forward` overlaps nothing DN — the DN pool and the
forward pool are disjoint by construction.

### 3.3 Modulatory (not channels)

`dan_dopaminergic` = `cell_class=DAN` (**331**; gain vector 1+strength
on exactly these neurons via `dopamine_gain_vector`, strength 0.5 in
the benchmark — DANs appear in no sensory/motor map);
`mushroom_body_kenyon` = 5,177; `mushroom_body_output` = MBON 96
(also the `goal_gradient` pool — overlap documented);
`mushroom_body_input` = MBIN 4; `named_steering_dn` = union **10**
(left 5 / right 5; by column in §2.3). `named_steering_only=True`
restricts turn channels to those 10 (unit-tested; not used in run 1,
which uses DN* generally, 643/646).

## 4. Benchmark design (matched arms)

Script: `scripts/colab_anatomical_benchmark.py` (new; the legacy
benchmark in `colab_run_full.py` is untouched). Everything except the
wiring (and DAN gain, part of the anatomical bundle) is identical
across arms: weights `syn_count × 0.275 mV × (1−2·gaba) × 0.1` (0.1 =
multiplier piloted in the first-139k run), sensory gain 8 mV, LIF
engine reset **per episode** (improvement over run 1 of the first-139k
campaign, where connectome state carried over — episodes are now
independent), 10 engine steps per arena step, differential motor
readout + innate reflex copied verbatim from the first run, one
looming burst at arena step 120, engine seed 0.

Episodes: **20 per arm**, max 250 arena steps, from one matched spec
list (`episode_specs` in the metrics/frames metadata): start
(1, U[3,7]), heading U[−0.4,0.4], goal (9, U[2,8]) r=0.5, two obstacles
r=0.7 kept ≥1.8 from start/goal. Same spec drives both arms.

Budgets: sensory 256/channel both arms (anatomical `goal_gradient`
96 — MBON pool exhausted, the one budget mismatch, favouring random);
motor random = 1,409 pool split 5 ways (282/282/282/282/281) vs
anatomical caps 282 on turn L/R with forward 112, backward/stop 0
(size-normalised rates make per-channel cap the matched quantity).
Throughput: anatomical 361 steps/s, random 359 steps/s (45,180 and
50,000 engine steps; 125.0 s / 139.2 s wall for the episode loops).

## 5. Results

| Metric (20 eps/arm) | Anatomical | Random | Δ |
|---|---:|---:|---:|
| Goal attainment | **2/20 (0.10)** | 0/20 (0.00) | +0.10 (Fisher p≈0.49, n.s.) |
| Mean total reward / episode | **+5.19** | −4.05 | +9.24 (paired; anat better 18/20) |
| Mean final goal distance | **4.52** | 8.71 | −4.19 (paired; anat closer 18/20) |
| Median final goal distance | 4.58 | 9.27 | — |
| Mean abs heading error (rad) | **1.82** | 2.07 | −0.25 |
| Control smoothness (mean \|Δaction\|) | **0.032** | 0.150 | −0.118 |
| Obstacle collisions / episode | 0.45 (9 total) | **0.00** | +0.45 |
| Mean path length | 11.86 | 8.37 | +3.49 (anat actually traverses) |

Mann–Whitney (unpaired, for scale): reward U=388.5/400, final distance
U=17.5/400 in anatomical's favour — the reward/final-distance
separation is large; the binary goal count (2 vs 0) is not, and this
report does not claim significance for it. The 2 goal episodes (14, 17)
were reached in 9 arena steps each; in the same specs the random arm
ended 10.27 / 7.20 units away. Collisions are the anatomical arm's
honest cost: 9 hits across episodes 5, 6, 7, 10, 16, 19 (all while
crossing the obstacle band at x≈4–6.5), vs none for random, whose fly
typically ends pinned at a wall (final y = 0 or 10 in most episodes) —
avoidance by never arriving is not avoidance.

Interpretation (cautious): side-specific optic input + DN-only turn
readout gives the steering signal somewhere real to come from —
left/right visual pools are driven asymmetrically by `visual_motion_*`
and DN-left/right rates are no longer exchangeable random fifths — so
the fly's heading drifts toward the goal side and stays straighter
(smoother actions, longer useful paths, positive shaping). This is a
**bundle** effect (wiring + DAN gain + empty backward/stop changing
the differential-readout mean); run 1 does not isolate DAN's
contribution. n=20/arm, one seed family, one gain setting: directional
evidence, not a settled effect size. The full per-episode table is in
the metrics JSON (`arm_anatomical.episodes` / `arm_random.episodes`)
downloaded from the VM; headline numbers above are computed from it.

Transparency note: both 20-episode arms were run with a script whose
final summary-print line had a variable-name bug (`k` for `a`) that
raised *after* all metrics and frames were written; the bug is fixed
in the committed script and the fixed code path was smoke-verified
in-VM (1 episode/arm, RC 0, RESULT_JSON printed). Episode results are
unaffected (identical specs; smoke episode 0 reproduced).

## 6. Tests

New `tests/test_anatomical.py` (11 tests, synthetic annotation
fixture, no downloads): side separation of optic and turn pools; DN
steering (named DNa01/DNa02/DNp09 **and** generic DN*) present only in
turn channels, disjoint from forward/backward/stop; forward pool =
motor + non-DN descending only; DAN gain vector >1 on exactly the DAN
neurons and 1 elsewhere (Kenyon dopamine-`top_nt` neurons unmodulated);
empty `backward`/`stop` and empty-on-missing-column degradation
reported as 0, never fabricated; capped subsampling is a seeded subset
of the full pool and reproducible; arena integration defaults to
anatomical, `mode="random"` still selectable, anatomical without
annotations raises.

Run **on a Linux VPS** (`vps`, rsync of `src/`+`tests/`, astronomy venv):
full suite **37 passed** (pytest wall ≈5.3 s incl. interpreter/torch
import on that host; the anatomical tests themselves run in <0.01 s
each). Run **in the Colab VM**: 37 passed (RC 0) before the benchmark.

## 7. Artifacts & viewer notes

| File | Bytes | Contents |
|---|---:|---|
| `reports/sample-frames-anatomical.json` | 1,368,096 | Anatomical-arm frames (this run) |
| `reports/sample-frames.json` | 1,368,096 | **Replaced by the anatomical version** (byte-identical copy; the viewer loads this path) |
| `reports/sample-frames-random.json` | 1,357,458 | Backup copy of the previous (first-139k random-wiring) frames, preserved before overwrite |

Same contract as before: schema `flybrain.sample_frames_subsampled.v1`,
`FRAME_VERSION=1`, 38 frames × 5,000-neuron stratified subsample
(per-class counts identical to run 1: optic 2,734; central 1,163;
sensory 607; visual_projection 289; ascending 85; descending 47;
visual_centrifugal/motor/endocrine 25), hoisted `subsample`
(positions/colors/root_ids), per-frame intensities + arena state.
Verified after download: JSON parses; 38×5,000 intensities, range
0–1, no NaNs; all subsample arrays length 5,000; viewer checks
(`frames[].intensities` length, root-id regex) pass by construction.
Frames were captured during the anatomical arm every 250 engine steps
(global steps 250…9,500). **Viewer guidance:** `metadata.wiring_*`
carries this run's coverage; points are coloured by `super_class` as
before — anatomical pool membership (side/DN/DAN) is *not* encoded in
frame colours in run 1 (join on `root_ids` to `nodes.parquet` for
that). Total frames committed ≈4.08 MB (<25 MB), no connectome data
in git.

## 8. Teardown verification

Session `flybrain-anatomical` stopped from this VPS after downloading
both artifacts. Verified **twice**, identical both times:

```
Current balance: 189.09 compute units
Usage rate: 0.00/hr
Active assignments: 0
```
and `sessions` → "No active sessions found on server."
CU delta: **189.50 → 189.09 = 0.41 CU used** (displayed to 2 dp).

## 9. Limitations

1. **Caps, not full pools, were driven.** Benchmark wiring caps pools
   at 256/282 neurons/channel (matched to random). Full-pool coverage
   is reported, but the simulated drive is a seeded subsample within
   each anatomical pool — side/type correctness, not full-population
   drive. `goal_gradient` is under-budget (96 < 256) in the anatomical
   arm because MBON is genuinely small; this disfavours anatomical.
2. **Bundle treatment.** Anatomical arm = side/type wiring + DAN gain
   (0.5) + empty backward/stop motor subsets. The design does not
   isolate which ingredient drives the reward/final-distance deltas;
   a DAN-ablation arm is the obvious run-2 control.
3. **Ipsilateral turn convention.** Left DN → `turn_left` is a stated
   convention; `side` does not encode turn sign. Flipping the
   convention would mirror steering.
4. **No backward/stop neurons.** Honest emptiness (§3.2) means
   backward locomotion and neuronal stop are absent from the
   anatomical readout; the shared reflex covers stop-at-looming in
   both arms. Arena action semantics (forward−backward as a
   differential pair, so effective speed reaches 2× nominal when the
   two subsets anti-correlate) are inherited from the arena, unchanged.
5. **Heading channels share one pool.** `proprio_heading_sin/cos` both
   map to the CX pool (full pools identical; capped subsamples differ
   by per-channel seed). CX is the closest annotated substrate, not a
   dedicated proprioceptor label; mechanosensory chordotonal (JO)
   neurons are in the `touch` pool.
6. **Optic pool is coarse.** `super_class=optic` + retinal `visual`
   union, not lamina/medulla/lobula subdivision (those strings don't
   exist in the tables; `cell_class` ME/LA/LO codes exist and could
   refine run 2, as could LC/`visual_projection` looming types).
7. **Inherited first-run approximations** still apply: `(1−2·gaba)`
   weight signing, no synaptic delay, global gain 0.1 from the
   first-139k pilot (not re-piloted for anatomical drive), stylised
   8 mV sensory drive. See `reports/first-139k-run.md` §9.
8. **Statistics.** n=20/arm, one seed family, goal difference n.s.
   (p≈0.49). Reward/final-distance effects are large and paired
   (18/20 episodes), but should be replicated with more episodes and a
   DAN-ablation arm before being quoted as effect sizes.

## 10. Code changes in this run

- `src/flybrain/anatomical.py` (new) — annotation-driven wiring
  builder, coverage/pools/modulatory groups, DAN gain helper, lazy
  nodes-table loader.
- `src/flybrain/arena.py` — `build_wiring_maps` / `build_sensory_map` /
  `build_motor_map` with `mode="anatomical"` (default) and
  `mode="random"` (original partitions preserved); `WIRING_MODES`,
  `DEFAULT_WIRING_MODE`. Arena physics/reward untouched.
- `scripts/colab_anatomical_benchmark.py` (new) — matched-arm Colab
  benchmark + frames export (summary-print bug fixed post-run, §5).
- `tests/test_anatomical.py` (new) — 11 synthetic-fixture tests.
- `reports/` — this report + the three frames files (§7).

Not touched: `scripts/colab_run_full.py`, `connectome.py`, `export.py`,
`hooks.py`, `__init__.py` (import the new API as
`flybrain.arena.build_wiring_maps` / `flybrain.anatomical.*`), and the
sibling Track5 script.
