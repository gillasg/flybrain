# Flybrain Track 5 — ground-truth superposition: TopK SAE on 139k FlyWire activity

Date: 2026-12-10 · GPU: Colab **NVIDIA L4** (24 GB) · Account:
`YOUR_COLAB_ACCOUNT` (via MacBook) · Session: `flybrain-track5` (terminated, verified below)

Headline results (details and caveats in §7–§10):

- **Dataset:** 21,473 population spike-rate vectors (20 ms windows, 5 ms
  stride) × **139,255 neurons, float16**, from 109 stimulus episodes
  (114,450 LIF steps at 354 steps/s) on the real FAFB v783 connectome.
  Train 16,154 rows / held-out-episode val 5,319 rows.
- **SAE:** tied-weight TopK SAE, **hidden 3,584 features, k = 256**,
  AdamW, 20 epochs (1,280 steps). Hidden size is memory-forced (see §6):
  8,192 and 7,168 features both OOM-estimated on the 24 GB L4.
- **(a) Cell-type recovery:** neuron→top-feature clusters vs truth —
  `super_class` (9 classes, 100% coverage): **NMI 0.117, ARI 0.052**;
  `cell_type` (5,374 classes used, 79.8% coverage): NMI 0.183, ARI 0.008;
  `hemibrain_type` (3,545 classes, 21.4%): NMI 0.241, ARI 0.037.
- **(b) Monosemanticity** (= per-feature max label purity over engaged
  neurons, 126 assignment-live features): **mean 0.761, median 0.737**
  (largest-class baseline 0.469); 38% of live features ≥ 0.8 pure.
- **(c) Reconstruction (held-out episodes):** at trained k = 256,
  **MSE 226.9 Hz² (RMSE 15.1 Hz), R² = 0.814** vs val mean
  (mean-only baseline MSE 1,222.5 Hz²). Thresholding sweep with no
  retrain: k = 128 → R² 0.815, k = 512 → R² 0.785 (non-monotonic —
  explained in §7c).
- **Artifact:** `reports/sae-features.json` (5,782,808 bytes < 10 MB),
  validated in-VM and locally; joins the sample-frames subsample
  5,000/5,000 on `root_id`.

## 1. Account / GPU choice

Checked first, both accounts, before launching anything:

| Account | Balance at check | Active assignments | Sessions | Verdict |
|---|---|---|---|---|
| `YOUR_COLAB_ACCOUNT` (this VPS) | 189.50 CU | **1** | `flybrain-anatomical` L4 (other work) | busy — not touched |
| `YOUR_COLAB_ACCOUNT` (via `ssh user@macbook`) | 397.23 CU | **0** | none | **chosen — idle L4** |

So this run used `YOUR_COLAB_ACCOUNT` L4 (`colab new -s flybrain-track5 --gpu L4`).
All steps ran in that one session (smoke → collect → train → analyze;
kernel restarts between phases for OOM recovery, same VM/session).
In-VM software:
Python 3.13, torch 2.14.1+cu130, L4 reported 23.7 GB total memory.

## 2. Data provenance (all downloaded inside the Colab VM)

| File | Source | Size (bytes) | SHA-256 |
|---|---|---|---|
| `connections.parquet` | HF `SLOP011/flywire-fafb-connectome` (CC-BY-4.0) | 473,692,168 | `2b9993bc1c8cac8e99431defafc4c2c890a00d02425621bfe416afd80ea4e15f` |
| `nodes.parquet` | same HF dataset | 2,900,707 | `415990519cf2d0e0f86e51e7458441416fed5f6dc7c7d6bc9f90fdf6d536a947` |
| `meta.json` | same HF dataset | 1,811 | `78546b3d5d4ba3f31359a9e8bff6b5aec32906c8be8ae019f07c3f5291ddf044` |
| `labels.tsv` | Springer MOESM5 TSV, DOI 10.1038/s41586-024-07686-5 | 27,015,208 | `30be6c73975a70c56d930e27911f36455d3886e15abf383b78edd2a5d679e0b6` |

All four hashes and sizes are **byte-identical to the first 139k run**
(`reports/first-139k-run.md` §2). No auth was needed. Hashing took 1.4 s.
15,091,983 directed connection pairs; weights signed exactly as the
first run: `syn_count × 0.275 mV × (1 − 2·gaba_prob) × 0.1` (the 0.1
global multiplier is the first run's pilot choice for this engine/data/
gain, reused unchanged — no re-pilot).

## 3. Cell-type annotations actually present (inspected in-VM)

`nodes.parquet` (139,255 rows) columns, verified in-VM:
`root_id, flow, super_class, cell_class, cell_sub_class, cell_type,
hemibrain_type, ito_lee_hemilineage, hartenstein_hemilineage, top_nt,
top_nt_conf, side, nerve, vfb_id, fbbt_id` (no xyz, as before).

Springer `labels.tsv` (139,255 rows, 100% root_id match) carries 27
columns including `super_class, cell_class, cell_sub_class, cell_type,
hemibrain_type` — the same label fields as nodes, plus pos/soma xyz
(not used here). Merge rule: nodes value primary, missing values filled
from Springer (filled: cell_sub_class 49 neurons; super_class /
cell_type / hemibrain_type 0 — nodes coverage already matched Springer).

Coverage of the merged labels (valid = non-empty and not
`nan/none/null/unknown`):

| Taxonomy | Coverage | Distinct valid labels |
|---|---:|---:|
| `super_class` (primary) | **100.00%** | 9 |
| `cell_type` | 79.77% | 5,634 |
| `hemibrain_type` | 21.37% | 3,553 |
| `cell_class` | 77.13% | 47 |
| `cell_sub_class` | 14.49% | 69 |

`super_class` (9 classes) is the headline taxonomy because it is the
only complete one; `cell_type` / `hemibrain_type` are reported on their
covered subsets (§7a). Note `cell_type` is singleton-heavy: 5,634
labels for 111k covered neurons.

## 4. Simulator and stimulus battery

Engine: unchanged `ConnectomeEngine` LIF (dt 1 ms, tau_m 20 ms,
tau_syn 5 ms, rest/reset −52 mV, threshold −45 mV, refractory 2.2 ms),
one sparse matmul/step, 8 mV sensory / motor gain (first-run values).

Channel maps are **resampled every episode** (seeded): 256 neurons per
sensory channel drawn from `super_class` pools (odors/touch ← sensory,
visual ← optic, proprio/goal ← central); the 5 motor channels are a
seeded random 5-way split of the descending+motor pool (1,409 neurons).
Per-episode gain jitter ×U[0.85, 1.15]. This matches the first run's
random-pool scheme (pre-anatomical wiring; deliberately not the sibling
track's anatomical maps, so Track 5 is comparable to the benchmark).

Battery: **28 conditions × 4 seeds = 109 episodes** (spontaneous_zero ×1):
spontaneous (zero + sparse-background), odors (const ×3, mix, ramp-up,
ramp-down), looming (const, 100-step pulses), visual motion L/R
(const ×2, gradient), goal gradient (const, ramp), proprio headings
(0°/90°/180°/270°), touch, direct motor-subset commands (forward,
turn L/R, backward, stop), and 3 combos (odor+looming, goal+motion,
all-channels). Each episode: engine reset, 50-step transient discarded,
1,050 steps recorded; stimulus values updated every 5 steps.

**Known flaw, disclosed here and in §10:** `proprio_heading_180`
(cos = −1) and `proprio_heading_270` (sin = −1) episodes, plus
`spontaneous_zero`, are completely silent (mean active fraction 0.000):
negative-only drive into a noiseless LIF network at rest never ignites
a spike. That is 9 episodes = **1,773 all-zero rows (8.3% of the
dataset; 394 of them in val)**. They were kept (documented) rather than
silently regenerated; see Limitations.

## 5. Dataset

- **N = 21,473 samples × 139,255 dims, float16**, unit = spike rate (Hz)
  in a 20 ms sliding window (stride 5 ms, so neighbouring rows overlap
  75% — batches are shuffled in training, but rows are not independent).
- Split is **episode-level**: the last seed of every 4-seed condition is
  val (27 episodes, 5,319 rows); train = 16,154 rows. No window of a val
  episode appears in train.
- Sizes in-VM (not committed; `*.npy/*.npz` are gitignored):
  `rates.npy` 5,980,445,358 bytes (training memmap), `dataset.npz`
  5,980,553,485 bytes (same data archived as float16 npz, written in 17 s).
- Simulation: 114,450 steps in 323 s (**354 steps/s**), mean active
  fraction 0.069 overall (most conditions 0.075–0.077). Train-mean rate
  > 0 for **91,819 neurons (65.9%)** — these are the "engaged" neurons
  used for purity/clustering below (cf. 51.2% ever-active in the single
  first-run arena trajectory).

## 6. TopK SAE training

Model: `h = TopK_k((x − b_pre) @ W + b_enc)` (k largest pre-activations
kept, ReLU, rest zeroed), `recon = h @ Wᵀ + b_pre`, with **tied**
encoder/decoder weights (`b_pre` = train mean, frozen). Loss = MSE.
AdamW (lr 1e-3 → cosine to 1e-4, β = 0.9/0.999, wd 0), batch 256,
grad-clip 10, decoder columns renormalised to unit norm each step,
dictionary initialised from 3,584 randomly sampled centred train rows.

**Why tied, and why hidden = 3,584 (not 4× = 557,020):** a separate
decoder at 4× would be 139,255 × 557,020 ≈ 77.6B parameters (~310 GB
fp32) — impossible on any single GPU. Even 1× separate (19.4B params,
~78 GB fp32 for the weight alone) exceeds the L4's 24 GB once gradient
and Adam state are counted. The run started from the requested 8,192
features (1.14B params) **OOM-ed at the first Adam step** (PyTorch
reported a 4.25 GiB allocation failing with ~17.8 GiB already in use —
activations/backward temporaries on top of the 18 B/param estimate).
A budget rule (18 bytes/param for param+grad+Adam+bf16-cast copy +
2.5 GB reserve, ≤ 88% VRAM) then chose 7,168, which also OOM-ed.
The script's retry (outside the `except` block, so the dead model's
traceback cannot pin its tensors) halved to **3,584 features**
(499,041,920 params) and trained cleanly. Checkpoint (in-VM only):
1,997,603,488 bytes. Dead features (never active on any of the 21,473
rows): **2 / 3,584**.

Training curve (val-probe = first 1,024 val rows, MSE Hz²):

| Epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 6,457,155 | 28,534 | 6,481 | 4,488 | 3,986 | 3,196 | 2,540 | 1,996 | 1,647 | 1,275 |
| Val-probe | 28,417 | 2,597 | 2,680 | 2,176 | 1,808 | 2,005 | 717 | 1,178 | 526 | 603 |

| Epoch | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 900 | 671 | 503 | 377 | 284 | 226 | 199 | 164 | 151 | 146 |
| Val-probe | 457 | 379 | 347 | 354 | 316 | 315 | 292 | 286 | 280 | 279 |

Epoch 0's average is inflated by the first steps (data-sample init at
lr 1e-3 overshoots before settling; epoch 1 onward is monotone-ish).
Final gap train 146 vs val-probe 279 Hz² is the episode-generalisation
gap (val uses unseen channel-map draws), not window leakage.

## 7. Results

Neuron→feature assignment used throughout: feature
`j*(i) = argmax_j mean_act_j · W_dec[j, i]` (largest mean contribution);
`top_loading = W_dec[j*, i]` (signed). **Only 126 of 3,584 features are
the top feature of ≥1 engaged neuron** (127 including non-engaged);
the other ~3,456 features do fire under TopK (only 2 never fire) but are
never any neuron's strongest contributor — mean activations are extremely
skewed (median 1.5 Hz, max 3,437 Hz), so hub features win the argmax.
Purity/monosemanticity below are therefore over those **126
assignment-live features** (median 64 engaged neurons/feature, max 19,896).

### (a) Cell-type recovery

Clusters = `j*(i)` over engaged, label-covered neurons. NMI =
2·MI/(H_truth + H_pred); ARI standard.

| Taxonomy | Coverage | Classes used | N neurons | NMI | ARI |
|---|---:|---:|---:|---:|---:|
| super_class | 100% | 9 | 91,819 | **0.117** | **0.052** |
| cell_type | 79.8% | 5,374 | 67,885 | 0.183 | 0.008 |
| hemibrain_type | 21.4% | 3,545 | 26,858 | 0.241 | 0.037 |

Reading: recovery above chance exists but is weak as *clustering*.
NMI for the fine taxonomies is inflated by their thousands of classes
(most `cell_type` labels are singletons, so ARI ≈ 0.008 is the honest
floor-level number there). For `super_class`, the split/merge anatomy:

Split (per true class over features; engaged neurons):

| Class | N | % engaged | Features present | Effective features exp(H) | Top-feature share | Features dominant |
|---|---:|---:|---:|---:|---:|---:|
| optic | 43,044 | 46.9% | 119 | 30.5 | 0.129 | 108 |
| central | 31,682 | 34.5% | 80 | 6.7 | 0.373 | 5 |
| sensory | 8,495 | 9.3% | 87 | 29.6 | 0.074 | 6 |
| visual_projection | 5,801 | 6.3% | 84 | 15.2 | 0.343 | 1 |
| ascending | 808 | 0.9% | 66 | 23.1 | 0.189 | 0 |
| descending | 1,301 | 1.4% | 49 | 7.9 | 0.504 | 6 |
| visual_centrifugal | 511 | 0.6% | 37 | 11.1 | 0.274 | 0 |
| motor | 106 | 0.1% | 8 | 1.7 | 0.887 | 0 |
| endocrine | 71 | 0.1% | 16 | 6.7 | 0.394 | 0 |

Merge (per live feature): mean 1.71 major classes (≥10% share);
61.1% of live features mix ≥2 major classes, 38.9% are single-class,
max 3. Largest-class baseline = 0.469 (optic). So features are largely
**shared hubs split across classes** (optic split over an effective
~30 features) rather than one-feature-per-type monosemantic units —
the classic superposition picture, but here driven by the
contribution-argmax assignment collapsing onto hub features (§10).

### (b) Monosemanticity index

Definition: for live feature j, `M_j = max_c p_jc` (max label purity
over its engaged assigned neurons, unweighted; loading-weighted variant
in the artifact, mean 0.770 / median 0.745 — near-identical). Companion
`1 − H(p_j)/log C`. Distribution over the 126 live features
(`super_class`):

| Mean | Median | p10 | p25 | p75 | p90 | ≥0.8 | ≥0.9 | =1.0 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.761 | 0.737 | 0.564 | 0.655 | 0.879 | 1.000 | 38.1% | 23.8% | 18.3% |

Entropy variant: mean 0.698, median 0.653. For reference, `cell_type`
purity mean 0.244 / median 0.111 (8.7% of live features at exactly 1.0,
mostly tiny assignments) and `hemibrain_type` mean 0.358 / median 0.151
(23.0% at 1.0). The 0.761 mean must be read against the 0.469
largest-class baseline and the small live-feature count: a random
assignment of engaged neurons to 126 optic-heavy features would already
score ~0.47 + fluctuation.

### (c) Reconstruction fidelity vs sparsity (held-out episodes)

Method: one frozen encoder pass per val batch; for each k′ the top-k′
pre-activations are kept (ReLU) and decoded — **thresholding re-eval,
no retraining**. R² vs val mean (global, all val elements:
5,319 × 139,255); baseline = pre-bias (train-mean) predictor.

| k′ | MSE (Hz²) | RMSE (Hz) | R² vs val mean | R² vs mean-predictor |
|---:|---:|---:|---:|---:|
| 128 (= k/2) | 225.5 | 15.02 | 0.815 | 0.816 |
| **256 (trained)** | **226.9** | **15.06** | **0.814** | **0.814** |
| 512 (= 2k) | 261.6 | 16.17 | 0.785 | 0.786 |
| 0 (baseline) | 1,222.5 | 34.96 | −0.005 | 0 (by def.) |

Non-monotonicity is real for this tied, renormalised model: it was
trained so that exactly the top-256 features cooperate; forcing 512
active adds features whose decoder directions were never trained to
co-fire (their contributions add error), and 128 loses almost nothing
because reconstruction is dominated by the pre-bias + a few hubs. A
per-k retrain would be needed for a true sparsity frontier (§10).

## 8. Artifact: `reports/sae-features.json`

- Size **5,782,808 bytes** (< 10 MB cap), schema
  `flybrain.track5_sae_features.v1`.
- Aligned per-neuron arrays (dense index order = HF `nodes.parquet`
  row order): `root_ids` (exact integer digits), `top_feature`
  (0–3583), `top_loading` (signed decoder loading, 4 dp),
  `top_contribution` (mean_act × loading, 4 dp).
- `features`: 3,584 entries with `dominant_super_class`,
  `dominant_cell_type`, `purity_super_class`,
  `weighted_purity_super_class`, `entropy_norm_super_class`,
  `monosemanticity`, `mean_activation`, `assigned_engaged`,
  `assigned_all`, `dead`.
- Validation: in-VM check passed all 8 checks (schema prefix, array
  lengths = 139,255, features = 3,584, ids in range, loadings finite,
  required feature fields) — the same style of checks as
  `web/js/data.js::loadFlybrain`, adapted to this companion artifact
  (it has no frames/intensities and is not loaded by the current viewer
  page). Local re-validation after download: identical pass;
  `root_ids` regex the web loader uses finds all 139,255 ids; join
  against `sample-frames.json` subsample succeeds **5,000/5,000**.

## 9. Viewer usage

Load `sae-features.json` once; join to the sample-frames points on
`root_id` (or dense index). Colour each point by its feature's
`dominant_super_class` (or by `monosemanticity` as a confidence-by-colour
channel: desaturate low-purity neurons). `top_feature`/`top_loading`
give the per-neuron knob; `features[].mean_activation` the per-feature
knob. Remember only 126 features are any engaged neuron's top feature —
colouring by top feature will show large single-colour regions; that is
the finding, not a rendering bug (§7). No viewer code was changed in this
track; the current page still loads `sample-frames.json` only.

## 10. Teardown verification

Session `flybrain-track5` stopped from the MacBook after downloading
both artifacts. Verified twice, identical both times:

```
Current balance: 394.97 compute units
Usage rate: 0.00/hr
Active assignments: 0
```

and `sessions` → "No active sessions found on server." CU delta on
`YOUR_COLAB_ACCOUNT`: **397.23 → 394.97 = 2.26 CU** for the whole track (one L4
session incl. kernel restarts and analyze reruns after the OOMs and a
top-loading gather bug — the fix is in the committed script).
`YOUR_COLAB_ACCOUNT` was never launched by this track (busy with other work
throughout; read-only checks only).

## 11. Limitations

1. **Tied weights.** Encoder = decoderᵀ by memory necessity (§6). This
   couples feature detection and drive directions and likely contributes
   to hub collapse; an untied SAE at this input width needs a ≥80 GB card.
2. **Hidden size 3,584 is 0.026× expansion**, not 4×. 8,192/7,168 OOM-ed
   empirically (Adam state + bf16 cast + backward temporaries exceed the
   18 B/param estimate). Feature-count-dependent metrics (purity over
   live features) would shift at larger hidden sizes.
3. **Assignment collapse.** Only 126/3,584 features are top for any
   engaged neuron under mean-contribution argmax. Purity/NMI/ARI thus
   describe 126 hub clusters, not the full dictionary; §7 numbers must
   not be read as "3,584 monosemantic features found". (Only 2 features
   never fire at all.)
4. **Silent episodes.** 9/109 episodes (headings 180°/270° negative-only
   drive + spontaneous zero) produced all-zero rows: 1,773 rows (8.3%),
   including 394 val rows. They inflate neither purity nor (much)
   reconstruction ranking across k, but they waste battery budget and
   slightly depress val R² (model must predict ~mean for zero rows).
   A rerun should baseline-shift sin/cos drive to [0, 2] or add a small
   positive background to every episode.
5. **Deterministic, noiseless LIF from rest.** No voltage noise, no
   Poisson drive; stimulus identity is partly confounded with the fixed
   recurrent dynamics from reset. Same caveat family as the first run.
6. **Random, non-anatomical channel pools** (256 seeded neurons/channel
   from super_class pools, resampled per episode) — matched to the first
   run, not the sibling anatomical wiring. Cell-type recovery therefore
   partly measures pool identity (optic↔visual, sensory↔odor), which is
   the point of the ground-truth test but bounds biological claims.
7. **Weight signing** `(1 − 2·gaba)` and global gain 0.1 are inherited
   approximations from the first run (see its §9) — saturated
   subpopulations (train-mean max 228 Hz) dominate MSE/R².
8. **Overlapping windows** (20 ms window / 5 ms stride): rows are
   autocorrelated; the episode-level split prevents train/val leakage,
   but effective sample size < 21,473.
9. **k-sweep is thresholding re-eval, not retraining** (§7c) — hence the
   non-monotonic frontier. Retrained per-k models are future work.
10. **Fine taxonomies are singleton-heavy** (`cell_type` 5,634 labels):
    ARI ≈ 0 there is partly a taxonomy property (most classes have
    1–2 neurons), not only an SAE property.
11. **Export rounding:** loadings/contributions rounded to 4 dp in JSON
    (smallest loadings round to 0.0); full-precision weights stayed
    in-VM (checkpoint not committed, per repo data rules).

## 12. Reproduce (one L4 session)

```bash
colab-acct YOUR_COLAB_ACCOUNT new -s flybrain-track5 --gpu L4
# upload scripts/track5_sae_colab.py + src/flybrain/{__init__,arena,connectome,export,hooks}.py to /content/flybrain/...
PYTHONPATH=/content/flybrain/src python scripts/track5_sae_colab.py --phase smoke
PYTHONPATH=/content/flybrain/src python scripts/track5_sae_colab.py --phase collect
PYTHONPATH=/content/flybrain/src python scripts/track5_sae_colab.py --phase train
PYTHONPATH=/content/flybrain/src python scripts/track5_sae_colab.py --phase analyze
# download /content/track5/sae-features.json -> reports/sae-features.json, then stop + verify assignments-0 twice
```

Code: `scripts/track5_sae_colab.py` only — no `src/` changes (arena.py
untouched; sibling-owned). In-VM smoke asserts (CUDA device, SAE toy
shapes/top-k/gradients, NMI/ARI identities, dataset shape when present)
pass before collect; the script's phases are independently rerunnable
in the same session from the on-disk memmap/checkpoint.
