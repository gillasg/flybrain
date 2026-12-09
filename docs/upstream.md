# Upstream sources (checked at kickoff, 2026-12-09)

Exact repos/datasets/versions/licences found by read-only checks
(GitHub API, Hugging Face API, raw file reads). **None of this data is
vendored into this git repo** — loaders reference external paths/URLs
and tests run synthetic-first. Re-verify before any full-scale run.

## 1. `philshiu/Drosophila_brain_model` (GitHub, MIT)

- URL: https://github.com/philshiu/Drosophila_brain_model
- Licence: MIT (repo `LICENSE`). Not archived; active (`main`).
- What it is: Brian 2 LIF model of the whole adult *Drosophila* brain
  accompanying Schlegel et al.-era FlyWire work
  ([bioRxiv 2023.05.02.539144](https://www.biorxiv.org/content/10.1101/2023.05.02.539144v1)).
  `model.py` implements optogenetic-style activation (Poisson spiking)
  and silencing (zeroing synapses to/from a neuron set) — the same
  manipulation pattern our `hooks.py` mirrors in vectorized PyTorch.
- Data files in-repo (not downloaded here):
  - `Connectivity_783.parquet` (~100 MB, git) — FlyWire v783 connectivity.
  - `Completeness_783.csv` (~3.3 MB) — complete v783 neuron list.
  - Also v630 files (`2023_03_23_*`); README says default config is v630,
    switch `path_comp`/`path_con` to the 783 files for v783.
- Engine note: upstream uses Brian 2 (CPU-spin-up heavy, Colab-slow per
  its README). Flybrain deliberately re-implements the LIF equations in
  vectorized PyTorch sparse ops instead of depending on Brian 2.
- No Hugging Face mirror found under `philshiu/` (HF model API returns
  auth error / not public); treat GitHub as the canonical source.

## 2. FlyWire FAFB v783 — primary connectome (139,255 neurons)

- Completeness: **139,255 proofread neurons** in FAFB v783.
- Official project: https://flywire.ai/ (Codex viewer). No single
  `flywire/flywire-data` GitHub repo exists (404 on check).
- Zenodo record 10676866 — "FlyWire Whole-brain Connectome
  Connectivity Data", DOI 10.5281/zenodo.10676866, public, no auth:
  - `proofread_connections_783.feather` (852 MB)
  - `flywire_synapses_783.feather` (9.49 GB — raw synapses, avoid)
  - `proofread_root_ids_783.npy`, per-neuron neuropil counts.
  - URL pattern: `https://zenodo.org/records/10676866/files/<name>?download=1`

## 3. Hugging Face repackaging (convenient, GNN-ready)

- Dataset: https://huggingface.co/datasets/SLOP011/flywire-fafb-connectome
  (`gated: false`, `private: false`, licence **CC-BY-4.0**, ~550 downloads
  at check time).
- Contents: `connections.parquet` (474 MB; 15,091,983 unique directed
  pairs at ≥1 synapse: pre, post, syn_count) + `nodes.parquet` +
  `meta.json`. `meta.json` records `dataset_version: FAFB_v783`,
  139,255 nodes, 79 neuropils, and the two no-auth sources above
  (Zenodo connectivity + Springer supplementary labels TSV,
  DOI 10.1038/s41586-024-07686-5).
- Node labels include a 9-class `super_class` (optic 77,536; central
  32,388; sensory 16,903; visual_projection 8,053; ascending 2,362;
  descending 1,303; visual_centrifugal 524; motor 106; endocrine 80) —
  useful as cell-type annotations for lesions/hooks.
- Caveat: this is a third-party repackaging. For published results,
  prefer the Zenodo/Springer primaries; use the HF snapshot for
  convenience and cite CC-BY-4.0.

## 4. Coordinates & cell types

- 3D neuron coordinates and root IDs ship with the FlyWire data
  releases (Zenodo `proofread_root_ids_783.npy` indexes the Codex /
  annotation tables; soma coordinates come from the FlyWire annotation
  release linked from flywire.ai). Our loader expects a
  `positions` (n,3) array in whatever external layout is supplied; it
  does not fabricate coordinates for real data.
- Cell-type / super_class labels: Springer supplementary TSV
  (above) or the HF `nodes.parquet` `super_class` column.
- **Correction (2026-12-09, first real run prep):** HF `nodes.parquet`
  columns are `root_id, flow, super_class, cell_class, cell_sub_class,
  cell_type, hemibrain_type, ito_lee_hemilineage,
  hartenstein_hemilineage, top_nt, top_nt_conf, side, nerve, vfb_id,
  fbbt_id` — **no xyz**. Real coordinates come from the Springer
  supplementary labels TSV (MOESM5, DOI 10.1038/s41586-024-07686-5,
  same file HF cites as its labels source), which carries
  `pos_x/pos_y/pos_z` and `soma_x/soma_y/soma_z` keyed by `root_id`.
  `load_connectome` merges a `labels.tsv` copy placed next to the HF
  snapshot (pos preferred, soma fallback); without it positions are
  zeros with a warning. HF `connections.parquet` also carries
  per-edge neurotransmitter probabilities (`gaba, ach, glut, oct,
  ser, da`); the benchmark signs weights as
  `syn_count * 0.275 mV * (1 - 2*gaba_prob)` (0.275 mV/synapse from
  philshiu's Brian 2 model).

## Access summary

| Source | Auth/gating | Licence | Size class |
|---|---|---|---|
| philshiu GitHub (MIT code + v783 parquet/csv) | none | MIT | ~104 MB |
| Zenodo 10676866 (v783 feather) | none | FlyWire release terms (check record) | 852 MB–9.5 GB |
| HF `SLOP011/flywire-fafb-connectome` | none (not gated) | CC-BY-4.0 | ~477 MB |

All three were reachable read-only at kickoff; nothing was gated.
Because downloads are large, this repo stays synthetic-first and the
full 139k load/run path is exercised only on Colab (`scripts/colab_run_full.py`).
