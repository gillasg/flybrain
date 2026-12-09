# Flybrain — Shared Base Platform

## Overview

Flybrain is the shared base for simulating the FlyWire adult
*Drosophila* connectome (139,255 neurons, FAFB v783): a vectorized
PyTorch LIF engine over sparse signed connectivity, a closed-loop
virtual arena wired to named sensory/motor channels, instrumentation
hooks (spike recording, lesions, dopamine/adversarial injection,
latent-bridge sockets), and a versioned frame-export contract for the
3D mech-interp viewer. Six research tracks build on this base; they
are separate efforts and must not be merged into this repo's core.

## Layout

- `src/flybrain/connectome.py` — `ConnectomeEngine` (LIF + rate
  fallback), `synthetic_connectome`, lazy `load_connectome`.
- `src/flybrain/arena.py` — `VirtualArena`, sensory/motor specs.
- `src/flybrain/hooks.py` — `SpikeRecorder`, lesion masks, dopamine /
  adversarial hooks, `LatentBridge` client/server (TCP or unix socket).
- `src/flybrain/export.py` — `export_frame` / `pack_frame` /
  `unpack_frame`, `FRAME_VERSION`, `FRAME_SCHEMA`.
- `scripts/colab_run_full.py` — full-139k Colab runner skeleton (T4/L4).
- `tests/` — offline pytest suite (synthetic data only).
- `docs/upstream.md` — upstream sources checked at kickoff; update it
  (do not silently swap data sources) when provenance changes.

## Commands

```bash
pip install -e ".[test]"     # CPU torch suffices for the test suite
pytest                       # offline, synthetic, target <5s
python scripts/colab_run_full.py --help
```

## Rules

1. **No connectome data in git.** The 139,255-neuron dataset stays
   external (paths/URLs/env var `FLYBRAIN_CONNECTOME_PATH`). `.gitignore`
   blocks parquet/feather/npz/npy artefacts — keep it that way.
2. **No live downloads in tests.** Tests use `synthetic_connectome`
   and loopback sockets on ephemeral ports only.
3. **Light import.** Importing `flybrain` must not load real data or
   require pandas/pyarrow; those are lazy imports behind the
   `.[real-data]` extra.
4. **Version the frame contract.** Any change to exported frame fields
   bumps `FRAME_VERSION` in `export.py` and updates `FRAME_SCHEMA`.
5. **Heavy runs off the dev VM.** Full 139k simulation runs on
   Colab T4/L4 via `scripts/colab_run_full.py`, not on small always-on
   VMs. Run the pytest suite on a normal dev machine or CI.
6. **No AI attribution** in commits, code, or docs.
