# Flybrain

Shared base platform for simulating the adult *Drosophila* FlyWire
connectome (139,255 neurons, FAFB v783) with a vectorized PyTorch
leaky integrate-and-fire (LIF) engine, a closed-loop virtual arena,
instrumentation hooks (spike recording, lesions, dopamine-like
modulation, adversarial injection, a latent bridge socket), and a
versioned frame-export contract for a 3D mech-interp viewer.

This repository is the **Shared Base only** (kickoff). The six research
tracks that build on it (neural twins, dual-loop hybrid mind,
continuous-stream SLM, lesion atlas, superposition SAE, bio
hijacking) live outside this repo and import these modules.

## Layout

```
src/flybrain/
  connectome.py   ConnectomeEngine (PyTorch sparse LIF / rate fallback),
                  synthetic connectome generator, lazy real-data loaders
  arena.py        VirtualArena (2D, 3D-ready), sensory/motor channel specs
  hooks.py        SpikeRecorder, lesion/silence masks, dopamine &
                  adversarial injection hooks, LatentBridge sockets
  export.py       Versioned frame export (FRAME_VERSION=1) for 3D viewers
scripts/
  colab_run_full.py  Runner skeleton for the full 139k connectome on T4/L4
tests/            Offline pytest suite (synthetic data only, <5s target)
docs/
  upstream.md     Upstream datasets/models checked at kickoff (exact
                  repos, versions, licences, access constraints)
```

## Quick start (offline, synthetic)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"          # CPU torch wheel is enough for tests
pytest                            # synthetic only, no downloads
```

```python
from flybrain.connectome import ConnectomeEngine, synthetic_connectome
from flybrain.arena import VirtualArena

data = synthetic_connectome(n_neurons=500, seed=0)
engine = ConnectomeEngine(data)
out = engine.run(steps=200)       # {"spikes": (200,500) bool, "voltages": ...}

arena = VirtualArena(seed=0)
obs, reward, done, info = arena.step(action=[0.0, 0.0, 1.0, 0.0, 0.0])
print(obs["sensory_input"].shape)  # (10,) named sensory channels
```

## Real FlyWire data (external, never committed)

The 139k connectome is **not** in this git repo. Point the loader at an
external snapshot (see `docs/upstream.md` for exact sources):

```bash
export FLYBRAIN_CONNECTOME_PATH=/path/to/flywire-v783/   # or pass path=
```

Supported external layouts in `flybrain.connectome.load_connectome`:

1. A `.npz` file with `pre, post, weights, positions, cell_types, neuron_ids`.
2. A directory with `connections.parquet` + `nodes.parquet`
   (Hugging Face `SLOP011/flywire-fafb-connectome`, FAFB v783).
3. A directory with `Connectivity_783.parquet` + `Completeness_783.csv`
   (`philshiu/Drosophila_brain_model`, MIT).

Layouts 2–3 need the optional `.[real-data]` extra (pandas/pyarrow).
Missing data raises a clear `FileNotFoundError` — tests never download.

Full-scale (139k) runs are Colab T4/L4 work via
`scripts/colab_run_full.py`; they were **not** executed for this kickoff.

## Licence

Code in this repo: MIT (see `pyproject.toml`). Upstream datasets keep
their own licences — see `docs/upstream.md`.
