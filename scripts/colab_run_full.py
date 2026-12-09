#!/usr/bin/env python3
"""Full 139k FlyWire run skeleton for Colab T4/L4 (not run in kickoff).

Usage (on Colab, after downloading a v783 snapshot — see docs/upstream.md):

    export FLYBRAIN_CONNECTOME_PATH=/content/flywire-v783
    python scripts/colab_run_full.py --steps 10000 --device cuda

Design for 139,255 neurons / ~50M synapses: the engine holds one
coalesced sparse matrix (post x pre) and each step is a single
``torch.sparse.mm`` (spikes -> synaptic current), which is chunked
internally by cuSPARSE and fits comfortably on a T4/L4 at 100+ Hz
with dt=1 ms. This runner executes in step-chunks, printing progress
and mean firing rate, so a Colab session can be monitored and stopped
without losing the spike history (optionally recorded via hooks).

NOT executed during the Shared Base kickoff (synthetic tests only);
the T4/L4 timing claim is inherited from the strategy doc and must be
re-measured on first real run.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from flybrain.connectome import ConnectomeEngine, load_connectome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectome-path", default=None,
                        help="External v783 snapshot path (or $FLYBRAIN_CONNECTOME_PATH)")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--chunk-steps", type=int, default=1_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=["lif", "rate"], default="lif")
    parser.add_argument("--out", default=None, help="Optional .npz spike output path")
    args = parser.parse_args()

    data = load_connectome(args.connectome_path)
    print(f"loaded {data.n_neurons} neurons, {data.n_synapses} synapses")
    engine = ConnectomeEngine(data, device=args.device, mode=args.mode)

    all_spikes = []
    t0 = time.time()
    done = 0
    while done < args.steps:
        chunk = min(args.chunk_steps, args.steps - done)
        out = engine.run(chunk)
        all_spikes.append(out["spikes"])
        done += chunk
        elapsed = time.time() - t0
        print(
            f"step {done}/{args.steps}  {done / elapsed:.1f} steps/s  "
            f"mean rate {float(out['firing_rates_hz'].mean()):.2f} Hz"
        )
    if args.out:
        import numpy as np

        np.savez_compressed(
            Path(args.out),
            spikes=np.concatenate(all_spikes, axis=0),
            positions=data.positions,
            cell_types=data.cell_types,
        )
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
