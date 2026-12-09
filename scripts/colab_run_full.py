#!/usr/bin/env python3
"""Full 139k FlyWire run for Colab T4/L4.

Legacy mode (default) keeps the original skeleton behaviour:

    export FLYBRAIN_CONNECTOME_PATH=/content/flywire-v783
    python scripts/colab_run_full.py --steps 10000 --device cuda

Benchmark mode (``--benchmark``, first real 139,255-neuron run) loads an
HF ``SLOP011/flywire-fafb-connectome`` snapshot (connections.parquet +
nodes.parquet) plus a Springer MOESM5 labels TSV (real pos/soma xyz —
HF nodes.parquet has no xyz columns) placed in the same directory as
``labels.tsv``. It then:

* maps root_ids to dense indices, signs weights as
  ``syn_count * w_syn * (1 - 2 * gaba_prob)`` with ``w_syn = 0.275 mV``
  (per-synapse weight from philshiu/Drosophila_brain_model), and
  pilot-calibrates a global multiplier so mean active fraction stays
  <= a target (recorded in the output metadata);
* runs the LIF engine closed-loop with a ``VirtualArena`` (odor/goal
  navigation, one looming burst per episode, motor readout from
  descending+motor populations plus a documented innate reflex bias);
* times steps synchronously (incl. per-step spike count sync and
  frame rendering), reports mean/p50 Hz, firing-rate and active
  fraction statistics, arena outcome and peak VRAM;
* exports a compact subsampled sample-frames JSON (<10 MB): the
  ``export_frame`` contract on a stratified neuron subsample, with
  constant positions/colors/regions hoisted to top level.

Example (on Colab, after downloading the snapshot into the VM):

    python scripts/colab_run_full.py --benchmark \
        --data-dir /content/flywire-hf \
        --out-json /content/sample-frames.json \
        --metrics-out /content/flybrain_metrics.json \
        --min-seconds 70 --device cuda
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Optional

import numpy as np

from flybrain.arena import MOTOR_CHANNELS, SENSOR_CHANNELS, Obstacle, VirtualArena
from flybrain.connectome import (
    ConnectomeData,
    ConnectomeEngine,
    _load_label_positions,
    load_connectome,
)
from flybrain.export import FRAME_VERSION, export_frame


# --------------------------------------------------------------------------
# legacy skeleton mode (unchanged behaviour)
# --------------------------------------------------------------------------


def legacy_main(args: argparse.Namespace) -> None:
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
        np.savez_compressed(
            Path(args.out),
            spikes=np.concatenate(all_spikes, axis=0),
            positions=data.positions,
            cell_types=data.cell_types,
        )
        print(f"wrote {args.out}")


# --------------------------------------------------------------------------
# benchmark mode helpers
# --------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _map_root_ids(ids: np.ndarray, root_ids: np.ndarray) -> np.ndarray:
    """Map external root_ids to dense indices via searchsorted."""
    order = np.argsort(root_ids)
    sorted_ids = root_ids[order]
    at = np.searchsorted(sorted_ids, ids)
    at_clip = np.minimum(at, sorted_ids.shape[0] - 1)
    valid = (at < sorted_ids.shape[0]) & (sorted_ids[at_clip] == ids)
    if not bool(valid.all()):
        raise ValueError(
            f"{int((~valid).sum())} connection ids absent from nodes.parquet"
        )
    return order[at].astype(np.int64)


def _stratified_subsample(
    cell_types: np.ndarray, n_total: int, seed: int
) -> tuple[np.ndarray, dict[str, int]]:
    """Proportional stratified subsample (min 25/class), seeded."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(cell_types, return_counts=True)
    n = len(cell_types)
    alloc: dict[str, int] = {}
    for cls, cnt in zip(classes.tolist(), counts.tolist()):
        alloc[str(cls)] = int(min(cnt, max(25, round(n_total * cnt / n))))
    # trim/extend the largest class so the total is exact
    largest = str(classes[int(np.argmax(counts))])
    alloc[largest] = int(alloc[largest] - (sum(alloc.values()) - n_total))
    picked: list[np.ndarray] = []
    for cls, k in alloc.items():
        pool = np.flatnonzero(cell_types == cls)
        picked.append(rng.choice(pool, size=k, replace=False))
    idx = np.concatenate(picked) if picked else np.array([], dtype=np.int64)
    rng.shuffle(idx)
    return idx.astype(np.int64), alloc


def _channel_and_motor_maps(
    cell_types: np.ndarray, seed: int, per_channel: int = 256
) -> tuple[dict[str, np.ndarray], list[np.ndarray], dict[str, int]]:
    rng = np.random.default_rng(seed)
    pools = {
        name: np.flatnonzero(cell_types == name)
        for name in ("sensory", "optic", "central")
    }
    pools["descending_motor"] = np.flatnonzero(
        np.isin(cell_types, ["descending", "motor"])
    )

    def sample(pool: np.ndarray, k: int) -> np.ndarray:
        if pool.size == 0:
            return np.array([], dtype=np.int64)
        return rng.choice(pool, size=min(k, pool.size), replace=False).astype(np.int64)

    mapping = {
        "odor_0": sample(pools["sensory"], per_channel),
        "odor_1": sample(pools["sensory"], per_channel),
        "odor_2": sample(pools["sensory"], per_channel),
        "visual_looming": sample(pools["optic"], per_channel),
        "visual_motion_left": sample(pools["optic"], per_channel),
        "visual_motion_right": sample(pools["optic"], per_channel),
        "proprio_heading_sin": sample(pools["central"], per_channel),
        "proprio_heading_cos": sample(pools["central"], per_channel),
        "touch": sample(pools["sensory"], per_channel),
        "goal_gradient": sample(pools["central"], per_channel),
    }
    motor_pool = pools["descending_motor"].copy()
    rng.shuffle(motor_pool)
    subsets = [s.astype(np.int64) for s in np.array_split(motor_pool, len(MOTOR_CHANNELS))]
    sizes = {k: int(v.size) for k, v in pools.items()}
    sizes["motor_per_channel"] = [int(s.size) for s in subsets]  # type: ignore[assignment]
    return mapping, subsets, sizes


def benchmark_main(args: argparse.Namespace) -> None:
    import torch

    t_start = time.time()
    data_dir = Path(args.data_dir).expanduser()
    for name in ("connections.parquet", "nodes.parquet"):
        if not (data_dir / name).is_file():
            raise FileNotFoundError(f"missing {data_dir / name}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda but CUDA is not available")

    # -- provenance hashes -------------------------------------------------
    print("hashing input files...", flush=True)
    t_hash = time.time()
    provenance: dict[str, object] = {
        "connections_parquet": {
            "path": "connections.parquet",
            "size_bytes": (data_dir / "connections.parquet").stat().st_size,
            "sha256": _sha256(data_dir / "connections.parquet"),
            "source": "https://huggingface.co/datasets/SLOP011/flywire-fafb-connectome (CC-BY-4.0, gated=false)",
        },
        "nodes_parquet": {
            "path": "nodes.parquet",
            "size_bytes": (data_dir / "nodes.parquet").stat().st_size,
            "sha256": _sha256(data_dir / "nodes.parquet"),
            "source": "https://huggingface.co/datasets/SLOP011/flywire-fafb-connectome (CC-BY-4.0, gated=false)",
        },
    }
    labels_path = data_dir / "labels.tsv"
    if labels_path.is_file():
        provenance["labels_tsv"] = {
            "path": "labels.tsv",
            "size_bytes": labels_path.stat().st_size,
            "sha256": _sha256(labels_path),
            "source": "Springer MOESM5 supplementary TSV, DOI 10.1038/s41586-024-07686-5 (pos/soma xyz by root_id)",
        }
    hash_seconds = time.time() - t_hash
    print(f"hashed in {hash_seconds:.1f}s", flush=True)

    # -- load real connectome ----------------------------------------------
    print("loading nodes + labels positions...", flush=True)
    t_load = time.time()
    import pandas as pd

    try:
        nodes = pd.read_parquet(data_dir / "nodes.parquet", columns=["root_id", "super_class"])
    except Exception:
        nodes = pd.read_parquet(data_dir / "nodes.parquet")
    root_ids = nodes["root_id"].to_numpy(dtype=np.int64)
    cell_types = nodes["super_class"].astype(str).to_numpy()
    n_neurons = int(root_ids.shape[0])
    positions = _load_label_positions(data_dir, root_ids)
    nonzero_xyz_fraction = float(np.mean(np.any(positions != 0, axis=1)))

    print("loading connections (pre/post/syn_count/gaba)...", flush=True)
    conn = pd.read_parquet(
        data_dir / "connections.parquet",
        columns=["pre", "post", "syn_count", "gaba"],
    )
    pre_ids = conn["pre"].to_numpy(dtype=np.int64)
    post_ids = conn["post"].to_numpy(dtype=np.int64)
    syn_count = conn["syn_count"].to_numpy(dtype=np.float32)
    gaba = np.nan_to_num(conn["gaba"].to_numpy(dtype=np.float32), nan=0.0)
    gaba = np.clip(gaba, 0.0, 1.0)
    del conn
    gc.collect()
    pre = _map_root_ids(pre_ids, root_ids)
    post = _map_root_ids(post_ids, root_ids)
    del pre_ids, post_ids
    sign = 1.0 - 2.0 * gaba
    weights_base = (syn_count * np.float32(args.weight_base_mv) * sign).astype(np.float32)
    neuron_ids = root_ids.astype(str)
    load_seconds = time.time() - t_load
    conn_stats = {
        "n_neurons": n_neurons,
        "n_connection_pairs": int(pre.shape[0]),
        "syn_count_mean": float(syn_count.mean()),
        "syn_count_max": float(syn_count.max()),
        "syn_count_total": float(syn_count.sum()),
        "gaba_prob_mean": float(gaba.mean()),
        "frac_excitatory_signed": float(np.mean(sign > 0)),
        "frac_inhibitory_signed": float(np.mean(sign < 0)),
        "nonzero_xyz_fraction": nonzero_xyz_fraction,
        "load_seconds_incl_hash_excl": load_seconds,
    }
    print(
        f"loaded {n_neurons} neurons, {pre.shape[0]} pairs in {load_seconds:.1f}s "
        f"(hash {hash_seconds:.1f}s); xyz nonzero {nonzero_xyz_fraction:.3f}",
        flush=True,
    )
    del syn_count, gaba, sign

    # -- arena + channel maps ----------------------------------------------
    arena = VirtualArena(
        width=10.0,
        height=10.0,
        obstacles=[Obstacle((5.0, 3.0), 0.7), Obstacle((5.0, 7.0), 0.7)],
        max_steps=500,
        seed=args.seed,
    )
    obs = arena.reset(seed=args.seed)
    channel_map, motor_subsets, pool_sizes = _channel_and_motor_maps(cell_types, args.seed)
    # torch index tensors for motor subsets (created once, on device)
    motor_t = [torch.as_tensor(s, dtype=torch.long, device=device) for s in motor_subsets]

    def sensory_external(sensory_vec: np.ndarray) -> np.ndarray:
        return (
            arena.project_to_connectome(sensory_vec, channel_map, n_neurons)
            * np.float32(args.sensory_gain)
        ).astype(np.float32)

    ext_vec = sensory_external(np.asarray(obs["sensory_input"], dtype=np.float32))

    # -- pilot gain calibration --------------------------------------------
    multipliers = [float(x) for x in args.pilot_multipliers.split(",") if x.strip()]
    pilot_results: list[dict[str, object]] = []
    chosen: Optional[float] = None
    print(f"pilot calibration multipliers={multipliers} steps={args.pilot_steps}", flush=True)
    for mult in multipliers:
        t_pilot = time.time()
        try:
            pdata = ConnectomeData(
                pre=pre, post=post,
                weights=(weights_base * np.float32(mult)).astype(np.float32),
                positions=positions, cell_types=cell_types, neuron_ids=neuron_ids,
            )
            pengine = ConnectomeEngine(pdata, device=device, mode="lif", seed=args.seed)
            total = 0
            for _ in range(args.pilot_steps):
                spikes, _v = pengine.step(ext_vec)
                total += int(spikes.sum())
            sim_s = args.pilot_steps * pengine.dt_ms / 1000.0
            rec: dict[str, object] = {
                "multiplier": mult,
                "active_fraction_mean": total / (args.pilot_steps * n_neurons),
                "mean_firing_rate_hz": total / (n_neurons * sim_s),
                "seconds": time.time() - t_pilot,
            }
            del pengine, pdata
        except Exception as exc:  # record and continue with next multiplier
            rec = {"multiplier": mult, "error": f"{type(exc).__name__}: {exc}"}
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        pilot_results.append(rec)
        print(f"  pilot {rec}", flush=True)
        if (
            chosen is None
            and "active_fraction_mean" in rec
            and float(rec["active_fraction_mean"]) <= args.target_max_active_frac
        ):
            chosen = mult
    if chosen is None:
        ok = [r for r in pilot_results if "multiplier" in r and "active_fraction_mean" in r]
        chosen = float(ok[-1]["multiplier"]) if ok else multipliers[-1]
    print(f"chosen weight multiplier: {chosen}", flush=True)

    # -- subsample for frames ----------------------------------------------
    sample_idx, per_class_alloc = _stratified_subsample(cell_types, args.subsample_n, args.seed)
    sample_t = torch.as_tensor(sample_idx, dtype=torch.long, device=device)
    positions_sub = positions[sample_idx]
    cell_types_sub = cell_types[sample_idx]

    # -- main engine ---------------------------------------------------------
    print("building main engine sparse matrix...", flush=True)
    t_build = time.time()
    data = ConnectomeData(
        pre=pre, post=post,
        weights=(weights_base * np.float32(chosen)).astype(np.float32),
        positions=positions, cell_types=cell_types, neuron_ids=neuron_ids,
    )
    del weights_base, pre, post
    gc.collect()
    engine = ConnectomeEngine(data, device=device, mode="lif", seed=args.seed)
    build_seconds = time.time() - t_build
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"engine built in {build_seconds:.1f}s; VRAM allocated "
          f"{torch.cuda.memory_allocated(device) / 1e6:.0f} MB" if device.type == "cuda" else
          f"engine built in {build_seconds:.1f}s", flush=True)

    # warmup (untimed), then reset for clean stats
    for _ in range(args.warmup_steps):
        engine.step(ext_vec)
    engine.reset()
    arena.reset(seed=args.seed)
    obs = arena._observation(0.0, False, {})  # initial obs dict (post-reset)
    ext_vec = sensory_external(np.asarray(obs["sensory_input"], dtype=np.float32))
    del data
    gc.collect()

    # -- timed closed-loop run ---------------------------------------------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    arena_every = 10
    dt_ms = engine.dt_ms
    cum_counts = torch.zeros(n_neurons, dtype=torch.long, device=device)
    motor_accum = torch.zeros(len(MOTOR_CHANNELS), dtype=torch.long, device=device)
    step_times: list[float] = []
    step_elapsed: list[float] = []
    active_counts: list[int] = []
    captured: list[dict[str, object]] = []
    trajectory: list[list[float]] = []
    cum_reward = 0.0
    episodes = 0
    episodes_reached = 0
    ep_arena_step = 0
    looming_episodes = 0
    looming_done_this_ep = False
    total_spikes = 0
    last_capture_wall = -1e9
    last_print_wall = -1e9
    t0 = time.perf_counter()
    step = 0
    while step < args.max_steps:
        step_start = time.perf_counter()
        spikes, volts = engine.step(ext_vec)
        n_spikes_step = int(spikes.sum())  # synchronous: honest step wall time
        total_spikes += n_spikes_step
        active_counts.append(n_spikes_step)
        cum_counts += spikes.to(torch.long)
        for ci, idx_t in enumerate(motor_t):
            if idx_t.numel():
                motor_accum[ci] += spikes.index_select(0, idx_t).sum()

        wall_now = step_start - t0
        if (
            len(captured) < args.max_frames
            and (step == 0 or wall_now - last_capture_wall >= args.frame_interval_s)
        ):
            last_capture_wall = wall_now
            captured.append({
                "step": int(step),
                "spikes_sub": spikes.index_select(0, sample_t).detach().cpu().numpy().astype(bool),
                "volts_sub": volts.index_select(0, sample_t).detach().cpu().numpy().astype(np.float32),
                "arena": {
                    "position": [float(x) for x in np.asarray(obs["position"]).ravel().tolist()],
                    "heading": float(obs["heading"]),
                    "sensory_input": [round(float(x), 4) for x in np.asarray(obs["sensory_input"]).ravel().tolist()],
                    "cumulative_reward": round(float(cum_reward), 4),
                    "episode": int(episodes),
                    "looming_active": bool(np.asarray(obs["sensory_input"])[3] > 0),
                },
                "n_spikes_step": int(n_spikes_step),
                "active_fraction_step": n_spikes_step / n_neurons,
                "wall_s": round(float(wall_now), 3),
            })

        if (step + 1) % arena_every == 0:
            counts_cpu = motor_accum.detach().cpu().numpy().astype(np.float64)
            sizes = np.array([max(1, int(s.size)) for s in motor_subsets], dtype=np.float64)
            rates = counts_cpu / (sizes * arena_every)  # spikes/neuron/step
            # Differential (common-mode-subtracted) motor readout: in the
            # first saturated run (multiplier 1.0) absolute rates clipped
            # every channel to 1.0, so "stop" froze the fly forever.
            # Subtracting the across-channel mean cancels common-mode
            # saturation and lets *relative* population activity drive
            # action. Stop is thresholded (only fires on a strong stop
            # differential or during looming).
            action = np.clip((rates - rates.mean()) * 20.0, -1.0, 1.0)
            sensory_arr = np.asarray(obs["sensory_input"], dtype=np.float32)
            spec = {name: i for i, name in enumerate(SENSOR_CHANNELS)}
            # documented innate reflex component of the readout
            action[2] += 0.25  # forward bias
            action[0] += 0.15 * float(sensory_arr[spec["visual_motion_left"]])
            action[1] += 0.15 * float(sensory_arr[spec["visual_motion_right"]])
            if float(sensory_arr[spec["visual_looming"]]) > 0:
                action[4] = 1.0  # stop while looming stimulus is active
            elif action[4] < 0.8:
                action[4] = 0.0  # thresholded stop readout
            action = np.clip(action, -1.0, 1.0)
            motor_accum.zero_()
            ep_arena_step += 1
            if ep_arena_step == 150 and not looming_done_this_ep:
                arena.trigger_looming(8)
                looming_done_this_ep = True
                looming_episodes += 1
            obs, reward, done, info = arena.step(action)
            cum_reward += float(reward)
            trajectory.append([
                round(float(step), 1), round(float(obs["position"][0]), 4),
                round(float(obs["position"][1]), 4), round(float(obs["heading"]), 4),
                round(float(cum_reward), 4),
            ])
            if done:
                episodes += 1
                if info.get("reached_goal"):
                    episodes_reached += 1
                arena.heading = 0.0
                obs = arena.reset(seed=args.seed + episodes)
                ep_arena_step = 0
                looming_done_this_ep = False
            ext_vec = sensory_external(np.asarray(obs["sensory_input"], dtype=np.float32))

        step_end = time.perf_counter()
        step_times.append(step_end - step_start)
        step_elapsed.append(step_end - t0)
        step += 1
        elapsed = step_end - t0
        if elapsed - last_print_wall >= 5.0:
            last_print_wall = elapsed
            hz_recent = step / elapsed if elapsed > 0 else 0.0
            sim_s = step * dt_ms / 1000.0
            print(
                f"[{elapsed:.0f}s] steps={step} hz={hz_recent:.1f} "
                f"mean_rate={total_spikes / (n_neurons * sim_s):.2f}Hz "
                f"active_frac={np.mean(active_counts) / n_neurons:.4f} "
                f"arena_pos=({float(obs['position'][0]):.2f},{float(obs['position'][1]):.2f}) "
                f"cum_reward={cum_reward:.2f} episodes_done={episodes}",
                flush=True,
            )
        if elapsed >= args.min_seconds:
            break

    wall_seconds = time.perf_counter() - t0
    if device.type == "cuda":
        torch.cuda.synchronize()
    steps_done = int(step)
    sim_seconds = steps_done * dt_ms / 1000.0

    # -- timing + spike statistics -------------------------------------------
    # 1-second bucket Hz (complete buckets only)
    buckets: dict[int, int] = {}
    for e in step_elapsed:
        buckets[int(e)] = buckets.get(int(e), 0) + 1
    full_wall = int(wall_seconds)
    bucket_hz = [float(buckets.get(i, 0)) for i in range(full_wall)]
    median_dt = statistics.median(step_times) if step_times else float("nan")
    counts_np = cum_counts.detach().cpu().numpy().astype(np.float64)
    per_neuron_hz = counts_np / sim_seconds if sim_seconds > 0 else counts_np
    active_arr = np.asarray(active_counts, dtype=np.float64)
    timing = {
        "steps": steps_done,
        "wall_seconds_timed_loop": wall_seconds,
        "simulated_seconds": sim_seconds,
        "dt_ms": dt_ms,
        "hz_steps_over_wall": steps_done / wall_seconds if wall_seconds else 0.0,
        "hz_p50_per_step": 1.0 / median_dt if median_dt else 0.0,
        "hz_p50_1s_buckets": float(np.median(bucket_hz)) if bucket_hz else 0.0,
        "hz_mean_1s_buckets": float(np.mean(bucket_hz)) if bucket_hz else 0.0,
        "n_1s_buckets": len(bucket_hz),
        "mean_step_ms": float(np.mean(step_times) * 1000) if step_times else 0.0,
        "p50_step_ms": float(median_dt * 1000),
        "load_seconds": load_seconds,
        "hash_seconds": hash_seconds,
        "engine_build_seconds": build_seconds,
        "warmup_steps_untimed": int(args.warmup_steps),
    }
    spike_stats = {
        "total_spikes": int(total_spikes),
        "mean_firing_rate_hz": float(total_spikes / (n_neurons * sim_seconds)) if sim_seconds else 0.0,
        "per_neuron_rate_hz_mean": float(per_neuron_hz.mean()),
        "per_neuron_rate_hz_median": float(np.median(per_neuron_hz)),
        "per_neuron_rate_hz_p90": float(np.percentile(per_neuron_hz, 90)),
        "per_neuron_rate_hz_p99": float(np.percentile(per_neuron_hz, 99)),
        "per_neuron_rate_hz_max": float(per_neuron_hz.max()),
        "frac_neurons_ever_active": float(np.mean(counts_np > 0)),
        "frac_neurons_silent": float(np.mean(counts_np == 0)),
        "active_fraction_per_step_mean": float(active_arr.mean() / n_neurons) if active_arr.size else 0.0,
        "active_fraction_per_step_median": float(np.median(active_arr) / n_neurons) if active_arr.size else 0.0,
        "active_fraction_per_step_p90": float(np.percentile(active_arr, 90) / n_neurons) if active_arr.size else 0.0,
    }
    arena_summary = {
        "episodes_completed": int(episodes),
        "episodes_reached_goal": int(episodes_reached),
        "cumulative_reward": float(cum_reward),
        "looming_bursts_triggered": int(looming_episodes),
        "final_position": [float(x) for x in np.asarray(obs["position"]).ravel().tolist()],
        "final_heading": float(obs["heading"]),
        "arena_steps": int(len(trajectory)),
        "trajectory_note": "per-arena-step [engine_step, x, y, heading, cumulative_reward] in metrics file",
    }
    vram: dict[str, object] = {}
    if device.type == "cuda":
        vram = {
            "device_name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
            "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 1e6,
            "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 1e6,
            "allocated_after_mb": torch.cuda.memory_allocated(device) / 1e6,
        }

    # -- compact sample-frames JSON ------------------------------------------
    print(f"exporting {len(captured)} frames (subsample n={len(sample_idx)})...", flush=True)
    first_frame_meta = {
        "run": "flybrain-first-139k-run",
        "weight_base_mv_per_synapse": args.weight_base_mv,
        "chosen_weight_multiplier": chosen,
        "sensory_gain_mv": args.sensory_gain,
        "signing": "syn_count*(1-2*gaba_prob)",
    }
    def build_payload(intensity_dp: int, pos_dp: int) -> dict[str, object]:
        frames: list[dict[str, object]] = []
        colors = None
        for fr in captured:
            frame = export_frame({
                "positions": positions_sub,
                "spikes": fr["spikes_sub"],
                "voltages": fr["volts_sub"],
                "regions": cell_types_sub,
                "arena": fr["arena"],
                "step": int(fr["step"]),
                "meta": first_frame_meta,
            })
            if colors is None:
                colors = frame["colors"]
            frames.append({
                "step": int(fr["step"]),
                "wall_s": fr["wall_s"],
                "n_spikes_step": fr["n_spikes_step"],
                "active_fraction_step": round(float(fr["active_fraction_step"]), 6),
                "intensities": [round(float(x), intensity_dp) for x in np.asarray(frame["intensities"]).ravel().tolist()],
                "arena": fr["arena"],
            })
        return {
            "schema": "flybrain.sample_frames_subsampled.v1",
            "frame_version": int(FRAME_VERSION),
            "frame_contract_note": (
                "Frames mirror export_frame fields (version, step, intensities, arena, meta schema); "
                "positions/colors/regions are constant across frames (same subsample) and hoisted to "
                "top-level 'subsample' to keep this JSON <10MB. Intensities are export_frame "
                "voltage-scaled values rounded for compactness."
            ),
            "n_neurons_total": n_neurons,
            "n_neurons_subsample": int(len(sample_idx)),
            "n_frames": len(frames),
            "subsample": {
                "neuron_indices": [int(x) for x in sample_idx.tolist()],
                "root_ids": [int(x) for x in root_ids[sample_idx].tolist()],
                "positions_xyz": [[round(float(v), pos_dp) for v in row] for row in positions_sub.tolist()],
                "cell_types": [str(x) for x in cell_types_sub.tolist()],
                "colors_rgb": [[int(v) for v in row] for row in np.asarray(colors).tolist()] if colors is not None else [],
                "per_class_counts": per_class_alloc,
                "seed": int(args.seed),
                "positions_source": "Springer MOESM5 pos_x/y/z (soma fallback) merged by root_id; see metadata.provenance",
            },
            "frames": frames,
            "metadata": {
                "provenance": provenance,
                "connection_stats": conn_stats,
                "weight_signing": "weights = syn_count * 0.275 mV * (1 - 2*gaba_prob) * chosen_multiplier",
                "weight_base_mv_per_synapse": args.weight_base_mv,
                "chosen_weight_multiplier": chosen,
                "pilot_results": pilot_results,
                "pilot_target_max_active_fraction": args.target_max_active_frac,
                "sensory_gain_mv": args.sensory_gain,
                "channel_map_sizes": {k: int(v.size) for k, v in channel_map.items()},
                "motor_pool_sizes": pool_sizes,
                "motor_readout": "differential: (per-subset spikes/neuron/step over 10-step arena cadence minus across-channel mean) * 20, clipped [-1,1]; plus innate reflex: forward +0.25, turn += 0.15*visual_motion_*; stop thresholded: 1 only if stop differential >= 0.8 or looming active, else 0",
                "arena": arena_summary,
                "timing": timing,
                "spike_stats": spike_stats,
                "vram": vram,
                "software": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "platform": platform.platform(),
                },
                "total_wall_seconds_in_vm": time.time() - t_start,
            },
        }

    payload = build_payload(intensity_dp=4, pos_dp=1)
    text = json.dumps(payload, separators=(",", ":"))
    if len(text.encode("utf-8")) > 9_500_000:
        payload = build_payload(intensity_dp=2, pos_dp=0)
        text = json.dumps(payload, separators=(",", ":"))
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"wrote {out_path} ({len(text.encode('utf-8'))} bytes, {len(captured)} frames)", flush=True)

    metrics = {
        "provenance": provenance,
        "connection_stats": conn_stats,
        "pilot_results": pilot_results,
        "chosen_weight_multiplier": chosen,
        "timing": timing,
        "spike_stats": spike_stats,
        "arena_summary": {k: v for k, v in arena_summary.items()},
        "trajectory": trajectory,
        "vram": vram,
        "frames_exported": len(captured),
        "sample_frames_bytes": len(text.encode("utf-8")),
        "software": {"python": platform.python_version(), "torch": torch.__version__},
    }
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    print(f"wrote {metrics_path}", flush=True)
    summary = {k: v for k, v in metrics.items() if k != "trajectory"}
    print("RESULT_JSON_BEGIN")
    print(json.dumps(summary))
    print("RESULT_JSON_END")
    print(f"DONE steps={steps_done} wall={wall_seconds:.1f}s "
          f"hz={timing['hz_steps_over_wall']:.1f} total_wall_vm={time.time() - t_start:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectome-path", default=None,
                        help="External v783 snapshot path (or $FLYBRAIN_CONNECTOME_PATH)")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--chunk-steps", type=int, default=1_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=["lif", "rate"], default="lif")
    parser.add_argument("--out", default=None, help="Optional .npz spike output path")
    # benchmark mode
    parser.add_argument("--benchmark", action="store_true",
                        help="Run the real 139k closed-loop benchmark (needs --data-dir)")
    parser.add_argument("--data-dir", default=None,
                        help="HF snapshot dir: connections.parquet + nodes.parquet + labels.tsv (Springer MOESM5)")
    parser.add_argument("--out-json", default="/content/sample-frames.json")
    parser.add_argument("--metrics-out", default="/content/flybrain_metrics.json")
    parser.add_argument("--min-seconds", type=float, default=70.0,
                        help="Minimum timed-loop wall seconds (sustained window)")
    parser.add_argument("--max-steps", type=int, default=60_000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--pilot-steps", type=int, default=200)
    parser.add_argument("--pilot-multipliers", default="1.0,0.3,0.1,0.03,0.01")
    parser.add_argument("--target-max-active-frac", type=float, default=0.10)
    parser.add_argument("--weight-base-mv", type=float, default=0.275)
    parser.add_argument("--sensory-gain", type=float, default=8.0)
    parser.add_argument("--frame-interval-s", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=40)
    parser.add_argument("--subsample-n", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.benchmark:
        if not args.data_dir:
            parser.error("--benchmark requires --data-dir")
        benchmark_main(args)
    else:
        legacy_main(args)


if __name__ == "__main__":
    main()
