#!/usr/bin/env python3
"""Anatomical vs random wiring benchmark for Colab L4 (139k FlyWire v783).

Loads the same HF ``SLOP011`` snapshot + Springer MOESM5 labels as
``colab_run_full.py --benchmark``, then runs matched closed-loop arena
episodes under two wiring arms, identical in every other respect
(weights ``syn_count * 0.275 mV * (1 - 2*gaba) * 0.1`` — the multiplier
piloted in the first-139k run — sensory gain 8 mV, differential motor
readout + documented innate reflex, same episode specs/seeds):

* ``anatomical`` — :func:`flybrain.anatomical.build_anatomical_wiring`
  pools (side/type-specific, real annotation columns only), capped to
  256 driven neurons/sensory channel and 282/motor channel to match the
  random budgets, plus DAN gain modulation
  (:func:`flybrain.anatomical.dopamine_gain_vector`, strength 0.5).
* ``random`` — the original baseline via
  :func:`flybrain.arena.build_wiring_maps` ``mode="random"``.

Arms can run in separate invocations against the same ``--out-dir``
(metrics merge per arm); the anatomical arm also exports the compact
38-frame ``sample-frames-anatomical.json`` in the exact
``flybrain.sample_frames_subsampled.v1`` contract of
``reports/sample-frames.json``.

Example (on Colab, snapshot already in /content/flywire-hf):

    python scripts/colab_anatomical_benchmark.py \
        --data-dir /content/flywire-hf --out-dir /content/anatomical-out \
        --arms anatomical --episodes-per-arm 20
    python scripts/colab_anatomical_benchmark.py \
        --data-dir /content/flywire-hf --out-dir /content/anatomical-out \
        --arms random --episodes-per-arm 20
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Optional

import numpy as np

from flybrain.anatomical import build_anatomical_wiring, dopamine_gain_vector
from flybrain.arena import (
    MOTOR_CHANNELS,
    SENSOR_CHANNELS,
    Goal,
    Obstacle,
    VirtualArena,
    build_wiring_maps,
    motor_spec,
    sensor_spec,
)
from flybrain.connectome import ConnectomeData, ConnectomeEngine, _load_label_positions
from flybrain.export import FRAME_VERSION, export_frame


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _map_root_ids(ids: np.ndarray, root_ids: np.ndarray) -> np.ndarray:
    order = np.argsort(root_ids)
    sorted_ids = root_ids[order]
    at = np.searchsorted(sorted_ids, ids)
    at_clip = np.minimum(at, sorted_ids.shape[0] - 1)
    valid = (at < sorted_ids.shape[0]) & (sorted_ids[at_clip] == ids)
    if not bool(valid.all()):
        raise ValueError(f"{int((~valid).sum())} connection ids absent from nodes")
    return order[at].astype(np.int64)


def _stratified_subsample(
    cell_types: np.ndarray, n_total: int, seed: int
) -> tuple[np.ndarray, dict[str, int]]:
    """Proportional stratified subsample (min 25/class), seeded (as run 1)."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(cell_types, return_counts=True)
    n = len(cell_types)
    alloc: dict[str, int] = {}
    for cls, cnt in zip(classes.tolist(), counts.tolist()):
        alloc[str(cls)] = int(min(cnt, max(25, round(n_total * cnt / n))))
    largest = str(classes[int(np.argmax(counts))])
    alloc[largest] = int(alloc[largest] - (sum(alloc.values()) - n_total))
    picked: list[np.ndarray] = []
    for cls, k in alloc.items():
        pool = np.flatnonzero(cell_types == cls)
        picked.append(rng.choice(pool, size=k, replace=False))
    idx = np.concatenate(picked) if picked else np.array([], dtype=np.int64)
    rng.shuffle(idx)
    return idx.astype(np.int64), alloc


def make_episode_specs(n_episodes: int, base_seed: int) -> list[dict[str, object]]:
    """Matched episode specs: identical list is used for both arms."""
    specs: list[dict[str, object]] = []
    for ep in range(n_episodes):
        rng = np.random.default_rng([int(base_seed), 7919, ep])
        start = (1.0, float(rng.uniform(3.0, 7.0)))
        heading = float(rng.uniform(-0.4, 0.4))
        goal = (9.0, float(rng.uniform(2.0, 8.0)))
        obstacles: list[tuple[float, float]] = []
        tries = 0
        while len(obstacles) < 2 and tries < 100:
            tries += 1
            cand = (float(rng.uniform(4.0, 6.5)), float(rng.uniform(1.5, 8.5)))
            if min(np.hypot(cand[0] - start[0], cand[1] - start[1]),
                   np.hypot(cand[0] - goal[0], cand[1] - goal[1])) < 1.8:
                continue
            if obstacles and np.hypot(cand[0] - obstacles[0][0], cand[1] - obstacles[0][1]) < 1.5:
                continue
            obstacles.append(cand)
        specs.append({
            "episode": int(ep),
            "seed": int(base_seed + ep),
            "start": [round(float(start[0]), 4), round(float(start[1]), 4)],
            "heading": round(heading, 4),
            "goal": [round(float(goal[0]), 4), round(float(goal[1]), 4)],
            "goal_radius": 0.5,
            "obstacles": [[round(float(x), 4), round(float(y), 4)] for x, y in obstacles],
            "obstacle_radius": 0.7,
        })
    return specs


def load_snapshot(data_dir: Path, weight_multiplier: float, weight_base_mv: float):
    import pandas as pd

    nodes = pd.read_parquet(data_dir / "nodes.parquet")
    annotations = {str(c): nodes[c].to_numpy() for c in nodes.columns}
    root_ids = nodes["root_id"].to_numpy(dtype=np.int64)
    cell_types = nodes["super_class"].astype(str).to_numpy()
    n_neurons = int(root_ids.shape[0])
    positions = _load_label_positions(data_dir, root_ids)
    conn = pd.read_parquet(
        data_dir / "connections.parquet", columns=["pre", "post", "syn_count", "gaba"]
    )
    pre_ids = conn["pre"].to_numpy(dtype=np.int64)
    post_ids = conn["post"].to_numpy(dtype=np.int64)
    syn_count = conn["syn_count"].to_numpy(dtype=np.float32)
    gaba = np.clip(np.nan_to_num(conn["gaba"].to_numpy(dtype=np.float32), nan=0.0), 0.0, 1.0)
    del conn
    gc.collect()
    pre = _map_root_ids(pre_ids, root_ids)
    post = _map_root_ids(post_ids, root_ids)
    del pre_ids, post_ids
    sign = 1.0 - 2.0 * gaba
    weights = (syn_count * np.float32(weight_base_mv) * np.float32(weight_multiplier) * sign).astype(np.float32)
    del syn_count, gaba, sign
    return {
        "annotations": annotations,
        "root_ids": root_ids,
        "cell_types": cell_types,
        "n_neurons": n_neurons,
        "positions": positions,
        "pre": pre, "post": post, "weights": weights,
    }


def motor_action(counts: np.ndarray, sizes: np.ndarray, sensory: np.ndarray) -> np.ndarray:
    """Shared readout for BOTH arms (identical to first-139k differential)."""
    rates = counts / (sizes * 10.0)  # spikes/neuron/step over 10-step window
    action = np.clip((rates - rates.mean()) * 20.0, -1.0, 1.0)
    spec = sensor_spec()
    mspec = motor_spec()
    action[mspec["forward"]] += 0.25
    action[mspec["turn_left"]] += 0.15 * float(sensory[spec["visual_motion_left"]])
    action[mspec["turn_right"]] += 0.15 * float(sensory[spec["visual_motion_right"]])
    if float(sensory[spec["visual_looming"]]) > 0:
        action[mspec["stop"]] = 1.0
    elif action[mspec["stop"]] < 0.8:
        action[mspec["stop"]] = 0.0
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def run_arm(args, snap, arm: str, specs, frames_ctx) -> dict[str, object]:
    import torch

    device = torch.device(args.device)
    n = snap["n_neurons"]
    annotations = snap["annotations"]
    if arm == "anatomical":
        wiring = build_anatomical_wiring(
            annotations, n, seed=args.seed,
            max_per_channel=args.per_channel, max_per_motor=args.max_per_motor,
        )
        sensory_map, motor_map, arena_info = build_wiring_maps(
            n, mode="anatomical", annotations=annotations, seed=args.seed,
            per_channel=args.per_channel, max_per_motor=args.max_per_motor,
        )
        for ch in SENSOR_CHANNELS:
            assert np.array_equal(sensory_map[ch], wiring.sensory[ch]), ch
        for ch in MOTOR_CHANNELS:
            assert np.array_equal(motor_map[ch], wiring.motor[ch]), ch
        gain = dopamine_gain_vector(wiring, n, strength=args.dan_strength)
        coverage = dict(wiring.coverage)
        modulatory_sizes = {k: int(v.size) for k, v in wiring.modulatory.items()}
    else:
        wiring = None
        sensory_map, motor_map, arena_info = build_wiring_maps(
            n, mode="random", annotations=annotations, seed=args.seed,
            per_channel=args.per_channel,
        )
        gain = np.ones(n, dtype=np.float32)
        coverage = dict(arena_info.get("coverage", {}))  # type: ignore[union-attr]
        modulatory_sizes = {}

    data = ConnectomeData(
        pre=snap["pre"], post=snap["post"], weights=snap["weights"],
        positions=snap["positions"], cell_types=snap["cell_types"],
        neuron_ids=snap["root_ids"].astype(str),
    )
    engine = ConnectomeEngine(data, device=device, mode="lif", seed=args.seed)
    del data
    gc.collect()
    motor_t = [
        torch.as_tensor(motor_map[ch], dtype=torch.long, device=device)
        for ch in MOTOR_CHANNELS
    ]
    motor_sizes = np.array([max(1, int(motor_map[ch].size)) for ch in MOTOR_CHANNELS], dtype=np.float64)

    def sensory_external(arena: VirtualArena, sensory_vec: np.ndarray) -> np.ndarray:
        return (arena.project_to_connectome(sensory_vec, sensory_map, n) * np.float32(args.sensory_gain)).astype(np.float32)

    episodes: list[dict[str, object]] = []
    captured = frames_ctx["captured"] if (arm == "anatomical" and frames_ctx) else []
    sample_t = frames_ctx["sample_t"] if (arm == "anatomical" and frames_ctx) else None
    global_step = 0
    cum_reward_arm = 0.0
    t_arm = time.time()
    total_engine_steps = 0

    for spec in specs:
        arena = VirtualArena(
            width=10.0, height=10.0,
            obstacles=[Obstacle(tuple(o), float(spec["obstacle_radius"])) for o in spec["obstacles"]],  # type: ignore[arg-type]
            goal=Goal(tuple(spec["goal"]), float(spec["goal_radius"])),  # type: ignore[arg-type]
            start=tuple(spec["start"]),  # type: ignore[arg-type]
            heading=float(spec["heading"]),  # type: ignore[arg-type]
            max_steps=int(args.max_arena_steps), seed=int(spec["seed"]),
        )
        engine.reset()
        engine.set_gain(gain)
        engine.set_silence_mask(None)
        obs = arena.reset(seed=int(spec["seed"]))
        ext_vec = sensory_external(arena, np.asarray(obs["sensory_input"], dtype=np.float32))
        motor_accum = torch.zeros(len(MOTOR_CHANNELS), dtype=torch.long, device=device)
        total_reward = 0.0
        collisions = 0
        heading_errors: list[float] = []
        action_deltas: list[float] = []
        path_length = 0.0
        prev_pos = np.asarray(obs["position"], dtype=np.float64).copy()
        prev_action: Optional[np.ndarray] = None
        reached = False
        truncated = False
        looming_at = min(120, int(args.max_arena_steps) // 2)
        steps_run = 0
        for arena_step in range(int(args.max_arena_steps)):
            # 10 engine steps per arena step (first-139k cadence).
            for _ in range(10):
                spikes, volts = engine.step(ext_vec)
                total_engine_steps += 1
                global_step += 1
                for ci, idx_t in enumerate(motor_t):
                    if idx_t.numel():
                        motor_accum[ci] += spikes.index_select(0, idx_t).sum()
                if sample_t is not None and len(captured) < int(args.max_frames) \
                        and global_step % int(args.frame_every_engine_steps) == 0:
                    captured.append({
                        "step": int(global_step),
                        "spikes_sub": spikes.index_select(0, sample_t).detach().cpu().numpy().astype(bool),
                        "volts_sub": volts.index_select(0, sample_t).detach().cpu().numpy().astype(np.float32),
                        "arena": {
                            "position": [float(x) for x in np.asarray(obs["position"]).ravel().tolist()],
                            "heading": float(obs["heading"]),
                            "sensory_input": [round(float(x), 4) for x in np.asarray(obs["sensory_input"]).ravel().tolist()],
                            "cumulative_reward": round(float(cum_reward_arm + total_reward), 4),
                            "episode": int(spec["episode"]),
                            "looming_active": bool(np.asarray(obs["sensory_input"])[sensor_spec()["visual_looming"]] > 0),
                        },
                        "n_spikes_step": int(spikes.sum()),
                        "active_fraction_step": float(spikes.sum()) / n,
                        "wall_s": round(float(time.time() - t_arm), 3),
                    })
            counts_cpu = motor_accum.detach().cpu().numpy().astype(np.float64)
            motor_accum.zero_()
            action = motor_action(counts_cpu, motor_sizes, np.asarray(obs["sensory_input"], dtype=np.float32))
            if prev_action is not None:
                action_deltas.append(float(np.linalg.norm(action - prev_action)))
            prev_action = action.copy()
            to_goal = np.asarray(spec["goal"], dtype=np.float64) - np.asarray(obs["position"], dtype=np.float64)
            bearing = float(np.arctan2(to_goal[1], to_goal[0]) - float(obs["heading"]))
            heading_errors.append(abs(float(np.arctan2(np.sin(bearing), np.cos(bearing)))))
            if arena_step == looming_at:
                arena.trigger_looming(8)
            obs, reward, done, info = arena.step(action)
            total_reward += float(reward)
            cum_reward_arm += float(reward)
            collisions += int(bool(info.get("obstacle_hit")))
            pos = np.asarray(obs["position"], dtype=np.float64)
            path_length += float(np.linalg.norm(pos - prev_pos))
            prev_pos = pos.copy()
            steps_run = arena_step + 1
            ext_vec = sensory_external(arena, np.asarray(obs["sensory_input"], dtype=np.float32))
            if done:
                reached = bool(info.get("reached_goal"))
                truncated = bool(info.get("truncated"))
                break
        final_dist = float(np.linalg.norm(np.asarray(obs["position"], dtype=np.float64) - np.asarray(spec["goal"], dtype=np.float64)))
        rec = {
            "arm": arm,
            "episode": int(spec["episode"]),
            "seed": int(spec["seed"]),
            "reached_goal": bool(reached),
            "truncated": bool(truncated),
            "arena_steps": int(steps_run),
            "total_reward": round(float(total_reward), 4),
            "collisions": int(collisions),
            "final_goal_distance": round(final_dist, 4),
            "mean_abs_heading_error_rad": round(float(np.mean(heading_errors)), 4) if heading_errors else None,
            "mean_action_delta": round(float(np.mean(action_deltas)), 4) if action_deltas else 0.0,
            "path_length": round(float(path_length), 4),
            "final_position": [round(float(x), 4) for x in np.asarray(obs["position"]).ravel().tolist()],
        }
        episodes.append(rec)
        print(f"[{arm}] ep {spec['episode']} reached={reached} steps={steps_run} "
              f"reward={total_reward:.3f} collisions={collisions} final_dist={final_dist:.2f}", flush=True)

    wall = time.time() - t_arm
    summary = {
        "n_episodes": len(episodes),
        "goal_attainment_rate": float(np.mean([e["reached_goal"] for e in episodes])) if episodes else 0.0,
        "mean_total_reward": float(np.mean([e["total_reward"] for e in episodes])) if episodes else 0.0,
        "total_reward": float(np.sum([e["total_reward"] for e in episodes])),
        "mean_collisions": float(np.mean([e["collisions"] for e in episodes])) if episodes else 0.0,
        "mean_final_goal_distance": float(np.mean([e["final_goal_distance"] for e in episodes])) if episodes else 0.0,
        "mean_abs_heading_error_rad": float(np.mean([e["mean_abs_heading_error_rad"] for e in episodes if e["mean_abs_heading_error_rad"] is not None])) if episodes else 0.0,
        "mean_action_delta": float(np.mean([e["mean_action_delta"] for e in episodes])) if episodes else 0.0,
        "mean_path_length": float(np.mean([e["path_length"] for e in episodes])) if episodes else 0.0,
        "engine_steps": int(total_engine_steps),
        "wall_seconds": float(wall),
        "steps_per_second": float(total_engine_steps / wall) if wall else 0.0,
    }
    if wiring is not None and frames_ctx:
        frames_ctx["captured"] = captured
    return {
        "summary": summary,
        "episodes": episodes,
        "coverage": coverage,
        "modulatory_sizes": modulatory_sizes,
        "sensory_sizes": {k: int(v.size) for k, v in sensory_map.items()},
        "motor_sizes": {k: int(v.size) for k, v in motor_map.items()},
        "arena_info_keys": sorted(str(k) for k in arena_info.keys()),
        "dan_strength": float(args.dan_strength) if arm == "anatomical" else 0.0,
        "captured_frames": len(captured),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default="/content/anatomical-out")
    parser.add_argument("--arms", default="anatomical,random", help="comma list, subset of anatomical,random")
    parser.add_argument("--episodes-per-arm", type=int, default=20)
    parser.add_argument("--max-arena-steps", type=int, default=250)
    parser.add_argument("--per-channel", type=int, default=256)
    parser.add_argument("--max-per-motor", type=int, default=282)
    parser.add_argument("--dan-strength", type=float, default=0.5)
    parser.add_argument("--sensory-gain", type=float, default=8.0)
    parser.add_argument("--weight-base-mv", type=float, default=0.275)
    parser.add_argument("--weight-multiplier", type=float, default=0.1,
                        help="chosen multiplier from the first-139k pilot")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subsample-n", type=int, default=5000)
    parser.add_argument("--max-frames", type=int, default=38)
    parser.add_argument("--frame-every-engine-steps", type=int, default=250)
    args = parser.parse_args()

    import torch

    t_start = time.time()
    data_dir = Path(args.data_dir).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("connections.parquet", "nodes.parquet", "labels.tsv"):
        if not (data_dir / name).is_file():
            raise FileNotFoundError(f"missing {data_dir / name}")
    provenance = {}
    for name in ("connections.parquet", "nodes.parquet", "labels.tsv"):
        if (data_dir / name).is_file():
            provenance[name] = {"size_bytes": (data_dir / name).stat().st_size, "sha256": _sha256(data_dir / name)}
    meta_path = data_dir / "meta.json"
    if meta_path.is_file():
        provenance["meta.json"] = {"size_bytes": meta_path.stat().st_size, "sha256": _sha256(meta_path)}

    print("loading snapshot...", flush=True)
    snap = load_snapshot(data_dir, args.weight_multiplier, args.weight_base_mv)
    print(f"loaded {snap['n_neurons']} neurons, {snap['pre'].shape[0]} pairs", flush=True)
    specs = make_episode_specs(int(args.episodes_per_arm), int(args.seed))

    # Frame subsample context (anatomical arm only).
    sample_idx, per_class_alloc = _stratified_subsample(snap["cell_types"], int(args.subsample_n), int(args.seed))
    frames_ctx: dict[str, object] = {
        "captured": [],
        "sample_t": torch.as_tensor(sample_idx, dtype=torch.long, device=torch.device(args.device)),
        "sample_idx": sample_idx,
        "per_class_alloc": per_class_alloc,
    }

    metrics_path = out_dir / "anatomical_metrics.json"
    metrics: dict[str, object] = {}
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text())
        except Exception:
            metrics = {}
    metrics.update({
        "provenance": provenance,
        "episode_specs": specs,
        "config": {
            "arms_requested": args.arms,
            "episodes_per_arm": int(args.episodes_per_arm),
            "max_arena_steps": int(args.max_arena_steps),
            "engine_steps_per_arena_step": 10,
            "per_channel": int(args.per_channel),
            "max_per_motor": int(args.max_per_motor),
            "dan_strength": float(args.dan_strength),
            "sensory_gain_mv": float(args.sensory_gain),
            "weight_base_mv": float(args.weight_base_mv),
            "weight_multiplier": float(args.weight_multiplier),
            "seed": int(args.seed),
            "motor_readout": "differential (size-normalized subset rates minus across-channel mean)*20 clipped [-1,1]; innate reflex forward+0.25, turn+=0.15*visual_motion_*; stop=1 only if looming active or stop differential>=0.8 else 0 (identical both arms)",
        },
        "software": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform()},
    })
    if torch.cuda.is_available():
        metrics["vram"] = {"device_name": torch.cuda.get_device_name(0)}

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in ("anatomical", "random"):
            raise ValueError(f"unknown arm {arm!r}")
        result = run_arm(args, snap, arm, specs, frames_ctx)
        metrics[f"arm_{arm}"] = result
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        print(f"wrote {metrics_path} (arm {arm} done)", flush=True)

    # Frames payload (exact sample-frames.json contract, anatomical arm).
    captured = frames_ctx["captured"]  # type: ignore[assignment]
    if captured:
        positions_sub = snap["positions"][sample_idx]
        cell_types_sub = snap["cell_types"][sample_idx]
        meta_first = {
            "run": "flybrain-anatomical-wiring-run1",
            "wiring_mode": "anatomical",
            "weight_base_mv_per_synapse": float(args.weight_base_mv),
            "chosen_weight_multiplier": float(args.weight_multiplier),
            "sensory_gain_mv": float(args.sensory_gain),
            "signing": "syn_count*(1-2*gaba_prob)",
            "dan_strength": float(args.dan_strength),
        }

        def build_payload(intensity_dp: int, pos_dp: int) -> dict[str, object]:
            frames: list[dict[str, object]] = []
            colors = None
            for fr in captured:  # type: ignore[union-attr]
                frame = export_frame({
                    "positions": positions_sub,
                    "spikes": fr["spikes_sub"],
                    "voltages": fr["volts_sub"],
                    "regions": cell_types_sub,
                    "arena": fr["arena"],
                    "step": int(fr["step"]),
                    "meta": meta_first,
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
            arm = metrics.get("arm_anatomical", {})  # type: ignore[union-attr]
            return {
                "schema": "flybrain.sample_frames_subsampled.v1",
                "frame_version": int(FRAME_VERSION),
                "frame_contract_note": (
                    "Frames mirror export_frame fields (version, step, intensities, arena, meta schema); "
                    "positions/colors/regions are constant across frames (same subsample) and hoisted to "
                    "top-level 'subsample' to keep this JSON <10MB. Intensities are export_frame "
                    "voltage-scaled values rounded for compactness. Anatomical wiring run1: "
                    "side/type-specific pools (see metadata.wiring_coverage)."
                ),
                "n_neurons_total": int(snap["n_neurons"]),
                "n_neurons_subsample": int(len(sample_idx)),
                "n_frames": len(frames),
                "subsample": {
                    "neuron_indices": [int(x) for x in sample_idx.tolist()],
                    "root_ids": [int(x) for x in snap["root_ids"][sample_idx].tolist()],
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
                    "wiring_source": "flybrain.anatomical.build_anatomical_wiring (mode='anatomical' via flybrain.arena.build_wiring_maps)",
                    "wiring_coverage": arm.get("coverage", {}) if isinstance(arm, dict) else {},
                    "wiring_sensory_sizes": arm.get("sensory_sizes", {}) if isinstance(arm, dict) else {},
                    "wiring_motor_sizes": arm.get("motor_sizes", {}) if isinstance(arm, dict) else {},
                    "benchmark": {k: metrics.get(k) for k in ("arm_anatomical", "arm_random", "config")},
                    "software": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform()},
                    "total_wall_seconds_in_vm": time.time() - t_start,
                },
            }

        payload = build_payload(4, 1)
        text = json.dumps(payload, separators=(",", ":"))
        if len(text.encode("utf-8")) > 9_500_000:
            payload = build_payload(2, 0)
            text = json.dumps(payload, separators=(",", ":"))
        frames_path = out_dir / "sample-frames-anatomical.json"
        frames_path.write_text(text, encoding="utf-8")
        print(f"wrote {frames_path} ({len(text.encode('utf-8'))} bytes, {len(captured)} frames)", flush=True)  # type: ignore[arg-type]
        metrics["frames_exported"] = len(captured)  # type: ignore[arg-type]
        metrics["sample_frames_bytes"] = len(text.encode("utf-8"))
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    summary = {a: metrics.get(f"arm_{a}", {}).get("summary", {}) for a in ("anatomical", "random")}
    print("RESULT_JSON_BEGIN")
    print(json.dumps(summary))
    print("RESULT_JSON_END")
    print(f"DONE total_wall_vm={time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
