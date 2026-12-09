#!/usr/bin/env python3
"""Track 5 — ground-truth superposition / TopK SAE on the real 139k FlyWire.

One Colab L4 session, four phases (each resumable in the same session):

    python scripts/track5_sae_colab.py --phase smoke
    python scripts/track5_sae_colab.py --phase collect   # download + simulate
    python scripts/track5_sae_colab.py --phase train     # TopK SAE on GPU
    python scripts/track5_sae_colab.py --phase analyze   # metrics + export

``collect`` downloads the HF ``SLOP011/flywire-fafb-connectome`` snapshot
(connections/nodes/meta, CC-BY-4.0) and the Springer MOESM5 labels TSV
(DOI 10.1038/s41586-024-07686-5) *inside the VM*, records size+SHA-256 for
each file, merges whatever cell-type fields are actually present
(nodes ``super_class`` primary; ``cell_type`` / ``hemibrain_type`` from
nodes with missing values filled from the Springer table when present),
then runs the same ``ConnectomeEngine`` LIF simulator and weight signing
as the first 139k run (``syn_count * 0.275 mV * (1 - 2*gaba) * 0.1``,
8 mV sensory gain — no re-pilot: the first-run pilot table already chose
0.1 for this exact engine/data/gain).

Stimulus battery (per-episode seeded channel maps: 256 neurons/channel
drawn from super_class pools, drawn fresh every episode): spontaneous
(zero + sparse background), odors 0/1/2 (const, mix, ramps), looming
(const + pulses), visual motion L/R (const + gradient), goal gradient
(const + ramp), proprio headings (4), touch, direct motor-subset
commands (5), and 3 combos. Each episode: engine reset, 50-step
transient discarded, then 1050 steps recorded as 20 ms sliding-window
spike-rate vectors (stride 5 ms) over the full 139,255 neurons.
Last seed of every multi-seed condition is held out (episode-level
val split — no window leakage across the split).

``train`` fits a TopK SAE (keep-k largest pre-activations, ReLU, zero
rest; Gao et al.-style TopK) with **tied** encoder/decoder weights:
a separate decoder at even 1x expansion is 139,255^2 = 19.4B params
(~78 GB fp32) and cannot fit a 24 GB L4 with Adam state, so the hidden
size auto-halves from 8192 until param+grad+Adam fits ~80% of VRAM
(an OOM retry halves again). Tied weights, Adam, cosine LR, data-sample
initialisation, per-step decoder-column renormalisation. Batches stream
from the in-VM float16 memmap dataset (also archived as ``dataset.npz``);
nothing is committed to git except the small JSON export + report.

``analyze`` measures (a) cell-type recovery (per-feature label purity,
NMI/ARI of neuron->top-feature clusters vs truth, split/merge tables),
(b) monosemanticity = per-feature max label purity over engaged neurons
(plus normalised-entropy variant, distribution over live features), and
(c) reconstruction MSE/R2 on held-out episodes at k and at k/2, 2k
obtained by re-thresholding the same encoder pre-activations (no retrain).
It writes ``sae-features.json`` (viewer-compatible, <10 MB: aligned
top_feature/top_loading arrays for all neurons + per-feature metadata)
and ``track5_metrics.json``.

This file deliberately imports only numpy + stdlib at module level so the
pure-numpy metric helpers (NMI/ARI/purity) are importable and smoke-
testable without torch; torch/pandas/flybrain are imported lazily inside
phases (Colab VM only).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

HF_BASE = "https://huggingface.co/datasets/SLOP011/flywire-fafb-connectome/resolve/main"
SPRINGER_LABELS_URL = (
    "https://media.springernature.com/original/springer-static/esm/"
    "art%3A10.1038%2Fs41586-024-07686-5/MediaObjects/41586_2024_7686_MOESM5_ESM.tsv"
)
MISSING_TOKENS = {"", "nan", "none", "null", "unknown", "na", "n/a"}


# --------------------------------------------------------------------------
# pure-numpy metrics (importable without torch; unit-smoke-tested)
# --------------------------------------------------------------------------


def _encode(labels: np.ndarray) -> tuple[np.ndarray, int]:
    _, inv = np.unique(np.asarray(labels).ravel(), return_inverse=True)
    return inv.astype(np.int64), int(inv.max()) + 1 if inv.size else 0


def contingency(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(n_pred, n_truth) count matrix between two label arrays."""
    t, ct = _encode(truth)
    p, cp = _encode(pred)
    if t.shape != p.shape:
        raise ValueError("label arrays must have identical shapes")
    codes = p * ct + t
    return np.bincount(codes, minlength=cp * ct).reshape(cp, ct).astype(np.float64)


def normalized_mutual_info(truth: np.ndarray, pred: np.ndarray) -> float:
    """NMI = 2*MI / (H_truth + H_pred) (natural log; 1.0 = identical)."""
    c = contingency(truth, pred)
    n = c.sum()
    if n == 0:
        return 0.0
    p = c / n
    pa = p.sum(axis=1, keepdims=True)
    pb = p.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p / (pa @ pb)), 0.0)
    mi = float(terms.sum())
    ha = float(-np.sum(np.where(pa > 0, pa * np.log(pa), 0.0)))
    hb = float(-np.sum(np.where(pb > 0, pb * np.log(pb), 0.0)))
    if ha + hb == 0:
        return 1.0
    return 2.0 * mi / (ha + hb)


def adjusted_rand_index(truth: np.ndarray, pred: np.ndarray) -> float:
    """Standard adjusted Rand index between two label arrays."""
    c = contingency(truth, pred)
    n = c.sum()
    if n < 2:
        return 1.0

    def choose2(x: np.ndarray) -> np.ndarray:
        return x * (x - 1.0) / 2.0

    sum_ij = float(choose2(c).sum())
    sum_i = float(choose2(c.sum(axis=1)).sum())
    sum_j = float(choose2(c.sum(axis=0)).sum())
    total = choose2(np.array([n]))[0]
    expected = sum_i * sum_j / total if total > 0 else 0.0
    maximum = 0.5 * (sum_i + sum_j)
    if maximum == expected:
        return 1.0
    return (sum_ij - expected) / (maximum - expected)


def label_valid_mask(labels: np.ndarray) -> np.ndarray:
    """True where a label string is a real (non-missing-token) value."""
    s = np.array([str(x).strip().lower() for x in np.asarray(labels).ravel()])
    return np.array([x not in MISSING_TOKENS for x in s.tolist()], dtype=bool)


def entropy_from_counts(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.float64).ravel()
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log(p)))


def purity_stats_from_contingency(
    cont: np.ndarray, class_names: list[str], weights_cont: Optional[np.ndarray] = None
) -> dict[str, object]:
    """Per-feature (row) purity / entropy / monosemanticity from counts.

    Monosemanticity index M_j is defined as the max label purity
    ``max_c n_jc / n_j`` over engaged neurons assigned to feature j;
    ``entropy_norm`` is H(p_j)/log(C) and ``mono_entropy`` = 1 - that.
    Dead features (no assigned engaged neurons) get null purity.
    """
    cont = np.asarray(cont, dtype=np.float64)
    n_feat, n_cls = cont.shape
    totals = cont.sum(axis=1)
    live = totals > 0
    purity = np.full(n_feat, np.nan)
    dom = np.full(n_feat, -1, dtype=np.int64)
    ent = np.zeros(n_feat)
    if live.any():
        dom[live] = np.argmax(cont[live], axis=1)
        purity[live] = cont[live].max(axis=1) / totals[live]
        for j in np.flatnonzero(live):
            ent[j] = entropy_from_counts(cont[j])
    logc = math.log(n_cls) if n_cls > 1 else 1.0
    out: dict[str, object] = {
        "n_features": int(n_feat),
        "n_live_features": int(live.sum()),
        "n_dead_features": int((~live).sum()),
        "dominant_class_idx": dom,
        "dominant_class": [class_names[int(d)] if d >= 0 else None for d in dom],
        "purity": purity,
        "entropy": ent,
        "entropy_norm": ent / logc,
        "monosemanticity": purity.copy(),  # M_j := max purity (definition above)
        "mono_entropy": 1.0 - ent / logc,
        "assigned": totals.astype(np.int64),
    }
    if weights_cont is not None:
        w = np.asarray(weights_cont, dtype=np.float64)
        wt = w.sum(axis=1)
        wpurity = np.full(n_feat, np.nan)
        ok = live & (wt > 0)
        if ok.any():
            wpurity[ok] = w[ok].max(axis=1) / wt[ok]
        out["weighted_purity"] = wpurity
    if live.any():
        p = purity[live]
        out["purity_summary"] = {
            "mean": float(p.mean()),
            "median": float(np.median(p)),
            "p10": float(np.percentile(p, 10)),
            "p25": float(np.percentile(p, 25)),
            "p75": float(np.percentile(p, 75)),
            "p90": float(np.percentile(p, 90)),
            "frac_ge_0.8": float(np.mean(p >= 0.8)),
            "frac_ge_0.9": float(np.mean(p >= 0.9)),
            "frac_eq_1.0": float(np.mean(p >= 1.0 - 1e-12)),
        }
        me = out["mono_entropy"][live]  # type: ignore[index]
        out["mono_entropy_summary"] = {
            "mean": float(np.mean(me)),
            "median": float(np.median(me)),
        }
    return out


def split_merge_stats(cont: np.ndarray, class_names: list[str]) -> dict[str, object]:
    """Split (per true class over features) and merge (per feature over classes)."""
    cont = np.asarray(cont, dtype=np.float64)
    totals_f = cont.sum(axis=1)
    live = totals_f > 0
    per_class: dict[str, object] = {}
    for ci, name in enumerate(class_names):
        col = cont[:, ci]
        total_c = col.sum()
        if total_c <= 0:
            per_class[name] = {"n_neurons": 0}
            continue
        p = col[col > 0] / total_c
        h = float(-np.sum(p * np.log(p)))
        dominant_here = int(np.sum(live & (np.argmax(cont, axis=1) == ci)))
        per_class[name] = {
            "n_neurons": int(total_c),
            "frac_of_engaged": float(total_c / cont.sum()),
            "n_features_present": int(np.sum(col > 0)),
            "effective_features_exp_entropy": float(math.exp(h)),
            "top_feature_share": float(p.max()),
            "n_features_dominant": dominant_here,
        }
    # merge: classes with >=10% share of a feature's assigned neurons
    if live.any():
        shares = cont[live] / totals_f[live][:, None]
        n_major = (shares >= 0.10).sum(axis=1)
        merge = {
            "mean_major_classes_per_live_feature": float(n_major.mean()),
            "frac_live_features_with_ge2_major_classes": float(np.mean(n_major >= 2)),
            "frac_live_features_single_class": float(np.mean(n_major == 1)),
            "max_major_classes": int(n_major.max()),
        }
    else:
        merge = {}
    return {"per_class_split": per_class, "merge": merge, "largest_class_baseline": float(cont.sum(axis=0).max() / cont.sum()) if cont.sum() > 0 else 0.0}


# --------------------------------------------------------------------------
# small utilities (stdlib / numpy only)
# --------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"already present: {dest} ({dest.stat().st_size} bytes)", flush=True)
        return dest
    print(f"downloading {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"downloaded {dest} ({dest.stat().st_size} bytes)", flush=True)
    return dest


def _map_root_ids(ids: np.ndarray, root_ids: np.ndarray) -> np.ndarray:
    order = np.argsort(root_ids)
    sorted_ids = root_ids[order]
    at = np.searchsorted(sorted_ids, ids)
    at_clip = np.minimum(at, sorted_ids.shape[0] - 1)
    valid = (at < sorted_ids.shape[0]) & (sorted_ids[at_clip] == ids)
    if not bool(valid.all()):
        raise ValueError(f"{int((~valid).sum())} connection ids absent from nodes.parquet")
    return order[at].astype(np.int64)


def _align_labels(root_ids: np.ndarray, label_ids: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, float]:
    """Align string labels from a root_id-keyed table onto ``root_ids`` order."""
    root_ids = np.asarray(root_ids).ravel()
    label_ids = np.asarray(label_ids).ravel()
    values = np.asarray(values).astype(str).ravel()
    out = np.array([""] * root_ids.shape[0])
    if root_ids.shape[0] == 0 or label_ids.shape[0] == 0:
        return out, 0.0
    order = np.argsort(label_ids)
    sorted_ids = label_ids[order]
    sorted_vals = values[order]
    at = np.searchsorted(sorted_ids, root_ids)
    at_clip = np.minimum(at, sorted_ids.shape[0] - 1)
    valid = (at < sorted_ids.shape[0]) & (sorted_ids[at_clip] == root_ids)
    out[valid] = sorted_vals[at[valid]]
    return out, float(valid.mean())


def _coverage(labels: np.ndarray) -> dict[str, object]:
    labels = np.asarray(labels).ravel()
    valid = label_valid_mask(labels)
    vals, counts = np.unique(labels[valid], return_counts=True) if valid.any() else (np.array([]), np.array([]))
    return {
        "coverage_frac": float(valid.mean()) if labels.size else 0.0,
        "n_valid": int(valid.sum()),
        "n_missing_or_unknown": int((~valid).sum()),
        "n_distinct_valid": int(vals.size),
        "top_labels": {str(v): int(c) for v, c in zip(vals.tolist(), counts.tolist())} if vals.size else {},
    }


def _json_safe(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(obj), indent=1), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size} bytes)", flush=True)


# --------------------------------------------------------------------------
# stimulus battery
# --------------------------------------------------------------------------

# (condition_name, reps) — last rep of multi-rep conditions is held out.
CONDITIONS: list[tuple[str, int]] = [
    ("spontaneous_zero", 1),
    ("spontaneous_bg", 4),
    ("odor0_const", 4),
    ("odor1_const", 4),
    ("odor2_const", 4),
    ("odor0_1_mix", 4),
    ("odor_gradient_ramp", 4),
    ("odor_gradient_down", 4),
    ("looming_const", 4),
    ("looming_pulse", 4),
    ("visual_motion_left", 4),
    ("visual_motion_right", 4),
    ("visual_motion_gradient", 4),
    ("goal_const", 4),
    ("goal_ramp", 4),
    ("proprio_heading_0", 4),
    ("proprio_heading_90", 4),
    ("proprio_heading_180", 4),
    ("proprio_heading_270", 4),
    ("touch_const", 4),
    ("motor_forward", 4),
    ("motor_turn_left", 4),
    ("motor_turn_right", 4),
    ("motor_backward", 4),
    ("motor_stop", 4),
    ("combo_odor_looming", 4),
    ("combo_goal_motion", 4),
    ("combo_all", 4),
]

CHANNEL_POOLS = {
    "odor_0": "sensory",
    "odor_1": "sensory",
    "odor_2": "sensory",
    "touch": "sensory",
    "visual_looming": "optic",
    "visual_motion_left": "optic",
    "visual_motion_right": "optic",
    "proprio_heading_sin": "central",
    "proprio_heading_cos": "central",
    "goal_gradient": "central",
}


def condition_values(name: str, frac: float, elapsed: int) -> tuple[dict[str, float], dict[str, float]]:
    """(sensory dict, motor dict) for a condition at episode fraction ``frac``."""
    pulse = 1.0 if (elapsed // 100) % 2 == 0 else 0.0
    table: dict[str, tuple[dict[str, float], dict[str, float]]] = {
        "spontaneous_zero": ({}, {}),
        "spontaneous_bg": ({}, {}),
        "odor0_const": ({"odor_0": 1.0}, {}),
        "odor1_const": ({"odor_1": 1.0}, {}),
        "odor2_const": ({"odor_2": 1.0}, {}),
        "odor0_1_mix": ({"odor_0": 0.7, "odor_1": 0.7}, {}),
        "odor_gradient_ramp": ({"odor_0": frac}, {}),
        "odor_gradient_down": ({"odor_1": 1.0 - frac, "odor_2": 0.5 * frac}, {}),
        "looming_const": ({"visual_looming": 1.0}, {}),
        "looming_pulse": ({"visual_looming": pulse}, {}),
        "visual_motion_left": ({"visual_motion_left": 1.0}, {}),
        "visual_motion_right": ({"visual_motion_right": 1.0}, {}),
        "visual_motion_gradient": ({"visual_motion_left": frac, "visual_motion_right": 1.0 - frac}, {}),
        "goal_const": ({"goal_gradient": 0.8}, {}),
        "goal_ramp": ({"goal_gradient": frac}, {}),
        "proprio_heading_0": ({"proprio_heading_sin": 0.0, "proprio_heading_cos": 1.0}, {}),
        "proprio_heading_90": ({"proprio_heading_sin": 1.0, "proprio_heading_cos": 0.0}, {}),
        "proprio_heading_180": ({"proprio_heading_sin": 0.0, "proprio_heading_cos": -1.0}, {}),
        "proprio_heading_270": ({"proprio_heading_sin": -1.0, "proprio_heading_cos": 0.0}, {}),
        "touch_const": ({"touch": 1.0}, {}),
        "motor_forward": ({}, {"forward": 1.0}),
        "motor_turn_left": ({}, {"turn_left": 1.0}),
        "motor_turn_right": ({}, {"turn_right": 1.0}),
        "motor_backward": ({}, {"backward": 1.0}),
        "motor_stop": ({}, {"stop": 1.0}),
        "combo_odor_looming": ({"odor_0": 1.0, "visual_looming": pulse}, {}),
        "combo_goal_motion": ({"goal_gradient": 0.8, "visual_motion_right": 1.0}, {}),
        "combo_all": (
            {
                "odor_0": 0.5, "odor_1": 0.3, "odor_2": 0.2,
                "visual_motion_left": 0.5, "goal_gradient": 0.5,
                "proprio_heading_cos": 0.7,
            },
            {"forward": 0.5},
        ),
    }
    if name not in table:
        raise KeyError(f"unknown condition {name!r}")
    return table[name]


def build_episode_plan(seed: int) -> list[dict[str, object]]:
    plan: list[dict[str, object]] = []
    idx = 0
    for cond_name, reps in CONDITIONS:
        for rep in range(reps):
            rng = np.random.default_rng(seed * 1_000_003 + idx * 7919)
            plan.append(
                {
                    "episode_idx": idx,
                    "condition": cond_name,
                    "rep": rep,
                    "reps": reps,
                    "is_val": bool(reps >= 4 and rep == reps - 1),
                    "gain_jitter": float(rng.uniform(0.85, 1.15)),
                    "channel_seed": int(seed * 1_000_003 + idx * 7919),
                }
            )
            idx += 1
    return plan


def samples_per_episode(collect_steps: int, warmup_steps: int, window_steps: int, stride_steps: int) -> int:
    first = warmup_steps + window_steps
    return sum(1 for e in range(1, collect_steps + 1) if e % stride_steps == 0 and e >= first)


# --------------------------------------------------------------------------
# TopK SAE (torch; defined lazily so module import needs no torch)
# --------------------------------------------------------------------------


def make_sae_class(torch):  # type: ignore[no-untyped-def]
    import torch.nn as nn

    class TopKSAE(nn.Module):
        """Tied-weight TopK SAE: h = TopK_ReLU((x-b_pre) @ W + b_enc), recon = h @ W.T + b_pre."""

        def __init__(self, w_init, pre_bias, k: int):  # type: ignore[no-untyped-def]
            super().__init__()
            self.W = nn.Parameter(w_init.detach().clone().float())
            self.b_enc = nn.Parameter(torch.zeros(w_init.shape[1], dtype=torch.float32))
            self.register_buffer("pre_bias", pre_bias.detach().clone().float())
            self.k = int(k)
            self.hidden_dim = int(w_init.shape[1])
            self.d_in = int(w_init.shape[0])

        def encode_pre(self, x):  # type: ignore[no-untyped-def]
            return (x - self.pre_bias) @ self.W + self.b_enc

        @staticmethod
        def topk_relu(pre, k: int):  # type: ignore[no-untyped-def]
            kk = min(int(k), pre.shape[-1])
            if kk <= 0:
                return torch.zeros_like(pre)
            vals, idx = torch.topk(pre, kk, dim=-1)
            h = torch.zeros_like(pre)
            h.scatter_(-1, idx, torch.relu(vals))
            return h

        def forward(self, x, k_override: Optional[int] = None):  # type: ignore[no-untyped-def]
            if x.is_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pre = self.encode_pre(x)
                    h = self.topk_relu(pre, self.k if k_override is None else k_override)
                    recon_c = h @ self.W.t()
                return recon_c.float() + self.pre_bias, h.float(), pre.float()
            pre = self.encode_pre(x)
            h = self.topk_relu(pre, self.k if k_override is None else k_override)
            return h @ self.W.t() + self.pre_bias, h, pre

    return TopKSAE


# --------------------------------------------------------------------------
# phases
# --------------------------------------------------------------------------


def phase_smoke(args: argparse.Namespace) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("smoke: CUDA not available (expected a Colab GPU VM)")
    dev = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(dev)} total_mem_GB={torch.cuda.get_device_properties(dev).total_memory/1e9:.1f}", flush=True)
    TopKSAE = make_sae_class(torch)
    torch.manual_seed(0)
    w = torch.randn(64, 128, device=dev) / 8.0
    model = TopKSAE(w, torch.zeros(64, device=dev), k=8).to(dev)
    x = torch.rand(16, 64, device=dev)
    recon, h, _pre = model(x)
    assert recon.shape == (16, 64) and h.shape == (16, 128), (recon.shape, h.shape)
    assert int((h > 0).sum(dim=1).max()) <= 8, "topk sparsity violated"
    loss = torch.mean((recon - x) ** 2)
    loss.backward()
    assert model.W.grad is not None and bool(torch.isfinite(model.W.grad).all()), "grad check failed"
    # metric toys
    lab = np.array(["a"] * 50 + ["b"] * 50)
    assert abs(normalized_mutual_info(lab, lab.copy()) - 1.0) < 1e-9
    assert abs(adjusted_rand_index(lab, lab.copy()) - 1.0) < 1e-9
    assert normalized_mutual_info(lab, np.array(["x"] * 100)) == 0.0
    cont = contingency(lab, np.array([0] * 90 + [1] * 10))
    stats = purity_stats_from_contingency(cont, ["a", "b"])
    assert stats["purity_summary"]["mean"] > 0.7  # type: ignore[index]  (toy value 0.778)
    # dataset shapes if present
    rates_path = Path(args.work_dir) / "rates.npy"
    if rates_path.is_file():
        mm = np.load(rates_path, mmap_mode="r")
        assert mm.ndim == 2 and mm.shape[1] == 139255 and mm.dtype == np.float16, (mm.shape, mm.dtype)
        print(f"dataset present: shape={mm.shape} dtype={mm.dtype}", flush=True)
    eps = build_episode_plan(args.seed)
    n_samp = samples_per_episode(args.collect_steps, args.warmup_steps, args.window_steps, args.stride_steps)
    n_val_eps = sum(1 for e in eps if e["is_val"])
    print(f"episode plan: {len(eps)} episodes, {n_val_eps} val episodes, {n_samp} samples/episode -> {len(eps)*n_samp} total samples", flush=True)
    print("SMOKE_OK", flush=True)


def _load_annotations(data_dir: Path, nodes_columns_out: dict) -> dict[str, object]:
    import pandas as pd

    nodes = pd.read_parquet(data_dir / "nodes.parquet")
    nodes_columns_out["nodes_parquet_columns"] = [str(c) for c in nodes.columns]
    root_ids = nodes["root_id"].to_numpy(dtype=np.int64)
    n = int(root_ids.shape[0])
    print(f"nodes: {n} rows, columns={list(nodes.columns)}", flush=True)

    label_cols: dict[str, np.ndarray] = {}
    for col in ("super_class", "cell_class", "cell_sub_class", "cell_type", "hemibrain_type"):
        if col in nodes.columns:
            label_cols[f"nodes_{col}"] = nodes[col].astype(str).to_numpy()
    side = nodes["side"].astype(str).to_numpy() if "side" in nodes.columns else np.array([""] * n)

    springer_info: dict[str, object] = {"present": False}
    labels_path = data_dir / "labels.tsv"
    if labels_path.is_file():
        header = pd.read_csv(labels_path, sep="\t", nrows=0)
        cols = [str(c) for c in header.columns]
        springer_info = {"present": True, "columns": cols, "n_columns": len(cols)}
        wanted = [c for c in cols if c.lower() in ("root_id", "cell_type", "hemibrain_type", "cell_class", "cell_sub_class", "super_class") or "type" in c.lower()]
        id_col = next((c for c in cols if c.lower() in ("root_id", "id")), cols[0])
        keep = sorted(set(wanted) | {id_col})
        df = pd.read_csv(labels_path, sep="\t", usecols=keep, dtype=str, keep_default_na=False)
        springer_info["read_columns"] = [str(c) for c in df.columns]
        springer_info["n_rows"] = int(df.shape[0])
        label_ids = df[id_col].to_numpy(dtype=np.int64)
        for col in df.columns:
            if str(col) == id_col:
                continue
            aligned, matched = _align_labels(root_ids, label_ids, df[col].to_numpy())
            label_cols[f"springer_{col}"] = aligned
            springer_info[f"matched_frac_{col}"] = matched

    merged: dict[str, np.ndarray] = {}
    merge_log: dict[str, object] = {}
    for field in ("super_class", "cell_type", "hemibrain_type", "cell_class", "cell_sub_class"):
        base = label_cols.get(f"nodes_{field}")
        spr = label_cols.get(f"springer_{field}")
        if base is None and spr is None:
            continue
        if base is None:
            merged[field] = spr  # type: ignore[assignment]
            merge_log[field] = "springer_only"
            continue
        arr = base.copy()
        filled = 0
        if spr is not None:
            miss = label_valid_mask(arr) == False  # noqa: E712
            take = miss & label_valid_mask(spr)
            arr[take] = spr[take]
            filled = int(take.sum())
        merged[field] = arr
        merge_log[field] = {"filled_from_springer": filled, "springer_available": spr is not None}
    if "super_class" not in merged:
        raise KeyError("no super_class labels in nodes.parquet or labels.tsv")
    coverage = {f"nodes_{c}": _coverage(v) for c, v in label_cols.items() if c.startswith("nodes_")}
    coverage.update({f"springer_{c.split('_', 1)[1]}": _coverage(v) for c, v in label_cols.items() if c.startswith("springer_")})
    coverage.update({f"merged_{f}": _coverage(v) for f, v in merged.items()})
    return {
        "root_ids": root_ids,
        "side": side,
        "merged_labels": merged,
        "coverage": coverage,
        "merge_log": merge_log,
        "springer_info": springer_info,
        "n_neurons": n,
    }


def phase_collect(args: argparse.Namespace) -> None:
    import torch

    from flybrain.connectome import ConnectomeData, ConnectomeEngine

    t_start = time.time()
    data_dir = Path(args.data_dir)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda but CUDA is not available")

    # -- download + provenance -------------------------------------------------
    _download(f"{HF_BASE}/connections.parquet", data_dir / "connections.parquet")
    _download(f"{HF_BASE}/nodes.parquet", data_dir / "nodes.parquet")
    _download(f"{HF_BASE}/meta.json", data_dir / "meta.json")
    _download(SPRINGER_LABELS_URL, data_dir / "labels.tsv")
    provenance: dict[str, object] = {}
    t_hash = time.time()
    for name, src in [
        ("connections_parquet", "https://huggingface.co/datasets/SLOP011/flywire-fafb-connectome (CC-BY-4.0)"),
        ("nodes_parquet", "https://huggingface.co/datasets/SLOP011/flywire-fafb-connectome (CC-BY-4.0)"),
        ("meta_json", "https://huggingface.co/datasets/SLOP011/flywire-fafb-connectome (CC-BY-4.0)"),
        ("labels_tsv", "Springer MOESM5 supplementary TSV, DOI 10.1038/s41586-024-07686-5"),
    ]:
        p = data_dir / ("labels.tsv" if name == "labels_tsv" else name.replace("_parquet", ".parquet").replace("_json", ".json"))
        provenance[name] = {"path": p.name, "size_bytes": p.stat().st_size, "sha256": _sha256(p), "source": src}
    hash_s = time.time() - t_hash
    print(f"hashed inputs in {hash_s:.1f}s: {json.dumps(provenance)}", flush=True)

    # -- annotations -----------------------------------------------------------
    t0 = time.time()
    nodes_columns: dict = {}
    ann = _load_annotations(data_dir, nodes_columns)
    root_ids: np.ndarray = ann["root_ids"]  # type: ignore[assignment]
    super_class: np.ndarray = ann["merged_labels"]["super_class"]  # type: ignore[index]
    n_neurons = int(ann["n_neurons"])  # type: ignore[arg-type]
    print(f"annotations in {time.time()-t0:.1f}s; coverage: {json.dumps(_json_safe({k: v['coverage_frac'] for k, v in ann['coverage'].items()}))}", flush=True)
    print(f"nodes columns in-VM: {nodes_columns}", flush=True)
    print(f"springer info in-VM: {ann['springer_info']}", flush=True)

    # -- connections -------------------------------------------------------------
    import pandas as pd

    t0 = time.time()
    conn = pd.read_parquet(data_dir / "connections.parquet", columns=["pre", "post", "syn_count", "gaba"])
    pre = _map_root_ids(conn["pre"].to_numpy(dtype=np.int64), root_ids)
    post = _map_root_ids(conn["post"].to_numpy(dtype=np.int64), root_ids)
    syn = conn["syn_count"].to_numpy(dtype=np.float32)
    gaba = np.clip(np.nan_to_num(conn["gaba"].to_numpy(dtype=np.float32), nan=0.0), 0.0, 1.0)
    del conn
    gc.collect()
    weights = (syn * np.float32(args.weight_base_mv) * (1.0 - 2.0 * gaba) * np.float32(args.weight_mult)).astype(np.float32)
    n_connection_pairs = int(pre.shape[0])
    load_s = time.time() - t0
    print(f"loaded {n_neurons} neurons, {pre.shape[0]} pairs in {load_s:.1f}s", flush=True)

    data = ConnectomeData(
        pre=pre, post=post, weights=weights,
        positions=np.zeros((n_neurons, 3), dtype=np.float32),  # xyz unused by Track 5
        cell_types=super_class, neuron_ids=root_ids.astype(str),
    )
    del pre, post, weights, syn, gaba
    gc.collect()
    engine = ConnectomeEngine(data, device=device, mode="lif", seed=args.seed)
    del data
    gc.collect()

    # -- episode plan + dataset memmap -------------------------------------------
    plan = build_episode_plan(args.seed)
    spe = samples_per_episode(args.collect_steps, args.warmup_steps, args.window_steps, args.stride_steps)
    total_samples = len(plan) * spe
    print(f"plan: {len(plan)} episodes x {spe} samples = {total_samples} samples (full {n_neurons} dims, float16)", flush=True)
    rates_path = work / "rates.npy"
    rates = np.lib.format.open_memmap(rates_path, mode="w+", dtype=np.float16, shape=(total_samples, n_neurons))
    row_episode = np.full(total_samples, -1, dtype=np.int32)
    row_is_val = np.zeros(total_samples, dtype=bool)
    pools = {cls: np.flatnonzero(super_class == cls) for cls in ("sensory", "optic", "central", "descending", "motor")}
    motor_pool = np.flatnonzero(np.isin(super_class, ["descending", "motor"]))
    print(f"pools: " + ", ".join(f"{k}={v.size}" for k, v in pools.items()) + f", motor_pool={motor_pool.size}", flush=True)
    window_s = args.window_steps * engine.dt_ms / 1000.0

    def make_channel_vecs(rng: np.random.Generator, condition: str) -> dict[str, object]:
        vecs: dict[str, object] = {}
        for ch, pool_name in CHANNEL_POOLS.items():
            pool = pools[pool_name]
            idx = rng.choice(pool, size=min(args.per_channel, pool.size), replace=False).astype(np.int64)
            v = torch.zeros(n_neurons, dtype=torch.float32, device=device)
            v.index_add_(0, torch.as_tensor(idx, dtype=torch.long, device=device), torch.full((idx.size,), float(args.sensory_gain), dtype=torch.float32, device=device))
            vecs[ch] = v
        perm = rng.permutation(motor_pool)
        for ci, subset in enumerate(np.array_split(perm, 5)):
            v = torch.zeros(n_neurons, dtype=torch.float32, device=device)
            if subset.size:
                v.index_add_(0, torch.as_tensor(subset, dtype=torch.long, device=device), torch.full((subset.size,), float(args.motor_gain), dtype=torch.float32, device=device))
            vecs[f"motor::{ci}"] = v
        vecs["__motor_subsets__"] = [s.astype(np.int64) for s in np.array_split(perm, 5)]
        if condition == "spontaneous_bg":
            idx = rng.choice(n_neurons, size=512, replace=False).astype(np.int64)
            v = torch.zeros(n_neurons, dtype=torch.float32, device=device)
            v.index_add_(0, torch.as_tensor(idx, dtype=torch.long, device=device), torch.full((idx.size,), 6.0, dtype=torch.float32, device=device))
            vecs["__bg__"] = v
        return vecs

    from flybrain.arena import MOTOR_CHANNELS

    motor_index = {name: i for i, name in enumerate(MOTOR_CHANNELS)}
    episode_log: list[dict[str, object]] = []
    row = 0
    t_sim = time.time()
    total_steps = 0
    for ep in plan:
        rng = np.random.default_rng(int(ep["channel_seed"]))
        vecs = make_channel_vecs(rng, str(ep["condition"]))
        jitter = float(ep["gain_jitter"])
        engine.reset()
        cum = torch.zeros(n_neurons, dtype=torch.long, device=device)
        snaps: deque = deque(maxlen=args.window_steps // args.stride_steps + 1)
        ext = torch.zeros(n_neurons, dtype=torch.float32, device=device)
        ep_spikes = torch.zeros((), dtype=torch.long, device=device)
        ep_rows0 = row
        for elapsed in range(1, args.collect_steps + 1):
            if (elapsed - 1) % args.stride_steps == 0:
                sensory, motor = condition_values(str(ep["condition"]), elapsed / args.collect_steps, elapsed)
                ext = torch.zeros(n_neurons, dtype=torch.float32, device=device)
                for ch, val in sensory.items():
                    if val != 0.0:
                        ext = ext + vecs[ch] * (float(val) * jitter)  # type: ignore[operator]
                for mname, val in motor.items():
                    if val != 0.0:
                        ext = ext + vecs[f"motor::{motor_index[mname]}"] * (float(val) * jitter)  # type: ignore[operator]
                if "__bg__" in vecs:
                    ext = ext + vecs["__bg__"]  # type: ignore[operator]
            spikes, _v = engine.step(ext)
            cum += spikes.to(torch.long)
            if elapsed > args.warmup_steps:
                ep_spikes += spikes.sum()
            total_steps += 1
            if elapsed % args.stride_steps == 0:
                snaps.append(cum.clone())
                if elapsed >= args.warmup_steps + args.window_steps:
                    if len(snaps) < args.window_steps // args.stride_steps + 1:
                        raise RuntimeError("snapshot deque shorter than window (internal bug)")
                    rate = (snaps[-1] - snaps[0]).float() / float(window_s)
                    rates[row] = rate.detach().cpu().numpy().astype(np.float16)
                    row_episode[row] = int(ep["episode_idx"])
                    row_is_val[row] = bool(ep["is_val"])
                    row += 1
        rates.flush()
        ep_spikes_cpu = int(ep_spikes.item()) if device.type == "cuda" else int(ep_spikes)
        collect_n = args.collect_steps - args.warmup_steps
        episode_log.append(
            {
                **ep,
                "samples": int(row - ep_rows0),
                "mean_active_fraction": ep_spikes_cpu / max(1, collect_n * n_neurons),
                "spikes_during_collect": ep_spikes_cpu,
            }
        )
        if (int(ep["episode_idx"]) + 1) % 10 == 0 or ep["episode_idx"] == 0:
            el = time.time() - t_sim
            print(f"ep {ep['episode_idx']}/{len(plan)-1} {ep['condition']} rows={row} steps/s={total_steps/max(el,1e-9):.1f} active={episode_log[-1]['mean_active_fraction']:.4f}", flush=True)
    sim_s = time.time() - t_sim
    assert row == total_samples, f"row count {row} != planned {total_samples}"
    rates.flush()
    del rates
    gc.collect()
    active_all = [float(e["mean_active_fraction"]) for e in episode_log]
    print(f"simulation done: {total_steps} steps in {sim_s:.1f}s ({total_steps/sim_s:.1f} steps/s), mean active frac {np.mean(active_all):.4f}", flush=True)
    if float(np.mean(active_all)) > 0.5:
        raise RuntimeError(f"pathological saturation: mean active fraction {np.mean(active_all):.3f} > 0.5")

    # -- annotations sidecar + npz archive -----------------------------------------
    ann_arrays: dict[str, object] = {"root_ids": root_ids.astype(np.int64), "side": ann["side"]}
    for field, arr in ann["merged_labels"].items():  # type: ignore[union-attr]
        ann_arrays[f"label_{field}"] = np.asarray(arr).astype(str)
    np.savez(work / "annotations.npz", **ann_arrays)  # type: ignore[arg-type]
    np.savez(work / "rows.npz", row_episode=row_episode, row_is_val=row_is_val)
    t0 = time.time()
    mm = np.load(rates_path, mmap_mode="r")
    np.savez(work / "dataset.npz", rates=mm, row_episode=row_episode, row_is_val=row_is_val)
    del mm
    savez_s = time.time() - t0
    print(f"dataset.npz written in {savez_s:.1f}s", flush=True)

    collect_metrics = {
        "provenance": provenance,
        "hash_seconds": hash_s,
        "load_seconds": load_s,
        "sim_seconds": sim_s,
        "savez_seconds": savez_s,
        "total_wall_seconds": time.time() - t_start,
        "n_neurons": n_neurons,
        "n_connection_pairs": n_connection_pairs,
        "weight_mult": args.weight_mult,
        "weight_base_mv": args.weight_base_mv,
        "sensory_gain": args.sensory_gain,
        "motor_gain": args.motor_gain,
        "window_steps": args.window_steps,
        "window_ms": args.window_steps * 1.0,
        "stride_steps": args.stride_steps,
        "warmup_steps": args.warmup_steps,
        "collect_steps_per_episode": args.collect_steps,
        "samples_per_episode": spe,
        "n_episodes": len(plan),
        "n_val_episodes": int(sum(1 for e in plan if e["is_val"])),
        "dataset": {
            "n_samples": int(total_samples),
            "n_train": int((~row_is_val).sum()),
            "n_val": int(row_is_val.sum()),
            "dims": n_neurons,
            "dtype": "float16",
            "unit": "spike rate Hz over 20ms window",
            "rates_npy_bytes": (work / "rates.npy").stat().st_size,
            "dataset_npz_bytes": (work / "dataset.npz").stat().st_size,
        },
        "sim_steps_total": total_steps,
        "sim_steps_per_second": total_steps / sim_s,
        "mean_active_fraction": float(np.mean(active_all)),
        "nodes_columns": nodes_columns,
        "springer_info": ann["springer_info"],
        "label_coverage": ann["coverage"],
        "label_merge_log": ann["merge_log"],
        "primary_taxonomy": "super_class",
        "episode_plan": plan,
        "episode_log": episode_log,
        "software": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
                     "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"},
    }
    _write_json(work / "collect_metrics.json", collect_metrics)
    print(json.dumps(_json_safe({"dataset": collect_metrics["dataset"], "sim_steps_per_second": collect_metrics["sim_steps_per_second"], "mean_active_fraction": collect_metrics["mean_active_fraction"]})), flush=True)
    print("COLLECT_DONE", flush=True)


def _open_dataset(work: Path):
    mm = np.load(work / "rates.npy", mmap_mode="r")
    rows = np.load(work / "rows.npz")
    return mm, rows["row_episode"], rows["row_is_val"].astype(bool)


def _dataset_mean(mm, idx: np.ndarray, chunk: int = 256) -> np.ndarray:
    acc = np.zeros(mm.shape[1], dtype=np.float64)
    for s in range(0, idx.shape[0], chunk):
        sel = idx[s : s + chunk]
        acc += np.asarray(mm[sel], dtype=np.float32).sum(axis=0, dtype=np.float64)
    return (acc / max(1, idx.shape[0])).astype(np.float32)


def _eval_mse(torch, model, mm, idx: np.ndarray, device, k_override: Optional[int], batch: int = 512, center: Optional[np.ndarray] = None):
    """MSE (Hz^2) and SSE/SST-style R2 vs ``center`` (default: model's pre-bias predictor)."""
    sse = 0.0
    sst = 0.0
    n = 0
    model.eval()
    with torch.no_grad():
        for s in range(0, idx.shape[0], batch):
            sel = idx[s : s + batch]
            x = torch.as_tensor(np.asarray(mm[sel], dtype=np.float32), device=device)
            recon, _h, _p = model(x, k_override=k_override)
            base = model.pre_bias if center is None else torch.as_tensor(center, device=device)
            sse += float(torch.sum((recon - x) ** 2).item())
            sst += float(torch.sum((x - base) ** 2).item())
            n += int(x.numel())
    mse = sse / max(1, n)
    return {"mse_hz2": mse, "rmse_hz": math.sqrt(mse), "r2_vs_pre_bias_predictor": (1.0 - sse / sst) if sst > 0 else 0.0, "n_elements": n}


def phase_train(args: argparse.Namespace) -> None:
    import torch

    t_start = time.time()
    work = Path(args.work_dir)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    mm, _row_ep, is_val = _open_dataset(work)
    n_train = int((~is_val).sum())
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    print(f"dataset {mm.shape} {mm.dtype}; train={n_train} val={val_idx.size}", flush=True)
    mean = _dataset_mean(mm, train_idx)
    print(f"train mean rate: overall={float(mean.mean()):.3f}Hz frac>0={float(np.mean(mean>0)):.3f} max={float(mean.max()):.1f}", flush=True)

    total_mem = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
    hidden = int(args.hidden_dim)
    if total_mem > 0:
        # Peak ~= fp32 param (4B) + grad (4B) + Adam m/v (8B) + bf16 autocast
        # cast copy (2B) = 18 B/param, plus a 2.5 GB reserve for activations /
        # fragmentation. Largest multiple of 512 within 88% of VRAM. (8192 was
        # tried first and OOM-est at the Adam step: 18*139255*8192=20.5GB +
        # activations exceeds the ~22GiB usable on an L4.)
        budget = 0.88 * total_mem - 2_500_000_000
        fitted = int(budget // (18 * mm.shape[1] * 512)) * 512
        hidden = max(512, min(hidden, fitted))
    print(f"chosen hidden_dim={hidden} (requested {args.hidden_dim}); est. peak {18*mm.shape[1]*hidden/1e9:.1f}GB + 2.5GB reserve of {total_mem/1e9:.1f}GB VRAM", flush=True)

    def run_training(hdim: int) -> dict[str, object]:
        TopKSAE = make_sae_class(torch)
        rng = np.random.default_rng(args.seed)
        # data-sample init, column-chunked GPU->avoid a full CPU copy
        w_gpu = torch.empty((mm.shape[1], hdim), dtype=torch.float32, device=device)
        init_rows = rng.choice(train_idx, size=hdim, replace=True)
        for s in range(0, hdim, 512):
            rows = init_rows[s : s + 512]
            block = torch.as_tensor(np.asarray(mm[rows], dtype=np.float32), device=device) - torch.as_tensor(mean, device=device)
            block = block.t().contiguous()  # (d, chunk)
            norms = torch.linalg.norm(block, dim=0, keepdim=True).clamp_min(1e-8)
            w_gpu[:, s : s + block.shape[1]] = block / norms
        del block
        model = TopKSAE(w_gpu, torch.as_tensor(mean, device=device), k=args.k).to(device)
        del w_gpu
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        steps_per_epoch = int(math.ceil(train_idx.size / args.batch_size))
        total_steps = steps_per_epoch * args.epochs
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda st: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, st / max(1, total_steps))))
        )
        val_probe = val_idx[: args.val_probe_rows]
        history: list[dict[str, object]] = []
        step = 0
        for epoch in range(args.epochs):
            perm = rng.permutation(train_idx)
            model.train()
            ep_loss, ep_n = 0.0, 0
            for s in range(0, perm.shape[0], args.batch_size):
                sel = perm[s : s + args.batch_size]
                x = torch.as_tensor(np.asarray(mm[sel], dtype=np.float32), device=device)
                recon, _h, _p = model(x)
                loss = torch.mean((recon - x) ** 2)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                sched.step()
                with torch.no_grad():  # tied decoder columns -> unit norm
                    model.W.data.div_(torch.linalg.norm(model.W.data, dim=0, keepdim=True).clamp_min(1e-8))
                ep_loss += float(loss.item()) * x.shape[0]
                ep_n += int(x.shape[0])
                step += 1
            val_mse = _eval_mse(torch, model, mm, val_probe, device, None)["mse_hz2"]
            rec = {"epoch": epoch, "train_mse_hz2": ep_loss / max(1, ep_n), "val_probe_mse_hz2": val_mse, "lr": float(opt.param_groups[0]["lr"])}
            history.append(rec)
            print(f"epoch {epoch} train_mse={rec['train_mse_hz2']:.2f} val_probe_mse={val_mse:.2f} lr={rec['lr']:.2e}", flush=True)
        # chunked fp32 CPU checkpoint
        w_cpu = torch.empty_like(model.W.data, device="cpu")
        for s in range(0, hdim, 1024):
            w_cpu[:, s : s + 1024] = model.W.data[:, s : s + 1024].detach().cpu()
        ckpt = {
            "W_cpu": w_cpu,
            "b_enc": model.b_enc.detach().cpu(),
            "pre_bias": model.pre_bias.detach().cpu(),
            "hidden_dim": hdim,
            "k": args.k,
            "config": {"lr": args.lr, "batch_size": args.batch_size, "epochs": args.epochs, "seed": args.seed,
                       "tied_weights": True, "optimizer": "AdamW", "clip_grad_norm": 10.0,
                       "renorm_decoder_columns_each_step": True, "init": "data-sample columns, unit norm"},
            "history": history,
            "train_mean": mean,
            "wall_seconds": time.time() - t_start,
        }
        torch.save(ckpt, work / "sae_checkpoint.pt")
        print(f"checkpoint saved ({(work/'sae_checkpoint.pt').stat().st_size} bytes)", flush=True)
        del w_cpu, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return ckpt

    # Retry OUTSIDE the except block: inside it, the exception traceback keeps
    # the failed run's frame (and its GPU tensors) alive, so a retry there
    # OOMs immediately. Letting the except exit releases the traceback first.
    oom_failed = False
    try:
        ckpt = run_training(hidden)
    except torch.cuda.OutOfMemoryError:
        oom_failed = True
    if oom_failed:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        hidden2 = int(hidden // 2)
        print(f"OOM during training at hidden={hidden}; retrying with hidden={hidden2}", flush=True)
        if hidden2 < 512:
            raise RuntimeError("SAE training OOM even at minimal hidden size")
        ckpt = run_training(hidden2)
        hidden = hidden2
    print(f"TRAIN_DONE hidden={hidden} wall={time.time()-t_start:.1f}s ckpt_bytes={(work/'sae_checkpoint.pt').stat().st_size}", flush=True)


def phase_analyze(args: argparse.Namespace) -> None:
    import torch

    t_start = time.time()
    work = Path(args.work_dir)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    mm, row_ep, is_val = _open_dataset(work)
    ann = np.load(work / "annotations.npz", allow_pickle=False)
    root_ids = ann["root_ids"]
    collect = json.loads((work / "collect_metrics.json").read_text())
    ckpt = torch.load(work / "sae_checkpoint.pt", map_location="cpu", weights_only=False)
    TopKSAE = make_sae_class(torch)
    model = TopKSAE(ckpt["W_cpu"].to(device), ckpt["pre_bias"].to(device), k=int(ckpt["k"])).to(device)
    with torch.no_grad():
        model.b_enc.copy_(ckpt["b_enc"].to(device))
    model.eval()
    hidden = int(ckpt["hidden_dim"])
    k_trained = int(ckpt["k"])
    ckpt.pop("W_cpu", None)  # free the multi-GB CPU copy; GPU model holds its clone
    gc.collect()
    print(f"[t+{time.time()-t_start:.0f}s] loaded SAE hidden={hidden} k={k_trained}", flush=True)

    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    val_mean = _dataset_mean(mm, val_idx)
    print(f"[t+{time.time()-t_start:.0f}s] val mean computed ({val_idx.size} rows)", flush=True)

    # ---- (c) reconstruction: trained k + thresholding sweep (no retrain) -----
    # exact global SST vs val mean (streaming) for standard R2
    sst = 0.0
    for s in range(0, val_idx.size, 512):
        block = np.asarray(mm[val_idx[s : s + 512]], dtype=np.float32)
        sst += float(np.sum((block - val_mean) ** 2))
    n_elem_val = int(val_idx.size) * int(mm.shape[1])
    print(f"[t+{time.time()-t_start:.0f}s] val SST computed", flush=True)
    # single pass over val batches (dataset is a 6 GB memmap; avoid 4 re-reads):
    # every k in the sweep + the pre-bias (mean-only) baseline from each batch.
    sweep_ks = sorted({max(1, k_trained // 2), k_trained, 2 * k_trained})
    sse_by_k: dict[int, float] = {kk: 0.0 for kk in sweep_ks}
    sse_base = 0.0
    with torch.no_grad():
        for s in range(0, val_idx.size, 512):
            sel = val_idx[s : s + 512]
            x = torch.as_tensor(np.asarray(mm[sel], dtype=np.float32), device=device)
            sse_base += float(torch.sum((x - model.pre_bias) ** 2).item())
            for kk in sweep_ks:
                recon, _h, _p = model(x, k_override=kk)
                sse_by_k[kk] += float(torch.sum((recon - x) ** 2).item())
    recon_by_k: dict[str, object] = {}
    for kk in sweep_ks:
        mse = sse_by_k[kk] / max(1, n_elem_val)
        recon_by_k[str(kk)] = {
            "mse_hz2": mse,
            "rmse_hz": math.sqrt(mse),
            "r2_vs_val_mean": (1.0 - sse_by_k[kk] / sst) if sst > 0 else None,
            "r2_vs_pre_bias_predictor": (1.0 - sse_by_k[kk] / sse_base) if sse_base > 0 else None,
        }
        print(f"[t+{time.time()-t_start:.0f}s] recon k={kk}: MSE={mse:.2f} Hz^2 RMSE={math.sqrt(mse):.2f}Hz R2_vs_valmean={recon_by_k[str(kk)]['r2_vs_val_mean']:.4f}", flush=True)  # type: ignore[union-attr]
    base = {
        "mse_hz2": sse_base / max(1, n_elem_val),
        "rmse_hz": math.sqrt(sse_base / max(1, n_elem_val)),
        "r2_vs_val_mean": (1.0 - sse_base / sst) if sst > 0 else None,
        "r2_vs_pre_bias_predictor": 0.0,
        "n_elements": n_elem_val,
    }
    print(f"[t+{time.time()-t_start:.0f}s] mean-only baseline MSE={base['mse_hz2']:.2f} Hz^2", flush=True)

    # ---- feature mean activations over all rows -------------------------------
    act_sum = torch.zeros(hidden, dtype=torch.float64, device=device)
    all_idx = np.arange(mm.shape[0])
    with torch.no_grad():
        for s in range(0, all_idx.size, 512):
            sel = all_idx[s : s + 512]
            x = torch.as_tensor(np.asarray(mm[sel], dtype=np.float32), device=device)
            _r, h, _p = model(x)
            act_sum += h.sum(dim=0).double()
    mean_act = (act_sum / max(1, all_idx.size)).float()  # (hidden,)
    dead_feat = (act_sum <= 0).cpu().numpy()
    print(f"[t+{time.time()-t_start:.0f}s] dead features (never active on all rows): {int(dead_feat.sum())}/{hidden}", flush=True)

    # ---- per-neuron top feature by contribution mean_act_j * W_dec[j,i] --------
    n = int(mm.shape[1])
    top_feature = np.zeros(n, dtype=np.int64)
    top_loading = np.zeros(n, dtype=np.float32)
    top_contrib = np.zeros(n, dtype=np.float32)
    mean_rates = ckpt["train_mean"].astype(np.float32)
    engaged = mean_rates > 0  # ever-active in train rows (train-mean rate > 0)
    w_gpu = model.W.data  # (n, hidden), decoder = W.T so W_dec[j,i] = W[i,j]
    with torch.no_grad():
        for s in range(0, n, 2048):
            blk = w_gpu[s : s + 2048] * mean_act.unsqueeze(0)  # (chunk, hidden) contributions
            vals, idx = torch.max(blk, dim=1)
            top_feature[s : s + blk.shape[0]] = idx.cpu().numpy()
            top_contrib[s : s + blk.shape[0]] = vals.cpu().numpy()
            rows_block = w_gpu[s : s + blk.shape[0]]
            top_loading[s : s + blk.shape[0]] = rows_block.gather(1, idx.unsqueeze(1)).squeeze(1).cpu().numpy()
    print(f"[t+{time.time()-t_start:.0f}s] engaged neurons (train mean rate > 0): {int(engaged.sum())}/{n} ({engaged.mean():.3f})", flush=True)

    # ---- (a)+(b) per taxonomy ---------------------------------------------------
    taxonomies: dict[str, object] = {}
    export_feature_meta: dict[str, object] = {}
    for field in ("super_class", "cell_type", "hemibrain_type"):
        key = f"label_{field}"
        if key not in ann.files:
            continue
        labels = ann[key].astype(str)
        cov = _coverage(labels)
        valid_lab = label_valid_mask(labels)
        mask = engaged & valid_lab
        if int(mask.sum()) < 100:
            taxonomies[field] = {"coverage": cov, "note": "too few covered engaged neurons; skipped"}
            continue
        _enc, _classes = _encode(labels[mask])
        class_names = sorted(np.unique(labels[mask]).tolist())
        # No class cap: cell_type has ~5.6k distinct labels (many singletons);
        # the contingency (hidden x n_classes) handles this directly.
        cidx = {c: i for i, c in enumerate(class_names)}
        lab_codes = np.array([cidx.get(str(x), -1) for x in labels[mask].tolist()], dtype=np.int64)
        feat_codes = top_feature[mask]
        cont = np.zeros((hidden, len(class_names)), dtype=np.float64)
        np.add.at(cont, (feat_codes, lab_codes), 1.0)
        # loading-weighted contingency: |top_loading| of each engaged neuron
        wcont = np.zeros_like(cont)
        np.add.at(wcont, (feat_codes, lab_codes), np.abs(top_loading[mask]).astype(np.float64))
        pstats = purity_stats_from_contingency(cont, class_names, weights_cont=wcont)
        nmi = normalized_mutual_info(lab_codes, feat_codes)
        ari = adjusted_rand_index(lab_codes, feat_codes)
        sm = split_merge_stats(cont, class_names) if len(class_names) <= 64 else {"per_class_split": {}, "merge": {}, "note": "per-class table omitted for >64 classes; see contingency-derived fields"}
        assigned_all = np.bincount(top_feature, minlength=hidden)
        entry: dict[str, object] = {
            "coverage": cov,
            "n_classes_used": len(class_names),
            "n_neurons_evaluated": int(mask.sum()),
            "nmi_topfeature_vs_label": nmi,
            "ari_topfeature_vs_label": ari,
            "purity_summary_live_features": pstats.get("purity_summary"),
            "mono_entropy_summary_live_features": pstats.get("mono_entropy_summary"),
            "n_live_features": pstats["n_live_features"],
            "largest_class_baseline_frac": sm.get("largest_class_baseline"),
            "split_merge": sm,
            "class_names": class_names if len(class_names) <= 64 else class_names[:64],
            "dominant_per_feature": pstats["dominant_class"],
            "purity_per_feature": [None if (isinstance(v, float) and math.isnan(v)) else float(v) for v in pstats["purity"]],  # type: ignore[union-attr]
            "weighted_purity_per_feature": [None if (isinstance(v, float) and math.isnan(v)) else float(v) for v in pstats.get("weighted_purity", [])],  # type: ignore[union-attr]
            "entropy_norm_per_feature": [float(v) for v in pstats["entropy_norm"]],  # type: ignore[union-attr]
            "assigned_engaged_per_feature": [int(v) for v in pstats["assigned"]],  # type: ignore[union-attr]
            "assigned_all_per_feature": [int(v) for v in assigned_all.tolist()],
        }
        taxonomies[field] = entry
        if field == "super_class":
            export_feature_meta = entry
        print(f"[{field}] cov={cov['coverage_frac']:.3f} classes={len(class_names)} N={int(mask.sum())} NMI={nmi:.4f} ARI={ari:.4f} mean_purity={entry['purity_summary_live_features']}", flush=True)  # type: ignore[union-attr]

    # dominant cell_type per feature (secondary, for export) if available
    dom_cell_type: list[object] = [None] * hidden
    if "cell_type" in taxonomies:
        dom_cell_type = list(taxonomies["cell_type"]["dominant_per_feature"])  # type: ignore[index]

    print(f"[t+{time.time()-t_start:.0f}s] taxonomies done; building viewer export", flush=True)
    # ---- viewer-compatible export (<10 MB) --------------------------------------
    super_purity = export_feature_meta.get("purity_per_feature", [None] * hidden) if export_feature_meta else [None] * hidden
    super_wpurity = export_feature_meta.get("weighted_purity_per_feature", [None] * hidden) if export_feature_meta else [None] * hidden
    super_entn = export_feature_meta.get("entropy_norm_per_feature", [None] * hidden) if export_feature_meta else [None] * hidden
    super_dom = export_feature_meta.get("dominant_per_feature", [None] * hidden) if export_feature_meta else [None] * hidden
    super_assigned = export_feature_meta.get("assigned_engaged_per_feature", [0] * hidden) if export_feature_meta else [0] * hidden
    assigned_all = np.bincount(top_feature, minlength=hidden)
    features_list: list[dict[str, object]] = []
    for j in range(hidden):
        features_list.append(
            {
                "feature_id": j,
                "dominant_super_class": super_dom[j],
                "dominant_cell_type": dom_cell_type[j] if j < len(dom_cell_type) else None,
                "purity_super_class": (None if super_purity[j] is None else round(float(super_purity[j]), 4)),
                "weighted_purity_super_class": (None if super_wpurity[j] is None else round(float(super_wpurity[j]), 4)),
                "entropy_norm_super_class": (None if super_entn[j] is None else round(float(super_entn[j]), 4)),
                "monosemanticity": (None if super_purity[j] is None else round(float(super_purity[j]), 4)),
                "mean_activation": round(float(mean_act[j].item()), 4),
                "assigned_engaged": int(super_assigned[j]),
                "assigned_all": int(assigned_all[j]),
                "dead": bool(dead_feat[j]),
            }
        )
    metrics_summary = {
        "hidden_dim": hidden,
        "k_trained": k_trained,
        "k_sweep_recon": recon_by_k,
        "mean_only_mse_hz2": base["mse_hz2"],
        "dead_features": int(dead_feat.sum()),
    }
    for field, entry in taxonomies.items():  # type: ignore[union-attr]
        if isinstance(entry, dict) and "nmi_topfeature_vs_label" in entry:
            metrics_summary[f"{field}_nmi"] = entry["nmi_topfeature_vs_label"]
            metrics_summary[f"{field}_ari"] = entry["ari_topfeature_vs_label"]
            metrics_summary[f"{field}_coverage_frac"] = entry["coverage"]["coverage_frac"]  # type: ignore[index]

    payload: dict[str, object] = {
        "schema": "flybrain.track5_sae_features.v1",
        "frame_version": 1,
        "note": (
            "Track 5 TopK SAE companion to reports/sample-frames.json (same conventions: "
            "dense neuron order aligned with root_ids, exact root_id digits). Join neurons to "
            "sample-frames.json on root_id (or dense index) to colour points by top SAE feature / "
            "its dominant cell type. NOT a frame artifact: no frames/intensities fields."
        ),
        "n_neurons": n,
        "n_neurons_total": n,
        "n_features": hidden,
        "k_trained": k_trained,
        "neuron_order": "dense index 0..n-1 = row order of HF nodes.parquet; root_ids/top_feature/top_loading aligned elementwise",
        "root_ids": [int(x) for x in root_ids.tolist()],
        "top_feature": [int(x) for x in top_feature.tolist()],
        "top_loading": [round(float(x), 4) for x in top_loading.tolist()],
        "top_contribution": [round(float(x), 4) for x in top_contrib.tolist()],
        "features": features_list,
        "label_taxonomies": {
            f: {
                "coverage_frac": taxonomies[f]["coverage"]["coverage_frac"],  # type: ignore[index]
                "n_distinct_valid": taxonomies[f]["coverage"]["n_distinct_valid"],  # type: ignore[index]
                "n_classes_used": taxonomies[f].get("n_classes_used"),  # type: ignore[union-attr]
                "primary": f == "super_class",
            }
            for f in taxonomies
        },
        "metrics_summary": metrics_summary,
        "provenance": collect.get("provenance"),
        "viewer_usage": "Per neuron: top_feature (feature id) + top_loading (signed decoder loading W_dec[feature, neuron]) + top_contribution (mean_activation x loading). Per feature: dominant_super_class/dominant_cell_type + purity/monosemanticity + mean_activation + assigned counts. Engaged-neuron assignment used for purity; see track5 report for definitions.",
    }
    text = json.dumps(payload, separators=(",", ":"))
    size = len(text.encode("utf-8"))
    if size > 9_500_000:  # drop root_ids + top_contribution first (optional per brief)
        payload.pop("root_ids", None)
        payload.pop("top_contribution", None)
        payload["note"] += " [root_ids/top_contribution omitted to stay <10MB; dense index order retained]"
        text = json.dumps(payload, separators=(",", ":"))
        size = len(text.encode("utf-8"))
    assert size < 10_000_000, f"export too large: {size} bytes"
    out_path = work / "sae-features.json"
    out_path.write_text(text, encoding="utf-8")
    print(f"wrote {out_path} ({size} bytes)", flush=True)

    # simple web-contract-style validation (mirrors web/js/data.js checks, adapted)
    v = validate_export(out_path)
    print(f"export validation: {v}", flush=True)
    assert v["ok"], v

    metrics = {
        "sae_config": {
            "hidden_dim": hidden,
            "k_trained": k_trained,
            "history": ckpt.get("history"),
            "checkpoint_bytes": (work / "sae_checkpoint.pt").stat().st_size,
            "dead_features_never_active_all_rows": int(dead_feat.sum()),
            "tied_weights": True,
            "activation": "TopK(k) on pre-activations then ReLU",
            "n_engaged_neurons": int(engaged.sum()),
            "frac_engaged": float(engaged.mean()),
        },
        "reconstruction_val": {"by_k": recon_by_k, "mean_only_baseline": base, "n_val_rows": int(val_idx.size)},
        "taxonomies": {f: {kk: vv for kk, vv in e.items() if kk not in ("purity_per_feature", "weighted_purity_per_feature", "entropy_norm_per_feature", "dominant_per_feature", "assigned_engaged_per_feature", "assigned_all_per_feature")} if isinstance(e, dict) else e for f, e in taxonomies.items()},
        "export": {"path_in_vm": str(out_path), "bytes": size, "validation": v},
        "dataset": collect.get("dataset"),
        "provenance": collect.get("provenance"),
        "wall_seconds_analyze": time.time() - t_start,
        "train_wall_seconds": ckpt.get("wall_seconds"),
        "software": {"python": platform.python_version(), "torch": torch.__version__},
    }
    _write_json(work / "track5_metrics.json", metrics)
    print("ANALYZE_DONE", flush=True)


def validate_export(path: Path) -> dict[str, object]:
    """Stdlib-only check in the spirit of web/js/data.js loadFlybrain."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    n = int(data["n_neurons_total"])
    ok = True
    checks: dict[str, bool] = {}
    checks["schema"] = str(data.get("schema", "")).startswith("flybrain.track5_sae_features.")
    checks["top_feature_len"] = len(data.get("top_feature", [])) == n
    checks["top_loading_len"] = len(data.get("top_loading", [])) == n
    checks["root_ids_len_or_absent"] = ("root_ids" not in data) or len(data["root_ids"]) == n
    checks["features_len"] = len(data.get("features", [])) == int(data.get("n_features", -1))
    checks["feature_ids_in_range"] = all(0 <= int(x) < int(data["n_features"]) for x in data["top_feature"])
    checks["loadings_finite"] = all(math.isfinite(float(x)) for x in data["top_loading"])
    checks["feature_fields"] = all(
        {"feature_id", "dominant_super_class", "purity_super_class", "monosemanticity", "mean_activation", "dead"} <= set(f)
        for f in data["features"]
    )
    ok = all(checks.values())
    return {"ok": ok, "checks": checks, "n_neurons": n, "n_features": int(data.get("n_features", 0)), "bytes": Path(path).stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["smoke", "collect", "train", "analyze", "all"], default="smoke")
    parser.add_argument("--data-dir", default="/content/flywire-hf")
    parser.add_argument("--work-dir", default="/content/track5")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weight-mult", type=float, default=0.1)
    parser.add_argument("--weight-base-mv", type=float, default=0.275)
    parser.add_argument("--sensory-gain", type=float, default=8.0)
    parser.add_argument("--motor-gain", type=float, default=8.0)
    parser.add_argument("--per-channel", type=int, default=256)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--collect-steps", type=int, default=1050)
    parser.add_argument("--window-steps", type=int, default=20)
    parser.add_argument("--stride-steps", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=8192)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-probe-rows", type=int, default=1024)
    args = parser.parse_args()
    # flybrain imports (VM only; PYTHONPATH must include repo src)
    if args.phase in ("collect", "all"):
        import sys

        sys.path.insert(0, "/content/flybrain/src")
    if args.phase == "smoke":
        phase_smoke(args)
    elif args.phase == "collect":
        phase_collect(args)
    elif args.phase == "train":
        phase_train(args)
    elif args.phase == "analyze":
        phase_analyze(args)
    elif args.phase == "all":
        phase_smoke(args)
        phase_collect(args)
        phase_train(args)
        phase_analyze(args)


if __name__ == "__main__":
    main()
