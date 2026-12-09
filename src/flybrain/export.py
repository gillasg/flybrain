"""Versioned frame-export contract for the 3D mech-interp viewer.

A "frame" is one timeline snapshot: neuron 3D positions (float32),
per-neuron region colours (uint8 RGB, derived deterministically from
region/cell-type names), per-neuron spike intensity (float32 in
[0, 1]), and a JSON-able arena state summary. ``export_frame`` builds
the dict, ``pack_frame`` serialises it to bytes (``np.savez`` payload),
and ``unpack_frame`` restores it losslessly.

Any field change bumps :data:`FRAME_VERSION`. ``FRAME_SCHEMA`` is the
machine-readable description viewers should code against.
"""

from __future__ import annotations

import hashlib
import io
import json
from typing import Optional, Union

import numpy as np

__all__ = [
    "FRAME_VERSION",
    "FRAME_SCHEMA",
    "frame_schema",
    "region_colors",
    "spike_intensities",
    "export_frame",
    "pack_frame",
    "unpack_frame",
    "frame_to_bytes",
    "frame_from_bytes",
]

#: Frame contract version. Bump on any breaking field change.
FRAME_VERSION = 1

FRAME_SCHEMA: dict[str, object] = {
    "frame_version": FRAME_VERSION,
    "fields": {
        "version": "int, FRAME_VERSION",
        "n_neurons": "int",
        "positions": "float32 (n,3) neuron xyz",
        "colors": "uint8 (n,3) RGB region colors, stable hash of region name",
        "intensities": "float32 (n,) in [0,1]; 1.0 on spike, else voltage-scaled",
        "regions": "str (n,) region / cell-type label per neuron",
        "arena": "JSON string: {position [x,y], heading, sensory_input [10], step}",
        "step": "int timeline step index",
        "meta": "JSON string: free-form provenance dict as JSON",
    },
    "packing": "np.savez archive: arrays stored natively, arena/meta as 0-d JSON strings",
}


def frame_schema() -> dict[str, object]:
    """Return a copy of the frame schema description."""
    return json.loads(json.dumps(FRAME_SCHEMA))


def region_colors(regions: Union[np.ndarray, list[str]]) -> np.ndarray:
    """Deterministic uint8 RGB per region name (stable across runs).

    Colour = first 3 bytes of md5(region name), lifted so no colour is
    near-black: ``128 + byte // 2`` keeps every channel in [128, 255]…255
    range [128..255], readable on a dark viewer background.
    """
    labels = [str(r) for r in np.asarray(regions).ravel().tolist()]
    out = np.empty((len(labels), 3), dtype=np.uint8)
    palette: dict[str, np.ndarray] = {}
    for i, label in enumerate(labels):
        if label not in palette:
            digest = hashlib.md5(label.encode("utf-8")).digest()
            palette[label] = np.array(
                [128 + digest[j] // 2 for j in range(3)], dtype=np.uint8
            )
        out[i] = palette[label]
    return out


def spike_intensities(
    spikes: Union[np.ndarray, list[bool]],
    voltages: Optional[np.ndarray] = None,
    v_rest: float = -52.0,
    v_th: float = -45.0,
) -> np.ndarray:
    """Per-neuron intensity in [0, 1]: 1.0 on spike, else scaled voltage.

    Without voltages, non-spiking neurons are 0.0. With voltages,
    intensity is ``clip((v - v_rest) / (v_th - v_rest), 0, 1)`` and
    spiking neurons are forced to 1.0.
    """
    s = np.asarray(spikes).ravel()
    if voltages is None:
        return s.astype(np.float32) * 1.0 if s.dtype != bool else s.astype(np.float32)
    v = np.asarray(voltages, dtype=np.float32).ravel()
    if v.shape[0] != s.shape[0]:
        raise ValueError("spikes and voltages must have equal length")
    span = float(v_th - v_rest) or 1.0
    inten = np.clip((v - v_rest) / span, 0.0, 1.0).astype(np.float32)
    inten[s.astype(bool)] = 1.0
    return inten


def _jsonable_arena(arena: Optional[dict]) -> dict[str, object]:
    if arena is None:
        return {}
    out: dict[str, object] = {}
    for key, val in dict(arena).items():
        if isinstance(val, np.ndarray):
            out[str(key)] = val.astype(float).tolist() if val.size != 1 else float(val.ravel()[0])
        elif isinstance(val, (np.floating, np.integer)):
            out[str(key)] = val.item()
        elif isinstance(val, (str, int, float, bool)) or val is None:
            out[str(key)] = val
        else:
            out[str(key)] = str(val)
    return out


def export_frame(state: dict) -> dict[str, object]:
    """Build a compact viewer frame from a simulation ``state`` dict.

    Required keys: ``positions`` ((n,3)), and spikes via ``spikes``
    (per-neuron bool/float) or ``voltages``. Optional: ``regions`` /
    ``cell_types`` (default ``"unknown"``), ``arena``, ``step``,
    ``meta``, ``v_rest``/``v_th`` for intensity scaling.
    """
    if "positions" not in state:
        raise KeyError("state must contain 'positions' (n,3)")
    positions = np.asarray(state["positions"], dtype=np.float32)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape (n,3), got {positions.shape}")
    n = int(positions.shape[0])
    regions_raw = state.get("regions", state.get("cell_types"))
    if regions_raw is None:
        regions = np.array(["unknown"] * n)
    else:
        regions = np.asarray(regions_raw).astype(str).ravel()
        if regions.shape[0] != n:
            raise ValueError("regions length must equal n_neurons")
    spikes = state.get("spikes")
    voltages = state.get("voltages")
    if spikes is None and voltages is None:
        raise KeyError("state must contain 'spikes' and/or 'voltages'")
    if spikes is None:
        spikes_arr = np.zeros(n, dtype=bool)
    else:
        spikes_arr = np.asarray(spikes).ravel()
        if spikes_arr.shape[0] != n:
            raise ValueError("spikes length must equal n_neurons")
    # If voltages are a (steps, n) history, take the last row.
    if voltages is not None:
        v_arr = np.asarray(voltages, dtype=np.float32)
        voltages = v_arr[-1] if v_arr.ndim == 2 else v_arr.ravel()
    intensities = spike_intensities(
        spikes_arr,
        voltages,  # type: ignore[arg-type]
        v_rest=float(state.get("v_rest", -52.0)),
        v_th=float(state.get("v_th", -45.0)),
    )
    return {
        "version": int(FRAME_VERSION),
        "n_neurons": n,
        "positions": np.ascontiguousarray(positions, dtype=np.float32),
        "colors": region_colors(regions),
        "intensities": intensities.astype(np.float32),
        "regions": regions,
        "arena": _jsonable_arena(state.get("arena")),
        "step": int(state.get("step", 0)),
        "meta": dict(state.get("meta", {})),
    }


def pack_frame(frame: dict) -> bytes:
    """Serialise a frame from :func:`export_frame` to bytes (npz)."""
    version = int(frame.get("version", FRAME_VERSION))
    if version != FRAME_VERSION:
        raise ValueError(
            f"unsupported frame version {version}; expected {FRAME_VERSION}"
        )
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        version=np.array([version], dtype=np.int64),
        n_neurons=np.array([int(frame["n_neurons"])], dtype=np.int64),
        step=np.array([int(frame.get("step", 0))], dtype=np.int64),
        positions=np.asarray(frame["positions"], dtype=np.float32),
        colors=np.asarray(frame["colors"], dtype=np.uint8),
        intensities=np.asarray(frame["intensities"], dtype=np.float32),
        regions=np.asarray(frame["regions"]).astype(str),
        arena_json=np.array(json.dumps(frame.get("arena", {}), sort_keys=True)),
        meta_json=np.array(json.dumps(frame.get("meta", {}), sort_keys=True)),
    )
    return buf.getvalue()


def unpack_frame(payload: bytes) -> dict[str, object]:
    """Deserialise bytes from :func:`pack_frame` back to a frame dict."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        version = int(z["version"][0])
        if version != FRAME_VERSION:
            raise ValueError(f"unsupported frame version {version}")
        return {
            "version": version,
            "n_neurons": int(z["n_neurons"][0]),
            "step": int(z["step"][0]),
            "positions": z["positions"].astype(np.float32),
            "colors": z["colors"].astype(np.uint8),
            "intensities": z["intensities"].astype(np.float32),
            "regions": z["regions"].astype(str),
            "arena": json.loads(str(z["arena_json"])),
            "meta": json.loads(str(z["meta_json"])),
        }


def frame_to_bytes(frame: dict) -> bytes:
    """Alias for :func:`pack_frame`."""
    return pack_frame(frame)


def frame_from_bytes(payload: bytes) -> dict[str, object]:
    """Alias for :func:`unpack_frame`."""
    return unpack_frame(payload)
