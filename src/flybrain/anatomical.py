"""Anatomical L/R sensory & motor wiring from real FlyWire annotations.

Builds sensory/motor channel -> neuron-index maps from *real* per-neuron
annotation columns (the SLOP011 ``nodes.parquet`` / Springer MOESM5 labels
schema), replacing the earlier random partitions of ``super_class`` pools:

* **Optic-lobe inputs (side-split)** — ``super_class == "optic"`` union
  ``cell_class == "visual"`` (retinal afferents, flow ``afferent``), split
  by the ``side`` column (``left`` / ``right``).
* **Olfactory projection neurons** — ``cell_class == "ALPN"`` (antennal-lobe
  projection neurons; ``cell_sub_class`` uniglomerular/multiglomerular).
  The receptor stage (``cell_class == "olfactory"``, ORNs) is reported in
  coverage but not wired, to avoid double-driving both stages.
* **Descending steering neurons** — ``super_class == "descending"`` whose
  ``cell_type`` or ``hemibrain_type`` starts with ``DN``. The named steering
  subset ``DNa01`` / ``DNa02`` / ``DNp09`` (matched in either column) is
  reported separately; ``oviDN*`` egg-laying types do *not* match the
  ``DN`` prefix rule and fall into the non-steering descending pool.
* **Dopaminergic / mushroom-body** — ``cell_class == "DAN"`` (dopaminergic
  modulatory neurons; ``top_nt == "dopamine"`` in the vast majority),
  ``cell_class == "Kenyon_Cell"`` and ``cell_class == "MBON"`` / ``"MBIN"``.

Everything is derived from the annotation arrays passed in. Columns that
are absent count as empty — a group whose defining column is missing (or
matches nothing) is returned empty and reported as 0 in ``coverage``;
neuron assignments are never fabricated. In particular, no available
annotation column encodes a *backward* or *stop* motor direction, so the
``backward`` and ``stop`` motor channels are honestly empty in run 1
(the benchmark's documented looming reflex still drives ``stop``).

For budget-matched comparisons against the random baseline, pools can be
capped per channel (``max_per_channel`` / ``max_per_motor``): a seeded,
deterministic subsample *within* the anatomical pool. The full uncapped
pools are always retained in :attr:`AnatomicalWiring.pools`/:attr:`coverage`.

This module is dependency-light (numpy only); annotation tables are
accepted as plain ``dict[str, array]`` so offline tests need no pandas.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Union

import numpy as np

__all__ = [
    "AnatomicalWiring",
    "NAMED_STEERING_DN",
    "build_anatomical_wiring",
    "dopamine_gain_vector",
    "load_node_annotations",
]

#: Named steering descending-neuron types searched in ``cell_type`` /
#: ``hemibrain_type`` (compared upper-cased).
NAMED_STEERING_DN = ("DNa01", "DNa02", "DNp09")
_NAMED_STEERING_UPPER = frozenset(t.upper() for t in NAMED_STEERING_DN)

#: Sensory / motor channel names (kept local to avoid a circular import
#: with ``flybrain.arena``; ``arena`` imports this module lazily).
SENSOR_CHANNELS = (
    "odor_0",
    "odor_1",
    "odor_2",
    "visual_looming",
    "visual_motion_left",
    "visual_motion_right",
    "proprio_heading_sin",
    "proprio_heading_cos",
    "touch",
    "goal_gradient",
)
MOTOR_CHANNELS = (
    "turn_left",
    "turn_right",
    "forward",
    "backward",
    "stop",
)

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "super_class": ("super_class", "superclass", "cell_types"),
    "cell_class": ("cell_class",),
    "cell_sub_class": ("cell_sub_class",),
    "cell_type": ("cell_type",),
    "hemibrain_type": ("hemibrain_type",),
    "side": ("side",),
    "top_nt": ("top_nt",),
    "top_nt_conf": ("top_nt_conf",),
    "flow": ("flow",),
    "nerve": ("nerve",),
    "root_id": ("root_id",),
}

#: Human-readable wiring spec, embedded in wiring metadata / reports.
WIRING_SPEC: dict[str, str] = {
    "odor_0": "cell_class==ALPN & side==left",
    "odor_1": "cell_class==ALPN & side==right",
    "odor_2": "cell_class==ALPN (both sides)",
    "visual_looming": "(super_class==optic | cell_class==visual) (both sides)",
    "visual_motion_left": "(super_class==optic | cell_class==visual) & side==left",
    "visual_motion_right": "(super_class==optic | cell_class==visual) & side==right",
    "proprio_heading_sin": "cell_class==CX (central complex)",
    "proprio_heading_cos": "cell_class==CX (central complex)",
    "touch": "cell_class==mechanosensory",
    "goal_gradient": "cell_class==MBON (mushroom-body output)",
    "turn_left": "super_class==descending & side==left & (cell_type|hemibrain_type startswith DN)",
    "turn_right": "super_class==descending & side==right & (cell_type|hemibrain_type startswith DN)",
    "forward": "super_class==motor | (super_class==descending & not DN-named)",
    "backward": "EMPTY — no annotation column encodes backward direction",
    "stop": "EMPTY — no annotation column encodes stop (benchmark looming reflex drives it)",
    "dan_dopaminergic": "cell_class==DAN (modulatory, not a motor/sensory channel)",
}


def _strings(values: Optional[Sequence[object]], n: int) -> np.ndarray:
    """String array of length ``n``; missing/None entries become ``""``."""
    if values is None:
        return np.array([""] * n, dtype=object)
    arr = np.asarray(values, dtype=object).ravel()
    if arr.shape[0] != n:
        raise ValueError(
            f"annotation column has length {arr.shape[0]}, expected {n}"
        )
    out = np.empty(n, dtype=object)
    for i, v in enumerate(arr.tolist()):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out[i] = ""
        else:
            out[i] = str(v)
    return out


def _columns(
    annotations: Union[Mapping[str, Sequence[object]], object],
    n_neurons: Optional[int],
) -> dict[str, np.ndarray]:
    """Normalise a mapping / DataFrame-like annotation table to columns."""
    # pandas DataFrame duck-type: has .columns and column __getitem__.
    cols_attr = getattr(annotations, "columns", None)
    is_frame = cols_attr is not None and not isinstance(annotations, Mapping)
    if is_frame:
        names = [str(c) for c in cols_attr]  # type: ignore[union-attr]
        getter = lambda c: annotations[c]  # type: ignore[index]
    elif isinstance(annotations, Mapping):
        names = [str(c) for c in annotations.keys()]
        getter = lambda c: annotations[c]  # type: ignore[index]
    else:
        raise TypeError(
            "annotations must be a mapping of column name -> per-neuron "
            "values (or a pandas DataFrame with those columns); "
            f"got {type(annotations).__name__}"
        )
    by_lower = {name.lower(): name for name in names}
    raw: dict[str, Sequence[object]] = {}
    lengths = set()
    for canon, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            if alias.lower() in by_lower:
                series = getter(by_lower[alias.lower()])
                arr = np.asarray(series, dtype=object).ravel() if not hasattr(series, "to_numpy") else np.asarray(series.to_numpy(), dtype=object).ravel()
                raw[canon] = arr
                lengths.add(int(arr.shape[0]))
                break
    if n_neurons is None:
        if not lengths:
            raise ValueError("annotations contain no recognised columns")
        if len(lengths) != 1:
            raise ValueError(f"annotation columns disagree on length: {sorted(lengths)}")
        n_neurons = lengths.pop()
    return {k: _strings(v, int(n_neurons)) for k, v in raw.items()}


def _norm(arr: np.ndarray) -> np.ndarray:
    return np.array([str(v).strip().lower() for v in arr.tolist()], dtype=object)


def _upper(arr: np.ndarray) -> np.ndarray:
    return np.array([str(v).strip().upper() for v in arr.tolist()], dtype=object)


def _idx(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(mask).astype(np.int64)


def _union(*parts: np.ndarray) -> np.ndarray:
    if not parts:
        return np.array([], dtype=np.int64)
    return np.union1d(np.concatenate(parts), np.array([], dtype=np.int64)).astype(np.int64)


def _sample_key(seed: int, key: str) -> int:
    digest = hashlib.md5(f"{int(seed)}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63)


def _cap(pool: np.ndarray, cap: Optional[int], seed: int, key: str) -> np.ndarray:
    """Deterministic seeded subsample of ``pool`` (sorted) up to ``cap``."""
    pool = np.asarray(pool, dtype=np.int64)
    if cap is None or pool.size <= int(cap):
        return pool.copy()
    if int(cap) <= 0:
        return np.array([], dtype=np.int64)
    rng = np.random.default_rng(_sample_key(seed, key))
    picked = rng.choice(pool, size=int(cap), replace=False)
    return np.sort(picked).astype(np.int64)


@dataclass
class AnatomicalWiring:
    """Anatomical channel maps plus full pools and coverage counts.

    Attributes:
        sensory: Wiring actually driven per ``SENSOR_CHANNELS`` name
            (capped when a cap was requested); every channel key present,
            empty arrays where the anatomical pool is empty.
        motor: Same for ``MOTOR_CHANNELS``.
        modulatory: Non-channel groups (``dan_dopaminergic``,
            ``mushroom_body_kenyon``, ``mushroom_body_output``,
            ``mushroom_body_input``, ``named_steering_dn``).
        pools: Full uncapped anatomical pools by descriptive name.
        coverage: ``{pool/group/channel name: neuron count}`` for every
            pool above plus per-channel wiring sizes.
        metadata: Build parameters and the wiring spec.
    """

    sensory: dict[str, np.ndarray]
    motor: dict[str, np.ndarray]
    modulatory: dict[str, np.ndarray]
    pools: dict[str, np.ndarray]
    coverage: dict[str, int]
    metadata: dict[str, object] = field(default_factory=dict)

    def sensory_map(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.sensory.items()}

    def motor_map(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.motor.items()}


def build_anatomical_wiring(
    annotations: Union[Mapping[str, Sequence[object]], object],
    n_neurons: Optional[int] = None,
    *,
    seed: int = 0,
    max_per_channel: Optional[int] = None,
    max_per_motor: Optional[int] = None,
    named_steering_only: bool = False,
) -> AnatomicalWiring:
    """Build anatomical sensory/motor maps from real annotation columns.

    Args:
        annotations: Mapping (or DataFrame) with any of the columns in
            ``_COLUMN_ALIASES``; missing columns read as empty, so groups
            defined by them come back empty (never fabricated).
        n_neurons: Neuron count; inferred from column lengths if omitted.
        seed: Seed for within-pool capped subsampling.
        max_per_channel: Cap driven neurons per sensory channel
            (``None`` = full pools). Use 256 to match the random baseline.
        max_per_motor: Cap per motor channel (``None`` = full pools).
        named_steering_only: If True, turn channels are restricted to the
            named ``DNa01``/``DNa02``/``DNp09`` subset; otherwise all
            ``DN*`` descending neurons (default) drive the turn channels.
    """
    cols = _columns(annotations, n_neurons)
    if cols:
        n = int(next(iter(cols.values())).shape[0])
    elif n_neurons is not None:
        n = int(n_neurons)
    else:  # pragma: no cover - _columns already errors on empty input
        raise ValueError("no annotations supplied")

    empty = np.array([""] * n, dtype=object)

    def col(name: str) -> np.ndarray:
        return cols.get(name, empty)

    super_class = _norm(col("super_class"))
    cell_class = _norm(col("cell_class"))
    cell_type = col("cell_type")
    hemibrain_type = col("hemibrain_type")
    side = _norm(col("side"))
    top_nt = _norm(col("top_nt"))

    is_left = side == "left"
    is_right = side == "right"

    # -- optic-lobe inputs -------------------------------------------------
    optic_super = super_class == "optic"
    visual_input = cell_class == "visual"  # retinal afferents (sensory)
    optic_left = _union(_idx(optic_super & is_left), _idx(visual_input & is_left))
    optic_right = _union(_idx(optic_super & is_right), _idx(visual_input & is_right))
    optic_both = _union(optic_left, optic_right, _idx(optic_super), _idx(visual_input))

    # -- olfactory ----------------------------------------------------------
    alpn = cell_class == "alpn"
    alpn_left = _idx(alpn & is_left)
    alpn_right = _idx(alpn & is_right)
    alpn_all = _idx(alpn)
    orn = _idx(cell_class == "olfactory")

    # -- central / sensory pools -------------------------------------------
    cx = _idx(cell_class == "cx")
    mech = _idx(cell_class == "mechanosensory")
    mbon = _idx(cell_class == "mbon")
    mbin = _idx(cell_class == "mbin")
    kenyon = _idx(cell_class == "kenyon_cell")
    dan = _idx(cell_class == "dan")

    # -- descending steering -------------------------------------------------
    ct_up = _upper(cell_type)
    hb_up = _upper(hemibrain_type)
    descending = super_class == "descending"
    dn_name = np.array(
        [t.startswith("DN") or h.startswith("DN") for t, h in zip(ct_up.tolist(), hb_up.tolist())],
        dtype=bool,
    )
    dn_mask = descending & dn_name
    dn_left = _idx(dn_mask & is_left)
    dn_right = _idx(dn_mask & is_right)
    dn_center = _idx(dn_mask & ~is_left & ~is_right)
    dn_all = _idx(dn_mask)

    named_mask = np.array(
        [
            (t in _NAMED_STEERING_UPPER) or (h in _NAMED_STEERING_UPPER)
            for t, h in zip(ct_up.tolist(), hb_up.tolist())
        ],
        dtype=bool,
    )
    named = _idx(named_mask & descending)
    named_left = _idx(named_mask & descending & is_left)
    named_right = _idx(named_mask & descending & is_right)

    # Per-column named counts (kept separate: the two columns are NOT
    # merged in these diagnostic counts, only in the union pool above).
    named_by_column: dict[str, dict[str, int]] = {}
    for label, arr in (("cell_type", ct_up), ("hemibrain_type", hb_up)):
        named_by_column[label] = {
            t: int(np.sum(arr == t.upper())) for t in NAMED_STEERING_DN
        }

    descending_non_dn = _idx(descending & ~dn_name)
    motor_super = _idx(super_class == "motor")
    forward_pool = _union(motor_super, descending_non_dn)

    turn_left_pool = named_left if named_steering_only else dn_left
    turn_right_pool = named_right if named_steering_only else dn_right

    pools: dict[str, np.ndarray] = {
        "optic_left": optic_left,
        "optic_right": optic_right,
        "optic_both": optic_both,
        "visual_input_left": _idx(visual_input & is_left),
        "visual_input_right": _idx(visual_input & is_right),
        "visual_input_all": _idx(visual_input),
        "photoreceptor_R1-6": _idx(cell_type == "R1-6"),
        "photoreceptor_R7_R8": _idx(np.isin(cell_type, ["R7", "R8"])),
        "alpn_left": alpn_left,
        "alpn_right": alpn_right,
        "alpn_all": alpn_all,
        "olfactory_receptor_neurons": orn,
        "central_complex_CX": cx,
        "mechanosensory": mech,
        "descending_DN_left": dn_left,
        "descending_DN_right": dn_right,
        "descending_DN_center": dn_center,
        "descending_DN_all": dn_all,
        "descending_all": _idx(descending),
        "descending_non_DN": descending_non_dn,
        "named_steering_DN_left": named_left,
        "named_steering_DN_right": named_right,
        "named_steering_DN_all": named,
        "motor_super_class": motor_super,
        "forward_pool_motor_plus_nonDN_descending": forward_pool,
        "dan_dopaminergic": dan,
        "dopamine_top_nt": _idx(top_nt == "dopamine"),
        "mushroom_body_kenyon": kenyon,
        "mushroom_body_output_MBON": mbon,
        "mushroom_body_input_MBIN": mbin,
    }

    sensory: dict[str, np.ndarray] = {
        "odor_0": _cap(alpn_left, max_per_channel, seed, "odor_0"),
        "odor_1": _cap(alpn_right, max_per_channel, seed, "odor_1"),
        "odor_2": _cap(alpn_all, max_per_channel, seed, "odor_2"),
        "visual_looming": _cap(optic_both, max_per_channel, seed, "visual_looming"),
        "visual_motion_left": _cap(optic_left, max_per_channel, seed, "visual_motion_left"),
        "visual_motion_right": _cap(optic_right, max_per_channel, seed, "visual_motion_right"),
        "proprio_heading_sin": _cap(cx, max_per_channel, seed, "proprio_heading_sin"),
        "proprio_heading_cos": _cap(cx, max_per_channel, seed, "proprio_heading_cos"),
        "touch": _cap(mech, max_per_channel, seed, "touch"),
        "goal_gradient": _cap(mbon, max_per_channel, seed, "goal_gradient"),
    }
    motor: dict[str, np.ndarray] = {
        "turn_left": _cap(turn_left_pool, max_per_motor, seed, "turn_left"),
        "turn_right": _cap(turn_right_pool, max_per_motor, seed, "turn_right"),
        "forward": _cap(forward_pool, max_per_motor, seed, "forward"),
        # Honestly empty: no annotation column encodes these directions.
        "backward": np.array([], dtype=np.int64),
        "stop": np.array([], dtype=np.int64),
    }
    modulatory: dict[str, np.ndarray] = {
        "dan_dopaminergic": dan.copy(),
        "mushroom_body_kenyon": kenyon.copy(),
        "mushroom_body_output": mbon.copy(),
        "mushroom_body_input": mbin.copy(),
        "named_steering_dn": named.copy(),
    }

    coverage: dict[str, int] = {k: int(v.size) for k, v in pools.items()}
    coverage.update({f"sensory:{k}": int(v.size) for k, v in sensory.items()})
    coverage.update({f"motor:{k}": int(v.size) for k, v in motor.items()})
    coverage.update({f"modulatory:{k}": int(v.size) for k, v in modulatory.items()})
    coverage["n_neurons"] = n

    metadata: dict[str, object] = {
        "mode": "anatomical",
        "seed": int(seed),
        "max_per_channel": max_per_channel,
        "max_per_motor": max_per_motor,
        "named_steering_only": bool(named_steering_only),
        "named_steering_by_column": named_by_column,
        "named_steering_types": list(NAMED_STEERING_DN),
        "wiring_spec": dict(WIRING_SPEC),
        "notes": (
            "Pools are full uncapped sets; sensory/motor maps are capped "
            "subsamples within pools when max_per_* is set. backward/stop "
            "are empty in run 1 (no annotation encodes them). DN-named "
            "steering neurons drive turn channels only."
        ),
    }
    return AnatomicalWiring(
        sensory=sensory,
        motor=motor,
        modulatory=modulatory,
        pools=pools,
        coverage=coverage,
        metadata=metadata,
    )


def dopamine_gain_vector(
    wiring: AnatomicalWiring,
    n_neurons: int,
    strength: float = 0.5,
    base: float = 1.0,
) -> np.ndarray:
    """Per-neuron gain: ``1 + strength`` on DAN neurons, ``base`` elsewhere.

    Feed to ``ConnectomeEngine.set_gain`` (the hooks dopamine pattern):
    DAN neurons are modulatory, so they never appear in a sensory/motor
    channel map — they only scale outgoing spike gain.
    """
    gain = np.full(int(n_neurons), float(base), dtype=np.float32)
    dan = np.asarray(wiring.modulatory.get("dan_dopaminergic", []), dtype=np.int64)
    if dan.size:
        gain[dan] = float(base) + float(strength)
    return gain


def load_node_annotations(path: object):
    """Load a ``nodes.parquet``/TSV annotation table (lazy pandas).

    Returns a plain ``dict[str, np.ndarray]`` with the canonical column
    names understood by :func:`build_anatomical_wiring`. Kept lazy so the
    light-import rule (no pandas at package import) holds.
    """
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - real-data hosts only
        raise ImportError(
            "load_node_annotations needs pandas: pip install -e '.[real-data]'"
        ) from exc
    from pathlib import Path

    p = Path(path)  # type: ignore[arg-type]
    if p.suffix == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p, sep="\t" if p.suffix in (".tsv", ".txt") else ",")
    out: dict[str, np.ndarray] = {}
    for canon, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                out[canon] = df[alias].to_numpy()
                break
    out["_columns"] = np.array([str(c) for c in df.columns])  # type: ignore[assignment]
    return out
