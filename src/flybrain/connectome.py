"""Vectorized PyTorch connectome simulator (LIF + rate fallback).

The engine consumes any signed sparse connectivity matrix (post x pre)
plus 3D positions and cell-type labels. Two data sources are supported:

* **Synthetic** (`synthetic_connectome`) — seeded small graphs for
  offline tests. No downloads, runs in <5s on CPU.
* **Real FlyWire v783** (`load_connectome`, lazy) — 139,255 neurons
  loaded from an *external* snapshot (path argument or the
  ``FLYBRAIN_CONNECTOME_PATH`` environment variable). Data is never
  vendored into this repo; see ``docs/upstream.md``.

Reference LIF constants follow Schürmann/Kakaria-style values used by
the upstream Brian 2 model (philshiu/Drosophila_brain_model):
rest/reset -52 mV, threshold -45 mV, tau_m 20 ms, tau_syn 5 ms,
refractory 2.2 ms. Here they are re-implemented with dense-vector /
sparse-matrix PyTorch ops so a full 139k run is a single sparse
matmul per step on T4/L4 (see ``scripts/colab_run_full.py``).
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np
import torch

__all__ = [
    "ConnectomeData",
    "ConnectomeEngine",
    "synthetic_connectome",
    "load_connectome",
    "build_sparse_matrix",
]

ENV_VAR = "FLYBRAIN_CONNECTOME_PATH"

#: Cell types used by the synthetic generator (FlyWire super_class names).
SYNTHETIC_CELL_TYPES = (
    "optic",
    "central",
    "sensory",
    "visual_projection",
    "ascending",
    "descending",
    "motor",
)


@dataclass
class ConnectomeData:
    """Signed sparse connectome plus per-neuron annotations.

    Attributes:
        pre: Source-neuron index per synapse (int64, shape (E,)).
        post: Target-neuron index per synapse (int64, shape (E,)).
        weights: Signed synaptic weight per synapse, in mV (float32).
        positions: Neuron (x, y, z) coordinates (float32, shape (n, 3)).
        cell_types: Per-neuron cell-type / super_class label (shape (n,)).
        neuron_ids: Per-neuron external identifier (shape (n,)); defaults
            to stringified indices when a source provides none.
    """

    pre: np.ndarray
    post: np.ndarray
    weights: np.ndarray
    positions: np.ndarray
    cell_types: np.ndarray
    neuron_ids: np.ndarray = field(
        default_factory=lambda: np.array([], dtype="<U1")
    )

    def __post_init__(self) -> None:
        self.pre = np.asarray(self.pre, dtype=np.int64).ravel()
        self.post = np.asarray(self.post, dtype=np.int64).ravel()
        self.weights = np.asarray(self.weights, dtype=np.float32).ravel()
        self.positions = np.asarray(self.positions, dtype=np.float32)
        self.cell_types = np.asarray(self.cell_types).ravel()
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError(
                f"positions must have shape (n, 3), got {self.positions.shape}"
            )
        self.n_neurons = int(self.positions.shape[0])
        if not (self.pre.shape == self.post.shape == self.weights.shape):
            raise ValueError("pre/post/weights must have identical shapes")
        if self.cell_types.shape[0] != self.n_neurons:
            raise ValueError("cell_types length must equal n_neurons")
        if self.neuron_ids.shape[0] != self.n_neurons:
            self.neuron_ids = np.array(
                [str(i) for i in range(self.n_neurons)]
            )
        if self.n_neurons and (
            int(self.pre.min(initial=0)) < 0
            or int(self.post.min(initial=0)) < 0
            or int(self.pre.max(initial=0)) >= self.n_neurons
            or int(self.post.max(initial=0)) >= self.n_neurons
        ):
            raise ValueError("synapse indices out of range for n_neurons")

    @property
    def n_synapses(self) -> int:
        """Total number of directed synapses E."""
        return int(self.pre.shape[0])

    def indices_of_cell_type(self, cell_type: str) -> np.ndarray:
        """Indices of neurons labelled ``cell_type``."""
        return np.flatnonzero(self.cell_types == cell_type)


def build_sparse_matrix(
    data: ConnectomeData, device: Union[str, torch.device] = "cpu"
) -> torch.Tensor:
    """Build the coalesced COO matrix W[post, pre] = weight on ``device``."""
    idx = torch.tensor(
        np.vstack([data.post, data.pre]), dtype=torch.long, device=device
    )
    val = torch.tensor(data.weights, dtype=torch.float32, device=device)
    try:
        w = torch.sparse_coo_tensor(
            idx, val, size=(data.n_neurons, data.n_neurons), device=device,
            check_invariants=False,
        )
    except TypeError:  # older torch without the keyword
        w = torch.sparse_coo_tensor(
            idx, val, size=(data.n_neurons, data.n_neurons), device=device
        )
    return w.coalesce()


def synthetic_connectome(
    n_neurons: int = 500,
    seed: int = 0,
    avg_degree: float = 10.0,
    n_blocks: int = 3,
    inhibitory_fraction: float = 0.2,
) -> ConnectomeData:
    """Seeded small-world-ish synthetic connectome for offline tests.

    Neurons form ``n_blocks`` spatial clusters (positions are Gaussian
    blobs) with block-dependent cell types, so lesions by cell type and
    by block behave sensibly in tests. Each neuron emits ~``avg_degree``
    synapses to random targets (preferring its own block); a fraction
    ``inhibitory_fraction`` of pre-synaptic neurons are inhibitory
    (negative weights), mirroring signed FlyWire connectivity.

    Args:
        n_neurons: Number of neurons (default 500 — sims stay <5s CPU).
        seed: RNG seed (fully deterministic).
        avg_degree: Mean out-degree.
        n_blocks: Number of spatial/cell-type blocks.
        inhibitory_fraction: Fraction of neurons with negative weights.

    Returns:
        A validated :class:`ConnectomeData`.
    """
    if n_neurons <= 0:
        raise ValueError("n_neurons must be positive")
    rng = np.random.default_rng(seed)
    block = rng.integers(0, n_blocks, size=n_neurons)
    centers = rng.normal(0.0, 5.0, size=(n_blocks, 3))
    positions = centers[block] + rng.normal(0.0, 1.0, size=(n_neurons, 3))
    types = rng.choice(list(SYNTHETIC_CELL_TYPES), size=n_neurons)
    # Block 0 reads as "sensory-ish" input area in tests.
    types[block == 0] = rng.choice(
        ["sensory", "optic"], size=int((block == 0).sum())
    )
    inhibitory = rng.random(n_neurons) < inhibitory_fraction

    n_edges = int(round(n_neurons * avg_degree))
    pre = rng.integers(0, n_neurons, size=n_edges)
    # 70% within-block targets, 30% anywhere.
    same_block = rng.random(n_edges) < 0.7
    post = rng.integers(0, n_neurons, size=n_edges)
    for b in range(n_blocks):
        members = np.flatnonzero(block == b)
        if members.size == 0:
            continue
        pick = same_block & (block[pre] == b)
        post[pick] = rng.choice(members, size=int(pick.sum()))
    weights = rng.normal(0.5, 0.3, size=n_edges).astype(np.float32)
    weights = np.clip(np.abs(weights) + 0.05, 0.05, 2.0).astype(np.float32)
    weights[inhibitory[pre]] *= -1.0
    return ConnectomeData(
        pre=pre,
        post=post,
        weights=weights,
        positions=positions.astype(np.float32),
        cell_types=types,
        neuron_ids=np.array([f"syn-{i}" for i in range(n_neurons)]),
    )


def _pick_column(df: object, candidates: Sequence[str], what: str) -> str:
    cols = {str(c).lower(): c for c in df.columns}  # type: ignore[attr-defined]
    for cand in candidates:
        if cand.lower() in cols:
            return str(cols[cand.lower()])
    raise KeyError(
        f"could not find {what} column among {candidates}; "
        f"available columns: {list(df.columns)}"  # type: ignore[attr-defined]
    )


def _positions_by_root_id(
    root_ids: np.ndarray,
    label_ids: np.ndarray,
    xyz: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Align label-table xyz rows onto ``root_ids`` order (searchsorted).

    Rows whose root id is absent from the label table get (0, 0, 0);
    returns ``(positions float32 (n,3), matched_fraction)``.
    """
    root_ids = np.asarray(root_ids).ravel()
    label_ids = np.asarray(label_ids).ravel()
    xyz = np.asarray(xyz, dtype=np.float32)
    out = np.zeros((root_ids.shape[0], 3), dtype=np.float32)
    if root_ids.shape[0] == 0 or label_ids.shape[0] == 0:
        return out, 0.0
    order = np.argsort(label_ids)
    sorted_ids = label_ids[order]
    sorted_xyz = xyz[order]
    at = np.searchsorted(sorted_ids, root_ids)
    at_clipped = np.minimum(at, sorted_ids.shape[0] - 1)
    valid = (at < sorted_ids.shape[0]) & (sorted_ids[at_clipped] == root_ids)
    out[valid] = sorted_xyz[at[valid]]
    return out, float(valid.mean())


def _load_label_positions(root: Path, root_ids: np.ndarray) -> np.ndarray:
    """Positions from an optional Springer-style labels TSV in ``root``.

    The HF ``nodes.parquet`` has no xyz columns; the Springer
    supplementary labels table (MOESM5, DOI 10.1038/s41586-024-07686-5)
    carries ``pos_x/y/z`` (fallback ``soma_x/y/z``) keyed by ``root_id``.
    Callers download it next to the HF snapshot as e.g. ``labels.tsv``.
    Without such a file, positions are zeros (with a warning) — the
    simulation does not need xyz, but 3D export does.
    """
    candidates = [
        root / name
        for name in ("labels.tsv", "annotations.tsv", "MOESM5_ESM.tsv")
    ]
    candidates += sorted(root.glob("*MOESM5*.tsv")) + sorted(root.glob("*labels*.tsv"))
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        warnings.warn(
            "HF nodes.parquet has no xyz columns and no labels.tsv "
            "(Springer MOESM5) was found next to it; positions are zeros. "
            "Download the labels TSV into the snapshot dir for real xyz.",
            stacklevel=3,
        )
        return np.zeros((len(root_ids), 3), dtype=np.float32)
    import pandas as pd

    header = pd.read_csv(path, sep="\t", nrows=0)
    cols = {str(c): c for c in header.columns}
    wanted = {"root_id", "pos_x", "pos_y", "pos_z", "soma_x", "soma_y", "soma_z"}
    usecols = [cols[c] for c in sorted(wanted & set(cols))]
    labels = pd.read_csv(path, sep="\t", usecols=usecols)
    id_c = _pick_column(labels, ["root_id", "id"], "label root id")
    try:
        label_ids = labels[id_c].to_numpy(dtype=np.int64)
        wanted_ids = np.asarray(root_ids, dtype=np.int64)
    except (ValueError, TypeError):
        label_ids = labels[id_c].astype(str).to_numpy()
        wanted_ids = np.asarray(root_ids).astype(str)
    xyz = np.zeros((len(labels), 3), dtype=np.float64)

    def _cols(prefixes: tuple[str, ...]) -> Optional[np.ndarray]:
        got = []
        for axis in ("x", "y", "z"):
            col = next(
                (cols[f"{p}_{axis}"] for p in prefixes if f"{p}_{axis}" in cols),
                None,
            )
            got.append(labels[col].to_numpy(dtype=np.float64) if col is not None else None)
        return np.column_stack(got) if all(g is not None for g in got) else None

    pos = _cols(("pos", "soma"))
    soma = _cols(("soma",))
    if pos is not None:
        xyz = pos
        if soma is not None:  # per-coordinate fallback where pos is NaN
            xyz = np.where(np.isnan(xyz), soma, xyz)
    elif soma is not None:
        xyz = soma
    positions, coverage = _positions_by_root_id(wanted_ids, label_ids, xyz)
    if coverage < 1.0:
        warnings.warn(
            f"{path.name}: xyz matched {coverage:.1%} of neurons by root_id; "
            "unmatched neurons keep (0, 0, 0).",
            stacklevel=3,
        )
    return positions


def _load_frame(path: Path) -> "object":
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - exercised on real-data hosts
        raise ImportError(
            "Loading parquet connectome layouts needs pandas/pyarrow: "
            "pip install -e '.[real-data]'"
        ) from exc
    return pd.read_parquet(path)


def _load_npz(path: Path) -> ConnectomeData:
    with np.load(path, allow_pickle=False) as z:
        missing = {
            "pre", "post", "weights", "positions", "cell_types"
        } - set(z.files)
        if missing:
            raise ValueError(
                f"{path}: missing required arrays {sorted(missing)}; "
                f"found {z.files}"
            )
        return ConnectomeData(
            pre=z["pre"],
            post=z["post"],
            weights=z["weights"],
            positions=z["positions"],
            cell_types=z["cell_types"],
            neuron_ids=z["neuron_ids"] if "neuron_ids" in z.files else np.array([]),
        )


def _load_hf_snapshot(root: Path) -> ConnectomeData:
    """HF ``SLOP011/flywire-fafb-connectome`` layout (connections+nodes)."""
    conn = _load_frame(root / "connections.parquet")
    nodes = _load_frame(root / "nodes.parquet")
    pre_c = _pick_column(conn, ["pre", "pre_id", "source", "from_neu", "src"], "pre")
    post_c = _pick_column(conn, ["post", "post_id", "target", "to_neu", "dst"], "post")
    w_c = _pick_column(conn, ["syn_count", "weight", "count", "n_synapses"], "weight")
    id_c = _pick_column(nodes, ["id", "root_id", "neuron_id", "index"], "neuron id")
    type_c = _pick_column(
        nodes, ["super_class", "cell_type", "type", "class"], "cell type"
    )
    # HF nodes.parquet carries no xyz (verified 2026-12-09): use inline
    # x/y/z when present, else merge pos/soma xyz from a labels.tsv
    # (Springer MOESM5) placed next to the snapshot; else zeros + warning.
    try:
        x_c = _pick_column(nodes, ["x", "pos_x", "soma_x"], "x position")
        y_c = _pick_column(nodes, ["y", "pos_y", "soma_y"], "y position")
        z_c = _pick_column(nodes, ["z", "pos_z", "soma_z"], "z position")
        inline_positions: Optional[np.ndarray] = np.column_stack(
            [nodes[x_c].to_numpy(), nodes[y_c].to_numpy(), nodes[z_c].to_numpy()]
        ).astype(np.float32)
    except KeyError:
        inline_positions = None
    # Map external ids to dense 0..n-1 indices (ids may be non-contiguous).
    id_to_idx = {v: i for i, v in enumerate(nodes[id_c].tolist())}  # type: ignore[attr-defined]
    pre = conn[pre_c].map(id_to_idx)  # type: ignore[index]
    post = conn[post_c].map(id_to_idx)  # type: ignore[index]
    if pre.isna().any() or post.isna().any():  # type: ignore[attr-defined]
        raise ValueError("connections reference neuron ids absent from nodes.parquet")
    positions = (
        inline_positions
        if inline_positions is not None
        else _load_label_positions(root, nodes[id_c].to_numpy())  # type: ignore[attr-defined]
    )
    return ConnectomeData(
        pre=pre.to_numpy(dtype=np.int64),
        post=post.to_numpy(dtype=np.int64),
        weights=conn[w_c].to_numpy(dtype=np.float32),
        positions=positions,
        cell_types=nodes[type_c].astype(str).to_numpy(),
        neuron_ids=nodes[id_c].astype(str).to_numpy(),
    )


def _load_philshiu(root: Path) -> ConnectomeData:
    """philshiu/Drosophila_brain_model layout (Connectivity_783.parquet)."""
    conn = _load_frame(root / "Connectivity_783.parquet")
    comp_path = root / "Completeness_783.csv"
    # Completeness CSV carries the canonical neuron order; positions are
    # not in that file, so they stay zero here — supply a .npz snapshot
    # (or HF layout) when 3D coordinates are required.
    import pandas as pd

    comp = pd.read_csv(comp_path) if comp_path.exists() else None
    pre_c = _pick_column(conn, ["pre", "pre_id", "source", "from"], "pre")
    post_c = _pick_column(conn, ["post", "post_id", "target", "to"], "post")
    w_c = _pick_column(conn, ["weight", "syn_count", "count", "n"], "weight")
    if comp is not None:
        id_c = _pick_column(comp, ["id", "root_id", "neuron_id", "index"], "neuron id")
        neuron_ids = comp[id_c].astype(str).to_numpy()
        id_to_idx = {v: i for i, v in enumerate(comp[id_c].tolist())}
        pre = conn[pre_c].map(id_to_idx)  # type: ignore[index]
        post = conn[post_c].map(id_to_idx)  # type: ignore[index]
        if pre.isna().any() or post.isna().any():  # type: ignore[attr-defined]
            raise ValueError("connectivity references ids absent from Completeness_783.csv")
        pre_np = pre.to_numpy(dtype=np.int64)  # type: ignore[attr-defined]
        post_np = post.to_numpy(dtype=np.int64)  # type: ignore[attr-defined]
    else:  # pragma: no cover - completeness file ships with the release
        neuron_ids = np.array([], dtype="<U1")
        pre_np = conn[pre_c].to_numpy(dtype=np.int64)  # type: ignore[attr-defined]
        post_np = conn[post_c].to_numpy(dtype=np.int64)  # type: ignore[attr-defined]
    n = (
        neuron_ids.shape[0]
        if neuron_ids.shape[0]
        else int(max(pre_np.max(initial=0), post_np.max(initial=0))) + 1
    )
    has_type = comp is not None and any(
        c in comp.columns for c in ("super_class", "cell_type", "type")
    )
    type_c = (
        _pick_column(comp, ["super_class", "cell_type", "type"], "cell type")  # type: ignore[union-attr]
        if has_type
        else None
    )
    cell_types = (
        comp[type_c].astype(str).to_numpy()  # type: ignore[index]
        if type_c
        else np.array(["unknown"] * n)
    )
    return ConnectomeData(
        pre=pre_np,
        post=post_np,
        weights=conn[w_c].to_numpy(dtype=np.float32),  # type: ignore[attr-defined]
        positions=np.zeros((n, 3), dtype=np.float32),
        cell_types=cell_types,
        neuron_ids=neuron_ids,
    )


def load_connectome(path: Optional[Union[str, Path]] = None) -> ConnectomeData:
    """Load a real connectome from an external snapshot (lazy, no downloads).

    Resolution order: explicit ``path``, else ``$FLYBRAIN_CONNECTOME_PATH``.
    Supported layouts: a ``.npz`` file (see module docstring), an HF
    snapshot directory (``connections.parquet`` + ``nodes.parquet``), or a
    philshiu directory (``Connectivity_783.parquet`` [+ completeness CSV]).

    Raises:
        FileNotFoundError: no path was given/found, or the path/layout
            does not exist. Message includes the env-var hint.
    """
    raw = path if path is not None else os.environ.get(ENV_VAR)
    if raw is None or str(raw) == "":
        raise FileNotFoundError(
            "no connectome path given and "
            f"${ENV_VAR} is unset. Point it at an external FlyWire v783 "
            "snapshot (.npz, HF connections/nodes parquet, or philshiu "
            "Connectivity_783.parquet) — see docs/upstream.md. This repo "
            "never downloads the 139k connectome automatically."
        )
    root = Path(raw).expanduser()
    if root.is_file() and root.suffix == ".npz":
        return _load_npz(root)
    if root.is_dir() and (root / "connections.parquet").exists():
        return _load_hf_snapshot(root)
    if root.is_dir() and (root / "Connectivity_783.parquet").exists():
        return _load_philshiu(root)
    raise FileNotFoundError(
        f"{root} is not a supported connectome snapshot. Expected a .npz "
        "file, an HF directory (connections.parquet + nodes.parquet), or a "
        "philshiu directory (Connectivity_783.parquet). See docs/upstream.md."
    )


InputSource = Union[
    None,
    np.ndarray,
    torch.Tensor,
    Sequence[Optional[np.ndarray]],
    Callable[[int], Optional[np.ndarray]],
]


class ConnectomeEngine:
    """Vectorized LIF (default) or rate simulator over a sparse connectome.

    One step: recurrent synaptic current ``g`` decays (tau_syn), receives
    ``W @ spikes`` from the previous spikes, then voltages integrate
    ``v += dt/tau_m * (v_rest - v) + g + external + injected`` for
    non-refractory neurons; crossing ``v_th`` emits a spike, resets to
    ``v_reset`` and starts the refractory countdown. Silenced neurons
    emit no spikes and contribute nothing downstream; ``gain`` scales a
    neuron's outgoing spikes (dopamine-like modulation in hooks.py).

    Args:
        data: The connectome to simulate.
        device: Torch device ("cpu" default; "cuda" on Colab for 139k).
        dt_ms: Integration step in ms.
        tau_ms: Membrane time constant (ms).
        tau_syn_ms: Synaptic-current decay constant (ms).
        v_rest, v_reset, v_th: Voltages in mV.
        refractory_ms: Refractory period (ms).
        mode: ``"lif"`` (spiking) or ``"rate"`` (softplus rates; the
            returned "spikes" are float rates and "voltages" mirror them).
        seed: Seed for the (small, default-off) voltage noise.
        noise_std: Per-step Gaussian voltage noise std in mV (0 = deterministic).
    """

    def __init__(
        self,
        data: ConnectomeData,
        device: Union[str, torch.device] = "cpu",
        dt_ms: float = 1.0,
        tau_ms: float = 20.0,
        tau_syn_ms: float = 5.0,
        v_rest: float = -52.0,
        v_reset: float = -52.0,
        v_th: float = -45.0,
        refractory_ms: float = 2.2,
        mode: str = "lif",
        seed: int = 0,
        noise_std: float = 0.0,
    ) -> None:
        if mode not in ("lif", "rate"):
            raise ValueError(f"mode must be 'lif' or 'rate', got {mode!r}")
        self.data = data
        self.n_neurons = data.n_neurons
        self.device = torch.device(device)
        self.dt_ms, self.tau_ms, self.tau_syn_ms = dt_ms, tau_ms, tau_syn_ms
        self.v_rest, self.v_reset, self.v_th = v_rest, v_reset, v_th
        self.refractory_ms = refractory_ms
        self.mode = mode
        self.noise_std = noise_std
        self._gen = torch.Generator(device="cpu").manual_seed(seed)
        self.W = build_sparse_matrix(data, self.device)
        self._syn_decay = float(np.exp(-dt_ms / tau_syn_ms))
        self._refr_steps = int(np.ceil(refractory_ms / dt_ms))
        # Hook-controlled state (mutated via the setters below / hooks.py).
        self.silence_mask = torch.zeros(
            self.n_neurons, dtype=torch.bool, device=self.device
        )
        self.gain = torch.ones(self.n_neurons, dtype=torch.float32, device=self.device)
        self.injected_current = torch.zeros(
            self.n_neurons, dtype=torch.float32, device=self.device
        )
        self.reset()

    # -- state ---------------------------------------------------------
    def reset(self) -> None:
        """Reset voltages, synaptic currents, refractory timers, step count."""
        n = self.n_neurons
        self.voltage = torch.full(
            (n,), self.v_rest, dtype=torch.float32, device=self.device
        )
        self.syn_current = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.refractory = torch.zeros(n, dtype=torch.long, device=self.device)
        self._last_spikes = torch.zeros(
            n, dtype=torch.float32, device=self.device
        )
        self.step_count = 0

    @property
    def positions(self) -> np.ndarray:
        """Neuron (x, y, z) coordinates from the underlying data."""
        return self.data.positions

    @property
    def cell_types(self) -> np.ndarray:
        """Per-neuron cell-type labels from the underlying data."""
        return self.data.cell_types

    # -- hook setters ----------------------------------------------------
    def _as_vector(self, vec: Union[np.ndarray, torch.Tensor, Sequence]) -> torch.Tensor:
        t = torch.as_tensor(
            np.asarray(vec, dtype=np.float32) if not isinstance(vec, torch.Tensor) else vec,
            dtype=torch.float32,
            device=self.device,
        ).float()
        if t.shape != (self.n_neurons,):
            raise ValueError(f"expected vector of shape ({self.n_neurons},), got {tuple(t.shape)}")
        return t

    def set_silence_mask(
        self, mask: Optional[Union[np.ndarray, torch.Tensor]]
    ) -> None:
        """Silence neurons (no spikes out). ``None`` clears the mask."""
        if mask is None:
            self.silence_mask = torch.zeros(
                self.n_neurons, dtype=torch.bool, device=self.device
            )
            return
        m = torch.as_tensor(np.asarray(mask) if not isinstance(mask, torch.Tensor) else mask)
        if m.shape != (self.n_neurons,):
            raise ValueError(f"silence mask must have shape ({self.n_neurons},)")
        self.silence_mask = m.to(dtype=torch.bool, device=self.device)

    def set_gain(self, gain: Union[float, np.ndarray, torch.Tensor]) -> None:
        """Set per-neuron outgoing gain (scalar broadcasts)."""
        if np.isscalar(gain):
            self.gain = torch.full(
                (self.n_neurons,), float(gain), dtype=torch.float32, device=self.device
            )
        else:
            self.gain = self._as_vector(gain)  # type: ignore[arg-type]

    def set_injected_current(
        self, current: Optional[Union[np.ndarray, torch.Tensor]]
    ) -> None:
        """Set a per-step additive current (adversarial hooks); None clears."""
        if current is None:
            self.injected_current = torch.zeros(
                self.n_neurons, dtype=torch.float32, device=self.device
            )
        else:
            self.injected_current = self._as_vector(current)  # type: ignore[arg-type]

    # -- simulation --------------------------------------------------------
    def _resolve_input(
        self, external: InputSource, step_idx: int
    ) -> Optional[torch.Tensor]:
        if external is None:
            return None
        if callable(external):
            vec = external(step_idx)
            return None if vec is None else self._as_vector(vec)
        arr = np.asarray(external) if not isinstance(external, torch.Tensor) else external
        if isinstance(arr, np.ndarray) and arr.ndim == 2:  # (steps, n) sequence
            if step_idx >= arr.shape[0]:
                return None
            return self._as_vector(arr[step_idx])
        return self._as_vector(arr)  # type: ignore[arg-type]

    def step(
        self, external_input: InputSource = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one step. Returns (spikes, voltages) as torch tensors.

        ``external_input`` is an additive current in mV: a (n,) vector, a
        (steps, n) sequence, or a callable step->vector.
        """
        ext = self._resolve_input(external_input, self.step_count)
        if ext is None:
            ext = torch.zeros(
                self.n_neurons, dtype=torch.float32, device=self.device
            )
        drive = ext + self.injected_current
        if self.mode == "rate":
            prev = self._last_spikes
            recurrent = torch.sparse.mm(self.W, prev.unsqueeze(1)).squeeze(1)
            self.syn_current = self.syn_current * self._syn_decay + recurrent
            rates = torch.nn.functional.softplus(
                self.syn_current + drive * 0.1
            )
            rates = rates * (1e-3)  # mV-ish drive -> Hz-scale rates, ~0.1-5 Hz
            out = rates * self.gain.clone()
            out = torch.where(self.silence_mask, torch.zeros_like(out), out)
            self._last_spikes = out
            self.voltage = out.clone()
            self.step_count += 1
            return out.clone(), self.voltage.clone()

        active = self.refractory > 0
        self.refractory = torch.clamp(self.refractory - 1, min=0)
        prev = self._last_spikes
        recurrent = torch.sparse.mm(self.W, prev.unsqueeze(1)).squeeze(1)
        self.syn_current = self.syn_current * self._syn_decay + recurrent
        leak = (self.dt_ms / self.tau_ms) * (self.v_rest - self.voltage)
        noise = torch.zeros_like(self.voltage)
        if self.noise_std > 0:
            noise = torch.randn(
                self.n_neurons, generator=self._gen, dtype=torch.float32
            ).to(self.device) * self.noise_std
        new_v = self.voltage + leak + self.syn_current + drive + noise
        new_v = torch.where(active, self.voltage, new_v)
        new_v = torch.clamp(new_v, -80.0, 20.0)
        spikes = (new_v >= self.v_th) & (~active) & (~self.silence_mask)
        self.voltage = torch.where(
            spikes, torch.full_like(new_v, self.v_reset), new_v
        )
        self.refractory = torch.where(
            spikes,
            torch.full_like(self.refractory, self._refr_steps),
            self.refractory,
        )
        out = spikes.float() * self.gain
        out = torch.where(self.silence_mask, torch.zeros_like(out), out)
        self._last_spikes = out
        self.step_count += 1
        return spikes.clone(), self.voltage.clone()

    def run(
        self, steps: int, external_input: InputSource = None
    ) -> dict[str, np.ndarray]:
        """Run ``steps`` steps (does not reset first).

        Returns dict with ``spikes`` ((steps, n) bool for LIF, float32
        rates for rate mode), ``voltages`` ((steps, n) float32), and
        ``spike_counts`` / ``firing_rates_hz`` (per-neuron, (n,)).
        """
        if steps <= 0:
            raise ValueError("steps must be positive")
        if not hasattr(self, "_last_spikes"):
            self._last_spikes = torch.zeros(
                self.n_neurons, dtype=torch.float32, device=self.device
            )
        spike_rows, volt_rows = [], []
        for _ in range(steps):
            spikes, volts = self.step(external_input)
            spike_rows.append(spikes.detach().cpu().numpy())
            volt_rows.append(volts.detach().cpu().numpy())
        spikes_np = np.stack(spike_rows)
        if self.mode == "lif":
            spikes_np = spikes_np.astype(bool)
            counts = spikes_np.sum(axis=0).astype(np.int64)
        else:
            spikes_np = spikes_np.astype(np.float32)
            counts = spikes_np.sum(axis=0)
        duration_s = steps * self.dt_ms / 1000.0
        return {
            "spikes": spikes_np,
            "voltages": np.stack(volt_rows).astype(np.float32),
            "spike_counts": counts,
            "firing_rates_hz": (counts / duration_s).astype(np.float32),
        }

    def spike_counts(self, spikes: np.ndarray) -> np.ndarray:
        """Per-neuron spike counts for a (steps, n) spike array."""
        return np.asarray(spikes).sum(axis=0)
