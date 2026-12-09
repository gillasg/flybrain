"""Instrumentation hooks: recording, lesions, modulation, latent bridge.

* :class:`SpikeRecorder` — fixed-size ring buffer over spike rows,
  with ``npz`` save/load.
* Lesion helpers — boolean silence masks by cell type or neuron id,
  applied to a :class:`~flybrain.connectome.ConnectomeEngine`.
* Dopamine-like modulation — per-cell-type gain (``apply_dopamine``).
* Adversarial injection — scheduled/triggered additive currents
  (:class:`AdversarialInjector`, :class:`ScheduledInjection`).
* :class:`LatentBridgeServer` / :class:`LatentBridgeClient` —
  length-prefixed frames over TCP or unix sockets carrying latent
  vectors (JSON header + raw array bytes). Server binds port 0 by
  default (ephemeral) so tests never collide.
"""

from __future__ import annotations

import json
import socket
import struct
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

__all__ = [
    "SpikeRecorder",
    "silence_mask_by_cell_type",
    "silence_mask_by_neuron_ids",
    "apply_silence_mask",
    "apply_dopamine",
    "clear_modulation",
    "AdversarialInjector",
    "ScheduledInjection",
    "LatentBridgeServer",
    "LatentBridgeClient",
    "send_latent",
    "recv_latent",
    "encode_frame",
    "decode_frame",
]

# ---------------------------------------------------------------- recorder


class SpikeRecorder:
    """Ring buffer recording spike rows of width ``n_neurons``.

    Oldest rows are overwritten once ``capacity_steps`` is exceeded;
    :meth:`get_all` always returns rows in chronological order.
    """

    def __init__(self, n_neurons: int, capacity_steps: int = 10_000) -> None:
        if n_neurons <= 0 or capacity_steps <= 0:
            raise ValueError("n_neurons and capacity_steps must be positive")
        self.n_neurons = int(n_neurons)
        self.capacity_steps = int(capacity_steps)
        self._buf = np.zeros(
            (self.capacity_steps, self.n_neurons), dtype=bool
        )
        self._write = 0
        self._count = 0

    def record(self, spikes: Union[np.ndarray, Sequence[bool]]) -> None:
        """Append one spike row (bool array of shape (n_neurons,))."""
        row = np.asarray(spikes, dtype=bool).ravel()
        if row.shape[0] != self.n_neurons:
            raise ValueError(
                f"spike row must have {self.n_neurons} entries, got {row.shape[0]}"
            )
        self._buf[self._write] = row
        self._write = (self._write + 1) % self.capacity_steps
        self._count = min(self._count + 1, self.capacity_steps)

    def record_many(self, spikes: np.ndarray) -> None:
        """Append a (steps, n_neurons) batch."""
        arr = np.asarray(spikes, dtype=bool)
        if arr.ndim != 2 or arr.shape[1] != self.n_neurons:
            raise ValueError(f"expected (steps, {self.n_neurons}), got {arr.shape}")
        for row in arr:
            self.record(row)

    def get_all(self) -> np.ndarray:
        """All retained rows, chronological, shape (k, n_neurons)."""
        if self._count < self.capacity_steps:
            return self._buf[: self._count].copy()
        return np.vstack(
            [self._buf[self._write :], self._buf[: self._write]]
        ).copy()

    def clear(self) -> None:
        """Drop all recorded rows."""
        self._buf[:] = False
        self._write = 0
        self._count = 0

    def __len__(self) -> int:
        return int(self._count)

    def save(self, path: Union[str, Path]) -> None:
        """Save retained spikes to ``path`` as ``.npz`` (key ``spikes``)."""
        np.savez(
            Path(path),
            spikes=self.get_all(),
            n_neurons=np.array([self.n_neurons]),
            capacity_steps=np.array([self.capacity_steps]),
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SpikeRecorder":
        """Load a recorder saved with :meth:`save` (capacity grows to fit)."""
        with np.load(Path(path), allow_pickle=False) as z:
            spikes = z["spikes"]
            n = int(z["n_neurons"][0]) if "n_neurons" in z.files else spikes.shape[1]
            cap = (
                int(z["capacity_steps"][0])
                if "capacity_steps" in z.files
                else max(len(spikes), 1)
            )
        rec = cls(n, capacity_steps=max(cap, len(spikes), 1))
        if len(spikes):
            rec.record_many(spikes)
        return rec


# ------------------------------------------------------------------- lesions


def silence_mask_by_cell_type(
    cell_types: Sequence[str], target_types: Sequence[str]
) -> np.ndarray:
    """Bool mask True where the neuron's cell type is in ``target_types``."""
    arr = np.asarray(cell_types).astype(str)
    targets = {str(t) for t in target_types}
    return np.array([t in targets for t in arr], dtype=bool)


def silence_mask_by_neuron_ids(
    neuron_ids: Sequence[object], target_ids: Sequence[object]
) -> np.ndarray:
    """Bool mask True where the neuron id is in ``target_ids`` (str-compared)."""
    targets = {str(t) for t in target_ids}
    return np.array(
        [str(i) in targets for i in np.asarray(neuron_ids).tolist()], dtype=bool
    )


def apply_silence_mask(engine: object, mask: Optional[np.ndarray]) -> None:
    """Apply (or clear, with ``None``) a lesion mask on an engine."""
    engine.set_silence_mask(mask)  # type: ignore[attr-defined]


def apply_dopamine(
    engine: object,
    cell_types: Sequence[str],
    strength: float = 0.5,
    target_types: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Dopamine-like gain modulation: target cell types get ``1+strength``.

    All other neurons keep gain 1.0. Returns the gain vector applied.
    ``target_types=None`` modulates every neuron uniformly.
    """
    arr = np.asarray(cell_types).astype(str)
    gain = np.ones(arr.shape[0], dtype=np.float32)
    if target_types is None:
        gain[:] = 1.0 + float(strength)
    else:
        mask = silence_mask_by_cell_type(arr, target_types)
        gain[mask] = 1.0 + float(strength)
    engine.set_gain(gain)  # type: ignore[attr-defined]
    return gain


def clear_modulation(engine: object) -> None:
    """Reset gain to 1, clear silence mask and injected current."""
    engine.set_gain(1.0)  # type: ignore[attr-defined]
    engine.set_silence_mask(None)  # type: ignore[attr-defined]
    engine.set_injected_current(None)  # type: ignore[attr-defined]


# ------------------------------------------------------------- injection


class AdversarialInjector:
    """Sparse adversarial spike/current injection on chosen neurons.

    ``pattern="burst"`` injects ``amplitude`` (mV) on ``neuron_indices``
    for ``duration_steps`` every ``interval_steps`` starting at step 0;
    ``pattern="constant"`` injects continuously. Apply per step with
    :meth:`apply` (pushes the current into the engine) or read
    :meth:`current` directly.
    """

    def __init__(
        self,
        neuron_indices: Sequence[int],
        amplitude: float = 8.0,
        n_neurons: Optional[int] = None,
        interval_steps: int = 10,
        duration_steps: int = 3,
        pattern: str = "burst",
        start_step: int = 0,
    ) -> None:
        if pattern not in ("burst", "constant"):
            raise ValueError(f"pattern must be 'burst' or 'constant', got {pattern!r}")
        self.neuron_indices = np.asarray(list(neuron_indices), dtype=np.int64)
        if self.neuron_indices.size == 0:
            raise ValueError("neuron_indices must be non-empty")
        self.amplitude = float(amplitude)
        self.n_neurons = n_neurons
        self.interval_steps = int(interval_steps)
        self.duration_steps = int(duration_steps)
        self.pattern = pattern
        self.start_step = int(start_step)

    def _active(self, step: int) -> bool:
        if step < self.start_step:
            return False
        if self.pattern == "constant":
            return True
        return (step - self.start_step) % max(self.interval_steps, 1) < (
            self.duration_steps
        )

    def current(self, step: int, n_neurons: Optional[int] = None) -> np.ndarray:
        """Injection vector for ``step`` (zeros when inactive)."""
        n = n_neurons if n_neurons is not None else self.n_neurons
        if n is None:
            raise ValueError("n_neurons required (pass it or set it at construction)")
        vec = np.zeros(int(n), dtype=np.float32)
        if self._active(int(step)):
            vec[self.neuron_indices] = self.amplitude
        return vec

    def apply(self, engine: object, step: int) -> np.ndarray:
        """Push this step's injection into ``engine``; returns the vector."""
        vec = self.current(step, n_neurons=int(engine.n_neurons))  # type: ignore[attr-defined]
        engine.set_injected_current(vec)  # type: ignore[attr-defined]
        return vec


class ScheduledInjection:
    """Explicit step->vector schedule (e.g. triggered dopamine pulses).

    ``schedule`` maps step index to a dense vector or a
    ``{neuron_index: value}`` dict. Steps not in the schedule inject 0.
    """

    def __init__(
        self,
        schedule: dict[int, Union[np.ndarray, dict[int, float]]],
        n_neurons: Optional[int] = None,
    ) -> None:
        self.schedule = dict(schedule)
        self.n_neurons = n_neurons

    def current(self, step: int, n_neurons: Optional[int] = None) -> np.ndarray:
        n = n_neurons if n_neurons is not None else self.n_neurons
        if n is None:
            raise ValueError("n_neurons required (pass it or set it at construction)")
        vec = np.zeros(int(n), dtype=np.float32)
        entry = self.schedule.get(int(step))
        if entry is None:
            return vec
        if isinstance(entry, dict):
            for idx, val in entry.items():
                vec[int(idx)] = float(val)
        else:
            arr = np.asarray(entry, dtype=np.float32).ravel()
            if arr.shape[0] != vec.shape[0]:
                raise ValueError("scheduled vector length must equal n_neurons")
            vec = arr
        return vec

    def apply(self, engine: object, step: int) -> np.ndarray:
        vec = self.current(step, n_neurons=int(engine.n_neurons))  # type: ignore[attr-defined]
        engine.set_injected_current(vec)  # type: ignore[attr-defined]
        return vec


# ------------------------------------------------------------ latent bridge

_PREFIX = struct.Struct(">I")  # 4-byte big-endian outer length
_HEADER_LEN = struct.Struct(">I")


def encode_frame(
    vector: np.ndarray, metadata: Optional[dict] = None
) -> bytes:
    """Encode a latent vector: [total_len][header_len][header_json][raw].

    Header JSON carries ``dtype`` and ``shape`` (plus caller metadata);
    the raw payload is the C-contiguous array bytes. No pickle.
    """
    arr = np.ascontiguousarray(vector)
    header = {
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "kind": "latent",
    }
    if metadata:
        header.update({str(k): v for k, v in metadata.items()})
    header_bytes = json.dumps(header, sort_keys=True).encode("utf-8")
    payload = _HEADER_LEN.pack(len(header_bytes)) + header_bytes + arr.tobytes()
    return _PREFIX.pack(len(payload)) + payload


def decode_frame(frame: bytes) -> tuple[np.ndarray, dict]:
    """Inverse of :func:`encode_frame`; returns (array, header_dict)."""
    if len(frame) < 8:
        raise ValueError("frame too short")
    (total,) = _PREFIX.unpack(frame[:4])
    payload = frame[4 : 4 + total]
    if len(payload) != total:
        raise ValueError(f"frame truncated: expected {total} payload bytes, got {len(payload)}")
    (hlen,) = _HEADER_LEN.unpack(payload[:4])
    header = json.loads(payload[4 : 4 + hlen].decode("utf-8"))
    raw = payload[4 + hlen :]
    arr = np.frombuffer(raw, dtype=np.dtype(header["dtype"])).reshape(header["shape"])
    return arr.copy(), header


def _recv_exactly(sock: socket.socket, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("peer closed connection mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_latent(
    sock: socket.socket,
    vector: np.ndarray,
    metadata: Optional[dict] = None,
) -> None:
    """Send one length-prefixed latent vector over a connected socket."""
    sock.sendall(encode_frame(vector, metadata))


def recv_latent(sock: socket.socket) -> tuple[np.ndarray, dict]:
    """Receive one length-prefixed latent vector from a connected socket."""
    (total,) = _PREFIX.unpack(_recv_exactly(sock, _PREFIX.size))
    payload = _recv_exactly(sock, total)
    return decode_frame(_PREFIX.pack(total) + payload)


class LatentBridgeServer:
    """TCP/unix listener for latent vectors (one-message helpers).

    ``port=0`` binds an ephemeral port (read it back via :attr:`port`).
    For unix sockets pass ``host`` as a filesystem path containing
    ``"/"`` with ``port=None``.
    """

    def __init__(self, host: str = "127.0.0.1", port: Optional[int] = 0) -> None:
        self._is_unix = port is None and "/" in host
        self._sock = socket.socket(
            socket.AF_UNIX if self._is_unix else socket.AF_INET,
            socket.SOCK_STREAM,
        )
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if self._is_unix:
            Path(host).unlink(missing_ok=True)
            self._sock.bind(host)
            self.address: Union[str, tuple[str, int]] = host
        else:
            self._sock.bind((host, int(port or 0)))
            self.address = self._sock.getsockname()
        self._sock.listen(1)
        self._conn: Optional[socket.socket] = None

    @property
    def port(self) -> int:
        """Bound TCP port (meaningful for TCP servers)."""
        return int(self.address[1])  # type: ignore[index]

    def accept(self) -> socket.socket:
        """Accept the next client connection."""
        conn, _ = self._sock.accept()
        self._conn = conn
        return conn

    def recv_vector(self, conn: Optional[socket.socket] = None) -> tuple[np.ndarray, dict]:
        return recv_latent(conn or self._require_conn())

    def send_vector(
        self,
        vector: np.ndarray,
        conn: Optional[socket.socket] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        send_latent(conn or self._require_conn(), vector, metadata)

    def _require_conn(self) -> socket.socket:
        if self._conn is None:
            raise RuntimeError("no accepted connection; call accept() first")
        return self._conn

    def close(self) -> None:
        for s in (self._conn, self._sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._conn = None
        if self._is_unix:
            Path(str(self.address)).unlink(missing_ok=True)

    def __enter__(self) -> "LatentBridgeServer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class LatentBridgeClient:
    """Client side of the latent bridge (TCP or unix socket)."""

    def __init__(self, host: str = "127.0.0.1", port: Optional[int] = None,
                 unix_path: Optional[str] = None) -> None:
        if unix_path is not None:
            self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._sock.connect(unix_path)
            self.address: Union[str, tuple[str, int]] = unix_path
        else:
            if port is None:
                raise ValueError("port required for TCP LatentBridgeClient")
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.connect((host, int(port)))
            self.address = self._sock.getsockname()

    def send_vector(
        self, vector: np.ndarray, metadata: Optional[dict] = None
    ) -> None:
        send_latent(self._sock, vector, metadata)

    def recv_vector(self) -> tuple[np.ndarray, dict]:
        return recv_latent(self._sock)

    @property
    def socket(self) -> socket.socket:
        return self._sock

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> "LatentBridgeClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
