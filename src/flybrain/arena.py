"""Closed-loop virtual arena (2D now, 3D-ready coordinates).

A minimal gym-like environment: a fly moves in a bounded 2D arena
(positions are stored as ``(x, y, 0.0)`` float32 triples so 3D viewers
and a future 3D arena consume the same arrays). Odor/food sources,
obstacles and a looming-threat stimulus drive a named, dimensioned
sensory vector that maps onto FlyWire sensory input channels; the
fly's descending-motor output is a fixed 5-channel action vector.

Reward: shaping = distance-to-goal decrease, +10 for reaching the
goal/food, -1 per obstacle collision, small step cost. `done` on goal
reached or when ``max_steps`` is exceeded.

Channel -> neuron wiring (see :func:`build_wiring_maps`):

* ``mode="anatomical"`` (**the default**) — side- and type-specific
  pools built from real FlyWire annotation columns by
  :mod:`flybrain.anatomical` (optic-lobe L/R, ALPN olfactory projection
  neurons, CX heading, mechanosensory touch, MBON goal, DN* descending
  steering -> turn L/R only, DAN modulatory). Groups with no real
  annotated neurons come back empty and are reported, never fabricated.
* ``mode="random"`` — the original baseline: seeded random samples from
  ``super_class`` pools (sensory/optic/central) per sensory channel and
  a random 5-way split of the descending+motor pool per motor channel.
  Kept selectable as the matched control arm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import numpy as np

__all__ = [
    "VirtualArena",
    "OdorSource",
    "Obstacle",
    "Goal",
    "SENSOR_CHANNELS",
    "MOTOR_CHANNELS",
    "WIRING_MODES",
    "DEFAULT_WIRING_MODE",
    "sensor_spec",
    "motor_spec",
    "build_wiring_maps",
    "build_sensory_map",
    "build_motor_map",
]

#: Named sensory input channels fed to the connectome (fixed order).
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

#: Descending-motor output channels (fixed order); actions use this layout.
MOTOR_CHANNELS = (
    "turn_left",
    "turn_right",
    "forward",
    "backward",
    "stop",
)


def sensor_spec() -> dict[str, int]:
    """Mapping of sensory channel name -> index in the sensory vector."""
    return {name: i for i, name in enumerate(SENSOR_CHANNELS)}


def motor_spec() -> dict[str, int]:
    """Mapping of motor channel name -> index in the action vector."""
    return {name: i for i, name in enumerate(MOTOR_CHANNELS)}


#: Wiring modes accepted by :func:`build_wiring_maps`.
WIRING_MODES = ("anatomical", "random")

#: Default wiring mode. **Anatomically-grounded wiring is the default**
#: as of the anatomical run; pass ``mode="random"`` explicitly for the
#: original random-partition baseline (matched control arm).
DEFAULT_WIRING_MODE = "anatomical"


def _super_class_array(
    annotations: Optional[object],
    cell_types: Optional[Sequence[object]],
    n_neurons: int,
) -> np.ndarray:
    """Per-neuron super_class labels from annotations or ``cell_types``."""
    if annotations is not None:
        getter = None
        cols = getattr(annotations, "columns", None)
        if cols is not None and not isinstance(annotations, dict):
            by_lower = {str(c).lower(): c for c in cols}
            for alias in ("super_class", "superclass", "cell_types"):
                if alias in by_lower:
                    getter = by_lower[alias]
                    break
            if getter is not None:
                series = annotations[getter]  # type: ignore[index]
                arr = series.to_numpy() if hasattr(series, "to_numpy") else np.asarray(series)
                return np.asarray(arr).astype(str).ravel()
        if isinstance(annotations, dict):
            for alias in ("super_class", "superclass", "cell_types"):
                if alias in annotations:
                    return np.asarray(annotations[alias]).astype(str).ravel()
        # annotations given but without a super_class column: fall through
    if cell_types is not None:
        arr = np.asarray(cell_types).astype(str).ravel()
        if arr.shape[0] != n_neurons:
            raise ValueError(
                f"cell_types has length {arr.shape[0]}, expected {n_neurons}"
            )
        return arr
    raise ValueError(
        "mode='random' needs per-neuron super_class labels: pass "
        "annotations (with a super_class column) or cell_types=..."
    )


def _random_maps(
    cell_types: np.ndarray, seed: int, per_channel: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    """Original random baseline (pre-anatomical partitions), kept selectable."""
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

    sensory: dict[str, np.ndarray] = {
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
    subsets = [
        np.sort(s).astype(np.int64)
        for s in np.array_split(motor_pool, len(MOTOR_CHANNELS))
    ]
    motor = {name: subsets[i] for i, name in enumerate(MOTOR_CHANNELS)}
    sizes = {k: int(v.size) for k, v in pools.items()}
    return sensory, motor, sizes


def build_wiring_maps(
    n_neurons: int,
    mode: str = DEFAULT_WIRING_MODE,
    *,
    annotations: Optional[object] = None,
    cell_types: Optional[Sequence[object]] = None,
    seed: int = 0,
    per_channel: int = 256,
    max_per_motor: Optional[int] = None,
    named_steering_only: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, object]]:
    """Build sensory/motor channel -> neuron-index maps.

    Args:
        n_neurons: Total neurons in the connectome.
        mode: ``"anatomical"`` (default) or ``"random"``.
        annotations: Per-neuron annotation table (mapping/DataFrame) with
            columns such as ``super_class``, ``cell_class``, ``cell_type``,
            ``hemibrain_type``, ``side``, ``top_nt``. Required for
            ``mode="anatomical"``; optional (``super_class`` only) for
            ``mode="random"``.
        cell_types: Per-neuron ``super_class`` labels (random mode
            fallback when ``annotations`` has no such column).
        seed: RNG seed (both modes deterministic).
        per_channel: Sensory budget per channel — cap within anatomical
            pools, sample size within random pools (default 256, the
            first-139k run's budget).
        max_per_motor: Anatomical motor cap per channel (``None`` = full
            pools). Ignored by random mode (pool is split 5 ways).
        named_steering_only: Anatomical only — restrict turn channels to
            the named DNa01/DNa02/DNp09 subset.

    Returns:
        ``(sensory_map, motor_map, info)`` where maps are keyed by every
        name in ``SENSOR_CHANNELS`` / ``MOTOR_CHANNELS`` (values sorted
        int64 index arrays, possibly empty) and ``info`` carries mode,
        pool sizes, and (anatomical) the full coverage table.
    """
    if mode not in WIRING_MODES:
        raise ValueError(f"mode must be one of {WIRING_MODES}, got {mode!r}")
    if mode == "anatomical":
        if annotations is None:
            raise ValueError(
                "mode='anatomical' requires annotations=... (per-neuron "
                "super_class/cell_class/cell_type/hemibrain_type/side "
                "columns); pass mode='random' for the baseline instead"
            )
        # Lazy import: anatomical.py would otherwise cycle with arena.
        from flybrain.anatomical import build_anatomical_wiring

        wiring = build_anatomical_wiring(
            annotations,
            n_neurons,
            seed=seed,
            max_per_channel=int(per_channel),
            max_per_motor=max_per_motor,
            named_steering_only=named_steering_only,
        )
        info: dict[str, object] = {
            "mode": "anatomical",
            "seed": int(seed),
            "per_channel": int(per_channel),
            "max_per_motor": max_per_motor,
            "named_steering_only": bool(named_steering_only),
            "coverage": dict(wiring.coverage),
            "pool_sizes": {k: int(v.size) for k, v in wiring.pools.items()},
            "modulatory_sizes": {
                k: int(v.size) for k, v in wiring.modulatory.items()
            },
            "metadata": dict(wiring.metadata),
        }
        return wiring.sensory_map(), wiring.motor_map(), info
    # mode == "random"
    types = _super_class_array(annotations, cell_types, int(n_neurons))
    sensory, motor, pool_sizes = _random_maps(types, seed, int(per_channel))
    info = {
        "mode": "random",
        "seed": int(seed),
        "per_channel": int(per_channel),
        "pool_sizes": pool_sizes,
        "coverage": {
            **{f"sensory:{k}": int(v.size) for k, v in sensory.items()},
            **{f"motor:{k}": int(v.size) for k, v in motor.items()},
            "n_neurons": int(n_neurons),
        },
    }
    return sensory, motor, info


def build_sensory_map(
    n_neurons: int,
    mode: str = DEFAULT_WIRING_MODE,
    *,
    annotations: Optional[object] = None,
    cell_types: Optional[Sequence[object]] = None,
    seed: int = 0,
    per_channel: int = 256,
    **kwargs: object,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Sensory channel map only; see :func:`build_wiring_maps`."""
    sensory, _motor, info = build_wiring_maps(
        n_neurons,
        mode,
        annotations=annotations,
        cell_types=cell_types,
        seed=seed,
        per_channel=per_channel,
        **kwargs,  # type: ignore[arg-type]
    )
    return sensory, info


def build_motor_map(
    n_neurons: int,
    mode: str = DEFAULT_WIRING_MODE,
    *,
    annotations: Optional[object] = None,
    cell_types: Optional[Sequence[object]] = None,
    seed: int = 0,
    per_channel: int = 256,
    **kwargs: object,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Motor channel map only; see :func:`build_wiring_maps`."""
    _sensory, motor, info = build_wiring_maps(
        n_neurons,
        mode,
        annotations=annotations,
        cell_types=cell_types,
        seed=seed,
        per_channel=per_channel,
        **kwargs,  # type: ignore[arg-type]
    )
    return motor, info


@dataclass
class OdorSource:
    """A food/odor source emitting an exponentially decaying plume."""

    name: str
    position: Sequence[float]  # (x, y) or (x, y, z); z ignored in 2D
    concentration: float = 1.0
    radius: float = 2.0  # plume length-scale (exp decay)

    def xy(self) -> np.ndarray:
        p = np.asarray(self.position, dtype=np.float32).ravel()
        return p[:2]


@dataclass
class Obstacle:
    """A circular obstacle the fly cannot enter."""

    position: Sequence[float]
    radius: float = 0.5

    def xy(self) -> np.ndarray:
        p = np.asarray(self.position, dtype=np.float32).ravel()
        return p[:2]


@dataclass
class Goal:
    """Navigation goal; reaching within ``radius`` ends the episode."""

    position: Sequence[float]
    radius: float = 0.5

    def xy(self) -> np.ndarray:
        p = np.asarray(self.position, dtype=np.float32).ravel()
        return p[:2]


Action = Union[Sequence[float], np.ndarray, dict[str, float], None]
Event = Union[dict, str, None]


@dataclass
class VirtualArena:
    """2D arena with odor/food, obstacles, looming threat and a goal.

    Args:
        width, height: Arena extents; fly is clipped to [0, width]x[0, height].
        odors: Up to 3 odor sources (extra odor channels read the first 3).
        obstacles: Circular obstacles (collision pushes the fly out).
        goal: Navigation goal (defaults to arena centre-east).
        start: Fly start (x, y); defaults to (1, height/2).
        heading: Initial heading angle (radians, 0 = +x).
        speed: Max forward speed (units/step at action 1.0).
        turn_rate: Max heading change per step (radians at action 1.0).
        max_steps: Episode length cap before truncation.
        seed: RNG seed for default layout generation.
    """

    width: float = 10.0
    height: float = 10.0
    odors: list[OdorSource] = field(default_factory=list)
    obstacles: list[Obstacle] = field(default_factory=list)
    goal: Optional[Goal] = None
    start: tuple[float, float] = (1.0, 5.0)
    heading: float = 0.0
    speed: float = 0.5
    turn_rate: float = 0.4
    max_steps: int = 500
    seed: int = 0

    def __post_init__(self) -> None:
        if self.goal is None:
            self.goal = Goal((self.width - 1.0, self.height / 2))
        if not self.odors:
            self.odors = [
                OdorSource("food_a", (self.width - 1.0, self.height / 2), 1.0, 2.0),
                OdorSource("food_b", (self.width / 2, self.height - 1.0), 0.6, 2.0),
                OdorSource("food_c", (self.width / 2, 1.0), 0.4, 2.0),
            ]
        self._rng = np.random.default_rng(self.seed)
        self._looming_steps = 0
        self.reset()

    # -- state ---------------------------------------------------------
    def reset(
        self, seed: Optional[int] = None
    ) -> dict[str, object]:
        """Reset fly pose/clock; returns the initial observation dict."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.position = np.asarray(self.start, dtype=np.float32).copy()
        self.heading = float(self.heading)
        self.step_count = 0
        self._looming_steps = 0
        self._prev_goal_dist = float(
            np.linalg.norm(self.position - self.goal.xy())  # type: ignore[union-attr]
        )
        return self._observation(reward=0.0, done=False, info={})

    @property
    def position_xyz(self) -> np.ndarray:
        """Fly position as an (x, y, 0) float32 triple (3D-ready)."""
        return np.array([self.position[0], self.position[1], 0.0], dtype=np.float32)

    # -- stimuli ---------------------------------------------------------
    def trigger_looming(self, duration_steps: int = 5) -> None:
        """Fire the visual looming-threat stimulus for N steps."""
        self._looming_steps = max(self._looming_steps, int(duration_steps))

    def _sensory_vector(self) -> np.ndarray:
        vec = np.zeros(len(SENSOR_CHANNELS), dtype=np.float32)
        spec = sensor_spec()
        for i, odor in enumerate(self.odors[:3]):
            d = float(np.linalg.norm(self.position - odor.xy()))
            vec[spec[f"odor_{i}"]] = odor.concentration * float(
                np.exp(-d / max(odor.radius, 1e-6))
            )
        if self._looming_steps > 0:
            vec[spec["visual_looming"]] = 1.0
        # Crude optic-flow proxies: goal/obstacle bearing split L/R.
        if self.goal is not None:
            to_goal = self.goal.xy() - self.position
            bearing = float(np.arctan2(to_goal[1], to_goal[0]) - self.heading)
            bearing = float(np.arctan2(np.sin(bearing), np.cos(bearing)))
            vec[spec["visual_motion_left"]] = max(0.0, bearing)
            vec[spec["visual_motion_right"]] = max(0.0, -bearing)
            dist = float(np.linalg.norm(to_goal)) + 1e-6
            vec[spec["goal_gradient"]] = float(np.exp(-dist / 3.0))
        vec[spec["proprio_heading_sin"]] = float(np.sin(self.heading))
        vec[spec["proprio_heading_cos"]] = float(np.cos(self.heading))
        for ob in self.obstacles:
            if np.linalg.norm(self.position - ob.xy()) < ob.radius + 0.3:
                vec[spec["touch"]] = 1.0
                break
        return vec

    def _observation(
        self, reward: float, done: bool, info: dict
    ) -> dict[str, object]:
        return {
            "position": self.position.copy(),
            "position_xyz": self.position_xyz,
            "heading": float(self.heading),
            "sensory_input": self._sensory_vector(),
            "reward": float(reward),
            "done": bool(done),
            "step": int(self.step_count),
            **info,
        }

    # -- mapping to connectome inputs -----------------------------------
    def project_to_connectome(
        self,
        sensory: np.ndarray,
        channel_to_neurons: dict[str, Sequence[int]],
        n_neurons: int,
    ) -> np.ndarray:
        """Scatter a sensory vector onto dense connectome input (n_neurons,).

        Each named channel's value is added to every neuron listed for
        that channel. Channels missing from the map contribute nothing.
        """
        out = np.zeros(n_neurons, dtype=np.float32)
        spec = sensor_spec()
        sensory = np.asarray(sensory, dtype=np.float32)
        for name, idxs in channel_to_neurons.items():
            if name not in spec:
                raise KeyError(
                    f"unknown sensory channel {name!r}; expected one of {list(spec)}"
                )
            for i in idxs:
                out[int(i)] += float(sensory[spec[name]])
        return out

    # -- dynamics ---------------------------------------------------------
    def _parse_action(self, action: Action) -> np.ndarray:
        if action is None:
            return np.zeros(len(MOTOR_CHANNELS), dtype=np.float32)
        if isinstance(action, dict):
            vec = np.zeros(len(MOTOR_CHANNELS), dtype=np.float32)
            spec = motor_spec()
            for k, v in action.items():
                if k not in spec:
                    raise KeyError(f"unknown motor channel {k!r}; expected {list(spec)}")
                vec[spec[k]] = float(v)
            return vec
        vec = np.asarray(action, dtype=np.float32).ravel()
        if vec.shape[0] != len(MOTOR_CHANNELS):
            raise ValueError(
                f"action must have {len(MOTOR_CHANNELS)} motor channels "
                f"{MOTOR_CHANNELS}, got shape {vec.shape}"
            )
        return np.clip(vec, -1.0, 1.0)

    def step(
        self,
        action: Action = None,
        *,
        event: Event = None,
    ) -> tuple[dict[str, object], float, bool, dict[str, object]]:
        """Advance one step: ``step(action, event={...})``.

        ``event`` may be ``{"looming": n_steps}`` / ``"looming"`` to fire
        the looming stimulus this step. For convenience a dict action
        containing an ``"event"`` key is also accepted.

        Returns:
            (observation, reward, done, info) — gym-style minimal API.
        """
        ev: Event = event
        if isinstance(action, dict) and "event" in action:
            ev = action.pop("event")  # type: ignore[union-attr]
        if ev == "looming":
            self.trigger_looming(1)
        elif isinstance(ev, dict) and "looming" in ev:
            self.trigger_looming(int(ev["looming"]))

        act = self._parse_action(action)
        spec = motor_spec()
        turn = float(act[spec["turn_left"]] - act[spec["turn_right"]])
        fwd = float(act[spec["forward"]] - act[spec["backward"]])
        if act[spec["stop"]] > 0.5:
            fwd, turn = 0.0, 0.0
        self.heading += turn * self.turn_rate
        vel = np.array(
            [np.cos(self.heading), np.sin(self.heading)], dtype=np.float32
        )
        self.position = self.position + vel * (fwd * self.speed)
        self.position[0] = float(np.clip(self.position[0], 0.0, self.width))
        self.position[1] = float(np.clip(self.position[1], 0.0, self.height))

        reward, hit = -0.01, False
        for ob in self.obstacles:
            delta = self.position - ob.xy()
            dist = float(np.linalg.norm(delta))
            if dist < ob.radius:
                hit = True
                reward -= 1.0
                if dist > 1e-9:
                    self.position = ob.xy() + delta / dist * ob.radius
        if self._looming_steps > 0:
            reward -= 0.1
            # Decremented after the observation is built (below) so the
            # looming channel is still active in this step's sensory vector.

        assert self.goal is not None
        goal_dist = float(np.linalg.norm(self.position - self.goal.xy()))
        reward += (self._prev_goal_dist - goal_dist) * 2.0
        self._prev_goal_dist = goal_dist
        reached = goal_dist <= self.goal.radius
        if reached:
            reward += 10.0
        self.step_count += 1
        done = bool(reached or self.step_count >= self.max_steps)
        info: dict[str, object] = {
            "goal_distance": goal_dist,
            "reached_goal": reached,
            "obstacle_hit": hit,
            "looming_active": self._looming_steps > 0,
            "truncated": bool(self.step_count >= self.max_steps and not reached),
        }
        obs = self._observation(reward, done, info)
        if self._looming_steps > 0:
            self._looming_steps -= 1
        return obs, float(reward), done, info
