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
    "sensor_spec",
    "motor_spec",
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
