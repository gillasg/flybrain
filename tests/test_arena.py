"""VirtualArena step/reward/sensory invariants."""

import numpy as np

from flybrain.arena import (
    MOTOR_CHANNELS,
    SENSOR_CHANNELS,
    Goal,
    Obstacle,
    VirtualArena,
    sensor_spec,
)


def test_specs_named_and_dimensioned():
    spec = sensor_spec()
    assert set(spec) == set(SENSOR_CHANNELS)
    assert len(SENSOR_CHANNELS) == 10
    assert len(MOTOR_CHANNELS) == 5
    assert spec["visual_looming"] == 3


def test_step_forward_moves_and_shapes():
    arena = VirtualArena(seed=0)
    obs0 = arena.reset()
    assert obs0["sensory_input"].shape == (10,)
    assert obs0["position_xyz"].shape == (3,)
    assert float(obs0["position_xyz"][2]) == 0.0
    obs, reward, done, info = arena.step(action=[0, 0, 1, 0, 0])
    assert obs["position"][0] > obs0["position"][0]  # heading 0 = +x
    assert obs["sensory_input"].shape == (10,)
    assert isinstance(done, bool)
    assert info["goal_distance"] >= 0


def test_goal_reached_reward_and_done():
    arena = VirtualArena(
        seed=0, start=(1.0, 5.0), goal=Goal((2.0, 5.0), radius=0.5)
    )
    obs, reward, done, info = arena.step(action=[0, 0, 1, 0, 0])
    assert done is True
    assert info["reached_goal"] is True
    assert reward > 5.0  # +10 goal bonus dominates shaping/step cost


def test_obstacle_collision_penalty_and_pushout():
    arena = VirtualArena(
        seed=0,
        start=(1.0, 5.0),
        heading=0.0,
        obstacles=[Obstacle((1.4, 5.0), radius=0.5)],
    )
    obs, reward, done, info = arena.step(action=[0, 0, 1, 0, 0])
    assert info["obstacle_hit"] is True
    dist = float(np.linalg.norm(obs["position"] - np.array([1.4, 5.0])))
    assert dist >= 0.5 - 1e-6  # pushed out to the obstacle boundary


def test_looming_event_sets_sensory_channel():
    arena = VirtualArena(seed=0)
    obs, reward, done, info = arena.step(
        action=[0, 0, 0, 0, 1], event="looming"
    )
    assert float(obs["sensory_input"][sensor_spec()["visual_looming"]]) == 1.0


def test_project_to_connectome_scatter():
    arena = VirtualArena(seed=0)
    obs = arena.reset()
    vec = arena.project_to_connectome(
        obs["sensory_input"], {"odor_0": [0, 1], "visual_looming": [2]}, 10
    )
    assert vec.shape == (10,)
    assert float(vec[0]) > 0  # odor plume at start has decayed but positive
    assert float(vec[2]) == 0.0  # no looming at reset
