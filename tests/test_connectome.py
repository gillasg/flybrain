"""Synthetic connectome + engine invariants (offline, <5s)."""

import numpy as np
import pytest

from flybrain.connectome import (
    ConnectomeData,
    ConnectomeEngine,
    _positions_by_root_id,
    load_connectome,
    synthetic_connectome,
)


def test_synthetic_deterministic_and_shaped():
    a = synthetic_connectome(n_neurons=200, seed=42)
    b = synthetic_connectome(n_neurons=200, seed=42)
    assert a.n_neurons == 200
    assert a.positions.shape == (200, 3)
    assert a.cell_types.shape == (200,)
    assert a.n_synapses > 0
    np.testing.assert_array_equal(a.positions, b.positions)
    np.testing.assert_array_equal(a.weights, b.weights)
    assert np.any(a.weights < 0)  # signed: inhibitory fraction present
    assert np.any(a.weights > 0)


def test_engine_shapes_and_no_spontaneous_spikes():
    data = synthetic_connectome(n_neurons=200, seed=0)
    engine = ConnectomeEngine(data)
    out = engine.run(steps=50)
    assert out["spikes"].shape == (50, 200)
    assert out["spikes"].dtype == bool
    assert out["voltages"].shape == (50, 200)
    # Resting network with no drive: nothing crosses threshold.
    assert int(out["spikes"].sum()) == 0
    np.testing.assert_allclose(out["voltages"][0], -52.0)


def test_engine_driven_spiking_and_reset():
    data = synthetic_connectome(n_neurons=200, seed=1)
    engine = ConnectomeEngine(data)
    drive = np.full(data.n_neurons, 8.0, dtype=np.float32)
    out = engine.run(steps=30, external_input=drive)
    assert int(out["spikes"].sum()) > 0
    assert out["spike_counts"].shape == (200,)
    engine.reset()
    assert engine.step_count == 0
    out2 = engine.run(steps=5)
    assert int(out2["spikes"].sum()) == 0


def test_refractory_enforced_single_neuron():
    data = ConnectomeData(
        pre=np.array([], dtype=np.int64),
        post=np.array([], dtype=np.int64),
        weights=np.array([], dtype=np.float32),
        positions=np.zeros((1, 3), dtype=np.float32),
        cell_types=np.array(["central"]),
        neuron_ids=np.array(["n0"]),
    )
    engine = ConnectomeEngine(data)
    out = engine.run(steps=40, external_input=np.array([8.0], dtype=np.float32))
    spike_steps = np.flatnonzero(out["spikes"][:, 0])
    assert spike_steps.size >= 3
    gaps = np.diff(spike_steps)
    assert int(gaps.min()) >= 3  # refractory window respected


def test_rate_mode_shapes_and_nonneg():
    data = synthetic_connectome(n_neurons=100, seed=2)
    engine = ConnectomeEngine(data, mode="rate")
    out = engine.run(steps=10, external_input=np.full(100, 5.0, dtype=np.float32))
    assert out["spikes"].shape == (10, 100)
    assert float(out["spikes"].min()) >= 0.0
    assert float(out["firing_rates_hz"].min()) >= 0.0


def test_positions_by_root_id_aligns_and_reports_coverage():
    # Label table is unsorted and missing one root id (99).
    label_ids = np.array([30, 10, 20])
    xyz = np.array([[3.0, 3.0, 3.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    root_ids = np.array([10, 20, 30, 99])
    positions, coverage = _positions_by_root_id(root_ids, label_ids, xyz)
    np.testing.assert_array_equal(
        positions,
        np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [0, 0, 0]], dtype=np.float32),
    )
    assert coverage == 0.75


def test_loader_missing_data_is_graceful(monkeypatch, tmp_path):
    monkeypatch.delenv("FLYBRAIN_CONNECTOME_PATH", raising=False)
    with pytest.raises(FileNotFoundError, match="FLYBRAIN_CONNECTOME_PATH"):
        load_connectome()
    with pytest.raises(FileNotFoundError, match="not a supported"):
        load_connectome(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        load_connectome(tmp_path / "missing.npz")


def test_loader_npz_roundtrip(tmp_path):
    data = synthetic_connectome(n_neurons=50, seed=3)
    path = tmp_path / "synth.npz"
    np.savez(
        path,
        pre=data.pre,
        post=data.post,
        weights=data.weights,
        positions=data.positions,
        cell_types=data.cell_types,
        neuron_ids=data.neuron_ids,
    )
    loaded = load_connectome(path)
    assert loaded.n_neurons == 50
    np.testing.assert_array_equal(loaded.positions, data.positions)
    np.testing.assert_array_equal(loaded.weights, data.weights)
