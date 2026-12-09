"""Frame export contract: roundtrip, colours, intensities, version."""

import numpy as np
import pytest

from flybrain.export import (
    FRAME_SCHEMA,
    FRAME_VERSION,
    export_frame,
    pack_frame,
    region_colors,
    spike_intensities,
    unpack_frame,
)


def test_frame_version_and_schema():
    assert FRAME_VERSION == 1
    assert FRAME_SCHEMA["frame_version"] == 1
    assert set(FRAME_SCHEMA["fields"]) >= {"positions", "colors", "intensities"}


def test_region_colors_deterministic():
    labels = np.array(["optic", "central", "optic", "sensory"])
    colors = region_colors(labels)
    assert colors.shape == (4, 3) and colors.dtype == np.uint8
    np.testing.assert_array_equal(colors[0], colors[2])  # same region, same colour
    assert not np.array_equal(colors[0], colors[1])
    assert int(colors.min()) >= 128  # lifted off near-black


def test_spike_intensities():
    spikes = np.array([True, False, False])
    volts = np.array([-45.0, -48.5, -52.0], dtype=np.float32)
    inten = spike_intensities(spikes, volts)
    assert float(inten[0]) == 1.0
    assert float(inten[1]) == pytest.approx(0.5, abs=1e-6)
    assert float(inten[2]) == 0.0


def test_export_pack_unpack_roundtrip():
    rng = np.random.default_rng(0)
    state = {
        "positions": rng.normal(size=(6, 3)).astype(np.float32),
        "cell_types": ["optic"] * 3 + ["central"] * 3,
        "spikes": np.array([True, False, False, True, False, False]),
        "voltages": np.full(6, -48.5, dtype=np.float32),
        "arena": {"position": np.array([1.0, 2.0]), "step": 3},
        "step": 3,
        "meta": {"source": "synthetic-test"},
    }
    frame = export_frame(state)
    assert frame["version"] == FRAME_VERSION
    assert frame["positions"].dtype == np.float32
    assert frame["colors"].shape == (6, 3)
    assert float(frame["intensities"][0]) == 1.0  # spiking neuron

    restored = unpack_frame(pack_frame(frame))
    assert restored["version"] == FRAME_VERSION
    assert restored["n_neurons"] == 6
    assert restored["step"] == 3
    np.testing.assert_array_equal(restored["positions"], frame["positions"])
    np.testing.assert_array_equal(restored["colors"], frame["colors"])
    np.testing.assert_array_equal(restored["intensities"], frame["intensities"])
    assert restored["arena"]["position"] == [1.0, 2.0]
    assert restored["meta"] == {"source": "synthetic-test"}


def test_pack_rejects_wrong_version():
    frame = export_frame(
        {
            "positions": np.zeros((1, 3), dtype=np.float32),
            "spikes": np.array([False]),
        }
    )
    frame["version"] = 999
    with pytest.raises(ValueError, match="version"):
        pack_frame(frame)
