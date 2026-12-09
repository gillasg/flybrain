"""Recorder, lesion/dopamine/injection hooks, latent bridge loopback."""

import threading

import numpy as np

from flybrain.connectome import ConnectomeEngine, synthetic_connectome
from flybrain.hooks import (
    AdversarialInjector,
    LatentBridgeClient,
    LatentBridgeServer,
    ScheduledInjection,
    SpikeRecorder,
    apply_dopamine,
    clear_modulation,
    silence_mask_by_cell_type,
    silence_mask_by_neuron_ids,
)


def test_recorder_ring_buffer_order_and_io(tmp_path):
    rec = SpikeRecorder(n_neurons=3, capacity_steps=4)
    for i in range(6):
        row = np.zeros(3, dtype=bool)
        row[i % 3] = True
        rec.record(row)
    assert len(rec) == 4  # oldest overwritten
    rows = rec.get_all()
    assert rows.shape == (4, 3)
    # Chronological: retained rows are steps 2..5 -> cols 2,0,1,2.
    assert [int(np.argmax(r)) for r in rows] == [2, 0, 1, 2]
    path = tmp_path / "spikes.npz"
    rec.save(path)
    loaded = SpikeRecorder.load(path)
    np.testing.assert_array_equal(loaded.get_all(), rows)


def _driven_engine(seed=0):
    data = synthetic_connectome(n_neurons=200, seed=seed)
    return data, ConnectomeEngine(data)


def test_lesion_by_cell_type_silences_only_targets():
    data, engine = _driven_engine()
    mask = silence_mask_by_cell_type(data.cell_types, ["sensory"])
    assert mask.dtype == bool and mask.shape == (200,)
    engine.set_silence_mask(mask)
    drive = np.full(200, 8.0, dtype=np.float32)
    out = engine.run(steps=20, external_input=drive)
    sensory_idx = np.flatnonzero(data.cell_types == "sensory")
    assert int(out["spikes"][:, sensory_idx].sum()) == 0
    assert int(out["spikes"].sum()) > 0  # other neurons still fire


def test_lesion_by_neuron_ids():
    data = synthetic_connectome(n_neurons=20, seed=0)
    mask = silence_mask_by_neuron_ids(data.neuron_ids, [data.neuron_ids[3]])
    assert int(mask.sum()) == 1 and bool(mask[3])


def test_dopamine_gain_modulation_and_clear():
    data, engine = _driven_engine()
    gain = apply_dopamine(
        engine, data.cell_types, strength=0.5, target_types=["motor"]
    )
    motor = data.cell_types == "motor"
    np.testing.assert_allclose(gain[motor], 1.5)
    np.testing.assert_allclose(gain[~motor], 1.0)
    clear_modulation(engine)
    np.testing.assert_allclose(engine.gain.cpu().numpy(), 1.0)
    assert not bool(engine.silence_mask.any())


def test_adversarial_injector_burst_pattern():
    inj = AdversarialInjector(
        [0, 2], amplitude=8.0, n_neurons=5, interval_steps=10, duration_steps=3
    )
    assert float(inj.current(0)[0]) == 8.0
    assert float(inj.current(1)[2]) == 8.0
    assert float(inj.current(5).sum()) == 0.0  # gap between bursts
    assert float(inj.current(10)[0]) == 8.0  # next burst


def test_scheduled_injection_drives_silent_neuron():
    data = synthetic_connectome(n_neurons=50, seed=0)
    engine = ConnectomeEngine(data)
    sched = ScheduledInjection({0: {0: 8.0}, 1: {0: 8.0}}, n_neurons=50)
    spikes, _ = engine.step()
    sched.apply(engine, 0)
    spikes, _ = engine.step()
    assert bool(spikes[0]) is True or float(engine.injected_current[0]) == 8.0


def test_latent_bridge_loopback_roundtrip():
    server = LatentBridgeServer("127.0.0.1", 0)  # ephemeral port
    received: dict[str, object] = {}

    def serve_once():
        conn = server.accept()
        arr, meta = server.recv_vector(conn)
        received["arr"] = arr
        received["meta"] = meta
        server.send_vector(np.array([9.0, -9.0], dtype=np.float32), conn)

    thread = threading.Thread(target=serve_once, daemon=True)
    thread.start()
    client = LatentBridgeClient("127.0.0.1", server.port)
    payload = np.arange(12, dtype=np.float32).reshape(3, 4) * 0.5
    client.send_vector(payload, metadata={"step": 7})
    reply, _ = client.recv_vector()
    thread.join(timeout=5)
    client.close()
    server.close()
    assert not thread.is_alive()
    np.testing.assert_array_equal(received["arr"], payload)
    assert received["meta"]["step"] == 7
    np.testing.assert_array_equal(reply, np.array([9.0, -9.0], dtype=np.float32))
