"""Anatomical L/R wiring: side separation, DN steering, DAN modulation.

Synthetic annotation fixture only (no downloads). Row indices are the
neuron identities asserted throughout; see ``fixture_annotations``.
"""

import inspect

import numpy as np
import pytest

from flybrain.anatomical import build_anatomical_wiring, dopamine_gain_vector
from flybrain.arena import (
    DEFAULT_WIRING_MODE,
    MOTOR_CHANNELS,
    SENSOR_CHANNELS,
    build_motor_map,
    build_sensory_map,
    build_wiring_maps,
)

# Neuron indices in the fixture.
OPTIC_L, OPTIC_R = 0, 1
VIS_L, VIS_R = 2, 3  # retinal visual afferents (cell_class=visual)
ORN_L = 4
ALPN_L, ALPN_R = 5, 6
CX_L, CX_R = 7, 8
MECH_L = 9
DAN_L, DAN_R = 10, 11
KC_L = 12
MBON_R = 13
DNA01_L, DNA01_R = 14, 15  # cell_type == DNa01
DNA02_L = 16  # hemibrain_type == DNa02
DNP09_R = 17  # hemibrain_type == DNp09, cell_type == DNp71
DNG_L, DNG_R = 18, 19  # generic DN* (cell_type)
DN_CENTER = 20
OVIDN_L = 21  # descending but NOT DN-prefixed (egg-laying oviDN)
MOTOR_L, MOTOR_R = 22, 23
OTHER = 24
DNPE_L = 25  # generic DN* (cell_type DNpe008)


def fixture_annotations() -> dict[str, np.ndarray]:
    n = 26

    def col(default, updates):
        arr = np.array([default] * n, dtype=object)
        for idx, val in updates.items():
            arr[idx] = val
        return arr

    return {
        "super_class": col(
            "central",
            {
                OPTIC_L: "optic", OPTIC_R: "optic",
                VIS_L: "sensory", VIS_R: "sensory", ORN_L: "sensory",
                MECH_L: "sensory",
                DNA01_L: "descending", DNA01_R: "descending",
                DNA02_L: "descending", DNP09_R: "descending",
                DNG_L: "descending", DNG_R: "descending",
                DN_CENTER: "descending", OVIDN_L: "descending",
                MOTOR_L: "motor", MOTOR_R: "motor", DNPE_L: "descending",
            },
        ),
        "cell_class": col(
            "",
            {
                OPTIC_L: "ME", OPTIC_R: "ME",
                VIS_L: "visual", VIS_R: "visual", ORN_L: "olfactory",
                ALPN_L: "ALPN", ALPN_R: "ALPN",
                CX_L: "CX", CX_R: "CX", MECH_L: "mechanosensory",
                DAN_L: "DAN", DAN_R: "DAN", KC_L: "Kenyon_Cell",
                MBON_R: "MBON",
            },
        ),
        "cell_sub_class": col(
            "",
            {ALPN_L: "uniglomerular", ALPN_R: "multiglomerular"},
        ),
        "cell_type": col(
            "",
            {
                OPTIC_L: "L1", OPTIC_R: "L2",
                VIS_L: "R1-6", VIS_R: "R1-6",
                ALPN_L: "VC3_adPN",
                DNA01_L: "DNa01", DNA01_R: "DNa01",
                DNP09_R: "DNp71",
                DNG_L: "DNg07", DNG_R: "DNg07",
                DN_CENTER: "DNg12_b", OVIDN_L: "oviDNa_b",
                DNPE_L: "DNpe008",
            },
        ),
        "hemibrain_type": col(
            "",
            {
                DNA01_L: "VES006",
                DNA02_L: "DNa02",
                DNP09_R: "DNp09",
                OVIDN_L: "SLP410",
                DAN_L: "PAM01",
            },
        ),
        "side": col(
            "left",
            {
                OPTIC_R: "right", VIS_R: "right", ALPN_R: "right",
                CX_R: "right", DAN_R: "right", KC_L: "left",
                MBON_R: "right", DNA01_R: "right", DNP09_R: "right",
                DNG_R: "right", MOTOR_R: "right",
                DN_CENTER: "center",
            },
        ),
        "top_nt": col(
            "acetylcholine",
            {DAN_L: "dopamine", DAN_R: "dopamine", KC_L: "dopamine"},
        ),
        "flow": col("intrinsic", {}),
    }


@pytest.fixture()
def ann() -> dict[str, np.ndarray]:
    return fixture_annotations()


def test_side_separation_optic_and_turn(ann):
    w = build_anatomical_wiring(ann)
    left_optic = set(w.sensory["visual_motion_left"].tolist())
    right_optic = set(w.sensory["visual_motion_right"].tolist())
    assert left_optic == {OPTIC_L, VIS_L}
    assert right_optic == {OPTIC_R, VIS_R}
    assert left_optic.isdisjoint(right_optic)

    assert set(w.motor["turn_left"].tolist()) == {DNA01_L, DNA02_L, DNG_L, DNPE_L}
    assert set(w.motor["turn_right"].tolist()) == {DNA01_R, DNP09_R, DNG_R}
    assert set(w.motor["turn_left"].tolist()).isdisjoint(w.motor["turn_right"].tolist())

    # Looming is bilateral: both sides' optic/visual pools, nothing else.
    assert set(w.sensory["visual_looming"].tolist()) == {
        OPTIC_L, OPTIC_R, VIS_L, VIS_R
    }


def test_dn_steering_only_in_turn_channels(ann):
    w = build_anatomical_wiring(ann)
    named = {DNA01_L, DNA01_R, DNA02_L, DNP09_R}
    assert set(w.modulatory["named_steering_dn"].tolist()) == named
    assert w.coverage["named_steering_DN_all"] == 4
    assert named <= (
        set(w.motor["turn_left"].tolist()) | set(w.motor["turn_right"].tolist())
    )
    for channel in ("forward", "backward", "stop"):
        assert named.isdisjoint(w.motor[channel].tolist()), channel
    # Generic DN* also steering-only; center-side DN is in no motor map.
    generic = {DNG_L, DNG_R, DNPE_L}
    for channel in ("forward", "backward", "stop"):
        assert generic.isdisjoint(w.motor[channel].tolist()), channel
    for channel in MOTOR_CHANNELS:
        assert DN_CENTER not in w.motor[channel].tolist()
    # Forward pool = motor super_class + non-DN descending (oviDN), only.
    assert set(w.motor["forward"].tolist()) == {MOTOR_L, MOTOR_R, OVIDN_L}


def test_named_steering_only_mode(ann):
    w = build_anatomical_wiring(ann, named_steering_only=True)
    assert set(w.motor["turn_left"].tolist()) == {DNA01_L, DNA02_L}
    assert set(w.motor["turn_right"].tolist()) == {DNA01_R, DNP09_R}


def test_dan_modulates_only_dan(ann):
    w = build_anatomical_wiring(ann)
    assert set(w.modulatory["dan_dopaminergic"].tolist()) == {DAN_L, DAN_R}
    gain = dopamine_gain_vector(w, 26, strength=0.5)
    assert float(gain[DAN_L]) == pytest.approx(1.5)
    assert float(gain[DAN_R]) == pytest.approx(1.5)
    others = np.delete(gain, [DAN_L, DAN_R])
    assert np.all(others == 1.0)  # Kenyon (dopamine top_nt) NOT modulated
    assert float(gain[KC_L]) == 1.0
    # DAN never appears in any sensory/motor channel map.
    for mapping in (w.sensory, w.motor):
        for idxs in mapping.values():
            assert DAN_L not in idxs.tolist()
            assert DAN_R not in idxs.tolist()


def test_sensory_pools_by_type(ann):
    w = build_anatomical_wiring(ann)
    assert set(w.sensory["odor_0"].tolist()) == {ALPN_L}
    assert set(w.sensory["odor_1"].tolist()) == {ALPN_R}
    assert set(w.sensory["odor_2"].tolist()) == {ALPN_L, ALPN_R}
    assert set(w.sensory["touch"].tolist()) == {MECH_L}
    assert set(w.sensory["goal_gradient"].tolist()) == {MBON_R}
    assert set(w.sensory["proprio_heading_sin"].tolist()) == {CX_L, CX_R}
    assert set(w.sensory["proprio_heading_cos"].tolist()) == {CX_L, CX_R}
    # ORN input stage reported, not wired as projection neurons.
    assert w.coverage["olfactory_receptor_neurons"] == 1
    assert ORN_L not in w.sensory["odor_0"].tolist()


def test_empty_groups_reported_not_fabricated(ann):
    w = build_anatomical_wiring(ann)
    # No annotation column encodes backward/stop: honestly empty.
    assert w.motor["backward"].size == 0
    assert w.motor["stop"].size == 0
    assert w.coverage["motor:backward"] == 0
    assert w.coverage["motor:stop"] == 0
    # Dropping MBON rows' class empties goal_gradient instead of guessing.
    ann2 = dict(ann)
    ann2["cell_class"] = ann["cell_class"].copy()
    ann2["cell_class"][MBON_R] = ""
    w2 = build_anatomical_wiring(ann2)
    assert w2.sensory["goal_gradient"].size == 0
    assert w2.coverage["mushroom_body_output_MBON"] == 0


def test_missing_columns_degrade_to_empty(ann):
    # Only super_class + side: DN/ALPN/etc. definitions have no evidence.
    partial = {
        "super_class": ann["super_class"],
        "side": ann["side"],
    }
    w = build_anatomical_wiring(partial)
    assert w.coverage["named_steering_DN_all"] == 0
    assert w.coverage["descending_DN_all"] == 0
    assert w.sensory["odor_0"].size == 0
    # ...but super_class optic pools still resolve by side.
    assert set(w.sensory["visual_motion_left"].tolist()) == {OPTIC_L}
    assert w.motor["forward"].size >= 2  # motor super_class pool


def test_cap_is_seeded_subset_of_pool(ann):
    w_full = build_anatomical_wiring(ann)
    w_cap = build_anatomical_wiring(ann, seed=7, max_per_channel=1, max_per_motor=1)
    for channel, idxs in w_cap.sensory.items():
        assert idxs.size <= 1
        assert set(idxs.tolist()) <= set(w_full.sensory[channel].tolist())
    again = build_anatomical_wiring(ann, seed=7, max_per_channel=1)
    for channel in w_cap.sensory:
        assert np.array_equal(w_cap.sensory[channel], again.sensory[channel])


def test_arena_integration_default_anatomical(ann):
    assert DEFAULT_WIRING_MODE == "anatomical"
    assert inspect.signature(build_wiring_maps).parameters["mode"].default == "anatomical"
    sensory, motor, info = build_wiring_maps(26, annotations=ann)
    assert info["mode"] == "anatomical"
    assert set(sensory) == set(SENSOR_CHANNELS)
    assert set(motor) == set(MOTOR_CHANNELS)
    w = build_anatomical_wiring(ann, max_per_channel=256)
    assert np.array_equal(motor["turn_left"], w.motor["turn_left"])

    sensory2, info2 = build_sensory_map(26, annotations=ann)
    motor2, _ = build_motor_map(26, annotations=ann)
    assert set(sensory2) == set(SENSOR_CHANNELS)
    assert set(motor2) == set(MOTOR_CHANNELS)
    assert info2["mode"] == "anatomical"


def test_arena_random_baseline_selectable(ann):
    sensory, motor, info = build_wiring_maps(
        26, mode="random", annotations=ann, seed=0, per_channel=2
    )
    assert info["mode"] == "random"
    assert set(sensory) == set(SENSOR_CHANNELS)
    assert set(motor) == set(MOTOR_CHANNELS)
    # Random split of descending+motor pool fills all five channels here.
    assert all(m.size > 0 for m in motor.values())
    # cell_types-only path (super_class labels) also works.
    sensory3, _motor3, _ = build_wiring_maps(
        26, mode="random", cell_types=ann["super_class"], seed=0, per_channel=2
    )
    assert set(sensory3) == set(SENSOR_CHANNELS)


def test_arena_anatomical_requires_annotations():
    with pytest.raises(ValueError, match="anatomical"):
        build_wiring_maps(26, mode="anatomical")
    with pytest.raises(ValueError, match="random|anatomical"):
        build_wiring_maps(26, mode="sideways", annotations={})
