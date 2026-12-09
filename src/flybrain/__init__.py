"""Flybrain shared base: connectome engine, arena, hooks, frame export."""

from flybrain.arena import (
    MOTOR_CHANNELS,
    SENSOR_CHANNELS,
    VirtualArena,
    motor_spec,
    sensor_spec,
)
from flybrain.connectome import (
    ConnectomeData,
    ConnectomeEngine,
    load_connectome,
    synthetic_connectome,
)
from flybrain.export import (
    FRAME_SCHEMA,
    FRAME_VERSION,
    export_frame,
    pack_frame,
    unpack_frame,
)
from flybrain.hooks import (
    LatentBridgeClient,
    LatentBridgeServer,
    SpikeRecorder,
)

__all__ = [
    "ConnectomeData",
    "ConnectomeEngine",
    "load_connectome",
    "synthetic_connectome",
    "VirtualArena",
    "SENSOR_CHANNELS",
    "MOTOR_CHANNELS",
    "sensor_spec",
    "motor_spec",
    "SpikeRecorder",
    "LatentBridgeServer",
    "LatentBridgeClient",
    "FRAME_VERSION",
    "FRAME_SCHEMA",
    "export_frame",
    "pack_frame",
    "unpack_frame",
]

__version__ = "0.1.0"
