"""Thermal-tactile encoders and the integrated Thermal-π0.5 policy."""

from thermal_model.config import ThermalPi0Config
from thermal_model.contact_encoder import ThermalContactEncoder
from thermal_model.memory_bank import ThermalMemoryBank
from thermal_model.observation import (
    ContactEncoderOutput,
    IntegratedThermalOutput,
    SpatialMemoryOutput,
)
from thermal_model.prefix_adapter import ThermalPrefixAdapter
from thermal_model.spatial_memory import (
    ContactTokenBuilder,
    StateContactTokenBuilder,
    ThermalSpatialMemory,
)


def __getattr__(name: str):
    """Load Pi0.5-dependent components only when explicitly requested."""
    if name == "IntegratedThermalEncoder":
        from thermal_model.model import IntegratedThermalEncoder

        return IntegratedThermalEncoder
    if name == "ThermalPI0Pytorch":
        from thermal_model.model import ThermalPI0Pytorch

        return ThermalPI0Pytorch
    raise AttributeError(name)

__all__ = [
    "ContactEncoderOutput",
    "ContactTokenBuilder",
    "IntegratedThermalEncoder",
    "IntegratedThermalOutput",
    "SpatialMemoryOutput",
    "StateContactTokenBuilder",
    "ThermalContactEncoder",
    "ThermalMemoryBank",
    "ThermalPi0Config",
    "ThermalPI0Pytorch",
    "ThermalPrefixAdapter",
    "ThermalSpatialMemory",
]
