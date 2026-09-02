"""mini_collider.interactions — hard-scattering process models."""

from mini_collider.interactions.gg_fusion import GGFusionProcess
from mini_collider.interactions.qq_zz import QQtoZZProcess
from mini_collider.interactions.process_registry import ProcessRegistry

__all__ = ["GGFusionProcess", "QQtoZZProcess", "ProcessRegistry"]
