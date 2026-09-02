"""
ProcessRegistry — register and sample hard-scattering processes.

The registry holds a list of (name, process, cross_section_weight) entries.
For each collision event the process is selected probabilistically based on
the configured cross-section weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any
import numpy as np

from mini_collider.collision.collider import CollisionVertex
from mini_collider.particles.event_record import EventRecord
from mini_collider.monte_carlo.rng import RNGManager


@dataclass
class _ProcessEntry:
    name: str
    process: Any             # GGFusionProcess or QQtoZZProcess
    xs_weight: float         # relative cross-section weight


class ProcessRegistry:
    """
    Registry of hard-scattering processes.

    Usage
    -----
    registry = ProcessRegistry()
    registry.register("gg_fusion", GGFusionProcess(rng), xs_weight=48.5)
    registry.register("qq_zz",     QQtoZZProcess(rng),   xs_weight=17.6)

    result = registry.run(vertex, event, rng)
    """

    def __init__(self) -> None:
        self._entries: List[_ProcessEntry] = []

    def register(self, name: str, process, xs_weight: float) -> None:
        self._entries.append(_ProcessEntry(name=name, process=process, xs_weight=xs_weight))

    def sample_process_name(self, rng: RNGManager) -> str:
        """Randomly select a process name weighted by cross-section."""
        names   = [e.name       for e in self._entries]
        weights = [e.xs_weight  for e in self._entries]
        return str(rng.choice(names, weights=weights))

    def run(
        self,
        process_name: str,
        vertex: CollisionVertex,
        event: EventRecord,
    ):
        """
        Execute the named process.

        Returns the primary particle(s) produced (e.g. Higgs, ZZ pair).
        """
        for entry in self._entries:
            if entry.name == process_name:
                return entry.process.produce(vertex, event)
        raise KeyError(f"Process '{process_name}' not registered")

    @property
    def process_names(self) -> List[str]:
        return [e.name for e in self._entries]
