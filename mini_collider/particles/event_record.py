"""
EventRecord — stores all particles and metadata for a single collision event.

The EventRecord is the central data structure passed between the Monte Carlo
generator, decay engine, detector, and reconstruction modules.

Each particle is assigned a unique integer particle_id within the event.
Parent-child relationships are stored by id on each ParticleState, forming
a decay tree that can be traversed from any node.

Truth information (Monte Carlo truth) is preserved intact in the EventRecord.
The detector and reconstruction modules should not modify it; they attach
their own DetectorEvent and ReconstructedEvent alongside it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Iterator
import numpy as np

from mini_collider.particles.particle_state import ParticleState


@dataclass
class EventRecord:
    """
    Complete record of one simulated collision event.

    Attributes
    ----------
    event_id      : globally unique event identifier
    process_type  : string tag, e.g. "gg_fusion", "qq_zz"
    weight        : event weight (1.0 for unweighted events)
    sqrt_s_hat    : partonic centre-of-mass energy [GeV]
    particles     : dict[particle_id -> ParticleState]
    _next_pid     : internal counter for assigning particle_ids
    """

    event_id: int = 0
    process_type: str = "unknown"
    weight: float = 1.0
    sqrt_s_hat: float = 0.0                    # partonic √ŝ [GeV]
    particles: Dict[int, ParticleState] = field(default_factory=dict)
    _next_pid: int = field(default=0, repr=False)

    # ------------------------------------------------------------------
    # Particle management
    # ------------------------------------------------------------------

    def add_particle(self, p: ParticleState) -> int:
        """
        Register *p* in this event, assign it a particle_id, and return it.

        The particle's event_id is also updated to match this event.
        """
        pid = self._next_pid
        self._next_pid += 1
        p.particle_id = pid
        p.event_id = self.event_id
        self.particles[pid] = p
        return pid

    def get(self, particle_id: int) -> ParticleState:
        """Return the particle with the given id. Raises KeyError if missing."""
        return self.particles[particle_id]

    def __iter__(self) -> Iterator[ParticleState]:
        return iter(self.particles.values())

    def __len__(self) -> int:
        return len(self.particles)

    # ------------------------------------------------------------------
    # Convenience filters
    # ------------------------------------------------------------------

    def all_particles(self) -> List[ParticleState]:
        return list(self.particles.values())

    def by_status(self, status: str) -> List[ParticleState]:
        return [p for p in self.particles.values() if p.status == status]

    def stable_final_state(self) -> List[ParticleState]:
        """All final-state stable particles (status == 'final')."""
        return self.by_status("final")

    def undecayed(self) -> List[ParticleState]:
        return self.by_status("undecayed")

    def by_name(self, name: str) -> List[ParticleState]:
        return [p for p in self.particles.values() if p.name == name]

    def charged_leptons(self) -> List[ParticleState]:
        lepton_names = {"e-", "e+", "mu-", "mu+", "tau-", "tau+"}
        return [p for p in self.particles.values() if p.name in lepton_names and p.status == "final"]

    def truth_leptons(self) -> List[ParticleState]:
        """Stable charged leptons in the final state (truth level)."""
        return self.charged_leptons()

    # ------------------------------------------------------------------
    # Decay tree
    # ------------------------------------------------------------------

    def get_children(self, particle_id: int) -> List[ParticleState]:
        """Direct children of the particle with *particle_id*."""
        p = self.particles[particle_id]
        return [self.particles[c] for c in p.child_ids if c in self.particles]

    def get_descendants(self, particle_id: int) -> List[ParticleState]:
        """All descendants (recursive) of the particle with *particle_id*."""
        result: List[ParticleState] = []
        stack = list(self.get_children(particle_id))
        while stack:
            node = stack.pop()
            result.append(node)
            stack.extend(self.get_children(node.particle_id))
        return result

    def get_ancestors(self, particle_id: int) -> List[ParticleState]:
        """All ancestors (recursive) of the particle with *particle_id*."""
        result: List[ParticleState] = []
        p = self.particles[particle_id]
        while p.parent_id >= 0:
            p = self.particles[p.parent_id]
            result.append(p)
        return result

    def decay_tree_str(self, particle_id: Optional[int] = None, indent: int = 0) -> str:
        """
        Return a human-readable string of the decay tree.

        If *particle_id* is None, starts from all particles with no parent.
        """
        lines = []
        if particle_id is None:
            roots = [p for p in self.particles.values() if p.parent_id < 0]
            for r in roots:
                lines.append(self.decay_tree_str(r.particle_id, indent=0))
            return "\n".join(lines)
        p = self.particles[particle_id]
        prefix = "  " * indent
        lines.append(f"{prefix}[{p.particle_id}] {p.name}  E={p.E:.4g} GeV  m={p.invariant_mass:.4g} GeV  ({p.status})")
        for child_id in p.child_ids:
            if child_id in self.particles:
                lines.append(self.decay_tree_str(child_id, indent + 1))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"EventRecord(id={self.event_id}, process={self.process_type!r}, "
            f"n_particles={len(self.particles)}, weight={self.weight:.4g})"
        )
