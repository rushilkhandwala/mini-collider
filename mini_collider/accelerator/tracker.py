"""
LatticeTracker — single-particle tracking through a BeamlineLattice.

Tracks a ParticleState through each element in sequence and records
the trajectory (snapshot of position + momentum after each element).
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np

from mini_collider.accelerator.lattice import BeamlineLattice
from mini_collider.particles.particle_state import ParticleState


class LatticeTracker:
    """
    Single-particle tracker through a BeamlineLattice.

    Parameters
    ----------
    lattice : BeamlineLattice to track through
    """

    def __init__(self, lattice: BeamlineLattice) -> None:
        self.lattice = lattice

    def track(
        self, particle: ParticleState, record_all: bool = True
    ) -> Tuple[ParticleState, List[ParticleState]]:
        """
        Transport *particle* through all elements of the lattice.

        Parameters
        ----------
        particle    : initial ParticleState
        record_all  : if True, record state after every element

        Returns
        -------
        final_state : ParticleState after the last element
        snapshots   : list of ParticleState after each element (empty if record_all=False)
        """
        state = particle
        snapshots: List[ParticleState] = []
        for element in self.lattice:
            state = element.track_particle(state)
            if record_all:
                snapshots.append(state)
        return state, snapshots

    def track_many(
        self, particles: List[ParticleState], record_all: bool = False
    ) -> List[Tuple[ParticleState, List[ParticleState]]]:
        """
        Track multiple particles through the lattice.

        Returns list of (final_state, snapshots) tuples.
        """
        return [self.track(p, record_all=record_all) for p in particles]

    def trajectory_array(
        self, particle: ParticleState
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Track *particle* and return full trajectory as NumPy arrays.

        Returns
        -------
        positions : np.ndarray of shape (N+1, 3) — position at each element exit
        momenta   : np.ndarray of shape (N+1, 3) — momentum at each element exit
        """
        states: List[ParticleState] = [particle]
        state = particle
        for element in self.lattice:
            state = element.track_particle(state)
            states.append(state)
        positions = np.array([s.position for s in states])
        momenta   = np.array([s.p3        for s in states])
        return positions, momenta
