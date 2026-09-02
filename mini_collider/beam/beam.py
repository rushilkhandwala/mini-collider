"""
Beam — a collection of particles representing a particle beam.

A Beam is an ensemble of ParticleState objects sampled from physically
meaningful transverse and longitudinal phase-space distributions.

Physical model
--------------
The beam is characterised by:
  - Beam energy E₀  (kinetic + rest mass, per particle) [GeV]
  - Transverse Gaussian distributions in (x, px) and (y, py)
  - Longitudinal momentum spread δp/p (Gaussian)
  - Direction of propagation (+z for beam1, -z for beam2)

This is a simplified model; it does not include synchrotron oscillations,
space-charge effects, or intrabeam scattering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import numpy as np

from mini_collider.particles.particle_state import ParticleState


@dataclass
class Beam:
    """
    Ensemble of particles representing a particle beam.

    Attributes
    ----------
    particles       : list of ParticleState
    particle_name   : species name (e.g. "p")
    beam_energy_gev : design energy per particle [GeV]
    direction       : +1 (beam travels in +z) or -1 (beam travels in -z)
    """
    particles: List[ParticleState]
    particle_name: str
    beam_energy_gev: float
    direction: int = +1          # +1 or -1 along z

    def __len__(self) -> int:
        return len(self.particles)

    # ------------------------------------------------------------------
    # Position diagnostics
    # ------------------------------------------------------------------

    @property
    def positions(self) -> np.ndarray:
        """All particle positions, shape (N, 3)."""
        return np.array([p.position for p in self.particles])

    @property
    def momenta(self) -> np.ndarray:
        """All 3-momenta, shape (N, 3)."""
        return np.array([p.p3 for p in self.particles])

    @property
    def mean_position(self) -> np.ndarray:
        """Centroid position [m]."""
        return np.mean(self.positions, axis=0)

    @property
    def sigma_position(self) -> np.ndarray:
        """RMS transverse sizes [m]."""
        return np.std(self.positions, axis=0)

    @property
    def sigma_x(self) -> float:
        return float(np.std([p.position[0] for p in self.particles]))

    @property
    def sigma_y(self) -> float:
        return float(np.std([p.position[1] for p in self.particles]))

    # ------------------------------------------------------------------
    # Momentum diagnostics
    # ------------------------------------------------------------------

    @property
    def mean_pT(self) -> float:
        """Mean transverse momentum [GeV]."""
        return float(np.mean([p.pT for p in self.particles]))

    @property
    def sigma_pT(self) -> float:
        return float(np.std([p.pT for p in self.particles]))

    @property
    def mean_energy(self) -> float:
        return float(np.mean([p.E for p in self.particles]))

    @property
    def momentum_spread(self) -> float:
        """RMS δp/p₀."""
        p0 = np.mean([p.p_magnitude for p in self.particles])
        if p0 == 0.0:
            return 0.0
        return float(np.std([p.p_magnitude for p in self.particles]) / p0)

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (f"Beam({self.particle_name!r}, N={len(self)}, "
                f"E₀={self.beam_energy_gev:.1f} GeV, dir={self.direction:+d})")
