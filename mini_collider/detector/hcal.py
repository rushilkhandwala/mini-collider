"""
HCAL subsystem — hadronic calorimeter simulation.

For charged and neutral hadrons.

Resolution model (CMS HCAL-inspired):
    σ(E)/E = S/√E ⊕ C

where:
    S ≈ 0.85 GeV^{1/2}   (stochastic)
    C ≈ 0.05              (constant)

HCAL is significantly coarser than ECAL.

APPROXIMATION: No shower leakage into ECAL, no jet clustering.
"""

from __future__ import annotations

import numpy as np
from mini_collider.particles.particle_state import ParticleState
from mini_collider.detector.geometry import DetectorGeometry
from mini_collider.detector.hits import CaloHit
from mini_collider.monte_carlo.rng import RNGManager


class HCALSubsystem:
    def __init__(
        self,
        geometry: DetectorGeometry,
        rng: RNGManager,
        resolution_stochastic: float = 0.85,
        resolution_constant:   float = 0.05,
        efficiency:            float = 0.95,
    ) -> None:
        self.geometry   = geometry
        self.rng        = rng
        self.S          = float(resolution_stochastic)
        self.C          = float(resolution_constant)
        self.efficiency = float(efficiency)

    def energy_resolution(self, E: float) -> float:
        if E <= 0.0:
            return 1.0
        return float(np.sqrt((self.S / np.sqrt(E))**2 + self.C**2))

    def measure(self, particle: ParticleState) -> CaloHit:
        eta = particle.eta
        E   = particle.E

        if not self.geometry.is_hadron(particle.name):
            return CaloHit(
                energy_measured=0.0, eta=eta, phi=particle.phi,
                is_detected=False, subsystem="HCAL",
                truth_pid=particle.particle_id, truth_energy=E,
            )

        if not self.geometry.in_hcal(eta):
            return CaloHit(
                energy_measured=0.0, eta=eta, phi=particle.phi,
                is_detected=False, subsystem="HCAL",
                truth_pid=particle.particle_id, truth_energy=E,
            )

        if self.rng.random() > self.efficiency:
            return CaloHit(
                energy_measured=0.0, eta=eta, phi=particle.phi,
                is_detected=False, subsystem="HCAL",
                truth_pid=particle.particle_id, truth_energy=E,
            )

        sigma_E = E * self.energy_resolution(E)
        E_meas  = float(max(0.1, E + self.rng.normal(0.0, sigma_E)))

        return CaloHit(
            energy_measured=E_meas,
            eta=eta,
            phi=particle.phi,
            is_detected=True,
            subsystem="HCAL",
            truth_pid=particle.particle_id,
            truth_energy=E,
        )
