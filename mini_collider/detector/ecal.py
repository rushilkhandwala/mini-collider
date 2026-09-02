"""
ECAL subsystem — electromagnetic calorimeter simulation.

For electrons and photons.

Resolution model (CMS ECAL-inspired):
    σ(E)/E = S/√E ⊕ N/E ⊕ C

where:
    S = stochastic term ≈ 0.03 GeV^{1/2}   (CMS EB: ~2.8%)
    N = noise term      ≈ 0.20 GeV          (electronic noise)
    C = constant term   ≈ 0.005             (calibration, leakage)

The ⊕ symbol means quadrature sum:
    σ(E)/E = sqrt((S/√E)² + (N/E)² + C²)

Example: E = 50 GeV →
    σ(E)/E ≈ sqrt((0.03/√50)² + (0.20/50)² + 0.005²) ≈ 0.006 = 0.6%

APPROXIMATION: No shower shape information, no energy clustering, no
corrections for geometry (η-dependent leakage).  Single-particle response only.
"""

from __future__ import annotations

import numpy as np
from mini_collider.particles.particle_state import ParticleState
from mini_collider.detector.geometry import DetectorGeometry
from mini_collider.detector.hits import CaloHit
from mini_collider.monte_carlo.rng import RNGManager


class ECALSubsystem:
    """
    Electromagnetic calorimeter — measures electrons and photons.

    Parameters
    ----------
    geometry              : DetectorGeometry
    rng                   : RNGManager
    resolution_stochastic : S [GeV^{1/2}]
    resolution_noise      : N [GeV]
    resolution_constant   : C (dimensionless)
    efficiency            : per-particle efficiency
    """

    def __init__(
        self,
        geometry: DetectorGeometry,
        rng: RNGManager,
        resolution_stochastic: float = 0.03,
        resolution_noise:      float = 0.20,
        resolution_constant:   float = 0.005,
        efficiency:            float = 0.99,
    ) -> None:
        self.geometry = geometry
        self.rng = rng
        self.S = float(resolution_stochastic)
        self.N = float(resolution_noise)
        self.C = float(resolution_constant)
        self.efficiency = float(efficiency)

    def energy_resolution(self, E: float) -> float:
        """Fractional energy resolution σ(E)/E at energy E [GeV]."""
        if E <= 0.0:
            return 1.0
        return float(np.sqrt((self.S / np.sqrt(E))**2 + (self.N / E)**2 + self.C**2))

    def measure(self, particle: ParticleState) -> CaloHit:
        """
        Simulate ECAL response to an electromagnetic particle.

        Only electrons and photons are processed; other particles return
        an undetected hit.
        """
        eta = particle.eta
        E   = particle.E

        # Only e/γ go to ECAL
        if not self.geometry.is_electron_or_photon(particle.name):
            return CaloHit(
                energy_measured=0.0, eta=eta, phi=particle.phi,
                is_detected=False, subsystem="ECAL",
                truth_pid=particle.particle_id, truth_energy=E,
            )

        # Acceptance
        if not self.geometry.in_ecal(eta):
            return CaloHit(
                energy_measured=0.0, eta=eta, phi=particle.phi,
                is_detected=False, subsystem="ECAL",
                truth_pid=particle.particle_id, truth_energy=E,
            )

        # Efficiency
        if self.rng.random() > self.efficiency:
            return CaloHit(
                energy_measured=0.0, eta=eta, phi=particle.phi,
                is_detected=False, subsystem="ECAL",
                truth_pid=particle.particle_id, truth_energy=E,
            )

        # Smear energy
        sigma_E = E * self.energy_resolution(E)
        E_meas = float(max(0.1, E + self.rng.normal(0.0, sigma_E)))

        return CaloHit(
            energy_measured=E_meas,
            eta=eta,
            phi=particle.phi,
            is_detected=True,
            subsystem="ECAL",
            truth_pid=particle.particle_id,
            truth_energy=E,
        )
