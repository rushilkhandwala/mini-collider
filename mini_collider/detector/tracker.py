"""
Tracker subsystem — inner tracker measurement simulation.

Resolution model (CMS-inspired):
    σ(pT)/pT = sqrt((a * pT)² + b²)

where a and b are detector constants (loaded from config).
Rough CMS inner tracker values:
    a ≈ 1.5e-4   [1/GeV]
    b ≈ 5.0e-3   (constant term)

This gives, e.g., for pT = 50 GeV:
    σ(pT)/pT ≈ sqrt((1.5e-4 * 50)² + (5e-3)²) ≈ sqrt(5.6e-5 + 2.5e-5) ≈ 0.009 = 0.9%

Angular smearing:
    σ(η) ≈ 0.001  (position resolution ≈ 100 μm at r ≈ 10 cm → dη ~ 0.001)
    σ(φ) ≈ 0.001  [rad]

Approximation: smearing in η and φ is independent of pT, η.
"""

from __future__ import annotations

import numpy as np
from mini_collider.particles.particle_state import ParticleState
from mini_collider.detector.geometry import DetectorGeometry
from mini_collider.detector.hits import TrackHit
from mini_collider.monte_carlo.rng import RNGManager


class TrackerSubsystem:
    """
    Inner tracker — measures charged-particle trajectories.

    Parameters
    ----------
    geometry     : DetectorGeometry
    rng          : RNGManager
    resolution_a : pT-dependent resolution coefficient [1/GeV]
    resolution_b : constant resolution term (dimensionless)
    efficiency   : per-track detection efficiency ∈ [0, 1]
    sigma_eta    : η angular resolution [rad]
    sigma_phi    : φ angular resolution [rad]
    """

    def __init__(
        self,
        geometry: DetectorGeometry,
        rng: RNGManager,
        resolution_a: float = 1.5e-4,
        resolution_b: float = 5.0e-3,
        efficiency:   float = 0.98,
        sigma_eta:    float = 1e-3,
        sigma_phi:    float = 1e-3,
    ) -> None:
        self.geometry     = geometry
        self.rng          = rng
        self.resolution_a = float(resolution_a)
        self.resolution_b = float(resolution_b)
        self.efficiency   = float(efficiency)
        self.sigma_eta    = float(sigma_eta)
        self.sigma_phi    = float(sigma_phi)

    def pT_resolution(self, pT: float) -> float:
        """σ(pT)/pT at a given pT."""
        return float(np.sqrt((self.resolution_a * pT)**2 + self.resolution_b**2))

    def measure(self, particle: ParticleState) -> TrackHit:
        """
        Simulate the tracker response to *particle*.

        Returns a TrackHit with smeared pT, η, φ.
        If the particle fails acceptance or efficiency, is_detected=False.
        """
        eta = particle.eta
        pT  = particle.pT

        # Acceptance check
        if not self.geometry.in_tracker(eta, pT):
            return TrackHit(
                pt_measured=0.0, eta=eta, phi=particle.phi,
                charge=particle.charge_e, is_detected=False,
                truth_pid=particle.particle_id, truth_pt=pT,
            )

        # Efficiency check
        if self.rng.random() > self.efficiency:
            return TrackHit(
                pt_measured=0.0, eta=eta, phi=particle.phi,
                charge=particle.charge_e, is_detected=False,
                truth_pid=particle.particle_id, truth_pt=pT,
            )

        # Smear pT
        sigma_pT = pT * self.pT_resolution(pT)
        pT_meas = float(max(0.1, pT + self.rng.normal(0.0, sigma_pT)))

        # Smear η and φ (small corrections)
        eta_meas = eta + self.rng.normal(0.0, self.sigma_eta)
        phi_meas = particle.phi + self.rng.normal(0.0, self.sigma_phi)

        # Charge is measured perfectly (sign of curvature) — approximation
        charge_meas = float(np.sign(particle.charge_e)) if particle.charge_e != 0.0 else 0.0

        return TrackHit(
            pt_measured=pT_meas,
            eta=eta_meas,
            phi=phi_meas,
            charge=charge_meas,
            is_detected=True,
            truth_pid=particle.particle_id,
            truth_pt=pT,
        )
