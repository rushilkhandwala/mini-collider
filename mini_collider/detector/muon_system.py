"""
Muon system subsystem.

Resolution model (CMS muon system-inspired):
    σ(pT)/pT = sqrt((a * pT)² + b²)

where:
    a ≈ 2.0e-4   [1/GeV]  (intrinsic muon system tracking)
    b ≈ 2.0e-3            (constant)

For the 4-lepton analysis, the combined tracker + muon system resolution
is dominated by the tracker for pT < ~200 GeV.  The muon system hit here
is stored separately from the tracker hit; the reconstruction module
combines them.

APPROXIMATION: We model the muon system as an independent measurement.
In a real detector the two measurements would be combined in a global fit.
Here we simply use the muon system measurement directly.
"""

from __future__ import annotations

import numpy as np
from mini_collider.particles.particle_state import ParticleState
from mini_collider.detector.geometry import DetectorGeometry
from mini_collider.detector.hits import MuonHit
from mini_collider.monte_carlo.rng import RNGManager


class MuonSubsystem:
    def __init__(
        self,
        geometry: DetectorGeometry,
        rng: RNGManager,
        resolution_a: float = 2.0e-4,
        resolution_b: float = 2.0e-3,
        efficiency:   float = 0.97,
    ) -> None:
        self.geometry     = geometry
        self.rng          = rng
        self.resolution_a = float(resolution_a)
        self.resolution_b = float(resolution_b)
        self.efficiency   = float(efficiency)

    def pT_resolution(self, pT: float) -> float:
        return float(np.sqrt((self.resolution_a * pT)**2 + self.resolution_b**2))

    def measure(self, particle: ParticleState) -> MuonHit:
        eta = particle.eta
        pT  = particle.pT

        # Only muons reach the muon system
        if not self.geometry.is_muon(particle.name):
            return MuonHit(
                pt_measured=0.0, eta=eta, phi=particle.phi,
                charge=particle.charge_e, is_detected=False,
                truth_pid=particle.particle_id, truth_pt=pT,
            )

        if not self.geometry.in_muon(eta, pT):
            return MuonHit(
                pt_measured=0.0, eta=eta, phi=particle.phi,
                charge=particle.charge_e, is_detected=False,
                truth_pid=particle.particle_id, truth_pt=pT,
            )

        if self.rng.random() > self.efficiency:
            return MuonHit(
                pt_measured=0.0, eta=eta, phi=particle.phi,
                charge=particle.charge_e, is_detected=False,
                truth_pid=particle.particle_id, truth_pt=pT,
            )

        sigma_pT = pT * self.pT_resolution(pT)
        pT_meas  = float(max(0.1, pT + self.rng.normal(0.0, sigma_pT)))
        charge   = float(np.sign(particle.charge_e)) if particle.charge_e != 0.0 else 0.0

        return MuonHit(
            pt_measured=pT_meas,
            eta=eta + self.rng.normal(0.0, 0.001),
            phi=particle.phi + self.rng.normal(0.0, 0.001),
            charge=charge,
            is_detected=True,
            truth_pid=particle.particle_id,
            truth_pt=pT,
        )
