"""
BeamGenerator — samples a multi-particle beam from physics-motivated distributions.

Distributions
-------------
Transverse (x, px):
    Bivariate Gaussian in (x, px) with covariance determined by the Twiss
    parameters (β, α) and geometric emittance ε.

    σ_x  = sqrt(ε * β_x)        [m]
    σ_px = sqrt(ε * (1+α²)/β_x) [GeV]  (= ε * γ_x in Twiss notation)

    For simplicity we use α = 0 (waist at interaction point), so:
    σ_px = sqrt(ε / β_x)  [rad]  → σ_px_gev = p₀ * sqrt(ε / β_x)

Longitudinal:
    Momentum spread: δp/p ~ Gaussian(0, σ_δ)
    → p_total = p₀ * (1 + δ)

The beam is centred at x=y=0 with mean pz = ±p₀ (beam1 +z, beam2 -z).
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from mini_collider.particles.particle_state import ParticleState
from mini_collider.particles.pdg_data import get_pdg
from mini_collider.beam.beam import Beam


class BeamGenerator:
    """
    Generate a particle beam with Gaussian transverse and longitudinal distributions.

    Parameters
    ----------
    beam_energy_gev    : design energy per particle [GeV]
    particle_name      : species (default "p" for proton)
    sigma_x_m          : transverse RMS beam size at IP [m]
    sigma_y_m          : vertical RMS beam size at IP [m]
    sigma_px_over_p    : horizontal angular divergence (normalised)
    sigma_py_over_p    : vertical angular divergence (normalised)
    momentum_spread    : longitudinal δp/p RMS
    direction          : +1 or -1 (along z)
    """

    def __init__(
        self,
        beam_energy_gev: float,
        particle_name: str = "p",
        sigma_x_m: float = 16e-6,
        sigma_y_m: float = 16e-6,
        sigma_px_over_p: float = 1e-5,
        sigma_py_over_p: float = 1e-5,
        momentum_spread: float = 1.1e-4,
        direction: int = +1,
    ) -> None:
        self.beam_energy_gev  = float(beam_energy_gev)
        self.particle_name    = particle_name
        self.sigma_x          = float(sigma_x_m)
        self.sigma_y          = float(sigma_y_m)
        self.sigma_px_over_p  = float(sigma_px_over_p)
        self.sigma_py_over_p  = float(sigma_py_over_p)
        self.momentum_spread  = float(momentum_spread)
        self.direction        = int(direction)

        pdg = get_pdg(particle_name)
        self.mass_gev  = pdg.mass_gev
        self.charge_e  = pdg.charge_e
        self.spin      = pdg.spin

        # Reference (design) momentum: E² = p₀² + m²
        self.p0_gev = float(np.sqrt(
            max(0.0, self.beam_energy_gev**2 - self.mass_gev**2)
        ))

    # ------------------------------------------------------------------

    def generate(self, n_particles: int, rng: Optional[np.random.Generator] = None) -> Beam:
        """
        Sample *n_particles* from the beam distributions.

        Parameters
        ----------
        n_particles : number of particles to generate
        rng         : numpy Generator (if None, uses default unseeded — not reproducible)

        Returns
        -------
        Beam object
        """
        if rng is None:
            rng = np.random.default_rng()

        N = int(n_particles)
        p0 = self.p0_gev

        # --- Transverse positions: Gaussian at (0, 0)
        x  = rng.normal(0.0, self.sigma_x, N)
        y  = rng.normal(0.0, self.sigma_y, N)

        # --- Transverse momenta: Gaussian angular divergence × p₀
        px = rng.normal(0.0, self.sigma_px_over_p * p0, N)
        py = rng.normal(0.0, self.sigma_py_over_p * p0, N)

        # --- Longitudinal momentum: p₀ × (1 + δ),  δ ~ Gaussian(0, σ_δ)
        delta = rng.normal(0.0, self.momentum_spread, N)
        p_total = p0 * (1.0 + delta)

        # Enforce pz consistent with p_total: pz = sqrt(p_total² - px² - py²)
        p_transverse_sq = px**2 + py**2
        pz_sq = np.maximum(0.0, p_total**2 - p_transverse_sq)
        pz = np.sqrt(pz_sq) * self.direction

        # Energy
        E = np.sqrt(px**2 + py**2 + pz**2 + self.mass_gev**2)

        # Assemble ParticleState list
        particles = []
        for i in range(N):
            p = ParticleState.from_four_momentum(
                name=self.particle_name,
                mass_gev=self.mass_gev,
                charge_e=self.charge_e,
                spin=self.spin,
                E=float(E[i]),
                px=float(px[i]),
                py=float(py[i]),
                pz=float(pz[i]),
                position=np.array([float(x[i]), float(y[i]), 0.0]),
                status="initial",
            )
            particles.append(p)

        return Beam(
            particles=particles,
            particle_name=self.particle_name,
            beam_energy_gev=self.beam_energy_gev,
            direction=self.direction,
        )
