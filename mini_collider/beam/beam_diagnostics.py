"""
BeamDiagnostics — compute and visualise beam properties.

Quantities computed
-------------------
- RMS beam sizes σ_x, σ_y [m]
- RMS angular divergences σ_px', σ_py' [rad]
- RMS momentum spread δp/p
- Geometric emittance ε_x, ε_y [m·rad]
  ε_x = sqrt(<x²><px'²> - <x·px'>²)  (Courant-Snyder definition)
- Normalised emittance ε_N = β*γ * ε [m·rad]
- Phase-space ellipse from beam data
"""

from __future__ import annotations

from typing import Dict
import numpy as np

from mini_collider.beam.beam import Beam


class BeamDiagnostics:
    """Compute beam-optical parameters from a Beam ensemble."""

    def __init__(self, beam: Beam) -> None:
        self.beam = beam

    # ------------------------------------------------------------------

    def sigma_x(self) -> float:
        return float(np.std([p.position[0] for p in self.beam.particles]))

    def sigma_y(self) -> float:
        return float(np.std([p.position[1] for p in self.beam.particles]))

    def sigma_px_prime(self) -> float:
        """RMS angular divergence x' = px/p₀ [rad]."""
        p0 = self._p0()
        if p0 == 0.0:
            return 0.0
        return float(np.std([p.px / p0 for p in self.beam.particles]))

    def sigma_py_prime(self) -> float:
        p0 = self._p0()
        if p0 == 0.0:
            return 0.0
        return float(np.std([p.py / p0 for p in self.beam.particles]))

    def momentum_spread(self) -> float:
        """RMS δp/p."""
        p_magnitudes = np.array([p.p_magnitude for p in self.beam.particles])
        return float(np.std(p_magnitudes) / np.mean(p_magnitudes))

    def geometric_emittance_x(self) -> float:
        """
        Geometric emittance ε_x [m·rad]:
        ε_x = sqrt(σ_x² σ_px'² - σ_{x,px'}²)
        """
        p0 = self._p0()
        if p0 == 0.0:
            return 0.0
        x  = np.array([p.position[0]   for p in self.beam.particles])
        xp = np.array([p.px / p0        for p in self.beam.particles])
        cov = np.cov(x, xp, ddof=1)
        return float(np.sqrt(max(0.0, cov[0, 0] * cov[1, 1] - cov[0, 1]**2)))

    def geometric_emittance_y(self) -> float:
        p0 = self._p0()
        if p0 == 0.0:
            return 0.0
        y  = np.array([p.position[1]   for p in self.beam.particles])
        yp = np.array([p.py / p0        for p in self.beam.particles])
        cov = np.cov(y, yp, ddof=1)
        return float(np.sqrt(max(0.0, cov[0, 0] * cov[1, 1] - cov[0, 1]**2)))

    def normalised_emittance_x(self) -> float:
        """ε_N_x = β_rel * γ_rel * ε_x  [m·rad]."""
        mean_E = self.beam.mean_energy
        mean_p = np.mean([p.p_magnitude for p in self.beam.particles])
        bg = mean_p / self.beam.particles[0].mass_gev if self.beam.particles[0].mass_gev > 0 else 0.0
        return bg * self.geometric_emittance_x()

    def summary(self) -> Dict[str, float]:
        """Return all key diagnostics as a dict."""
        return {
            "sigma_x_m":        self.sigma_x(),
            "sigma_y_m":        self.sigma_y(),
            "sigma_px_prime":   self.sigma_px_prime(),
            "sigma_py_prime":   self.sigma_py_prime(),
            "momentum_spread":  self.momentum_spread(),
            "emittance_x_m":    self.geometric_emittance_x(),
            "emittance_y_m":    self.geometric_emittance_y(),
            "norm_emittance_x": self.normalised_emittance_x(),
            "mean_energy_gev":  self.beam.mean_energy,
        }

    # ------------------------------------------------------------------

    def _p0(self) -> float:
        """Design momentum from beam energy."""
        m = self.beam.particles[0].mass_gev if self.beam.particles else 0.0
        E0 = self.beam.beam_energy_gev
        return float(np.sqrt(max(0.0, E0**2 - m**2)))
