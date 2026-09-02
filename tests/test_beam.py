"""
Tests for Phase 4 — Beam Model.

Validation targets:
  1. Generated beam has correct distribution moments
  2. Emittance calculation is consistent with input parameters
  3. Fixed seed gives identical beam
  4. Beam diagnostics summary runs without error
  5. Beam direction is encoded correctly
"""

import math
import numpy as np
import pytest

from mini_collider.beam.beam import Beam
from mini_collider.beam.beam_generator import BeamGenerator
from mini_collider.beam.beam_diagnostics import BeamDiagnostics


class TestBeamGenerator:
    """Test that generated beams have the expected statistical properties."""

    N = 10000  # enough particles for reliable statistics

    def _make_beam(self, seed=42, direction=+1, **kwargs):
        gen = BeamGenerator(
            beam_energy_gev=6500.0,
            sigma_x_m=16e-6,
            sigma_y_m=16e-6,
            sigma_px_over_p=5e-6,
            sigma_py_over_p=5e-6,
            momentum_spread=1.1e-4,
            direction=direction,
            **kwargs,
        )
        rng = np.random.default_rng(seed)
        return gen, gen.generate(self.N, rng)

    def test_beam_length(self):
        _, beam = self._make_beam()
        assert len(beam) == self.N

    def test_mean_position_centred(self):
        """Mean x and y should be ≈ 0."""
        _, beam = self._make_beam()
        assert abs(beam.mean_position[0]) < 1e-6   # < 1 μm centroid error
        assert abs(beam.mean_position[1]) < 1e-6

    def test_sigma_x_correct(self):
        """σ_x should match input within 5% for N=10000."""
        sigma_x_input = 16e-6
        _, beam = self._make_beam()
        assert abs(beam.sigma_x - sigma_x_input) / sigma_x_input < 0.05

    def test_sigma_y_correct(self):
        sigma_y_input = 16e-6
        _, beam = self._make_beam()
        assert abs(beam.sigma_y - sigma_y_input) / sigma_y_input < 0.05

    def test_momentum_spread(self):
        """RMS δp/p should match input within 10%."""
        target = 1.1e-4
        _, beam = self._make_beam()
        diag = BeamDiagnostics(beam)
        assert abs(diag.momentum_spread() - target) / target < 0.10

    def test_beam_energy_approx_correct(self):
        """Mean particle energy should be ≈ beam_energy_gev."""
        _, beam = self._make_beam()
        assert abs(beam.mean_energy - 6500.0) / 6500.0 < 1e-3

    def test_direction_plus_z(self):
        """Beam with direction=+1 should have positive mean pz."""
        _, beam = self._make_beam(direction=+1)
        pz_mean = np.mean([p.pz for p in beam.particles])
        assert pz_mean > 0.0

    def test_direction_minus_z(self):
        """Beam with direction=-1 should have negative mean pz."""
        _, beam = self._make_beam(direction=-1)
        pz_mean = np.mean([p.pz for p in beam.particles])
        assert pz_mean < 0.0

    def test_seed_reproducibility(self):
        """Same seed must produce identical beams."""
        gen = BeamGenerator(beam_energy_gev=6500.0)
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        beam1 = gen.generate(100, rng1)
        beam2 = gen.generate(100, rng2)
        for p1, p2 in zip(beam1.particles, beam2.particles):
            assert p1.E == p2.E
            assert p1.px == p2.px

    def test_different_seeds_differ(self):
        gen = BeamGenerator(beam_energy_gev=6500.0)
        rng1 = np.random.default_rng(1)
        rng2 = np.random.default_rng(2)
        beam1 = gen.generate(10, rng1)
        beam2 = gen.generate(10, rng2)
        any_different = any(p1.E != p2.E for p1, p2 in zip(beam1.particles, beam2.particles))
        assert any_different

    def test_particle_energy_momentum_relation(self):
        """Each particle must satisfy E² = p² + m²."""
        _, beam = self._make_beam()
        for p in beam.particles[:100]:  # check first 100
            m = p.mass_gev
            E_computed = math.sqrt(p.px**2 + p.py**2 + p.pz**2 + m**2)
            assert abs(p.E - E_computed) < 1e-6, (
                f"E² ≠ p²+m²: E={p.E:.6f}, computed={E_computed:.6f}"
            )

    def test_beam_repr(self):
        _, beam = self._make_beam()
        r = repr(beam)
        assert "6500" in r


class TestBeamDiagnostics:
    N = 5000

    def _make_beam_and_diag(self, seed=42):
        gen = BeamGenerator(
            beam_energy_gev=6500.0,
            sigma_x_m=20e-6,
            sigma_y_m=15e-6,
            sigma_px_over_p=3e-6,
            momentum_spread=1.1e-4,
        )
        rng = np.random.default_rng(seed)
        beam = gen.generate(self.N, rng)
        return beam, BeamDiagnostics(beam)

    def test_sigma_x_matches_beam(self):
        beam, diag = self._make_beam_and_diag()
        assert abs(diag.sigma_x() - beam.sigma_x) < 1e-12

    def test_emittance_positive(self):
        _, diag = self._make_beam_and_diag()
        assert diag.geometric_emittance_x() > 0.0

    def test_emittance_y_positive(self):
        _, diag = self._make_beam_and_diag()
        assert diag.geometric_emittance_y() > 0.0

    def test_summary_keys(self):
        _, diag = self._make_beam_and_diag()
        summary = diag.summary()
        required = [
            "sigma_x_m", "sigma_y_m", "emittance_x_m", "emittance_y_m",
            "momentum_spread", "mean_energy_gev"
        ]
        for key in required:
            assert key in summary, f"Missing key: {key}"

    def test_summary_values_finite(self):
        _, diag = self._make_beam_and_diag()
        summary = diag.summary()
        for k, v in summary.items():
            assert math.isfinite(v), f"Non-finite value for {k}: {v}"
