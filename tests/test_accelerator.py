"""
Tests for Phase 3 — Accelerator Lattice.

Validation targets:
  1. Drift: particle moves straight, no transverse deflection
  2. Dipole: bending angle θ = L/ρ is correct
  3. Quadrupole: focuses in x, defocuses in y
  4. FODO cell: transfer matrix is stable (eigenvalues on unit circle)
  5. LatticeTracker: track single particle through lattice
  6. Twiss parameters: computed correctly for stable FODO
"""

import math
import numpy as np
import pytest

from mini_collider.accelerator.elements import DriftSpace, Dipole, Quadrupole, RFCavity
from mini_collider.accelerator.lattice import BeamlineLattice, make_fodo_cell
from mini_collider.accelerator.tracker import LatticeTracker
from mini_collider.particles.particle_state import ParticleState
from mini_collider.forces.lorentz_force import C_LORENTZ


def make_proton_state(p0_gev: float, direction: int = +1) -> ParticleState:
    """On-axis, on-momentum proton."""
    mass = 0.93827
    E = math.sqrt(p0_gev**2 + mass**2)
    return ParticleState.from_four_momentum(
        name="p", mass_gev=mass, charge_e=1.0, spin=0.5,
        E=E, px=0.0, py=0.0, pz=p0_gev * direction,
        position=np.array([0.0, 0.0, 0.0]),
        status="initial",
    )


class TestDriftSpace:
    def test_transfer_matrix_structure(self):
        d = DriftSpace(10.0)
        M = d.transfer_matrix(1.0)  # p0 doesn't matter for drift
        np.testing.assert_allclose(M[0, 0], 1.0)
        np.testing.assert_allclose(M[0, 1], 10.0)  # L
        np.testing.assert_allclose(M[1, 1], 1.0)
        np.testing.assert_allclose(M[1, 0], 0.0)

    def test_track_no_deflection(self):
        """On-axis particle: drift should not change px, py."""
        d = DriftSpace(5.0)
        p = make_proton_state(1.0)
        out = d.track_particle(p)
        assert abs(out.px) < 1e-9
        assert abs(out.py) < 1e-9

    def test_track_z_advance(self):
        """Particle advances in z by element length."""
        d = DriftSpace(7.0)
        p = make_proton_state(1.0)
        out = d.track_particle(p)
        assert abs(out.position[2] - 7.0) < 1e-9


class TestDipole:
    def test_bending_radius(self):
        """ρ = p / (|q| * C_LORENTZ * B)."""
        p0 = 6500.0   # LHC proton momentum [GeV]
        B  = 8.33     # LHC main dipole [T]
        q  = 1.0
        dipole = Dipole(14.3, B, q)
        rho_expected = p0 / (q * C_LORENTZ * B)
        assert abs(dipole.bending_radius(p0) - rho_expected) < 1.0  # within 1m

    def test_bending_angle(self):
        """θ = L / ρ."""
        p0 = 6500.0
        B  = 8.33
        L  = 14.3
        dipole = Dipole(L, B, 1.0)
        theta_expected = L * abs(1.0) * C_LORENTZ * B / p0
        assert abs(dipole.bending_angle(p0) - theta_expected) < 1e-6

    def test_transfer_matrix_horizontal_bend(self):
        """On-axis particle: bending matrix returns cos, rho*sin in x-block."""
        p0 = 1.0   # 1 GeV proton
        B  = 0.5
        L  = 1.0
        dipole = Dipole(L, B, 1.0)
        rho    = dipole.bending_radius(p0)
        theta  = L / rho
        M = dipole.transfer_matrix(p0)
        np.testing.assert_allclose(M[0, 0], np.cos(theta), rtol=1e-9)
        np.testing.assert_allclose(M[0, 1], rho * np.sin(theta), rtol=1e-9)

    def test_y_plane_is_drift(self):
        """Dipole y-plane should be a drift (no vertical bending)."""
        p0 = 1.0
        L  = 2.0
        dipole = Dipole(L, 0.5, 1.0)
        M = dipole.transfer_matrix(p0)
        # y block: rows/cols 2,3
        np.testing.assert_allclose(M[2, 2], 1.0)
        np.testing.assert_allclose(M[2, 3], L)
        np.testing.assert_allclose(M[3, 2], 0.0)
        np.testing.assert_allclose(M[3, 3], 1.0)


class TestQuadrupole:
    def test_x_focusing_y_defocusing(self):
        """
        Positive gradient: x-plane focuses (M_x[1,0] < 0),
        y-plane defocuses (M_y[1,0] > 0).
        """
        p0 = 10.0
        G  = 10.0  # T/m
        L  = 1.0
        q  = Quadrupole(L, G, 1.0)
        M  = q.transfer_matrix(p0)
        # x-plane (rows 0,1): M[1,0] = -sqrt(k)*sin(sqrt(k)*L) < 0
        assert M[1, 0] < 0.0, "x-plane should focus (M[1,0] < 0)"
        # y-plane (rows 2,3): M[3,2] = sqrt(k)*sinh(sqrt(k)*L) > 0
        assert M[3, 2] > 0.0, "y-plane should defocus (M[3,2] > 0)"

    def test_zero_gradient_is_drift(self):
        """Quadrupole with G=0 should reduce to drift."""
        p0 = 5.0
        L  = 3.0
        q  = Quadrupole(L, 0.0, 1.0)
        M  = q.transfer_matrix(p0)
        M_drift = DriftSpace(L).transfer_matrix(p0)
        np.testing.assert_allclose(M, M_drift, atol=1e-9)

    def test_negative_gradient_reverses_planes(self):
        """Negative gradient: x defocuses, y focuses."""
        p0 = 10.0
        G  = -10.0
        q  = Quadrupole(1.0, G, 1.0)
        M  = q.transfer_matrix(p0)
        assert M[1, 0] > 0.0, "x-plane should defocus with G<0"
        assert M[3, 2] < 0.0, "y-plane should focus with G<0"


class TestFODOCell:
    """
    A FODO cell with reasonable parameters should be stable.
    Reference: for LHC-like parameters the tune per cell ≈ 90° → trace ≈ 0.
    """

    def _make_simple_fodo(self):
        """FODO cell with p = 10 GeV proton."""
        return make_fodo_cell(
            cell_length_m=10.0,
            dipole_B_T=0.1,
            quad_gradient_T_per_m=5.0,
            charge_e=1.0,
        )

    def test_fodo_is_stable(self):
        lattice = self._make_simple_fodo()
        assert lattice.is_stable(10.0), "FODO cell should be stable"

    def test_fodo_transfer_matrix_shape(self):
        lattice = self._make_simple_fodo()
        M = lattice.transfer_matrix(10.0)
        assert M.shape == (4, 4)

    def test_fodo_eigenvalues_on_unit_circle(self):
        """All eigenvalues of stable FODO should have |λ| ≈ 1."""
        lattice = self._make_simple_fodo()
        M = lattice.transfer_matrix(10.0)
        eigvals = np.linalg.eigvals(M)
        for lam in eigvals:
            assert abs(abs(lam) - 1.0) < 1e-4, f"|λ| = {abs(lam):.6f} ≠ 1"

    def test_twiss_beta_positive(self):
        lattice = self._make_simple_fodo()
        twiss = lattice.twiss_parameters(10.0)
        if twiss["beta_x"] is not None:
            assert twiss["beta_x"] > 0.0
        if twiss["beta_y"] is not None:
            assert twiss["beta_y"] > 0.0

    def test_unstable_high_gradient(self):
        """Excessive gradient should produce unstable lattice."""
        # Very high gradient relative to cell length → unstable
        lattice = make_fodo_cell(
            cell_length_m=5.0, dipole_B_T=0.1, quad_gradient_T_per_m=1000.0
        )
        assert not lattice.is_stable(1.0), "Extreme gradient should be unstable"


class TestLatticeTracker:
    def test_track_returns_particle(self):
        lattice = BeamlineLattice([DriftSpace(5.0)], name="test")
        tracker = LatticeTracker(lattice)
        p = make_proton_state(10.0)
        final, _ = tracker.track(p)
        assert isinstance(final, ParticleState)

    def test_trajectory_array_shape(self):
        elements = [DriftSpace(1.0)] * 5
        lattice = BeamlineLattice(elements, name="test")
        tracker = LatticeTracker(lattice)
        p = make_proton_state(10.0)
        positions, momenta = tracker.trajectory_array(p)
        assert positions.shape == (6, 3)  # initial + 5 elements
        assert momenta.shape   == (6, 3)

    def test_z_advances_through_lattice(self):
        elements = [DriftSpace(3.0), DriftSpace(4.0), DriftSpace(2.0)]
        lattice = BeamlineLattice(elements)
        tracker = LatticeTracker(lattice)
        p = make_proton_state(10.0)
        final, _ = tracker.track(p)
        assert abs(final.position[2] - 9.0) < 1e-9

    def test_on_axis_particle_stays_on_axis(self):
        """On-axis, on-momentum particle should stay on axis through drifts."""
        lattice = BeamlineLattice([DriftSpace(10.0), DriftSpace(10.0)])
        tracker = LatticeTracker(lattice)
        p = make_proton_state(100.0)
        final, _ = tracker.track(p)
        assert abs(final.position[0]) < 1e-9
        assert abs(final.position[1]) < 1e-9
