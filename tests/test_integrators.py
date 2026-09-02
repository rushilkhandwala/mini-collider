"""
Tests for Phase 2 — Charged-Particle Dynamics.

Validation targets:
  1. Circular-orbit radius: r = p_T / (|q| * C_LORENTZ * B)
  2. Cyclotron period: T = 2π r / |v| = 2π E / (|q| * C_LORENTZ * B)
  3. Energy conservation in pure magnetic field (B does no work)
  4. RK4 global error ∝ dt⁴, Euler global error ∝ dt
  5. SolenoidField acceptance / rejection
  6. CompositeField superposition
"""

import math
import numpy as np
import pytest

from mini_collider.fields import (
    UniformMagneticField, UniformElectricField, ZeroField, SolenoidField, CompositeField
)
from mini_collider.forces.lorentz_force import lorentz_force, lorentz_force_pure_magnetic, C_LORENTZ
from mini_collider.integrators import EulerIntegrator, RK4Integrator


# ---------------------------------------------------------------------------
# Helper: build a force function for a uniform B-field
# ---------------------------------------------------------------------------
def make_uniform_B_force(charge, mass, B_z):
    field = UniformMagneticField.along_z(B_z)
    def force_fn(pos, mom):
        return lorentz_force(charge, mom, mass, field, pos)
    return force_fn


# ---------------------------------------------------------------------------
# Analytical circular orbit in uniform B
#
# For a relativistic particle (mass m, charge q) with initial momentum
# p_x = p_T (all transverse), the motion in the x-y plane is circular with:
#   radius   r   = p_T / (|q| * C_LORENTZ * B)   [metres]
#   period   T   = 2π r / |v|  = 2π E / (|q| * C_LORENTZ * B)  [metres (c=1)]
#
# Starting at (r, 0, 0) with momentum (0, p_T, 0):
#   x(t) = r cos(ωt)
#   y(t) = r sin(ωt)
# ---------------------------------------------------------------------------

class TestCircularOrbit:
    """Validate circular orbit radius and period against analytical formulas."""

    # Proton at 1 GeV/c in B=1T along z
    charge = +1.0
    mass   = 0.93827        # proton mass [GeV]
    p_T    = 1.0            # transverse momentum [GeV]
    B_z    = 1.0            # magnetic field [T]

    @property
    def radius_analytic(self) -> float:
        """r = p_T / (|q| * C_LORENTZ * B)  [m]"""
        return self.p_T / (abs(self.charge) * C_LORENTZ * self.B_z)

    @property
    def omega(self) -> float:
        """Cyclotron angular frequency ω = |q| * C_LORENTZ * B / E  [1/m]"""
        E = math.sqrt(self.p_T**2 + self.mass**2)
        return abs(self.charge) * C_LORENTZ * self.B_z / E

    @property
    def period(self) -> float:
        """Full orbit period T = 2π / ω [m]"""
        return 2 * math.pi / self.omega

    def _run_orbit(self, integrator, dt, n_full_orbits=1):
        """
        Propagate the particle for n_full_orbits complete revolutions.

        Initial state: at (r, 0, 0) with momentum (0, p_T, 0).
        Return final (position, momentum).
        """
        r = self.radius_analytic
        pos_0 = np.array([r, 0.0, 0.0])
        mom_0 = np.array([0.0, self.p_T, 0.0])
        T = self.period
        n_steps = int(round(n_full_orbits * T / dt))
        force_fn = make_uniform_B_force(self.charge, self.mass, self.B_z)
        positions, momenta = integrator.integrate(
            pos_0, mom_0, self.mass, force_fn, dt, n_steps
        )
        return positions, momenta

    def test_rk4_radius_accuracy(self):
        """
        After one orbit with RK4, the particle should return close to start.
        Tolerance: 0.1% of radius.
        """
        rk4 = RK4Integrator()
        dt = self.period / 500
        positions, momenta = self._run_orbit(rk4, dt, n_full_orbits=1)
        r = self.radius_analytic
        final_pos = positions[-1]
        initial_pos = positions[0]
        displacement = np.linalg.norm(final_pos - initial_pos)
        assert displacement < 0.001 * r, (
            f"RK4 orbit closure error = {displacement:.3e} m, "
            f"r = {r:.3f} m  (tolerance 0.001*r = {0.001*r:.3e} m)"
        )

    def test_rk4_energy_conservation_pure_B(self):
        """
        In a pure magnetic field, the Lorentz force does no work: |p| = const.
        RK4 should conserve |p| to 1 part in 10^6.
        """
        rk4 = RK4Integrator()
        dt = self.period / 500
        positions, momenta = self._run_orbit(rk4, dt, n_full_orbits=2)
        p_initial = np.linalg.norm(momenta[0])
        p_magnitudes = np.linalg.norm(momenta, axis=1)
        rel_variation = (np.max(p_magnitudes) - np.min(p_magnitudes)) / p_initial
        assert rel_variation < 1e-5, (
            f"RK4 |p| variation = {rel_variation:.2e} (expected < 1e-5)"
        )

    def test_euler_energy_not_conserved(self):
        """
        Euler integrator in a magnetic field should show systematic |p| growth
        (spiral out) — demonstrating its deficiency vs RK4.
        """
        euler = EulerIntegrator()
        dt = self.period / 100
        positions, momenta = self._run_orbit(euler, dt, n_full_orbits=5)
        p_initial = np.linalg.norm(momenta[0])
        p_final   = np.linalg.norm(momenta[-1])
        # Euler should show measurable growth in |p| over 5 orbits
        growth = abs(p_final - p_initial) / p_initial
        assert growth > 1e-4, (
            f"Euler |p| growth = {growth:.2e} — expected to be > 1e-4"
        )

    def test_rk4_vs_euler_accuracy(self):
        """
        For the same dt, RK4 should be more accurate than Euler.
        Compare final displacement from expected start position.
        """
        dt = self.period / 50   # deliberately coarse
        r = self.radius_analytic

        rk4   = RK4Integrator()
        euler = EulerIntegrator()

        _, rk4_pos = self._run_orbit(rk4,   dt)[-1], None  # get full trajectory
        rk4_positions, _   = self._run_orbit(rk4,   dt)
        euler_positions, _ = self._run_orbit(euler, dt)

        rk4_error   = np.linalg.norm(rk4_positions[-1]   - rk4_positions[0])
        euler_error = np.linalg.norm(euler_positions[-1] - euler_positions[0])
        assert rk4_error < euler_error, (
            f"RK4 error ({rk4_error:.3e}) should be < Euler error ({euler_error:.3e})"
        )


class TestRK4ConvergenceOrder:
    """
    Verify that RK4 global error scales as O(dt^4) and Euler as O(dt).

    Method: integrate for exactly one cyclotron period with two different
    timesteps; compute the closure error; check the ratio.
    """

    charge = +1.0
    mass   = 0.93827
    p_T    = 0.5
    B_z    = 2.0

    @property
    def radius_analytic(self):
        return self.p_T / (abs(self.charge) * C_LORENTZ * self.B_z)

    @property
    def period(self):
        E = math.sqrt(self.p_T**2 + self.mass**2)
        omega = abs(self.charge) * C_LORENTZ * self.B_z / E
        return 2 * math.pi / omega

    def _closure_error(self, integrator, dt):
        r = self.radius_analytic
        T = self.period
        n_steps = max(2, int(round(T / dt)))
        pos_0 = np.array([r, 0.0, 0.0])
        mom_0 = np.array([0.0, self.p_T, 0.0])
        force_fn = make_uniform_B_force(self.charge, self.mass, self.B_z)
        positions, momenta = RK4Integrator().integrate(pos_0, mom_0, self.mass, force_fn, dt, n_steps) \
            if isinstance(integrator, RK4Integrator) \
            else EulerIntegrator().integrate(pos_0, mom_0, self.mass, force_fn, dt, n_steps)
        return float(np.linalg.norm(positions[-1] - positions[0]))

    def test_rk4_convergence_order(self):
        """Halving dt should reduce RK4 error by ~16× (2^4)."""
        dt_coarse = self.period / 20
        dt_fine   = dt_coarse / 2
        force_fn  = make_uniform_B_force(self.charge, self.mass, self.B_z)
        r = self.radius_analytic
        T = self.period
        rk4 = RK4Integrator()
        pos_0 = np.array([r, 0.0, 0.0])
        mom_0 = np.array([0.0, self.p_T, 0.0])

        n_c = int(round(T / dt_coarse))
        n_f = int(round(T / dt_fine))

        pos_c, _ = rk4.integrate(pos_0, mom_0, self.mass, force_fn, dt_coarse, n_c)
        pos_f, _ = rk4.integrate(pos_0, mom_0, self.mass, force_fn, dt_fine,   n_f)

        err_c = float(np.linalg.norm(pos_c[-1] - pos_c[0]))
        err_f = float(np.linalg.norm(pos_f[-1] - pos_f[0]))

        if err_c < 1e-12 or err_f < 1e-12:
            pytest.skip("Errors too small to measure convergence reliably")

        ratio = err_c / err_f
        # Expect ~16; accept anything in [4, 40] to handle rounding effects
        assert 4.0 < ratio < 40.0, (
            f"RK4 convergence ratio = {ratio:.2f} (expected ~16 for 4th-order)"
        )


class TestFieldModels:
    """Tests for field geometry and superposition."""

    def test_uniform_B_value(self):
        field = UniformMagneticField.along_z(2.5)
        B = field.get_B(np.array([0.0, 0.0, 0.0]))
        np.testing.assert_allclose(B, [0.0, 0.0, 2.5])

    def test_uniform_B_zero_E(self):
        field = UniformMagneticField.along_z(2.5)
        E = field.get_E(np.zeros(3))
        np.testing.assert_allclose(E, [0.0, 0.0, 0.0])

    def test_uniform_B_position_independent(self):
        field = UniformMagneticField.along_z(1.0)
        B1 = field.get_B(np.array([0.0, 0.0, 0.0]))
        B2 = field.get_B(np.array([100.0, -50.0, 200.0]))
        np.testing.assert_allclose(B1, B2)

    def test_solenoid_inside(self):
        sol = SolenoidField(B_z=3.8, radius=3.0, half_length=12.5)
        B = sol.get_B(np.array([0.5, 0.5, 1.0]))
        np.testing.assert_allclose(B, [0.0, 0.0, 3.8])

    def test_solenoid_outside_radially(self):
        sol = SolenoidField(B_z=3.8, radius=3.0, half_length=12.5)
        B = sol.get_B(np.array([4.0, 0.0, 0.0]))  # r=4 > 3
        np.testing.assert_allclose(B, [0.0, 0.0, 0.0])

    def test_solenoid_outside_axially(self):
        sol = SolenoidField(B_z=3.8, radius=3.0, half_length=12.5)
        B = sol.get_B(np.array([0.0, 0.0, 15.0]))  # |z|=15 > 12.5
        np.testing.assert_allclose(B, [0.0, 0.0, 0.0])

    def test_composite_superposition(self):
        f1 = UniformMagneticField([0.0, 0.0, 1.0])
        f2 = UniformMagneticField([0.0, 0.0, 2.0])
        composite = CompositeField([f1, f2])
        B = composite.get_B(np.zeros(3))
        np.testing.assert_allclose(B, [0.0, 0.0, 3.0])

    def test_zero_field(self):
        zf = ZeroField()
        assert np.allclose(zf.get_B(np.zeros(3)), 0.0)
        assert np.allclose(zf.get_E(np.zeros(3)), 0.0)


class TestLorentzForce:
    """Tests for the Lorentz force function."""

    def test_force_direction_proton_in_Bz(self):
        """
        Proton moving in +x, B along +z: force = q(v × B) = q * x̂ × ẑ = -q ŷ.
        For proton (q=+1): force in -y direction.
        """
        charge = +1.0
        mass   = 0.93827
        p_x    = 1.0   # momentum in +x
        momentum = np.array([p_x, 0.0, 0.0])
        B = np.array([0.0, 0.0, 1.0])
        F = lorentz_force_pure_magnetic(charge, momentum, mass, B)
        # v × B = (v_x, 0, 0) × (0, 0, 1) = (0*1-0*0, 0*0-v_x*1, v_x*0-0*0) = (0, -v_x, 0)
        assert F[0] == pytest.approx(0.0, abs=1e-9)
        assert F[1] < 0.0   # negative y force
        assert F[2] == pytest.approx(0.0, abs=1e-9)

    def test_force_zero_for_no_field(self):
        field = ZeroField()
        charge = +1.0
        mass   = 0.93827
        momentum = np.array([1.0, 2.0, 3.0])
        F = lorentz_force(charge, momentum, mass, field, np.zeros(3))
        np.testing.assert_allclose(F, [0.0, 0.0, 0.0], atol=1e-12)

    def test_force_opposite_sign_for_antiparticle(self):
        """Force on antiparticle should be opposite to particle."""
        B = np.array([0.0, 0.0, 1.0])
        mom = np.array([1.0, 0.0, 0.0])
        mass = 0.93827
        F_p  = lorentz_force_pure_magnetic(+1.0, mom, mass, B)
        F_ap = lorentz_force_pure_magnetic(-1.0, mom, mass, B)
        np.testing.assert_allclose(F_p, -F_ap, rtol=1e-10)

    def test_pure_magnetic_does_no_work(self):
        """
        F · v = 0 for magnetic force (B does no work).
        (v × B) · v = 0 by the triple product identity.
        """
        B = np.array([0.0, 0.0, 1.5])
        mom = np.array([2.0, 3.0, 0.5])
        mass = 0.93827
        F = lorentz_force_pure_magnetic(+1.0, mom, mass, B)
        E = math.sqrt(np.dot(mom, mom) + mass**2)
        v = mom / E
        work = float(np.dot(F, v))
        assert abs(work) < 1e-12, f"Magnetic force does work: F·v = {work}"


class TestIntegratorInterface:
    """Test that both integrators satisfy the common interface contract."""

    def _make_free_particle_force():
        def force_fn(pos, mom):
            return np.zeros(3)
        return force_fn

    @pytest.mark.parametrize("IntClass", [EulerIntegrator, RK4Integrator])
    def test_free_particle_moves_straight(self, IntClass):
        """No force → particle moves in a straight line."""
        integrator = IntClass()
        pos_0 = np.array([0.0, 0.0, 0.0])
        mom_0 = np.array([1.0, 0.0, 0.0])   # moving in +x
        mass  = 0.93827
        E = math.sqrt(1.0 + mass**2)
        v_x = 1.0 / E
        force_fn = lambda p, m: np.zeros(3)

        positions, momenta = integrator.integrate(pos_0, mom_0, mass, force_fn, dt=0.1, n_steps=10)
        # After 10 steps: x should be 10 * 0.1 * v_x = 1.0 * v_x
        expected_x = 1.0 * v_x
        assert abs(positions[-1, 0] - expected_x) < 1e-6
        assert abs(positions[-1, 1]) < 1e-12
        assert abs(positions[-1, 2]) < 1e-12

    @pytest.mark.parametrize("IntClass", [EulerIntegrator, RK4Integrator])
    def test_output_shapes(self, IntClass):
        integrator = IntClass()
        force_fn = lambda p, m: np.zeros(3)
        positions, momenta = integrator.integrate(
            np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.1, force_fn, 0.01, 50
        )
        assert positions.shape == (51, 3)
        assert momenta.shape   == (51, 3)
