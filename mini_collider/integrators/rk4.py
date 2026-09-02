"""
RK4 integrator — 4th-order Runge-Kutta method.

The classical 4-stage Runge-Kutta method:
    k1 = f(t_n, y_n)
    k2 = f(t_n + dt/2, y_n + dt/2 * k1)
    k3 = f(t_n + dt/2, y_n + dt/2 * k2)
    k4 = f(t_n + dt,   y_n + dt * k3)
    y_{n+1} = y_n + dt/6 * (k1 + 2k2 + 2k3 + k4)

For the (x, p) phase space:
    State y = [x, p] ∈ ℝ⁶
    dy/dt = [v(p), F(x,p)] = [p/E(p), F(x,p)]

Global error: O(dt⁴) — much more accurate than Euler for the same timestep.
Energy is conserved to O(dt⁴) per step in a pure magnetic field.

Reference: Numerical Recipes §17.1 (Press et al.)
"""

from __future__ import annotations

import numpy as np
from mini_collider.integrators.base import IntegratorBase, State, ForceFn


class RK4Integrator(IntegratorBase):
    """
    4th-order Runge-Kutta integrator for relativistic particle dynamics.

    The full state is y = (position[3], momentum[3]).
    The ODE is:
        dx/dt = v = p / sqrt(|p|² + m²)
        dp/dt = F(x, p)
    """

    def _dydt(
        self,
        position: np.ndarray,
        momentum: np.ndarray,
        mass_gev: float,
        force_fn: ForceFn,
    ):
        """Return (dx/dt, dp/dt) = (v, F) at the given state."""
        E = float(np.sqrt(np.dot(momentum, momentum) + mass_gev**2))
        velocity = momentum / E
        dpdt = force_fn(position, momentum)
        return velocity, dpdt

    def step(
        self,
        position: np.ndarray,
        momentum: np.ndarray,
        mass_gev: float,
        force_fn: ForceFn,
        dt: float,
    ) -> State:
        position = np.asarray(position, dtype=np.float64)
        momentum = np.asarray(momentum, dtype=np.float64)

        # k1 — derivatives at start
        v1, f1 = self._dydt(position, momentum, mass_gev, force_fn)

        # k2 — derivatives at midpoint using k1
        x2 = position + 0.5 * dt * v1
        p2 = momentum + 0.5 * dt * f1
        v2, f2 = self._dydt(x2, p2, mass_gev, force_fn)

        # k3 — derivatives at midpoint using k2
        x3 = position + 0.5 * dt * v2
        p3 = momentum + 0.5 * dt * f2
        v3, f3 = self._dydt(x3, p3, mass_gev, force_fn)

        # k4 — derivatives at end using k3
        x4 = position + dt * v3
        p4 = momentum + dt * f3
        v4, f4 = self._dydt(x4, p4, mass_gev, force_fn)

        # Weighted average
        new_position = position + (dt / 6.0) * (v1 + 2*v2 + 2*v3 + v4)
        new_momentum = momentum + (dt / 6.0) * (f1 + 2*f2 + 2*f3 + f4)
        return new_position, new_momentum
