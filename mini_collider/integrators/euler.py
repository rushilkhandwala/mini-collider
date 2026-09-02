"""
Euler integrator — first-order method.

The Euler method:
    x_{n+1} = x_n + v_n * dt
    p_{n+1} = p_n + F_n * dt

where v = p / E = p / sqrt(|p|² + m²)  (relativistic velocity, c=1).

Global error: O(dt).  Included for educational comparison with RK4.

For a charged particle in a uniform magnetic field, Euler integration does NOT
conserve energy exactly; the orbit spirals outward.  This is a known property
of the first-order method and is demonstrated in the numerical tests.
"""

from __future__ import annotations

import numpy as np
from mini_collider.integrators.base import IntegratorBase, State, ForceFn


class EulerIntegrator(IntegratorBase):
    """
    First-order (forward) Euler integrator.

    Equations of motion:
        dx/dt = v = p / E(p)
        dp/dt = F(x, p)

    Both updated simultaneously using values at t_n (explicit Euler).
    """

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

        # Relativistic energy and velocity at current state
        E = float(np.sqrt(np.dot(momentum, momentum) + mass_gev**2))
        velocity = momentum / E                      # β vector (dimensionless, c=1)

        # Force at current state
        dpdt = force_fn(position, momentum)

        # Update
        new_position = position + velocity * dt
        new_momentum = momentum + dpdt * dt
        return new_position, new_momentum
