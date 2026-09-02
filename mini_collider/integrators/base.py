"""
Numerical integrators for relativistic equations of motion.

All integrators share the same interface:

    state = (position: np.ndarray[3], momentum: np.ndarray[3])
    force_fn(position, momentum) -> dp/dt  [GeV/m]

The state vector is (x, p) in 6D phase space.
Time is parameterised by proper path length s in metres (with c=1).

Euler Integrator
----------------
First-order method.  Global error O(Δt).  Included for educational comparison.
Not recommended for physics production — use RK4.

RK4 Integrator
--------------
4th-order Runge-Kutta.  Global error O(Δt⁴).  Used for all physics production runs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Tuple
import numpy as np

# Type alias for state tuple
State = Tuple[np.ndarray, np.ndarray]   # (position[3], momentum[3])
ForceFn = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (pos, mom) → dp/dt


class IntegratorBase(ABC):
    """Abstract base for all ODE integrators on the (x, p) phase space."""

    @abstractmethod
    def step(
        self,
        position: np.ndarray,
        momentum: np.ndarray,
        mass_gev: float,
        force_fn: ForceFn,
        dt: float,
    ) -> State:
        """
        Advance the state (position, momentum) by one timestep dt [m].

        Parameters
        ----------
        position  : current position [m]
        momentum  : current 3-momentum [GeV]
        mass_gev  : particle rest mass [GeV]
        force_fn  : callable (pos, mom) → dp/dt [GeV/m]
        dt        : step size [m]

        Returns
        -------
        (new_position, new_momentum) : both np.ndarray[3]
        """

    def integrate(
        self,
        position: np.ndarray,
        momentum: np.ndarray,
        mass_gev: float,
        force_fn: ForceFn,
        dt: float,
        n_steps: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Integrate over *n_steps* timesteps, recording the full trajectory.

        Returns
        -------
        positions  : np.ndarray of shape (n_steps+1, 3)
        momenta    : np.ndarray of shape (n_steps+1, 3)
        """
        positions = np.empty((n_steps + 1, 3), dtype=np.float64)
        momenta   = np.empty((n_steps + 1, 3), dtype=np.float64)
        positions[0] = position.copy()
        momenta[0]   = momentum.copy()
        pos = position.copy()
        mom = momentum.copy()
        for i in range(n_steps):
            pos, mom = self.step(pos, mom, mass_gev, force_fn, dt)
            positions[i + 1] = pos
            momenta[i + 1]   = mom
        return positions, momenta
