"""
SolenoidField — uniform axial magnetic field inside a cylinder, zero outside.

This models the CMS solenoid (and the inner volume of the virtual detector).
The field is uniform along +z inside the solenoid bore; outside it is zero
(we ignore the return field for simplicity — documented approximation).

Physical parameters (CMS-inspired):
  B_z   = 3.8 T      (central field)
  radius = 3.0 m     (inner bore radius, ~CMS)
  length = 12.5 m    (half-length along z, ~CMS)

Approximation: the fringe field at the ends is ignored.
"""

from __future__ import annotations

import numpy as np
from mini_collider.fields.field_base import FieldBase


class SolenoidField(FieldBase):
    """
    Uniform solenoid field: B = B_z ẑ inside the bore, zero outside.

    Parameters
    ----------
    B_z        : axial field strength [T] (positive = along +z)
    radius     : solenoid bore radius [m]
    half_length: half-length along z [m]; field is non-zero for |z| < half_length
    """

    def __init__(
        self,
        B_z: float,
        radius: float = 3.0,
        half_length: float = 12.5,
    ) -> None:
        self._B_z = float(B_z)
        self._radius = float(radius)
        self._half_length = float(half_length)
        self._B_inside = np.array([0.0, 0.0, self._B_z], dtype=np.float64)
        self._B_zero = np.zeros(3, dtype=np.float64)

    def _inside(self, position: np.ndarray) -> bool:
        r_transverse = float(np.sqrt(position[0]**2 + position[1]**2))
        return (r_transverse <= self._radius) and (abs(position[2]) <= self._half_length)

    def get_E(self, position: np.ndarray) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_B(self, position: np.ndarray) -> np.ndarray:
        pos = np.asarray(position, dtype=np.float64)
        if self._inside(pos):
            return self._B_inside.copy()
        return self._B_zero.copy()

    @property
    def B_z(self) -> float:
        return self._B_z

    @property
    def radius(self) -> float:
        return self._radius

    def __repr__(self) -> str:
        return (f"SolenoidField(B_z={self._B_z} T, "
                f"r={self._radius} m, L={2*self._half_length} m)")
