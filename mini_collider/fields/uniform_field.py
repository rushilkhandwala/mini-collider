"""
Uniform field implementations: UniformMagneticField and UniformElectricField.

These are the simplest field configurations — spatially uniform (constant)
fields.  They are used for:
  - Educational validation (analytical circular-orbit solutions)
  - Simplified accelerator dipole bending

Physical note:
  A uniform magnetic field B along +z produces circular motion of a charged
  particle in the x-y plane.  The radius is r = p_T / (|q| B) where p_T is
  the transverse momentum in GeV, q is the charge in units of e, and B is
  in Tesla.  In SI units:  r [m] = p_T [GeV/c] / (0.299792 * |q| * B [T])
  which simplifies to  r [m] = p_T [GeV] / (0.3 * |q| * B [T])  when c=1.
"""

from __future__ import annotations

import numpy as np
from mini_collider.fields.field_base import FieldBase


class UniformMagneticField(FieldBase):
    """
    Spatially uniform magnetic field B (constant everywhere).

    Parameters
    ----------
    B_vector : array-like of shape (3,), magnetic field [T]
    """

    def __init__(self, B_vector) -> None:
        self._B = np.asarray(B_vector, dtype=np.float64)
        assert self._B.shape == (3,), "B_vector must be a 3-component array"

    @classmethod
    def along_z(cls, B_z: float) -> "UniformMagneticField":
        """Convenience constructor: uniform B along the z-axis."""
        return cls([0.0, 0.0, B_z])

    def get_E(self, position: np.ndarray) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_B(self, position: np.ndarray) -> np.ndarray:
        return self._B.copy()

    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(self._B))

    def __repr__(self) -> str:
        return f"UniformMagneticField(B={self._B} T)"


class UniformElectricField(FieldBase):
    """
    Spatially uniform electric field E (constant everywhere).

    Parameters
    ----------
    E_vector : array-like of shape (3,), electric field [V/m]
    """

    def __init__(self, E_vector) -> None:
        self._E = np.asarray(E_vector, dtype=np.float64)
        assert self._E.shape == (3,), "E_vector must be a 3-component array"

    def get_E(self, position: np.ndarray) -> np.ndarray:
        return self._E.copy()

    def get_B(self, position: np.ndarray) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def __repr__(self) -> str:
        return f"UniformElectricField(E={self._E} V/m)"


class ZeroField(FieldBase):
    """No field — useful as a null object / drift space."""

    def get_E(self, position: np.ndarray) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_B(self, position: np.ndarray) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)
