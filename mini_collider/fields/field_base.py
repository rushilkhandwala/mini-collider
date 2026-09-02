"""
FieldBase — abstract base class for electromagnetic field objects.

All field classes provide E(r) and B(r) at a given position.
Units:  Electric field  [V/m] = [N/C]
        Magnetic field  [T]   = [kg/(A·s²)]
        Position        [m]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class FieldBase(ABC):
    """Abstract base for all electromagnetic field configurations."""

    @abstractmethod
    def get_E(self, position: np.ndarray) -> np.ndarray:
        """
        Electric field at *position* [m].

        Returns
        -------
        np.ndarray of shape (3,) : [Ex, Ey, Ez] in V/m
        """

    @abstractmethod
    def get_B(self, position: np.ndarray) -> np.ndarray:
        """
        Magnetic field at *position* [m].

        Returns
        -------
        np.ndarray of shape (3,) : [Bx, By, Bz] in Tesla
        """

    def get_EB(self, position: np.ndarray):
        """Convenience: return (E, B) as a tuple."""
        return self.get_E(position), self.get_B(position)


class CompositeField(FieldBase):
    """
    Superposition of multiple fields.

    Simply adds E and B contributions from each component.
    """

    def __init__(self, fields: list[FieldBase]) -> None:
        self._fields = list(fields)

    def get_E(self, position: np.ndarray) -> np.ndarray:
        return sum(f.get_E(position) for f in self._fields)

    def get_B(self, position: np.ndarray) -> np.ndarray:
        return sum(f.get_B(position) for f in self._fields)

    def add(self, field: FieldBase) -> "CompositeField":
        self._fields.append(field)
        return self
