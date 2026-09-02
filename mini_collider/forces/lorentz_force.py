"""
Lorentz force — relativistic equations of motion for a charged particle.

The relativistic Lorentz force law:

    dp/dt = q (E + v × B)

where:
  p = γ m v  is the relativistic momentum [kg·m/s], but we work in natural
             units where p is in GeV/c and forces are in GeV/(c·m) = GeV/m
             (c=1 convention throughout).

  v = p / (γ m) = p / E    (with c=1, E² = p²c² + m²c⁴ → E = √(p²+m²))

Unit-system note
----------------
In natural units (c = ħ = 1):
  - Momentum p in GeV
  - Energy   E in GeV
  - Mass     m in GeV
  - Position x in metres
  - Time     t in metres (i.e. ct, since c=1 → [m])
  - Charge   q in units of elementary charge e = 1.60218×10⁻¹⁹ C

Conversion factor for the Lorentz force in these mixed units:
  dp/dt  [GeV/m]  =  q [e] × (v × B) [1 × T]
                  =  q × (v × B) × e × c / (eV/m)
                  =  q × (v × B) × 0.299792  [GeV/m / T]

So:
    dp_i/dt  [GeV/m]  =  q × 0.299792  ×  (v × B)_i   [GeV/m]
    dp_i/dt  [GeV/m]  +  q × 0.299792  ×  E_i [V/m → GeV/m]

Practical formula (natural units, GeV/m):
    F = q_e * C_LORENTZ * (E_gev_per_m + v × B)

where:
    C_LORENTZ = 0.299792458   [GeV/m / (e·T)]  = e·c / (1e9 eV)
    E in GeV/m: to convert from V/m multiply by e / (1e9 eV/GeV) = 1e-9 GeV/V
    B in Tesla

For magnetic-field-only problems the formula reduces to:
    dp/dt [GeV/m] = 0.299792458 * q_e * (v × B)
"""

from __future__ import annotations

import numpy as np
from mini_collider.fields.field_base import FieldBase

# Conversion factor:  c [m/s] / 1e9 = 0.299792458  [GeV·m / (e·T·m)] = [GeV / (e·T)]
C_LORENTZ: float = 0.299792458   # GeV / (e · T · m)  — used for magnetic term
# For electric: F [GeV/m] = q [e] * C_LORENTZ * E [T·m/m]... E field in [V/m]
# 1 V/m = 1 N/C = e * (1 V) / (1 m) = e * 1 J / (1 C * 1 m)
# In natural units: 1 e·V/m = 1e-9 GeV/m → C_E = 1e-9 * C_LORENTZ... actually:
# dp/dt [GeV/m] = q[e] * e[C] * E[V/m] / (e[J/eV] * 1e9 [eV/GeV] / c[m/s])
# Simplifies to: dp/dt = q * E[V/m] * e*c / (1e9 eV) = q * E[V/m] * 3e-10 [GeV·m/s / (V/m)]
# Since t is in metres (ct): dp/dx = q * E * 3e-10 / c = q * E * 1e-9 [GeV/V]
C_ELECTRIC: float = 1.0e-9      # GeV·m / (e · V)  — converts E[V/m] to force [GeV/m]


def lorentz_force(
    charge_e: float,
    momentum: np.ndarray,
    mass_gev: float,
    field: FieldBase,
    position: np.ndarray,
) -> np.ndarray:
    """
    Compute the relativistic Lorentz force dp/dt [GeV/m].

    Parameters
    ----------
    charge_e  : particle charge in units of e (e.g. +1 for proton, -1 for electron)
    momentum  : 3-momentum [px, py, pz] in GeV
    mass_gev  : rest mass in GeV
    field     : FieldBase providing E [V/m] and B [T] at the given position
    position  : current position [x, y, z] in metres

    Returns
    -------
    dp/dt : np.ndarray of shape (3,) in [GeV/m]   (time measured in metres, c=1)

    Physics
    -------
    v = p / E = p / sqrt(|p|² + m²)          (relativistic velocity, β = v/c = v here)
    dp/dt = q * C_LORENTZ * (v × B)  +  q * C_ELECTRIC * E
    """
    momentum = np.asarray(momentum, dtype=np.float64)
    E_total = float(np.sqrt(np.dot(momentum, momentum) + mass_gev**2))
    v = momentum / E_total   # relativistic velocity β (dimensionless, since c=1)

    E_field, B_field = field.get_EB(np.asarray(position, dtype=np.float64))

    F_magnetic = charge_e * C_LORENTZ * np.cross(v, B_field)
    F_electric = charge_e * C_ELECTRIC * E_field
    return F_magnetic + F_electric


def lorentz_force_pure_magnetic(
    charge_e: float,
    momentum: np.ndarray,
    mass_gev: float,
    B: np.ndarray,
) -> np.ndarray:
    """
    Optimised version for pure magnetic field (no E).

    Parameters
    ----------
    charge_e : charge [units of e]
    momentum : [px, py, pz] in GeV
    mass_gev : rest mass in GeV
    B        : magnetic field 3-vector [Bx, By, Bz] in Tesla

    Returns
    -------
    dp/dt in GeV/m
    """
    momentum = np.asarray(momentum, dtype=np.float64)
    E_total = float(np.sqrt(np.dot(momentum, momentum) + mass_gev**2))
    v = momentum / E_total
    return charge_e * C_LORENTZ * np.cross(v, B)
