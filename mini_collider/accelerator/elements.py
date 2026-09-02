"""
Accelerator beamline elements — thin-lens transfer-matrix formalism.

Each element provides:
  - A 6×6 (or 4×4) transfer matrix in the (x, px/p, y, py/p) phase space
    for linear optics analysis.
  - A `track_particle(state)` method that propagates a single ParticleState
    through the element using the thin-lens approximation.

Units
-----
  Positions   : metres
  Momenta     : normalised  δp = Δp / p₀  (dimensionless fractional deviation)
                BUT track_particle works in lab-frame GeV for full relativistic tracking.
  Magnetic field : Tesla
  Length      : metres

Coordinate system
-----------------
  s  : along the reference orbit (longitudinal)
  x  : horizontal transverse
  y  : vertical transverse
  px : x-component of momentum (used as x' ≈ px/p₀ in thin-lens approx)

Transfer matrix formalism
-------------------------
For linear (first-order) optics the 4D phase-space vector is:
    u = (x, x', y, y')    where x' = dx/ds ≈ px/p₀

The transfer matrix M maps u_out = M · u_in.

Physical note: this is the standard MAD/Twiss formalism.  It is a linearised
approximation valid for small oscillations around the reference orbit.  The
code clearly documents this limitation.

Approximation
-------------
The full non-linear equations of motion (including edge focusing, fringe fields,
magnet imperfections, chromaticity) are all IGNORED.  This is a pedagogical
thin-lens model, not a production tracking code like MAD-X or BMAD.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from mini_collider.particles.particle_state import ParticleState
from mini_collider.forces.lorentz_force import C_LORENTZ


# ---------------------------------------------------------------------------
# Abstract base element
# ---------------------------------------------------------------------------

class Element(ABC):
    """Abstract beamline element."""

    @property
    @abstractmethod
    def length(self) -> float:
        """Element length along the reference orbit [m]."""

    @abstractmethod
    def transfer_matrix(self, p0_gev: float) -> np.ndarray:
        """
        4×4 linear transfer matrix in (x, x', y, y') phase space.

        Parameters
        ----------
        p0_gev : reference momentum [GeV]

        Returns
        -------
        np.ndarray of shape (4, 4)
        """

    def track_particle(self, state: ParticleState) -> ParticleState:
        """
        Propagate *state* through this element.

        The default implementation uses the transfer matrix (thin-lens approx).
        Subclasses may override with full field integration.

        Returns a new ParticleState (does not modify in-place).
        """
        # Extract transverse phase-space coordinates
        p0 = state.p_magnitude
        if p0 == 0.0:
            return state   # stationary particle — no propagation

        # (x, x' = px/p, y, y' = py/p)
        x  = state.position[0]
        xp = state.px / p0
        y  = state.position[1]
        yp = state.py / p0

        u_in = np.array([x, xp, y, yp])
        M = self.transfer_matrix(p0)
        u_out = M @ u_in

        # Reconstruct full 3-momentum
        # Longitudinal momentum: pz = sqrt(p² - px² - py²)
        new_px = u_out[1] * p0
        new_py = u_out[3] * p0
        # pz must remain consistent with |p| = p0 (no energy change in pure B)
        p_transverse_sq = new_px**2 + new_py**2
        pz_sq = max(0.0, p0**2 - p_transverse_sq)
        new_pz = float(np.sqrt(pz_sq)) * np.sign(state.pz) if state.pz != 0.0 else float(np.sqrt(pz_sq))

        # New position: advance z by the element length (drift along reference orbit)
        sign_z = 1.0 if state.pz >= 0.0 else -1.0
        new_z  = state.position[2] + sign_z * self.length

        new_state = ParticleState.from_four_momentum(
            name=state.name,
            mass_gev=state.mass_gev,
            charge_e=state.charge_e,
            spin=state.spin,
            E=state.E,                 # energy unchanged (conservative fields)
            px=new_px,
            py=new_py,
            pz=new_pz,
            position=np.array([u_out[0], u_out[2], new_z]),
            status=state.status,
            event_id=state.event_id,
            particle_id=state.particle_id,
            parent_id=state.parent_id,
            pdg_id=state.pdg_id,
        )
        new_state.child_ids = list(state.child_ids)
        return new_state

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(L={self.length:.2f} m)"


# ---------------------------------------------------------------------------
# Drift space
# ---------------------------------------------------------------------------

class DriftSpace(Element):
    """
    Free-propagation region (no fields).

    Transfer matrix:  M_drift = I + L * [[0,1,0,0],[0,0,0,0],[0,0,0,1],[0,0,0,0]]
                              = diag blocks [[1,L],[0,1]] in x and y
    """

    def __init__(self, length_m: float) -> None:
        self._length = float(length_m)

    @property
    def length(self) -> float:
        return self._length

    def transfer_matrix(self, p0_gev: float) -> np.ndarray:
        L = self._length
        return np.array([
            [1.0,  L,   0.0, 0.0],
            [0.0,  1.0, 0.0, 0.0],
            [0.0,  0.0, 1.0,  L ],
            [0.0,  0.0, 0.0, 1.0],
        ])


# ---------------------------------------------------------------------------
# Dipole magnet (sector / rectangular approximation)
# ---------------------------------------------------------------------------

class Dipole(Element):
    """
    Horizontal bending dipole magnet.

    Physics
    -------
    A uniform vertical field B_y bends the beam in the horizontal plane.
    The bending radius is:  ρ = p / (|q| * C_LORENTZ * B_y)  [m]
    The bending angle is:   θ = L / ρ                          [rad]

    Transfer matrix (horizontal bend, first-order):
        [[cos(θ),    ρ*sin(θ),  0, 0],
         [-sin(θ)/ρ, cos(θ),    0, 0],
         [0,         0,         1, L],
         [0,         0,         0, 1]]

    Approximation: no edge-focusing, no vertical bend, no fringe fields.
    """

    def __init__(self, length_m: float, B_field_T: float, charge_e: float = 1.0) -> None:
        """
        Parameters
        ----------
        length_m  : arc length of the dipole [m]
        B_field_T : vertical field strength [T]
        charge_e  : particle charge [units of e]; used to compute bending radius
        """
        self._length  = float(length_m)
        self._B       = float(B_field_T)
        self._charge  = float(charge_e)

    @property
    def length(self) -> float:
        return self._length

    def bending_radius(self, p0_gev: float) -> float:
        """ρ = p / (|q| C_LORENTZ B) [m]"""
        return p0_gev / (abs(self._charge) * C_LORENTZ * abs(self._B))

    def bending_angle(self, p0_gev: float) -> float:
        """θ = L / ρ [rad]"""
        return self._length / self.bending_radius(p0_gev)

    def transfer_matrix(self, p0_gev: float) -> np.ndarray:
        rho = self.bending_radius(p0_gev)
        theta = self._length / rho
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        return np.array([
            [cos_t,         rho * sin_t,  0.0, 0.0],
            [-sin_t / rho,  cos_t,        0.0, 0.0],
            [0.0,           0.0,          1.0, self._length],
            [0.0,           0.0,          0.0, 1.0        ],
        ])

    def __repr__(self) -> str:
        return f"Dipole(L={self._length:.2f} m, B={self._B:.3f} T)"


# ---------------------------------------------------------------------------
# Quadrupole magnet
# ---------------------------------------------------------------------------

class Quadrupole(Element):
    """
    Quadrupole magnet — focusing in one plane, defocusing in the other.

    Physics
    -------
    Quadrupole gradient: G = dB_y/dx = dB_x/dy  [T/m]
    Normalised gradient: k = q G / p  [1/m²]   (focusing strength)

    Transfer matrix (thin-lens approximation, small L):
    Focusing plane (x if k > 0):
        [[1,     0],    in x
         [-1/f,  1]]
        f = 1/(k*L)   (focal length)

    Full-length matrix (hard-edge):
    Focusing:   [[cos(√k·L),     sin(√k·L)/√k],
                 [-√k·sin(√k·L), cos(√k·L)  ]]
    Defocusing: [[cosh(√k·L),     sinh(√k·L)/√k],
                 [√k·sinh(√k·L), cosh(√k·L)  ]]
    """

    def __init__(
        self,
        length_m: float,
        gradient_T_per_m: float,
        charge_e: float = 1.0,
    ) -> None:
        """
        Parameters
        ----------
        length_m         : magnet length [m]
        gradient_T_per_m : field gradient [T/m]; positive = focusing in x
        charge_e         : particle charge [e]
        """
        self._length   = float(length_m)
        self._gradient = float(gradient_T_per_m)
        self._charge   = float(charge_e)

    @property
    def length(self) -> float:
        return self._length

    def _k(self, p0_gev: float) -> float:
        """Normalised quadrupole strength k [1/m²] (positive = x-focusing)."""
        return self._charge * C_LORENTZ * self._gradient / p0_gev

    def _plane_matrix(self, k_signed: float, L: float) -> np.ndarray:
        """2×2 transfer matrix for one transverse plane."""
        if k_signed > 0.0:   # focusing
            sq = np.sqrt(k_signed)
            cos_v = np.cos(sq * L)
            sin_v = np.sin(sq * L)
            return np.array([[cos_v, sin_v / sq],
                              [-sq * sin_v, cos_v]])
        elif k_signed < 0.0:  # defocusing
            sq = np.sqrt(-k_signed)
            cosh_v = np.cosh(sq * L)
            sinh_v = np.sinh(sq * L)
            return np.array([[cosh_v, sinh_v / sq],
                              [sq * sinh_v, cosh_v]])
        else:                 # gradient = 0 → drift
            return np.array([[1.0, L], [0.0, 1.0]])

    def transfer_matrix(self, p0_gev: float) -> np.ndarray:
        k = self._k(p0_gev)
        Mx = self._plane_matrix(k,  self._length)  # x-plane (focusing if k>0)
        My = self._plane_matrix(-k, self._length)  # y-plane (defocusing if k>0)
        M = np.zeros((4, 4))
        M[0:2, 0:2] = Mx
        M[2:4, 2:4] = My
        return M

    def __repr__(self) -> str:
        return f"Quadrupole(L={self._length:.2f} m, G={self._gradient:.1f} T/m)"


# ---------------------------------------------------------------------------
# RF Cavity (simplified energy-kick element)
# ---------------------------------------------------------------------------

class RFCavity(Element):
    """
    Simplified RF cavity: gives a longitudinal momentum kick.

    Approximation: only the energy kick is modelled; no transverse effects,
    no phase-dependent effects.  The particle's pz is increased by ΔE/v_z.
    """

    def __init__(self, length_m: float, energy_kick_gev: float) -> None:
        """
        Parameters
        ----------
        length_m       : cavity length [m]
        energy_kick_gev: energy gain per pass [GeV]
        """
        self._length      = float(length_m)
        self._energy_kick = float(energy_kick_gev)

    @property
    def length(self) -> float:
        return self._length

    def transfer_matrix(self, p0_gev: float) -> np.ndarray:
        """RF cavity is not a linear element; return identity for optics."""
        return np.eye(4)

    def track_particle(self, state: ParticleState) -> ParticleState:
        """Apply energy kick: E → E + ΔE, pz → √((E+ΔE)² - m² - pT²)."""
        new_E = state.E + self._energy_kick
        pT2 = state.px**2 + state.py**2
        new_pz_sq = max(0.0, new_E**2 - state.mass_gev**2 - pT2)
        new_pz = float(np.sqrt(new_pz_sq)) * (1.0 if state.pz >= 0.0 else -1.0)
        new_z  = state.position[2] + self._length * (1.0 if state.pz >= 0.0 else -1.0)

        new_state = ParticleState.from_four_momentum(
            name=state.name, mass_gev=state.mass_gev,
            charge_e=state.charge_e, spin=state.spin,
            E=new_E, px=state.px, py=state.py, pz=new_pz,
            position=np.array([state.position[0], state.position[1], new_z]),
            status=state.status, event_id=state.event_id,
            particle_id=state.particle_id, parent_id=state.parent_id,
            pdg_id=state.pdg_id,
        )
        new_state.child_ids = list(state.child_ids)
        return new_state

    def __repr__(self) -> str:
        return f"RFCavity(L={self._length:.2f} m, ΔE={self._energy_kick*1e3:.1f} MeV)"
