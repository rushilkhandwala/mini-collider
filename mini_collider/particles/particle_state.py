"""
ParticleState — the fundamental data container for a single particle in an event.

Units throughout mini_collider:
  Energy / mass / momentum : GeV   (natural units c = ħ = 1)
  Position                 : metres
  Charge                   : units of elementary charge e
  Magnetic field           : Tesla

Four-momentum is stored as a `vector` LorentzVector so that all relativistic
arithmetic (invariant mass, Lorentz boost, addition) uses the Scikit-HEP
`vector` library rather than manual implementations.

Status codes
------------
  "initial"   — initial-state parton before hard process
  "undecayed" — produced in hard process, awaiting decay
  "decayed"   — has decayed; children recorded via child_ids
  "final"     — stable final-state particle reaching the detector
  "ghost"     — intermediary bookkeeping particle (e.g. off-shell propagator)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np

try:
    import vector  # type: ignore
    vector.register_awkward()
except Exception:
    pass


@dataclass
class ParticleState:
    """
    Full state of one particle within a collision event.

    Parameters
    ----------
    name        : particle species name (e.g. "e-", "mu+", "H", "Z")
    pdg_id      : Monte Carlo PDG numbering (int or None)
    mass_gev    : rest mass [GeV]
    charge_e    : electric charge [units of e]
    spin        : spin quantum number
    four_momentum : (E, px, py, pz) in GeV — use build_four_momentum() helper
    position    : (x, y, z) in metres
    status      : one of "initial","undecayed","decayed","final","ghost"
    event_id    : which event this belongs to
    particle_id : unique id within the event (assigned by EventRecord)
    parent_id   : particle_id of the parent (-1 = no parent / beam)
    child_ids   : list of particle_ids of decay products
    weight      : event weight (1.0 for unweighted; used for forced-decay BR)
    """

    name: str
    pdg_id: Optional[int]
    mass_gev: float
    charge_e: float
    spin: float
    # Four-momentum stored as a plain numpy array [E, px, py, pz] in GeV.
    # We keep it as ndarray for easy manipulation; vector objects are built on
    # demand via the `p4` property so we don't have a serialisation dependency.
    _p4: np.ndarray                         # shape (4,): [E, px, py, pz]
    position: np.ndarray                    # shape (3,): [x, y, z] metres
    status: str = "final"
    event_id: int = -1
    particle_id: int = -1
    parent_id: int = -1
    child_ids: List[int] = field(default_factory=list)
    weight: float = 1.0

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_mass_and_momentum(
        cls,
        name: str,
        mass_gev: float,
        charge_e: float,
        spin: float,
        px: float,
        py: float,
        pz: float,
        position: Optional[np.ndarray] = None,
        status: str = "final",
        event_id: int = -1,
        particle_id: int = -1,
        parent_id: int = -1,
        pdg_id: Optional[int] = None,
        weight: float = 1.0,
    ) -> "ParticleState":
        """Build from (px, py, pz) and rest mass; energy computed relativistically."""
        E = float(np.sqrt(px**2 + py**2 + pz**2 + mass_gev**2))
        p4 = np.array([E, float(px), float(py), float(pz)], dtype=np.float64)
        pos = position if position is not None else np.zeros(3, dtype=np.float64)
        return cls(
            name=name,
            pdg_id=pdg_id,
            mass_gev=mass_gev,
            charge_e=float(charge_e),
            spin=float(spin),
            _p4=p4,
            position=np.asarray(pos, dtype=np.float64),
            status=status,
            event_id=event_id,
            particle_id=particle_id,
            parent_id=parent_id,
            weight=weight,
        )

    @classmethod
    def from_four_momentum(
        cls,
        name: str,
        mass_gev: float,
        charge_e: float,
        spin: float,
        E: float,
        px: float,
        py: float,
        pz: float,
        position: Optional[np.ndarray] = None,
        status: str = "final",
        event_id: int = -1,
        particle_id: int = -1,
        parent_id: int = -1,
        pdg_id: Optional[int] = None,
        weight: float = 1.0,
    ) -> "ParticleState":
        """Build from explicit (E, px, py, pz)."""
        p4 = np.array([float(E), float(px), float(py), float(pz)], dtype=np.float64)
        pos = position if position is not None else np.zeros(3, dtype=np.float64)
        return cls(
            name=name,
            pdg_id=pdg_id,
            mass_gev=mass_gev,
            charge_e=float(charge_e),
            spin=float(spin),
            _p4=p4,
            position=np.asarray(pos, dtype=np.float64),
            status=status,
            event_id=event_id,
            particle_id=particle_id,
            parent_id=parent_id,
            weight=weight,
        )

    # ------------------------------------------------------------------
    # Four-momentum accessors
    # ------------------------------------------------------------------

    @property
    def E(self) -> float:
        return float(self._p4[0])

    @property
    def px(self) -> float:
        return float(self._p4[1])

    @property
    def py(self) -> float:
        return float(self._p4[2])

    @property
    def pz(self) -> float:
        return float(self._p4[3])

    @property
    def p3(self) -> np.ndarray:
        """3-momentum vector [px, py, pz] in GeV."""
        return self._p4[1:].copy()

    @property
    def p4_array(self) -> np.ndarray:
        """Four-momentum as numpy array [E, px, py, pz]."""
        return self._p4.copy()

    @property
    def p4(self):
        """Return a `vector` LorentzVector for relativistic arithmetic."""
        import vector as _vec  # type: ignore
        return _vec.obj(E=self._p4[0], px=self._p4[1], py=self._p4[2], pz=self._p4[3])

    @property
    def pT(self) -> float:
        """Transverse momentum [GeV]."""
        return float(np.sqrt(self._p4[1]**2 + self._p4[2]**2))

    @property
    def p_magnitude(self) -> float:
        """Total 3-momentum magnitude [GeV]."""
        return float(np.linalg.norm(self._p4[1:]))

    @property
    def eta(self) -> float:
        """Pseudorapidity η = -ln(tan(θ/2))."""
        p = self.p_magnitude
        if p == 0.0:
            return 0.0
        cos_theta = self._p4[3] / p
        # Protect against numerical issues at |cos_theta| = 1
        cos_theta = np.clip(cos_theta, -1.0 + 1e-15, 1.0 - 1e-15)
        theta = np.arccos(cos_theta)
        return float(-np.log(np.tan(theta / 2.0)))

    @property
    def phi(self) -> float:
        """Azimuthal angle φ in [-π, π]."""
        return float(np.arctan2(self._p4[2], self._p4[1]))

    @property
    def invariant_mass(self) -> float:
        """
        Lorentz-invariant mass: sqrt(E² - |p|²).
        Returns 0 for massless particles (numerical protection).
        """
        m2 = self._p4[0]**2 - np.dot(self._p4[1:], self._p4[1:])
        return float(np.sqrt(max(m2, 0.0)))

    @property
    def gamma(self) -> float:
        """Lorentz factor γ = E / m."""
        if self.mass_gev == 0.0:
            return float("inf")
        return self.E / self.mass_gev

    @property
    def beta_vector(self) -> np.ndarray:
        """Velocity β = p/E (3-vector, dimensionless)."""
        if self.E == 0.0:
            return np.zeros(3)
        return self._p4[1:] / self._p4[0]

    def set_four_momentum(self, E: float, px: float, py: float, pz: float) -> None:
        """In-place update of four-momentum."""
        self._p4[:] = [E, px, py, pz]

    def __repr__(self) -> str:
        return (
            f"ParticleState({self.name!r}, pid={self.particle_id}, "
            f"E={self.E:.4g} GeV, pT={self.pT:.4g} GeV, "
            f"η={self.eta:.3g}, φ={self.phi:.3g}, status={self.status!r})"
        )
