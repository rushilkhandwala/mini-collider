"""
PDG particle data — thin wrapper around the `particle` Scikit-HEP library.

The `particle` library provides authoritative PDG masses, charges, lifetimes,
and branching ratios.  We add a hard-coded fallback table for the handful of
particles used by this project so the code works even offline or if a PDG ID
is not in the installed particle database version.

Units: mass / width in GeV (natural units c = ħ = 1 throughout).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Fallback table — used when `particle` library cannot find the entry.
# Values taken from PDG 2022 Review of Particle Physics.
# ---------------------------------------------------------------------------
_FALLBACK: dict[str, dict] = {
    # name: {mass_gev, charge_e, width_gev, lifetime_s, spin}
    "H":    {"mass_gev": 125.09,     "charge_e": 0,  "width_gev": 4.07e-3,  "lifetime_s": 1.6e-22,  "spin": 0},
    "Z":    {"mass_gev": 91.1876,    "charge_e": 0,  "width_gev": 2.4952,   "lifetime_s": 2.64e-25, "spin": 1},
    "W+":   {"mass_gev": 80.377,     "charge_e": +1, "width_gev": 2.085,    "lifetime_s": 3.16e-25, "spin": 1},
    "W-":   {"mass_gev": 80.377,     "charge_e": -1, "width_gev": 2.085,    "lifetime_s": 3.16e-25, "spin": 1},
    "e-":   {"mass_gev": 0.000511,   "charge_e": -1, "width_gev": 0.0,      "lifetime_s": None,     "spin": 0.5},
    "e+":   {"mass_gev": 0.000511,   "charge_e": +1, "width_gev": 0.0,      "lifetime_s": None,     "spin": 0.5},
    "mu-":  {"mass_gev": 0.10566,    "charge_e": -1, "width_gev": 2.99e-21, "lifetime_s": 2.20e-6,  "spin": 0.5},
    "mu+":  {"mass_gev": 0.10566,    "charge_e": +1, "width_gev": 2.99e-21, "lifetime_s": 2.20e-6,  "spin": 0.5},
    "tau-": {"mass_gev": 1.77686,    "charge_e": -1, "width_gev": 2.27e-12, "lifetime_s": 2.91e-13, "spin": 0.5},
    "tau+": {"mass_gev": 1.77686,    "charge_e": +1, "width_gev": 2.27e-12, "lifetime_s": 2.91e-13, "spin": 0.5},
    "nu_e":  {"mass_gev": 0.0,       "charge_e": 0,  "width_gev": 0.0,      "lifetime_s": None,     "spin": 0.5},
    "nu_mu": {"mass_gev": 0.0,       "charge_e": 0,  "width_gev": 0.0,      "lifetime_s": None,     "spin": 0.5},
    "nu_tau":{"mass_gev": 0.0,       "charge_e": 0,  "width_gev": 0.0,      "lifetime_s": None,     "spin": 0.5},
    "p":    {"mass_gev": 0.93827,    "charge_e": +1, "width_gev": 0.0,      "lifetime_s": None,     "spin": 0.5},
    "pbar": {"mass_gev": 0.93827,    "charge_e": -1, "width_gev": 0.0,      "lifetime_s": None,     "spin": 0.5},
    "n":    {"mass_gev": 0.93957,    "charge_e": 0,  "width_gev": 7.50e-28, "lifetime_s": 879.6,    "spin": 0.5},
    "pi+":  {"mass_gev": 0.13957,    "charge_e": +1, "width_gev": 2.53e-17, "lifetime_s": 2.60e-8,  "spin": 0},
    "pi-":  {"mass_gev": 0.13957,    "charge_e": -1, "width_gev": 2.53e-17, "lifetime_s": 2.60e-8,  "spin": 0},
    "pi0":  {"mass_gev": 0.13498,    "charge_e": 0,  "width_gev": 7.73e-9,  "lifetime_s": 8.52e-17, "spin": 0},
    "gamma":{"mass_gev": 0.0,        "charge_e": 0,  "width_gev": 0.0,      "lifetime_s": None,     "spin": 1},
    "g":    {"mass_gev": 0.0,        "charge_e": 0,  "width_gev": 0.0,      "lifetime_s": None,     "spin": 1},
}

# Particles considered stable in detector context (do not decay inside detector)
STABLE_IN_DETECTOR: frozenset[str] = frozenset([
    "e-", "e+", "mu-", "mu+", "gamma", "p", "pbar", "nu_e", "nu_mu", "nu_tau",
])


@dataclass(frozen=True)
class PDGParticle:
    """Immutable record of PDG properties for one particle species."""
    name: str
    mass_gev: float
    charge_e: float
    width_gev: float                    # total decay width [GeV]
    lifetime_s: Optional[float]         # None = stable
    spin: float
    pdg_id: Optional[int] = None        # Monte Carlo PDG numbering scheme

    @property
    def is_stable(self) -> bool:
        return self.lifetime_s is None or self.width_gev == 0.0

    @property
    def mass(self) -> float:
        """Alias: mass in GeV."""
        return self.mass_gev

    @property
    def charge(self) -> float:
        """Alias: electric charge in units of e."""
        return self.charge_e


class PDGData:
    """
    Lookup service for PDG particle properties.

    Tries the `particle` Scikit-HEP library first; falls back to the
    local _FALLBACK table so the project works offline.

    Example
    -------
    >>> pdg = PDGData()
    >>> h = pdg.get("H")
    >>> h.mass_gev
    125.09
    """

    def __init__(self) -> None:
        self._cache: dict[str, PDGParticle] = {}
        # Try to import the particle library once
        try:
            from particle import Particle  # type: ignore
            self._particle_lib = Particle
        except ImportError:
            self._particle_lib = None

    # ------------------------------------------------------------------
    def get(self, name: str) -> PDGParticle:
        """Return PDGParticle for *name*.  Raises KeyError if not found."""
        if name in self._cache:
            return self._cache[name]
        p = self._lookup(name)
        self._cache[name] = p
        return p

    # ------------------------------------------------------------------
    def _lookup(self, name: str) -> PDGParticle:
        # 1. Try particle library
        if self._particle_lib is not None:
            try:
                return self._from_particle_lib(name)
            except Exception:
                pass
        # 2. Fallback table
        if name in _FALLBACK:
            d = _FALLBACK[name]
            return PDGParticle(
                name=name,
                mass_gev=d["mass_gev"],
                charge_e=d["charge_e"],
                width_gev=d["width_gev"],
                lifetime_s=d["lifetime_s"],
                spin=d["spin"],
            )
        raise KeyError(f"PDGData: particle '{name}' not found in library or fallback table.")

    # ------------------------------------------------------------------
    def _from_particle_lib(self, name: str) -> PDGParticle:
        """Convert a `particle.Particle` record to our PDGParticle."""
        from particle import Particle  # type: ignore
        p = Particle.from_name(name)
        # particle library uses MeV; convert to GeV
        mass_gev = float(p.mass) * 1e-3 if p.mass is not None else 0.0
        width_gev = float(p.width) * 1e-3 if p.width is not None else 0.0
        lifetime_s = float(p.lifetime) if (p.lifetime is not None and p.lifetime != float("inf")) else None
        return PDGParticle(
            name=name,
            mass_gev=mass_gev,
            charge_e=float(p.charge),
            width_gev=width_gev,
            lifetime_s=lifetime_s,
            spin=float(p.spin) if p.spin is not None else 0.0,
            pdg_id=int(p.pdgid),
        )


# Module-level singleton for convenience
_default_pdg = PDGData()


def get_pdg(name: str) -> PDGParticle:
    """Convenience function: get PDGParticle by name from the default PDGData instance."""
    return _default_pdg.get(name)
