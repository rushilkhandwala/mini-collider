"""
Collision kinematics — parton-level model for proton-proton collisions.

Physical model
--------------
A real high-energy proton-proton collision at the LHC proceeds via hard
scattering between individual partons (quarks and gluons).  The probability
of a parton carrying momentum fraction x of the proton is described by
Parton Distribution Functions (PDFs).

APPROXIMATION: We use a simplified toy PDF rather than CTEQ/NNPDF tables.
The functional forms are chosen to qualitatively reproduce the known shapes:
  - Gluon: g(x) ∝ (1-x)^5 / x           (divergent at small x)
  - Quark: q(x) ∝ (1-x)^3 * (1 + 3x)   (valence peak ~0.2, sea at small x)

These are NOT quantitatively accurate.  Their sole purpose is to produce a
physically reasonable √ŝ distribution — peaked well below √s — so that the
kinematics of the hard process are self-consistent.

Documented explicitly: these toy PDFs differ from real PDFs in:
  - No DGLAP evolution (no Q² dependence)
  - No sea quark/gluon distinction
  - Normalisation not constrained by sum rules
  - Flavour mixing not implemented

Momentum fractions x ∈ (0, 1), with the additional constraint x₁+x₂ ≤ 1
(otherwise √ŝ > √s, which violates energy conservation).

Units
-----
All energies in GeV (natural units c=ħ=1).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple


# ---------------------------------------------------------------------------
# Toy PDF shapes
# ---------------------------------------------------------------------------

def _gluon_pdf_shape(x: float) -> float:
    """
    Toy gluon PDF (unnormalised): g(x) ∝ (1-x)^5 / x

    Approximation: qualitative shape only; NOT a real PDF.
    Diverges at x→0 (regularised by rejection sampling lower bound x_min).
    """
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return (1.0 - x)**5 / x


def _quark_pdf_shape(x: float) -> float:
    """
    Toy quark PDF (unnormalised): q(x) ∝ (1-x)^3 * (1 + 3*x)

    Approximation: roughly mimics the valence quark distribution with
    a peak around x ~ 0.15–0.3.
    """
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return (1.0 - x)**3 * (1.0 + 3.0 * x)


# Maximum values for acceptance-rejection (pre-computed on grid)
_X_MIN = 0.001    # lower x cutoff (avoids PDF divergence at x→0)
_X_MAX = 0.999

def _compute_pdf_max(pdf_fn, x_min=_X_MIN, n_points=10000) -> float:
    xs = np.linspace(x_min, _X_MAX, n_points)
    return max(float(pdf_fn(x)) for x in xs)

_GLUON_MAX  = _compute_pdf_max(_gluon_pdf_shape)
_QUARK_MAX  = _compute_pdf_max(_quark_pdf_shape)


def sample_parton_x(
    flavour: str,
    rng: np.random.Generator,
    x_min: float = _X_MIN,
) -> float:
    """
    Sample a parton momentum fraction x using acceptance-rejection.

    Parameters
    ----------
    flavour : "g" (gluon) or "q" (quark/antiquark)
    rng     : seeded numpy Generator
    x_min   : lower cutoff for x (avoids PDF singularity)

    Returns
    -------
    x ∈ [x_min, 1)

    Physics note
    ------------
    Acceptance-rejection: draw x ~ Uniform(x_min, 1), accept with
    probability p(x) / p_max.  Produces samples distributed as p(x).
    """
    if flavour == "g":
        pdf_fn = _gluon_pdf_shape
        pdf_max = _GLUON_MAX
    else:
        pdf_fn = _quark_pdf_shape
        pdf_max = _QUARK_MAX

    while True:
        x = rng.uniform(x_min, _X_MAX)
        u = rng.uniform(0.0, pdf_max)
        if u <= pdf_fn(x):
            return float(x)


# ---------------------------------------------------------------------------
# Kinematic computations
# ---------------------------------------------------------------------------

def compute_cms_energy(beam_energy_gev: float) -> float:
    """√s = 2 * E_beam for a symmetric head-on collider [GeV]."""
    return 2.0 * beam_energy_gev


def compute_partonic_cms(x1: float, x2: float, s: float) -> float:
    """
    Partonic CM energy √ŝ = √(x₁ x₂ s) [GeV].

    Physical constraint: must satisfy √ŝ ≤ √s  →  x₁ x₂ ≤ 1.
    """
    return float(np.sqrt(x1 * x2 * s))


def lorentz_boost_z(
    p4: np.ndarray,
    beta_z: float,
) -> np.ndarray:
    """
    Apply a Lorentz boost along the z-axis.

    Parameters
    ----------
    p4     : four-momentum [E, px, py, pz]
    beta_z : boost velocity β_z (v_z / c)  — positive means boost in +z

    Returns
    -------
    Boosted four-momentum [E', px', py', pz']

    Physics
    -------
    For a boost with β along z:
        E'  = γ (E  - β pz)
        pz' = γ (pz - β E )
        px' = px,  py' = py
    where γ = 1/√(1-β²).
    """
    beta_z = float(beta_z)
    if abs(beta_z) >= 1.0:
        raise ValueError(f"Invalid boost: |β_z| = {abs(beta_z):.4f} ≥ 1")
    gamma = 1.0 / np.sqrt(1.0 - beta_z**2)
    E   = p4[0]
    pz  = p4[3]
    E_new  = gamma * (E  - beta_z * pz)
    pz_new = gamma * (pz - beta_z * E )
    return np.array([E_new, p4[1], p4[2], pz_new])
