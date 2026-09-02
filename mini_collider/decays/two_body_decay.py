"""
Two-body decay kinematics.

Performs a relativistic 2-body decay:
1. Compute daughter momenta in the parent rest frame (Källén function).
2. Sample isotropic angular distribution.
3. Lorentz-boost daughters to the lab frame.

Returns two ParticleState objects that are children of the given parent.

Physical validation
-------------------
The following must hold after every decay:
  - Four-momentum conservation: p_parent = p_1 + p_2
  - Charge conservation: Q_parent = Q_1 + Q_2
  - Invariant mass of daughters: m(p_1 + p_2) ≈ M_parent
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

from mini_collider.particles.particle_state import ParticleState
from mini_collider.particles.pdg_data import get_pdg
from mini_collider.monte_carlo.rng import RNGManager
from mini_collider.monte_carlo.phase_space import sample_two_body_isotropic
from mini_collider.collision.kinematics import lorentz_boost_z


def _boost_p4_to_lab(p4_rest: np.ndarray, parent_p4: np.ndarray) -> np.ndarray:
    """
    Boost a four-vector from the parent rest frame to the lab frame.

    The parent rest frame is related to the lab by a boost with
    β = p_parent / E_parent.

    For a general boost (not just along z):
    Uses the full 4×4 Lorentz boost matrix.

    Parameters
    ----------
    p4_rest   : four-momentum in parent rest frame [E, px, py, pz]
    parent_p4 : parent four-momentum in lab frame [E, px, py, pz]

    Returns
    -------
    four-momentum in lab frame [E, px, py, pz]
    """
    E_parent = parent_p4[0]
    p3_parent = parent_p4[1:]
    M_parent = float(np.sqrt(max(0.0, E_parent**2 - np.dot(p3_parent, p3_parent))))

    if M_parent < 1e-10:
        # Massless parent — cannot define rest frame; return as-is
        return p4_rest.copy()

    # β = p_parent / E_parent
    beta = p3_parent / E_parent
    beta_mag = float(np.linalg.norm(beta))

    if beta_mag < 1e-12:
        # Parent at rest — no boost needed
        return p4_rest.copy()

    if beta_mag >= 1.0:
        beta *= 0.9999 / beta_mag   # protect against superluminal (numerical)
        beta_mag = 0.9999

    gamma = 1.0 / np.sqrt(1.0 - beta_mag**2)
    beta_hat = beta / beta_mag   # unit vector along boost direction

    # General Lorentz boost:
    # E'  = γ(E + β·p)
    # p'  = p + β_hat[(γ-1)(β_hat·p) + γβE]
    E_rest = p4_rest[0]
    p3_rest = p4_rest[1:]

    bp = float(np.dot(beta, p3_rest))          # β · p (component along β)
    E_lab  = gamma * (E_rest + bp)
    p3_lab = p3_rest + beta_hat * ((gamma - 1.0) * float(np.dot(beta_hat, p3_rest)) + gamma * beta_mag * E_rest)

    return np.array([E_lab, p3_lab[0], p3_lab[1], p3_lab[2]])


def decay_two_body(
    parent: ParticleState,
    daughter1_name: str,
    daughter2_name: str,
    rng: RNGManager,
    daughter1_mass: float = None,
    daughter2_mass: float = None,
) -> Tuple[ParticleState, ParticleState]:
    """
    Perform an isotropic 2-body decay: parent → daughter1 + daughter2.

    Parameters
    ----------
    parent          : decaying ParticleState
    daughter1_name  : PDG name of daughter 1 (e.g. "e-")
    daughter2_name  : PDG name of daughter 2 (e.g. "e+")
    rng             : RNGManager instance
    daughter1_mass  : override mass [GeV] (used for off-shell propagators)
    daughter2_mass  : override mass [GeV]

    Returns
    -------
    (daughter1, daughter2) : two ParticleState objects in lab frame

    Raises
    ------
    ValueError if decay is kinematically forbidden
    """
    # Get masses
    if daughter1_mass is None:
        try:
            d1_pdg = get_pdg(daughter1_name)
            daughter1_mass = d1_pdg.mass_gev
            d1_charge = d1_pdg.charge_e
            d1_spin   = d1_pdg.spin
        except KeyError:
            daughter1_mass = 0.0
            d1_charge = 0.0
            d1_spin   = 0.0
    else:
        try:
            d1_pdg = get_pdg(daughter1_name)
            d1_charge = d1_pdg.charge_e
            d1_spin   = d1_pdg.spin
        except KeyError:
            d1_charge = 0.0
            d1_spin   = 0.0

    if daughter2_mass is None:
        try:
            d2_pdg = get_pdg(daughter2_name)
            daughter2_mass = d2_pdg.mass_gev
            d2_charge = d2_pdg.charge_e
            d2_spin   = d2_pdg.spin
        except KeyError:
            daughter2_mass = 0.0
            d2_charge = 0.0
            d2_spin   = 0.0
    else:
        try:
            d2_pdg = get_pdg(daughter2_name)
            d2_charge = d2_pdg.charge_e
            d2_spin   = d2_pdg.spin
        except KeyError:
            d2_charge = 0.0
            d2_spin   = 0.0

    M = parent.invariant_mass
    if M < daughter1_mass + daughter2_mass:
        raise ValueError(
            f"Kinematically forbidden: {parent.name} → {daughter1_name} + {daughter2_name}: "
            f"M={M:.4f} < {daughter1_mass:.4f} + {daughter2_mass:.4f} GeV"
        )

    # Sample decay in rest frame
    p4_1_rest, p4_2_rest = sample_two_body_isotropic(M, daughter1_mass, daughter2_mass, rng)

    # Boost to lab frame
    parent_p4 = parent.p4_array
    p4_1_lab = _boost_p4_to_lab(p4_1_rest, parent_p4)
    p4_2_lab = _boost_p4_to_lab(p4_2_rest, parent_p4)

    # Build daughter ParticleStates
    d1 = ParticleState.from_four_momentum(
        name=daughter1_name,
        mass_gev=daughter1_mass,
        charge_e=d1_charge,
        spin=d1_spin,
        E=float(p4_1_lab[0]),
        px=float(p4_1_lab[1]),
        py=float(p4_1_lab[2]),
        pz=float(p4_1_lab[3]),
        position=parent.position.copy(),
        status="undecayed",
        event_id=parent.event_id,
        parent_id=parent.particle_id,
    )

    d2 = ParticleState.from_four_momentum(
        name=daughter2_name,
        mass_gev=daughter2_mass,
        charge_e=d2_charge,
        spin=d2_spin,
        E=float(p4_2_lab[0]),
        px=float(p4_2_lab[1]),
        py=float(p4_2_lab[2]),
        pz=float(p4_2_lab[3]),
        position=parent.position.copy(),
        status="undecayed",
        event_id=parent.event_id,
        parent_id=parent.particle_id,
    )

    return d1, d2


def decay_n_body(
    parent: ParticleState,
    daughter_names: list[str],
    rng: RNGManager,
    daughter_masses: list[float] = None,
) -> list[ParticleState]:
    """
    Perform an isotropic N-body decay using the RAMBO sampler.

    Parameters
    ----------
    parent          : decaying ParticleState
    daughter_names  : list of daughter PDG names
    rng             : RNGManager
    daughter_masses : optional list of mass overrides [GeV]

    Returns
    -------
    list of daughter ParticleState objects in lab frame
    """
    from mini_collider.monte_carlo.phase_space import sample_n_body_rambo

    if daughter_masses is None:
        daughter_masses = []
        for name in daughter_names:
            try:
                daughter_masses.append(get_pdg(name).mass_gev)
            except KeyError:
                daughter_masses.append(0.0)

    M = parent.invariant_mass
    p4_list_rest = sample_n_body_rambo(M, daughter_masses, rng)

    daughters = []
    for name, mass, p4_rest in zip(daughter_names, daughter_masses, p4_list_rest):
        p4_lab = _boost_p4_to_lab(p4_rest, parent.p4_array)
        try:
            pdg = get_pdg(name)
            charge = pdg.charge_e
            spin   = pdg.spin
        except KeyError:
            charge = 0.0
            spin   = 0.0

        d = ParticleState.from_four_momentum(
            name=name,
            mass_gev=float(mass),
            charge_e=charge,
            spin=spin,
            E=float(p4_lab[0]),
            px=float(p4_lab[1]),
            py=float(p4_lab[2]),
            pz=float(p4_lab[3]),
            position=parent.position.copy(),
            status="undecayed",
            event_id=parent.event_id,
            parent_id=parent.particle_id,
        )
        daughters.append(d)
    return daughters
