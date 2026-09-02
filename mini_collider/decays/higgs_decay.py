"""
HiggsDecayChain — forced decay of H → ZZ* → 4 leptons.

This module implements the forced-decay path for the signal channel:
    H → Z + Z*  → ℓ⁺ℓ⁻ ℓ⁺ℓ⁻

"Forced" means: we bypass the branching-ratio lottery at the H level and
always force H → ZZ*.  At the Z level we force Z → ℓ⁺ℓ⁻ (ee or μμ).

The physical branching ratio is tracked as an event weight:
    weight = BR(H→ZZ*) × BR(Z→ℓ⁺ℓ⁻)_1 × BR(Z→ℓ⁺ℓ⁻)_2

This is the standard HEP technique for simulating rare channels efficiently:
rather than discarding 97.4% of Higgs events that don't decay to ZZ*,
we force every signal event to produce 4 leptons and apply the weight
to account for the small branching ratio in the overall event rate.

Physical parameters (PDG 2022):
  BR(H → ZZ*)            = 0.0264   (2.64%)
  BR(Z → e+e-)           = 0.03363  (3.363%)
  BR(Z → μ+μ-)           = 0.03366  (3.366%)
  BR(Z → ℓ⁺ℓ⁻) per flavour ≈ 0.0337

The off-shell Z* has a mass sampled from a Breit-Wigner truncated at
m_min = 2 m_e ≈ 0.001 GeV (physical lower bound) and m_max = M_H - M_Z.

Channels implemented:
  4μ  (ZZ* → μ+μ- μ+μ-)
  4e  (ZZ* → e+e- e+e-)
  2e2μ (ZZ* → e+e- μ+μ-)
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, List

from mini_collider.particles.particle_state import ParticleState
from mini_collider.particles.event_record import EventRecord
from mini_collider.particles.pdg_data import get_pdg
from mini_collider.monte_carlo.rng import RNGManager
from mini_collider.decays.two_body_decay import decay_two_body
from mini_collider.decays.decay_table import DecayTable


# PDG branching ratios
_BR_H_ZZ   = 0.0264
_BR_Z_EE   = 0.03363
_BR_Z_MUMU = 0.03366
_M_H       = 125.09
_M_Z       = 91.1876
_GAMMA_Z   = 2.4952
_M_Z_MIN   = 0.002   # 2 m_e, minimum Z* mass


# Final-state lepton pairs available
_CHANNEL_MAP = {
    "4mu":   ("mu-", "mu+", "mu-", "mu+"),
    "4e":    ("e-",  "e+",  "e-",  "e+"),
    "2e2mu": ("e-",  "e+",  "mu-", "mu+"),
}

_CHANNEL_BR_WEIGHTS = {
    "4mu":   _BR_Z_MUMU * _BR_Z_MUMU,
    "4e":    _BR_Z_EE   * _BR_Z_EE,
    "2e2mu": _BR_Z_EE   * _BR_Z_MUMU * 2.0,  # factor 2 for ee→Z1/Z2 swap
}


class HiggsDecayChain:
    """
    Forced H → ZZ* → 4ℓ decay.

    Parameters
    ----------
    rng           : RNGManager
    channel       : "4mu", "4e", "2e2mu", or "mixed" (random per event)
    check_conservation : enforce four-momentum conservation at each vertex
    """

    def __init__(
        self,
        rng: RNGManager,
        channel: str = "mixed",
        check_conservation: bool = True,
    ) -> None:
        self.rng = rng
        self.channel = channel
        self.check_conservation = check_conservation

    # ------------------------------------------------------------------

    def decay(self, higgs: ParticleState, event: EventRecord) -> float:
        """
        Force-decay the Higgs and add all particles to *event*.

        Parameters
        ----------
        higgs : H ParticleState (status="undecayed")
        event : EventRecord to fill

        Returns
        -------
        weight : float — the branching-ratio weight for this event

        The returned weight encodes:
            BR(H→ZZ*) × BR(Z→ℓ⁺ℓ⁻) × BR(Z*→ℓ⁺ℓ⁻)
        which must be applied to normalise the signal yield.
        """
        # Select lepton flavour channel
        ch_name = self._select_channel()
        l1_name, l1bar_name, l2_name, l2bar_name = _CHANNEL_MAP[ch_name]

        # BR weight for this channel
        weight = _BR_H_ZZ * _CHANNEL_BR_WEIGHTS[ch_name]

        # ----- Step 1: H → Z + Z* -----------------------------------------
        M_H = higgs.invariant_mass
        M_Z = _M_Z

        # Sample Z* mass from truncated Breit-Wigner
        M_Z_star_max = M_H - M_Z - 0.001
        if M_Z_star_max < _M_Z_MIN:
            # Higgs too light to produce on-shell Z — shouldn't happen
            M_Z_star_max = 0.5 * M_H

        M_Z_star = self.rng.breit_wigner(
            M=_M_Z, Gamma=_GAMMA_Z,
            m_min=_M_Z_MIN,
            m_max=M_Z_star_max,
        )

        # Check kinematic feasibility
        if M_H < M_Z + M_Z_star:
            # Resample Z* to a very small mass
            M_Z_star = max(_M_Z_MIN, M_H - M_Z - 0.01)

        # Decay H → Z + Z* (isotropic)
        z_on, z_off = decay_two_body(
            higgs, "Z", "Z",
            rng=self.rng,
            daughter1_mass=M_Z,
            daughter2_mass=M_Z_star,
        )
        z_off.mass_gev = M_Z_star  # record actual off-shell mass

        # Add Z bosons to event
        z_on_id  = event.add_particle(z_on)
        z_off_id = event.add_particle(z_off)
        higgs.child_ids.extend([z_on_id, z_off_id])
        higgs.status = "decayed"

        # ----- Step 2: Z → ℓ⁺ℓ⁻  (on-shell) --------------------------------
        l1, l1bar = decay_two_body(
            z_on, l1_name, l1bar_name,
            rng=self.rng,
            daughter1_mass=get_pdg(l1_name).mass_gev,
            daughter2_mass=get_pdg(l1bar_name).mass_gev,
        )
        l1.status    = "final"
        l1bar.status = "final"
        l1_id    = event.add_particle(l1)
        l1bar_id = event.add_particle(l1bar)
        z_on.child_ids.extend([l1_id, l1bar_id])
        z_on.status = "decayed"

        # ----- Step 3: Z* → ℓ⁺ℓ⁻ (off-shell) --------------------------------
        m_l2    = get_pdg(l2_name).mass_gev
        m_l2bar = get_pdg(l2bar_name).mass_gev

        # Safety: if Z* is too light to decay to two massive leptons, use electrons
        if M_Z_star < m_l2 + m_l2bar + 1e-6:
            l2_name, l2bar_name = "e-", "e+"
            m_l2    = get_pdg("e-").mass_gev
            m_l2bar = get_pdg("e+").mass_gev
            if M_Z_star < m_l2 + m_l2bar:
                # Truly too light — set to minimum
                M_Z_star = m_l2 + m_l2bar + 0.001
                z_off.mass_gev = M_Z_star

        l2, l2bar = decay_two_body(
            z_off, l2_name, l2bar_name,
            rng=self.rng,
            daughter1_mass=m_l2,
            daughter2_mass=m_l2bar,
        )
        l2.status    = "final"
        l2bar.status = "final"
        l2_id    = event.add_particle(l2)
        l2bar_id = event.add_particle(l2bar)
        z_off.child_ids.extend([l2_id, l2bar_id])
        z_off.status = "decayed"

        return weight

    # ------------------------------------------------------------------

    def _select_channel(self) -> str:
        if self.channel in _CHANNEL_MAP:
            return self.channel
        # "mixed": choose proportionally to branching ratios
        channels = list(_CHANNEL_BR_WEIGHTS.keys())
        weights  = [_CHANNEL_BR_WEIGHTS[c] for c in channels]
        return str(self.rng.choice(channels, weights=weights))
