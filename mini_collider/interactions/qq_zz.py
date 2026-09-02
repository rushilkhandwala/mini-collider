"""
QQtoZZProcess — qq̄ → ZZ (Z-pair production background).

Physical model
--------------
At the LHC the main irreducible background to H→ZZ*→4ℓ is qq̄→ZZ* production.
One Z is produced on-shell (m ≈ 91.2 GeV), the other is off-shell (Z*) with
mass sampled from a Breit-Wigner distribution truncated below M_Z.

This process produces the same final state as the Higgs signal (4 leptons)
but with a broad m₄ℓ distribution, not peaking at 125 GeV.

APPROXIMATION:
- No parton shower or initial-state radiation.
- No matrix-element weighting for the ZZ production angle.
- The ZZ pair is produced back-to-back in the partonic CM frame.
- Off-shell Z* mass is sampled from a Breit-Wigner independent of the ZZ
  system kinematics (in reality there are correlations with m₄ℓ).

These approximations are sufficient to produce a realistic smooth background
distribution that can be distinguished from the Higgs signal.
"""

from __future__ import annotations

import numpy as np
from mini_collider.particles.particle_state import ParticleState
from mini_collider.particles.event_record import EventRecord
from mini_collider.particles.pdg_data import get_pdg
from mini_collider.collision.collider import CollisionVertex
from mini_collider.collision.kinematics import lorentz_boost_z
from mini_collider.monte_carlo.rng import RNGManager
from mini_collider.monte_carlo.phase_space import sample_two_body_isotropic
from mini_collider.decays.two_body_decay import _boost_p4_to_lab


_M_Z    = 91.1876
_GAM_Z  = 2.4952
_M_Z_MIN = 0.002   # 2 m_e


class QQtoZZProcess:
    """
    Hard process: qq̄ → ZZ* (one on-shell Z + one off-shell Z*)

    Parameters
    ----------
    rng : RNGManager
    """

    PROCESS_NAME = "qq_zz"

    def __init__(self, rng: RNGManager) -> None:
        self.rng = rng

    def produce(
        self,
        vertex: CollisionVertex,
        event: EventRecord,
    ) -> list[ParticleState]:
        """
        Generate the ZZ* pair for the given collision vertex.

        Returns
        -------
        list of [Z_onshell, Z_offshell] ParticleState objects (status="undecayed")
        """
        sqrt_s_hat = vertex.sqrt_s_hat
        M_Z = _M_Z

        # Need at least M_Z + 2*m_e to produce ZZ* -> 4l
        if sqrt_s_hat < M_Z + 2 * 0.000511 + 0.01:
            return []

        # Sample Z* mass from Breit-Wigner truncated well below threshold
        # Maximum Z* mass: sqrt_s_hat - M_Z (kinematic limit) with small buffer
        M_Z_star_max = sqrt_s_hat - M_Z - 0.5   # 500 MeV buffer
        if M_Z_star_max < _M_Z_MIN + 0.001:
            # Not enough energy for on-shell Z + any off-shell Z*
            # Fall back to minimum off-shell Z*
            M_Z_star_max = max(_M_Z_MIN + 0.01, sqrt_s_hat * 0.3)

        M_Z_star = self.rng.breit_wigner(
            M=min(_M_Z, M_Z_star_max * 0.9),  # keep BW peak within range
            Gamma=_GAM_Z,
            m_min=_M_Z_MIN,
            m_max=M_Z_star_max,
        )

        # Hard kinematic check: enforce sqrt_s_hat >= M_Z + M_Z_star
        if sqrt_s_hat < M_Z + M_Z_star + 1e-6:
            M_Z_star = max(_M_Z_MIN, sqrt_s_hat - M_Z - 0.1)
        # Final guard
        if sqrt_s_hat < M_Z + M_Z_star + 1e-6:
            return []

        # Produce Z + Z* back-to-back in partonic CM frame (isotropic)
        p4_z1_cm, p4_z2_cm = sample_two_body_isotropic(
            M=sqrt_s_hat, m1=M_Z, m2=M_Z_star, rng=self.rng
        )

        # Boost from partonic CM to lab
        parent_p4_lab = np.array([sqrt_s_hat, 0.0, 0.0, 0.0])
        parent_p4_lab = lorentz_boost_z(parent_p4_lab, -vertex.beta_z_cm)

        p4_z1_lab = _boost_p4_to_lab(p4_z1_cm, parent_p4_lab)
        p4_z2_lab = _boost_p4_to_lab(p4_z2_cm, parent_p4_lab)

        z_on = ParticleState.from_four_momentum(
            name="Z", mass_gev=M_Z, charge_e=0.0, spin=1.0,
            E=float(p4_z1_lab[0]), px=float(p4_z1_lab[1]),
            py=float(p4_z1_lab[2]), pz=float(p4_z1_lab[3]),
            status="undecayed", event_id=event.event_id,
        )
        z_off = ParticleState.from_four_momentum(
            name="Z", mass_gev=M_Z_star, charge_e=0.0, spin=1.0,
            E=float(p4_z2_lab[0]), px=float(p4_z2_lab[1]),
            py=float(p4_z2_lab[2]), pz=float(p4_z2_lab[3]),
            status="undecayed", event_id=event.event_id,
        )

        event.add_particle(z_on)
        event.add_particle(z_off)
        return [z_on, z_off]
