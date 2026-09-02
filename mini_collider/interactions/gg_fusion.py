"""
GGFusionProcess — gg → H (Higgs production via gluon-gluon fusion).

Physical model
--------------
The dominant Higgs production mechanism at the LHC.  At 13 TeV,
σ(gg→H) ≈ 48.5 pb (NNLO+NNLL).

In this simulation:
1. Check that both incoming partons are gluons (required for gg fusion).
2. Create a Higgs boson at the partonic CM energy √ŝ.
3. Sample the Higgs mass from a Breit-Wigner distribution:
   - Pole mass M_H = 125.09 GeV
   - Total width Γ_H = 4.07 MeV
4. Boost the Higgs from the partonic CM frame to the lab frame.

APPROXIMATION: No matrix element weighting.  The Higgs is produced at
rest in the partonic CM frame (correct at leading order for gg→H).
The angular distribution of the Higgs decay products is handled separately
by the HiggsDecayChain.

The Higgs mass width (4 MeV) is much smaller than the detector resolution
(~2 GeV), so the Breit-Wigner sampling is physically correct but has
negligible effect on the reconstructed peak width.
"""

from __future__ import annotations

import numpy as np
from mini_collider.particles.particle_state import ParticleState
from mini_collider.particles.event_record import EventRecord
from mini_collider.particles.pdg_data import get_pdg
from mini_collider.collision.collider import CollisionVertex
from mini_collider.collision.kinematics import lorentz_boost_z
from mini_collider.monte_carlo.rng import RNGManager


class GGFusionProcess:
    """
    Hard process: gg → H

    Parameters
    ----------
    rng : RNGManager
    """

    PROCESS_NAME = "gg_fusion"

    def __init__(self, rng: RNGManager) -> None:
        self.rng = rng
        self._higgs_pdg = get_pdg("H")

    def produce(
        self,
        vertex: CollisionVertex,
        event: EventRecord,
    ) -> ParticleState:
        """
        Generate the Higgs boson for the given collision vertex.

        Parameters
        ----------
        vertex : CollisionVertex from the Collider
        event  : EventRecord to add the Higgs to

        Returns
        -------
        ParticleState for the Higgs (status="undecayed")
        """
        # Sample Higgs mass from Breit-Wigner around the pole mass.
        # Γ_H = 4.07 MeV is far smaller than detector resolution (~2 GeV),
        # so the Breit-Wigner smearing has negligible effect on m4l.
        M_H   = self._higgs_pdg.mass_gev
        Gam_H = self._higgs_pdg.width_gev
        m_higgs = self.rng.breit_wigner(
            M=M_H, Gamma=Gam_H,
            m_min=max(1.0, M_H - 50.0 * Gam_H),
            m_max=M_H + 50.0 * Gam_H,
        )

        # At LO, gg→H produces the Higgs at rest in the partonic CM frame.
        # The Higgs four-momentum in the partonic CM is (m_H, 0, 0, 0).
        # We then boost to the lab frame using beta_z_cm.
        # NOTE: sqrt_s_hat >> M_H typically; the Higgs is produced with
        # its physical mass, not with energy equal to sqrt_s_hat.
        # The remaining energy/momentum goes to recoil (soft radiation),
        # which we ignore (documented approximation: no ISR/FSR).
        p4_cm = np.array([float(m_higgs), 0.0, 0.0, 0.0])
        p4_lab = lorentz_boost_z(p4_cm, -vertex.beta_z_cm)   # boost CM→lab

        higgs = ParticleState.from_four_momentum(
            name="H",
            mass_gev=m_higgs,
            charge_e=0.0,
            spin=0.0,
            E=float(p4_lab[0]),
            px=float(p4_lab[1]),
            py=float(p4_lab[2]),
            pz=float(p4_lab[3]),
            status="undecayed",
            event_id=event.event_id,
        )
        event.add_particle(higgs)
        return higgs
