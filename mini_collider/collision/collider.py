"""
CollisionVertex and Collider — drives the parton-level collision model.

The Collider samples one collision event:
1. Pick two partons from the incoming protons (one from each beam).
2. Sample momentum fractions x₁, x₂ from toy PDFs.
3. Verify √ŝ < √s (energy conservation check).
4. Return a CollisionVertex with all kinematic information.

The CollisionVertex is consumed downstream by the ProcessRegistry to select
and execute the hard scattering process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from mini_collider.collision.kinematics import (
    sample_parton_x,
    compute_cms_energy,
    compute_partonic_cms,
)


@dataclass
class CollisionVertex:
    """
    Kinematic description of one parton-level collision.

    Attributes
    ----------
    event_id      : event number
    parton1       : flavour of parton from beam 1 ("g" or "q")
    parton2       : flavour of parton from beam 2 ("g" or "q")
    x1            : momentum fraction carried by parton 1
    x2            : momentum fraction carried by parton 2
    sqrt_s_hat    : partonic CM energy [GeV]
    sqrt_s        : full proton-proton CM energy [GeV]
    beta_z_cm     : boost of partonic CM frame along z (for boosting products to lab)
    """
    event_id:   int
    parton1:    str
    parton2:    str
    x1:         float
    x2:         float
    sqrt_s_hat: float
    sqrt_s:     float
    beta_z_cm:  float

    @property
    def process_label(self) -> str:
        return f"{self.parton1}{self.parton2}"

    def __repr__(self) -> str:
        return (f"CollisionVertex(id={self.event_id}, "
                f"{self.parton1}{self.parton2}, "
                f"√ŝ={self.sqrt_s_hat:.1f} GeV, "
                f"x1={self.x1:.4f}, x2={self.x2:.4f})")


class Collider:
    """
    Drives the parton-level collision model.

    For each event:
      1. Sample parton flavours (gg, qq, gq, qg)  — weighted by flavour weights.
      2. Sample x₁, x₂ from appropriate PDFs.
      3. Enforce √ŝ ≤ √s and x₁x₂ ≤ 1.
      4. Compute β_z of the partonic CM frame in the lab.

    Parameters
    ----------
    sqrt_s_gev    : proton-proton CM energy [GeV]
    gluon_fraction: fraction of collisions initiated by gg (default 0.6)
                    The remainder are qq̄.  This is a rough approximation of
                    the dominant LHC parton combinations at high √ŝ.
    """

    def __init__(
        self,
        sqrt_s_gev: float = 13000.0,
        gluon_fraction: float = 0.6,
    ) -> None:
        self.sqrt_s        = float(sqrt_s_gev)
        self.gluon_fraction = float(gluon_fraction)

    # ------------------------------------------------------------------

    def collide(self, event_id: int, rng: np.random.Generator) -> CollisionVertex:
        """
        Sample one collision event.

        Parameters
        ----------
        event_id : integer label for this event
        rng      : seeded numpy Generator

        Returns
        -------
        CollisionVertex
        """
        s = self.sqrt_s**2

        # Sample parton flavours
        if rng.random() < self.gluon_fraction:
            parton1, parton2 = "g", "g"
        else:
            parton1, parton2 = "q", "q"

        # Sample x values; retry if energy-conservation violated
        max_tries = 1000
        for _ in range(max_tries):
            x1 = sample_parton_x(parton1, rng)
            x2 = sample_parton_x(parton2, rng)
            if x1 * x2 <= 1.0:          # √ŝ ≤ √s: energy conservation
                break
        else:
            # Fallback: use safe small values
            x1, x2 = 0.01, 0.01

        sqrt_s_hat = compute_partonic_cms(x1, x2, s)

        # β_z of partonic CM frame in lab: β_z = (x1 - x2) / (x1 + x2)
        # Physical: the CM frame is boosted along z if x1 ≠ x2.
        beta_z_cm = (x1 - x2) / (x1 + x2) if (x1 + x2) > 0 else 0.0

        return CollisionVertex(
            event_id=event_id,
            parton1=parton1,
            parton2=parton2,
            x1=x1,
            x2=x2,
            sqrt_s_hat=sqrt_s_hat,
            sqrt_s=self.sqrt_s,
            beta_z_cm=beta_z_cm,
        )
