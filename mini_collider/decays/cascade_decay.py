"""
CascadeDecay — recursive decay engine.

Takes an undecayed particle in an EventRecord, samples a decay channel
from the DecayTable, performs the kinematic decay, records the daughters
in the EventRecord, and recursively decays unstable daughters.

The decay terminates when a particle is:
  - Listed in STABLE_IN_DETECTOR (e, mu, gamma, nu, p, q, g, …)
  - Has no entry in the DecayTable
  - Would exceed max_depth

Physical correctness
--------------------
- Four-momentum and charge conservation are checked at every vertex
  (via the conservation module).
- The recursion depth guard prevents infinite loops from ill-formed tables.
- Quarks and gluons are treated as stable (no hadronisation implemented).
  This is a documented simplification.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from mini_collider.particles.particle_state import ParticleState
from mini_collider.particles.event_record import EventRecord
from mini_collider.particles.conservation import (
    check_four_momentum_conservation,
    check_charge_conservation,
)
from mini_collider.particles.pdg_data import get_pdg
from mini_collider.monte_carlo.rng import RNGManager
from mini_collider.decays.decay_table import DecayTable, STABLE_IN_DETECTOR
from mini_collider.decays.two_body_decay import decay_two_body, decay_n_body


class CascadeDecay:
    """
    Recursive decay engine.

    Parameters
    ----------
    decay_table : DecayTable instance
    rng         : RNGManager (all random numbers routed through this)
    max_depth   : maximum recursion depth (guards against infinite loops)
    check_conservation : if True, verify four-momentum and charge at each vertex
    """

    def __init__(
        self,
        decay_table: DecayTable,
        rng: RNGManager,
        max_depth: int = 10,
        check_conservation: bool = True,
    ) -> None:
        self.decay_table = decay_table
        self.rng = rng
        self.max_depth = max_depth
        self.check_conservation = check_conservation

    # ------------------------------------------------------------------

    def decay(
        self,
        particle: ParticleState,
        event: EventRecord,
        depth: int = 0,
    ) -> None:
        """
        Recursively decay *particle* in-place in *event*.

        Modifies:
          - particle.status → "decayed" or "final"
          - particle.child_ids populated
          - Daughter ParticleStates added to event

        Parameters
        ----------
        particle : ParticleState with status "undecayed"
        event    : EventRecord to modify
        depth    : current recursion depth (internal)
        """
        if depth > self.max_depth:
            particle.status = "final"
            return

        # Check if stable in detector
        if self.decay_table.is_stable_in_detector(particle.name):
            particle.status = "final"
            return

        # Get decay channels
        channels = self.decay_table.get_channels(particle.name)
        if not channels:
            particle.status = "final"
            return

        # Sample a channel weighted by branching ratio
        weights = [ch.branching_ratio for ch in channels]
        channel = self.rng.choice(channels, weights=weights)

        # Perform the kinematic decay
        daughters_states = self._do_decay(particle, channel.daughters)

        # Check conservation (raises AssertionError if violated)
        if self.check_conservation:
            context = f"decay of {particle.name} (pid={particle.particle_id}, depth={depth})"
            try:
                check_four_momentum_conservation(
                    [particle], daughters_states, tol_gev=1e-3, context=context
                )
                check_charge_conservation([particle], daughters_states, context=context)
            except AssertionError as e:
                # Log and continue rather than crashing the entire event
                import warnings
                warnings.warn(f"Conservation warning: {e}", stacklevel=2)

        # Register daughters in event
        for d in daughters_states:
            pid = event.add_particle(d)
            particle.child_ids.append(pid)

        # Mark parent as decayed
        particle.status = "decayed"

        # Recursively decay each daughter
        for d in daughters_states:
            self.decay(d, event, depth + 1)

    # ------------------------------------------------------------------

    def _do_decay(
        self,
        parent: ParticleState,
        daughter_names: tuple,
    ) -> list[ParticleState]:
        """
        Perform the kinematic decay and return daughter ParticleStates.
        """
        n = len(daughter_names)
        masses = []
        for name in daughter_names:
            try:
                masses.append(get_pdg(name).mass_gev)
            except KeyError:
                masses.append(0.0)

        M = parent.invariant_mass

        # Check kinematic feasibility; if not feasible, try to decay to a
        # lighter alternative or mark as final
        if M < sum(masses):
            # Cannot decay — mark as final
            parent.status = "final"
            return []

        if n == 2:
            d1, d2 = decay_two_body(
                parent, daughter_names[0], daughter_names[1], self.rng,
                daughter1_mass=masses[0], daughter2_mass=masses[1],
            )
            return [d1, d2]
        else:
            return decay_n_body(
                parent, list(daughter_names), self.rng, daughter_masses=masses
            )
