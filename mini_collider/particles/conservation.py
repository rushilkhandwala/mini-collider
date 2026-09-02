"""
Conservation-law checkers.

These functions verify energy, momentum, and charge conservation at decay
vertices and event boundaries.  They raise AssertionError (with a descriptive
message) when a violation exceeds the specified tolerance, so the simulation
"fails loudly" rather than silently propagating errors.

Usage
-----
    from mini_collider.particles.conservation import (
        check_four_momentum_conservation,
        check_charge_conservation,
    )
    check_four_momentum_conservation([parent], daughters, tol_gev=1e-6)
    check_charge_conservation([parent], daughters)
"""

from __future__ import annotations

from typing import Sequence
import numpy as np

from mini_collider.particles.particle_state import ParticleState


def _total_p4(particles: Sequence[ParticleState]) -> np.ndarray:
    """Sum of four-momenta [E, px, py, pz] in GeV."""
    return sum((p.p4_array for p in particles), np.zeros(4))


def check_four_momentum_conservation(
    initial: Sequence[ParticleState],
    final: Sequence[ParticleState],
    tol_gev: float = 1e-4,
    context: str = "",
) -> None:
    """
    Assert that the total four-momentum of *final* equals that of *initial*
    to within *tol_gev* GeV in each component.

    Parameters
    ----------
    initial   : list of incoming ParticleState objects
    final     : list of outgoing ParticleState objects
    tol_gev   : per-component tolerance in GeV
    context   : string label for error messages (e.g. "H decay vertex")

    Raises
    ------
    AssertionError if |ΔE|, |Δpx|, |Δpy|, or |Δpz| > tol_gev
    """
    p_in  = _total_p4(initial)
    p_out = _total_p4(final)
    delta = np.abs(p_in - p_out)
    labels = ["E", "px", "py", "pz"]
    for i, (d, label) in enumerate(zip(delta, labels)):
        if d > tol_gev:
            ctx = f" [{context}]" if context else ""
            raise AssertionError(
                f"Four-momentum conservation violated{ctx}: "
                f"Δ{label} = {d:.3e} GeV (tolerance {tol_gev:.1e} GeV). "
                f"Initial p4 = {p_in}, Final p4 = {p_out}"
            )


def check_charge_conservation(
    initial: Sequence[ParticleState],
    final: Sequence[ParticleState],
    context: str = "",
) -> None:
    """
    Assert that total electric charge is conserved (exact integer comparison
    after rounding to nearest integer to handle floating-point charges).

    Raises
    ------
    AssertionError if total charge changes.
    """
    q_in  = sum(p.charge_e for p in initial)
    q_out = sum(p.charge_e for p in final)
    # Round to nearest half-integer to handle floating-point representation
    if abs(q_in - q_out) > 0.01:
        ctx = f" [{context}]" if context else ""
        raise AssertionError(
            f"Charge conservation violated{ctx}: "
            f"Q_in = {q_in:.4g} e, Q_out = {q_out:.4g} e"
        )


def check_event_conservation(
    event,
    tol_gev: float = 1e-3,
) -> None:
    """
    Check conservation across an entire EventRecord:
    1. Charge conservation for every decay vertex.
    2. Four-momentum conservation for every decay vertex.

    Parameters
    ----------
    event   : EventRecord
    tol_gev : per-component tolerance
    """
    from mini_collider.particles.event_record import EventRecord
    assert isinstance(event, EventRecord)

    for pid, particle in event.particles.items():
        if particle.status == "decayed" and particle.child_ids:
            parent_list = [particle]
            children = [event.particles[c] for c in particle.child_ids if c in event.particles]
            if not children:
                continue
            context = f"decay of {particle.name} (pid={pid})"
            check_four_momentum_conservation(parent_list, children, tol_gev, context)
            check_charge_conservation(parent_list, children, context)
