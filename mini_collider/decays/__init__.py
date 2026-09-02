"""mini_collider.decays — decay engine."""

from mini_collider.decays.decay_table import DecayTable, DecayChannel, STABLE_IN_DETECTOR
from mini_collider.decays.two_body_decay import decay_two_body, decay_n_body
from mini_collider.decays.cascade_decay import CascadeDecay
from mini_collider.decays.higgs_decay import HiggsDecayChain

__all__ = [
    "DecayTable", "DecayChannel", "STABLE_IN_DETECTOR",
    "decay_two_body", "decay_n_body",
    "CascadeDecay",
    "HiggsDecayChain",
]
