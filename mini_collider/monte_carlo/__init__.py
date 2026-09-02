"""mini_collider.monte_carlo — Monte Carlo event generation engine."""

from mini_collider.monte_carlo.rng import RNGManager
from mini_collider.monte_carlo.phase_space import (
    kallen, two_body_momentum_magnitude,
    sample_two_body_isotropic, sample_n_body_rambo,
)
from mini_collider.monte_carlo.cross_sections import (
    ProcessCrossSection, GGFusionCrossSection, QQtoZZCrossSection,
)

__all__ = [
    "RNGManager",
    "kallen", "two_body_momentum_magnitude",
    "sample_two_body_isotropic", "sample_n_body_rambo",
    "ProcessCrossSection", "GGFusionCrossSection", "QQtoZZCrossSection",
]
