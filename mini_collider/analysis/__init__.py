"""mini_collider.analysis — statistical analysis."""

from mini_collider.analysis.analysis import (
    fit_m4l_spectrum,
    compute_significance_counting,
    compute_efficiency,
    gaussian,
    exponential_bkg,
    signal_plus_background,
)

__all__ = [
    "fit_m4l_spectrum",
    "compute_significance_counting",
    "compute_efficiency",
    "gaussian",
    "exponential_bkg",
    "signal_plus_background",
]
