"""
Statistical analysis — invariant-mass histograms, signal/background fit,
and statistical significance.

Methods
-------
Binned likelihood fit:
  Signal model:     Gaussian(μ, σ) × N_sig
  Background model: Exponential or 2nd-order Chebychev polynomial × N_bkg
  Combined model:   N_sig * G(m) + N_bkg * B(m)

Significance:
  Simple counting:  Z = S / √B  (in the signal window)
  (Profile likelihood would require more data, not implemented here)

Units: all masses in GeV.
"""

from __future__ import annotations

from typing import Tuple, Optional, List
import numpy as np
from scipy import optimize


def gaussian(x, mu, sigma, norm):
    """Normalised Gaussian × norm."""
    return norm * np.exp(-0.5 * ((x - mu) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))


def exponential_bkg(x, lam, norm, x_min, x_max):
    """
    Exponential background:  B(x) = norm * λ exp(-λ x) / ∫_x_min^x_max λ exp(-λu)du

    Normalised over [x_min, x_max].
    """
    if abs(lam) < 1e-10:
        # Flat background
        return norm / (x_max - x_min) * np.ones_like(x)
    integral = (np.exp(-lam * x_min) - np.exp(-lam * x_max))
    if abs(integral) < 1e-15:
        return norm / (x_max - x_min) * np.ones_like(x)
    return norm * lam * np.exp(-lam * x) / integral


def signal_plus_background(x, mu, sigma, n_sig, lam, n_bkg, x_min, x_max):
    """
    Combined signal + background model:
        f(x) = n_sig * G(x; μ, σ) + n_bkg * Exp(x; λ)
    """
    sig = gaussian(x, mu, sigma, n_sig)
    bkg = exponential_bkg(x, lam, n_bkg, x_min, x_max)
    return sig + bkg


def fit_m4l_spectrum(
    bin_centers: np.ndarray,
    counts:       np.ndarray,
    uncertainties: np.ndarray,
    m_min: float = 70.0,
    m_max: float = 180.0,
    m_init: float = 125.09,
) -> dict:
    """
    Fit the m₄ℓ spectrum with a Gaussian signal + exponential background.

    Parameters
    ----------
    bin_centers   : array of bin centre positions [GeV]
    counts        : array of event counts per bin
    uncertainties : Poisson uncertainties (sqrt(N) per bin)
    m_min, m_max  : fit range [GeV]
    m_init        : initial guess for signal mass [GeV]

    Returns
    -------
    dict with keys:
      mu_fit, sigma_fit, n_sig_fit, lam_fit, n_bkg_fit,
      mu_err, sigma_err, n_sig_err,
      chi2, ndof, chi2_ndof,
      fit_success
    """
    x = np.asarray(bin_centers, dtype=float)
    y = np.asarray(counts, dtype=float)
    ye = np.asarray(uncertainties, dtype=float)

    # Mask zero-uncertainty bins
    mask = ye > 0
    x, y, ye = x[mask], y[mask], ye[mask]

    total_counts = float(np.sum(y))
    n_sig_init = total_counts * 0.05   # rough guess: 5% signal
    n_bkg_init = total_counts * 0.95

    # p0 = [mu, sigma, n_sig, lam, n_bkg]
    p0 = [m_init, 2.0, max(1.0, n_sig_init), 0.01, max(1.0, n_bkg_init)]
    bounds = (
        [m_min, 0.5, 0.0, -0.1, 0.0],
        [m_max, 20.0, total_counts, 0.5, total_counts * 2],
    )

    try:
        popt, pcov = optimize.curve_fit(
            lambda x, mu, sigma, n_sig, lam, n_bkg: signal_plus_background(
                x, mu, sigma, n_sig, lam, n_bkg, m_min, m_max
            ),
            x, y, p0=p0,
            sigma=ye,
            absolute_sigma=True,
            bounds=bounds,
            maxfev=10000,
        )
        perr = np.sqrt(np.diag(pcov))
        mu_fit, sigma_fit, n_sig_fit, lam_fit, n_bkg_fit = popt
        mu_err, sigma_err, n_sig_err, _, _ = perr

        # Chi-squared
        y_fit = signal_plus_background(
            x, mu_fit, sigma_fit, n_sig_fit, lam_fit, n_bkg_fit, m_min, m_max
        )
        chi2 = float(np.sum(((y - y_fit) / ye)**2))
        ndof = len(y) - 5
        fit_success = True

    except Exception as exc:
        mu_fit    = m_init
        sigma_fit = 2.0
        n_sig_fit = 0.0
        lam_fit   = 0.01
        n_bkg_fit = total_counts
        mu_err    = sigma_err = n_sig_err = float("nan")
        chi2      = float("nan")
        ndof      = len(y) - 5
        fit_success = False

    return {
        "mu_fit":       float(mu_fit),
        "sigma_fit":    float(sigma_fit),
        "n_sig_fit":    float(n_sig_fit),
        "lam_fit":      float(lam_fit),
        "n_bkg_fit":    float(n_bkg_fit),
        "mu_err":       float(mu_err),
        "sigma_err":    float(sigma_err),
        "n_sig_err":    float(n_sig_err),
        "chi2":         float(chi2),
        "ndof":         int(ndof),
        "chi2_ndof":    float(chi2 / ndof) if ndof > 0 else float("nan"),
        "fit_success":  fit_success,
    }


def compute_significance_counting(
    signal_events:     List[float],
    background_events: List[float],
    m_min: float = 115.0,
    m_max: float = 135.0,
) -> dict:
    """
    Compute Z = S / √B signal significance by counting events in a mass window.

    Parameters
    ----------
    signal_events     : list of m₄ℓ values for signal events
    background_events : list of m₄ℓ values for background events
    m_min, m_max      : signal window [GeV]

    Returns
    -------
    dict with S, B, S+B, significance, S_over_sqrt_B
    """
    sig = np.asarray(signal_events)
    bkg = np.asarray(background_events)

    S = float(np.sum((sig >= m_min) & (sig <= m_max)))
    B = float(np.sum((bkg >= m_min) & (bkg <= m_max)))

    if B > 0:
        significance = S / np.sqrt(B)
        s_over_sqrtb = S / np.sqrt(B)
    else:
        significance = float("inf") if S > 0 else 0.0
        s_over_sqrtb = float("inf") if S > 0 else 0.0

    return {
        "S": S,
        "B": B,
        "S+B": S + B,
        "significance_simple": significance,
        "S_over_sqrt_SB": S / np.sqrt(S + B) if (S + B) > 0 else 0.0,
    }


def compute_efficiency(
    n_reconstructed: int,
    n_generated:     int,
) -> float:
    """Reconstruction efficiency = N_reco / N_gen."""
    if n_generated == 0:
        return 0.0
    return float(n_reconstructed) / float(n_generated)
