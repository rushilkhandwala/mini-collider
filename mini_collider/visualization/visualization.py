"""
All visualization routines for MINI-COLLIDER.

Each function takes data and a matplotlib axis (or creates one) and produces
a physics plot.  All plots are saved to output/ directory.
"""

from __future__ import annotations

import os
import math
from typing import List, Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.patches as patches


OUTPUT_DIR = "output"


def _ensure_output():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===========================================================================
# Phase 2 — Trajectory in magnetic field
# ===========================================================================

def plot_circular_orbit(positions: np.ndarray, title: str = "Charged Particle Trajectory") -> str:
    """
    Plot x-y trajectory of a particle in a magnetic field.
    """
    _ensure_output()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(positions[:, 0], positions[:, 1], "b-", linewidth=1.5, label="RK4 trajectory")
    ax.plot(positions[0, 0], positions[0, 1], "go", ms=8, label="Start")
    ax.plot(positions[-1, 0], positions[-1, 1], "rs", ms=8, label="End")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    path = os.path.join(OUTPUT_DIR, "trajectory.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ===========================================================================
# Phase 4 — Beam phase space
# ===========================================================================

def plot_beam_phase_space(beam, title: str = "Beam Phase Space") -> str:
    """Plot x-px' phase-space ellipse of a Beam."""
    _ensure_output()
    positions = np.array([p.position[0] for p in beam.particles]) * 1e6  # μm
    p0 = beam.particles[0].p_magnitude if beam.particles else 1.0
    momenta_x = np.array([p.px / p0 * 1e6 for p in beam.particles])  # μrad

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(positions[:500], momenta_x[:500], s=1, alpha=0.4, color="steelblue")
    axes[0].set_xlabel("x [μm]")
    axes[0].set_ylabel("x' [μrad]")
    axes[0].set_title("Horizontal Phase Space")
    axes[0].grid(True, alpha=0.3)

    pT_vals = [p.pT for p in beam.particles]
    axes[1].hist(pT_vals, bins=50, color="steelblue", edgecolor="none", alpha=0.7)
    axes[1].set_xlabel("pT [GeV]")
    axes[1].set_ylabel("Particles")
    axes[1].set_title("Transverse Momentum Distribution")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title)
    path = os.path.join(OUTPUT_DIR, "beam_phase_space.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ===========================================================================
# Phase 5 — Partonic √ŝ distribution
# ===========================================================================

def plot_sqrt_s_hat(sqrt_s_hat_values: List[float], sqrt_s: float) -> str:
    _ensure_output()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(sqrt_s_hat_values, bins=80, range=(0, sqrt_s),
            color="steelblue", edgecolor="none", alpha=0.8, density=True)
    ax.axvline(x=125.09, color="red", linestyle="--", linewidth=1.5,
               label=f"M_H = 125.09 GeV")
    ax.set_xlabel("√ŝ (partonic CM energy) [GeV]")
    ax.set_ylabel("Normalised probability density")
    ax.set_title(f"Partonic CM Energy Distribution  (√s = {sqrt_s:.0f} GeV)")
    ax.legend()
    ax.set_xlim(0, min(sqrt_s, 2000))
    ax.grid(True, alpha=0.3)
    path = os.path.join(OUTPUT_DIR, "sqrt_s_hat.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ===========================================================================
# Phase 8 — Decay tree (text-based)
# ===========================================================================

def print_decay_tree(event) -> None:
    print(event.decay_tree_str())


# ===========================================================================
# Phase 12/13 — Invariant-mass spectrum (the main result)
# ===========================================================================

def plot_m4l_spectrum(
    m4l_signal: List[float],
    m4l_background: List[float],
    m_min: float = 70.0,
    m_max: float = 180.0,
    n_bins: int = 44,
    fit_result: Optional[dict] = None,
    significance: Optional[dict] = None,
    title: str = "Four-Lepton Invariant Mass Spectrum",
) -> str:
    """
    The main result plot: m₄ℓ distribution showing the Higgs-like peak.

    Plots stacked signal + background histogram with optional fit overlay.
    """
    _ensure_output()
    bins = np.linspace(m_min, m_max, n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    counts_sig, _ = np.histogram(m4l_signal,      bins=bins)
    counts_bkg, _ = np.histogram(m4l_background,  bins=bins)
    counts_total   = counts_sig + counts_bkg

    fig, ax = plt.subplots(figsize=(10, 7))

    # Stacked histogram
    ax.bar(bin_centers, counts_bkg,  width=np.diff(bins)[0] * 0.9,
           color="cornflowerblue", alpha=0.7, label="Background (qq→ZZ*)")
    ax.bar(bin_centers, counts_sig, width=np.diff(bins)[0] * 0.9,
           bottom=counts_bkg, color="tomato", alpha=0.85,
           label="Signal (H→ZZ*→4ℓ)")

    # Error bars on total
    err = np.sqrt(counts_total.astype(float))
    ax.errorbar(bin_centers, counts_total, yerr=err, fmt="ko", ms=3,
                capsize=2, linewidth=1, label="Data (stat.)")

    # Higgs mass line
    ax.axvline(x=125.09, color="darkred", linestyle="--", linewidth=1.2,
               alpha=0.8, label="M_H = 125.09 GeV")

    # Fit overlay
    if fit_result is not None and fit_result.get("fit_success"):
        x_fit = np.linspace(m_min, m_max, 500)
        from mini_collider.analysis.analysis import signal_plus_background
        y_fit = signal_plus_background(
            x_fit,
            fit_result["mu_fit"],   fit_result["sigma_fit"],
            fit_result["n_sig_fit"], fit_result["lam_fit"],
            fit_result["n_bkg_fit"], m_min, m_max,
        )
        bin_width = (m_max - m_min) / n_bins
        ax.plot(x_fit, y_fit * bin_width, "k-", linewidth=2, label="S+B fit")
        mu   = fit_result["mu_fit"]
        sig  = fit_result["sigma_fit"]
        nsig = fit_result["n_sig_fit"]
        ax.text(0.97, 0.97,
                f"Peak: {mu:.2f} ± {fit_result['mu_err']:.2f} GeV\n"
                f"Width: {sig:.2f} ± {fit_result['sigma_err']:.2f} GeV\n"
                f"N_sig: {nsig:.0f} ± {fit_result['n_sig_err']:.0f}",
                transform=ax.transAxes,
                ha="right", va="top", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="grey"))

    if significance is not None:
        S = significance.get("S", 0)
        B = significance.get("B", 0)
        Z = significance.get("significance_simple", 0)
        ax.text(0.03, 0.97,
                f"Signal window: 115–135 GeV\nS={S:.0f}, B={B:.0f}\n"
                f"Significance Z = S/√B = {Z:.2f}σ",
                transform=ax.transAxes,
                ha="left", va="top", fontsize=9,
                bbox=dict(facecolor="lightyellow", alpha=0.9, edgecolor="goldenrod"))

    ax.set_xlabel("m₄ℓ [GeV]", fontsize=13)
    ax.set_ylabel(f"Events / {(m_max-m_min)/n_bins:.1f} GeV", fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(m_min, m_max)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)

    path = os.path.join(OUTPUT_DIR, "m4l_spectrum.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_z_mass(
    z_masses_signal: List[float],
    z_masses_background: List[float],
) -> str:
    _ensure_output()
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 120, 60)
    ax.hist(z_masses_signal,     bins=bins, color="tomato",         alpha=0.6, label="Signal Z",  density=False)
    ax.hist(z_masses_background, bins=bins, color="cornflowerblue", alpha=0.6, label="Background Z", density=False)
    ax.axvline(x=91.1876, color="black", linestyle="--", linewidth=1.2, label="M_Z = 91.2 GeV")
    ax.set_xlabel("m(ℓ⁺ℓ⁻) [GeV]", fontsize=12)
    ax.set_ylabel("Events", fontsize=12)
    ax.set_title("Reconstructed Z Candidate Mass")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(OUTPUT_DIR, "z_mass.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_lepton_pT(
    lepton_pT_signal: List[float],
    lepton_pT_bkg: List[float],
) -> str:
    _ensure_output()
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 150, 50)
    ax.hist(lepton_pT_signal, bins=bins, color="tomato",         alpha=0.6, label="Signal leptons",     density=True)
    ax.hist(lepton_pT_bkg,   bins=bins, color="cornflowerblue", alpha=0.6, label="Background leptons", density=True)
    ax.set_xlabel("lepton pT [GeV]", fontsize=12)
    ax.set_ylabel("Normalised density")
    ax.set_title("Reconstructed Lepton pT Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(OUTPUT_DIR, "lepton_pT.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path
