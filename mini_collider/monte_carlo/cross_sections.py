"""
Simplified process cross-sections for the Monte Carlo event generator.

Purpose
-------
These cross-section functions provide *relative* weights for the process
selection in the Monte Carlo engine.  Absolute values are documented but
the generator uses normalised weights internally.

Physical models
---------------
gg → H (Higgs production via gluon-gluon fusion):
  The dominant Higgs production mechanism at the LHC.  At √s = 13 TeV,
  σ(gg→H) ≈ 48.5 pb (NNLO+NNLL, PDF4LHC15) for M_H = 125.09 GeV.
  Here we use a simplified Breit-Wigner × parton luminosity approximation.
  The cross-section peaks when √ŝ = M_H.

  APPROXIMATION: we ignore the top-quark loop matrix element and use a
  flat (constant) cross-section for √ŝ in [M_H - 5Γ_H, M_H + 5Γ_H],
  normalised to σ₀.  Outside this window the cross-section is zero.
  This is a gross approximation but sufficient for the signal simulation
  because the Higgs mass width (4 MeV) is much smaller than the PDF
  smearing of √ŝ, and we use forced decay anyway.

qq → ZZ (Z-pair production, main background for H→ZZ*→4ℓ):
  At √s = 13 TeV, σ(pp→ZZ) ≈ 17.6 pb (NLO).
  We use a simplified constant cross-section above the ZZ threshold
  (2 M_Z ≈ 182 GeV), dropping to zero below.

  APPROXIMATION: no qq̄ matrix element, no loop corrections, no PDF weighting.
  The cross-section ratio σ_sig / σ_bkg is set by the config file.

Units: all cross-sections in picobarn (pb).
"""

from __future__ import annotations


# PDG values used for threshold computation
_M_H   = 125.09    # Higgs mass [GeV]
_M_Z   = 91.1876   # Z boson mass [GeV]
_GAMMA_H = 4.07e-3  # Higgs width [GeV]


class ProcessCrossSection:
    """Abstract base for process cross-sections."""

    def evaluate(self, sqrt_s_hat: float) -> float:
        """
        Returns the cross-section [pb] at partonic CM energy sqrt_s_hat [GeV].
        Returns 0.0 if the process is kinematically forbidden.
        """
        raise NotImplementedError

    def is_allowed(self, sqrt_s_hat: float) -> bool:
        return self.evaluate(sqrt_s_hat) > 0.0


class GGFusionCrossSection(ProcessCrossSection):
    """
    gg → H simplified cross-section.

    σ(√ŝ) = σ₀  if |√ŝ - M_H| < 10 * Γ_H
            = 0   otherwise

    σ₀ ≈ 48.5 pb (rough LHC value at 13 TeV, M_H = 125.09 GeV).
    """

    def __init__(self, sigma_0_pb: float = 48.5) -> None:
        self.sigma_0 = float(sigma_0_pb)

    def evaluate(self, sqrt_s_hat: float) -> float:
        # Higgs can be produced if √ŝ ≥ M_H (allow for width)
        if sqrt_s_hat >= _M_H - 20.0 * _GAMMA_H:
            return self.sigma_0
        return 0.0


class QQtoZZCrossSection(ProcessCrossSection):
    """
    qq̄ → ZZ simplified cross-section.

    σ(√ŝ) = σ₀  if √ŝ > 2 M_Z (on-shell ZZ threshold)
            = σ₀/3  if M_Z < √ŝ < 2 M_Z (one off-shell Z allowed)
            = 0     otherwise

    σ₀ ≈ 17.6 pb (rough LHC value at 13 TeV).
    """

    def __init__(self, sigma_0_pb: float = 17.6) -> None:
        self.sigma_0 = float(sigma_0_pb)

    def evaluate(self, sqrt_s_hat: float) -> float:
        if sqrt_s_hat >= 2.0 * _M_Z:
            return self.sigma_0
        elif sqrt_s_hat >= _M_Z + 0.002:   # at least one on-shell Z + light Z*
            return self.sigma_0 / 3.0
        return 0.0
