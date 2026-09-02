"""
RNGManager — centralised seeded random-number generator.

ALL random numbers in mini_collider flow through this class.
No bare `numpy.random` or `random` module calls are allowed elsewhere.
This guarantees full reproducibility from a single seed.

Usage
-----
    rng = RNGManager(seed=42)
    x = rng.uniform()
    y = rng.normal(mu=0, sigma=1)
    flavour = rng.choice(["e-", "mu-", "tau-"], weights=[1, 1, 1])
    mass = rng.breit_wigner(M=125.09, Gamma=0.00407)
"""

from __future__ import annotations

from typing import Sequence, Optional
import numpy as np


class RNGManager:
    """
    Wrapper around numpy.random.default_rng providing physics-specific samplers.

    Parameters
    ----------
    seed : integer seed for full reproducibility.  If None, a random seed is used.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.seed = seed

    @property
    def generator(self) -> np.random.Generator:
        """Underlying numpy Generator — pass to functions that need a Generator directly."""
        return self._rng

    # ------------------------------------------------------------------
    # Primitive samplers
    # ------------------------------------------------------------------

    def uniform(self, low: float = 0.0, high: float = 1.0, size=None):
        """Uniform distribution U[low, high)."""
        return self._rng.uniform(low, high, size)

    def normal(self, mu: float = 0.0, sigma: float = 1.0, size=None):
        """Gaussian distribution N(mu, sigma²)."""
        return self._rng.normal(mu, sigma, size)

    def random(self, size=None):
        """Uniform [0, 1)."""
        return self._rng.random(size)

    def integers(self, low: int, high: int, size=None):
        """Uniform integer in [low, high)."""
        return self._rng.integers(low, high, size)

    # ------------------------------------------------------------------
    # Physics samplers
    # ------------------------------------------------------------------

    def choice(self, options: Sequence, weights: Optional[Sequence[float]] = None):
        """
        Randomly choose one item from *options*, optionally weighted.

        Parameters
        ----------
        options : list of items to choose from
        weights : optional unnormalised weights (e.g. branching ratios)

        Returns
        -------
        One element from options
        """
        options = list(options)
        n = len(options)
        if n == 0:
            raise ValueError("Cannot choose from empty sequence")
        if weights is None:
            idx = self._rng.integers(0, n)
        else:
            w = np.asarray(weights, dtype=np.float64)
            w = w / w.sum()
            idx = self._rng.choice(n, p=w)
        return options[int(idx)]

    def breit_wigner(
        self,
        M: float,
        Gamma: float,
        m_min: float = 0.0,
        m_max: Optional[float] = None,
        max_tries: int = 100000,
    ) -> float:
        """
        Sample a mass from the (non-relativistic) Breit-Wigner distribution:

            f(m) ∝ 1 / [(m - M)² + (Γ/2)²]

        using acceptance-rejection.

        This is the standard resonance line shape used in particle physics.
        The peak is at m = M with FWHM = Γ.

        Parameters
        ----------
        M        : pole mass [GeV]
        Gamma    : total width [GeV]
        m_min    : lower mass cutoff [GeV]  (default 0)
        m_max    : upper mass cutoff [GeV]  (default M + 20*Gamma)
        max_tries: maximum number of rejection-sampling trials

        Returns
        -------
        mass : float [GeV]

        Physical note
        -------------
        For a narrow resonance (Γ << M), the Breit-Wigner can also be
        sampled analytically via the Cauchy distribution:
            m = M + (Γ/2) * tan(π*(U - 0.5))  for U ~ Uniform(0,1)
        We use the Cauchy inverse-CDF method and then apply the m_min cut.
        This is exact and avoids the rejection loop for narrow widths.
        """
        half_gamma = Gamma / 2.0
        if m_max is None:
            m_max_val = M + 50.0 * Gamma
        else:
            m_max_val = float(m_max)

        # Cauchy inverse-CDF: tan(π(U-0.5)) maps U~Uniform to Cauchy
        # Constrain to [m_min, m_max] by mapping the CDF range
        phi_min = np.arctan((m_min - M) / half_gamma) / np.pi + 0.5
        phi_max = np.arctan((m_max_val - M) / half_gamma) / np.pi + 0.5

        for _ in range(max_tries):
            u = self._rng.uniform(phi_min, phi_max)
            m = M + half_gamma * np.tan(np.pi * (u - 0.5))
            if m_min <= m <= m_max_val:
                return float(m)

        # Fallback: return pole mass
        return float(M)

    def cos_theta_uniform(self) -> float:
        """Sample cos(θ) ~ Uniform[-1, 1] for isotropic angular distribution."""
        return float(self._rng.uniform(-1.0, 1.0))

    def phi_uniform(self) -> float:
        """Sample φ ~ Uniform[0, 2π] for isotropic azimuthal distribution."""
        return float(self._rng.uniform(0.0, 2.0 * np.pi))
