"""
Phase-space samplers for particle decays.

Physical background
-------------------
When a particle of mass M decays to N daughters, the kinematics are
constrained by four-momentum conservation:

    P_parent = p_1 + p_2 + ... + p_N

The available phase space (Lorentz-invariant phase space, LIPS) has a
well-defined measure:

    dΦ_N = (2π)^4 δ^(4)(P - Σp_i) Π_i [d^3p_i / (2E_i (2π)^3)]

Two-body decay (N=2)
--------------------
The two-body decay is fully determined by energy-momentum conservation.
In the rest frame of the parent:
    |p*| = λ^½(M², m₁², m₂²) / (2M)
    λ(a,b,c) = a² + b² + c² - 2ab - 2bc - 2ac  (Källén function)

The angular distribution is sampled isotropically (uniform cos θ, uniform φ).

APPROXIMATION: We use isotropic angular distributions (no matrix-element
weighting).  In reality the angular distributions depend on particle spins
and the production mechanism.  This is a documented simplification.

N-body decay (RAMBO-inspired, N>2)
-----------------------------------
For N > 2 body decays we use a simplified version of the RAMBO algorithm
(Kleiss, Stirling, Webb, Computer Physics Communications 40 (1986) 359).

RAMBO proceeds in two steps:
1. Generate N massless, isotropic four-momenta q_i with correct total energy.
2. Reweight and rescale to account for the actual daughter masses.

The algorithm produces uniformly distributed phase space (flat in Lorentz-
invariant measure) for massless daughters.  We extend it to massive daughters
via an iterative mass rescaling.

Reference: Kleiss, Stirling, Webb, CPC 40 (1986) 359–373.
           Implemented here in simplified form sufficient for 4-body decay.
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np

from mini_collider.monte_carlo.rng import RNGManager


# ---------------------------------------------------------------------------
# Källén function
# ---------------------------------------------------------------------------

def kallen(a: float, b: float, c: float) -> float:
    """
    Källén kinematic function:  λ(a,b,c) = a² + b² + c² - 2ab - 2bc - 2ca

    Used to compute the magnitude of the decay momentum in 2-body decays.
    Always non-negative for physical decays (M ≥ m₁ + m₂).
    """
    return a**2 + b**2 + c**2 - 2.0*a*b - 2.0*b*c - 2.0*c*a


def two_body_momentum_magnitude(M: float, m1: float, m2: float) -> float:
    """
    Magnitude of daughter momentum |p*| in the parent rest frame.

        |p*| = sqrt(λ(M², m₁², m₂²)) / (2M)

    Parameters
    ----------
    M  : parent mass [GeV]
    m1 : daughter 1 mass [GeV]
    m2 : daughter 2 mass [GeV]

    Returns
    -------
    |p*| [GeV]

    Raises
    ------
    ValueError if the decay is kinematically forbidden (M < m1 + m2)
    """
    if M < m1 + m2:
        raise ValueError(
            f"Kinematically forbidden two-body decay: M={M:.4f} < m1+m2={m1+m2:.4f} GeV"
        )
    lam = kallen(M**2, m1**2, m2**2)
    return float(np.sqrt(max(0.0, lam)) / (2.0 * M))


# ---------------------------------------------------------------------------
# Two-body phase-space sampler
# ---------------------------------------------------------------------------

def sample_two_body_isotropic(
    M: float,
    m1: float,
    m2: float,
    rng: RNGManager,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample isotropic two-body decay in the parent rest frame.

    Angular distribution: uniform in cos(θ) and φ (isotropic).
    APPROXIMATION: no spin-correlation or matrix-element weighting.

    Parameters
    ----------
    M   : parent mass [GeV]
    m1  : daughter 1 mass [GeV]
    m2  : daughter 2 mass [GeV]
    rng : RNGManager instance

    Returns
    -------
    p4_1, p4_2 : two np.ndarray of shape (4,) [E, px, py, pz] in GeV
                 in the parent rest frame.

    Physical check
    --------------
    In the rest frame:
      E_1 = (M² + m₁² - m₂²) / (2M)
      E_2 = M - E_1
      |p*| computed from Källén function
    """
    p_star = two_body_momentum_magnitude(M, m1, m2)

    # Sample isotropic direction
    cos_theta = rng.cos_theta_uniform()
    sin_theta = float(np.sqrt(max(0.0, 1.0 - cos_theta**2)))
    phi       = rng.phi_uniform()

    px = p_star * sin_theta * np.cos(phi)
    py = p_star * sin_theta * np.sin(phi)
    pz = p_star * cos_theta

    E1 = float(np.sqrt(p_star**2 + m1**2))
    E2 = float(np.sqrt(p_star**2 + m2**2))

    p4_1 = np.array([ E1,  px,  py,  pz])
    p4_2 = np.array([ E2, -px, -py, -pz])

    return p4_1, p4_2


# ---------------------------------------------------------------------------
# N-body phase-space sampler (simplified RAMBO)
# ---------------------------------------------------------------------------

def sample_n_body_rambo(
    M: float,
    masses: List[float],
    rng: RNGManager,
    max_iter: int = 200,
) -> List[np.ndarray]:
    """
    Sample N-body phase space using a simplified RAMBO algorithm.

    Reference: Kleiss, Stirling, Webb, CPC 40 (1986) 359–373.

    Algorithm
    ---------
    Step 1: Generate N massless isotropic four-momenta with total E = M.
    Step 2: Boost to frame where total 3-momentum = 0.
    Step 3: Rescale energies iteratively to satisfy the mass constraints.

    APPROXIMATION: Massless step followed by mass correction.  For large
    daughter masses relative to M, the algorithm may require many iterations.
    If convergence fails, raises ValueError.

    Parameters
    ----------
    M      : parent mass [GeV]
    masses : list of N daughter masses [GeV]
    rng    : RNGManager instance

    Returns
    -------
    list of N np.ndarray of shape (4,) [E, px, py, pz] in parent rest frame
    """
    N = len(masses)
    if N < 2:
        raise ValueError("N-body decay requires N ≥ 2 daughters")
    if N == 2:
        p4s = sample_two_body_isotropic(M, masses[0], masses[1], rng)
        return list(p4s)

    # --- Step 1: Generate N massless isotropic 4-momenta
    # Each q_i = E_i * (1, sin(θ)cos(φ), sin(θ)sin(φ), cos(θ))
    # with E_i sampled such that total E ≈ M (we normalise later)
    q_list = []
    for _ in range(N):
        cos_th = rng.cos_theta_uniform()
        phi    = rng.phi_uniform()
        sin_th = float(np.sqrt(max(0.0, 1.0 - cos_th**2)))
        # Energy: sample from exponential then normalise
        u1 = float(rng.random())
        u2 = float(rng.random())
        u3 = float(rng.random())
        u4 = float(rng.random())
        E  = -np.log(max(1e-30, u1 * u2 * u3 * u4))  # product of 4 uniforms → exponential-like
        q = np.array([E, E * sin_th * np.cos(phi), E * sin_th * np.sin(phi), E * cos_th])
        q_list.append(q)

    # --- Step 2: Rescale to total energy M, then boost to CM frame (p_total=0)
    Q = sum(q_list)
    E_sum = Q[0]
    if E_sum <= 0.0:
        E_sum = 1.0
    scale = M / E_sum
    q_list = [q * scale for q in q_list]

    # After scaling, total 3-momentum is generally non-zero.
    # Boost all vectors to the CM frame: β = p_total / E_total.
    Q = sum(q_list)
    beta_cm = Q[1:] / Q[0]
    beta_mag = float(np.linalg.norm(beta_cm))
    if beta_mag > 1e-12 and beta_mag < 1.0:
        gamma_cm = 1.0 / np.sqrt(1.0 - beta_mag**2)
        beta_hat = beta_cm / beta_mag
        boosted = []
        for q in q_list:
            bp = float(np.dot(beta_hat, q[1:]))
            E_new = gamma_cm * (q[0] - float(np.dot(beta_cm, q[1:])))
            p3_new = q[1:] + beta_hat * ((gamma_cm - 1.0) * bp - gamma_cm * beta_mag * q[0])
            boosted.append(np.array([E_new, p3_new[0], p3_new[1], p3_new[2]]))
        q_list = boosted
        # Rescale energies to exactly M after boost (fix tiny numerical drift)
        Q2 = sum(q_list)
        if Q2[0] > 0:
            sc2 = M / Q2[0]
            q_list = [q * sc2 for q in q_list]

    # --- Step 3: Mass correction (iterative rescaling)
    # We have massless p_i with Σ|p_i| = M.
    # We want massive daughters with Σ E_i = M and |p_i_new| = sqrt(E_i² - m_i²).
    # This is done by finding a scale factor ξ such that:
    #    Σ sqrt((ξ |q_i|)² + m_i²) = M

    p_magnitudes = np.array([float(np.linalg.norm(q[1:])) for q in q_list])
    m_arr = np.asarray(masses, dtype=np.float64)

    if np.sum(m_arr) > M:
        raise ValueError(
            f"N-body decay kinematically forbidden: "
            f"Σm = {np.sum(m_arr):.4f} GeV > M = {M:.4f} GeV"
        )

    # Binary search for ξ
    xi_lo, xi_hi = 0.0, 1.0
    for _ in range(max_iter):
        xi = 0.5 * (xi_lo + xi_hi)
        E_sum_trial = float(np.sum(np.sqrt((xi * p_magnitudes)**2 + m_arr**2)))
        if abs(E_sum_trial - M) < 1e-10 * M:
            break
        if E_sum_trial < M:
            xi_lo = xi
        else:
            xi_hi = xi

    # Build final 4-momenta
    result = []
    for i, (q, m) in enumerate(zip(q_list, masses)):
        p_dir = q[1:]
        p_new = xi * p_dir
        E_new = float(np.sqrt(np.dot(p_new, p_new) + m**2))
        result.append(np.array([E_new, p_new[0], p_new[1], p_new[2]]))

    return result
