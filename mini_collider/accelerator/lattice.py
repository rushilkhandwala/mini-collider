"""
BeamlineLattice — ordered sequence of accelerator elements.

A lattice is simply a list of Elements through which particles are transported
in sequence.  The combined transfer matrix is the product of individual matrices.

Physical note: the total transfer matrix M_total = M_N * ... * M_2 * M_1
(rightmost matrix applied first).
"""

from __future__ import annotations

from typing import List, Sequence
import numpy as np

from mini_collider.accelerator.elements import Element, DriftSpace, Dipole, Quadrupole
from mini_collider.particles.particle_state import ParticleState


class BeamlineLattice:
    """
    Ordered sequence of beamline elements forming a transport channel.

    Parameters
    ----------
    elements : list of Element objects
    name     : human-readable lattice name
    """

    def __init__(self, elements: Sequence[Element] = (), name: str = "lattice") -> None:
        self._elements: List[Element] = list(elements)
        self.name = name

    # ------------------------------------------------------------------
    def append(self, element: Element) -> "BeamlineLattice":
        self._elements.append(element)
        return self

    def __len__(self) -> int:
        return len(self._elements)

    def __iter__(self):
        return iter(self._elements)

    @property
    def total_length(self) -> float:
        return sum(el.length for el in self._elements)

    def transfer_matrix(self, p0_gev: float) -> np.ndarray:
        """
        Combined 4×4 transfer matrix for the full lattice.

        M_total = M_N ⊗ … ⊗ M_2 ⊗ M_1   (applied left-to-right on column vectors)
        """
        M = np.eye(4)
        for el in self._elements:
            M = el.transfer_matrix(p0_gev) @ M
        return M

    def is_stable(self, p0_gev: float) -> bool:
        """
        Check linear stability via the transfer-matrix eigenvalues.

        For a stable lattice the eigenvalues of the one-turn matrix must lie
        on the unit circle (|λ| = 1).

        Returns True if all eigenvalues have |λ| ≤ 1 + tolerance.
        """
        M = self.transfer_matrix(p0_gev)
        eigenvalues = np.linalg.eigvals(M)
        return bool(np.all(np.abs(eigenvalues) <= 1.0 + 1e-6))

    def twiss_parameters(self, p0_gev: float) -> dict:
        """
        Compute Courant-Snyder (Twiss) parameters from the one-turn matrix.

        For a periodic structure the one-turn matrix M can be written as:
            M = I cos(μ) + J sin(μ)
        where μ is the phase advance and J is the Lie-algebra generator.

        Returns dict with keys: 'mu_x', 'beta_x', 'alpha_x', 'mu_y', 'beta_y', 'alpha_y'
        If the lattice is unstable, returns None for all values.
        """
        M = self.transfer_matrix(p0_gev)
        result = {}
        for label, i in [("x", 0), ("y", 2)]:
            m = M[i:i+2, i:i+2]
            trace_half = (m[0, 0] + m[1, 1]) / 2.0
            if abs(trace_half) > 1.0:
                result[f"mu_{label}"]    = None
                result[f"beta_{label}"]  = None
                result[f"alpha_{label}"] = None
            else:
                mu = float(np.arccos(np.clip(trace_half, -1.0, 1.0)))
                sin_mu = np.sin(mu)
                if abs(sin_mu) < 1e-10:
                    result[f"mu_{label}"]    = mu
                    result[f"beta_{label}"]  = None
                    result[f"alpha_{label}"] = None
                else:
                    beta  = m[0, 1] / sin_mu
                    alpha = (m[0, 0] - m[1, 1]) / (2.0 * sin_mu)
                    result[f"mu_{label}"]    = mu
                    result[f"beta_{label}"]  = float(beta)
                    result[f"alpha_{label}"] = float(alpha)
        return result

    def __repr__(self) -> str:
        return (f"BeamlineLattice({self.name!r}, "
                f"N={len(self._elements)}, L={self.total_length:.1f} m)")


# ---------------------------------------------------------------------------
# Factory: FODO cell
# ---------------------------------------------------------------------------

def make_fodo_cell(
    cell_length_m: float,
    dipole_B_T: float,
    quad_gradient_T_per_m: float,
    n_dipoles: int = 2,
    charge_e: float = 1.0,
    name: str = "FODO",
) -> BeamlineLattice:
    """
    Build a single FODO cell:
        QF/2 — drift — dipoles — drift — QD/2

    where QF is a focusing quad, QD is a defocusing quad.

    The full FODO structure is:
        [QF/2][drift L/4][dipole][drift L/4][QD][drift L/4][dipole][drift L/4][QF/2]

    Parameters
    ----------
    cell_length_m          : total cell length [m]
    dipole_B_T             : dipole field [T]
    quad_gradient_T_per_m  : quadrupole gradient [T/m]
    n_dipoles              : number of dipoles in the cell (default 2)
    charge_e               : particle charge [e]
    """
    L   = cell_length_m
    L_q = 1.0                         # quad length [m] (thin-lens limit)
    L_d = L / (2 * n_dipoles) - L_q   # drift between elements
    L_dipole = L / n_dipoles - L_q    # dipole length

    qf = Quadrupole(L_q,  quad_gradient_T_per_m, charge_e)  # focusing
    qd = Quadrupole(L_q, -quad_gradient_T_per_m, charge_e)  # defocusing
    dipole = Dipole(L_dipole, dipole_B_T, charge_e)
    drift  = DriftSpace(max(0.1, L_d))

    elements = []
    # Half-QF, drift, dipole, drift, full-QD, drift, dipole, drift, half-QF
    # Simplified: just chain QF — drift — dipole — drift — QD — drift — dipole — drift
    elements.extend([qf, drift, dipole, drift, qd, drift, dipole, drift])
    return BeamlineLattice(elements, name=name)


def make_ring_lattice(
    n_cells: int,
    cell_length_m: float,
    dipole_B_T: float,
    quad_gradient_T_per_m: float,
    charge_e: float = 1.0,
) -> BeamlineLattice:
    """
    Build a ring lattice of n_cells FODO cells.

    Used to demonstrate stable beam transport around a simplified ring.
    """
    elements = []
    for i in range(n_cells):
        cell = make_fodo_cell(
            cell_length_m, dipole_B_T, quad_gradient_T_per_m, charge_e=charge_e,
            name=f"FODO_{i}"
        )
        elements.extend(cell._elements)
    return BeamlineLattice(elements, name=f"Ring_{n_cells}x_FODO")
