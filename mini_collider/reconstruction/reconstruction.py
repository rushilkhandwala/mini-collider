"""
Reconstruction — builds reconstructed particles, Z candidates, and Higgs candidate
from raw detector hits.

Pipeline:
    DetectorEvent
    → identify leptons (electrons from tracker+ECAL, muons from tracker+muon)
    → build ReconstructedParticle for each lepton
    → find OSSF (opposite-sign same-flavour) pairs → Z candidates
    → pair two Z candidates → Higgs candidate
    → compute m₄ℓ

Physical basis for track reconstruction
----------------------------------------
A charged particle in a magnetic field B follows a helix with radius:
    r [m] = pT [GeV] / (|q| * C_LORENTZ * B [T])
           = pT / (0.3 * B)   for |q| = 1

The sagitta of the track arc over chord length L is:
    s = L² / (8r)   →   r = L² / (8s)   →   pT = 0.3 * B * r

In practice pT has already been smeared by the tracker subsystem.
The reconstruction module simply uses the TrackHit.pt_measured as the
reconstructed pT (the smearing represents the uncertainty in r from
finite hit resolution).

We do NOT re-derive pT from a sagitta here — the tracker subsystem already
applied the resolution model.  This is documented as a simplification.

For electrons: use pT from tracker (better at low pT);
               use E from ECAL and infer pT as E/cosh(η) at high E.
For muons:     use pT from tracker hit (best single measurement at CMS);
               additionally validate with muon system hit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

from mini_collider.particles.particle_state import ParticleState
from mini_collider.detector.hits import DetectorEvent, TrackHit, MuonHit, CaloHit
from mini_collider.forces.lorentz_force import C_LORENTZ


# ===========================================================================
# Data structures for reconstructed objects
# ===========================================================================

@dataclass
class ReconstructedParticle:
    """
    A lepton reconstructed from detector hits.

    All kinematic quantities are derived from *measured* detector hits only.
    """
    name:        str            # "e-", "e+", "mu-", "mu+"
    pt:          float          # reconstructed pT [GeV]
    eta:         float
    phi:         float
    charge:      float          # +1 or -1
    mass:        float          # PDG mass assigned by particle ID
    # Four-momentum computed from (pT, η, φ, m)
    _E:          float = field(default=0.0, repr=False)
    _px:         float = field(default=0.0, repr=False)
    _py:         float = field(default=0.0, repr=False)
    _pz:         float = field(default=0.0, repr=False)
    truth_pid:   int   = -1     # for validation only

    def __post_init__(self):
        # Compute four-momentum from pT, η, φ, m
        pT  = self.pt
        eta = self.eta
        phi = self.phi
        m   = self.mass
        px  = pT * math.cos(phi)
        py  = pT * math.sin(phi)
        pz  = pT * math.sinh(eta)
        E   = math.sqrt(px**2 + py**2 + pz**2 + m**2)
        self._px, self._py, self._pz, self._E = px, py, pz, E

    @property
    def p4(self) -> np.ndarray:
        return np.array([self._E, self._px, self._py, self._pz])

    @property
    def invariant_mass(self) -> float:
        m2 = self._E**2 - self._px**2 - self._py**2 - self._pz**2
        return float(math.sqrt(max(0.0, m2)))

    def __repr__(self) -> str:
        return (f"RecoPart({self.name}, pT={self.pt:.2f} GeV, "
                f"η={self.eta:.3f}, φ={self.phi:.3f}, q={self.charge:+.0f})")


@dataclass
class ZCandidate:
    """Reconstructed Z (or Z*) candidate from two opposite-sign same-flavour leptons."""
    lepton1:       ReconstructedParticle
    lepton2:       ReconstructedParticle
    invariant_mass: float

    @property
    def p4(self) -> np.ndarray:
        return self.lepton1.p4 + self.lepton2.p4

    def __repr__(self) -> str:
        return f"ZCandidate(m={self.invariant_mass:.3f} GeV)"


@dataclass
class ReconstructedEvent:
    """
    Fully reconstructed event: lepton list, Z candidates, Higgs candidate.
    """
    event_id:      int
    process_type:  str
    leptons:       List[ReconstructedParticle] = field(default_factory=list)
    z_candidates:  List[ZCandidate]            = field(default_factory=list)
    higgs_m4l:     Optional[float]             = None   # four-lepton invariant mass [GeV]
    truth_weight:  float                       = 1.0

    @property
    def has_higgs_candidate(self) -> bool:
        return self.higgs_m4l is not None


# ===========================================================================
# Reconstruction algorithms
# ===========================================================================

_MUON_MASS = 0.10566
_ELEC_MASS = 0.000511


def reconstruct_leptons(det_event: DetectorEvent) -> List[ReconstructedParticle]:
    """
    Identify and reconstruct charged leptons from detector hits.

    Lepton identification:
      Muon:     has a MuonHit (is_detected) + optional TrackHit
      Electron: has a TrackHit (is_detected) + CaloHit (ECAL)
                where ECAL energy / track pT ratio is consistent with e

    Returns list of ReconstructedParticle.
    """
    leptons: List[ReconstructedParticle] = []

    # --- Muon identification ---
    for mu_hit in det_event.muon_hits:
        if not mu_hit.is_detected:
            continue
        # Find matching tracker hit (same truth_pid) for improved pT
        tk_match = _find_track_hit(det_event, mu_hit.truth_pid)
        # Use tracker pT if available (better resolution at LHC pT range),
        # otherwise use muon system pT
        pT = tk_match.pt_measured if (tk_match and tk_match.is_detected) else mu_hit.pt_measured
        eta = mu_hit.eta
        phi = mu_hit.phi
        charge = mu_hit.charge
        name = "mu-" if charge < 0 else "mu+"
        rp = ReconstructedParticle(
            name=name, pt=pT, eta=eta, phi=phi,
            charge=charge, mass=_MUON_MASS,
            truth_pid=mu_hit.truth_pid,
        )
        leptons.append(rp)

    # --- Electron identification ---
    for tk_hit in det_event.track_hits:
        if not tk_hit.is_detected:
            continue
        # Skip tracks already matched to muons
        if any(m.truth_pid == tk_hit.truth_pid for m in det_event.muon_hits if m.is_detected):
            continue
        # Find matching ECAL hit
        ecal_match = _find_ecal_hit(det_event, tk_hit.truth_pid)
        if ecal_match is None or not ecal_match.is_detected:
            continue   # not an electron (no ECAL hit)
        # E/p ratio: for electron E ≈ p (massless limit).
        # Accept if E_ECAL / (pT_track * cosh(η)) ∈ [0.5, 2.0]
        E_ecal = ecal_match.energy_measured
        E_track = tk_hit.pt_measured * math.cosh(tk_hit.eta) if abs(tk_hit.eta) < 4.0 else tk_hit.pt_measured
        ratio = E_ecal / max(E_track, 0.1)
        if not (0.5 <= ratio <= 2.5):
            continue   # not consistent with electron hypothesis

        # Use ECAL energy to compute pT (better energy resolution for electrons)
        E_meas = ecal_match.energy_measured
        pT_from_ecal = E_meas / math.cosh(tk_hit.eta) if abs(tk_hit.eta) < 4.0 else E_meas
        pT = max(0.1, pT_from_ecal)

        charge = tk_hit.charge
        name = "e-" if charge < 0 else "e+"
        rp = ReconstructedParticle(
            name=name, pt=pT, eta=tk_hit.eta, phi=tk_hit.phi,
            charge=charge, mass=_ELEC_MASS,
            truth_pid=tk_hit.truth_pid,
        )
        leptons.append(rp)

    return leptons


def _find_track_hit(det_event: DetectorEvent, truth_pid: int) -> Optional[TrackHit]:
    for h in det_event.track_hits:
        if h.truth_pid == truth_pid:
            return h
    return None


def _find_ecal_hit(det_event: DetectorEvent, truth_pid: int) -> Optional[CaloHit]:
    for h in det_event.ecal_hits:
        if h.truth_pid == truth_pid:
            return h
    return None


def reconstruct_z_candidates(
    leptons: List[ReconstructedParticle],
    z_mass_min: float = 12.0,
    z_mass_max: float = 120.0,
) -> List[ZCandidate]:
    """
    Form Z candidates from opposite-sign same-flavour (OSSF) lepton pairs.

    Parameters
    ----------
    leptons     : list of ReconstructedParticle
    z_mass_min  : minimum invariant mass for a Z candidate [GeV]
    z_mass_max  : maximum invariant mass for a Z candidate [GeV]

    Returns
    -------
    list of ZCandidate, sorted by |m - M_Z|
    """
    M_Z = 91.1876
    candidates = []
    n = len(leptons)
    for i in range(n):
        for j in range(i + 1, n):
            l1, l2 = leptons[i], leptons[j]
            # Must be opposite-sign same-flavour
            if l1.charge * l2.charge >= 0:
                continue   # not OS
            # Same flavour
            fl1 = "mu" if "mu" in l1.name else "e"
            fl2 = "mu" if "mu" in l2.name else "e"
            if fl1 != fl2:
                continue
            # Compute invariant mass
            p4_sum = l1.p4 + l2.p4
            m2 = p4_sum[0]**2 - np.dot(p4_sum[1:], p4_sum[1:])
            m_ll = float(math.sqrt(max(0.0, m2)))
            if not (z_mass_min <= m_ll <= z_mass_max):
                continue
            candidates.append(ZCandidate(l1, l2, m_ll))

    # Sort by proximity to Z pole mass
    candidates.sort(key=lambda z: abs(z.invariant_mass - M_Z))
    return candidates


def reconstruct_higgs(
    z_candidates: List[ZCandidate],
    all_leptons:  List[ReconstructedParticle],
) -> Optional[float]:
    """
    Reconstruct the Higgs candidate from two Z candidates.

    Algorithm (simplified CMS H→ZZ*→4ℓ selection):
    1. Select the Z1 candidate closest to M_Z (already sorted).
    2. Find the best Z2 candidate using remaining leptons (not in Z1).
    3. Compute m₄ℓ = m(Z1 + Z2).

    Returns m₄ℓ [GeV] or None if insufficient candidates.
    """
    if len(z_candidates) < 1:
        return None

    M_Z = 91.1876

    # Try all pairs of Z candidates using non-overlapping leptons
    for i, z1 in enumerate(z_candidates):
        z1_leptons = {z1.lepton1.truth_pid, z1.lepton2.truth_pid}
        for z2 in z_candidates:
            z2_leptons = {z2.lepton1.truth_pid, z2.lepton2.truth_pid}
            if z2_leptons & z1_leptons:
                continue   # overlapping leptons — skip

            # We have Z1 and Z2 using 4 distinct leptons
            p4_sum = z1.p4 + z2.p4
            m2 = p4_sum[0]**2 - np.dot(p4_sum[1:], p4_sum[1:])
            m4l = float(math.sqrt(max(0.0, m2)))
            return m4l

    # Fallback: try to build Z2 from remaining leptons not in best Z1
    z1 = z_candidates[0]
    z1_pids = {z1.lepton1.truth_pid, z1.lepton2.truth_pid}
    remaining = [l for l in all_leptons if l.truth_pid not in z1_pids]
    z2_list = reconstruct_z_candidates(remaining, z_mass_min=1.0, z_mass_max=120.0)
    if z2_list:
        z2 = z2_list[0]
        p4_sum = z1.p4 + z2.p4
        m2 = p4_sum[0]**2 - np.dot(p4_sum[1:], p4_sum[1:])
        return float(math.sqrt(max(0.0, m2)))

    return None


def reconstruct_event(
    det_event: DetectorEvent,
    lepton_pt_min: float = 5.0,
    z_mass_min: float = 12.0,
    z_mass_max: float = 120.0,
) -> ReconstructedEvent:
    """
    Full event reconstruction pipeline.

    Parameters
    ----------
    det_event     : DetectorEvent with raw hits
    lepton_pt_min : minimum pT for leptons [GeV]
    z_mass_min    : minimum Z candidate mass [GeV]
    z_mass_max    : maximum Z candidate mass [GeV]

    Returns
    -------
    ReconstructedEvent
    """
    reco_event = ReconstructedEvent(
        event_id=det_event.event_id,
        process_type=det_event.process_type,
        truth_weight=det_event.truth_weight,
    )

    # Step 1: reconstruct leptons
    leptons = reconstruct_leptons(det_event)
    # Apply pT cut
    leptons = [l for l in leptons if l.pt >= lepton_pt_min]
    reco_event.leptons = leptons

    if len(leptons) < 4:
        return reco_event   # not enough leptons for H→ZZ*→4ℓ

    # Step 2: Z candidates
    z_cands = reconstruct_z_candidates(leptons, z_mass_min, z_mass_max)
    reco_event.z_candidates = z_cands

    # Step 3: Higgs candidate
    m4l = reconstruct_higgs(z_cands, leptons)
    reco_event.higgs_m4l = m4l

    return reco_event
