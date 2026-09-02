"""
Detector hit data structures.

These dataclasses carry the *measured* (smeared) detector response.
They do NOT inherit from ParticleState — they represent raw detector
measurements, not particles.

The only connection to truth is truth_particle_id, which is stored
solely for validation purposes and is NOT used in the reconstruction
pipeline (which must work from measurements only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrackHit:
    """
    Measurement from the inner tracker.

    Attributes
    ----------
    pt_measured   : measured transverse momentum [GeV]
    eta           : pseudorapidity (from hit position — smeared in θ)
    phi           : azimuthal angle [rad]
    charge        : measured charge sign (+1 or -1)
    is_detected   : False if particle failed efficiency cut
    truth_pid     : truth particle_id (validation only, NOT used in reconstruction)
    """
    pt_measured:   float
    eta:           float
    phi:           float
    charge:        float       # +1 or -1
    is_detected:   bool = True
    truth_pid:     int   = -1
    truth_pt:      float = -1.0   # for pull computation only


@dataclass
class CaloHit:
    """
    Calorimeter (ECAL or HCAL) energy measurement.

    Attributes
    ----------
    energy_measured : measured energy [GeV]
    eta             : η from cluster position
    phi             : φ from cluster position
    is_detected     : False if particle failed efficiency cut
    subsystem       : "ECAL" or "HCAL"
    truth_pid       : truth particle_id (validation only)
    truth_energy    : truth energy [GeV]
    """
    energy_measured: float
    eta:             float
    phi:             float
    is_detected:     bool  = True
    subsystem:       str   = "ECAL"
    truth_pid:       int   = -1
    truth_energy:    float = -1.0


@dataclass
class MuonHit:
    """
    Muon system measurement.

    Attributes
    ----------
    pt_measured  : measured transverse momentum [GeV]
    eta          : pseudorapidity
    phi          : azimuthal angle [rad]
    charge       : measured charge (+1 or -1)
    is_detected  : False if missed efficiency cut
    truth_pid    : truth particle_id (validation only)
    truth_pt     : truth pT [GeV] (validation only)
    """
    pt_measured:  float
    eta:          float
    phi:          float
    charge:       float
    is_detected:  bool  = True
    truth_pid:    int   = -1
    truth_pt:     float = -1.0


@dataclass
class DetectorEvent:
    """
    All detector measurements for one simulated event.

    Attributes
    ----------
    event_id    : event identifier
    track_hits  : list of TrackHit (from inner tracker)
    ecal_hits   : list of CaloHit (from ECAL)
    hcal_hits   : list of CaloHit (from HCAL)
    muon_hits   : list of MuonHit (from muon system)
    process_type: truth-level process label (for analysis bookkeeping)
    """
    event_id:     int
    track_hits:   list = field(default_factory=list)
    ecal_hits:    list = field(default_factory=list)
    hcal_hits:    list = field(default_factory=list)
    muon_hits:    list = field(default_factory=list)
    process_type: str  = "unknown"
    truth_weight: float = 1.0   # event weight from forced decay BR

    @property
    def n_tracks(self) -> int:
        return sum(1 for h in self.track_hits if h.is_detected)

    @property
    def n_muons(self) -> int:
        return sum(1 for h in self.muon_hits if h.is_detected)
