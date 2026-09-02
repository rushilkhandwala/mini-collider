"""
DetectorGeometry — CMS-inspired simplified acceptance regions.

Models the geometric acceptance of each detector subsystem as a function
of pseudorapidity η.  Particles must fall within the acceptance to be detected.

CMS-inspired (approximate) acceptance regions:
  Inner tracker:  |η| < 2.5
  ECAL:           |η| < 3.0  (barrel + endcap)
  HCAL:           |η| < 5.0  (including forward calorimeter)
  Muon system:    |η| < 2.4

APPROXIMATION:
  - Actual CMS has a more complex geometry with gaps between barrel and endcap.
  - No geometric cracks (e.g. the barrel-endcap transition at |η| ~ 1.44–1.57).
  - No azimuthal gaps.
  - These simplifications are documented explicitly.

Particle routing:
  - Charged particles → tracker (if |η| < 2.5)
  - Electrons/photons → ECAL
  - Hadrons → HCAL
  - Muons → tracker + muon system
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DetectorGeometry:
    """
    Defines the η-acceptance boundaries for each subsystem.

    Parameters are read from the config and set at construction time.
    All are maximum |η| values.
    """
    tracker_eta_max:  float = 2.5
    ecal_eta_max:     float = 3.0
    hcal_eta_max:     float = 5.0
    muon_eta_max:     float = 2.4
    # Minimum pT thresholds [GeV] — particles below these are not reconstructed
    tracker_pt_min:   float = 0.5    # GeV
    muon_pt_min:      float = 3.0    # GeV (muon system threshold)
    ecal_e_min:       float = 0.5    # GeV (ECAL energy threshold)

    # ------------------------------------------------------------------

    def in_tracker(self, eta: float, pT: float = 0.0) -> bool:
        return abs(eta) <= self.tracker_eta_max and pT >= self.tracker_pt_min

    def in_ecal(self, eta: float) -> bool:
        return abs(eta) <= self.ecal_eta_max

    def in_hcal(self, eta: float) -> bool:
        return abs(eta) <= self.hcal_eta_max

    def in_muon(self, eta: float, pT: float = 0.0) -> bool:
        return abs(eta) <= self.muon_eta_max and pT >= self.muon_pt_min

    def is_charged(self, particle_name: str) -> bool:
        """Return True if particle is electrically charged."""
        neutral = {"gamma", "nu_e", "nu_mu", "nu_tau", "nu_ebar", "nu_mubar", "nu_taubar",
                   "pi0", "Z", "H", "n", "g", "q", "qbar", "b", "bbar", "c", "cbar"}
        return particle_name not in neutral

    def is_muon(self, particle_name: str) -> bool:
        return particle_name in ("mu-", "mu+")

    def is_electron_or_photon(self, particle_name: str) -> bool:
        return particle_name in ("e-", "e+", "gamma")

    def is_hadron(self, particle_name: str) -> bool:
        """Simplified: everything that is not lepton/photon/neutrino is hadronic."""
        leptons_photons = {"e-", "e+", "mu-", "mu+", "tau-", "tau+",
                           "gamma", "nu_e", "nu_mu", "nu_tau",
                           "nu_ebar", "nu_mubar", "nu_taubar"}
        return particle_name not in leptons_photons
