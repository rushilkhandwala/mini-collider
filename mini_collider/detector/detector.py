"""
Detector — top-level orchestrator of all subsystems.

Routes each stable final-state particle to the appropriate subsystem(s)
and returns a DetectorEvent containing all smeared measurements.

Routing logic:
  Muons     → tracker + muon system
  Electrons → tracker + ECAL
  Photons   → ECAL only (no tracker since neutral)
  Hadrons   → tracker (if charged) + HCAL
  Neutrinos → not detected (missing energy, ignored)
  Quarks/gluons → stable in this simulation, no detector response
"""

from __future__ import annotations

from mini_collider.particles.event_record import EventRecord
from mini_collider.detector.geometry import DetectorGeometry
from mini_collider.detector.tracker import TrackerSubsystem
from mini_collider.detector.ecal import ECALSubsystem
from mini_collider.detector.hcal import HCALSubsystem
from mini_collider.detector.muon_system import MuonSubsystem
from mini_collider.detector.hits import DetectorEvent
from mini_collider.monte_carlo.rng import RNGManager


# Particles that are invisible to the detector (neutrinos, etc.)
_INVISIBLE = frozenset([
    "nu_e", "nu_mu", "nu_tau", "nu_ebar", "nu_mubar", "nu_taubar",
    # Quarks and gluons: treated as stable at this level (no hadronisation)
    "g", "q", "qbar", "b", "bbar", "c", "cbar",
])


class Detector:
    """
    Virtual CMS-inspired detector.

    Parameters
    ----------
    geometry   : DetectorGeometry
    tracker    : TrackerSubsystem
    ecal       : ECALSubsystem
    hcal       : HCALSubsystem
    muon       : MuonSubsystem
    """

    def __init__(
        self,
        geometry: DetectorGeometry,
        tracker:  TrackerSubsystem,
        ecal:     ECALSubsystem,
        hcal:     HCALSubsystem,
        muon:     MuonSubsystem,
    ) -> None:
        self.geometry = geometry
        self.tracker  = tracker
        self.ecal     = ecal
        self.hcal     = hcal
        self.muon     = muon

    # ------------------------------------------------------------------

    def simulate(self, event: EventRecord) -> DetectorEvent:
        """
        Simulate the detector response to all stable final-state particles
        in *event*.

        Returns a DetectorEvent with all subsystem hits.
        The EventRecord is NOT modified.
        """
        det_event = DetectorEvent(
            event_id=event.event_id,
            process_type=event.process_type,
            truth_weight=event.weight,
        )

        for particle in event.stable_final_state():
            name = particle.name

            # Skip invisible particles
            if name in _INVISIBLE:
                continue

            geom = self.geometry

            if geom.is_muon(name):
                # Muons: tracker + muon system
                tk_hit  = self.tracker.measure(particle)
                mu_hit  = self.muon.measure(particle)
                det_event.track_hits.append(tk_hit)
                det_event.muon_hits.append(mu_hit)

            elif geom.is_electron_or_photon(name):
                if name == "gamma":
                    # Photon: ECAL only (no tracker)
                    ecal_hit = self.ecal.measure(particle)
                    det_event.ecal_hits.append(ecal_hit)
                else:
                    # Electron: tracker + ECAL
                    tk_hit   = self.tracker.measure(particle)
                    ecal_hit = self.ecal.measure(particle)
                    det_event.track_hits.append(tk_hit)
                    det_event.ecal_hits.append(ecal_hit)

            elif geom.is_hadron(name):
                # Charged hadrons: tracker + HCAL
                if geom.is_charged(name):
                    tk_hit = self.tracker.measure(particle)
                    det_event.track_hits.append(tk_hit)
                hcal_hit = self.hcal.measure(particle)
                det_event.hcal_hits.append(hcal_hit)

        return det_event

    # ------------------------------------------------------------------

    @classmethod
    def build_default(cls, rng: RNGManager) -> "Detector":
        """
        Build a Detector with CMS-inspired default parameters.

        Suitable for production runs when no config is provided.
        """
        geom    = DetectorGeometry()
        tracker = TrackerSubsystem(geom, rng)
        ecal    = ECALSubsystem(geom, rng)
        hcal    = HCALSubsystem(geom, rng)
        muon    = MuonSubsystem(geom, rng)
        return cls(geom, tracker, ecal, hcal, muon)

    @classmethod
    def build_from_config(cls, config: dict, rng: RNGManager) -> "Detector":
        """Build a Detector from a config dict (as loaded from YAML)."""
        det_cfg = config.get("detector", {})
        trk_cfg = det_cfg.get("tracker", {})
        ecal_cfg = det_cfg.get("ecal", {})
        hcal_cfg = det_cfg.get("hcal", {})
        muon_cfg = det_cfg.get("muon", {})

        geom = DetectorGeometry(
            tracker_eta_max = trk_cfg.get("eta_max", 2.5),
            ecal_eta_max    = ecal_cfg.get("eta_max", 3.0),
            hcal_eta_max    = hcal_cfg.get("eta_max", 5.0),
            muon_eta_max    = muon_cfg.get("eta_max", 2.4),
        )
        tracker = TrackerSubsystem(
            geom, rng,
            resolution_a = trk_cfg.get("resolution_a", 1.5e-4),
            resolution_b = trk_cfg.get("resolution_b", 5.0e-3),
            efficiency   = trk_cfg.get("efficiency",   0.98),
        )
        ecal = ECALSubsystem(
            geom, rng,
            resolution_stochastic = ecal_cfg.get("resolution_stochastic", 0.03),
            resolution_noise      = ecal_cfg.get("resolution_noise",      0.20),
            resolution_constant   = ecal_cfg.get("resolution_constant",   0.005),
            efficiency            = ecal_cfg.get("efficiency",            0.99),
        )
        hcal = HCALSubsystem(
            geom, rng,
            resolution_stochastic = hcal_cfg.get("resolution_stochastic", 0.85),
            resolution_constant   = hcal_cfg.get("resolution_constant",   0.05),
            efficiency            = hcal_cfg.get("efficiency",            0.95),
        )
        muon_sys = MuonSubsystem(
            geom, rng,
            resolution_a = muon_cfg.get("resolution_a", 2.0e-4),
            resolution_b = muon_cfg.get("resolution_b", 2.0e-3),
            efficiency   = muon_cfg.get("efficiency",   0.97),
        )
        return cls(geom, tracker, ecal, hcal, muon_sys)
