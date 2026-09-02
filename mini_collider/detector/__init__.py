"""mini_collider.detector — virtual CMS-inspired detector."""

from mini_collider.detector.geometry import DetectorGeometry
from mini_collider.detector.hits import TrackHit, CaloHit, MuonHit, DetectorEvent
from mini_collider.detector.tracker import TrackerSubsystem
from mini_collider.detector.ecal import ECALSubsystem
from mini_collider.detector.hcal import HCALSubsystem
from mini_collider.detector.muon_system import MuonSubsystem
from mini_collider.detector.detector import Detector

__all__ = [
    "DetectorGeometry",
    "TrackHit", "CaloHit", "MuonHit", "DetectorEvent",
    "TrackerSubsystem", "ECALSubsystem", "HCALSubsystem", "MuonSubsystem",
    "Detector",
]
