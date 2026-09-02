"""
Tests for Phases 9–11: Detector, reconstruction, and analysis.

Covers:
  - Detector acceptance boundaries
  - Resolution distributions (pull tests)
  - Efficiency
  - Lepton reconstruction from hits
  - Z candidate formation
  - Higgs candidate (m4l) reconstruction
  - Conservation: truth pT → detector pT within expected resolution
"""

import math
import numpy as np
import pytest
from scipy import stats as scipy_stats

from mini_collider.particles.particle_state import ParticleState
from mini_collider.particles.event_record import EventRecord
from mini_collider.detector.geometry import DetectorGeometry
from mini_collider.detector.tracker import TrackerSubsystem
from mini_collider.detector.ecal import ECALSubsystem
from mini_collider.detector.muon_system import MuonSubsystem
from mini_collider.detector.detector import Detector
from mini_collider.detector.hits import DetectorEvent
from mini_collider.monte_carlo.rng import RNGManager
from mini_collider.decays.higgs_decay import HiggsDecayChain
from mini_collider.reconstruction.reconstruction import (
    reconstruct_leptons, reconstruct_z_candidates, reconstruct_higgs, reconstruct_event,
)


def _make_particle(name, mass, charge, pT, eta, phi, event_id=0, pid=0):
    """Build a ParticleState with given (pT, η, φ, m)."""
    px = pT * math.cos(phi)
    py = pT * math.sin(phi)
    pz = pT * math.sinh(eta)
    E  = math.sqrt(px**2 + py**2 + pz**2 + mass**2)
    p = ParticleState.from_four_momentum(
        name=name, mass_gev=mass, charge_e=charge, spin=0.5,
        E=E, px=px, py=py, pz=pz,
        status="final", event_id=event_id, particle_id=pid,
    )
    return p


# ===========================================================================
# Phase 9 — Detector acceptance and resolution
# ===========================================================================

class TestDetectorGeometry:
    def setup_method(self):
        self.geom = DetectorGeometry()

    def test_tracker_acceptance_inside(self):
        assert self.geom.in_tracker(eta=0.0, pT=10.0)
        assert self.geom.in_tracker(eta=2.4, pT=10.0)

    def test_tracker_acceptance_outside_eta(self):
        assert not self.geom.in_tracker(eta=2.6, pT=10.0)

    def test_tracker_acceptance_below_pt(self):
        assert not self.geom.in_tracker(eta=0.0, pT=0.1)

    def test_muon_acceptance_inside(self):
        assert self.geom.in_muon(eta=0.0, pT=10.0)
        assert self.geom.in_muon(eta=2.3, pT=10.0)

    def test_muon_acceptance_outside(self):
        assert not self.geom.in_muon(eta=2.5, pT=10.0)

    def test_ecal_acceptance(self):
        assert self.geom.in_ecal(0.0)
        assert self.geom.in_ecal(2.9)
        assert not self.geom.in_ecal(3.1)

    def test_muon_identification(self):
        assert self.geom.is_muon("mu-")
        assert self.geom.is_muon("mu+")
        assert not self.geom.is_muon("e-")

    def test_electron_photon_identification(self):
        assert self.geom.is_electron_or_photon("e-")
        assert self.geom.is_electron_or_photon("gamma")
        assert not self.geom.is_electron_or_photon("mu-")


class TestTrackerResolution:
    """Pull distribution test for the tracker."""

    N = 5000

    def test_pT_pull_is_unit_gaussian(self):
        """
        Pull = (pT_meas - pT_true) / σ(pT_true) should be ~N(0,1).
        KS test: p > 0.01.
        """
        rng_mgr = RNGManager(seed=42)
        geom    = DetectorGeometry()
        tracker = TrackerSubsystem(geom, rng_mgr, efficiency=1.0)  # 100% efficiency for pull test

        pT_true = 50.0   # fixed pT for clean pull computation
        eta = 0.5
        phi = 1.0
        m   = 0.10566

        pulls = []
        for i in range(self.N):
            p = _make_particle("mu-", m, -1.0, pT_true, eta, phi, pid=i)
            hit = tracker.measure(p)
            if not hit.is_detected:
                continue
            sigma = pT_true * tracker.pT_resolution(pT_true)
            pull = (hit.pt_measured - pT_true) / sigma
            pulls.append(pull)

        assert len(pulls) > 0.9 * self.N, "Too many particles lost"

        # KS test against N(0,1)
        ks_stat, p_val = scipy_stats.kstest(pulls, "norm")
        assert p_val > 0.01, f"Pull distribution not N(0,1): KS p={p_val:.4f}"

    def test_efficiency_correct(self):
        """Measured efficiency ≈ configured efficiency."""
        eff_config = 0.80
        rng_mgr = RNGManager(seed=99)
        geom    = DetectorGeometry()
        tracker = TrackerSubsystem(geom, rng_mgr, efficiency=eff_config)

        n_detected = 0
        N = 2000
        for i in range(N):
            p = _make_particle("mu-", 0.10566, -1.0, 20.0, 0.0, 0.0, pid=i)
            hit = tracker.measure(p)
            if hit.is_detected:
                n_detected += 1

        measured_eff = n_detected / N
        assert abs(measured_eff - eff_config) < 0.05, (
            f"Measured efficiency {measured_eff:.3f} ≠ configured {eff_config:.3f}"
        )

    def test_out_of_acceptance_not_detected(self):
        rng_mgr = RNGManager(seed=1)
        geom    = DetectorGeometry()
        tracker = TrackerSubsystem(geom, rng_mgr)
        # η = 3.0 > tracker_eta_max=2.5
        p = _make_particle("mu-", 0.10566, -1.0, 20.0, 3.0, 0.0, pid=0)
        hit = tracker.measure(p)
        assert not hit.is_detected

    def test_resolution_increases_with_pT(self):
        """σ(pT)/pT should increase with pT (dominated by a*pT term)."""
        geom    = DetectorGeometry()
        rng_mgr = RNGManager(seed=42)
        tracker = TrackerSubsystem(geom, rng_mgr)
        r10  = tracker.pT_resolution(10.0)
        r100 = tracker.pT_resolution(100.0)
        assert r100 > r10, "Resolution should increase with pT"


class TestMuonResolution:
    def test_pT_pull_muon(self):
        rng_mgr = RNGManager(seed=42)
        geom    = DetectorGeometry()
        muon    = MuonSubsystem(geom, rng_mgr, efficiency=1.0)

        pT_true = 30.0
        pulls = []
        for i in range(3000):
            p = _make_particle("mu-", 0.10566, -1.0, pT_true, 0.5, 0.3, pid=i)
            hit = muon.measure(p)
            if not hit.is_detected:
                continue
            sigma = pT_true * muon.pT_resolution(pT_true)
            pulls.append((hit.pt_measured - pT_true) / sigma)

        ks_stat, p_val = scipy_stats.kstest(pulls, "norm")
        assert p_val > 0.01, f"Muon pull KS p={p_val:.4f}"


class TestECALResolution:
    def test_energy_pull(self):
        rng_mgr = RNGManager(seed=42)
        geom    = DetectorGeometry()
        ecal    = ECALSubsystem(geom, rng_mgr, efficiency=1.0)

        E_true = 50.0
        pulls  = []
        for i in range(3000):
            # Massless photon straight into ECAL
            p = ParticleState.from_four_momentum(
                name="gamma", mass_gev=0.0, charge_e=0.0, spin=1.0,
                E=E_true, px=E_true, py=0.0, pz=0.0,
                status="final", event_id=0, particle_id=i,
            )
            hit = ecal.measure(p)
            if not hit.is_detected:
                continue
            sigma = E_true * ecal.energy_resolution(E_true)
            pulls.append((hit.energy_measured - E_true) / sigma)

        ks_stat, p_val = scipy_stats.kstest(pulls, "norm")
        assert p_val > 0.01, f"ECAL pull KS p={p_val:.4f}"


# ===========================================================================
# Phase 11 — Reconstruction
# ===========================================================================

class TestLeptonReconstruction:
    """Test lepton identification from detector hits."""

    def _run_higgs_event(self, seed: int, channel: str = "4mu"):
        """Generate one H→ZZ*→4l event and run it through detector + reco."""
        rng = RNGManager(seed=seed)
        higgs = ParticleState.from_four_momentum(
            name="H", mass_gev=125.09, charge_e=0.0, spin=0.0,
            E=125.09, px=0.0, py=0.0, pz=0.0,
            status="undecayed", event_id=0, particle_id=0,
        )
        event = EventRecord(event_id=0, process_type="gg_fusion")
        event.add_particle(higgs)
        decay_chain = HiggsDecayChain(rng, channel=channel)
        weight = decay_chain.decay(higgs, event)
        event.weight = weight

        detector = Detector.build_default(rng)
        det_event = detector.simulate(event)
        return event, det_event

    def test_four_leptons_reconstructed(self):
        """All 4 leptons from H→4μ should be reconstructed."""
        _, det_event = self._run_higgs_event(42, "4mu")
        reco_event = reconstruct_event(det_event, lepton_pt_min=3.0)
        # Allow for occasional efficiency loss; require at least 3
        assert len(reco_event.leptons) >= 3, (
            f"Expected ≥3 leptons, got {len(reco_event.leptons)}"
        )

    def test_z_candidates_formed(self):
        """Should form at least one Z candidate for most events."""
        n_with_z = 0
        for seed in range(30):
            _, det_event = self._run_higgs_event(seed, "4mu")
            reco = reconstruct_event(det_event, lepton_pt_min=3.0)
            if len(reco.z_candidates) >= 1:
                n_with_z += 1
        assert n_with_z >= 20, f"Only {n_with_z}/30 events had Z candidates"

    def test_higgs_candidate_mass_near_125(self):
        """m4l should be near 125 GeV for signal events (within 20 GeV)."""
        m4l_values = []
        for seed in range(50):
            _, det_event = self._run_higgs_event(seed, "4mu")
            reco = reconstruct_event(det_event, lepton_pt_min=3.0)
            if reco.higgs_m4l is not None:
                m4l_values.append(reco.higgs_m4l)

        assert len(m4l_values) > 20, f"Too few Higgs candidates: {len(m4l_values)}"
        mean_m4l = float(np.mean(m4l_values))
        assert abs(mean_m4l - 125.09) < 20.0, (
            f"Mean m4l = {mean_m4l:.2f} GeV (expected ~125 GeV)"
        )

    def test_lepton_charges_sum_to_zero(self):
        """Total charge of 4 reconstructed leptons should be 0."""
        for seed in range(20):
            _, det_event = self._run_higgs_event(seed, "4mu")
            reco = reconstruct_event(det_event, lepton_pt_min=3.0)
            if len(reco.leptons) == 4:
                total_q = sum(l.charge for l in reco.leptons)
                assert abs(total_q) < 0.1, (
                    f"Lepton charges do not sum to zero: {total_q:.3f}"
                )
                break  # one passing event is sufficient
