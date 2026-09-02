"""
Tests for Phase 1 — Particle Data Model.

Covers:
  - PDG data lookup (library + fallback)
  - ParticleState construction and properties
  - EventRecord management and decay-tree traversal
  - Conservation-law checkers
"""

import math
import numpy as np
import pytest

from mini_collider.particles.pdg_data import PDGData, get_pdg, STABLE_IN_DETECTOR
from mini_collider.particles.particle_state import ParticleState
from mini_collider.particles.event_record import EventRecord
from mini_collider.particles.conservation import (
    check_four_momentum_conservation,
    check_charge_conservation,
    check_event_conservation,
)


# ===========================================================================
# PDGData tests
# ===========================================================================

class TestPDGData:
    def setup_method(self):
        self.pdg = PDGData()

    def test_higgs_mass(self):
        h = self.pdg.get("H")
        assert abs(h.mass_gev - 125.09) < 0.01

    def test_higgs_width(self):
        h = self.pdg.get("H")
        assert abs(h.width_gev - 4.07e-3) < 1e-4

    def test_z_boson(self):
        z = self.pdg.get("Z")
        assert abs(z.mass_gev - 91.1876) < 0.01

    def test_electron_properties(self):
        e = self.pdg.get("e-")
        assert abs(e.mass_gev - 0.000511) < 1e-6
        assert e.charge_e == -1.0

    def test_muon_charge(self):
        mu = self.pdg.get("mu-")
        assert mu.charge_e == -1.0

    def test_antimuon_charge(self):
        mu = self.pdg.get("mu+")
        assert mu.charge_e == +1.0

    def test_proton_properties(self):
        p = self.pdg.get("p")
        assert abs(p.mass_gev - 0.93827) < 1e-4
        assert p.charge_e == +1.0

    def test_photon_massless(self):
        gamma = self.pdg.get("gamma")
        assert gamma.mass_gev == 0.0

    def test_higgs_not_stable(self):
        h = self.pdg.get("H")
        assert not h.is_stable

    def test_electron_stable(self):
        e = self.pdg.get("e-")
        assert e.is_stable

    def test_stable_in_detector_set(self):
        assert "e-" in STABLE_IN_DETECTOR
        assert "mu-" in STABLE_IN_DETECTOR
        assert "H" not in STABLE_IN_DETECTOR

    def test_unknown_particle_raises(self):
        with pytest.raises(KeyError):
            self.pdg.get("unicorn")

    def test_caching(self):
        h1 = self.pdg.get("H")
        h2 = self.pdg.get("H")
        assert h1 is h2  # same cached object

    def test_get_pdg_shortcut(self):
        z = get_pdg("Z")
        assert abs(z.mass_gev - 91.1876) < 0.1


# ===========================================================================
# ParticleState tests
# ===========================================================================

class TestParticleState:
    def _make_muon(self, px=10.0, py=5.0, pz=20.0):
        """Helper: muon with given 3-momentum."""
        m_mu = 0.10566  # GeV
        return ParticleState.from_mass_and_momentum(
            name="mu-",
            mass_gev=m_mu,
            charge_e=-1.0,
            spin=0.5,
            px=px, py=py, pz=pz,
        )

    def test_energy_momentum_relation(self):
        """E² = p² + m² must hold (natural units)."""
        p = self._make_muon(px=10.0, py=5.0, pz=20.0)
        m = 0.10566
        E_expected = math.sqrt(10**2 + 5**2 + 20**2 + m**2)
        assert abs(p.E - E_expected) < 1e-9

    def test_invariant_mass(self):
        """Invariant mass must equal rest mass."""
        p = self._make_muon()
        assert abs(p.invariant_mass - 0.10566) < 1e-6

    def test_transverse_momentum(self):
        p = self._make_muon(px=3.0, py=4.0, pz=0.0)
        assert abs(p.pT - 5.0) < 1e-9

    def test_massless_particle_energy(self):
        """Photon: E = |p|."""
        gamma = ParticleState.from_mass_and_momentum(
            name="gamma", mass_gev=0.0, charge_e=0.0, spin=1.0,
            px=10.0, py=0.0, pz=0.0,
        )
        assert abs(gamma.E - 10.0) < 1e-9
        assert abs(gamma.invariant_mass) < 1e-9

    def test_eta_along_z_axis(self):
        """Particle going straight along +z: η → +∞ (very large)."""
        p = ParticleState.from_mass_and_momentum(
            name="e-", mass_gev=0.000511, charge_e=-1.0, spin=0.5,
            px=0.0, py=0.0, pz=100.0,
        )
        assert p.eta > 5.0  # should be very large for beam-line particle

    def test_eta_transverse(self):
        """Particle going perpendicular to beam: η ≈ 0."""
        p = ParticleState.from_mass_and_momentum(
            name="e-", mass_gev=0.000511, charge_e=-1.0, spin=0.5,
            px=100.0, py=0.0, pz=0.0,
        )
        assert abs(p.eta) < 0.01

    def test_phi(self):
        p = ParticleState.from_mass_and_momentum(
            name="e-", mass_gev=0.000511, charge_e=-1.0, spin=0.5,
            px=1.0, py=0.0, pz=0.0,
        )
        assert abs(p.phi) < 1e-9  # pointing along +x: φ = 0

    def test_phi_negative_y(self):
        p = ParticleState.from_mass_and_momentum(
            name="e-", mass_gev=0.000511, charge_e=-1.0, spin=0.5,
            px=0.0, py=-1.0, pz=0.0,
        )
        assert abs(p.phi - (-math.pi / 2)) < 1e-9

    def test_gamma_factor(self):
        """For a relativistic muon, γ = E/m."""
        p = self._make_muon(px=0.0, py=0.0, pz=10.0)
        expected_gamma = p.E / 0.10566
        assert abs(p.gamma - expected_gamma) < 1e-9

    def test_from_four_momentum(self):
        """from_four_momentum should round-trip E,px,py,pz."""
        p = ParticleState.from_four_momentum(
            name="Z", mass_gev=91.1876, charge_e=0.0, spin=1.0,
            E=100.0, px=10.0, py=20.0, pz=30.0,
        )
        assert abs(p.E - 100.0) < 1e-9
        assert abs(p.px - 10.0) < 1e-9

    def test_set_four_momentum(self):
        p = self._make_muon()
        p.set_four_momentum(50.0, 10.0, 20.0, 30.0)
        assert abs(p.E - 50.0) < 1e-9

    def test_p4_vector_invariant_mass(self):
        """vector library p4 property should give same invariant mass."""
        p = self._make_muon(px=30.0, py=40.0, pz=50.0)
        v = p.p4
        assert abs(v.mass - p.invariant_mass) < 1e-6

    def test_repr(self):
        p = self._make_muon()
        r = repr(p)
        assert "mu-" in r
        assert "GeV" in r


# ===========================================================================
# EventRecord tests
# ===========================================================================

class TestEventRecord:
    def _build_higgs_decay_tree(self):
        """
        Build a minimal truth decay tree:
          H(0) → Z(1) + Z*(2)
          Z(1)  → e-(3) + e+(4)
          Z*(2) → mu-(5) + mu+(6)
        """
        ev = EventRecord(event_id=42, process_type="gg_fusion")

        # Higgs at rest
        higgs = ParticleState.from_four_momentum(
            name="H", mass_gev=125.09, charge_e=0.0, spin=0.0,
            E=125.09, px=0.0, py=0.0, pz=0.0, status="decayed",
        )
        h_id = ev.add_particle(higgs)

        # Z boson
        z1 = ParticleState.from_four_momentum(
            name="Z", mass_gev=91.1876, charge_e=0.0, spin=1.0,
            E=62.0, px=10.0, py=5.0, pz=0.0, status="decayed", parent_id=h_id,
        )
        z1_id = ev.add_particle(z1)
        higgs.child_ids.append(z1_id)

        # Z* off-shell
        z2 = ParticleState.from_four_momentum(
            name="Z", mass_gev=30.0, charge_e=0.0, spin=1.0,
            E=63.09, px=-10.0, py=-5.0, pz=0.0, status="decayed", parent_id=h_id,
        )
        z2_id = ev.add_particle(z2)
        higgs.child_ids.append(z2_id)

        # Z1 daughters
        em = ParticleState.from_four_momentum(
            name="e-", mass_gev=0.000511, charge_e=-1.0, spin=0.5,
            E=31.0, px=5.0, py=2.5, pz=0.0, status="final", parent_id=z1_id,
        )
        em_id = ev.add_particle(em)
        z1.child_ids.append(em_id)

        ep = ParticleState.from_four_momentum(
            name="e+", mass_gev=0.000511, charge_e=+1.0, spin=0.5,
            E=31.0, px=5.0, py=2.5, pz=0.0, status="final", parent_id=z1_id,
        )
        ep_id = ev.add_particle(ep)
        z1.child_ids.append(ep_id)

        # Z2 daughters
        mum = ParticleState.from_four_momentum(
            name="mu-", mass_gev=0.10566, charge_e=-1.0, spin=0.5,
            E=31.5, px=-5.0, py=-2.5, pz=0.0, status="final", parent_id=z2_id,
        )
        mum_id = ev.add_particle(mum)
        z2.child_ids.append(mum_id)

        mup = ParticleState.from_four_momentum(
            name="mu+", mass_gev=0.10566, charge_e=+1.0, spin=0.5,
            E=31.59, px=-5.0, py=-2.5, pz=0.0, status="final", parent_id=z2_id,
        )
        mup_id = ev.add_particle(mup)
        z2.child_ids.append(mup_id)

        return ev, h_id, z1_id, z2_id

    def test_event_id_assignment(self):
        ev, h_id, *_ = self._build_higgs_decay_tree()
        assert ev.particles[h_id].event_id == 42

    def test_particle_count(self):
        ev, *_ = self._build_higgs_decay_tree()
        assert len(ev) == 7  # H, Z, Z*, e-, e+, mu-, mu+

    def test_stable_final_state(self):
        ev, *_ = self._build_higgs_decay_tree()
        finals = ev.stable_final_state()
        assert len(finals) == 4

    def test_charged_leptons(self):
        ev, *_ = self._build_higgs_decay_tree()
        leptons = ev.charged_leptons()
        assert len(leptons) == 4
        charges = sorted(p.charge_e for p in leptons)
        assert charges == [-1.0, -1.0, 1.0, 1.0]

    def test_get_children(self):
        ev, h_id, *_ = self._build_higgs_decay_tree()
        children = ev.get_children(h_id)
        assert len(children) == 2
        assert all(c.name == "Z" for c in children)

    def test_get_descendants(self):
        ev, h_id, *_ = self._build_higgs_decay_tree()
        descendants = ev.get_descendants(h_id)
        assert len(descendants) == 6  # Z, Z*, e-, e+, mu-, mu+

    def test_get_ancestors(self):
        ev, h_id, z1_id, _ = self._build_higgs_decay_tree()
        # Get ancestors of the electron
        finals = [p for p in ev.stable_final_state() if p.name == "e-"]
        assert len(finals) == 1
        ancestors = ev.get_ancestors(finals[0].particle_id)
        ancestor_names = [a.name for a in ancestors]
        assert "Z" in ancestor_names
        assert "H" in ancestor_names

    def test_decay_tree_str(self):
        ev, *_ = self._build_higgs_decay_tree()
        tree = ev.decay_tree_str()
        assert "H" in tree
        assert "e-" in tree
        assert "mu+" in tree

    def test_by_name(self):
        ev, *_ = self._build_higgs_decay_tree()
        zs = ev.by_name("Z")
        assert len(zs) == 2

    def test_repr(self):
        ev, *_ = self._build_higgs_decay_tree()
        r = repr(ev)
        assert "42" in r
        assert "gg_fusion" in r


# ===========================================================================
# Conservation-law tests
# ===========================================================================

class TestConservation:
    def _make_particle(self, name, mass, charge, E, px, py, pz):
        return ParticleState.from_four_momentum(
            name=name, mass_gev=mass, charge_e=charge, spin=0.5,
            E=E, px=px, py=py, pz=pz,
        )

    def test_four_momentum_conserved(self):
        """Parent at rest → two daughters: momentum conservation holds."""
        parent = self._make_particle("Z", 91.1876, 0.0, 91.1876, 0.0, 0.0, 0.0)
        d1 = self._make_particle("e-", 0.000511, -1.0, 45.59, 30.0, 0.0, 0.0)
        d2 = self._make_particle("e+", 0.000511, +1.0, 45.59, -30.0, 0.0, 0.0)
        # Fix energies to be exactly conserved for the test
        total_p = d1.p4_array + d2.p4_array
        d2.set_four_momentum(
            parent.E - d1.E,
            parent.px - d1.px,
            parent.py - d1.py,
            parent.pz - d1.pz,
        )
        check_four_momentum_conservation([parent], [d1, d2], tol_gev=1e-6)

    def test_four_momentum_violation_detected(self):
        """Deliberately wrong daughter energy should raise AssertionError."""
        parent = self._make_particle("Z", 91.1876, 0.0, 91.1876, 0.0, 0.0, 0.0)
        d1 = self._make_particle("e-", 0.000511, -1.0, 50.0, 0.0, 0.0, 0.0)
        d2 = self._make_particle("e+", 0.000511, +1.0, 50.0, 0.0, 0.0, 0.0)
        with pytest.raises(AssertionError, match="conservation violated"):
            check_four_momentum_conservation([parent], [d1, d2], tol_gev=1e-3)

    def test_charge_conserved(self):
        parent = self._make_particle("Z", 91.1876, 0.0, 91.1876, 0.0, 0.0, 0.0)
        d1 = self._make_particle("e-", 0.000511, -1.0, 45.59, 0.0, 0.0, 0.0)
        d2 = self._make_particle("e+", 0.000511, +1.0, 45.59, 0.0, 0.0, 0.0)
        check_charge_conservation([parent], [d1, d2])

    def test_charge_violation_detected(self):
        parent = self._make_particle("Z", 91.1876, 0.0, 91.1876, 0.0, 0.0, 0.0)
        d1 = self._make_particle("e-", 0.000511, -1.0, 45.59, 0.0, 0.0, 0.0)
        d2 = self._make_particle("e-", 0.000511, -1.0, 45.59, 0.0, 0.0, 0.0)
        with pytest.raises(AssertionError, match="Charge conservation violated"):
            check_charge_conservation([parent], [d1, d2])

    def test_event_conservation_full(self):
        """Build a small event and check all vertices."""
        ev = EventRecord(event_id=1, process_type="test")

        z = ParticleState.from_four_momentum(
            name="Z", mass_gev=91.1876, charge_e=0.0, spin=1.0,
            E=91.1876, px=0.0, py=0.0, pz=0.0, status="decayed",
        )
        z_id = ev.add_particle(z)

        em = ParticleState.from_four_momentum(
            name="e-", mass_gev=0.000511, charge_e=-1.0, spin=0.5,
            E=45.59, px=30.0, py=0.0, pz=0.0, status="final", parent_id=z_id,
        )
        ep = ParticleState.from_four_momentum(
            name="e+", mass_gev=0.000511, charge_e=+1.0, spin=0.5,
            E=z.E - em.E, px=z.px - em.px, py=0.0, pz=0.0,
            status="final", parent_id=z_id,
        )
        em_id = ev.add_particle(em)
        ep_id = ev.add_particle(ep)
        z.child_ids.extend([em_id, ep_id])

        # Should not raise
        check_event_conservation(ev, tol_gev=1e-6)

    def test_event_conservation_detects_violation(self):
        """Inject a wrong daughter energy: should raise."""
        ev = EventRecord(event_id=2, process_type="test")

        z = ParticleState.from_four_momentum(
            name="Z", mass_gev=91.1876, charge_e=0.0, spin=1.0,
            E=91.1876, px=0.0, py=0.0, pz=0.0, status="decayed",
        )
        z_id = ev.add_particle(z)

        em = ParticleState.from_four_momentum(
            name="e-", mass_gev=0.000511, charge_e=-1.0, spin=0.5,
            E=50.0, px=30.0, py=0.0, pz=0.0, status="final", parent_id=z_id,
        )
        ep = ParticleState.from_four_momentum(
            name="e+", mass_gev=0.000511, charge_e=+1.0, spin=0.5,
            E=50.0, px=-30.0, py=0.0, pz=0.0, status="final", parent_id=z_id,
        )
        em_id = ev.add_particle(em)
        ep_id = ev.add_particle(ep)
        z.child_ids.extend([em_id, ep_id])

        with pytest.raises(AssertionError):
            check_event_conservation(ev, tol_gev=1e-3)
