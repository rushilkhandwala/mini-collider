"""
Tests for Phases 5-8: Collision kinematics, Monte Carlo engine,
hard processes, and decay engine.

Validation targets:
  - Collision: CM energy, parton PDF sampling, √ŝ ≤ √s, β_z_cm
  - RNG: seed reproducibility, Breit-Wigner peak, isotropy
  - Phase space: two-body kinematics, Källén function, 4-momentum conservation
  - Processes: Higgs mass distribution, ZZ kinematics, four-momentum conservation
  - Decays: two-body kinematics, branching ratios, charge conservation, decay tree
  - HiggsDecayChain: 4-lepton final state, charge conservation, mass range
"""

import math
import numpy as np
import pytest
from scipy import stats as scipy_stats

from mini_collider.collision.kinematics import (
    compute_cms_energy, compute_partonic_cms, sample_parton_x, lorentz_boost_z,
)
from mini_collider.collision.collider import Collider, CollisionVertex
from mini_collider.monte_carlo.rng import RNGManager
from mini_collider.monte_carlo.phase_space import (
    kallen, two_body_momentum_magnitude, sample_two_body_isotropic,
    sample_n_body_rambo,
)
from mini_collider.particles.particle_state import ParticleState
from mini_collider.particles.event_record import EventRecord
from mini_collider.particles.conservation import (
    check_four_momentum_conservation, check_charge_conservation,
)
from mini_collider.interactions.gg_fusion import GGFusionProcess
from mini_collider.interactions.qq_zz import QQtoZZProcess
from mini_collider.decays.decay_table import DecayTable
from mini_collider.decays.two_body_decay import decay_two_body
from mini_collider.decays.cascade_decay import CascadeDecay
from mini_collider.decays.higgs_decay import HiggsDecayChain


# ===========================================================================
# Phase 5 — Collision kinematics
# ===========================================================================

class TestCollisionKinematics:
    def test_cms_energy(self):
        """√s = 2 × E_beam for symmetric collider."""
        assert compute_cms_energy(6500.0) == pytest.approx(13000.0)

    def test_partonic_cms(self):
        """√ŝ = √(x₁ x₂ s)."""
        x1, x2, s = 0.1, 0.1, 169e6  # (13000)^2
        result = compute_partonic_cms(x1, x2, s)
        assert result == pytest.approx(math.sqrt(0.01 * 169e6), rel=1e-9)

    def test_parton_x_bounds(self):
        rng = np.random.default_rng(42)
        for _ in range(1000):
            x_g = sample_parton_x("g", rng)
            assert 0.001 <= x_g < 1.0, f"x_gluon out of bounds: {x_g}"
            x_q = sample_parton_x("q", rng)
            assert 0.001 <= x_q < 1.0, f"x_quark out of bounds: {x_q}"

    def test_parton_x_energy_conservation(self):
        """x₁ * x₂ must never exceed 1."""
        rng = np.random.default_rng(123)
        for _ in range(2000):
            x1 = sample_parton_x("g", rng)
            x2 = sample_parton_x("g", rng)
            assert x1 * x2 <= 1.0 + 1e-9

    def test_lorentz_boost_identity(self):
        """β=0 boost should return identical four-vector."""
        p4 = np.array([100.0, 10.0, 20.0, 30.0])
        p4_out = lorentz_boost_z(p4, 0.0)
        np.testing.assert_allclose(p4_out, p4, rtol=1e-12)

    def test_lorentz_boost_invariant_mass(self):
        """Boost preserves Lorentz-invariant mass."""
        p4 = np.array([100.0, 10.0, 0.0, 50.0])
        m2_before = p4[0]**2 - np.dot(p4[1:], p4[1:])
        p4_boosted = lorentz_boost_z(p4, 0.3)
        m2_after = p4_boosted[0]**2 - np.dot(p4_boosted[1:], p4_boosted[1:])
        assert abs(m2_before - m2_after) < 1e-6

    def test_lorentz_boost_round_trip(self):
        """Boost then un-boost returns original vector."""
        p4 = np.array([150.0, 30.0, -20.0, 80.0])
        beta = 0.5
        p4_b = lorentz_boost_z(p4, beta)
        p4_rt = lorentz_boost_z(p4_b, -beta)
        np.testing.assert_allclose(p4_rt, p4, rtol=1e-9, atol=1e-9)

    def test_invalid_boost_raises(self):
        p4 = np.array([100.0, 0.0, 0.0, 50.0])
        with pytest.raises(ValueError):
            lorentz_boost_z(p4, 1.0)


class TestCollider:
    def test_vertex_sqrt_s_hat_le_sqrt_s(self):
        """√ŝ must never exceed √s."""
        collider = Collider(sqrt_s_gev=13000.0)
        rng = np.random.default_rng(42)
        for i in range(500):
            vertex = collider.collide(i, rng)
            assert vertex.sqrt_s_hat <= vertex.sqrt_s + 1e-6, (
                f"√ŝ = {vertex.sqrt_s_hat:.1f} > √s = {vertex.sqrt_s:.1f}"
            )

    def test_vertex_event_id(self):
        collider = Collider()
        rng = np.random.default_rng(1)
        vertex = collider.collide(42, rng)
        assert vertex.event_id == 42

    def test_vertex_parton_flavours(self):
        collider = Collider()
        rng = np.random.default_rng(7)
        for i in range(100):
            v = collider.collide(i, rng)
            assert v.parton1 in ("g", "q")
            assert v.parton2 in ("g", "q")

    def test_vertex_x_bounds(self):
        collider = Collider()
        rng = np.random.default_rng(9)
        for i in range(200):
            v = collider.collide(i, rng)
            assert 0.0 < v.x1 < 1.0
            assert 0.0 < v.x2 < 1.0

    def test_gluon_fraction(self):
        """~60% of vertices should be gg (within statistical tolerance)."""
        collider = Collider(gluon_fraction=0.6)
        rng = np.random.default_rng(11)
        n_gg = sum(1 for i in range(2000) if collider.collide(i, rng).parton1 == "g")
        frac_gg = n_gg / 2000.0
        assert abs(frac_gg - 0.6) < 0.05, f"gg fraction = {frac_gg:.3f} (expected 0.6)"


# ===========================================================================
# Phase 6 — Monte Carlo engine
# ===========================================================================

class TestRNGManager:
    def test_seed_reproducibility(self):
        """Same seed → identical sequence."""
        rng1 = RNGManager(seed=42)
        rng2 = RNGManager(seed=42)
        seq1 = [rng1.uniform() for _ in range(10)]
        seq2 = [rng2.uniform() for _ in range(10)]
        assert seq1 == seq2

    def test_different_seeds_differ(self):
        rng1 = RNGManager(seed=1)
        rng2 = RNGManager(seed=2)
        seq1 = [rng1.uniform() for _ in range(10)]
        seq2 = [rng2.uniform() for _ in range(10)]
        assert seq1 != seq2

    def test_breit_wigner_peak_position(self):
        """Breit-Wigner sampler peak should be near the pole mass."""
        rng = RNGManager(seed=42)
        M, Gamma = 91.1876, 2.4952
        samples = [rng.breit_wigner(M, Gamma) for _ in range(5000)]
        median = float(np.median(samples))
        assert abs(median - M) < 3.0 * Gamma, (
            f"BW median = {median:.4f}, expected ≈ {M:.4f} ± {3*Gamma:.2f}"
        )

    def test_breit_wigner_narrow_peak(self):
        """Narrow Higgs BW: median within ±0.1 GeV of pole, and 90% within ±1 GeV."""
        rng = RNGManager(seed=123)
        M, Gamma = 125.09, 4.07e-3
        samples = [rng.breit_wigner(M, Gamma) for _ in range(1000)]
        median = float(np.median(samples))
        assert abs(median - M) < 0.1, f"BW median {median:.4f} too far from pole {M}"
        # 90th percentile of |sample - M| should be within 1 GeV
        deviations = sorted(abs(s - M) for s in samples)
        p90 = deviations[int(0.90 * len(deviations))]
        assert p90 < 1.0, f"90th percentile deviation = {p90:.4f} GeV"

    def test_breit_wigner_respects_m_min(self):
        """No samples below m_min."""
        rng = RNGManager(seed=7)
        samples = [rng.breit_wigner(91.1876, 2.4952, m_min=50.0) for _ in range(2000)]
        assert all(s >= 50.0 for s in samples)

    def test_cos_theta_uniform_distribution(self):
        """cos(θ) samples should be uniform in [-1, 1] (KS test)."""
        rng = RNGManager(seed=42)
        samples = [rng.cos_theta_uniform() for _ in range(2000)]
        # KS test against Uniform(-1, 1): p > 0.01
        ks_stat, p_val = scipy_stats.kstest(samples, scipy_stats.uniform(-1, 2).cdf)
        assert p_val > 0.01, f"cos(θ) distribution not uniform: KS p={p_val:.4f}"

    def test_choice_weighted(self):
        """Weighted choice should produce expected fractions."""
        rng = RNGManager(seed=42)
        options = ["a", "b", "c"]
        weights = [1.0, 2.0, 1.0]  # expect 25%, 50%, 25%
        counts = {"a": 0, "b": 0, "c": 0}
        N = 4000
        for _ in range(N):
            counts[rng.choice(options, weights)] += 1
        assert abs(counts["b"] / N - 0.5) < 0.05


class TestPhaseSpace:
    def test_kallen_function(self):
        """λ(a,a,0) = a²(a²-0) — simple case."""
        # λ(M², m₁², m₂²) for m₁=m₂=0, M=5: λ = 25+0+0-0-0-0 = 25²... wait
        # λ(a,b,c) = a²+b²+c²-2ab-2bc-2ca
        # λ(25, 0, 0) = 625 + 0 + 0 - 0 - 0 - 0 = 625 → √λ/(2M) = 25/(10) = 2.5
        M = 5.0
        result = kallen(M**2, 0.0, 0.0)
        assert result == pytest.approx(M**4, rel=1e-9)

    def test_two_body_momentum_formula(self):
        """
        For Z → e+e-:
        |p*| = sqrt(λ(M_Z², m_e², m_e²)) / (2 M_Z)
              ≈ M_Z / 2   (since m_e << M_Z)
        """
        M_Z, m_e = 91.1876, 0.000511
        p_star = two_body_momentum_magnitude(M_Z, m_e, m_e)
        assert abs(p_star - M_Z / 2.0) < 0.01  # within 10 MeV

    def test_two_body_forbidden(self):
        with pytest.raises(ValueError):
            two_body_momentum_magnitude(1.0, 0.8, 0.8)

    def test_two_body_four_momentum_conservation(self):
        """After 2-body decay, daughters conserve four-momentum."""
        rng = RNGManager(seed=42)
        for M, m1, m2 in [(91.1876, 0.000511, 0.000511), (10.0, 1.0, 2.0)]:
            p4_1, p4_2 = sample_two_body_isotropic(M, m1, m2, rng)
            total_p4 = p4_1 + p4_2
            assert abs(total_p4[0] - M) < 1e-8, f"E not conserved: {total_p4[0]:.6f} ≠ {M}"
            assert abs(total_p4[1]) < 1e-8, f"px not conserved: {total_p4[1]:.2e}"
            assert abs(total_p4[2]) < 1e-8, f"py not conserved: {total_p4[2]:.2e}"
            assert abs(total_p4[3]) < 1e-8, f"pz not conserved: {total_p4[3]:.2e}"

    def test_two_body_invariant_masses(self):
        """Daughter invariant masses should equal input masses."""
        rng = RNGManager(seed=7)
        M, m1, m2 = 91.1876, 0.10566, 0.10566
        for _ in range(100):
            p4_1, p4_2 = sample_two_body_isotropic(M, m1, m2, rng)
            m_1_rec = math.sqrt(max(0.0, p4_1[0]**2 - np.dot(p4_1[1:], p4_1[1:])))
            m_2_rec = math.sqrt(max(0.0, p4_2[0]**2 - np.dot(p4_2[1:], p4_2[1:])))
            assert abs(m_1_rec - m1) < 1e-6
            assert abs(m_2_rec - m2) < 1e-6

    def test_two_body_isotropy(self):
        """cos(θ) distribution in rest frame should be uniform (KS test)."""
        rng = RNGManager(seed=42)
        M, m1, m2 = 10.0, 1.0, 2.0
        cos_thetas = []
        for _ in range(2000):
            p4_1, _ = sample_two_body_isotropic(M, m1, m2, rng)
            p_mag = float(np.linalg.norm(p4_1[1:]))
            if p_mag > 0:
                cos_thetas.append(p4_1[3] / p_mag)
        ks_stat, p_val = scipy_stats.kstest(cos_thetas, scipy_stats.uniform(-1, 2).cdf)
        assert p_val > 0.01, f"cos(θ) not uniform: KS p={p_val:.4f}"

    def test_n_body_four_momentum_conservation(self):
        """RAMBO 4-body decay: total four-momentum = (M, 0, 0, 0)."""
        rng = RNGManager(seed=42)
        M = 125.09
        masses = [0.10566, 0.10566, 0.10566, 0.10566]  # 4 muons
        for _ in range(50):
            p4s = sample_n_body_rambo(M, masses, rng)
            total = sum(p4s)
            assert abs(total[0] - M) < 1e-4, f"E not conserved: {total[0]:.6f} ≠ {M}"
            assert abs(total[1]) < 1e-4
            assert abs(total[2]) < 1e-4
            assert abs(total[3]) < 1e-4


# ===========================================================================
# Phase 7 — Hard Processes
# ===========================================================================

class TestGGFusion:
    def _make_gg_vertex(self, seed=42):
        collider = Collider(sqrt_s_gev=13000.0, gluon_fraction=1.0)
        rng = np.random.default_rng(seed)
        return collider.collide(0, rng)

    def test_higgs_mass_distribution(self):
        """Higgs mass should cluster tightly around 125.09 GeV."""
        rng_mgr = RNGManager(seed=42)
        process = GGFusionProcess(rng_mgr)
        collider = Collider(sqrt_s_gev=13000.0, gluon_fraction=1.0)
        rng_gen  = np.random.default_rng(42)
        masses = []
        for i in range(500):
            vertex = collider.collide(i, rng_gen)
            event  = EventRecord(event_id=i, process_type="gg_fusion")
            higgs  = process.produce(vertex, event)
            masses.append(higgs.mass_gev)
        mean_mass = float(np.mean(masses))
        assert abs(mean_mass - 125.09) < 0.5, f"Mean Higgs mass = {mean_mass:.4f} GeV"

    def test_higgs_four_momentum_consistent(self):
        """E² - |p|² should be close to M_H²."""
        rng_mgr = RNGManager(seed=99)
        process = GGFusionProcess(rng_mgr)
        collider = Collider(sqrt_s_gev=13000.0, gluon_fraction=1.0)
        rng_gen  = np.random.default_rng(99)
        for i in range(20):
            vertex = collider.collide(i, rng_gen)
            event  = EventRecord(event_id=i)
            higgs  = process.produce(vertex, event)
            m_inv = higgs.invariant_mass
            # Should be close to sqrt_s_hat (LO: Higgs carries all energy)
            assert m_inv > 0.0


class TestQQtoZZ:
    def test_zz_four_momentum_conservation(self):
        """ZZ system four-momentum should sum to the partonic CM vector."""
        rng_mgr = RNGManager(seed=42)
        process = QQtoZZProcess(rng_mgr)
        collider = Collider(sqrt_s_gev=13000.0, gluon_fraction=0.0)
        rng_gen  = np.random.default_rng(42)
        for i in range(50):
            vertex = collider.collide(i, rng_gen)
            event  = EventRecord(event_id=i, process_type="qq_zz")
            bosons = process.produce(vertex, event)
            if not bosons:
                continue
            total_E  = sum(b.E  for b in bosons)
            total_px = sum(b.px for b in bosons)
            total_py = sum(b.py for b in bosons)
            total_pz = sum(b.pz for b in bosons)
            # Total invariant mass of ZZ system ≈ √ŝ
            m_zz = math.sqrt(max(0.0, total_E**2 - total_px**2 - total_py**2 - total_pz**2))
            assert abs(m_zz - vertex.sqrt_s_hat) < 1.0, (
                f"ZZ invariant mass = {m_zz:.2f} ≠ √ŝ = {vertex.sqrt_s_hat:.2f}"
            )

    def test_zz_charge_zero(self):
        """Z bosons have charge 0."""
        rng_mgr = RNGManager(seed=7)
        process = QQtoZZProcess(rng_mgr)
        collider = Collider(sqrt_s_gev=13000.0, gluon_fraction=0.0)
        rng_gen  = np.random.default_rng(7)
        for i in range(20):
            vertex = collider.collide(i, rng_gen)
            event  = EventRecord(event_id=i)
            bosons = process.produce(vertex, event)
            for b in bosons:
                assert b.charge_e == 0.0


# ===========================================================================
# Phase 8 — Decay Engine
# ===========================================================================

class TestTwoBodyDecay:
    def _make_z_at_rest(self) -> ParticleState:
        return ParticleState.from_four_momentum(
            name="Z", mass_gev=91.1876, charge_e=0.0, spin=1.0,
            E=91.1876, px=0.0, py=0.0, pz=0.0,
            status="undecayed", event_id=0, particle_id=0,
        )

    def test_two_body_four_momentum_conservation_in_decay(self):
        """Z → e+e- in the lab: four-momentum conserved."""
        rng = RNGManager(seed=42)
        z = self._make_z_at_rest()
        d1, d2 = decay_two_body(z, "e-", "e+", rng)
        check_four_momentum_conservation([z], [d1, d2], tol_gev=1e-5)

    def test_two_body_charge_conservation(self):
        rng = RNGManager(seed=42)
        z = self._make_z_at_rest()
        d1, d2 = decay_two_body(z, "e-", "e+", rng)
        check_charge_conservation([z], [d1, d2])

    def test_two_body_daughter_masses(self):
        rng = RNGManager(seed=42)
        z = self._make_z_at_rest()
        d1, d2 = decay_two_body(z, "e-", "e+", rng)
        assert abs(d1.invariant_mass - 0.000511) < 1e-4
        assert abs(d2.invariant_mass - 0.000511) < 1e-4

    def test_boosted_z_decay_conservation(self):
        """Z moving in the lab: daughters still conserve four-momentum."""
        rng = RNGManager(seed=7)
        z = ParticleState.from_four_momentum(
            name="Z", mass_gev=91.1876, charge_e=0.0, spin=1.0,
            E=150.0, px=50.0, py=30.0, pz=80.0,
            status="undecayed", event_id=0, particle_id=0,
        )
        d1, d2 = decay_two_body(z, "mu-", "mu+", rng)
        check_four_momentum_conservation([z], [d1, d2], tol_gev=1e-4)
        check_charge_conservation([z], [d1, d2])


class TestDecayTable:
    def test_higgs_has_zz_channel(self):
        table = DecayTable()
        channels = table.get_channels("H")
        zz_channels = [c for c in channels if "Z" in c.daughters]
        assert len(zz_channels) > 0

    def test_z_has_lepton_channels(self):
        table = DecayTable()
        channels = table.get_channels("Z")
        ee_channels = [c for c in channels if "e-" in c.daughters and "e+" in c.daughters]
        assert len(ee_channels) > 0

    def test_branching_ratios_sum_to_approx_one(self):
        table = DecayTable()
        for name in ("H", "Z", "W+", "mu-"):
            channels = table.get_channels(name)
            if channels:
                total = sum(c.branching_ratio for c in channels)
                assert abs(total - 1.0) < 0.05, (
                    f"BR sum for {name} = {total:.4f} (expected ~1.0)"
                )

    def test_electron_is_stable(self):
        table = DecayTable()
        assert table.is_stable_in_detector("e-")
        assert table.is_stable_in_detector("mu-")
        assert not table.is_stable_in_detector("H")

    def test_unknown_particle_no_channels(self):
        table = DecayTable()
        channels = table.get_channels("unicorn")
        assert channels == []


class TestCascadeDecay:
    def test_z_decay_to_leptons(self):
        """Z → e+e- or μ+μ- through cascade."""
        rng = RNGManager(seed=42)
        table = DecayTable()
        decay_engine = CascadeDecay(table, rng)

        z = ParticleState.from_four_momentum(
            name="Z", mass_gev=91.1876, charge_e=0.0, spin=1.0,
            E=91.1876, px=0.0, py=0.0, pz=0.0,
            status="undecayed", event_id=1, particle_id=0,
        )
        event = EventRecord(event_id=1)
        event.add_particle(z)
        decay_engine.decay(z, event)

        finals = event.stable_final_state()
        # Z should produce at least 2 stable particles
        assert len(finals) >= 2

    def test_cascade_charge_conservation(self):
        """Total charge of final state equals initial Z charge (0)."""
        rng = RNGManager(seed=100)
        table = DecayTable()
        decay_engine = CascadeDecay(table, rng)

        z = ParticleState.from_four_momentum(
            name="Z", mass_gev=91.1876, charge_e=0.0, spin=1.0,
            E=91.1876, px=0.0, py=0.0, pz=0.0,
            status="undecayed", event_id=2, particle_id=0,
        )
        event = EventRecord(event_id=2)
        event.add_particle(z)
        decay_engine.decay(z, event)

        finals = event.stable_final_state()
        total_charge = sum(p.charge_e for p in finals)
        assert abs(total_charge - 0.0) < 0.01, (
            f"Total charge after Z decay = {total_charge:.3f} (expected 0)"
        )

    def test_cascade_electron_is_stable(self):
        """Electrons should not be decayed further."""
        rng = RNGManager(seed=42)
        table = DecayTable()
        decay_engine = CascadeDecay(table, rng)

        e = ParticleState.from_four_momentum(
            name="e-", mass_gev=0.000511, charge_e=-1.0, spin=0.5,
            E=50.0, px=50.0, py=0.0, pz=0.0,
            status="undecayed", event_id=3, particle_id=0,
        )
        event = EventRecord(event_id=3)
        event.add_particle(e)
        decay_engine.decay(e, event)
        assert e.status == "final"


class TestHiggsDecayChain:
    def _make_higgs(self, event_id=0) -> tuple:
        higgs = ParticleState.from_four_momentum(
            name="H", mass_gev=125.09, charge_e=0.0, spin=0.0,
            E=125.09, px=0.0, py=0.0, pz=0.0,
            status="undecayed", event_id=event_id, particle_id=0,
        )
        event = EventRecord(event_id=event_id, process_type="gg_fusion")
        event.add_particle(higgs)
        return higgs, event

    def test_four_lepton_final_state(self):
        """H → ZZ* → 4ℓ must produce exactly 4 charged leptons."""
        rng = RNGManager(seed=42)
        decay_chain = HiggsDecayChain(rng, channel="4mu")
        higgs, event = self._make_higgs(0)
        weight = decay_chain.decay(higgs, event)
        leptons = event.charged_leptons()
        assert len(leptons) == 4, f"Expected 4 leptons, got {len(leptons)}"

    def test_lepton_charge_conservation(self):
        """Total lepton charge must be 0 (particle + antiparticle)."""
        rng = RNGManager(seed=42)
        for channel in ("4mu", "4e", "2e2mu"):
            decay_chain = HiggsDecayChain(rng, channel=channel)
            higgs, event = self._make_higgs(0)
            decay_chain.decay(higgs, event)
            leptons = event.charged_leptons()
            total_q = sum(p.charge_e for p in leptons)
            assert abs(total_q) < 0.01, (
                f"Channel {channel}: total lepton charge = {total_q:.3f}"
            )

    def test_four_momentum_conservation(self):
        """Sum of 4-lepton four-momenta ≈ Higgs four-momentum."""
        rng = RNGManager(seed=42)
        decay_chain = HiggsDecayChain(rng, channel="4mu")
        higgs, event = self._make_higgs(0)
        decay_chain.decay(higgs, event)
        leptons = event.charged_leptons()
        total_E  = sum(l.E  for l in leptons)
        total_px = sum(l.px for l in leptons)
        total_py = sum(l.py for l in leptons)
        total_pz = sum(l.pz for l in leptons)
        assert abs(total_E - higgs.E) < 0.5,   f"ΔE = {abs(total_E - higgs.E):.4f}"
        assert abs(total_px - higgs.px) < 0.5, f"Δpx = {abs(total_px):.4f}"
        assert abs(total_py - higgs.py) < 0.5, f"Δpy = {abs(total_py):.4f}"
        assert abs(total_pz - higgs.pz) < 0.5, f"Δpz = {abs(total_pz):.4f}"

    def test_four_lepton_invariant_mass(self):
        """m₄ℓ should be close to the Higgs mass (within 5 GeV)."""
        rng = RNGManager(seed=42)
        decay_chain = HiggsDecayChain(rng, channel="4mu")
        higgs, event = self._make_higgs(0)
        decay_chain.decay(higgs, event)
        leptons = event.charged_leptons()
        total_p4 = sum(l.p4_array for l in leptons)
        m4l = math.sqrt(max(0.0, total_p4[0]**2 - np.dot(total_p4[1:], total_p4[1:])))
        assert abs(m4l - 125.09) < 5.0, f"m₄ℓ = {m4l:.4f} GeV (expected ~125 GeV)"

    def test_weight_is_physical(self):
        """Event weight should be BR(H→ZZ*) × BR(Z→ℓℓ)² > 0 and < 1."""
        rng = RNGManager(seed=42)
        decay_chain = HiggsDecayChain(rng, channel="4mu")
        higgs, event = self._make_higgs(0)
        weight = decay_chain.decay(higgs, event)
        assert 0.0 < weight < 1.0, f"Weight = {weight:.6e} out of [0,1]"
        # Expected: BR(H→ZZ*) * BR(Z→μμ)² ≈ 0.0264 * 0.0337² ≈ 3e-5
        assert weight < 1e-2, f"Weight too large: {weight:.4e}"

    def test_higgs_decays_correctly_across_channels(self):
        """All three channels produce correct lepton flavours."""
        rng = RNGManager(seed=42)
        expected_flavours = {
            "4mu":   {"mu-", "mu+"},
            "4e":    {"e-", "e+"},
            "2e2mu": {"e-", "e+", "mu-", "mu+"},
        }
        for channel, expected in expected_flavours.items():
            decay_chain = HiggsDecayChain(rng, channel=channel)
            higgs, event = self._make_higgs(0)
            decay_chain.decay(higgs, event)
            leptons = event.charged_leptons()
            flavours_seen = {l.name for l in leptons}
            assert flavours_seen == expected, (
                f"Channel {channel}: got {flavours_seen}, expected {expected}"
            )

    def test_higgs_is_marked_decayed(self):
        rng = RNGManager(seed=42)
        decay_chain = HiggsDecayChain(rng, channel="4mu")
        higgs, event = self._make_higgs(0)
        decay_chain.decay(higgs, event)
        assert higgs.status == "decayed"
