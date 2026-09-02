# MINI-COLLIDER

A modular, scientifically honest computational particle-physics project built in Python.

## What It Does

Computationally recreates the chain of a real high-energy particle-physics experiment:

```
Particle Acceleration → Beam Dynamics → Collision → Monte Carlo Event Generation
→ Particle Production → Particle Decay → Virtual CMS-Inspired Detector
→ Detector Response → Track/Particle Reconstruction → Four-Momentum Reconstruction
→ Invariant-Mass Analysis → Signal vs Background → Statistical Higgs Identification
```

The final result: simulate a large number of collision events and **recover a Higgs-like
signal around 125 GeV/c²** from the reconstructed data — the peak emerges from the
simulation pipeline, not from a hard-coded value.

## Physics Overview

- **Beam**: Gaussian-distributed proton beams at 14 TeV, tracked through a simplified
  FODO accelerator lattice.
- **Collision**: Parton-level model with toy PDF; partonic CM energy √ŝ sampled from
  gluon/quark momentum fractions.
- **Signal**: gg→H (gluon-gluon fusion), H→ZZ\*→4ℓ (forced decay with BR weight).
- **Background**: qq→ZZ (main irreducible background in the 4-lepton channel).
- **Detector**: CMS-inspired simplified geometry — inner tracker, ECAL, HCAL, muon system.
  Each subsystem applies physically motivated Gaussian smearing and efficiency.
- **Reconstruction**: Momentum from track curvature, lepton ID, Z candidates, Higgs candidate.
- **Analysis**: Invariant-mass histogram, Gaussian+background fit, signal significance.

## Approximations (Honest List)

| Component | This Project | Reality |
|---|---|---|
| PDF | Toy functional form | CTEQ/NNPDF multi-dimensional tables |
| Hard process | No matrix element (flat angular distribution) | Full QCD/EW matrix elements |
| Parton shower | Not implemented | Pythia/Herwig multi-particle radiation |
| Hadronisation | Not implemented | Quark → hadron jets |
| Underlying event | Not implemented | Multi-parton interactions |
| Detector geometry | Simplified barrel/endcap η bins | 3D segmented volumes |
| Track reconstruction | Analytic pT = 0.3·B·r | Full Kalman filter |
| Lepton isolation | Not implemented | Relative isolation cone |
| Trigger | Not implemented | L1+HLT multi-level system |
| Pile-up | Not implemented | ~140 simultaneous pp interactions |

## Installation

```bash
cd mini-collider
pip install -e ".[dev]"
```

## Run

```bash
python run_simulation.py
```

Plots are saved to `output/`.

## Tests

```bash
pytest
```

## Package Structure

```
mini_collider/
├── particles/       # ParticleState, EventRecord, PDG data
├── fields/          # Electromagnetic fields
├── forces/          # Lorentz force
├── integrators/     # Euler, RK4
├── accelerator/     # Beamline lattice elements
├── beam/            # Multi-particle beam model
├── collision/       # Collision kinematics, parton model
├── monte_carlo/     # RNG, phase space, event generator
├── interactions/    # Hard processes (gg→H, qq→ZZ)
├── decays/          # Decay engine, branching ratios
├── detector/        # Virtual detector subsystems
├── reconstruction/  # Track, lepton, Z, Higgs reconstruction
├── analysis/        # Histograms, fitting, significance
└── visualization/   # All plots
```

## Scientific Honesty

This is a student-level computational experiment. It is internally consistent and
quantitatively testable, but it does **not** reproduce CMS performance, LHC beam optics,
or full Standard Model matrix elements. Every approximation is named and documented.
