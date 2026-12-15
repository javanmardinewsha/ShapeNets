# ShapeNets microscopy

Reproduction code for *ShapeNets: Physically Informed Image Analysis from Atomic Lattices to Ferroelectric Domains and Nanoparticles*. The four V6 cases are BFO, graphene, PZT, and particles. The table separates archived paper results, fresh training, and software checks. See [execution records](docs/EXECUTION_STATUS.md) before comparing numbers.

| Case | Notebook | Main paper outputs |
|---|---|---|
| Sm-doped BFO | [Full workflow](notebooks/01_bfo_full.ipynb), [controlled implementation check](notebooks/00_bfo_verification.ipynb) | Cell displacement and lattice-order maps (Figures 2–3) |
| Graphene | [Graphene ShapeNet](notebooks/Graphene_ShapeNet.ipynb) | Ring classes, candidate 5–7 pairs, reconstructed sites, orientation and deformation (Figure 4 and Figure S5) |
| PZT phase | [Trajectory lithography](notebooks/05_pzt_phase.ipynb) | Learned stripe axes, widths and pitch, with FFT/profile comparisons (Figure 5) |
| PZT amplitude | [Amplitude survey](notebooks/02_pzt_domains.ipynb) | Class support followed by separate spectral, profile and contour estimates (Section S3) |
| Nanoparticles | [Particles](notebooks/04_particles.ipynb) | Four classes, masked geometry, and simulated shape transitions (Figures 6–7) |

## Run a case

Use the case-specific environment for [graphene](environments/requirements-graphene.txt) or [PZT phase](environments/requirements-pzt-phase.txt). For BFO, PZT amplitude and particles, the original checked environment uses Python 3.12 and PyTorch 2.9.1. Install the PyTorch CPU wheel from the [PyTorch index](https://download.pytorch.org/whl/cpu), then install `requirements.txt`. The full tested package list is in `requirements-lock.txt`. Follow [data access](docs/DATA_ACCESS.md) for required inputs and [calibration](docs/CALIBRATION.md) for coordinates and units.

From the repository root, use an environment with the selected case's dependencies and run:

```sh
python scripts/execute_notebook.py notebooks/Graphene_ShapeNet.ipynb
```

The runner uses the active Python interpreter and saves the executed notebook and a JSON run record under `outputs/executed/`. Figure files and numerical outputs are generated locally. Set `TRAJECTORY_OUTPUT` to a directory under `outputs/` before running PZT phase. Acknowledgements and rights are recorded separately from this code. No contributor raw-image archives or private correspondence are included.

## Release status

This is the local V6 repository prepared for the authors. See [provenance](docs/SOURCE_PROVENANCE.md) and [release status](NOTICE.md). A Git repository in this directory provides commit history. Its online URL and visibility must be confirmed before a remote is listed in the manuscript.
