# Graphene ShapeNet

`Graphene_ShapeNet.ipynb` is the source notebook for the graphene case in ShapeNets. It starts from the notebook supplied with the V6 manuscript. Its filter bank uses signed profiles at the vertices and bond midpoints of four ring sizes and a directed 5–7 pair. The model returns ring candidates, lattice visibility, orientation and local deformation. Candidate pairs require both ring types in a local neighborhood; confirming a shared bond requires a separate connectivity analysis.

## Run

Use Python 3.13 and install `requirements.txt` in the notebook environment. Launch Jupyter and run all cells. The default is the full CPU path: all five training stages, the simulated and shuffled-frame checks, 670 experimental frames, and both figure exports.

The notebook uses the public [graphene archive at Zenodo](https://zenodo.org/records/4885132). It checks the file size (1,243,323,939 bytes) and published MD5 (`0e3b583609f16feeb6154878620f220e`) before accessing the numerical arrays. Set `GRAPHENE_ARCHIVE_PATH` to an existing copy to avoid downloading again. A single archive serves both run modes. The arrays are memory-mapped at the offsets for that exact file; no pickle is deserialized. Cite [O. Dyck, Graphene STEM Standard Datasets](https://doi.org/10.13139/ORNLNCCS/1773705) and the NumPy conversion on Zenodo. The archive is CC BY 4.0 and is not stored in the repository.

| Environment variable | Default | Effect of setting it |
|---|---|---|
| `GRAPHENE_QUICK` | `0` | `1` runs one epoch per stage and analyzes the 50 frames of stack 13. The images are execution checks. |
| `GRAPHENE_RESUME` | `1` | `0` retrains every stage. The default reuses matching local stage receipts and checkpoints. |
| `GRAPHENE_GPU` | `0` | `1` enables training with CUDA if available. Install a CUDA build of PyTorch for this mode. |
| `GRAPHENE_MOVIE` | `0` | `1` writes a movie. Requires ffmpeg or the optional `imageio-ffmpeg` package. |
| `GRAPHENE_INCLUDE_MAPS` | `1` | `0` omits the generated per-frame maps from the ZIP. They remain in the run folder. |

The notebook writes modules to `graphene_shapenet/code/` and outputs to `graphene_shapenet/paper/` or `graphene_shapenet/smoke/`. The output includes sampling and training records, filter parameters, synthetic metrics, shuffled-frame controls, case maps and figures. The `run_notebook.py` helper supports noninteractive execution with an explicit workspace and archive path. A rerun can produce different fitted weights and predictions on different CPU or GPU environments. The V6 manuscript numbers refer to the archived analysis; compare a new execution to them before replacing its figures.

`initial_graphene_bank.npz` contains the 54 initial 19 × 19 sampled kernels and their vertex and midpoint coordinates. These were generated using the original kernel factory at zero parameter perturbation. They illustrate filter construction; they are not a trained checkpoint.

## Verified paper run

The five models were trained on CPU in Python 3.13.7 and PyTorch 2.15.0+cpu. The full notebook then checked the stage fingerprints and used those weights. All 28 code cells ran, including inference on 670 frames from ten stacks and both figure exports. The 75% versus 34% overlay comparison, the stack 13 area fractions and pair peak at frame 27, and the 653 centers reconstructed in frame 24 match V6 at its reported precision. The quoted angle and geometry errors are simulation results. The run record, metrics and checkpoint hash are in the repository's `reference/graphene/` directory.
