# Execution status

| Case | Verified scope |
|---|---|
| BFO | The V6 repository's small implementation check ran through all code cells. It tests the 87- and 153-filter builds and controlled synthetic forward/gradient steps. Full BFO paper training and the original experimental map arrays remain archived evidence. |
| Graphene | The short run and the complete paper-mode CPU run both executed all 28 code cells. The complete run analyzed 670 frames from ten stacks and produced both paper figures. Overlay results (75% versus 34%), stack 13 area fractions, frame 27 pair-area peak, and 653 ring centers in frame 24 match V6 at the reported precision. See `reference/graphene/`. |
| PZT phase | All 12 code cells of the trajectory-lithography notebook ran for the prior phase revision. That execution replayed the 14 experimental scans, trained for 18 epochs and selected epoch 17. It reproduces the two Figure 5 fields. FFT/profile agreement is a comparison of methods on the same scans. |
| PZT amplitude | The V6 repository notebook completed all 15 code cells in a fresh output directory, including the 973-scan catalogue, synthetic checks and experimental figure export. It replayed the supplied checkpoint and rebuilt the catalogue when the environment signature differed. This survey is separate from the PZT phase estimates. |
| Particles | The original 30-epoch CPU checkpoint and test record are retained. In the V6 repository the notebook loaded that checkpoint, evaluated the test split, generated its filters on a fresh output path, checked all three original EMD image fields and reproduced the two simulated transitions. |

Calibration and rendered model results do not establish independent experimental labels. Use each case's segmentation, geometry and uncertainty definitions. The old YBCO working files are outside the V6 archive.
