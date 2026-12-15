# Execution status

| Case | Verified scope |
|---|---|
| BFO | The V6 repository's small implementation check ran through all code cells. It tests the 87- and 153-filter builds and controlled synthetic forward/gradient steps. Full BFO paper training and the original experimental map arrays remain archived evidence. |
| Graphene | The short run executed all notebook cells, covering calibration, synthetic generation and training stages, validation, the 50 experimental frames of stack 13, and figure export. The paper-mode run and its separate comparisons are recorded under `reference/graphene/`. |
| PZT phase | All 12 code cells of the trajectory-lithography notebook ran for the prior phase revision. That execution replayed the 14 experimental scans, trained for 18 epochs and selected epoch 17. It reproduces the two Figure 5 fields. FFT/profile agreement is a comparison of methods on the same scans. |
| PZT amplitude | The original notebook completed the supplied 973-field catalogue with its supplied checkpoint. The portable amplitude survey was previously verified with the documented source and cache signatures. It is separate from the PZT phase estimates. |
| Particles | The original 30-epoch CPU checkpoint and test record are retained. In the V6 repository the notebook loaded that checkpoint, evaluated the test split, generated its filters on a fresh output path, checked all three original EMD image fields and reproduced the two simulated transitions. |

Calibration and rendered model results do not establish independent experimental labels. Use each case's segmentation, geometry and uncertainty definitions. The old YBCO working files are outside the V6 archive.
