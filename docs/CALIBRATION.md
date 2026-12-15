# Calibration and readouts

| Case | Calibration and limits |
|---|---|
| BFO | Parent-lattice registration; 120 × 120 neighborhoods at 12 pixels per parent cell. Displacements use the physical parent-cell scale. Response areas can overlap and local magnitudes can remain nonzero at zero mean displacement. |
| Graphene | A sixfold reciprocal-space search sets the stack-specific resampling. The 19 × 19 templates operate after twofold pooling. The ring angle repeats over its symmetry period; the 5–7 pair is directed. Strain uses the regular polygon as its reference and includes local relaxation around defects. Only resolved regions carry geometry. Pair responses mark candidates. |
| PZT phase | Native 256 × 256 scans, cropped 16 pixels at each edge without resizing. Signed contrast is the cosine of phase relative to the axial reference. Figure 5 shows geometry where the positive-contrast prediction gives stripe probability above 0.5. Axes are CCW from scan +x modulo 180°. Use the scan-size metadata for widths. FFT and profiles are same-image comparisons. |
| PZT amplitude | Signed native Igor x/y sampling fixes lengths and angles. Axes are CCW from scan +x modulo 180°. Class support selects spectral, profile and contour measurements. Wider windows may recover geometry outside the class mask. Report bright-band amplitude width separately from the phase-model width. |
| Particles | Native EMD metadata gives the physical scale. For the main field, 2048→512 center-based resampling gives 0.25657949 nm per prepared pixel. Mask size channels outside foreground and angle channels outside their assigned classes. Square and rectangle axes repeat at 90° and 180°; round particles carry no angle. |
