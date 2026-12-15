# Figure reproduction

- **Figure 1** combines filter examples and matching illustrations from the supplied V6 evidence. After regenerating the particle arrays, run the command below with the original advisor Word file. The archive includes the analytic graphene kernel bank. The original Word file supplies the archived micrograph and model panels.
- **Figures 2–3 and S1–S4** include archived BFO imagery and comparison results. The full BFO notebook provides a retraining route. The controlled check does not produce the archived maps.
- **Figure 4 and S5** use graphene ring topology, reconstructed atom sites and strain fields. Run the graphene notebook in paper mode. The short check is a separate output directory and uses different weights.
- **Figure 5** comes from the phase-based PZT notebook. Supply its native PFM scans and the archived baseline checkpoint. **Figure S6** concerns the separate PZT amplitude model.
- **Figures 6–7 and S7** come from the particle notebook and its documented CPU checkpoint. Run with the original EMD fields to regenerate calibrated experimental class and geometry panels.

```sh
python scripts/build_figure1.py --source-docx "path/to/ShapeNets_v6af 4.docx" --particles outputs/particles --graphene-bank reference/graphene/initial_graphene_bank.npz --output-dir paper_figures
```
