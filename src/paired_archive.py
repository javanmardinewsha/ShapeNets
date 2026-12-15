"""Retrospective raw-wave checks for header-matched microscope views."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from paired_raster import (candidate_reacquisitions,load_raw_channels,paired_stripes,
                           register_height,repeated_channel_agreement)

def archive_diagnostics(dataset,inventory,ledger=None):
    """Assess every angle-eligible pair and the logged same-patch QA1 controls."""
    candidates = candidate_reacquisitions(inventory)
    rotated = candidates[candidates.angle_eligible].copy()
    rotated["purpose"] = "header-matched rotated raster"
    ledger_pairs = []
    if ledger is not None:
        linked = (ledger.query("record_set == 'E29' and patch_id == 'QA1'")
                  .merge(inventory[["raw_sha256","review_id"]],left_on="sha256",right_on="raw_sha256")
                  .sort_values("start_utc").drop_duplicates("review_id"))
        for a,b in zip(linked.review_id,linked.review_id.iloc[1:]):
            ledger_pairs.append({"first":a,"second":b,"purpose":"ledger same-patch control",
                                 "raster_separation_deg":0.,"angle_eligible":False})
    comparisons = pd.concat([rotated,pd.DataFrame(ledger_pairs)],ignore_index=True)
    table = {r.review_id:r for r in inventory.itertuples(index=False)}
    requested = sorted(set(comparisons["first"]) | set(comparisons["second"]))
    def loaded(key):
        try:
            return load_raw_channels(dataset,table[key]),None
        except (ValueError,OSError,EOFError,AssertionError,KeyError) as error:
            return None,str(error)
    with ThreadPoolExecutor(max_workers=4) as executor:
        data = dict(zip(requested,executor.map(loaded,requested)))
    rows,gallery = [],{}
    dates = inventory.instrument_date.astype(str) + " " + inventory.instrument_time.fillna("").astype(str)
    clock = dict(zip(inventory.review_id,pd.to_datetime(dates,format="mixed",errors="coerce")))
    for pair in comparisons.itertuples(index=False):
        key = (pair.first,pair.second)
        rec_a,rec_b = table[pair.first],table[pair.second]
        first,second = data[pair.first],data[pair.second]
        record = {"first":pair.first,"second":pair.second,"purpose":pair.purpose,"mode":rec_a.mode,
                  "header_angle_difference_deg":float(rec_b.raster_angle_deg-rec_a.raster_angle_deg),
                  "header_separation_deg":pair.raster_separation_deg,
                  "elapsed_instrument_minutes":abs((clock[pair.second]-clock[pair.first]).total_seconds())/60,
                  "unchanged_state_verified":False,"raw_hash_first":rec_a.raw_sha256,"raw_hash_second":rec_b.raw_sha256}
        if first[0] is None or second[0] is None:
            rows.append(dict(record,status="raw decode unavailable",reason=first[1] or second[1]))
            continue
        h1,a1,p1 = first[0]
        h2,a2,p2 = second[0]
        spacings = [rec_a.igor_x_spacing_nm,rec_a.igor_y_spacing_nm,rec_b.igor_x_spacing_nm,rec_b.igor_y_spacing_nm]
        if (h1.shape != h2.shape or min(h1.shape)<128 or
                not np.allclose(spacings,spacings[0],rtol=.002,atol=0) or spacings[0]<=0):
            rows.append(dict(record,status="native grids outside paired model"))
            continue
        delta = record["header_angle_difference_deg"]
        plus = register_height(h1,h2,delta)
        minus = register_height(h1,h2,-delta) if delta else plus
        record.update(height_holdout_r_header=plus.height_holdout_correlation,
                      height_holdout_r_reversed=minus.height_holdout_correlation)
        if delta and abs(plus.height_holdout_correlation-minus.height_holdout_correlation)<.12:
            rows.append(dict(record,status="height or angle sign inconclusive"))
            continue
        sign = 1 if plus.height_holdout_correlation>=minus.height_holdout_correlation else -1
        chosen = plus if sign==1 else minus
        if not chosen.accepted:
            rows.append(dict(record,status="height registration rejected"))
            continue
        angle = sign*delta
        response = repeated_channel_agreement(a1,a2,p1,p2,chosen,angle) or {}
        result = paired_stripes(a1,a2,h1,h2,angle,float(spacings[0]))
        fitted = result.get("correction",{})
        stripe = result["stripe"] or {}
        row = dict(record,status=result["status"],chosen_angle_deg=angle,
                   height_holdout_r=chosen.height_holdout_correlation,
                   registration_shift_px=float(np.linalg.norm(chosen.shift_yx_px)),
                   corrected_r=fitted.get("corrected_correlation"),
                   difference_rmse=fitted.get("difference_holdout_rmse"),
                   residual_rmse=fitted.get("residual_holdout_rmse"),
                   diagnostic_period_nm=stripe.get("period_nm"),diagnostic_angle_deg=stripe.get("angle_deg"),
                   **response)
        rows.append(row)
        gallery[key] = (result,row)
    return candidates,pd.DataFrame(rows),gallery
