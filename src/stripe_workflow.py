"""Validation, expert handoff and file-based stream adapter for StripeShapeNet."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice, product
from pathlib import Path
from tempfile import NamedTemporaryFile
from datetime import datetime, timezone
import json
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from stripe_model import (
    MIN_FRAME, analyze_frame, axial_distance, clean, render_scene,
    scan_spacing, stripe_spectrum, triangle_mask, vertex_geometry,
)

def matched_triangles(predictions, truth, shape, threshold=.5):
    masks = [triangle_mask(shape, np.asarray(item["vertices_px"])) for item in predictions]
    targets = [triangle_mask(shape, np.asarray(vertices)) for vertices in truth]
    if not masks or not targets:
        return []
    matrix = np.array([[(m & t).sum()/max((m | t).sum(), 1) for t in targets] for m in masks])
    # First maximize count above threshold, then overlap among eligible matches.
    objective = (matrix >= threshold) * (1 + matrix/(1 + min(matrix.shape)))
    rows, cols = linear_sum_assignment(objective, maximize=True)
    return [(int(i), int(j), float(matrix[i, j])) for i, j in zip(rows, cols) if matrix[i, j] >= threshold]

def synthetic_triangles(model, first=20_000, count=96, threshold=.60):
    frames, gallery = [], {}
    for seed in range(first, first+count):
        stress = (seed//16) % 2 == 1
        image, labels, truth = render_scene(seed, stress=stress, raw=True)
        result = analyze_frame(model, image, threshold=threshold, maps=True)
        candidates = result["triangles"]
        annotations = [truth["vertices"]] if truth["vertices"] is not None else []
        matches = matched_triangles(candidates, annotations, image.shape)
        predicted = result["probabilities"].argmax(0) == 2
        combined = predicted.sum() + (labels == 2).sum()
        match = candidates[matches[0][0]] if matches else {}
        shape = "asymmetric" if truth["asymmetric"] else "near-equilateral"
        reference_cv = vertex_geometry(truth["vertices"])[0] if annotations else None
        frames.append({"seed": seed, "scenario": truth["scenario"], "stress": stress,
                       "reference": shape if annotations else "no triangle", "reference_side_cv": reference_cv,
                       "detected_shape": match.get("shape"), "predicted_side_cv": match.get("side_cv"),
                       "context_cue": match.get("context_cue"), "iou": matches[0][2] if matches else None,
                       "tp": len(matches), "fp": len(candidates)-len(matches),
                       "fn": len(annotations)-len(matches),
                       "triangle_dice": 2*(predicted & (labels == 2)).sum()/combined if combined else np.nan})
        key = (truth["scenario"], "matched" if matches else "missed" if annotations else "control")
        if key not in gallery:
            gallery[key] = (image, labels, result, truth)
    return pd.DataFrame(frames), gallery

def stripe_controls():
    """Known axial angles, square-wave duty cycles, anisotropy and aperiodic controls."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(1194)
    y, x = np.mgrid[:112, :144]
    rows = []
    for angle, period, duty, spacing in product((0, 28, 63, 91, 143, 176), (13, 24),
                                                (.32, .57), ((1., 1.), (1.6, .77), (1., -1.))):
        theta = np.radians(angle)
        distance = -np.sin(theta)*x*spacing[0] + np.cos(theta)*y*spacing[1]
        shape = np.mod(distance/period + .17, 1) < duty
        image = gaussian_filter(shape.astype(float), .55) + rng.normal(0, .07, shape.shape)
        measured = stripe_spectrum(clean(image), spacing)
        rows.append({"true_angle": angle, "true_period": period, "true_width": period*duty,
                     "spacing": str(spacing), "angle_error": float(axial_distance(measured["angle_deg"], angle))
                     if measured else None,
                     "period_error": abs(measured["period_nm"]-period) if measured else None,
                     "width_error": abs(measured["width_nm"]-period*duty)
                     if measured and measured["width_nm"] is not None else None})
    null_detections = sum(stripe_spectrum(clean(rng.normal(size=x.shape))) is not None for _ in range(24))
    return pd.DataFrame(rows), null_detections

def _prefetched_frames(dataset, count=12):
    iterator = iter(dataset.manifest.itertuples(index=False))
    with ThreadPoolExecutor(max_workers=count) as workers:
        pending = [(item, workers.submit(dataset.load, item))
                   for item in islice(iterator, count)]
        while pending:
            item, future = pending.pop(0)
            yield item, future
            upcoming = next(iterator, None)
            if upcoming is not None:
                pending.append((upcoming, workers.submit(dataset.load, upcoming)))

def run_catalog(model, dataset, threshold=.60):
    frame_rows, domain_rows, triangle_rows = [], [], []
    for item, future in _prefetched_frames(dataset):
        spacing = scan_spacing(item)
        meta = {"review_id": item.review_id, "filename": item.filename, "role": item.role,
                "subset": item.subset, "session": item.session, "split_group": item.split_group,
                "source_collection": item.source_collection, "imaging_mode": item.imaging_mode,
                "amplitude_channel": item.amplitude_channel, "raw_sha256": item.raw_sha256,
                "array_path": item.array_path, "amplitude_sha256": item.amplitude_sha256,
                "height_px": item.height_px, "width_px": item.width_px,
                "x_spacing_nm": spacing[0] if spacing else None,
                "y_spacing_nm": spacing[1] if spacing else None}
        started = time.perf_counter()
        try:
            result = analyze_frame(model, future.result(), spacing, threshold=threshold)
        except (ValueError, OSError, EOFError) as error:
            frame_rows.append(dict(meta, status="unusable", reason=str(error)))
            continue
        frame_rows.append(dict(meta, **result["summary"], status="processed",
                               elapsed_ms=1000*(time.perf_counter()-started)))
        domain_rows.extend(dict(review_id=item.review_id, **d) for d in result["domains"])
        triangle_rows.extend(dict(review_id=item.review_id, **t) for t in result["triangles"])
    return (pd.DataFrame(frame_rows), pd.DataFrame(domain_rows),
            pd.DataFrame(triangle_rows) if triangle_rows else pd.DataFrame(
                columns=["review_id","shape","context_cue","model_score","vertices_px"]))

ANNOTATION_COLUMNS = ["review_id", "region_id", "context", "x1", "y1", "x2", "y2", "x3", "y3"]
CONTEXTS = ("orientation_junction", "topological_defect", "unresolved", "no_triangle")

def evaluate_expert_annotations(annotations, frames, candidates):
    """Use every independently reviewed frame, including those without triangles."""
    if annotations.empty:
        return None
    if not set(ANNOTATION_COLUMNS) <= set(annotations.columns):
        raise ValueError("Expert CSV is missing required columns")
    if not set(annotations.context) <= set(CONTEXTS):
        raise ValueError(f"Expected context from {CONTEXTS}")
    if annotations[["review_id", "region_id"]].isna().any().any():
        raise ValueError("Every reviewed frame needs a review_id and independent region_id")
    frame_lookup = frames.set_index("review_id")
    counts, geometries = Counter(), []
    for review_id, labels in annotations.groupby("review_id"):
        if labels.region_id.nunique() != 1 or review_id not in frame_lookup.index:
            raise ValueError(f"Invalid frame/region metadata for {review_id}")
        frame = frame_lookup.loc[review_id]
        if frame.status != "processed":
            raise ValueError(f"Frame is unavailable for comparison: {review_id}")
        if "no_triangle" in set(labels.context) and len(labels) != 1:
            raise ValueError(f"no_triangle must be the only row in {review_id}")
        labels = labels[labels.context != "no_triangle"]
        shape = (int(frame.height_px), int(frame.width_px))
        proposals = candidates[candidates.review_id == review_id].to_dict("records")
        for row in proposals:
            if isinstance(row["vertices_px"], str):
                row["vertices_px"] = json.loads(row["vertices_px"])
        spacing = ((frame.x_spacing_nm, frame.y_spacing_nm) if
                   np.isfinite([frame.x_spacing_nm, frame.y_spacing_nm]).all() else None)
        references = []
        for label in labels.itertuples():
            vertices = np.array([[label.x1, label.y1], [label.x2, label.y2], [label.x3, label.y3]], float)
            if (not np.isfinite(vertices).all() or (vertices < 0).any() or
                (vertices >= np.asarray(shape)[::-1]).any() or
                abs(np.linalg.det(vertices[1:] - vertices[0])) < 2):
                raise ValueError(f"Invalid triangle vertices for {review_id}")
            references.append(vertices)
        matches = matched_triangles(proposals, references, shape)
        matched = {j: proposals[i] for i, j, _ in matches}
        counts.update({"tp": len(matches), "fp": len(proposals)-len(matches),
                       "fn": len(references)-len(matches), "frames": 1})
        for j, label in enumerate(labels.itertuples()):
            side_cv, angle_error, _ = vertex_geometry(references[j], spacing)
            geometries.append({"review_id": review_id, "region_id": label.region_id, "context": label.context,
                                "calibrated": spacing is not None,
                                "reference_side_cv": side_cv, "reference_angle_error": angle_error,
                                "detected_side_cv": matched.get(j, {}).get("side_cv"),
                                "detected_context_cue": matched.get(j, {}).get("context_cue")})
    objects = pd.DataFrame(geometries)
    stats = dict(counts)
    positives = counts["tp"] + counts["fn"]
    predictions = counts["tp"] + counts["fp"]
    stats.update({"object_precision": counts["tp"]/predictions if predictions else None,
                  "object_recall": counts["tp"]/positives if positives else None})
    if objects.empty:
        return stats, objects, pd.Series(dtype=float)
    paired = objects[objects.context.isin(CONTEXTS[:2]) & objects.calibrated].groupby(
        ["region_id", "context"]).reference_side_cv.median().unstack()
    if not set(CONTEXTS[:2]) <= set(paired):
        return stats, objects, pd.Series(dtype=float)
    difference = (paired.topological_defect-paired.orientation_junction).dropna()
    if len(difference) >= 6:
        # Independent region is the resampling unit. One-sided paired sign-flip
        # test assumes exchangeability of group signs under the null.
        rng = np.random.default_rng(241)
        samples = rng.choice(difference.to_numpy(), (10_000, len(difference)), replace=True)
        exact = len(difference) <= 16
        signs = (np.array(list(product((-1, 1), repeat=len(difference)))) if exact
                 else rng.choice((-1, 1), (20_000, len(difference))))
        null = (signs * difference.to_numpy()).mean(1)
        exceedances = int((null >= float(difference.mean())-1e-12).sum())
        stats.update({"paired_regions": len(difference), "mean_side_cv_difference": float(difference.mean()),
                      "bootstrap_95": np.quantile(samples.mean(1), [.025, .975]).tolist(),
                      "one_sided_p": exceedances/len(null) if exact else (exceedances+1)/(len(null)+1)})
    return stats, objects, difference

def _atomic_write(path, writer):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)

def _write_json(path, value):
    raw = (json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    _atomic_write(path, lambda handle: handle.write(raw))

def publish_scan_update(inbox, frame_id, revision, observed, full_shape, spacing=None):
    """Publish row-prefix snapshots in native [y, x] order. JSON is the commit."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", frame_id) or type(revision) is not int or revision < 0:
        raise ValueError("Invalid frame ID or revision")
    if observed.ndim != 2 or tuple(observed.shape) != (observed.shape[0], full_shape[1]):
        raise ValueError("Expected a 2-D native row prefix")
    if not 0 < observed.shape[0] <= full_shape[0]:
        raise ValueError("Observed rows exceed the declared full frame")
    if spacing is not None and (len(spacing) != 2 or not np.isfinite(spacing).all() or min(map(abs, spacing)) == 0):
        raise ValueError("Coordinate calibration must contain two finite nonzero spacings")
    inbox = Path(inbox)
    inbox.mkdir(parents=True, exist_ok=True)
    basename = f"scan-{frame_id}-{revision:06d}"
    array = inbox / (basename+".npy")
    sidecar = inbox / (basename+".json")
    if sidecar.exists():
        raise FileExistsError(sidecar)
    meta = {"schema_version": 1, "frame_id": frame_id, "revision": revision,
            "array": array.name, "full_shape": list(full_shape), "valid_rows": int(observed.shape[0]),
            "spacing_nm": list(spacing) if spacing is not None else None,
            "committed_utc": datetime.now(timezone.utc).isoformat()}
    _atomic_write(array, lambda handle: np.save(handle, observed, allow_pickle=False))
    _write_json(sidecar, meta)
    return sidecar

def reward_preview(result, target_period_nm):
    """Dry-run scores. A missing or provisional measurement yields null."""
    summary = result["summary"]
    eligible = [d for d in result["domains"] if d.get("window_count", 0) >= 3
                and d["axial_resultant"] >= .85 and d["period_nm"] is not None
                and d.get("profile_repeatability") is not None]
    coverage = summary["resolved_coverage"]
    periodicity_score = None
    review_status = "insufficient repeatable coverage"
    if eligible and coverage >= .25:
        report = max(eligible, key=lambda d: d["area_px2"])
        if report.get("scan_axis_aligned"):
            review_status = "check for scan-axis artifact"
        else:
            tolerance = .20*target_period_nm
            periodicity_score = report["profile_repeatability"]*np.exp(
                -.5*((report["period_nm"]-target_period_nm)/tolerance)**2)
            review_status = "preview available"
    return {"stripe_periodicity_preview": None if periodicity_score is None else float(periodicity_score),
            "periodicity_review": review_status,
            "junction_triangle_review_cue": any(t.get("boundary_supported") and t["shape"] == "near-equilateral" and
                                                t["context_cue"] == "mixed orientations"
                                                for t in result["triangles"]),
            "defect_triangle_review_cue": any(t.get("boundary_supported") and t["shape"] == "asymmetric" and
                                             t["context_cue"] == "stripe termination cue"
                                             for t in result["triangles"]),
            "approved_reward": None}

class StreamMonitor:
    """Consume complete sidecars and skip stale revisions. One consumer per output folder."""
    def __init__(self, model, inbox, outbox, threshold=.60, target_period_nm=300):
        if not np.isfinite(target_period_nm) or target_period_nm <= 0:
            raise ValueError("target_period_nm must be finite and positive")
        self.model, self.inbox, self.outbox = model, Path(inbox), Path(outbox)
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.latest = {}
        for path in self.outbox.glob("result-*.json"):
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous["status"] != "rejected":
                frame = previous["frame_id"]
                self.latest[frame] = max(self.latest.get(frame, -1), previous["revision"])
        self.threshold, self.target_period_nm = threshold, target_period_nm

    def process(self, sidecar):
        start = time.perf_counter()
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta["schema_version"] != 1 or meta["array"] != sidecar.with_suffix(".npy").name:
            raise ValueError("Unexpected stream schema or array name")
        name = meta["frame_id"]
        revision = meta["revision"]
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", name) or type(revision) is not int or
            revision < 0 or sidecar.stem != f"scan-{name}-{revision:06d}"):
            raise ValueError("Sidecar filename, frame ID and revision disagree")
        if revision <= self.latest.get(name, -1):
            return None
        observed = np.load(sidecar.with_suffix(".npy"), allow_pickle=False)
        full_rows, width = meta["full_shape"]
        rows = meta["valid_rows"]
        if not 0 < rows <= full_rows or observed.shape != (rows, width) or min(full_rows, width) < MIN_FRAME:
            raise ValueError("Snapshot shape is inconsistent with its metadata")
        spacing = tuple(meta["spacing_nm"]) if meta["spacing_nm"] is not None else None
        if spacing is not None and (len(spacing) != 2 or not np.isfinite(spacing).all() or
                                    min(map(abs, spacing)) == 0):
            raise ValueError("Invalid stream calibration")
        complete = rows == full_rows
        result, scores = None, None
        if rows >= MIN_FRAME:
            result = analyze_frame(self.model, observed, spacing, threshold=self.threshold)
            if complete:
                scores = reward_preview(result, self.target_period_nm)
        status = "complete" if complete else "partial" if result else "waiting_for_rows"
        return dict(meta, status=status, acquisition_fraction=rows/full_rows, results=result,
                    reward=scores, processing_ms=1000*(time.perf_counter()-start))

    def poll(self):
        emitted = []
        for sidecar in sorted(self.inbox.glob("scan-*.json")):
            output = self.outbox / sidecar.name.replace("scan-", "result-", 1)
            if output.exists():
                continue
            try:
                result = self.process(sidecar)
            except (FileNotFoundError, PermissionError):
                continue  # visibility delay or a file still being synchronized
            except (ValueError, TypeError, KeyError, EOFError) as error:
                result = {"status": "rejected", "source": sidecar.name, "error": str(error)}
            if result is None:
                continue
            _write_json(output, result)
            if result["status"] != "rejected":
                self.latest[result["frame_id"]] = result["revision"]
            emitted.append(result)
        return emitted

    def watch(self, seconds, poll_seconds=.25):
        if seconds < 0 or poll_seconds <= 0:
            raise ValueError("Expected nonnegative watch duration and positive polling interval")
        deadline = time.monotonic() + seconds
        while True:
            yield from self.poll()
            wait = min(poll_seconds, deadline-time.monotonic())
            if wait <= 0:
                break
            time.sleep(wait)

