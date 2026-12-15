"""Paired-raster tests of which PFM contrast is fixed to the specimen.

Raster angle and shifts refer to the native column / row coordinate frame.
The pair model requires a shared contrast field and additive per-line offsets.
"""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from itertools import combinations
import io
import json

import numpy as np
import pandas as pd
from scipy import linalg, ndimage as ndi, sparse
from skimage.registration import phase_cross_correlation

from stripe_model import axial_distance, clean, stripe_spectrum

MIN_ANGLE_DEG = 20.
MIN_HEIGHT_CORRELATION = .55
MIN_CONTRAST_CORRELATION = .80
MIN_UNIQUE_ROTATION_DEG = 12.
MIN_PAIRED_PROFILE = .28

@dataclass(frozen=True)
class Registration:
    shift_yx_px: tuple[float,float]
    height_holdout_correlation: float
    holdout_pixels: int
    accepted: bool

def _rotate_xy(x, y, angle_deg):
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    return c*x-s*y, s*x+c*y

def _canvas(shape):
    y, x = np.indices(shape,dtype=float)
    return x-(shape[1]-1)/2, y-(shape[0]-1)/2

def _moving_coordinates(shape, raster_delta_deg, shift_yx_px):
    x, y = _canvas(shape)
    shift_y,shift_x = shift_yx_px
    bx, by = _rotate_xy(x-shift_x,y-shift_y,-raster_delta_deg)
    return np.array([by+(shape[0]-1)/2,bx+(shape[1]-1)/2])

def _sample(image, coordinates):
    return ndi.map_coordinates(np.asarray(image,dtype=float),coordinates,order=1,
                               mode="constant",cval=np.nan)

def _correlation(a,b):
    a = np.asarray(a)-np.mean(a)
    b = np.asarray(b)-np.mean(b)
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.sum(a*b)/denominator) if denominator > 1e-20 else 0.

def _same_grid(first,second):
    a,b = np.asarray(first,dtype=float),np.asarray(second,dtype=float)
    if a.ndim != 2 or min(a.shape) < 128 or a.shape != b.shape:
        raise ValueError("Paired views require the same native grid, at least 128 px on each axis.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("All native samples in a paired input must be finite.")
    return a,b

def _height_detail(height):
    return ndi.gaussian_filter(height,.85)-ndi.gaussian_filter(height,7.)

def register_height(first,second,raster_delta_deg):
    """Align on central height; score a disjoint outer height annulus."""
    first,second = _same_grid(first,second)
    if not np.isfinite(raster_delta_deg):
        raise ValueError("Raster angle must be finite.")
    ref,moving = _height_detail(first),_height_detail(second)
    x,y = _canvas(ref.shape)
    radius = np.maximum(np.abs(x),np.abs(y))
    limit = min(ref.shape)
    fit = radius <= .25*limit
    shape = (np.count_nonzero(fit.any(axis=1)),np.count_nonzero(fit.any(axis=0)))
    rough = _sample(moving,_moving_coordinates(ref.shape,raster_delta_deg,(0.,0.)))
    anchor_a,anchor_b = ref[fit].reshape(shape),rough[fit].reshape(shape)
    if (not np.isfinite(anchor_b).all() or min(anchor_a.std(),anchor_b.std()) <= 1e-15):
        return Registration((0.,0.),0.,0,False)
    hann = np.outer(np.hanning(shape[0]),np.hanning(shape[1]))
    shift,_,_ = phase_cross_correlation(anchor_a*hann,anchor_b*hann,upsample_factor=20,
                                        normalization=None)
    shift = tuple(float(v) for v in shift)
    registered = _sample(moving,_moving_coordinates(ref.shape,raster_delta_deg,shift))
    check = (radius > .25*limit)&(radius <= .34*limit)&np.isfinite(registered)
    quality = _correlation(ref[check],registered[check]) if np.count_nonzero(check) else 0.
    accepted = bool(np.linalg.norm(shift) <= .08*limit and quality >= MIN_HEIGHT_CORRELATION
                    and check.sum() >= .10*limit**2)
    return Registration(shift,quality,int(check.sum()),accepted)

def _line_basis(raster_rows,nrows):
    """Interpolate one unknown offset per native raster row."""
    integer = np.floor(raster_rows).astype(int)
    next_row = np.minimum(integer+1,nrows-1)
    fraction = raster_rows-integer
    samples = np.arange(len(raster_rows))
    return sparse.coo_matrix((np.r_[1-fraction,fraction],
                             (np.r_[samples,samples],np.r_[integer,next_row])),
                             shape=(len(samples),nrows)).tocsr()

def separate_row_offsets(first,second,raster_rows_b,first_row=0,*,ridge_fraction=1e-6):
    """Fit additive raster terms to the image difference only.

    Inputs use one specimen grid. raster_rows_b reports the original moving
    raster row sampled at each specimen pixel. Pixel holdout probes residual
    discrepancies without feeding them to the fit.
    """
    if first.shape != second.shape or first.shape != raster_rows_b.shape:
        raise ValueError("Row coordinates and overlapping frames must share a shape.")
    if not (np.isfinite(first).all() and np.isfinite(second).all() and
            np.isfinite(raster_rows_b).all() and raster_rows_b.min() >= 0):
        raise ValueError("The line fit requires a finite rectangular overlap.")
    if not np.isfinite(ridge_fraction) or ridge_fraction <= 0:
        raise ValueError("The gauge regularizer must be positive.")
    yy,xx = np.indices(first.shape)
    a_rows = (yy+first_row).ravel()
    b_rows = raster_rows_b.ravel()
    a_basis = _line_basis(a_rows,1+int(a_rows.max()))
    b_basis = _line_basis(b_rows,1+int(np.ceil(b_rows.max())))
    design = sparse.hstack([a_basis,-b_basis],format="csr")
    check = ((xx+2*yy)%7==0).ravel()
    fit = design[~check]
    target = (first-second).ravel()
    gram = (fit.T@fit).toarray()
    rhs = np.asarray(fit.T@target[~check]).ravel()
    # Positive numerical gauge for the shared constant and unsampled rows.
    support = np.diag(gram)
    scale = np.median(support[support>0])
    gram.flat[::len(gram)+1] += ridge_fraction*scale
    coefficients = linalg.solve(gram,rhs,assume_a="pos",check_finite=False)
    a_term = (a_basis@coefficients[:a_basis.shape[1]]).reshape(first.shape)
    b_term = (b_basis@coefficients[a_basis.shape[1]:]).reshape(first.shape)
    a_corrected,b_corrected = first-a_term,second-b_term
    centered_a = a_corrected-a_corrected.mean()
    centered_b = b_corrected-b_corrected.mean()
    corrected = .5*(centered_a+centered_b)
    difference = target[check]
    residual = (a_corrected-b_corrected).ravel()[check]
    difference_rmse = float(np.sqrt(np.mean((difference-difference.mean())**2)))
    residual_rmse = float(np.sqrt(np.mean(residual**2)))
    return {"shared":corrected,"first_corrected":centered_a,"second_corrected":centered_b,
            "first_line_field":a_term,"second_line_field":b_term,
            "difference_holdout_rmse":difference_rmse,"residual_holdout_rmse":residual_rmse,
            "corrected_correlation":_correlation(centered_a,centered_b)}

def _read_carrier(field,spacing):
    try:
        return stripe_spectrum(clean(field),spacing,verify_profile=True)
    except ValueError:
        return None

def _carrier_fraction(image,fx,fy):
    y,x = np.indices(image.shape)
    field = image-image.mean()
    return float(min(1.,2*abs(np.mean(field*np.exp(-2j*np.pi*(fx*x+fy*y))))**2/
                     max(np.mean(field**2),1e-22)))

def paired_stripes(first,second,height_first,height_second,raster_delta_deg,spacing_nm=None,
                   *,roi=None,same_state_verified=False):
    """Test raster-invariant amplitude contrast using a matched native grid.

    Acquire paired views with the same gain and no intervention. The result is
    contrast metrology. Topography and phase can share sample-fixed artifacts.
    """
    first,second = _same_grid(first,second)
    height_first,height_second = _same_grid(height_first,height_second)
    if height_first.shape != first.shape:
        raise ValueError("Height and response must be on the same native grid for each input.")
    if spacing_nm is not None and (not np.isfinite(spacing_nm) or spacing_nm <= 0):
        raise ValueError("Use positive isotropic native spacing in nm or omit calibration.")
    spacing = (spacing_nm,spacing_nm) if spacing_nm is not None else None
    rows,cols = first.shape
    half = int(.27*min(first.shape))
    y0,y1,x0,x1 = roi if roi is not None else (rows//2-half,rows//2+half,
                                                cols//2-half,cols//2+half)
    if not (0 <= y0 < y1 <= rows and 0 <= x0 < x1 <= cols and min(y1-y0,x1-x0)>=64):
        raise ValueError("ROI must lie inside the reference grid and span at least 64 px per axis.")
    ys,xs = slice(y0,y1),slice(x0,x1)
    a = first[ys,xs]
    single = _read_carrier(a,spacing)
    rotation = float(axial_distance(raster_delta_deg,0))
    registered = register_height(height_first,height_second,raster_delta_deg)
    outcome = {"status":"height registration rejected","registration":registered,
               "raster_separation_deg":rotation,"stripe":None,"single":single,
               "same_state_verified":bool(same_state_verified)}
    if not registered.accepted:
        return outcome
    coords = _moving_coordinates(first.shape,raster_delta_deg,registered.shift_yx_px)[:,ys,xs]
    b = _sample(second,coords)
    if not np.isfinite(b).all():
        outcome["status"] = "incomplete common footprint"
        return outcome
    raw_mean = .5*(a+b)
    uncorrected = _read_carrier(raw_mean,spacing)
    outcome.update(crop=(ys,xs),raw_mean=uncorrected,raw_first=a,raw_second=b)
    if rotation < MIN_ANGLE_DEG:
        outcome["status"] = "same or weakly separated raster"
        return outcome
    correction = separate_row_offsets(a,b,coords[0],first_row=ys.start)
    fused = correction["shared"]
    predicted = _read_carrier(fused,spacing)
    height_patch = _height_detail(height_first)[ys,xs]
    rms_scale = np.sqrt(.5*(np.var(a)+np.var(b)))
    retained_fluctuation = float(np.std(fused)/max(float(rms_scale),1e-20))
    outcome.update(correction=correction,retained_fluctuation=retained_fluctuation,
                   height_patch=height_patch)
    if (predicted is None or (predicted["profile_repeatability"] or 0.) < MIN_PAIRED_PROFILE
            or correction["corrected_correlation"] < MIN_CONTRAST_CORRELATION):
        outcome["status"] = "no repeatable paired stripe"
        return outcome
    independent = [_read_carrier(correction[key],spacing)
                   for key in ("first_corrected","second_corrected")]
    if any(look is None or axial_distance(look["angle_deg"],predicted["angle_deg"]) > 6
           or abs(look["period_px"]/predicted["period_px"]-1) > .10 for look in independent):
        outcome["status"] = "corrected carriers disagree"
        return outcome
    outcome["stripe"] = predicted
    height_band = _carrier_fraction(height_patch,predicted["fx"],predicted["fy"])
    outcome["height_carrier_fraction"] = height_band
    axis_distance = min(float(axial_distance(predicted["angle_deg"],axis))
                        for axis in (0,90,raster_delta_deg,raster_delta_deg+90))
    outcome["distance_to_nearest_raster_axis_deg"] = axis_distance
    # The nearest axis alone is not a rejection. It is the ambiguity in both
    # looks that makes a coincident raster mode poorly resolved.
    distance_a = min(float(axial_distance(predicted["angle_deg"],axis)) for axis in (0,90))
    distance_b = min(float(axial_distance(predicted["angle_deg"],axis))
                     for axis in (raster_delta_deg,raster_delta_deg+90))
    if height_band > .25:
        outcome["status"] = "sample-fixed contrast with height coupling"
    elif max(distance_a,distance_b) < MIN_UNIQUE_ROTATION_DEG:
        outcome["status"] = "paired contrast near both raster axes"
    elif not same_state_verified:
        outcome["status"] = "paired contrast; state unverified"
    else:
        outcome["status"] = "sample-fixed stripe contrast"
    return outcome

def inventory_scans(dataset):
    """Index header geometry without decoding or modifying the raw waves."""
    fields = {"ScanAngle":"raster_angle_deg","XOffset":"x_offset_m","YOffset":"y_offset_m",
              "FastScanSize":"scan_width_m","SlowScanSize":"scan_height_m","ScanRate":"scan_rate_hz",
              "Time":"instrument_time","ImagingMode":"instrument_mode","PhaseOffset":"phase_offset"}
    keys = ("review_id","source_collection","session","instrument_date","width_px","height_px",
            "igor_x_spacing_nm","igor_y_spacing_nm","mode","raw_sha256","filename",
            "raw_path","metadata_path","amplitude_channel","phase_channel")
    def unpack(row):
        with dataset.open(row.metadata_path) as handle:
            entry = json.load(handle)
        result = {name:getattr(row,name) for name in keys}
        result.update({new:entry["instrument_header"].get(old) for old,new in fields.items()})
        return result
    with ThreadPoolExecutor(max_workers=12) as workers:
        indexed = pd.DataFrame(workers.map(unpack,dataset.manifest.itertuples(index=False)))
    numeric = ["raster_angle_deg","x_offset_m","y_offset_m","scan_width_m","scan_height_m","scan_rate_hz"]
    indexed[numeric] = indexed[numeric].apply(pd.to_numeric,errors="coerce")
    inferred = indexed.filename.str.extract(r"(?i)(LDART|VDART)",expand=False).str.upper()
    indexed["recorded_mode"] = indexed["mode"]
    indexed["mode"] = indexed["mode"].replace("",None).fillna(inferred)
    return indexed

def candidate_reacquisitions(inventory):
    """Same-session matched header geometry; specimen identity still needs registration."""
    key = ["source_collection","session","instrument_date","mode","x_offset_m","y_offset_m",
           "scan_width_m","scan_height_m","width_px","height_px"]
    records = []
    for _,group in inventory.dropna(subset=key+["raster_angle_deg"]).groupby(key,sort=False):
        group = group.sort_values("review_id")
        for first,second in combinations(group.itertuples(index=False),2):
            angle = float(axial_distance(first.raster_angle_deg,second.raster_angle_deg))
            records.append({"first":first.review_id,"second":second.review_id,
                            "source_collection":first.source_collection,"session":first.session,
                            "instrument_date":first.instrument_date,"mode":first.mode,
                            "raster_separation_deg":angle,"angle_eligible":angle>=MIN_ANGLE_DEG})
    return pd.DataFrame(records,columns=["first","second","source_collection","session","instrument_date",
                                        "mode","raster_separation_deg","angle_eligible"])

def load_raw_channels(dataset, record):
    """Decode selected archives after verifying their raw-wave SHA-256."""
    from igor2 import binarywave
    with dataset.open(record.raw_path) as file:
        payload = file.read()
    if sha256(payload).hexdigest() != record.raw_sha256:
        raise ValueError(f"Raw hash failed for {record.review_id}")
    wave = binarywave.load(io.BytesIO(payload))["wave"]
    labels = [entry.decode("latin1") for entry in wave["labels"][2] if entry]
    data = np.asarray(wave["wData"])
    if data.ndim != 3 or data.shape[2] != len(labels):
        raise ValueError(f"Unsupported native channel array for {record.review_id}")
    channels = {label:data[:,:,i].T for i,label in enumerate(labels)}
    height, = [label for label in labels if label.startswith("Height")]
    amp,phase = channels[record.amplitude_channel],channels[record.phase_channel]
    return channels[height],amp,phase

def circular_response(amplitude, phase_deg):
    """Encode the measured lock-in phase continuously across its wrap."""
    return amplitude*np.exp(1j*np.deg2rad(phase_deg))

def repeated_channel_agreement(first_amp,second_amp,first_phase,second_phase,registration,
                               raster_delta_deg):
    """Compare measured amplitude and circular response on the same central pixels."""
    if not registration.accepted:
        return None
    first_amp,second_amp = _same_grid(first_amp,second_amp)
    first_phase,second_phase = _same_grid(first_phase,second_phase)
    if first_phase.shape != first_amp.shape:
        raise ValueError("Phase and amplitude must share the native grid.")
    rows,cols = first_amp.shape
    r = int(.25*min(rows,cols))
    patch = np.s_[rows//2-r:rows//2+r,cols//2-r:cols//2+r]
    coords = _moving_coordinates(first_amp.shape,raster_delta_deg,registration.shift_yx_px)[(slice(None),*patch)]
    z1 = circular_response(first_amp,first_phase)[patch]
    z2_native = circular_response(second_amp,second_phase)
    z2 = _sample(z2_native.real,coords) + 1j*_sample(z2_native.imag,coords)
    moved_amp = _sample(second_amp,coords)
    valid = np.isfinite(z2) & np.isfinite(moved_amp)
    if not valid.any():
        return None
    a,b = z1[valid]-z1[valid].mean(),z2[valid]-z2[valid].mean()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    common = np.vdot(a,b)/denominator if denominator>1e-24 else 0j
    return {"amplitude_correlation":_correlation(first_amp[patch][valid],moved_amp[valid]),
            "complex_contrast_agreement":float(abs(common)),
            "relative_lockin_phase_deg":float(np.degrees(np.angle(common))),
            "pixels_compared":int(valid.sum())}

def _surrounding_carrier(field):
    """Estimate a shared carrier from patches away from the central core."""
    native = clean(field)
    size = min(48,min(native.shape)//2)
    corners = [(0,0),(0,native.shape[1]-size),
               (native.shape[0]-size,0),(native.shape[0]-size,native.shape[1]-size)]
    estimates = [stripe_spectrum(native[y:y+size,x:x+size],verify_profile=True) for y,x in corners]
    estimates = [r for r in estimates if r is not None and (r["profile_repeatability"] or 0.) >= .28]
    groups = [[other for other in estimates
               if axial_distance(other["angle_deg"],anchor["angle_deg"]) <= 16
               and abs(other["period_px"]/anchor["period_px"]-1) <= .20] for anchor in estimates]
    group = max(groups,key=len,default=[])
    if len(group) < 2:
        return None
    vectors = np.array([[r["fx"],r["fy"]] for r in group])
    vectors[np.sum(vectors*vectors[0],axis=1)<0] *= -1
    fx,fy = vectors.mean(0)
    return {"fx":fx,"fy":fy,"period_px":1/np.hypot(fx,fy),"carrier_patch_count":len(group)}

def paired_texture_winding(outcome,center_yx,radius_px,*,use_surroundings=True):
    """Require the same signed scalar-carrier winding in both views."""
    from stripe_model import _termination_context
    missing = {"first_winding":None,"second_winding":None,"paired_winding":None,"carrier_patch_count":0}
    corrected = outcome.get("correction")
    if (corrected is None or corrected["corrected_correlation"] < MIN_CONTRAST_CORRELATION
            or not outcome["same_state_verified"]):
        return missing
    carrier = (_surrounding_carrier(corrected["shared"]) if use_surroundings
               else outcome.get("stripe") if outcome["status"] == "sample-fixed stripe contrast" else None)
    if carrier is None:
        return missing
    if _carrier_fraction(outcome["height_patch"],carrier["fx"],carrier["fy"]) > .25:
        return missing
    ys,xs = outcome["crop"]
    cy,cx = center_yx[0]-ys.start,center_yx[1]-xs.start
    winding = [_termination_context(clean(corrected[key]),(cy,cx),carrier,radius_px)
               for key in ("first_corrected","second_corrected")]
    return {"first_winding":winding[0],"second_winding":winding[1],
            "paired_winding":winding[0] if winding[0] == winding[1] else None,
            "carrier_patch_count":carrier.get("carrier_patch_count",0)}
