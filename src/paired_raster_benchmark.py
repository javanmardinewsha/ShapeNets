"""Controlled interventions for the paired-raster measurement model."""
from itertools import product

import numpy as np
import pandas as pd

from paired_raster import (paired_stripes, paired_texture_winding, separate_row_offsets)
from stripe_model import axial_distance,clean,stripe_spectrum,triangle_mask

SCENARIOS = ("oblique stripes", "axis-aligned stripes", "raster only",
             "height-coupled stripes", "different location", "changed stripes",
             "weak rotation", "gain drift")
TEST_SEED = 79_200
TEST_REPEATS = 18
ACCEPTED_STATE = "sample-fixed stripe contrast"

def _scene(seed,scenario,size=160,charge=None,triangle=False,delta_override=None):
    rng = np.random.default_rng(seed)
    rows,cols = np.mgrid[:size,:size]
    x = cols-(size-1)/2
    y = rows-(size-1)/2
    delta = rng.uniform(28,64)
    if scenario == "weak rotation":
        delta = rng.uniform(0,10)
    if delta_override is not None:
        delta = delta_override
    phi = np.deg2rad(delta)
    c,s = np.cos(phi),np.sin(phi)
    drift = rng.uniform(-3.5,3.5,size=2)  # dy, dx in first native frame
    mx,my = c*x-s*y+drift[1],s*x+c*y+drift[0]
    angle = (0. if scenario == "axis-aligned stripes" else rng.uniform(8,172))
    if charge is not None:
        angle = rng.uniform(20,65)
    period = rng.uniform(15,28) if charge is None else rng.uniform(13,17)
    angle_rad, phase = np.deg2rad(angle),rng.uniform(-np.pi,np.pi)
    texture_amplitude = rng.uniform(.45,.75)
    if scenario == "raster only":
        texture_amplitude = 0.
    def field(qx,qy,rotate=0.):
        theta = angle_rad+rotate
        cycles = (np.sin(theta)*qx-np.cos(theta)*qy)/period
        twist = 0. if charge is None else charge*np.arctan2(qy,qx)
        return texture_amplitude*np.cos(2*np.pi*cycles+phase+twist)
    fiducials=[]
    for _ in range(20):
        cx,cy = rng.uniform(-.38*size,.38*size,2)
        fiducials.append((cx,cy,rng.uniform(1.8,7.),rng.uniform(.35,.95)*rng.choice((-1,1))))
    def topography(qx,qy,drifted=False):
        response = -.002*qx+.003*qy
        anchors = fiducials if not drifted else [(cy+13,cx-19,scale,amp) for cx,cy,scale,amp in fiducials]
        for cx,cy,scale,amp in anchors:
            response += amp*np.exp(-((qx-cx)**2+(qy-cy)**2)/(2*scale**2))
        if scenario == "height-coupled stripes":
            response += 1.3*field(qx,qy)
        return response
    height_a = topography(x,y)+rng.normal(0,.018,x.shape)
    height_b = topography(mx,my,scenario=="different location")+rng.normal(0,.018,x.shape)
    vertices = None
    shared_a = field(x,y)
    shared_b = field(mx,my,rotate=.78 if scenario=="changed stripes" else 0.)
    if triangle:
        # The same boundary is used with and without a dislocation.
        vertices = np.array([[-8.,-5.],[7.,-6.],[1.,9.]])
        native_vertices = vertices+(size-1)/2
        shifted = vertices-np.array([drift[1],drift[0]])
        b_vertices = np.column_stack([c*shifted[:,0]+s*shifted[:,1],
                                       -s*shifted[:,0]+c*shifted[:,1]])+(size-1)/2
        shared_a[triangle_mask(x.shape,native_vertices)] = -.72
        shared_b[triangle_mask(x.shape,b_vertices)] = -.72
    if scenario == "gain drift":
        shared_b *= 1.40
    def line_noise():
        length = rng.uniform(12.,24.)
        return (rng.uniform(.6,1.15)*np.cos(2*np.pi*y/length+rng.uniform(-np.pi,np.pi))
                + rng.normal(0,.07,(size,1)))
    first = shared_a + line_noise() + rng.normal(0,.055,x.shape)
    second = shared_b + line_noise() + rng.normal(0,.055,x.shape)
    return {"first":first,"second":second,"height_first":height_a,"height_second":height_b,
            "raster_delta_deg":float(delta),"reference_angle_deg":angle,"reference_period_px":period,
            "truth":shared_a,"shift_yx_px":drift,"vertices_px":vertices,
            "fixture_center_yx":((size-1)/2,(size-1)/2)}

def _metric(prediction,case):
    if prediction is None:
        return None,None
    return (float(axial_distance(prediction["angle_deg"],case["reference_angle_deg"])),
            float(abs(prediction["period_px"]/case["reference_period_px"]-1)))

def run_raster_campaign(seed=TEST_SEED, repeats=TEST_REPEATS):
    """Each scenario block is reported, including model violations and abstentions."""
    rows,gallery = [],{}
    for group,scenario in enumerate(SCENARIOS):
        for example in range(repeats):
            scene = _scene(seed+1000*group+example,scenario)
            # Deliberately keep the state flag on in the "changed stripes"
            # stress block to test an incorrectly asserted no-write state.
            result = paired_stripes(*(scene[k] for k in ("first","second","height_first","height_second","raster_delta_deg")),
                                   same_state_verified=True)
            reference_exists = scenario not in {"raster only","height-coupled stripes","changed stripes","different location"}
            half = int(.27*min(scene["first"].shape))
            middle = scene["first"].shape[0]//2
            single_patch = scene["first"][middle-half:middle+half,middle-half:middle+half]
            flattened = single_patch-single_patch.mean(axis=1,keepdims=True)
            line_filtered = stripe_spectrum(clean(flattened),verify_profile=True)
            for method,predicted in [("single spectral look",result.get("single")),
                                     ("single line subtraction",line_filtered),
                                     ("registered mean",result.get("raw_mean")),
                                     ("paired row separation",result["stripe"] if result["status"]==ACCEPTED_STATE else None)]:
                angular,pitch = _metric(predicted,scene) if reference_exists else (None,None)
                good = bool(angular is not None and angular <= 5 and pitch <= .08)
                rows.append({"scenario":scenario,"case":example,"method":method,
                             "detected":predicted is not None,"target_exists":reference_exists,
                             "correct_stripe":good,"angle_error_deg":angular,"pitch_relative_error":pitch,
                             "width_relative_error":float(abs(predicted["width_px"]/(.5*scene["reference_period_px"])-1))
                             if reference_exists and predicted is not None and predicted["width_px"] is not None else None,
                             "pair_status":result["status"],"height_holdout_r":result["registration"].height_holdout_correlation,
                             "height_shift_error_px":np.linalg.norm(np.array(result["registration"].shift_yx_px)-scene["shift_yx_px"]),
                             "correction_holdout_rmse":result.get("correction",{}).get("residual_holdout_rmse"),
                             "original_difference_rmse":result.get("correction",{}).get("difference_holdout_rmse"),
                             "corrected_r":result.get("correction",{}).get("corrected_correlation"),
                             "raster_delta_deg":scene["raster_delta_deg"]})
            if example == 0:
                gallery[scenario] = (scene,result)
    return pd.DataFrame(rows),gallery

def winding_campaign(first=86_120, repeats=12):
    """Evaluate the winding observable on a supplied ROI center, before localization."""
    records,gallery = [],{}
    for charge,triangle in product((0,1,-1),(False,True)):
        for i in range(repeats):
            scene = _scene(first+i+1000*(charge+1),"oblique stripes",size=192,
                           charge=charge,triangle=triangle)
            result = paired_stripes(*(scene[k] for k in ("first","second","height_first","height_second","raster_delta_deg")),
                                   same_state_verified=True)
            for method,use_surroundings in [("global carrier",False),("surrounding carrier",True)]:
                winding = paired_texture_winding(result,scene["fixture_center_yx"],10. if triangle else 5.,
                                                use_surroundings=use_surroundings)
                records.append({"charge":charge,"triangle":triangle,"case":i,"method":method,
                                "stripe_status":result["status"],**winding})
            if i==0:
                gallery[charge,triangle]=(scene,result,winding)
    return pd.DataFrame(records),gallery

def solver_checks():
    # Exact physically registered additive data. The artifact fields have
    # independent row coordinates and share only the constant gauge.
    yy,xx = np.mgrid[:72,:72]
    specimen = .6*np.cos(2*np.pi*(.04*xx-.055*yy))
    row_b = 20+.72*yy+.67*xx
    row_grid = np.arange(int(row_b.max())+2)
    r1 = .7*np.sin(yy/3.8)
    r2 = np.interp(row_b,row_grid,.95*np.sin(row_grid/5.1))
    rows = []
    for gauge in (1e-8,1e-6,1e-4):
        solution = separate_row_offsets(specimen+r1,specimen+r2,row_b,ridge_fraction=gauge)
        relative = np.linalg.norm(solution["shared"]-(specimen-specimen.mean()))/np.linalg.norm(specimen-specimen.mean())
        rows.append({"gauge":gauge,"relative_field_error":relative,
                     "holdout_residual":solution["residual_holdout_rmse"]})
    return pd.DataFrame(rows)

def rotation_sweep(first=95_500,repeats=8):
    rows = []
    for delta in (0,10,20,35,60,90):
        for i in range(repeats):
            scene = _scene(first+i,"axis-aligned stripes",delta_override=delta)
            result = paired_stripes(*(scene[k] for k in
                                      ("first","second","height_first","height_second","raster_delta_deg")),
                                    same_state_verified=True)
            prediction = result["stripe"] if result["status"]==ACCEPTED_STATE else None
            error,pitch = _metric(prediction,scene)
            rows.append({"rotation_deg":delta,"case":i,"status":result["status"],
                         "correct":bool(error is not None and error<=5 and pitch<=.08)})
    return pd.DataFrame(rows)
