"""Use paired evidence to verify local ShapeNet stripe regions in a common field."""
import numpy as np
from scipy import ndimage as ndi

from paired_raster import MIN_CONTRAST_CORRELATION,_carrier_fraction
from stripe_model import analyze_frame,axial_distance,clean,stripe_spectrum

def compare_shape_net(model,pair,spacing_nm=None):
    correction = pair.get("correction")
    if correction is None or correction["corrected_correlation"] < MIN_CONTRAST_CORRELATION:
        return {"shape_net":None,"measured_windows":[]}
    if pair["status"] == "sample-fixed contrast with height coupling":
        return {"shape_net":None,"measured_windows":[]}
    spacing = (spacing_nm,spacing_nm) if spacing_nm is not None else None
    detected = analyze_frame(model,correction["shared"],spacing,maps=True)
    images = [clean(correction[key]) for key in ("first_corrected","second_corrected")]
    wide = [ndi.gaussian_filter(image,1.)[::2,::2] for image in images]
    scored = {}
    for tile in detected["tiles"]:
        scale,x,y = tile["scale"],tile["evidence_x"],tile["evidence_y"]
        key = (scale,x,y)
        if key not in scored:
            candidates = images if scale == 1 else wide
            patch = np.s_[y//scale-32:y//scale+32,x//scale-32:x//scale+32]
            pair_patches = [image[patch] for image in candidates]
            reads = [stripe_spectrum(p,verify_profile=True) if p.shape==(64,64) else None
                     for p in pair_patches]
            verified = all(read is not None and axial_distance(read["angle_deg"],tile["angle_deg"]) <= 6
                           and abs(scale*read["period_px"]/tile["period_px"]-1) <= .10
                           and (read["profile_repeatability"] or 0.) >= .23 for read in reads)
            radius = 32*scale
            height_patch = pair["height_patch"][y-radius:y+radius,x-radius:x+radius]
            height_fraction = (_carrier_fraction(height_patch,tile["fx"],tile["fy"])
                               if height_patch.shape == (2*radius,2*radius) else None)
            scored[key] = {"scale":scale,"x_px":x,"y_px":y,"angle_deg":tile["angle_deg"],
                           "period_px":tile["period_px"],"period_nm":tile["period_nm"],
                           "width_nm":tile["width_nm"],"view_agreement":bool(verified),
                           "height_carrier_fraction":height_fraction,
                           "same_state_verified":pair["same_state_verified"]}
    return {"shape_net":detected,"measured_windows":list(scored.values())}
