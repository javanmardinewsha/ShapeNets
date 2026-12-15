"""Fresh controls for acquisition artifacts, object boundaries and method comparison."""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from skimage.filters import frangi

from stripe_model import analyze_frame, axial_distance, clean, triangle_mask, vertex_geometry
from stripe_workflow import matched_triangles

def _stripe_frame(seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:192,:192]
    mode = ("single", "meeting", "patch", "blobs", "line drift", "raster ambiguity")[seed % 6]
    theta = rng.uniform(.25, 2.8)
    pitch = rng.uniform(12, 25)
    coordinate = -np.sin(theta)*x+np.cos(theta)*y
    wave = np.cos(2*np.pi*coordinate/pitch + rng.uniform(-np.pi,np.pi))
    angles = np.full(x.shape,np.degrees(theta))
    periods = np.full(x.shape,pitch)
    truth = np.ones(x.shape,bool)
    if mode == "meeting":
        theta_other = (theta + .88) % np.pi
        other = x > 96
        second = np.cos(2*np.pi*(-np.sin(theta_other)*x+np.cos(theta_other)*y)/18.)
        wave[other] = second[other]
        angles[other] = np.degrees(theta_other)
        periods[other] = 18.
    elif mode == "patch":
        truth = ((x-96)/72)**2 + ((y-96)/68)**2 < 1
        wave = wave*truth
    elif mode == "blobs":
        wave = 25*ndi.gaussian_filter(rng.normal(size=x.shape),5)
        truth[:] = False
    elif mode == "line drift":
        line = ndi.gaussian_filter1d(rng.normal(size=len(y)),3.2)
        wave = 1.3*line[:,None] + .45*np.tanh((x-95)/4)
        truth[:] = False
    elif mode == "raster ambiguity":
        # A periodic line offset is observationally equivalent to image-aligned
        # stripes in this one channel. Keep it out of the identifiable nulls.
        wave = .9*np.cos(2*np.pi*y/18.)
        truth[:] = False
    image = .68*wave + .1*rng.normal(size=x.shape) + .12*rng.normal(size=(len(y),1)) + .29*x/len(y)
    return mode,image,truth,angles,periods

def stripe_challenge(model, first=61_800, count=48):
    rows = []
    ridge_scores = []
    gallery = {}
    for seed in range(first,first+count):
        mode,image,truth,angles,periods = _stripe_frame(seed)
        field = clean(image)
        # A sign-insensitive Frangi baseline asks whether local ridge shape
        # alone distinguishes raster artifacts from structures.
        response = frangi(field,sigmas=(1.5,3,5),black_ridges=False)
        # Frangi uses one polarity per call. Take the stronger response.
        response = np.maximum(response,frangi(-field,sigmas=(1.5,3,5),black_ridges=False))
        ridge_scores.append((mode,float(np.quantile(response,.90))))
        for name,verify in (("previous",False),("repeatability",True)):
            result = analyze_frame(model,image,maps=True,verify=verify)
            assigned = np.zeros(image.shape,bool)
            correct = np.zeros(image.shape,bool)
            x_edge,y_edge = result["edges"]
            for tile in result["tiles"]:
                col = int(np.searchsorted(x_edge,tile["x"],side="right")-1)
                row = int(np.searchsorted(y_edge,tile["y"],side="right")-1)
                patch = np.s_[y_edge[row]:y_edge[row+1],x_edge[col]:x_edge[col+1]]
                assigned[patch] = True
                correct[patch] = ((axial_distance(angles[patch],tile["angle_deg"]) <= 12)
                                  & (np.abs(periods[patch]-tile["period_px"]) <= .20*periods[patch]))
            rows.append({"scene":seed,"scenario":mode,"method":name,
                         "correct_stripe_fraction":float((correct & truth).sum()/truth.sum()) if truth.any() else None,
                         "assigned_background_fraction":float((assigned & ~truth).sum()/(~truth).sum())
                         if (~truth).any() else None})
            if seed < first+6:
                gallery[mode,name] = (image,result,truth,assigned)
    return pd.DataFrame(rows),pd.DataFrame(ridge_scores,columns=["scenario","ridge_score"]),gallery

def _triangle_frame(seed):
    rng = np.random.default_rng(seed)
    y,x = np.mgrid[:112,:112]
    mode = ("meeting", "termination", "isolated", "two triangles",
            "grain", "rounded inclusion", "stripe bend", "trapezoid")[seed % 8]
    theta = rng.uniform(0,np.pi)
    def carrier(angle):
        return -np.sin(angle)*(x-56)+np.cos(angle)*(y-56)
    pitch = rng.uniform(10,27)
    cycles = carrier(theta)/pitch
    if mode == "meeting":
        cycles = np.where(x<56,cycles,carrier(theta+1.01)/(pitch*1.13))
    if mode == "termination":
        cycles += np.arctan2(y-56,x-56)/(2*np.pi)
    if mode == "stripe bend":
        cycles += .7*np.tanh((x-56)/12)
    image = .55*np.cos(2*np.pi*cycles + rng.uniform(-np.pi,np.pi))
    texture = ndi.gaussian_filter(rng.normal(size=x.shape),rng.uniform(1.2,3.4))
    image += rng.uniform(.08,.31)*texture/max(texture.std(),1e-8)
    references = []
    if seed % 8 < 4:
        centers = ((35,51),(76,60)) if mode == "two triangles" else ((56,56),)
        for center in centers:
            radius = rng.uniform(11,19) if mode == "two triangles" else rng.uniform(13,24)
            rotation = rng.uniform(0,2*np.pi)
            angles = rotation + 2*np.pi*np.arange(3)/3 + rng.uniform(-.28,.28,3)
            radial = radius*rng.uniform(.72,1.25,3)
            vertices = np.asarray(center) + np.column_stack([radial*np.cos(angles),radial*np.sin(angles)])
            mask = triangle_mask(image.shape,vertices)
            amplitude = rng.uniform(.42,1.25)*rng.choice((-1,1))
            image[mask] = amplitude + .18*image[mask]
            references.append(vertices)
    elif mode == "rounded inclusion":
        mask = ((x-55)/15)**2 + ((y-54)/12)**2 < 1
        image[mask] = rng.choice((-1,1))*.8
    elif mode == "trapezoid":
        candidate = np.array([[36,46],[67,43],[76,66],[44,74]],float)
        image[triangle_mask(image.shape,candidate)] = rng.choice((-1,1))*.9
    image = ndi.gaussian_filter(image,rng.uniform(.65,1.4))
    image += rng.normal(0,rng.uniform(.04,.14),image.shape)+.23*x/112
    return mode,image,references

def triangle_instances(model, first, count, *, threshold=.60):
    claimed = []
    for seed in range(first,first+count):
        mode,image,reference = _triangle_frame(seed)
        result = analyze_frame(model,image,threshold=threshold,verify=False)
        claimed.append((seed,mode,image.shape,reference,result["triangles"]))
    return claimed

def score_instances(instances, cutoff=None):
    rows = []
    for seed,mode,shape,reference,candidates in instances:
        eligible = candidates if cutoff is None else [t for t in candidates if t["boundary_support"] >= cutoff]
        matches = matched_triangles(eligible,reference,shape)
        distances, side_errors = [], []
        for p,t,_ in matches:
            predicted = np.asarray(eligible[p]["vertices_px"])
            target = reference[t]
            samples = np.arange(24)[:,None]/24
            pred_points = np.concatenate([a+samples*(b-a) for a,b in zip(predicted,np.roll(predicted,-1,axis=0))])
            ref_points = np.concatenate([a+samples*(b-a) for a,b in zip(target,np.roll(target,-1,axis=0))])
            pair = cdist(pred_points,ref_points)
            distances.append(.5*(pair.min(axis=0).mean()+pair.min(axis=1).mean()))
            side_errors.append(abs(eligible[p]["side_cv"]-vertex_geometry(target)[0]))
        rows.append({"scene":seed,"scenario":mode,"tp":len(matches),"fp":len(eligible)-len(matches),
                     "fn":len(reference)-len(matches),"overlap":np.mean([m[2] for m in matches]) if matches else None,
                     "boundary_error_px":np.mean(distances) if matches else None,
                     "side_cv_error":np.mean(side_errors) if matches else None})
    return pd.DataFrame(rows)

def summarize_instances(frame):
    tp,fp,fn = frame[["tp","fp","fn"]].sum()
    return {"tp":int(tp),"fp":int(fp),"fn":int(fn),"precision":tp/max(1,tp+fp),
            "recall":tp/max(1,tp+fn),"fp_per_scene":fp/len(frame),
            "f1":2*tp/max(1,2*tp+fp+fn),
            "mean_boundary_error_px":frame.boundary_error_px.mean(),
            "mean_side_cv_error":frame.side_cv_error.mean()}

def boundary_ablation(model, threshold=.60):
    """Choose a rule on development only, then disclose its paired test trade-off."""
    development = triangle_instances(model,43_200,128,threshold=threshold)
    baseline_dev = summarize_instances(score_instances(development))
    sweep = pd.DataFrame([{"cutoff":cut,**summarize_instances(score_instances(development,cut))}
                          for cut in (None,-.08,-.04,0.,.04,.08,.12,.16)])
    # Prefer fewer false proposals with no more than a 5-point loss of recall.
    viable = sweep[sweep.recall.ge(baseline_dev["recall"]-.05)]
    selected = viable.sort_values(["fp","recall"],ascending=[True,False]).iloc[0].cutoff
    cutoff = None if pd.isna(selected) else float(selected)
    test = triangle_instances(model,52_800,160,threshold=threshold)
    previous = score_instances(test)
    checked = score_instances(test,cutoff)
    comparison = pd.DataFrame([summarize_instances(previous),summarize_instances(checked)],
                              index=["previous detector","boundary support review tier"])
    rng = np.random.default_rng(521)
    cluster = rng.integers(0,len(test),(3000,len(test)))
    delta = checked[["tp","fp"]].to_numpy()-previous[["tp","fp"]].to_numpy()
    intervals = np.quantile(delta[cluster].mean(axis=1),[.025,.975],axis=0)
    return cutoff,sweep,comparison,previous,checked,intervals

def rank_auc(positive, negative):
    """Probability a random positive scores higher, with ties counted half."""
    scores = rankdata(np.r_[positive,negative])
    n = len(positive)
    return float((scores[:n].sum()-n*(n+1)/2)/(n*len(negative)))
