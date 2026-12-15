"""Geometry-guided ShapeNet for native PFM amplitude frames."""
from functools import lru_cache
from pathlib import Path
from math import ceil

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from skimage.draw import polygon
from skimage.measure import approximate_polygon, find_contours, regionprops
from skimage.morphology import convex_hull_image
import torch
from torch import nn
from torch.nn import functional as F

PERIOD_BOUNDS = (7., 45.)
MIN_FRAME = 64
CLASSES = ("other contrast", "striped texture", "triangle")

class StripeArchive:
    """Read the verified extracted copy or original ZIP, without extracting raw scans."""
    def __init__(self, path):
        from zipfile import ZipFile
        self.path = Path(path)
        self.archive = None if self.path.is_dir() else ZipFile(self.path)
        self.prefix = ""
        if self.archive:
            filename, = [n for n in self.archive.namelist()
                         if n.rsplit("/", 1)[-1] == "image_manifest.csv"]
            self.prefix = filename.removesuffix("image_manifest.csv")
        with self.open("image_manifest.csv") as reader:
            self.manifest = pd.read_csv(reader, keep_default_na=False)
        manifest = self.manifest
        assert manifest.review_id.is_unique and manifest.amplitude_sha256.is_unique
        assert manifest.amplitude_sha256.str.fullmatch("[0-9a-f]{64}").all()
        manifest["role"] = manifest.source_collection.map({
            "september_drive": "development",
            "august_SPARC": "held-out campaign",
            "richard_mobo_dkl_2025": "external example",
        })
        assert manifest.role.notna().all()

    def open(self, relative):
        if self.archive:
            return self.archive.open(self.prefix + relative)
        return (self.path / relative).open("rb")

    def load(self, record):
        import hashlib
        from io import BytesIO
        with self.open(record.array_path) as reader:
            payload = reader.read()
        image = np.load(BytesIO(payload), allow_pickle=False)
        if image.shape != (int(record.height_px), int(record.width_px)):
            raise ValueError(f"Manifest shape mismatch for {record.review_id}")
        signature = str((image.shape, str(image.dtype))).encode() + image.tobytes()
        if hashlib.sha256(signature).hexdigest() != record.amplitude_sha256:
            raise ValueError(f"Amplitude checksum mismatch for {record.review_id}")
        return image

    def close(self):
        if self.archive:
            self.archive.close()

def scan_spacing(record):
    """Signed native nm/sample, with pixel mode for missing/invalid axis metadata."""
    try:
        values = tuple(float(v) for v in (record.igor_x_spacing_nm, record.igor_y_spacing_nm))
    except (TypeError, ValueError):
        return None
    return values if np.isfinite(values).all() and min(map(abs, values)) > 0 else None

def clean(image):
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < MIN_FRAME:
        raise ValueError(f"A grayscale image at least {MIN_FRAME} pixels per axis is required")
    valid = np.isfinite(image)
    if valid.mean() < .99:
        raise ValueError("More than 1% non-finite amplitude samples")
    if not valid.all():
        nearest = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        image = image[tuple(nearest)]
    low, high = np.percentile(image, [1, 99])
    if not high > low:
        raise ValueError("No 1st–99th percentile amplitude contrast")
    image = np.clip((image - low) / (high - low), 0, 1)
    return (2 * (image - ndi.gaussian_filter(image, 13))).astype(np.float32)

def axial_distance(first, second):
    return np.abs((np.asarray(first) - np.asarray(second) + 90) % 180 - 90)

def triangle_mask(shape, vertices):
    rr, cc = polygon(vertices[:, 1], vertices[:, 0], shape)
    mask = np.zeros(shape, dtype=bool)
    mask[rr, cc] = True
    return mask

def triangle_vertices(center, radius, angle, asymmetric):
    theta = np.arange(3) * 2 * np.pi / 3
    vertices = np.column_stack([np.cos(theta), np.sin(theta)])
    if asymmetric:
        vertices[:, 1] *= .48
        vertices[2, 0] += .22
    rotate = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    return np.asarray(center) + radius * (vertices @ rotate)

def development_backgrounds(dataset, count=48, seed=700):
    records = dataset.manifest.query("role == 'development'")
    rng = np.random.default_rng(seed)
    crops, ids = [], []
    for record in records.sample(n=count, random_state=seed).itertuples():
        image = dataset.load(record)
        row, col = [rng.integers(0, length - 96 + 1) for length in image.shape]
        crop = clean(image[row:row+96, col:col+96])
        # Scramble phase to retain measured texture spectrum without carrying
        # authentic domain shapes or reusing withheld experimental frames.
        random_phase = np.angle(np.fft.fft2(rng.normal(size=crop.shape)))
        sample = np.fft.ifft2(np.abs(np.fft.fft2(crop)) * np.exp(1j * random_phase)).real
        crops.append(sample / max(sample.std(), 1e-6))
        ids.append(record.review_id)
    return np.stack(crops), ids

def render_scene(seed, backgrounds=None, stress=False, raw=False):
    """Exact stripe-support and triangle masks for a controlled scene."""
    rng = np.random.default_rng(seed)
    size = 96
    yy, xx = np.mgrid[:size, :size]
    center = rng.uniform(34, 62, 2)
    x, y = xx-center[0], yy-center[1]
    scenario = ("junction", "termination", "isolated", "crossed_context", "stripe_only",
                "blank", "shape_decoy", "stripe_patch")[seed % 8]
    asymmetric = (scenario == "termination" or
                  (scenario in {"isolated", "crossed_context"} and seed % 16 >= 8))
    period = rng.uniform(9, 27)
    duty = rng.uniform(.28, .67)
    theta = rng.uniform(0, np.pi)
    phase = rng.uniform(0, 1)
    normal = -np.sin(theta)*x + np.cos(theta)*y
    cycles = normal / period + phase
    stripe_region = np.ones((size, size), bool)
    angle_mask = np.arctan2(y, x)
    if scenario in {"junction", "crossed_context"}:
        sectors = np.floor(((angle_mask - theta) % (2*np.pi)) / (2*np.pi/3))
        for sector in (1, 2):
            angle = theta + sector*np.pi/3
            local = (-np.sin(angle)*x + np.cos(angle)*y) / (period * (1 + .11*sector))
            cycles[sectors == sector] = local[sectors == sector] + phase
    if scenario == "termination":
        cycles += angle_mask / (2*np.pi)
    if scenario in {"blank", "shape_decoy"}:
        stripe_region[:] = False
    if scenario == "stripe_patch":
        stripe_region = (x/33)**2 + (y/27)**2 < 1
    contrast = (np.mod(cycles + duty/2, 1) < duty).astype(float) - duty
    image = stripe_region * contrast * rng.uniform(.65, 1.4)
    mask = np.zeros_like(stripe_region)
    vertices = None
    angle = rng.uniform(0, np.pi)
    if scenario in {"junction", "termination", "isolated", "crossed_context"}:
        vertices = triangle_vertices(center, rng.uniform(13, 24), angle, asymmetric)
        mask = triangle_mask(image.shape, vertices)
        image[mask] = rng.choice([-1, 1]) * rng.uniform(.63, 1.2)
    if scenario == "shape_decoy":
        shape = (x/rng.uniform(9, 18))**2 + (y/rng.uniform(9, 20))**2
        decoy = shape < 1 if seed % 16 < 8 else (np.abs(x) < 12) & (np.abs(y) < 7)
        image[decoy] = rng.uniform(.45, 1.2)
    image = ndi.gaussian_filter(image, rng.uniform(.6, 1.5 if stress else 1.1))
    image += rng.uniform(-.35, .35)*xx/size + rng.uniform(-.35, .35)*yy/size
    image += rng.normal(0, rng.uniform(.05, .18 if stress else .12), image.shape)
    image += rng.normal(0, rng.uniform(.013, .09), (size, 1))
    if stress:
        image += .17*np.cos(.031*xx + .08*yy) + ndi.gaussian_filter(
            rng.normal(0, .55, image.shape), 1.0)
    if backgrounds is not None:
        image += rng.uniform(.04, .19) * backgrounds[rng.integers(len(backgrounds))]
    labels = stripe_region.astype(np.int64)
    labels[mask] = 2
    return (image.astype(np.float32) if raw else clean(image)), labels, {
        "scenario": scenario, "vertices": vertices, "period": period, "duty": duty,
        "angle": np.degrees(theta) % 180, "asymmetric": asymmetric,
    }

def _shape_kernels():
    yy, xx = np.mgrid[-8:9, -8:9]
    stripe = []
    for period in (8, 13, 21):
        for theta in np.arange(8) * np.pi / 8:
            normal = -np.sin(theta) * xx + np.cos(theta) * yy
            tangent = np.cos(theta) * xx + np.sin(theta) * yy
            window = np.exp(-.5 * ((normal/4.4)**2 + (tangent/5.)**2))
            phase = 2 * np.pi * normal / period
            stripe.extend([window*np.cos(phase), window*np.sin(phase)])
    shapes = []
    for asymmetric in (False, True):
        for theta in np.arange(6)*np.pi/3:
            vertices = triangle_vertices((8, 8), 6.5, theta, asymmetric)
            shapes.append(ndi.gaussian_filter(triangle_mask(xx.shape, vertices).astype(float), .7))
    kernels = np.stack(stripe + shapes)
    kernels -= kernels.mean((1, 2), keepdims=True)
    kernels /= np.sqrt((kernels**2).sum((1, 2), keepdims=True)).clip(1e-8)
    return torch.tensor(kernels[:, None], dtype=torch.float32)

def conv_block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.SiLU())

class StripeShapeNet(nn.Module):
    """Fixed interpretable operators with a trainable multiresolution decoder."""
    def __init__(self):
        super().__init__()
        self.register_buffer("bank", _shape_kernels())
        self.fine = conv_block(12, 16)
        self.middle = conv_block(16, 24)
        self.context = conv_block(24, 32)
        self.decode = conv_block(16 + 24 + 32, 20)
        self.head = nn.Conv2d(20, len(CLASSES), 1)

    def features(self, image):
        # Half-grid response with 17 native-pixel support, to bound cost.
        responses = F.conv2d(F.pad(image, (8, 8, 8, 8), mode="reflect"), self.bank, stride=2)
        dims = responses.shape[-2:]
        stripe = responses[:, :48].reshape(-1, 3, 8, 2, *dims)
        energy = (stripe.square().sum(3) + 1e-8).sqrt().amax(dim=1)
        polygon_response = responses[:, 48:].reshape(-1, 2, 6, *dims).abs().amax(dim=2)
        intensity = image[:, :, ::2, ::2]
        return torch.cat([intensity, energy, polygon_response, intensity.abs()], dim=1)

    def decode_features(self, features, shape):
        fine = self.fine(features)
        middle = self.middle(F.avg_pool2d(fine, 2))
        context = self.context(F.avg_pool2d(middle, 2))
        up = lambda value: F.interpolate(value, fine.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.head(self.decode(torch.cat([fine, up(middle), up(context)], dim=1)))
        # Native samples sit at even indices on the half-grid, including for odd-sized inputs.
        height, width = logits.shape[-2:]
        enlarged = F.interpolate(F.pad(logits, (0, 1, 0, 1), mode="replicate"),
                                 size=(2*height+1, 2*width+1), mode="bilinear",
                                 align_corners=True)
        return enlarged[:, :, :shape[0], :shape[1]]

    def forward(self, image):
        return self.decode_features(self.features(image), image.shape[-2:])

def train_model(backgrounds, train_count=640, val_count=96, epochs=16, seed=210):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = StripeShapeNet()
    def prepare(first, count, use_backgrounds):
        scenes = [render_scene(first+i, use_backgrounds) for i in range(count)]
        images = torch.from_numpy(np.stack([scene[0] for scene in scenes])[:, None])
        labels = torch.from_numpy(np.stack([scene[1] for scene in scenes]))
        with torch.no_grad():
            features = torch.cat([model.features(items) for items in images.split(24)])
        return features, labels
    features, labels = prepare(0, train_count, backgrounds)
    val_features, val_labels = prepare(10_000, val_count, None)
    weights = torch.tensor([1.1, 1., 4.])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0003)
    best_dice, best = -1., None
    log = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for ids in torch.randperm(train_count, generator=generator).split(20):
            target = labels[ids]
            logits = model.decode_features(features[ids], target.shape[-2:])
            probability = logits.softmax(1)[:, 2]
            triangles = (target == 2).float()
            dice = (2*(probability*triangles).sum() + 1)/(probability.sum()+triangles.sum()+1)
            loss = F.cross_entropy(logits, target, weight=weights) + .55*(1-dice)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            guesses = torch.cat([model.decode_features(item, val_labels.shape[-2:]).argmax(1)
                                 for item in val_features.split(20)])
        def dice_for(label):
            selected = guesses == label
            reference = val_labels == label
            return float(2*(selected & reference).sum()/(selected.sum()+reference.sum()).clamp_min(1))
        val_dice = dice_for(2)
        log.append({"epoch": epoch+1, "loss": np.mean(losses),
                    "validation_triangle_dice": val_dice, "validation_stripe_dice": dice_for(1)})
        if val_dice > best_dice:
            best_dice = val_dice
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best)
    return model.eval(), pd.DataFrame(log)


@lru_cache(maxsize=12)
def _spectral_grid(shape):
    height, width = shape
    fft_shape = (height * 3, width * 3)
    ky = np.fft.fftfreq(fft_shape[0])[:, None]
    kx = np.fft.rfftfreq(fft_shape[1])[None, :]
    radial = np.hypot(kx, ky)
    min_period, max_period = PERIOD_BOUNDS
    limit = min(max_period, min(shape)/2.25)
    band = (radial >= 1/limit) & (radial <= 1/min_period)
    # A real-space signal has conjugate peaks when kx = 0 or Nyquist.
    power_weight = np.full(kx.shape, 2.)
    power_weight[:, 0] = 1.
    if fft_shape[1] % 2 == 0:
        power_weight[:, -1] = 1.
    window = np.hanning(height)[:, None] * np.hanning(width)[None, :]
    yy, xx = np.indices(shape)
    return fft_shape, kx, ky, band, power_weight, window, yy, xx

def stripe_spectrum(image, spacing=None, min_concentration=.23, measure_width=True,
                    verify_profile=False):
    """Hann-windowed stripe fundamental and folded bright-band FWHM."""
    fft_shape, kx, ky, band, weights, window, yy, xx = _spectral_grid(image.shape)
    field = image - np.average(image, weights=window)
    peak_power = np.abs(np.fft.rfft2(field * window, s=fft_shape))**2
    power = peak_power * weights
    band_power = power[band].sum()
    if not band_power > 1e-8 or float(field.std()) < .035:
        return None
    peak = np.unravel_index(np.argmax(np.where(band, peak_power, -1)), power.shape)
    cx, cy = kx[0, peak[1]], ky[peak[0], 0]
    # Include wrapped and conjugate bins near the positive-frequency peak.
    def offset(value):
        return (value + .5) % 1 - .5
    dist = np.minimum(np.hypot(offset(kx-cx)*image.shape[1], offset(ky-cy)*image.shape[0]),
                      np.hypot(offset(kx+cx)*image.shape[1], offset(ky+cy)*image.shape[0]))
    lobe = band & (dist <= 1.5)
    concentration = float(power[lobe].sum()/band_power)
    if concentration < min_concentration or band_power/power.sum() < .12:
        return None
    # Refine frequency continuously around the FFT peak (one-dimensional parabolas).
    def refine(axis):
        n = power.shape[axis]
        index = peak[axis]
        if axis == 1 and index in (0, n-1):
            return 0.
        indices = [(index-1) % n, index, (index+1) % n]
        values = np.log(np.take(peak_power[:, peak[1]] if axis == 0 else peak_power[peak[0]],
                                indices).clip(1e-18))
        curvature = values[0] - 2*values[1] + values[2]
        return float(np.clip(.5*(values[0]-values[2])/curvature, -.5, .5)) if curvature < -1e-10 else 0.
    fy, fx = cy + refine(0)/fft_shape[0], cx + refine(1)/fft_shape[1]
    inverse_period_px = float(np.hypot(fx, fy))
    period_px = 1/inverse_period_px
    if not PERIOD_BOUNDS[0] <= period_px <= min(PERIOD_BOUNDS[1], min(image.shape)/2.25):
        return None
    sx, sy = spacing or (1., 1.)
    inverse_period = float(np.hypot(fx/sx, fy/sy))
    angle = float((np.degrees(np.arctan2(fy/sy, fx/sx)) + 90) % 180)
    result = {"angle_deg": angle, "period_px": period_px, "period_nm": 1/inverse_period if spacing else None,
              "spectral_concentration": concentration, "fx": float(fx), "fy": float(fy),
              "width_px": None, "width_nm": None, "periodicity": None,
              "profile_repeatability": None}
    if not measure_width:
        return result
    cycles = fx*xx + fy*yy
    bins = 24
    phase_bin = np.floor((cycles % 1)*bins).astype(int).clip(0, bins-1)
    mass = np.bincount(phase_bin.ravel(), window.ravel(), minlength=bins)
    if verify_profile and mass.min() < .20*mass.mean():
        # Axis-aligned integer periods can populate fewer than 24 phases.
        # Coarsen the profile before treating sparse bins as low evidence.
        bins = min(16, max(6, int(period_px)-1))
        phase_bin = np.floor((cycles % 1)*bins).astype(int).clip(0, bins-1)
        mass = np.bincount(phase_bin.ravel(), window.ravel(), minlength=bins)
    if mass.min() < .20*mass.mean():
        return None if verify_profile else result
    profile = np.bincount(phase_bin.ravel(), (field*window).ravel(), minlength=bins)/mass
    prediction = profile[phase_bin]
    r2 = 1 - np.sum(window*(field-prediction)**2)/np.sum(window*field**2)
    result["periodicity"] = float(np.clip(r2, 0, 1))
    if verify_profile:
        # Split parallel to the normal so each half sees successive stripes
        # along a different segment of their length.
        tangent = -fy*(xx-(image.shape[1]-1)/2) + fx*(yy-(image.shape[0]-1)/2)
        halves = (window*(tangent < 0), window*(tangent >= 0))
        cross_error = 0.
        for fit, check in (halves, halves[::-1]):
            mass_fit = np.bincount(phase_bin.ravel(), fit.ravel(), minlength=bins)
            if (mass_fit < .12*mass_fit.mean()).any():
                return None
            folded = np.bincount(phase_bin.ravel(), (field*fit).ravel(), minlength=bins)/mass_fit
            cross_error += np.sum(check*(field-folded[phase_bin])**2)
        repetition = 1 - cross_error/np.sum(window*field**2)
        if repetition < .15:
            return None
        result["profile_repeatability"] = float(repetition)
    # Smooth the circular profile, then find sub-bin half-prominence crossings.
    profile = ndi.gaussian_filter1d(profile, .7, mode="wrap")
    peak_bin = int(profile.argmax())
    level = .5*(profile.max()+profile.min())
    if r2 < .23 or profile.max()-profile.min() < .16:
        return result
    edges = []
    for sign in (-1, 1):
        for step in range(1, bins):
            inside = profile[(peak_bin+sign*(step-1)) % bins]
            outside = profile[(peak_bin+sign*step) % bins]
            if outside <= level:
                edges.append(step - 1 + (inside-level)/max(inside-outside, 1e-8))
                break
    if len(edges) == 2:
        duty = sum(edges)/bins
        result["width_px"] = float(duty*period_px)
        result["width_nm"] = float(duty/inverse_period) if spacing else None
    return result

def _weighted_axial(angles_deg, weights):
    transformed = np.radians(2*np.asarray(angles_deg))
    mean = np.average(np.exp(1j*transformed), weights=weights)
    return float((np.degrees(np.angle(mean))/2) % 180), float(abs(mean))

def _median_field(records, key):
    values = [record[key] for record in records if record[key] is not None]
    return float(np.median(values)) if values else None

def _wide_stripe_tiles(image, spacing, window, stride, verify_profile=False):
    """Reuse the same spectrum on a half-resolution image for wider stripes."""
    if min(image.shape) < 2*window:
        return []
    coarse = ndi.gaussian_filter(image, 1.)[::2, ::2]
    coarse_spacing = tuple(2*step for step in spacing) if spacing else None
    shell = window//2
    tiles = []
    for cy in np.arange(shell, coarse.shape[0]-shell+1, stride):
        for cx in np.arange(shell, coarse.shape[1]-shell+1, stride):
            patch = coarse[cy-shell:cy+shell, cx-shell:cx+shell]
            measured = stripe_spectrum(patch, coarse_spacing, min_concentration=.32,
                                       verify_profile=verify_profile)
            if (measured is None or measured["period_px"] <= window/4.5
                    or (measured["periodicity"] or 0.) < .34):
                continue
            measured["period_px"] *= 2
            if measured["width_px"] is not None:
                measured["width_px"] *= 2
            measured["fx"] /= 2
            measured["fy"] /= 2
            tiles.append(dict(measured, x=int(2*cx), y=int(2*cy)))
    return tiles

def stripe_map(image, stripe_probability, spacing=None, window=64, stride=24, *, verify_profile=True):
    """Overlapping spectral windows, neural support and connected orientation domains."""
    height, width = image.shape
    shell = window//2
    y = np.unique(np.r_[np.arange(shell, height-shell+1, stride), height-shell])
    x = np.unique(np.r_[np.arange(shell, width-shell+1, stride), width-shell])
    wide = _wide_stripe_tiles(image, spacing, window, stride, verify_profile)
    records = {}
    for row, cy in enumerate(y):
        for col, cx in enumerate(x):
            selection = np.s_[cy-shell:cy+shell, cx-shell:cx+shell]
            support = float(stripe_probability[selection].mean())
            result = (stripe_spectrum(image[selection], spacing, verify_profile=verify_profile)
                      if support >= .38 else None)
            # Preserve a coherent native measurement. A nearby stronger wide
            # stripe can replace unresolved or weak native measurements.
            scale = 1
            if result is None or (result["periodicity"] or 0.) < .30:
                distances = [(tile["x"]-cx)**2 + (tile["y"]-cy)**2 for tile in wide]
                if distances and min(distances) <= (1.45*stride)**2:
                    result = wide[int(np.argmin(distances))]
                    scale = 2
            if result is not None:
                evidence_x, evidence_y = (result["x"], result["y"]) if scale == 2 else (int(cx), int(cy))
                records[row, col] = dict(result, x=int(cx), y=int(cy), support=support,
                                         scale=scale, evidence_x=evidence_x, evidence_y=evidence_y)
    # Voronoi-style non-overlapping cells give honest grid-based area estimates.
    y_edge = np.r_[0, (y[:-1]+y[1:])//2, height]
    x_edge = np.r_[0, (x[:-1]+x[1:])//2, width]
    domains, tiles, remaining = [], [], set(records)
    region_grid = np.zeros((len(y), len(x)), int)
    while remaining:
        anchor = max(sorted(remaining), key=lambda ij: records[ij]["spectral_concentration"])
        queue = [anchor]
        remaining.remove(anchor)
        angle_anchor = records[anchor]["angle_deg"]
        period_anchor = records[anchor]["period_px"]
        for row, col in queue:
            for neighbor in ((row-1, col), (row+1, col), (row, col-1), (row, col+1)):
                if neighbor not in remaining:
                    continue
                nearby = records[neighbor]
                if axial_distance(nearby["angle_deg"], angle_anchor) > 18:
                    continue
                if verify_profile and not period_anchor/1.35 <= nearby["period_px"] <= 1.35*period_anchor:
                    continue
                remaining.remove(neighbor)
                queue.append(neighbor)
        domain_id = len(domains)+1
        first_row = min(row for row, _ in queue)
        last_row = max(row for row, _ in queue)+1
        first_col = min(col for _, col in queue)
        last_col = max(col for _, col in queue)+1
        top, bottom = y_edge[first_row], y_edge[last_row]
        left, right = x_edge[first_col], x_edge[last_col]
        mask = np.zeros((bottom-top,right-left), bool)
        group = [records[ij] for ij in queue]
        orientation, resultant = _weighted_axial([t["angle_deg"] for t in group],
                                                [t["spectral_concentration"] for t in group])
        for (row, col), tile in zip(queue, group):
            region_grid[row, col] = domain_id
            mask[y_edge[row]-top:y_edge[row+1]-top,
                 x_edge[col]-left:x_edge[col+1]-left] = True
            tiles.append(dict(tile, domain_id=domain_id))
        props, = regionprops(mask.astype(np.uint8), spacing=(abs(spacing[1]), abs(spacing[0])) if spacing else (1., 1.))
        touches_edge = bool(top == 0 or bottom == height or left == 0 or right == width)
        pixel_rows,pixel_cols = np.nonzero(mask)
        support_pixels = len(pixel_rows)
        domains.append({
            "domain_id": domain_id, "angle_deg": orientation, "axial_resultant": resultant,
            "tile_count": len(group), "area_px2": support_pixels,
            "wide_tile_count": sum(t["scale"] == 2 for t in group),
            "window_count": len({(t["scale"],t["evidence_x"],t["evidence_y"]) for t in group}),
            "scan_axis_aligned": bool(min(axial_distance(orientation,0),
                                          axial_distance(orientation,90)) <= 3),
            "area_nm2": support_pixels*abs(spacing[0]*spacing[1]) if spacing else None,
            "centroid_x_px": float(pixel_cols.mean()+left),
            "centroid_y_px": float(pixel_rows.mean()+top),
            "eccentricity": float(props.eccentricity), "solidity": float(props.solidity),
            "aspect_ratio": float(props.axis_major_length/max(props.axis_minor_length, 1e-8)),
            "boundary_clipped": touches_edge, "period_px": _median_field(group, "period_px"),
            "period_nm": _median_field(group, "period_nm"), "width_px": _median_field(group, "width_px"),
            "width_nm": _median_field(group, "width_nm"), "periodicity": _median_field(group, "periodicity"),
            "profile_repeatability": _median_field(group, "profile_repeatability"),
        })
    return domains, tiles, region_grid, (x_edge, y_edge)

def vertex_geometry(vertices, spacing=None):
    physical = vertices * np.asarray(spacing or (1., 1.))
    edges = np.roll(physical, -1, axis=0) - physical
    sides = np.linalg.norm(edges, axis=1)
    dot_products = np.sum(-edges*np.roll(edges, 1, axis=0), axis=1)
    angles = np.degrees(np.arccos(np.clip(dot_products/(sides*np.roll(sides, 1)), -1, 1)))
    return float(sides.std()/sides.mean()), float(np.max(abs(angles-60))), sides

def _fit_triangle(mask):
    hull = convex_hull_image(mask)
    contour = max(find_contours(np.pad(hull, 1), .5), key=len)[:-1] - 1
    # Start near a corner. Starting along a straight side can add a
    # fourth point to an otherwise accurate closed RDP triangle.
    start = np.argmax(np.linalg.norm(contour - contour.mean(axis=0), axis=1))
    contour = np.roll(contour, -start, axis=0)
    contour = np.vstack([contour, contour[0]])
    fits = []
    for tolerance in np.geomspace(.65, .29*max(mask.shape), 18):
        points = approximate_polygon(contour, tolerance)
        if np.allclose(points[0], points[-1]):
            points = points[:-1]
        if len(points) != 3:
            continue
        vertices = points[:, ::-1]
        polygon_pixels = triangle_mask(mask.shape, vertices)
        iou = (polygon_pixels & mask).sum()/max((polygon_pixels | mask).sum(), 1)
        fits.append((iou, vertices))
    # The maximum-area triangle inscribed in the convex hull provides an
    # independent candidate when rounded corners frustrate simplification.
    border = contour[:-1]
    points = border[ConvexHull(border).vertices]
    if len(points) > 44:
        points = points[np.linspace(0,len(points),44,endpoint=False).astype(int)]
    from itertools import combinations
    triples = points[np.array(list(combinations(range(len(points)), 3)))]
    left, right = triples[:,1] - triples[:,0], triples[:,2] - triples[:,0]
    area = np.abs(left[:,0]*right[:,1] - left[:,1]*right[:,0])
    vertices = triples[area.argmax(), :, ::-1]
    polygon_pixels = triangle_mask(mask.shape, vertices)
    iou = (polygon_pixels & mask).sum()/max((polygon_pixels | mask).sum(), 1)
    fits.append((iou, vertices))
    return max(fits, key=lambda item: item[0]) if fits else (0., None)

def _termination_context(image, center, carrier, radius):
    """Coherent fixed-carrier demodulation. Winding is a proxy in one amplitude channel."""
    period = carrier["period_px"]
    radii = np.maximum([.80*period, 1.25*period], [radius+3, radius+10])
    cy, cx = center
    pad = ceil(radii[-1] + .90*period)
    y0, y1 = int(cy)-pad, int(cy)+pad+1
    x0, x1 = int(cx)-pad, int(cx)+pad+1
    if min(y0, x0) < 0 or y1 > image.shape[0] or x1 > image.shape[1]:
        return None
    local = image[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    analytic = ndi.gaussian_filter(local * np.exp(-2j*np.pi*(carrier["fx"]*xx + carrier["fy"]*yy)),
                                   sigma=.36*period)
    phi = np.arange(96)*2*np.pi/96
    charges = []
    for ring in radii:
        coords = [cy-y0 + ring*np.sin(phi), cx-x0 + ring*np.cos(phi)]
        z = (ndi.map_coordinates(analytic.real, coords, order=1) +
             1j*ndi.map_coordinates(analytic.imag, coords, order=1))
        increment = np.angle(np.roll(z, -1) * z.conj())
        amp = abs(z)
        if np.quantile(amp, .10) < max(.035, .24*np.median(amp)) or abs(increment).max() > np.pi/2:
            return None
        charges.append(int(round(increment.sum()/(2*np.pi))))
    return charges[0] if charges[0] == charges[1] and abs(charges[0]) <= 1 else None

def _triangle_side_contrast(image, vertices):
    """Signed, locally normalized amplitude change across each polygon side."""
    center = vertices.mean(axis=0)
    start = np.floor(vertices.min(axis=0) - 4).astype(int).clip(0)
    stop = np.ceil(vertices.max(axis=0) + 5).astype(int)
    local = image[start[1]:stop[1], start[0]:stop[0]]
    low, high = np.percentile(local, [10, 90])
    scale = max(float(high-low), .10)
    contrasts = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        edge = b-a
        perpendicular = np.array([-edge[1], edge[0]])/np.linalg.norm(edge)
        sign = 1 if np.dot(perpendicular, center-a) > 0 else -1
        offset = sign*perpendicular*2.4
        line = a + np.linspace(.18,.82,13)[:,None]*edge
        inside = ndi.map_coordinates(image,(line+offset)[:,::-1].T,order=1,mode="nearest")
        outside = ndi.map_coordinates(image,(line-offset)[:,::-1].T,order=1,mode="nearest")
        contrasts.append(float(np.median(inside-outside)/scale))
    return contrasts

def triangle_candidates(image, probability, tiles, spacing=None, threshold=.60, *,
                        verify_context=True):
    components, _ = ndi.label(probability >= threshold, structure=np.ones((3, 3), dtype=int))
    output = []
    sources = tiles
    if verify_context:
        # A wide estimate can be displayed at several grid locations.
        sources = {(t["scale"], t["evidence_x"], t["evidence_y"]):
                   dict(t,x=t["evidence_x"],y=t["evidence_y"]) for t in tiles}.values()
    for component in regionprops(components):
        if component.area < 48 or component.area > .25*image.size:
            continue
        y0, x0, y1, x1 = component.bbox
        if min(y0, x0, image.shape[0]-y1, image.shape[1]-x1) < 4:
            continue
        local = ndi.binary_fill_holes(component.image)
        iou, vertices = _fit_triangle(local)
        iy0, ix0 = max(0, y0-4), max(0, x0-4)
        iy1, ix1 = min(image.shape[0], y1+4), min(image.shape[1], x1+4)
        crop = image[iy0:iy1, ix0:ix1]
        seed = components[iy0:iy1, ix0:ix1] == component.label
        score = probability[iy0:iy1, ix0:ix1] * seed
        core = seed & (score >= max(.83, threshold))
        if not core.any():
            core = seed
        sign = 1 if np.median(crop[core]) >= 0 else -1
        signed = sign * crop
        distance = ndi.distance_transform_edt(~seed)
        best = (iou, local, vertices, x0, y0, iou)
        # A model proposal can be rounded at the corners. Recover amplitude
        # boundaries near its footprint, using only regions that overlap its core.
        for quantile in (.13, .27, .44):
            level = max(.13, float(np.quantile(signed[core], quantile)))
            regions, count = ndi.label((signed >= level) & (distance <= 4))
            core_overlap = np.bincount(regions[core], minlength=count+1)
            core_overlap[0] = 0
            if core_overlap.max() < .58*core.sum():
                continue
            refined = ndi.binary_fill_holes(regions == core_overlap.argmax())
            agreement = (refined & seed).sum()/max((refined | seed).sum(), 1)
            if agreement < .48 or refined.sum() < 48:
                continue
            refined_iou, refined_vertices = _fit_triangle(refined)
            rank = refined_iou - .10*(1-agreement)
            if rank > best[0]:
                best = (rank, refined, refined_vertices, ix0, iy0, refined_iou)
        _, local, vertices, fit_x, fit_y, iou = best
        if vertices is None or iou < .55:
            continue
        vertices = vertices + [fit_x, fit_y]
        cv, angle_error, sides = vertex_geometry(vertices, spacing)
        if min(vertex_geometry(vertices)[2]) < 7:
            continue
        cy, cx = component.centroid
        radius = float(np.linalg.norm(vertices-[cx, cy], axis=1).max())
        annulus = [t for t in sources if max(radius*.8, 8) <= np.hypot(cx-t["x"], cy-t["y"]) <= radius+48]
        angle_separation = max((float(axial_distance(a["angle_deg"], b["angle_deg"]))
                                for a in annulus for b in annulus
                                if np.hypot(a["x"]-b["x"], a["y"]-b["y"]) >= 20), default=None)
        strongest = max(annulus, key=lambda t: t["spectral_concentration"], default=None)
        winding = None
        if strongest and len(annulus) >= 2 and angle_separation is not None and angle_separation < 23:
            winding = _termination_context(image, (cy, cx), strongest, radius)
        context = ("mixed orientations" if angle_separation is not None and angle_separation >= 30
                   else "stripe termination cue" if winding in (-1, 1)
                   else "coherent stripe context" if winding == 0 else "unresolved")
        geometry = ("near-equilateral" if cv <= .13 and angle_error <= 13
                    else "asymmetric" if cv >= .20 or angle_error >= 20 else "intermediate")
        edge_contrast = _triangle_side_contrast(image,vertices)
        boundary_support = max(min(edge_contrast), -max(edge_contrast))
        output.append({"candidate_id": len(output)+1, "center_x_px": float(cx), "center_y_px": float(cy),
                       "vertices_px": vertices.tolist(), "area_px2": int(local.sum()),
                       "side_lengths": sides.tolist(), "side_unit": "nm" if spacing else "px",
                       "side_cv": cv, "max_angle_deviation_deg": angle_error, "triangle_fit_iou": float(iou),
                       "boundary_support": boundary_support,
                       "boundary_supported": bool(boundary_support >= 0),
                       "shape": geometry, "model_score": float(probability[components == component.label].mean()),
                       "background_angle_separation_deg": angle_separation,
                       "context_tile_count": len(annulus), "amplitude_phase_winding": winding,
                       "context_cue": context})
    return output

@torch.inference_mode()
def analyze_frame(model, image, spacing=None, *, threshold=.60, maps=False, verify=True):
    native = clean(image)
    classifier = model(torch.from_numpy(native)[None, None]).softmax(1)[0].numpy()
    fft = stripe_spectrum(native, spacing, min_concentration=.16, measure_width=False)
    domains, tiles, grid, edges = stripe_map(native, classifier[1], spacing, verify_profile=verify)
    candidates = triangle_candidates(native, classifier[2], tiles, spacing, threshold, verify_context=verify)
    summary = {
        "global_fft_angle_deg": fft["angle_deg"] if fft else None,
        "global_fft_period_px": fft["period_px"] if fft else None,
        "domain_count": len(domains), "tile_count": len(tiles),
        "wide_tile_count": sum(t["scale"] == 2 for t in tiles),
        "resolved_coverage": sum(d["area_px2"] for d in domains)/native.size,
        "median_period_px": _median_field(tiles, "period_px"),
        "median_period_nm": _median_field(tiles, "period_nm"),
        "median_width_px": _median_field(tiles, "width_px"),
        "median_width_nm": _median_field(tiles, "width_nm"),
        "periodicity": _median_field(tiles, "periodicity"), "triangle_count": len(candidates),
        "profile_repeatability": _median_field(tiles, "profile_repeatability"),
        "width_tile_count": sum(t["width_px"] is not None for t in tiles),
    }
    result = {"summary": summary, "domains": domains, "tiles": tiles, "triangles": candidates}
    if maps:
        result.update({"normalized": native, "probabilities": classifier, "domain_grid": grid, "edges": edges})
    return result

