"""Particle implementation extracted from particle_net_CSSAS2; no scientific changes to training."""
from pathlib import Path
import copy,json,time,zipfile,shutil
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from scipy.ndimage import gaussian_filter,binary_dilation,label,zoom
from scipy.optimize import linear_sum_assignment
from skimage.exposure import equalize_adapthist
import h5py
shape_names=['Background','Circle','Square','Rectangle']

"""Synthetic, non-overlapping shape scenes with varied microscopy-like appearance."""

import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation


def make_scene(seed):
    rng = np.random.default_rng(seed)
    n = 128
    yy, xx = np.mgrid[:n, :n]
    ids = np.zeros((n, n), np.int32)
    classes = np.zeros((n, n), np.uint8)
    signal = np.zeros((n, n), np.float32)
    records = []
    # Covers smaller and larger projected sizes than the old 20–29 px range.
    kinds = list(rng.permutation([1, 2, 3, 1, 2, 3, 1, 2, 3]))
    for kind in kinds:
        length = float(rng.uniform(14, 38))
        ratio = 1.0 if kind != 3 else float(rng.uniform(1.35, 3.0))
        width = length / ratio
        theta = float(rng.uniform(0, np.pi))
        c, s = np.cos(theta), np.sin(theta)
        for attempt in range(1500):
            cx, cy = rng.uniform(12, 116, 2)
            u = (xx - cx) * c + (yy - cy) * s
            v = -(xx - cx) * s + (yy - cy) * c
            q = 2.0 if kind == 1 else float(rng.uniform(3.5, 12))
            mask = (np.abs(u / (length / 2)) ** q + np.abs(v / (width / 2)) ** q) <= 1
            if not np.any(mask & binary_dilation(ids > 0, iterations=2)) and not (
                mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
            ):
                break
        else:
            raise RuntimeError("Could not place separated particles")
        ident = len(records) + 1
        ids[mask] = ident
        classes[mask] = kind
        tex = gaussian_filter(rng.normal(size=(n, n)), rng.uniform(0.7, 2.5))
        tex /= tex.std() + 1e-6
        shade = (u / (length / 2)) * rng.uniform(-0.12, 0.12) + (
            v / (width / 2)
        ) * rng.uniform(-0.10, 0.10)
        signal[mask] = np.clip(
            rng.uniform(0.30, 0.95)
            * (1 + rng.uniform(0.02, 0.16) * tex[mask] + shade[mask]),
            0,
            None,
        )
        records.append(
            {
                "id": ident,
                "class": ["background", "circle", "square", "rectangle"][kind],
                "length_px": length,
                "width_px": width,
                "aspect_ratio": ratio,
                "orientation_rad": theta,
            }
        )
    bg = gaussian_filter(rng.normal(size=(n, n)), rng.uniform(7, 22))
    bg /= bg.std() + 1e-6
    fine = gaussian_filter(rng.normal(size=(n, n)), rng.uniform(0.4, 1.5))
    fine /= fine.std() + 1e-6
    background = (
        rng.uniform(0.03, 0.18)
        + rng.uniform(0.01, 0.09) * bg
        + rng.uniform(0.005, 0.04) * fine
    )
    image = gaussian_filter(signal, rng.uniform(0.6, 1.8)) + background
    # Approximate counting noise and read noise; these are not calibrated camera physics.
    counts = rng.uniform(20, 100)
    image = rng.poisson(np.maximum(image, 0) * counts) / counts
    image = image + rng.normal(0, rng.uniform(0.01, 0.06), (n, n))
    return {
        "image": np.clip(image, 0, 1).astype(np.float32),
        "ids": ids,
        "classes": classes,
        "records": records,
    }
class ShapeBank(nn.Module):
    def __init__(self, k=33):
        super().__init__()
        self.a = nn.Parameter(torch.linspace(-1.5, 1.5, 8))
        self.b = nn.Parameter(torch.linspace(-1.3, 0.5, 8))
        self.r = nn.Parameter(torch.linspace(-1.5, 1.5, 4))
        self.angle = nn.Parameter(torch.arange(8) * np.pi / 8)
        y, x = torch.meshgrid(
            torch.arange(k) - k // 2, torch.arange(k) - k // 2, indexing="ij"
        )
        self.register_buffer("x", x.float())
        self.register_buffer("y", y.float())
        # Size-diverse starting shapes; these parameters remain learnable.
        with torch.no_grad():
            side_a = torch.tensor([4.0, 7.0, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0])
            side_b = torch.tensor([3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0])
            radii = torch.tensor([2.5, 5.0, 9.0, 14.0])
            self.a.copy_(torch.logit(((side_a - 2) / 28).clamp(0.001, 0.999)))
            self.b.copy_(torch.logit(((side_b - 2) / 28).clamp(0.001, 0.999)))
            self.r.copy_(torch.logit(((radii - 1.5) / 13.5).clamp(0.001, 0.999)))

    def kernels(self):
        a = 2 + 28 * self.a.sigmoid()
        b = 2 + 28 * self.b.sigmoid()
        r = 1.5 + 13.5 * self.r.sigmoid()
        c = self.angle.cos()[:, None, None]
        s = self.angle.sin()[:, None, None]
        u = c * self.x + s * self.y
        v = -s * self.x + c * self.y
        rect = torch.sigmoid((a[:, None, None] / 2 - u.abs()) / 0.6) * torch.sigmoid(
            (b[:, None, None] / 2 - v.abs()) / 0.6
        )
        circ = torch.sigmoid(
            (r[:, None, None] - torch.sqrt(self.x**2 + self.y**2 + 1e-6)) / 0.6
        )
        k = torch.cat([rect, circ])
        k = k - k.mean((1, 2), keepdim=True)
        return k / (k.abs().sum((1, 2), keepdim=True) + 1e-6)

    def forward(self, x):
        # Linear FFT correlation is numerically equivalent to same-padded conv2d.
        # It is considerably faster for the larger 33-pixel support on CPU.
        kernels = self.kernels()[:, None]
        k = kernels.shape[-1]
        h, w = x.shape[-2:]
        fft_shape = (h + k - 1, w + k - 1)
        image_spectrum = torch.fft.rfft2(x, s=fft_shape)
        kernel_spectrum = torch.fft.rfft2(kernels.flip((-2, -1)), s=fft_shape)
        full = torch.fft.irfft2(
            image_spectrum * kernel_spectrum.transpose(0, 1), s=fft_shape
        )
        pad = k // 2
        return full[:, :, pad : pad + h, pad : pad + w]


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1),
        nn.GroupNorm(4, b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class ShapeNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.bank = ShapeBank()
        self.e0 = block(13, 16)
        self.e1 = block(16, 32)
        self.e2 = block(32, 48)
        self.b = block(48, 64)
        self.d2 = block(112, 48)
        self.d1 = block(80, 32)
        self.d0 = block(48, 16)
        self.class_head = nn.Conv2d(16, 4, 1)
        self.geometry_head = nn.Conv2d(16, 6, 1)

    def forward(self, x):
        a = self.e0(torch.cat([x, self.bank(x)], 1))
        b = self.e1(F.avg_pool2d(a, 2))
        c = self.e2(F.avg_pool2d(b, 2))
        d = self.b(F.avg_pool2d(c, 2))
        for layer, skip in [(self.d2, c), (self.d1, b), (self.d0, a)]:
            d = layer(
                torch.cat(
                    [
                        F.interpolate(
                            d,
                            size=skip.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                        skip,
                    ],
                    1,
                )
            )
        g = self.geometry_head(d)
        return self.class_head(d), torch.cat([F.softplus(g[:, :2]), g[:, 2:]], 1)
def make_dataset(first_seed, count):
    scenes = []
    for index in range(count):
        for attempt in range(100):
            try:
                scene = make_scene(first_seed + index * 100 + attempt)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError('Unable to place non-overlapping particles.')
        geometry = np.zeros((6, 128, 128), dtype=np.float32)
        for particle in scene['records']:
            mask = scene['ids'] == particle['id']
            theta = particle['orientation_rad']
            geometry[:, mask] = np.array([
                particle['length_px'] / 32, particle['width_px'] / 32,
                np.cos(2 * theta), np.sin(2 * theta),
                np.cos(4 * theta), np.sin(4 * theta)
            ], dtype=np.float32)[:, None]
        scene['geometry'] = geometry
        scenes.append(scene)
    return scenes
def shape_geometry_loss(logits, geometry, labels, target):
    foreground = labels > 0
    rectangles = labels == 3
    squares = labels == 2
    class_loss = F.cross_entropy(logits, labels, weight=logits.new_tensor([.25, 1, 1, 1]))
    size_loss = (F.smooth_l1_loss(geometry[:, :2], target[:, :2], reduction='none')
                 * foreground[:, None]).sum() / foreground.sum().clamp_min(1)
    rect_loss = (((geometry[:, 2:4] - target[:, 2:4]) ** 2)
                 * rectangles[:, None]).sum() / rectangles.sum().clamp_min(1)
    square_loss = (((geometry[:, 4:6] - target[:, 4:6]) ** 2)
                   * squares[:, None]).sum() / squares.sum().clamp_min(1)
    return class_loss + 3 * size_loss + .5 * (rect_loss + square_loss)

def data_loader(scenes, batch_size, shuffle=False):
    images = torch.from_numpy(np.stack([s['image'] for s in scenes])[:, None]).float()
    labels = torch.from_numpy(np.stack([s['classes'] for s in scenes])).long()
    targets = torch.from_numpy(np.stack([s['geometry'] for s in scenes])).float()
    return DataLoader(TensorDataset(images, labels, targets), batch_size=batch_size, shuffle=shuffle)
def evaluate_synthetic(model, scenes, device="cpu"):
    true_count = predicted_count = matched_count = correct_count = 0
    length_errors, width_errors, aspect_errors = [], [], []
    square_angle_errors, rectangle_angle_errors = [], []
    per_class = {name.lower(): {'true': 0, 'correct_matched': 0} for name in shape_names[1:]}
    for scene in scenes:
        with torch.no_grad():
            logits, geometry = model(torch.from_numpy(scene['image'][None, None]).to(device))
            prediction = logits.argmax(1)[0].cpu().numpy()
            geometry = geometry[0].cpu().numpy()
        components, count = label(prediction > 0)
        predicted_ids = [i for i in range(1, count + 1) if (components == i).sum() >= 8]
        records = scene['records']
        for particle in records: per_class[particle['class']]['true'] += 1
        true_count += len(records); predicted_count += len(predicted_ids)
        if not records or not predicted_ids: continue
        iou = np.zeros((len(records), len(predicted_ids)))
        for i, particle in enumerate(records):
            truth = scene['ids'] == particle['id']
            for j, ident in enumerate(predicted_ids):
                mask = components == ident
                iou[i, j] = (truth & mask).sum() / max((truth | mask).sum(), 1)
        rows, cols = linear_sum_assignment(-iou)
        for i, j in zip(rows, cols):
            if iou[i, j] < .5: continue
            matched_count += 1
            mask = components == predicted_ids[j]
            predicted_class = int(np.bincount(prediction[mask], minlength=4)[1:].argmax() + 1)
            if shape_names[predicted_class].lower() != records[i]['class']: continue
            correct_count += 1
            per_class[records[i]['class']]['correct_matched'] += 1
            predicted_length = float(np.median(geometry[0, mask]) * 32)
            predicted_width = float(np.median(geometry[1, mask]) * 32)
            length_errors.append(abs(predicted_length - records[i]['length_px']))
            width_errors.append(abs(predicted_width - records[i]['width_px']))
            aspect_errors.append(abs(predicted_length / max(predicted_width, 1e-6) - records[i]['aspect_ratio']))
            if predicted_class in (2, 3):
                multiplier, first, second = (4, 4, 5) if predicted_class == 2 else (2, 2, 3)
                period = 2 * np.pi / multiplier
                angle = np.arctan2(geometry[second, mask].mean(), geometry[first, mask].mean()) / multiplier
                error = abs((angle - records[i]['orientation_rad'] + period / 2) % period - period / 2)
                (square_angle_errors if predicted_class == 2 else rectangle_angle_errors).append(float(np.degrees(error)))
    return {'true_particles': true_count, 'predicted_components': predicted_count,
            'matched_particles': matched_count, 'correct_shapes_among_matched': correct_count,
            'detection_recall': matched_count / max(true_count, 1),
            'detection_precision': matched_count / max(predicted_count, 1),
            'shape_accuracy_among_matches': correct_count / max(matched_count, 1),
            'length_mae_px_on_correct_matches': float(np.mean(length_errors)) if length_errors else None,
            'width_mae_px_on_correct_matches': float(np.mean(width_errors)) if width_errors else None,
            'aspect_ratio_mae_on_correct_matches': float(np.mean(aspect_errors)) if aspect_errors else None,
            'square_angle_mae_deg_on_correct_matches': float(np.mean(square_angle_errors)) if square_angle_errors else None,
            'rectangle_angle_mae_deg_on_correct_matches': float(np.mean(rectangle_angle_errors)) if rectangle_angle_errors else None,
            'geometry_sample_count': len(length_errors), 'per_class': per_class}
SIZE=64
def make_image(seed, p=None, ratio=None, length=None, theta=None, center=None):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    if ratio is None:
        ratio = 1.0 if rng.random() < 0.50 else rng.uniform(1.16, 2.4)
    if p is None:
        draw = rng.random()
        if draw < 0.25 and ratio < 1.15:
            p = 2.0 if draw < 0.1 else float(rng.uniform(2.0, 2.6))
        elif draw < 0.55:
            p = 8.0
        else:
            p = float(rng.uniform(2.6 if ratio < 1.15 else 3.2, 7.9))
    if length is None:
        length = float(rng.uniform(19, 32))
    if theta is None:
        theta = float(rng.uniform(0, np.pi))
    if center is None:
        center = (float(rng.uniform(23, 41)), float(rng.uniform(23, 41)))
    width = length / ratio
    c, s = np.cos(theta), np.sin(theta)
    cx, cy = center
    u = (xx - cx) * c + (yy - cy) * s
    v = -(xx - cx) * s + (yy - cy) * c
    au = np.abs(u / (length / 2))
    av = np.abs(v / (width / 2))
    largest = np.maximum(au, av)
    if p >= 8:
        norm = largest
    else:
        exponent = min(2 + 6 * (p - 2) / max(8 - p, 1e-8), 256)
        norm = largest * (
            (au / (largest + 1e-12)) ** exponent + (av / (largest + 1e-12)) ** exponent
        ) ** (1 / exponent)
    mask = norm <= 1
    kind = 3 if ratio >= 1.15 else (1 if p < 2.6 else 2)
    cls = np.where(mask, kind, 0).astype("int64")
    bg = gaussian_filter(rng.normal(size=(SIZE, SIZE)), 8)
    bg /= bg.std() + 1e-6
    texture = gaussian_filter(rng.normal(size=(SIZE, SIZE)), 1)
    texture /= texture.std() + 1e-6
    im = np.where(mask, rng.uniform(0.65, 1.05) * (1 + 0.04 * texture), 0.0)
    im = (
        gaussian_filter(im, rng.uniform(0.35, 0.85))
        + rng.uniform(0.01, 0.04) * bg
        + rng.normal(0, rng.uniform(0.015, 0.05), (SIZE, SIZE))
    )
    geom = np.array(
        [
            length / 32,
            width / 32,
            np.cos(2 * theta),
            np.sin(2 * theta),
            np.cos(4 * theta),
            np.sin(4 * theta),
        ],
        np.float32,
    )
    return {
        "image": im.astype("float32"),
        "mask": mask,
        "cls": cls,
        "geo": geom,
        "kind": kind,
        "p": float(p),
        "ratio": float(ratio),
        "length": float(length),
        "width": float(width),
        "theta": float(theta),
        "square_orientation_valid": bool(kind == 2 and p >= 3.2),
    }
def prepare_cssas(path):
    with h5py.File(path, 'r') as file:
        group = file['Data/Image']
        keys = list(group.keys())
        if len(keys) != 1:
            raise ValueError(f'Select an image dataset from {keys}')
        raw = np.asarray(group[keys[0]]['Data']).squeeze()
    if raw.ndim != 2: raise ValueError(f'Expected a 2D image, got {raw.shape}')
    low, high = np.percentile(raw, [1, 99])
    if high <= low: raise ValueError('Image has insufficient intensity range.')
    normalized = np.clip((raw.astype(np.float32) - low) / (high - low), 0, 1)
    scale = model_width / max(raw.shape)
    prepared = zoom(normalized, (scale, scale), order=1)
    if use_local_contrast:
        prepared = equalize_adapthist(prepared, kernel_size=contrast_tile_size,
                                       clip_limit=contrast_clip_limit, nbins=256)
    return prepared.astype(np.float32), scale
model_width=512
use_local_contrast=True
contrast_tile_size=64
contrast_clip_limit=.01

def train(out, epochs=30):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cpu')
    torch.set_num_threads(4);torch.manual_seed(90);np.random.seed(90)
    model=ShapeNetV2().to(device)
    initial_filters=model.bank.kernels().detach().numpy().copy()
    train_scenes=make_dataset(2100000,240)
    validation_scenes=make_dataset(2200000,16)
    test_scenes=make_dataset(2300000,24)
    epochs = epochs
    batch_size = 8
    learning_rate = 0.0003

    training_loader = data_loader(train_scenes, batch_size, shuffle=True)
    validation_loader = data_loader(validation_scenes, batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    best_loss = float('inf')
    best_state = None

    for epoch in range(epochs):
        epoch_losses = []
        for training, loader in [(True, training_loader), (False, validation_loader)]:
            model.train(training)
            total, count = 0., 0
            with torch.set_grad_enabled(training):
                for images, labels, targets in loader:
                    images, labels, targets = images.to(device), labels.to(device), targets.to(device)
                    if training: optimizer.zero_grad(set_to_none=True)
                    logits, geometry = model(images)
                    loss = shape_geometry_loss(logits, geometry, labels, targets)
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                        optimizer.step()
                    total += loss.item() * len(images)
                    count += len(images)
            epoch_losses.append(total / count)
        history.append(epoch_losses)
        if epoch_losses[1] < best_loss:
            best_loss = epoch_losses[1]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
        print(f'Epoch {epoch + 1:02d}: train {epoch_losses[0]:.3f}, validation {epoch_losses[1]:.3f}')

    model.load_state_dict(best_state)
    model.eval()
    print('Selected validation epoch:', best_epoch)
    torch.save({'state':model.state_dict(),'seed':90,'epochs':epochs,'selected_epoch':best_epoch,
                'torch':str(torch.__version__),'source':'particle_net_CSSAS2.ipynb'},out/'particle_shapenet.pt')
    np.savez_compressed(out/'filter_arrays.npz',initial=initial_filters,trained=model.bank.kernels().detach().numpy())
    np.savetxt(out/'training_history.csv',np.c_[np.arange(1,epochs+1),history],delimiter=',',header='epoch,training_loss,validation_loss',comments='')
    metrics=evaluate_synthetic(model,test_scenes,device)
    metrics['selected_epoch']=best_epoch;metrics['torch']=str(torch.__version__)
    (out/'synthetic_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    return model,metrics

def load_model(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    model=ShapeNetV2();model.load_state_dict(checkpoint['state']);return model.eval()

def predict(model,image):
    with torch.inference_mode():
        logits,geometry=model(torch.from_numpy(image[None,None]))
    scores=logits.softmax(1)[0].numpy();geometry=geometry[0].numpy();classes=scores.argmax(0)
    length=geometry[0]*32;width=geometry[1]*32
    square=(np.degrees(np.arctan2(geometry[5],geometry[4]))/4)%90
    rectangle=(np.degrees(np.arctan2(geometry[3],geometry[2]))/2)%180
    masked=lambda a,m:np.where(m,a,np.nan)
    return dict(image=image,classes=classes,scores=scores,
        length_px=masked(length,classes>0),width_px=masked(width,classes>0),
        aspect_ratio=masked(length/np.maximum(width,1e-6),classes>0),
        square_angle_deg=masked(square,classes==2),rectangle_angle_deg=masked(rectangle,classes==3))
