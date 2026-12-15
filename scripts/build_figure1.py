"""Generate Figure 1 from the V6 manuscript and the numerical filter banks."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source-docx", type=Path, default=ROOT / "ShapeNets_v6af 4.docx")
parser.add_argument("--particles", type=Path, default=ROOT / "advisor_revision_v4/repository/outputs/particles")
parser.add_argument("--graphene-bank", type=Path, default=HERE.parent / "graphene/initial_graphene_bank.npz")
parser.add_argument("--output-dir", type=Path, default=HERE)
args = parser.parse_args()
DOCX, PARTICLES, GRAPHENE = args.source_docx, args.particles, args.graphene_bank
args.output_dir.mkdir(parents=True, exist_ok=True)
STEM = "Figure_01_ShapeNet_filter_workflows"


def decode(z, n):
    data = z.read(f"word/media/image{n}.png")
    with Image.open(BytesIO(data)) as im:
        return im.convert("RGB")


with ZipFile(DOCX) as z:
    original = decode(z, 1)
    graphene_results = decode(z, 4)

with np.load(GRAPHENE, allow_pickle=False) as bank:
    assert tuple(bank["family_names"]) == ("5-ring", "6-ring", "7-ring", "5–7 pair", "8-ring")
    graphene_filters = bank["kernels"][[0, 6, 12, 48, 18]]
with np.load(PARTICLES / "filter_arrays.npz", allow_pickle=False) as bank:
    particle_filters = bank["trained"][[4, 6, 10]]
with np.load(PARTICLES / "cssas_0146_masked.npz", allow_pickle=False) as data:
    particle_input = data["image"]
    particle_classes = data["classes"]
    particle_lengths = np.ma.masked_invalid(data["length_nm"])

class_colors = mpl.colors.ListedColormap(["#171526", "#298fce", "#299d60", "#edbd31"])
length_colors = mpl.colormaps["viridis"].with_extremes(bad="#e5e5e5")

WIDTH, HEIGHT = 8.30, 5.70
ink, sub, rule = "#172530", "#3e5666", "#b4c0c9"
accents = ["#346581", "#675681", "#278176", "#8b6345"]
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})
fig = plt.figure(figsize=(WIDTH, HEIGHT))
base = fig.add_axes([0, 0, 1, 1])
base.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
base.set_axis_off()


def label(x, y, value, *, size=8.5, color=ink, weight="normal", ha="center"):
    base.text(x, y, value, fontsize=size, color=color, weight=weight,
              va="center", ha=ha, linespacing=1.27, zorder=8)


def square(x, y, side, arr, *, cmap=None, vmin=None, vmax=None,
           interpolation="nearest", border=False):
    ax = fig.add_axes([(x-side/2)/WIDTH, 1-(y+side/2)/HEIGHT,
                       side/WIDTH, side/HEIGHT])
    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interpolation)
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(border)
        if border:
            spine.set_color("#c5d0d9")
            spine.set_linewidth(0.45)
    return ax


def arrow(x0, x1, y, color):
    base.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                  mutation_scale=11, color=color,
                                  linewidth=1.4, zorder=6, shrinkA=0, shrinkB=0))


def source_crop(box):
    return original.crop(box)


def filter_row(values, labels, y, *, array=False):
    n = len(values)
    if n == 5:
        centers = np.linspace(2.20, 4.43, 5)
        side, font = 0.47, 7.75
    else:
        centers = [2.38, 3.30, 4.22]
        side, font = 0.64, 8.25
    for x, value, name in zip(centers, values, labels):
        if array:
            bound = float(np.abs(value).max())
            square(x, y, side, value, cmap="RdBu_r", vmin=-bound, vmax=bound,
                   border=True)
        else:
            square(x, y, side, value, border=True)
        label(x, y+0.40, name, size=font)


def image_scale(x, y, image):
    # Same calibration as Figure 6: 20 nm / 0.25658 nm per prepared pixel.
    ax = square(x, y, 0.81, image, cmap="gray", vmin=0, vmax=1)
    x0, y0 = 30, 471
    x1 = x0+20/0.25658
    ax.plot([x0, x1], [y0, y0], color="white", linewidth=1.35,
            solid_capstyle="butt")
    ax.text((x0+x1)/2, y0-17, "20 nm", color="white", ha="center",
            va="bottom", fontsize=5.4, weight="medium",
            bbox=dict(facecolor="#222222", edgecolor="none", pad=0.3, alpha=.75))


# The filter column is the visual anchor. Input images and outputs have equal footprint.
base.add_patch(Rectangle((1.88, .08), 2.85, 5.20, facecolor="#eef4f8",
                         edgecolor="none", zorder=0))
for x, h in [(0.92, "Experimental image"), (3.30, "Analytical filters"),
             (5.50, "Predictor"), (7.31, "Targets")]:
    label(x, 0.30, h, size=9.8, weight="bold")

rows = [
    ("a", "BFO", "HAADF-STEM", "Cellwise MLP", "Displacement\nand ordering"),
    ("b", "Graphene", "STEM", "Dense decoder", "Site reconstruction\nfrom resolved rings"),
    ("c", "Ferroelectric", "PFM amplitude", "Multiscale CNN", "Spectral and\ncontour metrology"),
    ("d", "Particles", "STEM", "Encoder–decoder", "Class and\ngeometry heads"),
]
ys = [1.10, 2.30, 3.50, 4.70]
for (a, title, im_label, head, head_note), y, color in zip(rows, ys, accents):
    base.plot([.10, 8.19], [y-.63, y-.63], color=rule, linewidth=.65, zorder=2)
    label(.14, y-.41, a, weight="bold", size=11.1, ha="left", color=color)
    label(.92, y-.49, title, weight="bold", size=8.85)
    label(.92, y+.51, im_label, size=7.85, color=sub)
    label(5.50, y-.10, head, size=8.1, weight="bold")
    label(5.50, y+.17, head_note, size=7.50, color=sub)
    for lo, hi in [(1.40, 1.87), (4.74, 4.99), (6.10, 6.36)]:
        arrow(lo, hi, y, color)

square(.92, ys[0], .81, source_crop((113, 252, 475, 614)))
filter_row(
    [source_crop((677, 322, 864, 509)), source_crop((889, 322, 1076, 509)),
     source_crop((1102, 322, 1289, 509))],
    ["Local", "Two-cell", "Four-cell"], ys[0])
for x, box, name in [
    (6.83, (1855, 276, 2117, 538), r"$P_y$ displacement"),
    (7.79, (2168, 276, 2430, 538), "Four-cell order"),
]:
    square(x, ys[0], .79, source_crop(box))
    label(x, ys[0]+.50, name, size=7.5)

square(.92, ys[1], .81, graphene_results.crop((10, 74, 942, 1006)))
filter_row(graphene_filters, ["5-ring", "6-ring", "7-ring", "8-ring", "5–7 pair"], ys[1], array=True)
for x, box, name in [
    (6.83, (10, 1570, 942, 2502), "Ring classes"),
    (7.79, (974, 74, 1906, 1006), "Rebuilt sites"),
]:
    square(x, ys[1], .79, graphene_results.crop(box))
    label(x, ys[1]+.50, name, size=7.5)

square(.92, ys[2], .81, source_crop((113, 822, 475, 1184)))
filter_row(
    [source_crop((677, 888, 864, 1075)), source_crop((889, 888, 1076, 1075)),
     source_crop((1102, 888, 1289, 1075))],
    ["Cosine", "Sine", "Triangle"], ys[2])
for x, box, name in [
    (6.83, (1855, 841, 2117, 1103), "Stripe axis"),
    (7.79, (2168, 841, 2430, 1103), "Simulated mask"),
]:
    square(x, ys[2], .79, source_crop(box))
    label(x, ys[2]+.50, name, size=7.5)

image_scale(.92, ys[3], particle_input)
filter_row(particle_filters, ["Rectangle", "Rotated rectangle", "Soft disk"], ys[3], array=True)
square(6.83, ys[3], .79, particle_classes, cmap=class_colors, vmin=-.5, vmax=3.5)
square(7.79, ys[3], .79, particle_lengths, cmap=length_colors, vmin=0, vmax=16)
label(6.83, ys[3]+.50, "Shape class", size=7.5)
label(7.79, ys[3]+.50, "Length map", size=7.5)

base.plot([.10, 8.19], [5.32, 5.32], color=rule, linewidth=.65)
for x, note in [(1.10, "Simulate labeled images"), (3.20, "Train and select"),
                (5.28, "Apply to experiment"), (7.32, "Compare with references")]:
    label(x, 5.51, note, size=7.5, weight="bold", color=sub)
for lo, hi in [(2.02, 2.37), (4.04, 4.41), (6.14, 6.43)]:
    arrow(lo, hi, 5.51, sub)

for suffix in ("svg", "pdf", "png"):
    fig.savefig(args.output_dir/f"{STEM}.{suffix}", dpi=400)
fig.savefig(args.output_dir/"figure1_preview.png", dpi=148)
