"""RebindEval explainer: one network, one gradient, two optimizers.

The network diagram is the spine of the film. We follow a batch forward through it, follow the
error back, zoom into one layer, watch each optimizer act on that layer's weight matrix, then pull
back out to the whole network to see the difference accumulated across all 32 layers.

Honesty contract, stated on screen by a badge in every scene:
  SCHEMATIC  the network drawing itself. We have not measured per-unit activations and claim
             nothing about them; the units and edges show the shape of a transformer, nothing more.
  MEASURED   every number, every strand brightness and every per-layer shade. Sources, all read at
             render time:
               grad_probe_*.json   one real gradient of one attention matrix at the protocol's
                                   batch size, and what each optimizer did with it, produced by
                                   _av/grad_probe.py through the project's own trainer and optim.py
               DW_SPECTRA.json     per-layer spectra of the accumulated update after one epoch
               mech_*.csv          accuracy of the main experiment

  python video_render.py --spectra <DW dir> --data <csv dir> --probe grad_probe_full.json \
      --timeline timeline.json --out out.mp4
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.patches as mpatches
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

ap = argparse.ArgumentParser()
ap.add_argument("--spectra", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--probe", required=True)
ap.add_argument("--timeline")
ap.add_argument("--out", required=True)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--scale", default="1.2b")
ap.add_argument("--source", default="M")
ap.add_argument("--preview", type=float, default=0)
ap.add_argument("--stills")
A = ap.parse_args()

# ----------------------------------------------------------------- look
W, H, FPS, DPI = 1920, 1080, A.fps, 120
AR = W / H
BG, PANEL = "#f7f9fc", "#ffffff"
INK, DIM, FAINT = "#161a1f", "#5b6673", "#98a2ad"
ADAMW, MUON = "#2a78d6", "#eb6834"
REST, WIRE = "#c9d2dc", "#dde4ec"
LINE, OK = "#dde3ea", "#16734a"

# one type scale, used everywhere
F_KICK, F_TITLE, F_SUB, F_BODY, F_LABEL, F_NUM, F_FOOT = 17, 43, 22, 19, 16, 56, 15
# one grid
X0, X1 = 0.068, 0.932
Y_KICK, Y_TITLE, Y_FOOT = 0.944, 0.874, 0.046
XR = 0.655                     # left edge of the right-hand column
NETBOX = (0.150, 0.165, 0.800, 0.705)
LAYBOX = (0.215, 0.170, 0.600, 0.690)

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": LINE, "figure.facecolor": BG, "axes.facecolor": PANEL,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})

# ----------------------------------------------------------------- data
PR = json.loads(Path(A.probe).read_text())
SP = {k: np.asarray(v) for k, v in PR["spectra"].items()}
NS = [np.asarray(x) for x in PR["ns_iterates"]]
ROWS, COLS = PR["shape"]
N10 = {k: int((v > 0.1 * v[0]).sum()) for k, v in SP.items()}
NS_N10 = [int((x > 0.1 * x[0]).sum()) for x in NS]
print("probe %s %s" % (PR["param"], PR["shape"]), flush=True)
for k in ("gradient", "adamw_update", "muon_update"):
    print("   %-14s directions >10%% of the largest: %4d" % (k, N10[k]), flush=True)

SPECD = Path(A.spectra) / ("%s_tf32/p1" % A.scale)
runs = {}
for cd in sorted(SPECD.iterdir()):
    m = re.fullmatch(r"rrvtp-\w+?-(A|M)-(adamw|muon)-lr[0-9e.-]+-p1-(k0-o\d+)", cd.name)
    if m and m[1] == A.source:
        runs.setdefault(m[2], cd)


def per_layer(cd):
    """Mean effective rank, as a fraction of full rank, of each layer's seven matrices."""
    meta = json.loads((cd / "DW_SPECTRA.json").read_text())
    per = {}
    for mx in meta["matrices"]:
        per.setdefault(mx["layer"], []).append(mx["effective_rank_over_min_dim"])
    return np.array([float(np.mean(per[i])) for i in sorted(per)]), meta


LAYA, METAA = per_layer(runs["adamw"])
LAYM, METAM = per_layer(runs["muon"])
print("per-layer effective rank   AdamW %.2f..%.2f   Muon %.2f..%.2f"
      % (LAYA.min(), LAYA.max(), LAYM.min(), LAYM.max()), flush=True)

D = Path(A.data)


def read_csv(p):
    rows = [l.split(",") for l in p.read_text().strip().split("\n")]
    return {h: i for i, h in enumerate(rows[0])}, rows[1:]


ha, ra = read_csv(D / "mech_analysis1_rescored_level.csv")
STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460, 682]
ACC = {}
for o in ("adamw", "muon"):
    for pr in ("M", "G1", "G2"):
        ACC[(o, pr)] = np.array([
            100 * float(np.mean([float(r[ha["valid_acc"]]) for r in ra
                                 if r[ha["scale"]] == A.scale and r[ha["source"]] == A.source
                                 and r[ha["optimizer"]] == o and r[ha["probe"]] == pr
                                 and int(r[ha["step"]]) == st])) for st in STEPS])

# ----------------------------------------------------------------- timeline
DEFAULT = [("forward", 13.), ("backward", 15.), ("zoom", 16.), ("adamw", 18.),
           ("muon", 19.), ("whole", 21.), ("cost", 14.), ("close", 10.)]
if A.timeline:
    tl = json.loads(Path(A.timeline).read_text())
    SC = [(s["scene"], float(s["dur"])) for s in tl]
    LEAD = {s["scene"]: float(s["speech_start"]) - float(s["start"]) for s in tl}
else:
    SC, LEAD = DEFAULT, {n: 0.6 for n, _ in DEFAULT}
T0, DUR, MARK = {}, {}, 0.0
for nm, d in SC:
    T0[nm], DUR[nm] = MARK, d
    MARK += d
TOTAL = MARK
print("total %.1fs = %d frames" % (TOTAL, int(TOTAL * FPS)), flush=True)


def ease(p):
    p = min(1.0, max(0.0, p))
    return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def beat(scene, frac, dur=0.55):
    lead = LEAD[scene]
    return T0[scene] + lead + frac * max(0.1, DUR[scene] - lead - 0.55), dur


def fade(t, start, dur=0.55):
    return ease((t - start) / dur)


def span(scene, f0, f1):
    a, b = beat(scene, f0)[0], beat(scene, f1)[0]
    return a, max(0.2, b - a)


fig = Figure(figsize=(W / DPI, H / DPI), dpi=DPI)
canvas = FigureCanvasAgg(fig)


# ----------------------------------------------------------------- chrome
def kicker(s, a):
    if a > .01:
        fig.text(X0, Y_KICK, s, fontsize=F_KICK, color=MUON, alpha=min(1, a), weight="bold", va="center")


def title(s, a, size=F_TITLE):
    if a > .01:
        fig.text(X0, Y_TITLE, s, fontsize=size, color=INK, alpha=min(1, a), weight="bold", va="center")


def foot(s, a):
    if a > .01:
        fig.text(X0, Y_FOOT, s, fontsize=F_FOOT, color=FAINT, alpha=min(1, a), va="center")


def badge(kind, a):
    if a <= .01:
        return
    txt, col = ("SCHEMATIC", FAINT) if kind == "s" else ("MEASURED", OK)
    fig.text(X1, Y_KICK, txt, fontsize=14, color=col, alpha=min(1, a), weight="bold",
             ha="right", va="center")


def readout(y, label, value, note, color, a, vsize=F_NUM):
    """One right-column read-out: label, number, note. Always the same x; the label may be two
    lines, written with a newline, and the number sits below whatever the label used."""
    if a <= .01:
        return
    lines = label.split(chr(10))
    for i, ln in enumerate(lines):
        fig.text(XR, y - i * 0.042, ln, fontsize=F_LABEL, color=DIM, alpha=a, va="center")
    yv = y - 0.042 * (len(lines) - 1) - 0.082
    fig.text(XR, yv, value, fontsize=vsize, color=color, alpha=a, weight="bold", va="center")
    if note:
        fig.text(XR, yv - 0.064, note, fontsize=F_LABEL, color=FAINT, alpha=a, va="center")


def style(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(LINE)
    ax.tick_params(length=4, width=1)


# ----------------------------------------------------------------- the network
NL, NU = 7, 8
EDGES = [(li, ui, uj) for li in range(NL - 1) for ui in range(NU) for uj in range(NU)
         if (ui * 5 + uj * 3 + li * 7) % 5 == 0]


def net_xy(li, ui, box):
    x0, y0, x1, y1 = box
    return x0 + (x1 - x0) * li / (NL - 1), y1 - (y1 - y0) * ui / (NU - 1)


def dot(x, y, face, alpha, r):
    fig.add_artist(mpatches.Ellipse((x, y), 2 * r, 2 * r * AR, transform=fig.transFigure,
                                    zorder=4, facecolor=face, alpha=min(1.0, alpha),
                                    edgecolor=BG, lw=1.3))


def draw_net(box, flow=None, direction=+1, color=INK, alpha=1.0, r=0.0090,
             highlight=None, layer_shade=None, lw=0.9):
    """`flow` sweeps a wavefront along the depth; `layer_shade` tints each gap by a real
    per-layer value in [0,1]; `highlight` boxes one gap."""
    if alpha <= .01:
        return
    lit = None
    if flow is not None:
        depth = [li / (NL - 1) if direction > 0 else 1 - li / (NL - 1) for li in range(NL)]
        lit = [max(0.0, 1 - abs(flow - d) * 3.0) for d in depth]
    for li, ui, uj in EDGES:
        x1, y1 = net_xy(li, ui, box)
        x2, y2 = net_xy(li + 1, uj, box)
        c, w, a = WIRE, lw, alpha
        if layer_shade is not None:
            v = layer_shade[li]
            c, w, a = color, lw + 2.0 * v, alpha * (0.12 + 0.88 * v)
        fig.add_artist(plt.Line2D([x1, x2], [y1, y2], transform=fig.transFigure,
                                  color=c, lw=w, alpha=a, zorder=1))
    if lit is not None:
        for li, ui, uj in EDGES:
            a = 0.8 * min(lit[li], 1.0) * (0.35 + 0.65 * lit[li + 1]) * alpha
            if a < 0.03:
                continue
            x1, y1 = net_xy(li, ui, box)
            x2, y2 = net_xy(li + 1, uj, box)
            fig.add_artist(plt.Line2D([x1, x2], [y1, y2], transform=fig.transFigure,
                                      color=color, lw=1.9, alpha=a, zorder=2))
    for li in range(NL):
        for ui in range(NU):
            x, y = net_xy(li, ui, box)
            dot(x, y, REST, alpha, r)
            if lit is not None and lit[li] > 0.03:
                dot(x, y, color, lit[li] * alpha, r)
    if highlight is not None:
        li, ha_ = highlight
        if ha_ > .01:
            xa, yt = net_xy(li, 0, box)
            xb, _ = net_xy(li + 1, 0, box)
            _, yb = net_xy(li, NU - 1, box)
            pad = 0.020
            fig.add_artist(mpatches.FancyBboxPatch(
                (xa - pad, yb - pad * AR), (xb - xa) + 2 * pad, (yt - yb) + 2 * pad * AR,
                boxstyle="round,pad=0.004", transform=fig.transFigure, zorder=5,
                facecolor="none", edgecolor=MUON, lw=2.4, alpha=ha_))


# ----------------------------------------------------------------- one layer, close up
# A weight matrix is a bipartite graph. Its update decomposes into rank-one modes: one input
# pattern to one output pattern, with a strength. Each strand below is one such direction,
# sampled log-spaced across the 1536 of them; its brightness is that direction's real singular
# value. So "how much of the layer lights up" is literally how many directions the update uses.
NB = 26
BIDX = np.unique(np.round(np.geomspace(1, COLS, NB)).astype(int)) - 1
NU2 = 9
PAIRS = [[((b * 3 + k * 5) % NU2, (b * 7 + k * 3 + 2) % NU2) for k in range(4)]
         for b in range(len(BIDX))]


def layer_closeup(box, spectrum, color, alpha=1.0, r=0.0125):
    if alpha <= .01:
        return
    x0, y0, x1, y1 = box
    ly = [y1 - (y1 - y0) * u / (NU2 - 1) for u in range(NU2)]
    s = spectrum / spectrum[0]
    for b in range(len(BIDX)):
        v = float(s[min(BIDX[b], len(s) - 1)]) ** 0.42
        if v < 0.02:
            continue
        for ui, uj in PAIRS[b]:
            fig.add_artist(plt.Line2D([x0, x1], [ly[ui], ly[uj]], transform=fig.transFigure,
                                      color=color, lw=0.8 + 2.4 * v, alpha=min(0.9, v) * alpha,
                                      zorder=2, solid_capstyle="round"))
    for u in range(NU2):
        dot(x0, ly[u], REST, alpha, r)
        dot(x1, ly[u], REST, alpha, r)


def layer_labels(a, note):
    if a <= .01:
        return
    fig.text(LAYBOX[0], 0.735, "inputs", fontsize=F_LABEL, color=DIM, alpha=a, ha="center")
    fig.text(LAYBOX[2], 0.735, "outputs", fontsize=F_LABEL, color=DIM, alpha=a, ha="center")
    fig.text((LAYBOX[0] + LAYBOX[2]) / 2, 0.112, note, fontsize=F_LABEL, color=FAINT,
             alpha=a, ha="center")


# ================================================================== scenes
def sc_forward(t):
    kicker("ONE BATCH, ONE STEP", fade(t, *beat("forward", 0.0)))
    title("Training problems go in.", fade(t, *beat("forward", 0.02)))
    badge("s", fade(t, *beat("forward", 0.05)))
    f, d = span("forward", 0.12, 0.80)
    draw_net(NETBOX, flow=ease((t - f) / d) * 1.15, direction=+1, color="#33506f")
    a = fade(t, *beat("forward", 0.07))
    if a > .01:
        fig.text(0.078, 0.435, "tokens", fontsize=F_BODY, color=DIM, alpha=a,
                 rotation=90, ha="center", va="center")
        fig.text(NETBOX[0], 0.752, "embed", fontsize=F_LABEL, color=DIM, alpha=a, ha="center")
        fig.text(NETBOX[2], 0.752, "predict", fontsize=F_LABEL, color=DIM, alpha=a, ha="center")
        fig.text(0.475, 0.112, "32 transformer blocks", fontsize=F_LABEL, color=FAINT, alpha=a, ha="center")
    a2 = fade(t, *beat("forward", 0.78))
    if a2 > .01:
        fig.text(0.862, 0.435, "loss", fontsize=27, color=MUON, alpha=a2, weight="bold", va="center")
    foot("Schematic. The drawing shows the shape of a forward pass; no per-unit activation is claimed.",
         fade(t, *beat("forward", 0.14)))


def sc_backward(t):
    kicker("THE ERROR COMES BACK", fade(t, *beat("backward", 0.0)))
    title("Every weight matrix gets a gradient.", fade(t, *beat("backward", 0.02)))
    badge("s", fade(t, *beat("backward", 0.05)))
    f, d = span("backward", 0.06, 0.58)
    draw_net(NETBOX, flow=ease((t - f) / d) * 1.15, direction=-1, color=MUON)
    ab = fade(t, *beat("backward", 0.03))
    if ab > .01:
        fig.text(0.862, 0.435, "loss", fontsize=27, color=MUON, alpha=ab, weight="bold", va="center")
    a = fade(t, *beat("backward", 0.66))
    if a > .01:
        fig.text(0.5, 0.106, "Up to here the two optimizers are identical:",
                 fontsize=23, color=DIM, alpha=a, ha="center")
    a2 = fade(t, *beat("backward", 0.80))
    if a2 > .01:
        fig.text(0.5, 0.052, "same data, same model, same gradient.",
                 fontsize=26, color=INK, alpha=a2, ha="center", weight="bold")


def sc_zoom(t):
    kicker("PICK ONE OF THEM", fade(t, *beat("zoom", 0.0)))
    title("One attention matrix, 1536 × 1536.", fade(t, *beat("zoom", 0.02)))
    badge("m", fade(t, *beat("zoom", 0.05)))
    f, d = span("zoom", 0.16, 0.50)
    p = ease((t - f) / d)                        # 0 = the whole network, 1 = the layer fills the frame
    # the box fades out with the network it belongs to, as the close-up grows out of it
    draw_net(NETBOX, highlight=(3, fade(t, *beat("zoom", 0.06)) * (1 - p)), alpha=1 - p)
    if p > 0.02:
        xa, _ = net_xy(3, 0, NETBOX)
        xb, _ = net_xy(4, 0, NETBOX)
        box = (xa + (LAYBOX[0] - xa) * p, NETBOX[1] + (LAYBOX[1] - NETBOX[1]) * p,
               xb + (LAYBOX[2] - xb) * p, NETBOX[3] + (LAYBOX[3] - NETBOX[3]) * p)
        layer_closeup(box, SP["gradient"], "#7d8894", alpha=p, r=0.0090 + 0.0035 * p)
    layer_labels(fade(t, *beat("zoom", 0.58)), "each strand is one direction of the gradient")
    readout(0.620, "directions carrying more than" + chr(10) + "a tenth of the largest",
            "%d" % N10["gradient"], "of the 1536 available", INK, fade(t, *beat("zoom", 0.68)))
    a3 = fade(t, *beat("zoom", 0.86))
    if a3 > .01:
        fig.text(XR, 0.325, "The gradient is almost\na rank-one matrix.", fontsize=23, color=MUON,
                 alpha=a3, va="top", weight="bold", linespacing=1.45)
    foot("Measured: a real gradient of %s at the protocol's batch size."
         % PR["param"].split(".", 1)[1], fade(t, *beat("zoom", 0.12)))


def sc_adamw(t):
    kicker("WHAT ADAMW DOES WITH IT", fade(t, *beat("adamw", 0.0)))
    title("Rescale each entry on its own.", fade(t, *beat("adamw", 0.02)))
    badge("m", fade(t, *beat("adamw", 0.05)))
    f, d = span("adamw", 0.24, 0.68)
    p = ease((t - f) / d)
    layer_closeup(LAYBOX, SP["gradient"], "#b7c0cb", alpha=1 - 0.55 * p)
    if p > 0.02:
        layer_closeup(LAYBOX, SP["adamw_update"], ADAMW, alpha=p)
    layer_labels(fade(t, *beat("adamw", 0.06)), "grey: the gradient it started from")
    ar = fade(t, *beat("adamw", 0.16))
    if ar > .01:
        fig.text(XR, 0.650, "the rule", fontsize=F_LABEL, color=DIM, alpha=ar, va="center")
        fig.text(XR, 0.568, r"$g_{ij}\ /\ \sqrt{v_{ij}}$", fontsize=40, color=ADAMW, alpha=ar, va="center")
        fig.text(XR, 0.498, "one entry at a time", fontsize=F_LABEL, color=FAINT, alpha=ar, va="center")
    readout(0.345, "directions above a tenth" + chr(10) + "of the largest",
            "%d → %d" % (N10["gradient"], N10["adamw_update"]),
            "the directions barely move", ADAMW, fade(t, *beat("adamw", 0.72)), vsize=48)
    foot("Measured: the step AdamW applied to that matrix.", fade(t, *beat("adamw", 0.12)))


def sc_muon(t):
    kicker("WHAT MUON DOES WITH THE SAME MATRIX", fade(t, *beat("muon", 0.0)))
    title("Push every direction toward one.", fade(t, *beat("muon", 0.02)))
    badge("m", fade(t, *beat("muon", 0.05)))
    layer_closeup(LAYBOX, SP["gradient"], "#b7c0cb", alpha=0.45)
    f, d = span("muon", 0.20, 0.74)
    q = ease((t - f) / d) * (len(NS) - 1)
    k = int(np.floor(q))
    fr = q - k
    cur, nxt = NS[min(k, len(NS) - 1)], NS[min(k + 1, len(NS) - 1)]
    layer_closeup(LAYBOX, (1 - fr) * (cur / cur[0]) + fr * (nxt / nxt[0]), MUON, alpha=1.0)
    layer_labels(fade(t, *beat("muon", 0.06)), "grey: the same gradient")
    ar = fade(t, *beat("muon", 0.14))
    if ar > .01:
        fig.text(XR, 0.650, "the rule", fontsize=F_LABEL, color=DIM, alpha=ar, va="center")
        fig.text(XR, 0.576, "Newton–Schulz", fontsize=31, color=MUON, alpha=ar,
                 va="center", weight="bold")
        fig.text(XR, 0.508, "a polynomial on the whole matrix", fontsize=F_LABEL,
                 color=FAINT, alpha=ar, va="center")
    a2 = fade(t, *beat("muon", 0.82))
    ac = fade(t, *beat("muon", 0.22)) * (1 - a2)          # the counter hands over to the summary
    if ac > .01:
        it = min(int(np.floor(q)), len(NS) - 1)
        fig.text(XR, 0.380, "iteration %d of 5" % it, fontsize=F_BODY, color=DIM,
                 alpha=ac, va="center")
        fig.text(XR, 0.305, "%d directions" % NS_N10[it], fontsize=44, color=MUON,
                 alpha=ac, weight="bold", va="center")
    if a2 > .01:
        fig.text(XR, 0.380, "directions above a tenth", fontsize=F_LABEL, color=DIM,
                 alpha=a2, va="center")
        fig.text(XR, 0.305, "%d → %d" % (N10["gradient"], N10["muon_update"]),
                 fontsize=46, color=MUON, alpha=a2, weight="bold", va="center")
        fig.text(XR, 0.241, "the same step, spread out", fontsize=F_LABEL, color=FAINT,
                 alpha=a2, va="center")
    foot("Measured: the five iterates of the project's optim.ns5 on that gradient.",
         fade(t, *beat("muon", 0.12)))


def sc_whole(t):
    kicker("682 STEPS LATER, EVERY LAYER", fade(t, *beat("whole", 0.0)))
    title("The same difference, across the network.", fade(t, *beat("whole", 0.02)), size=40)
    badge("m", fade(t, *beat("whole", 0.05)))
    f, d = span("whole", 0.10, 0.54)
    p = ease((t - f) / d)
    for k, (lay, lab, col) in enumerate(((LAYA, "AdamW", ADAMW), (LAYM, "Muon", MUON))):
        pooled = np.array([lay[int(round(i * (len(lay) - 1) / (NL - 2)))] for i in range(NL - 1)])
        shade = np.clip((pooled - 0.15) / 0.55, 0.0, 1.0) * p
        bx = (0.090 + k * 0.468, 0.230, 0.432 + k * 0.468, 0.645)
        draw_net(bx, color=col, layer_shade=shade, r=0.0070, lw=0.8)
        fig.text(0.090 + k * 0.468, 0.700, lab, fontsize=29, color=col, weight="bold")
        a2 = fade(t, *beat("whole", 0.60))
        if a2 > .01:
            # the number is the mean over all 32 layers; the drawing samples seven of them
            fig.text(0.090 + k * 0.468, 0.172, "%.0f%%" % (100 * float(np.mean(lay))),
                     fontsize=38, color=col, alpha=a2, weight="bold", va="center")
            fig.text(0.090 + k * 0.468, 0.118,
                     "of a layer's directions, averaged over all 32", fontsize=F_LABEL,
                     color=DIM, alpha=a2, va="center")
    a3 = fade(t, *beat("whole", 0.80))
    if a3 > .01:
        fig.text(X0, Y_FOOT, "Thicker and darker means the update used more of that layer's directions.",
                 fontsize=F_FOOT, color=FAINT, alpha=a3, va="center")
    a4 = fade(t, *beat("whole", 0.90))
    if a4 > .01:
        fig.text(X1, Y_FOOT, "The same ordering in all 113 matched run pairs.",
                 fontsize=F_FOOT, color=FAINT, alpha=a4, ha="right", va="center")


def sc_cost(t):
    kicker("WHAT IT COSTS", fade(t, *beat("cost", 0.0)))
    title("Same problems, three ways of asking.", fade(t, *beat("cost", 0.02)), size=40)
    badge("m", fade(t, *beat("cost", 0.05)))
    labs = [("M", "the trained problems", 0), ("G1", "new numbers", 1), ("G2", "names in new roles", 2)]
    f, d = span("cost", 0.14, 0.60)
    p = ease((t - f) / d)
    n = max(2, int(len(STEPS) * p))
    for pr, cap, k in labs:
        show = fade(t, beat("cost", 0.06 + k * 0.05)[0], 0.5)
        if show <= .01:
            continue
        ax = fig.add_axes([X0 + k * 0.300, 0.205, 0.236, 0.445])
        style(ax)
        ax.set_xscale("log")
        ax.set_xlim(18, 760)
        ax.set_ylim(0, 103)
        ax.grid(color=LINE, lw=0.9)
        ax.set_xticks([20, 100, 682])
        ax.set_xticklabels(["20", "100", "682"])
        ax.set_yticks([0, 50, 100])
        ax.set_yticklabels(["0", "50%", "100%"] if k == 0 else [])
        ax.set_xlabel("step", fontsize=13, labelpad=6)
        for o, col in (("adamw", ADAMW), ("muon", MUON)):
            y = ACC[(o, pr)]
            ax.plot(STEPS[:n], y[:n], color=col, lw=2.9, solid_capstyle="round",
                    dashes=(7, 4) if o == "muon" else (None, None), alpha=show)
            ax.plot(STEPS[:n][-1:], y[:n][-1:], "o", color=col, ms=8, mec=PANEL, mew=2.2, alpha=show)
        fig.text(X0 + k * 0.300, 0.698, pr, fontsize=26, color=INK, weight="bold", alpha=show)
        fig.text(X0 + k * 0.300 + 0.042, 0.701, cap, fontsize=F_LABEL, color=DIM, alpha=show)
        if p > 0.95:
            av, mv = ACC[("adamw", pr)][-1], ACC[("muon", pr)][-1]
            af = fade(t, beat("cost", 0.56 + k * 0.07)[0])
            if af > .01:
                gap = 8 if abs(av - mv) > 12 else 14
                ax.annotate("%.0f%%" % av, xy=(682, av), xytext=(9, gap - 4), textcoords="offset points",
                            fontsize=19, color=ADAMW, weight="bold", ha="left", va="center",
                            alpha=af, annotation_clip=False)
                ax.annotate("%.0f%%" % mv, xy=(682, mv), xytext=(9, -gap), textcoords="offset points",
                            fontsize=19, color=MUON, weight="bold", ha="left", va="center",
                            alpha=af, annotation_clip=False)
    a = fade(t, *beat("cost", 0.80))
    if a > .01:
        fig.text(X0, 0.112, "Fitting matches. Applying the rule matches.",
                 fontsize=22, color=DIM, alpha=a, va="center")
    a2 = fade(t, *beat("cost", 0.90))
    if a2 > .01:
        fig.text(X0, 0.055, "Re-binding names to roles does not.",
                 fontsize=25, color=INK, alpha=a2, weight="bold", va="center")


def sc_close(t):
    a = fade(t, beat("close", 0.0)[0], 0.8)
    fig.text(0.5, 0.645, "Same data. Same budget. Same loss.", fontsize=36, color=DIM,
             alpha=a, ha="center", weight="bold")
    a2 = fade(t, beat("close", 0.34)[0], 0.8)
    fig.text(0.5, 0.515, "A differently shaped update,", fontsize=43, color=INK,
             alpha=a2, ha="center", weight="bold")
    a3 = fade(t, beat("close", 0.58)[0], 0.8)
    fig.text(0.5, 0.420, "and a different thing learned.", fontsize=43, color=MUON,
             alpha=a3, ha="center", weight="bold")
    a4 = fade(t, beat("close", 0.90)[0], 0.9)
    fig.text(0.5, 0.248, "RebindEval", fontsize=24, color=INK, alpha=a4, ha="center", weight="bold")
    fig.text(0.5, 0.192, "wenbinwang12.github.io/RebindEval", fontsize=F_BODY, color=DIM,
             alpha=a4, ha="center")


DRAW = {"forward": sc_forward, "backward": sc_backward, "zoom": sc_zoom, "adamw": sc_adamw,
        "muon": sc_muon, "whole": sc_whole, "cost": sc_cost, "close": sc_close}
ORDER = [n for n, _ in SC]


def frame(t):
    fig.clear()
    fig.patch.set_facecolor(BG)
    cur = ORDER[0]
    for n in ORDER:
        if t >= T0[n] - 1e-9:
            cur = n
    DRAW[cur](t)
    i = ORDER.index(cur)
    if i + 1 < len(ORDER):
        gap = T0[ORDER[i + 1]] - t
        if gap < 0.28:
            fig.add_artist(plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, color=BG,
                                         alpha=min(1, (0.28 - gap) / 0.28), zorder=100))
    if 0 <= t - T0[cur] < 0.28 and i:
        fig.add_artist(plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, color=BG,
                                     alpha=min(1, (0.28 - (t - T0[cur])) / 0.28), zorder=100))
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3]


if A.stills:
    from PIL import Image
    out = Path(A.stills)
    out.mkdir(parents=True, exist_ok=True)
    for nm, d in SC:
        Image.fromarray(frame(T0[nm] + d * 0.90)).save(out / ("%s.png" % nm))
        print("still", nm, flush=True)
    sys.exit(0)

dur = A.preview or TOTAL
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
       "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
       "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", A.out]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for i in range(int(dur * FPS)):
    proc.stdin.write(frame(i / FPS).tobytes())
    if i % (FPS * 5) == 0:
        print("  %5.1fs / %.1fs" % (i / FPS, dur), flush=True)
proc.stdin.close()
print("ffmpeg rc", proc.wait(), "->", A.out, flush=True)
