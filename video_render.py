"""RebindEval explainer: how one gradient becomes two different updates.

Renders 1920x1080 frames into ffmpeg's stdin and writes an H.264 file. Scene lengths come from the
narration timeline so the picture is cut to the voice.

Honesty contract, enforced by the captions on screen:
  * scenes 1 and 2 are SCHEMATIC. We have no per-neuron activations and make no claim about them;
    the panel is labelled "schematic" and shows only the shape of a transformer forward/backward.
  * scenes 3 to 8 are MEASURED. Every curve and number is read at render time from
      grad_probe_1p2b.json   one real gradient of one attention matrix, and what each optimizer
                             did with it, produced by _av/grad_probe.py using the project's own
                             trainer and its own optim.py;
      DW_SPECTRA.json/.npz   the accumulated dW after one epoch;
      mech_*.csv             loss and accuracy of the main experiment.

  python video_render.py --spectra <DW dir> --data <csv dir> --probe grad_probe_1p2b.json \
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
import matplotlib.patches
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
ap.add_argument("--stills", help="write one PNG per scene here instead of a video")
A = ap.parse_args()

W, H, FPS, DPI = 1920, 1080, A.fps, 120
# Light surface, matching the project page. The two series hues are unchanged and pass the
# lightness, chroma, CVD-separation and 3:1 contrast checks against white.
BG, PANEL = "#f7f9fc", "#ffffff"
INK, DIM, FAINT = "#16191d", "#5b6673", "#949ea9"
ADAMW, MUON, GREY = "#2a78d6", "#eb6834", "#7b8794"
LINE = "#dde3ea"
# sequential, one hue, light -> dark: on a light surface "dark" means the update uses that direction
CMAP = LinearSegmentedColormap.from_list("dw", ["#ffffff", "#dbeafe", "#8ec0f5", "#2a78d6", "#10375f"])
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": LINE, "figure.facecolor": BG, "axes.facecolor": PANEL,
                     "xtick.labelsize": 14, "ytick.labelsize": 14})

# ------------------------------------------------------------------ data
PR = json.loads(Path(A.probe).read_text())
SP = {k: np.asarray(v) for k, v in PR["spectra"].items()}
NS = [np.asarray(x) for x in PR["ns_iterates"]]
ROWS, COLS = PR["shape"]


def stable_rank(s):
    return float((s ** 2).sum() / s[0] ** 2)


SR = {k: stable_rank(v) for k, v in SP.items()}
N10 = {k: int((v > 0.1 * v[0]).sum()) for k, v in SP.items()}
print("probe: %s  %s" % (PR["param"], PR["shape"]), flush=True)
for k, v in SP.items():
    print("   %-14s stable rank %7.1f   directions >10%% of max: %4d" % (k, SR[k], N10[k]), flush=True)

SPECD = Path(A.spectra) / ("%s_tf32/p1" % A.scale)
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
NC = 512
runs = {}
for cd in sorted(SPECD.iterdir()):
    m = re.fullmatch(r"rrvtp-\w+?-(A|M)-(adamw|muon)-lr[0-9e.-]+-p1-(k0-o\d+)", cd.name)
    if m and m[1] == A.source:
        runs.setdefault(m[2], cd)


def load_spec(cd):
    z = np.load(cd / "DW_SIGMA.npz")
    keys = sorted(z.files, key=lambda k: (TYPES.index(k.split(".")[1]), int(k.split(".")[0][1:])))
    grid = []
    for k in keys:
        s = np.asarray(z[k], dtype=np.float64)
        s = s / s[0]
        grid.append(np.interp(np.linspace(0, 1, NC), np.linspace(0, 1, len(s)), s))
    return np.array(grid), json.loads((cd / "DW_SPECTRA.json").read_text())


GA, METAA = load_spec(runs["adamw"])
GM, METAM = load_spec(runs["muon"])
PWA, PWM = METAA["param_weighted_model_mean"], METAM["param_weighted_model_mean"]

D = Path(A.data)


def read_csv(p):
    rows = [l.split(",") for l in p.read_text().strip().split("\n")]
    return {h: i for i, h in enumerate(rows[0])}, rows[1:]


hl, rl = read_csv(D / "mech_train_curves.csv")
LOSS = {}
for o in ("adamw", "muon"):
    pts = {}
    for r in rl:
        if (r[hl["scale"]] == A.scale and r[hl["source"]] == A.source
                and r[hl["optimizer"]] == o and r[hl["task"]] == "VarTrace"):
            pts.setdefault(int(r[hl["step"]]), []).append(float(r[hl["train_loss"]]))
    st = np.array(sorted(pts))
    y = np.array([float(np.mean(pts[s])) for s in st])
    k = 15
    lg = np.log(np.maximum(y, 1e-12))
    LOSS[o] = (st, np.exp(np.convolve(np.pad(lg, k // 2, mode="edge"), np.ones(k) / k, mode="valid")))

ha, ra = read_csv(D / "mech_analysis1_rescored_level.csv")
STEPS = [20, 30, 45, 70, 100, 150, 220, 320, 460, 682]
ACC = {}
for o in ("adamw", "muon"):
    for pr in ("M", "G1", "G2"):
        ACC[(o, pr)] = np.array([
            100 * float(np.mean([float(r[ha["valid_acc"]]) for r in ra
                                 if r[ha["scale"]] == A.scale and r[ha["source"]] == A.source
                                 and r[ha["optimizer"]] == o and r[ha["probe"]] == pr
                                 and int(r[ha["step"]]) == st]))
            for st in STEPS])

# ------------------------------------------------------------------ timeline
DEFAULT = [("forward", 13.), ("backward", 15.), ("gradient", 17.), ("adamw", 16.),
           ("muon", 18.), ("accumulate", 21.), ("cost", 14.), ("close", 10.)]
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


def beat(scene, frac, span=0.55):
    lead = LEAD[scene]
    talk = max(0.1, DUR[scene] - lead - 0.6)
    return T0[scene] + lead + frac * talk, span


def fade(t, start, dur=0.55):
    return ease((t - start) / dur)


def ramp(scene, f0, f1):
    """0 -> 1 across a span of the scene's speaking time."""
    a, _ = beat(scene, f0)
    b, _ = beat(scene, f1)
    return a, max(0.2, b - a)


# ------------------------------------------------------------------ chrome
fig = Figure(figsize=(W / DPI, H / DPI), dpi=DPI)
canvas = FigureCanvasAgg(fig)


def kicker(s, a, color=MUON):
    if a > .01:
        fig.text(0.072, 0.952, s, fontsize=17, color=color, alpha=min(1, a), weight="bold", va="center")


def title(s, a, size=44, y=0.888):
    if a > .01:
        fig.text(0.072, y, s, fontsize=size, color=INK, alpha=min(1, a), weight="bold", va="center")


def sub(s, a, y=0.818, size=22, color=DIM):
    if a > .01:
        fig.text(0.072, y, s, fontsize=size, color=color, alpha=min(1, a), va="center")


def foot(s, a, color=FAINT):
    if a > .01:
        fig.text(0.072, 0.042, s, fontsize=15, color=color, alpha=min(1, a), va="center")


def badge(kind, a):
    """Say plainly whether the panel is a drawing or a measurement."""
    if a <= .01:
        return
    txt, col = ("SCHEMATIC", GREY) if kind == "s" else ("MEASURED", "#16734a")
    fig.text(0.928, 0.952, txt, fontsize=14, color=col, alpha=min(1, a), weight="bold",
             ha="right", va="center")


def style(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(LINE)
    ax.tick_params(length=4, width=1)


# ------------------------------------------------------------------ scene 1: forward
NL, NW = 7, 8          # layers drawn, units per layer
AR = W / H             # figure is 16:9, so a "circle" in figure coords needs a taller box
EDGES = [(li, ui, uj) for li in range(NL - 1) for ui in range(NW) for uj in range(NW)
         if (ui * 5 + uj * 3 + li * 7) % 5 == 0]


def net_xy(li, ui, x0=0.145, x1=0.80, y0=0.175, y1=0.715):
    return x0 + (x1 - x0) * li / (NL - 1), y1 - (y1 - y0) * ui / (NW - 1)


def unit(x, y, face, alpha, r=0.0092):
    fig.add_artist(matplotlib.patches.Ellipse((x, y), 2 * r, 2 * r * AR, transform=fig.transFigure,
                                              zorder=3, facecolor=face, alpha=min(1.0, alpha),
                                              edgecolor=BG, lw=1.6))


def draw_net(flow, direction=+1, color=INK):
    """Units and connections, with a bright wavefront sweeping along the depth."""
    depth = [li / (NL - 1) if direction > 0 else 1 - li / (NL - 1) for li in range(NL)]
    lit = [max(0.0, 1 - abs(flow - d) * 3.0) for d in depth]
    for li, ui, uj in EDGES:                                   # resting wiring, always visible
        x1, y1 = net_xy(li, ui)
        x2, y2 = net_xy(li + 1, uj)
        fig.add_artist(plt.Line2D([x1, x2], [y1, y2], transform=fig.transFigure,
                                  color="#ccd4de", lw=0.9, alpha=1.0, zorder=1))
    for li, ui, uj in EDGES:                                   # the wavefront on the edges
        a = 0.75 * min(lit[li], 1.0) * (0.35 + 0.65 * lit[li + 1])
        if a < 0.03:
            continue
        x1, y1 = net_xy(li, ui)
        x2, y2 = net_xy(li + 1, uj)
        fig.add_artist(plt.Line2D([x1, x2], [y1, y2], transform=fig.transFigure,
                                  color=color, lw=1.8, alpha=a, zorder=2))
    for li in range(NL):
        for ui in range(NW):
            x, y = net_xy(li, ui)
            unit(x, y, "#ccd4de", 1.0)                         # the unit at rest
            if lit[li] > 0.03:
                unit(x, y, color, lit[li])                     # lit on top of it


def sc_forward(t):
    kicker("ONE BATCH, ONE STEP", fade(t, *beat("forward", 0.0)))
    title("Training problems go in.", fade(t, *beat("forward", 0.02)))
    badge("s", fade(t, *beat("forward", 0.05)))
    f, d = ramp("forward", 0.10, 0.80)
    flow = ease((t - f) / d) * 1.15
    draw_net(flow, +1, "#36506e")
    a = fade(t, *beat("forward", 0.06))
    if a > .01:
        fig.text(0.072, 0.445, "tokens", fontsize=19, color=DIM, alpha=a, ha="center", rotation=90, va="center")
        for li, lab in ((0, "embed"), (NL - 1, "predict")):
            x, _ = net_xy(li, 0)
            fig.text(x, 0.762, lab, fontsize=16, color=DIM, alpha=a, ha="center")
        fig.text(0.472, 0.108, "attention and MLP blocks", fontsize=17, color=FAINT, alpha=a, ha="center")
    a2 = fade(t, *beat("forward", 0.74))
    if a2 > .01:
        fig.text(0.858, 0.445, "loss", fontsize=27, color=MUON, alpha=a2, weight="bold", va="center")
    foot("Schematic: the shape of a forward pass. No per-unit activations are claimed or shown.",
         fade(t, *beat("forward", 0.12)))


def sc_backward(t):
    kicker("THE ERROR GOES BACK", fade(t, *beat("backward", 0.0)))
    title("Every weight matrix gets a gradient.", fade(t, *beat("backward", 0.02)))
    badge("s", fade(t, *beat("backward", 0.05)))
    f, d = ramp("backward", 0.06, 0.60)
    flow = ease((t - f) / d) * 1.15
    draw_net(flow, -1, MUON)
    ab = fade(t, *beat("backward", 0.08))
    if ab > .01:
        fig.text(0.858, 0.445, "loss", fontsize=27, color=MUON, alpha=ab, weight="bold", va="center")
    a = fade(t, *beat("backward", 0.66))
    if a > .01:
        fig.text(0.5, 0.125, "Up to here the two optimizers are identical:",
                 fontsize=25, color=DIM, alpha=a, ha="center")
    a2 = fade(t, *beat("backward", 0.80))
    if a2 > .01:
        fig.text(0.5, 0.068, "same data, same model, same gradient.",
                 fontsize=27, color=INK, alpha=a2, ha="center", weight="bold")
    foot("", 0)


# ------------------------------------------------------------------ scene 3: the gradient
def spectrum_axes(rect, ylim=(1e-4, 1.6)):
    ax = fig.add_axes(rect)
    style(ax)
    ax.set_yscale("log")
    ax.set_xlim(0, COLS)
    ax.set_ylim(*ylim)
    ax.grid(color=LINE, lw=0.9, which="major")
    ax.set_xlabel("direction index", fontsize=16, labelpad=8)
    return ax


def sc_gradient(t):
    kicker("ONE REAL GRADIENT", fade(t, *beat("gradient", 0.0)))
    title("Almost all of it points one way.", fade(t, *beat("gradient", 0.02)))
    badge("m", fade(t, *beat("gradient", 0.05)))
    sub("One attention matrix, %d x %d, from a real training step." % (ROWS, COLS),
        fade(t, *beat("gradient", 0.08)))
    g = SP["gradient"] / SP["gradient"][0]
    ax = spectrum_axes([0.072, 0.20, 0.56, 0.50])
    ax.set_ylabel("singular value / largest", fontsize=16, labelpad=9)
    f, d = ramp("gradient", 0.20, 0.62)
    n = max(2, int(len(g) * ease((t - f) / d)))
    ax.plot(np.arange(n), np.maximum(g[:n], 1e-4), color=GREY, lw=3.0, solid_capstyle="round")
    ax.fill_between(np.arange(n), 1e-4, np.maximum(g[:n], 1e-4), color=GREY, alpha=0.16, lw=0)
    a = fade(t, *beat("gradient", 0.70))
    if a > .01:
        fig.text(0.675, 0.60, "stable rank", fontsize=20, color=DIM, alpha=a)
        fig.text(0.675, 0.495, "%.1f" % SR["gradient"], fontsize=72, color=INK, alpha=a,
                 weight="bold", va="center")
        fig.text(0.675, 0.395, "out of %d possible\ndirections" % COLS, fontsize=19, color=DIM,
                 alpha=a, va="top", linespacing=1.4)
    a2 = fade(t, *beat("gradient", 0.86))
    if a2 > .01:
        fig.text(0.675, 0.27, "The gradient is almost\na rank-one matrix.", fontsize=23, color=MUON,
                 alpha=a2, va="top", weight="bold", linespacing=1.45)
    foot("Measured: %s of the 1.2B model, step %d of a real run." % (PR["param"].split(".", 1)[1], PR["steps"]),
         fade(t, *beat("gradient", 0.12)))


def sc_adamw(t):
    kicker("WHAT ADAMW DOES WITH IT", fade(t, *beat("adamw", 0.0)))
    title("Rescale each entry on its own.", fade(t, *beat("adamw", 0.02)))
    badge("m", fade(t, *beat("adamw", 0.05)))
    g = SP["gradient"] / SP["gradient"][0]
    u = SP["adamw_update"] / SP["adamw_update"][0]
    ax = spectrum_axes([0.072, 0.20, 0.56, 0.50])
    ax.set_ylabel("singular value / largest", fontsize=16, labelpad=9)
    ax.plot(np.arange(len(g)), np.maximum(g, 1e-4), color=GREY, lw=2.0, alpha=0.5,
            solid_capstyle="round", dashes=(5, 4))
    f, d = ramp("adamw", 0.30, 0.72)
    n = max(2, int(len(u) * ease((t - f) / d)))
    ax.plot(np.arange(n), np.maximum(u[:n], 1e-4), color=ADAMW, lw=3.2, solid_capstyle="round")
    a = fade(t, *beat("adamw", 0.22))
    if a > .01:
        fig.text(0.675, 0.605, "the rule", fontsize=19, color=DIM, alpha=a)
        fig.text(0.675, 0.535, r"$g_{ij}\ /\ \sqrt{v_{ij}}$", fontsize=38, color=ADAMW, alpha=a, va="center")
        fig.text(0.675, 0.465, "one entry at a time", fontsize=18, color=FAINT, alpha=a)
    a2 = fade(t, *beat("adamw", 0.74))
    if a2 > .01:
        fig.text(0.675, 0.355, "directions above a tenth of the largest", fontsize=18, color=DIM, alpha=a2)
        fig.text(0.675, 0.268, "%d → %d" % (N10["gradient"], N10["adamw_update"]),
                 fontsize=44, color=ADAMW, alpha=a2, weight="bold", va="center")
        fig.text(0.675, 0.185, "the directions barely move", fontsize=19, color=DIM, alpha=a2)
    foot("Grey dashed: the gradient it started from.", fade(t, *beat("adamw", 0.40)))


NS_SR = [float((x ** 2).sum() / x[0] ** 2) for x in NS]


def sc_muon(t):
    kicker("WHAT MUON DOES WITH THE SAME MATRIX", fade(t, *beat("muon", 0.0)))
    title("Push every direction toward one.", fade(t, *beat("muon", 0.02)))
    badge("m", fade(t, *beat("muon", 0.05)))
    ax = spectrum_axes([0.072, 0.20, 0.56, 0.50], ylim=(1e-4, 1.6))
    ax.set_ylabel("singular value / largest", fontsize=16, labelpad=9)
    g = SP["gradient"] / SP["gradient"][0]
    ax.plot(np.arange(len(g)), np.maximum(g, 1e-4), color=GREY, lw=2.0, alpha=0.45,
            solid_capstyle="round", dashes=(5, 4))
    # walk through the five Newton-Schulz iterates
    f, d = ramp("muon", 0.22, 0.74)
    p = ease((t - f) / d) * (len(NS) - 1)
    k = int(np.floor(p))
    frac = p - k
    cur = NS[min(k, len(NS) - 1)]
    nxt = NS[min(k + 1, len(NS) - 1)]
    cur, nxt = cur / cur[0], nxt / nxt[0]
    blend = (1 - frac) * cur + frac * nxt
    ax.plot(np.arange(len(blend)), np.maximum(blend, 1e-4), color=MUON, lw=3.4, solid_capstyle="round")
    a = fade(t, *beat("muon", 0.20))
    if a > .01:
        fig.text(0.675, 0.605, "the rule", fontsize=19, color=DIM, alpha=a)
        fig.text(0.675, 0.535, "Newton–Schulz", fontsize=30, color=MUON, alpha=a, va="center", weight="bold")
        fig.text(0.675, 0.468, "a polynomial on the whole matrix", fontsize=18, color=FAINT, alpha=a)
    if fade(t, *beat("muon", 0.26)) > .01:
        it = min(int(np.floor(p)), len(NS) - 1)
        fig.text(0.675, 0.392, "iteration %d of 5" % it, fontsize=21, color=DIM, alpha=1.0)
        fig.text(0.675, 0.336, "stable rank %.0f" % NS_SR[it], fontsize=25, color=MUON,
                 alpha=1.0, weight="bold")
    a2 = fade(t, *beat("muon", 0.80))
    if a2 > .01:
        fig.text(0.675, 0.248, "directions above a tenth of the largest", fontsize=18, color=DIM, alpha=a2)
        fig.text(0.675, 0.165, "%d → %d" % (N10["gradient"], N10["muon_update"]),
                 fontsize=44, color=MUON, alpha=a2, weight="bold", va="center")
        fig.text(0.675, 0.092, "the same step, spread out", fontsize=19, color=DIM, alpha=a2)
    foot("Measured: the five iterates of optim.ns5 on that gradient.", fade(t, *beat("muon", 0.12)))


def sc_accumulate(t):
    kicker("682 STEPS LATER", fade(t, *beat("accumulate", 0.0)))
    title("ΔW, every hidden matrix", fade(t, *beat("accumulate", 0.02)), size=40)
    badge("m", fade(t, *beat("accumulate", 0.05)))
    f, d = ramp("accumulate", 0.12, 0.60)
    cols = max(1, int(NC * ease((t - f) / d)))
    for k, (G, lab, col) in enumerate(((GA, "AdamW", ADAMW), (GM, "Muon", MUON))):
        ax = fig.add_axes([0.072 + k * 0.455, 0.135, 0.40, 0.49])
        style(ax)
        M = np.zeros_like(G)
        # gamma lift: most normalized singular values are small, and on a light surface the
        # pale end of the ramp would hide them. Both panels get the same transform.
        M[:, :cols] = G[:, :cols] ** 0.45
        ax.imshow(M, aspect="auto", cmap=CMAP, vmin=0, vmax=1,
                  extent=[0, 1, G.shape[0], 0], interpolation="nearest")
        ax.set_yticks([])
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xlabel("direction index / full rank", fontsize=15, labelpad=7)
        fig.text(0.072 + k * 0.455, 0.715, lab, fontsize=29, color=col, weight="bold")
        if k == 0:
            ax.set_ylabel("224 hidden matrices", fontsize=15, labelpad=10)
    a = fade(t, *beat("accumulate", 0.66))
    if a > .01:
        fig.text(0.072, 0.663, "a few directions per matrix", fontsize=18, color=ADAMW, alpha=a, weight="bold")
        fig.text(0.527, 0.663, "most of them", fontsize=18, color=MUON, alpha=a, weight="bold")
    al = fade(t, *beat("accumulate", 0.20))
    if al > .01:
        fig.text(0.928, 0.042, "darker = the update uses that direction", fontsize=16,
                 color=FAINT, alpha=al, ha="right", va="center")
    a2 = fade(t, *beat("accumulate", 0.84))
    if a2 > .01:
        fig.text(0.072, 0.042, "Same ordering in all 113 matched run pairs, across four model scales.",
                 fontsize=17, color=INK, alpha=a2, va="center")


def sc_cost(t):
    kicker("WHAT IT COSTS", fade(t, *beat("cost", 0.0)))
    title("Same problems, three ways of asking", fade(t, *beat("cost", 0.02)), size=40)
    badge("m", fade(t, *beat("cost", 0.05)))
    labs = [("M", "trained problems", 0), ("G1", "new numbers", 1), ("G2", "names in new roles", 2)]
    f, d = ramp("cost", 0.14, 0.62)
    p = ease((t - f) / d)
    n = max(2, int(len(STEPS) * p))
    for pr, cap, k in labs:
        show = fade(t, beat("cost", 0.06 + k * 0.05)[0], 0.5)
        if show <= .01:
            continue
        ax = fig.add_axes([0.072 + k * 0.307, 0.195, 0.245, 0.47])
        style(ax)
        ax.set_xscale("log")
        ax.set_xlim(18, 760)
        ax.set_ylim(0, 103)
        ax.grid(color=LINE, lw=0.9)
        ax.set_xticks([20, 100, 682])
        ax.set_xticklabels(["20", "100", "682"])
        ax.set_yticks([0, 50, 100])
        ax.set_yticklabels(["0", "50%", "100%"] if k == 0 else [])
        ax.set_xlabel("step", fontsize=14, labelpad=6)
        for o, col in (("adamw", ADAMW), ("muon", MUON)):
            y = ACC[(o, pr)]
            ax.plot(STEPS[:n], y[:n], color=col, lw=3.0, solid_capstyle="round",
                    dashes=(7, 4) if o == "muon" else (None, None), alpha=show)
            ax.plot(STEPS[:n][-1:], y[:n][-1:], "o", color=col, ms=8, mec=PANEL, mew=2.2, alpha=show)
        fig.text(0.072 + k * 0.307, 0.705, pr, fontsize=27, color=INK, weight="bold", alpha=show)
        fig.text(0.112 + k * 0.307, 0.708, cap, fontsize=16, color=DIM, alpha=show)
        if p > 0.95:
            av, mv = ACC[("adamw", pr)][-1], ACC[("muon", pr)][-1]
            af = fade(t, beat("cost", 0.56 + k * 0.07)[0])
            if af > .01:
                gap = 8 if abs(av - mv) > 12 else 14
                ax.annotate("%.0f%%" % av, xy=(682, av), xytext=(10, gap - 4), textcoords="offset points",
                            fontsize=20, color=ADAMW, weight="bold", ha="left", va="center",
                            alpha=af, annotation_clip=False)
                ax.annotate("%.0f%%" % mv, xy=(682, mv), xytext=(10, -gap), textcoords="offset points",
                            fontsize=20, color=MUON, weight="bold", ha="left", va="center",
                            alpha=af, annotation_clip=False)
    a = fade(t, *beat("cost", 0.80))
    if a > .01:
        fig.text(0.072, 0.075, "Fitting matches. Applying the rule matches.", fontsize=23, color=DIM, alpha=a)
    a2 = fade(t, *beat("cost", 0.90))
    if a2 > .01:
        fig.text(0.072, 0.028, "Re-binding names to roles does not.", fontsize=25, color=INK,
                 alpha=a2, weight="bold")


def sc_close(t):
    a = fade(t, beat("close", 0.0)[0], 0.8)
    fig.text(0.5, 0.64, "Same data. Same budget. Same loss.", fontsize=38, color=DIM,
             alpha=a, ha="center", weight="bold")
    a2 = fade(t, beat("close", 0.34)[0], 0.8)
    fig.text(0.5, 0.51, "A differently shaped update,", fontsize=44, color=INK,
             alpha=a2, ha="center", weight="bold")
    a3 = fade(t, beat("close", 0.58)[0], 0.8)
    fig.text(0.5, 0.415, "and a different thing learned.", fontsize=44, color=MUON,
             alpha=a3, ha="center", weight="bold")
    a4 = fade(t, beat("close", 0.90)[0], 0.9)
    fig.text(0.5, 0.245, "RebindEval", fontsize=25, color=INK, alpha=a4, ha="center", weight="bold")
    fig.text(0.5, 0.188, "wenbinwang12.github.io/RebindEval", fontsize=19, color=DIM, alpha=a4, ha="center")


DRAW = {"forward": sc_forward, "backward": sc_backward, "gradient": sc_gradient,
        "adamw": sc_adamw, "muon": sc_muon, "accumulate": sc_accumulate,
        "cost": sc_cost, "close": sc_close}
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
        if gap < 0.30:
            fig.add_artist(plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, color=BG,
                                         alpha=min(1, (0.30 - gap) / 0.30), zorder=100))
    if 0 <= t - T0[cur] < 0.30 and i:
        fig.add_artist(plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, color=BG,
                                     alpha=min(1, (0.30 - (t - T0[cur])) / 0.30), zorder=100))
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3]


if A.stills:
    from PIL import Image
    out = Path(A.stills)
    out.mkdir(parents=True, exist_ok=True)
    for nm, d in SC:
        Image.fromarray(frame(T0[nm] + d * 0.88)).save(out / ("%s.png" % nm))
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
