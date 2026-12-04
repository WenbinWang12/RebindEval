"""RebindEval explainer — cinematic cut.

Same argument, same measured numbers, same honesty contract as `video_render.py` /
`docs/media/explainer.mp4`: every strand brightness, every per-layer shade and every number on
screen is read at render time from `_av/build_fancy/data.json`, which `_av/fancy_prep.py` built
from the project's own result files (recorded there with the sha256 of each source) and checked
word-for-word against `_av/narration_fancy.json` before this script ever runs. This file only
changes how that data is drawn: a dark, cinematic look instead of the paper-light one, three
generated background plates behind the two narrative bookend scenes, and reveals timed to the
exact spoken moment (from `_av/build_fancy/sentences.json`) instead of a fraction of scene length.

  SCHEMATIC  the network drawing itself: no per-unit activation is measured, the units and edges
             only show the shape of a transformer (and, in the bookend scenes, a non-literal
             generated backdrop that carries no data of its own).
  MEASURED   every number, every strand brightness, every per-layer shade.

Audio (`_av/build_fancy/narration.wav`) and all data were already built and verified by
`_av/fancy_prep.py`; run that first if `_av/build_fancy/` is stale or missing.

  python video_fancy_render.py --out docs/media/explainer_fancy.mp4 [--preview SECS] [--stills DIR]
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as patheffects
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

ROOT = Path(__file__).resolve().parent
AV = ROOT / "_av"
BUILD = AV / "build_fancy"
ASSETS = ROOT / "docs" / "media" / "fancy_assets"

W, H, FPS, DPI = 1920, 1080, 30, 120
AR = W / H

# ----------------------------------------------------------------- dark cinematic palette
BG = "#070b13"
PANEL = "#0f1726"                  # an elevated-but-still-dark tone: hollow dots, token chips
INK, DIM, FAINT = "#eef2fb", "#9fb0c9", "#5c6b89"
ADAMW, MUON = "#5fa3e6", "#ef8c5c"          # same hue family as docs/index.html's --adamw/--muon
KICK = "#8292b3"
NEGW, POSW = "#e8869c", "#7098d4"           # generic sign tint in the schematic scenes, distinct
REST, WIRE = "#30415f", "#19223a"           # from the optimizer-identity colors above
LINE, OK = "#223049", "#72d9a6"

F_KICK, F_TITLE, F_SUB, F_BODY, F_LABEL, F_NUM, F_FOOT = 17, 43, 22, 19, 16, 56, 15
X0, X1 = 0.068, 0.932
Y_KICK, Y_TITLE, Y_FOOT = 0.944, 0.874, 0.046
XR = 0.655
NETBOX = (0.150, 0.165, 0.800, 0.705)
LAYBOX = (0.215, 0.170, 0.600, 0.690)

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": LINE, "figure.facecolor": BG, "axes.facecolor": PANEL,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})

# ----------------------------------------------------------------- measured data (verified by
# _av/fancy_prep.py; see its "narration vs data" assertions for the numbers quoted in speech)
DATA = json.loads((BUILD / "data.json").read_text())
PR = DATA["probe"]
SP = {k: np.asarray(v, float) for k, v in PR["spectra"].items()}
NS = [np.asarray(v, float) for v in PR["ns_iterates"]]
N10, NS_N10 = PR["n10"], PR["ns_n10"]
ROWS, COLS = PR["shape"]
LAYA = np.asarray(DATA["layers"]["adamw"], float)
LAYM = np.asarray(DATA["layers"]["muon"], float)
STEPS = DATA["steps"]
ACC = {(o, pr): np.asarray(DATA["acc"]["%s_%s" % (o, pr)], float)
       for o in ("adamw", "muon") for pr in ("M", "G1", "G2")}
MATCHED_PAIRS = DATA["matched_pairs"]
print("probe %s %s  n10 %s" % (PR["param"], PR["shape"], N10), flush=True)
print("layers mean  AdamW %.2f%%  Muon %.2f%%  matched pairs %d"
      % (100 * float(np.mean(LAYA)), 100 * float(np.mean(LAYM)), MATCHED_PAIRS), flush=True)

# ----------------------------------------------------------------- timeline + word-level timing
TIMELINE = json.loads((BUILD / "timeline.json").read_text())
SENT = json.loads((BUILD / "sentences.json").read_text())
SC = [(s["scene"], float(s["dur"])) for s in TIMELINE]
LEAD = {s["scene"]: float(s["speech_start"]) - float(s["start"]) for s in TIMELINE}
T0, DUR, _mark = {}, {}, 0.0
for _nm, _d in SC:
    T0[_nm], DUR[_nm] = _mark, _d
    _mark += _d
TOTAL = _mark
ORDER = [n for n, _ in SC]
print("total %.1fs = %d frames" % (TOTAL, int(TOTAL * FPS)), flush=True)

CLAUSES = {}
for _s in SENT:
    CLAUSES.setdefault(_s["scene"], []).extend(_s["clauses"])
for _k in CLAUSES:
    CLAUSES[_k].sort(key=lambda c: c["t0"])


def clause(scene, i):
    """Absolute (t0, t1), in the final mixed track, of the i-th clause spoken in `scene` (0-based,
    in speaking order). A reveal anchored here lands on the word itself, not a guessed fraction
    of the scene's length."""
    c = CLAUSES[scene][i]
    return c["t0"], c["t1"]


def ease(p):
    p = min(1.0, max(0.0, p))
    return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def fade(t, start, dur=0.5):
    return ease((t - start) / dur)


def beat(scene, frac, dur=0.55):
    """A fraction of a scene's own length, past its lead-in — for chrome (kicker/title/badge/
    footer) that is not tied to one specific word."""
    lead = LEAD[scene]
    return T0[scene] + lead + frac * max(0.1, DUR[scene] - lead - 0.55), dur


def span(scene, f0, f1):
    a, b = beat(scene, f0)[0], beat(scene, f1)[0]
    return a, max(0.2, b - a)


def at(t_word, lead_in=0.0, dur=0.45):
    """A fade anchored to an absolute spoken moment, arriving `lead_in` seconds ahead of the
    word — the picture leads the voice slightly, as a human cut would."""
    return max(0.0, t_word - lead_in), dur


# ----------------------------------------------------------------- background plates
# Three AI-generated plates (docs/media/fancy_assets/*.png), used only as atmosphere behind the
# two bookend scenes and the close. They carry no data and are never used in the scenes that show
# measured numbers, so the honesty contract never has to explain them away.
def _load_plate(name, tint):
    im = Image.open(ASSETS / (name + ".png")).convert("RGB")
    iw, ih = im.size
    if iw / ih > AR:
        nw = int(round(ih * AR))
        im = im.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
    else:
        nh = int(round(iw / AR))
        im = im.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
    im = im.resize((W, H), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32) / 255.0
    a *= np.asarray(tint, dtype=np.float32)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    vig = 0.28 + 0.72 * np.clip(1.0 - 2.6 * np.abs(yy - 0.56), 0.0, 1.0)      # keep text bands clear
    return np.clip(a * vig[..., None], 0.0, 1.0)


_PLATE_SRC = {"hero": ("hero_lattice", (0.34, 0.34, 0.37)), "prism": ("prism_close", (0.30, 0.31, 0.34))}
_PLATES_CACHE = {}


def _plate(key):
    """Loaded once per process, on first use — a worker whose frame range never touches
    `forward`/`backward`/`close` (most of them, since `whole_run_time` splits the timeline into
    contiguous per-worker chunks) never pays for these two ~25MB float32 arrays at all."""
    if key not in _PLATES_CACHE:
        name, tint = _PLATE_SRC[key]
        _PLATES_CACHE[key] = _load_plate(name, tint)
    return _PLATES_CACHE[key]


def plate_crop(key, p):
    """A slow Ken Burns drift: `p` in [0, 1] eases from a 1.07x crop down to 1.0x across the shot."""
    src = _plate(key)
    z = 1.07 - 0.07 * ease(p)
    cw, ch = int(W / z), int(H / z)
    x0 = max(0, min(W - cw, (W - cw) // 2 + int(0.015 * W * (p - 0.5))))
    y0 = (H - ch) // 2
    crop = src[y0:y0 + ch, x0:x0 + cw]
    im = Image.fromarray((crop * 255.0 + 0.5).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def bg_for(cur, p):
    if cur in ("forward", "backward"):
        return plate_crop("hero", p)
    if cur == "close":
        return plate_crop("prism", p)
    return None


_bg_rgb = tuple(int(BG[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
BG_ARR = np.tile(np.asarray(_bg_rgb, dtype=np.float32), (H, W, 1))

_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
_rr = np.sqrt(((_xx - W / 2) / (W / 2)) ** 2 + ((_yy - H / 2) / (H / 2)) ** 2)
VIGNETTE = np.clip(1.0 - 0.22 * np.clip(_rr - 0.62, 0.0, None) ** 1.6, 0.74, 1.0)[..., None]


def composite(rgba_fg, bg_rgb):
    rgb = rgba_fg[..., :3].astype(np.float32) / 255.0
    al = rgba_fg[..., 3:4].astype(np.float32) / 255.0
    out = (rgb * al + bg_rgb * (1.0 - al)) * VIGNETTE
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


fig = Figure(figsize=(W / DPI, H / DPI), dpi=DPI)
canvas = FigureCanvasAgg(fig)


# ----------------------------------------------------------------- chrome
def glow_text(x, y, s, fontsize, color, alpha, glow=0.0, **kw):
    """A normal text draw, with a soft vector halo behind it (a wide, pale stroke at low alpha)
    instead of a pixel blur — a few extra points on the same Text artist, not a second raster
    pass, so it stays cheap at 1920x1080x30fps."""
    t = fig.text(x, y, s, fontsize=fontsize, color=color, alpha=min(1, alpha), **kw)
    if glow > 0 and alpha > .01:
        t.set_path_effects([patheffects.withStroke(linewidth=fontsize * 0.16 * glow,
                                                    foreground=color, alpha=min(1, alpha) * 0.30),
                            patheffects.Normal()])
    return t


def kicker(s, a):
    if a > .01:
        fig.text(X0, Y_KICK, s, fontsize=F_KICK, color=KICK, alpha=min(1, a) * 0.92,
                 weight="semibold", va="center")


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


def readout(y, label, value, note, color, a, vsize=F_NUM, glow=0.55):
    if a <= .01:
        return
    lines = label.split(chr(10))
    for i, ln in enumerate(lines):
        fig.text(XR, y - i * 0.042, ln, fontsize=F_LABEL, color=DIM, alpha=a, va="center")
    yv = y - 0.042 * (len(lines) - 1) - 0.082
    glow_text(XR, yv, value, vsize, color, a, glow=glow, weight="bold", va="center")
    if note:
        fig.text(XR, yv - 0.064, note, fontsize=F_LABEL, color=FAINT, alpha=a, va="center")


def style(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(LINE)
    ax.tick_params(length=4, width=1)


def progress_bar(t):
    p = np.clip(t / TOTAL, 0, 1)
    col = tuple(a + (b - a) * p for a, b in zip(to_rgba(ADAMW), to_rgba(MUON)))
    fig.add_artist(plt.Rectangle((0, 0), 1, 0.0050, transform=fig.transFigure,
                                 facecolor=LINE, edgecolor="none", zorder=90))
    if p > 0.002:
        fig.add_artist(plt.Rectangle((0, 0), p, 0.0050, transform=fig.transFigure,
                                     facecolor=col, edgecolor="none", zorder=91))


# ----------------------------------------------------------------- the network (schematic)
# A transformer stack, not a generic graph: NL residual-stream columns, and in the gaps between
# them the sublayers of three blocks (attention, then MLP) twice over. MLP gaps carry their own
# inner column (the real MLP widens to 4d); attention gaps are drawn as NHEAD head bundles,
# because attention is computed per head. The badge says SCHEMATIC and means it — no per-unit
# activation is measured — but the shape is the model's own shape, and the zoom in the next scene
# lands on a gap that really is attention.
NL, NU = 7, 12
NGAP = NL - 1
NW = 17
NHEAD = 3
KIND = ["attn" if g % 2 == 0 else "mlp" for g in range(NGAP)]
TOKENS = ["sov", "=", "22", ".", "nev", "=", "2", ".", "rem", "=", "nev", "-"]

_GW = [1.0 if k == "attn" else 1.42 for k in KIND]
_CUM = [0.0]
for _w in _GW:
    _CUM.append(_CUM[-1] + _w)
_XCOL = [c / _CUM[-1] for c in _CUM]


def _nx(li):
    return _XCOL[li]


def _ny(ui, n=NU):
    return ui / (n - 1)


def net_xy(li, ui, box):
    x0, y0, x1, y1 = box
    return x0 + (x1 - x0) * _nx(li), y1 - (y1 - y0) * _ny(ui)


NPT = 11


def _bez(x1, y1, x2, y2):
    t = np.linspace(0.0, 1.0, NPT)
    cx1, cx2 = x1 + 0.38 * (x2 - x1), x2 - 0.38 * (x2 - x1)
    mt = 1.0 - t
    x = mt ** 3 * x1 + 3 * mt ** 2 * t * cx1 + 3 * mt * t ** 2 * cx2 + t ** 3 * x2
    y = mt ** 3 * y1 + 3 * mt ** 2 * t * y1 + 3 * mt * t ** 2 * y2 + t ** 3 * y2
    return x, y


def _sign(a, b, c):
    return ((a * 73 + b * 151 + c * 31) * 2654435761 >> 17) & 1


def _build():
    seg, inner = [], {}
    for g in range(NGAP):
        xa, xb = _nx(g), _nx(g + 1)
        xm = 0.5 * (xa + xb)
        if KIND[g] == "attn":
            per = NU // NHEAD
            for h in range(NHEAD):
                rows = list(range(h * per, min(NU, (h + 1) * per)))
                for ui in rows:
                    for uj in rows:
                        seg.append((_bez(xa, _ny(ui), xb, _ny(uj)), g, 1.0, _sign(ui, uj, g + 5)))
        else:
            inner[g] = [(xm, _ny(w, NW)) for w in range(NW)]
            for w in range(NW):
                for ui in range(NU):
                    if (w * 3 + ui * 5 + g) % 4:
                        continue
                    seg.append((_bez(xa, _ny(ui), xm, _ny(w, NW)), g, 0.85, _sign(w, ui, g)))
            for ui in range(NU):
                for w in range(NW):
                    if (ui * 3 + w * 7 + g) % 4:
                        continue
                    seg.append((_bez(xm, _ny(w, NW), xb, _ny(ui)), g, 0.85, _sign(ui, w, g + 11)))
    return seg, inner


SEG, INNER = _build()
SEG_NX = np.array([s[0][0] for s in SEG])
SEG_NY = np.array([s[0][1] for s in SEG])
SEG_G = np.array([s[1] for s in SEG])
SEG_W = np.array([s[2] for s in SEG])
SEG_SIGN = np.array([s[3] for s in SEG])
SEG_MIDX = SEG_NX[:, NPT // 2]
print("network: %d curved edges" % len(SEG), flush=True)


def dot(x, y, face, alpha, r, z=4, hollow=False):
    fig.add_artist(mpatches.Ellipse(
        (x, y), 2 * r, 2 * r * AR, transform=fig.transFigure, zorder=z,
        facecolor=PANEL if hollow else face, alpha=min(1.0, alpha),
        edgecolor=(face if hollow else BG), lw=1.5 if hollow else 1.3))


def draw_net(box, flow=None, direction=+1, color=INK, alpha=1.0, r=0.0090,
             highlight=None, layer_shade=None, lw=0.9, labels=False, tokens=False, panels=True):
    if alpha <= .01:
        return
    x0, y0, x1, y1 = box
    X = lambda nx: x0 + (x1 - x0) * nx                                        # noqa: E731
    Y = lambda ny: y1 - (y1 - y0) * ny                                        # noqa: E731

    def lit(nx):
        if flow is None:
            return 0.0
        d = nx if direction > 0 else 1 - nx
        return max(0.0, 1 - abs(flow - d) * 3.0)

    fig.add_artist(LineCollection([[(x0, Y(_ny(u))), (x1, Y(_ny(u)))] for u in range(NU)],
                                  transform=fig.transFigure, colors=WIRE,
                                  linewidths=lw * 0.9, alpha=alpha * 0.6, zorder=1))
    pts = np.stack([X(SEG_NX), Y(SEG_NY)], axis=-1)
    if layer_shade is not None:
        v = np.asarray(layer_shade)[SEG_G]
        # a soft halo pass behind the crisp one: cheap vector "glow", no pixel blur
        hc = np.tile(to_rgba(color), (len(SEG), 1))
        hc[:, 3] = np.clip(alpha * 0.22 * v, 0, 1)
        fig.add_artist(LineCollection(pts, transform=fig.transFigure, colors=hc,
                                      linewidths=(lw + 2.0 * v) * SEG_W * 2.6, zorder=1,
                                      capstyle="round"))
        cols = np.tile(to_rgba(color), (len(SEG), 1))
        cols[:, 3] = np.clip(alpha * (0.12 + 0.88 * v), 0, 1)
        lws = (lw + 2.0 * v) * SEG_W
    else:
        cols = np.where(SEG_SIGN[:, None] == 1, to_rgba(POSW, 1.0), to_rgba(NEGW, 1.0))
        cols[:, 3] = alpha * 0.55
        lws = lw * 0.78 * SEG_W
    fig.add_artist(LineCollection(pts, transform=fig.transFigure, colors=cols,
                                  linewidths=lws, zorder=2, capstyle="round"))
    if flow is not None:
        a = 0.92 * np.array([lit(m) for m in SEG_MIDX]) * alpha
        keep = a > 0.03
        if keep.any():
            lc = np.tile(to_rgba(color), (int(keep.sum()), 1))
            lc[:, 3] = np.clip(a[keep], 0, 1)
            fig.add_artist(LineCollection(pts[keep], transform=fig.transFigure, colors=lc,
                                          linewidths=1.6 * SEG_W[keep], zorder=3, capstyle="round"))
    for li in range(NL):
        v = lit(_nx(li))
        for ui in range(NU):
            x, y = X(_nx(li)), Y(_ny(ui))
            dot(x, y, REST, alpha, r, hollow=True)
            if v > 0.03:
                dot(x, y, color, v * alpha, r, hollow=True)
    for g, ipts in INNER.items():
        v = lit(_nx(g) + 0.5 / (NL - 1))
        for nx, ny in ipts:
            x, y = X(nx), Y(ny)
            dot(x, y, REST, alpha * 0.9, r * 0.62, hollow=True)
            if v > 0.03:
                dot(x, y, color, v * alpha, r * 0.62, hollow=True)
    if tokens:
        xt, wd = x0 - 0.040, 0.030
        for ui, tk in enumerate(TOKENS[:NU]):
            y = Y(_ny(ui))
            fig.add_artist(mpatches.FancyBboxPatch(
                (xt - wd / 2, y - 0.0115 * AR), wd, 0.023 * AR,
                boxstyle="round,pad=0.002", transform=fig.transFigure, zorder=4,
                facecolor=PANEL, edgecolor=LINE, lw=1.0, alpha=alpha))
            fig.text(xt, y, tk, fontsize=11, color=DIM, alpha=alpha, ha="center", va="center", zorder=5)
    if panels:
        per = NU // NHEAD
        for g in range(NGAP):
            if KIND[g] != "attn":
                continue
            for h in range(NHEAD):
                yt_, yb_ = Y(_ny(h * per)), Y(_ny(min(NU - 1, (h + 1) * per - 1)))
                fig.add_artist(mpatches.FancyBboxPatch(
                    (X(_nx(g)), yb_ - 0.0055 * AR), X(_nx(g + 1)) - X(_nx(g)),
                    (yt_ - yb_) + 0.011 * AR, boxstyle="round,pad=0.003",
                    transform=fig.transFigure, zorder=0, facecolor="#101b2e",
                    edgecolor="none", alpha=alpha * 0.65))
    if labels:
        for g in range(NGAP):
            fig.text(X(0.5 * (_nx(g) + _nx(g + 1))), y0 - 0.030,
                     "attention, %d heads" % NHEAD if KIND[g] == "attn" else "MLP, 4d inside",
                     fontsize=12, color=FAINT, alpha=alpha * 0.95, ha="center", va="center")
        for b in range(NGAP // 2):
            xa, xb = X(_nx(2 * b)), X(_nx(2 * b + 2))
            yb = y1 + 0.022
            fig.add_artist(plt.Line2D([xa, xb], [yb, yb], transform=fig.transFigure,
                                      color=LINE, lw=1.4, alpha=alpha, zorder=1))
            fig.text(0.5 * (xa + xb), yb + 0.016, "block %d" % (b + 1), fontsize=12,
                     color=FAINT, alpha=alpha * 0.95, ha="center", va="center")
    if highlight is not None:
        li, ha_ = highlight
        if ha_ > .01:
            xa, yt = net_xy(li, 0, box)
            xb, _ = net_xy(li + 1, 0, box)
            _, yb = net_xy(li, NU - 1, box)
            pad = 0.020
            fig.add_artist(mpatches.FancyBboxPatch(
                (xa - pad, yb - pad * AR), (xb - xa) + 2 * pad, (yt - yb) + 2 * pad * AR,
                boxstyle="round,pad=0.004", transform=fig.transFigure, zorder=6,
                facecolor="none", edgecolor=MUON, lw=2.4, alpha=ha_))


# ----------------------------------------------------------------- one layer, close up
NB = 26
BIDX = np.unique(np.round(np.geomspace(1, COLS, NB)).astype(int)) - 1
NU2 = 9
PAIRS = [[((b * 3 + k * 5) % NU2, (b * 7 + k * 3 + 2) % NU2) for k in range(4)]
         for b in range(len(BIDX))]


def layer_closeup(box, spectrum, color, alpha=1.0, r=0.0125, glow=True):
    if alpha <= .01:
        return
    x0, y0, x1, y1 = box
    ly = [y1 - (y1 - y0) * u / (NU2 - 1) for u in range(NU2)]
    s = spectrum / spectrum[0]
    lines = []
    for b in range(len(BIDX)):
        v = float(s[min(BIDX[b], len(s) - 1)]) ** 0.42
        if v < 0.02:
            continue
        for ui, uj in PAIRS[b]:
            lines.append(((x0, ly[ui]), (x1, ly[uj]), v))
    if lines:
        segs = [(p0, p1) for p0, p1, _ in lines]
        vv = np.array([v for _, _, v in lines])
        if glow:
            hc = np.tile(to_rgba(color), (len(lines), 1))
            hc[:, 3] = np.clip(0.20 * vv * alpha, 0, 1)
            fig.add_artist(LineCollection(segs, transform=fig.transFigure, colors=hc,
                                          linewidths=(0.8 + 2.4 * vv) * 2.4, zorder=1,
                                          capstyle="round"))
        cc = np.tile(to_rgba(color), (len(lines), 1))
        cc[:, 3] = np.clip(np.minimum(0.9, vv) * alpha, 0, 1)
        fig.add_artist(LineCollection(segs, transform=fig.transFigure, colors=cc,
                                      linewidths=0.8 + 2.4 * vv, zorder=2, capstyle="round"))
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
    a = fade(t, *beat("forward", 0.07))
    draw_net(NETBOX, flow=ease((t - f) / d) * 1.15, direction=+1, color="#4a7baf",
             labels=a > .3, tokens=a > .3)
    if a > .01:
        fig.text(0.044, 0.435, "tokens", fontsize=F_BODY, color=DIM, alpha=a,
                 rotation=90, ha="center", va="center")
        fig.text(NETBOX[0], 0.766, "embed", fontsize=F_LABEL, color=DIM, alpha=a, ha="center")
        fig.text(NETBOX[2], 0.766, "predict", fontsize=F_LABEL, color=DIM, alpha=a, ha="center")
        fig.text(0.475, 0.083, "3 of the 32 blocks, each attention then MLP",
                 fontsize=F_LABEL, color=FAINT, alpha=a, ha="center")
        fig.text(X1, 0.083, "two tones: the sign of a weight", fontsize=F_LABEL,
                 color=FAINT, alpha=a * 0.9, ha="right")
    a2 = fade(t, *at(clause("forward", 4)[1], lead_in=0.35))
    if a2 > .01:
        glow_text(0.862, 0.435, "loss", 27, MUON, a2, glow=0.8, weight="bold", va="center")
    foot("Schematic. The drawing shows the shape of a forward pass; no per-unit activation is claimed.",
         fade(t, *beat("forward", 0.14)))


def sc_backward(t):
    kicker("THE ERROR COMES BACK", fade(t, *beat("backward", 0.0)))
    title("Every weight matrix gets a gradient.", fade(t, *beat("backward", 0.02)))
    badge("s", fade(t, *beat("backward", 0.05)))
    f, d = span("backward", 0.06, 0.58)
    draw_net(NETBOX, flow=ease((t - f) / d) * 1.15, direction=-1, color=MUON, tokens=True)
    ab = fade(t, *beat("backward", 0.03))
    if ab > .01:
        glow_text(0.862, 0.435, "loss", 27, MUON, ab, glow=0.8, weight="bold", va="center")
    a = fade(t, *at(clause("backward", 3)[0], lead_in=0.2))
    if a > .01:
        fig.text(0.5, 0.132, "Up to here the two optimizers are identical:",
                 fontsize=21, color=DIM, alpha=a, ha="center")
    # a staccato build, one fragment per spoken clause, instead of one line fading in together
    b1 = fade(t, *at(clause("backward", 4)[0], lead_in=0.12))
    if b1 > .01:
        fig.text(0.5, 0.094, "Same data,", fontsize=22, color=DIM, alpha=b1, ha="center")
    b2 = fade(t, *at(clause("backward", 5)[0], lead_in=0.12))
    if b2 > .01:
        fig.text(0.5, 0.056, "same model,", fontsize=22, color=DIM, alpha=b2, ha="center")
    b3 = fade(t, *at(clause("backward", 6)[0], lead_in=0.12))
    if b3 > .01:
        glow_text(0.5, 0.013, "exactly the same gradient.", 25, INK, b3, glow=0.4,
                  ha="center", weight="bold")


def sc_zoom(t):
    kicker("PICK ONE OF THEM", fade(t, *beat("zoom", 0.0)))
    title("One attention matrix, 1536 × 1536.", fade(t, *beat("zoom", 0.02)))
    badge("m", fade(t, *beat("zoom", 0.05)))
    f, d = span("zoom", 0.16, 0.50)
    p = ease((t - f) / d)
    draw_net(NETBOX, highlight=(2, fade(t, *beat("zoom", 0.06)) * (1 - p)), alpha=1 - p,
             labels=(1 - p) > .3)
    if p > 0.02:
        xa, _ = net_xy(2, 0, NETBOX)
        xb, _ = net_xy(3, 0, NETBOX)
        box = (xa + (LAYBOX[0] - xa) * p, NETBOX[1] + (LAYBOX[1] - NETBOX[1]) * p,
               xb + (LAYBOX[2] - xb) * p, NETBOX[3] + (LAYBOX[3] - NETBOX[3]) * p)
        layer_closeup(box, SP["gradient"], "#8ea0b8", alpha=p, r=0.0090 + 0.0035 * p)
    layer_labels(fade(t, *beat("zoom", 0.58)), "each strand is one direction of the gradient")
    readout(0.620, "directions carrying more than" + chr(10) + "a tenth of the largest",
            "%d" % N10["gradient"], "of the 1536 available", INK,
            fade(t, *at(clause("zoom", 6)[0], lead_in=0.2)))
    a3 = fade(t, *at(clause("zoom", 7)[0], lead_in=0.15))
    if a3 > .01:
        glow_text(XR, 0.325, "The gradient is almost\na rank-one matrix.", 23, MUON, a3, glow=0.5,
                  va="top", weight="bold", linespacing=1.45)
    foot("Measured: a real gradient of %s at the protocol's batch size."
         % PR["param"].split(".", 1)[1], fade(t, *beat("zoom", 0.12)))


def sc_adamw(t):
    kicker("WHAT ADAMW DOES WITH IT", fade(t, *beat("adamw", 0.0)))
    title("Rescale each entry on its own.", fade(t, *beat("adamw", 0.02)))
    badge("m", fade(t, *beat("adamw", 0.05)))
    f0, f1 = clause("adamw", 0)[0], clause("adamw", 4)[0]
    p = ease((t - f0) / max(0.1, f1 - f0))
    layer_closeup(LAYBOX, SP["gradient"], "#9aa6b8", alpha=1 - 0.55 * p)
    if p > 0.02:
        layer_closeup(LAYBOX, SP["adamw_update"], ADAMW, alpha=p)
    layer_labels(fade(t, *beat("adamw", 0.06)), "grey: the gradient it started from")
    ar = fade(t, *at(clause("adamw", 1)[0], lead_in=0.15))
    if ar > .01:
        fig.text(XR, 0.650, "the rule", fontsize=F_LABEL, color=DIM, alpha=ar, va="center")
        glow_text(XR, 0.568, r"$g_{ij}\ /\ \sqrt{v_{ij}}$", 40, ADAMW, ar, glow=0.5, va="center")
        fig.text(XR, 0.498, "one entry at a time", fontsize=F_LABEL, color=FAINT, alpha=ar, va="center")
    readout(0.345, "directions above a tenth" + chr(10) + "of the largest",
            "%d → %d" % (N10["gradient"], N10["adamw_update"]),
            "the directions barely move", ADAMW,
            fade(t, *at(clause("adamw", 4)[0], lead_in=0.1)), vsize=48)
    foot("Measured: the step AdamW applied to that matrix.", fade(t, *beat("adamw", 0.12)))


def sc_muon(t):
    kicker("WHAT MUON DOES WITH THE SAME MATRIX", fade(t, *beat("muon", 0.0)))
    title("Push every direction toward one.", fade(t, *beat("muon", 0.02)))
    badge("m", fade(t, *beat("muon", 0.05)))
    layer_closeup(LAYBOX, SP["gradient"], "#9aa6b8", alpha=0.42)
    f0, f1 = clause("muon", 0)[0], clause("muon", 5)[0]
    q = ease((t - f0) / max(0.1, f1 - f0)) * (len(NS) - 1)
    k = int(np.floor(q))
    fr = q - k
    cur, nxt = NS[min(k, len(NS) - 1)], NS[min(k + 1, len(NS) - 1)]
    layer_closeup(LAYBOX, (1 - fr) * (cur / cur[0]) + fr * (nxt / nxt[0]), MUON, alpha=1.0)
    layer_labels(fade(t, *beat("muon", 0.06)), "grey: the same gradient")
    ar = fade(t, *at(clause("muon", 0)[0], lead_in=0.1))
    if ar > .01:
        fig.text(XR, 0.650, "the rule", fontsize=F_LABEL, color=DIM, alpha=ar, va="center")
        glow_text(XR, 0.576, "Newton–Schulz", 31, MUON, ar, glow=0.6, va="center", weight="bold")
        fig.text(XR, 0.508, "a polynomial on the whole matrix", fontsize=F_LABEL,
                 color=FAINT, alpha=ar, va="center")
    a2 = fade(t, *at(clause("muon", 5)[0], lead_in=0.08))
    ac = fade(t, *at(clause("muon", 2)[0], lead_in=0.1)) * (1 - a2)
    if ac > .01:
        it = min(int(np.floor(q)), len(NS) - 1)
        fig.text(XR, 0.380, "iteration %d of 5" % it, fontsize=F_BODY, color=DIM, alpha=ac, va="center")
        glow_text(XR, 0.305, "%d directions" % NS_N10[it], 44, MUON, ac, glow=0.5,
                  weight="bold", va="center")
    if a2 > .01:
        fig.text(XR, 0.380, "directions above a tenth", fontsize=F_LABEL, color=DIM, alpha=a2, va="center")
        glow_text(XR, 0.305, "%d → %d" % (N10["gradient"], N10["muon_update"]), 46, MUON, a2,
                  glow=0.65, weight="bold", va="center")
        fig.text(XR, 0.241, "the same step, spread out", fontsize=F_LABEL, color=FAINT, alpha=a2, va="center")
    foot("Measured: the five iterates of the project's optim.ns5 on that gradient.",
         fade(t, *beat("muon", 0.12)))


def sc_whole(t):
    kicker("682 STEPS LATER, EVERY LAYER", fade(t, *beat("whole", 0.0)))
    title("The same difference, across the network.", fade(t, *beat("whole", 0.02)), size=40)
    badge("m", fade(t, *beat("whole", 0.05)))
    f0, f1 = clause("whole", 2)[0], clause("whole", 4)[1]
    p = ease((t - f0) / max(0.1, f1 - f0))
    reveal = {"adamw": fade(t, *at(clause("whole", 5)[0], lead_in=0.1)),
              "muon": fade(t, *at(clause("whole", 6)[0], lead_in=0.1))}
    for k, (lay, lab, col, key) in enumerate(((LAYA, "AdamW", ADAMW, "adamw"), (LAYM, "Muon", MUON, "muon"))):
        pooled = np.array([lay[int(round(i * (len(lay) - 1) / (NL - 2)))] for i in range(NL - 1)])
        shade = np.clip((pooled - 0.15) / 0.55, 0.0, 1.0) * p
        bx = (0.090 + k * 0.468, 0.230, 0.432 + k * 0.468, 0.645)
        draw_net(bx, color=col, layer_shade=shade, r=0.0070, lw=0.8, panels=False)
        fig.text(0.090 + k * 0.468, 0.700, lab, fontsize=29, color=col, weight="bold")
        a2 = reveal[key]
        if a2 > .01:
            glow_text(0.090 + k * 0.468, 0.172, "%.0f%%" % (100 * float(np.mean(lay))), 38, col, a2,
                      glow=0.6, weight="bold", va="center")
            fig.text(0.090 + k * 0.468, 0.118,
                     "of a layer's directions, averaged over all 32", fontsize=F_LABEL,
                     color=DIM, alpha=a2, va="center")
    a3 = fade(t, *beat("whole", 0.80))
    if a3 > .01:
        fig.text(X0, Y_FOOT, "Thicker and brighter means the update used more of that layer's directions.",
                 fontsize=F_FOOT, color=FAINT, alpha=a3, va="center")
    a4 = fade(t, *beat("whole", 0.90))
    if a4 > .01:
        fig.text(X1, Y_FOOT, "The same ordering in all %d matched run pairs." % MATCHED_PAIRS,
                 fontsize=F_FOOT, color=FAINT, alpha=a4, ha="right", va="center")


def sc_cost(t):
    kicker("WHAT IT COSTS", fade(t, *beat("cost", 0.0)))
    title("Same problems, three ways of asking.", fade(t, *beat("cost", 0.02)), size=40)
    badge("m", fade(t, *beat("cost", 0.05)))
    labs = [("M", "the trained problems", 0), ("G1", "new numbers", 1), ("G2", "names in new roles", 2)]
    f0, f1 = clause("cost", 0)[0], clause("cost", 3)[1]
    p = ease((t - f0) / max(0.1, f1 - f0))
    n = max(2, int(len(STEPS) * p))
    final_a = fade(t, *at(clause("cost", 4)[0], lead_in=0.1))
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
            ax.plot(STEPS[:n][-1:], y[:n][-1:], "o", color=col, ms=8, mec=BG, mew=2.2, alpha=show)
        fig.text(X0 + k * 0.300, 0.698, pr, fontsize=26, color=INK, weight="bold", alpha=show)
        fig.text(X0 + k * 0.300 + 0.042, 0.701, cap, fontsize=F_LABEL, color=DIM, alpha=show)
        if final_a > .01 and p > 0.95:
            av, mv = ACC[("adamw", pr)][-1], ACC[("muon", pr)][-1]
            gap = 8 if abs(av - mv) > 12 else 14
            ax.annotate("%.0f%%" % av, xy=(682, av), xytext=(9, gap - 4), textcoords="offset points",
                        fontsize=19, color=ADAMW, weight="bold", ha="left", va="center",
                        alpha=final_a, annotation_clip=False)
            ax.annotate("%.0f%%" % mv, xy=(682, mv), xytext=(9, -gap), textcoords="offset points",
                        fontsize=19, color=MUON, weight="bold", ha="left", va="center",
                        alpha=final_a, annotation_clip=False)
    a = fade(t, *at(clause("cost", 2)[0], lead_in=0.15))
    if a > .01:
        fig.text(X0, 0.112, "Fitting matches. Applying the rule matches.",
                 fontsize=22, color=DIM, alpha=a, va="center")
    a2 = fade(t, *at(clause("cost", 3)[0], lead_in=0.1))
    if a2 > .01:
        glow_text(X0, 0.055, "Re-binding names to roles does not.", 25, INK, a2, glow=0.3,
                  weight="bold", va="center")


def sc_close(t):
    a0 = fade(t, *at(clause("close", 0)[0], lead_in=0.1))
    if a0 > .01:
        fig.text(0.5, 0.715, "Same data,", fontsize=30, color=DIM, alpha=a0, ha="center", weight="bold")
    a1 = fade(t, *at(clause("close", 1)[0], lead_in=0.1))
    if a1 > .01:
        fig.text(0.5, 0.665, "same budget,", fontsize=30, color=DIM, alpha=a1, ha="center", weight="bold")
    a2 = fade(t, *at(clause("close", 2)[0], lead_in=0.1))
    if a2 > .01:
        fig.text(0.5, 0.615, "same loss.", fontsize=30, color=DIM, alpha=a2, ha="center", weight="bold")
    a3 = fade(t, *at(clause("close", 3)[0], lead_in=0.1, dur=0.8))
    if a3 > .01:
        fig.text(0.5, 0.500, "A differently shaped update,", fontsize=43, color=INK,
                 alpha=a3, ha="center", weight="bold")
    a4 = fade(t, *at(clause("close", 4)[0], lead_in=0.1, dur=0.8))
    if a4 > .01:
        glow_text(0.5, 0.405, "and a different thing learned.", 43, MUON, a4, glow=0.5,
                  ha="center", weight="bold")
    a5 = fade(t, *at(clause("close", 4)[1], lead_in=-0.6, dur=0.9))
    if a5 > .01:
        fig.text(0.5, 0.248, "RebindEval", fontsize=24, color=INK, alpha=a5, ha="center", weight="bold")
        fig.text(0.5, 0.192, "wenbinwang12.github.io/RebindEval", fontsize=F_BODY, color=DIM,
                 alpha=a5, ha="center")


DRAW = {"forward": sc_forward, "backward": sc_backward, "zoom": sc_zoom, "adamw": sc_adamw,
        "muon": sc_muon, "whole": sc_whole, "cost": sc_cost, "close": sc_close}


def frame(t):
    fig.clear()
    fig.patch.set_alpha(0.0)
    cur = ORDER[0]
    for n in ORDER:
        if t >= T0[n] - 1e-9:
            cur = n
    p = float(np.clip((t - T0[cur]) / max(DUR[cur], 1e-6), 0.0, 1.0))
    bg = bg_for(cur, p)
    if bg is None:
        bg = BG_ARR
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
    progress_bar(t)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())
    return composite(buf, bg)[:, :, :3]


def render_frame_bytes(i):
    return frame(i / FPS).tobytes()


if __name__ == "__main__":
    import argparse
    import time
    from concurrent.futures import ProcessPoolExecutor

    import imageio_ffmpeg

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "media" / "explainer_fancy.mp4"))
    ap.add_argument("--preview", type=float, default=0)
    ap.add_argument("--stills", default=None)
    ap.add_argument("--workers", type=int, default=3,
                    help="each worker is a separate matplotlib+numpy process (Windows: spawned, "
                         "not forked, so it re-imports everything); keep this low on a laptop-class "
                         "machine sharing RAM with a browser — 3 was safe at 15.8GB total, 6 was not")
    ap.add_argument("--no-mux", action="store_true", help="write the silent video only")
    A = ap.parse_args()

    if A.stills:
        out = Path(A.stills)
        out.mkdir(parents=True, exist_ok=True)
        for nm, d in SC:
            Image.fromarray(frame(T0[nm] + d * 0.88)).save(out / ("%s.png" % nm))
            print("still", nm, flush=True)
        raise SystemExit(0)

    dur = A.preview or TOTAL
    n_frames = int(round(dur * FPS))
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    out_path = Path(A.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    silent = out_path.with_name(out_path.stem + "_silent.mp4")

    cmd = [ffmpeg_exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
           "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=A.workers) as ex:
        chunksize = max(1, n_frames // (A.workers * 8) or 1)
        for i, b in enumerate(ex.map(render_frame_bytes, range(n_frames), chunksize=chunksize)):
            proc.stdin.write(b)
            if i % (FPS * 5) == 0:
                el = time.time() - t_start
                print("  %5.1fs / %.1fs picture  (%.1fs wall, %.2fx realtime)"
                      % (i / FPS, dur, el, (i / FPS) / el if el > 0 else 0), flush=True)
    proc.stdin.close()
    rc = proc.wait()
    print("ffmpeg rc", rc, "-> %s  (%.1fs wall)" % (silent, time.time() - t_start), flush=True)
    if rc != 0:
        raise SystemExit(rc)

    if A.no_mux or A.preview:
        print("silent only (no-mux or preview) ->", silent, flush=True)
        raise SystemExit(0)

    mux = [ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(BUILD / "narration.wav"),
           "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
           str(out_path)]
    rc = subprocess.run(mux).returncode
    print("mux rc", rc, "->", out_path, flush=True)
    if rc == 0:
        silent.unlink(missing_ok=True)
    raise SystemExit(rc)
