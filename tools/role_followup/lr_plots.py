"""Figures for the fixed-LR VarTrace Spectral control."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .lr_report import BLOCKS, POWERS, Cell


COLORS = {
    (0, "3e-4"): "#006d77",
    (2, "3e-4"): "#b45f06",
    (0, "1e-4"): "#5b4e9d",
    (0, "1e-3"): "#b62744",
}


def style_axis(axis, x=None, y=None):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.2, zorder=0)
    if x:
        axis.set_xlabel(x)
    if y:
        axis.set_ylabel(y)


def finish(fig, path):
    tmp = path.with_suffix(".png.part")
    fig.savefig(tmp, dpi=175, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    tmp.replace(path)


def power_plot(axis, rows, field, label, show_legend):
    for rotation, lr in BLOCKS:
        cells = [rows[Cell(rotation, lr, p).label] for p in POWERS]
        color = COLORS[rotation, lr]
        values = [item.get(field) for item in cells]
        axis.plot(POWERS, [v if v is not None else np.nan for v in values], color=color,
                  marker="o", lw=1.7, ms=5, label=f"rotation {rotation}, LR {lr}")
        for p, item in zip(POWERS, cells, strict=True):
            low, high = item.get(field + "_lo95"), item.get(field + "_hi95")
            if low is not None and high is not None:
                axis.vlines(p, low, high, color=color, alpha=.6, linewidth=1)
    style_axis(axis, "Spectral exponent p", label)
    axis.set_xticks(POWERS)
    if show_legend:
        axis.legend(loc="best", frameon=False, fontsize=8)


def heatmap(dest, rows, field, title, label, digits, cmap):
    lrs = ("1e-4", "3e-4", "1e-3")
    data = np.full((len(POWERS), len(lrs)), np.nan)
    for i, p in enumerate(POWERS):
        for j, lr in enumerate(lrs):
            val = rows[Cell(0, lr, p).label].get(field)
            if val is not None:
                data[i, j] = val
    fig, ax = plt.subplots(figsize=(5.4, 4.0), layout="constrained")
    ax.set_facecolor("#efefef")
    image = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, aspect="auto")
    ax.set(xticks=range(len(lrs)), xticklabels=lrs, yticks=range(len(POWERS)), yticklabels=POWERS,
           xlabel="Main learning rate", ylabel="Spectral exponent p", title=title + " · rotation 0")
    for i, row in enumerate(data):
        for j, value in enumerate(row):
            present = np.isfinite(value)
            bright = present and sum(image.cmap(image.norm(value))[:3]) / 3 > .55
            ax.text(j, i, f"{value:.{digits}f}" if present else "Unavailable",
                    ha="center", va="center", color="black" if bright or not present else "white")
    if np.isfinite(data).any():
        fig.colorbar(image, ax=ax, label=label)
    finish(fig, dest)


def equal_fit_plot(dest, rows):
    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    power_plot(ax, rows, "g2_valid_pp", "G2 valid derivations (%)", True)
    ax.set_title("G2 at M gold NLL = 0.01")
    # A text marker below the axis keeps unavailable cells visible without implying zero accuracy.
    for index, (rotation, lr) in enumerate(BLOCKS):
        tags = []
        for p in POWERS:
            state = rows[Cell(rotation, lr, p).label]["status"]
            if state != "crossed":
                tags.append(f"p={p:g} {state}")
        if tags:
            ax.text(0, -0.27 - index * .085, f"rotation {rotation}, LR {lr}: " + ", ".join(tags),
                    color=COLORS[rotation, lr], transform=ax.transAxes, fontsize=8)
    finish(fig, dest)


def norm_plot(dest, rows):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    axes_specs = (("update_norm", "kappa_two", "Hidden update norm", "κ (two components)"),
                  ("update_norm", "g2_valid_pp", "Hidden update norm", "G2 valid derivations (%)"),
                  ("kappa_two", "g2_valid_pp", "κ (two components)", "G2 valid derivations (%)"))
    for ax, (x, y, xl, yl) in zip(axes, axes_specs, strict=True):
        for rotation, lr in BLOCKS:
            cells = [rows[Cell(rotation, lr, p).label] for p in POWERS]
            for p, data in zip(POWERS, cells, strict=True):
                if data.get(x) is not None and data.get(y) is not None:
                    ax.scatter(data[x], data[y], color=COLORS[rotation, lr],
                               marker={0: "o", .5: "s", 1: "^"}[p])
        style_axis(ax, xl, yl)
    handles = [Line2D([], [], color=color, linewidth=3, label=f"rotation {rotation}, LR {lr}")
               for (rotation, lr), color in COLORS.items()]
    handles.extend(Line2D([], [], color="#333333", marker=marker, linestyle="none", label=f"p={p:g}")
                   for p, marker in zip(POWERS, ("o", "s", "^"), strict=True))
    fig.legend(handles=handles, ncol=4, loc="outside lower center", frameon=False, fontsize=8)
    finish(fig, dest)


def draw(dest, rows, equal_rows):
    fixed = {row["arm"]: row for row in rows}
    equal = {row["arm"]: row for row in equal_rows}
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), layout="constrained")
    power_plot(axes[0], fixed, "kappa_two", "κ", False)
    power_plot(axes[1], fixed, "kappa_three", "κ", True)
    axes[0].set_title("Two components")
    axes[1].set_title("Three components")
    finish(fig, dest / "fixed_lr_kappa_by_p.png")
    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    power_plot(ax, fixed, "g2_valid_pp", "G2 valid derivations (%)", True)
    finish(fig, dest / "fixed_lr_rebind_by_p.png")
    heatmap(dest / "rebind_power_lr_heatmap.png", fixed, "g2_valid_pp",
            "G2 valid derivations", "Accuracy (%)", 1, "viridis")
    heatmap(dest / "kappa_power_lr_heatmap.png", fixed, "kappa_two",
            "κ (two components)", "κ", 4, "magma")
    equal_fit_plot(dest / "equal_fit_rebind.png", equal)
    norm_plot(dest / "update_norm_relationships.png", fixed)
