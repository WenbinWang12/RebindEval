"""Plot all resolved models from the local audit, including both training blocks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ORDER = ["smol135m", "smol360m", "smol1p7b", "smol3b",
         "olmo1b", "olmo3p7b", "tiny1p1b", "qwen1p8b", "qwen7b", "osp1p4b", "little1p3b", "little5b"]
INK, MUTED, TEAL, RUST = "#132D40", "#425F70", "#007F83", "#B44B25"


def chart(directory):
    data = json.loads((directory / "scan.json").read_text(encoding="utf8"))["models"]
    models = [data[key] for key in ORDER if "grid" in data.get(key, {})]
    if not models:
        raise ValueError("No models have resolved pairs")
    def name(row):
        title = row["repo"].split("/")[-1].split("-intermediate")[0].replace("1_8B", "1.8B")
        title = {"unfiltered-1.3b-base": "LittleLearner-1.3B", "unfiltered-5b-base": "LittleLearner-5B",
                 "Olmo-3-1025-7B": "OLMo-3-7B", "OSP-1.4B-100B-Muon": "OSP-1.4B"}.get(title, title)
        return title + {"Muon": "  *", "SkipStepAdamW": "  †", "AdamW": ""}[row["pretrain_optimizer"]]
    names = [name(r) for r in models]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": INK, "axes.unicode_minus": True})
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 9.4), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.19, bottom=.21, right=.978, top=.755, wspace=.1)
    fig.text(.032, .927, "Rebinding after fine-tuning on VarTrace", weight="bold", size=21)
    fig.text(.032, .874, "Muon minus AdamW at validation-selected rates     /     * Muon pretraining,  † SkipStepAdamW,  others AdamW",
             color=MUTED, size=12)
    fig.text(.032, .831, "Open markers indicate a Train or Seen accuracy gap larger than 3 percentage points.",
             color=MUTED, size=10)
    for j, ax in enumerate(axes):
        ax.set_title(["Rebind accuracy gap", "Rebind  −  Seen interaction"][j],
                     loc="left", pad=15, fontsize=14, color=INK, weight="bold")
        ax.set_xlabel(["Percentage points", "Log odds"][j], labelpad=7)
        ax.set_yticks(range(len(models)), names if j == 0 else [""] * len(models))
        ax.set_ylim(len(models) - .5, -.5)
        ax.tick_params(length=0, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.grid(axis="x", color="#D7E1E5", linewidth=.8)
        ax.axvline(0, color="#516E7C", linewidth=1.4, zorder=1)
        for i, row in enumerate(models):
            if not i % 2:
                ax.axhspan(i - .5, i + .5, color="#F2F6F8", zorder=-3)
            combined = row.get("across_blocks")
            if combined:
                agg = combined["interaction_logodds"] if j else combined["probes"]["G2"]["gap_pp"]
                mean, ci = agg["mean"], agg["ci95"]
            else:
                v = row["grid"]["interaction"]["metrics"]["valid"]
                g = v["probes"]["G2"]
                mean, ci = (v["interaction_logodds"], v["ci95"]) if j else (g["gap_pp"], g["gap_ci95_pp"])
            ax.plot(ci, [i, i], color=INK, lw=2, solid_capstyle="round")
            if combined:
                ax.scatter(mean, i, s=39, marker="D", color=INK, zorder=4)
            for k, key in enumerate(("grid", "replicate")):
                if key not in row:
                    continue
                v = row[key]["interaction"]["metrics"]["valid"]
                block = v["interaction_logodds"] if j else v["probes"]["G2"]["gap_pp"]
                pos = i + ((.21 if k else -.21) if combined else 0)
                matched = max(abs(v["probes"][pr]["gap_pp"]) for pr in ("M", "G1")) <= 3
                color = [TEAL, RUST][k]
                ax.scatter(block, pos, s=49, c=color if matched else "white", marker=["o", "^"][k],
                           zorder=5, linewidth=.7 if matched else 1.5, edgecolors="white" if matched else color)
        ax.margins(x=.065)
    legend = [Line2D([], [], color=c, marker=m, markersize=7, lw=lw, label=l) for c, m, lw, l in
              [(TEAL, "o", 0, "Selection block  k0"), (RUST, "^", 0, "Fixed-rate repeat  k2"),
               (INK, "D", 1.8, "Two-block mean and 95% interval")]]
    fig.legend(handles=legend, ncol=3, frameon=False, loc="lower left",
               bbox_to_anchor=(.021, .059), columnspacing=2)
    fig.text(.032, .031, "Paired bootstrap over 16 families and available blocks. Single-block intervals cover family variation only.",
             color=MUTED, size=10)
    fig.savefig(directory / "scan.png", dpi=160, facecolor="white")
    fig.savefig(directory / "scan.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    chart(p.parse_args().directory)
