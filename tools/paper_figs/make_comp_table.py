"""Tables of Appendix app:arms: component arms on iGSM (tab:igsmcomp) and VarTrace (tab:vtcomp), spectral arms
(tab:vtspec), each at four scales (130M, 300M, 520M, 1.2B) and from both pretrained sources.

Usage: python figs/make_comp_table.py <paper_dir>
Input : figs/data/e4s_E4S_RESULTS.json (RR_SURFACE_V4_E4S_20261027, e4s_analyze.py): iGSM 130M, most frequent tier,
        final step, six blocks, G2 means of the arms adamw, muon_qk, muon_vo, muon_ffn, muon_vo_ffn, muon_all, the
        Q/K - V/O difference and the slope of G2 on the share.
        figs/data/e4s_E4S_MATCHED_ABS.json: iGSM 130M spectral arms at matched fit (M gold NLL 1e-3), as Figure 2(b).
        figs/vt_followups_numbers.json spectral/<src>/<arm>: VarTrace 130M spectral arms, Muon and AdamW at Train gold
        NLL 1e-2 (four blocks, valid derivation pooled over tiers; make_vt_followups.py).
        figs/vt_followups_numbers.json (make_vt_followups.py): VarTrace 130M component arms of RR_E4F_20261121,
        means over blocks k0-o21, k0-o22, k2-o21, k2-o22, G2 valid derivation pooled over tiers (prep_vt_components.py).
        All other cells have not been run and are printed as dashes.
Output: the rows between "% generated:begin <name>" and "% generated:end <name>" in sec/10_appendix.tex for
        igsmcomp, vtcomp and vtspec.
Shares: in every model (no grouped-query attention, MLP width 4d) a layer has 4d^2 attention and 12d^2 MLP
        parameters, so each attention projection holds 1/16 and each MLP projection 1/4 of the hidden parameters;
        "MLP, every 3rd layer" covers 11 of 32 layers, 0.75 * 11/32 = 0.258.
"""
import json
import sys

P = sys.argv[1]
e4s = json.load(open(f"{P}/figs/data/e4s_E4S_RESULTS.json"))["components"]
mabs = json.load(open(f"{P}/figs/data/e4s_E4S_MATCHED_ABS.json"))["values"]
SCALES = ["130m", "300m", "520m", "1.2b"]
COLS = [(src, sc) for src in "AM" for sc in SCALES]
# VarTrace 130M, means over four blocks, valid derivation (figs/vt_followups_numbers.json from make_vt_followups.py)
FU = json.load(open(f"{P}/figs/vt_followups_numbers.json"))
# iGSM component arms at 300M and 520M (prep_e4f_components.py): E4F campaigns of RR_E4F_20261121,
# same estimator as the 130M column, means over the blocks whose 36 cells are all complete.
E4F = json.load(open(f"{P}/figs/data/e4f_igsm_components.json"))
# VarTrace component arms above 130M (prep_e4f_vt_components.py): same estimator as the 130M column,
# valid derivation pooled over tiers at the final step, means over the fully complete blocks.
E4FVT = json.load(open(f"{P}/figs/data/e4f_vt_components.json"))
# VarTrace 300M and 520M spectral arms at matched training loss (make_vt300_spectral.py,
# make_vt520_spectral.py), same rule as 130M
import os as _os
_p300 = f"{P}/figs/vt300_spectral_numbers.json"
VT300 = json.load(open(_p300)) if _os.path.exists(_p300) else {}
_p520 = f"{P}/figs/vt520_spectral_numbers.json"
VT520 = json.load(open(_p520)) if _os.path.exists(_p520) else {}
VTKEY = {"None (AdamW)": "none", "Q": "q", "K": "k", "V": "v", "O": "o", "Q/K": "qk", "V/O": "vo",
         "Attention (Q/K/V/O)": "attn", "MLP gate": "gate", "MLP up": "up", "MLP down": "down",
         "MLP, every 3rd layer": "ffn_every3", "All, even layers": "even_layers", "Attention + MLP down": "attn_down",
         "MLP gate + up": "gate_up", "MLP": "ffn", "V/O + MLP": "vo_ffn", "All (Muon)": "all"}
SHARE_OF = {}
GROUPS = [
    [("None (AdamW)", "0", "adamw")],
    [("Q", "0.0625", None), ("K", "0.0625", None), ("V", "0.0625", None), ("O", "0.0625", None)],
    [("Q/K", "0.125", "muon_qk"), ("V/O", "0.125", "muon_vo")],
    [("Attention (Q/K/V/O)", "0.25", None), ("MLP gate", "0.25", None), ("MLP up", "0.25", None),
     ("MLP down", "0.25", None), ("MLP, every 3rd layer", "0.258", None)],
    [("All, even layers", "0.5", None), ("Attention + MLP down", "0.5", None), ("MLP gate + up", "0.5", None)],
    [("MLP", "0.75", "muon_ffn")],
    [("V/O + MLP", "0.875", "muon_vo_ffn")],
    [("All (Muon)", "1", "muon_all")],
]
f1 = lambda x: f"{x:.1f}".replace("-", "$-$")


def vt_cell(src, sc, lab):
    if sc == "130m":
        return FU.get(f"components/{src}/{VTKEY[lab]}")
    if E4FVT.get(f"{sc}/{src}/summary", {}).get("complete"):
        v = E4FVT.get(f"{sc}/{src}/{VTKEY[lab]}")
        return v["g2"] if v else None
    return None


IGKEY = {"None (AdamW)": "none", "Q": "q", "K": "k", "V": "v", "O": "o", "Q/K": "qk", "V/O": "vo",
         "Attention (Q/K/V/O)": "attn", "MLP gate": "gate", "MLP up": "up", "MLP down": "down",
         "MLP, every 3rd layer": "ffn_every3", "All, even layers": "even_layers",
         "Attention + MLP down": "attn_down", "MLP gate + up": "gate_up", "MLP": "ffn",
         "V/O + MLP": "vo_ffn", "All (Muon)": "all"}


def ig_cell(src, sc, lab):
    """iGSM: 130M from the E4S analysis, the larger scales from the E4F campaigns."""
    if sc == "130m":
        return None
    if E4F.get(f"{sc}/{src}/summary", {}).get("complete"):
        v = E4F.get(f"{sc}/{src}/{IGKEY[lab]}")
        return v["g2"] if v else None
    return None


def comp_body(task):
    have = lambda src, sc: task == "igsm" and sc == "130m"
    rows = []
    for k, grp in enumerate(GROUPS):
        if k:
            rows.append(r"\midrule")
        for lab, share, key in grp:
            if task == "igsm":
                cells = []
                for src, sc in COLS:
                    if have(src, sc):
                        cells.append(f1(e4s[src]["means"][key]) if key else "--")
                    else:
                        v = ig_cell(src, sc, lab)
                        cells.append(f1(v) if v is not None else "--")
            else:
                cells = [f1(vt_cell(src, sc, lab)) if vt_cell(src, sc, lab) is not None else "--" for src, sc in COLS]
            rows.append(" & ".join([lab, share] + cells) + r" \\")
    rows.append(r"\midrule")
    if task == "igsm":
        def igsum(src, sc, field):
            if have(src, sc):
                return None                      # the 130M column has its own source below
            d = E4F.get(f"{sc}/{src}/summary", {})
            return d.get(field) if d.get("complete") else None

        def igs(src, sc, field, at130=None):
            if have(src, sc):
                return f1(at130) if at130 is not None else "--"
            v = igsum(src, sc, field)
            return f1(v) if v is not None else "--"

        qkvo = [igs(src, sc, "qk_minus_vo", e4s[src]["qk_minus_vo"]["estimate"]) for src, sc in COLS]
        slope = [igs(src, sc, "slope", e4s[src]["slope"]["estimate"]) for src, sc in COLS]
        sp = {x: [igs(src, sc, f"spread_{x}") for src, sc in COLS] for x in ("0.0625", "0.25", "0.5")}
    else:
        def spread(src, sc, labs):
            v = [vt_cell(src, sc, l) for l in labs]
            return f1(max(v) - min(v)) if all(x is not None for x in v) else "--"
        def diff(src, sc):
            a, b = vt_cell(src, sc, "Q/K"), vt_cell(src, sc, "V/O")
            return f1(a - b) if a is not None and b is not None else "--"
        def slp(src, sc):
            # slope printed only when Muon on all matrices was run (share range up to 1)
            if vt_cell(src, sc, "All (Muon)") is None:
                return "--"
            if sc == "130m":
                return f1(FU[f"components/{src}/summary"]["slope"]) if f"components/{src}/summary" in FU else "--"
            d = E4FVT.get(f"{sc}/{src}/summary", {})
            return f1(d["slope"]) if d.get("complete") else "--"
        qkvo = [diff(src, sc) for src, sc in COLS]
        slope = [slp(src, sc) for src, sc in COLS]
        sp = {"0.0625": [spread(src, sc, ["Q", "K", "V", "O"]) for src, sc in COLS],
              "0.25": [spread(src, sc, ["Attention (Q/K/V/O)", "MLP gate", "MLP up", "MLP down"]) for src, sc in COLS],
              "0.5": [spread(src, sc, ["All, even layers", "Attention + MLP down", "MLP gate + up"]) for src, sc in COLS]}
    for lab, cells in (("Spread at 0.0625", sp["0.0625"]), ("Q/K $-$ V/O (0.125)", qkvo), ("Spread at 0.25", sp["0.25"]),
                       ("Spread at 0.5", sp["0.5"]), ("Slope on share", slope)):
        rows.append(" & ".join([lab, ""] + cells) + r" \\")
    return "\n".join(rows) + "\n"


VTSPEC = {"muon_all": "all", "spectral_p0": "spectral_p0", "spectral_p05_tuned": "spectral_p05",
          "spectral_p1_tuned": "spectral_p1", "adamw": "none"}
SPEC = [("Muon", "muon_all"), ("$p=0$", "spectral_p0"), ("$p=0.5$", "spectral_p05_tuned"),
        ("$p=1$", "spectral_p1_tuned"), ("AdamW", "adamw")]


def spec_body():
    rows = []
    for task, title in (("igsm", "iGSM"), ("vt", "VarTrace")):
        if task == "vt":
            rows.append(r"\midrule")
        rows.append(r"\multicolumn{9}{@{}c@{}}{\emph{" + title + r"}} \\")
        for lab, key in SPEC:
            if task == "igsm":
                cells = [f1(mabs[f"{src}/matched_M_nll_0.001/{key}"]["estimate"]) if sc == "130m" else "--"
                         for src, sc in COLS]
            else:
                # 130M from vt_followups_numbers.json, 300M from vt300_spectral_numbers.json
                # (make_vt300_spectral.py); both apply the same matched-loss rule at Train gold
                # NLL 1e-2, so the two columns are read the same way
                def vtcell(src, sc):
                    k = f"spectral/{src}/{VTSPEC[key]}"
                    if sc == "130m" and k in FU:
                        return f1(FU[k]["matched"])
                    if sc == "300m" and k in VT300:
                        return f1(VT300[k]["matched"])
                    if sc == "520m" and k in VT520:
                        return f1(VT520[k]["matched"])
                    return "--"
                cells = [vtcell(src, sc) for src, sc in COLS]
            rows.append(" & ".join([lab] + cells) + r" \\")
    return "\n".join(rows) + "\n"


A = f"{P}/sec/11_appendix.tex" if _os.path.exists(f"{P}/sec/11_appendix.tex") else f"{P}/sec/10_appendix.tex"
s = open(A, newline="").read()
for name, body in (("igsmcomp", comp_body("igsm")), ("vtcomp", comp_body("vt")), ("vtspec", spec_body())):
    a = s.index(f"% generated:begin {name}\n") + len(f"% generated:begin {name}\n")
    b = s.index(f"% generated:end {name}\n")
    s = s[:a] + body + s[b:]
open(A, "w", newline="").write(s)
print("ok")
