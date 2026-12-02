"""Calibrate the harder coverage variant WITHOUT looking at the optimizer gap.

The hazard this script exists to remove: if the difficulty knob is chosen by looking at
Muon - AdamW, the variant is selected on the outcome it is meant to measure, and a reviewer is
right to say the effect was tuned into existence.

So this tool is deliberately crippled. It reports exactly ONE reading, named by the required
--read flag:

    --read adamw   the AdamW-source / AdamW-optimizer Rebind accuracy
    --read mean    the mean Rebind accuracy over both optimizers

and it REFUSES to compute, print or return anything else per-optimizer. There is no flag to turn
this off. If you want the gap, run the real analysis after the parameters are registered.

ONE reading, not two. An earlier version of this script printed the AdamW column and the mean
column side by side, which defeats its own purpose by arithmetic: given the mean m over two
optimizers and the AdamW value a, Muon is 2m - a and the gap is 2(m - a). Showing both is showing
the gap. So the reading must be chosen, and naming it in the registration is the point of the flag
being required rather than defaulted.

Accept a setting when the chosen reading lands in [LO, HI] = [30, 70] percent.

Usage: python -I pilot_calibrate.py --read mean <pilot report dir> [<pilot report dir> ...]
"""
import argparse
import json
from pathlib import Path

LO, HI = 30.0, 70.0
BAND = "[%.0f, %.0f]" % (LO, HI)


def rebind_rates(report):
    """-> {optimizer: accuracy} for the G2 panel at the final step. Internal use only."""
    camp = json.loads((report / "CAMPAIGN.json").read_text())
    cell_of = {c["id"]: c for c in camp["cells"]}
    acc = {}
    for d in sorted((report / "evaluations").iterdir()):
        hits = sorted(d.glob("step*/COMPLETE.json"))
        if not hits:
            continue
        cell = cell_of.get(d.name)
        if cell is None:
            continue
        summ = json.loads(hits[-1].read_text())["summaries"].get("G2", {})
        fam = summ.get("family") or {}
        k = sum(v["official"] * v["n"] for v in fam.values())
        n = sum(v["n"] for v in fam.values())
        if n:
            acc.setdefault(cell["optimizer"], []).append(100.0 * k / n)
    return {o: sum(v) / len(v) for o, v in acc.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+", help="pilot report directories")
    ap.add_argument("--read", required=True, choices=("mean", "adamw"),
                    help="the ONE blind reading to report. Never both; see the module docstring.")
    args = ap.parse_args()

    label = "mean over both optimizers" if args.read == "mean" else "AdamW only"
    print("Calibration statistic: Rebind accuracy, %s. Target band %s percent." % (label, BAND))
    print("No other per-optimizer number is computed by this tool, by design.")
    print()
    print("%-42s %12s  %s" % ("pilot setting", "rebind%", "verdict"))
    print("-" * 72)
    any_ok = False
    verdicts = []
    for arg in args.reports:
        report = Path(arg)
        try:
            rates = rebind_rates(report)
        except Exception as e:                                      # noqa: BLE001
            print("%-42s %12s  unreadable: %s" % (report.name, "-", e))
            verdicts.append("unreadable")
            continue
        if not rates:
            print("%-42s %12s  no completed evaluations" % (report.name, "-"))
            verdicts.append("unreadable")
            continue
        if args.read == "adamw":
            value = rates.get("adamw")
            if value is None:
                print("%-42s %12s  no AdamW cell" % (report.name, "-"))
                verdicts.append("unreadable")
                continue
        else:
            if len(rates) != 2:
                print("%-42s %12s  need both optimizers for the mean to be blind"
                      % (report.name, "-"))
                verdicts.append("unreadable")
                continue
            value = sum(rates.values()) / len(rates)
        ok = LO <= value <= HI
        any_ok |= ok
        verdicts.append("accept" if ok else ("too_easy" if value > HI else "too_hard"))
        print("%-42s %12.1f  %s"
              % (report.name, value, "ACCEPT" if ok else ("too easy" if value > HI else "too hard")))
    # One machine-readable verdict, for callers that gate on it (run_vt3h_full.sh). Printed before
    # the human advice so that advice -- which necessarily contains the phrases "too easy" and
    # "too hard" -- can never be mistaken for the verdict by a caller grepping the output.
    if "accept" in verdicts:
        gate = "accept"
    elif not verdicts or all(v == "unreadable" for v in verdicts):
        gate = "unreadable"
    elif "too_easy" in verdicts and "too_hard" in verdicts:
        gate = "split"
    else:
        gate = "too_easy" if "too_easy" in verdicts else "too_hard"
    print()
    print("GATE: %s" % gate)

    print()
    if any_ok:
        print("Register the accepted setting (design file + dated amendment) BEFORE compiling or")
        print("running the full variant. Do not re-open the knob after seeing any optimizer gap.")
    else:
        print("No setting landed in %s. Adjust the knob and run another pilot." % BAND)
        print("The registered knob is vt3h_generate.py --family-offset K, which shifts the family")
        print("index set and so the query depth (depth = 2 + family // 4):")
        print("  K = 16  depth 6-9   the registered harder setting")
        print("  K = 32  depth 10-13 if 16 is still too easy")
        print("  K = 8   depth 4-7   if 16 is too hard")
        print("A smaller pool of distinct minor maps was tried first and rejected: vt3_audit.py")
        print("requires 256 distinct minor maps per family, and shrinking the pool also makes")
        print("Rebind partly an unseen-name test. See DESIGN_VT3H_20261203.json.")


if __name__ == "__main__":
    main()
