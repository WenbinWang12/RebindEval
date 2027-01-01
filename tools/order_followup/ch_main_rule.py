"""The rule by which a matched cell of part K chooses its next peak rate. See FOLLOWUP_20270101_K.md.

It is the rule of part J (ch_equal_rule.py) with three registered changes: a tolerance of 2%, up to six
runs, and one more step when the rule gives a rate that was already run. In part J such a search ended
there. It happens when a run interpolated between two runs falls outside their displacements, because
displacement scatters from run to run.

The rule reads rates and hidden displacements only. It needs neither PyTorch nor a GPU, so the report
can recompute every rate of a search from the displacements on record.
"""
import math

from .ch_equal_rule import EXPONENT, EXPONENT_RANGE, SPAN, clamp, last_exponent, next_rate as interpolate

# A run is accepted when its displacement at step 682 is within this fraction of the target.
TOLERANCE = 0.02
MAX_RUNS = 6


def within(displacement, target, tolerance=TOLERANCE):
    return abs(displacement / target - 1) <= tolerance


def repeated(rate, history):
    return any(math.isclose(rate, r, rel_tol=1e-9) for r, _ in history)


def next_rate(history, target, first, hint=None):
    """The peak rate of the next run of a matched cell from its runs so far, or None when the search ends.

    The rate of part J, unless it was already run. Then the last run is moved toward the target along
    a power law, with ``hint`` or the registered first value as its exponent.
    """
    rate = interpolate(history, target, first, hint)
    if repeated(rate, history):
        r, d = history[-1]
        rate = clamp(r * (target / d) ** (1 / (hint or EXPONENT)), first)
    return None if repeated(rate, history) else rate


def start_rate(first, pilot, target):
    """The rate of the first run of a unit: the registered one, or one step away from the accepted run of the pilot."""
    if not pilot or pilot.get("accepted") is None:
        return first
    return interpolate([(pilot["rate"], pilot["displacement"])], target, first, pilot.get("exponent"))


def replay(first, pilot, target, history, tolerance=TOLERANCE, max_runs=MAX_RUNS):
    """Which run of ``history`` the rule accepts, and whether the history is the one the rule gives.

    Returns (accepted, follows). ``follows`` is False when a rate differs from the rule, when a run was
    made after the search had to stop, or when the search stopped although the rule gives another run.
    """
    hint = pilot.get("exponent") if pilot else None
    rate, seen = start_rate(first, pilot, target), []
    for n, (r, d) in enumerate(history, 1):
        if n > max_runs or rate is None or not math.isclose(r, rate, rel_tol=1e-9):
            return None, False
        seen.append((r, d))
        if within(d, target, tolerance):
            return (n, True) if n == len(history) else (None, False)
        rate = next_rate(seen, target, first, hint)
    return None, len(history) == max_runs or rate is None


__all__ = ["EXPONENT", "EXPONENT_RANGE", "MAX_RUNS", "SPAN", "TOLERANCE", "last_exponent", "next_rate", "replay",
           "start_rate", "within"]
