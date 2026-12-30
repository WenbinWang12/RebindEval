"""The rule by which a matched cell of part J chooses its next peak rate. See FOLLOWUP_20261231_J.md.

The rule reads rates and hidden displacements only. It is kept apart from the runner so that the
report, which needs neither PyTorch nor a GPU, can recompute every rate of a search from the
displacements on record.
"""
import math

# A run is accepted when its displacement at step 682 is within this fraction of the target.
TOLERANCE = 0.01
MAX_RUNS = 5
# d log displacement / d log rate: the value assumed before two runs of a unit give one, and the range
# outside which such a value is not used.
EXPONENT, EXPONENT_RANGE = 0.9, (0.5, 1.3)
# A rate never leaves [first / SPAN, first * SPAN].
SPAN = 3.0


def within(displacement, target, tolerance=TOLERANCE):
    return abs(displacement / target - 1) <= tolerance


def exponent(a, b):
    """d log displacement / d log rate between two runs (rate, displacement), or None when it cannot be used."""
    (r0, d0), (r1, d1) = a, b
    if r0 == r1 or d0 == d1:
        return None
    e = math.log(d1 / d0) / math.log(r1 / r0)
    return e if EXPONENT_RANGE[0] <= e <= EXPONENT_RANGE[1] else None


def clamp(rate, first):
    return min(max(rate, first / SPAN), first * SPAN)


def next_rate(history, target, first, hint=None):
    """The peak rate of the next run of a matched cell, from its runs so far: [(rate, displacement), ...].

    With runs on both sides of the target, the rate is interpolated between the two nearest ones,
    linearly in the logarithms. With all runs on one side, the run whose rate lies farthest toward
    the target is moved along a power law. Its exponent is that of this run and the next one in
    rate, or ``hint``, or the registered first value.
    """
    below = [h for h in history if h[1] < target]
    above = [h for h in history if h[1] > target]
    if below and above:
        a, b = max(below, key=lambda h: (h[1], h[0])), min(above, key=lambda h: (h[1], h[0]))
        if a[0] < b[0]:
            return clamp(a[0] * (b[0] / a[0]) ** (math.log(target / a[1]) / math.log(b[1] / a[1])), first)
        # The displacement fell as the rate rose. Start again from the run nearest the target.
        ranked = sorted(history, key=lambda h: abs(math.log(h[1] / target)))
    else:
        ranked = sorted(history, key=lambda h: h[0], reverse=not above)
    e = exponent(ranked[1], ranked[0]) if len(ranked) > 1 else None
    return clamp(ranked[0][0] * (target / ranked[0][1]) ** (1 / (e or hint or EXPONENT)), first)


def start_rate(first, pilot, target):
    """The rate of the first run of a unit.

    The pilot unit starts at the registered rate. Another unit starts one step of the rule away from
    the accepted run of the pilot unit, or at the registered rate when the pilot unit has none.
    """
    if not pilot or pilot.get("accepted") is None:
        return first
    return next_rate([(pilot["rate"], pilot["displacement"])], target, first, pilot.get("exponent"))


def last_exponent(history):
    """The exponent that a finished search hands to the other units: that of its last two runs."""
    return exponent(history[-2], history[-1]) if len(history) > 1 else None


def replay(first, pilot, target, history, tolerance=TOLERANCE, max_runs=MAX_RUNS):
    """Which run of ``history`` the rule accepts, and whether every rate in it is the one the rule gives.

    Returns (accepted, follows): the 1-based index of the accepted run or None, and False when a rate
    differs from the rule or a run was made after the search had to stop.
    """
    hint = pilot.get("exponent") if pilot else None
    rate, seen = start_rate(first, pilot, target), []
    for n, (r, d) in enumerate(history, 1):
        if n > max_runs or not math.isclose(r, rate, rel_tol=1e-9):
            return None, False
        seen.append((r, d))
        if within(d, target, tolerance):
            return (n, True) if n == len(history) else (None, False)
        rate = next_rate(seen, target, first, hint)
    return None, True
