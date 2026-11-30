"""The role-wise hold-out rule of DESIGN_ROLEWISE_4SCALE.json, as a standalone module.

Kept separate from both the compiler and the audit so that the two cannot share a mistake. The
audit re-derives H from this module and checks the compiled data against it; the compiler uses it
to choose assignments. If the rule itself were wrong, the audit would agree with the compiler and
neither would notice -- so this file is the one place to read carefully, and it is deliberately
short.

Representation. The surface compiler describes an assignment as `layer_permutations`, a list with
one entry per layer, each a list of indices where `perm[layer][dest] = source` means "the name that
sits at position `source` in the family's name list is written in role `dest` of this layer". A
role-name pair is therefore the triple (layer, dest, source), and an assignment is the set of its
triples.

The rule, quoting the design:

    held_out_pairs      Per family, one permutation h_l is fixed in every layer by a hash of
                        (family, layer, salt 'rolewise-v1'), without reference to any model
                        result. H = all pairs of these permutations. No training assignment
                        contains a pair of H.

    training            Assignments whose every layer permutation shares no pair with h_l.

    G2_heldout_pairs    the assignment (h_1, ..., h_L) itself.

    G2_trained_pairs    one admissible assignment that is not a training assignment and whose
                        every pair occurs in some training assignment.

"Without reference to any model result" is the part that matters for the claim: H is a function of
the family name and the salt alone, so it cannot have been chosen after seeing which pairs a model
finds hard.

Identity pairs. A permutation always maps some positions to themselves where a layer has a single
name or where the hash happens to fix a point. Such a pair (layer, j, j) is in H when h_l fixes j,
and then no training assignment may fix j in that layer either. That is what the design intends --
the pair is the unit of the contrast, identity or not -- and it is the reason five families with
two-name layers have exactly one admissible assignment: with two names, a layer has only the
identity and the swap, so fixing one as held out leaves exactly one for training.
"""
from __future__ import annotations

import hashlib
import json

SALT = "rolewise-v1"


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def held_out_permutation(family: str, layer: int, n_names: int) -> list[int]:
    """The held-out permutation h_l of one layer, from a hash of (family, layer, salt) alone.

    Deterministic, and independent of any model, any training run and any other layer. A layer with
    one name has only the identity, which is then both the held-out and the only assignment; the
    design's "families that cannot support the full contrast" covers what that implies.
    """
    if n_names <= 1:
        return list(range(n_names))
    # a hash-ordered walk over the permutations of the layer, taking the first one that is not the
    # identity where one exists, so that the held-out assignment is a real reassignment
    import itertools
    perms = [list(p) for p in itertools.permutations(range(n_names))]
    identity = list(range(n_names))
    perms.sort(key=lambda v: _digest([SALT, family, "rolewise-heldout", layer, v]))
    for p in perms:
        if p != identity:
            return p
    return identity


def held_out_assignment(family: str, layer_sizes: list[int]) -> list[list[int]]:
    """h = (h_1, ..., h_L): the assignment used by the G2_heldout_pairs panel."""
    return [held_out_permutation(family, layer, n) for layer, n in enumerate(layer_sizes)]


def pairs_of(assignment: list[list[int]]) -> set[tuple[int, int, int]]:
    """The role-name pairs of an assignment, as (layer, role, name) triples."""
    return {(layer, dest, source)
            for layer, perm in enumerate(assignment)
            for dest, source in enumerate(perm)}


def held_out_pairs(family: str, layer_sizes: list[int]) -> set[tuple[int, int, int]]:
    """H, the set of pairs that no training assignment may contain."""
    return pairs_of(held_out_assignment(family, layer_sizes))


def is_admissible_for_training(assignment: list[list[int]], H: set) -> bool:
    """True when the assignment shares no pair with H, which is what makes it trainable."""
    return not (pairs_of(assignment) & H)


def admissible_assignments(family: str, layer_sizes: list[int]) -> list[list[list[int]]]:
    """Every assignment that shares no pair with H, in hash order.

    This enumerates the full product over layers, so it is only for small families -- which is all
    of them here: the largest layer has four names. The compiler intersects this with the
    candidates the surface construction actually allows, which is a subset.
    """
    import itertools
    H = held_out_pairs(family, layer_sizes)
    per_layer = []
    for layer, n in enumerate(layer_sizes):
        ok = [list(p) for p in itertools.permutations(range(n))
              if not ({(layer, d, s) for d, s in enumerate(p)} & H)]
        per_layer.append(ok)
    out = [list(c) for c in itertools.product(*per_layer)]
    out.sort(key=lambda v: _digest([SALT, family, "rolewise-train", v]))
    return out


def summarise(family: str, layer_sizes: list[int]) -> dict:
    """What the design needs to know about one family before any data is written."""
    H = held_out_pairs(family, layer_sizes)
    adm = admissible_assignments(family, layer_sizes)
    trained_pairs = set()
    for a in adm:
        trained_pairs |= pairs_of(a)
    return {
        "family": family,
        "layer_sizes": list(layer_sizes),
        "held_out_assignment": held_out_assignment(family, layer_sizes),
        "n_held_out_pairs": len(H),
        "n_admissible_assignments": len(adm),
        # the contrast needs a test assignment that is not itself a training assignment
        "supports_full_contrast": len(adm) >= 2,
        "n_distinct_trained_pairs": len(trained_pairs),
    }
