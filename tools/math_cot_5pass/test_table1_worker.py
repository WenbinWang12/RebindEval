from pathlib import Path

import table1_worker as worker


def evaluate_search(monkeypatch, scores, failures=()):
    center = 1e-4
    grid = {"130m_adamw_adamw": {-1: center / 3, 0: center, 1: center * 3}}
    monkeypatch.setattr(worker, "completion", lambda _, j: {
        "main_order_sha256": "fixed", "score": scores[j.index]} if j.index in scores else None)
    monkeypatch.setattr(worker, "tune_score", lambda _, j, r: r["score"])
    monkeypatch.setattr(worker, "failed", lambda _, j: j.index in failures)
    return worker.search(Path("unused"), grid, "130m", "adamw", "adamw")


def test_expand_only_winning_edge_and_stop_at_interior(monkeypatch):
    entry, pending = evaluate_search(monkeypatch, {-1: 4, 0: 3, 1: 2})
    assert entry["status"] == "calibrating"
    assert [(j.index, j.lr) for j in pending] == [(2, 9 * 1e-4)]
    entry, pending = evaluate_search(monkeypatch, {-1: 4, 0: 3, 1: 2, 2: 2})
    assert not pending
    assert (entry["status"], entry["best_index"]) == ("locked", 1)


def test_low_lr_tie_and_unresolved_boundary(monkeypatch):
    _, pending = evaluate_search(monkeypatch, {-1: 1, 0: 1, 1: 2})
    assert [j.index for j in pending] == [-2]
    entry, pending = evaluate_search(monkeypatch, {i: i + 6 for i in range(-5, 2)})
    assert not pending
    assert (entry["status"], entry["best_index"]) == ("unresolved", -5)
    entry, pending = evaluate_search(monkeypatch, {-1: 1, 0: 1}, {1})
    assert not pending
    assert entry["status"] == "unresolved"
