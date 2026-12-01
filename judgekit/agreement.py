"""Agreement numbers for a judge against human labels, and against another judge."""

import math
from collections import defaultdict
from itertools import combinations
from typing import Optional


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for k agreements out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def agreement(verdicts: dict[str, Optional[str]], labels: dict[str, str]) -> dict:
    """Share of items where the judge picked the human winner. No verdict counts as a miss."""
    ids = [i for i in labels if i in verdicts]
    n = len(ids)
    k = sum(verdicts[i] == labels[i] for i in ids)
    lo, hi = wilson(k, n)
    return {
        "n": n,
        "agree": k,
        "rate": k / n if n else 0.0,
        "ci95": [lo, hi],
        "no_verdict": sum(verdicts[i] is None for i in ids),
        "kappa": kappa([verdicts[i] for i in ids], [labels[i] for i in ids]),
        "picked_a": sum(verdicts[i] == "A" for i in ids) / n if n else 0.0,
    }


def kappa(a: list[Optional[str]], b: list[Optional[str]]) -> float:
    """Cohen's kappa for two raters over A/B (a missing verdict is its own category)."""
    n = len(a)
    if n == 0:
        return 0.0
    observed = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def flips(first: dict[str, Optional[str]], second: dict[str, Optional[str]]) -> dict:
    """How many verdicts change if you swap one judge for another."""
    ids = [i for i in first if i in second]
    changed = [i for i in ids if first[i] != second[i]]
    return {"n": len(ids), "changed": len(changed), "rate": len(changed) / len(ids) if ids else 0.0, "ids": changed}


def by_group(verdicts: dict[str, Optional[str]], labels: dict[str, str], groups: dict[str, str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for g in sorted(set(groups.values())):
        ids = [i for i in labels if groups[i] == g and i in verdicts]
        k = sum(verdicts[i] == labels[i] for i in ids)
        out[g] = {"n": len(ids), "agree": k, "rate": k / len(ids) if ids else 0.0}
    return out


def expert_agreement(rows: list[dict]) -> dict:
    """Two experts on the same pair: how often do they pick the same winner?

    Every pair of non-tie votes on an item counts once (the MT-Bench paper's
    "agreement between two random judges", without ties).
    """
    same = total = items = 0
    for r in rows:
        votes = r.get("human_vote_winners") or []
        if len(votes) < 2:
            continue
        items += 1
        for x, y in combinations(votes, 2):
            total += 1
            same += x == y
    return {"items": items, "vote_pairs": total, "agree": same, "rate": same / total if total else 0.0}


def win_rates(rows: list[dict], verdicts: dict[str, Optional[str]]) -> dict[str, dict]:
    """Each answering model's win rate under one judge (no verdict counts as a loss for both)."""
    wins: dict[str, int] = defaultdict(int)
    games: dict[str, int] = defaultdict(int)
    for r in rows:
        if not (r.get("model_a") and r.get("model_b")):
            continue  # your own labels may not name the answering models
        v = verdicts.get(r["id"])
        for side, model in (("A", r["model_a"]), ("B", r["model_b"])):
            games[model] += 1
            wins[model] += v == side
    return {m: {"games": games[m], "wins": wins[m], "rate": wins[m] / games[m]} for m in sorted(games)}
