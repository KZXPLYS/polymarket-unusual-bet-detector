"""Pure scoring: no network, no clock, no storage.

A bet is described by five features. Each feature is either a number or None,
where None means "could not be checked". A check that could not be run earns
no points AND is removed from the denominator, so missing data never turns
into a zero or a full score.
"""

from __future__ import annotations

OUTSIDE_TOP = 10**6  # holder_rank value meaning "looked up, not among listed holders"

CHECKS = [
    # (key, feature name, label, unit)
    ("new_wallet", "wallet_age_days", "New wallet", "days from wallet's first activity to this bet"),
    ("thin_history", "markets_traded", "Thin history", "markets traded up to this bet"),
    ("concentration", "concentration", "All-in on one market", "share of recent buy dollars in this market"),
    ("longshot", "avg_price", "Long-shot price", "average entry price"),
    ("top_holder", "holder_rank", "Top holder", "rank among holders of this outcome"),
]


def band_points(value: float, spec: dict) -> int:
    for limit, points in spec["bands"]:
        if spec["kind"] == "max" and value <= limit:
            return points
        if spec["kind"] == "min" and value >= limit:
            return points
    return 0


def score_bet(features: dict, bands: dict, flag_threshold: float = 60.0,
              min_available_points: int = 60) -> dict:
    """Score one bet. `features` maps feature name -> number or None."""
    checks = []
    points = 0
    available = 0
    for key, feat, label, unit in CHECKS:
        spec = bands[key]
        value = features.get(feat)
        if value is None:
            checks.append({"key": key, "label": label, "unit": unit, "value": None,
                           "points": 0, "max_points": spec["max_points"], "available": False})
            continue
        got = band_points(value, spec)
        points += got
        available += spec["max_points"]
        checks.append({"key": key, "label": label, "unit": unit, "value": value,
                       "points": got, "max_points": spec["max_points"], "available": True})
    score = round(100.0 * points / available, 1) if available else 0.0
    enough = available >= min_available_points
    return {
        "points": points,
        "max_available": available,
        "score": score,
        "enough_evidence": enough,
        "flagged": bool(enough and score >= flag_threshold),
        "checks": checks,
    }


def upper_bound_score(known: dict, checkable: set, bands: dict) -> float:
    """Best normalized score still reachable.

    `known` holds the features already measured. `checkable` names the features
    that will be measurable for this bet; any of those not yet in `known` is
    assumed to earn full points. Used to skip expensive lookups for bets that
    cannot reach the flag threshold whatever the remaining checks say.
    """
    points = 0
    available = 0
    for key, feat, _label, _unit in CHECKS:
        if feat not in checkable:
            continue
        spec = bands[key]
        available += spec["max_points"]
        value = known.get(feat)
        points += spec["max_points"] if value is None else band_points(value, spec)
    return round(100.0 * points / available, 1) if available else 0.0
