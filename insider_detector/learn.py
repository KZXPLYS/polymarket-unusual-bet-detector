"""Re-fit the signal weights on earlier bets, then test them on later ones.

The hand-set point bands in engine.py came from someone's intuition. This
module asks the data instead. It models a bet's chance of winning as

    logit P(win) = logit(price paid) + intercept + weights . features

so the market's own price is the starting point and the features can only
explain winning more (or less) often than the price implies. Weights are fit
on the earlier part of the sample and judged only on the later part, on events
the fit never saw.

Only fully scored bets are used, because the bets screened out early never had
their history looked up.
"""

from __future__ import annotations

import math
import time

from .backtest import _diff_line, _row, difference, event_key, group_stats
from .config import Config
from .store import Store

FEATURES = [
    ("age_le_3d", "wallet at most 3 days old"),
    ("age_le_30d", "wallet at most 30 days old"),
    ("markets_le_2", "at most 2 markets traded"),
    ("markets_le_15", "at most 15 markets traded"),
    ("concentration", "share of recent buy dollars in this market (0 to 1)"),
    ("price_le_30c", "entry price at most 30c"),
    ("log_size", "bet size, log10 of dollars over 2,000"),
]


def features(bet: dict) -> list[float] | None:
    """Feature vector for one bet, or None when a needed check was unavailable."""
    checks = {c["key"]: c for c in bet["checks"]}
    need = [checks.get(k) for k in ("new_wallet", "thin_history", "concentration")]
    if any(c is None or not c["available"] for c in need):
        return None
    age, markets, conc = (c["value"] for c in need)
    return [
        1.0 if age <= 3 else 0.0,
        1.0 if age <= 30 else 0.0,
        1.0 if markets <= 2 else 0.0,
        1.0 if markets <= 15 else 0.0,
        float(conc),
        1.0 if bet["avg_price"] <= 0.30 else 0.0,
        math.log10(max(bet["usd"], 1.0) / 2000.0),
    ]


def _logit(p: float) -> float:
    p = min(max(p, 0.01), 0.99)
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular system")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            if f:
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def fit(rows: list[list[float]], offsets: list[float], labels: list[float], ridge: float = 1.0,
        max_iter: int = 50) -> list[float]:
    """Logistic regression with a fixed offset, by Newton's method.

    Returns [intercept, w1, ...]. The ridge penalty applies to the weights, not the intercept.
    """
    k = len(rows[0]) + 1
    beta = [0.0] * k
    xs = [[1.0] + r for r in rows]
    for _ in range(max_iter):
        grad = [0.0] * k
        hess = [[0.0] * k for _ in range(k)]
        for x, off, y in zip(xs, offsets, labels):
            mu = _sigmoid(off + sum(b * v for b, v in zip(beta, x)))
            w = mu * (1.0 - mu)
            d = y - mu
            for i in range(k):
                if x[i]:
                    grad[i] += d * x[i]
                    wi = w * x[i]
                    for j in range(i, k):
                        if x[j]:
                            hess[i][j] += wi * x[j]
        for i in range(k):
            for j in range(i):
                hess[i][j] = hess[j][i]
        for i in range(1, k):
            grad[i] -= ridge * beta[i]
            hess[i][i] += ridge
        hess[0][0] += 1e-9
        step = solve(hess, grad)
        beta = [b + s for b, s in zip(beta, step)]
        if max(abs(s) for s in step) < 1e-8:
            break
    return beta


def uplift(beta: list[float], x: list[float]) -> float:
    """Log-odds the model adds on top of the market price."""
    return beta[0] + sum(b * v for b, v in zip(beta[1:], x))


def expected_excess(beta: list[float], x: list[float], price: float) -> float:
    return _sigmoid(_logit(price) + uplift(beta, x)) - min(max(price, 0.01), 0.99)


def split_by_time(bets: list[dict], train_frac: float) -> tuple[list[dict], list[dict], int]:
    """Earlier bets train, later bets test; events seen in training are kept out of the test."""
    ordered = sorted(bets, key=lambda b: b["last_ts"])
    cut = int(len(ordered) * train_frac)
    cutoff = ordered[cut]["last_ts"] if 0 < cut < len(ordered) else (ordered[-1]["last_ts"] + 1 if ordered else 0)
    train = [b for b in ordered if b["last_ts"] < cutoff]
    seen = {event_key(b) for b in train}
    test = [b for b in ordered if b["last_ts"] >= cutoff and event_key(b) not in seen]
    return train, test, cutoff


def build_learn(store: Store, cfg: Config, train_frac: float = 0.6, ridge: float = 1.0, now=time.time) -> dict:
    usable = []
    for bet in store.bets(resolved=True):
        if bet["status"] != "scored":
            continue
        x = features(bet)
        if x is not None:
            usable.append({**bet, "x": x})
    train, test, cutoff = split_by_time(usable, train_frac)
    if len(train) < 50 or len(test) < 20:
        return {"enough_data": False, "usable_bets": len(usable), "train": len(train), "test": len(test)}

    beta = fit([b["x"] for b in train], [_logit(b["avg_price"]) for b in train],
               [float(b["final_price"]) for b in train], ridge)
    for b in test:
        b["model_excess"] = expected_excess(beta, b["x"], b["avg_price"])

    kw = {"samples": cfg.bootstrap_samples, "seed": cfg.bootstrap_seed}
    rule = [b for b in test if b["flagged"]]
    budget = len(rule)                                   # same number of flags for a fair comparison
    ranked = sorted(test, key=lambda b: -b["model_excess"])
    learned = ranked[:budget]
    learned_ids = {b["bet_id"] for b in learned}
    fifths = []
    size = max(1, len(ranked) // 5)
    for i in range(5):
        chunk = ranked[i * size:(i + 1) * size] if i < 4 else ranked[4 * size:]
        fifths.append({"rank": f"{'top' if i == 0 else 'next' if i < 4 else 'bottom'} fifth", **group_stats(chunk, **kw)})

    report = {
        "enough_data": True, "generated_at": int(now()), "train_frac": train_frac, "ridge": ridge,
        "cutoff_ts": cutoff, "usable_bets": len(usable), "train_bets": len(train), "test_bets": len(test),
        "train_events": len({event_key(b) for b in train}), "test_events": len({event_key(b) for b in test}),
        "intercept": beta[0],
        "weights": [{"key": key, "label": label, "log_odds": w, "odds_multiplier": math.exp(w)}
                    for (key, label), w in zip(FEATURES, beta[1:])],
        "test": {
            "flag_budget": budget,
            "all": group_stats(test, **kw),
            "rule_flagged": group_stats(rule, **kw),
            "rule_vs_rest": difference(rule, [b for b in test if not b["flagged"]], **kw),
            "learned_flagged": group_stats(learned, **kw),
            "learned_vs_rest": difference(learned, [b for b in test if b["bet_id"] not in learned_ids], **kw),
            "overlap": sum(1 for b in rule if b["bet_id"] in learned_ids),
            "by_model_rank": fifths,
        },
    }
    store.set_meta("learn", report)
    return report


def format_learn(rep: dict) -> str:
    if not rep.get("enough_data"):
        return (f"Not enough data to fit: {rep['usable_bets']} usable bets "
                f"({rep['train']} train, {rep['test']} test).")
    day = lambda ts: time.strftime("%Y-%m-%d %H:%M", time.gmtime(ts))
    t = rep["test"]
    head = (f"{'group':<26}{'bets':>7}{'events':>9}{'win rate':>10}{'avg price':>11}{'excess':>10}"
            f"{'95% CI':>20}{'ROI':>9}   informed share [95% CI]")
    lines = [
        f"Fully scored, settled bets: {rep['usable_bets']}. Train: {rep['train_bets']} bets in "
        f"{rep['train_events']} events before {day(rep['cutoff_ts'])} UTC. "
        f"Test: {rep['test_bets']} bets in {rep['test_events']} later events the fit never saw.",
        "",
        "LEARNED WEIGHTS (effect on the odds of winning, beyond what the price already implies)",
        f"  {'baseline for a fully scored bet':<58} x{math.exp(rep['intercept']):.2f}",
    ]
    for w in rep["weights"]:
        lines.append(f"  {w['label']:<58} x{w['odds_multiplier']:.2f}")
    lines += ["", "OUT-OF-SAMPLE TEST", head, _row("all test bets", t["all"]),
              _row("original rule: flagged", t["rule_flagged"]),
              "  " + _diff_line("flagged minus rest", t["rule_vs_rest"]),
              _row(f"learned: top {t['flag_budget']}", t["learned_flagged"]),
              "  " + _diff_line("top minus rest", t["learned_vs_rest"]),
              f"  {t['overlap']} bets are picked by both", "", "TEST BETS BY MODEL RANK"]
    lines += [_row(f["rank"], f) for f in t["by_model_rank"]]
    return "\n".join(lines)
