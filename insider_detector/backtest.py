"""Validation: once markets settle, did flagged bets do better than the rest?

A raw win rate is the wrong yardstick, because flagged bets lean towards
long-shot prices and long shots mostly lose. The fair comparison is against
the price paid: a bet bought at 0.20 "should" win 20% of the time. So the
headline number is the mean of (settlement value - entry price) per share,
called excess here. In a well-priced market it is about zero.

Bets on the same event settle together (one game has a winner market, a
spread and a total; one election has a market per candidate), so they are not
independent. Confidence intervals therefore resample whole events (cluster
bootstrap), and the report shows how much the flagged result depends on its
single most influential event.

"Informed share" turns the excess into a rough head count: the share of bets
in a group that would have to be sure winners, with the remainder winning at
exactly the rate their price implies, to produce the observed excess. It says
nothing about why a bet was well informed.
"""

from __future__ import annotations

import random
import re
import time

from .api import DataApi
from .config import Config
from .engine import CHECKS
from .store import Store

CAVEATS = [
    "Hold-to-settlement view: a wallet that sold before settlement is still scored on the final result.",
    "Only settled markets are counted, which favours short-lived markets (sports, daily events).",
    "Fees and slippage are ignored.",
    "Holder rank is not available for backfilled bets, so their scores use the other four checks.",
    "One event can carry a small group: read the 'without its most influential event' line before trusting a result.",
    "Many subgroups are compared here; a few intervals will exclude zero by chance alone.",
    "Informed does not mean insider: skill, public research and luck all produce the same numbers.",
]

SPORTS = re.compile(r"^[a-z0-9]+-[a-z0-9]+-[a-z0-9]+-\d{4}-\d{2}-\d{2}(-|$)")
CRYPTO = re.compile(r"bitcoin|btc|ethereum|solana|xrp|bnb|dogecoin|hyperliquid|(^|-)eth(-|$)|(^|-)sol(-|$)")
CATEGORIES = [("sports", "Sports and esports games"), ("crypto", "Crypto price markets"),
              ("other", "Everything else (politics, business, culture)")]


def category(slug: str | None) -> str:
    """Rough market type from the slug: game slugs look like nba-phi-atl-2026-12-04."""
    slug = (slug or "").lower()
    if SPORTS.search(slug):
        return "sports"
    if CRYPTO.search(slug):
        return "crypto"
    return "other"


def update_resolutions(api: DataApi, store: Store, now=time.time) -> dict:
    tokens = store.unresolved_tokens()
    stamp = int(now())
    newly = 0
    rows = api.tokens(tokens)          # all network first, then one short write
    for row in rows:
        final = row.get("final_price") if row.get("resolved") else None
        store.set_resolution(row["token_id"], final, stamp)
        if final is not None:
            newly += 1
    store.commit()
    return {"checked": len(tokens), "newly_resolved": newly}


def excess(bet: dict) -> float:
    return float(bet["final_price"]) - float(bet["avg_price"])


def event_key(bet: dict) -> str:
    return bet.get("event_slug") or bet["condition_id"]


def _clusters(bets: list[dict]) -> dict[str, list]:
    """Per event: [sum of excess, sum of entry price, number of bets]."""
    table: dict[str, list] = {}
    for b in bets:
        row = table.setdefault(event_key(b), [0.0, 0.0, 0])
        row[0] += excess(b)
        row[1] += float(b["avg_price"])
        row[2] += 1
    return table


def _cluster_table(bets: list[dict]) -> list[tuple[float, float, int]]:
    return [tuple(r) for r in _clusters(bets).values()]


def leave_one_out(bets: list[dict]) -> dict | None:
    """Mean excess after dropping the one event that props the result up most."""
    table = _clusters(bets)
    if len(table) < 2:
        return None
    total = sum(r[0] for r in table.values())
    n = len(bets)
    key, row = min(table.items(), key=lambda kv: (total - kv[1][0]) / (n - kv[1][2]))
    return {"event": key, "bets_dropped": row[2], "mean_excess_without": (total - row[0]) / (n - row[2])}


def _sample_count(k: int, wanted: int) -> int:
    # Large groups have tight intervals anyway; cap the work so reports stay quick.
    return max(300, min(wanted, 3_000_000 // max(k, 1)))


def _boot(table: list[tuple], samples: int, rng: random.Random) -> list[tuple[float, float]]:
    """Resample markets with replacement; return (mean excess, mean price) per resample."""
    k = len(table)
    exc = [t[0] for t in table]
    prc = [t[1] for t in table]
    cnt = [t[2] for t in table]
    index = range(k)
    out = []
    for _ in range(samples):
        picks = rng.choices(index, k=k)
        n = sum(map(cnt.__getitem__, picks))
        out.append((sum(map(exc.__getitem__, picks)) / n, sum(map(prc.__getitem__, picks)) / n))
    return out


def _interval(values: list[float], level: float = 0.95) -> list[float]:
    s = sorted(values)
    lo = s[int((1 - level) / 2 * (len(s) - 1))]
    hi = s[int((1 + level) / 2 * (len(s) - 1))]
    return [lo, hi]


def _share(mean_excess: float, mean_price: float) -> float | None:
    return mean_excess / (1.0 - mean_price) if mean_price < 1.0 else None


def group_stats(bets: list[dict], samples: int = 2000, seed: int = 0) -> dict:
    """Summary of settled bets in one group."""
    n = len(bets)
    if n == 0:
        return {"n": 0, "markets": 0, "events": 0}
    cost = sum(b["usd"] for b in bets)
    payout = sum(b["usd"] / b["avg_price"] * b["final_price"] for b in bets)
    table = _cluster_table(bets)
    mean_excess = sum(t[0] for t in table) / n
    mean_price = sum(t[1] for t in table) / n
    stats = {
        "n": n,
        "markets": len({b["condition_id"] for b in bets}),
        "events": len(table),
        "win_rate": sum(1 for b in bets if b["final_price"] >= 0.999) / n,
        "mean_entry_price": mean_price,
        "mean_excess": mean_excess,
        "mean_excess_ci95": None,
        "informed_share": _share(mean_excess, mean_price),
        "informed_share_ci95": None,
        "usd_staked": cost,
        "usd_pnl": payout - cost,
        "roi": (payout - cost) / cost if cost else None,
    }
    if len(table) >= 2:
        boots = _boot(table, _sample_count(len(table), samples), random.Random(seed))
        stats["mean_excess_ci95"] = _interval([e for e, _ in boots])
        shares = [_share(e, p) for e, p in boots]
        if all(s is not None for s in shares):
            stats["informed_share_ci95"] = _interval(shares)
    return stats


def difference(a_bets: list[dict], b_bets: list[dict], samples: int = 2000, seed: int = 0) -> dict | None:
    """Group A minus group B, in mean excess, with a cluster-bootstrap interval."""
    a, b = _cluster_table(a_bets), _cluster_table(b_bets)
    if len(a) < 2 or len(b) < 2:
        return None
    rng = random.Random(seed + 1)
    count = min(_sample_count(len(a), samples), _sample_count(len(b), samples))
    diffs = [x[0] - y[0] for x, y in zip(_boot(a, count, rng), _boot(b, count, rng))]
    ci = _interval(diffs)
    point = sum(t[0] for t in a) / len(a_bets) - sum(t[0] for t in b) / len(b_bets)
    return {"mean_excess_diff": point, "ci95": ci, "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0)}


BUCKETS = [("80-100", 80, 101), ("60-79", 60, 80), ("40-59", 40, 60), ("0-39", 0, 40)]


def _versus(flagged: list[dict], rest: list[dict], kw: dict) -> dict:
    return {"flagged": group_stats(flagged, **kw), "not_flagged": group_stats(rest, **kw),
            "difference": difference(flagged, rest, **kw), "flagged_leave_one_out": leave_one_out(flagged)}


def build_report(store: Store, cfg: Config, now=time.time) -> dict:
    counts = store.counts()
    settled = store.bets(resolved=True)
    kw = {"samples": cfg.bootstrap_samples, "seed": cfg.bootstrap_seed}
    is_flagged = lambda b: b["flagged"]
    not_flagged = lambda b: not b["flagged"]

    scored = [b for b in settled if b["status"] == "scored"]
    buckets = [{"bucket": name, **group_stats([b for b in scored if lo <= b["score"] < hi], **kw)}
               for name, lo, hi in BUCKETS]
    buckets.append({"bucket": "screened out", **group_stats([b for b in settled if b["status"] == "screened"], **kw)})

    by_category = []
    for key, label in CATEGORIES:
        subset = [b for b in settled if category(b["slug"]) == key]
        by_category.append({"category": key, "label": label,
                            **_versus(list(filter(is_flagged, subset)), list(filter(not_flagged, subset)), kw)})

    # Which checks carry information? Among fully scored bets where a check could be run:
    # bets that earned points on it versus bets that earned none.
    by_check = []
    for key, _feat, label, _unit in CHECKS:
        earned, none = [], []
        for b in scored:
            c = next(c for c in b["checks"] if c["key"] == key)
            if c["available"]:
                (earned if c["points"] > 0 else none).append(b)
        by_check.append({"key": key, "label": label, "earned": group_stats(earned, **kw),
                         "none": group_stats(none, **kw), "difference": difference(earned, none, **kw)})

    first_ts, last_ts = store.db.execute("SELECT MIN(last_ts), MAX(last_ts) FROM bets").fetchone()
    return {
        "generated_at": int(now()),
        "counts": counts,
        "window": {"first_bet_ts": first_ts, "last_bet_ts": last_ts} if first_ts else None,
        "settled_bets": len(settled),
        **_versus(list(filter(is_flagged, settled)), list(filter(not_flagged, settled)), kw),
        "by_category": by_category,
        "by_score": buckets,
        "by_check": by_check,
        "flag_threshold": cfg.flag_threshold,
        "caveats": CAVEATS,
    }


def _pct(x, signed=False):
    if x is None:
        return "n/a"
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def _cents(x):
    return "n/a" if x is None else f"{x * 100:+.1f}c"


def _row(name: str, g: dict) -> str:
    if not g.get("n"):
        return f"{name:<26}{0:>7}"
    ci = g.get("mean_excess_ci95")
    ci_s = f"[{_cents(ci[0])}, {_cents(ci[1])}]" if ci else "n/a"
    sci = g.get("informed_share_ci95")
    share = _pct(g.get("informed_share"), True) + (f" [{_pct(sci[0], True)}, {_pct(sci[1], True)}]" if sci else "")
    return (f"{name:<26}{g['n']:>7}{g['events']:>9}{_pct(g['win_rate']):>10}{g['mean_entry_price']:>11.3f}"
            f"{_cents(g['mean_excess']):>10}{ci_s:>20}{_pct(g['roi'], True):>9}   {share}")


def _diff_line(label: str, d: dict | None) -> str:
    if not d:
        return f"{label}: not enough settled markets in both groups yet"
    verdict = "excludes zero" if d["ci_excludes_zero"] else "includes zero: no detectable difference"
    return (f"{label}: {_cents(d['mean_excess_diff'])} per share, "
            f"95% CI [{_cents(d['ci95'][0])}, {_cents(d['ci95'][1])}] ({verdict})")


def _loo_line(loo: dict | None) -> str:
    if not loo:
        return "flagged without its most influential event: n/a"
    return (f"flagged without its most influential event ({loo['event']}, {loo['bets_dropped']} bets): "
            f"{_cents(loo['mean_excess_without'])} per share")


def format_report(rep: dict) -> str:
    c = rep["counts"]
    head = (f"{'group':<26}{'bets':>7}{'events':>9}{'win rate':>10}{'avg price':>11}{'excess':>10}"
            f"{'95% CI':>20}{'ROI':>9}   informed share [95% CI]")
    lines = [
        f"Bets checked: {c['bets']} ({c['scored']} fully scored, {c['screened']} screened out early) "
        f"across {c['markets']} markets and {c['wallets']} wallets",
    ]
    if rep.get("window"):
        fmt = lambda ts: time.strftime("%Y-%m-%d", time.gmtime(ts))
        lines.append(f"Bets from {fmt(rep['window']['first_bet_ts'])} to {fmt(rep['window']['last_bet_ts'])} (UTC)")
    lines += [f"Flagged: {c['flagged']}   Settled so far: {rep['settled_bets']}", "",
              "ALL MARKETS", head, _row("flagged", rep["flagged"]), _row("not flagged", rep["not_flagged"]),
              _diff_line("flagged minus not flagged", rep["difference"]),
              _loo_line(rep["flagged_leave_one_out"]), ""]
    for cat in rep["by_category"]:
        lines += [cat["label"].upper(), _row("flagged", cat["flagged"]), _row("not flagged", cat["not_flagged"]),
                  _diff_line("flagged minus not flagged", cat["difference"]),
                  _loo_line(cat["flagged_leave_one_out"]), ""]
    lines.append("BY SCORE")
    for b in rep["by_score"]:
        lines.append(_row(f"score {b['bucket']}" if b["bucket"][0].isdigit() else b["bucket"], b))
    lines += ["", "BY CHECK (fully scored bets: earned points on the check vs earned none)"]
    for ch in rep["by_check"]:
        lines += [_row(f"{ch['label']}: points", ch["earned"]), _row(f"{ch['label']}: none", ch["none"]),
                  "  " + _diff_line("points minus none", ch["difference"])]
    lines.append("")
    lines.extend(f"- {x}" for x in rep["caveats"])
    return "\n".join(lines)
