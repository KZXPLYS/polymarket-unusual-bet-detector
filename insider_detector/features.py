"""Turn raw API rows into the five features the engine scores. Pure functions.

Everything is computed "as of" the bet: only trades at or before the bet's
last fill are used, so scoring an old bet today gives the same answer it
would have given at the time (no look-ahead).
"""

from __future__ import annotations

from .engine import OUTSIDE_TOP

DAY = 86400


def fill_usd(row: dict) -> float:
    return float(row["size"]) * float(row["price"])


def fill_key(row: dict) -> str:
    return "|".join(str(x) for x in (
        row.get("transaction_hash", ""), str(row["proxy_wallet"]).lower(), row["token_id"],
        row["timestamp"], row["size"], row["price"]))


def summarize_fills(fills: list[dict]) -> dict | None:
    """Collapse several fills by one wallet on one outcome into one bet.

    The average price is value-weighted: total dollars over total shares.
    """
    if not fills:
        return None
    usd = sum(fill_usd(f) for f in fills)
    shares = sum(float(f["size"]) for f in fills)
    if shares <= 0:
        return None
    stamps = [int(f["timestamp"]) for f in fills]
    return {"usd": usd, "shares": shares, "avg_price": usd / shares,
            "first_ts": min(stamps), "last_ts": max(stamps), "n_fills": len(fills)}


def bet_fills_from_history(history: list[dict], token_id: str, eval_ts: int) -> list[dict]:
    return [r for r in history
            if r.get("side") == "BUY" and r.get("token_id") == token_id and int(r["timestamp"]) <= eval_ts]


def wallet_features(*, condition_id: str, bet_first_ts: int, eval_ts: int, join_date: int | None,
                    history: list[dict] | None, truncated: bool, current_markets: int | None,
                    lookback_days: int = 30) -> dict:
    """Wallet age, markets traded and concentration as of `eval_ts`.

    `history` is the wallet's fills (None when the lookup failed). `truncated`
    means the wallet has more fills than were fetched, so the oldest are missing.
    """
    notes = []
    rows = [r for r in (history or []) if int(r["timestamp"]) <= eval_ts]

    # Wallet age: first sign of life -> first buy on this outcome.
    first_seen = []
    if join_date:
        first_seen.append(int(join_date))
    if history is not None and rows and not truncated:
        first_seen.append(min(int(r["timestamp"]) for r in rows))
    if first_seen:
        age_days = max(0.0, (bet_first_ts - min(first_seen)) / DAY)
    else:
        age_days = None
        notes.append("wallet age unavailable: no join date and history incomplete")

    # Markets traded up to the bet (this market included).
    if history is None:
        markets = None
        concentration = None
        notes.append("wallet history lookup failed")
    else:
        seen = {r["condition_id"] for r in rows}
        seen.add(condition_id)
        markets = len(seen)
        if truncated:
            if current_markets:
                markets = max(markets, int(current_markets))
            notes.append("history longer than fetched; markets count uses the wallet's current total")

        # Concentration: share of recent buy dollars that went into this market.
        window_start = eval_ts - lookback_days * DAY
        buys = [r for r in rows if r.get("side") == "BUY" and int(r["timestamp"]) >= window_start]
        total = sum(fill_usd(r) for r in buys)
        here = sum(fill_usd(r) for r in buys if r["condition_id"] == condition_id)
        concentration = (here / total) if total > 0 else None

    return {"wallet_age_days": age_days, "markets_traded": markets, "concentration": concentration,
            "notes": notes}


def holder_rank(groups: list[dict] | None, token_id: str, wallet: str) -> int | None:
    """1-based rank among the listed holders of one outcome token.

    None = could not be checked. OUTSIDE_TOP = checked, wallet not listed.
    """
    if groups is None:
        return None
    wallet = wallet.lower()
    for group in groups:
        if group.get("token_id") != token_id:
            continue
        for i, holder in enumerate(group.get("holders") or [], start=1):
            if str(holder.get("proxy_wallet", "")).lower() == wallet:
                return i
        return OUTSIDE_TOP
    return None
