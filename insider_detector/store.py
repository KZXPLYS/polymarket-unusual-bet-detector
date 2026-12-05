"""SQLite persistence: fills read from the tape, scored bets, wallet cache."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .features import fill_key, fill_usd

SCHEMA = """
CREATE TABLE IF NOT EXISTS fills (
    key TEXT PRIMARY KEY, wallet TEXT NOT NULL, token_id TEXT NOT NULL, condition_id TEXT NOT NULL,
    timestamp INTEGER NOT NULL, size REAL NOT NULL, price REAL NOT NULL, usd REAL NOT NULL,
    transaction_hash TEXT, title TEXT, slug TEXT, event_slug TEXT, outcome TEXT, outcome_index INTEGER,
    name TEXT, source TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS fills_bet ON fills (wallet, token_id);
CREATE TABLE IF NOT EXISTS bets (
    bet_id TEXT PRIMARY KEY, wallet TEXT NOT NULL, token_id TEXT NOT NULL, condition_id TEXT NOT NULL,
    title TEXT, slug TEXT, event_slug TEXT, outcome TEXT, outcome_index INTEGER, name TEXT,
    usd REAL NOT NULL, shares REAL NOT NULL, avg_price REAL NOT NULL,
    first_ts INTEGER NOT NULL, last_ts INTEGER NOT NULL, n_fills INTEGER NOT NULL, tape_fills INTEGER NOT NULL,
    source TEXT NOT NULL, status TEXT NOT NULL, score REAL NOT NULL, points INTEGER NOT NULL,
    max_available INTEGER NOT NULL, flagged INTEGER NOT NULL, checks_json TEXT NOT NULL, notes_json TEXT NOT NULL,
    detected_at INTEGER NOT NULL, scored_at INTEGER NOT NULL,
    resolved INTEGER NOT NULL DEFAULT 0, final_price REAL, resolution_checked_at INTEGER
);
CREATE INDEX IF NOT EXISTS bets_flagged ON bets (flagged, last_ts);
CREATE INDEX IF NOT EXISTS bets_token ON bets (token_id);
CREATE INDEX IF NOT EXISTS bets_resolved ON bets (resolved);
CREATE TABLE IF NOT EXISTS wallets (
    wallet TEXT PRIMARY KEY, join_date INTEGER, markets INTEGER, fetched_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS follow_points (bet_id TEXT PRIMARY KEY, points_json TEXT NOT NULL);
"""


def bet_id(wallet: str, token_id: str) -> str:
    return f"{wallet.lower()}:{token_id}"


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=120)   # wait out another process's write burst
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # -- fills -------------------------------------------------------------
    def add_fills(self, rows: list[dict], source: str) -> tuple[set, int]:
        """Insert unseen fills. Returns ({(wallet, token_id)} touched, count of new fills)."""
        touched, new = set(), 0
        for r in rows:
            wallet = str(r["proxy_wallet"]).lower()
            cur = self.db.execute(
                "INSERT OR IGNORE INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (fill_key(r), wallet, r["token_id"], r["condition_id"], int(r["timestamp"]),
                 float(r["size"]), float(r["price"]), fill_usd(r), r.get("transaction_hash"),
                 r.get("title"), r.get("slug"), r.get("event_slug"), r.get("outcome"),
                 r.get("outcome_index"), r.get("name") or r.get("pseudonym"), source))
            if cur.rowcount:
                new += 1
                touched.add((wallet, r["token_id"]))
        self.db.commit()
        return touched, new

    def fills_for(self, wallet: str, token_id: str) -> list[dict]:
        cur = self.db.execute("SELECT * FROM fills WHERE wallet=? AND token_id=? ORDER BY timestamp",
                              (wallet.lower(), token_id))
        return [dict(r) for r in cur]

    def pending_pairs(self, min_usd: float) -> set:
        """(wallet, token_id) pairs big enough to be a bet that are unscored or have new fills.

        Derived from stored fills, so an interrupted run picks up where it stopped.
        """
        cur = self.db.execute(
            "SELECT f.wallet, f.token_id FROM "
            "(SELECT wallet, token_id, COUNT(*) AS n, SUM(usd) AS u FROM fills GROUP BY wallet, token_id "
            " HAVING u >= ?) AS f LEFT JOIN bets b ON b.wallet = f.wallet AND b.token_id = f.token_id "
            "WHERE b.bet_id IS NULL OR b.tape_fills != f.n", (min_usd,))
        return {(r[0], r[1]) for r in cur}

    # -- bets --------------------------------------------------------------
    def get_bet(self, wallet: str, token_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM bets WHERE bet_id=?", (bet_id(wallet, token_id),)).fetchone()
        return self._bet(row) if row else None

    def upsert_bet(self, bet: dict, commit: bool = True):
        cols = ["bet_id", "wallet", "token_id", "condition_id", "title", "slug", "event_slug", "outcome",
                "outcome_index", "name", "usd", "shares", "avg_price", "first_ts", "last_ts", "n_fills",
                "tape_fills", "source", "status", "score", "points", "max_available", "flagged",
                "checks_json", "notes_json", "detected_at", "scored_at"]
        values = dict(bet)
        values["checks_json"] = json.dumps(bet["checks"])
        values["notes_json"] = json.dumps(bet["notes"])
        values["flagged"] = int(bool(bet["flagged"]))
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c not in ("bet_id", "detected_at"))
        self.db.execute(
            f"INSERT INTO bets ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)}) "
            f"ON CONFLICT(bet_id) DO UPDATE SET {updates}",
            [values[c] for c in cols])
        if commit:
            self.db.commit()

    @staticmethod
    def _bet(row) -> dict:
        d = dict(row)
        d["checks"] = json.loads(d.pop("checks_json"))
        d["notes"] = json.loads(d.pop("notes_json"))
        d["flagged"] = bool(d["flagged"])
        d["resolved"] = bool(d["resolved"])
        return d

    def bets(self, flagged: bool | None = None, resolved: bool | None = None, limit: int | None = None) -> list[dict]:
        where, args = [], []
        if flagged is not None:
            where.append("flagged=?")
            args.append(int(flagged))
        if resolved is not None:
            where.append("resolved=?")
            args.append(int(resolved))
        sql = "SELECT * FROM bets" + (" WHERE " + " AND ".join(where) if where else "") + \
              " ORDER BY flagged DESC, score DESC, last_ts DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [self._bet(r) for r in self.db.execute(sql, args)]

    def unresolved_tokens(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT token_id FROM bets WHERE resolved=0")]

    def set_resolution(self, token_id: str, final_price: float | None, checked_at: int):
        if final_price is None:
            self.db.execute("UPDATE bets SET resolution_checked_at=? WHERE token_id=?", (checked_at, token_id))
        else:
            self.db.execute("UPDATE bets SET resolved=1, final_price=?, resolution_checked_at=? WHERE token_id=?",
                            (float(final_price), checked_at, token_id))

    def commit(self):
        self.db.commit()

    def counts(self) -> dict:
        one = lambda sql: self.db.execute(sql).fetchone()[0]
        return {
            "fills": one("SELECT COUNT(*) FROM fills"),
            "bets": one("SELECT COUNT(*) FROM bets"),
            "flagged": one("SELECT COUNT(*) FROM bets WHERE flagged=1"),
            "scored": one("SELECT COUNT(*) FROM bets WHERE status='scored'"),
            "screened": one("SELECT COUNT(*) FROM bets WHERE status='screened'"),
            "resolved": one("SELECT COUNT(*) FROM bets WHERE resolved=1"),
            "wallets": one("SELECT COUNT(DISTINCT wallet) FROM bets"),
            "markets": one("SELECT COUNT(DISTINCT condition_id) FROM bets"),
        }

    # -- wallet cache ------------------------------------------------------
    def get_wallet(self, wallet: str) -> dict | None:
        row = self.db.execute("SELECT * FROM wallets WHERE wallet=?", (wallet.lower(),)).fetchone()
        return dict(row) if row else None

    def put_wallet(self, wallet: str, join_date: int | None, markets: int | None, fetched_at: int,
                   commit: bool = True):
        self.db.execute("INSERT OR REPLACE INTO wallets VALUES (?,?,?,?)",
                        (wallet.lower(), join_date, markets, fetched_at))
        if commit:
            self.db.commit()

    # -- price series after each bet (for the follow simulation) ------------
    def follow_points(self, bet_ids: list[str]) -> dict[str, list]:
        out = {}
        for i in range(0, len(bet_ids), 500):
            chunk = bet_ids[i:i + 500]
            marks = ",".join("?" for _ in chunk)
            for row in self.db.execute(f"SELECT bet_id, points_json FROM follow_points WHERE bet_id IN ({marks})", chunk):
                out[row[0]] = json.loads(row[1])
        return out

    def put_follow_points(self, bet_id: str, points: list, commit: bool = True):
        slim = [{"timestamp": p["timestamp"], "price": p["price"],
                 "resolution_seconds": p.get("resolution_seconds", 0)} for p in points]
        self.db.execute("INSERT OR REPLACE INTO follow_points VALUES (?,?)", (bet_id, json.dumps(slim)))
        if commit:
            self.db.commit()

    # -- meta --------------------------------------------------------------
    def get_meta(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key: str, value):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))
        self.db.commit()
