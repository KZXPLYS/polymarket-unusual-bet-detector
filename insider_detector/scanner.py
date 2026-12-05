"""Read the trade tape, group fills into bets, look up context, score, persist."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .api import ApiError, DataApi
from .config import Config
from .engine import score_bet, upper_bound_score
from .features import bet_fills_from_history, holder_rank, summarize_fills, wallet_features, DAY
from .store import Store, bet_id

ALL_FEATURES = {"wallet_age_days", "markets_traded", "concentration", "avg_price", "holder_rank"}


class Scanner:
    def __init__(self, cfg: Config, api: DataApi, store: Store, now=time.time, log=print):
        self.cfg = cfg
        self.api = api
        self.store = store
        self.now = now
        self.log = log
        self._exclude = [re.compile(p, re.I) for p in cfg.exclude_slug_patterns]

    # -- ingest ------------------------------------------------------------
    def _keep(self, row: dict) -> bool:
        if row.get("outcome_index") == 999:
            # Multi-leg combo positions: no single outcome to rank holders on or to settle against.
            return False
        slug = f"{row.get('slug') or ''} {row.get('event_slug') or ''}"
        return not any(p.search(slug) for p in self._exclude)

    def ingest_live(self) -> set:
        """Read new fills from the head of the tape. Returns touched (wallet, token) pairs."""
        first_run = not self.store.get_meta("live_started", False)
        source = "recorded" if first_run else "live"
        max_pages = 1 if first_run else self.cfg.live_max_pages
        touched, pages, caught_up = set(), 0, False
        for rows, _more in self.api.tape_pages(self.cfg.live_min_fill_usd, max_pages=max_pages):
            pages += 1
            page_touched, new = self.store.add_fills([r for r in rows if self._keep(r)], source)
            touched |= page_touched
            if new == 0:
                caught_up = True
                break
        if not first_run and not caught_up and pages >= max_pages:
            self.log(f"warning: read {pages} pages without reaching known trades; coverage may be incomplete")
        self.store.set_meta("live_started", True)
        self.store.set_meta("last_scan_at", int(self.now()))
        return touched

    def ingest_backfill(self, days: float, max_pages: int | None, min_fill_usd: float | None = None) -> set:
        """Walk the tape backwards for `days` days."""
        cutoff = self.now() - days * DAY
        floor = self.cfg.min_bet_usd if min_fill_usd is None else min_fill_usd
        touched, pages, total_new = set(), 0, 0
        for rows, _more in self.api.tape_pages(floor, max_pages=max_pages):
            pages += 1
            page_touched, new = self.store.add_fills([r for r in rows if self._keep(r)], "backfill")
            touched |= page_touched
            total_new += new
            oldest = min((int(r["timestamp"]) for r in rows), default=0)
            self.log(f"  page {pages}: {len(rows)} fills, {new} new, oldest "
                     f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime(oldest))} UTC")
            if not rows or oldest < cutoff:
                break
        self.log(f"backfill read {pages} pages, {total_new} new fills, {len(touched)} bets touched")
        return touched

    # -- scoring -----------------------------------------------------------
    # Three stages so lookups can run in worker threads while the database
    # stays on the calling thread: _prepare (db) -> _lookup_wallet (network) -> _finish (db).

    def _prepare(self, wallet: str, token_id: str) -> dict | None:
        fills = self.store.fills_for(wallet, token_id)
        tape = summarize_fills(fills)
        if not tape or tape["usd"] < self.cfg.min_bet_usd:
            return None
        existing = self.store.get_bet(wallet, token_id)
        if existing and existing["tape_fills"] == len(fills):
            return None  # nothing new since it was last scored
        now = int(self.now())
        return {"wallet": wallet, "token_id": token_id, "head": fills[-1], "tape": tape,
                "tape_fills": len(fills), "now": now,
                "detected_at": existing["detected_at"] if existing else now,
                "fresh": (now - tape["last_ts"]) <= self.cfg.holder_check_max_age_hours * 3600}

    def _lookup_wallet(self, wallet: str, jobs: list[dict], stats: dict | None):
        """Network only, no database access: safe to run in a worker thread.

        Returns (stats fetched this call or None, one outcome per job, log lines).
        """
        cfg, logs, fetched = self.cfg, [], None
        if stats is None:
            try:
                raw = self.api.user_stats(wallet) or {}
                stats = fetched = {"join_date": raw.get("join_date"), "markets": raw.get("trades")}
            except ApiError as err:
                logs.append(f"  stats lookup failed for {wallet[:10]}: {err}")
        join_date = stats.get("join_date") if stats else None

        histories = {}

        def history_up_to(end_ts: int):
            # One fetch up to the wallet's latest bet serves every bet if it is complete;
            # features only ever read rows at or before each bet's own time.
            latest = max(j["tape"]["last_ts"] for j in jobs)
            for key in (latest, end_ts):
                if key not in histories:
                    try:
                        histories[key] = self.api.user_trades(wallet, key, cfg.history_limit)
                    except ApiError as err:
                        histories[key] = (None, False)
                        logs.append(f"  history lookup failed for {wallet[:10]}: {err}")
                rows, truncated = histories[key]
                if rows is None or not truncated or key == end_ts:
                    return rows, truncated
            return histories[end_ts]

        outcomes = []
        for job in jobs:
            tape, head, notes = job["tape"], job["head"], []
            checkable = set(ALL_FEATURES) if job["fresh"] else ALL_FEATURES - {"holder_rank"}
            if not job["fresh"]:
                notes.append("holder rank not checked: the holder list is only current, and this bet is older")
            known = {"avg_price": tape["avg_price"]}
            if join_date:
                known["wallet_age_days"] = max(0.0, (tape["first_ts"] - join_date) / DAY)

            best = upper_bound_score(known, checkable, cfg.bands)
            summary = tape
            if best < cfg.flag_threshold:
                # Cannot reach the threshold whatever the remaining checks say: skip the costly lookups.
                status = "screened"
                result = score_bet(known, cfg.bands, cfg.flag_threshold, cfg.min_available_points)
                result["score"] = best
                result["flagged"] = False
                notes.append(f"screened out early: best reachable score is {best}")
            else:
                status = "scored"
                history, truncated = history_up_to(tape["last_ts"])
                if history is not None:
                    # The wallet's own feed also has its maker fills and small fills the tape filter hid.
                    full = summarize_fills(bet_fills_from_history(history, job["token_id"], tape["last_ts"]))
                    if full and full["usd"] >= tape["usd"]:
                        summary = full
                feats = wallet_features(
                    condition_id=head["condition_id"], bet_first_ts=summary["first_ts"],
                    eval_ts=tape["last_ts"], join_date=join_date, history=history, truncated=truncated,
                    current_markets=stats.get("markets") if stats else None,
                    lookback_days=cfg.concentration_lookback_days)
                notes.extend(feats.pop("notes"))
                feats["avg_price"] = summary["avg_price"]
                if "holder_rank" in checkable:
                    try:
                        groups = self.api.holders(head["condition_id"], cfg.holders_limit)
                    except ApiError as err:
                        groups = None
                        logs.append(f"  holders lookup failed: {err}")
                    feats["holder_rank"] = holder_rank(groups, job["token_id"], wallet)
                result = score_bet(feats, cfg.bands, cfg.flag_threshold, cfg.min_available_points)
                if not result["enough_evidence"]:
                    notes.append("too few checks could be run to flag this bet")
            outcomes.append({"status": status, "result": result, "summary": summary, "notes": notes})
        return fetched, outcomes, logs

    def _finish(self, job: dict, outcome: dict) -> dict:
        head, tape, summary, result = job["head"], job["tape"], outcome["summary"], outcome["result"]
        bet = {
            "bet_id": bet_id(job["wallet"], job["token_id"]), "wallet": job["wallet"].lower(),
            "token_id": job["token_id"], "condition_id": head["condition_id"], "title": head["title"],
            "slug": head["slug"], "event_slug": head["event_slug"], "outcome": head["outcome"],
            "outcome_index": head["outcome_index"], "name": head["name"],
            "usd": summary["usd"], "shares": summary["shares"], "avg_price": summary["avg_price"],
            "first_ts": summary["first_ts"], "last_ts": tape["last_ts"], "n_fills": summary["n_fills"],
            "tape_fills": job["tape_fills"], "source": head["source"], "status": outcome["status"],
            "score": result["score"], "points": result["points"], "max_available": result["max_available"],
            "flagged": result["flagged"], "checks": result["checks"], "notes": outcome["notes"],
            "detected_at": job["detected_at"], "scored_at": job["now"],
        }
        self.store.upsert_bet(bet, commit=False)   # the caller commits, in batches on long runs
        return bet

    def _cached_stats(self, wallet: str) -> dict | None:
        row = self.store.get_wallet(wallet)
        return {"join_date": row["join_date"], "markets": row["markets"]} if row else None

    def _absorb(self, wallet: str, jobs: list[dict], looked, done: dict | None = None) -> list[dict]:
        fetched, outcomes, logs = looked
        for line in logs:
            self.log(line)
        if fetched is not None:
            self.store.put_wallet(wallet, fetched["join_date"], fetched["markets"], int(self.now()), commit=False)
        bets = []
        for job, outcome in zip(jobs, outcomes):
            bet = self._finish(job, outcome)
            bets.append(bet)
            if done is not None:
                done[bet["status"]] += 1
                done["flagged"] += int(bet["flagged"])
            if bet["flagged"]:
                self.log(f"  FLAG {bet['score']:>5} | ${bet['usd']:>10,.0f} @ {bet['avg_price']:.2f} | "
                         f"{bet['outcome']} | {bet['title']}")
        return bets

    def evaluate(self, wallet: str, token_id: str) -> dict | None:
        job = self._prepare(wallet, token_id)
        if not job:
            return None
        bet = self._absorb(wallet, [job], self._lookup_wallet(wallet, [job], self._cached_stats(wallet)))[0]
        self.store.commit()
        return bet

    def evaluate_many(self, touched: set, progress_every: int = 500) -> dict:
        done = {"scored": 0, "screened": 0, "flagged": 0}
        by_wallet: dict[str, list[dict]] = {}
        for wallet, token_id in sorted(touched):
            job = self._prepare(wallet, token_id)
            if job:
                by_wallet.setdefault(wallet, []).append(job)
        work = [(w, jobs, self._cached_stats(w)) for w, jobs in by_wallet.items()]
        total = len(work)

        # Lookup results are buffered and written in short bursts: a write transaction left
        # open across network calls would lock the database against every other process.
        buffer = []

        def flush():
            for wallet, jobs, looked in buffer:
                self._absorb(wallet, jobs, looked, done)
            self.store.commit()
            buffer.clear()

        def collect(i, wallet, jobs, looked):
            buffer.append((wallet, jobs, looked))
            if len(buffer) >= 50:
                flush()
            if progress_every and i % progress_every == 0:
                self.log(f"  checked {i}/{total} wallets ({self.api.calls} API calls so far)")

        if self.cfg.workers <= 1 or total <= 1:
            for i, (wallet, jobs, stats) in enumerate(work, start=1):
                collect(i, wallet, jobs, self._lookup_wallet(wallet, jobs, stats))
        else:
            with ThreadPoolExecutor(max_workers=self.cfg.workers) as pool:
                futures = {pool.submit(self._lookup_wallet, w, jobs, stats): (w, jobs) for w, jobs, stats in work}
                for i, fut in enumerate(as_completed(futures), start=1):
                    wallet, jobs = futures[fut]
                    collect(i, wallet, jobs, fut.result())   # database writes stay on this thread
        flush()
        return done

    def pending(self) -> set:
        return self.store.pending_pairs(self.cfg.min_bet_usd)

    def run_once(self) -> dict:
        self.ingest_live()
        pairs = self.pending()   # includes anything an interrupted earlier run left unscored
        done = self.evaluate_many(pairs, progress_every=0)
        done["candidates"] = len(pairs)
        return done

    def run_forever(self, stop=None):
        while not (stop and stop.is_set()):
            started = time.time()
            try:
                done = self.run_once()
                self.log(f"[{time.strftime('%H:%M:%S')}] scan: {done['candidates']} candidates, "
                         f"{done['scored']} scored, {done['screened']} screened, {done['flagged']} flagged")
            except ApiError as err:
                self.log(f"[{time.strftime('%H:%M:%S')}] scan failed: {err}")
            wait = max(1.0, self.cfg.scan_interval_s - (time.time() - started))
            if stop:
                stop.wait(wait)
            else:
                time.sleep(wait)
