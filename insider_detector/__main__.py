"""Command line: python -m insider_detector <command>"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

from .api import DataApi
from .backtest import build_report, format_report, update_resolutions
from .config import load_config
from .scanner import Scanner
from .server import serve
from .store import Store


def _setup(args):
    cfg = load_config(args.config)
    api = DataApi(cfg.api_base, cfg.requests_per_second)
    return cfg, api, Store(cfg.db_path)


def cmd_peek(args):
    cfg, api, _ = _setup(args)
    rows, _ = next(iter(api.tape_pages(cfg.min_bet_usd, max_pages=1, page_size=1)))
    print(json.dumps(rows[0] if rows else None, indent=2))


def cmd_scan(args):
    cfg, api, store = _setup(args)
    scanner = Scanner(cfg, api, store)
    if args.once:
        print(scanner.run_once())
    else:
        print(f"Scanning every {cfg.scan_interval_s}s. Ctrl+C to stop.")
        scanner.run_forever()


def cmd_backfill(args):
    cfg, api, store = _setup(args)
    scanner = Scanner(cfg, api, store)
    scanner.ingest_backfill(args.days, args.max_pages, args.min_usd)
    pairs = scanner.pending()   # also resumes bets an interrupted run left unscored
    print(f"{len(pairs)} bets to score")
    done = scanner.evaluate_many(pairs)
    print(f"done: {done} ({api.calls} API calls)")


def cmd_resolve(args):
    cfg, api, store = _setup(args)
    print(update_resolutions(api, store))


def cmd_report(args):
    cfg, _api, store = _setup(args)
    report = build_report(store, cfg)
    print(json.dumps(report, indent=2) if args.json else format_report(report))


def cmd_us_overlap(args):
    from .us_overlap import build_overlap, format_overlap
    cfg, _api, store = _setup(args)
    cache = str(Path(cfg.db_path).parent / "us_events.json")
    report = build_overlap(store, cfg, delay_s=args.delay, cache_path=cache)
    print(json.dumps(report, indent=2) if args.json else format_overlap(report))


def cmd_follow(args):
    from .follow import build_follow, format_follow
    cfg, api, store = _setup(args)
    report = build_follow(store, cfg, api, control=args.control, half_spread=args.half_spread, fee_rate=args.fee_rate)
    print(json.dumps(report, indent=2) if args.json else format_follow(report))


def cmd_learn(args):
    from .learn import build_learn, format_learn
    cfg, _api, store = _setup(args)
    report = build_learn(store, cfg, train_frac=args.train_frac, ridge=args.ridge)
    print(json.dumps(report, indent=2) if args.json else format_learn(report))


def cmd_serve(args):
    cfg, api, store = _setup(args)
    stop = threading.Event()
    if not args.no_scan:
        scanner = Scanner(cfg, api, store)
        # sqlite connections stay on the thread that made them, so the scanner gets its own
        def loop():
            scanner.store = Store(cfg.db_path)
            scanner.run_forever(stop)
        threading.Thread(target=loop, daemon=True).start()
    server = serve(cfg)
    print(f"Dashboard: http://{cfg.host}:{cfg.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()


def main(argv=None):
    # Market titles contain characters a Windows console code page cannot print;
    # never let a log line crash a long run.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="insider_detector",
                                     description="Flags unusual Polymarket bets. A pattern, not proof.")
    parser.add_argument("--config", default="config.json", help="settings file (optional)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("peek", help="print one raw tape row").set_defaults(func=cmd_peek)

    p = sub.add_parser("scan", help="read the live tape and score new bets")
    p.add_argument("--once", action="store_true", help="one pass, then exit")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("backfill", help="score past bets so there is something to validate")
    p.add_argument("--days", type=float, default=3.0, help="how far back to read")
    p.add_argument("--max-pages", type=int, default=None, help="stop after this many tape pages (1000 fills each)")
    p.add_argument("--min-usd", type=float, default=None, help="smallest single fill to read (default: min_bet_usd)")
    p.set_defaults(func=cmd_backfill)

    sub.add_parser("resolve", help="fetch settlement results for stored bets").set_defaults(func=cmd_resolve)

    p = sub.add_parser("report", help="compare settled flagged bets with the rest")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("us-overlap", help="restrict the comparison to markets also listed on Polymarket US")
    p.add_argument("--delay", type=int, default=60, help="seconds after a bet at which the US price is read")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_us_overlap)

    p = sub.add_parser("follow", help="re-price bets at what a follower could have paid minutes later")
    p.add_argument("--control", type=int, default=4000, help="how many not-flagged bets to sample for comparison")
    p.add_argument("--half-spread", type=float, default=0.01, help="cushion added to the displayed price")
    p.add_argument("--fee-rate", type=float, default=0.05, help="taker fee rate in rate x price x (1 - price)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_follow)

    p = sub.add_parser("learn", help="re-fit signal weights on earlier bets and test them on later ones")
    p.add_argument("--train-frac", type=float, default=0.6, help="share of bets, in time order, used for fitting")
    p.add_argument("--ridge", type=float, default=1.0, help="strength of the penalty that shrinks weights to zero")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_learn)

    p = sub.add_parser("serve", help="dashboard plus live scanning")
    p.add_argument("--no-scan", action="store_true", help="dashboard only")
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
