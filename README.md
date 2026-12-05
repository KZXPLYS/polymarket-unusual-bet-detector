# Polymarket Unusual Bet Detector

English | [简体中文](README.zh-CN.md)

Flags large Polymarket bets that look out of place for the wallet making them,
then checks, once markets settle, whether flagged bets actually did better than
everything else.

It is read-only. It never places orders and never asks for a wallet key.
A flag marks a pattern worth a second look; it is not evidence that anyone did
anything wrong.

## Findings

Five weeks of data, 1 November to 5 December 2026: 136,405 large buys grouped
into 90,914 bets across 22,899 markets; 939 flagged; 85,064 settled.

**The flags carry no detectable information.** "Excess" is settlement value
minus price paid, in cents per share; intervals are 95% cluster-bootstrap
intervals over events.

| Test | Flagged bets | Excess | 95% interval |
|---|---|---|---|
| Flagged bets at the wallet's own price | 814 | +1.8c | -2.2c to +5.9c |
| ... without the single most influential event | 757 | +0.8c | |
| Not-flagged bets (control) | 84,250 | -0.1c | -0.6c to +0.4c |
| Copied 5 minutes later, with spread and fee | 814 | +0.2c | -3.9c to +4.1c |
| Events also listed on Polymarket US | 242 | -3.7c | -9.8c to +2.5c |
| Same contract at the Polymarket US price, with its fee | 96 | -5.6c | -15.2c to +4.8c |

Prices did not drift towards flagged bets afterwards either (-0.3c after five
minutes, against +0.3c for the control).

**One week was enough to be fooled.** The first seven days alone gave +12.2c
(interval +2.3c to +20.3c) on 125 flagged bets, a "significant" result. Thirteen
of those bets were one mayoral election. With six times the sample the effect
is gone.

**The hand-set weights point the wrong way.** Refitting on bets before 21
November and testing on 4,331 later bets in events the fit never saw: a new
wallet and a thin history, the two heaviest signals in the original rule,
slightly lower the odds of winning (x0.85 to x0.91, and x0.71); only
concentration in one market raises them (x1.55). Out of sample, the original
rule's 239 flags average +0.7c (-5.2c to +6.7c) and the same number of
top-ranked bets under the learned weights average +4.4c (-2.0c to +10.3c):
better, still not distinguishable from zero.

What the rule finds is new users making one large bet, which is common and is
not the same thing as knowing the outcome.

## What it does

1. Reads Polymarket's public trade tape (Data API v2, no key needed).
2. Groups one wallet's buys on one outcome into a single bet and keeps bets of
   $2,000 or more.
3. Scores each bet on five checks worth 100 points and flags it at 60 or more.
4. Fetches settlement results and compares flagged bets with the rest.
5. Shows everything in a local dashboard.

## Scoring

| Check | Max | What earns points |
|---|---|---|
| New wallet | 30 | wallet's first activity is 3 / 7 / 30 days or less before the bet |
| Thin history | 20 | wallet had traded 2 / 5 / 15 markets or fewer |
| All-in on one market | 20 | 80% / 50% / 25% or more of its recent buy dollars are in this market |
| Long-shot price | 15 | average entry price is 15c / 30c / 45c or less |
| Top holder | 15 | wallet is #1 / top 3 / top 10 holder of the outcome |

The score is points earned over points that could be checked, times 100. A check
that cannot be run (a failed lookup, or holder rank for an old bet) is reported
as unavailable and dropped from both sides of that fraction, so missing data
never becomes a zero or a full score. A bet with fewer than 60 checkable points
is never flagged.

Wallet features are computed as of the bet: only trades at or before the bet's
last fill are used. Scoring an old bet today gives the answer it would have
given then.

Most large bets come from established wallets at ordinary prices and cannot
reach 60 whatever the remaining checks say. Those are screened out after one
cheap lookup. Over the five weeks above that was 85% of bets.

## Validation

A raw win rate is the wrong yardstick: flagged bets lean towards long shots, and
long shots mostly lose. The comparison is against the price paid. A bet bought
at 20c should win 20% of the time, so the headline number is the mean of
(settlement value - entry price) per share. In a well-priced market it is about
zero.

Bets on the same event settle together: one game has a winner market, a spread
and a total, and one election has a market per candidate. Confidence intervals
therefore resample whole events (cluster bootstrap) rather than individual bets,
and every result is also reported without its single most influential event.

Limits: bets are judged held to settlement even if the wallet sold earlier; only
settled markets count, which favours short-lived ones; this comparison ignores
fees and slippage (the `follow` command adds them); holder rank is unavailable
for backfilled bets.

## Run it

Needs Python 3.10 or newer. No packages to install. Tested on Windows 11
(Python 3.12.16) and Ubuntu 24.04 (Python 3.12.3).

```bash
python -m insider_detector backfill --days 3   # score past bets (about 4 min per day of history; safe to re-run after an interruption)
python -m insider_detector resolve             # fetch settlement results
python -m insider_detector report              # flagged vs the rest
python -m insider_detector serve               # dashboard at http://127.0.0.1:8792 plus live scanning
python -m insider_detector us-overlap          # same comparison, only on markets Polymarket US also lists
python -m insider_detector follow              # re-price bets at what a follower could have paid minutes later
python -m insider_detector learn               # re-fit the signal weights on earlier bets, test on later ones
python -m unittest discover -s tests -t .      # tests (no network)
```

On Linux and macOS the command is usually `python3`. With conda, an empty
environment is enough: `conda create -n polymarket python=3.12`, then
`conda activate polymarket`.

Other commands: `scan --once`, `serve --no-scan`, `report --json`, `peek`.

Settings live in `insider_detector/config.py`. To override any of them, create a
`config.json` next to this file, for example `{"min_bet_usd": 5000, "flag_threshold": 70}`.

## Polymarket US overlap

Detection needs wallet-level data, which only the international venue
publishes; Polymarket US, the CFTC-regulated exchange open to US residents,
shows anonymous trades. `us-overlap` therefore keeps detecting on international
data and asks, for every settled bet, whether the same event was listed on
Polymarket US (game slugs are identical on both venues; other events are matched
on an identical title). For game-winner markets, where the side can be matched
exactly, it re-prices each bet at what Polymarket US displayed 60 seconds later
and adds the US taker fee, `coefficient x price x (1 - price)` per contract.

## Layout

| File | Role |
|---|---|
| `insider_detector/engine.py` | scoring; pure, no network |
| `insider_detector/features.py` | raw API rows to the five features; pure |
| `insider_detector/api.py` | Data API v2 client: throttling, retries, cursor paging |
| `insider_detector/scanner.py` | tape to bets to lookups to scores |
| `insider_detector/backtest.py` | settlement results and the flagged-vs-rest comparison |
| `insider_detector/follow.py` | copy-trading simulation: entry 5 min, 30 min and 2 h after each bet, with spread and fee |
| `insider_detector/learn.py` | logistic regression with the market price as offset; time-ordered train/test split |
| `insider_detector/us_overlap.py` | matching to Polymarket US listings and re-pricing at US quotes |
| `insider_detector/store.py` | SQLite storage |
| `insider_detector/server.py`, `static/index.html` | local dashboard |

## Credit

The five checks and their point bands follow the open-source detector spec by
OngPredicts (github.com/Ong-pogs/polymarket-insider-detector-bot). This version
uses Polymarket's own free API instead of a paid data provider, scores wallets
as of the bet, and adds the settlement validation.

## License

MIT. See [LICENSE](LICENSE).
