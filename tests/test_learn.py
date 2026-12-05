import json
import math
import random
import unittest

from insider_detector.config import Config
from insider_detector.learn import (FEATURES, _logit, _sigmoid, build_learn, expected_excess, features, fit,
                                    format_learn, solve, split_by_time)
from insider_detector.store import Store

T0 = 1_796_000_000


def checks(age, markets, conc, available=True):
    return [{"key": "new_wallet", "value": age, "available": available},
            {"key": "thin_history", "value": markets, "available": True},
            {"key": "concentration", "value": conc, "available": True}]


def make_bet(i, rng, informed_feature_weight=1.5):
    """A world where concentrated bets really do win more than their price implies."""
    conc = rng.choice([0.05, 0.1, 0.9, 1.0])
    age = rng.choice([1, 20, 200])
    price = rng.choice([0.2, 0.4, 0.6])
    logit = _logit(price) + (informed_feature_weight if conc >= 0.9 else 0.0)
    won = 1.0 if rng.random() < _sigmoid(logit) else 0.0
    return {"bet_id": f"b{i}", "condition_id": f"c{i}", "event_slug": f"e{i}", "last_ts": T0 + i * 60,
            "avg_price": price, "final_price": won, "usd": 5000.0, "status": "scored", "score": 50.0,
            # the hand-set rule in this world keys on wallet age, which carries no information
            "flagged": age == 1, "checks": checks(age, 30, conc)}


class Features(unittest.TestCase):
    def test_vector_matches_the_declared_feature_list(self):
        x = features({"checks": checks(2, 1, 0.75), "avg_price": 0.25, "usd": 20000.0})
        self.assertEqual(len(x), len(FEATURES))
        self.assertEqual(x[:6], [1.0, 1.0, 1.0, 1.0, 0.75, 1.0])
        self.assertAlmostEqual(x[6], 1.0)       # $20,000 is ten times $2,000

    def test_old_busy_wallet_at_even_odds_is_all_zeros(self):
        x = features({"checks": checks(400, 300, 0.0), "avg_price": 0.5, "usd": 2000.0})
        self.assertEqual(x, [0.0] * 7)

    def test_unavailable_check_means_no_vector(self):
        self.assertIsNone(features({"checks": checks(2, 1, 0.5, available=False), "avg_price": 0.5, "usd": 1}))
        self.assertIsNone(features({"checks": [], "avg_price": 0.5, "usd": 1}))


class Solver(unittest.TestCase):
    def test_solves_a_small_system(self):
        x = solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0])
        self.assertAlmostEqual(x[0], 0.8)
        self.assertAlmostEqual(x[1], 1.4)

    def test_pivots_when_the_leading_entry_is_zero(self):
        x = solve([[0.0, 1.0], [1.0, 0.0]], [2.0, 3.0])
        self.assertEqual([round(v, 9) for v in x], [3.0, 2.0])

    def test_singular_system_is_reported(self):
        with self.assertRaises(ValueError):
            solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


class Fit(unittest.TestCase):
    def test_recovers_a_known_effect_and_leaves_noise_near_zero(self):
        rng = random.Random(5)
        rows, offsets, labels = [], [], []
        for _ in range(6000):
            signal, noise = float(rng.random() < 0.3), float(rng.random() < 0.5)
            price = rng.choice([0.2, 0.5, 0.7])
            rows.append([signal, noise])
            offsets.append(_logit(price))
            labels.append(1.0 if rng.random() < _sigmoid(_logit(price) + 1.2 * signal) else 0.0)
        intercept, w_signal, w_noise = fit(rows, offsets, labels, ridge=0.1)
        self.assertAlmostEqual(w_signal, 1.2, delta=0.2)
        self.assertAlmostEqual(w_noise, 0.0, delta=0.15)
        self.assertAlmostEqual(intercept, 0.0, delta=0.15)

    def test_fairly_priced_bets_get_no_uplift(self):
        rng = random.Random(1)
        rows = [[float(rng.random() < 0.5)] for _ in range(4000)]
        offsets = [_logit(0.3)] * 4000
        labels = [1.0 if rng.random() < 0.3 else 0.0 for _ in range(4000)]
        beta = fit(rows, offsets, labels, ridge=1.0)
        self.assertAlmostEqual(expected_excess(beta, [1.0], 0.3), 0.0, delta=0.03)

    def test_ridge_shrinks_weights(self):
        rows = [[1.0], [1.0], [0.0], [0.0]] * 10
        offsets = [0.0] * 40
        labels = [1.0, 1.0, 0.0, 1.0] * 10
        loose, tight = fit(rows, offsets, labels, ridge=0.01), fit(rows, offsets, labels, ridge=50.0)
        self.assertGreater(abs(loose[1]), abs(tight[1]))


class Split(unittest.TestCase):
    def test_test_set_is_later_and_shares_no_event_with_training(self):
        bets = [{"bet_id": str(i), "last_ts": T0 + i, "condition_id": f"c{i}", "event_slug": f"e{i // 2}"}
                for i in range(10)]
        train, test, cutoff = split_by_time(bets, 0.5)
        self.assertEqual([b["bet_id"] for b in train], ["0", "1", "2", "3", "4"])
        # bet 5 shares event e2 with training bet 4, so it is dropped
        self.assertEqual([b["bet_id"] for b in test], ["6", "7", "8", "9"])
        self.assertTrue(all(b["last_ts"] >= cutoff for b in test))


class EndToEnd(unittest.TestCase):
    def test_learned_ranking_beats_an_uninformative_rule_out_of_sample(self):
        rng = random.Random(11)
        bets = [make_bet(i, rng) for i in range(3000)]
        store = Store(":memory:")
        store.bets = lambda resolved=None, **kw: bets
        rep = build_learn(store, Config(bootstrap_samples=200), train_frac=0.6, now=lambda: T0)
        self.assertTrue(rep["enough_data"])
        self.assertEqual(rep["train_bets"] + rep["test_bets"], 3000)
        weights = {w["key"]: w["log_odds"] for w in rep["weights"]}
        self.assertGreater(weights["concentration"], 1.0)
        self.assertLess(abs(weights["age_le_3d"]), 0.4)
        t = rep["test"]
        self.assertEqual(t["learned_flagged"]["n"], t["rule_flagged"]["n"])     # same flag budget
        self.assertGreater(t["learned_flagged"]["mean_excess"], 0.15)
        self.assertLess(abs(t["rule_flagged"]["mean_excess"] - t["all"]["mean_excess"]), 0.08)
        self.assertTrue(t["learned_vs_rest"]["ci_excludes_zero"])
        self.assertGreater(t["by_model_rank"][0]["mean_excess"], t["by_model_rank"][-1]["mean_excess"])
        text = format_learn(rep)
        self.assertIn("OUT-OF-SAMPLE TEST", text)
        json.dumps(store.get_meta("learn"))

    def test_too_little_data_is_reported_not_fitted(self):
        rng = random.Random(2)
        bets = [make_bet(i, rng) for i in range(30)]
        store = Store(":memory:")
        store.bets = lambda resolved=None, **kw: bets
        rep = build_learn(store, Config())
        self.assertFalse(rep["enough_data"])
        self.assertIn("Not enough data", format_learn(rep))


if __name__ == "__main__":
    unittest.main()
