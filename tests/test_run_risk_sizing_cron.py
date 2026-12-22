import importlib.util
import math
import sys
import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location(
    "run_risk_sizing_cron", "scripts/run_risk_sizing_cron.py"
)
risk_cron = importlib.util.module_from_spec(spec)
sys.modules["run_risk_sizing_cron"] = risk_cron
spec.loader.exec_module(risk_cron)


class TestNextTradingDay(unittest.TestCase):
    def test_weekday_advances_one_day(self):
        # Wednesday 2026-07-15 -> Thursday 2026-07-16
        self.assertEqual(risk_cron._next_trading_day(date(2026, 7, 15)), date(2026, 7, 16))

    def test_friday_skips_weekend_to_monday(self):
        # Friday 2026-07-17 -> Monday 2026-07-20
        self.assertEqual(risk_cron._next_trading_day(date(2026, 7, 17)), date(2026, 7, 20))

    def test_saturday_advances_to_monday(self):
        self.assertEqual(risk_cron._next_trading_day(date(2026, 7, 18)), date(2026, 7, 20))


class TestFetchRealizedVol(unittest.TestCase):
    def test_sql_uses_adjusted_close_null_guard_and_lookback_bound(self):
        cur = MagicMock()
        # 22 newest-first Decimal prices with steady +/-1% alternating moves
        oldest_first = [Decimal("100.00") * (Decimal("1.01") if i % 2 else Decimal("1.00")) for i in range(22)]
        cur.fetchall.return_value = [(p,) for p in reversed(oldest_first)]

        as_of = date(2026, 7, 15)
        vol = risk_cron._fetch_realized_vol(cur, "NVDA", as_of)

        sql, params = cur.execute.call_args[0]
        self.assertIn("COALESCE(adj_close, close)", sql)
        self.assertIn("IS NOT NULL", sql)
        self.assertIn("> 0", sql)
        self.assertIn("date >=", sql)
        self.assertEqual(params[0], "NVDA")
        self.assertEqual(params[1], as_of)
        self.assertEqual(params[2], as_of - timedelta(days=risk_cron.PRICE_HISTORY_LOOKBACK_DAYS))
        self.assertEqual(params[3], risk_cron.REALIZED_VOL_WINDOW_DAYS + 1)
        self.assertIsNotNone(vol)
        self.assertGreater(vol, 0.0)

    def test_returns_none_with_only_21_prices_for_21_return_window(self):
        """21 daily returns require 22 prices; 21 prices yield only 20 returns."""
        cur = MagicMock()
        cur.fetchall.return_value = [(Decimal("100.00"),)] * 21
        vol = risk_cron._fetch_realized_vol(cur, "AAA", date(2026, 7, 15))
        self.assertIsNone(vol)


class TestSplitAdjustedPositionSizing(unittest.TestCase):
    def test_ten_for_one_split_does_not_collapse_position_size(self):
        """Regression proof: a 10:1 stock split mid-window creates a phantom
        -90% one-day return on raw `close`, inflating annualized vol ~10x and
        slashing position_size by ~10x. Using adjusted prices keeps vol and
        risk-parity allocation faithful to actual return volatility."""
        rng = np.random.default_rng(12)
        rets = rng.normal(0.0005, 0.015, size=21)  # ~24% annualized true vol

        adj_prices = [100.0]
        raw_prices = [1000.0]
        for idx, r in enumerate(rets):
            adj_prices.append(adj_prices[-1] * (1.0 + r))
            if idx == 10:
                raw_prices.append((raw_prices[-1] / 10.0) * (1.0 + r))
            else:
                raw_prices.append(raw_prices[-1] * (1.0 + r))

        raw_vol = risk_cron.compute_realized_vol_from_prices(raw_prices)
        adj_vol = risk_cron.compute_realized_vol_from_prices(adj_prices)

        raw_size = risk_cron.compute_position_size(raw_vol, base_dollar_amount=1000.0, target_volatility=0.15)
        adj_size = risk_cron.compute_position_size(adj_vol, base_dollar_amount=1000.0, target_volatility=0.15)

        # Demonstrate the severe distortion on unadjusted close:
        self.assertGreater(raw_vol, 2.5)  # >250% bogus annualized vol
        self.assertLess(raw_size, 75.0)   # crushed from ~$600 to <$75

        # Adjusted series stays close to true ~24% vol and ~$600 allocation:
        self.assertGreater(adj_vol, 0.10)
        self.assertLess(adj_vol, 0.40)
        self.assertGreater(adj_size, 350.0)
        self.assertLess(adj_size, 1500.0)

    def test_null_and_non_positive_prices_handled_gracefully(self):
        prices = [100.0, None, -5.0, 0.0] + [100.0 + i * 0.5 for i in range(18)]
        # Only 19 valid prices remain (< 22 required) -> returns None instead of crashing.
        self.assertIsNone(risk_cron.compute_realized_vol_from_prices(prices))

    def test_compute_position_size_rejects_invalid_vol(self):
        self.assertIsNone(risk_cron.compute_position_size(None))
        self.assertIsNone(risk_cron.compute_position_size(0.0))
        self.assertIsNone(risk_cron.compute_position_size(-0.2))
        self.assertIsNone(risk_cron.compute_position_size(math.nan))
        self.assertIsNone(risk_cron.compute_position_size(math.inf))

    def test_size_candidates_skips_unsizeable_and_backfills_from_shortlist(self):
        accepted = [("NO_DATA", 1), ("CALM", 2), ("WILD", 3), ("EXTRA", 4)]
        vols = {"NO_DATA": None, "CALM": 0.15, "WILD": 0.30, "EXTRA": 0.20}

        sized, notes = risk_cron.size_candidates(
            accepted,
            vol_lookup=vols.get,
            base_dollar_amount=1000.0,
            target_volatility=0.15,
            daily_picks_count=2,
        )

        # NO_DATA skipped and logged; CALM and WILD take the 2 slots; EXTRA never sized.
        self.assertEqual([row[0] for row in sized], ["CALM", "WILD"])
        self.assertAlmostEqual(sized[0][3], 1000.0, places=6)  # vol=target -> $1000
        self.assertAlmostEqual(sized[1][3], 500.0, places=6)   # 2x vol -> $500
        self.assertEqual(len(notes), 1)
        self.assertIn("NO_DATA", notes[0])


if __name__ == "__main__":
    unittest.main()
