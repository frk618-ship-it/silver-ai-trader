import pandas as pd

from silver_trader.market import apply_settlement
from silver_trader.sources import settlements


def bars(rows):
    return pd.DataFrame({"Close": [c for _, c in rows]},
                        index=pd.DatetimeIndex([pd.Timestamp(t, tz="America/New_York") for t, _ in rows]))


def daily(rows):
    return pd.DataFrame({"close": [c for _, c in rows], "volume": [10.0] * len(rows)},
                        index=pd.DatetimeIndex([d for d, _ in rows]))


ROWS = [("2026-12-18 13:24", 43.14), ("2026-12-21 13:24", 42.306), ("2026-12-21 16:00", 42.28),
        ("2026-12-22 13:24", 41.345), ("2026-12-22 18:28", 41.83)]


def test_settlements_use_the_settlement_minute_not_the_evening_price():
    s = settlements(bars(ROWS))
    assert list(s.round(3)) == [43.14, 42.306, 41.345]


def test_a_session_before_its_settlement_is_left_out():
    s = settlements(bars(ROWS[:3] + [("2026-12-22 13:10", 41.5)]))
    assert s.index[-1] == pd.Timestamp("2026-12-21")


def test_a_half_day_counts_once_it_is_over():
    b = bars(ROWS[:3] + [("2026-12-24 13:04", 42.685)])
    assert settlements(b, now=pd.Timestamp("2026-12-24 13:10", tz="America/New_York")).index[-1] == pd.Timestamp("2026-12-21")
    s = settlements(b, now=pd.Timestamp("2026-12-24 18:28", tz="America/New_York"))
    assert (s.index[-1], s.iloc[-1]) == (pd.Timestamp("2026-12-24"), 42.685)


def test_live_bar_is_replaced_on_the_level_of_the_daily_series():
    s = settlements(bars(ROWS))
    out = apply_settlement(daily([("2026-12-18", 42.746), ("2026-12-21", 41.925), ("2026-12-22", 41.835)]), s)
    assert abs(out["close"].iloc[-1] - 40.977) < 0.02      # what Yahoo shows a day later
    assert out["close"].iloc[-2] == 41.925                 # already settled: untouched


def test_missing_day_is_filled_and_unsettled_day_dropped():
    s = settlements(bars(ROWS[:3] + [("2026-12-22 02:00", 42.1)]))
    out = apply_settlement(daily([("2026-12-18", 42.746), ("2026-12-22", 42.1)]), s)
    assert out.index[-1] == pd.Timestamp("2026-12-21")
    assert abs(out["close"].iloc[-1] - 41.92) < 0.02


def test_without_settlements_nothing_changes():
    d = daily([("2026-12-21", 41.925), ("2026-12-22", 41.835)])
    assert apply_settlement(d, pd.Series(dtype=float)) is d
