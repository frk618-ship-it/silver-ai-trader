from datetime import date

from silver_trader import agent
from silver_trader.market_days import us_market_holidays


def test_forecast_dates_skip_us_holidays():
    days = agent.next_trading_days(date(2026, 12, 18), 5)
    assert date(2026, 12, 25) not in days and days[-1] == date(2026, 12, 28)
    assert agent.next_trading_days(date(2026, 11, 25), 1) == [date(2026, 11, 27)]   # Thanksgiving
    assert date(2026, 4, 3) in us_market_holidays(2026)                             # Good Friday
