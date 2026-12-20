import numpy as np
import pandas as pd

from silver_trader import market


def _h(dates, vals):
    return pd.DataFrame({"close": vals, "volume": 0}, index=pd.DatetimeIndex(dates))


def test_silver_iv_backfills_with_scaled_gvz():
    idx = pd.bdate_range("2021-01-04", periods=300)
    gvz = _h(idx, np.full(300, 20.0))
    vx = _h(idx[200:], np.full(100, 40.0))  # ratio 2.0 over the overlap
    iv = market._silver_iv(idx, {"^VXSLV": vx, "^GVZ": gvz})
    assert np.allclose(iv[:200], 40.0) and np.allclose(iv[200:], 40.0)
    gvz2 = _h(idx, np.r_[np.full(200, 10.0), np.full(100, 20.0)])
    iv2 = market._silver_iv(idx, {"^VXSLV": vx, "^GVZ": gvz2})
    assert np.allclose(iv2[:200], 20.0)  # 10 x ratio 2
    assert np.allclose(market._silver_iv(idx, {}), 30.0)
    assert np.allclose(market._silver_iv(idx, {"^GVZ": gvz}), 36.0)


def test_realized_vol_annualized():
    p = 100 * np.exp(np.cumsum(np.r_[0, np.tile([0.01, -0.01], 50)]))
    rv = market._realized_vol(p, 20)
    assert abs(rv[-1] - 0.01 * np.sqrt(252) * 100) < 1e-6
    assert np.all(np.isfinite(rv))
