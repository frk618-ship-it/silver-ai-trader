"""COT positioning factors, factor switches of saved models and the training CLI's --factors spec."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from silver_trader import config, market, sources  # noqa: E402
from silver_trader.train import apply_factor_spec  # noqa: E402


class _Resp:
    def __init__(self, rows):
        self._rows = rows

    def json(self):
        return self._rows


def _cot_rows():
    return [{"report_date_as_yyyy_mm_dd": f"2026-12-{d:02d}T00:00:00.000", "m_money_positions_long_all": str(lg),
             "m_money_positions_short_all": "1000", "open_interest_all": "10000"}
            for d, lg in ((1, 3000), (8, 2000))]


def test_cot_is_indexed_by_availability_and_filtered_by_contract(monkeypatch):
    urls = []

    def get(url, timeout=12.0, headers=None, session=None):
        urls.append(url)
        return _Resp(_cot_rows())

    monkeypatch.setattr(sources, "http_get", get)
    r = sources.fetch_cot()
    assert r.real and "084691" in urls[0] and "MICRO" not in urls[0]
    # Tuesday 12/08 report is published Friday 12/11 after the close: first usable on Tuesday 12/15
    assert list(r.series.index) == [pd.Timestamp("2026-12-08"), pd.Timestamp("2026-12-15")]
    assert r.series.iloc[-1] == 1000 and r.extra["oi"].iloc[-1] == 10000


def test_cot_report_does_not_leak_into_earlier_days(monkeypatch):
    monkeypatch.setattr(sources, "http_get", lambda *a, **k: _Resp(_cot_rows()))
    cot = sources.fetch_cot()
    idx = pd.bdate_range("2026-12-07", "2026-12-16")
    pct, chg = market._cot_share(cot)
    col = pd.Series(market._ffill_on(idx, pct, 0.0, seed_first=True), index=idx)
    assert (col[:"2026-12-14"] == 20.0).all()     # still the 12/01 report (net 2000 / OI 10000)
    assert (col["2026-12-15":] == 10.0).all()     # 12/08 report from its release
    assert chg is not None and chg.empty          # fewer than 5 reports: no 4-week change yet


def test_cot_share_four_week_change():
    d = pd.date_range("2026-01-06", periods=6, freq="7D")
    cot = sources.AuxResult(pd.Series([1000, 2000, 3000, 4000, 5000, 6000.0], index=d), "x", True,
                            extra={"oi": pd.Series(10000.0, index=d)})
    pct, chg = market._cot_share(cot)
    assert list(pct) == [10, 20, 30, 40, 50, 60]
    assert list(chg) == [40, 40]


def test_cot_share_without_open_interest():
    cot = sources.AuxResult(pd.Series([1.0], index=[pd.Timestamp("2026-01-06")]), "x", True)
    assert market._cot_share(cot) == (None, None)


def test_saved_model_factors_leave_new_factors_off():
    old = {k: True for k in config.OPTIONAL_FACTOR_KEYS if not k.startswith("cotNet") or k == "cotNetPosition"}
    f = config.model_factors(old)
    assert f["cotNetPosition"] and not f["cotNetPctOi"] and not f["cotNetChange4w"]
    assert config.model_factors({}) == config.default_factors()
    assert config.model_factors(None)["cotNetPctOi"]


def test_factor_spec():
    base = {k: False for k in config.OPTIONAL_FACTOR_KEYS} | {"goldPrices": True, "rsiPrices": True}
    add = apply_factor_spec(base, "+cotNetPctOi, +cotNetChange4w,-rsiPrices")
    assert add["goldPrices"] and add["cotNetPctOi"] and add["cotNetChange4w"] and not add["rsiPrices"]
    exact = apply_factor_spec(base, "cotNetPosition,dxyPrices")
    assert [k for k, v in exact.items() if v] == ["dxyPrices", "cotNetPosition"]
    assert all(apply_factor_spec(base, "all").values())
    assert apply_factor_spec(base, "") == base
    with pytest.raises(ValueError, match="未知"):
        apply_factor_spec(base, "+nope")
    with pytest.raises(ValueError, match="混用"):
        apply_factor_spec(base, "+goldPrices,dxyPrices")


def test_frame_has_cot_share_columns(monkeypatch):
    import fakes
    fakes.install(monkeypatch)
    md = market.load_market()
    f = md.frame
    assert {"cotNetPctOi", "cotNetChange4w"} <= set(f.columns)
    assert f["cotNetPctOi"].between(-100, 100).all() and np.isfinite(f["cotNetChange4w"]).all()
    assert f["cotNetPctOi"].nunique() > 1


def test_cli_passes_history_years_and_factors(monkeypatch):
    from silver_trader import train as train_cli
    seen = {}

    def fake_train(overrides, upload=True, factor_spec=None, **kw):
        seen.update(overrides=overrides, upload=upload, factor_spec=factor_spec, **kw)
        return {}

    monkeypatch.setattr(train_cli, "train", fake_train)
    assert train_cli.main(["--history-years", "3", "--factors", "+cotNetPctOi", "--no-upload"]) == 0
    assert seen["overrides"]["history_years"] == 3.0 and seen["factor_spec"] == "+cotNetPctOi"
    assert seen["upload"] is False and seen["overrides"]["algorithm"] is None


def test_momentum_factors_are_past_log_returns(monkeypatch):
    import fakes
    fakes.install(monkeypatch)
    f = market.load_market().frame
    lp = np.log(f["price"].to_numpy())
    for k, n in (("mom21", 21), ("mom63", 63), ("mom126", 126), ("mom252", 252)):
        col = f[k].to_numpy()
        np.testing.assert_allclose(col[n:], lp[n:] - lp[:-n], rtol=1e-9, atol=1e-12)   # only past prices
        assert (col[:n] == 0).all()
    assert config.model_factors({"goldPrices": True})["mom252"] is False       # older models never used them


def test_real_rate_flow_and_industrial_factors(monkeypatch):
    import fakes
    fakes.install(monkeypatch)
    f = market.load_market().frame
    for k in ("tipsChange20", "slvFlow20", "copperGoldRatio", "copperMom63"):
        assert k in f.columns and np.isfinite(f[k]).all()
    tips = f["tipsYield"].to_numpy()
    assert np.allclose(f["tipsChange20"].to_numpy()[20:], tips[20:] - tips[:-20])
    assert f["slvFlow20"].between(-1, 1).all() and (f["slvFlow20"].to_numpy()[:20] == 0).all()
    cu, au = f["copperPrices"].to_numpy(), f["goldPrices"].to_numpy()
    assert np.allclose(f["copperGoldRatio"].to_numpy(), cu / au * 1000)
    assert np.allclose(f["copperMom63"].to_numpy()[63:], np.log(cu[63:] / cu[:-63]))


def test_money_flow_signs():
    up = market._money_flow(np.arange(1.0, 31.0), np.full(30, 100.0), 20)
    assert up[-1] == pytest.approx(1.0) and up[5] == 0.0
    down = market._money_flow(np.arange(30.0, 0.0, -1), np.full(30, 100.0), 20)
    assert down[-1] == pytest.approx(-1.0)


def test_new_factors_are_off_for_saved_models():
    old = {k: True for k in config.OPTIONAL_FACTOR_KEYS[:24]}
    f = config.model_factors(old)
    assert not any(f[k] for k in ("tipsChange20", "slvFlow20", "copperGoldRatio", "copperMom63"))
    add = apply_factor_spec(old, "+tipsYield,+tipsChange20,+slvFlow20,+copperGoldRatio,+copperMom63")
    assert all(add[k] for k in ("tipsYield", "tipsChange20", "slvFlow20", "copperGoldRatio", "copperMom63"))
