"""LightGBM and Chronos challengers: same interface as the neural models, champion comparison across lookbacks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fakes  # noqa: E402
from silver_trader import agent, config, market, pipeline, tabular  # noqa: E402
from silver_trader.config import TrainParams  # noqa: E402
from silver_trader.dataset import build_dataset  # noqa: E402
from silver_trader.models import build_model, load_model, save_model  # noqa: E402
from silver_trader.predict import factor_influence, forecast, score_holdout  # noqa: E402
from silver_trader.training import new_model, train_model  # noqa: E402


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SILVER_TRADER_HOME", str(tmp_path))


@pytest.fixture
def fake_chronos(monkeypatch):
    """Offline stand-in for the pretrained model: drift-continuation of the last 5 days."""
    calls = []

    def median(name, series, horizon, batch=256):
        calls.append((name, series.shape))
        step = (np.log(series[:, -1]) - np.log(series[:, -6])) / 5
        return series[:, -1:] * np.exp(step[:, None] * np.arange(1, horizon + 1))

    monkeypatch.setattr(tabular, "chronos_median", median)
    return calls


def _frame(n=260, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    price = 30 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    d = {k: price * (1 + 0.05 * i) + rng.normal(0, 0.1, n) for i, k in enumerate(config.FACTOR_KEYS)}
    return pd.DataFrame(d, index=idx)


def test_non_neural_models_only_support_multi():
    for algo in ("LightGBM", "Chronos"):
        with pytest.raises(ValueError, match="多日報酬率"):
            build_model(algo, 40, 5, 16, "price", price_range=[1, 2])


def test_chronos_needs_a_long_lookback():
    with pytest.raises(ValueError, match="lookback"):
        build_model("Chronos", 10, 5, 16, "multi", horizon=3, price_range=[1, 2])


def test_lightgbm_trains_forecasts_and_roundtrips(tmp_path):
    ds = build_dataset(_frame(), 20, config.default_factors())
    p = TrainParams(algorithm="LightGBM", lookback=20, future_days=3, seed=1)
    m = new_model(p, ds)
    res = train_model(m, ds, p, np.arange(180))
    assert res.epochs_run == tabular.LGB_ROUNDS and res.loss_history[-1] < res.loss_history[0]
    assert len(m.boosters) == 3 and m.multi_stats is not None
    out = m.predict(ds.X[:7])
    assert out.shape == (7, 3) and np.isfinite(out).all()
    fc = forecast(m, ds, 5)
    assert len(fc.prices) == 5 and fc.direct_days == 3 and np.isfinite(fc.prices).all()   # T+4, T+5 iterated
    save_model(m, tmp_path / "m.pt", {"a": 1})
    m2, meta = load_model(tmp_path / "m.pt")          # weights_only load: boosters are stored as text
    assert meta == {"a": 1} and m2.config["algorithm"] == "LightGBM"
    np.testing.assert_allclose(m2.predict(ds.X[:7]), out, rtol=1e-6)
    s = score_holdout(m, ds, 180)
    assert s["horizon"] == 3 and 0 <= s["holdout_da_h"] <= 100
    assert len(factor_influence(m, ds)) == ds.n_features - 1
    # same seed → same model
    m3 = new_model(p, ds)
    train_model(m3, ds, p, np.arange(180))
    np.testing.assert_allclose(m3.predict(ds.X[:7]), out)


def test_chronos_zero_shot_predicts_log_returns_from_the_window(tmp_path, fake_chronos):
    f = _frame()
    ds = build_dataset(f, 40, config.default_factors())
    p = TrainParams(algorithm="Chronos", lookback=40, future_days=3)
    m = new_model(p, ds)
    res = train_model(m, ds, p, np.arange(150))
    assert res.epochs_run == 0 and m.zero_shot
    fc = forecast(m, ds, 3)
    last = f["price"].to_numpy()[-6:]
    step = np.log(last[-1] / last[0]) / 5
    np.testing.assert_allclose(fc.prices, last[-1] * np.exp(step * np.arange(1, 4)), rtol=1e-5)
    assert fake_chronos[-1] == (tabular.CHRONOS_MODEL, (1, 40))        # context = the lookback window
    assert factor_influence(m, ds) == {}                              # price only
    save_model(m, tmp_path / "c.pt")
    m2, _ = load_model(tmp_path / "c.pt")
    np.testing.assert_allclose(forecast(m2, ds, 3).prices, fc.prices)


def test_champion_with_another_lookback_is_still_compared(monkeypatch, fake_chronos):
    """A Chronos challenger (lookback 40) must face the LSTM champion (lookback 10) on the same target dates."""
    fakes.install(monkeypatch)
    md = market.load_market()
    r1 = pipeline.run(md, TrainParams(algorithm="LSTM", epochs=3, seed=1, layers=16), config.default_factors(), "train_new")
    assert r1.promoted
    r2 = pipeline.run(md, TrainParams(algorithm="Chronos", lookback=40), config.default_factors(), "train_new")
    assert r2.champion is not None and "holdout_da_h" in r2.champion
    assert r2.champion["holdout_n_h"] == r2.challenger["holdout_n_h"]
    assert "視為無冠軍" not in " ".join(r2.messages)
    # the verdict really compared the two scores
    ok, why = agent.should_promote(r2.champion, r2.challenger)
    assert ok == r2.promoted and why == r2.verdict


def test_pipeline_lightgbm_end_to_end_and_predict_mode(monkeypatch):
    fakes.install(monkeypatch)
    md = market.load_market()
    r = pipeline.run(md, TrainParams(algorithm="LightGBM", lookback=20, seed=2), config.default_factors(), "train_new")
    assert r.promoted and len(r.future_prices) == 3 and r.train.epochs_run == tabular.LGB_ROUNDS
    r2 = pipeline.run(md, TrainParams(), config.default_factors(), "predict")
    assert r2.params.algorithm == "LightGBM" and r2.params.lookback == 20
    np.testing.assert_allclose(r2.future_prices, r.future_prices, rtol=1e-6)


def test_chronos_forecasts_each_window_on_its_own(monkeypatch):
    """Overlapping windows in one batch hold each other's future prices: cross-learning must be off."""
    seen = {}

    class Pipe:
        def predict(self, inputs, prediction_length=None, cross_learning=True):
            pass

        def predict_quantiles(self, inputs, prediction_length=None, quantile_levels=None, **kw):
            seen.update(kw)
            return [np.ones((1, prediction_length, 1)) * s[-1] for s in inputs], None

    monkeypatch.setitem(tabular._PIPELINES, "fake", Pipe())
    out = tabular.chronos_median("fake", np.full((3, 40), 2.0), 3)
    assert seen == {"cross_learning": False} and out.shape == (3, 3)


def _cycle_frame(n=700, noise=0.0, seed=0):
    """Smooth price cycles: the T+3 direction follows from the recent trend."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    price = 30 * np.exp(0.15 * np.sin(np.arange(n) / 12) + np.cumsum(rng.normal(0, noise, n)))
    d = {k: price * (1 + 0.05 * i) for i, k in enumerate(config.FACTOR_KEYS)}
    return pd.DataFrame(d, index=idx)


@pytest.mark.strict_promotion
def test_rolling_backtest_finds_real_skill_and_rejects_noise():
    from silver_trader.training import rolling_eval

    p = TrainParams(algorithm="LightGBM", lookback=20, future_days=3, seed=1)
    skill = rolling_eval(_cycle_frame(), p, config.default_factors())
    assert skill["roll_da"] > 85 and skill["roll_p"] < 1e-6 and len(skill["roll_folds"]) == 4
    # promotion is on price: the model's T+3 error is well below "price unchanged"
    assert skill["roll_mape"] < 0.7 * skill["roll_naive_mape"] and skill["roll_mape_p"] < 1e-3
    assert all("mape" in f and "naive_mape" in f for f in skill["roll_folds"])
    assert agent.should_promote(None, skill)[0]
    noise = rolling_eval(_frame(700, seed=3), p, config.default_factors())     # random walk
    assert noise["roll_n_eff"] >= 30 and noise["roll_p"] > 0.05 and noise["roll_mape_p"] > 0.05
    assert not agent.should_promote(None, noise)[0]


def test_rolling_blocks_share_target_dates_across_lookbacks():
    from silver_trader.training import rolling_eval

    f = _cycle_frame(noise=0.01)
    a = rolling_eval(f, TrainParams(algorithm="LightGBM", lookback=10, seed=1), config.default_factors(), folds=3)
    b = rolling_eval(f, TrainParams(algorithm="LightGBM", lookback=40, seed=1), config.default_factors(), folds=3)
    assert [(x["start"], x["end"], x["n"]) for x in a["roll_folds"]] == [(x["start"], x["end"], x["n"]) for x in b["roll_folds"]]
    assert a["roll_n"] == b["roll_n"] and a["roll_n_eff"] == a["roll_n"] // 3


def test_rolling_training_never_sees_the_block(monkeypatch):
    """Every fold trains only on samples whose T+H targets end before the block starts."""
    from silver_trader import training

    seen = []
    real = training.train_model

    def spy(model, ds, p, idx=None, **kw):
        keep, _ = training._multi_rows(model, ds, np.asarray(idx))      # the rows actually fitted
        seen.append((int(ds.target_idx[keep].max()) + model.horizon - 1, ds))
        return real(model, ds, p, idx, **kw)

    monkeypatch.setattr(training, "train_model", spy)
    f = _cycle_frame(noise=0.01)
    r = training.rolling_eval(f, TrainParams(algorithm="LightGBM", lookback=20, seed=1), config.default_factors(), folds=3)
    for (last_target, ds), fold in zip(seen, r["roll_folds"]):
        start = f.index.get_loc(pd.Timestamp(fold["start"]))
        assert last_target < start                                       # every T+H label ends before the block
        assert ds.price_scaler.max == pytest.approx(f["price"].iloc[:start].max())   # scaling: earlier rows only
