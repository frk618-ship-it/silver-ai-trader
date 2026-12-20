import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import fakes  # noqa: E402
from silver_trader import agent, config, market, search  # noqa: E402
from silver_trader import train as train_cli  # noqa: E402
from silver_trader.config import SearchConfig, TrainParams  # noqa: E402
from silver_trader.dataset import build_dataset  # noqa: E402
from silver_trader.models import build_model, load_model, save_model  # noqa: E402
from silver_trader.training import rolling_eval  # noqa: E402


def _frame(prices):
    idx = pd.bdate_range("2020-01-01", periods=len(prices))
    return pd.DataFrame({"price": prices}, index=idx)


def test_vol_targets_are_future_and_past_realized_vol():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 60)
    prices = 30 * np.exp(np.concatenate([[0], np.cumsum(r)]))
    ds = build_dataset(_frame(prices), 5, {})
    fut, past = ds.vol_targets(4)
    i = 10
    t = ds.target_idx[i]
    lr = np.diff(np.log(prices))
    assert np.exp(fut[i]) == pytest.approx(np.sqrt(np.mean(lr[t - 1:t + 3] ** 2)))
    assert np.exp(past[i]) == pytest.approx(np.sqrt(np.mean(lr[t - 5:t - 1] ** 2)))
    assert np.isnan(fut[-1])          # the last rows have no complete future window


@pytest.mark.parametrize("algo", ["BiGRU", "LSTM", "Transformer", "TimesFM"])
@pytest.mark.parametrize("depth", [1, 3])
def test_depth_changes_the_network_and_round_trips(tmp_path, algo, depth):
    m = build_model(algo, 12, 5, 16, "vol", horizon=4, depth=depth)
    m.set_multi_stats([-4.0], [0.3])
    assert m.config["depth"] == depth and m.horizon == 4
    save_model(m, tmp_path / "m.pt")
    m2, _ = load_model(tmp_path / "m.pt")
    x = torch.randn(3, 12, 5)
    m.eval()
    assert torch.allclose(m(x), m2(x)) and m2.config["depth"] == depth and m2.multi_stats == m.multi_stats


def test_default_depth_keeps_old_weights_loadable(tmp_path):
    m = build_model("Transformer", 12, 5, 16, "multi", horizon=3)
    cfg = dict(m.config)
    cfg.pop("depth")                  # a model file saved before depth existed
    torch.save({"config": cfg, "state": m.state_dict(), "meta": {}}, tmp_path / "old.pt")
    m2, _ = load_model(tmp_path / "old.pt")
    assert m2.config["depth"] == 1


@pytest.mark.strict_promotion
def test_vol_promotion_needs_to_beat_the_naive_guess():
    base = {"roll_target": "vol", "roll_horizon": 20, "roll_n_eff": 50, "roll_win": 70.0}
    ok, why = agent.should_promote(None, {**base, "roll_err": 20.0, "roll_naive_err": 30.0, "roll_p": 0.01})
    assert ok and "顯著勝出" in why
    ok, why = agent.should_promote(None, {**base, "roll_err": 29.0, "roll_naive_err": 30.0, "roll_p": 0.3})
    assert not ok and "沿用前 20 日波動" in why
    ok, _ = agent.should_promote(None, {**base, "roll_n_eff": 10, "roll_err": 20.0, "roll_naive_err": 30.0, "roll_p": 0.01})
    assert not ok


def test_rolling_vol_and_restricted_search(monkeypatch):
    fakes.install(monkeypatch)
    frame = market.load_market().frame
    p = TrainParams(pred_target="vol", future_days=5, epochs=3, seed=1, lookback=10)
    roll = rolling_eval(frame, p, config.default_factors(), folds=2)
    assert roll["roll_target"] == "vol" and roll["roll_n_eff"] > 0 and np.isfinite(roll["roll_err"])
    cfg = SearchConfig(metric="loss", max_trials=3, search_epochs=2, max_samples=None, seed=0, keys=["lr", "depth"])
    trials = search.run_search(frame, p, config.default_factors(), cfg)
    assert len(trials) == 3
    for t in trials:
        assert t.params.lr in search.SPACE["lr"] and t.params.depth in search.SPACE["depth"]
        assert t.params.lookback == 10 and t.params.pred_target == "vol"   # everything else stays put
    assert len({(t.params.lr, t.params.depth) for t in trials}) == 3


def test_cli_passes_search_options(monkeypatch):
    seen = {}
    monkeypatch.setattr(train_cli, "train", lambda overrides, **kw: seen.update(overrides=overrides, **kw) or {})
    assert train_cli.main(["--pred-target", "vol", "--search-trials", "6", "--lr", "0.002", "--no-upload"]) == 0
    assert seen["search_trials"] == 6 and seen["search_keys"] == ["lr", "depth"]
    assert seen["overrides"]["pred_target"] == "vol" and seen["overrides"]["lr"] == 0.002


def test_vol_change_model_is_based_on_past_vol(tmp_path):
    from silver_trader.predict import vol_daily

    m = build_model("BiGRU", 10, 1, 8, "vol", horizon=5, depth=1)
    m.set_vol_residual(True)
    m.set_multi_stats([0.0], [1.0])
    torch.nn.init.zeros_(m.head.weight)
    torch.nn.init.zeros_(m.head.bias)
    save_model(m, tmp_path / "m.pt")
    m2, _ = load_model(tmp_path / "m.pt")
    assert m2.vol_residual
    X = np.random.default_rng(0).normal(size=(3, 10, 1)).astype(np.float32)
    past = np.log([0.01, 0.02, 0.03])
    assert np.allclose(vol_daily(m2, X, past), [0.01, 0.02, 0.03], atol=1e-6)   # zero change = naive guess
    with pytest.raises(ValueError):
        vol_daily(m2, X)
    assert not build_model("BiGRU", 10, 1, 8, "multi", horizon=5).config.get("vol_residual")


def test_live_past_vol_uses_the_last_h_returns():
    prices = 30 * np.exp(np.cumsum(np.r_[0, np.tile([0.02, -0.02], 30)]))
    ds = build_dataset(_frame(prices), 5, {})
    assert np.exp(ds.live_past_vol(5)) == pytest.approx(0.02)


@pytest.mark.strict_promotion
def test_rolling_vol_change_model(monkeypatch):
    fakes.install(monkeypatch)
    frame = market.load_market().frame
    p = TrainParams(pred_target="vol", future_days=5, epochs=3, seed=1, lookback=10, vol_residual=True)
    roll = rolling_eval(frame, p, {"rv20": True}, folds=2)
    assert roll["roll_n_eff"] > 0 and np.isfinite(roll["roll_err"])


def test_cli_vol_residual_flag(monkeypatch):
    seen = {}
    monkeypatch.setattr(train_cli, "train", lambda overrides, **kw: seen.update(overrides=overrides) or {})
    train_cli.main(["--pred-target", "vol", "--vol-residual", "--no-upload"])
    assert seen["overrides"]["vol_residual"] is True
    train_cli.main(["--pred-target", "vol", "--no-upload"])
    assert seen["overrides"]["vol_residual"] is None


def test_change_model_ignores_price_and_clips_to_training_range(tmp_path):
    from silver_trader.predict import vol_log

    m = build_model("BiGRU", 10, 3, 8, "vol", horizon=5, depth=1)
    m.set_vol_residual(True)
    m.set_multi_stats([0.0], [1.0])
    x = torch.rand(4, 10, 3)
    x2 = x.clone()
    x2[..., 0] = 7.0                                       # a record price level changes nothing
    m.eval()
    assert torch.allclose(m(x), m(x2))
    torch.nn.init.zeros_(m.head.weight)
    torch.nn.init.constant_(m.head.bias, 50.0)            # a runaway output
    m.set_vol_zrange(-2.0, 1.5)
    save_model(m, tmp_path / "m.pt")
    m2, _ = load_model(tmp_path / "m.pt")
    assert np.allclose(vol_log(m2, x.numpy(), np.zeros(4)), 1.5)


def test_ratio_factors_are_finite(monkeypatch):
    fakes.install(monkeypatch)
    frame = market.load_market().frame
    for k in ("ivRvRatio", "rvRatio"):
        assert np.isfinite(frame[k]).all()


def test_cli_layers(monkeypatch):
    seen = {}
    monkeypatch.setattr(train_cli, "train", lambda overrides, **kw: seen.update(overrides=overrides) or {})
    train_cli.main(["--layers", "32", "--no-upload"])
    assert seen["overrides"]["layers"] == 32


def test_vol_block_uses_the_model_horizon():
    from types import SimpleNamespace

    from silver_trader import export

    prices = 30 * np.exp(np.cumsum(np.r_[0, np.full(10, 0.01), np.tile([0.03, -0.03], 3)]))
    md = SimpleNamespace(frame=_frame(prices))
    r = SimpleNamespace(params=TrainParams(future_days=20), vol_daily=0.02, challenger={})
    v = export._vol_block(r, md, 5)
    assert v["horizon"] == 5 and v["naive_daily"] == pytest.approx(0.03, rel=1e-6)
