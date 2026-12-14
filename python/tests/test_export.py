"""冠軍模型預測匯出（給貴金屬預警頁使用）。"""
import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fakes  # noqa: E402
from silver_trader import config, export, market, pipeline, storage  # noqa: E402
from silver_trader.config import TrainParams  # noqa: E402
from silver_trader.models import load_model, save_model  # noqa: E402


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SILVER_TRADER_HOME", str(tmp_path / "app"))
    return tmp_path


def _tree(root: Path) -> dict:
    """目錄裡每個檔案的 (大小, 修改時間)，用來確認沒有被改動。"""
    return {str(f.relative_to(root)): (f.stat().st_size, f.stat().st_mtime_ns)
            for f in sorted(root.rglob("*")) if f.is_file()}


def _train_and_backup(monkeypatch, **params):
    gh = fakes.FakeGitHub().install(monkeypatch)
    fakes.install(monkeypatch)
    md = market.load_market()
    pipeline.run(md, TrainParams(epochs=4, **params), config.default_factors(), "train_new")
    storage.backup(storage.GitHubStore("tok", gh.repo), "訓練完成")
    return gh


def test_export_uses_backed_up_champion(monkeypatch, tmp_path):
    gh = fakes.FakeGitHub().install(monkeypatch)
    fakes.install(monkeypatch)
    md = market.load_market()
    p = TrainParams(epochs=4, seed=1, history_years=1.5, pred_target="dual")
    pipeline.run(md, p, config.default_factors(), "train_new")
    storage.backup(storage.GitHubStore("tok", gh.repo), "訓練完成")

    monkeypatch.setenv("SILVER_DATA_TOKEN", "tok")
    monkeypatch.setenv("SILVER_DATA_REPO", gh.repo)
    out_file = tmp_path / "out" / "silver_ai.json"
    app = tmp_path / "app"
    before = _tree(app)
    assert before and export.main(["-o", str(out_file), "--days", "7"]) == 0
    out = json.loads(out_file.read_text(encoding="utf-8"))
    assert out["schema"] == 1 and out["symbol"] == "SI=F"
    assert out["model"]["source"] == "冠軍模型" and out["model"]["algorithm"] == "BiGRU"
    assert out["model"]["champion"] is True and out["model"]["trained_at"]
    assert out["model"]["pred_target"] == "dual" and out["model"]["holdout_da"] is not None
    assert out["model"]["holdout_n"] >= 20 and 0 <= out["model"]["holdout_up"] <= 100
    assert len(out["path"]) == 7
    days = [date.fromisoformat(r["date"]) for r in out["path"]]
    assert all(d.weekday() < 5 for d in days) and days == sorted(days)
    assert all(r["p_up"] is not None and 0 <= r["p_up"] <= 100 for r in out["path"])   # 雙頭模型有方向機率
    assert out["base_price"] > 0 and out["live_quote"]["price"] > 0
    assert 0 < len(out["drivers"]) <= 8
    assert out["model"]["method"] == "recursive" and out["drivers_horizon"] == 1
    # 匯出不可改動 App 自己的資料目錄（模型、紀錄都在暫存目錄裡處理）
    assert _tree(app) == before


def test_export_multi_model(monkeypatch, tmp_path):
    gh = fakes.FakeGitHub().install(monkeypatch)
    fakes.install(monkeypatch)
    md = market.load_market()
    pipeline.run(md, TrainParams(epochs=4, seed=2, pred_target="multi", future_days=5), config.default_factors(), "train_new")
    storage.backup(storage.GitHubStore("tok", gh.repo), "訓練完成")
    out = export.build(days=7, store=storage.GitHubStore("tok", gh.repo), home=tmp_path / "exp")
    m = out["model"]
    assert m["method"] == "direct" and m["horizon"] == 7 and len(out["path"]) == 7 and m["direct_days"] == 5   # T+6, T+7 iterated
    assert m["holdout_da_h"] is not None and out["drivers_horizon"] == 5
    assert m["holdout_n_h"] > 0 and 0 <= m["holdout_up_h"] <= 100
    assert all(r["p_up"] is None for r in out["path"])
    json.dumps(out, allow_nan=False)      # 不能有 NaN（metal_alert 用標準 JSON 讀取）


# metal_alert/silver_ai.py（claude repo）讀取的欄位；改名或移除會讓貴金屬預警頁改回統計模型
CONSUMER_FIELDS = {"schema", "symbol", "source", "app_url", "generated_at", "base_date", "base_price", "path",
                   "drivers", "drivers_horizon"}
CONSUMER_MODEL_FIELDS = {"source", "method", "horizon", "champion", "algorithm", "pred_target", "pred_target_name",
                         "lookback", "n_factors", "trained_at", "holdout_da", "holdout_n", "holdout_up",
                         "holdout_da_h", "holdout_n_h", "holdout_up_h", "placeholder_factors", "scaling",
                         "out_of_range_factors"}


@pytest.mark.parametrize("target", ["multi", "logreturn"])
def test_export_keeps_the_fields_metal_alert_reads(monkeypatch, tmp_path, target):
    gh = _train_and_backup(monkeypatch, seed=3, pred_target=target, future_days=5)
    out = export.build(store=storage.GitHubStore("tok", gh.repo), home=tmp_path / "exp")
    assert CONSUMER_FIELDS <= out.keys() and CONSUMER_MODEL_FIELDS <= out["model"].keys()
    assert out["schema"] == 1 and out["symbol"] == "SI=F"
    assert all({"date", "price"} <= r.keys() for r in out["path"]) and len(out["path"]) == 3
    assert out["model"]["method"] == ("direct" if target == "multi" else "recursive")


def test_export_falls_back_to_latest_model_when_champion_is_unreadable(monkeypatch, tmp_path):
    gh = fakes.FakeGitHub().install(monkeypatch)
    fakes.install(monkeypatch)
    md = market.load_market()
    pipeline.run(md, TrainParams(epochs=4, seed=4, pred_target="multi"), config.default_factors(), "train_new")
    pipeline.champion_path().write_bytes(b"not a model")
    storage.backup(storage.GitHubStore("tok", gh.repo), "冠軍檔損壞")
    out = export.build(store=storage.GitHubStore("tok", gh.repo), home=tmp_path / "exp")
    m = out["model"]
    assert m["champion"] is False and m["source"] == "最近一次訓練的最佳模型"
    # 分數描述的是這次實際載入的模型，而不是資料庫裡的冠軍紀錄
    assert m["trained_at"] is None and m["holdout_da_h"] is not None and len(out["path"]) == 3


def test_export_lists_placeholder_factors(monkeypatch, tmp_path):
    gh = _train_and_backup(monkeypatch, seed=5, pred_target="multi")
    fakes.install(monkeypatch, aux_ok=False)          # 匯出時輔助資料來源全部失敗
    out = export.build(store=storage.GitHubStore("tok", gh.repo), home=tmp_path / "exp")
    ph = out["model"]["placeholder_factors"]
    assert config.FACTOR_NAME["gtrend"] in ph and config.FACTOR_NAME["cotNetPosition"] in ph
    assert config.FACTOR_NAME["goldPrices"] not in ph


def test_predict_refuses_a_model_with_reordered_factors(monkeypatch):
    fakes.install(monkeypatch)
    md = market.load_market()
    pipeline.run(md, TrainParams(epochs=2, seed=6, pred_target="multi"), config.default_factors(), "train_new")
    m, meta = load_model(pipeline.champion_path())
    keys = meta["feature_keys"]
    meta["feature_keys"] = [keys[0], keys[2], keys[1], *keys[3:]]       # 數量相同、順序不同
    save_model(m, pipeline.champion_path(), meta)
    with pytest.raises(RuntimeError, match="名稱或順序"):
        pipeline.run(md, TrainParams(future_days=5), config.default_factors(), "predict")


def test_export_fails_clearly_without_backup(monkeypatch, tmp_path, capsys):
    gh = fakes.FakeGitHub().install(monkeypatch)
    fakes.install(monkeypatch)
    monkeypatch.setenv("SILVER_DATA_TOKEN", "tok")
    monkeypatch.setenv("SILVER_DATA_REPO", gh.repo)
    assert export.main(["-o", str(tmp_path / "x.json")]) == 1
    assert "還沒有備份" in capsys.readouterr().err


def test_training_saves_scaling_fitted_on_training_rows_only(monkeypatch):
    from silver_trader.dataset import build_dataset, split_holdout
    fakes.install(monkeypatch)
    md = market.load_market()
    p = TrainParams(epochs=2, seed=7, pred_target="multi")
    pipeline.run(md, p, config.default_factors(), "train_new")
    _, meta = load_model(pipeline.champion_path())
    lo, hi = meta["scalers"]["price"]
    frame = md.recent(p.history_years).frame
    ds = build_dataset(frame, p.lookback, config.default_factors())
    train_end, hold = split_holdout(len(ds.X))
    assert hold > 0
    train_prices = frame["price"].to_numpy()[: ds.target_idx[train_end - 1] + 1]
    assert (lo, hi) == (pytest.approx(train_prices.min()), pytest.approx(train_prices.max()))
    assert set(meta["scalers"]) == set(meta["feature_keys"])


def test_export_reuses_saved_scaling_and_flags_new_highs(monkeypatch, tmp_path):
    gh = _train_and_backup(monkeypatch, seed=8, pred_target="multi")
    real = market.load_market

    def surged():
        md = real()
        md.frame.loc[md.frame.index[-3:], "price"] *= 1.8       # 白銀創新高，超出訓練時的範圍
        return md
    monkeypatch.setattr(market, "load_market", surged)
    out = export.build(store=storage.GitHubStore("tok", gh.repo), home=tmp_path / "exp")
    assert out["model"]["scaling"] == "frozen"
    assert config.FACTOR_NAME["price"] in out["model"]["out_of_range_factors"]
    json.dumps(out, allow_nan=False)


def test_old_models_without_saved_scaling_still_predict(monkeypatch, tmp_path):
    gh = fakes.FakeGitHub().install(monkeypatch)
    fakes.install(monkeypatch)
    md = market.load_market()
    pipeline.run(md, TrainParams(epochs=2, seed=9, pred_target="multi"), config.default_factors(), "train_new")
    for path in (pipeline.champion_path(), pipeline.best_path()):
        m, meta = load_model(path)
        meta.pop("scalers")
        save_model(m, path, meta)
    storage.backup(storage.GitHubStore("tok", gh.repo), "舊模型")
    out = export.build(store=storage.GitHubStore("tok", gh.repo), home=tmp_path / "exp")
    assert out["model"]["scaling"] == "refit" and out["model"]["out_of_range_factors"] == []
    assert len(out["path"]) == 3


def test_command_line_training_switches_to_a_three_day_model(monkeypatch, tmp_path):
    from silver_trader import train as train_cli
    gh = _train_and_backup(monkeypatch, seed=10, pred_target="multi", future_days=5)
    store = storage.GitHubStore("tok", gh.repo)
    out = train_cli.train({"future_days": 3, "epochs": 3, "seed": 11}, store=store, home=tmp_path / "train")
    assert out["restored"] and out["basis"] == "現任冠軍" and out["params"]["future_days"] == 3
    # T+3 和 T+5 不是同一個問題：視為沒有冠軍，新模型直接上任
    assert out["promoted"] and out["champion_before"] is None and out["uploaded"]
    assert out["challenger"]["horizon"] == 3
    exp = export.build(store=store, home=tmp_path / "exp")
    assert exp["model"]["horizon"] == 3 and len(exp["path"]) == 3 and exp["model"]["scaling"] == "frozen"
    assert exp["model"]["champion"] is True
