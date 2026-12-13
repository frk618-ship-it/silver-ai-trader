"""Non-neural challengers: LightGBM (gradient boosting) and Chronos (pretrained zero-shot forecaster).

Both only support the direct multi-day target ("multi") and expose the same small interface the pipeline
uses on ``SilverModel``: ``predict(X)`` returns the standardized T+1…T+H cumulative log returns, plus
``config`` / ``horizon`` / ``pred_target`` / ``multi_stats`` / ``state_dict`` / ``load_state_dict`` / ``eval``.

· LightGBM: one regressor per horizon day on features summarised from each window (last values, changes
  over the window, recent silver returns and volatility). Training takes seconds.
· Chronos: Amazon's pretrained time-series model, used zero-shot on the silver price inside the window
  (the window length = lookback is its context, so use a long lookback). Nothing is trained; the weights
  are downloaded from Hugging Face on first use. Other factors are not used.
"""
from __future__ import annotations

import inspect
import os
import time

import numpy as np

NON_NEURAL = ("LightGBM", "Chronos")
CHRONOS_MODEL = "amazon/chronos-3-mini"
CHRONOS_MIN_LOOKBACK = 32
LGB_PARAMS = dict(objective="huber", alpha=1.0, learning_rate=0.03, num_leaves=7, min_data_in_leaf=20,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                  deterministic=True, force_row_wise=True, num_threads=1)
LGB_ROUNDS = 300
RETURN_LAGS = (1, 2, 3, 5, 10, 20)


class _MultiOnly:
    """Shared parts: config, horizon, target standardization, no-op eval."""

    zero_shot = False
    uses_factors = True

    def __init__(self, algorithm: str, lookback: int, n_feat: int, units: int, pred_target: str, horizon: int,
                 price_range=None, **extra):
        if pred_target != "multi":
            raise ValueError(f"{algorithm} 只支援「多日報酬率」預測目標")
        if price_range is None:
            raise ValueError(f"{algorithm} 需要價格的正規化範圍")
        self.pred_target = "multi"
        self.horizon = max(1, int(horizon))
        self.price_range = [float(price_range[0]), float(price_range[1])]
        self.multi_stats = None
        self.config = dict(algorithm=algorithm, lookback=int(lookback), n_feat=int(n_feat), units=int(units),
                           pred_target="multi", horizon=self.horizon, price_range=self.price_range, **extra)

    def set_multi_stats(self, mu, sd) -> None:
        self.multi_stats = ([float(v) for v in mu], [float(v) for v in sd])
        self.config["multi_stats"] = [list(self.multi_stats[0]), list(self.multi_stats[1])]

    def eval(self):
        return self

    def _prices(self, X) -> np.ndarray:
        """Silver prices (USD) of each window, from the min–max scaled price column."""
        lo, hi = self.price_range
        return np.maximum(np.asarray(X, dtype=float)[:, :, 0] * (hi - lo) + lo, 1e-9)

    def _standardize(self, r: np.ndarray) -> np.ndarray:
        mu, sd = (np.asarray(v, dtype=float) for v in (self.multi_stats or (np.zeros(self.horizon), np.ones(self.horizon))))
        return ((r - mu) / sd).astype(np.float32)


# ══════════════════════════════════════════════════════════════
# LightGBM
# ══════════════════════════════════════════════════════════════
def window_features(X, prices: np.ndarray) -> np.ndarray:
    """Summarise windows [N, L, F] into a flat table: last values, change over the window and over the last
    5 days, recent log returns of silver and their volatility."""
    X = np.asarray(X, dtype=float)
    L = X.shape[1]
    k5 = min(5, L - 1)
    cols = [X[:, -1, :], X[:, -1, :] - X[:, 0, :]]
    if k5 > 0:
        cols.append(X[:, -1, :] - X[:, -1 - k5, :])
    lp = np.log(prices)
    for k in RETURN_LAGS:
        if k < L:
            cols.append((lp[:, -1] - lp[:, -1 - k])[:, None])
    if L > 2:
        cols.append(np.diff(lp, axis=1).std(axis=1)[:, None])
    return np.concatenate(cols, axis=1)


class LightGBMModel(_MultiOnly):
    def __init__(self, *a, **kw):
        kw.setdefault("rounds", LGB_ROUNDS)
        super().__init__(*a, **kw)
        self.boosters: list = []

    def fit(self, ds, idx, seed: int | None = None, on_epoch=None):
        import lightgbm as lgb

        from .training import TrainResult, _multi_rows

        t0 = time.perf_counter()
        keep, Y = _multi_rows(self, ds, idx)
        if len(keep) == 0:
            raise ValueError("資料不足以建立多日預測的訓練樣本，請增加資料年數或減少預測天數")
        F = window_features(ds.X[keep], self._prices(ds.X[keep]))
        params = {**LGB_PARAMS, "seed": 0 if seed is None else int(seed),
                  "min_data_in_leaf": max(5, min(LGB_PARAMS["min_data_in_leaf"], len(keep) // 10))}
        self.boosters, hist = [], {}
        for h in range(self.horizon):
            data = lgb.Dataset(F, np.ascontiguousarray(Y[:, h]), free_raw_data=False)
            rec = {}
            b = lgb.train(params, data, num_boost_round=int(self.config["rounds"]), valid_sets=[data],
                          valid_names=["train"], callbacks=[lgb.record_evaluation(rec)])
            self.boosters.append(b)
            hist = rec["train"]["huber"]
        res = TrainResult(loss_history=[float(v) for v in hist], epochs_run=len(hist),
                          best_loss=float(min(hist)) if hist else float("inf"),
                          best_epoch=int(np.argmin(hist)) if hist else -1)
        res.seconds = time.perf_counter() - t0
        if on_epoch and hist:
            on_epoch(len(hist) - 1, hist[-1], res)
        return res

    def predict(self, X, batch: int = 0) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if not self.boosters:
            raise RuntimeError("LightGBM 模型還沒有訓練")
        F = window_features(X, self._prices(X))
        return np.stack([b.predict(F) for b in self.boosters], axis=1).astype(np.float32)

    def state_dict(self) -> dict:
        return {"boosters": [b.model_to_string() for b in self.boosters]}

    def load_state_dict(self, state: dict) -> None:
        import lightgbm as lgb

        self.boosters = [lgb.Booster(model_str=s) for s in state.get("boosters", [])]


# ══════════════════════════════════════════════════════════════
# Chronos
# ══════════════════════════════════════════════════════════════
_PIPELINES: dict = {}


def chronos_pipeline(name: str):
    if name not in _PIPELINES:
        # plain HTTPS download (the Xet transfer protocol needs extra hosts that restricted networks may block)
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        import torch
        from chronos import BaseChronosPipeline

        _PIPELINES[name] = BaseChronosPipeline.from_pretrained(name, device_map="cpu", dtype=torch.float32)
    return _PIPELINES[name]


def chronos_median(name: str, series: np.ndarray, horizon: int, batch: int = 256) -> np.ndarray:
    """Median forecast [N, H] for each row of ``series`` [N, L] (prices)."""
    pipe = chronos_pipeline(name)
    # Each window must be forecast on its own. Chronos-2/3 default to cross-learning, which lets the series in a
    # batch inform each other; our batches hold overlapping windows whose later rows contain the earlier rows'
    # future prices, so cross-learning would leak the answers (it inflated T+3 hit rates to ~75-80%).
    kw = {"cross_learning": False} if "cross_learning" in inspect.signature(pipe.predict).parameters else {}
    out = []
    for i in range(0, len(series), batch):
        q, _ = pipe.predict_quantiles([np.asarray(s, dtype=np.float32) for s in series[i:i + batch]],
                                      prediction_length=horizon, quantile_levels=[0.5], **kw)
        out.extend(np.asarray(t, dtype=float).reshape(-1, horizon)[0] for t in q)
    return np.stack(out) if out else np.empty((0, horizon))


class ChronosModel(_MultiOnly):
    zero_shot = True
    uses_factors = False

    def __init__(self, *a, **kw):
        kw.setdefault("chronos_model", CHRONOS_MODEL)
        super().__init__(*a, **kw)
        if self.config["lookback"] < CHRONOS_MIN_LOOKBACK:
            raise ValueError(f"Chronos 以時間窗內的白銀價格為歷史，lookback 至少要 {CHRONOS_MIN_LOOKBACK} 天"
                             f"（目前 {self.config['lookback']}）")
        self.set_multi_stats(np.zeros(self.horizon), np.ones(self.horizon))   # outputs are raw log returns

    def fit(self, ds, idx, seed: int | None = None, on_epoch=None):
        from .training import TrainResult

        return TrainResult(best_loss=float("nan"))     # zero-shot: nothing to train

    def predict(self, X, batch: int = 256) -> np.ndarray:
        P = self._prices(X)
        if len(P) == 0:
            return np.empty((0, self.horizon), dtype=np.float32)
        med = chronos_median(self.config["chronos_model"], P, self.horizon, batch)
        return self._standardize(np.log(np.maximum(med, 1e-9) / P[:, -1:]))

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


def build(algorithm: str, lookback: int, n_feat: int, units: int, pred_target: str, horizon: int = 1, **extra):
    cls = {"LightGBM": LightGBMModel, "Chronos": ChronosModel}[algorithm]
    return cls(algorithm, lookback, n_feat, units, pred_target, horizon, **extra)
