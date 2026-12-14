"""損失函數與訓練迴圈。"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .config import TrainParams
from .dataset import Dataset
from .models import SilverModel, build_model


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ══════════════════════════════════════════════════════════════
# 損失函數
# ══════════════════════════════════════════════════════════════
def directional_huber(pred, y, prev, alpha: float, delta: float):
    """(1-α)·Huber + α·方向懲罰。

    與 HTML 版的差別：HTML 版拿「同一個 batch 裡相鄰的樣本」當前一日，
    但訓練時 batch 會被打亂，相鄰樣本其實不是前一天。這裡改用每個樣本
    真正的前一日價格（正規化後），方向懲罰才名副其實。
    """
    hub = F.huber_loss(pred, y, delta=delta)
    if alpha <= 0:
        return hub
    pen = torch.relu(-(y - prev) * (pred - prev)).mean()
    return (1 - alpha) * hub + alpha * pen


def compute_loss(out, y, prev, target: str, p: TrainParams):
    if target == "direction":
        return F.binary_cross_entropy_with_logits(out, y)
    if target == "dual":
        price = F.huber_loss(out[:, :1], y[:, :1], delta=p.huber_delta)
        bce = F.binary_cross_entropy_with_logits(out[:, 1:], y[:, 1:])
        return price + p.directional_lambda * bce
    if target in ("logreturn", "multi"):
        return F.huber_loss(out, y, delta=p.huber_delta)
    return directional_huber(out, y, prev, p.directional_lambda, p.huber_delta)


# ══════════════════════════════════════════════════════════════
# 訓練
# ══════════════════════════════════════════════════════════════
@dataclass
class TrainResult:
    loss_history: list[float] = field(default_factory=list)
    best_loss: float = float("inf")
    best_epoch: int = -1
    epochs_run: int = 0
    stopped_early: bool = False
    stopped_by_user: bool = False
    seconds: float = 0.0

    @property
    def epochs_per_sec(self) -> float:
        return self.epochs_run / self.seconds if self.seconds > 0 else 0.0


EpochCallback = Callable[[int, float, "TrainResult"], None]


def train_model(model: SilverModel, ds: Dataset, p: TrainParams, idx: np.ndarray | None = None,
                epochs: int | None = None, on_epoch: EpochCallback | None = None,
                should_stop: Callable[[], bool] | None = None, patience: int | None = None,
                restore_best: bool = True) -> TrainResult:
    """以 Adam 訓練；記錄每 epoch 的 loss，結束時套回最佳權重。"""
    idx = np.arange(len(ds.X)) if idx is None else np.asarray(idx)
    if not isinstance(model, torch.nn.Module):          # LightGBM / Chronos (tabular.py)
        return model.fit(ds, idx, seed=p.seed, on_epoch=on_epoch)
    epochs = p.epochs if epochs is None else epochs
    patience = p.early_stop_patience if patience is None else patience
    target = model.pred_target
    if target == "multi":
        idx, Ynp = _multi_rows(model, ds, idx)
        if len(idx) == 0:
            raise ValueError("資料不足以建立多日預測的訓練樣本，請增加資料年數或減少預測天數")
    else:
        Ynp = ds.target_array(target)[idx]
    X = torch.as_tensor(ds.X[idx])
    Y = torch.as_tensor(Ynp, dtype=torch.float32)
    prev = torch.as_tensor(ds.norm_price(ds.prev_prices[idx]), dtype=torch.float32)[:, None]
    n = len(X)
    bs = max(1, min(p.batch_size, n))
    opt = torch.optim.Adam(model.parameters(), lr=p.lr)
    res = TrainResult()
    best_state = None
    since = 0
    t0 = time.perf_counter()
    for ep in range(epochs):
        if should_stop and should_stop():
            res.stopped_by_user = True
            break
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = compute_loss(model(X[b]), Y[b], prev[b], target, p)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        ep_loss = tot / n
        res.loss_history.append(ep_loss)
        res.epochs_run = ep + 1
        if ep_loss < res.best_loss - 1e-9:
            res.best_loss, res.best_epoch = ep_loss, ep
            best_state = copy.deepcopy(model.state_dict())
            since = 0
        else:
            since += 1
        res.seconds = time.perf_counter() - t0
        if on_epoch:
            on_epoch(ep, ep_loss, res)
        if patience and since >= patience:
            res.stopped_early = True
            break
    res.seconds = time.perf_counter() - t0
    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return res


def _multi_rows(model: SilverModel, ds: Dataset, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """直接多日目標的訓練列。

    · 剔除「目標日期超出這批訓練資料」的樣本：否則 T+H 的答案會落在保留集（或下一個驗證折）裡，
      等於偷看答案。
    · 標準化的平均與標準差只用訓練列計算，並存進模型（預測時用同一個尺度還原）。
    """
    H = model.horizon
    idx = np.asarray(idx)
    if len(idx) == 0:
        return idx, np.empty((0, H), dtype=np.float32)
    raw, _, _ = ds.multi_targets(H, stats=(np.zeros(H), np.ones(H)))
    keep = idx[(idx + H - 1 <= idx.max()) & ~np.isnan(raw[idx]).any(axis=1)]
    if model.multi_stats is None:
        r = raw[keep]
        mu = r.mean(axis=0) if len(r) else np.zeros(H)
        sd = r.std(axis=0) if len(r) else np.ones(H)
        sd = np.where(sd > 0, sd, 1.0)
        model.set_multi_stats(mu, sd)
    mu, sd = (np.asarray(v) for v in model.multi_stats)
    return keep, ((raw[keep] - mu) / sd).astype(np.float32)


def new_model(p: TrainParams, ds: Dataset) -> SilverModel:
    set_seed(p.seed)
    return build_model(p.algorithm, p.lookback, ds.n_features, p.layers, p.pred_target, horizon=p.future_days,
                       price_range=[ds.price_scaler.min, ds.price_scaler.max])


def walk_forward_cv(ds: Dataset, p: TrainParams, on_fold: Callable[[int, int, str], None] | None = None,
                    should_stop: Callable[[], bool] | None = None) -> dict:
    """時序前推交叉驗證：第 i 折用「之前所有資料」訓練、下一段測試。

    與 HTML 版的差別：HTML 版的 K-Fold 會拿未來資料訓練、去測過去，
    在時間序列上會高估表現；這裡改為只往前推。
    """
    from .predict import direction_accuracy, mape, model_prices

    k = max(2, p.k_folds)
    n = len(ds.X)
    edges = np.linspace(0, n, k + 2).astype(int)
    folds = []
    for i in range(k):
        tr = np.arange(0, edges[i + 1])
        te = np.arange(edges[i + 1], edges[i + 2])
        if len(tr) < 30 or len(te) < 5:
            continue
        if should_stop and should_stop():
            break
        if on_fold:
            on_fold(i, k, f"第 {i + 1}/{k} 折：訓練 {len(tr)} 筆、測試 {len(te)} 筆")
        m = new_model(p, ds)
        train_model(m, ds, p, tr, should_stop=should_stop)
        sub = ds.subset(te)
        preds, probs = model_prices(m, sub)
        actual = ds.denorm_price(sub.y)
        folds.append({"fold": i + 1, "da": direction_accuracy(actual, sub.prev_prices, preds, probs, p.pred_target),
                      "mape": mape(actual, preds) if p.pred_target != "direction" else float("nan"),
                      "n_train": len(tr), "n_test": len(te)})
    if not folds:
        return {"folds": [], "da": float("nan"), "mape": float("nan")}
    return {"folds": folds, "da": float(np.nanmean([f["da"] for f in folds])),
            "mape": float(np.nanmean([f["mape"] for f in folds]))}


def _fold_scores(model: SilverModel, ds: Dataset, te: np.ndarray) -> dict[str, np.ndarray]:
    """Per test row: direction hit, actual up, and absolute % price error of the model and of "price unchanged".

    Scored at T+H for direct multi-day models (rows whose T+H is known), T+1 otherwise.
    """
    from .predict import _multi_stats, model_prices

    empty = {"hit": np.array([], bool), "up": np.array([], bool), "ape": np.array([]), "ape_naive": np.array([])}
    if model.pred_target == "multi":
        H = model.horizon
        raw, _, _ = ds.multi_targets(H, stats=(np.zeros(H), np.ones(H)))
        te = te[~np.isnan(raw[te, -1])]
        if not len(te):
            return empty
        mu, sd = _multi_stats(model)
        pred = model.predict(ds.X[te])[:, -1] * sd[-1] + mu[-1]
        act = raw[te, -1]
        # prices relative to the base close: actual = e^act, model = e^pred, unchanged = 1
        ape = np.abs(np.exp(pred - act) - 1) * 100
        ape_naive = np.abs(np.exp(-act) - 1) * 100
        return {"hit": (pred >= 0) == (act >= 0), "up": act >= 0, "ape": ape, "ape_naive": ape_naive}
    sub = ds.subset(te)
    preds, probs = model_prices(model, sub)
    actual = np.asarray(ds.denorm_price(sub.y), float)
    prev = np.asarray(sub.prev_prices, float)
    act = actual >= prev
    up = np.asarray(probs) > 0.5 if model.pred_target in ("direction", "dual") and probs is not None \
        else np.asarray(preds) >= prev
    ok = actual != 0
    ape = np.where(ok, np.abs(np.asarray(preds, float) - actual) / np.where(ok, actual, 1) * 100, np.nan)
    ape_naive = np.where(ok, np.abs(prev - actual) / np.where(ok, actual, 1) * 100, np.nan)
    return {"hit": up == act, "up": act, "ape": ape, "ape_naive": ape_naive}


ROLL_FOLDS = 4          # rolling-backtest blocks used for promotion
ROLL_TEST_FRAC = 0.4    # share of the days (the most recent) covered by those blocks


def rolling_eval(frame, p: TrainParams, factors: dict[str, bool], folds: int | None = None,
                 test_frac: float | None = None, min_train: int = 100, on_status: Callable[[str], None] | None = None,
                 should_stop: Callable[[], bool] | None = None) -> dict:
    """Rolling (walk-forward) backtest of a configuration, used for promotion.

    The last ``test_frac`` of the days is cut into ``folds`` blocks of target dates. For each block a fresh
    model is trained only on samples whose targets (all H days) end before the block, with scaling fitted on
    those days only, and scored on the block. Blocks are defined on calendar rows of ``frame``, so two
    configurations with different lookbacks or factors are scored on the same target dates.

    Promotion uses price accuracy: the T+H absolute percentage error (``roll_mape``) against "the price stays
    unchanged" (``roll_naive_mape``), with a one-sided Diebold-Mariano test (``roll_mape_p``, Newey-West
    variance over H-1 lags because overlapping multi-day outcomes are not independent). The direction hit rate
    against "always guess the pooled majority direction" is still reported (one sample per H, ``roll_n_eff``).
    """
    from .agent import binom_sf, dm_pvalue
    from .dataset import build_dataset

    folds = ROLL_FOLDS if folds is None else folds
    test_frac = ROLL_TEST_FRAC if test_frac is None else test_frac
    T = len(frame)
    H = max(1, int(p.future_days)) if p.pred_target == "multi" else 1
    edges = np.linspace(int(T * (1 - test_frac)), T, max(1, folds) + 1).astype(int)
    hits, ups, apes, naives, per = [], [], [], [], []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if should_stop and should_stop():
            break
        ds = build_dataset(frame, p.lookback, factors, fit_rows=int(a))
        tr = np.where(ds.target_idx < a)[0]
        te = np.where((ds.target_idx >= a) & (ds.target_idx < b))[0]
        if len(tr) < min_train or not len(te):
            continue
        if on_status:
            on_status(f"滾動回測第 {i + 1}/{len(edges) - 1} 段：訓練 {len(tr)} 筆，測試 "
                      f"{frame.index[a].date()}–{frame.index[b - 1].date()}")
        m = new_model(p, ds)
        train_model(m, ds, p, tr, should_stop=should_stop)
        sc = _fold_scores(m, ds, te)
        h, u = sc["hit"], sc["up"]
        if not len(h):
            continue
        hits.append(h)
        ups.append(u)
        apes.append(sc["ape"])
        naives.append(sc["ape_naive"])
        per.append({"fold": i + 1, "start": str(frame.index[a].date()), "end": str(frame.index[b - 1].date()),
                    "n": int(len(h)), "da": float(h.mean() * 100), "up": float(u.mean() * 100),
                    "mape": float(np.nanmean(sc["ape"])), "naive_mape": float(np.nanmean(sc["ape_naive"]))})
    if not hits:
        return {"roll_da": float("nan"), "roll_n": 0, "roll_n_eff": 0, "roll_majority": float("nan"),
                "roll_p": float("nan"), "roll_mape": float("nan"), "roll_naive_mape": float("nan"),
                "roll_mape_p": float("nan"), "roll_horizon": H, "roll_folds": per}
    hit, up = np.concatenate(hits), np.concatenate(ups)
    n, k = len(hit), int(hit.sum())
    maj = max(up.mean(), 1 - up.mean())
    n_eff = n // H
    k_eff = int(round(k * n_eff / n)) if n else 0
    ape, naive = np.concatenate(apes), np.concatenate(naives)
    ok = np.isfinite(ape) & np.isfinite(naive)
    ape, naive = ape[ok], naive[ok]
    return {"roll_da": float(k / n * 100), "roll_n": int(n), "roll_n_eff": int(n_eff),
            "roll_majority": float(maj * 100), "roll_p": float(binom_sf(k_eff, n_eff, maj)),
            "roll_mape": float(ape.mean()) if len(ape) else float("nan"),
            "roll_naive_mape": float(naive.mean()) if len(naive) else float("nan"),
            "roll_mape_p": dm_pvalue(ape - naive, H), "roll_horizon": H, "roll_folds": per}
