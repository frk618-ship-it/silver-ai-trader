"""建立模型用的時間窗資料集（對應 HTML 版 createMultivariateDataset）。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


@dataclass
class Scaler:
    min: float
    max: float

    def scale(self, v):
        r = self.max - self.min
        return (np.asarray(v, dtype=float) - self.min) / r if r else np.zeros_like(np.asarray(v, dtype=float))

    def unscale(self, v):
        return np.asarray(v, dtype=float) * (self.max - self.min) + self.min


@dataclass
class Dataset:
    X: np.ndarray            # [N, lookback, F] float32
    y: np.ndarray            # [N] 正規化價格
    y_dir: np.ndarray        # [N] 1=漲 0=跌（相對前一日）
    y_logret: np.ndarray     # [N] 標準化後的 ln(P_t/P_{t-1})
    prev_prices: np.ndarray  # [N] 前一日實際價格
    target_idx: np.ndarray   # [N] 每個樣本的目標在原始序列中的位置
    feature_keys: list[str]
    scalers: dict[str, Scaler]
    logret_mean: float
    logret_std: float
    dates: pd.DatetimeIndex  # 原始序列日期
    X_live: np.ndarray | None = None   # [lookback, F] 以「最新一天」結尾的時間窗：預測未來用
    prices: np.ndarray | None = None   # 原始價格序列（多日目標用）

    @property
    def price_scaler(self) -> Scaler:
        return self.scalers["price"]

    @property
    def n_features(self) -> int:
        return len(self.feature_keys)

    def denorm_price(self, v):
        return self.price_scaler.unscale(v)

    def norm_price(self, v):
        # 不截斷：沿用訓練時的範圍時，新價格可能超出 0–1，要和輸入特徵用同一個尺度
        return self.price_scaler.scale(v)

    def multi_targets(self, horizon: int, stats: tuple | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """直接多日目標：每個樣本從「前一日收盤」到 T+1…T+H 的累積對數報酬率（各欄標準化）。

        回傳 (Y [N, H]，未來資料不足的列為 NaN；各欄平均；各欄標準差)。
        stats 可傳入訓練時的 (mean, std)，預測時才能用同一個尺度還原。
        """
        H = int(horizon)
        r = np.full((len(self.target_idx), H), np.nan)
        T = len(self.prices)
        for i, t in enumerate(self.target_idx):
            end = min(T, t + H)
            if end > t:
                r[i, :end - t] = np.log(self.prices[t:end] / self.prices[t - 1])
        if stats is None:
            mu = np.nanmean(r, axis=0)
            sd = np.nanstd(r, axis=0)
            sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
            mu = np.where(np.isfinite(mu), mu, 0.0)
        else:
            mu, sd = (np.asarray(v, dtype=float) for v in stats)
        return ((r - mu) / sd).astype(np.float32), mu, sd

    def vol_targets(self, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """波動目標（未標準化）：每個樣本 T…T+H-1 這 H 天日對數報酬率的實現波動，取自然對數。

        實現波動 = sqrt(mean(r²))（不扣平均，日報酬的平均遠小於波動）。回傳 (未來 [N]，未來資料不足為 NaN；
        「猜法」基準 [N]：前 H 天（到 T-1 為止）的實現波動，資料不足為 NaN)。
        """
        H = max(1, int(horizon))
        P = self.prices
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.log(P[1:] / P[:-1])               # r[j] = ln(P[j+1] / P[j])：第 j+1 天的報酬
        r = np.where(np.isfinite(r), r, 0.0)
        c = np.concatenate([[0.0], np.cumsum(r * r)])   # c[k] = r[0]²+…+r[k-1]²
        fut = np.full(len(self.target_idx), np.nan)
        past = np.full(len(self.target_idx), np.nan)
        for i, t in enumerate(self.target_idx):
            # day t's return is r[t-1]; T…T+H-1 → r[t-1 … t+H-2]
            if t + H - 1 <= len(r):
                fut[i] = (c[t + H - 1] - c[t - 1]) / H
            if t - 1 - H >= 0:                       # T-H … T-1 → r[t-H-1 … t-2]
                past[i] = (c[t - 1] - c[t - 1 - H]) / H
        floor = 1e-10                                # 停牌或補位資料的零報酬不能取 log(0)
        with np.errstate(invalid="ignore"):
            return 0.5 * np.log(np.maximum(fut, floor)), 0.5 * np.log(np.maximum(past, floor))

    def live_past_vol(self, horizon: int) -> float:
        """Log realized vol of the last H daily returns, ending at the newest day (the base for live forecasts)."""
        H = max(1, int(horizon))
        P = np.asarray(self.prices, dtype=float)
        if len(P) < H + 1:
            return float("nan")
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.log(P[-H:] / P[-H - 1:-1])
        r = np.where(np.isfinite(r), r, 0.0)
        return float(0.5 * np.log(max(float(np.mean(r * r)), 1e-10)))

    def target_array(self, pred_target: str, horizon: int = 1, stats: tuple | None = None) -> np.ndarray:
        if pred_target == "multi":
            return self.multi_targets(horizon, stats)[0]
        if pred_target == "vol":
            mu, sd = stats if stats is not None else (0.0, 1.0)
            return ((self.vol_targets(horizon)[0] - float(np.ravel(mu)[0])) / float(np.ravel(sd)[0]))[:, None].astype(np.float32)
        if pred_target == "logreturn":
            return self.y_logret[:, None]
        if pred_target == "direction":
            return self.y_dir[:, None].astype(np.float32)
        if pred_target == "dual":
            return np.stack([self.y, self.y_dir], axis=1).astype(np.float32)
        return self.y[:, None]

    def subset(self, idx) -> "Dataset":
        return Dataset(self.X[idx], self.y[idx], self.y_dir[idx], self.y_logret[idx], self.prev_prices[idx],
                       self.target_idx[idx], self.feature_keys, self.scalers, self.logret_mean,
                       self.logret_std, self.dates, self.X_live, self.prices)


def active_keys(selected: dict[str, bool]) -> list[str]:
    return ["price"] + [k for k in config.OPTIONAL_FACTOR_KEYS if selected.get(k, False)]


def scalers_to_meta(scalers: dict[str, Scaler]) -> dict[str, list[float]]:
    """正規化範圍 → 可存進模型 meta 的形式（{因子: [min, max]}）。"""
    return {k: [float(s.min), float(s.max)] for k, s in scalers.items()}


def scalers_from_meta(meta: dict | None) -> dict[str, Scaler] | None:
    """模型 meta 裡存的正規化範圍；舊模型沒有存時回傳 None。"""
    d = (meta or {}).get("scalers")
    if not d:
        return None
    return {k: Scaler(float(v[0]), float(v[1])) for k, v in d.items()}


def build_dataset(frame: pd.DataFrame, lookback: int, selected: dict[str, bool],
                  max_samples: int | None = None, scalers: dict[str, Scaler] | None = None,
                  fit_rows: int | None = None) -> Dataset:
    """建立時間窗資料集。

    正規化範圍（每個因子的 min/max）：
    · 傳入 ``scalers``：直接沿用（預測時用模型訓練時存下的範圍；新資料可能超出 0–1，不截斷）。
    · 否則用 ``frame`` 前 ``fit_rows`` 列計算（訓練時只用訓練段，保留集與未來資料不影響尺度）；
      ``fit_rows`` 為 None 時用整段資料。
    """
    keys = active_keys(selected)
    if scalers is not None:
        missing = [k for k in keys if k not in scalers]
        if missing:
            raise ValueError(f"已存的正規化範圍缺少因子：{', '.join(missing)}")
        scalers = {k: scalers[k] for k in keys}
    else:
        n_fit = len(frame) if fit_rows is None else max(1, min(int(fit_rows), len(frame)))
        scalers = {}
        for k in keys:
            v = frame[k].to_numpy(dtype=float)[:n_fit]
            scalers[k] = Scaler(float(np.min(v)), float(np.max(v)))
    cols = [scalers[k].scale(frame[k].to_numpy(dtype=float)) for k in keys]
    M = np.stack(cols, axis=1).astype(np.float32)          # [T, F]
    prices = frame["price"].to_numpy(dtype=float)
    T = len(prices)
    if T <= lookback:
        raise ValueError(f"資料只有 {T} 筆，不足以建立 lookback={lookback} 的時間窗")
    start = max(lookback, T - max_samples) if max_samples else lookback
    tidx = np.arange(start, T)
    # 滑動視窗（零拷貝 view 再複製成連續陣列）
    win = np.lib.stride_tricks.sliding_window_view(M, (lookback, M.shape[1]))[:, 0]   # [T-lookback+1, L, F]
    X = np.ascontiguousarray(win[tidx - lookback])
    p_now, p_prev = prices[tidx], prices[tidx - 1]
    y = scalers["price"].scale(p_now).astype(np.float32)
    y_dir = (p_now > p_prev).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where((p_prev > 0) & (p_now > 0), np.log(p_now / p_prev), 0.0)
    mu = float(lr.mean()) if len(lr) else 0.0
    sd = float(lr.std()) or 1.0
    # 預測未來時要用「以最新一天結尾」的時間窗；X[-1] 結尾在倒數第二天（它的目標是最新一天）
    X_live = np.ascontiguousarray(M[T - lookback:T])
    return Dataset(X, y, y_dir, ((lr - mu) / sd).astype(np.float32), p_prev.astype(float), tidx, keys,
                   scalers, mu, sd, frame.index, X_live, prices.astype(float))


def build_for_training(frame: pd.DataFrame, lookback: int, selected: dict[str, bool],
                       max_samples: int | None = None, frac: float = 0.15) -> tuple[Dataset, int, int]:
    """訓練用資料集：正規化範圍只用訓練段（最後一個訓練樣本的目標日為止）計算。

    回傳 (資料集, train_end, hold_len)。保留集的極值不會影響尺度，保留集分數才是真正的樣本外。
    """
    ds = build_dataset(frame, lookback, selected, max_samples)
    train_end, hold = split_holdout(len(ds.X), frac)
    if hold and train_end > 0:
        ds = build_dataset(frame, lookback, selected, max_samples, fit_rows=int(ds.target_idx[train_end - 1]) + 1)
    return ds, train_end, hold


def split_holdout(n: int, frac: float = 0.15, min_hold: int = 20) -> tuple[int, int]:
    """時序保留集：永遠取最後一段、不打亂。回傳 (train_end, hold_len)。"""
    if n <= 0:
        return 0, 0
    hold = int(n * frac)
    if hold < min_hold:
        hold = min(min_hold, n // 4)
    if hold < 1 or n - hold < 30:
        return n, 0
    return n - hold, hold
