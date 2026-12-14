"""代理記憶：模型註冊表、執行紀錄、預測日誌（SQLite），以及冠軍/挑戰者決策。"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, ts TEXT, type TEXT, algorithm TEXT, pred_target TEXT,
    da REAL, mape REAL, holdout_da REAL, promoted INTEGER, note TEXT, seconds REAL);
CREATE TABLE IF NOT EXISTS models (id INTEGER PRIMARY KEY, ts TEXT, algorithm TEXT, pred_target TEXT, lookback INTEGER,
    layers INTEGER, epochs INTEGER, holdout_da REAL, holdout_mape REAL, holdout_n INTEGER, in_sample_da REAL,
    in_sample_mape REAL, status TEXT, reason TEXT, params TEXT, factors TEXT);
CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, made_at TEXT, basis_date TEXT, basis_price REAL,
    target_date TEXT, horizon INTEGER, pred_price REAL, pred_dir INTEGER, confidence REAL, algorithm TEXT,
    pred_target TEXT, resolved INTEGER DEFAULT 0, actual_price REAL, correct INTEGER, abs_pct_err REAL, resolved_at TEXT);
"""


def db_path():
    return config.home() / "agent.db"


@contextmanager
def connect():
    con = sqlite3.connect(db_path())
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean(v):
    return None if isinstance(v, float) and not math.isfinite(v) else v


# ── 決策（純函式）──
PROMOTION_ALPHA = 0.05      # one-sided significance level against "the price stays unchanged"
MIN_EFFECTIVE_SAMPLES = 30  # rolling-backtest samples after the overlap correction


def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), computed exactly in log space."""
    if n <= 0 or k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)
             for i in range(k, n + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def dm_pvalue(d, horizon: int = 1) -> float:
    """One-sided Diebold-Mariano p-value that the mean loss difference ``d`` (model − baseline) is below 0.

    Uses a Newey-West (Bartlett) long-run variance with ``horizon − 1`` lags, since errors of overlapping
    H-day forecasts are autocorrelated, and the normal approximation.
    """
    import numpy as np

    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        return float("nan")
    m = float(d.mean())
    e = d - m
    var = float(e @ e) / n
    for k in range(1, max(1, int(horizon))):
        if k >= n:
            break
        var += 2 * (1 - k / horizon) * float(e[k:] @ e[:-k]) / n
    if var <= 0:
        return 0.0 if m < 0 else 1.0
    t = m / math.sqrt(var / n)
    return float(0.5 * math.erfc(-t / math.sqrt(2)))


def price_label(score: dict) -> str:
    h = score.get("roll_horizon") or 1
    return f"滾動回測 T+{h} 價格誤差" if h > 1 else "滾動回測價格誤差"


def is_price_significant(score: dict | None, alpha: float | None = None) -> bool:
    """Rolling T+H price error significantly below "the price stays unchanged" (p < alpha < 0.5 implies lower)."""
    alpha = PROMOTION_ALPHA if alpha is None else alpha
    return bool(score) and _finite(score.get("roll_mape_p")) and _finite(score.get("roll_mape")) \
        and score.get("roll_n_eff", 0) >= MIN_EFFECTIVE_SAMPLES and score["roll_mape_p"] < alpha


def roll_label(score: dict) -> str:
    h = score.get("roll_horizon") or 1
    return f"滾動回測 T+{h} 方向命中率" if h > 1 else "滾動回測方向命中率"


def is_significant(score: dict | None, alpha: float | None = None) -> bool:
    alpha = PROMOTION_ALPHA if alpha is None else alpha
    return bool(score) and _finite(score.get("roll_p")) and score.get("roll_n_eff", 0) >= MIN_EFFECTIVE_SAMPLES \
        and score["roll_p"] < alpha


def should_promote(champion: dict | None, challenger: dict, alpha: float | None = None) -> tuple[bool, str]:
    """Promotion on price accuracy in the rolling (walk-forward) backtest.

    1. The challenger's T+H mean absolute % price error (``roll_mape``) must be below that of "the price stays
       unchanged" (``roll_naive_mape``), significant at ``alpha`` with a one-sided Diebold-Mariano test.
    2. If the champion's configuration, retrained on the same folds, is also significant, the challenger's
       error must be lower than the champion's. A champion that is not significant (or has no rolling price
       score, e.g. promoted under the old direction rule) is replaced by any significant challenger.
    The direction hit rate is reported alongside but does not decide.
    """
    alpha = PROMOTION_ALPHA if alpha is None else alpha
    what = price_label(challenger)
    cm, n_eff = challenger.get("roll_mape"), challenger.get("roll_n_eff", 0)
    if not _finite(cm):
        return False, f"挑戰者沒有有效的{what}"
    if n_eff < MIN_EFFECTIVE_SAMPLES:
        return False, f"滾動回測有效樣本僅 {n_eff} 筆，不足以判定（需 {MIN_EFFECTIVE_SAMPLES} 筆）"
    nv, pv = challenger.get("roll_naive_mape"), challenger.get("roll_mape_p")
    head = f"{what} MAPE {cm:.2f}%（價格不變 {nv:.2f}%，p = {pv:.3f}，有效樣本 {n_eff}）"
    da = challenger.get("roll_da")
    if _finite(da):
        head += f"；方向命中率 {da:.1f}%（猜多數 {challenger.get('roll_majority', float('nan')):.1f}%）"
    if not is_price_significant(challenger, alpha):
        return False, f"價格誤差未顯著小於「價格不變」：{head}"
    if not is_price_significant(champion, alpha):
        why = "目前沒有冠軍" if not champion else "現任冠軍的設定在同樣的滾動回測沒有顯著勝過「價格不變」"
        return True, f"{why}，挑戰者顯著勝出：{head}"
    hm = champion["roll_mape"]
    if cm < hm:
        return True, f"{head}，誤差小於冠軍設定的 {hm:.2f}%（{cm - hm:+.2f}）"
    return False, f"未達晉升門檻：{head}，冠軍設定 MAPE {hm:.2f}%（挑戰者需更小）"


def should_retrain(perf: dict, min_n: int = 10, da_floor: float = 50.0) -> tuple[bool, str]:
    if not perf or perf.get("n", 0) < min_n:
        return False, f"實測樣本僅 {perf.get('n', 0) if perf else 0} 筆，不足以判斷（需 {min_n} 筆）"
    if perf["da"] < da_floor:
        return True, f"近 {perf['n']} 次方向準確率 {perf['da']:.1f}%，低於 {da_floor:.0f}% 門檻，建議重新訓練"
    return False, f"近 {perf['n']} 次方向準確率 {perf['da']:.1f}%，維持現任冠軍"


def next_trading_days(last: date, n: int) -> list[date]:
    out, d = [], last
    while len(out) < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            out.append(d)
    return out


# ── 寫入 ──
def add_run(**kw) -> None:
    with connect() as c:
        c.execute("INSERT INTO runs (ts,type,algorithm,pred_target,da,mape,holdout_da,promoted,note,seconds) "
                  "VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (_now(), kw.get("type"), kw.get("algorithm"), kw.get("pred_target"), _clean(kw.get("da")),
                   _clean(kw.get("mape")), _clean(kw.get("holdout_da")), int(bool(kw.get("promoted"))),
                   kw.get("note"), kw.get("seconds")))


def champion() -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM models WHERE status='champion' ORDER BY id DESC LIMIT 1").fetchone()
        return dict(r) if r else None


def register_model(rec: dict, promote: bool) -> None:
    with connect() as c:
        if promote:
            c.execute("UPDATE models SET status='retired' WHERE status='champion'")
        c.execute("INSERT INTO models (ts,algorithm,pred_target,lookback,layers,epochs,holdout_da,holdout_mape,holdout_n,"
                  "in_sample_da,in_sample_mape,status,reason,params,factors) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (_now(), rec["algorithm"], rec["pred_target"], rec["lookback"], rec["layers"], rec["epochs"],
                   _clean(rec.get("holdout_da")), _clean(rec.get("holdout_mape")), rec.get("holdout_n"),
                   _clean(rec.get("in_sample_da")), _clean(rec.get("in_sample_mape")),
                   "champion" if promote else "challenger", rec.get("reason"),
                   json.dumps(rec.get("params", {})), json.dumps(rec.get("factors", {}))))


def log_predictions(basis_date: date, basis_price: float, prices, probs, algorithm: str, target: str) -> None:
    days = next_trading_days(basis_date, len(prices))
    with connect() as c:
        for i, (d, p) in enumerate(zip(days, prices)):
            conf = abs(float(probs[i]) - 0.5) * 200 if probs is not None and i < len(probs) else None
            c.execute("INSERT INTO predictions (made_at,basis_date,basis_price,target_date,horizon,pred_price,pred_dir,"
                      "confidence,algorithm,pred_target) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (_now(), basis_date.isoformat(), basis_price, d.isoformat(), i + 1, float(p),
                       int(p >= basis_price), conf, algorithm, target))


def resolve_predictions(price_by_date: dict[str, float]) -> int:
    """把目標日已有收盤價的預測拿來對帳。回傳本次結算筆數。"""
    n = 0
    with connect() as c:
        for r in c.execute("SELECT * FROM predictions WHERE resolved=0").fetchall():
            a = price_by_date.get(r["target_date"])
            if a is None:
                continue
            correct = int((a >= r["basis_price"]) == (r["pred_price"] >= r["basis_price"]))
            err = abs(a - r["pred_price"]) / a * 100 if a else None
            c.execute("UPDATE predictions SET resolved=1, actual_price=?, correct=?, abs_pct_err=?, resolved_at=? WHERE id=?",
                      (a, correct, err, _now(), r["id"]))
            n += 1
    return n


def recent_performance(window: int = 20) -> dict:
    with connect() as c:
        rows = c.execute("SELECT correct, abs_pct_err FROM predictions WHERE resolved=1 AND correct IS NOT NULL "
                         "ORDER BY target_date DESC, horizon ASC LIMIT ?", (window,)).fetchall()
    if not rows:
        return {"n": 0, "da": float("nan"), "mape": float("nan")}
    errs = [r["abs_pct_err"] for r in rows if r["abs_pct_err"] is not None]
    return {"n": len(rows), "da": sum(r["correct"] for r in rows) / len(rows) * 100,
            "mape": sum(errs) / len(errs) if errs else float("nan")}


def table(name: str, limit: int = 200) -> pd.DataFrame:
    with connect() as c:
        return pd.read_sql_query(f"SELECT * FROM {name} ORDER BY id DESC LIMIT ?", c, params=(limit,))


def clear_all() -> None:
    with connect() as c:
        c.executescript("DELETE FROM runs; DELETE FROM models; DELETE FROM predictions;")
