"""匯出白銀冠軍模型的未來 N 個交易日預測，給其他系統使用（例如靶材新聞網站的貴金屬預警頁）。

流程：從私人備份 repo 還原冠軍模型 → 抓最新行情 → 只預測（不訓練）→ 寫出 JSON。

    python -m silver_trader.export -o silver_ai.json --days 3

環境變數（擇一）：
    SILVER_DATA_TOKEN / GITHUB_TOKEN   可讀取備份 repo 的 GitHub token
    SILVER_DATA_REPO  / DATA_REPO      備份 repo，例如 frk618-ship-it/silver-ai-data
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

APP_URL = "https://silver-ai.streamlit.app/"
SCHEMA = 1


def _store():
    from . import storage

    token = os.environ.get("SILVER_DATA_TOKEN") or os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("SILVER_DATA_REPO") or os.environ.get("DATA_REPO")
    if not token or not repo:
        raise SystemExit("缺少 SILVER_DATA_TOKEN / SILVER_DATA_REPO（或 GITHUB_TOKEN / DATA_REPO）")
    return storage.GitHubStore(token, repo, os.environ.get("SILVER_DATA_BRANCH") or os.environ.get("DATA_BRANCH"))


def _num(v, nd: int = 1):
    """四捨五入；NaN 或缺值回傳 None（JSON 不能放 NaN）。"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _out_of_range(md, scalers, factors: dict, config, tol: float = 0.0) -> list[str]:
    """最新一天超出訓練時正規化範圍的因子名稱（沒有存範圍時回傳空清單）。"""
    if not scalers:
        return []
    last = md.frame.iloc[-1]
    keys = ["price"] + [k for k in config.OPTIONAL_FACTOR_KEYS if factors.get(k)]
    out = []
    for k in keys:
        s = scalers.get(k)
        if s is None:
            continue
        v = float(last[k])
        span = (s.max - s.min) * tol
        if v < s.min - span or v > s.max + span:
            out.append(config.FACTOR_NAME.get(k, k))
    return out


def _rolling(r: dict | None) -> dict | None:
    if not r:
        return None
    if r.get("roll_target") == "vol":
        # 波動模型：平均相對誤差（%）對「沿用前 H 日波動」，p 值是單尾 Diebold-Mariano 檢定
        return {"target": "vol", "err": _num(r.get("roll_err")), "naive_err": _num(r.get("roll_naive_err")),
                "win": _num(r.get("roll_win")), "n": r.get("roll_n"), "n_eff": r.get("roll_n_eff"),
                "p_value": _num(r.get("roll_p"), 4), "horizon": r.get("roll_horizon"),
                "folds": len(r.get("roll_folds") or [])}
    return {"da_h": _num(r.get("roll_da")), "n": r.get("roll_n"), "n_eff": r.get("roll_n_eff"),
            "majority": _num(r.get("roll_majority")), "p_value": _num(r.get("roll_p"), 4),
            "horizon": r.get("roll_horizon"), "folds": len(r.get("roll_folds") or [])}


def _vol_block(r, md, horizon: int | None = None) -> dict:
    import math

    import numpy as np

    # the model's own horizon (the forecast run asks for more days than the vol model was trained on)
    H = int(horizon or r.params.future_days)
    px = md.frame["price"].to_numpy(dtype=float)[-(H + 1):]
    lr = np.diff(np.log(px))
    naive = float(np.sqrt(np.mean(lr * lr))) if len(lr) else float("nan")
    d = float(r.vol_daily)
    return {"horizon": H, "daily": round(d, 6), "annual_pct": round(d * math.sqrt(252) * 100, 2),
            "naive_daily": _num(naive, 6), "naive_annual_pct": _num(naive * math.sqrt(252) * 100, 2),
            "holdout_err": _num(r.challenger.get("holdout_vol_err")),
            "holdout_naive_err": _num(r.challenger.get("holdout_vol_naive_err"))}


def build(days: int = 3, top: int = 8, store=None, home: Path | None = None) -> dict:
    """還原冠軍模型並產生預測；回傳可寫成 JSON 的 dict。"""
    from . import agent, config, market, pipeline, storage
    from .config import TrainParams
    from .dataset import scalers_from_meta

    store = store or _store()
    tmp = None
    if home is None:
        tmp = tempfile.TemporaryDirectory()
        home = Path(tmp.name)
    old = os.environ.get("SILVER_TRADER_HOME")
    os.environ["SILVER_TRADER_HOME"] = str(home)
    try:
        if storage.restore(store) is None:
            raise RuntimeError(f"{store.repo} 還沒有備份：請先在 {APP_URL} 訓練一次")
        saved = pipeline.load_saved()     # 與 pipeline.run 相同的挑選順序：冠軍 → 最近一次訓練；壞檔跳過
        if saved is None:
            raise RuntimeError("備份裡沒有可讀取的模型：請先在 App 訓練一次")
        _, meta, label = saved
        mp = TrainParams.from_dict(meta.get("params", {}))
        is_champion = label == pipeline.CHAMPION_LABEL
        frozen = scalers_from_meta(meta)
        champ = (agent.champion() or {}) if is_champion else {}

        md = market.load_market()
        r = pipeline.run(md, TrainParams(future_days=days, history_years=mp.history_years),
                         config.default_factors(), "predict")
        probs = r.future_probs
        ch = r.challenger
        infl = sorted(r.influence.items(), key=lambda kv: -abs(kv[1]))[:top]
        q = md.live_quote
        return {
            "schema": SCHEMA,
            "source": "silver-ai-trader",
            "app_url": APP_URL,
            "symbol": "SI=F",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": {
                "source": r.model_source,
                # direct = 一次直接輸出 T+1…T+H（多日報酬率）；recursive = 逐日遞迴推算
                "method": "direct" if r.params.pred_target == "multi" else "recursive",
                "horizon": len(r.future_prices),
                # multi: T+1…T+direct_days come straight from the model, later days are iterated (None otherwise)
                "direct_days": r.direct_days,
                # 這次實際載入的模型是否通過晉升裁決（False = 冠軍檔讀不到，改用最近一次訓練的模型）
                "champion": is_champion,
                # 以下保留集分數都是「這次載入的模型」在目前資料最後 15% 上的成績。保留集永遠在模型訓練段之後，
                # 所以是滾動的樣本外分數；直接多日模型另有 T+H 的分數。
                "holdout_da": _num(ch.get("holdout_da")),
                "holdout_mape": _num(ch.get("holdout_mape")),
                "holdout_n": ch.get("holdout_n"),
                # 保留集中實際上漲的比例（%）；「永遠猜多數方向」的命中率 = max(up, 100 − up)
                "holdout_up": _num(ch.get("holdout_up")),
                "holdout_da_h": _num(ch.get("holdout_da_h")),
                "holdout_n_h": ch.get("holdout_n_h"),
                "holdout_up_h": _num(ch.get("holdout_up_h")),
                # rolling (walk-forward) backtest stored when the model was promoted; None for older champions
                "rolling": _rolling(meta.get("rolling")),
                "algorithm": r.params.algorithm,
                "pred_target": r.params.pred_target,
                "pred_target_name": config.PRED_TARGETS.get(r.params.pred_target, r.params.pred_target),
                "lookback": r.params.lookback,
                "layers": r.params.layers,
                "n_factors": sum(r.factors.values()) + 1,
                "trained_at": champ.get("ts"),
                # frozen = 用模型訓練時存下的正規化範圍；refit = 舊模型沒存，用目前資料重新計算（會隨資料漂移）
                "scaling": "frozen" if frozen else "refit",
                # 最新一天的值超出訓練時範圍的因子：模型沒看過這種輸入，預測要打折扣
                "out_of_range_factors": _out_of_range(md, frozen, r.factors, config),
                # 模型用到、但這次資料來源失敗而以補位值代替的因子
                "placeholder_factors": [config.FACTOR_NAME[k] for k in market.placeholder_factors(md) if r.factors.get(k)],
            },
            "base_date": md.frame.index[-1].date().isoformat(),
            "base_price": round(float(r.last_close), 4),
            "live_quote": {"price": round(float(q.price), 4), "time": q.time.isoformat(), "source": q.source},
            "path": [{"date": d.isoformat(), "price": round(float(p), 4),
                      "p_up": None if probs is None or i >= len(probs) else round(float(probs[i]) * 100, 1)}
                     for i, (d, p) in enumerate(zip(r.future_dates, r.future_prices))],
            "drivers": [{"name": k, "effect": round(float(v), 4)} for k, v in infl],
            # 波動模型：未來 H 個交易日的日波動預測（路徑只是基準價的平線，不是價格預測）
            "vol": _vol_block(r, md, mp.future_days) if r.params.pred_target == "vol" else None,
            # 多日模型的因子影響是對最後一天（T+H）的預測價格；其他模型是對隔日
            "drivers_horizon": (r.direct_days or len(r.future_prices)) if r.params.pred_target == "multi" else 1,
            "data_sources": {"real": sum(s.real for s in md.status), "total": len(md.status)},
        }
    finally:
        if old is None:
            os.environ.pop("SILVER_TRADER_HOME", None)
        else:
            os.environ["SILVER_TRADER_HOME"] = old
        if tmp is not None:
            tmp.cleanup()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="匯出白銀冠軍模型的未來預測（JSON）")
    ap.add_argument("-o", "--output", default="silver_ai.json", help="輸出檔（- 代表標準輸出）")
    ap.add_argument("--days", type=int, default=3, help="預測幾個交易日（預設 3；直接多日模型固定輸出訓練時的天數）")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        out = build(days=args.days)
    except Exception as e:  # noqa: BLE001
        print(f"匯出失敗：{e}", file=sys.stderr)
        return 1
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if args.output == "-":
        print(text)
    else:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
        m, last = out["model"], out["path"][-1]
        if out.get("vol"):
            v = out["vol"]
            print(f"已寫入 {args.output}：{m['algorithm']}（{m['source']}），基準 {out['base_date']}，未來 {v['horizon']} 日"
                  f"年化波動 {v['annual_pct']:.1f}%（前 {v['horizon']} 日 {v['naive_annual_pct']}%）")
            return 0
        print(f"已寫入 {args.output}：{m['algorithm']}（{m['source']}），基準 {out['base_date']} ${out['base_price']:.3f} → "
              f"{last['date']} ${last['price']:.3f}（{(last['price'] / out['base_price'] - 1) * 100:+.2f}%）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
