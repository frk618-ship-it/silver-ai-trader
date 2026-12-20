"""在命令列（例如 GitHub Actions）訓練一個新模型，跑冠軍裁決，再備份回私人 repo。

流程：從備份 repo 還原狀態 → 以現任冠軍（沒有時用已存設定）的參數與因子為底，套用命令列的覆寫 →
抓最新行情 → 重新訓練 → 保留集評分與冠軍裁決 → 存回設定並備份。

    python -m silver_trader.train --future-days 3

環境變數與 export 相同（SILVER_DATA_TOKEN / SILVER_DATA_REPO）；token 需要 Contents 的讀寫權限。

注意：Streamlit App 若正開著，它手上的舊狀態會在下一次訓練或預測後覆蓋備份。
訓練完成後請在 App 的「☁️ 備份與還原」按「從 GitHub 還原」，或重新啟動 App。
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path


def _clean(v):
    return None if isinstance(v, float) and not math.isfinite(v) else v


def apply_factor_spec(factors: dict[str, bool], spec: str | None) -> dict[str, bool]:
    """Apply a --factors spec to the base factor switches.

    "all" turns every factor on; "+a,-b" adds / removes factors from the base; "a,b" (no signs) uses exactly
    those. Unknown keys raise ValueError.
    """
    from . import config

    if not spec or not spec.strip():
        return dict(factors)
    items = [t.strip() for t in spec.split(",") if t.strip()]
    if items == ["all"]:
        return {k: True for k in config.OPTIONAL_FACTOR_KEYS}
    names = [t.lstrip("+-") for t in items]
    unknown = [n for n in names if n not in config.OPTIONAL_FACTOR_KEYS]
    if unknown:
        raise ValueError(f"未知的因子：{', '.join(unknown)}（可用：{', '.join(config.OPTIONAL_FACTOR_KEYS)}）")
    signed = [t[0] in "+-" for t in items]
    if any(signed) and not all(signed):
        raise ValueError("--factors 不能混用「+/-」與不帶符號的寫法")
    if not any(signed):
        return {k: k in names for k in config.OPTIONAL_FACTOR_KEYS}
    out = {k: bool(factors.get(k, False)) for k in config.OPTIONAL_FACTOR_KEYS}
    for t, n in zip(items, names):
        out[n] = t[0] == "+"
    return out


def search_params(md, p, factors: dict[str, bool], trials: int, keys: list[str]) -> tuple[object, list[dict]]:
    """在滾動回測區段之前的資料上搜尋 ``keys``（例如學習率與層數），回傳 (套用最佳組合的參數, 試驗紀錄)。

    只用滾動回測測試段之前的資料：搜尋挑參數時看過的資料不會再拿來判定晉升，避免「挑到剛好碰上」。
    依驗證段 loss 排名（波動目標沒有方向命中率可比）。
    """
    from . import search
    from .config import SearchConfig, TrainParams
    from .training import ROLL_TEST_FRAC

    unknown = [k for k in keys if k not in search.SPACE]
    if unknown:
        raise ValueError(f"未知的搜尋參數：{', '.join(unknown)}（可用：{', '.join(search.SPACE)}）")
    frame = md.recent(p.history_years).frame
    frame = frame.iloc[: int(len(frame) * (1 - ROLL_TEST_FRAC))]
    cfg = SearchConfig(strategy="random", metric="loss", max_trials=trials, search_epochs=min(p.epochs, 150),
                       max_samples=None, patience=15, seed=p.seed if p.seed is not None else 0, keys=keys)
    print(f"參數搜尋：{', '.join(keys)}，{trials} 組，資料 {frame.index[0].date()}–{frame.index[-1].date()}", flush=True)

    def show(i, t, best):
        if t is None:
            print(f"  試驗 {i + 1}：失敗", flush=True)
        else:
            vals = "、".join(f"{k}={getattr(t.params, k)}" for k in keys)
            print(f"  試驗 {i + 1}：{vals} → 驗證 loss {t.loss:.5f}", flush=True)

    trials_ = search.run_search(frame, p, factors, cfg, on_trial=show)
    best = search.best_trial(trials_, "loss")
    log = [{**{k: getattr(t.params, k) for k in keys}, "val_loss": _clean(t.loss), "epochs": t.epochs} for t in trials_]
    if best is None:
        print("參數搜尋沒有成功的試驗，沿用原本的參數", flush=True)
        return p, log
    chosen = {k: getattr(best.params, k) for k in keys}
    print(f"最佳組合：{chosen}（驗證 loss {best.loss:.5f}）", flush=True)
    return TrainParams.from_dict({**p.to_dict(), **chosen}), log


def train(overrides: dict, store=None, home: Path | None = None, upload: bool = True,
          factor_spec: str | None = None, search_trials: int = 0, search_keys: list[str] | None = None) -> dict:
    """訓練並（預設）備份；回傳摘要。factor_spec 見 apply_factor_spec；search_trials > 0 時先搜尋 search_keys。"""
    from . import config, market, pipeline, storage
    from .config import TrainParams
    from .export import _store
    from .models import load_model

    store = store or _store()
    tmp = None
    if home is None:
        tmp = tempfile.TemporaryDirectory()
        home = Path(tmp.name)
    old = os.environ.get("SILVER_TRADER_HOME")
    os.environ["SILVER_TRADER_HOME"] = str(home)
    try:
        restored = storage.restore(store)
        base, factors = pipeline.load_settings()
        basis = "已存設定"
        if pipeline.champion_path().exists():
            try:
                _, meta = load_model(pipeline.champion_path())
                base = TrainParams.from_dict({**base.to_dict(), **meta.get("params", {})})
                factors = config.model_factors(meta.get("factors"))
                basis = "現任冠軍"
            except Exception:  # noqa: BLE001
                pass
        p = TrainParams.from_dict({**base.to_dict(), **{k: v for k, v in overrides.items() if v is not None}})
        factors = apply_factor_spec(factors, factor_spec)
        print(f"因子（{basis}{'＋命令列' if factor_spec else ''}）：{', '.join(k for k, v in factors.items() if v)}", flush=True)

        md = market.load_market()
        search_log = None
        if search_trials > 0:
            p, search_log = search_params(md, p, factors, search_trials, search_keys or ["lr", "depth"])
        r = pipeline.run(md, p, factors, "train_new", on_status=lambda m: print(m, flush=True))
        pipeline.save_settings(p, factors)       # App 下次的預設也跟著改
        uploaded = False
        if upload:
            uploaded, _ = storage.backup(store, f"命令列訓練：{p.algorithm} {config.PRED_TARGETS.get(p.pred_target, p.pred_target)}"
                                                f" H={p.future_days}")
        ch = r.challenger
        return {
            "restored": restored is not None,
            "basis": basis,
            "params": p.to_dict(),
            "n_factors": sum(factors.values()) + 1,
            "factors": [k for k, v in factors.items() if v],
            "promoted": r.promoted,
            "verdict": r.verdict,
            "challenger": {k: _clean(v) for k, v in ch.items()},
            "champion_before": None if r.champion is None else {k: _clean(v) for k, v in r.champion.items()},
            "epochs_run": r.train.epochs_run if r.train else 0,
            "seconds": round(r.seconds, 1),
            "uploaded": uploaded,
            "search": search_log,
        }
    finally:
        if old is None:
            os.environ.pop("SILVER_TRADER_HOME", None)
        else:
            os.environ["SILVER_TRADER_HOME"] = old
        if tmp is not None:
            tmp.cleanup()


def main(argv: list[str] | None = None) -> int:
    from .config import ALGORITHMS, PRED_TARGETS

    ap = argparse.ArgumentParser(description="訓練新模型、冠軍裁決並備份")
    ap.add_argument("--future-days", type=int, help="直接多日模型的預測天數 H")
    ap.add_argument("--algorithm", choices=ALGORITHMS)
    ap.add_argument("--pred-target", choices=list(PRED_TARGETS))
    ap.add_argument("--lookback", type=int, help="時間窗天數（Chronos 至少 32）")
    ap.add_argument("--history-years", type=float, help="使用資料年數（滾動回測也在這段資料內）")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float, help="學習率")
    ap.add_argument("--layers", type=int, help="每層的隱藏單元數")
    ap.add_argument("--depth", type=int, help="網路層數（0 = 演算法預設）")
    ap.add_argument("--search-trials", type=int, default=0, help="先做參數搜尋的組數（0 = 不搜尋）")
    ap.add_argument("--search-keys", default="lr,depth", help="要搜尋的參數，逗號分隔（預設 lr,depth）")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--factors", help="因子：all = 全部；+a,-b = 以冠軍的因子為底增減；a,b = 只用這些")
    ap.add_argument("--vol-residual", action="store_true",
                    help="波動目標改學「相對前 H 日波動的變化」（以前 H 日波動為底）")
    ap.add_argument("--no-upload", action="store_true", help="只訓練，不備份")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    overrides = {"future_days": args.future_days, "algorithm": args.algorithm, "pred_target": args.pred_target,
                 "lookback": args.lookback, "epochs": args.epochs, "seed": args.seed,
                 "history_years": args.history_years, "lr": args.lr, "depth": args.depth, "layers": args.layers,
                 "vol_residual": True if args.vol_residual else None}
    keys = [k.strip() for k in (args.search_keys or "").split(",") if k.strip()]
    try:
        out = train(overrides, upload=not args.no_upload, factor_spec=args.factors,
                    search_trials=args.search_trials, search_keys=keys)
    except Exception as e:  # noqa: BLE001
        print(f"訓練失敗：{e}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
