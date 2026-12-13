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


def train(overrides: dict, store=None, home: Path | None = None, upload: bool = True) -> dict:
    """訓練並（預設）備份；回傳摘要。"""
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
                factors = {**config.default_factors(), **meta.get("factors", {})}
                basis = "現任冠軍"
            except Exception:  # noqa: BLE001
                pass
        p = TrainParams.from_dict({**base.to_dict(), **{k: v for k, v in overrides.items() if v is not None}})

        md = market.load_market()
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
            "promoted": r.promoted,
            "verdict": r.verdict,
            "challenger": {k: _clean(v) for k, v in ch.items()},
            "champion_before": None if r.champion is None else {k: _clean(v) for k, v in r.champion.items()},
            "epochs_run": r.train.epochs_run if r.train else 0,
            "seconds": round(r.seconds, 1),
            "uploaded": uploaded,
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
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--no-upload", action="store_true", help="只訓練，不備份")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    overrides = {"future_days": args.future_days, "algorithm": args.algorithm, "pred_target": args.pred_target,
                 "lookback": args.lookback, "epochs": args.epochs, "seed": args.seed}
    try:
        out = train(overrides, upload=not args.no_upload)
    except Exception as e:  # noqa: BLE001
        print(f"訓練失敗：{e}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
