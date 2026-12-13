# 白銀 AI 預測流程（現況設計文件）

> 狀態：依 2026-12-13 的程式碼整理的「現況」文件（as-built），供 EGM 審查使用。
> 涵蓋兩個 repo：`silver-ai-trader`（模型訓練與匯出）與 `claude`（貴金屬預警頁的使用端）。

## 1. 目的與範圍

貴金屬預警頁（`/metals/`）的白銀「未來一週價格預測」中心線，改用白銀 AI 冠軍模型的逐日預測；
50% / 80% 價格區間仍沿用統計模型。本文件描述從「訓練冠軍模型」到「頁面顯示中心線」的完整流程，
以及每一段的保護機制（何時不採用 AI、改回統計模型）。

不在範圍內：Streamlit App 的介面、回測、超參數搜尋的細節。

## 2. 參與者與資料流

```
Streamlit App（人工觸發訓練）
  └─ 訓練 → 保留集評分 → 冠軍裁決 → 存 models/champion.pt + agent.db
       └─ 自動備份 silver-state.zip → 私人 repo silver-ai-data
GitHub Actions「白銀 AI 預測」（claude repo，每個交易日）
  └─ checkout silver-ai-trader → pip install → python -m silver_trader.export --days 7
       └─ 還原備份 → 抓最新行情 → 只預測（不訓練）→ data/metal_alert/silver_ai.json → commit
GitHub Actions「貴金屬價格預警」（每小時）
  └─ metal_alert 讀 silver_ai.json → 檢查格式、新鮮度、命中率、基準日落後 → 套成中心線或改回統計模型
```

## 3. 模型與訓練（silver-ai-trader）

- **因子**：25 個（第 0 欄永遠是白銀價格），每個因子用整段資料的 min/max 正規化到 0–1
  （[config.py](../../python/silver_trader/config.py)、[dataset.py](../../python/silver_trader/dataset.py)）。
- **時間窗**：lookback 天（預設 10），樣本 t 的輸入是 t−lookback…t−1，目標是第 t 天。
  預測未來時用「以最新一天結尾」的時間窗 `X_live`。
- **模型**：BiGRU / LSTM / Transformer / TimesFM 風格（[models.py](../../python/silver_trader/models.py)）。
- **預設預測目標 `multi`**：一次直接輸出 T+1…T+H（H = `future_days`，預設 5）相對前一日收盤的累積對數報酬率，
  各欄以訓練列的平均與標準差標準化，統計量隨模型存檔（`multi_stats`）。
- **防偷看**：訓練列剔除 T+H 目標超出訓練段的樣本（[training.py](../../python/silver_trader/training.py) `_multi_rows`）。
- **保留集**：樣本最後 15%（至少 20 筆）不參與訓練（`split_holdout`）。

## 4. 冠軍裁決（[pipeline.py](../../python/silver_trader/pipeline.py)、[agent.py](../../python/silver_trader/agent.py)）

1. 新模型（挑戰者）與現任冠軍在**同一段保留集**評分（[predict.py](../../python/silver_trader/predict.py) `score_holdout`）。
2. 冠軍的輸入形狀或預測目標不同時，視為沒有冠軍。
3. `should_promote`：保留集至少 20 筆；T+1 方向準確率（DA）贏冠軍超過 1 個百分點就晉升；
   差距在 1 點內時比 MAPE。沒有冠軍時直接上任。
4. 晉升時寫 `models/champion.pt`，並在 SQLite `models` 表把冠軍標記為 `champion`，
   記錄當時的 `holdout_da`、`holdout_mape`、`holdout_n`。
5. 每次訓練或預測後，App 把 `agent.db`、`settings.json`、`best.pt`、`champion.pt` 打包備份到 `silver-ai-data`
   （[storage.py](../../python/silver_trader/storage.py)）。

## 5. 匯出（[export.py](../../python/silver_trader/export.py)）

1. 用 `SILVER_DATA_TOKEN` 從 `silver-ai-data` 還原備份到暫存目錄。
2. 以 `pipeline.run(..., mode="predict")` 載入冠軍（沒有冠軍時用 `best.pt`），沿用模型存檔時的
   lookback、因子與預測目標；抓最新行情重建資料集，只做推論。
3. 輸出 JSON（schema 1）：
   - `path`：逐日預測價（`--days 7`，但 `multi` 模型最多輸出 H 天，所以實際是 5 天）。
   - `base_date` / `base_price`：最新日 K 的日期與收盤價。
   - `model.holdout_da` / `holdout_mape` / `holdout_n`：來自 `agent.db` 冠軍紀錄（晉升當時的分數）。
   - `model.holdout_da_h` / `holdout_n_h`：本次匯出時，用**目前資料**的最後 15% 重新計算的 T+H 方向命中率。
   - `drivers`：因子敏感度（`multi` 模型是對 T+H 價格的影響）。
4. 匯出過程中 `pipeline.run` 也會寫預測日誌與執行紀錄，但寫在暫存目錄，結束後丟棄。

## 6. 排程（claude repo `.github/workflows/silver-ai-forecast.yml`）

- 主要由 Claude 每日任務在台北 07:27 以 `workflow_dispatch` 觸發；GitHub 排程 `23 22 * * 1-5` 當備援（常延遲數小時）。
- 每次 checkout `silver-ai-trader` 的**預設分支最新版**，沒有固定版本。
- 產生的 `silver_ai.json` 有變化才 commit，push 失敗時 rebase 重試 4 次。

## 7. 使用端（claude repo [metal_alert/silver_ai.py](../../../claude/metal_alert/silver_ai.py)、[engine.py](../../../claude/metal_alert/engine.py)、[forecast.py](../../../claude/metal_alert/forecast.py)）

依序檢查，任一項不通過就改用統計模型，並在頁面顯示原因：

1. 檔案存在、`schema == 1`、`symbol == "SI=F"`、價格都大於 0。
2. **新鮮度**：`generated_at` 距今不超過 4 天。
3. **命中率門檻**：`method == "direct"` 時看 `holdout_da_h`（T+H），否則看 `holdout_da`；低於 50% 不採用。沒有命中率時視為可用。
4. **基準日落後**：AI 的 `base_date` 落後最新日 K 超過 2 個交易日不採用。
5. **套用方式**：把 AI 第 k 天的預測價 ÷ AI 基準價，乘上目前最新日 K 收盤，套到頁面一週的第 k 天（相對漲跌，不是絕對價格）。
   至少涵蓋 3 天且包含週最後一天才採用。
6. 中心線換成 AI；區間寬度、殘差分位數沿用統計模型；`p_up` 用 AI 的 5 日漲跌換算成統計模型的 z 值計算。

## 8. 已知限制

- 冠軍只在使用者到 App 手動訓練時更新；沒有自動重訓。
- 交易日只排除週末，不排除美國假日（`next_trading_days`、`_weekdays_between`）。
- 頁面命中率門檻用的是保留集分數，不是實際上線後的預測對帳結果（對帳只存在 App 的 `agent.db`）。

## Implementation Plan (as built)

本節對應目前的程式碼，供實作面審查（每一步都是現有行為）：

1. `silver_trader/export.py` `build()`：還原 → `load_model` 讀冠軍 meta → `market.load_market()` →
   `pipeline.run(md, TrainParams(future_days=days, history_years=mp.history_years), config.default_factors(), "predict")` → 組 JSON。
2. `silver_trader/pipeline.py` `run()` predict 分支：依序嘗試 `champion.pt`、`best.pt`；用 meta 的 params 覆蓋，
   但 `future_days`、`history_years` 用呼叫端的值；因子用 meta 的 `factors`；`split_holdout` 後用 `score_holdout` 算 `challenger`。
3. `silver_trader/predict.py` `forecast()`：`multi` 目標回傳 `min(days, horizon)` 天；`score_holdout()` 的
   `holdout_da_h` 只算 T+H 已有實際價格的樣本。
4. `.github/workflows/silver-ai-forecast.yml`：安裝 `silver-ai-trader/python/requirements.txt`，執行匯出，commit `data/metal_alert/silver_ai.json`。
5. `metal_alert/silver_ai.py` `load()` → `center_for()` → `model_info()`；`metal_alert/engine.py` `_forecast()` 串接；
   `metal_alert/forecast.py` `forecast(daily, center=...)` 套用中心線。
6. 測試：`silver-ai-trader/python/tests/test_export.py`、`test_multi.py`；claude repo 的 `tests/` 中 metal_alert 相關測試。
