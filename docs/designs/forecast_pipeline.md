# 白銀 AI 預測流程（現況設計文件）

> 狀態：依 2026-12-13 的程式碼整理的現況文件（as-built）。
> 這份文件已依 EGM 審查（同目錄的 `*_report.md`）修訂，並反映之後的修正：
> 匯出改報實際載入模型的分數、頁面門檻改為失敗就不採用、預測時檢查因子名稱與順序、
> 正規化範圍改為訓練時固定並隨模型存檔。
>
> 涵蓋兩個 repo：
> - [`silver-ai-trader`](https://github.com/frk618-ship-it/silver-ai-trader)：訓練、冠軍裁決、匯出。
> - [`claude`](https://github.com/frk618-ship-it/claude)：靶材產業情報網站，「貴金屬價格預警」頁（`/metals/`）讀取預測。

## 1. 問題、目標與範圍

**問題**：貴金屬預警頁的一週預測原本只有統計模型（以動能與均線乖離做脊迴歸）。它的一週方向回測接近隨機
（命中率約 45–53%），中心線參考性低。白銀另有一套多因子深度學習模型（Streamlit App），想讓頁面在它
確實比較準的時候改用它的中心線。

**目標**：
1. 白銀的中心線在 AI 模型「證明比猜測準」時採用 AI 預測，否則自動退回統計模型，並在頁面說明原因。
2. AI 的分數必須是樣本外的、描述的是實際產生預測的那個模型。
3. 每個交易日自動更新，不需要人工介入；模型由使用者在 App 手動訓練。

**不在範圍內**：Streamlit App 的介面、回測頁、超參數搜尋；統計模型本身的設計。

## 2. 名詞

| 名詞 | 意思 |
|---|---|
| 冠軍模型 | App 裡通過晉升裁決、目前上線的模型（`models/champion.pt`） |
| 挑戰者 | 一次新訓練出來、要和冠軍比較的模型 |
| 保留集 | 資料集最後 15% 的樣本（至少 20 筆；資料太少時可能更少），不參與訓練 |
| 方向命中率（DA） | 預測漲跌方向猜對的比例。T+1 指隔日；T+H 指第 H 個交易日（直接多日模型，H 預設 3） |
| 猜多數方向的基準 | 同一段保留集裡，永遠猜「上漲」或永遠猜「下跌」兩者中較高的命中率 = max(up, 100 − up)，up 為實際上漲比例 |
| 直接多日模型（`multi` 目標，匯出時 `method = "direct"`） | 一次輸出 T+1…T+H 的累積對數報酬率，不逐日遞迴 |
| 遞迴模型（其他目標，`method = "recursive"`） | 逐日預測，把預測價寫回時間窗再往前推 |
| 正規化範圍 | 每個因子的 min/max，用來把輸入縮放到訓練時的 0–1 尺度 |

## 3. 資料流

```text
Streamlit App（使用者手動觸發訓練）
  └─ 訓練 → 保留集評分 → 冠軍裁決 → 存 models/champion.pt、best.pt、agent.db
       └─ 每次訓練或預測後自動備份 silver-state.zip → 私人 repo silver-ai-data
claude repo「白銀 AI 預測」workflow（每個交易日一次）
  └─ checkout silver-ai-trader 預設分支 → pip install → python -m silver_trader.export --days 3
       └─ 還原備份（暫存目錄）→ 抓最新行情 → 只預測不訓練 → data/metal_alert/silver_ai.json → commit
claude repo「貴金屬價格預警」workflow（每小時）
  └─ metal_alert 讀 silver_ai.json → 依序檢查（第 8 節）→ 採用 AI 中心線，或退回統計模型並說明原因
claude repo「白銀 AI 訓練」workflow（手動觸發，可代替 App 訓練）
  └─ python -m silver_trader.train → 還原備份 → 以冠軍設定訓練新模型 → 冠軍裁決 → 備份回 silver-ai-data → 觸發「白銀 AI 預測」
```

## 4. 模型與訓練（silver-ai-trader）

- **因子**：最多 27 個。第 0 欄永遠是白銀期貨價格；其餘是 SLV、黃金、原油、美元指數、VIX、10 年期殖利率、銅、
  TIPS、COT 部位（淨部位、占未平倉量的比例與其 4 週變化；報告日往後推 7 天才使用）、Fear & Greed、StockTwits、
  Google Trends，以及由價格算出的技術指標。使用者可選用其中一部分；後來加入的因子在舊模型中視為關閉。
- **時間窗**：每個樣本用前 lookback 天（預設 10）的因子預測下一天起的目標。預測未來時用「以最新一天結尾」的時間窗。
- **預設目標**：直接多日模型，H 預設 3。要的天數超過 H 時（白銀頁面要 5 個交易日），T+1…T+H 直接輸出，之後逐日迭代：時間窗往後滑一天、價格欄寫入模型自己預測的價格（其他因子停在最新一天），再取新的 T+H 輸出；迭代的天數誤差會累積，匯出檔以 `model.direct_days` 標出直接輸出的天數。目標各欄用訓練列的平均與標準差標準化，統計量隨模型存檔。
- **正規化範圍（訓練時固定）**：每個因子的 min/max 只用訓練段計算（到最後一個訓練樣本的目標日為止），
  隨模型存進 meta。保留集與之後的資料不影響尺度；之後預測一律沿用這組範圍，新資料超出 0–1 時不截斷。
- **防止資料洩漏**：
  - 多日目標剔除「T+H 落在訓練段之外」的訓練列，答案不會落進保留集。
  - 正規化範圍只用訓練段計算（見上）。
- **保留集**：樣本最後 15%，時間順序、不打亂。
- **模型種類**：神經網路（BiGRU、LSTM、Transformer、TimesFM 風格）與兩個非神經網路挑戰者，後兩者只支援直接多日目標：
  - **LightGBM**：每個預測日各一棵梯度提升樹模型（Huber 損失、300 輪、7 片葉子、取樣 0.8）。
    特徵是每個時間窗的摘要：各因子最後一天的值、整個窗與最近 5 天的變化、白銀 1/2/3/5/10/20 日對數報酬率與日報酬波動度。
    模型以文字存在檢查點裡，用同樣的 `weights_only` 方式載入。
  - **Chronos**（預設 `amazon/chronos-3-mini`）：預訓練的時間序列模型，零樣本、不訓練，只看時間窗內的白銀價格
    （lookback 就是它的歷史長度，至少 32 天），取中位數預測換算成 T+1…T+H 累積對數報酬率。
    權重在第一次使用時從 Hugging Face 下載；其他因子不使用，因子影響為空。

## 5. 冠軍裁決（App 或命令列訓練）

晉升看**滾動回測的價格準確度**加**顯著性檢定**，不看單一保留集，也不看方向命中率（2026-12 起）：單一段 150–180 筆的分數差 1–2 個百分點和運氣分不開，而各種模型的方向命中率都和「猜多數方向」分不出差異，所以改以「預測價格比『價格不變』準多少」為主。

1. **滾動回測**（`training.rolling_eval`）：最近 40% 的交易日切成 4 段目標日期。每一段都用「之前的資料」
   重新訓練一個新模型（T+H 答案跨進該段的訓練列會被剔除，正規化範圍也只用該段之前的資料），再預測該段。
   直接多日模型看 T+H，其他模型看 T+1：每筆記下預測價格的絕對百分比誤差、「價格不變」（預測價 = 基準日收盤）的誤差與方向是否猜對。分段是依日期切的，所以 lookback 或因子不同的設定也在同樣的目標日期上比較。
2. **顯著性**：把 4 段合併，算模型的 MAPE（`roll_mape`）與「價格不變」的 MAPE（`roll_naive_mape`），
   對兩者逐筆誤差差做單尾 Diebold-Mariano 檢定（`agent.dm_pvalue`，`roll_mape_p`）。相鄰樣本的 T+H 結果互相重疊，
   誤差有自相關，所以變異數用 Newey-West（H − 1 期落後）。方向命中率仍與「永遠猜多數方向」做二項檢定（每 H 筆算 1 筆
   有效樣本，`roll_n_eff`），只供參考。
3. 晉升規則（`agent.should_promote`）：
   - 有效樣本少於 30 筆：不晉升。
   - 挑戰者價格誤差的 p 值沒有小於 0.05（沒有顯著比「價格不變」準）：不晉升，**即使目前沒有冠軍**。
   - 現任冠軍的設定（它存下的參數與因子）在同樣的 4 段重新訓練、評分；它沒有顯著比「價格不變」準，
     或是舊冠軍沒有滾動回測的價格誤差紀錄：顯著的挑戰者直接取代。
   - 冠軍設定也顯著：挑戰者的滾動 MAPE 要比冠軍設定小才晉升。
4. 保留集分數照樣計算，在 App 顯示、隨匯出提供給頁面門檻使用，但不再決定晉升。
5. 晉升時寫 `champion.pt`，meta 另存 `rolling`（滾動回測摘要）；匯出 JSON 的 `model.rolling` 帶出這份摘要（舊冠軍為 null）。
   每次訓練都會覆寫 `best.pt`（不論是否晉升）。
6. 代價：每次訓練多訓練 4 個（有冠軍時 8 個）模型。LSTM 約多 2–4 分鐘，BiGRU 可能多 10–20 分鐘；LightGBM、Chronos 幾秒。

2026-12 用 5 年真實行情檢查（T+3，501 筆、有效 167 筆，猜多數 53.3%）：LSTM 49.9%（p = 0.84）、
LightGBM 54.1%（p = 0.47）、Chronos 52.9%（p = 0.59），都不會晉升。

## 6. 匯出（silver-ai-trader `python -m silver_trader.export`）

1. 用 `SILVER_DATA_TOKEN`（唯讀即可）從 `silver-ai-data` 還原備份到暫存目錄；App 自己的資料目錄不會被動到。
2. 挑選模型：依序 `champion.pt`、`best.pt`，讀不了的檔案跳過（壞掉的冠軍檔不會讓匯出失敗）。
3. 抓最新行情，沿用模型存檔時的 lookback、因子與正規化範圍重建資料集，只做推論。
   - 已存的因子名稱或順序與目前程式不同：直接失敗（要求重新訓練），避免輸入錯位。
   - 舊模型沒有存正規化範圍：改用目前資料計算（`scaling = "refit"`），重新訓練後就會固定。
4. 在目前資料的保留集上重新評分。這段保留集永遠在模型訓練段之後，所以是**滾動的樣本外分數**。
5. 預測紀錄與執行紀錄寫在暫存目錄，結束後丟棄。

### 輸出 JSON（`schema = 1`）

| 欄位 | 內容 |
|---|---|
| `schema`、`symbol`（`"SI=F"`）、`source`、`app_url`、`generated_at` | 格式與產生時間（UTC） |
| `base_date`、`base_price` | 最新日 K 的日期與收盤價 |
| `path[]` | 逐日預測：`date`、`price`、`p_up`（只有方向類模型有） |
| `model.source`、`model.champion` | 實際載入的模型；`champion = false` 代表冠軍檔讀不到、改用最近一次訓練的模型 |
| `model.method`、`model.horizon` | `direct` / `recursive`；實際輸出天數（直接多日模型 = H） |
| `model.holdout_da`、`holdout_n`、`holdout_up` | T+1 方向命中率、筆數、實際上漲比例（實際載入的模型、目前資料） |
| `model.holdout_da_h`、`holdout_n_h`、`holdout_up_h` | 同上，T+H（只有直接多日模型） |
| `model.scaling` | `frozen`（沿用訓練時範圍）或 `refit`（舊模型，用目前資料） |
| `model.out_of_range_factors` | 最新值超出訓練範圍的因子名稱 |
| `model.placeholder_factors` | 模型有用到、但這次資料來源失敗而以中性值補位的因子名稱 |
| `model.algorithm`、`pred_target`、`lookback`、`n_factors`、`trained_at` | 模型資訊（`trained_at` 只在載入冠軍時有值） |
| `drivers[]`、`drivers_horizon` | 因子敏感度（把最後一天的因子 ±5% 看預測價變化；多日模型看 T+H） |
| `live_quote`、`data_sources` | 即時報價；真實資料來源數 / 總數 |

這些欄位由 `python/tests/test_export.py` 的 `CONSUMER_FIELDS`、`CONSUMER_MODEL_FIELDS` 固定；改名或移除會讓測試失敗。

## 7. 排程（claude repo `.github/workflows/silver-ai-forecast.yml`）

- 主要觸發：排程任務「靶材新聞每日觸發與摘要」（Claude Code 雲端排程，台北 07:27）以 `workflow_dispatch` 觸發。
- 備援：GitHub 排程 `23 22 * * 1-5`（UTC，即台北週二至週六 06:23）；workflow 註解記載實際常延遲數小時。
- 每次 checkout `silver-ai-trader` 預設分支最新版（未固定版本），Python 3.12。
- 檔案有變化才 commit；push 失敗時 pull --rebase 後重試，最多 4 次。
- 匯出失敗時 workflow 失敗、舊檔保留；頁面最多沿用 4 個日曆天（見第 8 節）。

## 8. 使用端（claude repo `metal_alert/`）

依序檢查，任一項不通過就改用統計模型，並把原因寫在頁面上：

1. **格式**：檔案存在、`schema == 1`、`symbol == "SI=F"`、所有價格大於 0。
2. **新鮮度**：`generated_at` 距 metal_alert 執行時不超過 4 個日曆天。
3. **命中率門檻**（`hit_rate_issue`，失敗就不採用；看晉升時存下的滾動回測 `model.rolling`，不看保留集）：
   - `model.champion == false`：不採用（沒有通過晉升裁決）。
   - 沒有 `model.rolling`，或沒有價格誤差欄位 `mape` / `naive_mape` / `mape_p`（改用價格準確度晉升前上任的冠軍）：不採用。
   - 有效樣本 `n_eff` 少於 30 筆：不採用。
   - 滾動 MAPE 沒有**小於**「價格不變」（相等也不採用），或 `mape_p` ≥ 0.05：不採用。方向命中率只顯示。
   - 保留集分數照樣顯示在頁面上，但不參與判斷：150–180 筆、重疊的多日結果，差 1–2 個百分點和運氣分不開。
4. **基準日落後**：AI 的 `base_date` 落後頁面最新日 K 超過 2 個交易日（只排除週末）：不採用。
5. **套用方式**：白銀頁面預測最新日 K 之後的 3 個平日（`config/metal_alert.yaml` 的 `forecast_days`；其他金屬 5 個）。第 k 天的中心線 =
   AI 第 k 天預測價 ÷ AI 基準價 × 頁面最新收盤。
   - 這是近似：AI 基準日落後 1–2 天時，AI 的 k 日漲跌被套到從最新收盤起算的 k 天，AI 沒看到的那 1–2 個交易日不在預測內。
   - 至少涵蓋 3 天且包含預測期的最後一天才採用。
6. **區間與上漲機率**：
   - 50% / 80% 區間的寬度用統計模型的波動（EWMA）與殘差分位數，以 AI 中心線為中心。
   - 上漲機率：z = ln(AI 第 H 天預測價 ÷ 基準價) ÷ (統計模型日波動 × √H)，H = 頁面預測天數；p_up = 殘差分布平移 z 之後大於 0 的比例。
   - 所以區間描述的是統計模型的誤差，不是 AI 的誤差。
7. **頁面顯示**：採用時，模型判讀區列出滾動回測價格誤差（MAPE、價格不變、p 值、段數、有效樣本）與滾動命中率（僅供參考）、保留集 T+1 / T+H 命中率與猜多數方向、輸入正規化方式、
   超出訓練範圍的因子、補位的因子、訓練與產生時間。

## 9. 風險與處理

| 風險 | 處理 |
|---|---|
| 冠軍很少更新（只在手動訓練時） | 接受。頁面門檻看的是晉升當時的滾動回測，不會每天重算；模型之後變差時門檻擋不下，只能從每天重算的保留集分數（頁面顯示）看出來，必要時重新訓練 |
| 分數不顯著（保留集約 70–180 筆，多日樣本重疊） | 晉升與頁面門檻都改用滾動回測加二項檢定（每 H 筆算 1 筆有效樣本，p < 0.05） |
| 晉升看 T+1、頁面用 T+H | 已修正：直接多日模型以 T+H 方向命中率晉升，和頁面門檻一致 |
| 正規化範圍漂移、資料洩漏 | 已修：訓練段固定範圍、隨模型存檔；超出範圍的因子列在頁面。舊模型標示 `refit` |
| 因子清單改變 | 名稱或順序不符時匯出失敗；新增預設開啟的因子會讓舊模型無法預測，需重新訓練 |
| 資料來源被擋（CI 上常見 Google Trends、StockTwits） | 列出補位因子並顯示在頁面；觀察幾次後再決定是否加門檻或停用該因子 |
| 跨 repo 未固定版本 | 接受（單一維護者）；欄位由測試固定。必要時可改成固定 SHA |
| 匯出漏跑或失敗 | 頁面最多沿用 4 個日曆天、基準日最多落後 2 個交易日，之後退回統計模型 |
| 美國假日 | 交易日只排除週末；頁面以相對漲跌套用，日期不必完全對齊 |
| 日 K 可能是盤中未完成的 K 棒 | 未處理；觀察中 |

## 10. 考慮過的替代方案

- **全部用 AI（含區間）**：保留集太小、樣本重疊，AI 自己的分位數比統計模型的區間更不穩定，暫不採用。
- **混合兩條中心線**：需要決定權重，且兩者方向命中率都接近隨機；改以門檻擇一。
- **在 CI 定期重新訓練**：需要可寫入的 token、會和 App 的備份競爭、保留集小時冠軍會頻繁更替；不採用。
- **保存每次匯出的預測紀錄做線上對帳**：匯出的保留集分數已是滾動樣本外，暫不需要；分數證明誤導時再考慮。
- **改用不需正規化範圍的特徵（報酬率、滾動 z 值）**：等於重新設計模型；先以固定範圍解決。

## Implementation Plan (as built)

本節是現況程式碼的對照表（步驟 1–5 描述現有行為，步驟 6 是測試）。

**silver-ai-trader（路徑相對於 repo 根目錄）**

1. `python/silver_trader/export.py` `build(days=3, top=8, store=None, home=None)`：
   - 暫時把 `SILVER_TRADER_HOME` 指到暫存目錄，`storage.restore()` 還原備份。
   - `pipeline.load_saved()` 取得 (模型, meta, 標籤)，`mp` = meta 裡的訓練參數，只用來取 `history_years`。
   - `market.load_market()` → `pipeline.run(md, TrainParams(future_days=days, history_years=mp.history_years), …, "predict")`。
   - 組 JSON；分數取自 `r.challenger`（這次載入的模型在目前資料上的保留集分數，變數名沿用挑戰者）；
     `_out_of_range()` 比對最新一天與存下的範圍；`market.placeholder_factors()` 依資料來源狀態找出補位因子。
2. `python/silver_trader/pipeline.py` `run()`：
   - predict 分支：`load_saved()`；meta 的訓練參數覆蓋呼叫端傳入的 `TrainParams`，但 `future_days`、`history_years`
     用呼叫端的值（`future_days` 不會改變模型的 H，H 由模型本身的 `horizon` 決定）；
     因子 = 預設全開再以 meta 的 `factors` 覆蓋；`feature_keys` 不符就 `RuntimeError`；
     `build_dataset(…, scalers=scalers_from_meta(meta))`。
   - 訓練分支：`build_for_training()` 只用訓練段計算正規化範圍；`best.pt` 與 `champion.pt` 的 meta 存
     `params`、`factors`、`feature_keys`、`scalers`；冠軍比較由 `_score_champion()` 用冠軍自己的 lookback、因子與
     `scalers` 重建資料集，從 `len(cds.X) − hold` 開始評分（先確認第一個保留集目標日與挑戰者相同）。
2a. `python/silver_trader/tabular.py`：`LightGBMModel`、`ChronosModel`，和 `SilverModel` 同樣提供
   `predict(X)`（回傳標準化的多日報酬率）、`config`、`horizon`、`multi_stats`、`state_dict()`；
   `models.build_model()` / `load_model()` 依演算法分派，`training.train_model()` 對它們呼叫 `fit()`；
   設定裡的 `price_range` 用來把時間窗的價格欄還原成美元。
3. `python/silver_trader/dataset.py`：`build_dataset(frame, lookback, selected, max_samples, scalers, fit_rows)`、
   `build_for_training()`、`scalers_to_meta()` / `scalers_from_meta()`、`split_holdout()`。
4. `python/silver_trader/predict.py`：`forecast()` 的直接多日模型回傳 `min(days, horizon)` 天；
   `score_holdout()` 回傳 `holdout_da/mape/n/up`，直接多日模型另有 `holdout_da_h/n_h/up_h`（只算 T+H 已有實際價格的樣本）。
4b. `python/silver_trader/training.py` `rolling_eval(frame, p, factors, folds=ROLL_FOLDS, test_frac=ROLL_TEST_FRAC)`：
   回傳 `roll_da/roll_n/roll_n_eff/roll_majority/roll_p/roll_horizon/roll_folds`；`pipeline.run()` 對挑戰者與
   `_champion_config()` 取得的冠軍設定各跑一次，`agent.should_promote(champ_roll, challenger)` 裁決；
   `agent.binom_sf()` 是精確的二項尾端機率。
4a. `python/silver_trader/train.py` `train(overrides, store=None, home=None, upload=True)`：還原備份到暫存目錄，
   以冠軍 meta 的參數與因子為基礎（沒有冠軍就用存下的設定），套上 `--future-days`、`--algorithm`、`--pred-target`、
   `--lookback`、`--epochs`、`--seed`，跑 `pipeline.run(…, "train_new")`（冠軍裁決同第 5 節），再備份回 silver-ai-data，印出摘要 JSON。

**claude repo**

5a. `.github/workflows/silver-ai-train.yml`（手動觸發）：執行 `python -m silver_trader.train --future-days 3`，
   成功後用 `gh api` 觸發 `silver-ai-forecast.yml`。`SILVER_DATA_TOKEN` 需可寫入；App 若仍開著舊狀態，
   下次自動備份會蓋掉命令列訓練的結果，所以訓練後要在 App 內「從 GitHub 還原」或重新啟動 App。

5. `.github/workflows/silver-ai-forecast.yml`：缺 `SILVER_DATA_TOKEN` 時直接失敗；`cd silver-ai-trader/python` 後執行
   `python -m silver_trader.export -o "$GITHUB_WORKSPACE/data/metal_alert/silver_ai.json" --days 3`；有變化才 commit。
6. `metal_alert/silver_ai.py`：`load()`（第 8 節檢查 1–3）、`center_for()`（檢查 4–5）、`model_info()`（整理給頁面）；
   `metal_alert/engine.py` `_forecast()` 依序呼叫，通過就把中心線傳給 `metal_alert/forecast.py` `forecast(daily, center=…)`，
   否則記下原因並用統計模型；`metal_alert/template.html` 的 `renderAiForecast` 顯示模型判讀區。

**測試**

| 規則 | 測試 |
|---|---|
| 匯出欄位（給 metal_alert） | silver-ai-trader `python/tests/test_export.py::test_export_keeps_the_fields_metal_alert_reads` |
| 冠軍檔壞掉時改用最近一次訓練的模型、`champion = false` | `test_export.py::test_export_falls_back_to_latest_model_when_champion_is_unreadable` |
| 因子順序不符時拒絕預測 | `test_export.py::test_predict_refuses_a_model_with_reordered_factors` |
| 補位因子 | `test_export.py::test_export_lists_placeholder_factors` |
| 正規化範圍只用訓練段、隨模型存檔 | `test_export.py::test_training_saves_scaling_fitted_on_training_rows_only` |
| 預測沿用存下的範圍、列出超出範圍的因子 | `test_export.py::test_export_reuses_saved_scaling_and_flags_new_highs` |
| 舊模型（沒存範圍）仍可預測 | `test_export.py::test_old_models_without_saved_scaling_still_predict` |
| 直接多日模型以 T+H 命中率晉升 | `test_core.py::test_direct_multi_day_models_are_promoted_on_t_plus_h` |
| 命令列訓練改成 3 日模型（H 不同視為沒有冠軍）並備份 | `test_export.py::test_command_line_training_switches_to_a_three_day_model` |
| 匯出不改動 App 資料目錄 | `test_export.py::test_export_uses_backed_up_champion` |
| 門檻失敗就不採用、至少 20 筆、贏過猜多數方向 | claude `tests/test_silver_ai.py::test_hit_rate_check_fails_closed`、`test_hit_rate_check_must_beat_guessing_the_majority_direction` |
| 基準日落後與相對漲跌套用 | `tests/test_silver_ai.py::test_center_for_rebases_when_a_new_session_has_opened` |
| 頁面顯示命中率基準、正規化、超出範圍與補位因子 | `tests/test_silver_ai.py::test_engine_shows_base_rate_and_placeholder_factors` |

執行：silver-ai-trader `cd python && python -m pytest -q tests`；claude repo `set -o pipefail; python -m pytest -q`。

未涵蓋：AI 基準日晚於頁面最新日 K（日 K 過舊）、保留集為 0 筆、盤中未完成的日 K。
