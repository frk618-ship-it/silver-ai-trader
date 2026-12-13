# Stage 9: Implementation Readiness Test

Target: `docs/designs/forecast_pipeline.md`, DetailedRange lines 87-100 ("Implementation Plan (as built)").

Reviewers (each in a fresh context):
- `egm-implementation-readiness` (implementation-readiness-standard)
- `egm-codebase-details` (implementation-readiness-standard)
- `egm-style`

**Verdict:** needs revision. There are no Blockers. The call chain, function names and signatures match the code. What is missing is the model-selection fallback behaviour, the factor compatibility rule, and the mapping from rules to tests. The reviewers also confirmed several real defects in the described code paths.

## Part A: egm-implementation-readiness (0 Blockers, 3 Majors, 5 Nits)

### A-M1. 🟡 Step 1 misstates model selection, and the scores can describe a different model
- `build()` loads `champion.pt` if it exists, otherwise `best.pt`, without a try/except.
  - A corrupt `champion.pt` therefore fails the whole export.
  - `pipeline.run` chooses its own file and silently skips one that will not load. The two places use different error handling.
- `holdout_da`, `holdout_mape`, `holdout_n` and `trained_at` always come from `agent.champion()`, even when `best.pt` was the model loaded.
- Fix:
  - State the selection order and the error behaviour.
  - State the source of each `model.*` field.

### A-M2. 🟡 Step 2 leaves out the factor compatibility rule
- Factors are `{**default_factors(), **meta.factors}`, a merge with today's defaults.
- The caller's `factors` argument is ignored.
- Only `n_feat` is checked.
- Consequences:
  - If a new optional factor is added to config.py, every export fails until a retrain. The page then falls back to the statistical model after 4 days.
  - If factors are renamed or reordered but the count stays the same, the inputs are silently misaligned.
- Fix: document the rule "changing the factor list requires a retrain".

### A-M3. 🟡 Step 6 names tests without saying what each one proves
- Covered:
  - `test_export_multi_model` (direct, H=5)
  - `test_export_uses_backed_up_champion` (recursive, 7 days)
  - `test_center_for_rebases_when_a_new_session_has_opened` (lag 1 accepted, more than 2 rejected)
  - Hit-rate gate tests in `claude/tests/test_silver_ai.py`
- Not covered:
  - `best.pt` fallback
  - A corrupt `champion.pt`
  - Factor or `n_feat` drift
  - An AI `base_date` newer than the page's latest daily bar
- Fix: add the run commands and a rule-to-test map.

### Nits
1. Step 1 should say that `days` only matters for recursive models; `multi` models are capped at `model.horizon`.
2. Step 2 should note that predict mode still writes the run log and predictions, and that the `holdout_da_h` window is the last 15% of today's data, not the window used at training time.
3. Step 4 leaves out workflow details:
   - the missing-token guard
   - `SILVER_DATA_REPO`
   - Python 3.12
   - commit only when the file changed
   - unpinned checkout
4. Step 5 leaves out how `days` and `last_date` are built (`next_weekdays`, New York date). engine.py uses one message for both the lag case and the coverage case.
5. When `ai_date` is later than `last_date` (stale daily bars), `_weekdays_between` returns 0 and the path is applied as if there were no lag. This is undocumented.

## Part B: egm-codebase-details

What checks out:
- `build()` call (export.py:59-61)
- predict-branch order and overrides (pipeline.py:142-160, 198)
- `forecast` returns `min(days, horizon)` (predict.py:93-94)
- `holdout_da_h` only counts rows with a T+H price (predict.py:165-171)
- workflow steps
- consumer call chain (engine.py:28-40)
- all test files exist

### B-M1. 🟡 The pipeline's champion→best.pt fallback can never be reached during an export
- `build()` picks and loads the file itself, with no try/except (export.py:52, 55).
- Step 1 says it reads "冠軍 meta" (the champion's metadata), but the file can be best.pt.

### B-M2. 🟡 "因子用 meta 的 factors" (factors come from the metadata) hides a defect
- The defaults are merged in (pipeline.py:156).
- `feature_keys` is not compared in predict mode (pipeline.py:164 checks the count only), even though `_try_load` checks it (pipeline.py:114).
- Result: an added factor stops the export; a reordered one silently permutes the inputs.

### B-M3. 🟡 A model that never became champion can be published without any gate
- `best.pt` is overwritten after every training run, including runs that were not promoted (pipeline.py:184).
- With no champion, `holdout_*` is null (export.py:57, 84-86). For a recursive model `holdout_da_h` is also null.
- `hit_rate_issue` treats a missing rate as usable (silver_ai.py:32-35).

### B-M4. 🟡 Inference scaling is not the training scaling
- The scalers are rebuilt from each run's data window (dataset.py:103-107).
- Only `multi_stats` is saved (models.py:129-131).

### Nits
1. `holdout_da_h` is produced only for `multi` models with `horizon > 1` and a non-empty holdout. Otherwise the page silently uses the database `holdout_da`.
2. Recursive targets return 7 days. Only direction and dual targets produce `p_up`.
3. Predict mode has side effects (`add_run`, `log_predictions`, `resolve_predictions`) and skips `_compatible`.
4. Not documented in step 1:
   - the `build()` signature and its temporary override of `SILVER_TRADER_HOME`
   - that `load_market()` aborts on a live-quote deviation (market.py:222-223)
   - that `base_date` and `base_price` come from different frames that share the same last row
5. Not documented in step 4 (workflow):
   - token guard
   - repo env
   - `cd`
   - Python 3.12
   - retry back-off
   - unpinned checkout
6. Not documented in step 5:
   - `model_info()` runs only when a centre line exists
   - `daily[-1].close` can be the live intraday price during an open session
   - one message covers both the lag and coverage failures
7. Paths are not repo-relative. Items 1-3 lack the `python/` prefix, and items 4-5 do not name the `claude` repo.
8. The claude-repo tests are not named. They are `tests/test_silver_ai.py` (11 tests), `tests/test_metal_forecast.py` and `tests/test_metal_alert.py`.
9. The shared helper `python/tests/fakes.py` is not documented.
10. **`test_export.py:47` is an assertion that can never fail.** "匯出不可改動 App 自己的資料目錄" (the export must not change the App's own data directory) checks `tmp_path/"out"/"models"`, but the App home is `tmp_path/"app"`. The Elephant (the main agent) verified this. There are also no tests for the `best.pt` fallback, a corrupt champion, factor changes, or `hold == 0`.

## Part C: egm-style (0 Blockers, 4 Majors, 6 Nits)

### Majors
1. 🟡 `future_days`, H and `horizon` are used inconsistently (lines 92-95 vs 34 and 56). Say where `horizon` comes from, and that overriding `future_days` does not change H.
2. 🟡 Steps do not name their repo, and three path styles are mixed. Add a repo prefix to each step, or split the list by repo.
3. 🟡 "每一步都是現有行為" (every step is existing behaviour) overclaims, because step 6 lists tests rather than behaviour. "metal_alert 相關測試" names no file. Either list the tests and what each checks, or narrow the claim to steps 1-5.
4. 🟡 In predict mode, `challenger` needs a note: it holds the loaded model's holdout score on current data, and it is the source of `holdout_da_h` and `holdout_n_h`.

### Nits
1. The heading "Implementation Plan (as built)" contradicts itself and is the only unnumbered English heading. Consider "## 9. 實作對照（現況）".
2. "供實作面審查" (for implementation review) repeats line 3.
3. "用 meta 的 params 覆蓋" (overwrite with the meta params) has no object.
4. `mp` is not defined.
5. "還原" (restore) has no object.
6. The arrows in "`load()` → `center_for()` → `model_info()`" imply a pipeline. "`_forecast()` 串接" (chains `_forecast()`) is vague.
