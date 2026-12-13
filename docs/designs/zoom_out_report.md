# Stage 5: Initial Zoom Out Review

Target: `docs/designs/forecast_pipeline.md` (full file, lines 1-100)
Reviewers: `egm-zoom-out` (standard: zoom-out-standard), `egm-inventive-catalyst` (Mode: REVIEW). Both ran in fresh contexts.
GoldfishContext: 9 files in silver-ai-trader `python/silver_trader/` (config, dataset, models, training, predict, pipeline, agent, storage, export); in the claude repo, `.github/workflows/silver-ai-forecast.yml` and `metal_alert/{silver_ai,engine,forecast}.py`.

## Part A: egm-zoom-out

**Verdict: Needs revision.** 0 Blockers, 4 Majors, 4 Nits. The document is accurate and has enough context for a reader. The gaps are in how the root problem is framed (the rule that decides when the AI is trusted) and in the contract between the two repos.

### A1. 🟡 Major: the gate uses the wrong baseline and ignores evidence the system already produces
Scope: §7 step 3 ("低於 50% 不採用"), §8 bullet 3, §5 step 4 ("寫在暫存目錄，結束後丟棄"), §1.

- **The 50% bar answers the wrong question.** The goal is to replace the statistical centre line. The real test is "is the AI better than the statistical model it replaces?", not "is it better than a coin flip?".
- **Two different scores feed the gate.**
  - `holdout_da` comes from agent.db and is frozen at promotion time.
  - `holdout_da_h` is recomputed at export on the current data window.
  - The `method` field decides which one is used.
  - No minimum sample count is checked (`holdout_n_h` is ignored).
- **Live evidence is thrown away.** The export already runs `log_predictions` / `resolve_predictions` (pipeline.py lines 223-224), then discards the result in a temp directory.
- **Fix.** Export one hit rate with its n: the live reconciled rate when there are enough samples, otherwise the holdout rate. Compare it against the statistical model's own backtest hit rate, which forecast.py already computes.

### A2. 🟡 Major: input normalisation is refit on every data window, so the 防偷看 (no-peeking) claim is incomplete and inference inputs drift
Scope: §3 因子 ("用整段資料的 min/max 正規化"), §3 防偷看, §5 step 2.

- `build_dataset` (dataset.py lines 103-107) fits each feature's min/max on the whole frame, holdout included. So the holdout DA/MAPE is computed on a scale that already "knows" the holdout's extremes.
- The scalers are not saved with the model. In predict mode they are refit on the rolling `md.recent(history_years)` window, so the same price maps to a different 0-1 value than it did in training.
- `multi_stats` (the output statistics) are saved; the input scalers are not.
- §3 防偷看 only covers target leakage.
- **Fix.** Fit the scalers on the training split only and save them with the model, the same way `multi_stats` is saved.

### A3. 🟡 Major: unpinned cross-repo dependency with an implicit contract
Scope: §6 ("每次 checkout silver-ai-trader 的預設分支最新版，沒有固定版本"), §5 step 3 (schema 1).

- Any push to silver-ai-trader main changes production output on the claude repo's page at the next run. Nothing in the consumer repo reviews or tests it.
- "Schema 1" has no shared definition and no compatibility test.
- A code change can silently pair with an old champion.pt. The only guard is the `n_feat` check (pipeline.py line 164).
- **Fix.** Pin the checkout to a tag or SHA, and name the JSON fields the consumer relies on (in this doc or in test_export.py).

### A4. 🟡 Major: the `--days 7` and per-date `path` contract is vestigial; the consumer ignores the dates
Scope: §5 step 3, §7 step 5, §8 bullet 2.

- The producer is asked for 7 days, delivers H = 5, and attaches weekend-only "trading day" dates. The consumer maps by index and discards the dates.
- The exact-date fallback branch ("舊行為", the old behaviour) is effectively dead, because engine.py always passes `base_price` and `last_date`.
- **Fix.** Make the contract an ordered list of cumulative returns over H, set `--days` equal to H, and drop the date-matching branch. The §8 holiday limitation then mostly disappears on the consumer side.

### A5. 🟢 Nit: dead or redundant parameters in the export path
- `export.build()` loads the model only to read `history_years`, and `pipeline.run` then loads it again.
- `config.default_factors()` is passed in but overridden by the meta factors.
- `TrainParams(future_days=days)` cannot change a `multi` model's horizon.

### A6. 🟢 Nit: the best.pt fallback is near-dead, and when it fires the metadata describes the wrong model
- The first training auto-promotes, so champion.pt almost always exists.
- If the fallback fires, `holdout_da`, `holdout_mape` and `trained_at` still come from `agent.champion()`, which describes a different model.

### A7. 🟢 Nit: altitude drops in §3 and §4
Function and variable names (`X_live`, `_multi_rows`, index ranges) belong in the Implementation Plan section. §3 and §4 should describe boundaries and the model artifact contract.

### A8. 🟢 Nit: small inaccuracies and an operational dependency
- §3 says the holdout is "至少 20 筆" (at least 20 rows), but `split_holdout` can return fewer (`min(20, n//4)`). The 20-row minimum is enforced by `should_promote`.
- §6: freshness relies on `MAX_AGE_DAYS` = 4. The doc should state that after a missed run, the old AI centre line stays in use for up to 4 days.

Not flagged:
- The overall flow is reasonably minimal.
- No premature optimisation.
- Swapping only the centre line through `center=` reuses forecast.py cleanly.

## Part B: egm-inventive-catalyst

Step 0: a real contradiction exists. Several trade-offs are presented as fixed when a different structure would remove them. All findings are advisory.

### B1. 🟡 Major: the AI centre line is paired with the statistical model's uncertainty
Scope: §1 ("50% / 80% 價格區間仍沿用統計模型"), §7 step 6.

- **False compromise.** The bands are the Ridge model's residual quantiles re-centred on the AI path. `p_up` is the AI's 5-day move expressed in the statistical model's sigma units. So the bands say nothing about how wrong the AI usually is.
- **Resolution (Preliminary Action + Beforehand Cushioning).** In export, compute per-horizon quantiles of the champion's holdout residuals and emit them in the JSON (schema bump). The consumer uses them when n is large enough and falls back to the statistical bands otherwise.
- **Liabilities.**
  - Small n makes the quantiles noisy, so they need a minimum-n guard or shrinkage.
  - Schema-2 migration.
  - The page has two band sources to explain.

### B2. 🟡 Major: live accuracy is generated daily and then discarded, so the gate relies on a backtest
Scope: §5 step 4, §8 bullet 3.

- **False compromise.** Each export already logs and resolves predictions, then deletes them with the temp directory.
- **Resolution (Blessing in Disguise + Self-Service).** Persist a ledger, for example `data/metal_alert/silver_ai_ledger.json`. Emit a rolling live T+H hit rate with its n. Gate on it once n is large enough, and on holdout scores until then.
- **Liabilities.**
  - Another stateful artifact.
  - Gating stays noisy for weeks until enough outcomes resolve.
  - More commit contention in the claude repo.
  - If the ledger goes to silver-ai-data instead, it needs a write token and a separate file, so it does not collide with silver-state.zip.

### B3. 🟡 Major: champion compatibility ignores input scaling
Scope: §3, §5 step 2.

- **False compromise.** The scalers are rebuilt from the current frame (dataset.py line 105) and are not stored in the champion meta (pipeline.py lines 184 and 212). The frozen champion therefore sees drifted inputs. The export-time `holdout_da_h` uses the same drifted scaling.
- **Resolution (Preliminary Action).** Freeze the per-factor scalers in the meta at training time and reuse them in predict mode, keeping a legacy fallback. A more structural alternative is scale-invariant features (returns, rolling z-scores), at the cost of retraining.
- **Liabilities.**
  - Inputs outside the training range need a warning or clip policy.
  - Meta format change.
  - The feature alternative invalidates current champions.

### B4. 🟡 Major: unattended daily pipeline, manual-only model refresh, and a freshness gate on the wrong timestamp
Scope: §8 bullet 1, §7 step 2.

- **False compromise.** A champion trained months ago passes the freshness gate indefinitely, because only `generated_at` is checked. `trained_at` is exported but no gate uses it. `should_promote` is already an automatic decision rule.
- **Resolution.**
  - Cheap Dispensables: a scheduled ephemeral training job, for example weekly, that applies `should_promote` and writes back to silver-ai-data.
  - At minimum: a watchdog on `trained_at` age in silver_ai.py.
- **Liabilities.**
  - CI time and a write-scoped secret.
  - Races with the App's backup.
  - Promotion churn on noisy holdouts.
  - A training failure path the export must tolerate.

### B5. 🟡 Major: lag is handled by shifting the forecast horizon instead of producing a longer path
Scope: §5 step 3, §7 step 5.

- **False compromise.**
  - Lag = 1 is the normal case for most hourly page builds once a new session opens.
  - `center_for` pairs AI day k with page day k, so the centre line is the AI path shifted by the lag.
  - Proper alignment (p_{k+lag}/p_lag) needs more than H = 5 days. `--days 7` was evidently meant to provide that margin, but the multi head caps output at H.
- **Resolution.**
  - Train with `future_days` = 5 + MAX_LAG_DAYS (7), then slice from offset `lag` and rebase on the AI's own day-`lag` price.
  - Complementary: trigger the export when a new daily bar appears.
- **Liabilities.**
  - A longer H removes more training rows.
  - T+7 accuracy is usually lower and changes what the gate measures.
  - More workflow runs.

### B6. 🟢 Nit: model code and weights are versioned separately
Scope: §6.

- **Resolution (Intermediary).** Record the training commit SHA in the champion meta and backup. The workflow restores the state first, then checks out that SHA or a compatible tag.
- **Liabilities.**
  - Two-phase workflow.
  - Old SHAs must stay reachable.
  - Fixes do not reach old champions until a retrain.

Not counted as false compromises:
- The holiday calendar gap (a known fix).
- The 4-day and 2-day thresholds (reasonable tuning).
