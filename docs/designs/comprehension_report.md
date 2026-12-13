# Stage 6: Comprehension Test

Target: `docs/designs/forecast_pipeline.md`. FeatureRange is lines 1-86; DetailedRange is lines 87-100.
Reviewer: `egm-comprehension`, fresh context. It read only the target document and no linked files. No document standard applies.

### What this proposes
(Paraphrase of FeatureRange, lines 1-86)
This is an as-built record, so it describes current behaviour rather than a change. On the `/metals/` precious-metals alert page, the centre line of the one-week silver forecast now comes from a "champion" neural model trained in `silver-ai-trader`. The 50% and 80% price bands still come from an existing statistical model. A person starts training by hand in a Streamlit app. Each new "challenger" model is scored on the same holdout set (the last 15% of samples) as the current champion. It replaces the champion if its T+1 directional accuracy is more than 1 point better; if the gap is within 1 point, MAPE decides. The weights and the SQLite `agent.db` are backed up to a private repo, `silver-ai-data`. Every trading day, a GitHub Actions job in the `claude` repo restores that backup, fetches the latest market data, runs inference only, and commits `silver_ai.json`. An hourly alert job reads that file and runs a series of checks: schema and price sanity, freshness of 4 days or less, hit rate of at least 50%, and a base date no more than 2 trading days behind. It then applies the AI path as relative price moves on top of the latest close. If any check fails, it falls back to the statistical centre line and shows the reason on the page.

### How the existing system works, per this document
(Paraphrase of DetailedRange, lines 87-100)
`export.build()` restores the backup and reads the champion's metadata. It loads market data and calls `pipeline.run` in "predict" mode, passing the caller's `future_days` and `history_years`, then assembles the JSON. In predict mode, `pipeline.run` loads `champion.pt`, or `best.pt` if there is no champion. It takes the stored hyperparameters and factors from the model file, except `future_days` and `history_years`, which come from the caller. It then re-scores the model on a fresh holdout split. `predict.forecast()` returns at most `min(days, horizon)` days for the `multi` target, and `holdout_da_h` counts only holdout samples whose T+H actual price is already known. On the consumer side, the workflow installs requirements, runs the export and commits the JSON. Then `silver_ai.load()` → `center_for()` → `model_info()` feed `engine._forecast()`, which passes the centre line into `forecast.forecast(daily, center=...)`. The tests are listed in both repos.

### Findings

1. 🟡 **Major (line 75 vs §5).** The JSON field `method` (`direct`/`recursive`) is never listed in the §5 schema, and its relationship to the `multi` target is not stated. A reader cannot tell which hit rate actually gates the page: `holdout_da_h` (T+H) or `holdout_da` (T+1, frozen at promotion). `schema`, `symbol` and `generated_at` are also missing from the schema list, so §5 is not the full contract.
2. 🟡 **Major (lines 8-9, 71, 79).** The statistical model is never described. `p_up` is undefined, and "converting the AI's 5-day move into the statistical model's z-value" is not explained. It is unclear whether the bands are re-centred on the AI line.
3. 🟡 **Major (lines 76-78, 56).** When the AI `base_date` lags, the document does not say whether day k is counted from the AI base date or from the page's latest close. With no offset, a lagged path lands on the wrong days. The length of the page's "week" is also not stated.
4. 🟡 **Major (DetailedRange steps 2-3 vs §3/§5).** `future_days` is overridden to 7, but the model was trained with H = 5. The document never says where the model's actual horizon is stored, or whether the override affects the holdout boundary or which H is used for `holdout_da_h`. `mp` is undefined.
5. 🟡 **Major (lines 47, 53, 93).** What `best.pt` is, and who writes it, is not defined. In the fallback case, the `model.holdout_*` fields come from the champion record, so they describe another model. Because a missing hit rate counts as acceptable, a model that was never promoted could pass without being gated.
6. 🟡 **Major (line 65).** The "Claude daily task" is the main trigger, but the document does not explain what it is, where it runs, or who owns it. Freshness depends on it.
7. 🟢 **Nit (line 94).** In predict mode the fresh score is still called `challenger`, which collides with the §4 meaning. State that it is the reloaded champion's fresh score.
8. 🟢 **Nit (lines 22, 76-77, 91).** The market data source is never named, on either side. Whether both sides use the same source matters for the lag comparison.
9. 🟢 **Nit (lines 29, 60).** The 25 factors are not summarised. The document does not say how `drivers` is computed or whether the page shows it.
10. 🟢 **Nit (DetailedRange 5-6).** Steps 5-6 do not say which function performs which §7 check. "metal_alert-related tests in `tests/`" is too vague to locate.
11. 🟢 **Nit (lines 4, 8).** The site hosting `/metals/` is not named. The repo name `claude` is easy to confuse with the "Claude daily task".
