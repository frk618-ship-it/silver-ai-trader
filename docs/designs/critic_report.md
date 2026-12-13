# Stage 7: Critic Review

Target: `docs/designs/forecast_pipeline.md`, FeatureRange lines 1-86.
Reviewers, each in a fresh context:
- `egm-design` (standard: feature-spec-standard)
- `egm-structural` (standard: feature-spec-standard)
- `egm-style` (no standard)

GoldfishContext: the same code files as Stage 5. The design reviewer also read `market.py`.

## Part A: egm-design. Verdict: does not pass (1 Blocker, 8 Majors, 6 Nits)

### A-B1. 🔴 Blocker: no "Alternatives Considered" section
- Scope: the whole document.
- The standard says a spec fails "if it proposes a single path without proving that other viable designs were considered and rejected".
- Alternatives that are missing:
  - Keep the statistical centre line, or blend the two.
  - Retrain on a schedule in CI.
  - Publish a versioned forecast artifact instead of checking out the trainer's code.
  - Gate on live reconciliation instead of holdout scores.
  - Use absolute AI prices instead of the relative rebasing in §7.5.

### A-M1. 🟡 §8 lists limits but gives no mitigations, and misses the failure modes below
- Fix: turn §8 into a Risks & Mitigations table with columns for risk, trigger, effect on the page, and mitigation or accepted residual risk.

### A-M2. 🟡 Unpinned cross-repo code runs with a write token and a secret
- Scope: §6, "預設分支最新版，沒有固定版本".
- The workflow has `contents: write` on a public repo and exposes `SILVER_DATA_TOKEN`. It installs and runs whatever is on silver-ai-trader's default branch.
- Correctness risk: predict mode compares only `n_feat`, not the stored `feature_keys` (the train path's `_try_load` does compare them). If `OPTIONAL_FACTOR_KEYS` is reordered upstream and the count stays the same, the inputs are silently permuted.
- Fix:
  - Pin the checkout to a SHA or tag.
  - Split the predict job (read-only, holds the secret) from the commit job (write, no secret).
  - Check `feature_keys` in predict mode.

### A-M3. 🟡 Full-range min/max scaling leaks into the holdout and skews training versus serving
- Scope: §3, "每個因子用整段資料的 min/max 正規化".
- The holdout inputs are scaled using the holdout's own extremes, which inflates both the promotion score and the gate score.
- At export, the scalers are refit on the current rolling 2-year window, so any new high or low in a factor shifts every input.
- §3's "防偷看" (anti-leakage) bullet gives a false sense of safety.
- Fix: fit the scalers on the training segment only, and save them with the model, as `multi_stats` already is.

### A-M4. 🟡 Neither promotion nor the page gate can tell skill from noise
- Scope: §4.3, "DA 贏冠軍超過 1 個百分點"; §7.3, "低於 50% 不採用".
- About 490 samples leave a holdout of about 73, so 1 percentage point is less than one sample (1/73 ≈ 1.4 pp).
- The T+5 hit rate rests on about 68 overlapping windows, which is roughly 14 independent observations. The 95% band around 50% is about ±12 pp.
- 50% is the wrong baseline in a trending market: always predicting "up" can beat it.
- Promotion uses T+1 direction, but the page uses a 5-day path. The model is chosen on a different metric from the one it is used for.
- Fix:
  - Compare against a naive baseline instead of a flat 50%.
  - Require a minimum `holdout_n_h`.
  - Align the promotion metric with how the page uses the forecast, for example by scoring the whole path.

### A-M5. 🟡 Changing the target or input shape replaces the champion with no quality floor
- Scope: §4.2 and §4.3.
- An incompatible incumbent counts as "no champion", so one manual training run silently changes the public page.
- Fix: add an absolute floor before promotion, such as beating the naive baseline.

### A-M6. 🟡 The `best.pt` fallback fails open and reports the wrong scores
- Scope: §5.2 and §5.3; §7.3, "沒有命中率時視為可用".
- Export always takes `holdout_*` from `agent.champion()`, whichever file it actually loaded.
- With no champion record and a non-direct model, the scores are null and the consumer accepts the model.
- `model.source` is exported but never checked.
- Fix:
  - Fail closed when the hit rate is missing, or when the source is not the champion.
  - Take the scores from the model that was actually loaded.

### A-M7. 🟡 Fallback data sources silently degrade inference in CI
- Scope: §5.2 and §7.1-7.4.
- Failed factors are filled with neutral values. Google Trends and StockTwits are often blocked from GitHub runner IPs.
- `data_sources.real/total` is exported, but no check uses it.
- Fix: document this behaviour, and gate or fail when real/total drops too low or when a factor the champion was trained on is placeholder-filled.

### A-M8. 🟡 The published forecast is never checked against what happened
- Scope: §5.4, "寫在暫存目錄，結束後丟棄"; §8 bullet 3.
- Fix: reconcile the history of the committed `silver_ai.json` (already in git history) against actual prices. Gate on the live hit rate, or at least display it.

### Nits
1. §7.3 does not match the code. The consumer uses `holdout_da_h` only when `method == "direct"` **and** the value is present; otherwise it falls back to `holdout_da`.
2. §2 and §6 do not say what happens when the export fails. The old JSON stays in use for up to 4 days, plus up to 2 days of lag. The document should state the worst-case staleness and whether anyone is alerted.
3. §5.3 and §7.5 do not say whether the last Yahoo daily bar can be a partial session at 07:27 Taipei.
4. §7.5 does not state that a lagged AI path ignores the 1-2 sessions it never saw.
5. §1 has no measurable goal, such as accuracy compared with the statistical centre line.
6. The workflow comment and the silver_ai.py docstring still say 7 days, but the model outputs H = 5.

## Part B: egm-structural. Verdict: does not pass the feature-spec standard

### B1. 🔴 Blocker: Alternatives Considered is missing
Same as A-B1.

### B2. 🟡 §8 is not a full Risks & Mitigations section
- §8 has no mitigations.
- Risks raised elsewhere in the document are not carried into §8:
  - The unpinned dependency (§6).
  - `SILVER_DATA_TOKEN` being exposed to CI (§5.1).
  - Schedule delay (§6).
  - The days mismatch, 7 requested versus 5 delivered (§5.3).

### B3. 🟡 Goals are implicit and the problem statement is missing
- §1 says what changed but not why.
- Fix: split §1 into Problem / Goals / Non-Goals.

### Nits
4. The code block in §2 has no language tag.
5. Links are used inconsistently. §6 names the workflow file without a link. The cross-repo `../../../claude/...` links only work in a side-by-side checkout and are broken on GitHub, so use absolute repo URLs.
6. Heading style changes at line 87: numbered Chinese headings become an unnumbered English one. Links inside the H2 headings of §4, §5 and §7 make the anchors unstable.
7. The status blockquote has no owner or reviewers (optional).

## Part C: egm-style. No Blockers; the issues are precision, not tone

### Majors
1. 🟡 The "防偷看" (anti-leakage) label in §3 overclaims, because full-data min/max scaling leaks into the holdout. Rename it 「訓練列目標不跨入保留集」 (training-row targets do not cross into the holdout), or list the leak in §8.
2. 🟡 One metric has several names: 命中率, 方向準確率（DA）, T+H 方向命中率, 頁面命中率門檻. Define it once as 方向命中率（DA）, and always add the horizon (T+1 or T+H).
3. 🟡 `method == "direct"` is undefined. The document does not say how it relates to the `multi` target, and `method` is missing from the §5 field list.
4. 🟡 §4.3 switches units ("1 個百分點" versus "1 點"). It also does not say which way MAPE wins, what happens exactly at the 1-point boundary, or the "trails by more than 1" case.
5. 🟡 The holdout minimum of 20 is stated twice with different meanings: §3 reads as a size rule, §4.3 as a promotion precondition. State one rule.
6. 🟡 The §2 diagram shows backup only after training. §4.5 says backup happens after every training or prediction.
7. 🟡 §6: the cron is in UTC, so it fires at 06:23 Taipei, Tuesday to Saturday. "常延遲數小時" (often delayed by hours) is unsupported.
8. 🟡 §7.2: "4 天" (4 days) has no unit (calendar or trading days) and no reference time, unlike §7.4.
9. 🟡 "實際是 5 天" (§5.3) and "AI 的 5 日漲跌" (§7.6) should be written as H (default 5).
10. 🟡 §7.6: the `p_up` calculation cannot be reproduced from the text. Write the formula in words.

### Nits
11. "冠軍模型" (champion model) is used before §4 defines it.
12. Drop "完整" (complete) on line 9.
13. "保護機制" (protection mechanisms) would read better as "退回統計模型的條件" (conditions for falling back to the statistical model).
14. "供 EGM 審查使用" (for EGM review) is process metadata.
15. "Claude 每日任務" (Claude daily task) is undefined.
16. "重試 4 次" (retry 4 times) does not say whether that is 4 or 5 attempts.
17. "週最後一天" (last day of the week) is ambiguous.
18. Put the §7.5 formula on its own line.
