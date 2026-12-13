# Stage 8: Intermediate Zoom Out

Target: `docs/designs/forecast_pipeline.md` (full file), plus the Stage 5-7 reports.
Reviewer: `egm-zoom-out` (zoom-out-standard), in a fresh context. The reviewer checked the proposed fixes against the code, looking for scope creep, conflicts between fixes, and wrong findings.

**Verdict:** most findings are correct, but the combined fixes are far too large for a one-maintainer project. Stages 5 and 7 propose about 30 fixes, with each root problem reported 2-4 times and several pairs contradicting each other. About 6 small code changes plus one document rewrite cover every root problem.

## 1. Root problems and the smallest fix for each

### R1. 🟡 The page gate is weak
Raised by Stage 5 A1 and B2; Stage 7 A-M4, A-M5, A-M6, A-M8 and Nit 1; Stage 6 #1 and #5.

All earlier reviewers missed one point. The export recomputes `holdout_da_h` on the last 15% of the current window, and that range always starts at or after the champion's own `train_end`. It is therefore already a rolling out-of-sample score, which makes the live-ledger proposals mostly redundant. The Elephant (the main agent that wrote the target document) verified this.

Fix:
- **(a)** In `export.py`, emit `holdout_da`, `holdout_mape` and `holdout_n` from `r.challenger`, the model that was actually loaded, instead of `agent.champion()`. This also fixes A-M6 and A6.
- **(b)** In `silver_ai.py`, `hit_rate_issue` should:
  - fail closed when the score is missing;
  - require a minimum `holdout_n_h`;
  - compare against the majority-direction baseline instead of a flat 50%. `score_holdout` needs one more field for this: the share of up moves among the holdout's T+H outcomes.

### R2. 🟡 Scalers are fit on the whole window and not saved
Raised 4 times: Stage 5 A2 and B3, Stage 7 A-M3 and C1.

- Fit the scalers on the training rows only and save them in the model metadata next to `multi_stats`. This needs a retrain, so do it at the next training run.
- Reject scale-invariant features.
- Now: fix the 防偷看 wording, or name the leak in §8.

### R3. 🟡 A code change can silently permute the inputs
Raised by Stage 7 A-M2 (correctness part) and Stage 5 A3 and B6.

- In the predict branch, compare `meta["feature_keys"]` with `ds.feature_keys` and raise on mismatch (about 2 lines).
- Add a test in `test_export.py` that pins the JSON fields `silver_ai.py` reads.
- After that, pinning the checkout to a SHA is optional.
- Reject B6 (training SHA in the metadata plus a two-phase checkout).

### R4. 🟢 `--days 7` vs H = 5, and lag alignment
A4 and B5 contradict each other. Take A4-lite:
- Change the workflow to `--days 5` and fix the "7 個交易日" comments.
- State the lag approximation in §7.
- Keep the schema. Removing the exact-date branch is optional.
- Reject B5 (retraining with H = 7).

### R5. 🟡 Placeholder factors in CI are silent
Raised by Stage 7 A-M7.

- A constant column scales to all zeros (`dataset.py`: `Scaler.scale` returns zeros when max equals min).
- Have the export emit the names of the champion's placeholder-filled factors.
- Watch a few runs before adding a gate.
- If a factor (for example Trends) is always blocked in CI, stop training with it.

### R6. Document gaps
Raised by all of Stage 6, Stage 7 B and C, and Stage 5 A7 and A8. One rewrite covers them:
- problem and goals in §1;
- the full field list in §5, including `method`;
- one name for the metric, with its horizon;
- the `p_up` formula written in words;
- one sentence on the Claude daily task;
- §8 as a short risk list, with a mitigation or "accepted" for each.

## 2. Defer or reject (too much for this project)
- **Reject for now:** B1, AI residual bands (schema 2). About 14 independent samples would make them noisier than the statistical bands.
- **Defer:** B2 and A-M8, a live ledger. Redundant with R1.
- **Reject:** B4, a scheduled CI training job. It needs a write secret, races with the App backup, and causes promotion churn.
- **Reject:** A-M2, splitting the predict job from the commit job. The token is read-only and there is one owner.
- **Defer:** A-M4, whole-path promotion. Smaller alternative: for `multi` models, have `should_promote` compare `holdout_da_h`.
- **Shrink:** A-M1 and B2, the full risk table. A few lines in §8 are enough.

## 3. Wrong or overstated findings
1. **Downgrade to 🟢:** the "no Alternatives Considered" Blocker (Stage 7). This is an as-built document, and one paragraph is enough.
2. **Partly wrong:** A4, "vestigial `--days 7`". Recursive champions do output 7 days. It is vestigial only for `multi` models.
3. **Overstated:** A1 and B2, "live evidence thrown away". See R1. Only the per-run log is lost.
4. **Overstated:** A-M2, token exposure. It would require malicious code on the owner's own `main`. The `feature_keys` half of the finding is valid.
5. **Overstated:** C7, "常延遲數小時 is unsupported". The claim comes from the workflow comment. The UTC correction is right.
6. **Unverified:** B5, "lag = 1 is the normal case". At 07:27 Taipei, Yahoo may already show a partial bar. Observe this before designing around it.
7. **No:** Stage 6 #4. The `future_days` override does not affect the holdout or H, because those use `model.horizon` and `multi_stats`.

## 4. Order of work
1. **silver-ai-trader (no retrain):**
   - `feature_keys` check;
   - fresh holdout scores in the export;
   - base-rate and placeholder-factor fields;
   - optional cleanup in `export.build`;
   - JSON field test.
2. **claude repo:**
   - `hit_rate_issue` fails closed, with a minimum n and the baseline;
   - workflow `--days 5` and comments.
3. **Rewrite the document (R6).**
4. **Next retrain:** freeze the scalers (R2). Optionally, promote on `holdout_da_h`.
5. **Only on evidence:** placeholder gate, pinning, ledger, AI bands.

Steps 1 and 2 are a few dozen lines across about 5 files plus one test, with no new files, schema bumps, secrets or jobs.
