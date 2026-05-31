# Handoff — traffic demand prediction

## 1. Handoff summary
Score had dropped to **day-49 holdout R² 0.7863** (was ~0.90 on leaderboard). Root cause found:
the submission models were trained on **day-48 only**, discarding the 7,872 day-49 training rows —
even though the test set is **100% day-49**. Refactored the notebook to train the submission on
**full data (day-48 + day-49)**. Leak-free holdout sweep confirms this single fix is worth **+0.18 R²**
(0.7513 → 0.9315). All other tuning knobs were within ±0.005 noise. Notebook fully edited; a full
6000-tree run is executing in the background to produce the real `submission.csv`.

## 2. CLAUDE.md suggestions (add)
- Test is 100% day-49; train = day-48 (69,427) + day-49 (7,872). **Always train the final submission
  on full data.** Use day-49-subset OOF as the honest leaderboard proxy.
- New helper files: `exp_features.py` (faithful FE replica, parameterised train/holdout) and
  `exp_run.py` (fast LightGBM holdout sweep). Use these to decide config in minutes, not by guessing.
- TE encoding uses `kf` seed 42; model CV must use a **different** seed (202) to avoid ExtraTrees
  exploiting the target-encoding leak.
- `run_pipeline.py` / `run_pipeline_v2.py` are STALE (still day-48-only logic). Notebook is source of truth.

## 3. Current best experiment state (leak-free faithful holdout, LightGBM proxy)
| knob | winner | R² |
|---|---|---|
| training data | **full (day48+49)** | 0.9315 vs 0.7513 (day48-only) |
| target transform | raw ≈ log1p | 0.9315 (tie) |
| sample weight | `1+5·demand` | 0.9315 (sw=0→0.9308, sw=20→0.9306) |
| gh_max/min/range | include | 0.9316 (neutral+) |
| neighbor_demand | OOF | 0.9316 |
| single-model truth | LGB 0.9288 / **ET 0.9320** | (ET genuinely best, not a leak artifact) |

Honest expectation: single-model ~0.93, ensembled ~0.935–0.94. Notebook OOF prints ~0.94–0.95 (mild TE optimism).

## 4. Pending experiment ideas (not yet tried)
- Nested TE (recompute encodings inside each model fold) → fully leak-free OOF + correct ensemble weights.
- Optuna per-model hyperparameter search on the faithful holdout.
- 2nd-level stack with isotonic calibration of the high-demand tail (6% of rows = 77% of SS).
- Geohash-prefix hierarchical target encoding / more neighbor radii (k=3,10).
- Quantile/Tweedie objective for the skewed target; seed-bagging each base model.

## 5. Important findings
- 6% of rows (demand>0.3) drive **76.9%** of total SS → high-demand rows dominate R².
- Random KFold mixing day-48/49 inflated old CV to 0.96; the real signal is day-transfer.
- ExtraTrees was over-credited (0.948) by identical TE/CV folds; true leak-free value 0.932.
- Heavy sample weighting (sw=20, the prior value) was *hurting*; mild (5) is best.

## 6. Files that matter most
- `traffic_pred.ipynb` — source of truth (cells 28 features, 29 neighbor, 30 setup, 31 train, 32 eval, 33 ensemble, 34 submit).
- `exp_features.py`, `exp_run.py` — config experimentation harness.
- `traffic_pred.ipynb.bak` — backup before the in-place run.
- `submission.csv` — output (Index, demand).

## 7. Current bottlenecks hurting score
- (FIXED) day-48-only training. Verify the running notebook produced full-data `submission.csv`.
- Residual TE leak makes OOF optimistic; ensemble weight selection mitigated by "default-to-mean unless +0.003".
- Test has 10 unseen geohashes + larger/possibly-shifted day-49 distribution vs the 7,872 train rows.

## 8. Exact next actions
1. **Check the background run** (was PID 82909; log `/tmp/nbrun.log`, waiter task `bvuhh37b0`). Confirm
   it finished without error and `submission.csv` mtime is fresh (post-run, not the 01:37 dry-run).
2. Read final printed lines: ensemble winner, Day-49 R², demand range — report to user.
3. **Submit `submission.csv`** to the leaderboard; compare actual vs the ~0.93–0.94 expectation.
4. If real score < expectation: implement nested TE (idea #1) — biggest remaining honesty/robustness lever.
5. If it beats 0.90: lock config, then try Optuna + tail calibration for incremental gains.
