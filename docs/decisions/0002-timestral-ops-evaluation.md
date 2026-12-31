# ADR 0002: Selective Adoption of Timestral Ops

* Status: Accepted
* Date: 2026-12-31
* Deciders: Fishstral research and engineering team

## Context

After establishing the Dual Track architecture ([ADR 0001](0001-dual-track-pivot.md)), Fishstral evaluated the pinned `timestral-ops` (`v0.2.1`, commit `ea3727b1d693e161ba740e7473d1f3f25bc2f7ae`, Apache 2.0) extension package across three distinct operational tasks on CPU:

1. **Probe gap imputation (`EXP-010`)**: Recovering masked 16, 32, and 64 step sensor outages on `PREORE_20M` and `GIFAS` using bidirectional `TimestralImputer` (`5M` and `28M`) versus linear interpolation and forward only `Timestral 5M`.
2. **Temporal feeding sequence classification (`EXP-007`)**: Classifying UFFIA overhead tank feeding intensity using frozen `Timestral-5M` embeddings (`TimestralClassifier` pure and hybrid) over 6 motion channels with strict per clip chronological splits and a dropped `5.0 s` embargo.
3. **Pre onset low oxygen event classification (`EXP-009`)**: Classifying whether a causal `PREORE_20M` origin with current `DO(t) >= threshold` will cross below `9.63 mg/L` (`dev_val_p10`) or `8.50 mg/L` (`operational_8_5`) within the next 60 minutes, compared against `T1_28M` regression and `SummaryStats_LogReg`.

## Decision

Fishstral adopts `timestral-ops` selectively according to empirical performance and strict causality constraints:

1. **Adopt `TimestralImputer` strictly offline for retrospective historical recovery and compliance logs only**: Across both `PREORE_20M` and `GIFAS` at `16`, `32`, and `64` step gap lengths, bidirectional imputation won `6` of `6` slices over both linear interpolation and forward only `Timestral 5M`, passing `48` of `48` block checks. We recommend `timestral_ops_5m_bidir` as the CPU default (`~0.09` to `0.12 s` per block, `1.4` to `27.2` percent MAE reduction versus linear interpolation). Because bidirectional imputation reads observations **after** each gap, it is tagged `strictly_retrospective_offline_only: true` and must never be executed upstream of forward forecasting, early warning, or live control loops.
2. **Adopt `TimestralClassifier` pure (`TimestralOps_5M_pure`) for Track 2A deduplicated 25 fps feeding classification, with mandatory telecine auditing**: After discovering exact period `6` frame duplication (25 fps source encoded to 30 fps telecine with clip specific mod 6 duplicate offsets) inside all four UFFIA demo MP4s, raw `15 fps` sampling leaked clip identity via a frozen period `3` phase shortcut (`1.0000` artifact accuracy). Deduplicating back to clean `25 fps` removed the shortcut and produced `0.9167` 4 class accuracy, `0.8662` macro F1, and `0.9922` feeding versus cessation AUROC (`1.0000` strong versus reduced AUROC), improving over the original `5 fps` `RandomForest` baseline (`0.7917` accuracy, `0.7417` macro F1, `0.9375` cessation AUROC). Note that `diff_mean_dedup_25fps` matches accuracy (`0.9167`) with higher macro F1 (`0.9365`) on this tiny 24 window same tank test split, so cross tank validation remains mandatory before field deployment.
3. **Reject `TimestralClassifier` for Track 1 threshold crossing oxygen alerts in favor of `T1_28M` regression**: On `PREORE_20M` causal evaluation (`9,880` test rows, `0.0` future mutation diff), `TimestralOps_5M_pure` trailed `T1_28M` regression substantially: `0.6785` versus `0.8596` pre onset AUROC (`0.2151` versus `0.5169` PR AUC) at `9.63 mg/L`, and `0.6965` versus `0.8360` AUROC (`0.1979` versus `0.3472` PR AUC) at `8.50 mg/L`. Even simple `SummaryStats_LogReg` (`0.7951` and `0.7954` AUROC) beat `TimestralOps_5M_pure`. The exact root cause is per window z normalization (`global_norm=False` combined with `RawMultiScaleConvExtractor`), which discards absolute distance `DO(t) - threshold` in `mg/L`. Direct probabilistic regression (`T1_28M` median and `q10`) preserves physical units and calibrated quantile uncertainty.

## Alternatives considered

1. **Apply `TimestralImputer` inline before live forecasting**: Rejected because reading future observations after a gap violates causality and inflates offline benchmark scores.
2. **Report raw 15 fps `TimestralOps` feeding accuracy (`1.0000`)**: Rejected after the period `6` telecine audit proved it exploited container frame duplication phase rather than fish feeding dynamics. The raw `15 fps` numbers remain logged in a segregated shortcut audit table for transparency.
3. **Replace `T1_28M` regression alerts with `TimestralOps_5M_hybrid` event classification**: Rejected because hybrid scoring (`0.6438` AUROC at `9.63 mg/L`, `0.7007` at `8.50 mg/L`) still trailed both `SummaryStats_LogReg` and `T1_28M` regression due to discarded absolute dissolved oxygen levels.

## Consequences

* Positive: Fishstral gains a validated CPU friendly offline gap recovery tool, a clean deduplicated temporal feeding model plus a reusable telecine integrity check, and a clear scientific boundary showing when regression beats per window normalized sequence classification.
* Negative: Track 1 threshold crossing workflows cannot rely on zero unit sequence classifiers; future event classifiers must retain explicit physical margin features (`DO(t) - threshold`) or operate on calibrated regression quantiles. Track 2A feeding conclusions still carry the June 24, 2022 same tank 7 minute caveat and `Medium` `n=1` test window support.
* Follow up: Pin `timestral-ops` at commit `ea3727b1d693e161ba740e7473d1f3f25bc2f7ae` in `pyproject.toml`, serve verified outputs at `/api/timestral-ops`, and require `strictly_retrospective_offline_only` badges wherever imputation appears.

## Evidence links

* [reports/imputation_benchmark.md](../../reports/imputation_benchmark.md)
* [reports/feeding_timestral.md](../../reports/feeding_timestral.md)
* [reports/event_classification.md](../../reports/event_classification.md)
* [experiments/registry.yaml](../../experiments/registry.yaml)
