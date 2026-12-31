# Fishstral Decision Memo

## Decision Question

Does adding causal fish school behavior summaries derived from in cage sonar improve short horizon dissolved oxygen forecasts compared to an identical sensor only foundation model?

## Verdict

**INCONCLUSIVE** (reason: `ci_spans_zero`).

The evidence on the held out test split is inconclusive. Either the 95 percent block bootstrap confidence interval spans zero or fewer than 8 independent temporal blocks were available.

## Primary Evidence

Primary metric: delta MAE equal to MAE(`T1`) minus MAE(`T2`) in `pct_sat` at horizon `1` hours (positive values favor behavior features).

Estimated delta MAE: `0.0184` `pct_sat` (T1 MAE `1.9062`, T2 MAE `1.8878`).

95 percent moving block bootstrap confidence interval: `-0.0165` to `0.0679` `pct_sat` over 200 paired origins.

Autocorrelation adjustment: lag 1 autocorrelation `0.380`, block length 4 hours, independent blocks 50.

## Robustness and Caveats

1. Split embargo check passed: `True` (0 crossing targets).
2. Missing sonar rate across observed oxygen hours is `0.379`. Day versus night missingness and oxygen shift statistics are documented in `reports/benchmark.md`.
3. Early warning evaluation detected 0 contiguous low oxygen episodes below `61.4988` `pct_sat` (scarcity flag: `True`).
4. Vision benchmark results from BoostCompTrack evaluate camera feasibility only and are never paired with GIFAS sensor measurements.

## Next Step

Preserve these frozen evaluation rules before running any additional site, season, or higher cadence sensor study. Expanding paired multi cage duration is the highest leverage step to increase independent temporal blocks and low oxygen episode counts.
