# Fishstral Decision Memo

## Decision Question

Does adding causal fish school behavior summaries derived from in cage sonar improve short horizon dissolved oxygen forecasts compared to an identical sensor only foundation model?

## Verdict

**INCONCLUSIVE** (reason: `ci_spans_zero`).

The evidence on the held out test split is inconclusive. Either the 95 percent block bootstrap confidence interval spans zero or fewer than 8 independent temporal blocks were available.

## Primary Evidence (16 Model Suite)

Primary metric: delta MAE equal to MAE(`T1`) minus MAE(`T2`) in `pct_sat` at horizon `1` hours (positive values favor behavior features).

Estimated delta MAE (`T1` minus `T2`, 5M): `0.0184` `pct_sat` (T1 MAE `1.9062`, T2 MAE `1.8878`).

95 percent moving block bootstrap confidence interval: `-0.0165` to `0.0679` `pct_sat` over 200 paired origins.

Autocorrelation adjustment: lag 1 autocorrelation `0.380`, block length 4 hours, independent blocks 50.

## Additional Model Family Findings (1h Horizon)

1. **Timestral 28M behavior test (`T1_28M` minus `T2_28M`)**: delta MAE `0.0169` `pct_sat` (CI `-0.0036` to `0.0355`, verdict `inconclusive`).
2. **Residual target fix (`X` minus `X_res`)**: delta MAE `1.1157` `pct_sat` (CI `0.7872` to `1.4230`, verdict `positive`).
3. **Model scale (`T1` minus `T1_28M`)**: delta MAE `0.0554` `pct_sat` (CI `-0.0123` to `0.1301`, verdict `inconclusive`).
4. **Best baseline versus best Timestral**: `OLS` versus `T2_28M`, delta MAE `0.0234` `pct_sat` (verdict `inconclusive`).

## Robustness and Caveats

1. Split embargo check passed: `True` (0 crossing targets).
2. Missing sonar rate across observed oxygen hours is `0.379`. Day versus night missingness and oxygen shift statistics are documented in `reports/benchmark.md`.
3. Early warning evaluation detected 0 contiguous low oxygen episodes below `61.4988` `pct_sat` (scarcity flag: `True`).
4. Vision benchmark results from BoostCompTrack evaluate camera feasibility only and are never paired with GIFAS sensor measurements.
5. Cross dataset trout results (`reports/trout_benchmark.md`) evaluate Preore and Royer separately; Royer is a strict 696 hour subset of Preore Campaign 1 rather than an independent farm.

## Next Step

Execute the pre registered French rainbow trout raceway passive trial (`reports/trout_pilot_protocol.md`) to obtain paired multi zone oxygen, flow, feeding, and calibrated camera behavior with enough low oxygen episodes to decisively resolve whether behavioral covariates improve early warning.
