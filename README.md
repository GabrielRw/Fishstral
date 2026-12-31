# Fishstral

Fishstral evaluates strictly causal dissolved oxygen forecasting across marine salmon and freshwater rainbow trout datasets, pairs an upgraded underwater fish detection and tracking feasibility benchmark, and delivers a field ready passive pilot protocol for a French rainbow trout raceway farm.

All data sources are open Zenodo archives kept strictly separated by domain:
- **GIFAS Norwegian sea cage** (Zenodo record 5870744, DOI `10.5281/zenodo.5870744`, license `cc-by-4.0`): Atlantic salmon cage dissolved oxygen (`pct_sat`) paired with hydroacoustic sonar school behavior.
- **Preore Italian freshwater trout farm** (Zenodo record 5907365, DOI `10.5281/zenodo.5907365`, license `cc-by-4.0`): Rainbow trout raceway entrance and exit water quality sensors (`mg/L`), dynamic depth, and VAKI optical fish detections across three campaigns. No sonar or video exists in this archive.
- **Royer and Pastres raceway subset** (Zenodo record 7309038, DOI `10.5281/zenodo.7309038`, license `cc-by-4.0`): **Strict 696 hour subset of Preore Campaign 1** (100 percent exact UTC match after converting CEST UTC+2 to UTC, `0.0 mg/L` outlet and inlet dissolved oxygen difference, `3.55e-15 C` temperature difference), augmented with daily `VAKI_WEIGHT_g` and `LEO_BIOMASS_kg`. Royer is **not an independent farm**.
- **BoostCompTrack vision feasibility benchmark** (Zenodo record 16880877, DOI `10.5281/zenodo.16880877`, license `cc-by-4.0`): Standalone camera detection and tracking evaluation, never paired with GIFAS or trout sensor timestamps.

## Expanded Model Suite

Sixteen models are evaluated on GIFAS and ten sensor only models on Preore and Royer with strict chronological UTC splits, boundary embargoes (`0` violations across all three prediction tables), and moving block bootstrap 95 percent confidence intervals (`2,000` resamples, seed `42`, lag autocorrelation selected block length):

- Classical and statistical baselines: Persistence (`P`), 24 hour seasonal persistence (`S`), Direct multi horizon Ordinary Least Squares (`OLS`) with causal oxygen lags and daily Fourier terms.
- Gradient boosted trees: direct level XGBoost (`X`, `X+`, `X+_lag1`) and residual target XGBoost (`X_res`, `X+_res`, predicting `y_{t+h} - y_t` to prevent out of range tree bias under seasonal drift).
- Compact neural forecaster: `AquaPatch`, a dual branch causal Patch TCN (`13,871` parameters on GIFAS, `13,935` parameters on trout) with causal reversible instance normalization and gated fast plus slow residual heads.
- Zero shot foundation models: `mistralai/Timestral-5M` (pinned SHA `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f`: `T0`, `T1`, `T2`, `T2_lag1`) and `mistralai/Timestral-28M` (pinned SHA `49b26409ac87b5935539a5d8ffe7f397b720db47`: `T0_28M`, `T1_28M`, `T2_28M`).

## Key Verified Findings

### Forecasting Accuracy (Strict Common Test Origins)

| Dataset | Unit | 1h Winner (MAE) | 6h Winner (MAE) | Persistence 1h / 6h | Best 1h vs Persistence Delta MAE (95% CI) |
| --- | --- | --- | --- | --- | --- |
| GIFAS (`n=176` at 1h) | `pct_sat` | `T2_28M` (1.6519) | `T0_28M` (2.6123) | 1.9466 / 4.6408 | `+0.29` range (all Timestral models strongly beat `P`) |
| Preore (`n=654` at 1h) | `mg/L` | `T1_28M` (0.2311) | `T1` (0.4324) | 0.2917 / 0.7547 | `+0.0606` (`[+0.0417, +0.0796]`, positive) |
| Royer subset (`n=278` at 1h) | `mg/L` | `T1_28M` (0.4248) | `T1_28M` (0.5012) | 0.5151 / 0.8668 | `+0.0902` (`[+0.0576, +0.1268]`, positive) |

Cross dataset statistical highlights:
- **Primary GIFAS behavior test (`h = 1` hour)**: inconclusive on both 5M (`T1` minus `T2`: `+0.0184 pct_sat`, 95 percent CI `[-0.0165, +0.0679]`, `n = 200`, `50` blocks) and 28M (`T1_28M` minus `T2_28M`: `+0.0169 pct_sat`, CI `[-0.0036, +0.0355]`, `n = 200`, `50` blocks). Pooled across all five horizons, 5M `T1` minus `T2` is `+0.0811 pct_sat` (CI `[+0.0155, +0.1694]`, positive) while 28M is `+0.0270` (inconclusive).
- **Residual target XGBoost fix (`h = 1` hour)**: predicting increments eliminates severe seasonal bias, reducing MAE by `+1.1157 pct_sat` on GIFAS (`X` vs `X_res`, CI `[+0.7872, +1.4230]`), `+1.4497 pct_sat` for `X+` vs `X+_res`, `+0.0289 mg/L` on Preore (CI `[+0.0043, +0.0546]`), and `+0.0610 mg/L` on Royer (CI `[+0.0063, +0.1254]`).
- **AquaPatch strength at 6 hours**: without pretrained weights, `AquaPatch` reaches `2.6954 pct_sat` at 6h on GIFAS (beating 5M `T1`, `T2`, `OLS`, and `X_res`) and `0.4828 mg/L` at 6h on Preore (beating Persistence by `+0.2719 mg/L`, CI `[+0.2063, +0.3348]`).
- **Inlet oxygen plus temperature gain on Preore**: adding causal inlet dissolved oxygen and temperature improves Timestral significantly on both 5M (`T0` minus `T1`: `+0.0094 mg/L` at 1h, `+0.0447 mg/L` at 6h) and 28M (`T0_28M` minus `T1_28M`: `+0.0087 mg/L` at 1h, `+0.0393 mg/L` at 6h). On the shorter 417 hour Royer Campaign 1 subset, the gain spans zero (`+0.0036 mg/L` on 28M at 1h).
- **Timestral 28M versus 5M**: 28M consistently lowers 1h MAE on Preore (`+0.0113 mg/L` on `T1`, `+0.0120 mg/L` on `T0`, both positive) and Royer (`+0.0095 mg/L` on `T1`, `+0.0139 mg/L` pooled, both positive), and lowers GIFAS `T1` 6h MAE by `+0.1646 pct_sat` (CI `[+0.0241, +0.3240]`, positive).

### Early Warning on Real Trout Hypoxia Drops (`h = 1` hour, dev plus val thresholds)

- **Preore 10th percentile (`9.17 mg/L`, 25 episodes over 27.25 days)**: `T1_28M` achieves `0.600` raw recall (`0.240` pre onset recall, `0.48` false alerts per day, `1.0` hour mean lead time) and `0.640` matched budget recall (`<= 1.0` false alert per day), compared to Persistence at `0.520` raw recall, `0.000` pre onset recall, and `0.88` false alerts per day.
- **Preore 5th percentile (`8.78 mg/L`, 18 episodes)**: `T1_28M` achieves `0.333` raw recall (`0.29` false alerts per day) and `0.556` matched budget recall (`0.73` false alerts per day, `1.0` hour lead).
- **Royer 5th percentile (`8.89 mg/L`, 30 episodes over 11.58 days)**: `T1_28M` achieves `0.467` raw recall (`0.167` pre onset, `1.90` false alerts per day) and `0.367` matched budget recall (`0.69` false alerts per day); `AquaPatch` hits `0.533` raw recall (`2.68` false alerts per day).
- **Severe dips below `7.0 mg/L`** (2 Preore test episodes, 5 Royer test episodes): every 1 hour model scores `0.000` raw recall because all 7 events are abrupt single hour drops exceeding `3.0 mg/L` that rebound within the next hour. High cadence (1 to 5 minute) probes, feeder and valve logs, and calibrated behavioral cameras are necessary to warn ahead of abrupt operational shocks.

### Upgraded Vision Feasibility Benchmark (BoostCompTrack)

Fine tuning `YOLOv8n` strictly on `CS_train` (25 train frames, 6 internal val frames, zero `TS_train` overlap verified by SHA256) with two stage `ByteTrack` association delivers a major jump over the Classical OpenCV plus Kalman baseline on untouched held out `TS_train` (8 frames, 679 salmon boxes):

- Precision at IoU `0.50`: `0.2422` to `0.6448` (`2.66x`)
- Recall at IoU `0.50`: `0.0913` to `0.4197` (`4.60x`)
- F1 at IoU `0.50`: `0.1326` to `0.5085` (`3.83x`)
- Count MAE: `55.12` to `29.62` fish per frame (`46.3` percent reduction)
- Six pixel space uncalibrated raceway behavioral features exported in `results/vision_activity.csv` (`78` rows): `inlet_crowding_index`, `spatial_entropy`, `surface_zone_share`, `school_dispersion_norm`, `optical_flow_mean_px`, and `optical_flow_p95_px`.
- Honest limitations: `IDF1` is omitted (`null`) because LabelMe `group_id` resets per frame on sparse snapshots. `pixtral-large-24-11` is deprecated and retired as of May 31, 2026; the recommended GA multimodal model is `mistral-large-4-0`, and live API evaluation status is `not_run_missing_api_key`.

## Repository Structure

```text
configs/                    Pinned YAML configs (benchmark.yaml, preore.yaml, royer.yaml)
src/data/                   GIFAS and trout acquisition, schema normalization, audit scripts
src/forecast/               Causal interface, OLS, XGBoost residual, AquaPatch, Timestral 5M/28M
src/eval/                   Splits, metrics, block bootstrap, multi dataset eval, web JSON export
src/vision/                 BoostCompTrack acquisition, OpenCV/YOLOv8n, ByteTrack, raceway features
src/api/server.py           FastAPI backend serving multi dataset JSON bundles and PNG figures
tests/                      41 pytest checks covering schema, embargo, invariance, trout, vision
data/                       Manifests (169 entries total), normalized parquets, synthetic fixture
results/                    Metrics CSVs, comparison JSONs, predictions parquets, vision outputs
reports/                    Audit, benchmark, trout, pilot protocol, vision reports plus 10 PNGs
web/                        React, Vite, Tailwind, and Mistral UI Kit studio
```

Raw archives and training images remain strictly inside gitignored `data/raw/`.

## Reproducible Commands

Data acquisition and audit (GIFAS, Preore, and Royer):

```bash
.venv/bin/python -m src.data.acquire_gifas
.venv/bin/python -m src.data.audit_gifas
.venv/bin/python -m src.data.acquire_trout
.venv/bin/python -m src.data.audit_trout
```

Rolling origin forecasting benchmarks (all three datasets):

```bash
.venv/bin/python -m src.forecast.run_benchmark \
  --config configs/benchmark.yaml \
  --data data/paired.parquet \
  --out results/predictions.parquet \
  --split test \
  --only-evaluable-origins

.venv/bin/python -m src.forecast.run_benchmark \
  --config configs/preore.yaml \
  --data data/preore.parquet \
  --out results/preore_predictions.parquet \
  --split test \
  --only-evaluable-origins

.venv/bin/python -m src.forecast.run_benchmark \
  --config configs/royer.yaml \
  --data data/royer.parquet \
  --out results/royer_predictions.parquet \
  --split test \
  --only-evaluable-origins
```

Statistical evaluation reports, figures, and multi dataset web JSON export:

```bash
.venv/bin/python -m src.eval.report \
  --data data/paired.parquet \
  --predictions results/predictions.parquet \
  --config configs/benchmark.yaml \
  --manifest data/manifest.csv \
  --vision-json results/vision_summary.json

.venv/bin/python -m src.eval.multi_dataset
.venv/bin/python -m src.eval.export_web_data
```

Vision feasibility benchmark (BoostCompTrack Zenodo 16880877):

```bash
.venv/bin/python -m src.vision.acquire_vision
.venv/bin/python -m src.vision.benchmark_vision
```

Automated test suite (`41` passed, `0` failed, `0` skipped):

```bash
.venv/bin/pytest -v
```

## Web Studio (FastAPI plus Mistral UI Kit)

Start the backend and frontend locally:

```bash
.venv/bin/uvicorn src.api.server:app --port 8000
cd web && npm run dev
```

Build and type check production bundle:

```bash
cd web && npx tsc --noEmit && npm run build
```

Studio features:
- Persistent dataset selector switching seamlessly across `GIFAS sea cage`, `Preore trout farm`, and `Royer subset` (displaying an explicit non independence badge when Royer is selected).
- Simple mode (default) with verdict hero card, three tabular KPI cards, dynamic ForecastChart with outage gap breaks, and a prompt to unlock Advanced mode.
- Advanced mode with live Switch controls across four tabs: `Forecast lab` (16 or 10 model metrics table, paired bootstrap comparisons, multi threshold early warning benchmark, cross site relative MAE chart), `Data audit` (site figures, missingness or campaign drift notes, searchable 169 row combined provenance manifest), `Vision lab` (before vs after OpenCV and YOLOv8n plus ByteTrack comparison, raceway behavioral features, Pixtral retirement status, honest IDF1 omission), and `Decision and checks` (structured French trout raceway pilot protocol, pinned Timestral 5M and 28M SHAs, wrapped CLI commands, decision memo).
- Calibrated Light and Dark themes following Mistral UI Kit design tokens with `localStorage` persistence.

## Reports and Protocol

- [reports/audit.md](reports/audit.md)
- [reports/trout_audit.md](reports/trout_audit.md)
- [reports/benchmark.md](reports/benchmark.md)
- [reports/trout_benchmark.md](reports/trout_benchmark.md)
- [reports/decision_memo.md](reports/decision_memo.md)
- [reports/vision.md](reports/vision.md)
- [reports/trout_pilot_protocol.md](reports/trout_pilot_protocol.md)
