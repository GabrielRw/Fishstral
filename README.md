# Fishstral

Fishstral evaluates whether causal fish school behavior summaries derived from in cage hydroacoustic sonar improve short horizon dissolved oxygen forecasts relative to an identical sensor only foundation model.

The repository uses real open datasets strictly separated by domain:
- Dissolved oxygen and sonar forecasting on the Norwegian GIFAS pilot cage archive (Zenodo record 5870744, DOI `10.5281/zenodo.5870744`, license `cc-by-4.0`).
- Underwater fish counting and camera feasibility benchmark on BoostCompTrack (Zenodo record 16880877, DOI `10.5281/zenodo.16880877`, license `cc-by-4.0`), never paired with GIFAS sensor readings.

## Key Findings

All forecasting scores come from strictly causal rolling origin evaluation on the held out test split (`2019-09-05T17:00:00Z` to `2019-10-02T12:00:00Z`, unit `pct_sat`) with a 60/20/20 chronological split and target boundary embargo (0 violations).

- Primary endpoint (`h = 1` hour, paired `T1` minus `T2`, `n = 200` origins): delta MAE `+0.0184 pct_sat` (95 percent moving block bootstrap CI from `-0.0165` to `0.0679`, lag 1 autocorrelation `0.380`, block length `4` hours, `50` independent blocks). Verdict: **inconclusive**.
- Secondary baseline comparison (`h = 1` hour, Persistence `P` minus `T2`, `n = 200` origins): delta MAE `+0.1741 pct_sat` (95 percent CI from `0.0213` to `0.3143`, verdict **positive**). Across the full 9 model intersection (`n = 176` origins where seasonal persistence `S` is defined), univariate `T0` achieves the lowest 1 hour MAE (`1.6951 pct_sat`).
- Across all horizons combined (`h = all`, `n = 218` origins), `T1` minus `T2` yields delta MAE `+0.0811 pct_sat` (95 percent CI from `0.0155` to `0.1694`), while a 434 hour oxygen outage inside the test split leaves zero contiguous low oxygen episodes below the `dev` and `val` 10th percentile threshold (`61.4988 pct_sat`).
- Missing sonar diagnostic (`n = 2,673` observed oxygen hours): overall missing rate `37.9` percent, day missing rate `40.4` percent versus night `34.3` percent (Fisher exact `p = 0.0016`), and higher mean oxygen when sonar is missing (`95.56` versus `87.38 pct_sat`, Mann Whitney U `p < 0.0001`).
- Vision benchmark (CPU OpenCV CLAHE, CIELAB background subtraction, and Kalman Hungarian IoU tracker calibrated strictly on `CS_train` and tested untouched on `TS_train`): `CS_train` count MAE `13.23` (`P@0.50 = 0.5911`, `R@0.50 = 0.3535`); held out `TS_train` count MAE `55.12` (`P@0.50 = 0.2422`, `R@0.50 = 0.0913`). IDF1 is omitted because LabelMe `group_id` resets per frame. `pixtral-large-24-11` is deprecated and retired as of May 31, 2026; the recommended GA successor is `mistral-large-4-0`, and live API evaluation status is `not_run_missing_api_key`.

## Repository Structure

```text
configs/benchmark.yaml      Pinned dataset, model SHA, split, and covariate configuration
src/data/                   GIFAS acquisition, schema validation, and audit scripts
src/forecast/               Strict causal interface, baselines, Timestral wrappers, runner
src/eval/                   Splits, scoring rules, block bootstrap, report, web JSON export
src/vision/                 BoostCompTrack acquisition, tracker, Mistral Vision audit, benchmark
src/api/server.py           FastAPI backend serving real JSON bundles and PNG figures
tests/                      Schema, embargo, causal invariance, metrics, and vision tests
data/                       Manifests, normalized paired.parquet, tagged synthetic fixture
results/                    Metrics CSVs, decision summary JSON, predictions, vision outputs
reports/                    Audit, benchmark, vision, and decision memo Markdown plus PNG figures
web/                        React, Vite, Tailwind, and Mistral UI Kit studio
```

Raw downloaded archives remain strictly inside gitignored `data/raw/`.

## Pinned Dependencies

- Python `3.12.13` (virtual environment at `.venv/`)
- PyTorch `2.16.0`
- Timestral `1.0.0` with pinned checkpoint `mistralai/Timestral-5M` revision SHA `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f`
- XGBoost `3.5.0`
- OpenCV `5.1.0` (`opencv-python-headless`)
- Web studio: React `19.0.0`, Vite `6.1.0`, Tailwind CSS `4.0.0`, TypeScript `5.7.2`

## Reproducible Commands

Data acquisition and audit (GIFAS Zenodo 5870744):

```bash
.venv/bin/python -m src.data.acquire_gifas
.venv/bin/python -m src.data.audit_gifas
```

Rolling origin forecasting benchmark (CPU deterministic mode):

```bash
.venv/bin/python -m src.forecast.run_benchmark \
  --config configs/benchmark.yaml \
  --data data/paired.parquet \
  --out results/predictions.parquet \
  --split test \
  --only-evaluable-origins
```

Evaluation reports and web JSON export:

```bash
.venv/bin/python -m src.eval.report \
  --data data/paired.parquet \
  --predictions results/predictions.parquet \
  --config configs/benchmark.yaml \
  --manifest data/manifest.csv \
  --vision-json results/vision_summary.json \
  --out-results results \
  --out-reports reports \
  --out-figures reports/figures

.venv/bin/python -m src.eval.export_web_data \
  --data data/paired.parquet \
  --predictions results/predictions.parquet \
  --results-dir results \
  --reports-dir reports \
  --manifest data/manifest.csv \
  --vision-manifest data/vision_manifest.csv \
  --config configs/benchmark.yaml \
  --out-data web/public/data \
  --out-figures web/public/figures
```

Vision feasibility benchmark (BoostCompTrack Zenodo 16880877):

```bash
.venv/bin/python -m src.vision.acquire_vision
.venv/bin/python -m src.vision.benchmark_vision
```

Automated tests (31 tests covering schema, embargo, live causal invariance across `P`, `S`, `X`, `X+`, `T0`, `T1`, `T2`, bootstrap statistics, early warning logic, prose dash checks, and vision metrics):

```bash
.venv/bin/pytest -v
```

## Web Studio (Simple and Advanced Modes)

Start the FastAPI backend and the Vite frontend:

```bash
.venv/bin/uvicorn src.api.server:app --port 8000
cd web && npm run dev
```

Build the production bundle:

```bash
cd web && npx tsc --noEmit && npm run build
```

Studio highlights:
- Simple mode (default) presents the plain 1 hour verdict card, three tabular KPI cards, the primary forecast chart, and a recommended next step for a French trout farm.
- Advanced mode enables live switches for quantile uncertainty bands, inverted fish school depth overlay, baseline models, delayed behavior check, and early warning threshold across four tabs (`Forecast lab`, `Data audit`, `Vision lab`, and `Decision and checks`).
- Light and Dark themes follow Mistral UI Kit design tokens with `localStorage` persistence.

## Reports

- [reports/audit.md](reports/audit.md)
- [reports/benchmark.md](reports/benchmark.md)
- [reports/decision_memo.md](reports/decision_memo.md)
- [reports/vision.md](reports/vision.md)
