## Problem

Describe the scientific question, bug, operational gap, or maintenance need this pull request addresses.

## Solution

Summarize the change clearly. Mention affected modules, configs, or studio components, and note whether any existing metrics or artifacts changed.

## Tests run

List the exact commands executed locally and their outcomes (for example `ruff check src tests scripts`, `ruff format --check src tests scripts`, `mypy src`, `python scripts/validate_experiments.py`, `HF_HUB_OFFLINE=1 pytest -v`, and `web` type check plus build).

## Results and metrics

Report before and after numbers with units, split names, evaluation horizons, and uncertainty bounds where applicable. Mark `Not applicable` for pure documentation or tooling changes.

## Trade offs and limitations

Document honest losses, caveats, hardware assumptions, sample size limits, or deferred work.

## Causality and reproducibility checklist

* [ ] No target leakage or future information crosses chronological splits or prediction origins (or retrospective offline status is explicitly flagged).
* [ ] All new or updated experiment runs are logged in `experiments/registry.yaml` and pass `scripts/validate_experiments.py`.
* [ ] Model versions, pinned SHAs, dataset DOIs, and random seeds are recorded accurately.
* [ ] Raw downloads (`data/raw/`), caches, virtual environments, and build outputs remain unstaged.
* [ ] Commit messages follow Conventional Commits and target a branch other than `main`.
* [ ] Prose contains no em dashes, en dashes, or hyphens outside syntax.
