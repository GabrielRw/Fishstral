# Contributing to Fishstral

Thank you for helping keep Fishstral scientifically honest, causally sound, and easy to reproduce. These conventions apply equally to collaborators and solo maintenance sessions.

## Branch naming

Always create a short lived branch from `main` rather than committing directly to `main`:

* `feat/<scope>`: new models, benchmarks, datasets, API routes, or studio panels
* `fix/<scope>`: bug fixes, causality repairs, or UI regressions
* `chore/<scope>`: tooling, dependency updates, refactoring, or repository maintenance
* `docs/<scope>`: documentation, ADRs, reports, or changelog updates
* `ci/<scope>`: workflow and automation changes

## Conventional Commits

Every commit header must follow Conventional Commits:

```text
<type>(<optional scope>): <imperative summary>
```

Allowed types match the local hook in [scripts/install_git_hooks.sh](scripts/install_git_hooks.sh): `feat`, `fix`, `chore`, `docs`, `test`, `ci`, `refactor`, `perf`, `build`, `style`, and `merge`.

Examples:

* `feat(forecast): add calibrated quantile coverage check`
* `fix(vision): remove telecine duplicate frames before sequence scoring`
* `docs: add architecture decision record for dual track pivot`

## Pull request workflow (including solo work)

Even when working solo, route changes through a pull request targeting `main`:

1. Create a branch following the naming rules above.
2. Make focused commits and complete the local checks listed below.
3. Open a pull request using [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).
4. Confirm both required GitHub Actions jobs (`python-checks` and `web-checks`) pass as defined in [.github/ruleset-main.json](.github/ruleset-main.json).
5. Merge once green and delete the merged branch.

The ruleset allows zero approving reviews when solo so the maintainer can merge via pull request after required checks pass, while blocking direct pushes, force pushes, and branch deletion.

## Installing local git hooks

Install the repository `commit-msg` and `pre-push` hooks locally with:

```bash
./scripts/install_git_hooks.sh
```

The `commit-msg` hook validates Conventional Commits syntax. The `pre-push` hook rejects force pushes and direct pushes to `main`. Only set `ALLOW_MAIN_PUSH=1` for initial repository bootstrap.

## Local CI commands

Run the full verification matrix before opening a pull request:

```bash
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format --check src tests scripts
.venv/bin/mypy src
.venv/bin/python scripts/validate_experiments.py
HF_HUB_OFFLINE=1 .venv/bin/pytest -v
cd web && npx tsc --noEmit && npm run build
```

When changing packaging metadata, also verify wheel and source distribution builds:

```bash
.venv/bin/python -m build --outdir /tmp/fishstral-dist-check && rm -rf /tmp/fishstral-dist-check
```

## Causality and experiment logging rules

Fishstral enforces strict scientific hygiene across every experiment:

1. Use chronological UTC splits with explicit dropped embargoes when targets span future horizons or overlapping windows.
2. Never pass future target values, future covariates, or test set statistics into causal predictors. If a method is strictly retrospective (for example bidirectional gap imputation), label it `strictly_retrospective_offline_only: true` in code, JSON summaries, reports, and UI copy.
3. Never pair unrelated archives across domains. Keep GIFAS marine sonar logs, Preore and Royer freshwater logs, Oman IoT logs, UFFIA feeding clips, and BoostCompTrack underwater frames strictly separated.
4. Record every verified experiment run in [experiments/registry.yaml](experiments/registry.yaml) with pinned model versions or SHAs, dataset DOIs, split definitions, caveats, seeds, metrics, verdicts, reproduction commands, and existing artifact paths.
5. Report negative and inconclusive findings with the same prominence as wins. Do not drop unfavorable models, hide telecine or drift artifacts, or claim closed loop validation for offline replays.
6. Record major scientific or architectural pivots as an Architecture Decision Record under [docs/decisions/](docs/decisions/README.md).
7. Keep prose free of em dashes, en dashes, and hyphens outside syntax elements such as code identifiers, file paths, URLs, YAML keys, Git branch names, CLI flags, Conventional Commit prefixes, and Markdown formatting.
8. Never stage `data/raw/`, `.venv/`, `web/node_modules/`, `web/dist/`, credentials, or files exceeding `50 MB`.
