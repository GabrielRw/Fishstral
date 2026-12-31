# Architecture Decision Records

This directory records major scientific, architectural, and operational decisions for Fishstral. Each record preserves the context, evidence, alternatives considered, and honest trade offs behind the decision so future maintainers understand why the repository took its current shape.

## Index

| ID | Title | Status | Date |
| --- | --- | --- | --- |
| [0001](0001-dual-track-pivot.md) | Pivot to Dual Track architecture separating sensor oxygen control and school level camera intelligence | Accepted | 2026-12-31 |
| [0002](0002-timestral-ops-evaluation.md) | Selective adoption of `timestral-ops` based on causality, telecine hygiene, and threshold calibration evidence | Accepted | 2026-12-31 |

## Adding a new record

1. Open a discussion issue using the Technical decision form in `.github/ISSUE_TEMPLATE/technical_decision.yml`.
2. Copy the next sequential number (`0003-<short-topic>.md`) with sections: Status, Date, Context, Decision, Alternatives considered, Consequences, and Evidence links.
3. Update the index table above in the same pull request.
