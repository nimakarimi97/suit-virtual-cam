# CI/CD and PR review bot

## CI — `.github/workflows/ci.yml`
On every push to `master`/`feat/**` and every PR: Ubuntu + Windows ×
Python 3.11/3.12, ruff lint, compile check, unit tests, synthetic benchmark
smoke test. No camera or MediaPipe needed for the test suite.

## CD — `.github/workflows/cd.yml`
- Push to `master` or manual dispatch: builds the Windows app on
  `windows-latest` (PyInstaller via `packaging/windows/build.ps1`), producing
  `SuitVirtualCam-portable.zip` and, when Inno Setup is available,
  `SuitVirtualCam-Setup.exe` (per-user installer) as workflow artifacts
  (30-day retention).
- Tag `v*` (e.g. `v0.2.0`): same build, published as a GitHub Release with
  generated notes. The build is unsigned; SmartScreen warns on first run.

## PR review bot — `.github/workflows/pr-review.yml`
On PR open/update (same-repo branches): runs lint, unit tests and the
synthetic benchmark, then upserts **one** bot comment with:
- test status and files-changed count,
- changes grouped by area (vision pipeline, garment, packaging, docs, …),
- risk flags (workflow/packaging changes, hands/arms path touched, source
  without tests, binaries, dependency changes, oversized PRs),
- benchmark output and the manual merge checklist.

It is deterministic (`tools/pr_review_bot.py`, unit-tested) — no external AI
service, no API key, nothing leaves GitHub. Fork PRs skip the comment (their
token is read-only) but still get CI.

## Dependabot — `.github/dependabot.yml`
Configured for pip + GitHub Actions but **disabled for now** (`open-pull-requests-limit: 0`); raise the limit to enable weekly update PRs.
