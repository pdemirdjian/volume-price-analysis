# CI Pipeline

Key workflows in `.github/workflows/` (non-exhaustive):

- **ci.yml**: Test matrix (ubuntu/macos/windows), ruff lint+format, mypy, Trivy filesystem scan, Hadolint, dependency-review (PRs only), Docker build + Trivy image scan
- **retry-unacquired.yml**: Re-runs a failed CI run (up to attempt 3) when a `test` job got no hosted runner and nothing else failed for real; logic in `.github/scripts/retry_unacquired.py`
- **pr-title.yml**: Conventional commit PR title validation (`feat:`, `fix:`, `chore:`, etc.)
- **docker.yml**: Publish to ghcr.io on release
- **release.yml**: Automated releases via release-please
- **integration.yml**: Nightly + manual run of `integration`-marked tests (real Yahoo Finance) with `--run-integration`

CodeQL SAST (python + actions) runs via GitHub's **default code-scanning setup**, not from a workflow file. Don't add a `codeql-action/init`/`analyze` job to ci.yml: GitHub rejects advanced-setup CodeQL uploads while default setup is enabled. ci.yml only uploads Ruff/Hadolint/Trivy SARIF to the same code-scanning dashboard.
