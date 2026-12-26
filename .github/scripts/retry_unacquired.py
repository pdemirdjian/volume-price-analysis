"""Re-run a failed CI run when its only real failure is a hosted runner that never showed up.

Runs on the runner's system python3, so it is stdlib-only and must stay Python 3.12 compatible.
"""

import json
import os
import subprocess
from typing import Any

NOT_ACQUIRED = "was not acquired by Runner of type hosted"
MAX_ATTEMPTS = 3
# These also fail when something they need did not succeed, which is judged on its own.
ROLLUP_JOBS = frozenset({"docker", "ci-gate"})
PASSING = frozenset({"success", "skipped", "neutral"})


def _head_repo_id(run: dict[str, Any]) -> int | None:
    return (run.get("head_repository") or {}).get("id")


def latest_results(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each job's newest result: a partial re-run may not list every job in the new attempt."""
    by_attempt = sorted(jobs, key=lambda job: job["run_attempt"])
    return list({job["name"]: job for job in by_attempt}.values())


def skip_reason(
    run: dict[str, Any],
    jobs: list[dict[str, Any]],
    annotations: dict[int, list[str]],
    branch_runs: list[dict[str, Any]],
) -> str | None:
    """Return why the run must not be re-run, or None if it should be."""
    if run["conclusion"] != "failure":
        return f"run concluded {run['conclusion']}"
    if run["run_attempt"] >= MAX_ATTEMPTS:
        return f"already at attempt {run['run_attempt']} of {MAX_ATTEMPTS}"
    # Re-running an old PR run would cancel the newer one through CI's concurrency group.
    if any(
        other["run_number"] > run["run_number"] and _head_repo_id(other) == _head_repo_id(run)
        for other in branch_runs
    ):
        return "superseded by a newer run"

    unacquired_test = False
    for job in jobs:
        name, conclusion = job["name"], job["conclusion"]
        if conclusion in PASSING:
            continue
        if conclusion == "cancelled" and any(
            NOT_ACQUIRED in message for message in annotations.get(job["id"], [])
        ):
            unacquired_test = unacquired_test or name.startswith("test (")
        elif not (conclusion == "failure" and name in ROLLUP_JOBS):
            return f"{name} ended {conclusion} for another reason"
    if not unacquired_test:
        return "no test job was left without a runner"
    return None


def gh_api(*args: str) -> Any:
    result = subprocess.run(
        ["gh", "api", *args], check=True, stdout=subprocess.PIPE, encoding="utf-8"
    )
    return json.loads(result.stdout) if result.stdout.strip() else None


def main() -> None:
    base = f"repos/{os.environ['GH_REPO']}"
    run_id = int(os.environ["RUN_ID"])
    attempt = int(os.environ["RUN_ATTEMPT"])

    run = gh_api(f"{base}/actions/runs/{run_id}")
    if run["run_attempt"] != attempt:
        print(f"Not re-running {run_id}: it has already been re-run")
        return

    all_jobs = gh_api(f"{base}/actions/runs/{run_id}/jobs?filter=all&per_page=100")["jobs"]
    jobs = latest_results(all_jobs)
    annotations = {
        job["id"]: [a["message"] for a in gh_api(f"{base}/check-runs/{job['id']}/annotations")]
        for job in jobs
        if job["conclusion"] == "cancelled"
    }
    # -f sends the branch name as a literal, URL-encoded query value. Every page is read because
    # forks with the same branch name can push this repository's newer run off the first one.
    pages = gh_api(
        "--paginate",
        "--slurp",
        "-X",
        "GET",
        f"{base}/actions/workflows/{run['workflow_id']}/runs",
        "-f",
        f"branch={run['head_branch']}",
        "-f",
        f"event={run['event']}",
        "-f",
        f"created=>={run['created_at']}",
        "-f",
        "per_page=100",
    )
    branch_runs = [other for page in pages for other in page["workflow_runs"]]

    reason = skip_reason(run, jobs, annotations, branch_runs)
    if reason:
        print(f"Not re-running {run_id}: {reason}")
        return
    print(f"Re-running failed jobs of {run_id} after attempt {attempt}")
    gh_api("-X", "POST", f"{base}/actions/runs/{run_id}/rerun-failed-jobs")


if __name__ == "__main__":
    main()
