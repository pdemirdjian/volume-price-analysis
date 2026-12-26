"""The CI retry script re-runs only runs that failed because no hosted runner was acquired."""

import ast
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "retry_unacquired.py"
_spec = importlib.util.spec_from_file_location("retry_unacquired", _SCRIPT)
assert _spec and _spec.loader
retry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(retry)

_ANNOTATION = "The job was not acquired by Runner of type hosted even after multiple attempts"
_TIMEOUT = "The job has exceeded the maximum execution time of 30m0s"


def _run(**overrides):
    return {
        "conclusion": "failure",
        "run_attempt": 1,
        "run_number": 10,
        "workflow_id": 7,
        "event": "pull_request",
        "head_branch": "renovate/mcp-2.x-lockfile",
        "head_repository": {"id": 1},
        "created_at": "2026-12-26T03:52:54Z",
        **overrides,
    }


def _jobs(**conclusions):
    """The jobs of a real run that lost its macOS runner, with conclusions overridable."""
    defaults = {
        "lint": "success",
        "test (ubuntu-latest)": "success",
        "test (macos-latest)": "cancelled",
        "test (windows-latest)": "success",
        "docker-image": "skipped",
        "coverage-comment": "skipped",
        "docker": "failure",
        "ci-gate": "failure",
    }
    return [
        {"id": number, "name": name, "conclusion": conclusion}
        for number, (name, conclusion) in enumerate((defaults | conclusions).items())
    ]


def _annotations(jobs, message=_ANNOTATION):
    return {job["id"]: [message] for job in jobs if job["conclusion"] == "cancelled"}


def _reason(jobs=None, run=None, annotations=None, branch_runs=None):
    jobs = _jobs() if jobs is None else jobs
    run = run or _run()
    return retry.skip_reason(
        run,
        jobs,
        _annotations(jobs) if annotations is None else annotations,
        [run] if branch_runs is None else branch_runs,
    )


@pytest.mark.parametrize("attempt", [1, 2])
def test_runner_not_acquired_is_retried(attempt):
    assert _reason(run=_run(run_attempt=attempt)) is None


def test_attempt_three_is_not_retried():
    assert _reason(run=_run(run_attempt=3)) == "already at attempt 3 of 3"


@pytest.mark.parametrize("conclusion", ["success", "cancelled"])
def test_only_failed_runs_are_retried(conclusion):
    assert _reason(run=_run(conclusion=conclusion)) == f"run concluded {conclusion}"


@pytest.mark.parametrize(
    "job", ["test (ubuntu-latest)", "lint", "security-scan", "docker-image (arm64)"]
)
def test_real_failure_alongside_unacquired_runner_is_not_retried(job):
    assert _reason(_jobs(**{job: "failure"})) == f"{job} ended failure for another reason"


def test_real_test_failure_alone_is_not_retried():
    jobs = _jobs(**{"test (macos-latest)": "failure"})
    assert _reason(jobs) == "test (macos-latest) ended failure for another reason"


@pytest.mark.parametrize("annotations", [{}, None])
def test_test_job_cancelled_for_another_cause_is_not_retried(annotations):
    jobs = _jobs()
    if annotations is None:
        annotations = _annotations(jobs, _TIMEOUT)
    assert _reason(jobs, annotations=annotations) == (
        "test (macos-latest) ended cancelled for another reason"
    )


def test_unacquired_non_test_job_alone_is_not_retried():
    jobs = _jobs(**{"test (macos-latest)": "success", "security-scan": "cancelled"})
    assert _reason(jobs) == "no test job was left without a runner"


def test_superseded_run_is_not_retried():
    assert _reason(branch_runs=[_run(run_number=11), _run()]) == "superseded by a newer run"


@pytest.mark.parametrize("head_repository", [{"id": 2}, None])
def test_newer_run_from_another_repository_does_not_supersede(head_repository):
    other = _run(run_number=11, head_repository=head_repository)
    assert _reason(branch_runs=[other, _run()]) is None


@pytest.mark.parametrize(
    ("found", "reason"),
    [(999, None), (1000, "too many runs on this branch name to rule out a newer one")],
)
def test_capped_run_search_is_not_retried(found, reason):
    fork = _run(run_number=11, head_repository={"id": 2})
    assert _reason(branch_runs=[fork] * found) == reason


def _fake_api(monkeypatch, run, jobs, run_pages=None):
    calls = []

    def gh_api(*args):
        calls.append(args)
        path = next(arg for arg in args if arg.startswith("repos/"))
        if path.endswith("/annotations"):
            return [{"message": _ANNOTATION}]
        if "/jobs?" in path:
            return {"jobs": jobs}
        if "/workflows/" in path:
            return [{"workflow_runs": page} for page in run_pages or [[run]]]
        return run

    monkeypatch.setattr(retry, "gh_api", gh_api)
    monkeypatch.setenv("GH_REPO", "owner/repo")
    monkeypatch.setenv("RUN_ID", "99")
    monkeypatch.setenv("RUN_ATTEMPT", "1")
    return calls


def _reruns(calls):
    return [args for args in calls if "POST" in args]


def test_main_reruns_failed_jobs_once(monkeypatch):
    calls = _fake_api(monkeypatch, _run(), _jobs())
    retry.main()
    assert _reruns(calls) == [("-X", "POST", "repos/owner/repo/actions/runs/99/rerun-failed-jobs")]


@pytest.mark.parametrize(
    ("run", "jobs"),
    [
        (_run(), _jobs(**{"test (ubuntu-latest)": "failure"})),
        (_run(run_attempt=2), _jobs()),
    ],
    ids=["real-failure", "already-re-run"],
)
def test_main_does_not_rerun(monkeypatch, run, jobs):
    calls = _fake_api(monkeypatch, run, jobs)
    retry.main()
    assert _reruns(calls) == []


def test_failure_carried_over_from_an_earlier_attempt_blocks(monkeypatch):
    # Re-running only the macOS job lists the Windows failure in attempt 2 as well, under a new
    # job ID (run 39088796059 attempt 2 carried over a failed docker-image job this way).
    jobs = _jobs(**{"test (windows-latest)": "failure"})
    calls = _fake_api(monkeypatch, _run(run_attempt=2), jobs)
    monkeypatch.setenv("RUN_ATTEMPT", "2")
    retry.main()
    assert _reruns(calls) == []
    assert ("repos/owner/repo/actions/runs/99/attempts/2/jobs?per_page=100",) in calls


def test_newer_run_on_a_later_page_supersedes(monkeypatch):
    run = _run()
    forks = [_run(run_number=12, head_repository={"id": 2})] * 100
    calls = _fake_api(monkeypatch, run, _jobs(), [forks, [_run(run_number=11), run]])
    retry.main()
    assert _reruns(calls) == []
    listing = next(args for args in calls if any("/workflows/" in arg for arg in args))
    assert {"--paginate", "--slurp", f"created=>={run['created_at']}"} <= set(listing)


def test_script_parses_on_the_runner_system_python():
    ast.parse(_SCRIPT.read_text(encoding="utf-8"), feature_version=(3, 12))
