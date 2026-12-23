"""Ordinary batch status uses the original submission, including after squeue forgets it."""
import json
import subprocess
from pathlib import Path

import pytest

from sucoder import dispatch
from tests.test_dispatch import scheduler, source, worker_record


RETIRED = "slurm_load_jobs error: Invalid job id specified"
RECEIPT = dict(job_id=61017, uid=43292, cluster="brc", dispatch_id="a" * 32,
               directory="/fixture/current", submission_started_at=1767225600.75,
               receipt_observed_at=1767225601.25)
PARENT = dict(JobIDRaw="61017", UID="43292", Cluster="brc", State="COMPLETED",
              ExitCode="0:0", Submit="1767225600", JobName="sucoder-aaaaaaaaaaaa",
              StdOut="/fixture/current/slurm.log")
OLDER = dict(PARENT, Submit="1767000000", JobName="sucoder-bbbbbbbbbbbb",
             StdOut="/fixture/other/slurm.log")


def replies(monkeypatch, *parents, queue=(0, "", ""), accounting_error=None):
    """Expose only the fields requested by the reader, just as sacct would."""
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        if argv[0] == "squeue":
            return subprocess.CompletedProcess(argv, *queue)
        assert argv[0] == "sacct"
        if accounting_error is not None:
            return subprocess.CompletedProcess(argv, *accounting_error)
        fields = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--format="))
        rows = ["|".join(row[key] for key in fields.split(",")) for row in parents]
        return subprocess.CompletedProcess(argv, 0, "".join(row + "\n" for row in rows), "")

    monkeypatch.setattr(dispatch, "_run", run)
    return calls


@pytest.mark.parametrize("queue", [(0, "", ""), (0, "\n", ""), (1, "", RETIRED), (1, "", RETIRED + "\n")])
def test_original_parent_after_queue_retirement(monkeypatch, queue):
    calls = replies(monkeypatch, dict(PARENT, JobIDRaw="61017.batch", UID=""), PARENT,
                    dict(PARENT, JobIDRaw="61017.0"), queue=queue)
    ticks = iter([10, 10.25])
    monkeypatch.setattr(dispatch.time, "monotonic", lambda: next(ticks, 11.5))
    assert dispatch._scheduler(RECEIPT, 2) == dict(available=True, source="sacct",
                                                  state="COMPLETED", exit_code="0:0")
    assert [argv[0] for argv, _ in calls] == ["squeue", "sacct"]
    assert [kw["timeout"] for _, kw in calls] == [1.75, 0.5]
    for argv, _ in calls:
        assert "--clusters=brc" in argv and "--jobs=61017" in argv
    assert "--duplicates" in calls[1][0]
    assert calls[1][1]["env"]["SLURM_TIME_FORMAT"] == "%s"


def test_live_queue_short_circuits_accounting(monkeypatch):
    calls = replies(monkeypatch, queue=(0, "61017|43292|RUNNING|n42\n", ""))
    assert dispatch._scheduler(RECEIPT, 2) == dict(available=True, source="squeue",
                                                  state="RUNNING", node="n42")
    assert len(calls) == 1


@pytest.mark.parametrize("queue", [
    (1, "", "slurm_load_jobs error: controller unavailable\n"),
    (1, "", "permission denied"), (255, "", RETIRED),
    (1, "", RETIRED + "\npermission denied\n"), (1, "", "warning: " + RETIRED),
    (1, "61017|43292|RUNNING|n42\n", RETIRED), (0, "", "permission denied"),
    (0, "61017|9|RUNNING|n42\n", ""), (0, "61017|43292|", ""),
])
def test_only_a_clean_miss_can_fall_back(monkeypatch, queue):
    calls = replies(monkeypatch, PARENT, queue=queue)
    observed = dispatch._scheduler(RECEIPT, 2)
    assert not observed["available"] and len(calls) == 1


def test_retired_job_does_not_restart_the_deadline(monkeypatch):
    calls = replies(monkeypatch, PARENT, queue=(1, "", RETIRED))
    ticks = iter([0, 0.5, 2])
    monkeypatch.setattr(dispatch.time, "monotonic", lambda: next(ticks))
    assert "deadline" in dispatch._scheduler(RECEIPT, 2)["reason"]
    assert len(calls) == 1


@pytest.mark.parametrize("parents", [
    (OLDER,), (PARENT, PARENT), (PARENT, dict(PARENT, State="FAILED", ExitCode="1:0")),
    (dict(PARENT, JobIDRaw="61017.extern"),), (dict(PARENT, JobIDRaw="61018"),),
    (dict(PARENT, UID="42"),), (dict(PARENT, Cluster="other"),),
    (dict(PARENT, StdOut="/fixture/other/slurm.log"),), (dict(PARENT, JobName="other"),),
    (dict(PARENT, Submit="1767225599"),), (dict(PARENT, Submit="1767225602"),),
    (dict(PARENT, Submit="Unknown"),), (dict(PARENT, ExitCode="1:0"),),
    (dict(PARENT, ExitCode=""),), (dict(PARENT, State=""),), (dict(PARENT, State=" "),),
    (PARENT, dict(PARENT, StdOut="/fixture/other/slurm.log")),
    (PARENT, dict(PARENT, Submit="Unknown")),
])
def test_missing_stale_or_ambiguous_parent_is_unconfirmed(monkeypatch, parents):
    replies(monkeypatch, *parents)
    observed = dispatch._scheduler(RECEIPT, 2)
    assert observed["state"] in ("unknown", "unknown_source")
    assert "source" not in observed and "exit_code" not in observed


def test_only_the_original_submission_can_report_failure(monkeypatch):
    failed = dict(PARENT, Submit="1767225601", State="FAILED", ExitCode="2:0")
    replies(monkeypatch, OLDER, failed)
    assert dispatch._scheduler(RECEIPT, 2) == dict(available=True, source="sacct",
                                                  state="FAILED", exit_code="2:0")


@pytest.mark.parametrize("rc,extra,stderr", [
    (0, "partial reply\n", ""), (0, "61017|43292\n", ""),
    (0, "", "accounting connection lost"), (1, "", "accounting unavailable"),
])
def test_partial_accounting_cannot_confirm_a_good_first_row(monkeypatch, rc, extra, stderr):
    row = "61017|43292|COMPLETED|0:0|brc|1767225600|sucoder-aaaaaaaaaaaa|/fixture/current/slurm.log\n"
    replies(monkeypatch, accounting_error=(rc, row + extra, stderr))
    observed = dispatch._scheduler(RECEIPT, 2)
    assert not observed["available"] and "source" not in observed


@pytest.mark.parametrize("changes", [
    dict(submission_started_at=None), dict(receipt_observed_at=float("inf")),
    dict(receipt_observed_at=1767225600.5), dict(submission_started_at=True),
    dict(directory=None), dict(dispatch_id=None),
])
def test_unverifiable_submission_does_not_confirm_accounting(monkeypatch, changes):
    replies(monkeypatch, PARENT)
    assert not dispatch._scheduler(dict(RECEIPT, **changes), 2)["available"]


@pytest.mark.parametrize("answer", [
    (0, "61017|43292|COMPLETED|0:0\n", ""),
    (1, "61017|43292|COMPLETED|0:0\n", "accounting unavailable"),
])
def test_four_columns_cannot_prove_the_submission(monkeypatch, answer):
    calls = replies(monkeypatch, queue=(1, "", RETIRED), accounting_error=answer)
    observed = dispatch._scheduler(RECEIPT, 2)
    assert len(calls) == 2 and not observed["available"]


def test_worker_success_neither_confirms_scheduler_nor_retries(source, monkeypatch):
    submissions = scheduler(monkeypatch)
    report = dispatch.submit(**source)
    directory = Path(report["directory"])
    result = worker_record(report, state="succeeded", exit_code=0)
    (directory / "result.json").write_text(json.dumps(result))
    calls = replies(monkeypatch, queue=(1, "", RETIRED))
    status = dispatch.status(directory)
    assert status["result"] == result and status["scheduler"]["state"] == "unknown"
    assert len(submissions) == 1
    assert [argv[0] for argv, _ in calls] == ["squeue", "sacct"]


def test_status_binds_accounting_to_the_submitted_command(source, monkeypatch, tmp_path):
    from typer.testing import CliRunner
    from sucoder import cli

    root = tmp_path / "shared results | batch"
    submissions = scheduler(monkeypatch)
    report = dispatch.submit(**source, directory_root=root)
    options = dict(arg.split("=", 1) for arg in submissions[0] if "=" in arg)
    parent = dict(PARENT, JobIDRaw=str(report["job_id"]), UID=str(report["uid"]),
                  Cluster=report["cluster"], Submit=str(int(report["submission_started_at"])),
                  JobName=options["--job-name"], StdOut=options["--output"])
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "unrelated")
    calls = replies(monkeypatch, parent, queue=(1, "", RETIRED))
    result = CliRunner().invoke(cli.app, ["dispatch", "--root", str(root), "status", report["dispatch_id"]])
    assert result.exit_code == 0, result.output
    status = json.loads(result.output)
    assert status["scheduler"] == dict(available=True, state="COMPLETED", exit_code="0:0", source="sacct")
    assert status["result_state"] == "missing" and status["state"] == "submitted"
    assert len(submissions) == 1 and len(calls) == 2
    assert all("--clusters=cluster" in args for args, _ in calls)
