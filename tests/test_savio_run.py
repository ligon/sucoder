"""Tests for the ``scripts/savio-run`` helper.

``savio-run`` is a bash script that dispatches a command to a Savio compute
node over SuCoder's warm tunnels.  The cluster-facing half (``sucoder tunnel
up``, ``ssh``, ``srun``/``sbatch``) can't run in CI, so the script exposes a
``--dry-run`` seam that resolves everything locally before any SSH. The
transport tests also run the real remote command text through a local shell
with a fake SSH connection, a private home, and fake Slurm commands.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "savio-run"

CONFIG = """\
targets:
  testcluster:
    slurm:
      partition: testpart
      account: testacct
      qos: testqos
      cpus_per_task: 4
      mem: 16G
      time: "1-00:00:00"
  noslurm:
    gateway: gw.example.org
"""


@pytest.fixture()
def cfg(tmp_path: Path) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(CONFIG, encoding="utf-8")
    return p


def run(cfg: Path, *args: str, expect_rc: int = 0, extra_env=None) -> subprocess.CompletedProcess:
    env = {**os.environ, "SUCODER_CONFIG": str(cfg)}
    env.pop("TARGET", None)  # keep tests hermetic regardless of the caller's env
    # The script's config parse needs PyYAML; the ambient `python3` may lack it
    # (this repo's system python does), so point it at the interpreter running
    # the tests, which has the project's deps.
    env.setdefault("SUCODER_PYTHON", sys.executable)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == expect_rc, (
        f"rc={proc.returncode}\n--stdout--\n{proc.stdout}\n--stderr--\n{proc.stderr}"
    )
    return proc


def plan(proc: subprocess.CompletedProcess) -> dict:
    """Parse the dry-run ``key=value`` lines into a dict."""
    out = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            out[k] = v
    return out


# ---------------------------------------------------------------- run mode

def test_run_defaults_from_config(cfg):
    p = plan(run(cfg, "-T", "testcluster", "-n", "--", "python3", "-c", "print(1)"))
    assert p["mode"] == "run"
    assert p["target"] == "testcluster"
    assert p["ln"] == "testcluster-ln"
    s = p["slurm"]
    for flag in (
        "--partition=testpart",
        "--account=testacct",
        "--qos=testqos",
        "--cpus-per-task=4",
        "--mem=16G",
        "--time=1-00:00:00",
        "--job-name=savio-run",
    ):
        assert flag in s, f"missing {flag} in {s!r}"


def test_resource_overrides(cfg):
    p = plan(run(
        cfg, "-T", "testcluster", "-n",
        "-c", "8", "--mem", "32G", "-p", "other",
        "-t", "2:00:00", "-J", "job", "-d", "/w",
        "--", "echo", "hi",
    ))
    s = p["slurm"]
    for flag in (
        "--cpus-per-task=8", "--mem=32G", "--partition=other",
        "--time=2:00:00", "--job-name=job", "--chdir=/w",
    ):
        assert flag in s, f"missing {flag} in {s!r}"
    # account/qos untouched by the overrides
    assert "--account=testacct" in s and "--qos=testqos" in s


# -------------------------------------------------- command reconstruction

def test_argv_is_requoted(cfg):
    # multiple args -> argv; re-quoted so the parens survive `bash -lc`
    p = plan(run(cfg, "-T", "testcluster", "-n", "--", "python3", "-c", "print(1)"))
    assert p["payload"] == r"python3 -c print\(1\)"


def test_single_arg_is_shell_string(cfg):
    # a lone arg is a shell string: pipes/operators preserved verbatim
    p = plan(run(cfg, "-T", "testcluster", "-n", "--", "a | b | c"))
    assert p["payload"] == "a | b | c"


def test_bare_command_without_dashdash(cfg):
    p = plan(run(cfg, "-T", "testcluster", "-n", "echo", "hi"))
    assert p["payload"] == "echo hi"


# -------------------------------------------------------------- other modes

def test_batch_mode(cfg):
    p = plan(run(cfg, "-T", "testcluster", "-n", "--batch", "--", "echo", "hi"))
    assert p["mode"] == "batch"
    assert p["payload"] == "echo hi"
    assert "--partition=testpart" in p["slurm"]


def test_fetch_mode(cfg):
    p = plan(run(cfg, "-T", "testcluster", "-n", "--fetch", "12345"))
    assert p["mode"] == "fetch"
    assert p["jobid"] == "12345"
    assert p["ln"] == "testcluster-ln"


def test_status_without_jobid(cfg):
    p = plan(run(cfg, "-T", "testcluster", "-n", "--status"))
    assert p["mode"] == "status"
    assert p["jobid"] == ""


def test_status_with_jobid(cfg):
    p = plan(run(cfg, "-T", "testcluster", "-n", "--status", "999"))
    assert p["mode"] == "status"
    assert p["jobid"] == "999"


# ------------------------------------------------------ target resolution

def test_target_from_env(cfg):
    proc = run(cfg, "-n", "--", "echo", "hi", extra_env={"TARGET": "testcluster"})
    assert plan(proc)["target"] == "testcluster"


# ---------------------------------------------------------------- errors

def test_no_command_errors(cfg):
    proc = run(cfg, "-T", "testcluster", "-n", expect_rc=1)
    assert "no command given" in proc.stderr


def test_unknown_option_errors(cfg):
    proc = run(cfg, "--bogus", expect_rc=1)
    assert "unknown option" in proc.stderr


def test_missing_slurm_partition_errors(cfg):
    proc = run(cfg, "-T", "noslurm", "-n", "--", "echo", "hi", expect_rc=1)
    assert "no SLURM partition" in proc.stderr


def test_help_lists_modes(cfg):
    proc = run(cfg, "--help")
    assert "savio-run" in proc.stdout
    assert "--batch" in proc.stdout
    assert "--fetch" in proc.stdout


@pytest.fixture()
def remote(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    home = tmp_path / "savio-home"
    (home / ".savio-run").mkdir(parents=True)
    commands = {
        "sucoder": 'exit "${TUNNEL_RC:-0}"',
        "ssh": """
while [ "$1" = -o ]; do shift 2; done
shift
case "${SSH_RESULT:-}" in
  lost) bash -c "$1" >/dev/null; exit 255 ;;
  unavailable) exit 255 ;;
esac
exec bash -c "$1"
""",
        "srun": "printf '%s\\n' \"$@\" > \"$HOME/srun-arguments\"",
        "sbatch": """
printf 'called\\n' >> "$HOME/submitted"
printf '%s\\n' "$@" > "$HOME/sbatch-arguments"
case "${BATCH_RESULT:-}" in
  missing) exit 2 ;;
  malformed) printf 'not a job ID\\n'; exit 0 ;;
  execute)
    for arg in "$@"; do
      if [ "$arg" = --wrap ]; then
        break
      fi
      shift
    done
    sh -c "$2" > "$HOME/.savio-run/12345.out" || exit 1
    ;;
esac
printf '12345;fixture\\n'
""",
        "squeue": '''printf '%s' "${QUEUE:-}"; exit "${QUEUE_RC:-0}"''',
        "sacct": '''printf '%s' "${ACCOUNTING:-}"; exit "${ACCOUNTING_RC:-0}"''',
    }
    for name, command in commands.items():
        path = bin_dir / name
        path.write_text(f"#!/bin/sh\n{command}\n", encoding="utf-8")
        path.chmod(0o700)
    env = {"HOME": str(home), "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    return home, env


@pytest.mark.parametrize(("flags", "scheduler"), [((), "srun"), (("--batch",), "sbatch")])
def test_remote_resources_preserve_arguments(cfg, remote, flags, scheduler):
    home, env = remote
    directory = "/shared/a project's files"
    run(cfg, "-T", "testcluster", *flags, "-d", directory, "--", "printf", "%s", "OK", extra_env=env)
    args = (home / f"{scheduler}-arguments").read_text().splitlines()
    assert f"--chdir={directory}" in args
    assert "files" not in args


def test_batch_replays_the_saved_receipt_after_ssh_disconnect(cfg, remote):
    home, env = remote
    batch = ("-T", "testcluster", "--batch", "--request-id", "example-1", "--", "true")
    lost = run(cfg, *batch, expect_rc=3, extra_env={**env, "SSH_RESULT": "lost"})
    assert lost.stdout == ""
    assert "submission_unknown for request example-1 on testcluster" in lost.stderr
    assert run(cfg, *batch, extra_env=env).stdout == "12345\n"
    assert (home / "submitted").read_text().splitlines() == ["called"]
    assert (home / ".savio-run/requests/example-1/job").read_text() == "12345\n"
    refused = run(cfg, *batch[:-1], "false", expect_rc=2, extra_env=env)
    assert "different command or resource specification" in refused.stderr
    assert (home / "submitted").read_text().splitlines() == ["called"]


def test_batch_reconciles_exact_comment_without_a_saved_receipt(cfg, remote):
    home, env = remote
    batch = ("-T", "testcluster", "--batch", "--request-id", "example-2", "--", "true")
    run(cfg, *batch, expect_rc=3, extra_env={**env, "BATCH_RESULT": "missing"})
    assert "--comment=savio-run:example-2" in (home / "sbatch-arguments").read_text().splitlines()
    run(cfg, *batch, expect_rc=3, extra_env={**env, "QUEUE": "1|savio-run:example-20\n"})
    ambiguous = "12345|savio-run:example-2\n12346|savio-run:example-2\n"
    run(cfg, *batch, expect_rc=3, extra_env={**env, "ACCOUNTING": ambiguous})
    exact = "12345|savio-run:example-2\n"
    run(cfg, *batch, expect_rc=3, extra_env={**env, "ACCOUNTING": exact, "ACCOUNTING_RC": "1"})
    assert run(cfg, *batch, extra_env={**env, "ACCOUNTING": exact}).stdout == "12345\n"
    assert run(cfg, *batch, extra_env=env).stdout == "12345\n"
    assert (home / "submitted").read_text().splitlines() == ["called"]


def test_batch_rejects_a_malformed_receipt_and_reports_generated_id(cfg, remote):
    _, env = remote
    result = run(cfg, "-T", "testcluster", "--batch", "--", "true", expect_rc=3,
                 extra_env={**env, "BATCH_RESULT": "malformed"})
    request = result.stderr.split("submission_unknown for request ", 1)[1].split()[0]
    assert len(request) == 32 and int(request, 16) >= 0
    assert result.stdout == ""


@pytest.mark.parametrize(("observation", "status", "message"), [
    ({"QUEUE": "RUNNING\n"}, 2, "RUNNING"),
    ({"ACCOUNTING": "12345|COMPLETED|0:0\n"}, 0, "COMPLETED (exit code 0:0)"),
    ({"ACCOUNTING": "12|COMPLETED|0:0\n12345.batch|FAILED|1:0\n12345|FAILED|2:0\n"},
     4, "FAILED (exit code 2:0)"),
    ({"ACCOUNTING": "12345|COMPLETED|0:9\n"}, 4, "COMPLETED (exit code 0:9)"),
    ({"ACCOUNTING": "12345|COMPLETED|0:0\n", "ACCOUNTING_RC": "1"}, 3, "unknown"),
    ({"ACCOUNTING": "12345.batch|COMPLETED|0:0\n"}, 3, "unknown"),
    ({"SSH_RESULT": "unavailable"}, 3, "SSH unavailable"),
    ({"TUNNEL_RC": "1"}, 3, "tunnel unavailable"),
])
def test_fetch_strict_distinguishes_job_outcomes(cfg, remote, observation, status, message):
    home, env = remote
    (home / ".savio-run/12345.out").write_text("proof\n")
    record = run(cfg, "-T", "testcluster", "--fetch", "12345", "--strict", expect_rc=status,
                 extra_env={**env, **observation})
    assert message in record.stderr
    if "SSH_RESULT" not in observation and "TUNNEL_RC" not in observation:
        assert record.stdout == "proof\n"


def test_fetch_strict_requires_available_output_but_plain_fetch_still_reports_logs(cfg, remote):
    _, env = remote
    fetch = ("-T", "testcluster", "--fetch", "12345")
    r = run(cfg, *fetch, "--strict", expect_rc=3,
            extra_env={**env, "ACCOUNTING": "12345|COMPLETED|0:0\n"})
    assert "stdout file is unavailable" in r.stderr
    r = run(cfg, *fetch, extra_env={**env, "ACCOUNTING": "12345|FAILED|1:0\n"})
    assert "FAILED" in r.stderr


@pytest.mark.parametrize(("state", "status"), [("COMPLETED|0:0", 0), ("FAILED|1:0", 4)])
def test_strict_fetch_keeps_job_diagnostics_out_of_stdout(cfg, remote, state, status):
    home, env = remote
    (home / ".savio-run/12345.out").write_text("1024\n")
    (home / ".savio-run/12345.err").write_text("node diagnostic\n")
    env["ACCOUNTING"] = f"12345|{state}\n"
    fetch = ("-T", "testcluster", "--fetch", "12345")
    strict = run(cfg, *fetch, "--strict", extra_env=env, expect_rc=status)
    assert strict.stdout == "1024\n"
    assert "node diagnostic\n" in strict.stderr
    assert run(cfg, *fetch, extra_env=env).stdout == "1024\nnode diagnostic\n"


def test_documented_request_returns_job_id_and_retrieves_output(cfg, remote):
    _, env = remote
    submission = run(cfg, "-T", "testcluster", "--batch", "--request-id", "readme-example", "--",
                     "printf", "%s\n", "1024", extra_env={**env, "BATCH_RESULT": "execute"})
    job = submission.stdout.strip()
    assert job == "12345"
    result = run(cfg, "-T", "testcluster", "--fetch", job, "--strict",
                 extra_env={**env, "ACCOUNTING": f"{job}|COMPLETED|0:0\n"})
    assert result.stdout == "1024\n"


@pytest.mark.parametrize("mode", ["--fetch", "--status"])
def test_job_id_is_checked_before_sharing_it_with_ssh(cfg, mode):
    assert "expected a numeric Slurm job ID" in run(cfg, mode, "arbitrary", "-n", expect_rc=1).stderr
    assert plan(run(cfg, mode, "12345_7", "-n"))["jobid"] == "12345_7"
