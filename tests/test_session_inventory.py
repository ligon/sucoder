"""The session inventory (issue 172): one capture behind sessions --json and attention.

Fake transports, runners and resolvers only, never SSH.  Each test names the
charter criterion it covers (charters/session-inventory.org, section 2).
"""
from __future__ import annotations

import json
import subprocess

import pytest

from sucoder import attention as att

from tests.test_attention import _codex_hooks, _payload


# -- Hook job ID ---------------------------------------------------------------

def _run_hook(command, directory, env=None):
    base = {"PATH": "/usr/bin:/bin", "HOME": str(directory), att.DIR_ENV: str(directory)}
    return subprocess.run(["sh", "-c", command], input=_payload("Stop"), text=True,
                          capture_output=True, env={**base, **(env or {})}, timeout=10)


@pytest.mark.parametrize("harness", ["claude", "codex"])
@pytest.mark.parametrize("job, written", [("42473000", "42473000"), (None, ""), ("", ""),
                                          ("12_3", ""), ("1;id", ""), ("4 2", "")])
def test_hook_writes_slurm_job_id_as_fifth_field(tmp_path, harness, job, written):
    """Hook job ID: digits only, empty outside Slurm, for both harnesses."""
    env = {} if job is None else {"SLURM_JOB_ID": job}
    if harness == "codex":
        command = _codex_hooks()["Stop"][1]
        env[att.KEY_ENV] = "Proj--savio"
    else:
        command = att.hook_shell_command("Proj--savio", event="Stop")
    result = _run_hook(command, tmp_path, env)
    assert result.returncode == 0 and result.stdout == ""
    text = (tmp_path / "Proj--savio.rec").read_text()
    fields = text.split("\n", 1)[0].split("\t")
    assert len(fields) == 5 and fields[3] == harness and fields[4] == written
    status = att.parse_record("Proj--savio", text)
    assert status.slurm_job_id == (written or None)
    assert (status.state, status.harness) == ("idle", harness)


@pytest.mark.parametrize("header, harness, job", [
    ("sucoder-attention-v1\t1796341982\tn0074.savio4", "claude", None),
    ("sucoder-attention-v1\t1796341982\tn0074.savio4\tcodex", "codex", None),
    ("sucoder-attention-v1\t1796341982\tn0074.savio4\tcodex\t", "codex", None),
    ("sucoder-attention-v1\t1796341982\tn0074.savio4\tclaude\t42473000", "claude", "42473000"),
    ("sucoder-attention-v1\t1796341982\tn0074.savio4\tclaude\tx1", "claude", None),
])
def test_three_four_and_five_field_headers_parse(header, harness, job):
    """Hook job ID: older three- and four-field records still parse unchanged."""
    status = att.parse_record("LSMS_Library--carleton-htc", header + "\n" + _payload("Stop"))
    assert (status.state, status.at, status.host) == ("idle", 1796341982.0, "n0074.savio4")
    assert (status.harness, status.slurm_job_id) == (harness, job)
