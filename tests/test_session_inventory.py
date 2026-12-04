"""The session inventory (issue 172): one capture behind sessions --json and attention.

Fake transports, runners and resolvers only, never SSH.  Test names follow
the charter's definition of done (charters/session-inventory.org, section
2); each docstring names the criterion it covers.

The recorded fixture in ``tests/inventory-fixture/`` is rendered by
:func:`render_fixture`; regenerate its committed outputs with

    python -m tests.test_session_inventory --regenerate
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
from typer.testing import CliRunner

from sucoder import attention as att
from sucoder import cli, inventory as inv, observations
from sucoder.config import BranchPrefixes, Config, MirrorSettings, RemoteConfig, SessionRelayConfig, SlurmConfig
from sucoder.observation_cli import relay_sessions, validate_response
from sucoder.observation_process import Budget, Capture, ObservationFailure
from sucoder.observations import list_sessions, source_id

from tests.test_attention import _codex_hooks, _payload

FIXTURE = Path(__file__).resolve().parent / "inventory-fixture"
CLOCK = 1796342395                  # BRC's date +%s, 2026-12-04 (ledger section 6)
NOW = CLOCK + 5


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No /proc scan, no session records, no pinned login nodes from this host."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(att.DIR_ENV, str(tmp_path / "no-local-records"))
    monkeypatch.setattr(att, "scan_local_launches", lambda **kw: [])
    monkeypatch.setattr(att, "scan_local_project_servers", lambda **kw: [])
    monkeypatch.setattr(cli, "_cluster_query_host", lambda names: None)


# -- builders -------------------------------------------------------------------

def row(job, mirror, target="carleton-htc", state="RUNNING", node="n0074.savio4", elapsed="1-09:03:38"):
    partition, account, qos = TARGET_SLURM[target]
    fields = [str(job), "sucoder-" + mirror, partition, account, qos, state, "1-00:00:00", node]
    return "|".join(fields + ([elapsed] if elapsed is not None else [])) + "\n"


TARGET_SLURM = {
    "savio-node": ("savio3", "fc_ligon", "savio_normal"),
    "savio-htc": ("savio3_htc", "fc_ligon", "savio_normal"),
    "carleton-htc": ("savio4_htc", "co_carleton", "carleton_htc4_normal"),
    "other-gpu": ("gpu", "pc_ligon", "normal"),
}


def record(at, host, harness="claude", job=None, event="Stop", **payload):
    """One record file's text; *job* None writes an old four-field header."""
    header = ["sucoder-attention-v1", str(at), host, harness] + ([] if job is None else [job])
    return "\t".join(header) + "\n" + _payload(event, **payload)


def reply(rows="", user="ligon", cluster="brc", clock=CLOCK, records=None, rc=0, controllers=""):
    """Raw output of inventory.capture_script (checked against a real shell below)."""
    text = (f"{rows}\n\x1fsucoder-squeue-rc {rc}\n"
            f"\x1fsucoder-identity\t{user or ''}\t{cluster or ''}\t{controllers}\t{clock or ''}\n")
    if records is not None:
        text += "\x1fsucoder-records\n" + "".join(f"\x1e{key}.rec\n{body}\n" for key, body in records.items())
    return text


def target(name, gateway="brc", user=None, **options):
    partition, account, qos = TARGET_SLURM.get(name, ("general", "acct", None))
    return RemoteConfig(gateway=gateway, remote_user=user, ssh_options=options,
                        slurm=SlurmConfig(partition=partition, account=account, qos=qos))


def config(tmp_path, targets, mirrors=("LSMS_Library", "K-Aggregators", "CerealDemand", "PriceRisk", "Thesis")):
    return Config(human_user="ligon", mirror_root=tmp_path / "mirrors", targets=targets,
                  mirrors={m: MirrorSettings(m, Path("/canonical"), m, BranchPrefixes()) for m in mirrors})


def brc_aliases(**gateways):
    """The vantage case: three BRC aliases, none with a configured account."""
    return {name: target(name, gateways.get(name.replace("-", "_"), "brc"))
            for name in ("savio-node", "savio-htc", "carleton-htc")}


class Transport:
    """A list_sessions transport keyed by HostName option, else host."""

    def __init__(self, replies, resolve=None):
        self.replies, self.calls, self._resolve = replies, [], resolve

    def run(self, remote, host, script):
        where = remote.ssh_options.get("HostName", host)
        self.calls.append((where, script))
        answer = self.replies.get(where, "") if script.startswith("squeue") else self.replies.get("panes", "")
        if isinstance(answer, Exception):
            raise answer
        return answer


def checked(value):
    validate_response(value, value["operation"])
    return value


def collect(cfg, replies, *, resolution=None, warm_only=True):
    """``cli._collect_attention`` with a fake runner: replies[host or HostName]
    is the raw output, ``(exit, stderr)``, or an exception."""
    hosts = []

    def run(control, host, script, **kw):
        remote = control
        where = remote.ssh_options.get("HostName", host) + ("" if script.startswith("squeue") else "#login")
        hosts.append(where)
        answer = replies.get(where, (255, "ssh: connect to host " + where + " port 22: Connection timed out"))
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, tuple):
            return subprocess.CompletedProcess([], answer[0], stdout="", stderr=answer[1])
        return subprocess.CompletedProcess([], 0, stdout=answer, stderr="")
    resolution = resolution or {}
    inventory = {}
    with mock.patch.object(cli, "_control_for_host", lambda remote, host, debug: remote), \
            mock.patch.object(cli, "_run_remote_capture", run), \
            mock.patch.object(cli, "_capture_over_tunnel", lambda c, h, s, **kw: run(c, h, s)), \
            mock.patch.object(cli, "_ssh_resolution",
                              lambda remote, host, debug: resolution.get(id(remote))):  # noqa: E127
        statuses, errors = cli._collect_attention(cfg, local_only=False, warm_only=warm_only,
                                                  logger=logging.getLogger("t"), debug_ssh=False,
                                                  inventory=inventory)
    return statuses, errors, inventory, hosts


def same_resolution(cfg, *names):
    return {id(cfg.targets[n]): "host brc\nuser ligon\nhostname brc.berkeley.edu\n" for n in names}


def slurm_rows(statuses):
    return [s for s in statuses if s.row_kind == inv.SLURM]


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


# -- the capture's script and parsers --------------------------------------------

def test_capture_script_starts_with_squeue_and_round_trips_through_a_shell(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tools = {"squeue": f"printf '%s' '{row(42473000, 'LSMS_Library')}'",
             "scontrol": "echo 'ClusterName             = brc'; echo 'SlurmctldHost[0]        = ctl1(10.0.0.1)'; "
                         "echo 'SlurmctldHost[1]        = ctl2'; echo 'Other = x'",
             "id": "echo ligon", "date": f"echo {CLOCK}"}
    for name, body in tools.items():
        (bin_dir / name).write_text("#!/bin/sh\n" + body + "\n")
        (bin_dir / name).chmod(0o755)
    records = tmp_path / "records"
    records.mkdir()
    (records / "LSMS_Library--carleton-htc.rec").write_text(record(1796341982, "n0074.savio4", "codex"))
    script = inv.capture_script(records=True)
    assert script.startswith("squeue")
    for shell in ("sh", "dash"):
        out = subprocess.run([shell, "-c", script], capture_output=True, text=True, check=True,
                             env={"PATH": f"{bin_dir}:/usr/bin:/bin", att.DIR_ENV: str(records)}).stdout
        parsed = inv.split_reply(out)
        assert (parsed.rc, parsed.identity, parsed.clock) == (0, ("ligon", "brc", ("ctl1(10.0.0.1)", "ctl2")), CLOCK)
        (job, elapsed), = inv.parse_capture_squeue(parsed.squeue)[0]
        assert (job.job_id, job.node, elapsed) == (42473000, "n0074.savio4", 119018)
        assert [s.key for s in att.parse_listing(parsed.records, source="brc")] == ["LSMS_Library--carleton-htc"]
        assert inv.split_reply(out) == inv.split_reply(reply(row(42473000, "LSMS_Library"), records={
            "LSMS_Library--carleton-htc": record(1796341982, "n0074.savio4", "codex")},
            controllers="ctl1(10.0.0.1) ctl2"))


@pytest.mark.parametrize("text, seconds", [
    ("1-09:03:38", 119018), ("09:03:38", 32618), ("3:38", 218), ("0:00", 0), ("12-00:00:00", 1036800),
    ("INVALID", None), ("UNLIMITED", None), ("NOT_SET", None), ("1-03:38", None), ("1:61", None), ("", None),
])
def test_elapsed_forms(text, seconds):
    assert inv.parse_elapsed(text) == seconds


def test_eight_field_rows_parse_with_unknown_elapsed_and_bad_rows_are_kept():
    rows, bad = inv.parse_capture_squeue(row(1, "A", elapsed=None) + row(2, "B") + "x|y\n"
                                         + "3|someone-else|p|a|q|RUNNING|1:00|n|1:00\n")
    assert [(j.job_id, e) for j, e in rows] == [(1, None), (2, 119018)]
    assert bad == ["x|y"]


@pytest.mark.parametrize("text", [
    "42|x\n",                                                      # raw text, not legacy
    reply(user=None), reply(cluster=""), reply(user="a b"), reply(controllers="ctl1 ctl\x01"),
    "\n\x1fsucoder-squeue-rc 0\n\x1fsucoder-identity\tligon\tbrc\t1796342395\n",   # three fields
    reply().replace("\x1fsucoder-identity", "\x1fsucoder-identityX"),
    reply().split("\x1fsucoder-identity")[0],
])
def test_missing_or_garbled_identity_is_unavailable(text):
    assert inv.split_reply(text).identity is None


def test_raw_squeue_text_is_legacy_only():
    assert inv.split_reply("42|x\n", legacy=True) == inv.Reply("42|x\n", 0)
    assert inv.split_reply("42|x\n").squeue is None


def test_verified_source_id_tuple_is_pinned():
    """Verified merge: the contract keeps the exact canonical tuple in service tests."""
    for endpoint in ({"slurm_cluster": "brc"}, {"slurm_cluster": "brc", "slurmctld_hosts": ["ctl1", "ctl2"]}):
        value = ["me@vantage", endpoint, "ligon", None, "scheduler"]
        expected = hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
        assert source_id("me@vantage", endpoint, "ligon", "carleton-htc", "scheduler") == expected


# -- Verified merge / Unverified stays apart / Distinct clusters (sessions --json) --

def test_verified_merge_three_aliases_one_source_job_once(tmp_path):
    """Verified merge: three aliases reporting one user and cluster give one
    source, and job 42473000 is listed once, even over three queries."""
    targets = {n: target(n, HostName=n + ".brc") for n in ("savio-node", "savio-htc", "carleton-htc")}
    cfg = config(tmp_path, targets)
    replies = {n + ".brc": reply(row(42473000, "LSMS_Library")) for n in targets}
    fake = Transport(replies)
    value = checked(list_sessions(cfg, Budget(3), fast=True, transport=fake))
    assert len(fake.calls) == 3  # options differ: no shared query
    schedulers = [s for s in value["sources"] if s["kind"] == "scheduler"]
    assert len(schedulers) == 1
    assert schedulers[0]["targets"] == ["savio-node", "savio-htc", "carleton-htc"]
    assert schedulers[0]["discovery_account"] == "ligon"
    assert [(r["key"]["job_id"], r["targets"]) for r in value["data"]["sessions"]] == [("42473000", ["carleton-htc"])]
    assert value["status"] == "complete"


def test_identical_ssh_resolution_shares_one_squeue_call(tmp_path):
    """Verified merge: aliases with identical ssh -G resolution share one call."""
    cfg = config(tmp_path, brc_aliases())
    fake = Transport({"brc": reply(row(42473000, "LSMS_Library"))})
    resolved = []

    def resolver(remote, host):
        resolved.append(host)
        return "host brc\nuser ligon\n"
    value = checked(list_sessions(cfg, Budget(3), fast=True, transport=fake, resolver=resolver))
    assert len(fake.calls) == 1 and fake.calls[0][1].startswith("squeue")
    assert resolved == ["brc"] * 3
    assert len([s for s in value["sources"] if s["kind"] == "scheduler"]) == 1
    assert [r["key"]["job_id"] for r in value["data"]["sessions"]] == ["42473000"]


def test_differing_or_failed_resolution_keeps_queries_apart(tmp_path):
    """Verified merge: only identical resolution shares; a failure falls back."""
    cfg = config(tmp_path, brc_aliases())
    answers = {"savio-node": "host brc\nuser a\n", "savio-htc": "host brc\nuser b\n", "carleton-htc": None}
    fake = Transport({"brc": ""})
    list_sessions(cfg, Budget(3), fast=True, transport=fake,
                  resolver=lambda remote, host: answers[next(n for n, r in cfg.targets.items() if r is remote)])
    assert len(fake.calls) == 3


def test_transport_resolve_is_local_ssh_g_with_its_own_options():
    calls = []

    def runner(argv, budget, **kwargs):
        calls.append(argv)
        return Capture(0, "host brc\n") if "-G" in argv else Capture(1, "")
    transport = observations.Transport(Budget(3), runner)
    assert transport.resolve(target("savio-node", user="ligon"), "brc") == "host brc\n"
    assert calls[0][:2] == ["ssh", "-G"] and calls[0][-2:] == ["--", "brc"] and "BatchMode=yes" in calls[0]
    assert observations.Transport(Budget(3), lambda *a, **k: Capture(255, "")).resolve(target("x"), "brc") is None


def _v1(value):
    """A v1 response without its observation-specific fields, for comparison."""
    return dict(status=value["status"], sources=[(s["source_id"], s["targets"], s["discovery_account"])
                                                 for s in value["sources"]],
                coverage=[(c["source_id"], c["scope"], c["state"], c["count"], c["reason"]) for c in value["coverage"]],
                errors=sorted((e["code"], e["source_id"] or "") for e in value["errors"]),
                rows=[(r["key"], r["targets"], r["mirror_candidates"]) for r in value["data"]["sessions"]])


def test_unverified_aliases_stay_apart_with_ambiguity(tmp_path):
    """Unverified stays apart, I-v1: with no remote identity, sessions --json is
    exactly the pre-inventory listing (three alias sources, account unknown,
    each job matched among its own alias, IDENTITY_AMBIGUOUS where none
    claims it); a shared query only lowers the call count."""
    from sucoder.observation_cli import exit_code
    cfg = config(tmp_path, brc_aliases())
    for answer in (row(42473000, "LSMS_Library"),                    # an older transport: raw text
                   reply(row(42473000, "LSMS_Library"), cluster=None)):  # scontrol unavailable
        shared, apart = Transport({"brc": answer}), Transport({"brc": answer})
        value = checked(list_sessions(cfg, Budget(3), fast=True, transport=shared,
                                      resolver=lambda remote, host: "host brc\n"))
        alone = checked(list_sessions(cfg, Budget(3), fast=True, transport=apart))
        assert (len(shared.calls), len(apart.calls)) == (1, 3)
        assert _v1(value) == _v1(alone) and exit_code(value) == exit_code(alone) == 3
        schedulers = [s for s in value["sources"] if s["kind"] == "scheduler"]
        assert [s["targets"] for s in schedulers] == [["savio-node"], ["savio-htc"], ["carleton-htc"]]
        assert all(s["discovery_account"] is None for s in schedulers)
        assert [r["targets"] for r in value["data"]["sessions"]] == [["savio-node"], ["savio-htc"], ["carleton-htc"]]
        ambiguous = {e["source_id"] for e in value["errors"] if e["code"] == "IDENTITY_AMBIGUOUS"}
        assert ambiguous == {s["source_id"] for s in schedulers[:2]}   # base: no alias claims it there


def test_configured_account_still_dedups_without_identity(tmp_path):
    """Unverified stays apart, but the configured-account rule is unchanged."""
    cfg = config(tmp_path, {"savio-htc": target("savio-htc", user="ligon"),
                            "carleton-htc": target("carleton-htc", user="ligon")})
    value = checked(list_sessions(cfg, Budget(3), fast=True,
                                  transport=Transport({"brc": row(42473000, "LSMS_Library")})))
    (scheduler,) = [s for s in value["sources"] if s["kind"] == "scheduler"]
    assert scheduler["discovery_account"] == "ligon" and value["status"] == "complete"


def test_same_job_number_on_distinct_clusters_is_two_allocations(tmp_path):
    """Distinct clusters: one job number under two cluster names, two allocations."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc"),
                            "other-gpu": target("other-gpu", "other.example")})
    fake = Transport({"brc": reply(row(42473000, "LSMS_Library")),
                      "other.example": reply(row(42473000, "Thesis", "other-gpu", node="n0003"),
                                             cluster="other")})
    value = checked(list_sessions(cfg, Budget(3), fast=True, transport=fake))
    keys = [(r["key"]["source_id"], r["key"]["job_id"]) for r in value["data"]["sessions"]]
    assert len(keys) == len(set(keys)) == 2 and {j for _, j in keys} == {"42473000"}
    statuses, errors, inventory, _ = collect(cfg, {
        "brc": reply(row(42473000, "LSMS_Library"), records={}),
        "other.example": reply(row(42473000, "Thesis", "other-gpu", node="n0003"), cluster="other", records={})})
    assert len({(a["scheduler"], a["job_id"]) for a in inventory["allocations"]}) == 2
    assert len(slurm_rows(statuses)) == 2 and not errors


def test_verified_merge_in_attention_one_round_trip_one_source(tmp_path):
    """Verified merge, attention: identical resolution, one round trip and one source."""
    cfg = config(tmp_path, brc_aliases())
    statuses, errors, inventory, hosts = collect(
        cfg, {"brc": reply(row(42473000, "LSMS_Library"), records={})},
        resolution=same_resolution(cfg, "savio-node", "savio-htc", "carleton-htc"))
    assert hosts == ["brc"] and not errors
    (source,) = inventory["sources"]
    assert source["verified"] and source["cluster"] == "brc" and source["discovery_account"] == "ligon"
    (job,) = slurm_rows(statuses)
    assert (job.key, job.job_id, job.scheduler) == ("LSMS_Library--carleton-htc", "42473000", source["source_id"])


def test_unverified_aliases_sharing_a_query_are_one_ambiguous_row_per_job(tmp_path):
    """Unverified stays apart, attention (M2): each job is one row under its
    winner across the whole query group, or the query's label without one;
    the shared source is ambiguous and never complete; no per-alias copies."""
    cfg = config(tmp_path, brc_aliases())
    rows = row(42473000, "LSMS_Library") + row(42473001, "Thesis", "other-gpu", node="n0003")
    statuses, errors, inventory, hosts = collect(
        cfg, {"brc": reply(rows, cluster=None, records={})},
        resolution=same_resolution(cfg, "savio-node", "savio-htc", "carleton-htc"))
    assert hosts == ["brc"] and not errors
    (source,) = inventory["sources"]
    assert (source["identity"], source["verified"], source["discovery_account"]) == ("ambiguous", False, None)
    assert source["targets"] == ["savio-node", "savio-htc", "carleton-htc"]
    (coverage,) = inventory["coverage"]
    assert (coverage["state"], coverage["reason"]) == ("partial", "IDENTITY_AMBIGUOUS")
    assert inventory["scheduler_coverage"] == {source["source_id"]: "partial"}
    assert [(a["job_id"], a["targets"]) for a in inventory["allocations"]] == [
        ("42473000", ["carleton-htc"]), ("42473001", ["savio-node", "savio-htc", "carleton-htc"])]
    assert sorted((s.key, s.scheduler_identity) for s in slurm_rows(statuses)) == [
        ("LSMS_Library--carleton-htc", "ambiguous"), ("Thesis--brc", "ambiguous")]
    assert att.render_tmux(statuses, NOW) == "run 0 | untracked 2"
    pair = inv.checker_pair({"inventory": inventory, "sessions": [s.as_dict() for s in statuses]})
    assert [(r["kind"], r["job_id"]) for r in pair["attention"]["rows"]] == [("slurm", "42473000"), ("slurm", "42473001")]
    assert pair["sessions"]["scheduler_coverage"] == {source["source_id"]: "partial"}


# -- Two jobs, one mirror and target ---------------------------------------------

def test_two_jobs_one_mirror_target_bind_only_the_recorded_job(tmp_path):
    """Two jobs, one mirror and target: both appear once in each view; the
    record carrying one job's ID tracks only that job."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rows = row(42480001, "K-Aggregators", node="n0101.savio4") + row(42480002, "K-Aggregators", node="n0102.savio4")
    rec = record(CLOCK - 60, "n0102.savio4", job="42480002", event="Notification",
                 notification_type="permission_prompt", message="Claude needs your permission to use Bash")
    statuses, errors, inventory, _ = collect(cfg, {"brc": reply(rows, records={"K-Aggregators--carleton-htc": rec})})
    assert [a["job_id"] for a in inventory["allocations"]] == ["42480001", "42480002"]
    jobs = {s.job_id: s for s in slurm_rows(statuses)}
    assert sorted(jobs) == ["42480001", "42480002"] and len(slurm_rows(statuses)) == 2
    assert (jobs["42480002"].classification, jobs["42480002"].hook_binding) == ("tracked", "verified")
    assert (jobs["42480002"].state, jobs["42480002"].kind) == ("waiting", "permission")
    assert (jobs["42480001"].classification, jobs["42480001"].hook_binding) == ("probe_unknown", "unmatched")
    assert jobs["42480001"].state == "untracked" and "job 42480001" in jobs["42480001"].message
    assert {s.key for s in jobs.values()} == {"K-Aggregators--carleton-htc"}
    assert len(statuses) == 2 and not errors  # the record is the tracked row, not a third
    value = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport({"brc": reply(rows)})))
    assert [r["key"]["job_id"] for r in value["data"]["sessions"]] == ["42480001", "42480002"]


# -- Old-record binding ------------------------------------------------------------

START = CLOCK - 119018              # 42473000's start: remote clock minus 1-09:03:38


@pytest.mark.parametrize("case, rows, rec, binding", [
    ("one job on the host, record after start", row(42473000, "LSMS_Library"),
     record(1796341982, "n0074.savio4", "codex"), "inferred"),
    ("record at the start second", row(42473000, "LSMS_Library"), record(START, "n0074.savio4"), "inferred"),
    ("two jobs on the host", row(42473000, "LSMS_Library") + row(42473001, "LSMS_Library"),
     record(1796341982, "n0074.savio4"), "unmatched_hook"),
    # A second before the computed start: never inferred (strict), but live
    # within SKEW_TOLERANCE, so unresolved; a minute before: history.
    ("record a second older than the job", row(42473000, "LSMS_Library"), record(START - 1, "n0074.savio4"),
     "unmatched_hook"),
    ("record a minute older than the job", row(42473000, "LSMS_Library"), record(START - 60, "n0074.savio4"),
     "history"),
    ("host mismatch", row(42473000, "LSMS_Library"), record(1796341982, "n0099.savio4"), "unmatched_hook"),
    ("start unknown (no elapsed)", row(42473000, "LSMS_Library", elapsed=None),
     record(1796341982, "n0074.savio4"), "unmatched_hook"),
    # Pending is not running, so never bound, and never keeps a record live (R1).
    ("its job is pending", row(42473000, "LSMS_Library", state="PENDING", node=""),
     record(1796341982, "n0074.savio4"), "history"),
])
def test_record_without_job_id_binds_only_by_host_and_start(tmp_path, case, rows, rec, binding):
    """Old-record binding: inferred only for exactly one running job of its
    mirror and target on its host, at or after that job's start."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    statuses, _, _, _ = collect(cfg, {"brc": reply(rows, records={"LSMS_Library--carleton-htc": rec})})
    tracked = [s for s in slurm_rows(statuses) if s.classification == "tracked"]
    if binding == "inferred":
        (row_,) = tracked
        assert (row_.hook_binding, row_.job_id, row_.event) == (binding, "42473000", "Stop")
    else:
        assert tracked == [] and all(s.classification == "probe_unknown" for s in slurm_rows(statuses))
        (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
        # A running job of its mirror and target keeps it unresolved, not history.
        assert (hook.row_kind, hook.hook_binding) == (binding, "unmatched")


def test_record_job_id_binds_its_own_job_not_one_on_its_host(tmp_path):
    """Old-record binding: a record carrying a job ID never falls back to the host rule."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rec = record(1796341982, "n0074.savio4", job="42000000")
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"),
                                                   records={"LSMS_Library--carleton-htc": rec})})
    (job,) = slurm_rows(statuses)
    assert job.classification == "probe_unknown"
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    # Its job is gone, but a job of its mirror runs: unresolved, not history (M4).
    assert (hook.row_kind, hook.job_id, hook.state) == ("unmatched_hook", "42000000", "idle")


# -- Coverage is never absence ---------------------------------------------------

@pytest.mark.parametrize("answer, state", [
    ((255, "ssh: Connection closed by remote host"), "unavailable"),
    ((124, "timed out after 30s (wedged tunnel?)"), "timeout"),
    (RuntimeError("no route"), "unavailable"),
    (reply("", rc=1, records={}), "unavailable"),
    ("\x1eLSMS_Library--carleton-htc.rec\n", "unavailable"),      # squeue never answered
])
def test_failed_scheduler_query_is_unknown_coverage_not_empty(tmp_path, answer, state):
    """Coverage is never absence: a failed query gives unknown coverage,
    never an empty or ended answer."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    statuses, errors, inventory, _ = collect(cfg, {"brc": answer})
    (coverage,) = inventory["coverage"]
    assert coverage["state"] == state and coverage["count"] is None
    assert list(inventory["scheduler_coverage"].values()) == ["unknown"]
    assert inventory["allocations"] == [] and slurm_rows(statuses) == []
    assert errors and all("not inspected" in e or "records not read" in e for e in errors)
    assert not any(s.row_kind == inv.HISTORY for s in statuses)


def test_failed_scheduler_query_in_sessions_is_unavailable_not_absent(tmp_path):
    """Coverage is never absence: list_sessions keeps the record's job unknown."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc", user="ligon")})
    from tests.test_observations import record as session_record
    session_record(cfg, "LSMS_Library--carleton-htc", slurm_job_id=42473000)
    for failure in (ObservationFailure("TIMEOUT"), ObservationFailure("PROBE_FAILED"), reply(rc=1)):
        value = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport({"brc": failure})))
        scheduler = next(c for c in value["coverage"] if c["scope"] == "scheduler")
        assert scheduler["state"] in ("timeout", "unavailable") and scheduler["count"] is None
        assert value["status"] != "complete" and value["data"]["sessions"] == []
        assert value["data"]["records"][0]["state"] == "unknown"


@pytest.mark.parametrize("pane, classification, probe", [
    ("not_probed", "probe_unknown", "not_probed"), ("unknown", "probe_unknown", "unknown"),
    ("service_marker", "probe_unknown", "unknown"), ("recognized_agent_command", "untracked", "verified_present"),
    ("shell_command", "agent_absent", "verified_absent"),
])
def test_only_a_completed_probe_finding_no_agent_is_agent_absent(pane, classification, probe):
    """Coverage is never absence: a failed or skipped probe never gives agent_absent."""
    assert inv.classify(None, pane) == (classification, probe)
    assert inv.classify("verified", pane)[0] == inv.classify("inferred", pane)[0] == "tracked"


@pytest.mark.parametrize("fast, panes, expected", [
    (True, None, ("probe_unknown", "not_probed")),                       # probe skipped
    (False, ObservationFailure("TIMEOUT"), ("probe_unknown", "unknown")),  # probe failed
    (False, "42473000\tother\tterminal\n", ("probe_unknown", "unknown")),  # unrecognised command
    (False, "42473000\tbash\tterminal\n", ("agent_absent", "verified_absent")),
    (False, "42473000\tclaude\tterminal\n", ("untracked", "verified_present")),
])
def test_attention_rows_from_a_probed_capture(tmp_path, monkeypatch, fast, panes, expected):
    """Coverage is never absence: rows of a capture list_sessions probed
    classify from the probe it completed, and only from that."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc", user="ligon")})
    taken = []
    real_take = inv.take
    monkeypatch.setattr(inv, "take", lambda *a, **k: taken.append(real_take(*a, **k)) or taken[-1])
    fake = Transport({"brc": reply(row(42473000, "LSMS_Library")), "panes": panes or ""})
    checked(list_sessions(cfg, Budget(3), fast=fast, login_nodes=False, transport=fake))
    (job,) = inv.attention_rows(taken[0], [])
    assert (job.classification, job.pane_probe) == expected


# -- Stale hooks ------------------------------------------------------------------------

CEREAL = record(1795459200, "n0225.savio4")   # Nov 23, from a job long ended (the audit's case)


def test_stale_cereal_demand_record_is_history_under_complete_coverage(tmp_path):
    """Stale hooks: with no live job of its mirror and target under complete
    coverage, the record is history, shown ended and never waiting."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    for rec in (CEREAL, record(1795459200, "n0225.savio4", job="41186399", event="Notification",
                               notification_type="permission_prompt", message="old")):
        statuses, errors, inventory, _ = collect(
            cfg, {"brc": reply(row(42473000, "LSMS_Library"), records={"CerealDemand--carleton-htc": rec})})
        (hook,) = [s for s in statuses if s.key == "CerealDemand--carleton-htc"]
        assert (hook.row_kind, hook.state, hook.hook_binding) == ("history", "ended", "unmatched")
        assert att.due_notifications(statuses, set(), NOW) == [] and not errors
        assert list(inventory["scheduler_coverage"].values()) == ["complete"]


@pytest.mark.parametrize("answer", [
    reply(row(42473000, "LSMS_Library"), rc=1, records={"CerealDemand--carleton-htc": CEREAL}),
    reply("garbage\n" + row(42473000, "LSMS_Library"), records={"CerealDemand--carleton-htc": CEREAL}),
])
def test_stale_record_is_unknown_under_incomplete_coverage(tmp_path, answer):
    """Stale hooks (amended): under incomplete coverage the same record is
    unresolved, keeping its recorded state, never history."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    statuses, errors, inventory, _ = collect(cfg, {"brc": answer})
    (hook,) = [s for s in statuses if s.key == "CerealDemand--carleton-htc"]
    assert (hook.row_kind, hook.state, hook.hook_binding) == ("unmatched_hook", "idle", "unmatched")
    assert list(inventory["scheduler_coverage"].values()) in (["unknown"], ["partial"]) and errors


@pytest.mark.parametrize("running, kind", [
    (row(42473000, "LSMS_Library"), "unmatched_hook"),                          # its mirror still runs
    (row(42473000, "LSMS_Library", state="SUSPENDED"), "unmatched_hook"),      # in any state
    (row(42480001, "K-Aggregators", node="n0101.savio4"), "history"),          # nothing of its mirror
])
def test_record_of_an_ended_job_is_history_only_when_no_job_of_its_mirror_remains(tmp_path, running, kind):
    """Stale hooks (M4): a record whose job is gone is history only when no
    job of its mirror is in the source at all, under any target or state."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rec = record(CLOCK - 30, "n0074.savio4", job="41186399")
    statuses, _, _, _ = collect(cfg, {"brc": reply(running, records={"LSMS_Library--carleton-htc": rec})})
    (hook,) = [s for s in statuses if s.key == "LSMS_Library--carleton-htc" and s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.job_id) == (kind, "41186399")
    assert all(s.classification == "probe_unknown" for s in slurm_rows(statuses))


# -- Every running allocation accounted for ---------------------------------------

def test_every_running_allocation_appears_once_and_local_rows_are_local(tmp_path, monkeypatch):
    """Every running allocation accounted for: each RUNNING job once among
    the cluster rows, with a classification; local rows labeled local."""
    local = tmp_path / "local"
    local.mkdir()
    (local / "SuCoder--local.rec").write_text(record(CLOCK, "vantage", event="Notification",
                                                     notification_type="idle_prompt", message="waiting"))
    monkeypatch.setenv(att.DIR_ENV, str(local))
    monkeypatch.setattr(att, "scan_local_launches", lambda **kw: [(str(tmp_path / "mirrors/Bare"), "claude", None)])
    cfg = config(tmp_path, {**brc_aliases(), "other-gpu": target("other-gpu", "other.example"),
                            "mendel": target("mendel", "mendel.example")})
    rows = (row(42473000, "LSMS_Library") + row(42492914, "LSMS_Library", state="PENDING", node="", elapsed="0:00")
            + row(42480001, "K-Aggregators", node="n0101.savio4") + row(42480002, "K-Aggregators", node="n0102.savio4")
            + row(42490000, "PriceRisk", "savio-htc", node="n0201.savio3") + row(42490001, "Unconfigured", "savio-node"))
    statuses, errors, inventory, _ = collect(cfg, {
        "brc": reply(rows, records={"LSMS_Library--carleton-htc": record(1796341982, "n0074.savio4", "codex")}),
        "other.example": reply(row(42473000, "Thesis", "other-gpu", node="n0003"), cluster="other", records={}),
    }, resolution=same_resolution(cfg, "savio-node", "savio-htc", "carleton-htc"))
    running = {(a["scheduler"], a["job_id"]) for a in inventory["allocations"] if a["state"] == "RUNNING"}
    seen = [(s.scheduler, s.job_id) for s in slurm_rows(statuses)]
    assert sorted(seen) == sorted(running) and len(seen) == len(set(seen)) == 6
    assert all(s.classification in ("tracked", "probe_unknown") for s in slurm_rows(statuses))
    assert {s.key: s.row_kind for s in statuses if s.row_kind == inv.LOCAL} == {
        "SuCoder--local": "local", "Bare--local": "local"}
    assert all(s.row_kind for s in statuses)
    assert inventory["scheduler_coverage"][next(s["source_id"] for s in inventory["sources"]
                                                if s["targets"] == ["mendel"])] == "unknown"
    assert errors == ["mendel.example: not inspected (exit 255: ssh: connect to host mendel.example port 22: "
                      "Connection timed out)"]


# -- v1 compatibility -------------------------------------------------------------

def test_v1_client_relaying_through_new_code(tmp_path, capsys):
    """v1 compatibility: a merged response is still valid 1.0 under the closed
    schema, the relay's capability answer is unchanged, and any other version
    is refused, never misread."""
    cfg = config(tmp_path, brc_aliases())
    cfg.session_relay = SessionRelayConfig(user="human", command=["/approved/sucoder"])
    value = list_sessions(cfg, Budget(3), fast=True, transport=Transport({"brc": reply(row(42473000, "LSMS_Library"))}),
                          resolver=lambda remote, host: "host brc\n")
    checked(value)
    cli.relay_capabilities(json_output=True)     # the answer `relay capabilities --json` prints
    answer = capsys.readouterr().out
    assert json.loads(answer) == {"schema_version": "1.0", "operations": ["list_sessions"]}

    def runner_for(capabilities, response):
        def runner(argv, budget, **kwargs):
            if "-l" in argv:
                return Capture(0, "")
            if "capabilities" in argv:
                return Capture(0, capabilities)
            return Capture(3 if response.get("status") != "complete" else 0, json.dumps(response))
        return runner
    relayed = relay_sessions(cfg, {}, Budget(5), runner_for(answer, value))
    assert relayed["schema_version"] == "1.0" and len(relayed["data"]["sessions"]) == 1
    for capabilities, code in ((json.dumps({"schema_version": "1.1", "operations": ["list_sessions"]}),
                                "SCHEMA_UNSUPPORTED"),
                               (json.dumps({"schema_version": "1.0", "operations": ["list_sessions", "inventory"]}),
                                "RELAY_UNSUPPORTED")):
        with pytest.raises(ObservationFailure, match=code):
            relay_sessions(cfg, {}, Budget(5), runner_for(capabilities, value))
    with pytest.raises(ObservationFailure, match="SCHEMA_UNSUPPORTED|INVALID_RESPONSE"):
        relay_sessions(cfg, {}, Budget(5), runner_for(answer, dict(value, schema_version="1.1")))


# -- One capture, two views ----------------------------------------------------------

def test_attention_json_carries_both_views_of_one_capture(tmp_path, monkeypatch):
    """One capture, two views: the one-command output (attention --json)
    carries the inventory and rows sharing its capture ID, catalog and
    coverage, and the watcher's cache carries the same."""
    path = tmp_path / "config.yaml"
    path.write_text(f"human_user: ligon\nagent_user: coder\nmirror_root: {tmp_path}\n"
                    "mirrors:\n  LSMS_Library:\n    canonical_repo: /canonical\n"
                    "targets:\n  carleton-htc:\n    gateway: brc\n    transfer_host: brc\n"
                    "    slurm: {partition: savio4_htc, account: co_carleton, qos: carleton_htc4_normal}\n")
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    cache = tmp_path / "attention.json"
    answer = reply(row(42473000, "LSMS_Library"),
                   records={"LSMS_Library--carleton-htc": record(1796341982, "n0074.savio4", "codex")})
    with mock.patch.object(cli, "_control_for_host", lambda remote, host, debug: remote), \
            mock.patch.object(cli, "_capture_over_tunnel",
                              lambda *a, **k: subprocess.CompletedProcess([], 0, stdout=answer, stderr="")):
        result = CliRunner().invoke(cli.app, ["--config", str(path), "attention", "--json", "--cache", str(cache)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["version"] == 1 and json.loads(cache.read_text())["inventory"] == payload["inventory"]
    pair = inv.checker_pair(payload)
    assert pair["sessions"]["capture_id"] == pair["attention"]["capture_id"] == payload["inventory"]["capture_id"]
    assert pair["sessions"]["scheduler_coverage"] == pair["attention"]["scheduler_coverage"]
    catalog = {s["source_id"] for s in payload["inventory"]["sources"]}
    assert {r["scheduler"] for r in pair["attention"]["rows"] if r["scheduler"]} <= catalog
    assert {j["scheduler"] for j in pair["sessions"]["jobs"]} <= catalog == set(pair["sessions"]["scheduler_coverage"])
    (job,) = [r for r in pair["attention"]["rows"] if r["kind"] == "slurm"]
    assert (job["job_id"], job["classification"], job["hook_binding"]) == ("42473000", "tracked", "inferred")


def test_sessions_json_and_attention_share_the_catalog_for_the_same_answers(tmp_path):
    """One capture, two views: sessions --json is built from the same capture
    machinery, so the same answers give the same source IDs and allocations."""
    cfg = config(tmp_path, {**brc_aliases(carleton_htc="hpc.brc"), "other-gpu": target("other-gpu", "other.example")})
    answers = {"brc": reply(row(42473000, "LSMS_Library"), records={}),
               "hpc.brc": reply(row(42473000, "LSMS_Library"), records={}),
               "other.example": reply(row(42473000, "Thesis", "other-gpu", node="n0003"), cluster="other", records={})}
    with mock.patch.object(observations, "identity", lambda: dict(
            host="vantage", account="ligon", configuration_authority="ligon@vantage", discovery_account=None)):
        _, _, inventory, _ = collect(cfg, answers, resolution=same_resolution(cfg, "savio-node", "savio-htc"))
        value = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport(answers),
                                      resolver=lambda remote, host: "host " + host + "\n"))
    sessions = {(r["key"]["source_id"], r["key"]["job_id"]) for r in value["data"]["sessions"]}
    assert sessions == {(a["scheduler"], a["job_id"]) for a in inventory["allocations"]}
    assert ([(s["source_id"], s["targets"], s["discovery_account"]) for s in value["sources"] if s["kind"] == "scheduler"]
            == [(s["source_id"], s["targets"], s["discovery_account"]) for s in inventory["sources"]])
    assert len(sessions) == 2 and len(inventory["sources"]) == 2


# -- the cache -------------------------------------------------------------------------

def test_old_caches_still_load_and_new_rows_round_trip():
    old = {"version": 1, "collected_at": 1, "errors": [], "sessions": [
        {"key": "A--t", "mirror": "A", "target": "t", "state": "waiting", "kind": "permission", "source": "hpc"}]}
    (status,) = att.statuses_from_cache(old)
    assert (status.kind, status.row_kind, status.scheduler) == ("permission", None, None)
    new = att.Status(key="A--t", mirror="A", target="t", state="untracked", row_kind="slurm", scheduler="s",
                     job_id="1", classification="probe_unknown", hook_binding="unmatched", pane_probe="not_probed")
    payload = json.loads(json.dumps(att.cache_payload([new], errors=[], now=1, inventory={"capture_id": "c"})))
    assert payload["version"] == 1 and payload["inventory"] == {"capture_id": "c"}
    assert att.statuses_from_cache(payload) == [new]
    with pytest.raises(ValueError, match="no inventory"):
        inv.checker_pair(old)



# -- red-team round 1 (PR 174) ------------------------------------------------------

def test_lone_unverified_target_lists_as_before(tmp_path):
    """M1: one unknown-account target, identity not reported, is complete and
    exit 0 as before the inventory: no ambiguity across targets it has not."""
    from sucoder.observation_cli import exit_code
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    for answer in (row(42473000, "LSMS_Library", elapsed=None), reply(row(42473000, "LSMS_Library"), cluster=None)):
        value = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport({"brc": answer})))
        assert (value["status"], exit_code(value), value["errors"]) == ("complete", 0, [])
        assert [r["targets"] for r in value["data"]["sessions"]] == [["carleton-htc"]]
    statuses, errors, inventory, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"), cluster=None, records={})})
    assert [s["identity"] for s in inventory["sources"]] == ["unverified"]
    assert list(inventory["scheduler_coverage"].values()) == ["complete"] and not errors


def _shared_home(tmp_path, event, *, login_at=None, at=None):
    """The README's savio topology: a login-node target sharing $HOME with
    Slurm targets.  Returns (statuses, now)."""
    import time as _time
    now = _time.time()
    at = int(now) if at is None else at
    targets = {"savio": RemoteConfig(gateway="brc"), **brc_aliases()}
    cfg = config(tmp_path, targets, mirrors=("Proj", "Thesis"))
    records = {"Proj--savio": record(at - 30, "ln002", event=event),
               "Thesis--savio-node": record(at - 60, "n0074.savio4")}
    job = row(4247, "Thesis", "savio-node", elapsed="0:10:00")
    login = {**records, **({"Proj--savio": record(login_at, "ln002", event=event)} if login_at else {})}
    listing = "".join(f"\x1e{k}.rec\n{v}\n" for k, v in login.items())
    statuses, errors, inventory, hosts = collect(cfg, {
        "brc": reply(job, clock=at, records=records),
        "brc#login": listing + "\x1fsucoder-live\nsucoder-Proj\n\n\x1fsucoder-live-rc 0\n",
    }, resolution=same_resolution(cfg, "savio-node", "savio-htc", "carleton-htc"))
    assert sorted(hosts) == ["brc", "brc#login"] and not errors
    return statuses, now


@pytest.mark.parametrize("event, line, state", [
    ("Stop", "run 0 | idle 2", "idle"),
    ("Notification", "WAIT Proj(30s) | run 0 | idle 1", "waiting"),
    ("SessionEnd", "run 0 | idle 1 | untracked 1", "untracked"),
])
def test_login_target_sharing_home_keeps_its_rows_on_the_login_path(tmp_path, event, line, state):
    """M3: a login-node target's record read by the capture stays on the login
    path: one login_node row, and the tmux line as before the inventory."""
    statuses, now = _shared_home(tmp_path, event)
    assert att.render_tmux(statuses, now) == line
    proj = [s for s in statuses if s.key == "Proj--savio"]
    assert [(s.row_kind, s.state) for s in proj] == [("login_node", state)]
    (thesis,) = slurm_rows(statuses)
    assert (thesis.key, thesis.hook_binding) == ("Thesis--savio-node", "inferred")


def test_a_login_copy_never_displaces_a_record_the_capture_bound(tmp_path):
    """M3, the race: the login path's newer copy of a scheduler target's
    record never replaces the capture's bound one."""
    targets = {"savio": RemoteConfig(gateway="brc"), "carleton-htc": target("carleton-htc")}
    cfg = config(tmp_path, targets)
    old = record(CLOCK - 30, "n0074.savio4", job="42473000", event="UserPromptSubmit")
    new = record(CLOCK + 2, "n0074.savio4", job="42473000", event="Notification",
                 notification_type="permission_prompt", message="perm")
    statuses, _, _, _ = collect(cfg, {
        "brc": reply(row(42473000, "LSMS_Library"), records={"LSMS_Library--carleton-htc": old}),
        "brc#login": f"\x1eLSMS_Library--carleton-htc.rec\n{new}\n\x1fsucoder-live\n\n\x1fsucoder-live-rc 0\n"})
    rows = [s for s in statuses if s.key == "LSMS_Library--carleton-htc"]
    assert [(s.row_kind, s.state, s.hook_binding) for s in rows] == [("slurm", "working", "verified")]


def test_login_node_records_in_a_cluster_listing_are_never_history(tmp_path):
    """M14m: complete coverage with no job of its mirror makes a login-node
    record neither a cluster row nor history; nor a record of a scheduler
    target whose own query failed."""
    targets = {"carleton-htc": target("carleton-htc"), "savio-node": target("savio-node", "down.example")}
    cfg = config(tmp_path, targets, mirrors=("LSMS_Library", "Notes", "Thesis"))
    records = {"Notes--savio": record(CLOCK - 30, "ln002"),                    # no such target configured
               "Thesis--savio-node": record(CLOCK - 30, "n0001.savio3")}       # its own query fails
    statuses, _, inventory, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"), records=records)})
    rows = {s.key: s for s in statuses}
    assert (rows["Notes--savio"].row_kind, rows["Notes--savio"].state) == ("login_node", "idle")
    assert (rows["Thesis--savio-node"].row_kind, rows["Thesis--savio-node"].state) == ("unmatched_hook", "idle")
    assert not [s for s in statuses if s.row_kind == inv.HISTORY]


def test_more_specific_sibling_does_not_turn_a_live_record_into_history(tmp_path):
    """M4 (rt-binding finding 2): a job filed under a more specific sibling
    keeps its mirror's record unresolved, still waiting, never history."""
    targets = {"savio-a": RemoteConfig(gateway="brc", slurm=SlurmConfig(partition="savio3", account="fc_ligon")),
               "savio-b": RemoteConfig(gateway="brc", slurm=SlurmConfig(partition="savio3", account="fc_ligon",
                                                                         qos="savio_normal"))}
    cfg = config(tmp_path, targets, mirrors=("PriceRisk",))
    job = "42490000|sucoder-PriceRisk|savio3|fc_ligon|savio_normal|RUNNING|1:00:00|n0201.savio3|4:00:00\n"
    rec = record(CLOCK - 30, "n0201.savio3", event="Notification", notification_type="permission_prompt",
                 message="Claude needs your permission to use Bash")
    statuses, _, _, _ = collect(cfg, {"brc": reply(job, records={"PriceRisk--savio-a": rec})})
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state) == ("unmatched_hook", "waiting")
    assert [s.key for s in att.due_notifications(statuses, set(), NOW)] == ["PriceRisk--savio-a"]


@pytest.mark.parametrize("key", ["LSMS_Library--carleton-htc", "Thesis--carleton-htc"])
def test_a_record_naming_a_pending_job_is_history_and_never_verified(tmp_path, key):
    """M11m and R1 (superseding round 1's M6m): a record carrying a pending
    job's ID never binds, and a pending job never keeps a record live, so
    under complete coverage it is history."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rec = record(CLOCK - 30, "n0074.savio4", job="42492914", event="Notification",
                 notification_type="permission_prompt", message="perm")
    statuses, _, inventory, _ = collect(cfg, {"brc": reply(
        row(42492914, "LSMS_Library", state="PENDING", node="", elapsed="0:00"), records={key: rec})})
    (hook,) = statuses
    assert (hook.row_kind, hook.hook_binding, hook.job_id, hook.state) == ("history", "unmatched", "42492914",
                                                                            "ended")
    assert inventory["allocations"][0]["start_epoch"] is None        # a pending job has no start


def test_a_bound_ended_record_is_tracked_and_shows_untracked(tmp_path):
    """M10m: a record bound to a running job whose agent ended is classified
    tracked and displayed untracked, as docs/attention.org says."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rec = record(CLOCK - 3600, "n0074.savio4", harness="codex", job="42473000", event="SessionEnd")
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"),
                                                   records={"LSMS_Library--carleton-htc": rec})})
    (job,) = statuses
    assert (job.row_kind, job.classification, job.hook_binding, job.state) == ("slurm", "tracked", "verified",
                                                                                "untracked")
    assert job.message.startswith("agent session ended; job 42473000")


@pytest.mark.parametrize("answer, state, due", [
    # Complete coverage, older than every job that could be its: history, never promoted.
    (reply(row(42490000, "PriceRisk", "savio-htc", node="n0201.savio3"),
           records={"PriceRisk--savio-htc": record(CLOCK - 86400 * 20, "n0200.savio3", "codex")}), "ended", []),
    (reply(row(42490000, "PriceRisk", "savio-htc", node="n0201.savio3"),
           records={"PriceRisk--savio-htc": record(CLOCK - 30, "n0200.savio3", event="Notification",
                                                   notification_type="permission_prompt", message="m")}),
     "waiting", ["PriceRisk--savio-htc"]),
    # Incomplete coverage: its recorded state, never promoted (amended charter).
    (reply("", rc=1, records={"PriceRisk--savio-htc": record(CLOCK - 600, "n0200.savio3", "codex")}),
     "idle", []),
    (reply("", rc=1, records={"PriceRisk--savio-htc": record(CLOCK - 30, "n0200.savio3", event="Notification",
                                                             notification_type="permission_prompt", message="m")}),
     "waiting", ["PriceRisk--savio-htc"]),
])
def test_unresolved_records_are_never_promoted_and_unknown_never_notifies(tmp_path, answer, state, due):
    """M5 and R4: an unmatched Codex Stop weeks old stays idle and never
    notifies; a genuine waiting record still waits and notifies, under
    complete or incomplete coverage; incomplete coverage never promotes."""
    cfg = config(tmp_path, {"savio-htc": target("savio-htc")})
    statuses, _, _, _ = collect(cfg, {"brc": answer})
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state) == ("history" if state == "ended" else "unmatched_hook", state)
    assert [s.key for s in att.due_notifications(statuses, set(), NOW)] == due


def test_a_failed_query_leaves_a_merged_source_partial(tmp_path):
    """M6(a), rt-identity C: two gateways report one user and cluster name;
    one squeue fails, so the merged source is partial, and the failed side's
    record is unknown, not history."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc", "a.example"),
                            "other-gpu": target("other-gpu", "b.example")})
    rec = record(CLOCK - 60, "n0003", job="777", event="Notification", notification_type="permission_prompt",
                 message="needs permission")
    answers = {"a.example": reply(row(100, "LSMS_Library"), cluster="cluster", records={}),
               "b.example": reply("", cluster="cluster", rc=1, records={"Thesis--other-gpu": rec})}
    statuses, errors, inventory, _ = collect(cfg, answers)
    (source,) = inventory["sources"]
    assert inventory["scheduler_coverage"] == {source["source_id"]: "partial"}
    (hook,) = [s for s in statuses if s.key == "Thesis--other-gpu"]
    assert (hook.row_kind, hook.state) == ("unmatched_hook", "waiting")
    value = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport(answers)))
    (scheduler,) = [c for c in value["coverage"] if c["scope"] == "scheduler"]
    assert scheduler["state"] == "partial" and value["status"] == "partial"
    assert [r["key"]["job_id"] for r in value["data"]["sessions"]] == ["100"]


@pytest.mark.parametrize("controllers, sources", [(("ctl-a", "ctl-b"), 2), (("ctl-a", "ctl-a"), 1), (("", ""), 1)])
def test_slurmctld_hosts_keep_two_clusters_of_one_name_apart(tmp_path, controllers, sources):
    """M6(b): one ClusterName and login on two sites merge only when their
    SlurmctldHost lists agree (or neither reports one)."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc", "a.example"),
                            "other-gpu": target("other-gpu", "b.example")})
    answers = {"a.example": reply(row(100, "LSMS_Library"), cluster="cluster", controllers=controllers[0]),
               "b.example": reply(row(100, "Thesis", "other-gpu", node="n0003"), cluster="cluster",
                                  controllers=controllers[1])}
    value = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport(answers)))
    assert len([s for s in value["sources"] if s["kind"] == "scheduler"]) == sources
    assert len(value["data"]["sessions"]) == sources       # one job 100, or one per cluster


def test_a_hung_scontrol_costs_the_identity_not_the_round_trip(tmp_path, monkeypatch):
    """M6(c): a controller that does not answer gives identity unavailable,
    within the budget, never a timed-out round trip."""
    import time as _time
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"squeue": f"printf '%s' '{row(42473000, 'LSMS_Library')}'",
                       "scontrol": "sleep 10; echo 'ClusterName = brc'", "id": "echo ligon"}.items():
        (bin_dir / name).write_text("#!/bin/sh\n" + body + "\n")
        (bin_dir / name).chmod(0o755)

    def runner(argv, budget, **kwargs):
        if argv[:2] == ["ssh", "-G"]:
            return Capture(0, "host brc\n")
        done = subprocess.run(["sh", "-c", argv[-1]], capture_output=True, text=True, timeout=30,
                              env={"PATH": f"{bin_dir}:/usr/bin:/bin"})
        return Capture(done.returncode, done.stdout)
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc", user="ligon")})
    started = _time.monotonic()
    value = checked(list_sessions(cfg, Budget(6), fast=True, login_nodes=False,
                                  transport=observations.Transport(Budget(6), runner)))
    assert _time.monotonic() - started < 4
    (scheduler,) = [c for c in value["coverage"] if c["scope"] == "scheduler"]
    assert (scheduler["state"], value["status"], len(value["data"]["sessions"])) == ("complete", "complete", 1)
    monkeypatch.setattr(inv, "IDENTITY_TIMEOUT", 1)
    out = subprocess.run(["sh", "-c", inv.capture_script(records=True)], capture_output=True, text=True,
                         env={"PATH": f"{bin_dir}:/usr/bin:/bin", att.DIR_ENV: str(tmp_path / "none")}, timeout=8)
    parsed = inv.split_reply(out.stdout)
    assert (out.returncode, parsed.rc, parsed.identity, parsed.records) == (0, 0, None, "")


def test_a_job_id_record_binds_in_its_reading_source_when_its_alias_query_failed(tmp_path):
    """M7, rt-identity F: carleton-htc's gateway is down, but brc reads the
    shared $HOME and its verified answer holds the record's job."""
    cfg = config(tmp_path, brc_aliases(carleton_htc="hpc"))
    rec = record(CLOCK - 60, "n0074.savio4", job="42473000", event="Notification",
                 notification_type="permission_prompt", message="needs permission")
    statuses, errors, inventory, _ = collect(cfg, {
        "brc": reply(row(42473000, "LSMS_Library"), records={"LSMS_Library--carleton-htc": rec}),
        "hpc": (255, "ssh: connect to host hpc port 22: Connection timed out")},
        resolution=same_resolution(cfg, "savio-node", "savio-htc"))
    (job,) = slurm_rows(statuses)
    assert (job.hook_binding, job.classification, job.state, job.key) == (
        "verified", "tracked", "waiting", "LSMS_Library--carleton-htc")


def test_a_narrowed_request_does_not_claim_a_job_an_unqueried_target_fits_better(tmp_path):
    """S1, rt-identity D: -T savio-node does not present a job carleton-htc
    claims more specifically as uniquely savio-node's."""
    targets = {"savio-node": RemoteConfig(gateway="brc", slurm=SlurmConfig(partition="savio4_htc", account=None)),
               "carleton-htc": target("carleton-htc", "hpc")}
    cfg = config(tmp_path, targets)
    replies = {g: reply(row(42473000, "LSMS_Library")) for g in ("brc", "hpc")}
    full = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport(replies)))
    assert [r["targets"] for r in full["data"]["sessions"]] == [["carleton-htc"]]
    narrow = checked(list_sessions(cfg, Budget(3), fast=True, target="savio-node", transport=Transport(replies)))
    assert [r["targets"] for r in narrow["data"]["sessions"]] == [["savio-node", "carleton-htc"]]
    assert any(e["code"] == "IDENTITY_AMBIGUOUS" for e in narrow["errors"]) and narrow["status"] == "partial"


def test_the_inventory_carries_codes_never_raw_text(tmp_path):
    """S4: coverage reasons are fixed codes; no stderr, exception text or
    unparsed squeue row reaches the inventory (contract :71)."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc"), "other-gpu": target("other-gpu", "b.example"),
                            "savio-htc": target("savio-htc", "c.example")})
    garbled = row(42473000, "LSMS_Library") + "77|sucoder-X|p|a|q|running<script>|1:00|n|1:00\nsecret|row\n"
    _, errors, inventory, _ = collect(cfg, {
        "brc": reply(garbled, records={}), "b.example": (255, "ssh: secret-stderr-text"),
        "c.example": RuntimeError("secret-exception-text")})
    text = json.dumps(inventory)
    assert not any(word in text for word in ("secret", "<script>", "running"))
    assert {c["reason"] for c in inventory["coverage"]} <= {None, "PROBE_FAILED", "TIMEOUT", "ROUTE_UNAVAILABLE",
                                                            "IDENTITY_AMBIGUOUS"}
    assert any("secret-stderr-text" in e for e in errors)   # the human lines keep their detail


def test_a_leading_zero_job_id_still_binds(tmp_path):
    """Nit: job IDs compare numerically."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rec = record(CLOCK - 30, "n0074.savio4", job="042473000", event="Notification",
                 notification_type="permission_prompt", message="perm")
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"),
                                                   records={"LSMS_Library--carleton-htc": rec})})
    (job,) = statuses
    assert (job.job_id, job.hook_binding, job.state) == ("42473000", "verified", "waiting")


def test_checker_pair_states_actionable_allocation_for_every_row(tmp_path):
    """S2: every non-slurm row says actionable_allocation false, explicitly."""
    payload, pair = render_fixture()
    assert all(r["actionable_allocation"] is (r["kind"] == "slurm") for r in pair["attention"]["rows"])
    assert {r["kind"] for r in pair["attention"]["rows"] if not r["actionable_allocation"]} == {
        "local", "login_node", "unmatched_hook", "history"}


# -- red-team round 2 (PR 174) ------------------------------------------------------

def test_i_v1_configured_accounts_sharing_a_query_list_as_before(tmp_path):
    """I-v1 (R3, X2b): configured-account targets that share a query keep
    their sources and status, complete with exit 0, as when apart."""
    from sucoder.observation_cli import exit_code
    first = target("savio-htc", user="ligon")
    first.slurm.partition, first.slurm.account, first.slurm.qos = "savio4_htc", None, None
    second = target("carleton-htc", user="ligon", HostName="brc.berkeley.edu")
    cfg = config(tmp_path, {"savio-htc": first, "carleton-htc": second})
    answer = reply(row(42473000, "LSMS_Library"), cluster=None)

    class Same(Transport):
        def run(self, remote, host, script):
            self.calls.append((host, script))
            return answer
    shared, apart = Same({}), Same({})
    value = checked(list_sessions(cfg, Budget(3), fast=True, transport=shared,
                                  resolver=lambda remote, host: "host brc\nuser ligon\n"))
    alone = checked(list_sessions(cfg, Budget(3), fast=True, transport=apart))
    assert (len(shared.calls), len(apart.calls)) == (1, 2)
    assert _v1(value) == _v1(alone) and (value["status"], exit_code(value)) == ("complete", 0)


@pytest.mark.parametrize("narrow, rows", [(None, [["a"], ["b"]]), ("b", [["b"]]), ("a", [["a"]])])
def test_i_v1_narrowing_unverified_equals_base(tmp_path, narrow, rows):
    """I-v1 (R3, regress narrow_cmp): with or without --target, unverified
    sources list exactly as base 3ae485d did (recorded: complete, exit 0)."""
    from sucoder.observation_cli import exit_code
    cfg = config(tmp_path, {"a": RemoteConfig(gateway="g", remote_user="u1", slurm=SlurmConfig(partition="p",
                                                                                                account="acct")),
                            "b": RemoteConfig(gateway="g", remote_user="u2", slurm=SlurmConfig(partition="p",
                                                                                                account=""))},
                 mirrors=("sample",))

    class ByUser(Transport):
        def run(self, remote, host, script):
            self.calls.append((host, remote.remote_user))
            return "42|sucoder-sample|p|acct|normal|RUNNING|1:00|node01\n"
    value = checked(list_sessions(cfg, Budget(5), fast=True, transport=ByUser({}), target=narrow))
    assert (value["status"], exit_code(value), value["errors"]) == ("complete", 0, [])
    assert [r["targets"] for r in value["data"]["sessions"]] == rows


def test_i_display_unverified_across_gateways_equals_base(tmp_path):
    """I-display (R2, X1c): one cluster through two gateways, no identity:
    the rows attention always showed (one per gateway, each under the target
    it matches); the ambiguity is in the inventory only."""
    targets = {"savio-node": RemoteConfig(gateway="brc", slurm=SlurmConfig(partition="savio4_htc", account=None)),
               "carleton-htc": target("carleton-htc", "hpc")}
    cfg = config(tmp_path, targets)
    statuses, errors, inventory, _ = collect(
        cfg, {g: reply(row(42473000, "LSMS_Library"), cluster=None, records={}) for g in ("brc", "hpc")})
    assert att.render_tmux(statuses, NOW) == "run 0 | untracked 2" and not errors
    assert sorted(s.key for s in statuses if s.shown) == ["LSMS_Library--carleton-htc", "LSMS_Library--savio-node"]
    assert [s["identity"] for s in inventory["sources"]] == ["unverified", "unverified"]
    assert [(c["state"], c["reason"]) for c in inventory["coverage"]] == [("partial", "IDENTITY_AMBIGUOUS")] * 2
    assert list(inventory["scheduler_coverage"].values()) == ["partial", "partial"]


def test_i_display_unresolved_aliases_match_among_the_gateways_targets(tmp_path):
    """I-display (R2, regress A): with ssh -G unresolved and no identity, each
    job is matched among all the gateway's targets, as before, never filed
    under a lone alias it does not fit."""
    cfg = config(tmp_path, brc_aliases())
    statuses, errors, inventory, hosts = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"), cluster=None,
                                                                    records={})})
    assert len(hosts) == 3 and not errors                     # no shared resolution: one query each
    assert [(s.key, s.scheduler_identity) for s in statuses] == [("LSMS_Library--carleton-htc", "ambiguous")]
    assert att.render_tmux(statuses, NOW) == "run 0 | untracked 1"
    (source,) = inventory["sources"]
    assert (source["identity"], inventory["scheduler_coverage"][source["source_id"]]) == ("ambiguous", "partial")


def test_a_lone_unknown_account_source_is_partial_when_others_are_configured(tmp_path):
    """R2: an unknown-account unverified source, with another scheduler source
    configured, is partial with IDENTITY_AMBIGUOUS in the inventory, so the
    checker lists it as incomplete; v1 is unchanged (complete)."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc"), "other-gpu": target("other-gpu", "o.example")})
    answers = {"brc": reply(row(42473000, "LSMS_Library"), cluster=None, records={}),
               "o.example": reply("", cluster="other", records={})}
    _, _, inventory, _ = collect(cfg, answers)
    coverage = {c["source_id"]: (c["state"], c["reason"]) for c in inventory["coverage"]}
    unverified = next(s["source_id"] for s in inventory["sources"] if s["identity"] == "unverified")
    assert coverage[unverified] == ("partial", "IDENTITY_AMBIGUOUS")
    value = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport(answers)))
    assert value["status"] == "complete"


@pytest.mark.parametrize("rows, kind", [
    (row(42492914, "LSMS_Library", state="PENDING", node="", elapsed="0:00"), "history"),   # queued only
    (row(42490000, "LSMS_Library", "savio-htc", node="n0201.savio3"), "history"),          # incompatible target
    (row(42473000, "LSMS_Library", elapsed="12-00:00:00"), "unmatched_hook"),             # one its target fits, older
])
def test_a_pending_or_incompatible_job_never_revives_a_stale_prompt(tmp_path, rows, kind):
    """R1: only a non-pending job of the record's mirror that its target could
    hold keeps a stale prompt live; a watcher whose baseline saw it as
    history is not notified when a pending job appears."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc"), "savio-htc": target("savio-htc")})
    stale = record(1795459200, "n0225.savio4", event="Notification", notification_type="permission_prompt",
                   message="Claude needs your permission")
    records = {"LSMS_Library--carleton-htc": stale}
    first, _, _, _ = collect(cfg, {"brc": reply("", records=records)},
                             resolution=same_resolution(cfg, "carleton-htc", "savio-htc"))
    notified = att.waiting_requests(first)
    statuses, _, _, _ = collect(cfg, {"brc": reply(rows, records=records)},
                                resolution=same_resolution(cfg, "carleton-htc", "savio-htc"))
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    assert hook.row_kind == kind
    assert att.due_notifications(statuses, notified, NOW) == ([] if kind == "history" else [hook])


def test_a_verified_job_that_fits_a_failed_sibling_keeps_its_candidates(tmp_path):
    """R3 (X3): a verified source's job that also fits a target whose query
    failed keeps the full candidate list and IDENTITY_AMBIGUOUS, in v1 and in
    attention; it is never uniquely the queried target's."""
    targets = {"savio-node": RemoteConfig(gateway="brc", slurm=SlurmConfig(partition="savio4_htc", account=None)),
               "carleton-htc": target("carleton-htc", "hpc")}
    cfg = config(tmp_path, targets)
    value = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport(
        {"brc": reply(row(42473000, "LSMS_Library")), "hpc": ObservationFailure("TIMEOUT")})))
    assert [r["targets"] for r in value["data"]["sessions"]] == [["savio-node", "carleton-htc"]]
    assert any(e["code"] == "IDENTITY_AMBIGUOUS" for e in value["errors"])
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"), records={}), "hpc": (255, "down")})
    assert [(s.key, s.target) for s in slurm_rows(statuses)] == [("LSMS_Library--brc", "brc")]


@pytest.mark.parametrize("answer", ["rc1", "badrow", "ambiguous"])
def test_incomplete_coverage_keeps_a_waiting_prompt_as_before(tmp_path, answer):
    """R4 (amended charter): under incomplete coverage an unresolved prompt
    keeps its state, shows WAIT and notifies, as before the inventory; it is
    neither tracked nor history (its host fits no job, so nothing binds it)."""
    live = record(CLOCK - 30, "n0099.savio4", event="Notification", notification_type="permission_prompt",
                  message="Claude needs your permission")
    records = {"LSMS_Library--carleton-htc": live}
    resolution = None
    if answer == "ambiguous":
        cfg = config(tmp_path, brc_aliases())
        text = reply(row(42473000, "LSMS_Library") + row(42473001, "LSMS_Library", node="n0075.savio4"),
                     cluster=None, records=records)
        resolution = same_resolution(cfg, "savio-node", "savio-htc", "carleton-htc")
    else:
        cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
        text = reply(row(42473000, "LSMS_Library"), rc=1 if answer == "rc1" else 0, records=records)
        if answer == "badrow":
            text = text.replace("\n\n\x1fsucoder-squeue-rc", "\nnot|a|row\n\n\x1fsucoder-squeue-rc")
    statuses, _, inventory, _ = collect(cfg, {"brc": text}, resolution=resolution)
    assert "complete" not in inventory["scheduler_coverage"].values()
    shown = [s for s in statuses if s.shown]
    assert [(s.key, s.state) for s in shown] == [("LSMS_Library--carleton-htc", "waiting")]
    assert att.render_tmux(statuses, CLOCK).startswith("WAIT LSMS_Library(30s) | run 0")
    assert [s.key for s in att.due_notifications(statuses, set(), NOW)] == ["LSMS_Library--carleton-htc"]
    assert not [s for s in statuses if s.row_kind in (inv.HISTORY,) or s.classification == "tracked"]


def test_a_scheduler_record_seen_only_by_the_login_path_is_unresolved(tmp_path):
    """R4 (capture timeout): a scheduler target's record that arrives only
    through the login path, the capture having failed, is unresolved
    (unmatched_hook, state kept), not a login-node row."""
    targets = {"savio": RemoteConfig(gateway="brc"), "carleton-htc": target("carleton-htc")}
    cfg = config(tmp_path, targets)
    rec = record(CLOCK - 30, "n0074.savio4", job="42473000", event="Notification",
                 notification_type="permission_prompt", message="perm")
    statuses, _, _, _ = collect(cfg, {
        "brc": (124, "timed out"),
        "brc#login": f"\x1eLSMS_Library--carleton-htc.rec\n{rec}\n\x1fsucoder-live\n\n\x1fsucoder-live-rc 0\n"})
    (row_,) = statuses
    assert (row_.row_kind, row_.state, row_.hook_binding) == ("unmatched_hook", "waiting", "unmatched")
    assert [s.key for s in att.due_notifications(statuses, set(), NOW)] == ["LSMS_Library--carleton-htc"]


@pytest.mark.parametrize("case, promoted", [
    ("sibling", True), ("two_jobs_one_node", True), ("start_unknown", True), ("older_than_job", None)])
def test_codex_idle_promotion_needs_a_job_that_could_be_its(tmp_path, case, promoted):
    """S1: an unbound Codex idle record under complete coverage becomes a
    waiting request only when it postdates the start of a non-pending job of
    its mirror that its target fits (start unknown allows it)."""
    if case == "sibling":
        targets = {"savio-a": RemoteConfig(gateway="brc", slurm=SlurmConfig(partition="savio3", account="fc_ligon")),
                   "savio-b": RemoteConfig(gateway="brc", slurm=SlurmConfig(partition="savio3", account="fc_ligon",
                                                                             qos="savio_normal"))}
        cfg = config(tmp_path, targets, mirrors=("PriceRisk",))
        rows = "42490000|sucoder-PriceRisk|savio3|fc_ligon|savio_normal|RUNNING|1:00:00|n0201.savio3|4:00:00\n"
        key, host = "PriceRisk--savio-a", "n0201.savio3"
    else:
        cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
        elapsed = {"two_jobs_one_node": "1:00:00", "start_unknown": None, "older_than_job": "0:01:00"}[case]
        rows = row(42473000, "LSMS_Library", elapsed=elapsed)
        if case == "two_jobs_one_node":
            rows += row(42473001, "LSMS_Library", elapsed="2:00:00")
        key, host = "LSMS_Library--carleton-htc", "n0099.savio4" if case != "two_jobs_one_node" else "n0074.savio4"
    statuses, _, _, _ = collect(cfg, {"brc": reply(rows, records={key: record(CLOCK - 600, host, "codex")})})
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    # None: older than the only job that could be its, so history (round 4, item 3).
    assert (hook.state, hook.kind) == {True: ("waiting", "idle"), None: ("ended", None)}[promoted]
    assert [s.key for s in att.due_notifications(statuses, set(), NOW)] == ([key] if promoted else [])


def test_a_verified_binding_needs_the_jobs_mirror(tmp_path):
    """S2 (mutant M16): a record carrying a job's ID but naming another
    mirror is not bound to that job."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rec = record(CLOCK - 30, "n0074.savio4", job="42473000", event="Notification",
                 notification_type="permission_prompt", message="perm")
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"),
                                                   records={"CerealDemand--carleton-htc": rec})})
    (job,) = slurm_rows(statuses)
    assert (job.classification, job.hook_binding) == ("probe_unknown", "unmatched")


def test_controlmachine_stands_in_for_slurmctldhost(tmp_path):
    """S3: before Slurm 18.08 the controller is ControlMachine."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"squeue": "true", "id": "echo ligon",
                       "scontrol": "echo 'ClusterName = brc'; echo 'ControlMachine = old-ctl'"}.items():
        (bin_dir / name).write_text("#!/bin/sh\n" + body + "\n")
        (bin_dir / name).chmod(0o755)
    out = subprocess.run(["sh", "-c", inv.capture_script()], capture_output=True, text=True, check=True,
                         env={"PATH": f"{bin_dir}:/usr/bin:/bin"}).stdout
    assert inv.split_reply(out).identity == ("ligon", "brc", ("old-ctl",))


def test_a_tiny_budget_skips_the_identity_probe(tmp_path):
    """S4: at --timeout 1 the identity probe is skipped (identity unavailable),
    so the answer is base's, not TIMEOUT."""
    from sucoder.observation_cli import exit_code
    assert "scontrol" not in inv.capture_script(identity_timeout=0)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"squeue": f"printf '%s' '{row(42473000, 'LSMS_Library')}'", "id": "echo ligon",
                       "scontrol": "sleep 10; echo 'ClusterName = brc'"}.items():
        (bin_dir / name).write_text("#!/bin/sh\n" + body + "\n")
        (bin_dir / name).chmod(0o755)

    def runner(argv, budget, **kwargs):
        if argv[:2] == ["ssh", "-G"]:
            return Capture(0, "host brc\n")
        done = subprocess.run(["sh", "-c", argv[-1]], capture_output=True, text=True, timeout=30,
                              env={"PATH": f"{bin_dir}:/usr/bin:/bin"})
        return Capture(done.returncode, done.stdout)
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc", user="ligon")})
    value = checked(list_sessions(cfg, Budget(1), fast=True, login_nodes=False,
                                  transport=observations.Transport(Budget(1), runner)))
    assert (value["status"], exit_code(value), len(value["data"]["sessions"])) == ("complete", 0, 1)


def test_a_target_named_with_double_dash_resolves(tmp_path):
    """S5: record keys resolve against the configured names, so a target
    named with "--" binds; a key that fits two (mirror, target) pairs is
    unresolved."""
    cfg = config(tmp_path, {"carleton--htc": target("carleton-htc")})
    rec = record(CLOCK - 30, "n0074.savio4", job="42473000", event="Notification",
                 notification_type="permission_prompt", message="perm")
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library", "carleton-htc"),
                                                   records={"LSMS_Library--carleton--htc": rec})})
    (job,) = statuses
    assert (job.hook_binding, job.target, job.state) == ("verified", "carleton--htc", "waiting")
    assert inv.resolve_key("LSMS_Library--carleton--htc", ["LSMS_Library", "LSMS_Library--carleton"],
                           ["carleton--htc", "htc"]) is None
    assert inv.resolve_key("A--b", ["A"], ["b"]) == ("A", "b")


# -- red-team round 4 (PR 174) ------------------------------------------------------

def _vantage(tmp_path, only=None):
    """The vantage topology: a login-node target and Slurm aliases on brc."""
    names = only or ["savio-node", "savio-htc", "carleton-htc"]
    targets = {"savio": RemoteConfig(gateway="brc"), **{n: target(n) for n in names}}
    return config(tmp_path, targets, mirrors=("Thesis", "Proj"))


@pytest.mark.parametrize("case, only, rows, records, line, due", [
    # Stale: complete answers and no job that could be theirs, so history
    # whatever the identity (charter "Stale hooks"; base promoted A1, A2).
    ("A1 stale Codex Stop, no jobs, aliases", None, "",
     {"Thesis--savio-node": record(CLOCK - 600, "n1", "codex")}, "run 0", []),
    ("A2 same, one Slurm target", ["savio-node"], "",
     {"Thesis--savio-node": record(CLOCK - 600, "n1", "codex")}, "run 0", []),
    ("A3 live job, Codex Stop host mismatch", None, row(5, "Thesis", "savio-node", node="n2", elapsed="2:00:00"),
     {"Thesis--savio-node": record(CLOCK - 600, "n1", "codex")}, "WAIT Thesis(9m) | run 0", [("Thesis--savio-node", "idle")]),
    ("A4 one target, stale Claude prompt", ["savio-node"], "",
     {"Thesis--savio-node": record(CLOCK - 600, "n1", event="PermissionRequest", tool_name="Bash")},
     "run 0", []),
    # Live (its job fits the record's target): unresolved, displayed and
    # promoted exactly as before the inventory.
    ("A6 one target, live job elsewhere, Claude prompt", ["savio-node"],
     row(5, "Thesis", "savio-node", node="n2", elapsed="2:00:00"),
     {"Thesis--savio-node": record(CLOCK - 600, "n1", event="PermissionRequest", tool_name="Bash")},
     "WAIT Thesis(10m) | run 0", [("Thesis--savio-node", "permission")]),
    ("C1 two jobs, ended record naming one", None,
     row(5, "Proj", node="n1", elapsed="2:00:00") + row(6, "Proj", node="n2", elapsed="2:00:00"),
     {"Proj--carleton-htc": record(CLOCK - 600, "n1", job="5", event="SessionEnd")}, "run 0 | untracked 1", []),
])
def test_i_display_unverified_cases_equal_base(tmp_path, case, only, rows, records, line, due):
    """The narrowed display rule: while the identity is unverified, rows,
    keys and live or unresolved records display as base 3ae485d did on the
    same answers (recorded from base), one row per key including bound rows;
    a stale record (complete answers, no job that could be its) is history
    whatever the identity (charter "Stale hooks")."""
    cfg = _vantage(tmp_path, only)
    names = only or ["savio-node", "savio-htc", "carleton-htc"]
    statuses, _, inventory, _ = collect(cfg, {"brc": reply(rows, cluster=None, records=records)},
                                        resolution=same_resolution(cfg, *names))
    assert att.render_tmux(statuses, NOW) == line
    assert [(s.key, s.kind) for s in att.due_notifications(statuses, set(), NOW)] == due
    stale = not due and case.startswith("A")
    assert [s.row_kind for s in statuses if s.row_kind == inv.HISTORY] == (["history"] if stale else [])
    assert {s["identity"] for s in inventory["sources"]} <= {"unverified", "ambiguous"}


def test_mixed_identity_on_one_gateway_shows_each_job_once(tmp_path):
    """Round 4 item 2 (R3a): one query verified and one not, on one gateway
    with differing ssh -G: the job shows once, under the target it fits, and
    no query label becomes a key."""
    cfg = config(tmp_path, {"savio-node": target("savio-node", "brc", user="ligon", HostName="brc-a"),
                            "savio-htc": target("savio-htc", "brc", HostName="brc-b")})
    job = row(42490000, "PriceRisk", "savio-htc", node="n0201.savio3")
    statuses, _, inventory, hosts = collect(cfg, {"brc-a": reply(job, controllers="ctl1", records={}),
                                                  "brc-b": reply(job, cluster=None, records={})})
    assert hosts == ["brc-a", "brc-b"]
    assert [s.key for s in slurm_rows(statuses) if s.shown] == ["PriceRisk--savio-htc"]
    assert len(slurm_rows(statuses)) == 2                    # both sources keep their allocation
    assert not any("(" in s.key or "__" in s.key for s in statuses)
    assert att.render_tmux(statuses, NOW) == "run 0 | untracked 1"


def test_i_v1_lists_unverified_sources_in_configured_order(tmp_path):
    """Round 4 item 1 (identity "order" case): sources, coverage and sessions
    come in base order, by each source's first configured target, even when
    a shared query groups a and c ahead of b."""
    cfg = config(tmp_path, {"a": target("savio-node", "g1"), "b": target("carleton-htc", "g2"),
                            "c": target("savio-htc", "g1")})
    for name, remote in cfg.targets.items():
        remote.slurm.partition, remote.slurm.account, remote.slurm.qos = TARGET_SLURM[
            {"a": "savio-node", "b": "carleton-htc", "c": "savio-htc"}[name]]
    answers = {"g1": row(42473000, "LSMS_Library") + row(42490000, "PriceRisk", "savio-htc", node="n0201.savio3"),
               "g2": row(42473000, "LSMS_Library")}
    shared = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport(answers),
                                   resolver=lambda remote, host: "host " + host + "\n"))
    apart = checked(list_sessions(cfg, Budget(3), fast=True, transport=Transport(answers)))
    assert _v1(shared) == _v1(apart)
    assert [s["targets"] for s in shared["sources"] if s["kind"] == "scheduler"] == [["a"], ["b"], ["c"]]
    assert [r["targets"] for r in shared["data"]["sessions"]] == [["a"], ["a"], ["b"], ["c"], ["c"]]


@pytest.mark.parametrize("variant", ["pins_edited", "multinode", "start_unknown"])
def test_a_job_on_the_records_host_keeps_it_live_though_its_pins_changed(tmp_path, variant):
    """Round 4 item 3 (rt-binding round 3, finding 1): jobs launched under
    pins since edited no longer fit their target, but one runs on the
    record's host and started before it, so the unbound prompt stays live
    (unmatched, waiting), never history.  Each variant keeps inference out:
    two jobs on the host, a node list, or an unknown start."""
    cfg = config(tmp_path, {"savio-htc": RemoteConfig(gateway="brc", slurm=SlurmConfig(
        partition="savio3_htc", account="fc_ligon", qos="savio_lowprio"))}, mirrors=("PriceRisk",))
    jobs = {"pins_edited": row(42490000, "PriceRisk", "savio-htc", node="n0201.savio3", elapsed="4:00:00")
                           + row(42490001, "PriceRisk", "savio-htc", node="n0201.savio3", elapsed="3:00:00"),
            "multinode": row(42490000, "PriceRisk", "savio-htc", node="n0[201-202].savio3", elapsed="4:00:00"),
            "start_unknown": row(42490000, "PriceRisk", "savio-htc", node="n0201.savio3", elapsed=None)}[variant]
    rec = record(CLOCK - 30, "n0201.savio3", event="Notification", notification_type="permission_prompt",
                 message="perm")
    statuses, _, _, _ = collect(cfg, {"brc": reply(jobs, records={"PriceRisk--savio-htc": rec})})
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state) == ("unmatched_hook", "waiting")
    assert [s.key for s in att.due_notifications(statuses, set(), NOW)] == ["PriceRisk--savio-htc"]


def test_a_stale_prompt_does_not_return_after_a_watcher_restart(tmp_path):
    """Round 4 item 3 (rt-binding round 3, finding 2): a new job of the same
    mirror and target started after the record cannot have written it, so
    the record stays history; a watcher starting afresh is not notified."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    stale = record(1795459200, "n0225.savio4", event="Notification", notification_type="idle_prompt",
                   message="Claude is waiting for your input")
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(42499999, "LSMS_Library", node="n0300.savio4", elapsed="0:20"),
                                                   records={"LSMS_Library--carleton-htc": stale})})
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state) == ("history", "ended")
    assert att.due_notifications(statuses, set(), NOW) == []
    assert [s.key for s in slurm_rows(statuses) if s.shown] == ["LSMS_Library--carleton-htc"]


def test_no_idle_promotion_when_the_answer_is_partial(tmp_path):
    """Round 4 item 4 (mutant M17): a live but unbound Codex idle record of a
    verified source is not promoted when the scheduler's answer is partial."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rows = row(42473000, "LSMS_Library") + "not|a|row\n"
    rec = record(CLOCK - 600, "n0099.savio4", "codex")           # host differs: unbound, but its job fits
    statuses, _, inventory, _ = collect(cfg, {"brc": reply(rows, records={"LSMS_Library--carleton-htc": rec})})
    assert list(inventory["scheduler_coverage"].values()) == ["partial"]
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state) == ("unmatched_hook", "idle")
    assert att.due_notifications(statuses, set(), NOW) == []


def test_a_record_naming_a_running_job_of_another_mirror_is_not_history(tmp_path):
    """Round 4 item 4 (mutant M6): the job a record names still runs, under
    another mirror, so complete coverage does not make it history."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rec = record(CLOCK - 30, "n0074.savio4", job="42473000", event="Notification",
                 notification_type="permission_prompt", message="perm")
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"),
                                                   records={"CerealDemand--carleton-htc": rec})})
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state) == ("unmatched_hook", "waiting")


def test_a_history_record_never_hides_a_live_job(tmp_path):
    """Round 4 item 4 (mutant M28): a job no single target claims is filed
    under its gateway; a history record under one of its candidate keys does
    not stand for it, so its untracked row shows."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc"), "savio-htc": target("savio-htc")})
    job = "42473000|sucoder-LSMS_Library|savio2|fc_x|other|RUNNING|1:00:00|n0074.savio4|1:00:00\n"
    stale = record(1795459200, "n0225.savio4", event="Notification", notification_type="permission_prompt",
                   message="old")
    statuses, _, _, _ = collect(cfg, {"brc": reply(job, records={"LSMS_Library--savio-htc": stale})},
                                resolution=same_resolution(cfg, "carleton-htc", "savio-htc"))
    rows = {s.row_kind: s for s in statuses}
    assert rows["history"].key == "LSMS_Library--savio-htc"
    assert (rows["slurm"].key, rows["slurm"].shown) == ("LSMS_Library--brc", True)


def test_a_target_pinning_nothing_keeps_its_records_live(tmp_path):
    """Round 4 item 4 (mutant M31): a target that pins no partition, account
    or qos could hold any job of its mirror, so its record stays live."""
    cfg = config(tmp_path, {"loose": RemoteConfig(gateway="brc", slurm=SlurmConfig(partition="", account=None))})
    job = row(42473000, "LSMS_Library", node="n0300.savio4", elapsed="2:00:00")
    rec = record(CLOCK - 30, "n0074.savio4", event="Notification", notification_type="permission_prompt",
                 message="perm")
    statuses, _, _, _ = collect(cfg, {"brc": reply(job, records={"LSMS_Library--loose": rec})})
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state) == ("unmatched_hook", "waiting")


# -- final narrow fix (PR 174): stale hooks whatever the identity ----------------

def test_no_idle_promotion_in_an_unverified_source_after_a_failed_answer(tmp_path):
    """Mutant M17u: an unverified record whose gateway's answer failed is
    unresolved, never promoted, though another gateway's job is live for it."""
    cfg = config(tmp_path, {"savio-node": target("savio-node", "brc"), "savio-htc": target("savio-htc", "hpc")},
                 mirrors=("Thesis",))
    rec = record(CLOCK - 600, "n0001.savio3", "codex")
    job = row(5, "Thesis", "savio-node", node="n0001.savio3", elapsed="2:00:00")
    statuses, _, _, _ = collect(cfg, {"brc": reply("", cluster=None, rc=1, records={"Thesis--savio-node": rec}),
                                      "hpc": reply(job, cluster=None, records={})})
    (hook,) = [s for s in statuses if s.key == "Thesis--savio-node" and s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state, hook.scheduler_identity) == ("unmatched_hook", "idle", "unverified")
    assert att.due_notifications(statuses, set(), NOW) == []


def test_an_unverified_record_is_live_for_a_job_in_any_captured_answer(tmp_path):
    """The narrowed rule: an unverified record is judged on live jobs in any
    captured answer; a job another gateway's query lists keeps it live
    (unresolved, its state kept), though its own gateway answered complete."""
    cfg = config(tmp_path, {"savio-node": target("savio-node", "brc"), "savio-htc": target("savio-htc", "hpc")},
                 mirrors=("Thesis",))
    rec = record(CLOCK - 30, "n0001.savio3", event="Notification", notification_type="permission_prompt",
                 message="perm")
    job = row(5, "Thesis", "savio-node", node="n0002.savio3", elapsed="2:00:00")
    statuses, _, _, _ = collect(cfg, {"brc": reply("", cluster=None, records={"Thesis--savio-node": rec}),
                                      "hpc": reply(job, cluster=None, records={})})
    (hook,) = [s for s in statuses if s.key == "Thesis--savio-node" and s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state) == ("unmatched_hook", "waiting")


def test_an_unreadable_host_list_keeps_a_record_live(tmp_path):
    """Mutant M37: a %N host list the check cannot read cannot rule the
    record's host out, so the record stays live, unresolved and waiting."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc"), "savio-htc": target("savio-htc")})
    job = row(42490000, "LSMS_Library", "savio-htc", node="n0[201-202].savio3,n1[001-002].savio3", elapsed="1:00:00")
    rec = record(CLOCK - 30, "n0201.savio3", event="Notification", notification_type="permission_prompt",
                 message="perm")
    statuses, _, _, _ = collect(cfg, {"brc": reply(job, records={"LSMS_Library--carleton-htc": rec})},
                                resolution=same_resolution(cfg, "carleton-htc", "savio-htc"))
    (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
    assert (hook.row_kind, hook.state) == ("unmatched_hook", "waiting")


@pytest.mark.parametrize("cluster", ["brc", None])
def test_a_record_a_few_seconds_before_its_job_start_stays_live(tmp_path, cluster):
    """Skew (rt-regress skew_case): a waiting record stamped 3 s before the
    computed start of its job, the compute clock running behind, is not
    inferred (strict) but is live within SKEW_TOLERANCE: it keeps its
    state and notifies; 30 s before, with nothing else, it is history."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    for offset, kind in ((3, "unmatched_hook"), (30, "history")):
        rec = record(CLOCK - 1800 - offset, "n0074.savio4", event="Notification",
                     notification_type="permission_prompt", message="perm")
        statuses, _, _, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library", elapsed="0:30:00"),
                                                       cluster=cluster,
                                                       records={"LSMS_Library--carleton-htc": rec})})
        (hook,) = [s for s in statuses if s.row_kind != inv.SLURM]
        assert hook.row_kind == kind
        assert [s.key for s in att.due_notifications(statuses, set(), NOW)] == (
            ["LSMS_Library--carleton-htc"] if kind == "unmatched_hook" else [])
    assert inv.SKEW_TOLERANCE == 10


def test_a_live_unbound_record_under_unverified_identity_notifies_as_base(tmp_path):
    """The narrowed rule keeps base parity for a live record: unverified, its
    job fits its target but runs elsewhere, so it is unbound and unresolved;
    it waits and notifies, the job's row left out, as before the inventory."""
    cfg = _vantage(tmp_path, ["savio-node"])
    rec = record(CLOCK - 30, "n1", event="Notification", notification_type="permission_prompt", message="perm")
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(5, "Thesis", "savio-node", node="n2", elapsed="2:00:00"),
                                                   cluster=None, records={"Thesis--savio-node": rec})})
    assert att.render_tmux(statuses, NOW) == "WAIT Thesis(35s) | run 0"
    assert [s.key for s in att.due_notifications(statuses, set(), NOW)] == ["Thesis--savio-node"]
    (job,) = slurm_rows(statuses)
    assert (job.shown, job.scheduler_identity, job.classification) == (False, "unverified", "probe_unknown")

# -- the recorded fixture ------------------------------------------------------------

def render_fixture(directory: Path = FIXTURE):
    """``(attention --json payload, checker pair)`` of the recorded capture.

    Runs the real collector (``cli._collect_attention``) offline: the runner
    replays each query host's recorded output, and the resolver, observer
    authority, capture ID and clock come from ``capture.json``.
    """
    spec = json.loads((directory / "capture.json").read_text())
    targets = {name: RemoteConfig(gateway=t["gateway"], remote_user=t.get("remote_user"),
                                  slurm=SlurmConfig(**t["slurm"]) if "slurm" in t else None)
               for name, t in spec["targets"].items()}
    cfg = Config(human_user="ligon", mirror_root=Path("/fixture/mirrors"), targets=targets,
                 mirrors={m: MirrorSettings(m, Path("/canonical"), m, BranchPrefixes()) for m in spec["mirrors"]})
    replies = {host: (directory / answer).read_text() if isinstance(answer, str) else (answer["exit"], answer["stderr"])
               for host, answer in spec["replies"].items()}
    observer = dict(host="vantage", account="ligon", configuration_authority=spec["authority"], discovery_account=None)
    with mock.patch.dict(os.environ, {att.DIR_ENV: str(directory / spec["local"])}), \
            mock.patch.object(att, "scan_local_launches", lambda **kw: []), \
            mock.patch.object(att, "scan_local_project_servers", lambda **kw: []), \
            mock.patch.object(cli, "_cluster_query_host", lambda names: None), \
            mock.patch.object(observations, "identity", lambda: observer), \
            mock.patch.object(inv, "new_capture_id", lambda: spec["capture_id"]), \
            mock.patch("time.time", lambda: spec["now"]):
        statuses, errors, inventory, _ = collect(
            cfg, replies, resolution={id(targets[n]): r for n, r in spec["resolution"].items()})
    payload = att.cache_payload(statuses, errors=errors, now=spec["now"], inventory=inventory)
    return payload, inv.checker_pair(payload)


def _dump(value) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def test_recorded_fixture_regenerates_to_the_committed_views():
    """One capture, two views: the recorded fixture renders offline to the
    committed attention payload and checker pair (regenerate: module docstring)."""
    payload, pair = render_fixture()
    assert _dump(payload) == (FIXTURE / "attention.json").read_text()
    assert _dump(pair) == (FIXTURE / "pair.json").read_text()


def test_recorded_fixture_cases():
    """The fixture's cases: verified merge, two jobs, inferred, unmatched,
    history, a reused job number, an unreachable source, a local row, and a
    login-node target sharing the BRC $HOME."""
    payload, pair = render_fixture()
    inventory = payload["inventory"]
    sources = {tuple(s["targets"]): s for s in inventory["sources"]}
    brc = sources[("savio-node", "savio-htc", "carleton-htc")]
    other, mendel = sources[("other-gpu",)], sources[("mendel",)]
    assert (brc["verified"], brc["cluster"], other["cluster"], mendel["verified"]) == (True, "brc", "other", False)
    coverage = inventory["scheduler_coverage"]
    assert (coverage[brc["source_id"]], coverage[other["source_id"]], coverage[mendel["source_id"]]) == (
        "complete", "complete", "unknown")
    jobs = [(a["scheduler"], a["job_id"]) for a in inventory["allocations"]]
    assert jobs.count((brc["source_id"], "42473000")) == 1 and (other["source_id"], "42473000") in jobs
    assert len(jobs) == len(set(jobs)) == 9
    start = next(a["start_epoch"] for a in inventory["allocations"] if a["job_id"] == "42473000"
                 and a["scheduler"] == brc["source_id"])
    assert start == 1796342395 - 119018
    rows = {(r["kind"], r["key"], r["job_id"]): r for r in pair["attention"]["rows"]}
    assert rows[("slurm", "LSMS_Library--carleton-htc", "42473000")]["hook_binding"] == "inferred"
    assert rows[("slurm", "K-Aggregators--carleton-htc", "42480002")]["hook_binding"] == "verified"
    assert rows[("slurm", "K-Aggregators--carleton-htc", "42480001")]["classification"] == "probe_unknown"
    assert rows[("unmatched_hook", "PriceRisk--savio-htc", None)]["scheduler"] == brc["source_id"]
    assert rows[("slurm", "PriceRisk--savio-htc", "42490000")]["classification"] == "probe_unknown"
    assert rows[("history", "CerealDemand--carleton-htc", None)]["state"] == "ended"
    assert rows[("slurm", "Thesis--other-gpu", "42473000")]["scheduler"] == other["source_id"]
    assert rows[("local", "SuCoder--local", None)]["state"] == "waiting"
    # R1: Rho's weeks-old prompt is history; its only job is pending.
    assert rows[("history", "Rho--carleton-htc", "41100000")]["state"] == "ended"
    # I-display: one cluster through two unverified gateways, a row each, as before.
    lr = {s["targets"][0]: s for s in inventory["sources"] if s["targets"] in (["lr-a"], ["lr-b"])}
    assert {k: (v["identity"], coverage[v["source_id"]]) for k, v in lr.items()} == {
        "lr-a": ("unverified", "partial"), "lr-b": ("unverified", "partial")}
    assert [(r["key"], r["scheduler_identity"], r["shown"]) for r in pair["attention"]["rows"]
            if r["job_id"] == "50001"] == [("Atlas--lr-a", "unverified", True), ("Atlas--lr-b", "unverified", True)]
    notes = [r for r in pair["attention"]["rows"] if r["key"] == "Notes--savio"]
    assert [(r["kind"], r["state"], r["actionable_allocation"]) for r in notes] == [("login_node", "waiting", False)]
    assert all(r["actionable_allocation"] == (r["kind"] == "slurm") for r in pair["attention"]["rows"])
    assert payload["errors"] == ["mendel.example: not inspected (exit 255: ssh: connect to host mendel.example "
                                 "port 22: Connection timed out)"]


if __name__ == "__main__":
    if sys.argv[1:] != ["--regenerate"]:
        sys.exit("usage: python -m tests.test_session_inventory --regenerate")
    payload, pair = render_fixture()
    (FIXTURE / "attention.json").write_text(_dump(payload))
    (FIXTURE / "pair.json").write_text(_dump(pair))
    print(f"wrote {FIXTURE / 'attention.json'} and {FIXTURE / 'pair.json'}")
