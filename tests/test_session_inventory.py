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


def reply(rows="", user="ligon", cluster="brc", clock=CLOCK, records=None, rc=0):
    """Raw output of inventory.capture_script (checked against a real shell below)."""
    text = f"{rows}\n\x1fsucoder-squeue-rc {rc}\n\x1fsucoder-identity\t{user or ''}\t{cluster or ''}\t{clock or ''}\n"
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
        where = remote.ssh_options.get("HostName", host)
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
                              lambda remote, host, debug: resolution.get(id(remote))):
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
             "scontrol": "echo 'ClusterName             = brc'; echo 'Other = x'",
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
        assert (parsed.rc, parsed.identity, parsed.clock) == (0, ("ligon", "brc"), CLOCK)
        (job, elapsed), = inv.parse_capture_squeue(parsed.squeue)[0]
        assert (job.job_id, job.node, elapsed) == (42473000, "n0074.savio4", 119018)
        assert [s.key for s in att.parse_listing(parsed.records, source="brc")] == ["LSMS_Library--carleton-htc"]
        assert inv.split_reply(out) == inv.split_reply(reply(row(42473000, "LSMS_Library"), records={
            "LSMS_Library--carleton-htc": record(1796341982, "n0074.savio4", "codex")}))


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
    reply(user=None), reply(cluster=""), reply(user="a b"),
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
    value = ["me@vantage", {"slurm_cluster": "brc"}, "ligon", None, "scheduler"]
    expected = hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    assert source_id("me@vantage", {"slurm_cluster": "brc"}, "ligon", "carleton-htc", "scheduler") == expected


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


def test_unverified_aliases_stay_apart_with_ambiguity(tmp_path):
    """Unverified stays apart: no remote identity, so three alias sources with
    the account unknown, each job ambiguous, and no complete merged source."""
    cfg = config(tmp_path, brc_aliases())
    for answer in (row(42473000, "LSMS_Library"),                    # an older transport: raw text
                   reply(row(42473000, "LSMS_Library"), cluster=None)):  # scontrol unavailable
        fake = Transport({"brc": answer})
        value = checked(list_sessions(cfg, Budget(3), fast=True, transport=fake,
                                      resolver=lambda remote, host: "host brc\n"))
        assert len(fake.calls) == 1  # identical resolution still shares the round trip
        schedulers = [s for s in value["sources"] if s["kind"] == "scheduler"]
        assert [s["targets"] for s in schedulers] == [["savio-node"], ["savio-htc"], ["carleton-htc"]]
        assert all(s["discovery_account"] is None for s in schedulers)
        ids = {s["source_id"] for s in schedulers}
        assert {r["key"]["source_id"] for r in value["data"]["sessions"]} == ids
        assert {e["source_id"] for e in value["errors"] if e["code"] == "IDENTITY_AMBIGUOUS"} == ids
        assert value["status"] == "partial"
        assert all(len(s["targets"]) == 1 for s in schedulers)  # nothing merged claims coverage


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


def test_unverified_attention_keeps_alias_sources_apart(tmp_path):
    """Unverified stays apart, attention: each alias source lists its copy."""
    cfg = config(tmp_path, brc_aliases())
    statuses, errors, inventory, hosts = collect(
        cfg, {"brc": reply(row(42473000, "LSMS_Library"), cluster=None, records={})},
        resolution=same_resolution(cfg, "savio-node", "savio-htc", "carleton-htc"))
    assert hosts == ["brc"]
    assert [s["verified"] for s in inventory["sources"]] == [False] * 3
    assert len(inventory["allocations"]) == 3 == len(slurm_rows(statuses))
    assert inv.checker_pair({"inventory": inventory, "sessions": [s.as_dict() for s in statuses]})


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
    ("record older than the job", row(42473000, "LSMS_Library"), record(START - 1, "n0074.savio4"),
     "unmatched_hook"),
    ("host mismatch", row(42473000, "LSMS_Library"), record(1796341982, "n0099.savio4"), "unmatched_hook"),
    ("start unknown (no elapsed)", row(42473000, "LSMS_Library", elapsed=None),
     record(1796341982, "n0074.savio4"), "unmatched_hook"),
    # Pending is not running: never bound, and with nothing of its mirror
    # and target running under complete coverage the record is history.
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
    (hook,) = [s for s in statuses if s.row_kind == inv.HISTORY]
    assert hook.job_id == "42000000" and hook.state == "ended"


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
    (False, ObservationFailure("TIMEOUT"), ("probe_unknown", "not_probed")),  # probe failed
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
    """Stale hooks: under incomplete coverage the same record is not history."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    statuses, errors, inventory, _ = collect(cfg, {"brc": answer})
    (hook,) = [s for s in statuses if s.key == "CerealDemand--carleton-htc"]
    assert (hook.row_kind, hook.state, hook.hook_binding) == ("unmatched_hook", "idle", "unmatched")
    assert list(inventory["scheduler_coverage"].values()) in (["unknown"], ["partial"]) and errors


def test_record_of_an_ended_job_is_history_when_its_job_id_is_gone(tmp_path):
    """Stale hooks: a record whose job complete coverage shows ended is history,
    though another job of its mirror and target runs (and is not tracked by it)."""
    cfg = config(tmp_path, {"carleton-htc": target("carleton-htc")})
    rec = record(CLOCK - 30, "n0074.savio4", job="41186399")
    statuses, _, _, _ = collect(cfg, {"brc": reply(row(42473000, "LSMS_Library"),
                                                   records={"LSMS_Library--carleton-htc": rec})})
    kinds = sorted((s.row_kind, s.job_id) for s in statuses)
    assert kinds == [("history", "41186399"), ("slurm", "42473000")]
    assert slurm_rows(statuses)[0].classification == "probe_unknown"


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


# -- the recorded fixture ------------------------------------------------------------

def render_fixture(directory: Path = FIXTURE):
    """``(attention --json payload, checker pair)`` of the recorded capture.

    Runs the real collector (``cli._collect_attention``) offline: the runner
    replays each query host's recorded output, and the resolver, observer
    authority, capture ID and clock come from ``capture.json``.
    """
    spec = json.loads((directory / "capture.json").read_text())
    targets = {name: RemoteConfig(gateway=t["gateway"], remote_user=t.get("remote_user"),
                                  slurm=SlurmConfig(**t["slurm"])) for name, t in spec["targets"].items()}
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
    history, a reused job number, an unreachable source and a local row."""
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
    assert len(jobs) == len(set(jobs)) == 6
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
    assert payload["errors"] == ["mendel.example: not inspected (exit 255: ssh: connect to host mendel.example "
                                 "port 22: Connection timed out)"]


if __name__ == "__main__":
    if sys.argv[1:] != ["--regenerate"]:
        sys.exit("usage: python -m tests.test_session_inventory --regenerate")
    payload, pair = render_fixture()
    (FIXTURE / "attention.json").write_text(_dump(payload))
    (FIXTURE / "pair.json").write_text(_dump(pair))
    print(f"wrote {FIXTURE / 'attention.json'} and {FIXTURE / 'pair.json'}")
