"""Issue 167 end to end: the pinned ``claude``, provider-free, through the broker.

``test_live_claude_session_through_the_broker`` runs here, as this account,
whenever the pinned Claude Code and tmux are installed, with the broker in
this process.  ``test_root_claude_messaging_through_the_shipped_broker_units``
runs in the privileged CI job: the example socket unit, the broker as the
worker account, the client as the caller account, and the sessions as the
worker.  Both print ``CLAUDE-OBSERVATIONS`` lines, which the CI job checks.

Charter section 2: One tagged send and Correlated reply (verified
independently in the transcript: the peer entry carries the broker's PID
and start time), Inbound policy (hold and refuse), Token handling, Version
tracking, and in CI Admission for Claude targets.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

import pytest

from sucoder import claude_sessions as cs, local_message_broker as broker, local_messages
from sucoder.codex_remote_client import process_start
from tests import claude_fixture as fx

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials required")

PREAMBLE = "Another Claude session sent a message:\n"
CASES = {"Talk_agent": None, "Hold_agent": "hold", "Refuse_agent": "refuse"}


def observe(**fields):
    """One observation line on the real stdout, past any capture (the CI job greps them)."""
    line = "CLAUDE-OBSERVATIONS " + " ".join("%s=%s" % (k, v) for k, v in fields.items())
    sys.__stdout__.write(line + "\n")
    sys.__stdout__.flush()
    return line


@pytest.fixture
def claude_binary():
    if shutil.which("tmux") is None:
        pytest.skip("requires tmux")
    claude = fx.find_claude()
    if claude is None:
        pytest.skip("requires the pinned Claude Code %s (set SUCODER_TEST_CLAUDE)" % fx.PINNED)
    return claude


def _session_settings(home, user, project, policy):
    settings = cs.settings(cs.project_records(home, user, project), project)
    if policy:
        settings["crossSessionInbound"] = policy  # the fixture's own non-accepting sessions
    return settings


def _records(home, user, project):
    directory = cs.project_records(home, user, project)
    try:
        return {p: json.loads(p.read_text()) for p in directory.glob("*.json")}
    except (OSError, ValueError):
        return {}


def _verified(transcript, frame, pid, start, timeout=60):
    """The delivery, checked independently of SuCoder's reader: exactly one peer entry of the broker's process."""
    entries = fx.wait_for(lambda: fx.peer_entries(transcript, frame), timeout)
    assert len(entries) == 1, entries
    origin, content = entries[0]
    assert origin["verifiedPeerPid"] == pid and str(origin["verifiedPeerProcStart"]) == str(start), origin
    assert content.startswith(PREAMBLE + frame + "\n"), content[:300]
    return origin


def _running(pid, start):
    """Is *pid* still the process that started at *start*, and not a zombie?"""
    try:
        with open("/proc/%d/stat" % pid) as handle:
            fields = handle.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return False
    return fields[19] == start and fields[0] not in ("Z", "X")


def _no_token(tokens, artifacts):
    found = [name for name, text in artifacts.items() for token in tokens if token and token in text]
    assert tokens and not found, found
    return len(found)


def _tree_text(*roots):
    out = {}
    for root in roots:
        for path in Path(root).rglob("*"):
            if path.is_file() and not path.is_symlink():
                try:
                    out[str(path)] = path.read_text(errors="replace")
                except OSError:
                    pass
    return out


@pytest.mark.timeout(420)
def test_live_claude_session_through_the_broker(claude_binary, tmp_path, monkeypatch, capsys):
    """A real session, its hook's record, one send, its reply, hold, refuse, /clear, a crash and /exit."""
    from tests.test_claude_sessions import exchange

    root = Path(tempfile.mkdtemp(prefix="cc"))
    os.chmod(root, 0o700)
    home = root / "home"
    receipts = root / "receipts"
    receipts.mkdir(mode=0o700)
    real = pwd.getpwuid
    me = real(os.getuid())
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: real(uid) if uid != os.getuid() else type(
        "Agent", (), {"pw_name": me.pw_name, "pw_dir": str(home), "pw_uid": me.pw_uid, "pw_gid": me.pw_gid})())
    monkeypatch.setattr(broker, "RECEIPTS", receipts)
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: [])  # no Codex in this fixture
    projects = {name: str(home / "projects" / name) for name in CASES}
    allow = frozenset(projects)
    stub = fx.StubMessages()
    fixture = fx.DisposableClaude(root, claude_binary, stub, user=me.pw_name)
    responses = []

    def send(name, text, dry_run=False):
        response = exchange({"project": name, "text": text, "dry_run": dry_run}, projects=allow)
        responses.append(json.dumps(response))
        return response

    def reply(msg_id, timeout=60):
        deadline = time.monotonic() + timeout
        while True:
            response = exchange({"operation": "reply", "id": msg_id}, projects=allow)
            responses.append(json.dumps(response))
            if response["state"] != "no_reply" or time.monotonic() > deadline:
                return response
            time.sleep(0.5)

    def receipt(msg_id):
        return json.loads((receipts / (msg_id + ".json")).read_text())

    me_start = process_start(os.getpid())
    try:
        for path in projects.values():
            Path(path).mkdir(parents=True)
        fixture.seed(projects.values())
        for name, policy in CASES.items():
            fixture.start(name, projects[name], _session_settings(home, me.pw_name, projects[name], policy))
        for name in CASES:
            assert fx.wait_for(lambda: _records(home, me.pw_name, projects[name]), 60), fixture.pane(name)
        # The fixture finds its own sessions by command line, so stop() is not vacuous.  (Claude
        # Code may briefly run a child with the same argv, so this is a subset, not equality.)
        assert {r["pid"] for n in CASES for r in _records(home, me.pw_name, projects[n]).values()} <= set(
            fixture.pids())
        # Fully started and idle before the first send (a session closes slowly while it starts).
        ready = max(fixture.wait_ready(n, r["pid"]) for n in CASES for r in _records(
            home, me.pw_name, projects[n]).values())
        talk = projects["Talk_agent"]
        [(record_path, record)] = _records(home, me.pw_name, talk).items()
        assert record["version"] == fx.PINNED

        # Dry run: routes to exactly one session and submits nothing.
        before = len(fx.transcript_entries(record["transcript_path"]))
        assert send("Talk_agent", "dry run only", dry_run=True) == {"state": "would_send"}
        time.sleep(1)
        assert stub.count() == 0 and len(fx.transcript_entries(record["transcript_path"])) == before
        assert not list(receipts.iterdir())

        # One tagged send, verified in the transcript, and its correlated reply.
        capsys.readouterr()
        started = time.monotonic()
        sent = send("Talk_agent", "please acknowledge issue 167")
        took = time.monotonic() - started
        assert sent["state"] == "accepted", sent
        msg_id = sent["id"]
        entry = receipt(msg_id)
        binding = entry["local_claude"]
        assert (binding["sender_pid"], binding["sender_start"]) == (os.getpid(), me_start)
        assert binding["version"] == fx.PINNED and binding["session_id"] == record["session_id"]
        log = capsys.readouterr().err
        assert "send accepted (claude %s) for local:Talk_agent" % fx.PINNED in log
        origin = _verified(record["transcript_path"], entry["frame"], os.getpid(), me_start)
        assert len(fx.wait_for(lambda: stub.for_message(msg_id), 30)) == 1
        answer = reply(msg_id)
        assert answer == {"state": "replied", "reply": "stub received " + msg_id}, answer
        assert len(stub.for_message(msg_id)) == 1
        observe(harness="claude", version=binding["version"], delivery="verified",
                peer_pid=origin["verifiedPeerPid"] == os.getpid(), stub_requests=len(stub.for_message(msg_id)),
                send_seconds="%.2f" % took, ready_seconds="%.1f" % ready)
        observe(reply=json.dumps("REPLY %s: %s" % (msg_id, answer["reply"])))

        # Non-accepting sessions: sent anyway, and their status receipts reported.
        held = send("Hold_agent", "a message to hold")
        refused = send("Refuse_agent", "a message to refuse")
        assert held["state"] == "held" and receipt(held["id"])["local_claude"]["status"] == "held"
        assert (refused["state"], refused.get("reason")) == ("refused", "inbound_policy")
        time.sleep(2)
        assert not stub.for_message(held["id"]) and not stub.for_message(refused["id"])
        assert reply(held["id"], timeout=0) == {"state": "no_reply"}
        assert reply(refused["id"], timeout=0) == {"state": "no_reply"}
        observe(hold=held["state"], refuse="%s:%s" % (refused["state"], refused["reason"]))

        # /clear: a new session ID in the same process; the record follows it.
        fixture.keys("Talk_agent", "/clear")
        assert fx.wait_for(lambda: [r for r in _records(home, me.pw_name, talk).values()
                                    if r["session_id"] != record["session_id"]], 30), fixture.pane("Talk_agent")
        [cleared] = _records(home, me.pw_name, talk).values()
        again = send("Talk_agent", "after the clear")
        assert again["state"] == "accepted", again
        _verified(cleared["transcript_path"], receipt(again["id"])["frame"], os.getpid(), me_start)
        assert reply(again["id"])["state"] == "replied"
        observe(clear="new_session_id", resend_after_clear=again["state"])

        # A crash leaves the record and the socket file: absent, nothing sent.
        [(_, hold_record)] = _records(home, me.pw_name, projects["Hold_agent"]).items()
        os.kill(hold_record["pid"], signal.SIGKILL)
        time.sleep(1)
        assert send("Hold_agent", "after a crash") == {"state": "absent"}

        # /exit: SessionEnd retires the record, and the process ends (slowly on a loaded host).
        exit_started = time.monotonic()
        fixture.keys("Talk_agent", "/exit")
        assert fx.wait_for(lambda: all(r.get("retired") for r in _records(home, me.pw_name, talk).values()),
                           60), fixture.pane("Talk_agent")
        exiting = send("Talk_agent", "while it exits")
        assert exiting in ({"state": "absent"}, {"state": "absent", "reason": "no_usable_record"}), exiting
        # Either way the answer is absent: neutral while the process still runs, plain once it is
        # gone.  At load 10-20 it sometimes stayed a zombie (exited, not yet reaped) for minutes;
        # a zombie has no cwd, exe or listening socket, so it counts as gone.
        gone = fx.wait_for(lambda: not _running(cleared["pid"], cleared["proc_start"]), 60)
        exit_seconds = time.monotonic() - exit_started
        after = send("Talk_agent", "after the exit")
        if gone:
            assert after == {"state": "absent"}, after
        else:
            assert after == {"state": "absent", "reason": "no_usable_record"}, after
            observe(lingering_pane=json.dumps(fixture.pane("Talk_agent").strip()[-400:]))
        observe(crash="absent", exiting=exiting.get("reason", "absent"), exit="absent",
                exit_seconds="%.1f" % exit_seconds if gone else ">60")

        # No token anywhere SuCoder wrote or answered.
        tokens = [p.read_text() for p in root.glob("token-*")]
        artifacts = _tree_text(receipts, home / ".sucoder-project-state")
        artifacts.update(log=log + capsys.readouterr().err, responses="\n".join(responses))
        observe(token_in_artifacts=_no_token(tokens, artifacts), tokens_checked=len(tokens),
                artifacts_checked=len(artifacts))
    finally:
        fixture.stop()
        stub.close()
        assert not fixture.pids()
        shutil.rmtree(root, ignore_errors=True)


# ----------------------------------------------------------------- privileged CI

ROOT_ONLY = pytest.mark.skipif(os.getuid() != 0, reason="requires the privileged CI runner with distinct Unix UIDs")

DRIVER = """
import json, socket, sys
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
    conn.settimeout(10)
    conn.connect(sys.argv[1])
    with conn.makefile("rwb") as stream:
        response = json.loads(stream.readline())
        if response["state"] == "ready":
            stream.write(sys.argv[2].encode() + b"\\n")
            stream.flush()
            response = json.loads(stream.readline())
        print(json.dumps(response))
"""


@ROOT_ONLY
@pytest.mark.timeout(600)
def test_root_claude_messaging_through_the_shipped_broker_units(claude_binary):
    """Charter: Admission, One tagged send, Correlated reply, Inbound policy, Token handling (CI)."""
    import grp
    import yaml
    from tests.test_local_resume import _as, _ci_accounts, _unit_text

    worker, caller = _ci_accounts()
    try:
        other = pwd.getpwnam("nobody")
    except KeyError:
        pytest.skip("requires the nobody account")
    python = sys.executable
    sucoder_bin = Path(python).parent / "sucoder"
    if not sucoder_bin.exists():
        pytest.skip("requires a sucoder installation readable by every account")
    group = {a.pw_name: grp.getgrgid(a.pw_gid).gr_name for a in (worker, caller)}
    whome = Path(worker.pw_dir)
    names = [*CASES, "Unlisted_agent"]
    for name in names:
        _as(worker, [python, "-I", "-c", "from pathlib import Path\nfrom sucoder.project_workspace import "
                     "open_project\nopen_project(Path.home() / 'projects', %r)" % name[:-len("_agent")]], check=True)
    projects = {name: str(whome / "projects" / name) for name in names}
    etc = Path("/etc/sucoder-ci")
    etc.mkdir(mode=0o755, exist_ok=True)
    caller_cfg = etc / "claude-caller.yaml"
    caller_cfg.write_text(yaml.safe_dump({"human_user": caller.pw_name, "agent_user": worker.pw_name,
                                          "agent_group": group[worker.pw_name], "mirror_root": "/tmp"}))
    caller_cfg.chmod(0o644)
    allow = " ".join("--project " + name for name in CASES)
    units = {
        Path("/etc/systemd/system/sucoder-local-message.socket"): _unit_text(
            "sucoder-local-message.socket", [("SocketGroup=coordinator", "SocketGroup=" + group[caller.pw_name])]),
        Path("/etc/systemd/system/sucoder-local-message@.service"): _unit_text(
            "sucoder-local-message@.service", [
                ("User=coder", "User=" + worker.pw_name), ("Group=coder", "Group=" + group[worker.pw_name]),
                ("ExecStart=/opt/sucoder/venv/bin/python -I -m sucoder.local_message_broker --caller-uid 1003 "
                 "--projects-root /home/coder/projects --codex /usr/local/bin/codex",
                 "ExecStart=%s -I -m sucoder.local_message_broker --caller-uid %d %s" % (python, caller.pw_uid, allow))]),
    }
    root = Path(tempfile.mkdtemp(prefix="sc167-", dir="/tmp"))
    os.chmod(root, 0o700)
    os.chown(root, worker.pw_uid, worker.pw_gid)
    stub = fx.StubMessages()

    def as_worker(argv, env, timeout=60):
        return subprocess.run(argv, user=worker.pw_uid, group=worker.pw_gid, extra_groups=[], env=env, cwd="/",
                              capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)

    fixture = fx.DisposableClaude(root, claude_binary, stub, run=as_worker, owner=(worker.pw_uid, worker.pw_gid),
                                  user=worker.pw_name)
    outputs = []

    def client(*args):
        result = _as(caller, [sucoder_bin, "--config", caller_cfg, "--no-agent-sudo", *args], timeout=90)
        outputs.append("%s -> %d\n%s\n%s" % (" ".join(map(str, args)), result.returncode, result.stdout, result.stderr))
        return result

    def receipt(msg_id):
        return json.loads(Path("/var/lib/sucoder-local-message", msg_id + ".json").read_text())

    def journal():
        return subprocess.run(["journalctl", "--no-pager", "-o", "cat", "-u", "sucoder-local-message.socket",
                               "-u", "sucoder-local-message@*"], capture_output=True, text=True).stdout

    def dump():
        panes = "\n".join("--- pane %s ---\n%s" % (n, fixture.pane(n)) for n in fixture.windows)
        return "\n=== client calls ===\n%s\n=== broker journal ===\n%s\n%s" % (
            "\n".join(outputs[-20:]), journal()[-6000:], panes)

    try:
        for path, text in units.items():
            path.write_text(text)
            path.chmod(0o644)
        subprocess.run(["systemctl", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "restart", "sucoder-local-message.socket"], check=True)
        fixture.seed(projects.values())
        for name in names:
            fixture.start(name, projects[name], _session_settings(whome, worker.pw_name, projects[name],
                                                                  CASES.get(name)))
        for name in names:
            assert fx.wait_for(lambda: _records(whome, worker.pw_name, projects[name]), 90), dump()
        assert {r["pid"] for n in names for r in _records(whome, worker.pw_name, projects[n]).values()} <= set(
            fixture.pids())
        for name in names:
            for found in _records(whome, worker.pw_name, projects[name]).values():
                fixture.wait_ready(name, found["pid"])
        [(record_path, record)] = _records(whome, worker.pw_name, projects["Talk_agent"]).items()
        assert record["version"] == fx.PINNED, record
        assert stat_mode(record_path) == 0o600 and stat_mode(record_path.parent) == 0o700

        # Admission for a Claude target: another UID is denied before its request is read,
        # and an unlisted project is refused, though both have live sessions.
        request = json.dumps({"project": "Talk_agent", "text": "from another account", "dry_run": False})
        denied = subprocess.run([python, "-I", "-c", DRIVER, broker.ENDPOINT, request], user=other.pw_uid,
                                group=other.pw_gid, extra_groups=[caller.pw_gid], cwd="/", capture_output=True,
                                text=True, timeout=30, check=True)
        assert json.loads(denied.stdout) == {"state": "denied"}
        unlisted = client("message", "local:Unlisted_agent", "not on the allowlist")
        assert unlisted.returncode == 3 and "not allowlisted" in unlisted.stderr, dump()
        time.sleep(2)
        assert stub.count() == 0, stub.requests
        observe(ci_admission="denied", ci_unlisted="refused", stub_requests_after_refusals=stub.count())

        dry = client("message", "local:Talk_agent", "a dry run", "--dry-run")
        assert dry.returncode == 0 and dry.stdout.strip() == "would send to local:Talk_agent", dump()

        sent = client("message", "local:Talk_agent", "please acknowledge issue 167 in CI")
        assert sent.returncode == 0, dump()
        msg_id = re.fullmatch(r"sent ([0-9a-f]{8}) to local:Talk_agent", sent.stdout.strip()).group(1)
        entry = receipt(msg_id)
        binding = entry["local_claude"]
        assert binding["version"] == fx.PINNED and binding["status"] == "accepted", binding
        assert entry["local_broker_uid"] == caller.pw_uid
        origin = _verified(record["transcript_path"], entry["frame"], binding["sender_pid"], binding["sender_start"])
        assert len(fx.wait_for(lambda: stub.for_message(msg_id), 60)) == 1, dump()
        deadline = time.monotonic() + 90
        while True:
            peek = client("peek", "--reply", "local:" + msg_id)
            if peek.returncode == 0 or time.monotonic() > deadline:
                break
            assert peek.returncode == 4, dump()
            time.sleep(1)
        assert peek.stdout.strip() == "REPLY %s: stub received %s" % (msg_id, msg_id), dump()
        assert len(stub.for_message(msg_id)) == 1
        assert "send accepted (claude %s) for local:Talk_agent" % fx.PINNED in journal(), dump()
        observe(ci_send="accepted", ci_delivery="verified", ci_peer_pid=origin["verifiedPeerPid"] ==
                binding["sender_pid"], ci_version=binding["version"], ci_stub_requests=len(stub.for_message(msg_id)))
        observe(ci_reply=json.dumps(peek.stdout.strip()))

        held = client("message", "local:Hold_agent", "a message to hold")
        assert held.returncode == 4 and held.stdout.startswith("held "), dump()
        held_id = held.stdout.split()[1]
        refused = client("message", "local:Refuse_agent", "a message to refuse")
        assert refused.returncode == 3 and "crossSessionInbound" in refused.stderr, dump()
        assert receipt(held_id)["local_claude"]["status"] == "held"
        time.sleep(2)
        assert not stub.for_message(held_id)
        assert client("peek", "--reply", "local:" + held_id).returncode == 4
        observe(ci_hold="held", ci_refuse="refused")

        tokens = [p.read_text() for p in root.glob("token-*")]
        claude_records = cs.project_records(whome, worker.pw_name, projects["Talk_agent"]).parents[1]
        artifacts = _tree_text("/var/lib/sucoder-local-message", claude_records)
        artifacts.update(journal=journal(), clients="\n".join(outputs))
        observe(ci_token_in_artifacts=_no_token(tokens, artifacts), ci_tokens_checked=len(tokens),
                ci_artifacts_checked=len(artifacts))
    finally:
        fixture.stop()
        stub.close()
        subprocess.run(["systemctl", "stop", "sucoder-local-message.socket"])
        for path in units:
            path.unlink(missing_ok=True)
        subprocess.run(["systemctl", "daemon-reload"])
        shutil.rmtree(root, ignore_errors=True)
    assert not fixture.pids()


def stat_mode(path):
    return os.lstat(path).st_mode & 0o7777
