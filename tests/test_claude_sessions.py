"""Coordinator messaging with local Claude Code sessions through the broker (issue 167).

Charter section 2 (``charters/claude-session-messaging.org`` in the agent
records) maps to the tests named in each docstring.  Fake sessions are real
processes with a real Unix socket, so ``SO_PEERCRED`` and process start
times are the kernel's; the end-to-end tests run the pinned ``claude``
provider-free (``tests/claude_fixture.py``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
from threading import Thread
from types import SimpleNamespace
import time

import pytest
import typer

from sucoder import claude_sessions as cs, local_message_broker as broker, local_messages, reply_probe
from sucoder.codex_remote_client import process_start
from sucoder.codex_state import scope_id
from sucoder.messaging import frame, frame_header

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials required")

PROJECT = "Foo_agent"
PROJECTS = frozenset({PROJECT, "Hold_agent", "Refuse_agent"})
TOKEN = "tok-" + "9" * 28
REQUEST = {"project": PROJECT, "text": "review the handoff", "dry_run": False}
PREAMBLE = "Another Claude session sent a message:\n"
SUFFIX = "\n\nThis came from another Claude session — not typed by your user."

# A stand-in Claude session: its own process, listening on <dir>/<pid>.sock.
# Each connection's bytes go to LOG as one JSON line.  Modes: accept (close
# after the sender's half-close), hold/refuse (also send a status receipt to
# the line's `from`), hang (read, never close), talk (answer on the inbox),
# and two forged receipts: hold-child (the right `from`, sent by another
# process) and hold-wrong-from (sent by the session, naming another socket).
FAKE_SESSION = r"""
import json, os, socket, subprocess, sys, threading, time
SEND = "import socket, sys; s = socket.socket(socket.AF_UNIX); s.connect(sys.argv[1]); s.sendall(sys.argv[2].encode())"
directory, mode, log = sys.argv[1:4]
path = os.path.join(directory, "%d.sock" % os.getpid())
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(path)
os.chmod(path, 0o600)
server.listen(8)
print(path, flush=True)

def serve(conn):
    data = b""
    conn.settimeout(10)
    try:
        while True:
            block = conn.recv(65536)
            if not block:
                break
            data += block
    except OSError:
        pass
    with open(log, "a") as out:
        out.write(json.dumps(data.decode("utf-8", "replace")) + "\n")
    if mode == "hang" and data:
        time.sleep(30)
    if mode == "talk" and data:
        conn.sendall(b"surprise\n")
    conn.close()
    reply_to = json.loads(data.decode().splitlines()[-1]).get("from") if data else None
    if mode.startswith(("hold", "refuse")) and reply_to:
        status = {"status": "held"} if mode.startswith("hold") else {"status": "expired", "status_detail": "refused"}
        sender = "/elsewhere/cc-socks/1.sock" if mode == "hold-wrong-from" else path
        receipt = json.dumps(dict(status, type="control", action="peer_message_status", reason="test", msgV=1,
                                  **{"from": "uds:" + sender})) + "\n"
        if mode == "hold-child":
            subprocess.run([sys.executable, "-I", "-c", SEND, reply_to[4:], receipt], timeout=10)
        else:
            back = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            back.connect(reply_to[4:])
            back.sendall(receipt.encode())
            back.close()

while True:
    conn, _ = server.accept()
    threading.Thread(target=serve, args=(conn,), daemon=True).start()
"""


@pytest.fixture
def short_root():
    """A short private directory: a socket path must fit in 107 bytes."""
    with tempfile.TemporaryDirectory(prefix="sc") as directory:
        os.chmod(directory, 0o700)
        yield Path(directory)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    """The broker's agent account with a throwaway home, and private receipts."""
    real = pwd.getpwuid
    home = tmp_path / "home"
    (home / "projects").mkdir(parents=True)
    for name in PROJECTS:
        (home / "projects" / name).mkdir()
    me = real(os.getuid())

    def getpwuid(uid):
        entry = real(uid)
        if uid != os.getuid():
            return entry
        return SimpleNamespace(pw_name=entry.pw_name, pw_dir=str(home), pw_uid=entry.pw_uid, pw_gid=entry.pw_gid)

    monkeypatch.setattr(pwd, "getpwuid", getpwuid)
    receipts = tmp_path / "receipts"
    receipts.mkdir(mode=0o700)
    monkeypatch.setattr(broker, "RECEIPTS", receipts)
    # No Codex conversation anywhere in these tests, and no live process scan.
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: [])
    monkeypatch.setattr(cs, "project_harnesses", lambda *a, **k: set())
    return SimpleNamespace(home=home, user=me.pw_name, receipts=receipts, project=lambda name=PROJECT: str(
        home / "projects" / name))


class Sessions:
    """Fake sessions: real processes, each listening on its own <pid>.sock."""

    def __init__(self, root):
        self.root = root
        self.socks = root / "t" / "cc-socks"
        self.socks.mkdir(parents=True, mode=0o700)
        self.procs = []

    def start(self, mode="accept", socks=None):
        log = self.root / ("log-%d" % len(self.procs))
        socks = socks or self.socks
        proc = subprocess.Popen([sys.executable, "-I", "-c", FAKE_SESSION, str(socks), mode, str(log)],
                                stdout=subprocess.PIPE, text=True)
        path = proc.stdout.readline().strip()
        self.procs.append(proc)
        return SimpleNamespace(proc=proc, pid=proc.pid, socket=path, log=log)

    def lines(self, session):
        try:
            return [json.loads(line) for line in session.log.read_text().splitlines()]
        except FileNotFoundError:
            return []

    def stop(self):
        for proc in self.procs:
            proc.kill()
            proc.wait()


@pytest.fixture
def sessions(short_root):
    fake = Sessions(short_root)
    yield fake
    fake.stop()


def hook(event, directory, project, *, pid, sock=None, sid="00000000-0000-4000-8000-00000000000a",
         config=None, cwd=None, extra_env=None, reason="other"):
    """Run the real hook command, as Claude Code does: ``sh -c`` with the event on stdin."""
    cwd = cwd or project
    config = config or str(Path(directory).parents[5] / ".claude")
    payload = {"session_id": sid, "hook_event_name": event, "cwd": cwd,
               "transcript_path": os.path.join(config, "projects", reply_probe.encode_project(cwd), sid + ".jsonl")}
    payload["source" if event == "SessionStart" else "reason"] = "startup" if event == "SessionStart" else reason
    env = {"PATH": "/usr/bin:/bin", "CLAUDE_PID": str(pid), "CLAUDE_CODE_MESSAGING_TOKEN": TOKEN,
           **({"CLAUDE_CODE_MESSAGING_SOCKET": sock} if sock else {}), **(extra_env or {})}
    command = cs.settings(directory, project)["hooks"][event][0]["hooks"][0]["command"]
    return subprocess.run(["sh", "-c", command], input=json.dumps(payload), env=env, text=True,
                          capture_output=True, timeout=60)


def record_for(agent, session, name=PROJECT, **fields):
    """Register a fake session through the real SessionStart hook; optionally edit its record."""
    project = agent.project(name)
    directory = cs.project_records(agent.home, agent.user, project)
    result = hook("SessionStart", directory, project, pid=session.pid, sock=session.socket,
                  sid=fields.pop("sid", "00000000-0000-4000-8000-%012x" % session.pid))
    assert result.returncode == 0 and not result.stderr, result.stderr
    path = directory / ("%d.json" % session.pid)
    record = json.loads(path.read_text())
    if fields:
        record.update(fields)
        _rewrite(path, record)
    return path, record


def _rewrite(path, record):
    path.write_text(json.dumps(record))
    path.chmod(0o600)


def exchange(request, *, uid=None, projects=PROJECTS):
    server, client = socket.socketpair()
    with server, client:
        worker = Thread(target=broker.serve_connection, args=(server, os.getuid() if uid is None else uid, projects))
        worker.start()
        try:
            greeting = broker._read_frame(client, 3)
            if greeting != {"state": "ready"}:
                return greeting
            broker._write_frame(client, request)
            return broker._read_frame(client, 30)
        finally:
            client.close()
            worker.join(30)
            assert not worker.is_alive()


# ----------------------------------------------------------------- the hook and its record

def test_the_hook_writes_a_private_record_and_session_end_retires_only_its_own(agent, sessions):
    """Charter: Target resolution (SessionEnd) and Token handling: the hook's record holds no token."""
    session = sessions.start()
    path, record = record_for(agent, session, sid="00000000-0000-4000-8000-000000000001")
    assert record["harness"] == "claude" and record["pid"] == session.pid
    assert record["proc_start"] == process_start(session.pid) and record["socket"] == session.socket
    assert record["project"] == agent.project() and record["source"] == "startup"
    assert TOKEN not in path.read_text() and "token" not in path.read_text().lower()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    chain = path.parent
    while chain.name != ".sucoder-project-state":
        assert stat.S_IMODE(chain.stat().st_mode) == 0o700, chain
        chain = chain.parent
    assert stat.S_IMODE(chain.stat().st_mode) == 0o700
    directory, project = path.parent, agent.project()
    # A SessionEnd of another conversation (an earlier one, before /clear) keeps it.
    hook("SessionEnd", directory, project, pid=session.pid, sid="00000000-0000-4000-8000-000000000002")
    assert "retired" not in json.loads(path.read_text())
    hook("SessionEnd", directory, project, pid=session.pid, sid="00000000-0000-4000-8000-000000000001")
    assert json.loads(path.read_text())["retired"] is True
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    # Once the process is gone, the next session start in the project prunes the retired record.
    session.proc.kill()
    session.proc.wait()
    record_for(agent, sessions.start())
    assert not path.exists()


def test_clear_rewrites_the_record_with_the_new_session_id(agent, sessions):
    session = sessions.start()
    path, _ = record_for(agent, session, sid="00000000-0000-4000-8000-000000000001")
    hook("SessionEnd", path.parent, agent.project(), pid=session.pid, sock=session.socket,
         sid="00000000-0000-4000-8000-000000000001")
    hook("SessionStart", path.parent, agent.project(), pid=session.pid, sock=session.socket,
         sid="00000000-0000-4000-8000-000000000003")
    assert json.loads(path.read_text())["session_id"] == "00000000-0000-4000-8000-000000000003"
    [live] = cs.live_sessions(agent.home, agent.user, agent.project())
    line = json.loads(cs.inbox_line(live, "[message 01234567 from a@b via sucoder, now] hi"))
    assert line["session_id"] == "00000000-0000-4000-8000-000000000003"


@pytest.mark.parametrize("damage", ["garbage", "no_pid", "unsafe_chain", "messaging_off"])
def test_the_hook_never_fails_the_session_and_writes_nothing_unsound(agent, sessions, damage):
    session = sessions.start()
    project = agent.project()
    directory = cs.project_records(agent.home, agent.user, project)
    command = cs.settings(directory, project)["hooks"]["SessionStart"][0]["hooks"][0]["command"]
    if damage == "garbage":
        result = subprocess.run(["sh", "-c", command], input="{not json", text=True, capture_output=True,
                                env={"CLAUDE_PID": str(session.pid), "CLAUDE_CODE_MESSAGING_SOCKET": session.socket})
    elif damage == "no_pid":
        result = hook("SessionStart", directory, project, pid="", sock=session.socket)
    elif damage == "unsafe_chain":
        state = agent.home / ".sucoder-project-state"
        state.mkdir(mode=0o700)
        state.chmod(0o770)
        result = hook("SessionStart", directory, project, pid=session.pid, sock=session.socket)
    else:
        result = hook("SessionStart", directory, project, pid=session.pid)
    assert result.returncode == 0
    assert TOKEN not in result.stderr + result.stdout
    assert not list(directory.glob("*.json")) if directory.exists() else True


def test_a_new_session_prunes_records_of_sessions_that_crashed(agent, sessions):
    first, second = sessions.start(), sessions.start()
    stale, _ = record_for(agent, first)
    first.proc.kill()
    first.proc.wait()
    record_for(agent, second)
    assert not stale.exists()


# ----------------------------------------------------------------- resolution and integrity

def test_target_is_exactly_one_live_recorded_session(agent, sessions, capsys):
    """Charter: Target resolution -- zero absent, several ambiguous, ended absent."""
    assert exchange(REQUEST) == {"state": "absent"}
    one, two = sessions.start(), sessions.start()
    record_for(agent, one)
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "would_send"}
    record_for(agent, two)
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "ambiguous"}
    assert f"send ambiguous (codex=0 claude=2 codex_runs=0) for local:{PROJECT}" in capsys.readouterr().err
    # A dead PID: the second session crashed without SessionEnd, its record and socket file stay.
    two.proc.kill()
    two.proc.wait()
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "would_send"}
    assert "ambiguous" not in capsys.readouterr().err
    assert not any(line for line in sessions.lines(one) + sessions.lines(two)), "resolution wrote to an inbox"


def test_a_refused_socket_or_a_session_end_is_absent(agent, sessions):
    """Charter: Target resolution -- refused socket, SessionEnd record."""
    session = sessions.start()
    path, record = record_for(agent, session)
    os.unlink(session.socket)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(session.socket)  # the path exists, nobody listens: connect is refused
    try:
        assert exchange(dict(REQUEST, dry_run=True)) == {"state": "absent"}
    finally:
        listener.close()
    other = sessions.start()
    path, record = record_for(agent, other)
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "would_send"}
    hook("SessionEnd", path.parent, agent.project(), pid=other.pid, sid=record["session_id"])
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "absent"}


def test_a_socket_answered_by_another_process_is_not_the_session(agent, sessions):
    """SO_PEERCRED must name the recorded PID: a socket bound by another process is ignored."""
    victim, impostor = sessions.start(), sessions.start()
    _, record = record_for(agent, victim)
    os.unlink(victim.socket)
    os.rename(impostor.socket, victim.socket)
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "absent"}
    assert not any(sessions.lines(impostor))


def _stat_as(monkeypatch, match, **changes):
    real = os.fstat

    def fstat(fd):
        info = real(fd)
        if match(info):
            values = list(info)
            for index, key in ((stat.ST_UID, "uid"), (stat.ST_MODE, "mode"), (stat.ST_NLINK, "nlink")):
                if key in changes:
                    values[index] = changes[key]
            return os.stat_result(values)
        return info

    monkeypatch.setattr(cs.os, "fstat", fstat)


@pytest.mark.parametrize("damage", [
    "foreign_record", "group_readable_record", "linked_record", "group_writable_directory", "linked_directory",
    "socket_outside_cc_socks", "socket_named_for_another_pid", "socket_in_shared_directory", "socket_symlink",
    "relative_socket", "other_project", "cwd_elsewhere", "transcript_elsewhere", "wrong_pid_field",
])
def test_an_unsound_record_is_ignored(agent, sessions, short_root, monkeypatch, capsys, damage):
    """Charter: Record integrity -- foreign owner, group- or world-writable place, socket elsewhere."""
    session = sessions.start()
    path, record = record_for(agent, session)
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "would_send"}
    elsewhere = short_root / "elsewhere"
    if damage == "foreign_record":
        _stat_as(monkeypatch, lambda info: stat.S_ISREG(info.st_mode), uid=os.getuid() + 1)
    elif damage == "group_readable_record":
        path.chmod(0o640)
    elif damage == "linked_record":
        target = path.with_name("real")
        path.rename(target)
        path.symlink_to(target.name)
    elif damage == "group_writable_directory":
        path.parent.parent.chmod(0o770)
    elif damage == "linked_directory":
        sessions_dir = path.parent
        moved = sessions_dir.with_name("moved")
        sessions_dir.rename(moved)
        sessions_dir.symlink_to(moved)
    elif damage == "socket_outside_cc_socks":
        elsewhere.mkdir(mode=0o700)
        os.rename(session.socket, elsewhere / os.path.basename(session.socket))
        _rewrite(path, dict(record, socket=str(elsewhere / os.path.basename(session.socket))))
    elif damage == "socket_named_for_another_pid":
        moved = os.path.join(os.path.dirname(session.socket), "%d.sock" % (session.pid + 1))
        os.rename(session.socket, moved)
        _rewrite(path, dict(record, socket=moved))
    elif damage == "socket_in_shared_directory":
        os.chmod(os.path.dirname(session.socket), 0o750)
    elif damage == "socket_symlink":
        real = session.socket + ".real"
        os.rename(session.socket, real)
        os.symlink(real, session.socket)
    elif damage == "relative_socket":
        _rewrite(path, dict(record, socket=os.path.relpath(session.socket)))
    elif damage == "other_project":
        _rewrite(path, dict(record, project=agent.project("Hold_agent")))
    elif damage == "cwd_elsewhere":
        _rewrite(path, dict(record, cwd=str(agent.home)))
    elif damage == "transcript_elsewhere":
        _rewrite(path, dict(record, transcript_path="/tmp/x.jsonl"))
    elif damage == "wrong_pid_field":
        _rewrite(path, dict(record, pid=record["pid"] + 1))
    capsys.readouterr()
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "absent"}
    assert exchange(REQUEST) == {"state": "absent"}
    assert not any(sessions.lines(session))
    assert "ignored claude record" in capsys.readouterr().err


def test_the_group_shared_attention_directory_is_never_trusted(agent, sessions, monkeypatch):
    """A record Coordinator could write (it is in the agent's group) names no target."""
    session = sessions.start()
    attention = agent.home / ".sucoder" / "attention"
    attention.mkdir(parents=True)
    path, record = record_for(agent, session)
    (attention / ("%d.json" % session.pid)).write_text(path.read_text())
    path.unlink()
    monkeypatch.setenv("SUCODER_ATTENTION_DIR", str(attention))
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "absent"}


def _flood(path, record):
    for pid in range(1, cs.MAX_RECORDS + 1):
        _rewrite(path.with_name("%d.json" % (10_000_000 + pid)), dict(record, pid=10_000_000 + pid))


def test_too_many_records_count_as_no_claude_session_and_are_logged(agent, sessions, capsys):
    session = sessions.start()
    path, record = record_for(agent, session)
    _flood(path, record)
    capsys.readouterr()
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "absent"}
    assert "ignored claude records (claude_records_unreadable)" in capsys.readouterr().err
    assert not any(sessions.lines(session))


@pytest.mark.parametrize("damage", ["too_many_records", "unreadable_directory", "group_writable_directory",
                                    "liveness_budget"])
def test_a_broken_claude_record_directory_leaves_a_codex_send_accepted(agent, sessions, monkeypatch, capsys,
                                                                       damage):
    """Charter: Codex unchanged -- a Claude record problem is never a Codex send's problem."""
    session = sessions.start()
    path, record = record_for(agent, session)
    if damage == "too_many_records":
        _flood(path, record)
    elif damage == "unreadable_directory":
        path.parent.chmod(0)
    elif damage == "group_writable_directory":
        path.parent.chmod(0o770)
    else:
        monkeypatch.setattr(cs, "RESOLVE_BUDGET", -1)
    candidate = {"run": "private", "thread": "private", "cwd": "private", "durable": "private"}
    delivered = []
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: [candidate])
    monkeypatch.setattr(local_messages, "_deliver", lambda c, line: delivered.append((c, line)))
    capsys.readouterr()
    try:
        assert exchange(dict(REQUEST, dry_run=True)) == {"state": "would_send"}
        response = exchange(REQUEST)
    finally:
        path.parent.chmod(0o700)
    assert response["state"] == "accepted" and set(response) == {"state", "id"}
    receipt = json.loads((agent.receipts / (response["id"] + ".json")).read_text())
    assert receipt["local_codex"] == candidate and "local_claude" not in receipt
    assert len(delivered) == 1 and not any(sessions.lines(session))
    assert "ignored claude record" in capsys.readouterr().err


# ----------------------------------------------------------------- send

def test_dry_run_confirms_one_claude_session_and_submits_nothing(agent, sessions):
    """Charter: Dry run."""
    session = sessions.start()
    record_for(agent, session)
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "would_send"}
    time.sleep(0.3)
    assert not any(sessions.lines(session)) and not list(agent.receipts.iterdir())


def test_one_tagged_send_writes_one_line_and_records_a_receipt_with_the_version(agent, sessions, capsys,
                                                                               monkeypatch):
    """Charter: One tagged send (unit form), Version tracking, Token handling."""
    monkeypatch.setenv("CLAUDE_CODE_MESSAGING_TOKEN", TOKEN)
    session = sessions.start()
    path, record = record_for(agent, session, version="2.1.334")
    capsys.readouterr()
    response = exchange(REQUEST)
    assert set(response) == {"state", "id"} and response["state"] == "accepted"
    msg_id = response["id"]
    receipt = json.loads((agent.receipts / (msg_id + ".json")).read_text())
    binding = receipt["local_claude"]
    assert binding["version"] == "2.1.334" and binding["status"] == "accepted"
    assert binding["sender_pid"] == os.getpid() and binding["sender_start"] == process_start(os.getpid())
    assert binding["pid"] == session.pid and binding["session_id"] == record["session_id"]
    assert "local_codex" not in receipt and receipt["local_broker_uid"] == os.getuid()
    assert receipt["frame"].startswith("[message %s from " % msg_id)
    inbox = [line for line in sessions.lines(session) if line]
    assert len(inbox) == 1
    line = json.loads(inbox[0])
    assert set(line) == {"type", "session_id", "message", "from"}
    assert line["message"] == {"role": "user", "content": receipt["frame"]}
    assert re.fullmatch(r"uds:%s/s-[0-9a-f]{8}\.sock" % re.escape(str(sessions.socks)), line["from"])
    assert not os.path.exists(line["from"][4:]), "the status socket outlived the send"
    log = capsys.readouterr().err
    assert "sucoder-local-message: send accepted (claude 2.1.334) for local:" + PROJECT in log
    for artifact in (inbox[0], json.dumps(receipt), log, json.dumps(response), path.read_text()):
        assert TOKEN not in artifact and '"auth"' not in artifact


@pytest.mark.parametrize("mode, state, code", [("hold", "held", 4), ("refuse", "refused", 3)])
def test_a_holding_or_refusing_session_still_gets_the_line_and_its_receipt_is_reported(
        agent, sessions, capsys, mode, state, code, monkeypatch):
    """Charter: Inbound policy -- sent anyway; held exits 4 with no resend, refused exits 3."""
    session = sessions.start(mode)
    record_for(agent, session)
    response = exchange(REQUEST)
    assert response["state"] == state and (response.get("reason") == "inbound_policy") == (mode == "refuse")
    receipt = json.loads((agent.receipts / (response["id"] + ".json")).read_text())
    assert receipt["local_claude"]["status"] == state
    assert len([line for line in sessions.lines(session) if line]) == 1
    assert "send %s (claude" % state in capsys.readouterr().err
    # The client: exit 4 never resends, exit 3 names the refusal.
    monkeypatch.setattr(broker, "_broker_channel", _canned(response))
    with pytest.raises(typer.Exit) as err:
        broker.send_delegated(PROJECT, "text", 0, False)
    assert err.value.exit_code == code
    out = capsys.readouterr()
    assert ("do not resend" in out.out) if mode == "hold" else ("crossSessionInbound" in out.err)


@pytest.mark.parametrize("mode", ["hold-child", "hold-wrong-from"])
def test_a_forged_status_receipt_is_ignored(agent, sessions, capsys, mode):
    """A receipt counts only from the session's own PID and naming its own socket, both at once.

    hold-child: the right ``from``, sent by another process.  hold-wrong-from:
    sent by the session's process, naming another socket.
    """
    session = sessions.start(mode)
    record_for(agent, session)
    response = exchange(REQUEST)
    assert response["state"] == "accepted" and set(response) == {"state", "id"}, response
    assert json.loads((agent.receipts / (response["id"] + ".json")).read_text())["local_claude"]["status"] == "accepted"
    assert len([line for line in sessions.lines(session) if line]) == 1


def _socks_of_length(root, length):
    """A private ``cc-socks`` directory whose path is exactly *length* bytes."""
    pad = length - len(str(root)) - len("/") - len("/cc-socks")
    assert pad > 0
    directory = root / ("d" * pad) / "cc-socks"
    directory.mkdir(parents=True, mode=0o700)
    directory.parent.chmod(0o700)
    assert len(os.fsencode(str(directory))) == length
    return directory


@pytest.mark.parametrize("length, state", [(88, "held"), (92, "accepted")])
def test_a_long_socket_directory_still_gets_a_status_socket_or_says_why_not(
        agent, sessions, short_root, capsys, length, state):
    """``s-<hex8>.sock`` fits beside a session socket in an 88-byte directory, where a longer name would not.

    At 92 bytes the session's own ``<pid>.sock`` still fits but no status
    socket does: the line goes without ``from``, and the log says why.
    """
    socks = _socks_of_length(short_root, length)
    assert len(os.fsencode(str(socks))) + len("/sucoder-0123456789abcdef.sock") > cs.SOCKET_PATH_MAX
    session = sessions.start("hold", socks=socks)
    assert len(os.fsencode(session.socket)) <= cs.SOCKET_PATH_MAX
    record_for(agent, session)
    capsys.readouterr()
    response = exchange(REQUEST)
    assert response["state"] == state, response
    [line] = [json.loads(line) for line in sessions.lines(session) if line]
    log = capsys.readouterr().err
    if state == "held":
        assert re.fullmatch(r"uds:%s/s-[0-9a-f]{8}\.sock" % re.escape(str(socks)), line["from"])
        assert sorted(os.listdir(socks)) == [os.path.basename(session.socket)]
    else:
        assert "from" not in line
        assert "no status socket (status_socket_path_too_long)" in log


def test_the_status_socket_name_is_never_a_session_socket_name(short_root):
    for _ in range(50):
        status = cs._StatusSocket(str(short_root / "1234.sock"))
        try:
            name = os.path.basename(status.path)
            assert re.fullmatch(r"s-[0-9a-f]{8}\.sock", name)
            assert stat.S_IMODE(os.lstat(status.path).st_mode) == 0o600
            assert not re.fullmatch(r"[0-9]+(?:-[0-9a-f]{8})?\.sock", name)
            assert not re.fullmatch(r"(\d+(-[0-9a-f]{8})?|[0-9a-f]{1,16})\.sock", name)  # Claude's shape, 2.1.334
        finally:
            status.close()
        assert not os.path.exists(status.path)


def test_a_reused_pid_at_delivery_is_absent_and_nothing_is_written(agent, sessions, monkeypatch):
    """Charter: Target resolution -- the writing connection rechecks the start time.

    Between resolution and the write the PID now belongs to a process with
    another start time (it answers the same ``<pid>.sock``): nothing is written.
    """
    session = sessions.start()
    record_for(agent, session)
    resolve, real_start = cs.live_sessions, cs.process_start

    def then_reused(*args, **kwargs):
        found = resolve(*args, **kwargs)
        monkeypatch.setattr(cs, "process_start", lambda pid: "1" if pid == session.pid else real_start(pid))
        return found

    monkeypatch.setattr(cs, "live_sessions", then_reused)
    assert exchange(REQUEST) == {"state": "absent"}
    time.sleep(0.3)
    assert not any(sessions.lines(session)) and not list(agent.receipts.iterdir())


@pytest.mark.parametrize("same_tick", [False, True])
def test_an_impostor_socket_at_delivery_is_absent_and_gets_nothing(agent, sessions, monkeypatch, same_tick):
    """The writing connection's SO_PEERCRED must be the session's: a socket swapped in after resolution gets nothing.

    ``same_tick``: the impostor started in the same clock tick as the session,
    so only the PID tells them apart (start times have a 10 ms granularity).
    """
    victim, impostor = sessions.start(), sessions.start()
    _, record = record_for(agent, victim)
    resolve, real_start = cs.live_sessions, cs.process_start

    def then_swapped(*args, **kwargs):
        found = resolve(*args, **kwargs)
        os.unlink(victim.socket)
        os.rename(impostor.socket, victim.socket)
        if same_tick:
            monkeypatch.setattr(cs, "process_start", lambda pid: record["proc_start"] if pid == impostor.pid
                                else real_start(pid))
        return found

    monkeypatch.setattr(cs, "live_sessions", then_swapped)
    assert exchange(REQUEST) == {"state": "absent"}
    time.sleep(0.3)
    assert not any(sessions.lines(impostor)) and not any(sessions.lines(victim))


def test_a_record_whose_cwd_is_elsewhere_is_ignored_even_with_a_matching_transcript(agent, sessions, capsys):
    """``validate``'s cwd check alone: the transcript path is consistent with the other cwd."""
    session = sessions.start()
    path, record = record_for(agent, session)
    elsewhere = str(agent.home / "projects" / "Hold_agent")
    config = record["config_dir"]
    transcript = os.path.join(config, "projects", reply_probe.encode_project(elsewhere), record["session_id"] + ".jsonl")
    _rewrite(path, dict(record, cwd=elsewhere, transcript_path=transcript))
    assert cs._transcript_problem(dict(record, cwd=elsewhere, transcript_path=transcript)) is None
    capsys.readouterr()
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "absent"}
    assert "ignored claude record (record_cwd)" in capsys.readouterr().err


IMPORT_GUARD = r"""
import importlib.abc, json, os, pwd, sys
from types import SimpleNamespace
from sucoder import local_message_broker as broker
home, real = sys.argv[1], pwd.getpwuid
pwd.getpwuid = lambda uid: SimpleNamespace(pw_name=real(uid).pw_name, pw_dir=home, pw_uid=uid, pw_gid=0)

class Deny(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] == "sucoder":
            raise ImportError("imported after the privilege drop: " + name)

sys.meta_path.insert(0, Deny())
request = {"project": "Foo_agent", "text": "x", "dry_run": False}
print(json.dumps(broker._send(os.getuid() + 1, frozenset({"Foo_agent"}), request)))
"""


def test_an_absent_send_imports_no_sucoder_module_after_startup(tmp_path):
    """The issue 160 root test's worker drops to an account that cannot read SuCoder's source tree."""
    from sucoder import child_python

    (tmp_path / "projects" / PROJECT).mkdir(parents=True)
    run = subprocess.run(child_python.argv(IMPORT_GUARD, str(tmp_path)), capture_output=True, text=True,
                         timeout=60)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == {"state": "absent"}
    assert "imported after" not in run.stderr and "harness_scan_failed" not in run.stderr


def test_the_harness_scan_is_only_a_diagnostic(agent, monkeypatch, capsys):
    """Item 1 of PR 169 round 1: a scan that cannot run (here, any exception) leaves a plain absent."""
    for error in (ModuleNotFoundError("No module named 'sucoder.attention'"), RuntimeError("boom"), KeyError("x")):
        def broken(*args, **kwargs):
            raise error
        monkeypatch.setattr(cs, "project_harnesses", broken)
        capsys.readouterr()
        assert exchange(REQUEST) == {"state": "absent"}
        assert "send absent (harness_scan_failed)" in capsys.readouterr().err
    # Nothing the scan needs is imported on first use, after a privilege drop.
    assert cs.attention.scan_local_launches and cs.reply_probe.encode_project and cs.child_python.module_argv


@pytest.mark.parametrize("mode", ["hang", "talk"])
def test_an_acknowledgement_lost_after_the_write_is_unknown_and_never_resent(agent, sessions, monkeypatch, capsys,
                                                                             mode):
    """Charter: Uncertain delivery -- unknown, never resent, and for Claude a receipt marked unknown."""
    monkeypatch.setattr(cs, "CLOSE_TIMEOUT", 0.5)
    session = sessions.start(mode)
    record_for(agent, session)
    response = exchange(REQUEST)
    assert response["state"] == "unknown" and broker.replies.valid_message_id(response["id"])
    assert response["recorded"] is True
    time.sleep(0.6 if mode == "hang" else 0.2)
    assert len([line for line in sessions.lines(session) if line]) == 1
    receipt = json.loads((agent.receipts / (response["id"] + ".json")).read_text())
    assert receipt["local_claude"]["status"] == "unknown" and receipt["frame"].startswith(
        "[message %s " % response["id"])
    assert "send unknown (claude" in capsys.readouterr().err
    # The client names the ID and the lookup that can settle it, and exits 3.
    monkeypatch.setattr(broker, "_broker_channel", _canned(response))
    with pytest.raises(typer.Exit) as err:
        broker.send_delegated(PROJECT, "text", 0, False)
    assert err.value.exit_code == 3
    text = capsys.readouterr().err
    assert "do not resend" in text and "peek --reply local:" + response["id"] in text


def test_an_unknown_claude_delivery_is_settled_by_peek_from_the_transcript(agent, sessions, monkeypatch):
    """The receipt of an unknown send answers from the transcript: only this broker's peer entry is a delivery."""
    monkeypatch.setattr(cs, "CLOSE_TIMEOUT", 0.3)
    session = sessions.start("hang")
    _, record = record_for(agent, session)
    response = exchange(REQUEST)
    assert response["state"] == "unknown"
    msg_id = response["id"]
    entry = json.loads((agent.receipts / (msg_id + ".json")).read_text())
    binding, line = entry["local_claude"], entry["frame"]
    transcript = Path(record["transcript_path"])
    transcript.parent.mkdir(parents=True)
    transcript.parent.parent.chmod(0o700)
    query = {"operation": "reply", "id": msg_id}
    assert exchange(query) == {"state": "no_reply"}  # no transcript yet
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(entry["sent_epoch"] + 1))

    def delivered(pid, start):
        return {"type": "user", "isMeta": True, "timestamp": stamp,
                "origin": {"kind": "peer", "from": "unknown", "verifiedPeerPid": pid, "verifiedPeerProcStart": start},
                "message": {"role": "user", "content": PREAMBLE + line + SUFFIX}}

    answer = {"type": "assistant", "timestamp": stamp, "message": {
        "role": "assistant", "content": [{"type": "text", "text": "REPLY %s: settled" % msg_id}],
        "stop_reason": "end_turn"}}
    # A peer entry of another process (another broker, or a forger): not this delivery.
    transcript.write_bytes(jsonl(delivered(binding["sender_pid"] + 1, binding["sender_start"]), answer))
    assert exchange(query) == {"state": "no_reply"}
    transcript.write_bytes(jsonl(delivered(binding["sender_pid"], binding["sender_start"])))
    assert exchange(query) == {"state": "no_reply"}  # delivered, no reply yet
    transcript.write_bytes(jsonl(delivered(binding["sender_pid"], binding["sender_start"]), answer))
    assert exchange(query) == {"state": "replied", "reply": "settled"}


def test_a_codex_unknown_is_unchanged(agent, monkeypatch, capsys):
    """Codex unchanged: an uncertain Codex delivery saves no receipt and the client offers no lookup."""
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: [{"run": "r", "thread": "t", "cwd": "c"}])

    def lost(*args):
        raise broker.RemoteError("the reply was lost after sending")

    monkeypatch.setattr(local_messages, "_deliver", lost)
    response = exchange(REQUEST)
    assert set(response) == {"state", "id"} and response["state"] == "unknown"
    assert not list(agent.receipts.iterdir())
    monkeypatch.setattr(broker, "_broker_channel", _canned(response))
    with pytest.raises(typer.Exit):
        broker.send_delegated(PROJECT, "text", 0, False)
    text = capsys.readouterr().err
    assert "Local delivery unknown for " + response["id"] in text and "peek --reply" not in text


def test_the_timeouts_fit_inside_the_broker_units_runtime():
    """RuntimeMaxSec=25s: the worst case of one Claude send leaves 3 s for Codex discovery and the receipt."""
    unit = (Path(__file__).resolve().parents[1] / "examples" / "local-message-broker"
            / "sucoder-local-message@.service").read_text()
    assert "RuntimeMaxSec=25s" in unit
    worst = (broker.ADMISSION_TIMEOUT + cs.RESOLVE_BUDGET + cs.CONNECT_TIMEOUT
             + cs.CONNECT_TIMEOUT + cs.CLOSE_TIMEOUT + cs.STATUS_WAIT)
    assert worst <= 22 and cs.CLOSE_TIMEOUT >= 12


def test_a_session_gone_before_the_write_is_absent_and_nothing_is_written(agent, sessions, monkeypatch):
    session = sessions.start()
    record_for(agent, session)
    resolve = cs.live_sessions

    def then_gone(*args, **kwargs):
        found = resolve(*args, **kwargs)
        session.proc.kill()
        session.proc.wait()
        return found

    monkeypatch.setattr(cs, "live_sessions", then_gone)
    assert exchange(REQUEST) == {"state": "absent"}


def test_a_codex_conversation_beside_a_claude_session_is_ambiguous(agent, sessions, monkeypatch, capsys):
    session = sessions.start()
    record_for(agent, session)
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: [{"run": "r", "thread": "t"}])
    monkeypatch.setattr(local_messages, "_deliver", lambda *a: pytest.fail("delivered to one of two"))
    assert exchange(REQUEST) == {"state": "ambiguous"}
    assert capsys.readouterr().err == (
        f"sucoder-local-message: send ambiguous (codex=1 claude=1 codex_runs=1) for local:{PROJECT}\n"
    )
    assert not any(sessions.lines(session))


def test_admission_precedes_any_claude_record(agent, sessions, monkeypatch):
    """Charter: Admission, for Claude targets (unit form; CI runs it with real UIDs)."""
    session = sessions.start()
    record_for(agent, session)
    read = broker._read_frame
    monkeypatch.setattr(cs, "live_sessions", lambda *a, **k: pytest.fail("looked up a record"))
    monkeypatch.setattr(broker, "_read_frame", lambda *a: pytest.fail("read a request from an unadmitted caller"))
    server, client = socket.socketpair()
    with server, client:
        broker.serve_connection(server, os.getuid() + 1, PROJECTS)
        assert read(client, 3) == {"state": "denied"}
    assert not any(sessions.lines(session))


def test_an_unlisted_project_is_refused_before_any_record(agent, sessions, monkeypatch):
    session = sessions.start()
    record_for(agent, session)
    monkeypatch.setattr(cs, "live_sessions", lambda *a, **k: pytest.fail("looked up a record"))
    assert exchange(REQUEST, projects=frozenset({"Other_agent"})) == {"state": "refused"}


# ----------------------------------------------------------------- what is visibly running

def _fake_proc(root, procs):
    for pid, (cwd, argv) in procs.items():
        base = root / str(pid)
        base.mkdir(parents=True)
        (base / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (base / "cwd").symlink_to(cwd)
    return root


def test_project_harnesses_sees_wrapped_and_exec_style_launches(tmp_path):
    project = tmp_path / "projects" / PROJECT
    project.mkdir(parents=True)
    me = pwd.getpwuid(os.getuid()).pw_name
    wrapped = "cd %s || exit 1; umask 0007; agy --flag" % project
    proc = _fake_proc(tmp_path / "proc", {
        101: (str(tmp_path), ["bash", "-c", wrapped]),
        102: (str(project), ["/opt/bin/gemini", "x"]),
        103: (str(tmp_path), ["/usr/bin/codex"]),
        104: (str(project), ["/usr/bin/python3", "x"]),
    })
    assert cs.project_harnesses(str(project), me, os.getuid(), proc_root=str(proc)) == {"agy", "gemini"}


def test_an_unsupported_harness_is_named_never_no_loaded_codex(agent, monkeypatch, capsys):
    """Charter: Unsupported harness."""
    monkeypatch.setattr(cs, "project_harnesses", lambda *a, **k: {"agy"})
    response = exchange(REQUEST)
    assert response == {"state": "unavailable", "reason": "unsupported_harness", "harness": "agy"}
    assert exchange(dict(REQUEST, dry_run=True)) == response
    monkeypatch.setattr(broker, "_broker_channel", _canned(response))
    with pytest.raises(typer.Exit) as err:
        broker.send_delegated(PROJECT, "text", 0, False)
    assert err.value.exit_code == 3
    text = capsys.readouterr().err
    assert "Antigravity (agy)" in text and "No loaded" not in text and "Codex conversations" not in text


@pytest.mark.parametrize("reason", ["clear", "prompt_input_exit"])
def test_session_end_retires_the_record_until_the_next_session_start(agent, sessions, monkeypatch, capsys, reason):
    """Between SessionEnd and the next SessionStart (or the exit) the record is retired, not missing."""
    session = sessions.start()
    path, record = record_for(agent, session)
    hook("SessionEnd", path.parent, agent.project(), pid=session.pid, sock=session.socket,
         sid=record["session_id"], reason=reason)
    assert json.loads(path.read_text())["retired"] is True
    capsys.readouterr()
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "absent"}
    assert "ignored claude record (record_retired)" in capsys.readouterr().err
    monkeypatch.setattr(cs, "project_harnesses", lambda *a, **k: {"claude"})
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "absent", "reason": "no_usable_record"}
    hook("SessionStart", path.parent, agent.project(), pid=session.pid, sock=session.socket,
         sid="00000000-0000-4000-8000-000000000bbb")
    assert "retired" not in json.loads(path.read_text())
    assert exchange(dict(REQUEST, dry_run=True)) == {"state": "would_send"}


@pytest.mark.parametrize("damage", ["not_live", "unsafe_directory", "unreadable"])
def test_ignored_records_give_the_neutral_reason_not_missing_hooks(agent, sessions, monkeypatch, capsys, damage):
    session = sessions.start()
    path, _ = record_for(agent, session)
    if damage == "not_live":
        session.proc.kill()
        session.proc.wait()
    elif damage == "unsafe_directory":
        path.parent.chmod(0o750)
    else:
        monkeypatch.setattr(cs, "RESOLVE_BUDGET", -1)
    monkeypatch.setattr(cs, "project_harnesses", lambda *a, **k: {"claude"})
    try:
        response = exchange(dict(REQUEST, dry_run=True))
    finally:
        path.parent.chmod(0o700)
    assert response == {"state": "absent", "reason": "no_usable_record"}
    monkeypatch.setattr(broker, "_broker_channel", _canned(response))
    with pytest.raises(typer.Exit) as err:
        broker.send_delegated(PROJECT, "text", 0, False)
    assert err.value.exit_code == 1
    text = capsys.readouterr().err
    assert "No usable session record" in text and "session hooks" not in text


def test_a_claude_session_without_hooks_is_absent_for_missing_session_hooks(agent, monkeypatch, capsys):
    """Charter 0: an operator --settings replaces SuCoder's hooks; the reason names them."""
    monkeypatch.setattr(cs, "project_harnesses", lambda *a, **k: {"claude"})
    response = exchange(REQUEST)
    assert response == {"state": "absent", "reason": "missing_session_hooks"}
    monkeypatch.setattr(broker, "_broker_channel", _canned(response))
    with pytest.raises(typer.Exit) as err:
        broker.send_delegated(PROJECT, "text", 0, False)
    assert err.value.exit_code == 1
    assert "session hooks" in capsys.readouterr().err


@pytest.mark.parametrize("state, code, needle", [
    ({"state": "absent"}, 1, "No live local session"),
    ({"state": "ambiguous"}, 1, "Multiple live local sessions"),
    ({"state": "unavailable"}, 3, "Local messaging unavailable"),
    ({"state": "unavailable", "reason": "unsupported_harness", "harness": "rm -rf"}, 3, "could not resolve"),
])
def test_client_text_is_harness_neutral(state, code, needle, monkeypatch, capsys):
    monkeypatch.setattr(broker, "_broker_channel", _canned(state))
    with pytest.raises(typer.Exit) as err:
        broker.send_delegated(PROJECT, "text", 0, False)
    assert err.value.exit_code == code
    text = capsys.readouterr().err
    assert needle in text and "Codex conversations" not in text


def _canned(response):
    from contextlib import contextmanager

    @contextmanager
    def channel():
        left, right = socket.socketpair()
        with left, right:
            broker._write_frame(right, response)
            right.shutdown(socket.SHUT_WR)
            yield left

    return channel


# ----------------------------------------------------------------- replies

ID = "0123abcd"
WHO = "coordinator@host"
WHEN = "2026-12-02 12:00 UTC"
LINE = frame("please review", WHO, WHEN, ID)
SENT = 1796210000.0


def _stamp(offset):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(SENT + offset)) + ".000Z"


def peer(text, pid, start, offset=1, kind="peer"):
    return {"type": "user", "isMeta": True, "promptSource": "system", "turnOrigin": "peer",
            "origin": {"kind": kind, "from": "unknown", "verifiedPeerPid": pid, "verifiedPeerProcStart": start},
            "message": {"role": "user", "content": PREAMBLE + text + SUFFIX}, "timestamp": _stamp(offset)}


def said(text, offset=2, end=True):
    return {"type": "assistant", "timestamp": _stamp(offset),
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}],
                        "stop_reason": "end_turn" if end else None}}


def jsonl(*entries):
    return "".join(json.dumps(e) + "\n" for e in entries).encode()


def test_strict_peer_reading_takes_only_the_brokers_own_delivery():
    """Charter: Correlated reply (reader): the peer entry with the broker's PID and start time."""
    me = {"pid": 4242, "start": "777"}
    header = frame_header(WHO, WHEN, ID)

    def read(*entries):
        return reply_probe.read_transcript(jsonl(*entries), "claude", ID, header, SENT, expected_frame=LINE,
                                           expected_peer=me)

    enqueue = {"type": "queue-operation", "operation": "enqueue", "content": LINE, "timestamp": _stamp(0.5)}
    tools = {"type": "tools-used", "timestamp": _stamp(1.5)}
    cost = {"type": "cost-state", "timestamp": _stamp(1.6)}
    good = read(enqueue, peer(LINE, 4242, "777"), tools, cost, said("REPLY %s: done" % ID))
    assert good == {"status": "replied", "reply": "done", "source": "transcript"}
    # Another process (a forged sender), another start time, a typed copy: never the delivery.
    assert read(peer(LINE, 4243, "777"), said("REPLY %s: forged" % ID))["status"] == "absent"
    assert read(peer(LINE, 4242, "778"), said("REPLY %s: forged" % ID))["status"] == "absent"
    typed = {"type": "user", "message": {"role": "user", "content": LINE}, "timestamp": _stamp(1)}
    assert read(typed, said("REPLY %s: forged" % ID))["status"] == "absent"
    # The frame must be the whole second line, not a prefix of it.
    assert read(peer(LINE + " and more", 4242, "777"), said("REPLY %s: x" % ID))["status"] == "absent"
    # Another peer message after ours closes the window before its reply.
    other = peer("[message 99999999 from x via sucoder, now] hi", 5, "1", offset=1.5)
    assert read(peer(LINE, 4242, "777"), other, said("REPLY %s: late" % ID))["status"] == "seen"
    # An unknown entry after the delivery is drift: unrecognized, never a guess.
    assert read(peer(LINE, 4242, "777"), {"type": "brand-new", "timestamp": _stamp(1.5)},
                said("REPLY %s: x" % ID))["status"] == "unrecognized"
    # Mid-turn delivery is wrapped with another fixed preamble.
    mid = peer(LINE, 4242, "777")
    mid["message"]["content"] = "Another Claude session sent a message while you were working:\n" + LINE
    assert read(mid, said("REPLY %s: done" % ID))["status"] == "replied"


def test_peer_entries_leave_the_typed_delivery_reader_as_it_was():
    header = frame_header(WHO, WHEN, ID)
    typed = {"type": "user", "message": {"role": "user", "content": LINE}, "timestamp": _stamp(1)}
    data = jsonl(typed, said("REPLY %s: typed" % ID))
    assert reply_probe.read_transcript(data, "claude", ID, header, SENT)["status"] == "replied"
    # A peer message after the typed delivery is another input: the window closes.
    later = jsonl(typed, peer("[message 99999999 from x via sucoder, now] hi", 5, "1"), said("REPLY %s: x" % ID))
    assert reply_probe.read_transcript(later, "claude", ID, header, SENT)["status"] == "seen"
    assert reply_probe.claude_events({"type": "user", "isMeta": True, "message": {"content": "x"}}) == []
    assert reply_probe.claude_events({"type": "tools-used"}) == [] and reply_probe.claude_events(
        {"type": "cost-state"}) == []


@pytest.fixture
def claude_receipt(agent):
    config = agent.home / ".claude"
    project = agent.project()
    sid = "00000000-0000-4000-8000-0000000000aa"
    transcript = config / "projects" / reply_probe.encode_project(project) / (sid + ".jsonl")
    transcript.parent.mkdir(parents=True)
    (config / "projects").chmod(0o700)
    config.chmod(0o775)  # as on vantage: the trusted root is projects/, below it
    entry = {"id": ID, "sent_epoch": SENT, "sent_at": "x", "frame": LINE, "header": frame_header(WHO, WHEN, ID),
             "recipient": {"mirror": "local:" + PROJECT}, "account": "coordinator", "local_broker_uid": os.getuid(),
             "local_claude": {"pid": 77, "proc_start": "1", "session_id": sid, "transcript_path": str(transcript),
                              "config_dir": str(config), "socket": "/x/cc-socks/77.sock", "cwd": project,
                              "version": "2.1.334", "sender_pid": 4242, "sender_start": "777", "status": "accepted"}}
    broker._save_receipt(ID, entry)
    return SimpleNamespace(transcript=transcript, entry=entry, config=config)


def test_peek_reply_returns_exactly_the_tagged_line_of_the_brokers_delivery(claude_receipt, monkeypatch):
    """Charter: Correlated reply (unit form): ``peek --reply local:ID`` through the broker."""
    monkeypatch.setattr(local_messages, "broker_answer", lambda *a, **k: pytest.fail("Codex reader used"))
    query = {"operation": "reply", "id": ID}
    assert exchange(query) == {"state": "no_reply"}  # no transcript yet: nothing taken in
    claude_receipt.transcript.write_bytes(jsonl(said("earlier", offset=-100)))
    assert exchange(query) == {"state": "no_reply"}
    claude_receipt.transcript.write_bytes(jsonl(said("earlier", offset=-100), peer(LINE, 4242, "777"),
                                                said("REPLY %s: reviewed\nmore text" % ID)))
    assert exchange(query) == {"state": "replied", "reply": "reviewed"}
    assert exchange(query, uid=os.getuid() + 1) == {"state": "denied"}
    assert exchange(query, projects=frozenset({"Other_agent"})) == {"state": "not_found"}


def _padding(count, offset, size=900):
    """Known entries that matter to nobody, *size* bytes of text each."""
    return [{"type": "system", "content": "p" * size, "timestamp": _stamp(offset)} for _ in range(count)]


@pytest.mark.parametrize("inside", [True, False])
def test_a_clipped_transcript_answers_only_when_the_window_holds_the_delivery(claude_receipt, monkeypatch,
                                                                              capsys, inside):
    """A transcript over the read budget is read as its newest bytes (PR 165)."""
    monkeypatch.setattr(local_messages, "BROKER_ROLLOUT_BYTES", 32 * 1024)
    monkeypatch.setattr(local_messages, "BROKER_ROLLOUT_METADATA_BYTES", 4 * 1024)
    old = _padding(80, -100)  # about 72 KiB from before the send
    delivery = [peer(LINE, 4242, "777", offset=1)]
    if inside:
        entries = old + delivery + _padding(3, 1.5) + [said("REPLY %s: reviewed" % ID)]
    else:
        entries = old + delivery + _padding(80, 1.5) + [said("REPLY %s: reviewed" % ID)]
    claude_receipt.transcript.write_bytes(jsonl(*entries))
    assert claude_receipt.transcript.stat().st_size > local_messages.BROKER_ROLLOUT_BYTES
    capsys.readouterr()
    response = exchange({"operation": "reply", "id": ID})
    if inside:
        assert response == {"state": "replied", "reply": "reviewed"}
    else:
        assert response == {"state": "unavailable"}
        assert "reply unavailable (clipped_window:claude)" in capsys.readouterr().err
    # The same transcript within the budget answers either way.
    monkeypatch.setattr(local_messages, "BROKER_ROLLOUT_BYTES", 8 * 1024 * 1024)
    assert exchange({"operation": "reply", "id": ID}) == {"state": "replied", "reply": "reviewed"}


@pytest.mark.parametrize("damage", ["group_writable_projects", "foreign_sender", "linked_transcript",
                                    "drift", "binding"])
def test_an_unsafe_or_unproven_claude_reply_never_reaches_the_caller(claude_receipt, damage, capsys):
    claude_receipt.transcript.write_bytes(jsonl(peer(LINE, 4242, "777"), said("REPLY %s: reviewed" % ID)))
    expected = {"state": "unavailable"}
    if damage == "group_writable_projects":
        (claude_receipt.config / "projects").chmod(0o770)
    elif damage == "foreign_sender":
        claude_receipt.transcript.write_bytes(jsonl(peer(LINE, 1, "777"), said("REPLY %s: forged" % ID)))
        expected = {"state": "no_reply"}
    elif damage == "linked_transcript":
        real = claude_receipt.transcript.with_name("real.jsonl")
        claude_receipt.transcript.rename(real)
        claude_receipt.transcript.symlink_to(real.name)
    elif damage == "drift":
        claude_receipt.transcript.write_bytes(jsonl(peer(LINE, 4242, "777"), {"type": "brand-new"},
                                                    said("REPLY %s: reviewed" % ID)))
    else:
        entry = dict(claude_receipt.entry)
        entry["local_claude"] = dict(entry["local_claude"], transcript_path="/etc/passwd")
        broker._save_receipt(ID, entry)
    assert exchange({"operation": "reply", "id": ID}) == expected
    if expected["state"] == "unavailable":
        reason = {"group_writable_projects": "unsafe_copy:claude", "linked_transcript": "unsafe_copy:claude",
                  "drift": "transcript_shape:after_delivery", "binding": "lookup"}[damage]
        assert "reply unavailable (%s)" % reason in capsys.readouterr().err


def test_resume_of_a_claude_receipt_is_an_explicit_unavailable(claude_receipt, monkeypatch):
    from sucoder import local_resume

    monkeypatch.setattr(local_resume, "resume", lambda *a, **k: pytest.fail("resume tried a Claude receipt"))
    response = exchange({"operation": "resume", "id": ID, "dry_run": False})
    assert response["state"] == "unavailable" and response["reason"] == "claude_session"


# ----------------------------------------------------------------- versions

def _run_copy(path, version=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(shutil.which("sleep"), path)
    if version is not None:
        (path.parent.parent / "package.json").write_text(
            json.dumps({"name": "@anthropic-ai/claude-code", "version": version}))
    proc = subprocess.Popen([str(path), "30"])
    deadline = time.monotonic() + 5
    while os.readlink("/proc/%d/exe" % proc.pid) != str(path) and time.monotonic() < deadline:
        time.sleep(0.05)
    return proc


def test_the_version_comes_from_the_running_executable(tmp_path):
    """Charter: Version tracking -- native installer path and npm package layout."""
    native = tmp_path / "claude" / "versions" / "2.1.334"
    npm = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    found = []
    for path, version in ((native, None), (npm, "2.1.335")):
        proc = _run_copy(path, version)
        try:
            found.append(cs.claude_version(proc.pid))
        finally:
            proc.kill()
            proc.wait()
    assert found == ["2.1.334", "2.1.335"]
    assert cs.claude_version(os.getpid()) is None


def test_an_npm_update_under_a_running_session_keeps_the_recorded_version(tmp_path):
    """PR 169 round 1 item 2: a replaced ``claude.exe`` is ``(deleted)``; its new package.json is not its version."""
    npm = tmp_path / "pkg" / "bin" / "claude.exe"
    native = tmp_path / "claude" / "versions" / "2.1.334"
    old, versioned = _run_copy(npm, "2.1.335"), _run_copy(native)
    try:
        npm.unlink()
        shutil.copy2(shutil.which("sleep"), npm)
        (npm.parent.parent / "package.json").write_text(
            json.dumps({"name": "@anthropic-ai/claude-code", "version": "2.1.336"}))
        native.unlink()
        assert os.readlink("/proc/%d/exe" % old.pid).endswith(" (deleted)")
        assert cs.claude_version(old.pid) is None
        assert cs.claude_version(versioned.pid) == "2.1.334"  # a versioned path still names what runs
    finally:
        for proc in (old, versioned):
            proc.kill()
            proc.wait()


@pytest.mark.parametrize("package", ["list", "fifo", "oversized", "link"])
def test_an_odd_package_json_is_no_version_and_never_blocks(tmp_path, package):
    """PR 169 round 1 items 1 and 7: a non-object, a FIFO, an oversized file or a link next to claude.exe."""
    npm = tmp_path / "pkg" / "bin" / "claude.exe"
    target = npm.parent.parent / "package.json"
    proc = _run_copy(npm)
    try:
        if package == "list":
            target.write_text("[]")
        elif package == "fifo":
            os.mkfifo(str(target))
        elif package == "oversized":
            target.write_text(json.dumps({"name": "@anthropic-ai/claude-code", "version": "2.1.335",
                                          "pad": "x" * cs.PACKAGE_LIMIT}))
        else:
            real = tmp_path / "real.json"
            real.write_text(json.dumps({"name": "@anthropic-ai/claude-code", "version": "2.1.335"}))
            target.symlink_to(real)
        result = []
        worker = Thread(target=lambda: result.append(cs.claude_version(proc.pid)), daemon=True)
        worker.start()
        worker.join(5)
        assert not worker.is_alive(), "claude_version blocked"
        assert result == [None]
    finally:
        proc.kill()
        proc.wait()


# ----------------------------------------------------------------- launch settings

def _session_settings(argv):
    assert argv.count("--settings") == 1
    return json.loads(argv[argv.index("--settings") + 1])


@pytest.mark.parametrize("attention, auth", [(False, False), (True, False), (False, True), (True, True)])
def test_a_project_launch_of_claude_adds_accept_and_the_session_hooks(tmp_path, monkeypatch, attention, auth):
    """Charter: Inbound policy -- project launches pass ``crossSessionInbound: accept``, independent of attention."""
    from sucoder.config import AgentLauncher, AttentionConfig, CredentialConfig
    from sucoder.executor import CommandResult
    from tests.test_mirror import build_manager

    manager = build_manager(tmp_path)
    ctx = manager.context_for("sample")
    manager.ensure_clone(ctx)
    ctx.settings.agent_launcher = AgentLauncher(command=["claude"])
    manager.config.attention = AttentionConfig(hooks=attention)
    if auth:
        manager.config.credentials["anthropic"] = CredentialConfig(pass_entry="anthropic.com/apikey")
    monkeypatch.setattr(manager, "_compose_context_prelude", lambda _ctx: "")
    calls = []
    monkeypatch.setattr(manager.executor, "run_agent", lambda *a, **kw: (calls.append(list(a[0])), CommandResult(
        requested_args=list(a[0]), executed_args=list(a[0]), stdout="", stderr="", returncode=0))[1])
    records = (str(tmp_path / "h/.sucoder-project-state/host/state/claude/s/sessions"), str(tmp_path / "proj"))
    manager.launch_agent(ctx, sync=False, auth_override="apikey" if auth else None, claude_session_records=records)
    settings = _session_settings(calls[-1])
    assert settings["crossSessionInbound"] == "accept"
    expected = cs.settings(*records)["hooks"]
    for event in ("SessionStart", "SessionEnd"):
        assert expected[event][0] in settings["hooks"][event]
        assert len(settings["hooks"][event]) == (2 if attention else 1)
    assert ("apiKeyHelper" in settings) == auth
    command = expected["SessionStart"][0]["hooks"][0]["command"]
    assert "sucoder.claude_sessions" in command and shlex_words(command)[-3:] == ["hook", *records]


def shlex_words(command):
    import shlex

    return shlex.split(command)


@pytest.mark.parametrize("command", [["claude", "--settings", "mine.json"], ["claude", "--settings={}"]])
def test_operator_settings_get_no_session_hooks(tmp_path, monkeypatch, caplog, command):
    from sucoder.config import AgentLauncher
    from sucoder.executor import CommandResult
    from tests.test_mirror import build_manager

    manager = build_manager(tmp_path)
    ctx = manager.context_for("sample")
    manager.ensure_clone(ctx)
    ctx.settings.agent_launcher = AgentLauncher(command=list(command))
    monkeypatch.setattr(manager, "_compose_context_prelude", lambda _ctx: "")
    calls = []
    monkeypatch.setattr(manager.executor, "run_agent", lambda *a, **kw: (calls.append(list(a[0])), CommandResult(
        requested_args=list(a[0]), executed_args=list(a[0]), stdout="", stderr="", returncode=0))[1])
    manager.launch_agent(ctx, sync=False, claude_session_records=("/r/.sucoder-project-state/x/sessions", "/p"))
    argv = calls[-1]
    assert "crossSessionInbound" not in " ".join(argv)
    assert command[-1] in argv and "missing session hooks" in caplog.text


def test_a_remote_launch_or_another_harness_gets_no_session_hooks():
    from sucoder.config import AgentType
    from sucoder.mirror import MirrorManager

    manager = MirrorManager.__new__(MirrorManager)
    manager._detected_agent_type = AgentType.CLAUDE
    manager._claude_session_records = ("/r/.sucoder-project-state/h/state/claude/s/sessions", "/p")
    assert manager._with_claude_session_hooks(SimpleNamespace(is_remote=True), ["claude"], False) == ["claude"]
    local = manager._with_claude_session_hooks(SimpleNamespace(is_remote=False), ["claude"], False)
    assert json.loads(local[2])["crossSessionInbound"] == "accept"
    for other in (AgentType.AGY, AgentType.CODEX, AgentType.GEMINI):
        manager._detected_agent_type = other
        assert manager._with_claude_session_hooks(SimpleNamespace(is_remote=False), ["x"], False) == ["x"]


def test_the_project_command_hands_its_claude_launch_the_record_directory(tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner
    from sucoder import cli, project_cli

    account = pwd.getpwuid(os.getuid()).pw_name
    projects = tmp_path / "projects"
    cfg = tmp_path / "launcher.yml"
    cfg.write_text(yaml.safe_dump({"human_user": account, "agent_user": account, "agent_group": account,
                                   "mirror_root": str(tmp_path / "mirrors"),
                                   "agent_launcher": {"command": ["claude"], "accepts_inline_prompt": False}}))
    (tmp_path / "mirrors").mkdir()
    monkeypatch.setattr(project_cli, "_project_root", lambda user: projects)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    seen = []
    monkeypatch.setattr(project_cli.MirrorManager, "launch_agent", lambda self, *a, **kw: seen.append(kw) or 0)
    result = CliRunner().invoke(cli.app, ["--config", str(cfg), "project", "Example"])
    assert result.exit_code == 0, (result.output, result.exception)
    root = projects / "Example_agent"
    expected = cs.record_dir(projects.parent, scope_id("local", account, str(root)))
    assert seen[0]["claude_session_records"] == (str(expected), str(root))
