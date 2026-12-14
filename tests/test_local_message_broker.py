import json
import os
from pathlib import Path
import pwd
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace

import pytest
import typer

from sucoder import local_message_broker as broker, local_messages, replies
from sucoder.codex_remote_client import RemoteError
from sucoder.codex_state import scope_id


pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer UID required")
PROJECT = "Foo_agent"
PROJECTS = frozenset({PROJECT})
CANDIDATE = {"run": "private", "thread": "private", "cwd": "private", "durable": "private"}
REQUEST = {"project": PROJECT, "text": "review the handoff", "dry_run": False}


def test_unadmitted_socket_never_reads_request(monkeypatch):
    read = broker._read_frame
    def unexpected(*args):
        raise AssertionError("read request from unadmitted caller")
    monkeypatch.setattr(broker, "_read_frame", unexpected)
    server, client = socket.socketpair()
    with server, client:
        broker.serve_connection(server, os.getuid() + 1, PROJECTS)
        assert read(client, 3) == {"state": "denied"}


def _round_trip(uid, request=None):
    server, client = socket.socketpair()
    with server, client:
        worker = Thread(target=broker.serve_connection, args=(server, uid, PROJECTS))
        worker.start()
        try:
            greeting = broker._read_frame(client, 3)
            if request is None or greeting != {"state": "ready"}:
                return greeting
            broker._write_frame(client, request)
            return broker._read_frame(client, 3)
        finally:
            client.close()
            worker.join(4)
            assert not worker.is_alive()


@pytest.fixture
def private_receipts(tmp_path, monkeypatch):
    location = tmp_path / "receipts"
    location.mkdir(mode=0o700)
    monkeypatch.setattr(broker, "RECEIPTS", location)
    return location


def test_only_allowlisted_named_project_is_looked_up(monkeypatch, private_receipts):
    user = pwd.getpwuid(os.getuid())
    path = str(Path(user.pw_dir) / "projects" / PROJECT)
    seen, sent = [], []

    def candidates(scopes, thread, run):
        seen.append((scopes, thread, run))
        return [CANDIDATE]

    def deliver(candidate, text):
        assert candidate == CANDIDATE
        sent.append(text)

    monkeypatch.setattr(local_messages, "_candidates", candidates)
    monkeypatch.setattr(local_messages, "_deliver", deliver)
    uid = os.getuid()
    assert _round_trip(uid, dict(REQUEST, project="Other_agent")) == {"state": "refused"}
    assert _round_trip(uid, dict(REQUEST, sender="operator")) == {"state": "invalid"}
    assert _round_trip(uid, dict(REQUEST, project="00000000-0000-0000-0000-000000000000")) == {"state": "invalid"}
    assert _round_trip(uid, dict(REQUEST, text="x" * (broker.MAX_TEXT + 1))) == {"state": "invalid"}
    assert not seen
    assert _round_trip(uid, dict(REQUEST, dry_run=True)) == {"state": "would_send"}
    assert not sent and not list(private_receipts.iterdir())
    result = _round_trip(uid, REQUEST)
    assert set(result) == {"state", "id"} and result["state"] == "accepted"
    assert len(seen) == 2
    assert seen == [({scope_id("local", user.pw_name, path): path}, None, None)] * 2
    assert sent[0].startswith("[message " + result["id"] + " from " + user.pw_name + "@")
    receipt = private_receipts / (result["id"] + ".json")
    entry = json.loads(receipt.read_text())
    assert entry["local_broker_uid"] == uid and entry["account"] == user.pw_name
    assert entry["local_codex"] == CANDIDATE and entry["frame"] == sent[0]
    assert receipt.stat().st_mode & 0o077 == 0


def test_refuses_missing_or_ambiguous_session_and_never_retries_unknown(monkeypatch, private_receipts):
    attempts = []

    def deliver(*args):
        attempts.append(args)
        raise RemoteError("private Codex socket closed after sending")

    monkeypatch.setattr(local_messages, "_deliver", deliver)
    uid = os.getuid()
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: [])
    assert _round_trip(uid, REQUEST) == {"state": "absent"}
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: [CANDIDATE, CANDIDATE])
    assert _round_trip(uid, REQUEST) == {"state": "ambiguous"}
    assert not attempts
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: [CANDIDATE])
    result = _round_trip(uid, REQUEST)
    assert result["state"] == "unknown" and replies.valid_message_id(result["id"])
    assert len(attempts) == 1


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("runs, count", [
    (["private-one", "private-one"], 1), (["private-one", "private-two"], 2),
])
def test_ambiguous_codex_send_only_logs_counts(monkeypatch, private_receipts, capsys, dry_run, runs, count):
    candidates = [dict(CANDIDATE, run=run, thread="private-thread-%d" % i) for i, run in enumerate(runs)]
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: candidates)
    monkeypatch.setattr(broker.claude_sessions, "live_sessions", lambda *a, **k: [])
    monkeypatch.setattr(local_messages, "_deliver", lambda *a: pytest.fail("delivered"))
    request = dict(REQUEST, dry_run=dry_run)
    assert _round_trip(os.getuid(), request) == {"state": "ambiguous"}
    assert not list(private_receipts.iterdir())
    assert capsys.readouterr().err == (
        f"sucoder-local-message: send ambiguous (codex=2 claude=0 codex_runs={count}) for local:{PROJECT}\n"
    )


def test_missing_or_unprotected_receipt_store_refuses_before_delivery(monkeypatch, private_receipts, tmp_path):
    monkeypatch.setattr(local_messages, "_candidates", lambda *a: [CANDIDATE])
    monkeypatch.setattr(local_messages, "_deliver", lambda *a: pytest.fail("unsafe receipt store"))
    private_receipts.chmod(0o770)
    assert _round_trip(os.getuid(), REQUEST) == {"state": "unavailable"}
    elsewhere = tmp_path / "link"
    elsewhere.symlink_to(private_receipts)
    private_receipts.chmod(0o700)
    monkeypatch.setattr(broker, "RECEIPTS", elsewhere)
    assert _round_trip(os.getuid(), REQUEST) == {"state": "unavailable"}


def test_cli_uses_only_explicit_local_broker_for_distinct_caller(monkeypatch, tmp_path, capsys):
    config = SimpleNamespace(agent_user="agent", human_user="operator")
    monkeypatch.setattr(local_messages, "_as_agent", lambda *a: pytest.fail("unexpected account switch"))
    monkeypatch.setattr(broker, "ENDPOINT", str(tmp_path / "absent"))
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_name="coordinator"))
    with pytest.raises(typer.Exit) as err:
        local_messages.send_local(config, True, "local:" + PROJECT, "text", "Operator", 0, False)
    assert err.value.exit_code == 3
    assert "operator has not enabled" in capsys.readouterr().err
    with pytest.raises(typer.BadParameter, match="does not yet support"):
        local_messages.send_local(config, False, "local:" + PROJECT, "text", None, 1, False)


def test_client_does_not_send_to_an_untrusted_listener(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "message.sock")
    monkeypatch.setattr(broker, "ENDPOINT", path)
    monkeypatch.setattr(broker, "_peer_uid", lambda conn: 12345)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(path)
        listener.listen()
        listener.settimeout(3)
        with pytest.raises(typer.Exit) as err:
            broker.send_delegated(PROJECT, "private text", 0, False)
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(3)
            assert conn.recv(1) == b""
    assert err.value.exit_code == 3
    assert "not operator-owned" in capsys.readouterr().err


@pytest.mark.parametrize("state, exit_code", [("accepted", 0), ("unknown", 3)])
def test_client_reports_acknowledgement_without_retry(state, exit_code, tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "message.sock")
    monkeypatch.setattr(broker, "ENDPOINT", path)
    monkeypatch.setattr(broker, "_peer_uid", lambda conn: 0)
    requests = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(path)
        listener.listen()
        listener.settimeout(3)

        def endpoint():
            conn, _ = listener.accept()
            with conn:
                broker._write_frame(conn, {"state": "ready"})
                requests.append(broker._read_frame(conn, 3))
                broker._write_frame(conn, {"state": state, "id": "01234567"})

        worker = Thread(target=endpoint)
        worker.start()
        try:
            if exit_code:
                with pytest.raises(typer.Exit) as err:
                    broker.send_delegated(PROJECT, REQUEST["text"], 0, False)
                assert err.value.exit_code == exit_code
            else:
                assert broker.send_delegated(PROJECT, REQUEST["text"], 0, False)
        finally:
            worker.join(4)
        assert not worker.is_alive() and requests == [REQUEST]
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()
    output = capsys.readouterr()
    if exit_code:
        assert "do not resend automatically" in output.err and not output.out
    else:
        assert output.out == "sent 01234567 to local:Foo_agent\n"


@pytest.mark.skipif(os.getuid() != 0, reason="requires an isolated privileged test runner with distinct Unix UIDs")
def test_root_listener_and_distinct_accounts_with_same_socket_group(monkeypatch):
    """Server handles one connection as an unprivileged worker, with no provider."""
    try:
        worker, caller, other = (pwd.getpwnam(name) for name in ("daemon", "nobody", "www-data"))
    except KeyError:
        pytest.skip("needs the daemon, nobody, and www-data fixture accounts")
    clients = [
        (other, REQUEST, {"state": "denied"}),
        (caller, dict(REQUEST, project="Other_agent"), {"state": "refused"}),
        (caller, dict(REQUEST, project="Shell_agent"), {"state": "absent"}),
        (caller, REQUEST, {"state": "accepted", "id": "01234567"}),
    ]
    received = """
import json, socket, struct, sys
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
    conn.settimeout(5)
    conn.connect(sys.argv[1])
    assert struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1] == 0
    with conn.makefile("rwb") as stream:
        reply = json.loads(stream.readline())
        if reply["state"] == "ready":
            stream.write(sys.argv[2].encode() + b"\\n")
            stream.flush()
            reply = json.loads(stream.readline())
        print(json.dumps(reply))
"""
    with TemporaryDirectory(prefix="sc-msg-") as directory:
        os.chmod(directory, 0o755)
        path = str(Path(directory) / "socket")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(path)
            os.chown(path, 0, worker.pw_gid)
            os.chmod(path, 0o660)
            listener.listen()
            listener.settimeout(5)
            monkeypatch.setattr(broker, "new_message_id", lambda: "01234567")

            def candidates(scopes, *_args):
                if next(iter(scopes.values())).endswith("/" + PROJECT):
                    return [CANDIDATE]
                return []

            monkeypatch.setattr(local_messages, "_candidates", candidates)
            monkeypatch.setattr(local_messages, "_deliver", lambda candidate, text: (
                candidate == CANDIDATE and text.endswith(REQUEST["text"])) or pytest.fail("wrong delivery"))
            receipts = Path(directory) / "receipts"
            receipts.mkdir(mode=0o700)
            os.chown(receipts, worker.pw_uid, worker.pw_gid)
            monkeypatch.setattr(broker, "RECEIPTS", receipts)
            pid = os.fork()
            if pid == 0:
                try:
                    os.setgroups([])
                    os.setgid(worker.pw_gid)
                    os.setuid(worker.pw_uid)
                    for _ in clients:
                        conn, _ = listener.accept()
                        with conn:
                            broker.serve_connection(conn, caller.pw_uid, PROJECTS | {"Shell_agent"})
                except BaseException:
                    os._exit(1)
                os._exit(0)
            try:
                for account, request, expected in clients:
                    run = subprocess.run([str(Path(sys.executable).resolve()), "-c", received,
                                          path, json.dumps(request)],
                                         user=account.pw_uid, group=account.pw_gid,
                                         extra_groups=[worker.pw_gid], cwd="/",
                                         capture_output=True, text=True, timeout=7, check=True)
                    assert json.loads(run.stdout) == expected
            finally:
                _, status = os.waitpid(pid, 0)
            assert os.waitstatus_to_exitcode(status) == 0
            entry = json.loads((receipts / "01234567.json").read_text())
            assert entry["local_broker_uid"] == caller.pw_uid
