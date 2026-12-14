"""Offline adversarial tests for the delegated reply boundary."""

from contextlib import contextmanager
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
from unittest.mock import Mock

import pytest
import typer

from sucoder import cli, local_message_broker as broker, local_messages
from sucoder.codex_state import scope_id
from tests.test_reply_probe import HEADER, ID, SENT, lines, x_assistant, x_meta, x_task_complete, x_user
from tests.test_session_relay import run as cli_runner  # pytest fixture with configured fake Slurm


pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer UID required")
PROJECT = "Foo_agent"
PROJECTS = {PROJECT}
THREAD = "01a168ea-5cfb-76b1-98d0-ab68f8fd2af6"
OTHER_THREAD = "01a168ea-5cfb-76b1-98d0-ab68f8fd2af7"
FRAME = HEADER + " deliver exactly this text"
QUERY = {"operation": "reply", "id": ID}
HIDDEN = {"state": "not_found"}
NO_REPLY = {"state": "no_reply"}
UNAVAILABLE = {"state": "unavailable"}


def exchange(request=QUERY, *, projects=PROJECTS, admitted_uid=None):
    server, client = socket.socketpair()
    with server, client:
        uid = os.getuid() if admitted_uid is None else admitted_uid
        worker = Thread(target=broker.serve_connection, args=(server, uid, projects))
        worker.start()
        try:
            greeting = broker._read_frame(client, 3)
            if greeting != {"state": "ready"}:
                return greeting
            broker._write_frame(client, request)
            return broker._read_frame(client, 3)
        finally:
            client.close()
            worker.join(4)
            assert not worker.is_alive()


@pytest.fixture
def receipt(tmp_path, monkeypatch):
    agent = pwd.getpwuid(os.getuid())
    project = str(Path(agent.pw_dir) / "projects" / PROJECT)
    scope = scope_id("local", agent.pw_name, project)
    run = tmp_path / "live" / "state" / "codex" / scope / ("a" * 32)
    rollout_dir = run / "home" / "sessions" / "2026" / "10" / "23"
    rollout_dir.mkdir(parents=True)
    rollout = rollout_dir / ("rollout-today-" + THREAD + ".jsonl")
    durable = tmp_path / "durable"
    replica = durable / "codex" / scope / "runs" / run.name / "rollouts" / (THREAD + ".jsonl")
    replica.parent.mkdir(parents=True)
    receipts = tmp_path / "receipts"
    receipts.mkdir(mode=0o700)
    monkeypatch.setattr(broker, "RECEIPTS", receipts)
    record = {
        "id": ID, "recipient": {"mirror": "local:" + PROJECT},
        "local_broker_uid": os.getuid(), "header": HEADER, "frame": FRAME, "sent_epoch": SENT,
        "local_codex": {"thread": THREAD, "run": str(run), "durable": str(durable), "cwd": project},
    }
    broker._save_receipt(ID, record)
    delivery = Mock(side_effect=AssertionError("read-only reply lookup tried to deliver"))
    discovery = Mock(side_effect=AssertionError("read-only reply lookup tried live discovery"))
    mailbox = Mock(side_effect=AssertionError("delegated lookup tried a mailbox"))
    monkeypatch.setattr(local_messages, "_deliver", delivery)
    monkeypatch.setattr(local_messages, "_candidates", discovery)
    monkeypatch.setattr(local_messages.reply_probe, "read_mailbox", mailbox)
    return SimpleNamespace(record=record, path=receipts / (ID + ".json"), rollout=rollout, replica=replica,
                           delivery=delivery, discovery=discovery, mailbox=mailbox)


def data(*entries, thread=THREAD):
    return lines(x_meta(thread=thread), *entries)


def test_only_exact_signed_in_peer_gets_one_bounded_line(receipt):
    receipt.rollout.write_bytes(data(x_user(FRAME), x_assistant(
        "private preamble\nREPLY " + ID + ": answer\u202e\a\n"
        "REPLY cafecafe: another caller's secret\nprivate trailing text")))
    snapshot = receipt.path.read_bytes()
    for _ in range(2):
        assert exchange() == {"state": "replied", "reply": "answer"}
    assert receipt.path.read_bytes() == snapshot
    for effect in (receipt.delivery, receipt.discovery, receipt.mailbox):
        effect.assert_not_called()
    receipt.rollout.write_bytes(data(x_user(FRAME), x_assistant("REPLY " + ID + ": " + "\u00e9" * 3000)))
    reply = exchange()["reply"]
    assert len(reply.encode("utf-8")) <= 2048 and reply.endswith(" [truncated]")


def test_uid_allowlist_and_id_checks_precede_transcript_access(receipt, monkeypatch):
    probe = Mock(side_effect=AssertionError("unauthorized lookup reached a transcript"))
    monkeypatch.setattr(local_messages, "broker_answer", probe)
    # Same admitted transport but the private record belongs to another UID.
    broker._save_receipt(ID, dict(receipt.record, local_broker_uid=os.getuid() + 1))
    assert exchange() == exchange(dict(QUERY, id="ffffffff")) == HIDDEN
    assert exchange(admitted_uid=os.getuid() + 1) == {"state": "denied"}
    broker._save_receipt(ID, receipt.record)
    assert exchange(projects={"Different_agent"}) == HIDDEN
    assert exchange(dict(QUERY, id="../" + ID)) == {"state": "invalid"}
    assert exchange(dict(QUERY, uid=os.getuid())) == {"state": "invalid"}
    assert exchange(dict(QUERY, id=["8e25ab12"])) == {"state": "invalid"}
    assert exchange(dict(QUERY, path=str(receipt.rollout))) == {"state": "invalid"}
    assert exchange(dict(QUERY, operation="read_transcript")) == {"state": "invalid"}
    mismatched = dict(receipt.record, recipient={"mirror": "local:Different_agent"})
    broker._save_receipt(ID, mismatched)
    assert exchange(projects={"Different_agent"}) == UNAVAILABLE
    probe.assert_not_called()


@pytest.mark.parametrize("unsafe", ["symlink", "fifo", "shared", "hardlink", "truncated"])
def test_untrusted_receipt_files_do_not_disclose_ownership(receipt, tmp_path, monkeypatch, unsafe):
    probe = Mock(side_effect=AssertionError("unsafe receipt reached a transcript"))
    monkeypatch.setattr(local_messages, "broker_answer", probe)
    if unsafe == "shared":
        receipt.path.chmod(0o640)
    elif unsafe == "truncated":
        receipt.path.write_bytes(b'{"id":')
    elif unsafe == "fifo":
        receipt.path.unlink()
        os.mkfifo(receipt.path, 0o600)
    else:
        other = tmp_path / "other.json"
        if unsafe == "symlink":
            receipt.path.rename(other)
            receipt.path.symlink_to(other)
        else:
            os.link(receipt.path, other)
    assert exchange() == HIDDEN
    probe.assert_not_called()


@pytest.mark.parametrize("variant", ["bare", "user", "tool", "wrong-id", "wrong-body",
                                    "another-input", "completed-turn", "quoted", "multi-input", "stale"])
def test_reply_requires_one_tag_after_the_exact_delivery_in_its_window(receipt, variant):
    tagged = x_assistant("REPLY " + ID + ": contents must not escape")
    delivery = x_user(FRAME)
    variants = {
        "bare": [delivery, x_assistant("REPLY: unaddressed")],
        "user": [delivery, x_user("REPLY " + ID + ": caller-supplied")],
        "tool": [delivery, {"type": "response_item", "payload": {"type": "function_call_output",
                                                                "output": "REPLY " + ID + ": tool data"}}],
        "wrong-id": [delivery, x_assistant("REPLY aaaaaaaa: another message")],
        "wrong-body": [x_user(HEADER + " someone else"), tagged],
        "another-input": [delivery, x_user("a different input"), tagged],
        "completed-turn": [delivery, x_task_complete(), tagged],
        "quoted": [delivery, x_assistant("> REPLY " + ID + ": a quotation")],
        "stale": [x_user(FRAME, at=-3600), tagged],
    }
    if variant == "multi-input":
        delivery["payload"]["content"].append({"type": "input_text", "text": "unrelated"})
        events = [delivery, tagged]
    else:
        events = variants[variant]
    receipt.rollout.write_bytes(data(*events))
    assert exchange() == NO_REPLY


@pytest.mark.parametrize("unknown", ['{}', '{"type":"changed_input_schema"}', '{"interrupted'])
def test_unknown_entry_after_delivery_does_not_open_a_new_window(receipt, unknown):
    receipt.rollout.write_bytes(data(x_user(FRAME)) + unknown.encode() + b"\n"
                                + lines(x_assistant("REPLY " + ID + ": another turn")))
    assert exchange() == UNAVAILABLE


def test_rejects_wrong_thread_even_with_the_right_filename_and_frame(receipt):
    receipt.rollout.write_bytes(data(x_user(FRAME), x_assistant("REPLY " + ID + ": wrong thread"),
                                     thread=OTHER_THREAD))
    assert exchange() == UNAVAILABLE


def test_only_reads_recorded_rollout_and_can_read_durable_replica(receipt):
    receipt.rollout.with_name("rollout-today-" + OTHER_THREAD + ".jsonl").write_bytes(
        data(x_user(FRAME), x_assistant("REPLY " + ID + ": other file"), thread=OTHER_THREAD))
    assert exchange() == UNAVAILABLE
    receipt.replica.write_bytes(data(x_user(FRAME), x_assistant("REPLY " + ID + ": durable")))
    assert exchange() == {"state": "replied", "reply": "durable"}
    receipt.rollout.write_bytes(receipt.replica.read_bytes())
    assert exchange() == {"state": "replied", "reply": "durable"}
    receipt.rollout.write_bytes(data(x_user(FRAME), x_assistant("REPLY " + ID + ": conflicting")))
    assert exchange() == UNAVAILABLE


@pytest.fixture
def clipped_budget(monkeypatch):
    # Exercise the real byte allocation with small fixtures.
    monkeypatch.setattr(local_messages, "BROKER_ROLLOUT_BYTES", 8192)
    monkeypatch.setattr(local_messages, "BROKER_ROLLOUT_METADATA_BYTES", 512)
    return 8192


def old_history():
    return lines(x_assistant("prior private turn " + "x" * 600, at=-120)) * 20


def test_large_live_and_durable_rollouts_share_the_same_budget(receipt, clipped_budget, monkeypatch):
    delivery = lines(x_user(FRAME), x_assistant("REPLY " + ID + ": recent reply"))
    receipt.rollout.write_bytes(data() + old_history() + delivery)
    receipt.replica.write_bytes(receipt.rollout.read_bytes())
    assert receipt.rollout.stat().st_size > clipped_budget

    read = local_messages._broker_rollout_window
    budgets = []

    def observe_read(stream, size, limit):
        result = read(stream, size, limit)
        assert result[2] is True
        budgets.append(limit)
        return result

    monkeypatch.setattr(local_messages, "_broker_rollout_window", observe_read)
    assert exchange() == {"state": "replied", "reply": "recent reply"}
    assert len(budgets) == 2 and sum(budgets) == clipped_budget

    receipt.replica.write_bytes(data() + old_history()
                                + lines(x_user(FRAME), x_assistant("REPLY " + ID + ": conflict")))
    assert exchange() == UNAVAILABLE


def test_smaller_replica_does_not_displace_full_coverage(receipt, clipped_budget):
    delivery = lines(x_user(FRAME), x_assistant("REPLY " + ID + ": full coverage"))
    receipt.rollout.write_bytes(data() + delivery + lines(x_assistant("x" * 195, at=60)) * 9)
    receipt.replica.write_bytes(data(x_assistant("unrelated activity", at=60)))
    assert receipt.rollout.stat().st_size > clipped_budget // 2
    assert receipt.rollout.stat().st_size + receipt.replica.stat().st_size <= clipped_budget
    assert exchange() == {"state": "replied", "reply": "full coverage"}


def test_clipped_window_does_not_reopen_a_reply_after_new_input(receipt, clipped_budget):
    receipt.rollout.write_bytes(data() + old_history() + lines(
        x_user(FRAME), x_user("new input"), x_assistant("REPLY " + ID + ": unrelated reply")
    ))
    assert exchange() == NO_REPLY


def test_clipped_window_cannot_use_a_late_repeat_of_the_original_frame(receipt, clipped_budget):
    answer = x_assistant("REPLY " + ID + ": repeated frame")
    receipt.rollout.write_bytes(data(x_user(FRAME), x_task_complete())
                                + lines(x_assistant("later " + "x" * 600, at=120)) * 20
                                + lines(x_user(FRAME, at=180), answer))
    assert exchange() == UNAVAILABLE


@pytest.mark.parametrize("bad_replica", ["wrong thread", "missing frame"])
def test_clipped_replica_without_proven_coverage_refuses_reply(receipt, clipped_budget, bad_replica):
    tag = x_assistant("REPLY " + ID + ": recent reply")
    receipt.rollout.write_bytes(data() + old_history() + lines(x_user(FRAME), tag))
    if bad_replica == "wrong thread":
        receipt.replica.write_bytes(data(thread=OTHER_THREAD) + old_history() + lines(x_user(FRAME), tag))
    else:
        receipt.replica.write_bytes(data() + old_history() + lines(x_user(HEADER + " wrong body"), tag))
    assert exchange() == UNAVAILABLE


@pytest.mark.parametrize("unsafe", ["oversize", "symlink", "parent-symlink", "writable", "fifo"])
def test_refuses_unsafe_or_unbounded_rollout_reads(receipt, tmp_path, monkeypatch, unsafe):
    if unsafe == "fifo":
        os.mkfifo(receipt.rollout, 0o600)
    else:
        receipt.rollout.write_bytes(data(x_user(FRAME), x_assistant("REPLY " + ID + ": private")))
        if unsafe == "oversize":
            monkeypatch.setattr(local_messages, "BROKER_ROLLOUT_BYTES", 32)
        elif unsafe == "writable":
            receipt.rollout.chmod(0o660)
        elif unsafe == "symlink":
            dst = tmp_path / "foreign.jsonl"
            receipt.rollout.rename(dst)
            receipt.rollout.symlink_to(dst)
        else:
            dst = tmp_path / "foreign-dir"
            receipt.rollout.parent.rename(dst)
            receipt.rollout.parent.symlink_to(dst, target_is_directory=True)
    assert exchange() == UNAVAILABLE


def test_local_project_dry_run_can_omit_text(cli_runner, monkeypatch):
    # The fixture's agent is distinct from the caller returned by getpwuid.
    monkeypatch.setenv("USER", "fixture-agent")
    requests = []

    @contextmanager
    def channel():
        yield object()

    monkeypatch.setattr(broker, "_broker_channel", channel)
    monkeypatch.setattr(broker, "_write_frame", lambda conn, request: requests.append(request))
    monkeypatch.setattr(broker, "_read_frame", lambda *a: {"state": "would_send"})
    result = cli_runner("--no-agent-sudo", "message", "local:" + PROJECT, "--dry-run")
    assert result.exit_code == 0 and "would send to local:" + PROJECT in result.output
    request, = requests
    assert request["project"] == PROJECT and request["dry_run"] is True and broker._valid_text(request["text"])


@pytest.mark.parametrize("args", [
    ["message", "local:" + PROJECT],
    ["message", "local:" + PROJECT, "--dry-run", ""],
    ["message", "local:../Foo_agent", "--dry-run"],
    ["message", "local:mirror", "--dry-run"],
    ["message", "sample", "--dry-run"],
    ["-T", "fake-slurm", "message", "local:" + PROJECT, "--dry-run"],
])
def test_absent_message_text_is_still_an_error_on_other_routes(cli_runner, monkeypatch, args):
    send = Mock(side_effect=AssertionError("unexpected local delivery"))
    relay = Mock(side_effect=AssertionError("unexpected relay"))
    monkeypatch.setattr(local_messages, "send_local", send)
    monkeypatch.setattr(cli, "_delegate_to_session_relay", relay)
    assert cli_runner(*args).exit_code == 2
    send.assert_not_called()
    relay.assert_not_called()


def test_explicit_reply_cli_does_not_fall_through_to_other_routes(cli_runner, monkeypatch):
    lookup = Mock(return_value=None)
    delegate = Mock(side_effect=AssertionError("explicit local reply fell through to a relay"))
    monkeypatch.setattr(broker, "peek_delegated_reply", lookup)
    monkeypatch.setattr(cli, "_delegate_to_session_relay", delegate)
    assert cli_runner("peek", "--reply", "local:" + ID).exit_code == 0
    lookup.assert_called_once_with(ID)
    assert cli_runner("peek", "sample", "--reply", "local:" + ID).exit_code == 2
    assert cli_runner("-T", "fake-slurm", "peek", "--reply", "local:" + ID).exit_code == 2
    lookup.assert_called_once_with(ID)
    delegate.assert_not_called()


@pytest.mark.parametrize("response, output, code", [
    ({"state": "replied", "reply": "safe\u202e\nraw details"}, "REPLY " + ID + ": safe", 0),
    (NO_REPLY, "No tagged reply", 4),
    (HIDDEN, "receipt not found", 1),
    (UNAVAILABLE, "lookup unavailable", 3),
    ({"state": "replied", "reply": ["invalid"]}, "lookup unavailable", 3),
])
def test_client_statuses_and_only_sanitized_reply_leave_the_socket(response, output, code,
                                                                   cli_runner, monkeypatch):
    @contextmanager
    def channel():
        yield object()
    request = Mock()
    monkeypatch.setattr(broker, "_broker_channel", channel)
    monkeypatch.setattr(broker, "_write_frame", request)
    monkeypatch.setattr(broker, "_read_frame", lambda *args: response)
    result = cli_runner("peek", "--reply", "local:" + ID)
    assert result.exit_code == code and output in result.output, result.output
    assert "raw details" not in result.output
    request.assert_called_once()
    assert request.call_args.args[1] == QUERY
    with pytest.raises(typer.BadParameter):
        broker.peek_delegated_reply("../unsafe")


@pytest.mark.skipif(os.getuid() != 0, reason="requires a disposable privileged runner with real Unix UIDs")
def test_real_second_admitted_uid_cannot_read_another_callers_receipt(monkeypatch):
    try:
        worker, owner, other = (pwd.getpwnam(name) for name in ("daemon", "nobody", "www-data"))
    except KeyError:
        pytest.skip("requires the Linux daemon, nobody and www-data fixture accounts")
    driver = """
import json, socket, sys
try:
    with open(sys.argv[3], "rb"):
        raise AssertionError("the caller could open the private transcript")
except PermissionError:
    pass
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
    conn.settimeout(5)
    conn.connect(sys.argv[1])
    with conn.makefile("rwb") as stream:
        response = json.loads(stream.readline())
        if response["state"] == "ready":
            stream.write(json.dumps({"operation": "reply", "id": sys.argv[2]}).encode() + b"\\n")
            stream.flush()
            response = json.loads(stream.readline())
        print(json.dumps(response))
"""
    cases = [
        (owner, owner, ID, {"state": "replied", "reply": "owned"}),
        (owner, other, ID, {"state": "denied"}),
        (other, other, ID, HIDDEN),
        (other, other, "ffffffff", HIDDEN),
    ]
    with TemporaryDirectory(prefix="sc-reply-") as directory:
        os.chmod(directory, 0o755)
        root = Path(directory)
        private = root / "private"
        private.mkdir(mode=0o700)
        receipts = private / "receipts"
        receipts.mkdir(mode=0o700)
        monkeypatch.setattr(broker, "RECEIPTS", receipts)
        project = str(Path(worker.pw_dir) / "projects" / PROJECT)
        scope = scope_id("local", worker.pw_name, project)
        run = private / scope / ("c" * 32)
        rollout_base = run / "home" / "archived_sessions"
        rollout_base.mkdir(parents=True, mode=0o700)
        rollout = rollout_base / ("rollout-" + THREAD + ".jsonl")
        rollout.write_bytes(data(x_user(FRAME), x_assistant("REPLY " + ID + ": owned")))
        broker._save_receipt(ID, {
            "id": ID, "recipient": {"mirror": "local:" + PROJECT}, "local_broker_uid": owner.pw_uid,
            "header": HEADER, "frame": FRAME, "sent_epoch": SENT,
            "local_codex": {"thread": THREAD, "run": str(run), "durable": str(private / "durable")},
        })
        for path in (private, *private.rglob("*")):
            os.chown(path, worker.pw_uid, worker.pw_gid)
        endpoint = str(root / "broker.sock")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(endpoint)
            os.chown(endpoint, 0, worker.pw_gid)
            os.chmod(endpoint, 0o660)
            listener.listen()
            listener.settimeout(6)
            pid = os.fork()
            if pid == 0:
                try:
                    os.setgroups([])
                    os.setgid(worker.pw_gid)
                    os.setuid(worker.pw_uid)
                    for admitted, _, _, _ in cases:
                        connection, _ = listener.accept()
                        with connection:
                            broker.serve_connection(connection, admitted.pw_uid, PROJECTS)
                except BaseException:
                    os._exit(1)
                os._exit(0)
            try:
                for _, peer, msg_id, expected in cases:
                    result = subprocess.run(
                        [str(Path(sys.executable).resolve()), "-c", driver, endpoint, msg_id, str(rollout)],
                        user=peer.pw_uid, group=peer.pw_gid, extra_groups=[worker.pw_gid], cwd="/",
                        check=True, capture_output=True, text=True, timeout=7,
                    )
                    assert json.loads(result.stdout) == expected
            finally:
                _, status = os.waitpid(pid, 0)
            assert os.waitstatus_to_exitcode(status) == 0
