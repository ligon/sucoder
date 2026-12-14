"""Coordinator resume of a receipted local Codex project conversation (issue 166).

The unit tests stub ``systemctl``, the owned server's RPC and ``codex login
status``. Provider-free tests drive the installed Codex against ``FakeModel``.
Tests that need real distinct UIDs, a system socket unit and a lingering user
manager run only as root, in the privileged CI job.
"""

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import pwd
import socket
import subprocess
import tempfile
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import typer

from sucoder import cli, codex_remote_client, local_message_broker as broker, local_messages, local_resume
from sucoder.codex_state import scope_id
from tests.test_reply_probe import HEADER, ID, SENT, lines, x_assistant, x_task_complete, x_user
from tests.test_local_broker_replies import FRAME as REPLY_FRAME, data as reply_data, receipt  # noqa: F401  (fixture)
from tests.test_local_broker_replies import clipped_budget, old_history  # noqa: F401  (clipped_budget: fixture)
from tests.test_session_relay import run as cli_runner  # noqa: F401  (pytest fixture)


pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer UID required")
PROJECT = "Foo_agent"
PROJECTS = frozenset({PROJECT})
THREAD = "01a168ea-5cfb-76b1-98d0-ab68f8fd2af6"
OTHER = "01a168ea-5cfb-76b1-98d0-ab68f8fd2af7"
FRAME = HEADER + " please review"
SERVER_COMMAND = ["bash", "-c", "<4087 bytes elided>", "sucoder-codex-remote", "server", "3",
                  "codex", "app-server", "--remote-control"]


def exchange(request, *, projects=PROJECTS, admitted_uid=None, root=None):
    server, client = socket.socketpair()
    with server, client:
        uid = os.getuid() if admitted_uid is None else admitted_uid
        worker = Thread(target=broker.serve_connection, args=(server, uid, projects, root))
        worker.start()
        try:
            greeting = broker._read_frame(client, 3)
            if greeting != {"state": "ready"}:
                return greeting
            broker._write_frame(client, request)
            return broker._read_frame(client, broker.REPLY_TIMEOUT)
        finally:
            client.close()
            worker.join(broker.REPLY_TIMEOUT + 5)
            assert not worker.is_alive()


def query(dry_run=False, msg_id=ID, retry=False):
    return {"operation": "resume", "id": msg_id, "dry_run": dry_run, "retry": retry}


def private_json(path, value):
    path.write_text(json.dumps(value))
    path.chmod(0o600)


def project_world(tmp_path, monkeypatch, *, receipt_id=ID, thread=THREAD):
    """An agent-owned project, scope, run and receipt under ``tmp_path``."""
    user = pwd.getpwuid(os.getuid()).pw_name
    home = tmp_path / "agent"

    def project_scope(name, projects_root=None):
        path = str((projects_root or home / "projects") / name)
        return scope_id("local", user, path), path

    monkeypatch.setattr(broker, "_project_scope", project_scope)
    scope, project = project_scope(PROJECT)
    Path(project, ".git").mkdir(parents=True)
    Path(project, "project.yaml").write_text("version: 1\nrepos: {}\n")
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    monkeypatch.setattr(local_messages, "project_state_root", lambda _home: state)
    monkeypatch.setattr(local_messages, "_TMP", tmp_path / "no-temporary-roots")
    run = state / "state" / "codex" / scope / ("a" * 32)
    receipts = tmp_path / "receipts"
    receipts.mkdir(mode=0o700)
    monkeypatch.setattr(broker, "RECEIPTS", receipts)
    record = {"id": receipt_id, "recipient": {"mirror": "local:" + PROJECT}, "local_broker_uid": os.getuid(),
              "header": HEADER, "frame": FRAME, "sent_epoch": SENT,
              "local_codex": {"thread": thread, "run": str(run), "cwd": project,
                              "durable": str(tmp_path / "durable")}}
    broker._save_receipt(receipt_id, record)
    return SimpleNamespace(user=user, home=home, scope=scope, project=project, state=state, run=run,
                           receipts=receipts, record=record)


def dead_pid():
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def owned_run(run, scope, durable_base, *, command=SERVER_COMMAND):
    """The records a launcher-owned private-home run leaves behind, with dead owners."""
    home = run / "home"
    (home / "sessions").mkdir(parents=True, exist_ok=True)
    (run / "db").mkdir(exist_ok=True)
    run.chmod(0o700)
    durable_run = os.path.join(durable_base, "codex", scope, "runs", run.name)
    private_json(run / "run.json", {"format": 1, "scope": scope, "run": run.name, "parent": None,
                                    "codex_home": str(home), "codex_home_real": os.path.realpath(home)})
    owner = {"private_home": True, "command": command, "durable_root": durable_base, "durable": durable_run,
             "runner_pid": dead_pid(), "child_pid": dead_pid(), "scope": scope, "run": run.name}
    private_json(run / "owner.json", owner)
    (run.parent / "latest-run").write_text(run.name + "\n")
    return owner


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A stopped launcher-owned private-home run with the thread's rollout, signed in, with linger."""
    w = project_world(tmp_path, monkeypatch)
    w.owner = owned_run(w.run, w.scope, str(tmp_path / "durable"))
    sessions = w.run / "home" / "sessions" / "2026" / "12" / "01"
    sessions.mkdir(parents=True)
    w.rollout = sessions / ("rollout-2026-12-01T00-00-00-" + THREAD + ".jsonl")
    w.rollout.write_text('{"type":"session_meta"}\n')
    w.calls = []
    w.login = {"value": True}

    def login_status(binary, env=None, timeout=None, stdin=None):
        w.calls.append(("login", binary, env["CODEX_HOME"]))
        if isinstance(w.login["value"], Exception):
            raise w.login["value"]
        return w.login["value"]

    monkeypatch.setattr(codex_remote_client, "login_status", login_status)
    monkeypatch.setattr(broker, "CODEX", "/fixture/codex")
    short = tempfile.TemporaryDirectory(prefix="rs-")
    runtime = Path(short.name) / "run"
    (runtime / str(os.getuid()) / "systemd").mkdir(parents=True)
    # systemctl --user reaches the manager on systemd/private; no user bus.
    w.bus = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    w.bus.bind(str(runtime / str(os.getuid()) / "systemd" / "private"))
    linger = Path(short.name) / "linger"
    linger.mkdir()
    (linger / w.user).touch()
    w.linger = linger
    monkeypatch.setattr(local_resume, "USER_RUNTIME", runtime)
    monkeypatch.setattr(local_resume, "LINGER", linger)
    w.unit = {"load": "loaded", "active": "inactive", "result": "success", "starts": 0, "start_code": 0,
              "show_code": 0, "others": [], "list_code": 0}
    w.unit_name = "sucoder-resume@" + local_resume.instance_name(PROJECT, THREAD) + ".service"

    def systemctl(*args):
        w.calls.append(("systemctl", *args))
        if args[:2] == ("show", "--property=InvocationID"):
            invocation = "%032x" % w.unit["starts"] if w.unit["active"] in ("activating", "active") else ""
            return subprocess.CompletedProcess(args, 0, invocation + "\n", "")
        if args[0] == "reset-failed":
            assert args[1:] == ("--", w.unit_name)
            w.unit.update(active="inactive", result="success")
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "show":
            assert args[1] == "--property=LoadState,ActiveState,Result"
            return subprocess.CompletedProcess(args, w.unit["show_code"], "LoadState=%s\nActiveState=%s\nResult=%s\n" % (
                w.unit["load"], w.unit["active"], w.unit["result"]), "")
        if args[0] == "list-units":
            assert args[-2:] == ("--", "sucoder-resume@*") and "--state=active,activating,reloading,deactivating" in args
            lines = "".join("%s loaded %s running x\n" % (name, state) for name, state in w.unit["others"])
            return subprocess.CompletedProcess(args, w.unit["list_code"], lines, "")
        assert args[:3] == ("start", "--no-block", "--")
        w.unit["starts"] += 1
        if isinstance(w.unit["start_code"], Exception):
            raise w.unit["start_code"]
        if not w.unit["start_code"]:
            w.unit["active"] = "activating"
        return subprocess.CompletedProcess(args, w.unit["start_code"], "", "")

    monkeypatch.setattr(local_resume, "systemctl", systemctl)
    w.server = {"live": False, "loaded": []}
    (w.run / "remote.json").write_text("{}")
    monkeypatch.setattr(local_messages, "load_receipt", lambda path: {
        "pid": os.getpid(), "socket": "/owned.sock", "installation_id": "owner",
        "start": local_messages.process_start(os.getpid()) if w.server["live"] else "0"})

    class Server:
        def __init__(self, path, timeout):
            assert path == "/owned.sock"

        def close(self):
            pass

        def call(self, method, params=None):
            w.calls.append((method, params))
            if method == "remoteControl/status/read":
                return {"installationId": "owner"}
            if method == "thread/loaded/list":
                return {"data": list(w.server["loaded"])}
            if method == "thread/read":
                return {"thread": {"source": "vscode", "cwd": w.project, "status": {"type": "idle"}}}
            if method == "thread/resume":
                w.server["loaded"].append(params["threadId"])
                return {"thread": {"id": params["threadId"]}}
            raise AssertionError("resume must not call " + method)

    monkeypatch.setattr(local_messages, "RPC", Server)
    yield w
    w.bus.close()
    short.cleanup()


def methods(w):
    return [call[0] for call in w.calls]


def resume_records(w):
    store = w.receipts / "resume"
    return sorted(str(p.relative_to(store)) for p in store.rglob("*")) if store.exists() else []


def assert_public(response):
    assert THREAD not in json.dumps(response) and OTHER not in json.dumps(response)
    assert str(Path.home()) not in json.dumps(response)


# ----------------------------------------------------------------- admission and ownership


def test_admission_and_ownership_precede_any_resume_lookup(world, monkeypatch):
    resume = Mock(side_effect=AssertionError("unauthorized resume reached project state"))
    monkeypatch.setattr(local_resume, "resume", resume)
    monkeypatch.setattr(local_messages, "_candidates", Mock(side_effect=AssertionError("discovery")))
    assert exchange(query(), admitted_uid=os.getuid() + 1) == {"state": "denied"}
    assert exchange(query(), projects={"Different_agent"}) == {"state": "not_found"}
    broker._save_receipt(ID, dict(world.record, local_broker_uid=os.getuid() + 1))
    assert exchange(query()) == exchange(query(msg_id="ffffffff")) == {"state": "not_found"}
    for request in (dict(query(), thread=THREAD), dict(query(), dry_run="yes"), dict(query(), id="../" + ID),
                    {"operation": "resume", "id": ID}, dict(query(), project=PROJECT),
                    dict(query(), operation=["resume"])):
        assert exchange(request) == {"state": "invalid"}
    resume.assert_not_called()
    assert not resume_records(world) and world.calls == []


def test_reply_and_resume_share_the_receipt_ownership_check(world, monkeypatch):
    seen = []
    original = broker._owned_receipt

    def spy(*args):
        seen.append(args)
        return original(*args)

    monkeypatch.setattr(broker, "_owned_receipt", spy)
    monkeypatch.setattr(local_messages, "broker_answer", lambda entry, **kwargs: {"state": "no_reply"})
    assert exchange({"operation": "reply", "id": ID})["state"] == "no_reply"
    assert exchange(query(dry_run=True))["state"] == "would_start"
    assert seen == [(os.getuid(), PROJECTS, ID, None)] * 2


def test_dynamic_admission_rechecks_opt_out_before_reply_and_resume(world, monkeypatch):
    policy = {"projects": frozenset(), "root": world.home / "projects"}
    lookup = {"operation": "reply", "id": ID}
    monkeypatch.setattr(local_messages, "broker_answer", lambda entry, **kwargs: {"state": "no_reply"})
    assert exchange(lookup, **policy) == {"state": "no_reply"}
    assert exchange(query(dry_run=True), **policy)["state"] == "would_start"
    manifest = Path(world.project) / "project.yaml"
    manifest.write_text("version: 1\nrepos: {}\nmessaging: false\n")
    before = list(world.calls)
    assert exchange(lookup, **policy) == {"state": "not_found"}
    assert exchange(query(), **policy) == {"state": "not_found"}
    assert world.calls == before and not resume_records(world)
    manifest.write_text("version: 1\nrepos: {}\n")
    assert exchange(query(dry_run=True), **policy)["state"] == "would_start"


def test_foreign_receipt_and_wrong_peer_never_read_a_project_manifest(world, monkeypatch):
    read = Mock(side_effect=AssertionError("read policy before caller check"))
    monkeypatch.setattr(broker, "_messaging_enabled", read)
    policy = {"projects": frozenset(), "root": world.home / "projects"}
    assert exchange(query(), admitted_uid=os.getuid() + 1, **policy) == {"state": "denied"}
    broker._save_receipt(ID, dict(world.record, local_broker_uid=os.getuid() + 1))
    assert exchange(query(), **policy) == {"state": "not_found"}
    assert exchange({"operation": "reply", "id": ID}, **policy) == {"state": "not_found"}
    read.assert_not_called()


# ----------------------------------------------------------------- live servers


def test_already_live_reports_identity_without_unit_or_load(world):
    world.server.update(live=True, loaded=[THREAD])
    for dry_run in (True, False):
        response = exchange(query(dry_run))
        assert response == {"state": "live", "id": ID, "project": PROJECT, "receipt": None}
    assert "thread/resume" not in methods(world) and "systemctl" not in methods(world)
    assert "login" not in methods(world) and not resume_records(world)


def test_idle_live_server_gets_the_receipts_conversation_without_unit(world):
    world.server["live"] = True
    assert exchange(query(dry_run=True))["state"] == "would_load"
    assert world.server["loaded"] == [] and not resume_records(world)
    response = exchange(query())
    assert response["state"] == "live" and response["receipt"]["unit"].startswith("sucoder-resume@Foo_agent.")
    assert_public(response)
    assert ("thread/resume", {"threadId": THREAD, "cwd": world.project}) in world.calls
    # The load is verified with a fresh listing after thread/resume.
    after = methods(world)[methods(world).index("thread/resume") + 1:]
    assert "thread/loaded/list" in after
    assert world.server["loaded"] == [THREAD]
    # The same preconditions as a start, login last, and never a unit start.
    assert not starts(world) and methods(world).index("login") < methods(world).index("thread/resume")
    assert exchange(query()) == response


def test_a_load_between_the_two_looks_is_live_not_busy(world, monkeypatch):
    """The unit's helper can load the conversation between discovery and listing."""
    world.server["live"] = True
    original = local_messages._candidates

    def candidates(*args):
        found = original(*args)
        world.server["loaded"] = [THREAD]
        return found

    monkeypatch.setattr(local_messages, "_candidates", candidates)
    assert exchange(query()) == {"state": "live", "id": ID, "project": PROJECT, "receipt": None}
    assert "thread/resume" not in methods(world)


def test_different_live_conversation_is_refused_without_unit(world):
    world.server.update(live=True, loaded=[OTHER])
    for dry_run in (True, False):
        assert exchange(query(dry_run)) == {"state": "busy", "id": ID, "project": PROJECT, "receipt": None}
    assert "thread/resume" not in methods(world) and "systemctl" not in methods(world)


def test_idle_server_of_another_run_is_uncertain(world, monkeypatch):
    other = world.run.parent / ("b" * 32)
    other.mkdir()
    (other / "remote.json").write_text("{}")
    (world.run / "remote.json").unlink()
    world.server["live"] = True
    assert exchange(query()) == {"state": "uncertain", "id": ID, "project": PROJECT, "receipt": None,
                                 "reason": "run"}
    assert "thread/resume" not in methods(world)


# ----------------------------------------------------------------- no live server


def test_first_request_starts_one_unit_and_writes_a_separate_resume_receipt(world):
    response = exchange(query())
    assert response["state"] == "starting" and world.unit["starts"] == 1
    assert_public(response)
    instance = local_resume.instance_name(PROJECT, THREAD)
    assert response["receipt"]["unit"] == "sucoder-resume@" + instance + ".service"
    assert THREAD not in instance
    assert resume_records(world) == ["receipts", "receipts/" + ID + ".json", "units", "units/" + instance + ".json"]
    assert sorted(p.name for p in world.receipts.iterdir()) == [ID + ".json", "resume"]
    target = json.loads((world.receipts / "resume" / "units" / (instance + ".json")).read_text())
    assert (target["thread"], target["run"], target["cwd"]) == (THREAD, str(world.run), world.project)
    for path in (world.receipts / "resume").rglob("*"):
        assert path.stat().st_mode & 0o077 == 0
    start = [call for call in world.calls if call[:2] == ("systemctl", "start")]
    assert start == [("systemctl", "start", "--no-block", "--", "sucoder-resume@" + instance + ".service")]
    login = [call for call in world.calls if call[0] == "login"]
    assert login == [("login", "/fixture/codex", str(world.run / "home"))]


def test_replay_returns_the_same_receipt_and_never_starts_twice(world, monkeypatch):
    first = exchange(query())
    for active in ("activating", "active"):
        world.unit["active"] = active
        # A stopped and restarted socket unit is a new broker process with
        # no memory: only the private store and the unit state carry over.
        assert exchange(query()) == first
    assert world.unit["starts"] == 1
    world.server.update(live=True, loaded=[THREAD])
    assert exchange(query()) == dict(first, state="live")
    assert world.unit["starts"] == 1


def test_a_second_receipt_for_the_same_conversation_shares_the_unit(world, monkeypatch):
    exchange(query())
    broker._save_receipt("cafecafe", dict(world.record, id="cafecafe"))
    second = exchange(query(msg_id="cafecafe"))
    assert second["state"] == "starting" and world.unit["starts"] == 1
    assert second["receipt"]["unit"] == exchange(query())["receipt"]["unit"]


def test_replay_after_an_unconfirmed_start_never_starts_again(world):
    """Charter replay: an inactive unit does not prove the start never happened."""
    world.unit["start_code"] = 1
    first = exchange(query())
    assert first["state"] == "launch_unknown" and first["receipt"]
    assert first["attempt"]["count"] == 1 and world.unit["starts"] == 1
    for dry_run in (False, True, False):
        assert exchange(query(dry_run)) == dict(first, state="stopped", reason="retry")
    world.unit["start_code"] = subprocess.TimeoutExpired(["systemctl"], 5)
    assert exchange(query()) == dict(first, state="stopped", reason="retry")
    assert world.unit["starts"] == 1


def test_replay_after_a_failed_or_ended_unit_never_starts_again(world):
    first = exchange(query())
    assert first["state"] == "starting" and first["attempt"]["count"] == 1
    record = json.loads((world.receipts / "resume" / "receipts" / (ID + ".json")).read_text())["attempts"]
    assert record["count"] == 1 and record["last"]["invocation"] == "%032x" % 1
    assert record["last"]["retry"] is False and record["last"]["joined"] is False
    world.unit["active"] = "active"
    assert exchange(query()) == first
    for ended, result, state in (("failed", "exit-code", "failed"), ("inactive", "success", "stopped")):
        world.unit.update(active=ended, result=result)
        assert exchange(query()) == dict(first, state=state, reason="retry")
    assert world.unit["starts"] == 1 and not [call for call in world.calls if "reset-failed" in call]


def test_retry_starts_exactly_once_and_never_beside_a_running_unit(world):
    first = exchange(query())
    world.unit.update(active="failed", result="exit-code")
    assert exchange(query(dry_run=True, retry=True)) == dict(first, state="would_start")
    assert world.unit["starts"] == 1
    again = exchange(query(retry=True))
    assert again["state"] == "starting" and again["receipt"] == first["receipt"]
    assert again["attempt"]["count"] == 2 and again["attempt"]["started_at"] > first["attempt"]["started_at"]
    assert world.unit["starts"] == 2
    resets = [call for call in world.calls if call[:2] == ("systemctl", "reset-failed")]
    assert resets == [("systemctl", "reset-failed", "--", world.unit_name)]
    # While it runs, a retry starts nothing; a plain replay neither.
    for retry in (True, False):
        assert exchange(query(retry=retry)) == again
    world.unit.update(active="inactive")
    assert exchange(query(retry=True))["attempt"]["count"] == 3
    assert world.unit["starts"] == 3 and len([c for c in world.calls if "reset-failed" in c]) == 1


def test_a_start_limited_unit_needs_a_retry(world):
    world.unit.update(active="failed", result="start-limit-hit")
    assert exchange(query()) == expected("failed", "start_limit") and world.unit["starts"] == 0
    assert exchange(query(retry=True))["state"] == "starting" and world.unit["starts"] == 1


def test_the_original_request_form_without_retry_is_accepted(world):
    request = {"operation": "resume", "id": ID, "dry_run": True}
    assert exchange(request)["state"] == "would_start"
    assert exchange(dict(request, retry="yes")) == {"state": "invalid"}


def test_a_stale_resume_receipt_from_another_binding_is_uncertain(world):
    exchange(query())
    receipt = world.receipts / "resume" / "receipts" / (ID + ".json")
    entry = json.loads(receipt.read_text())
    for field, value in (("project", "Other_agent"), ("instance", "Foo_agent.fedcba9876543210")):
        private_json(receipt, dict(entry, **{field: value}))
        world.unit["active"] = "inactive"
        for retry in (False, True):
            assert exchange(query(retry=retry)) == expected("uncertain", "receipt")
    assert world.unit["starts"] == 1


def test_message_ids_skip_those_with_a_resume_receipt(world, monkeypatch):
    exchange(query())
    os.unlink(world.receipts / (ID + ".json"))
    ids = iter([ID, "cafecafe"])
    monkeypatch.setattr(broker, "new_message_id", lambda: next(ids))
    assert broker._receipt_id() == "cafecafe"


def test_a_load_that_may_have_happened_is_launch_unknown(world, monkeypatch):
    """After the resume receipt or thread/resume, a failure is pending (4), never unavailable."""
    world.server["live"] = True
    original = local_messages.RPC

    class Applied(original):
        def call(self, method, params=None):
            result = super().call(method, params)
            if method == "thread/resume":
                raise codex_remote_client.RemoteError("owned-socket request timed out")
            return result

    monkeypatch.setattr(local_messages, "RPC", Applied)
    first = exchange(query())
    assert first["state"] == "launch_unknown" and first["reason"] == "load" and first["receipt"]
    monkeypatch.setattr(local_messages, "RPC", original)
    # The server applied it: a replay reports the loaded conversation.
    assert exchange(query()) == {"state": "live", "id": ID, "project": PROJECT, "receipt": first["receipt"]}
    assert not starts(world)


def test_thread_resume_gets_a_deadline_of_its_own(world, monkeypatch):
    world.server["live"] = True
    timeouts = []
    original = local_messages._server

    def server(run, timeout=5):
        timeouts.append(timeout)
        return original(run, timeout)

    monkeypatch.setattr(local_messages, "_server", server)
    assert exchange(query())["state"] == "live"
    # Discovery and listings stay short; the load has its own connection.
    assert local_resume.LOAD_TIMEOUT in timeouts and timeouts.count(local_resume.LOAD_TIMEOUT) == 1


def test_any_failure_after_placement_is_launch_unknown(world, monkeypatch):
    """Phase-6 nit: an unexpected exception once the start is recorded, or a load sent, is pending (4)."""
    world.unit["start_code"] = ValueError("unexpected")
    first = exchange(query())
    assert first["state"] == "launch_unknown" and first["reason"] == "unit_start" and world.unit["starts"] == 1
    world.server["live"] = True
    broker._save_receipt("cafecafe", dict(world.record, id="cafecafe"))
    monkeypatch.setattr(local_resume, "load_server", Mock(side_effect=ValueError("unexpected")))
    loaded = exchange(query(msg_id="cafecafe"))
    assert loaded["state"] == "launch_unknown" and loaded["reason"] == "load" and loaded["receipt"]


def test_dry_run_reports_and_changes_nothing(world):
    snapshot = sorted(p for p in world.receipts.rglob("*"))
    assert exchange(query(dry_run=True))["state"] == "would_start"
    world.unit["active"] = "active"
    assert exchange(query(dry_run=True))["state"] == "starting"
    assert world.unit["starts"] == 0 and sorted(p for p in world.receipts.rglob("*")) == snapshot
    assert not [call for call in world.calls if call[:2] == ("systemctl", "start")]


def starts(w):
    return [call for call in w.calls if call[:2] == ("systemctl", "start")]


def test_not_logged_in_names_login_and_starts_nothing(world):
    world.login["value"] = False
    response = exchange(query())
    assert response == {"state": "not_logged_in", "id": ID, "project": PROJECT, "receipt": None,
                        "reason": "login"}
    world.login["value"] = codex_remote_client.RemoteError("unknown")
    assert exchange(query())["reason"] == "login_check"
    assert not starts(world) and not resume_records(world)


def test_no_user_manager_names_linger(world):
    (world.linger / world.user).unlink()
    assert exchange(query()) == {"state": "no_user_manager", "id": ID, "project": PROJECT, "receipt": None,
                                 "reason": "linger"}
    (world.linger / world.user).touch()
    world.bus.close()
    runtime = local_resume.USER_RUNTIME / str(os.getuid())
    os.unlink(runtime / "systemd" / "private")
    assert exchange(query())["state"] == "no_user_manager"
    assert "systemctl" not in methods(world) and not resume_records(world)
    # The user bus alone also reaches the manager (dbus-user-session).
    with socket.socket(socket.AF_UNIX) as bus:
        bus.bind(str(runtime / "bus"))
        assert exchange(query())["state"] == "starting"


def pending_store(run, kind):
    import sqlite3
    if kind == "goal":
        with sqlite3.connect(run / "db" / "goals_1.sqlite") as db:
            db.execute("create table thread_goals (thread_id text, status text)")
            db.execute("insert into thread_goals values (?, 'active')", (THREAD,))
    else:
        with sqlite3.connect(run / "db" / "queue_1.sqlite") as db:
            db.execute("create table queued_items (id text, thread_id text, payload_json text, queue_order integer)")
            db.execute("insert into queued_items values ('q', ?, '{}', 0)", (OTHER,))


def break_run(w, case):
    """One reason the receipt's run is not the launcher's own reusable run, or unsafe to load."""
    owner = dict(w.owner)
    if case == "rollout":
        w.rollout.unlink()
    elif case == "archived":
        archive = w.run / "home" / "archived_sessions"
        archive.mkdir()
        w.rollout.rename(archive / w.rollout.name)
    elif case == "project":
        os.unlink(Path(w.project) / "project.yaml")
    elif case == "scope":
        moved = dict(w.record["local_codex"], run=str(w.state / "state/codex" / ("f" * 64) / ("a" * 32)))
        broker._save_receipt(ID, dict(w.record, local_codex=moved))
    elif case == "stale-run":
        (w.run.parent / "latest-run").write_text("b" * 32 + "\n")
    elif case == "no-latest-run":
        (w.run.parent / "latest-run").unlink()
    elif case == "no-db":
        os.rmdir(w.run / "db")
    elif case == "live-owner":
        private_json(w.run / "owner.json", dict(owner, runner_pid=os.getpid()))
    elif case == "shared-home":
        private_json(w.run / "owner.json", dict(owner, private_home=False))
    elif case == "corrupt-owner":
        (w.run / "owner.json").write_text("{")
    elif case == "no-run-json":
        os.unlink(w.run / "run.json")
    elif case == "other-home":
        meta = json.loads((w.run / "run.json").read_text())
        private_json(w.run / "run.json", dict(meta, codex_home_real="/elsewhere/home"))
    elif case == "other-durable":
        private_json(w.run / "owner.json", dict(owner, durable="/elsewhere/durable"))
    elif case == "pending-goal":
        pending_store(w.run, "goal")
    elif case == "pending-queue":
        pending_store(w.run, "queue")
    elif case == "login":
        w.login["value"] = False
    elif case == "other-conversation":
        w.unit["others"] = [("sucoder-resume@" + PROJECT + ".fedcba9876543210.service", "activating")]
    else:
        raise AssertionError(case)


RUN_REFUSALS = [
    ("rollout", "missing", "rollout"),
    ("archived", "missing", "rollout"),
    ("project", "missing", "project"),
    ("scope", "uncertain", "scope"),
    ("stale-run", "uncertain", "run"),
    ("no-latest-run", "uncertain", "run"),
    ("shared-home", "uncertain", "owner"),
    ("no-run-json", "uncertain", "owner"),
    ("other-home", "uncertain", "owner"),
    ("other-durable", "uncertain", "owner"),
    ("pending-goal", "pending_work", "active_goal"),
    ("pending-queue", "pending_work", "queued"),
    ("login", "not_logged_in", "login"),
    ("other-conversation", "busy", None),
]


def expected(state, reason):
    response = {"state": state, "id": ID, "project": PROJECT, "receipt": None}
    if reason:
        response["reason"] = reason
    return response


@pytest.mark.parametrize("case, state, reason", RUN_REFUSALS + [
    ("no-db", "uncertain", "run"),
    ("live-owner", "uncertain", "owner"),
    ("corrupt-owner", "uncertain", "owner"),
])
def test_refusals_before_a_start_place_nothing(world, case, state, reason):
    break_run(world, case)
    for dry_run in (True, False):
        assert exchange(query(dry_run)) == expected(state, reason)
    assert not starts(world) and not resume_records(world)
    assert "thread/resume" not in methods(world)


@pytest.mark.parametrize("case, state, reason", RUN_REFUSALS)
def test_loading_into_an_idle_server_applies_the_same_checks_first(world, case, state, reason):
    """Charter: the idle-load path refuses exactly as the start path, and its dry run predicts it."""
    world.server["live"] = True
    break_run(world, case)
    for dry_run in (True, False):
        assert exchange(query(dry_run)) == expected(state, reason)
    assert "thread/resume" not in methods(world) and not starts(world) and not resume_records(world)


@pytest.mark.parametrize("case, state, reason", [
    ("unit-state", "unavailable", "unit_state"),
    ("unit-deactivating", "unavailable", "unit_state"),
    ("unit-template", "unavailable", "unit_template"),
    ("start-limit", "failed", "start_limit"),
    ("unit-list", "unavailable", "unit_state"),
])
def test_unit_state_refusals_place_nothing(world, case, state, reason):
    if case == "unit-state":
        world.unit["show_code"] = 1
    elif case == "unit-deactivating":
        world.unit["active"] = "deactivating"
    elif case == "unit-template":
        world.unit["load"] = "not-found"
    elif case == "start-limit":
        world.unit.update(active="failed", result="start-limit-hit")
    elif case == "unit-list":
        world.unit["list_code"] = 1
    for dry_run in (True, False):
        assert exchange(query(dry_run)) == expected(state, reason)
    assert not starts(world) and not resume_records(world)


@pytest.mark.parametrize("command", [
    ["bash", "-c", "<4087 bytes elided>", "sucoder-codex-remote", "terminal", "3", "codex", "app-server"],
    ["bash", "-lc", "<5000 bytes elided>"],
])
def test_a_terminal_or_nvm_wrapped_launcher_run_is_resumable(world, command):
    """Operator decision: any launcher-owned private-home run, relaunched headless."""
    private_json(world.run / "owner.json", dict(world.owner, command=command))
    assert exchange(query(dry_run=True))["state"] == "would_start"
    assert exchange(query())["state"] == "starting" and world.unit["starts"] == 1


def test_another_projects_unit_is_not_busy(world):
    world.unit["others"] = [("sucoder-resume@Other_agent.fedcba9876543210.service", "active"),
                            ("sucoder-resume@Foo_agent.x_agent.fedcba9876543210.service", "active")]
    assert exchange(query())["state"] == "starting"


def test_refusal_order_puts_cheap_checks_first_and_login_last(world):
    """User manager, unit, run ownership, rollout, project, pending work, busy, then login."""
    (world.linger / world.user).unlink()
    world.unit["load"] = "not-found"
    (world.run.parent / "latest-run").write_text("b" * 32 + "\n")
    world.rollout.unlink()
    os.unlink(Path(world.project) / "project.yaml")
    pending_store(world.run, "goal")
    world.unit["others"] = [("sucoder-resume@" + PROJECT + ".fedcba9876543210.service", "active")]
    world.login["value"] = False
    steps = [("no_user_manager", lambda: (world.linger / world.user).touch()),
             ("unavailable", lambda: world.unit.update(load="loaded")),
             ("uncertain", lambda: (world.run.parent / "latest-run").write_text(world.run.name)),
             ("missing", lambda: world.rollout.write_text("{}\n")),
             ("missing", lambda: Path(world.project, "project.yaml").write_text("version: 1\nrepos: {}\n")),
             ("pending_work", lambda: os.unlink(world.run / "db" / "goals_1.sqlite")),
             ("busy", lambda: world.unit.update(others=[])),
             ("not_logged_in", lambda: world.login.update(value=True)),
             ("starting", None)]
    for state, repair in steps:
        assert exchange(query())["state"] == state
        assert not starts(world) or state == "starting"
        if repair:
            repair()
    assert [call[0] for call in world.calls if call[0] == "login"] == ["login", "login"]


def test_unreadable_store_or_corrupt_binding_is_unavailable(world):
    broker._save_receipt(ID, dict(world.record, local_codex=dict(world.record["local_codex"], thread="../x")))
    assert exchange(query())["reason"] == "receipt"
    broker._save_receipt(ID, world.record)
    (world.receipts / "resume").mkdir(mode=0o755)
    (world.receipts / "resume").chmod(0o755)
    assert exchange(query())["reason"] == "store"
    assert world.unit["starts"] == 0


def test_instance_names_hide_the_conversation_and_reject_unsafe_input():
    instance = local_resume.instance_name(PROJECT, THREAD)
    assert instance == local_resume.instance_name(PROJECT, THREAD) != local_resume.instance_name(PROJECT, OTHER)
    assert local_resume._INSTANCE.fullmatch(instance) and THREAD[:8] not in instance
    for project, thread in (("../x_agent", THREAD), ("Foo", THREAD), (PROJECT, "../" + THREAD)):
        with pytest.raises(ValueError):
            local_resume.instance_name(project, thread)


def test_broker_login_check_uses_the_project_login_rule(tmp_path, monkeypatch):
    """The real rule against scripted ``codex login status`` outputs, no socket."""
    script = tmp_path / "codex"
    script.write_text('#!/bin/sh\necho "$CODEX_HOME" > "$0.home"\nprintf %s "$OUT"; exit "$CODE"\n')
    script.chmod(0o755)
    for out, code, expected in (("Logged in using ChatGPT", 0, True), ("Not logged in", 1, False),
                                ("API key configured - sk-***", 0, False)):
        env = {"PATH": "/usr/bin:/bin", "CODEX_HOME": str(tmp_path / "home"), "OUT": out, "CODE": str(code)}
        assert codex_remote_client.login_status(str(script), env=env, timeout=5,
                                                stdin=subprocess.DEVNULL) is expected
    env = dict(env, OUT="config error", CODE="2")
    with pytest.raises(codex_remote_client.RemoteError):
        codex_remote_client.login_status(str(script), env=env, timeout=5)
    assert (tmp_path / "codex.home").read_text().strip() == str(tmp_path / "home")


def test_installed_codex_reports_an_unsigned_home_as_not_logged_in(tmp_path):
    from tests.codex_app_server import codex_path

    if not codex_path():
        pytest.skip("requires installed Codex")
    home = tmp_path / "home"
    home.mkdir()
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "CODEX_HOME": str(home)}
    assert codex_remote_client.login_status(codex_path(), env=env, timeout=30, stdin=subprocess.DEVNULL) is False


def test_broker_codex_option_must_be_absolute(monkeypatch, capsys):
    try:
        caller = pwd.getpwnam("nobody").pw_uid
    except KeyError:
        pytest.skip("needs a second local account")
    if caller == os.getuid() or os.getuid() == 0:
        pytest.skip("needs a non-root agent distinct from the caller")
    monkeypatch.setattr("sys.argv", ["broker", "--caller-uid", str(caller), "--project", PROJECT, "--codex", "codex"])
    with pytest.raises(SystemExit) as err:
        broker.main()
    assert err.value.code == 2 and "--codex must be an absolute path" in capsys.readouterr().err


def test_broker_run_as_a_module_hands_codex_to_the_resume_route(tmp_path, monkeypatch):
    """Round 4, CI step 3: under `python -m` the broker is __main__ and the resume route imports a
    second copy of the module, so --codex was set on the wrong one and login used PATH's codex."""
    import runpy
    try:
        caller = pwd.getpwnam("nobody").pw_uid
    except KeyError:
        pytest.skip("needs a second local account")
    if caller == os.getuid() or os.getuid() == 0:
        pytest.skip("needs a non-root agent distinct from the caller")
    script = tmp_path / "codex"
    script.write_text('#!/bin/sh\n[ -e "$CODEX_HOME/approved" ] && { echo "Logged in using ChatGPT"; exit 0; }\n'
                      'echo "Not logged in" >&2; exit 1\n')
    script.chmod(0o755)
    monkeypatch.setattr(broker, "CODEX", None)
    copy = runpy.run_module("sucoder.local_message_broker", run_name="sucoder_broker_as_main")
    served = []

    class Connection:
        def __init__(self, fileno):
            self.fileno = fileno

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            os.close(self.fileno)

    copy["socket"] = SimpleNamespace(socket=Connection)
    copy["serve_connection"] = lambda conn, uid, projects, root: served.append((uid, sorted(projects), root))
    monkeypatch.setattr("sys.argv", ["broker", "--caller-uid", str(caller), "--project", PROJECT,
                                     "--codex", str(script)])
    copy["main"]()
    assert served == [(caller, [PROJECT], None)]
    for extra, expected in [([], []), (["--project", PROJECT], [PROJECT])]:
        monkeypatch.setattr("sys.argv", ["broker", "--caller-uid", str(caller), "--projects-root", str(tmp_path),
                                         "--codex", str(script), *extra])
        copy["main"]()
        assert served[-1] == (caller, expected, tmp_path)
    assert broker.CODEX == str(script)
    run = tmp_path / "run"
    (run / "home").mkdir(parents=True)
    with pytest.raises(local_resume.Refusal) as refused:
        local_resume.check_login(run)
    assert refused.value.state == "not_logged_in"
    (run / "home" / "approved").touch()
    local_resume.check_login(run)  # the configured binary, not PATH's codex


# ----------------------------------------------------------------- client


@contextmanager
def scripted_broker(monkeypatch, response):
    requests = []

    @contextmanager
    def channel():
        yield object()

    monkeypatch.setattr(broker, "_broker_channel", channel)
    monkeypatch.setattr(broker, "_write_frame", lambda conn, value: requests.append(value))
    monkeypatch.setattr(broker, "_read_frame", lambda *args: response)
    yield requests


RECEIPT = {"requested_at": "2026-12-01T18:00:00.123456Z", "unit": "sucoder-resume@Foo_agent.0123456789abcdef.service"}


@pytest.mark.parametrize("state, code, text", [
    ("live", 0, "is loaded in local:Foo_agent"),
    ("starting", 4, "repeat `sucoder resume local:8e25ab12`"),
    ("launch_unknown", 4, "Do not create a new receipt"),
    ("would_load", 4, "would load"),
    ("would_start", 4, "would start"),
    ("not_found", 1, "receipt not found"),
    ("busy", 1, "different conversation"),
    ("not_logged_in", 3, "complete the Codex sign-in"),
    ("missing", 3, "missing"),
    ("uncertain", 3, "reusable run"),
    ("pending_work", 3, "pause the goal or clear the queue"),
    ("no_user_manager", 3, "loginctl enable-linger"),
    ("failed", 3, "--retry"),
    ("stopped", 3, "--retry"),
    ("unavailable", 3, "unavailable"),
    ("invalid", 3, "unavailable"),
])
def test_client_exit_codes_and_json(state, code, text, cli_runner, monkeypatch):
    response = {"state": state, "id": ID, "project": PROJECT, "receipt": RECEIPT, "thread": THREAD,
                "run": "/home/coder/.sucoder-project-state/x", "reason": "rollout"}
    with scripted_broker(monkeypatch, response) as requests:
        result = cli_runner("resume", "local:" + ID)
        assert result.exit_code == code and text in result.output, result.output
        assert THREAD not in result.output
        as_json = cli_runner("resume", "local:" + ID, "--json", "--dry-run")
    assert as_json.exit_code == code
    view = json.loads(as_json.stdout)
    assert view == {"state": state, "id": ID, "project": PROJECT, "receipt": RECEIPT, "reason": "rollout"}
    assert requests == [query(), query(dry_run=True)]


def test_client_keeps_only_validated_public_fields(monkeypatch, capsys):
    response = {"state": "starting", "project": "../etc", "reason": THREAD,
                "receipt": dict(RECEIPT, unit="sucoder-resume@Foo_agent." + THREAD + ".service")}
    with scripted_broker(monkeypatch, response):
        with pytest.raises(typer.Exit) as err:
            broker.resume_delegated(ID, False, as_json=True)
    assert err.value.exit_code == 4
    assert json.loads(capsys.readouterr().out) == {"state": "starting", "id": ID, "project": None, "receipt": None}
    attempt = {"count": 2, "started_at": RECEIPT["requested_at"]}
    with scripted_broker(monkeypatch, {"state": "starting", "attempt": attempt}):
        with pytest.raises(typer.Exit):
            broker.resume_delegated(ID, False, as_json=True)
    assert json.loads(capsys.readouterr().out)["attempt"] == attempt
    with scripted_broker(monkeypatch, {"state": "starting", "attempt": dict(attempt, count=True)}):
        with pytest.raises(typer.Exit):
            broker.resume_delegated(ID, False, as_json=True)
    assert "attempt" not in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("state", ["surprise", ["live"], None, 7])
def test_an_unrecognized_answer_to_a_real_request_is_launch_unknown(state, monkeypatch, capsys):
    """Coordinator contract: it cannot prove nothing was placed (4); a dry run's stays unavailable (3)."""
    for dry_run, code, shown in ((False, 4, "launch_unknown"), (True, 3, "unavailable")):
        with scripted_broker(monkeypatch, {"state": state, "project": PROJECT}):
            with pytest.raises(typer.Exit) as err:
                broker.resume_delegated(ID, dry_run, as_json=True)
        assert err.value.exit_code == code
        assert json.loads(capsys.readouterr().out) == {"state": shown, "id": ID, "project": PROJECT,
                                                       "receipt": None, "reason": "response"}


def test_cli_retry_flag_reaches_the_broker(cli_runner, monkeypatch):
    with scripted_broker(monkeypatch, {"state": "starting", "project": PROJECT}) as requests:
        assert cli_runner("resume", "--retry", "local:" + ID).exit_code == 4
        assert cli_runner("resume", "--retry", "--dry-run", "local:" + ID).exit_code == 4
    assert requests == [query(retry=True), query(dry_run=True, retry=True)]


@pytest.mark.parametrize("failure", [OSError("connection reset"), TimeoutError("timed out"),
                                     ValueError("truncated frame")])
def test_lost_reply_after_sending_is_launch_unknown_never_unavailable(failure, monkeypatch, capsys):
    """Coordinator contract: a request that may have reached the broker is pending (4), not 3."""
    writes = []

    @contextmanager
    def channel():
        yield object()

    def lost(*args):
        raise failure

    monkeypatch.setattr(broker, "_broker_channel", channel)
    monkeypatch.setattr(broker, "_write_frame", lambda conn, value: writes.append(value))
    monkeypatch.setattr(broker, "_read_frame", lost)
    with pytest.raises(typer.Exit) as err:
        broker.resume_delegated(ID, False, as_json=True)
    assert err.value.exit_code == 4
    assert json.loads(capsys.readouterr().out) == {"state": "launch_unknown", "id": ID, "project": None,
                                                   "receipt": None, "reason": "reply_lost"}
    with pytest.raises(typer.Exit) as err:
        broker.resume_delegated(ID, False)
    output = capsys.readouterr()
    assert err.value.exit_code == 4 and "repeat `sucoder resume local:" + ID + "`" in output.err
    assert "Do not create a new receipt" in output.err
    # The write itself failing may still have reached the broker.
    monkeypatch.setattr(broker, "_write_frame", lost)
    with pytest.raises(typer.Exit) as err:
        broker.resume_delegated(ID, False, as_json=True)
    assert err.value.exit_code == 4 and json.loads(capsys.readouterr().out)["state"] == "launch_unknown"
    # A dry run places nothing, so a lost reply stays unavailable.
    with pytest.raises(typer.Exit) as err:
        broker.resume_delegated(ID, True, as_json=True)
    assert err.value.exit_code == 3 and json.loads(capsys.readouterr().out)["state"] == "unavailable"
    assert len(writes) == 2


def test_failures_before_the_request_could_arrive_stay_unavailable(tmp_path, monkeypatch, capsys):
    for failure, reason in ((FileNotFoundError(), "broker_disabled"), (ConnectionRefusedError(), "broker_disabled"),
                            (PermissionError("the local message listener is not operator-owned"), "listener"),
                            (socket.timeout("connect timed out"), "broker")):
        @contextmanager
        def channel(failure=failure):
            raise failure
            yield  # pragma: no cover

        monkeypatch.setattr(broker, "_broker_channel", channel)
        monkeypatch.setattr(broker, "_write_frame", Mock(side_effect=AssertionError("sent")))
        with pytest.raises(typer.Exit) as err:
            broker.resume_delegated(ID, False, as_json=True)
        assert err.value.exit_code == 3
        assert json.loads(capsys.readouterr().out) == {"state": "unavailable", "id": ID, "project": None,
                                                       "receipt": None, "reason": reason}


@pytest.mark.parametrize("argv", [["resume", "local:../" + ID], ["resume", ID], ["resume", "local:" + THREAD],
                                  ["-T", "fake-slurm", "resume", "local:" + ID]])
def test_malformed_resume_arguments_exit_2_without_a_request(argv, cli_runner, monkeypatch):
    monkeypatch.setattr(broker, "_broker_channel", Mock(side_effect=AssertionError("sent a request")))
    assert cli_runner(*argv).exit_code == 2


def test_client_reports_setup_step_when_broker_is_absent(tmp_path, cli_runner, monkeypatch):
    monkeypatch.setattr(broker, "ENDPOINT", str(tmp_path / "absent.sock"))
    result = cli_runner("resume", "local:" + ID)
    assert result.exit_code == 3 and "operator has not enabled the local message broker" in result.output
    as_json = cli_runner("resume", "local:" + ID, "--json")
    assert json.loads(as_json.stdout) == {"state": "unavailable", "id": ID, "project": None, "receipt": None,
                                          "reason": "broker_disabled"}


@pytest.mark.parametrize("peer, greeting, state", [(12345, None, "unavailable"), (0, "denied", "denied")])
def test_client_never_sends_to_an_untrusted_or_refusing_listener(peer, greeting, state, tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "message.sock")
    monkeypatch.setattr(broker, "ENDPOINT", path)
    monkeypatch.setattr(broker, "_peer_uid", lambda conn: peer)
    received = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(path)
        listener.listen()
        listener.settimeout(3)

        def endpoint():
            conn, _ = listener.accept()
            with conn:
                if greeting:
                    broker._write_frame(conn, {"state": greeting})
                conn.settimeout(3)
                received.append(conn.recv(1))

        worker = Thread(target=endpoint)
        worker.start()
        try:
            with pytest.raises(typer.Exit) as err:
                broker.resume_delegated(ID, False, as_json=True)
        finally:
            worker.join(5)
    assert err.value.exit_code == 3 and received == [b""]
    assert json.loads(capsys.readouterr().out)["state"] == state


# ----------------------------------------------------------------- the unit half


def test_unit_launch_uses_the_headless_project_relaunch(tmp_path):
    argv = local_resume._launch_argv(tmp_path / "resume.yaml", "Foo_agent", "a" * 32)
    assert argv[1] == "-I" and argv[2] == "-c" and "resume_relaunch(sys.argv[1:])" in argv[3]
    assert argv[-3:] == [str(tmp_path / "resume.yaml"), "Foo_agent", "a" * 32]


def test_unit_refuses_a_missing_mismatched_or_unsafe_target_before_launching(world, tmp_path, monkeypatch, capsys):
    config = tmp_path / "resume.yaml"
    config.write_text("human_user: %s\nagent_user: %s\nmirror_root: %s\n" % (world.user, world.user, tmp_path))
    instance = local_resume.instance_name(PROJECT, THREAD)
    popen = Mock(side_effect=AssertionError("launched without a valid target"))
    monkeypatch.setattr(local_resume.subprocess, "Popen", popen)
    assert local_resume.main(["run", "--config", str(config), instance]) == 2
    exchange(query())
    target = world.receipts / "resume" / "units" / (instance + ".json")
    entry = json.loads(target.read_text())
    private_json(target, dict(entry, thread=OTHER))
    assert local_resume.main(["run", "--config", str(config), instance]) == 2
    private_json(target, entry)
    # The helper repeats the broker's run checks: never a launch that would
    # start a fresh run or run pending work.
    for case in ("no-db", "pending-goal"):
        if case == "no-db":
            os.rmdir(world.run / "db")
        else:
            (world.run / "db").mkdir()
            pending_store(world.run, "goal")
        assert local_resume.main(["run", "--config", str(config), instance]) == 2
    for bad in ("Foo_agent." + THREAD, "../x_agent.0123456789abcdef", "Foo_agent:0123456789abcdef", "Foo_agent"):
        assert local_resume.main(["run", "--config", str(config), bad]) == 2
    popen.assert_not_called()
    err = capsys.readouterr().err
    assert "uncertain (run)" in err and "pending_work (active_goal)" in err


def test_unit_never_loads_pending_work_that_appears_after_the_launch(world, tmp_path, monkeypatch, capsys):
    """Charter no-turn: the helper checks pending work again just before thread/resume."""
    instance = local_resume.instance_name(PROJECT, THREAD)
    exchange(query())
    monkeypatch.setattr(local_resume, "_launch_argv", lambda *a: ["sleep", "60"])
    monkeypatch.setattr(local_resume, "_live_servers", lambda scope: [])

    def ready(*args, **kwargs):
        pending_store(world.run, "queue")
        return {"local_ready": True}

    monkeypatch.setattr(local_resume.codex_remote_client, "request", ready)
    monkeypatch.setattr(local_resume, "load_server", Mock(side_effect=AssertionError("loaded pending work")))
    assert local_resume.run_unit(instance, tmp_path / "unused.yaml") == 1
    assert "pending_work (queued)" in capsys.readouterr().err


DRAINING_TREE = """
import subprocess, sys, time
drain = (
    "import signal, sys, time\\n"
    "def stop(*_):\\n"
    "    time.sleep(1.5)\\n"
    "    open(sys.argv[1], 'w').write('sealed')\\n"
    "    sys.exit(0)\\n"
    "signal.signal(signal.SIGTERM, stop)\\n"
    "open(sys.argv[2], 'w').close()\\n"
    "time.sleep(60)\\n"
)
subprocess.Popen([sys.executable, "-c", drain, sys.argv[1], sys.argv[2]])
time.sleep(60)
"""


def test_unit_outlives_the_launchs_orderly_shutdown(tmp_path):
    """Charter stop: the launcher process may exit at once while its runner still drains.

    The direct child dies on SIGTERM, as the launcher's Python process does in
    subprocess launch mode, while a process of its group keeps draining. The
    helper returns only after the whole group is gone, and a requested stop is
    a success.
    """
    import signal
    import sys
    import time
    marker, ready = tmp_path / "sealed", tmp_path / "draining"
    child = subprocess.Popen([sys.executable, "-c", DRAINING_TREE, str(marker), str(ready)], start_new_session=True)
    deadline = time.monotonic() + 30
    while not ready.exists():  # the draining process has its SIGTERM handler
        assert time.monotonic() < deadline
        time.sleep(0.05)
    started = time.monotonic()
    assert local_resume._finish(child, [signal.SIGTERM]) == 0
    assert marker.read_text() == "sealed" and time.monotonic() - started >= 1.4
    with pytest.raises(ProcessLookupError):
        os.killpg(child.pid, 0)


def test_headless_relaunch_reuses_only_the_recorded_run_and_creates_no_project(tmp_path, monkeypatch, capsys):
    from sucoder import project_cli
    user = pwd.getpwuid(os.getuid()).pw_name
    config = tmp_path / "resume.yaml"
    config.write_text("human_user: %s\nagent_user: %s\nmirror_root: %s\n"
                      "agent_launcher: {command: [codex], codex_remote_control: terminal, launch_mode: subprocess}\n"
                      % (user, user, tmp_path))
    monkeypatch.setattr(project_cli, "_project_root", lambda _user: tmp_path / "projects")
    monkeypatch.setattr(project_cli, "run_startup_checks", lambda *a, **k: None)
    assert project_cli.resume_relaunch([str(config), "Example_agent", "a" * 32]) == 1
    assert "No project to resume" in capsys.readouterr().err and not (tmp_path / "projects").exists()
    assert project_cli.resume_relaunch([str(config), "Example", "a" * 32]) == 2
    project_cli.open_project(tmp_path / "projects", "Example")
    seen = {}

    def launch(self, ctx, **kwargs):
        seen.update(kwargs, launcher=ctx.settings.agent_launcher)
        return 0

    monkeypatch.setattr(project_cli, "_attach_project", lambda *a, **k: None)
    monkeypatch.setattr(project_cli.MirrorManager, "launch_agent", launch)
    assert project_cli.resume_relaunch([str(config), "Example_agent", "a" * 32]) == 0
    assert seen["codex_state_require_run"] == "a" * 32 and seen["codex_state_unattended"] is True
    assert seen["project_private_home"] is True
    assert seen["launcher"].codex_remote_control == "server" and seen["launcher"].launch_mode == "exec"


def test_runner_command_and_runner_refuse_any_other_run(tmp_path, monkeypatch):
    """--require-run: the runner reuses exactly that run or starts nothing."""
    from sucoder import codex_state, codex_state_runner as runner
    argv = codex_state.runner_command("runner.py", "f" * 64, ["codex"], durable_root="/d", checkpoint_minutes=10,
                                      checkpoint_timeout_seconds=30, private_home=True, unattended=True,
                                      require_run="a" * 32)
    assert argv[argv.index("--require-run") + 1] == "a" * 32 and "--unattended" in argv
    with pytest.raises(ValueError):
        codex_state.runner_command("runner.py", "f" * 64, ["codex"], durable_root="/d", checkpoint_minutes=10,
                                   checkpoint_timeout_seconds=30, fresh=True, require_run="a" * 32)
    local = tmp_path / "local"
    local.mkdir(mode=0o700)
    monkeypatch.setenv("SUCODER_LOCAL_ROOT", str(local))
    durable = tmp_path / "durable"
    durable.mkdir(mode=0o700)
    code = runner.main(["--scope", "f" * 64, "--durable-root", str(durable), "--private-home",
                        "--require-run", "a" * 32, "--", "true"])
    assert code == 70
    scope_dir = local / "state" / "codex" / ("f" * 64)
    assert sorted(p.name for p in scope_dir.iterdir()) == ["startup.lock"]


def test_a_receipt_joining_a_running_start_never_starts_it_again(world):
    """Reviewer A: receipts A and B name one conversation; B joins A's start."""
    broker._save_receipt("cafecafe", dict(world.record, id="cafecafe"))
    a = exchange(query())
    assert a["state"] == "starting" and world.unit["starts"] == 1
    b = exchange(query(msg_id="cafecafe"))
    assert b["state"] == "starting" and b["attempt"]["count"] == 1 and world.unit["starts"] == 1
    record = json.loads((world.receipts / "resume" / "receipts" / "cafecafe.json").read_text())["attempts"]
    assert record["last"]["joined"] is True and record["last"]["invocation"] == "%032x" % 1
    world.unit.update(active="failed", result="exit-code")
    for msg_id in (ID, "cafecafe"):
        assert exchange(query(msg_id=msg_id))["state"] == "failed"
    assert world.unit["starts"] == 1
    assert exchange(query(msg_id="cafecafe", retry=True))["state"] == "starting" and world.unit["starts"] == 2


@pytest.mark.parametrize("damage", ["oversized", "corrupt", "unsound", "transient"])
def test_an_unreadable_resume_record_is_never_taken_for_no_start(world, monkeypatch, damage):
    """Reviewer A: only a missing record means this receipt has not started the unit."""
    exchange(query())
    world.unit.update(active="failed", result="exit-code")
    record = world.receipts / "resume" / "receipts" / (ID + ".json")
    entry = json.loads(record.read_text())
    if damage == "oversized":
        private_json(record, dict(entry, padding="x" * broker.MAX_FRAME))
    elif damage == "corrupt":
        record.write_text('{"id": "8e25ab12", "attempts": {')
    elif damage == "unsound":
        private_json(record, dict(entry, attempts=["one", "two"]))
    else:
        real_open = os.open

        def flaky(path, flags, *args, **kwargs):
            if path == ID + ".json" and kwargs.get("dir_fd") is not None and os.readlink(
                    "/proc/self/fd/%d" % kwargs["dir_fd"]).endswith("/resume/receipts"):
                raise OSError(5, "Input/output error")
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", flaky)
    for retry in (False, True):
        assert exchange(query(retry=retry)) == expected("unavailable", "store")
    assert world.unit["starts"] == 1


def test_retries_keep_the_resume_record_bounded(world):
    exchange(query())
    for _ in range(50):
        world.unit.update(active="failed", result="exit-code")
        assert exchange(query(retry=True))["state"] == "starting"
    record = world.receipts / "resume" / "receipts" / (ID + ".json")
    assert json.loads(record.read_text())["attempts"]["count"] == 51
    assert record.stat().st_size < 1024


def test_load_server_never_loads_beside_another_conversation(world):
    """Reviewer A: the "busy" guard inside load_server."""
    world.server.update(live=True, loaded=[OTHER])
    assert local_resume.load_server(world.run, THREAD, world.project) == "busy"
    assert "thread/resume" not in methods(world) and world.server["loaded"] == [OTHER]


def test_unit_never_loads_into_a_live_server_busy_with_another_conversation(world, tmp_path, monkeypatch, capsys):
    """Reviewer A: the helper's live-server branch."""
    instance = local_resume.instance_name(PROJECT, THREAD)
    exchange(query())
    world.server.update(live=True, loaded=[OTHER])
    popen = Mock(side_effect=AssertionError("launched beside a live server"))
    monkeypatch.setattr(local_resume.subprocess, "Popen", popen)
    assert local_resume.run_unit(instance, tmp_path / "unused.yaml") == 1
    assert "thread/resume" not in methods(world) and world.server["loaded"] == [OTHER]
    assert "conversation busy" in capsys.readouterr().err
    popen.assert_not_called()


def test_unit_leaves_a_launched_server_to_a_conversation_loaded_first(world, tmp_path, monkeypatch, capsys):
    """Reviewer A: the helper's load after its own launch."""
    instance = local_resume.instance_name(PROJECT, THREAD)
    exchange(query())
    monkeypatch.setattr(local_resume, "_launch_argv", lambda *a: ["sleep", "1"])
    monkeypatch.setattr(local_resume, "_live_servers", lambda scope: [])

    def ready(*args, **kwargs):
        # The launched server comes up with another conversation loaded.
        world.server.update(live=True, loaded=[OTHER])
        return {"local_ready": True}

    monkeypatch.setattr(local_resume.codex_remote_client, "request", ready)
    assert local_resume.run_unit(instance, tmp_path / "unused.yaml") == 0
    assert "thread/resume" not in methods(world) and world.server["loaded"] == [OTHER]
    assert "another conversation was loaded first" in capsys.readouterr().err


SELF_TERMINATING = "import os, signal, time\ntime.sleep(0.5)\nos._exit(143)\n"
IGNORES_SIGTERM = ("import signal, sys, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                   "open(sys.argv[1], 'w').close()\ntime.sleep(60)\n")


def test_an_unrequested_sigterm_exit_is_a_failure():
    """Reviewer B: `pkill codex` makes supervisor, runner and helper exit 143; nobody asked to stop."""
    import sys
    child = subprocess.Popen([sys.executable, "-c", SELF_TERMINATING], start_new_session=True)
    assert local_resume._finish(child, []) == 143
    template = (Path(__file__).resolve().parents[1] / "examples" / "local-message-broker"
                / "sucoder-resume@.service").read_text()
    assert "SuccessExitStatus" not in template
    stop = int(next(line for line in template.splitlines() if line.startswith("TimeoutStopSec=")).split("=")[1])
    # The longest the helper can take before forwarding: the startup wait, or a load in progress.
    before = max(local_resume.SAFE_STOP_WAIT + 1, 2 * local_resume.LIST_TIMEOUT + local_resume.UNIT_LOAD_TIMEOUT)
    assert stop > before + local_resume.DEFAULT_CHECKPOINT_TIMEOUT + local_resume.STOP_MARGIN == 160


def test_a_requested_stop_that_needs_a_kill_is_a_failure(tmp_path, monkeypatch):
    import signal
    import sys
    import time
    monkeypatch.setattr(local_resume, "DEFAULT_CHECKPOINT_TIMEOUT", 1)
    monkeypatch.setattr(local_resume, "STOP_MARGIN", 1)
    ignoring = tmp_path / "ignoring"
    child = subprocess.Popen([sys.executable, "-c", IGNORES_SIGTERM, str(ignoring)], start_new_session=True)
    while not ignoring.exists():
        time.sleep(0.05)
    assert local_resume._finish(child, [signal.SIGTERM]) == 1
    assert child.returncode == -signal.SIGKILL


def fake_runner(run, *, startup=0.0, timeout="45"):
    """A process that records itself in owner.json as a runner would, then its child.

    Before child_pid is recorded it has the default SIGTERM disposition, as the
    real runner does; after, a forwarder that marks an orderly stop.
    """
    import sys
    code = """
import json, os, signal, sys, time
run, startup, marker = sys.argv[1], float(sys.argv[2]), sys.argv[3]
def write(owner):
    tmp = os.path.join(run, "owner.json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(owner, handle)
    os.replace(tmp, os.path.join(run, "owner.json"))
owner = {"runner_pid": os.getpid(), "private_home": True}
write(owner)
time.sleep(startup)
write(dict(owner, child_pid=os.getpid()))
def stop(*_):
    open(marker, "w").write("orderly")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
time.sleep(60)
"""
    marker = run / "stopped"
    proc = subprocess.Popen([sys.executable, "-c", code, str(run), str(startup), str(marker),
                             "--checkpoint-timeout", timeout], start_new_session=True)
    return proc, marker


def test_a_stop_during_startup_waits_for_the_runners_forwarder(tmp_path):
    """Reviewer B: killed before it records child_pid, the runner leaves a run nothing reuses."""
    import signal
    import time
    run = tmp_path / "run"
    run.mkdir(mode=0o700)
    child, marker = fake_runner(run, startup=2)
    time.sleep(0.5)  # owner.json names the runner; child_pid is not recorded yet
    assert local_resume._finish(child, [signal.SIGTERM], run) == 0
    assert marker.read_text() == "orderly"
    assert json.loads((run / "owner.json").read_text())["child_pid"] == child.pid


def test_the_stop_budget_follows_the_runners_checkpoint_timeout(tmp_path):
    import time
    run = tmp_path / "run"
    run.mkdir(mode=0o700)
    child, _marker = fake_runner(run, timeout="1234")
    try:
        for _ in range(50):
            if (run / "owner.json").exists():
                break
            time.sleep(0.1)
        assert local_resume._stop_budget(run, child.pid) == 1234 + local_resume.STOP_MARGIN
        assert local_resume._stop_budget(run, child.pid + 1) == (local_resume.DEFAULT_CHECKPOINT_TIMEOUT
                                                                 + local_resume.STOP_MARGIN)
    finally:
        child.kill()
        child.wait()


def test_a_connection_dropped_before_its_greeting_is_retried_but_never_a_sent_request(tmp_path, monkeypatch, capsys):
    """CI: with Accept=yes and MaxConnections=1 a lookup just after a send can be dropped unanswered."""
    path = str(tmp_path / "message.sock")
    monkeypatch.setattr(broker, "ENDPOINT", path)
    monkeypatch.setattr(broker, "_peer_uid", lambda conn: 0)
    monkeypatch.setattr(broker, "CONNECT_BACKOFF", 0.01)
    seen = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(path)
        listener.listen()
        listener.settimeout(5)

        def endpoint(script):
            for action in script:
                conn, _ = listener.accept()
                with conn:
                    seen.append(action)
                    if action == "drop":
                        continue
                    broker._write_frame(conn, {"state": "ready"})
                    seen.append(broker._read_frame(conn, 3))
                    if action == "answer":
                        broker._write_frame(conn, {"state": "no_reply"})

        worker = Thread(target=endpoint, args=(["drop", "drop", "answer"],))
        worker.start()
        with pytest.raises(typer.Exit) as err:
            broker.peek_delegated_reply(ID)
        worker.join(5)
        assert err.value.exit_code == 4 and seen == ["drop", "drop", "answer", {"operation": "reply", "id": ID}]
        # Once the request is written, a lost answer is never retried.
        seen.clear()
        worker = Thread(target=endpoint, args=(["swallow"],))
        worker.start()
        with pytest.raises(typer.Exit) as err:
            broker.resume_delegated(ID, False, as_json=True)
        worker.join(5)
        assert err.value.exit_code == 4 and seen == ["swallow", query()]
        assert json.loads(capsys.readouterr().out.splitlines()[-1])["state"] == "launch_unknown"


def test_unavailable_answers_log_a_reason_and_tell_the_caller_nothing_more(world, monkeypatch, capsys):
    """Round 4 diagnostics: the operator's journal says why; the caller's answer is unchanged."""
    reply = {"operation": "reply", "id": ID}
    cases = [
        # A group-writable run directory, above any sealed one: that copy is skipped.
        (lambda: world.run.chmod(0o775),
         "reply unavailable (unsafe_copy:sessions) for local:Foo_agent: UnsafeRollout: Unsafe rollout directory"),
        # A copy whose first record is not this thread's session_meta.
        (lambda: (world.run.chmod(0o700), world.rollout.write_text('{"type":"session_meta"}\n')),
         "reply unavailable (session_meta:sessions) for local:Foo_agent"),
        # No copy the reader could interpret.
        (lambda: world.rollout.write_text(json.dumps({"type": "session_meta", "payload": {"id": THREAD}})
                                          + "\n" + '{"interrupted\n'),
         "reply unavailable (no_copy_checked("),
    ]
    for damage, logged in cases:
        damage()
        assert exchange(reply) == {"state": "unavailable"}
        err = capsys.readouterr().err
        assert logged in err, err
        assert THREAD not in err and "please review" not in err and HEADER not in err
    # Refusals are logged too, with their state and reason; the answers are unchanged.
    for setup, state, reason in ((lambda: world.login.update(value=False), "not_logged_in", "login"),
                                 (lambda: world.unit.update(others=[("sucoder-resume@Foo_agent.0123456789abcdef.service",
                                                                     "active")]), "busy", None)):
        world.rollout.write_text("{}\n")
        setup()
        assert exchange(query()) == expected(state, reason)
        err = capsys.readouterr().err
        assert "resume refused (%s:%s) for local:Foo_agent" % (state, reason or "-") in err, err
        assert THREAD not in err
        world.login.update(value=True)
        world.unit.update(others=[])

    def broken(*args):
        raise codex_remote_client.RemoteError("socket for " + THREAD + " closed")
    monkeypatch.setattr(local_messages, "_candidates", broken)
    assert exchange(query()) == expected("unavailable", "discovery")
    err = capsys.readouterr().err
    assert "resume unavailable (discovery) for local:Foo_agent: RemoteError: socket for <thread> closed" in err
    assert THREAD not in err


def answered(text="answer"):
    return reply_data(x_user(REPLY_FRAME), x_assistant("REPLY " + ID + ": " + text))


def seal_run(receipt, below=0o775, rollout=0o664):
    """The CI layout: run, home and sessions 0700 (sealed), date directories and rollout per the umask."""
    run = receipt.rollout.parents[5]
    for directory in (run, run / "home", run / "home" / "sessions"):
        directory.chmod(0o700)
    for directory in list(receipt.rollout.parents)[:3]:
        directory.chmod(below)
    receipt.rollout.chmod(rollout)
    return run


def test_reader_accepts_umask_002_files_below_a_sealed_run(receipt):
    """Round 4 cause: Codex under umask 002 makes 0775 date directories and a 0664 rollout."""
    receipt.rollout.write_bytes(answered())
    seal_run(receipt)
    assert exchange({"operation": "reply", "id": ID}) == {"state": "replied", "reply": "answer"}


@pytest.mark.parametrize("copy", ["sessions", "archived"])
def test_an_unsafe_copy_under_the_run_fails_the_lookup_even_with_a_safe_replica(receipt, capsys, copy):
    """Group write above any sealed directory, under the run root: no copy can be trusted."""
    receipt.rollout.write_bytes(answered("planted"))
    run = seal_run(receipt)
    if copy == "archived":
        archive = run / "home" / "archived_sessions"
        archive.mkdir(mode=0o775)
        run.chmod(0o775)  # the run root is group-writable, so neither it nor the archive is sealed
        receipt.rollout.rename(archive / receipt.rollout.name)
    else:
        run.chmod(0o775)  # the trusted root itself is group-writable: nothing below is sealed
    receipt.replica.write_bytes(answered("durable"))
    assert exchange({"operation": "reply", "id": ID}) == {"state": "unavailable"}
    assert "reply unavailable (unsafe_copy:%s)" % copy in capsys.readouterr().err


def test_a_forged_reply_in_an_unsafe_live_copy_never_reaches_the_caller_through_its_replica(receipt, capsys):
    """Phase-6 review: the replicator copies the live file's bytes by path, so a line planted in an
    unsafe live copy also lands in the safe-looking replica. The lookup must not answer from it."""
    forged = answered("forged")
    receipt.rollout.write_bytes(forged)
    run = seal_run(receipt)
    run.chmod(0o775)
    receipt.replica.write_bytes(forged)  # the replicator's byte copy, in a safe durable tree
    assert exchange({"operation": "reply", "id": ID}) == {"state": "unavailable"}
    err = capsys.readouterr().err
    assert "reply unavailable (unsafe_copy:sessions)" in err and "forged" not in err


def test_an_unsafe_replica_is_skipped_and_the_safe_live_copy_answers(receipt, capsys):
    receipt.rollout.write_bytes(answered("live"))
    seal_run(receipt)
    receipt.replica.write_bytes(answered("planted"))
    receipt.replica.chmod(0o664)  # its durable tree is not sealed, so group write is refused
    assert exchange({"operation": "reply", "id": ID}) == {"state": "replied", "reply": "live"}
    err = capsys.readouterr().err
    assert "reply skipped unsafe copy (replica)" in err and "unavailable" not in err


@pytest.mark.parametrize("link", ["directory", "rollout"])
def test_a_link_below_a_sealed_run_is_still_refused(receipt, tmp_path, link):
    receipt.rollout.write_bytes(answered())
    seal_run(receipt)
    if link == "directory":
        moved = tmp_path / "elsewhere"
        receipt.rollout.parent.rename(moved)
        receipt.rollout.parent.symlink_to(moved, target_is_directory=True)
    else:
        moved = receipt.rollout.with_name("real.jsonl")
        receipt.rollout.rename(moved)
        receipt.rollout.symlink_to(moved)
    assert exchange({"operation": "reply", "id": ID}) == {"state": "unavailable"}


def test_a_foreign_owner_below_a_sealed_run_is_still_refused(receipt, monkeypatch):
    receipt.rollout.write_bytes(answered())
    seal_run(receipt)
    foreign = receipt.rollout.parent.stat().st_ino
    real_fstat = os.fstat

    def fstat(fd):
        info = real_fstat(fd)
        if info.st_ino != foreign:
            return info
        fields = list(info[:10])
        fields[4] = os.getuid() + 1  # st_uid
        return os.stat_result(fields)

    monkeypatch.setattr(local_messages.os, "fstat", fstat)
    assert exchange({"operation": "reply", "id": ID}) == {"state": "unavailable"}


def test_a_writable_rollout_with_a_second_link_is_refused_even_when_sealed(receipt, tmp_path):
    receipt.rollout.write_bytes(answered())
    seal_run(receipt)
    os.link(receipt.rollout, tmp_path / "second-path.jsonl")
    assert exchange({"operation": "reply", "id": ID}) == {"state": "unavailable"}
    receipt.rollout.chmod(0o644)  # nobody else can write it, whatever its links
    assert exchange({"operation": "reply", "id": ID}) == {"state": "replied", "reply": "answer"}


def test_a_skipped_replica_takes_no_share_of_the_window_and_window_refusals_are_named(
        receipt, clipped_budget, monkeypatch):
    """With the bounded reader (PR 165): an unsafe replica is skipped before the budget is
    divided, and the recent window's own refusals log reasons of their own."""
    receipt.rollout.write_bytes(reply_data() + old_history()
                                + lines(x_user(REPLY_FRAME), x_assistant("REPLY " + ID + ": live")))
    seal_run(receipt)
    receipt.replica.write_bytes(receipt.rollout.read_bytes())
    receipt.replica.chmod(0o664)  # its durable tree is not sealed, so group write is refused
    read, limits, reasons = local_messages._broker_rollout_window, [], []

    def observe(stream, size, limit):
        limits.append(limit)
        return read(stream, size, limit)

    def why(reason, error=None):
        reasons.append(reason)

    monkeypatch.setattr(local_messages, "_broker_rollout_window", observe)
    assert local_messages.broker_answer(receipt.record, why=why) == {"state": "replied", "reply": "live"}
    assert limits == [clipped_budget] and reasons == ["skip:replica"]
    # A late repeat of the frame: the window cannot show where the send began.
    receipt.rollout.write_bytes(reply_data(x_user(REPLY_FRAME), x_task_complete())
                                + lines(x_assistant("later " + "x" * 600, at=120)) * 20
                                + lines(x_user(REPLY_FRAME, at=180), x_assistant("REPLY " + ID + ": late")))
    del reasons[:]
    assert local_messages.broker_answer(receipt.record, why=why) == {"state": "unavailable"}
    assert reasons == ["skip:replica", "clipped_window:sessions"]
    # No tail fits beside the metadata: the copy cannot be read within the budget.
    monkeypatch.setattr(local_messages, "BROKER_ROLLOUT_METADATA_BYTES", clipped_budget)
    del reasons[:]
    assert local_messages.broker_answer(receipt.record, why=why) == {"state": "unavailable"}
    assert reasons == ["skip:replica", "rollout_read:sessions"]


# ----------------------------------------------------------------- installed Codex, FakeModel


def _start_app_server(binary, model, home, cwd, sock, stores):
    from tests.codex_app_server import model_options

    proc = subprocess.Popen([binary, *model_options(model.port, stores), "app-server", "--listen",
                             "unix://" + str(sock)],
                            env=home.env(), cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(300):
        if sock.is_socket() or proc.poll() is not None:
            break
        import time
        time.sleep(0.05)
    assert sock.is_socket(), "app-server did not listen"
    return proc


def record_observations(test, *, loaded_thread_matches, unit_starts, model_requests, new_rollout_lines,
                        expected_starts, expect_loaded=True):
    """Print what resume did, measured outside the broker, then assert it.

    The line appears in pytest's captured output (``-rA`` in the privileged
    job). It never prints the conversation UUID.
    """
    print("RESUME-OBSERVATIONS %s: loaded_thread_matches_receipt=%s owned_unit_starts=%d "
          "model_requests_from_resume=%d new_rollout_lines=%d"
          % (test, loaded_thread_matches, unit_starts, model_requests, new_rollout_lines))
    assert (loaded_thread_matches, unit_starts, model_requests, new_rollout_lines) == (
        expect_loaded, expected_starts, 0, 0)


def _rollout_records(paths):
    return {path: path.read_bytes().count(b"\n") for path in paths}


def real_world(tmp_path, monkeypatch, model, pending=None):
    """A launcher-owned private-home run whose real Codex stores hold one finished conversation.

    ``pending`` leaves an active goal or a queued item in the run's stores.
    """
    from tests.codex_app_server import AppServer, Home

    w = project_world(tmp_path, monkeypatch)
    w.owner = owned_run(w.run, w.scope, str(tmp_path / "durable"))
    w.home = Home(w.run, codex_home=w.run / "home", trusted=[Path(w.project)])
    w.stores = w.run / "db"
    with AppServer(w.home, model, Path(w.project), sqlite_home=w.stores, label="first") as server:
        w.thread = server.thread_start(Path(w.project))
        assert server.turn(w.thread, "first turn").ok
        if pending == "goal":
            assert server.goal_set(w.thread, "keep working")["goal"]["status"] == "active"
        server.stop()
        if pending == "queue":
            queued = server.queue_message(w.thread, "queued while stopped")
            assert queued.returncode == 0, queued.stderr
    broker._save_receipt(ID, dict(w.record, local_codex=dict(w.record["local_codex"], thread=w.thread)))
    w.login = Mock(return_value=True)
    monkeypatch.setattr(codex_remote_client, "login_status", w.login)
    w.systemctl = Mock(side_effect=AssertionError("resume must not start a unit here"))
    monkeypatch.setattr(local_resume, "systemctl", w.systemctl)
    # No user manager here: an idle-server load needs none.
    monkeypatch.setattr(local_resume, "USER_RUNTIME", tmp_path / "no-user-runtime")
    return w


@contextmanager
def idle_server(binary, model, w):
    """The project's owned server of the same run, with nothing loaded."""
    with tempfile.TemporaryDirectory(prefix="rx-") as sockets:
        sock = Path(sockets) / "server.sock"
        proc = _start_app_server(binary, model, w.home, w.project, sock, w.stores)
        try:
            probe = local_messages.RPC(str(sock))
            installation = probe.call("remoteControl/status/read")["installationId"]
            probe.close()
            private_json(w.run / "remote.json", {
                "node": socket.gethostname(), "run": str(w.run), "pid": proc.pid,
                "start": local_messages.process_start(proc.pid), "socket": str(sock),
                "installation_id": installation})

            def loaded():
                client = local_messages.RPC(str(sock))
                try:
                    return list(local_messages._threads(client))
                finally:
                    client.close()

            yield loaded
        finally:
            proc.terminate()
            proc.wait(10)


def test_real_idle_server_loads_the_conversation_without_a_turn(tmp_path, monkeypatch):
    """Provider-free: an idle owned server takes the receipt's conversation and no turn starts."""
    import time
    from tests.codex_app_server import FakeModel, codex_path

    binary = codex_path()
    if not binary:
        pytest.skip("requires installed Codex")
    from sucoder import project_cli
    from sucoder.config import AgentLauncher

    with FakeModel("first answer") as model:
        w = real_world(tmp_path, monkeypatch, model)
        with idle_server(binary, model, w) as loaded:
            rollouts = w.home.rollouts(w.thread)
            assert len(rollouts) == 1
            before_records, before_requests = _rollout_records(rollouts), model.count()
            assert loaded() == []
            assert exchange(query(dry_run=True))["state"] == "would_load" and loaded() == []
            response = exchange(query())
            assert response["state"] == "live" and response["project"] == PROJECT
            assert w.thread not in json.dumps(response)
            time.sleep(1)
            assert exchange(query()) == response
            # Independently of the broker: a new connection lists the thread.
            after_records = _rollout_records(w.home.rollouts(w.thread))
            record_observations(
                "idle-server", loaded_thread_matches=loaded() == [w.thread], unit_starts=w.systemctl.call_count,
                model_requests=model.count() - before_requests, expected_starts=0,
                new_rollout_lines=sum(after_records.values()) - sum(before_records.values()))
            assert after_records.keys() == before_records.keys() and w.login.call_count == 2
            # The operator's existing attach path finds the same server.
            monkeypatch.setattr("sys.stdin", io.StringIO())
            assert project_cli._attach_project(None, AgentLauncher(), binary, w.run.parent, w.project, {}) == 0


@pytest.mark.parametrize("pending, reason", [("goal", "active_goal"), ("queue", "queued")])
def test_real_pending_work_is_refused_before_any_load(pending, reason, tmp_path, monkeypatch):
    """Provider-free no-turn: loading would run the goal or the queued item, so resume refuses.

    Both the idle-server load and the start path refuse before placement, and
    the model sees no request while the idle server runs.
    """
    import time
    from tests.codex_app_server import FakeModel, codex_path

    binary = codex_path()
    if not binary:
        pytest.skip("requires installed Codex")
    with FakeModel("pending answer") as model:
        w = real_world(tmp_path, monkeypatch, model, pending)
        refused = {"state": "pending_work", "id": ID, "project": PROJECT, "receipt": None, "reason": reason}
        records = _rollout_records(w.home.rollouts(w.thread))
        with idle_server(binary, model, w) as loaded:
            before = model.count()
            for dry_run in (True, False):
                assert exchange(query(dry_run)) == refused
            time.sleep(2)
            record_observations(
                "pending-" + pending, loaded_thread_matches=w.thread in loaded(), unit_starts=0,
                model_requests=model.count() - before, expected_starts=0, expect_loaded=False,
                new_rollout_lines=sum(_rollout_records(w.home.rollouts(w.thread)).values()) - sum(records.values()))
        # No live server: the start path refuses before any unit.
        (w.run / "remote.json").unlink()
        with tempfile.TemporaryDirectory(prefix="rs-") as short:
            runtime = Path(short) / "run" / str(os.getuid()) / "systemd"
            runtime.mkdir(parents=True)
            (Path(short) / "linger").mkdir()
            (Path(short) / "linger" / w.user).touch()
            monkeypatch.setattr(local_resume, "USER_RUNTIME", Path(short) / "run")
            monkeypatch.setattr(local_resume, "LINGER", Path(short) / "linger")
            shown = []

            def systemctl(*args):
                shown.append(args[0])
                if args[0] == "show":
                    return subprocess.CompletedProcess(args, 0, "LoadState=loaded\nActiveState=inactive\nResult=success\n", "")
                raise AssertionError("pending work must refuse before " + args[0])

            monkeypatch.setattr(local_resume, "systemctl", systemctl)
            with socket.socket(socket.AF_UNIX) as manager:
                manager.bind(str(runtime / "private"))
                for dry_run in (True, False):
                    assert exchange(query(dry_run)) == refused
            assert shown == ["show", "show"] and w.login.call_count == 0
        assert not (w.receipts / "resume").exists()


# Relocate the passwd home lookups as test_project_cli does, so no project or
# conversation lands in the real agent account.
PROJECT_BOOTSTRAP = """
from pathlib import Path
from sucoder import cli, project_cli
project_cli._project_root = lambda user: Path.home() / "projects"
project_cli.MirrorManager._agent_home_directory = lambda self: Path.home()
project_cli._CODEX_SYSTEM_CONFIG = Path.home() / "no-system-config.toml"
cli.run_startup_checks = lambda *args, **kwargs: None
cli.app()
"""

# The unit's relaunch, with the same relocation.
RELAUNCH_BOOTSTRAP = """
import sys
from pathlib import Path
from sucoder import project_cli
project_cli._project_root = lambda user: Path.home() / "projects"
project_cli.MirrorManager._agent_home_directory = lambda self: Path.home()
project_cli._CODEX_SYSTEM_CONFIG = Path.home() / "no-system-config.toml"
project_cli.run_startup_checks = lambda *args, **kwargs: None
sys.exit(project_cli.resume_relaunch(sys.argv[1:]))
"""

# A scripted login stands in for the operator's interactive sign-in.
CODEX_WRAPPER = """#!{python}
import json, os, pathlib, sys
args = sys.argv[1:]
home = pathlib.Path(os.environ['CODEX_HOME'])
if args[:2] == ['login', 'status']:
    if (home / 'approved').exists():
        print('Logged in using ChatGPT')
        sys.exit(0)
    print('Not logged in', file=sys.stderr)
    sys.exit(1)
if args[:1] == ['login'] or '--remote' in args:
    sys.exit(3)
os.execv({codex!r}, ['codex', *args])
"""


def headless_project(tmp_path, model):
    """A server-mode project whose private home holds one finished conversation."""
    import shutil
    import time
    import yaml
    from sucoder import child_python, project_cli
    from sucoder.codex_remote_client import RPC, load_receipt, process_start

    user = pwd.getpwuid(os.getuid()).pw_name
    home = tmp_path / "agent"
    projects = home / "projects"
    project = project_cli.open_project(projects, "Example")
    (tmp_path / "mirrors").mkdir()
    binary = home / "bin" / "codex"
    binary.parent.mkdir()
    import sys
    binary.write_text(CODEX_WRAPPER.format(python=sys.executable, codex=shutil.which("codex")))
    binary.chmod(0o755)
    base = {"human_user": user, "agent_user": user, "agent_group": user, "mirror_root": str(tmp_path / "mirrors"),
            "log_dir": str(home / "logs")}
    launcher = {"command": [str(binary)], "needs_yolo": False, "accepts_inline_prompt": False}
    # The operator's earlier headless launch.
    operator = tmp_path / "operator.yaml"
    operator.write_text(yaml.safe_dump(dict(base, agent_launcher=dict(
        launcher, codex_remote_control="server", launch_mode="exec"))))
    # The documented resume config: the agent's ordinary launcher settings, in
    # terminal mode with the default (subprocess) launch mode. Resume forces
    # the relaunch headless regardless.
    cfg = tmp_path / "resume.yaml"
    cfg.write_text(yaml.safe_dump(dict(base, agent_launcher=dict(launcher, codex_remote_control="terminal"))))
    account = home / ".codex"
    account.mkdir()
    (account / "config.toml").write_text(
        'approval_policy="never"\nmodel="test"\nmodel_provider="offline"\n'
        '[features]\nplugins=false\napps=false\nenable_request_compression=false\n'
        f'[model_providers.offline]\nname="offline"\nbase_url="http://127.0.0.1:{model.port}"\nwire_api="responses"\n')
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "NO_PROXY": "127.0.0.1", "LANG": "C.UTF-8"}
    state = project_cli.project_state_root(home)
    launch = child_python.argv(PROJECT_BOOTSTRAP, "--config", str(operator), "project", "Example")
    with (tmp_path / "first.log").open("w+") as log:
        proc = subprocess.Popen(launch, env=dict(env, CODEX_HOME=str(account)), stdin=subprocess.DEVNULL,
                                stdout=log, stderr=log, start_new_session=True)
        try:
            deadline = time.monotonic() + 60
            while True:
                found = list(state.glob("state/codex/*/*/remote.json"))
                if found:
                    receipt = load_receipt(str(found[0].parent))
                    if process_start(receipt["pid"]) == receipt["start"]:
                        break
                if proc.poll() is not None or time.monotonic() > deadline:
                    log.seek(0)
                    pytest.fail("first launch did not register: " + log.read())
                time.sleep(0.1)
            run = found[0].parent
            rpc = RPC(receipt["socket"], timeout=40)
            try:
                tid = rpc.call("thread/start", {"cwd": str(project)})["thread"]["id"]
                started = rpc.call("turn/start", {"threadId": tid, "input": [
                    {"type": "text", "text": "first turn", "text_elements": []}]})
                while True:
                    note = rpc.receive()
                    if note.get("method") == "turn/completed":
                        assert note["params"]["turn"]["id"] == started["turn"]["id"]
                        break
            finally:
                rpc.close()
            proc.terminate()
            assert proc.wait(timeout=60) == 0
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, 9)
                proc.wait(5)
    owner = json.loads((run / "owner.json").read_text())
    return SimpleNamespace(user=user, home=home, project=project, binary=binary, cfg=cfg, env=env, state=state,
                           run=run, thread=tid, owner=owner, launch_prefix=child_python.argv(RELAUNCH_BOOTSTRAP))


@pytest.mark.timeout(400)
def test_unit_helper_resumes_the_exact_conversation_headless(tmp_path, monkeypatch):
    """Local analog of the CI unit test: broker, unit helper, runner and Codex, without systemd."""
    import signal
    import time
    from sucoder import child_python, project_cli
    from sucoder.codex_remote_client import RPC, load_receipt, process_start
    from sucoder.config import AgentLauncher
    from tests.codex_app_server import FakeModel, codex_path

    if not codex_path():
        pytest.skip("requires installed Codex")

    def exchange_example(request):
        return exchange(request, projects={"Example_agent"})

    with FakeModel("answer") as model:
        p = headless_project(tmp_path, model)
        assert p.owner["private_home"] is True
        scope = scope_id("local", p.user, str(p.project))
        assert p.run.parent.name == scope
        monkeypatch.setattr(broker, "_project_scope", lambda name: (
            scope_id("local", p.user, str(p.home / "projects" / name)), str(p.home / "projects" / name)))
        monkeypatch.setattr(local_messages, "project_state_root", lambda _home: p.state)
        monkeypatch.setattr(local_messages, "_TMP", tmp_path / "no-temporary-roots")
        receipts = tmp_path / "receipts"
        receipts.mkdir(mode=0o700)
        monkeypatch.setattr(broker, "RECEIPTS", receipts)
        monkeypatch.setattr(broker, "CODEX", str(p.binary))
        broker._save_receipt(ID, {
            "id": ID, "recipient": {"mirror": "local:Example_agent"}, "local_broker_uid": os.getuid(),
            "header": HEADER, "frame": FRAME, "sent_epoch": SENT,
            "local_codex": {"thread": p.thread, "run": str(p.run), "cwd": str(p.project),
                            "durable": p.owner["durable_root"]}})
        with tempfile.TemporaryDirectory(prefix="rs-") as short:
            runtime = Path(short) / "run" / str(os.getuid())
            (runtime / "systemd").mkdir(parents=True)
            bus = socket.socket(socket.AF_UNIX)
            bus.bind(str(runtime / "systemd" / "private"))
            (Path(short) / "linger").mkdir()
            (Path(short) / "linger" / p.user).touch()
            monkeypatch.setattr(local_resume, "USER_RUNTIME", runtime.parent)
            monkeypatch.setattr(local_resume, "LINGER", Path(short) / "linger")
            helper = f"""
import sys
from pathlib import Path
from sucoder import local_message_broker as broker, local_messages, local_resume
from sucoder.codex_state import scope_id
home = Path({str(p.home)!r})
broker.RECEIPTS = Path({str(receipts)!r})
broker._project_scope = lambda name: (scope_id("local", {p.user!r}, str(home / "projects" / name)),
                                      str(home / "projects" / name))
local_messages.project_state_root = lambda _home: Path({str(p.state)!r})
local_messages._TMP = Path({str(tmp_path / "no-temporary-roots")!r})
local_resume._launch_argv = lambda config, project, run_id: {p.launch_prefix!r} + [str(config), project, run_id]
sys.exit(local_resume.main(sys.argv[1:]))
"""
            unit = {"proc": None, "starts": 0}
            log = (tmp_path / "unit.log").open("w+")

            def systemctl(*args):
                proc = unit["proc"]
                if args[0] == "show":
                    active = ("inactive" if proc is None else "active" if proc.poll() is None
                              else "inactive" if proc.returncode == 0 else "failed")
                    return subprocess.CompletedProcess(args, 0, "LoadState=loaded\nActiveState=%s\nResult=success\n"
                                                       % active, "")
                if args[0] == "list-units":
                    return subprocess.CompletedProcess(args, 0, "", "")
                unit["starts"] += 1
                instance = args[-1][len("sucoder-resume@"):-len(".service")]
                unit["proc"] = subprocess.Popen(
                    child_python.argv(helper, "run", "--config", str(p.cfg), "--codex", str(p.binary), instance),
                    env=p.env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                return subprocess.CompletedProcess(args, 0, "", "")

            monkeypatch.setattr(local_resume, "systemctl", systemctl)
            try:
                # Not signed in: refused before any unit.
                assert exchange_example(query())["state"] == "not_logged_in" and unit["starts"] == 0
                (p.run / "home" / "approved").touch()
                rollout = list((p.run / "home" / "sessions").rglob("*-" + p.thread + ".jsonl"))
                assert len(rollout) == 1
                records, requests = rollout[0].read_bytes().count(b"\n"), model.count()
                assert exchange_example(query(dry_run=True))["state"] == "would_start" and unit["starts"] == 0
                first = exchange_example(query())
                assert first["state"] == "starting" and unit["starts"] == 1, first
                # The exact replay. The broker keeps no state between
                # connections, so each exchange is also a restarted broker.
                assert exchange_example(query())["receipt"] == first["receipt"]
                deadline = time.monotonic() + 120
                while True:
                    response = exchange_example(query())
                    if response["state"] == "live":
                        break
                    assert response == first, response
                    if time.monotonic() > deadline:
                        log.seek(0)
                        pytest.fail("resume did not become live: " + log.read())
                    time.sleep(1)
                assert response == dict(first, state="live") and unit["starts"] == 1
                assert p.thread not in json.dumps(response)
                # Identity, independently of the broker: the same run of the
                # project's scope serves exactly the receipt's conversation.
                assert (p.run.parent / "latest-run").read_text().strip() == p.run.name
                owned = load_receipt(str(p.run))
                assert process_start(owned["pid"]) == owned["start"]
                rpc = RPC(owned["socket"])
                try:
                    loaded = list(local_messages._threads(rpc))
                    assert rpc.call("thread/read", {"threadId": p.thread, "includeTurns": False}
                                    )["thread"]["cwd"] == str(p.project)
                finally:
                    rpc.close()
                record_observations(
                    "unit-helper", loaded_thread_matches=loaded == [p.thread], unit_starts=unit["starts"],
                    model_requests=model.count() - requests, expected_starts=1,
                    new_rollout_lines=rollout[0].read_bytes().count(b"\n") - records)
                # Headless whatever the resume config says: server mode, no
                # terminal, unattended, the same run reused in place.
                owner = json.loads((p.run / "owner.json").read_text())
                assert owner["reused_run"] is True and owner["terminal"] == "none"
                assert owner["command"][3:5] == ["sucoder-codex-remote", "server"]
                runner_argv = Path("/proc/%d/cmdline" % owner["runner_pid"]).read_bytes().split(b"\0")
                assert b"--unattended" in runner_argv and b"--private-home" in runner_argv
                assert runner_argv[runner_argv.index(b"--require-run") + 1] == p.run.name.encode()
                # The operator's attach path finds the resumed server.
                monkeypatch.setattr("sys.stdin", io.StringIO())
                assert project_cli._attach_project(None, AgentLauncher(), str(p.binary), p.run.parent,
                                                   p.project, {}) == 0
                assert exchange_example(query()) == response and unit["starts"] == 1
                # systemd's KillMode=mixed stop: SIGTERM to the helper only.
                # The helper waits for the runner's final checkpoint, and a
                # requested stop exits 0.
                unit["proc"].send_signal(signal.SIGTERM)
                assert unit["proc"].wait(timeout=150) == 0
                assert process_start(owned["pid"]) != owned["start"]
                assert json.loads((p.run / "status.json").read_text())["last_generation"]["class"] == "sealed"
                # The unit ended: a plain replay starts nothing; only --retry would.
                assert exchange_example(query()) == dict(response, state="stopped", reason="retry")
                assert unit["starts"] == 1
            finally:
                bus.close()
                log.close()
                # Never leave the launch behind: stop through the helper, then
                # kill whatever of the runner's group is left.
                if unit["proc"] is not None and unit["proc"].poll() is None:
                    unit["proc"].send_signal(signal.SIGTERM)
                    try:
                        unit["proc"].wait(150)
                    except subprocess.TimeoutExpired:
                        unit["proc"].kill()
                        unit["proc"].wait(5)
                try:
                    runner_pid = json.loads((p.run / "owner.json").read_text())["runner_pid"]
                    # Only this test's runner, never a reused PID.
                    if str(tmp_path).encode() in Path("/proc/%d/cmdline" % runner_pid).read_bytes():
                        os.killpg(os.getpgid(runner_pid), signal.SIGKILL)
                except (OSError, ValueError, KeyError, TypeError):
                    pass


@pytest.mark.timeout(300)
def test_real_reply_readback_with_the_privileged_fixtures_layout(tmp_path, monkeypatch, capsys):
    """Round 4: the CI fixture's layout without root, a real send and the broker's reply lookup.

    As the privileged job builds it: a 0750 home, the projects directory
    open_project shares (setgid, group-writable, default ACL), the
    launcher's state and durable roots, umask 022, a real headless launch
    with the runner and Codex, and the broker's own send and reply routes.
    """
    import shutil
    import stat as stat_module
    import sys
    import time
    from types import SimpleNamespace
    import yaml
    from sucoder import child_python, project_cli
    from sucoder.codex_remote_client import RPC, load_receipt, process_start

    if not shutil.which("codex"):
        pytest.skip("requires installed Codex")
    user = pwd.getpwuid(os.getuid()).pw_name
    home = tmp_path / "worker"
    home.mkdir(mode=0o750)
    project = project_cli.open_project(home / "projects", "Example")
    assert stat_module.S_IMODE((home / "projects").stat().st_mode) == 0o2770
    (tmp_path / "mirrors").mkdir()
    binary = home / "bin" / "codex"
    binary.parent.mkdir()
    binary.write_text(CODEX_WRAPPER.format(python=sys.executable, codex=shutil.which("codex")))
    binary.chmod(0o755)
    cfg = tmp_path / "operator.yaml"
    cfg.write_text(yaml.safe_dump({"human_user": user, "agent_user": user, "agent_group": user,
                                   "mirror_root": str(tmp_path / "mirrors"), "log_dir": str(home / "logs"),
                                   "agent_launcher": {"command": [str(binary)], "needs_yolo": False,
                                                      "accepts_inline_prompt": False,
                                                      "codex_remote_control": "server", "launch_mode": "exec"}}))
    (home / ".codex").mkdir()
    state = project_cli.project_state_root(home)
    agent = SimpleNamespace(pw_dir=str(home), pw_name=user)
    monkeypatch.setattr(broker, "pwd", SimpleNamespace(getpwuid=lambda uid: agent))
    monkeypatch.setattr(local_messages, "project_state_root", lambda _home: state)
    monkeypatch.setattr(local_messages, "_TMP", tmp_path / "no-temporary-roots")
    receipts = tmp_path / "receipts"
    receipts.mkdir(mode=0o700)
    monkeypatch.setattr(broker, "RECEIPTS", receipts)
    projects = {"Example_agent"}
    with _echo_model() as model:
        (home / ".codex" / "config.toml").write_text(
            'approval_policy="never"\nmodel="test"\nmodel_provider="offline"\n'
            '[features]\nplugins=false\napps=false\nenable_request_compression=false\n'
            f'[model_providers.offline]\nname="offline"\nbase_url="http://127.0.0.1:{model.port}"\n'
            'wire_api="responses"\n')
        env = {"PATH": os.environ["PATH"], "HOME": str(home), "NO_PROXY": "127.0.0.1", "LANG": "C.UTF-8"}
        log = (tmp_path / "first.log").open("w+")
        proc = subprocess.Popen(child_python.argv(PROJECT_BOOTSTRAP, "--config", str(cfg), "project", "Example"),
                                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        try:
            deadline = time.monotonic() + 90
            while True:
                found = list(state.glob("state/codex/*/*/remote.json"))
                if found:
                    owned = load_receipt(str(found[0].parent))
                    if process_start(owned["pid"]) == owned["start"]:
                        break
                if proc.poll() is not None or time.monotonic() > deadline:
                    log.seek(0)
                    pytest.fail("the launch did not register: " + log.read())
                time.sleep(0.1)
            rpc = RPC(owned["socket"], timeout=40)
            try:
                tid = rpc.call("thread/start", {"cwd": str(project)})["thread"]["id"]
                rpc.call("turn/start", {"threadId": tid, "input": [
                    {"type": "text", "text": "first turn", "text_elements": []}]})
                while rpc.receive().get("method") != "turn/completed":
                    pass
            finally:
                rpc.close()
            sent = exchange({"project": "Example_agent", "text": "before the restart", "dry_run": False},
                            projects=projects)
            assert sent["state"] == "accepted", sent
            deadline = time.monotonic() + 60
            while True:
                answer = exchange({"operation": "reply", "id": sent["id"]}, projects=projects)
                if answer["state"] == "replied" or time.monotonic() > deadline:
                    break
                time.sleep(1)
            monkeypatch.setattr("sys.argv", ["probe", sent["id"]])
            exec(READER_PROBE, {})
            probe = capsys.readouterr().out
            print(probe)
            assert answer == {"state": "replied", "reply": "resumed"}, (answer, probe)
            assert "link" not in probe and tid not in probe
            # The CI run probe works on this layout too.
            (found[0].parent / "home" / "approved").touch()
            monkeypatch.setattr("sys.argv", ["probe", str(found[0].parent.parent), str(binary)])
            exec(RUN_PROBE, {})
            run_probe = capsys.readouterr().out
            print(run_probe)
            assert "latest run: " + found[0].parent.name in run_probe and "approved: True" in run_probe
            assert "login with configured --codex (%s): True" % binary in run_probe
        finally:
            proc.terminate()
            proc.wait(60)
            log.close()


# ----------------------------------------------------------------- root only: the privileged CI job


ROOT_ONLY = pytest.mark.skipif(os.getuid() != 0, reason="requires the privileged CI runner with distinct Unix UIDs")

RESUME_DRIVER = """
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
            stream.write(json.dumps({"operation": "resume", "id": sys.argv[2], "dry_run": False}).encode() + b"\\n")
            stream.flush()
            response = json.loads(stream.readline())
        print(json.dumps(response))
"""


@ROOT_ONLY
def test_root_resume_admission_and_receipt_ownership_with_real_uids(monkeypatch):
    """Charter: Admission and Receipt ownership, from real distinct UIDs."""
    try:
        worker, owner, other = (pwd.getpwnam(name) for name in ("daemon", "nobody", "www-data"))
    except KeyError:
        pytest.skip("requires the Linux daemon, nobody and www-data fixture accounts")
    with tempfile.TemporaryDirectory(prefix="sc-resume-") as directory:
        os.chmod(directory, 0o755)
        root = Path(directory)
        private = root / "private"
        private.mkdir(mode=0o700)
        receipts = private / "receipts"
        receipts.mkdir(mode=0o700)
        monkeypatch.setattr(broker, "RECEIPTS", receipts)
        project = str(Path(worker.pw_dir) / "projects" / PROJECT)
        run = private / scope_id("local", worker.pw_name, project) / ("c" * 32)
        rollout = run / "home" / "sessions" / "2026" / "12" / "01" / ("rollout-x-" + THREAD + ".jsonl")
        rollout.parent.mkdir(parents=True, mode=0o700)
        rollout.write_text("{}\n")
        base = {"recipient": {"mirror": "local:" + PROJECT}, "header": HEADER, "frame": FRAME, "sent_epoch": SENT,
                "local_codex": {"thread": THREAD, "run": str(run), "cwd": project, "durable": str(private)}}
        broker._save_receipt("0000000a", dict(base, id="0000000a", local_broker_uid=owner.pw_uid))
        broker._save_receipt("0000000b", dict(base, id="0000000b", local_broker_uid=owner.pw_uid,
                                              recipient={"mirror": "local:Other_agent"}))
        broker._save_receipt("0000000c", dict(base, id="0000000c", local_broker_uid=other.pw_uid))
        trace = private / "trace"
        for path in (private, *private.rglob("*")):
            os.chown(path, worker.pw_uid, worker.pw_gid)

        def note(text):
            with open(trace, "a") as handle:
                handle.write(text + "\n")

        read_frame, load_private = broker._read_frame, broker._load_private
        monkeypatch.setattr(broker, "_read_frame", lambda *a: note("request") or read_frame(*a))
        monkeypatch.setattr(broker, "_load_private",
                            lambda d, f, *a, **k: note("load " + f) or load_private(d, f, *a, **k))
        # Any signature: the broker passes dry_run and retry; the stub only notes that it was reached.
        monkeypatch.setattr(local_resume, "resume", lambda *args, **kwargs: note("resume") or {"state": "reached"})
        monkeypatch.setattr(local_messages, "_candidates", lambda *a: note("discovery") or [])
        hidden = {"state": "not_found"}
        cases = [
            (other, "0000000a", {"state": "denied"}, []),
            (owner, "0000000b", hidden, ["request", "load 0000000b.json"]),
            (owner, "0000000c", hidden, ["request", "load 0000000c.json"]),
            (owner, "ffffffff", hidden, ["request", "load ffffffff.json"]),
            (owner, "0000000a", {"state": "reached"}, ["request", "load 0000000a.json", "resume"]),
        ]
        endpoint = str(root / "broker.sock")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(endpoint)
            os.chown(endpoint, 0, worker.pw_gid)
            os.chmod(endpoint, 0o660)
            listener.listen()
            listener.settimeout(8)
            pid = os.fork()
            if pid == 0:
                try:
                    os.setgroups([])
                    os.setgid(worker.pw_gid)
                    os.setuid(worker.pw_uid)
                    for _ in cases:
                        connection, _ = listener.accept()
                        with connection:
                            broker.serve_connection(connection, owner.pw_uid, PROJECTS)
                except BaseException:
                    os._exit(1)
                os._exit(0)
            try:
                for peer, msg_id, expected, reads in cases:
                    import sys
                    result = subprocess.run(
                        [str(Path(sys.executable).resolve()), "-c", RESUME_DRIVER, endpoint, msg_id, str(rollout)],
                        user=peer.pw_uid, group=peer.pw_gid, extra_groups=[worker.pw_gid], cwd="/",
                        check=True, capture_output=True, text=True, timeout=10)
                    assert json.loads(result.stdout) == expected
                    seen = trace.read_text().splitlines() if trace.exists() else []
                    trace.unlink(missing_ok=True)
                    # A refusal never reaches project state, so never a rollout;
                    # the unadmitted UID is not even read from.
                    assert seen == reads, (msg_id, seen)
            finally:
                _, status = os.waitpid(pid, 0)
            assert os.waitstatus_to_exitcode(status) == 0


def _ci_accounts():
    names = [os.environ.get("SUCODER_CI_WORKER"), os.environ.get("SUCODER_CI_CALLER")]
    if not all(names):
        pytest.skip("set SUCODER_CI_WORKER (lingering) and SUCODER_CI_CALLER to dedicated accounts")
    return [pwd.getpwnam(name) for name in names]


def _as(account, argv, *, env=None, check=False, timeout=120, **kwargs):
    """Run as a test account with its own home and a clean environment."""
    base = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": account.pw_dir, "USER": account.pw_name,
            "LOGNAME": account.pw_name, "LANG": "C.UTF-8", "NO_PROXY": "127.0.0.1"}
    return subprocess.run([str(a) for a in argv], user=account.pw_uid, group=account.pw_gid, extra_groups=[],
                          env={**base, **(env or {})}, cwd=account.pw_dir, capture_output=True, text=True,
                          check=check, timeout=timeout, stdin=subprocess.DEVNULL, **kwargs)


def _user_systemctl(account, *args):
    runtime = "/run/user/%d" % account.pw_uid
    # systemd/private reaches the manager without dbus-user-session.
    return _as(account, ["systemctl", "--user", *args], env={"XDG_RUNTIME_DIR": runtime})


def _unit_text(name, replacements):
    text = (Path(__file__).resolve().parents[1] / "examples" / "local-message-broker" / name).read_text()
    for old, new in replacements:
        assert old in text, (name, old)
        text = text.replace(old, new)
    return text


# Run as the worker on a failed reply lookup: what the broker's reader sees,
# component by component, with record types only and the thread UUID masked.
READER_PROBE = r"""
import json, os, stat, sys
from pathlib import Path
from sucoder import local_message_broker as broker, local_messages as lm, reply_probe
entry = broker._load_reply_receipt(sys.argv[1])
print("receipt fields:", None if entry is None else sorted(entry))
if entry:
    binding = entry["local_codex"]
    tid = binding["thread"]
    mask = lambda text: str(text).replace(tid, "<thread>")
    try:
        print("answer:", lm.broker_answer(entry, why=lambda reason, error=None: print(
            "  reason:", reason, type(error).__name__ if error else "", mask(error) if error else "")))
    except Exception as error:
        print("answer raised:", type(error).__name__, mask(error))
    for root, path in lm._rollout_paths(binding, tid):
        print("copy under", mask(root))
        current = Path("/")
        for part in path.parts[1:]:
            current = current / part
            try:
                info = os.lstat(current)
                print("   %s %04o uid=%d %s" % ("link" if stat.S_ISLNK(info.st_mode) else "    ",
                                             info.st_mode & 0o7777, info.st_uid, mask(part)))
            except OSError as error:
                print("   missing", type(error).__name__, mask(part))
        try:
            with lm._open_broker_rollout(root, path) as (stream, size):
                _, data, clipped = lm._broker_rollout_window(stream, size, min(size, lm.BROKER_ROLLOUT_BYTES))
        except Exception as error:
            print("   read failed:", type(error).__name__, mask(error))
            continue
        kinds = []
        for line in data.splitlines():
            try:
                record = json.loads(line)
                kinds.append("%s:%s" % (record.get("type"), (record.get("payload") or {}).get("type")))
            except ValueError:
                kinds.append("<unparseable>")
        print("   read %d of %d bytes%s; last records: %s" % (
            len(data), size, " (recent window)" if clipped else "", " ".join(kinds[-30:])))
        result = reply_probe.read_transcript(data, "codex", entry["id"], entry["header"], entry["sent_epoch"],
                                             expected_frame=entry["frame"])
        print("   transcript status:", result.get("status"))
"""


# Run as the worker on a failed step: the scope's latest run as the broker's
# resume checks would see it, and the login check with each candidate binary.
RUN_PROBE = r"""
import json, os, shutil, subprocess, sys
from pathlib import Path
from sucoder import codex_remote_client, codex_state_runner as runner
scope_dir, wrapper = Path(sys.argv[1]), sys.argv[2]
try:
    run = scope_dir / (scope_dir / "latest-run").read_text().strip()
except OSError as error:
    print("no latest run:", type(error).__name__, error)
    sys.exit(0)
print("latest run:", run.name)
for name in ("home", "home/sessions", "db"):
    path = run / name
    print("  %-14s %s" % (name, oct(path.stat().st_mode & 0o7777) if path.exists() else "missing"))
print("  approved:", (run / "home" / "approved").exists())
try:
    owner = json.loads((run / "owner.json").read_text())
    print("  owner: private_home=%s runner_pid=%s child_pid=%s alive=%s,%s" % (
        owner.get("private_home"), owner.get("runner_pid"), owner.get("child_pid"),
        runner.pid_alive(owner.get("runner_pid")), runner.pid_alive(owner.get("child_pid"))))
except (OSError, ValueError) as error:
    print("  owner.json:", type(error).__name__, error)
try:
    print("  reusable_run:", runner.reusable_run(str(scope_dir))[0] == run.name)
except runner.Refused as error:
    print("  reusable_run refused:", error)
print("  pending:", runner.pending_work(str(run / "db")))
env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/"), "CODEX_HOME": str(run / "home")}
for label, binary in (("configured --codex", wrapper), ("PATH codex", shutil.which("codex"))):
    try:
        print("  login with %s (%s): %s" % (label, binary, codex_remote_client.login_status(
            binary, env=env, timeout=30, stdin=subprocess.DEVNULL)))
    except Exception as error:
        print("  login with %s (%s): %s: %s" % (label, binary, type(error).__name__, error))
"""


def _echo_model():
    import re
    from tests.codex_app_server import FakeModel

    class EchoModel(FakeModel):
        """Answers the newest framed message with its tagged reply line."""

        def _sse(self):
            with self.lock:
                last = self.requests[-1] if self.requests else {}
            ids = re.findall(r"\[message ([0-9a-f]{8}) ", " ".join(self.user_texts(last)))
            self.reply_text = ("REPLY %s: resumed" % ids[-1]) if ids else "ok"
            return super()._sse()

    return EchoModel()


@ROOT_ONLY
@pytest.mark.timeout(900)
def test_root_resume_through_systemd_brings_back_the_exact_conversation(tmp_path):
    """Charter: exact conversation, replay and messaging, with the shipped units.

    A real system socket unit with the example's AF_UNIX-only service as the
    worker, the worker's lingering user manager running the example's
    ``sucoder-resume@`` template, the real runner and the installed Codex
    against a provider-free model.
    """
    import re
    import shutil
    import signal
    import sys
    import time
    import yaml
    from sucoder.codex_remote_client import RPC, process_start
    from sucoder.codex_state import project_state_root

    worker, caller = _ci_accounts()
    codex = shutil.which("codex")
    sucoder_bin = Path(sys.executable).parent / "sucoder"
    if not codex or not sucoder_bin.exists():
        pytest.skip("requires the installed Codex and a sucoder installation readable by every account")
    python = sys.executable
    group = {account.pw_name: __import__("grp").getgrgid(account.pw_gid).gr_name for account in (worker, caller)}
    whome = Path(worker.pw_dir)
    etc = Path("/etc/sucoder-ci")
    etc.mkdir(mode=0o755, exist_ok=True)
    bindir = whome / "bin"
    bindir.mkdir(mode=0o755, exist_ok=True)
    wrapper = bindir / "codex"
    wrapper.write_text(CODEX_WRAPPER.format(python=python, codex=codex))
    wrapper.chmod(0o755)
    for path in (whome / "mirrors", whome / "logs", whome / ".codex"):
        path.mkdir(mode=0o700, exist_ok=True)
        os.chown(path, worker.pw_uid, worker.pw_gid)
    launcher = {"command": [str(wrapper)], "needs_yolo": False, "accepts_inline_prompt": False}
    base = {"human_user": caller.pw_name, "agent_user": worker.pw_name, "agent_group": group[worker.pw_name],
            "mirror_root": str(whome / "mirrors"), "log_dir": str(whome / "logs")}
    operator_cfg, resume_cfg, caller_cfg = etc / "operator.yaml", etc / "resume.yaml", etc / "caller.yaml"
    # The operator's earlier headless launch, then the documented resume
    # config: terminal mode and the default launch mode, made headless by resume.
    operator_cfg.write_text(yaml.safe_dump(dict(base, agent_launcher=dict(
        launcher, codex_remote_control="server", launch_mode="exec"))))
    resume_cfg.write_text(yaml.safe_dump(dict(base, agent_launcher=dict(launcher, codex_remote_control="terminal"))))
    caller_cfg.write_text(yaml.safe_dump({
        "human_user": caller.pw_name, "agent_user": worker.pw_name, "agent_group": group[worker.pw_name],
        "mirror_root": "/tmp"}))
    for path in (operator_cfg, resume_cfg, caller_cfg):
        path.chmod(0o644)
    _as(worker, [python, "-I", "-c", "from pathlib import Path\nfrom sucoder.project_workspace import open_project\n"
                 "open_project(Path.home() / 'projects', 'Example')"], check=True)
    project = whome / "projects" / "Example_agent"
    scope_dir = project_state_root(whome) / "state" / "codex" / scope_id("local", worker.pw_name, str(project))
    units = {
        Path("/etc/systemd/system/sucoder-local-message.socket"): _unit_text(
            "sucoder-local-message.socket", [("SocketGroup=coordinator", "SocketGroup=" + group[caller.pw_name])]),
        Path("/etc/systemd/system/sucoder-local-message@.service"): _unit_text(
            "sucoder-local-message@.service", [
                ("User=coder", "User=" + worker.pw_name), ("Group=coder", "Group=" + group[worker.pw_name]),
                ("ExecStart=/opt/sucoder/venv/bin/python -I -m sucoder.local_message_broker --caller-uid 1003 "
                 "--projects-root /home/coder/projects --codex /usr/local/bin/codex",
                 "ExecStart=%s -I -m sucoder.local_message_broker --caller-uid %d --project Example_agent --codex %s"
                 % (python, caller.pw_uid, wrapper))]),
        Path("/etc/systemd/user/sucoder-resume@.service"): _unit_text("sucoder-resume@.service", [(
            "ExecStart=/opt/sucoder/venv/bin/python -I -m sucoder.local_resume run --config /etc/sucoder/resume.yaml "
            "--codex /usr/local/bin/codex %i",
            "ExecStart=%s -I -m sucoder.local_resume run --config %s --codex %s %%i" % (python, resume_cfg, wrapper))]),
    }

    history = []  # every client call, for the one diagnostic dump a failed step gets

    def client(*args):
        result = _as(caller, [sucoder_bin, "--config", caller_cfg, "--no-agent-sudo", *args], timeout=60)
        history.append((args, result.returncode, result.stdout, result.stderr))
        return result

    def resume_json(*extra):
        result = client("resume", *extra, "local:" + msg_id, "--json")
        assert thread not in result.stdout + result.stderr
        return result.returncode, json.loads(result.stdout)

    def activation(unit):
        """Changes with every start of the unit and survives its stop."""
        shown = _user_systemctl(worker, "show", "--property=ExecMainStartTimestampMonotonic", "--value", "--", unit)
        return shown.stdout.strip()

    def unit_props(unit):
        shown = _user_systemctl(worker, "show", "--property=ActiveState,InvocationID,NRestarts", "--", unit)
        return dict(line.split("=", 1) for line in shown.stdout.splitlines() if "=" in line)

    def broker_diagnostics(reply_id=None):
        """The broker instances' journal (with their logged reasons), the broker's private
        state, and, for a receipt, what the reader sees, run as the worker."""
        journal = subprocess.run(["journalctl", "--no-pager", "-n", "200", "-o", "short-precise",
                                  "-u", "sucoder-local-message.socket", "-u", "sucoder-local-message@*"],
                                 capture_output=True, text=True)
        reasons = "\n".join(line for line in journal.stdout.splitlines() if "sucoder-local-message:" in line)
        state = subprocess.run(["ls", "-laR", "/var/lib/sucoder-local-message"], capture_output=True, text=True)
        probe = _as(worker, [python, "-I", "-c", READER_PROBE, reply_id], timeout=60) if reply_id else None
        return "\n--- broker reasons ---\n%s\n--- journal ---\n%s\n--- broker state ---\n%s%s%s" % (
            reasons or "(none logged)", journal.stdout, state.stdout, state.stderr,
            "\n--- reader as the worker ---\n%s%s" % (probe.stdout, probe.stderr) if probe else "")

    def wait_for_reply(reply_id):
        """Exit 4 (no tagged reply yet) and 3 (lookup unavailable, e.g. a rollout mid-write) are
        transient here; any other exit, or the deadline, fails with the broker's journal and state."""
        deadline = time.monotonic() + 60
        transient = []
        while True:
            peek = client("peek", "--reply", "local:" + reply_id)
            if peek.returncode == 0:
                break
            if peek.returncode == 3:
                transient.append(peek.stderr.strip())
            if peek.returncode not in (3, 4) or time.monotonic() >= deadline:
                pytest.fail("reply lookup for %s ended %d: %r (transient: %r)%s" % (
                    reply_id, peek.returncode, (peek.stdout, peek.stderr), transient, broker_diagnostics(reply_id)))
            time.sleep(1)
        if transient:
            print("RESUME-REPLY-LOOKUP %s transient_unavailable=%d%s" % (reply_id, len(transient),
                                                                          broker_diagnostics(reply_id)))
        assert peek.stdout.strip() == "REPLY %s: resumed" % reply_id

    def journal_launched(unit, expected):
        """The helper's "launched" lines for the unit, one per activation; journald may lag a moment."""
        deadline = time.monotonic() + 15
        while True:
            journal = subprocess.run(["journalctl", "--no-pager", "-o", "cat", "_SYSTEMD_USER_UNIT=" + unit],
                                     capture_output=True, text=True)
            count = journal.stdout.count("sucoder-resume: launched")
            if count >= expected or time.monotonic() >= deadline:
                return count
            time.sleep(0.5)

    def live_server():
        run_id = (scope_dir / "latest-run").read_text().strip()
        receipt = json.loads((scope_dir / run_id / "remote.json").read_text())
        return run_id, receipt

    def failure_dump():
        """Everything a failed step needs: calls and answers, broker reasons, reader and run probes."""
        calls = "\n".join("  %s -> %d\n    out: %s\n    err: %s" % (" ".join(map(str, args)), code,
                                                                     out.strip()[:2000], err.strip()[:2000])
                          for args, code, out, err in history[-25:])
        receipt_id = locals_for_dump.get("msg_id")
        run_probe = _as(worker, [python, "-I", "-c", RUN_PROBE, scope_dir, wrapper], timeout=90)
        units_now = _user_systemctl(worker, "list-units", "--all", "--no-pager", "sucoder-resume@*").stdout
        return ("\n=== client calls (last 25) ===\n%s%s\n--- run probe as the worker ---\n%s%s"
                "\n--- resume units ---\n%s" % (calls, broker_diagnostics(receipt_id), run_probe.stdout,
                                                 run_probe.stderr, units_now))

    locals_for_dump = {}
    first = None
    try:
        for path, text in units.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            path.chmod(0o644)
        subprocess.run(["systemctl", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "start", "sucoder-local-message.socket"], check=True)
        assert _user_systemctl(worker, "daemon-reload").returncode == 0
        with _echo_model() as model:
            (whome / ".codex" / "config.toml").write_text(
                'approval_policy="never"\nmodel="test"\nmodel_provider="offline"\n'
                '[features]\nplugins=false\napps=false\nenable_request_compression=false\n'
                f'[model_providers.offline]\nname="offline"\nbase_url="http://127.0.0.1:{model.port}"\n'
                'wire_api="responses"\n')
            os.chown(whome / ".codex" / "config.toml", worker.pw_uid, worker.pw_gid)
            # 1. The operator's earlier headless launch holds one conversation,
            #    which the caller messages through the broker.
            log = (tmp_path / "first.log").open("w+")
            first = subprocess.Popen([str(sucoder_bin), "--config", str(operator_cfg), "project", "Example"],
                                     user=worker.pw_uid, group=worker.pw_gid, extra_groups=[], cwd=whome,
                                     env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(whome),
                                          "LANG": "C.UTF-8", "NO_PROXY": "127.0.0.1"},
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            deadline = time.monotonic() + 90
            while True:
                try:
                    run_id, owned = live_server()
                    if process_start(owned["pid"]) == owned["start"]:
                        break
                except (OSError, ValueError, KeyError):
                    pass
                if first.poll() is not None or time.monotonic() > deadline:
                    log.seek(0)
                    pytest.fail("the first launch did not register: " + log.read())
                time.sleep(0.2)
            run = scope_dir / run_id
            rpc = RPC(owned["socket"], timeout=60)
            try:
                thread = rpc.call("thread/start", {"cwd": str(project)})["thread"]["id"]
                rpc.call("turn/start", {"threadId": thread, "input": [
                    {"type": "text", "text": "first turn", "text_elements": []}]})
                while rpc.receive().get("method") != "turn/completed":
                    pass
            finally:
                rpc.close()
            sent = client("message", "local:Example_agent", "before the restart")
            assert sent.returncode == 0, sent.stderr
            msg_id = re.search(r"sent ([0-9a-f]{8}) to local:Example_agent", sent.stdout).group(1)
            locals_for_dump["msg_id"] = msg_id
            wait_for_reply(msg_id)
            first.send_signal(signal.SIGTERM)
            assert first.wait(timeout=90) == 0
            assert process_start(owned["pid"]) != owned["start"]
            # 2. The conversation has ended. Not signed in: refused, nothing placed.
            code, view = resume_json()
            assert (code, view["state"], view["receipt"]) == (3, "not_logged_in", None), view
            approved = run / "home" / "approved"
            approved.touch()
            os.chown(approved, worker.pw_uid, worker.pw_gid)
            rollout = list((run / "home" / "sessions").rglob("*-" + thread + ".jsonl"))
            assert len(rollout) == 1
            records, requests = rollout[0].read_bytes().count(b"\n"), model.count()
            # 3. Dry run, then the real request: starting, with a resume receipt.
            dry = client("resume", "local:" + msg_id, "--dry-run", "--json")
            assert dry.returncode == 4 and json.loads(dry.stdout)["state"] == "would_start"
            code, view = resume_json()
            assert code == 4 and view["state"] == "starting" and view["receipt"], view
            unit = view["receipt"]["unit"]
            assert unit == "sucoder-resume@" + local_resume.instance_name("Example_agent", thread) + ".service"
            deadline = time.monotonic() + 20
            while True:
                started = unit_props(unit)
                if started.get("ActiveState") in ("activating", "active") and started.get("InvocationID"):
                    break
                assert time.monotonic() < deadline, started
                time.sleep(0.5)
            invocations = {started["InvocationID"]}
            # 4. The exact replay, then a replay after the broker socket unit
            #    is stopped and started.
            code, replay = resume_json()
            assert code in (0, 4) and replay["receipt"] == view["receipt"], replay
            invocations.add(unit_props(unit)["InvocationID"])
            subprocess.run(["systemctl", "stop", "sucoder-local-message.socket"], check=True)
            subprocess.run(["systemctl", "start", "sucoder-local-message.socket"], check=True)
            code, replay = resume_json()
            assert code in (0, 4) and replay["receipt"] == view["receipt"], replay
            invocations.add(unit_props(unit)["InvocationID"])
            deadline = time.monotonic() + 180
            while code != 0:
                assert code == 4 and replay["state"] == "starting" and replay["receipt"] == view["receipt"], replay
                assert time.monotonic() < deadline, _user_systemctl(worker, "status", "--", unit).stdout
                time.sleep(2)
                code, replay = resume_json()
            assert replay == dict(view, state="live")
            final = unit_props(unit)
            invocations.add(final["InvocationID"])
            assert final["NRestarts"] == "0"
            # The helper logs one "launched" line per activation.
            launched = journal_launched(unit, len(invocations))
            print("RESUME-JOURNAL launched_lines=%d invocations=%d" % (launched, len(invocations)))
            assert launched == len(invocations) == 1
            # 5. Identity, independently of the broker's answer.
            run_id, owned = live_server()
            assert run_id == run.name and process_start(owned["pid"]) == owned["start"]
            with open("/proc/%d/status" % owned["pid"]) as handle:
                uids = [line.split()[1:] for line in handle if line.startswith("Uid:")][0]
            assert set(uids) == {str(worker.pw_uid)}
            with open("/proc/%d/cgroup" % owned["pid"]) as handle:
                cgroup = handle.read()
            assert "user@%d.service" % worker.pw_uid in cgroup and unit in cgroup, cgroup
            rpc = RPC(owned["socket"], timeout=20)
            try:
                loaded = list(local_messages._threads(rpc))
                assert rpc.call("thread/read", {"threadId": thread, "includeTurns": False}
                                )["thread"]["cwd"] == str(project)
            finally:
                rpc.close()
            # 6. One activation, and resume caused no turn and no model request.
            record_observations(
                "privileged-systemd", loaded_thread_matches=loaded == [thread], unit_starts=len(invocations),
                model_requests=model.count() - requests, expected_starts=1,
                new_rollout_lines=rollout[0].read_bytes().count(b"\n") - records)
            # 7. Messaging reaches the resumed session; a tagged reply reads back.
            sent = client("message", "local:Example_agent", "after the restart")
            assert sent.returncode == 0, sent.stderr
            reply_id = re.search(r"sent ([0-9a-f]{8}) to", sent.stdout).group(1)
            wait_for_reply(reply_id)
            # 8. The operator's attach path finds the resumed server.
            attach = _as(worker, [sucoder_bin, "--config", resume_cfg, "project", "Example"], timeout=60)
            assert attach.returncode == 0 and "Project server already running" in attach.stdout, attach
            # 9. Stopping the unit stops the server through the runner, which
            #    seals its final generation, and the unit ends successfully.
            assert _user_systemctl(worker, "stop", "--", unit).returncode == 0
            assert process_start(owned["pid"]) != owned["start"]
            assert json.loads((run / "status.json").read_text())["last_generation"]["class"] == "sealed"
            ended = _user_systemctl(worker, "show", "--property=ActiveState,Result", "--", unit).stdout
            assert "ActiveState=inactive" in ended and "Result=success" in ended, ended
            # 10. After a recorded start, a plain replay starts nothing and
            #     names --retry; a forced failure is reported, not restarted;
            #     --retry starts the unit exactly once each time.
            plain, retries = [], []  # activations observed across each plain replay and each retry

            def observe(kind, before):
                after = activation(unit)
                kind.append(after != before)
                return after

            mark = activation(unit)
            code, stopped = resume_json()
            assert (code, stopped["state"], stopped["reason"]) == (3, "stopped", "retry"), stopped
            assert stopped["receipt"] == view["receipt"]
            mark = observe(plain, mark)
            resume_cfg.chmod(0o600)  # the unit's relaunch cannot read it, so the unit fails
            code, retried = resume_json("--retry")
            assert code == 4 and retried["state"] == "starting" and retried["attempt"]["count"] == 2, retried
            deadline = time.monotonic() + 90
            while "ActiveState=failed" not in _user_systemctl(worker, "show", "--property=ActiveState", "--", unit).stdout:
                assert time.monotonic() < deadline, _user_systemctl(worker, "status", "--", unit).stdout
                time.sleep(1)
            mark = observe(retries, mark)
            code, failed = resume_json()
            assert (code, failed["state"], failed["reason"]) == (3, "failed", "retry"), failed
            mark = observe(plain, mark)
            resume_cfg.chmod(0o644)
            code, retried = resume_json("--retry")
            assert code == 4 and retried["state"] == "starting" and retried["attempt"]["count"] == 3, retried
            deadline = time.monotonic() + 180
            while code != 0:
                assert code == 4 and time.monotonic() < deadline, retried
                time.sleep(2)
                code, retried = resume_json()
            mark = observe(retries, mark)
            assert retried["receipt"] == view["receipt"]
            launched = journal_launched(unit, 1 + len(retries))
            print("RESUME-RETRY plain_replays_started=%d retries_started=%d journal_launched=%d"
                  % (sum(plain), sum(retries), launched))
            assert (sum(plain), sum(retries), launched) == (0, 2, 3)
            assert _user_systemctl(worker, "stop", "--", unit).returncode == 0
    except (AssertionError, pytest.fail.Exception, OSError, ValueError, KeyError, subprocess.SubprocessError):
        # One dump per failed step, whatever failed.
        print(failure_dump())
        raise
    finally:
        if first is not None and first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
        _user_systemctl(worker, "stop", "sucoder-resume@*")
        subprocess.run(["systemctl", "stop", "sucoder-local-message.socket"])
        for path in units:
            path.unlink(missing_ok=True)
        subprocess.run(["systemctl", "daemon-reload"])
        _user_systemctl(worker, "daemon-reload")
