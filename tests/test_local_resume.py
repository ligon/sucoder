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
from sucoder.codex_remote import build_remote_command
from sucoder.codex_state import scope_id
from sucoder.codex_state_runner import elide
from tests.test_reply_probe import HEADER, ID, SENT
from tests.test_session_relay import run as cli_runner  # noqa: F401  (pytest fixture)


pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer UID required")
PROJECT = "Foo_agent"
PROJECTS = frozenset({PROJECT})
THREAD = "01a168ea-5cfb-76b1-98d0-ab68f8fd2af6"
OTHER = "01a168ea-5cfb-76b1-98d0-ab68f8fd2af7"
FRAME = HEADER + " please review"
SERVER_COMMAND = ["bash", "-c", "<4087 bytes elided>", "sucoder-codex-remote", "server", "3",
                  "codex", "app-server", "--remote-control"]


def exchange(request, *, projects=PROJECTS, admitted_uid=None):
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
            return broker._read_frame(client, 10)
        finally:
            client.close()
            worker.join(15)
            assert not worker.is_alive()


def query(dry_run=False, msg_id=ID):
    return {"operation": "resume", "id": msg_id, "dry_run": dry_run}


def private_json(path, value):
    path.write_text(json.dumps(value))
    path.chmod(0o600)


def project_world(tmp_path, monkeypatch, *, receipt_id=ID, thread=THREAD):
    """An agent-owned project, scope, run and receipt under ``tmp_path``."""
    user = pwd.getpwuid(os.getuid()).pw_name
    home = tmp_path / "agent"

    def project_scope(name):
        path = str(home / "projects" / name)
        return scope_id("local", user, path), path

    monkeypatch.setattr(broker, "_project_scope", project_scope)
    scope, project = project_scope(PROJECT)
    Path(project, ".git").mkdir(parents=True)
    Path(project, "project.yaml").write_text("version: 1\n")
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


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A stopped server-mode run with the thread's rollout, signed in, with linger."""
    w = project_world(tmp_path, monkeypatch)
    sessions = w.run / "home" / "sessions" / "2026" / "12" / "01"
    sessions.mkdir(parents=True)
    w.run.chmod(0o700)
    w.rollout = sessions / ("rollout-2026-12-01T00-00-00-" + THREAD + ".jsonl")
    w.rollout.write_text('{"type":"session_meta"}\n')
    w.owner = {"private_home": True, "command": SERVER_COMMAND, "durable_root": str(tmp_path / "durable")}
    private_json(w.run / "owner.json", w.owner)
    (w.run.parent / "latest-run").write_text(w.run.name + "\n")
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
    (runtime / str(os.getuid())).mkdir(parents=True)
    w.bus = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    w.bus.bind(str(runtime / str(os.getuid()) / "bus"))
    linger = Path(short.name) / "linger"
    linger.mkdir()
    (linger / w.user).touch()
    w.linger = linger
    monkeypatch.setattr(local_resume, "USER_RUNTIME", runtime)
    monkeypatch.setattr(local_resume, "LINGER", linger)
    w.unit = {"load": "loaded", "active": "inactive", "starts": 0, "start_code": 0, "show_code": 0}

    def systemctl(*args):
        w.calls.append(("systemctl", *args))
        if args[0] == "show":
            return subprocess.CompletedProcess(args, w.unit["show_code"], "LoadState=%s\nActiveState=%s\n" % (
                w.unit["load"], w.unit["active"]), "")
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
    monkeypatch.setattr(local_messages, "broker_answer", lambda entry: {"state": "no_reply"})
    assert exchange({"operation": "reply", "id": ID})["state"] == "no_reply"
    assert exchange(query(dry_run=True))["state"] == "would_start"
    assert seen == [(os.getuid(), PROJECTS, ID)] * 2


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
    assert "systemctl" not in methods(world) and "login" not in methods(world)
    assert exchange(query()) == response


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


def test_unconfirmed_start_is_reported_for_replay(world):
    world.unit["start_code"] = 1
    first = exchange(query())
    assert first["state"] == "launch_unknown" and first["receipt"]
    world.unit["start_code"] = subprocess.TimeoutExpired(["systemctl"], 5)
    assert exchange(query()) == first
    world.unit["start_code"] = 0
    assert exchange(query()) == dict(first, state="starting")


def test_dry_run_reports_and_changes_nothing(world):
    snapshot = sorted(p for p in world.receipts.rglob("*"))
    assert exchange(query(dry_run=True))["state"] == "would_start"
    world.unit["active"] = "active"
    assert exchange(query(dry_run=True))["state"] == "starting"
    assert world.unit["starts"] == 0 and sorted(p for p in world.receipts.rglob("*")) == snapshot
    assert not [call for call in world.calls if call[:2] == ("systemctl", "start")]


def test_not_logged_in_names_login_and_starts_nothing(world):
    world.login["value"] = False
    response = exchange(query())
    assert response == {"state": "not_logged_in", "id": ID, "project": PROJECT, "receipt": None,
                        "reason": "login"}
    world.login["value"] = codex_remote_client.RemoteError("unknown")
    assert exchange(query())["reason"] == "login_check"
    assert "systemctl" not in methods(world) and not resume_records(world)


def test_no_user_manager_names_linger(world):
    (world.linger / world.user).unlink()
    assert exchange(query()) == {"state": "no_user_manager", "id": ID, "project": PROJECT, "receipt": None,
                                 "reason": "linger"}
    (world.linger / world.user).touch()
    world.bus.close()
    os.unlink(local_resume.USER_RUNTIME / str(os.getuid()) / "bus")
    assert exchange(query())["state"] == "no_user_manager"
    assert "systemctl" not in methods(world) and not resume_records(world)


@pytest.mark.parametrize("case, state, reason", [
    ("rollout", "missing", "rollout"),
    ("archived", "missing", "rollout"),
    ("project", "missing", "project"),
    ("scope", "uncertain", "scope"),
    ("stale-run", "uncertain", "run"),
    ("no-latest-run", "uncertain", "run"),
    ("terminal", "not_server", "launch_mode"),
    ("nvm-wrapped", "not_server", "launch_mode"),
    ("shared-home", "not_server", "launch_mode"),
    ("unreadable-owner", "not_server", "launch_mode"),
    ("unit-state", "unavailable", "unit_state"),
    ("unit-deactivating", "unavailable", "unit_state"),
    ("unit-template", "unavailable", "unit_template"),
    ("unit-failed", "failed", None),
])
def test_refusals_place_nothing(world, monkeypatch, case, state, reason):
    if case == "rollout":
        world.rollout.unlink()
    elif case == "archived":
        archive = world.run / "home" / "archived_sessions"
        archive.mkdir()
        world.rollout.rename(archive / world.rollout.name)
    elif case == "project":
        os.unlink(Path(world.project) / "project.yaml")
    elif case == "scope":
        moved = dict(world.record["local_codex"], run=str(world.state / "state/codex" / ("f" * 64) / ("a" * 32)))
        broker._save_receipt(ID, dict(world.record, local_codex=moved))
    elif case == "stale-run":
        (world.run.parent / "latest-run").write_text("b" * 32 + "\n")
    elif case == "no-latest-run":
        (world.run.parent / "latest-run").unlink()
    elif case == "terminal":
        command = list(SERVER_COMMAND)
        command[4] = "terminal"
        private_json(world.run / "owner.json", dict(world.owner, command=command))
    elif case == "nvm-wrapped":
        private_json(world.run / "owner.json", dict(world.owner, command=["bash", "-lc", "<5000 bytes elided>"]))
    elif case == "shared-home":
        private_json(world.run / "owner.json", dict(world.owner, private_home=False))
    elif case == "unreadable-owner":
        (world.run / "owner.json").chmod(0o644)
    elif case == "unit-state":
        world.unit["show_code"] = 1
    elif case == "unit-deactivating":
        world.unit["active"] = "deactivating"
    elif case == "unit-template":
        world.unit["load"] = "not-found"
    elif case == "unit-failed":
        world.unit["active"] = "failed"
    for dry_run in (True, False):
        response = exchange(query(dry_run))
        expected = {"state": state, "id": ID, "project": PROJECT, "receipt": None}
        if reason:
            expected["reason"] = reason
        assert response == expected
    assert world.unit["starts"] == 0 and not resume_records(world)
    assert "thread/resume" not in methods(world)


def test_refusal_order_matches_the_preconditions(world):
    """Stale run, then rollout, then launch mode, then login, then linger."""
    (world.linger / world.user).unlink()
    world.login["value"] = False
    private_json(world.run / "owner.json", dict(world.owner, private_home=False))
    world.rollout.unlink()
    (world.run.parent / "latest-run").write_text("b" * 32 + "\n")
    expected = ["uncertain", "missing", "not_server", "not_logged_in", "no_user_manager", "starting"]
    repairs = [lambda: (world.run.parent / "latest-run").write_text(world.run.name),
               lambda: world.rollout.write_text("{}\n"),
               lambda: private_json(world.run / "owner.json", world.owner),
               lambda: world.login.update(value=True),
               lambda: (world.linger / world.user).touch()]
    for state, repair in zip(expected, repairs + [None]):
        assert exchange(query())["state"] == state
        if repair:
            repair()


def test_unreadable_store_or_corrupt_binding_is_unavailable(world):
    broker._save_receipt(ID, dict(world.record, local_codex=dict(world.record["local_codex"], thread="../x")))
    assert exchange(query())["reason"] == "receipt"
    broker._save_receipt(ID, world.record)
    (world.receipts / "resume").mkdir(mode=0o755)
    (world.receipts / "resume").chmod(0o755)
    assert exchange(query())["reason"] == "store"
    assert world.unit["starts"] == 0


def test_launch_mode_reads_the_recorded_supervisor_mode():
    for mode in ("server", "terminal"):
        command = build_remote_command(["codex"], mode)
        assert local_resume.launch_mode(elide(command)) == mode
    assert local_resume.launch_mode(["bash", "-lc", "<9000 bytes elided>"]) is None
    assert local_resume.launch_mode(None) is None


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
    ("uncertain", 3, "no longer matches"),
    ("not_server", 3, "codex_remote_control: server"),
    ("no_user_manager", 3, "loginctl enable-linger"),
    ("failed", 3, "inspect and reset"),
    ("unavailable", 3, "unavailable"),
    ("invalid", 3, "unavailable"),
    ("surprise", 3, "unavailable"),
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
    assert view == {"state": state if state != "surprise" else "unavailable", "id": ID, "project": PROJECT,
                    "receipt": RECEIPT, "reason": "rollout" if state != "surprise" else "response"}
    assert requests == [query(), query(dry_run=True)]


def test_client_keeps_only_validated_public_fields(monkeypatch, capsys):
    response = {"state": "starting", "project": "../etc", "reason": THREAD,
                "receipt": dict(RECEIPT, unit="sucoder-resume@Foo_agent." + THREAD + ".service")}
    with scripted_broker(monkeypatch, response):
        with pytest.raises(typer.Exit) as err:
            broker.resume_delegated(ID, False, as_json=True)
    assert err.value.exit_code == 4
    assert json.loads(capsys.readouterr().out) == {"state": "starting", "id": ID, "project": None, "receipt": None}
    with scripted_broker(monkeypatch, {"state": ["live"], "project": PROJECT}):
        with pytest.raises(typer.Exit) as err:
            broker.resume_delegated(ID, False, as_json=True)
    assert err.value.exit_code == 3
    assert json.loads(capsys.readouterr().out) == {"state": "unavailable", "id": ID, "project": PROJECT,
                                                   "receipt": None, "reason": "response"}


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


def test_unit_launch_uses_the_ordinary_headless_project_path(tmp_path):
    argv = local_resume._launch_argv(tmp_path / "resume.yaml", "Foo_agent")
    assert argv[1] == "-I" and argv[2] == "-c" and "from sucoder.cli import app; app()" in argv[3]
    assert argv[-5:] == ["--config", str(tmp_path / "resume.yaml"), "project", "Foo", "--private-home"]


def test_unit_refuses_a_missing_or_mismatched_target(world, tmp_path, monkeypatch, capsys):
    config = tmp_path / "resume.yaml"
    config.write_text("human_user: %s\nagent_user: %s\nmirror_root: %s\n"
                      "agent_launcher: {command: [codex], codex_remote_control: server}\n" % (
                          world.user, world.user, tmp_path))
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
    terminal = config.read_text().replace("server}", "terminal}")
    config.write_text(terminal)
    assert local_resume.main(["run", "--config", str(config), instance]) == 2
    for bad in ("Foo_agent." + THREAD, "../x_agent.0123456789abcdef", "Foo_agent:0123456789abcdef", "Foo_agent"):
        assert local_resume.main(["run", "--config", str(config), bad]) == 2
    popen.assert_not_called()
    assert "codex_remote_control: server" in capsys.readouterr().err


# ----------------------------------------------------------------- installed Codex, FakeModel


def _start_app_server(binary, model, home, cwd, sock):
    from tests.codex_app_server import model_options

    proc = subprocess.Popen([binary, *model_options(model.port), "app-server", "--listen", "unix://" + str(sock)],
                            env=home.env(), cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(300):
        if sock.is_socket() or proc.poll() is not None:
            break
        import time
        time.sleep(0.05)
    assert sock.is_socket(), "app-server did not listen"
    return proc


def record_observations(test, *, loaded_thread_matches, unit_starts, model_requests, new_rollout_lines,
                        expected_starts):
    """Print what resume did, measured outside the broker, then assert it.

    The line appears in pytest's captured output (``-rA`` in the privileged
    job). It never prints the conversation UUID.
    """
    print("RESUME-OBSERVATIONS %s: loaded_thread_matches_receipt=%s owned_unit_starts=%d "
          "model_requests_from_resume=%d new_rollout_lines=%d"
          % (test, loaded_thread_matches, unit_starts, model_requests, new_rollout_lines))
    assert (loaded_thread_matches, unit_starts, model_requests, new_rollout_lines) == (True, expected_starts, 0, 0)


def _rollout_records(paths):
    return {path: path.read_bytes().count(b"\n") for path in paths}


def test_real_idle_server_loads_the_conversation_without_a_turn(tmp_path, monkeypatch):
    """Provider-free: an idle owned server takes the receipt's conversation and no turn starts."""
    import time
    from tests.codex_app_server import FakeModel, Home, codex_path

    binary = codex_path()
    if not binary:
        pytest.skip("requires installed Codex")
    from sucoder import project_cli
    from sucoder.config import AgentLauncher

    w = project_world(tmp_path, monkeypatch, thread=THREAD)
    home = Home(w.run, codex_home=w.run / "home", trusted=[Path(w.project)])
    w.run.chmod(0o700)
    systemctl = Mock(side_effect=AssertionError("an idle live server must not start a unit"))
    monkeypatch.setattr(local_resume, "systemctl", systemctl)
    monkeypatch.setattr(codex_remote_client, "login_status", Mock(side_effect=AssertionError("login checked")))
    with FakeModel("first answer") as model, tempfile.TemporaryDirectory(prefix="rx-") as sockets:
        first = _start_app_server(binary, model, home, w.project, Path(sockets) / "a.sock")
        try:
            rpc = local_messages.RPC(str(Path(sockets) / "a.sock"), timeout=30)
            try:
                tid = rpc.call("thread/start", {"cwd": w.project})["thread"]["id"]
                before = model.count()
                rpc.call("turn/start", {"threadId": tid, "input": [{"type": "text", "text": "hello",
                                                                       "text_elements": []}]})
                model.wait_for_requests(before, 1, timeout=20)
                for _ in range(200):
                    status = rpc.call("thread/read", {"threadId": tid, "includeTurns": False})["thread"]["status"]
                    if status["type"] == "idle":
                        break
                    time.sleep(0.05)
            finally:
                rpc.close()
        finally:
            first.terminate()
            first.wait(10)
        broker._save_receipt(ID, dict(w.record, local_codex=dict(w.record["local_codex"], thread=tid)))
        private_json(w.run / "owner.json", {"private_home": True, "command": SERVER_COMMAND,
                                            "durable_root": str(tmp_path / "durable")})
        (w.run.parent / "latest-run").write_text(w.run.name + "\n")
        sock = Path(sockets) / "b.sock"
        second = _start_app_server(binary, model, home, w.project, sock)
        try:
            probe = local_messages.RPC(str(sock))
            installation = probe.call("remoteControl/status/read")["installationId"]
            probe.close()
            private_json(w.run / "remote.json", {
                "node": socket.gethostname(), "run": str(w.run), "pid": second.pid,
                "start": local_messages.process_start(second.pid), "socket": str(sock),
                "installation_id": installation})
            rollouts = home.rollouts(tid)
            assert len(rollouts) == 1
            before_records, before_requests = _rollout_records(rollouts), model.count()

            def loaded():
                client = local_messages.RPC(str(sock))
                try:
                    return list(local_messages._threads(client))
                finally:
                    client.close()

            assert loaded() == []
            assert exchange(query(dry_run=True))["state"] == "would_load" and loaded() == []
            response = exchange(query())
            assert response["state"] == "live" and response["project"] == PROJECT
            assert tid not in json.dumps(response)
            time.sleep(1)
            assert exchange(query()) == response
            # Independently of the broker: a new connection lists the thread.
            after_records = _rollout_records(home.rollouts(tid))
            record_observations(
                "idle-server", loaded_thread_matches=loaded() == [tid], unit_starts=systemctl.call_count,
                model_requests=model.count() - before_requests, expected_starts=0,
                new_rollout_lines=sum(after_records.values()) - sum(before_records.values()))
            assert after_records.keys() == before_records.keys()
            # The operator's existing attach path finds the same server.
            monkeypatch.setattr("sys.stdin", io.StringIO())
            scope_dir = w.run.parent
            assert project_cli._attach_project(None, AgentLauncher(), binary, scope_dir, w.project, {}) == 0
        finally:
            second.terminate()
            second.wait(10)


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
    cfg = tmp_path / "resume.yaml"
    cfg.write_text(yaml.safe_dump({
        "human_user": user, "agent_user": user, "agent_group": user, "mirror_root": str(tmp_path / "mirrors"),
        "log_dir": str(home / "logs"),
        "agent_launcher": {"command": [str(binary)], "codex_remote_control": "server", "launch_mode": "exec",
                           "needs_yolo": False, "accepts_inline_prompt": False}}))
    account = home / ".codex"
    account.mkdir()
    (account / "config.toml").write_text(
        'approval_policy="never"\nmodel="test"\nmodel_provider="offline"\n'
        '[features]\nplugins=false\napps=false\nenable_request_compression=false\n'
        f'[model_providers.offline]\nname="offline"\nbase_url="http://127.0.0.1:{model.port}"\nwire_api="responses"\n')
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "NO_PROXY": "127.0.0.1", "LANG": "C.UTF-8"}
    state = project_cli.project_state_root(home)
    launch = child_python.argv(PROJECT_BOOTSTRAP, "--config", str(cfg), "project", "Example")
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
                           run=run, thread=tid, owner=owner, launch_prefix=child_python.argv(PROJECT_BOOTSTRAP))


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
        assert p.owner["private_home"] is True and local_resume.launch_mode(p.owner["command"]) == "server"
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
            runtime.mkdir(parents=True)
            bus = socket.socket(socket.AF_UNIX)
            bus.bind(str(runtime / "bus"))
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
local_resume._launch_argv = lambda config, project: {p.launch_prefix!r} + [
    "--config", str(config), "project", project[:-len("_agent")], "--private-home"]
sys.exit(local_resume.main(sys.argv[1:]))
"""
            unit = {"proc": None, "starts": 0}
            log = (tmp_path / "unit.log").open("w+")

            def systemctl(*args):
                proc = unit["proc"]
                if args[0] == "show":
                    active = ("inactive" if proc is None else "active" if proc.poll() is None
                              else "inactive" if proc.returncode == 0 else "failed")
                    return subprocess.CompletedProcess(args, 0, "LoadState=loaded\nActiveState=%s\n" % active, "")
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
                owner = json.loads((p.run / "owner.json").read_text())
                assert owner["reused_run"] is True and owner["terminal"] == "none"
                assert local_resume.launch_mode(owner["command"]) == "server"
                # The operator's attach path finds the resumed server.
                monkeypatch.setattr("sys.stdin", io.StringIO())
                assert project_cli._attach_project(None, AgentLauncher(), str(p.binary), p.run.parent,
                                                   p.project, {}) == 0
                assert exchange_example(query()) == response and unit["starts"] == 1
                # systemd's KillMode=mixed stop: SIGTERM to the helper only.
                unit["proc"].send_signal(signal.SIGTERM)
                assert unit["proc"].wait(timeout=90) == 0
                assert process_start(owned["pid"]) != owned["start"]
                assert json.loads((p.run / "status.json").read_text())["last_generation"]["class"] == "sealed"
            finally:
                bus.close()
                log.close()
                if unit["proc"] is not None and unit["proc"].poll() is None:
                    unit["proc"].kill()
                    unit["proc"].wait(5)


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
        monkeypatch.setattr(broker, "_load_private", lambda d, f, *a: note("load " + f) or load_private(d, f, *a))
        monkeypatch.setattr(local_resume, "resume", lambda entry, name, dry_run: note("resume") or {"state": "reached"})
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
    return _as(account, ["systemctl", "--user", *args],
               env={"XDG_RUNTIME_DIR": runtime, "DBUS_SESSION_BUS_ADDRESS": "unix:path=" + runtime + "/bus"})


def _unit_text(name, replacements):
    text = (Path(__file__).resolve().parents[1] / "examples" / "local-message-broker" / name).read_text()
    for old, new in replacements:
        assert old in text, (name, old)
        text = text.replace(old, new)
    return text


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
    launcher = {"command": [str(wrapper)], "codex_remote_control": "server", "launch_mode": "exec",
                "needs_yolo": False, "accepts_inline_prompt": False}
    resume_cfg, caller_cfg = etc / "resume.yaml", etc / "caller.yaml"
    resume_cfg.write_text(yaml.safe_dump({
        "human_user": caller.pw_name, "agent_user": worker.pw_name, "agent_group": group[worker.pw_name],
        "mirror_root": str(whome / "mirrors"), "log_dir": str(whome / "logs"), "agent_launcher": launcher}))
    caller_cfg.write_text(yaml.safe_dump({
        "human_user": caller.pw_name, "agent_user": worker.pw_name, "agent_group": group[worker.pw_name],
        "mirror_root": "/tmp"}))
    for path in (resume_cfg, caller_cfg):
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
                 "--project SuCoder_agent --codex /usr/local/bin/codex",
                 "ExecStart=%s -I -m sucoder.local_message_broker --caller-uid %d --project Example_agent --codex %s"
                 % (python, caller.pw_uid, wrapper))]),
        Path("/etc/systemd/user/sucoder-resume@.service"): _unit_text("sucoder-resume@.service", [(
            "ExecStart=/opt/sucoder/venv/bin/python -I -m sucoder.local_resume run --config /etc/sucoder/resume.yaml "
            "--codex /usr/local/bin/codex %i",
            "ExecStart=%s -I -m sucoder.local_resume run --config %s --codex %s %%i" % (python, resume_cfg, wrapper))]),
    }

    def client(*args):
        return _as(caller, [sucoder_bin, "--config", caller_cfg, "--no-agent-sudo", *args], timeout=60)

    def resume_json():
        result = client("resume", "local:" + msg_id, "--json")
        assert thread not in result.stdout + result.stderr
        return result.returncode, json.loads(result.stdout)

    def unit_props(unit):
        shown = _user_systemctl(worker, "show", "--property=ActiveState,InvocationID,NRestarts", "--", unit)
        return dict(line.split("=", 1) for line in shown.stdout.splitlines() if "=" in line)

    def wait_for_reply(reply_id):
        deadline = time.monotonic() + 60
        while True:
            peek = client("peek", "--reply", "local:" + reply_id)
            if peek.returncode == 0:
                break
            assert peek.returncode == 4 and time.monotonic() < deadline, (peek.stdout, peek.stderr)
            time.sleep(1)
        assert peek.stdout.strip() == "REPLY %s: resumed" % reply_id

    def live_server():
        run_id = (scope_dir / "latest-run").read_text().strip()
        receipt = json.loads((scope_dir / run_id / "remote.json").read_text())
        return run_id, receipt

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
            first = subprocess.Popen([str(sucoder_bin), "--config", str(resume_cfg), "project", "Example"],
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
            journal = subprocess.run(["journalctl", "--no-pager", "-o", "cat", "_SYSTEMD_USER_UNIT=" + unit],
                                     capture_output=True, text=True)
            print("RESUME-JOURNAL launched_lines=%d" % journal.stdout.count("sucoder-resume: launched"))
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
            # 9. Stopping the unit stops the server through the runner.
            assert _user_systemctl(worker, "stop", "--", unit).returncode == 0
            assert process_start(owned["pid"]) != owned["start"]
            assert json.loads((run / "status.json").read_text())["last_generation"]["class"] == "sealed"
    finally:
        if first is not None and first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
        _user_systemctl(worker, "stop", "sucoder-resume@*")
        subprocess.run(["systemctl", "stop", "sucoder-local-message.socket"])
        for path in units:
            path.unlink(missing_ok=True)
        subprocess.run(["systemctl", "daemon-reload"])
        _user_systemctl(worker, "daemon-reload")
