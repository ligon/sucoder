import json
import os
from pathlib import Path
import pwd
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from sucoder import cli, local_messages as local, replies
from sucoder.codex_remote_client import RemoteError
from sucoder.codex_state import scope_id


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    user = pwd.getpwuid(os.getuid()).pw_name
    mirror = tmp_path / "mirrors/Foo"
    mirror.mkdir(parents=True)
    owned = tmp_path / "sucoder-codex-state-own"
    owned.mkdir(mode=0o700)
    scope = scope_id("local", user, str(mirror))
    run = owned / "state/codex" / scope / ("a" * 32)
    run.mkdir(parents=True)
    receipt = {"pid": os.getpid(), "start": local.process_start(os.getpid()),
               "installation_id": "owner", "socket": "/owned.sock"}
    (run / "remote.json").write_text("{}")
    (run / "owner.json").write_text(json.dumps({"durable_root": str(tmp_path / "durable")}))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"human_user: {user}\nagent_user: {user}\nagent_group: {user}\n"
                   f"mirror_root: {mirror.parent}\n"
                   "session_relay: {user: operator, command: /opt/sucoder/bin/sucoder}\n")
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    monkeypatch.setattr(local, "_TMP", tmp_path)
    monkeypatch.setattr(local, "project_state_root", lambda _: tmp_path / ".sucoder-project-state" / "this-host")
    monkeypatch.setattr(local, "load_receipt", lambda path: receipt)
    monkeypatch.setattr(replies, "sent_log_path", lambda: tmp_path / "sent.jsonl")
    caller = str(uuid4())
    monkeypatch.setenv("CODEX_THREAD_ID", caller)
    root, sub = str(uuid4()), str(uuid4())
    threads = {root: {"source": "vscode", "cwd": str(mirror), "status": {"type": "idle"}},
               sub: {"source": {"subAgent": {}}, "cwd": str(mirror), "status": {"type": "idle"}}}
    calls = []

    class Server:
        def __init__(self, path, timeout):
            assert path == "/owned.sock"

        def close(self):
            pass

        def call(self, method, params=None):
            calls.append((method, params))
            if method == "remoteControl/status/read":
                return {"installationId": "owner"}
            if method == "thread/loaded/list":
                return {"data": list(threads)}
            if method == "thread/read":
                return {"thread": threads[params["threadId"]]}
            if method == "thread/turns/list":
                return {"data": [{"id": "turn", "status": "inProgress"}]}
            if method in ("turn/start", "turn/steer"):
                return {}
            raise AssertionError(method)

    monkeypatch.setattr(local, "RPC", Server)
    def invoke(*args):
        return CliRunner().invoke(cli.app, ["--config", str(cfg), *args])
    return invoke, root, sub, threads, calls, receipt, run, caller


def test_local_send_before_relay_and_reply_after_shutdown(sessions):
    invoke, root, _, _, calls, receipt, run, caller = sessions
    dry = invoke("message", "Foo", "hello", "--dry-run")
    assert dry.exit_code == 0 and root in dry.output
    assert "turn/start" not in [method for method, _ in calls]
    result = invoke("message", "Foo", "hello")
    assert result.exit_code == 0, (result.output, result.exception)
    method, params = calls[-1]
    assert method == "turn/start" and params["threadId"] == root
    entry = json.loads(replies.sent_log_path().read_text())
    assert params["input"][0]["text"] == entry["frame"]
    assert "local:" + caller in entry["frame"]
    # Write a durable Codex rollout after the owned server has exited.
    receipt["start"] = "0"
    path = (Path(entry["local_codex"]["durable"]) / "codex" / run.parent.name /
            "runs" / run.name / "rollouts" / (root + ".jsonl"))
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps({"type": "response_item", "payload": {
        "type": "message", "role": role, "content": [{"type": kind, "text": text}]}})
        for role, kind, text in [("user", "input_text", entry["frame"]),
                                 ("assistant", "output_text", "REPLY " + entry["id"] + ": received")]) + "\n")
    answer = invoke("peek", "--reply", entry["id"])
    assert answer.exit_code == 0 and "received" in answer.output, answer.output


def test_explicit_thread_ambiguity_and_active_turn(sessions):
    invoke, root, sub, threads, calls, _, run, _ = sessions
    another = str(uuid4())
    threads[another] = threads[root]
    ambiguous = invoke("message", "Foo", "hello")
    assert ambiguous.exit_code == 1 and root in ambiguous.output and another in ambiguous.output
    assert sub not in ambiguous.output
    threads[sub]["status"]["type"] = "active"
    stale = invoke("message", "local:" + sub + "@" + "c" * 32, "hello")
    assert stale.exit_code == 1 and not any(method.startswith("turn/") for method, _ in calls)
    exact = invoke("message", "local:" + sub + "@" + run.name, "hello")
    assert exact.exit_code == 0, exact.output
    method, params = calls[-1]
    assert (method, params["expectedTurnId"], params["threadId"]) == ("turn/steer", "turn", sub)


def test_discover_persistent_project_owner(sessions, tmp_path):
    invoke, thread, _, _, _, _, run, _ = sessions
    stable = tmp_path / ".sucoder-project-state" / "this-host"
    stable.parent.mkdir(mode=0o700)
    run.parents[3].rename(stable)
    result = invoke("message", "Foo", "hello", "--dry-run")
    assert result.exit_code == 0 and thread in result.output


def test_stale_local_owner_and_unavailable_delivery(sessions, monkeypatch):
    invoke, _, _, _, calls, receipt, _, _ = sessions
    receipt["installation_id"] = "wrong"
    assert invoke("message", "Foo", "hello").exit_code == 3
    receipt["start"] = "0"
    assert invoke("message", "local:Foo", "hello").exit_code == 1
    assert all(not method.startswith("turn/") for method, _ in calls)
    receipt["start"] = local.process_start(os.getpid())
    receipt["installation_id"] = "owner"
    def lost(*args):
        raise RemoteError("socket closed after sending")
    monkeypatch.setattr(local, "_deliver", lost)
    result = invoke("message", "Foo", "hello")
    assert result.exit_code == 3 and "socket closed" in result.output
    assert not replies.sent_log_path().exists()


def test_native_local_round_trip(tmp_path, monkeypatch):
    """Exercise discovery, delivery and transcript reply with a real Unix-socket server."""
    import socket
    import subprocess
    import tempfile
    import time
    from tests.codex_app_server import FakeModel, Home, codex_path, model_options

    binary = codex_path()
    if not binary:
        pytest.skip("requires installed Codex")
    user = pwd.getpwuid(os.getuid()).pw_name
    cwd = tmp_path / "mirrors" / "Example"
    cwd.mkdir(parents=True)
    scope = scope_id("local", user, str(cwd))
    root = tmp_path / "sucoder-codex-state-test"
    root.mkdir(mode=0o700)
    run = root / "state/codex" / scope / ("b" * 32)
    home = Home(run, codex_home=run / "home", trusted=[cwd])
    monkeypatch.setattr(local, "_TMP", tmp_path)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    monkeypatch.setattr(replies, "sent_log_path", lambda: tmp_path / "sent.jsonl")
    monkeypatch.setattr(local, "new_message_id", lambda: "a1b2c3d4")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"human_user: {user}\nagent_user: {user}\nmirror_root: {cwd.parent}\n")
    (run / "owner.json").write_text(json.dumps({"durable_root": str(tmp_path / "durable")}))
    with FakeModel("REPLY a1b2c3d4: received on local socket") as model, tempfile.TemporaryDirectory() as sockets:
        path = Path(sockets) / "server.sock"
        server = subprocess.Popen([binary, *model_options(model.port), "app-server", "--listen",
                                   "unix://" + str(path)], env=home.env(), cwd=cwd,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                if path.is_socket() or server.poll() is not None:
                    break
                time.sleep(0.05)
            client = local.RPC(str(path))
            try:
                installation = client.call("remoteControl/status/read")["installationId"]
                (run / "remote.json").write_text(json.dumps({
                    "node": socket.gethostname(), "run": str(run), "pid": server.pid,
                    "start": local.process_start(server.pid), "socket": str(path),
                    "installation_id": installation,
                }))
                thread = client.call("thread/start", {"cwd": str(cwd)})["thread"]["id"]
                runner = CliRunner()
                result = runner.invoke(cli.app, ["--config", str(cfg), "message", "Example",
                                                 "local delivery test", "--wait", "20"])
                assert result.exit_code == 0, (result.output, result.exception)
                assert "local:" + thread in result.output and "received on local socket" in result.output
                peek = runner.invoke(cli.app, ["--config", str(cfg), "peek", "--reply", "a1b2c3d4"])
                assert peek.exit_code == 0 and "received on local socket" in peek.output
            finally:
                client.close()
        finally:
            server.terminate()
            server.wait(timeout=10)


def test_operator_runs_socket_worker_as_agent_with_private_input(monkeypatch):
    from types import SimpleNamespace
    from sucoder.executor import CommandResult

    config = SimpleNamespace(agent_user="agent", human_user="operator", agent_group="agents")
    request = {"action": "send", "line": "peer message", "dry_run": True}
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_name="operator"))
    calls = []

    def run_as_agent(self, args, **kwargs):
        calls.append((self.agent_user, args, json.loads(kwargs["input"])))
        return CommandResult(args, args, "[]\n", "", 0)

    monkeypatch.setattr(local.CommandExecutor, "run_agent", run_as_agent)
    assert local._as_agent(config, True, request) == []
    account, args, payload = calls[0]
    assert account == "agent" and "-I" in args
    assert payload == dict(request, agent="agent") and request["line"] not in " ".join(args)
    with pytest.raises(ValueError, match="agent account"):
        local._as_agent(config, False, request)
    with pytest.raises(ValueError, match="configured agent"):
        local._work(payload)
