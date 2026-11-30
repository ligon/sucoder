"""Disposable, provider-free Codex recipient for the issue 160 host check."""

import argparse
import json
import os
from pathlib import Path
import pwd
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time


def emit(kind, **fields):
    print(json.dumps({"state": kind, **fields}, sort_keys=True), flush=True)


def self_send(broker, project, text):
    results = []
    for dry_run in (True, False):
        server, client = socket.socketpair()
        with server, client:
            job = Thread(target=broker.serve_connection, args=(server, os.getuid(), {project}))
            job.start()
            try:
                if broker._read_frame(client, 3) != {"state": "ready"}:
                    raise RuntimeError("Offline self-check was not admitted")
                broker._write_frame(client, {"project": project, "text": text, "dry_run": dry_run})
                results.append(broker._read_frame(client, 10))
            finally:
                client.close()
                job.join(12)
                if job.is_alive():
                    raise RuntimeError("Offline self-check connection did not finish")
    if results[0] != {"state": "would_send"} or results[1].get("state") != "accepted":
        raise RuntimeError("Offline self-check did not complete dry-run and send: " + repr(results))
    return results[1]["id"]


def run(source, timeout, self_check):
    if os.getuid() == 0 or {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("Run as the non-root fixture worker inside a loopback-only network namespace")
    sys.path.insert(0, str(source))
    from sucoder import local_message_broker as broker
    from sucoder.codex_remote_client import RPC, process_start
    from sucoder.codex_state import scope_id
    from tests.codex_app_server import FakeModel, Home, codex_path, model_options

    binary = codex_path()
    if not binary:
        raise RuntimeError("An installed Codex app-server executable is required")
    worker = pwd.getpwuid(os.getuid())
    caller = worker if self_check else pwd.getpwnam("coordinator")
    if not self_check and (worker.pw_name != "coder" or worker.pw_uid == caller.pw_uid):
        raise RuntimeError("The vantage fixture must run as coder with a distinct Coordinator account")
    projects = Path(worker.pw_dir) / "projects"
    with (TemporaryDirectory(prefix="Issue160-", suffix="_agent", dir=projects) as project_tmp,
          TemporaryDirectory(prefix="sucoder-codex-state-issue160-", dir="/tmp") as runtime_tmp,
          FakeModel("Offline acceptance fixture received the message.") as fake):
        project = Path(project_tmp).resolve()
        name = project.name
        message = f"Issue 160 offline delivery check {name}"
        (project / "project.yaml").write_text("version: 1\nrepos: {}\n")
        runtime = Path(runtime_tmp).resolve()
        scope = scope_id("local", worker.pw_name, str(project))
        run_dir = runtime / "state" / "codex" / scope / ("a" * 32)
        home = Home(run_dir, codex_home=run_dir / "home", trusted=[project])
        (run_dir / "owner.json").write_text(json.dumps({"durable_root": str(runtime / "durable")}))
        endpoint = runtime / "codex.sock"
        server = subprocess.Popen([binary, *model_options(fake.port), "app-server", "--listen", "unix://" + str(endpoint)],
                                  env=home.env(), cwd=project, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            while not endpoint.is_socket():
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("The disposable Codex server never opened its socket")
                time.sleep(0.05)
            client = RPC(str(endpoint))
            try:
                installation = client.call("remoteControl/status/read")["installationId"]
                thread = client.call("thread/start", {"cwd": str(project)})["thread"]["id"]
                pending = run_dir / "fixture-receipt"
                pending.write_text(json.dumps({"node": socket.gethostname(), "run": str(run_dir),
                                               "pid": server.pid, "start": process_start(server.pid),
                                               "socket": str(endpoint), "installation_id": installation}))
                pending.replace(run_dir / "remote.json")
                if fake.count() != 0:
                    raise RuntimeError("The fixture observed an unexpected request before delivery")
                if self_check:
                    broker.RECEIPTS = runtime / "broker-receipts"
                    broker.RECEIPTS.mkdir(mode=0o700)
                    cli_id = self_send(broker, name, message)
                else:
                    cli_id = None
                    emit("ready", project=name, message=message, worker_uid=worker.pw_uid,
                         expected_caller_uid=caller.pw_uid, lifetime_seconds=timeout)
                batches = fake.wait_for_requests(0, timeout=timeout)
                if len(batches) != 1:
                    raise RuntimeError(f"Expected one loopback request, observed {len(batches)}")
                pattern = (r"\[message ([0-9a-f]{8}) from " + re.escape(caller.pw_name) +
                           r"@[^\]\r\n]+ via sucoder, [^\]\r\n]+\] " + re.escape(message))
                frames = [(match[1], text) for text in fake.user_texts(batches[0])
                          if (match := re.fullmatch(pattern, text))]
                if len(frames) != 1 or (cli_id and frames[0][0] != cli_id):
                    raise RuntimeError("The loaded fixture did not receive the expected single message")
                msg_id, delivered = frames[0]
                receipt_file = broker.RECEIPTS / (msg_id + ".json")
                deadline = time.monotonic() + 5
                while not receipt_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.05)
                receipt = json.loads(receipt_file.read_text())
                if (receipt["id"] != msg_id or receipt["frame"] != delivered
                        or receipt["local_broker_uid"] != caller.pw_uid
                        or receipt["recipient"]["mirror"] != "local:" + name
                        or receipt["local_codex"]["thread"] != thread):
                    raise RuntimeError("The broker receipt did not match the delivered message and target")
                if fake.count() != 1:
                    raise RuntimeError("More than one loopback request reached the fixture")
                emit("verified", mode="same-UID self-check" if self_check else "host fixture",
                     project=name, message_id=msg_id, caller_uid=caller.pw_uid,
                     worker_uid=worker.pw_uid, loopback_requests=1)
            finally:
                client.close()
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned SuCoder checkout with its test helpers")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--self-check", action="store_true")
    options = parser.parse_args()
    if not 1 <= options.timeout <= 900:
        parser.error("Choose a timeout between 1 and 900 seconds")
    run(options.source.resolve(), options.timeout, options.self_check)
