"""Seed and check the managed reply route entirely with synthetic evidence."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pwd
import re
import secrets
import socket
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time


def require_empty_private(directory):
    info = directory.lstat()
    if (not directory.is_absolute() or not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or info.st_mode & 0o077 or any(directory.iterdir())):
        raise ValueError("Expected a new private fixture directory")


def seed(state, rollouts, project, caller):
    from sucoder import local_message_broker as broker
    from sucoder.codex_state import scope_id
    from sucoder.messaging import frame, frame_header

    if os.getuid() == 0 or not re.fullmatch(r"Issue160-reply-[0-9a-f]+_agent", project):
        raise ValueError("Run the fixture as its unprivileged worker with a nonce project")
    for directory in (state, rollouts):
        require_empty_private(directory)
    if state == rollouts or caller <= 0:
        raise ValueError("Invalid fixture caller or directories")
    broker.RECEIPTS = state
    worker = pwd.getpwuid(os.getuid())
    scope = scope_id("local", worker.pw_name, str(Path(worker.pw_dir) / "projects" / project))
    keys = set()

    def take_id():
        while (key := secrets.token_hex(4)) in keys:
            pass
        keys.add(key)
        return key

    checks = []
    variants = [
        ("owned_tagged", "replied", 0),
        ("owned_untagged", "no_reply", 4),
        ("foreign", "not_found", 1),
        ("unknown", "not_found", 1),
        ("wrong_thread", "unavailable", 3),
    ]
    for case, answer, code in variants:
        key = take_id()
        expected = {"state": answer}
        if answer == "replied":
            expected["reply"] = "offline fixture matched"
            stdout = f"REPLY {key}: offline fixture matched\n"
        elif answer == "no_reply":
            stdout = f"No tagged reply for {key}.\n"
        else:
            stdout = ""
        stderr = {1: "Local message receipt not found.\n",
                  3: "Local Codex reply lookup unavailable.\n"}.get(code, "")
        checks.append({"case": case, "id": key, "response": expected, "exit": code,
                       "stdout": stdout, "stderr": stderr})
        if case == "unknown":
            continue

        now = datetime.now(timezone.utc)
        event_stamp = now.isoformat()
        header_stamp = now.strftime("%Y-%m-%d %H:%M %Z")
        sender = "offline-fixture"
        body = "Synthetic input for " + case
        thread = "11111111-1111-1111-1111-111111111111"
        run = rollouts / "state" / "codex" / scope / secrets.token_hex(16)
        archive = run / "home" / "archived_sessions"
        directory = rollouts
        # Explicit modes at every level also constrain permissions when a
        # disposable install parent supplies a default ACL instead of umask.
        for part in archive.relative_to(rollouts).parts:
            directory /= part
            directory.mkdir(mode=0o700, exist_ok=True)
        delivered = frame(body, sender, header_stamp, key)
        answer_body = ("REPLY: do not return this bare answer" if case == "owned_untagged"
                       else f"Private preamble\nREPLY {key}: offline fixture matched\nPrivate tail")
        records = [
            {"type": "session_meta", "payload": {
                "id": ("22222222-2222-2222-2222-222222222222" if case == "wrong_thread" else thread)}},
            {"type": "response_item", "payload": {"type": "message", "role": "user",
                "content": [{"type": "input_text", "text": delivered}]}},
            {"type": "response_item", "payload": {"type": "function_call_output",
                "output": f"REPLY {key}: do not return this tool output"}},
            {"type": "response_item", "payload": {"type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": answer_body}]}},
        ]
        output = os.open(archive / ("offline-" + thread + ".jsonl"),
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(output, "w") as stream:
            for record in records:
                stream.write(json.dumps(dict(record, timestamp=event_stamp)) + "\n")
        foreign = os.getuid() if caller != os.getuid() else os.getuid() + 1
        broker._save_receipt(key, {
            "id": key, "frame": delivered, "header": frame_header(sender, header_stamp, key),
            "sent_epoch": now.timestamp(), "recipient": {"mirror": "local:" + project},
            "local_broker_uid": foreign if case == "foreign" else caller,
            "local_codex": {"run": str(run), "thread": thread, "durable": str(rollouts / "unused-replica")},
        })
    checks.append(dict(checks[0], case="owned_tagged_repeat"))
    return {"project": project, "caller_uid": caller, "checks": checks}


def self_check():
    from sucoder import local_message_broker as broker

    with TemporaryDirectory(prefix="issue160-reply-self-") as temp:
        root = Path(temp).resolve()
        state, rollouts = root / "receipts", root / "rollouts"
        for directory in (state, rollouts):
            directory.mkdir(mode=0o700)
        fixture = seed(state, rollouts, "Issue160-reply-" + secrets.token_hex(4) + "_agent", os.getuid())
        for check in fixture["checks"]:
            server, client = socket.socketpair()
            with server, client:
                job = Thread(target=broker.serve_connection, args=(server, os.getuid(), {fixture["project"]}))
                job.start()
                try:
                    if broker._read_frame(client, 3) != {"state": "ready"}:
                        raise ValueError("The synthetic peer was not admitted")
                    broker._write_frame(client, {"operation": "reply", "id": check["id"]})
                    if broker._read_frame(client, 3) != check["response"]:
                        raise ValueError("Unexpected response for " + check["case"])
                finally:
                    client.close()
                    job.join(4)
                if job.is_alive():
                    raise ValueError("The synthetic service did not finish")
        print(json.dumps({"state": "verified", "mode": "socketpair", "cases": len(fixture["checks"])}))


def check_caller(manifest, config):
    fixture = json.loads(manifest.read_text())
    if os.getuid() != fixture["caller_uid"]:
        raise ValueError("Run this check from the designated Coordinator account and profile")
    cli = str(Path(sys.executable).parent / "sucoder")
    results = []
    for check in fixture["checks"]:
        result = subprocess.run(
            [cli, "--config", str(config), "--no-agent-sudo", "peek", "--reply", "local:" + check["id"]],
            capture_output=True, text=True, timeout=35,
        )
        ok = (result.returncode == check["exit"] and result.stdout == check["stdout"]
              and result.stderr == check["stderr"])
        row = {"case": check["case"], "id": check["id"], "exit": result.returncode, "matches": ok}
        if not ok:
            row["stdout"] = result.stdout[:512]
            row["stderr"] = result.stderr[:512]
        results.append(row)
        time.sleep(0.25)  # give the one-connection systemd instance time to exit
    passed = all(row["matches"] for row in results)
    print(json.dumps({"state": "verified" if passed else "failed", "project": fixture["project"],
                      "caller_uid": os.getuid(), "checks": results}, sort_keys=True))
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("seed")
    setup.add_argument("state", type=Path)
    setup.add_argument("rollouts", type=Path)
    setup.add_argument("project")
    setup.add_argument("caller", type=int)
    commands.add_parser("self-check")
    caller = commands.add_parser("check")
    caller.add_argument("manifest", type=Path)
    caller.add_argument("config", type=Path)
    args = parser.parse_args()
    if args.command == "seed":
        os.umask(0o077)
        print(json.dumps(seed(args.state, args.rollouts, args.project, args.caller), sort_keys=True))
        return 0
    if args.command == "self-check":
        os.umask(0o077)
        self_check()
        return 0
    return check_caller(args.manifest, args.config)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(str(exc)) from exc
