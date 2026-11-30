"""Send-only, socket-activated route to an allowlisted local Codex project."""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import pwd
import socket
import stat
import struct
import time

import typer

from . import local_messages, replies
from .codex_remote_client import RemoteError
from .codex_state import scope_id
from .dispatch_protocol import atomic_json
from .messaging import frame, frame_header, new_message_id

ENDPOINT = "/run/sucoder-local-message.sock"
RECEIPTS = Path("/var/lib/sucoder-local-message")
MAX_TEXT = 8192
MAX_FRAME = 65536
ADMISSION_TIMEOUT = 3
REPLY_TIMEOUT = 30


def _project_name(name):
    return isinstance(name, str) and len(name) <= 128 and name.endswith("_agent") and bool(
        local_messages._NAME.fullmatch(name))


def _peer_uid(conn):
    if conn.family != socket.AF_UNIX or conn.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM:
        raise ValueError("Expected a local stream socket")
    creds = struct.Struct("3i")
    return creds.unpack(conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, creds.size))[1]


def _read_frame(conn, timeout):
    deadline = time.monotonic() + timeout
    raw = bytearray()
    while len(raw) <= MAX_FRAME:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Local message frame timed out")
        conn.settimeout(remaining)
        block = conn.recv(min(8192, MAX_FRAME + 1 - len(raw)))
        if not block:
            break
        raw.extend(block)
        if b"\n" in block:
            if len(raw) <= MAX_FRAME and raw.endswith(b"\n") and raw.count(b"\n") == 1:
                value = json.loads(raw.decode("utf-8"))
                if isinstance(value, dict):
                    return value
            break
    raise ValueError("Expected one bounded JSON object")


def _write_frame(conn, value):
    conn.settimeout(ADMISSION_TIMEOUT)
    conn.sendall(json.dumps(value, separators=(",", ":")).encode("ascii") + b"\n")


def _valid_text(text):
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        return len(text.encode("utf-8")) <= MAX_TEXT
    except UnicodeEncodeError:
        return False


def _receipt_id():
    # ~/.sucoder can be group-writable. Put broker evidence in the service's
    # separate private state directory, not in the direct sender's log.
    state = RECEIPTS.lstat()
    if not stat.S_ISDIR(state.st_mode) or state.st_uid != os.getuid() or state.st_mode & 0o077:
        raise PermissionError("Broker receipts require private service state")
    for _ in range(8):
        msg_id = new_message_id()
        if not (RECEIPTS / (msg_id + ".json")).exists():
            return msg_id
    raise OSError("Could not allocate a message ID")


def _save_receipt(msg_id, entry):
    atomic_json(RECEIPTS / (msg_id + ".json"), entry)
    fd = os.open(RECEIPTS, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _send(caller_uid, projects, request):
    if set(request) != {"project", "text", "dry_run"} or type(request["dry_run"]) is not bool:
        return {"state": "invalid"}
    name = request["project"]
    if not _project_name(name) or not _valid_text(request["text"]):
        return {"state": "invalid"}
    if name not in projects:
        return {"state": "refused"}

    # Only look in the approved managed project, never the mirror of the same
    # name, arbitrary loaded thread UUIDs, or a cluster/tmux fallback.
    agent = pwd.getpwuid(os.getuid())
    project = str(Path(agent.pw_dir) / "projects" / name)
    scopes = {scope_id("local", agent.pw_name, project): project}
    try:
        candidates = local_messages._candidates(scopes, None, None)
    except (OSError, ValueError, KeyError, RemoteError):
        return {"state": "unavailable"}
    if len(candidates) != 1:
        return {"state": "ambiguous" if candidates else "absent"}
    if request["dry_run"]:
        return {"state": "would_send"}

    try:
        msg_id = _receipt_id()
    except OSError:
        return {"state": "unavailable"}
    caller = pwd.getpwuid(caller_uid).pw_name
    who = caller + "@" + socket.gethostname()
    when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M %Z").strip()
    stamp = time.time()
    line = frame(request["text"], who, when, msg_id)
    try:
        local_messages._deliver(candidates[0], line)
    except (OSError, ValueError, KeyError, RemoteError):
        # The app server might have accepted the call before the reply was lost.
        return {"state": "unknown", "id": msg_id}
    try:
        # Same receipt fields and reply correlation as direct local messages.
        # The UID is not a client field. A future reply endpoint can look up
        # only this caller's broker receipts without disclosing the transcript.
        _save_receipt(msg_id, {
            "id": msg_id, "sent_epoch": stamp, "sent_at": replies.utc_iso(stamp),
            "frame": line, "header": frame_header(who, when, msg_id),
            "recipient": {"mirror": "local:" + name}, "account": caller,
            "local_broker_uid": caller_uid, "local_codex": candidates[0],
        })
    except OSError:
        return {"state": "accepted_unrecorded", "id": msg_id}
    return {"state": "accepted", "id": msg_id}


def serve_connection(conn, caller_uid, projects):
    """Serve one accepted connection. Admission happens before reading text."""
    try:
        if _peer_uid(conn) != caller_uid:
            _write_frame(conn, {"state": "denied"})
            return
        _write_frame(conn, {"state": "ready"})
        try:
            response = _send(caller_uid, projects, _read_frame(conn, ADMISSION_TIMEOUT))
        except (ValueError, RecursionError):
            response = {"state": "invalid"}
        _write_frame(conn, response)
    except OSError:
        # The caller may have disconnected. Never retry a send here.
        pass


def send_delegated(project, text, wait, dry_run):
    if wait != 0:
        raise typer.BadParameter("Delegated local delivery does not yet support --wait.")
    if not _project_name(project) or not _valid_text(text):
        raise typer.BadParameter("Delegated delivery needs local:NAME_agent and a nonempty message of at most 8192 bytes.")
    sent_request = False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(ADMISSION_TIMEOUT)
            conn.connect(ENDPOINT)
            # PID 1 owns the listening socket. Do not send message text to a
            # user-owned listener, even if the endpoint path was replaced.
            if _peer_uid(conn) != 0:
                raise PermissionError("the local message listener is not operator-owned")
            greeting = _read_frame(conn, ADMISSION_TIMEOUT)
            if greeting.get("state") != "ready":
                raise PermissionError("caller UID is not allowed by the local message broker")
            sent_request = True
            _write_frame(conn, {"project": project, "text": text, "dry_run": dry_run})
            response = _read_frame(conn, REPLY_TIMEOUT)
    except (OSError, ValueError, RecursionError) as exc:
        if sent_request and not dry_run:
            detail = "delivery could not be confirmed; do not resend automatically"
        elif isinstance(exc, (FileNotFoundError, ConnectionRefusedError)):
            detail = "operator has not enabled the local message broker (see SuCoder README)"
        else:
            detail = str(exc)
        typer.echo("Local Codex messaging unavailable: " + detail, err=True)
        raise typer.Exit(3) from exc

    state, msg_id = response.get("state"), response.get("id")
    if state == "would_send" and dry_run:
        typer.echo("would send to local:" + project)
        return True
    if isinstance(msg_id, str) and replies.valid_message_id(msg_id) and not dry_run:
        if state in ("accepted", "accepted_unrecorded"):
            typer.echo("sent " + msg_id + " to local:" + project)
            if state == "accepted_unrecorded":
                typer.echo("Codex accepted the message but the broker could not save its receipt.", err=True)
            return True
        if state == "unknown":
            typer.echo("Local Codex delivery unknown for " + msg_id + "; do not resend automatically.", err=True)
            raise typer.Exit(3)
    if state in ("absent", "ambiguous"):
        typer.echo(("No loaded" if state == "absent" else "Multiple loaded")
                   + " local Codex conversations for " + project, err=True)
        raise typer.Exit(1)
    if state == "refused":
        typer.echo("Local Codex messaging refused: project is not allowlisted.", err=True)
    elif state in ("invalid", "unavailable") or dry_run:
        typer.echo("Local Codex messaging unavailable: broker could not resolve the project.", err=True)
    else:
        typer.echo("Local Codex delivery could not be confirmed; do not resend automatically.", err=True)
    raise typer.Exit(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caller-uid", type=int, required=True)
    parser.add_argument("--project", action="append", required=True)
    args = parser.parse_args()
    uid = os.getuid()
    if uid == 0 or uid != os.geteuid() or args.caller_uid <= 0 or args.caller_uid == uid:
        parser.error("run as the non-root agent, with a distinct non-root caller UID")
    if not all(_project_name(project) for project in args.project):
        parser.error("allowlist entries must be NAME_agent project names")
    try:
        pwd.getpwuid(args.caller_uid)
    except KeyError:
        parser.error("caller UID is not a local account")
    with socket.socket(fileno=os.dup(0)) as conn:
        serve_connection(conn, args.caller_uid, frozenset(args.project))


if __name__ == "__main__":
    main()
