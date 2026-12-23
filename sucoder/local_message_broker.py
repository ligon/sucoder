"""Socket-activated send and caller-owned replies for local Codex and Claude Code projects."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime
import importlib
import json
import os
from pathlib import Path
import pwd
import re
import socket
import stat
import sys
import time

import typer

from . import claude_sessions, local_messages, replies, reply_probe
from .codex_remote_client import RemoteError, process_start
from .codex_state import scope_id
from .dispatch_protocol import atomic_json
from .messaging import frame, frame_header, new_message_id, sanitize_reply
from .project_bindings import parse_manifest

ENDPOINT = "/run/sucoder-local-message.sock"
RECEIPTS = Path("/var/lib/sucoder-local-message")
MAX_TEXT = 8192
MAX_FRAME = 65536
MAX_PROJECT_YAML = 256 * 1024
ADMISSION_TIMEOUT = 3
REPLY_TIMEOUT = 30
CODEX = None  # --codex: the operator's Codex binary for resume's login check


def _project_name(name):
    return isinstance(name, str) and len(name) <= 128 and name.endswith("_agent") and bool(
        local_messages._NAME.fullmatch(name))


def _peer_uid(conn):
    if conn.family != socket.AF_UNIX or conn.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM:
        raise ValueError("Expected a local stream socket")
    return claude_sessions.peer_credentials(conn)[1]


class _Closed(ValueError):
    """The peer closed the connection before sending anything."""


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
            if not raw:
                raise _Closed("the peer closed the connection before answering")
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
        # Never reuse an ID that still has a resume receipt (issue 166).
        if not any(path.exists() for path in (RECEIPTS / (msg_id + ".json"),
                                              RECEIPTS / "resume" / "receipts" / (msg_id + ".json"))):
            return msg_id
    raise OSError("Could not allocate a message ID")


def _save_private(directory, filename, entry):
    atomic_json(directory / filename, entry)
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save_receipt(msg_id, entry):
    _save_private(RECEIPTS, msg_id + ".json", entry)


def _messaging_enabled(project):
    """Check one direct child, pinning each directory without following links."""
    if project.anchor != "/" or ".." in project.parts:
        return False
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open("/", flags)
    try:
        for part in project.parts[1:]:
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        if os.fstat(directory).st_uid != os.getuid():
            return False
        fd = os.open("project.yaml", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd, "rb") as manifest:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_PROJECT_YAML:
            return False
        data = manifest.read(MAX_PROJECT_YAML + 1)
    return len(data) <= MAX_PROJECT_YAML and parse_manifest(data).get("messaging", True)


def _admitted_scope(name, projects, projects_root):
    """Select the operator's path once for discovery or receipt lookup."""
    if not _project_name(name):
        return None
    explicit = name in projects
    if not explicit and projects_root is None:
        return None
    # Explicit names keep the launcher's home directory, even with a different
    # projects root. Never fall back to a second directory of the same name.
    scope = _project_scope(name) if explicit else _project_scope(name, projects_root)
    try:
        return scope if _messaging_enabled(Path(scope[1])) else None
    except FileNotFoundError:
        # Legacy --project entries did not require a manifest.
        return scope if explicit else None
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        return None


def _send(caller_uid, projects, request, projects_root=None):
    if set(request) != {"project", "text", "dry_run"} or type(request["dry_run"]) is not bool:
        return {"state": "invalid"}
    name = request["project"]
    if not _project_name(name) or not _valid_text(request["text"]):
        return {"state": "invalid"}
    admitted = _admitted_scope(name, projects, projects_root)
    if admitted is None:
        return {"state": "refused"}

    # Only look in the approved managed project, never the mirror of the same
    # name, arbitrary loaded thread UUIDs, or a cluster/tmux fallback.
    agent = pwd.getpwuid(os.getuid())
    scope, project = admitted
    scopes = {scope: project}
    try:
        candidates = local_messages._candidates(scopes, None, None)
    except (OSError, ValueError, KeyError, RemoteError):
        return {"state": "unavailable"}
    # A Claude session counts only through its private record (issue 167).
    # Records that cannot be read count as none: a Codex send goes ahead as
    # it did before Claude sessions were reachable.
    ignored = []

    def ignore(reason, error=None):
        ignored.append(reason)
        _log_outcome("send", "ignored claude record", reason, error, name)

    try:
        sessions = claude_sessions.live_sessions(agent.pw_dir, agent.pw_name, project, why=ignore)
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        ignored.append("claude_records_unreadable")
        _log_outcome("send", "ignored claude records", "claude_records_unreadable", error, name)
        sessions = []
    if len(candidates) + len(sessions) != 1:
        if candidates or sessions:
            # Count at refusal. A later direct dry run sees only Codex, and
            # a restart may already have changed the loaded conversations.
            runs = len({candidate["run"] for candidate in candidates})
            _log_outcome("send", "ambiguous",
                         f"codex={len(candidates)} claude={len(sessions)} codex_runs={runs}", project=name)
            return {"state": "ambiguous"}
        return _absent(agent, project, name, bool(ignored))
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
    if sessions:
        return _send_claude(sessions[0], msg_id, line, stamp, who, when, caller, caller_uid, name)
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


# Harnesses the broker names when a project runs one it cannot message
# (a subset of attention.AGENT_COMMANDS), with the client's display names.
HARNESS_NAMES = {"agy": "Antigravity (agy)", "gemini": "Gemini CLI (gemini)", "aider": "Aider (aider)",
                 "opencode": "OpenCode (opencode)", "goose": "Goose (goose)", "kimi": "Kimi (kimi)"}


def _absent(agent, project, name, had_records=False):
    """No target: say why when the project visibly runs something else.

    A live Claude launch with no session record at all was started without
    SuCoder's session hooks (an operator ``--settings`` replaces them).  One
    whose records were all ignored (unsafe, not live, retired by /clear,
    unreadable) has no usable record, which says nothing about its hooks.
    A live launch of another harness is one the broker cannot message.
    """
    try:
        harnesses = claude_sessions.project_harnesses(project, agent.pw_name, os.getuid())
    except Exception as error:  # noqa: BLE001 -- only a diagnostic: never more than plain absent
        _log_outcome("send", "absent", "harness_scan_failed", error, name)
        return {"state": "absent"}
    if "claude" in harnesses:
        reason = "no_usable_record" if had_records else "missing_session_hooks"
        _log_outcome("send", "absent", reason, project=name)
        return {"state": "absent", "reason": reason}
    other = sorted(harnesses & set(HARNESS_NAMES))
    if other:
        _log_outcome("send", "unavailable", "unsupported_harness:" + other[0], project=name)
        return {"state": "unavailable", "reason": "unsupported_harness", "harness": other[0]}
    return {"state": "absent"}


def _send_claude(session, msg_id, line, stamp, who, when, caller, caller_uid, name):
    """One line to the recorded session's inbox socket, and its receipt (issue 167)."""
    version = claude_sessions.claude_version(session["pid"]) or session.get("version")
    label = "claude " + (version or "version unknown")
    try:
        state, reason = claude_sessions.deliver(
            session, line, why=lambda why, error=None: _log_outcome("send", "no status socket", why, error, name))
    except claude_sessions.NotSent as error:
        _log_outcome("send", "absent", "session_ended (%s)" % label, error, name)
        return {"state": "absent"}
    except (OSError, ValueError, claude_sessions.Uncertain) as error:
        # The line may have reached the session: never resent.  Its receipt
        # lets peek --reply settle it from the transcript, where only the
        # peer entry of this process can be the delivery.
        _log_outcome("send", "unknown", label, error, name)
        state, reason = "unknown", None
    response = {"state": state, "id": msg_id}
    if reason:
        response["reason"] = reason
    binding = {key: session[key] for key in ("pid", "proc_start", "session_id", "transcript_path", "config_dir",
                                             "socket", "cwd")}
    binding.update(version=version, sender_pid=os.getpid(), sender_start=process_start(os.getpid()),
                   status=state, status_reason=reason)
    try:
        _save_receipt(msg_id, {
            "id": msg_id, "sent_epoch": stamp, "sent_at": replies.utc_iso(stamp),
            "frame": line, "header": frame_header(who, when, msg_id),
            "recipient": {"mirror": "local:" + name}, "account": caller,
            "local_broker_uid": caller_uid, "local_claude": binding,
        })
    except OSError as error:
        _log_outcome("send", state + " unrecorded", label, error, name)
        if state == "accepted":
            response["state"] = "accepted_unrecorded"
        return response
    if state == "unknown":
        response["recorded"] = True  # the client points to peek --reply
    else:
        _log_outcome("send", state, label + (", " + reason if reason else ""), project=name)
    return response


def _load_private(directory, filename, limit=MAX_FRAME, strict=False):
    """One JSON object from a private agent-owned directory, never following a link.

    Raises OSError only when the directory itself is missing or shared. With
    ``strict`` a missing file is still None, but anything else that is not a
    sound record raises instead of looking absent.
    """
    directory = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        root = os.fstat(directory)
        if root.st_uid != os.getuid() or root.st_mode & 0o077:
            raise PermissionError("Broker receipts require private service state")
        try:
            fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or info.st_mode & 0o077 or info.st_nlink != 1 or info.st_size > limit):
                    if strict:
                        raise PermissionError("unsafe or oversized private record")
                    return None
                raw = stream.read(limit + 1)
            if len(raw) <= limit:
                entry = json.loads(raw)
                if isinstance(entry, dict):
                    return entry
            if strict:
                raise ValueError("unreadable private record")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, RecursionError):
            # An absent or untrustworthy file cannot prove ownership. Expose
            # neither its existence nor any OS/JSON diagnostics to the caller.
            if strict:
                raise
        return None
    finally:
        os.close(directory)


def _load_reply_receipt(msg_id):
    """The ID was validated by the caller. Read a private record, not a name supplied as a path."""
    return _load_private(RECEIPTS, msg_id + ".json")


def _project_scope(name, projects_root=None):
    """The managed Codex scope and path of an allowlisted NAME_agent project."""
    agent = pwd.getpwuid(os.getuid())
    root = Path(agent.pw_dir) / "projects" if projects_root is None else projects_root
    project = str(root / name)
    return scope_id("local", agent.pw_name, project), project


_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def _unavailable(route, reason, error=None, project=None):
    """Log why a route answered unavailable, for the operator's journal."""
    _log_outcome(route, "unavailable", reason, error, project)


def _log_outcome(route, outcome, reason, error=None, project=None):
    """Log a route's unavailable or refused answer, for the operator's journal.

    The caller's answer stays as opaque as before. The line names the route,
    the outcome, a fixed-vocabulary reason, the project and the exception's
    class and message, never a frame, reply text or conversation UUID.
    """
    line = "sucoder-local-message: %s %s (%s)" % (route, outcome, reason)
    if project:
        line += " for local:" + project
    if error is not None:
        message = _UUID.sub("<thread>", str(error))
        line += ": %s: %s" % (type(error).__name__, "".join(c if c.isprintable() else " " for c in message)[:300])
    try:
        print(line, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def _owned_receipt(caller_uid, projects, msg_id, projects_root=None):
    """Return the caller's own receipt and its currently admitted name, scope and path.

    Otherwise ``(None, response)``. A foreign, unknown, unsafe or revoked ID
    gets the same hidden response. Check ownership before reading project policy.
    """
    try:
        entry = _load_reply_receipt(msg_id)
    except OSError as error:
        _unavailable("receipt", "receipt_store", error)
        return None, {"state": "unavailable"}
    hidden = {"state": "not_found"}
    if (entry is None or entry.get("id") != msg_id or type(entry.get("local_broker_uid")) is not int
            or entry["local_broker_uid"] != caller_uid):
        return None, hidden
    recipient = entry.get("recipient")
    name = recipient.get("mirror") if isinstance(recipient, dict) else None
    if not isinstance(name, str) or not name.startswith("local:"):
        return None, hidden
    admitted = _admitted_scope(name[6:], projects, projects_root)
    if admitted is None:
        return None, hidden
    return entry, (name[6:], *admitted)


def _reply(caller_uid, projects, request, projects_root=None):
    msg_id = request.get("id")
    if set(request) != {"operation", "id"} or not isinstance(msg_id, str) or not replies.valid_message_id(msg_id):
        return {"state": "invalid"}
    entry, target = _owned_receipt(caller_uid, projects, msg_id, projects_root)
    if entry is None:
        return target
    name, scope, project = target
    header, line, stamp = entry.get("header"), entry.get("frame"), entry.get("sent_epoch")
    if (not isinstance(header, str) or not header.startswith("[message " + msg_id + " ")
            or not isinstance(line, str) or not line.startswith(header + " ")
            or type(stamp) not in (float, int) or not 0 < stamp < float("inf")):
        _unavailable("reply", "receipt_fields", project=name)
        return {"state": "unavailable"}
    def why(reason, error=None):
        if reason.startswith("skip:"):
            _log_outcome("reply", "skipped unsafe copy", reason[len("skip:"):], error, name)
        else:
            _unavailable("reply", reason, error, name)

    try:
        if "local_claude" in entry:
            return claude_sessions.broker_answer(entry, project, why=why)
        if Path(entry["local_codex"]["run"]).parent.name != scope:
            _unavailable("reply", "scope", project=name)
            return {"state": "unavailable"}
        return local_messages.broker_answer(entry, why=why)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError, reply_probe.Unreadable) as error:
        _unavailable("reply", "lookup", error, name)
        return {"state": "unavailable"}


def _resume(caller_uid, projects, request, projects_root=None):
    """Bring back the receipt's own conversation; the caller names nothing else."""
    msg_id = request.get("id")
    if (set(request) - {"retry"} != {"operation", "id", "dry_run"} or type(request["dry_run"]) is not bool
            or type(request.get("retry", False)) is not bool
            or not isinstance(msg_id, str) or not replies.valid_message_id(msg_id)):
        return {"state": "invalid"}
    entry, target = _owned_receipt(caller_uid, projects, msg_id, projects_root)
    if entry is None:
        return target
    name, scope, project = target
    # The resume user unit only knows the launcher's home projects directory.
    if (scope, project) != _project_scope(name):
        return {"state": "not_found"}
    if "local_claude" in entry:
        # Resume brings back Codex conversations only; a Claude session is never started.
        _unavailable("resume", "claude_session", project=name)
        return {"state": "unavailable", "id": msg_id, "project": name, "receipt": None, "reason": "claude_session"}
    from . import local_resume
    return local_resume.resume(entry, name, request["dry_run"], request.get("retry", False))


_OPERATIONS = {"reply": _reply, "resume": _resume}


def serve_connection(conn, caller_uid, projects, projects_root=None):
    """Serve one accepted connection. Admission happens before reading text."""
    try:
        uid = _peer_uid(conn)
        if uid != caller_uid:
            _write_frame(conn, {"state": "denied"})
            return
        _write_frame(conn, {"state": "ready"})
        try:
            request = _read_frame(conn, ADMISSION_TIMEOUT)
            name = request.get("operation")
            operation = _OPERATIONS.get(name, _send) if isinstance(name, str) else _send
            response = operation(uid, projects, request, projects_root)
        except (ValueError, RecursionError):
            response = {"state": "invalid"}
        _write_frame(conn, response)
    except OSError:
        # The caller may have disconnected. Never retry a send here.
        pass


CONNECT_ATTEMPTS = 6
CONNECT_BACKOFF = 0.1


def _greeted():
    """A connection the operator-owned broker has admitted, with nothing sent yet.

    The socket unit accepts one connection at a time, so one made just after
    another (a send, then its reply lookup) can be closed before its greeting
    while the earlier instance exits. Such a connection, or a refused one,
    is retried a few times with a short backoff: nothing has been written.
    """
    delay = CONNECT_BACKOFF
    for attempt in range(CONNECT_ATTEMPTS):
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(ADMISSION_TIMEOUT)
            conn.connect(ENDPOINT)
            # PID 1 owns the listening socket. Send nothing to a user-owned peer.
            if _peer_uid(conn) != 0:
                raise PermissionError("the local message listener is not operator-owned")
            greeting = _read_frame(conn, ADMISSION_TIMEOUT)
            if greeting.get("state") != "ready":
                raise _Denied("caller UID is not allowed by the local message broker")
            return conn
        except (_Closed, ConnectionRefusedError, ConnectionResetError, BlockingIOError):
            conn.close()
            if attempt + 1 == CONNECT_ATTEMPTS:
                raise
        except BaseException:
            conn.close()
            raise
        time.sleep(delay)
        delay *= 2


@contextmanager
def _broker_channel():
    with _greeted() as conn:
        yield conn


class _Denied(PermissionError):
    """The operator-owned broker refused this caller UID."""


def peek_delegated_reply(msg_id):
    if not replies.valid_message_id(msg_id):
        raise typer.BadParameter("Expected --reply local:ID with an eight-digit hex ID.")
    try:
        with _broker_channel() as conn:
            _write_frame(conn, {"operation": "reply", "id": msg_id})
            response = _read_frame(conn, REPLY_TIMEOUT)
    except (OSError, ValueError, RecursionError) as exc:
        typer.echo("Local reply lookup unavailable.", err=True)
        raise typer.Exit(3) from exc
    state = response.get("state")
    if state == "replied" and isinstance(response.get("reply"), str):
        text = sanitize_reply(response["reply"], max_lines=1)
        if text:
            typer.echo("REPLY " + msg_id + ": " + text)
            return
    if state == "no_reply":
        typer.echo("No tagged reply for " + msg_id + ".")
        raise typer.Exit(replies.EXIT_NO_ANSWER)
    if state == "not_found":
        typer.echo("Local message receipt not found.", err=True)
        raise typer.Exit(1)
    typer.echo("Local reply lookup unavailable.", err=True)
    raise typer.Exit(3)


# Resume exit codes: 0 only when the receipt's conversation is verified loaded;
# 1 not found or busy (like peek --reply local: and replies.EXIT_AMBIGUOUS);
# 4 something is pending, so replay the same ID (like replies.EXIT_NO_ANSWER),
# including a successful dry run and any answer that cannot prove nothing was
# placed; 3 everything else: denied, unavailable, a recorded start that is not
# running (failed, stopped: only --retry starts it again), and each refusal
# made before anything was placed. Invalid CLI arguments exit 2 before any
# request.
RESUME_EXIT = {"live": 0, "not_found": 1, "busy": 1, "starting": 4, "launch_unknown": 4,
               "would_load": 4, "would_start": 4}
RESUME_STATES = frozenset([*RESUME_EXIT, "denied", "invalid", "unavailable", "failed", "stopped", "not_logged_in",
                           "missing", "uncertain", "pending_work", "no_user_manager"])
_REASON = re.compile(r"[a-z_]{1,32}")
_REQUESTED_AT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]{8,15}Z")
_UNIT = re.compile(r"sucoder-resume@[A-Za-z0-9][A-Za-z0-9_.-]{0,127}_agent\.[0-9a-f]{16}\.service")
_RESUME_TEXT = {
    "live": "live: the conversation of {id} is loaded in local:{project}",
    "starting": "starting local:{project} for {id}; repeat `sucoder resume local:{id}` until it is live",
    "launch_unknown": "The resume start for {id} could not be confirmed; repeat `sucoder resume local:{id}` "
                      "to check, without --retry. Do not create a new receipt.",
    "would_load": "would load the conversation of {id} into the running local:{project} server",
    "would_start": "would start local:{project} and load the conversation of {id}",
    "not_found": "Local message receipt not found.",
    "busy": "Local Codex resume refused: local:{project} has a different conversation loaded or starting.",
    "not_logged_in": "Local Codex resume refused: the private Codex home of local:{project} is not signed in. "
                     "The operator must open the project once in a terminal (sucoder project NAME) and "
                     "complete the Codex sign-in.",
    "missing": "Local Codex resume refused: the conversation of {id} is missing from local:{project} ({reason}).",
    "uncertain": "Local Codex resume refused: the {reason} recorded for {id} is not local:{project}'s own "
                 "reusable run.",
    "pending_work": "Local Codex resume refused: local:{project} holds pending work ({reason}) that loading would "
                    "run. The operator must pause the goal or clear the queue in Codex first.",
    "no_user_manager": "Local Codex resume unavailable: the agent account has no systemd user manager. "
                       "The operator must enable linger for it (loginctl enable-linger AGENT).",
    "failed": "Local Codex resume failed: the resume unit for local:{project} failed ({reason}). Ask the "
              "operator to inspect it ({unit}); `sucoder resume --retry local:{id}` starts it again.",
    "stopped": "Local Codex resume stopped: the resume unit started for {id} has ended and the conversation is "
               "not live. `sucoder resume --retry local:{id}` starts it again.",
    "denied": "Local Codex resume unavailable: caller UID is not allowed by the local message broker.",
}
_UNAVAILABLE_TEXT = {
    "broker_disabled": "the operator has not enabled the local message broker (see SuCoder README)",
    "listener": "the local message listener is not operator-owned",
    "unit_template": "the operator has not installed the sucoder-resume@ user unit (see SuCoder README)",
    "login_check": "the project's Codex sign-in could not be checked",
    "claude_session": "the receipt names a Claude Code session; resume brings back Codex conversations only",
}


def _resume_view(msg_id, response, placed=False):
    """Only these validated fields leave the client; never a conversation UUID.

    ``placed``: a real request was sent, so an answer the client does not
    recognize cannot prove that nothing was placed.
    """
    state = response.get("state")
    known = isinstance(state, str) and state in RESUME_STATES
    project, reason, receipt = response.get("project"), response.get("reason"), response.get("receipt")
    view = {"state": state if known else "launch_unknown" if placed else "unavailable", "id": msg_id,
            "project": project if _project_name(project) else None, "receipt": None}
    if isinstance(receipt, dict):
        at, unit = receipt.get("requested_at"), receipt.get("unit")
        if isinstance(at, str) and _REQUESTED_AT.fullmatch(at) and isinstance(unit, str) and _UNIT.fullmatch(unit):
            view["receipt"] = {"requested_at": at, "unit": unit}
    attempt = response.get("attempt")
    if isinstance(attempt, dict):
        count, started = attempt.get("count"), attempt.get("started_at")
        if (type(count) is int and 0 < count < 10000 and isinstance(started, str)
                and _REQUESTED_AT.fullmatch(started)):
            view["attempt"] = {"count": count, "started_at": started}
    if not known:
        reason = "response"
    if isinstance(reason, str) and _REASON.fullmatch(reason):
        view["reason"] = reason
    return view


def resume_delegated(msg_id, dry_run, as_json=False, retry=False):
    """Ask the broker to bring back the conversation a delegated receipt names."""
    if not replies.valid_message_id(msg_id):
        raise typer.BadParameter("Expected local:ID with an eight-digit hex receipt ID.")
    sent_request = False
    try:
        with _broker_channel() as conn:
            sent_request = True
            _write_frame(conn, {"operation": "resume", "id": msg_id, "dry_run": dry_run, "retry": retry})
            response = _read_frame(conn, REPLY_TIMEOUT)
    except _Denied:
        response = {"state": "denied"}
    except (OSError, ValueError, RecursionError) as exc:
        if sent_request and not dry_run:
            # The request may have reached the broker and started the unit.
            # Only a replay of the same ID can tell; never a new receipt.
            response = {"state": "launch_unknown", "reason": "reply_lost"}
        elif isinstance(exc, (FileNotFoundError, ConnectionRefusedError)):
            response = {"state": "unavailable", "reason": "broker_disabled"}
        elif isinstance(exc, PermissionError):
            response = {"state": "unavailable", "reason": "listener"}
        else:
            response = {"state": "unavailable", "reason": "broker"}
    view = _resume_view(msg_id, response, placed=sent_request and not dry_run)
    state = view["state"]
    code = RESUME_EXIT.get(state, 3)
    if as_json:
        typer.echo(json.dumps(view, sort_keys=True))
    else:
        unit = (view["receipt"] or {}).get("unit", "sucoder-resume@ user unit")
        fields = dict(id=msg_id, project=view["project"] or "?", reason=view.get("reason", "record"), unit=unit)
        if state in _RESUME_TEXT:
            text = _RESUME_TEXT[state].format(**fields)
        else:
            detail = _UNAVAILABLE_TEXT.get(view.get("reason"), view.get("reason") or "")
            text = "Local Codex resume unavailable" + (": " + detail if detail else ".")
        typer.echo(text, err=state == "launch_unknown" or code not in (0, 4))
    if code:
        raise typer.Exit(code)


_REFUSAL_TEXT = {
    "inbound_policy": "its crossSessionInbound setting refuses messages from other sessions",
    "declined": "its user declined the held message",
    "expired": "the held message expired without approval",
    "dropped": "the session dropped the message",
}


def send_delegated(project, text, wait, dry_run):
    """Ask the broker to deliver one message; exit 0 sent, 1 no single session, 3 not sent or unknown, 4 held.

    Exit codes: 0 ``accepted`` (and a dry run's ``would_send``); 1 ``absent``
    or ``ambiguous``; 2 invalid arguments; 3 refused, unavailable, unknown
    (never resend automatically); 4 ``held`` by the receiving Claude session
    for its user's approval (do not resend: it is delivered if approved).
    """
    if wait != 0:
        raise typer.BadParameter("Delegated local delivery does not yet support --wait.")
    if not _project_name(project) or not _valid_text(text):
        raise typer.BadParameter("Delegated delivery needs local:NAME_agent and a nonempty message of at most 8192 bytes.")
    sent_request = False
    try:
        with _broker_channel() as conn:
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
        typer.echo("Local messaging unavailable: " + detail, err=True)
        raise typer.Exit(3) from exc

    state, msg_id, reason = response.get("state"), response.get("id"), response.get("reason")
    if state == "would_send" and dry_run:
        typer.echo("would send to local:" + project)
        return True
    if isinstance(msg_id, str) and replies.valid_message_id(msg_id) and not dry_run:
        if state in ("accepted", "accepted_unrecorded"):
            typer.echo("sent " + msg_id + " to local:" + project)
            if state == "accepted_unrecorded":
                typer.echo("The session accepted the message but the broker could not save its receipt.", err=True)
            return True
        if state == "held":
            typer.echo("held " + msg_id + " in local:" + project + ": the Claude session holds it for its user's "
                       "approval; do not resend.")
            raise typer.Exit(4)
        if state == "refused":
            detail = _REFUSAL_TEXT.get(reason, "it refused the message")
            typer.echo("Not delivered: the Claude session of local:" + project + " did not take " + msg_id
                       + " (" + detail + "). Do not resend automatically.", err=True)
            raise typer.Exit(3)
        if state == "unknown":
            hint = (" `sucoder peek --reply local:" + msg_id + "` shows a reply if it arrived."
                    if response.get("recorded") is True else "")
            typer.echo("Local delivery unknown for " + msg_id + "; do not resend automatically." + hint, err=True)
            raise typer.Exit(3)
    if state == "absent":
        if reason == "no_usable_record":
            typer.echo("No usable session record for local:" + project + ": its Claude Code session is starting, "
                       "clearing or ending, or its record was ignored (the broker's journal says why).", err=True)
        elif reason == "missing_session_hooks":
            typer.echo("No reachable local session for local:" + project + ": its Claude Code session runs without "
                       "SuCoder's session hooks (an operator --settings replaces them). Relaunch it with "
                       "`sucoder project` and no --settings.", err=True)
        else:
            typer.echo("No live local session for local:" + project + " (a loaded Codex conversation or a Claude "
                       "Code session started by `sucoder project`).", err=True)
        raise typer.Exit(1)
    if state == "ambiguous":
        typer.echo("Multiple live local sessions for local:" + project + "; nothing was sent.", err=True)
        raise typer.Exit(1)
    if state == "refused":
        typer.echo("Local messaging refused: project is not allowlisted.", err=True)
    elif state == "unavailable" and reason == "unsupported_harness" and response.get("harness") in HARNESS_NAMES:
        typer.echo("Local messaging unavailable: local:" + project + " runs " + HARNESS_NAMES[response["harness"]]
                   + ", which the local message broker cannot message (only Codex and Claude Code).", err=True)
    elif state in ("invalid", "unavailable") or dry_run:
        typer.echo("Local messaging unavailable: broker could not resolve the project.", err=True)
    else:
        typer.echo("Local delivery could not be confirmed; do not resend automatically.", err=True)
    raise typer.Exit(3)


def main():
    global CODEX
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caller-uid", type=int, required=True)
    parser.add_argument("--project", action="append", default=[], help="explicit NAME_agent under ~/projects (repeatable)")
    parser.add_argument("--projects-root", type=Path, help="admit agent-owned NAME_agent projects directly under this directory")
    parser.add_argument("--codex", help="absolute Codex binary for resume's login check (default: codex on PATH)")
    args = parser.parse_args()
    uid = os.getuid()
    if uid == 0 or uid != os.geteuid() or args.caller_uid <= 0 or args.caller_uid == uid:
        parser.error("run as the non-root agent, with a distinct non-root caller UID")
    if not args.project and args.projects_root is None:
        parser.error("specify --projects-root or at least one --project")
    if args.projects_root is not None and (args.projects_root.anchor != "/" or ".." in args.projects_root.parts):
        parser.error("--projects-root must be an absolute path without '..'")
    if not all(_project_name(project) for project in args.project):
        parser.error("allowlist entries must be NAME_agent project names")
    try:
        pwd.getpwuid(args.caller_uid)
    except KeyError:
        parser.error("caller UID is not a local account")
    if args.codex is not None and not os.path.isabs(args.codex):
        parser.error("--codex must be an absolute path")
    CODEX = args.codex
    # Under `python -m` this module runs as __main__, while the resume route
    # imports sucoder.local_message_broker as a second copy: set it there too,
    # or the login check would silently use whatever codex is on PATH.
    importlib.import_module("sucoder.local_message_broker").CODEX = args.codex
    with socket.socket(fileno=os.dup(0)) as conn:
        serve_connection(conn, args.caller_uid, frozenset(args.project), args.projects_root)


if __name__ == "__main__":
    main()
