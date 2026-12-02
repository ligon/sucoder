"""Live local Claude Code sessions for the local message broker (issue 167).

A SuCoder project launch of Claude Code puts, in the one ``--settings``
value it passes, ``crossSessionInbound: accept`` and a ``SessionStart`` and a
``SessionEnd`` hook that run this module (:func:`settings`).  The hook writes
and retires one private record per live session, under the agent's own
owner-only project state, never in the group-shared attention directory::

    ~/.sucoder-project-state/<host>/state/claude/<scope>/sessions/<pid>.json

The broker, running as the agent, takes a project's target only from those
records (:func:`live_sessions`), writes one line to that session's inbox
socket (:func:`deliver`) and reads the reply from the session's transcript
(:func:`broker_answer`).

No messaging token is ever read, sent or stored.  On Linux the inbox socket
is the agent's own mode 0600 socket in a 0700 directory, and Claude Code
documents its auth line as optional there.

The inbox line, the transcript's peer entries and the status receipts are
internal to Claude Code; the formats here were read from 2.1.334, the
version SuCoder's fixtures pin.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import socket
import stat
import struct
import sys
import time
from urllib.parse import unquote

# Imported here, not on first use: the broker may run them after dropping
# to an account that cannot read SuCoder's source tree.
from . import attention, child_python, reply_probe
from .codex_remote_client import process_start
from .codex_state import project_state_root, scope_id
from .dispatch_protocol import atomic_json

HARNESS = "claude"
INBOUND = "accept"
EVENTS = ("SessionStart", "SessionEnd")
HOOK_TIMEOUT = 10
RECORD_LIMIT = 16 * 1024
HOOK_INPUT_LIMIT = 64 * 1024
MAX_RECORDS = 32
SOCKET_PATH_MAX = 107          # sun_path holds 108 bytes with the terminating NUL
# One broker connection must finish inside the service's RuntimeMaxSec=25s:
#
#   reading the request (broker ADMISSION_TIMEOUT)              3 s
#   Claude resolution: RESOLVE_BUDGET + one CONNECT_TIMEOUT     3 + 1 s
#   delivery: CONNECT_TIMEOUT + CLOSE_TIMEOUT + STATUS_WAIT     1 + 12 + 2 s
#                                                              ------
#                                                               22 s
#
# which leaves 3 s for Codex discovery of the one project scope, the
# receipt's write and fsync, and the answer.  The close is the long pole:
# an idle 2.1.334 closed within 0.33 s, but on vantage at load 17-19 (2
# CPUs) a session closed in 0.6-1.8 s once settled, 3.3-3.7 s soon after
# start and over 5 s one second after its record appeared, while the line
# was delivered.  A close later than CLOSE_TIMEOUT is unknown, with a
# receipt that ``peek --reply`` settles from the transcript.
CONNECT_TIMEOUT = 1.0          # a Unix socket connects at once or is refused
RESOLVE_BUDGET = 3.0           # all liveness checks of one send (checked before each)
CLOSE_TIMEOUT = 12.0           # the session's orderly close after the sender's half-close
STATUS_WAIT = 2.0              # status receipts came within 0.03 s of the read
STATUS_LIMIT = 64 * 1024
PACKAGE_LIMIT = 64 * 1024
STATUS_BIND_ATTEMPTS = 4

_SESSION = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_RECORD = re.compile(r"([1-9][0-9]{0,9})\.json")
_VERSION = re.compile(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,6}")
_SOCKS = re.compile(r"cc-socks(?:-[0-9]{1,10})?")
_START = re.compile(r"[0-9]{1,20}")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

# What a status receipt's ``status`` (with ``status_detail``) means for the
# sender.  ``held`` waits for the receiving user; everything but ``delivered``
# means the session's model never saw the message.
_STATUS = {"held": ("held", None), "delivered": ("accepted", None), "refused": ("refused", "inbound_policy"),
           "denied": ("refused", "declined"), "expired": ("refused", "expired"), "dropped": ("refused", "dropped")}


class NotSent(Exception):
    """Nothing was written: the session ended or its socket is not the record's."""


class Uncertain(Exception):
    """The line may have reached the session; never resend it."""


# ----------------------------------------------------------------- records

def record_dir(home, scope):
    """The private directory of a project scope's live session records."""
    return project_state_root(Path(home)) / "state" / "claude" / scope / "sessions"


def project_records(home, user, project):
    """``record_dir`` for the ``NAME_agent`` project at *project* (the launcher's scope)."""
    return record_dir(home, scope_id("local", user, str(project)))


def hook_command(directory, project):
    """``python -I -m sucoder.claude_sessions hook DIR PROJECT``, importing this SuCoder."""
    argv = child_python.module_argv("sucoder.claude_sessions", "hook", str(directory), str(project))
    argv.insert(1, "-I")
    return shlex.join(argv)


def settings(directory, project):
    """What a SuCoder project launch adds to Claude's one ``--settings`` value."""
    hook = {"type": "command", "command": hook_command(directory, project), "timeout": HOOK_TIMEOUT}
    return {"crossSessionInbound": INBOUND, "hooks": {event: [{"hooks": [hook]}] for event in EVENTS}}


def merge_settings(base, extra):
    """*base* with *extra*: hook groups appended per event, other keys replaced."""
    merged = dict(base)
    for key, value in extra.items():
        if key == "hooks":
            hooks = {event: list(groups) for event, groups in (merged.get("hooks") or {}).items()}
            for event, groups in value.items():
                hooks[event] = hooks.get(event, []) + list(groups)
            merged["hooks"] = hooks
        else:
            merged[key] = value
    return merged


def claude_version(pid):
    """The running Claude Code's version, from its executable's path, or None.

    The native installer runs ``.../claude/versions/X.Y.Z``; the npm package
    runs ``.../@anthropic-ai/claude-code/bin/claude.exe`` beside its
    ``package.json``.  A running process keeps its executable when an
    update replaces the file.  Then ``/proc/PID/exe`` ends in ``(deleted)``:
    a versioned path still names the running version, but the
    ``package.json`` beside a replaced ``claude.exe`` describes the update,
    so the answer is None and the caller keeps the version recorded when
    the session started.
    """
    try:
        exe = os.readlink("/proc/%d/exe" % pid)
    except (OSError, TypeError):
        return None
    deleted = exe.endswith(" (deleted)")
    if deleted:
        exe = exe[:-len(" (deleted)")]
    name = os.path.basename(exe)
    if _VERSION.fullmatch(name):
        return name
    if deleted:
        return None
    data = _package_json(os.path.join(os.path.dirname(os.path.dirname(exe)), "package.json"))
    version = data.get("version") if isinstance(data, dict) else None
    if (isinstance(data, dict) and data.get("name") == "@anthropic-ai/claude-code" and isinstance(version, str)
            and _VERSION.fullmatch(version)):
        return version
    return None


def _package_json(path):
    """A bounded regular file's JSON, never through a link or blocking on a FIFO; else None."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > PACKAGE_LIMIT:
                return None
            raw = handle.read(PACKAGE_LIMIT + 1)
        return json.loads(raw) if len(raw) <= PACKAGE_LIMIT else None
    except (OSError, ValueError, RecursionError):
        return None


def _check_private(info, uid):
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
        raise PermissionError("Claude session records require an owner-only directory chain")


def _private_chain(directory, create):
    """Every directory from ``.sucoder-project-state`` down: the agent's, owner-only, no link.

    Returns an open descriptor of *directory*.  ``FileNotFoundError`` when
    it does not exist and *create* is false.
    """
    directory = Path(directory)
    parts = directory.parts
    try:
        base = parts.index(".sucoder-project-state")
    except ValueError:
        raise ValueError("Claude session records live under .sucoder-project-state")
    if base == 0 or ".." in parts:
        raise ValueError("Invalid Claude session record directory")
    uid = os.geteuid()
    fd = os.open(str(Path(*parts[:base])), os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[base:]:
            if create:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            try:
                child = os.open(part, _DIR_FLAGS, dir_fd=fd)
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise PermissionError("Linked Claude session record directory")
                raise
            os.close(fd)
            fd = child
            _check_private(os.fstat(fd), uid)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _load_record(fd, name):
    """One owner-only, single-link, bounded JSON record, never through a link; else None."""
    try:
        handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except OSError:
        return None
    with os.fdopen(handle, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077
                or info.st_nlink != 1 or info.st_size > RECORD_LIMIT):
            return None
        raw = stream.read(RECORD_LIMIT + 1)
    try:
        value = json.loads(raw) if len(raw) <= RECORD_LIMIT else None
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _socket_problem(path, pid, uid):
    """Why *path* is not this session's own inbox socket in its own private directory, or None."""
    if not isinstance(path, str) or not os.path.isabs(path) or os.path.normpath(path) != path:
        return "socket_path"
    if len(os.fsencode(path)) > SOCKET_PATH_MAX:
        return "socket_path"
    directory, name = os.path.split(path)
    if not re.fullmatch(r"%d(?:-[0-9a-f]{8})?\.sock" % pid, name) or not _SOCKS.fullmatch(os.path.basename(directory)):
        return "socket_place"
    try:
        folder, sock = os.lstat(directory), os.lstat(path)
    except OSError:
        return "socket_missing"
    if not stat.S_ISDIR(folder.st_mode) or folder.st_uid != uid or folder.st_mode & 0o077:
        return "socket_directory"
    if not stat.S_ISSOCK(sock.st_mode) or sock.st_uid != uid:
        return "socket_owner"
    return None


def _transcript_problem(record):
    sid, path, config, cwd = (record.get(k) for k in ("session_id", "transcript_path", "config_dir", "cwd"))
    if not (isinstance(sid, str) and _SESSION.fullmatch(sid) and isinstance(path, str) and isinstance(config, str)
            and isinstance(cwd, str) and os.path.isabs(config) and os.path.isabs(cwd)):
        return "fields"
    if os.path.normpath(config) != config or path != os.path.join(config, "projects", reply_probe.encode_project(cwd),
                                                                  sid + ".jsonl"):
        return "transcript_path"
    return None


def validate(record, pid, project, uid):
    """Why *record* (from ``<pid>.json``) is not a sound record of *project*, or None.

    Liveness is not checked here.
    """
    if record.get("harness") != HARNESS or record.get("pid") != pid or type(pid) is not int:
        return "fields"
    if record.get("project") != project:
        return "project"
    cwd = record.get("cwd")
    if not isinstance(cwd, str) or os.path.realpath(cwd) != os.path.realpath(project):
        return "cwd"
    problem = _transcript_problem(record)
    if problem:
        return problem
    start = record.get("proc_start")
    if not isinstance(start, str) or not _START.fullmatch(start):
        return "fields"
    version = record.get("version")
    if version is not None and not (isinstance(version, str) and _VERSION.fullmatch(version)):
        return "fields"
    return _socket_problem(record.get("socket"), pid, uid)


def peer_credentials(conn):
    """``(pid, uid, gid)`` of the process at the other end of a Unix stream socket."""
    creds = struct.Struct("3i")
    return creds.unpack(conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, creds.size))


def _owner_answers(record, uid):
    """Connect, check that the listener is the record's own live process, and close: nothing is written."""
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        conn.settimeout(CONNECT_TIMEOUT)
        conn.connect(record["socket"])
        pid, peer_uid, _ = peer_credentials(conn)
    except OSError:
        return False
    finally:
        conn.close()
    return pid == record["pid"] and peer_uid == uid and process_start(pid) == record["proc_start"]


def live_sessions(home, user, project, why=None):
    """The live Claude sessions of the ``NAME_agent`` project at *project*.

    Only records in the project's private record directory count, and only
    sound ones (:func:`validate`) whose process is alive with the recorded
    start time and whose socket is answered by that same process for the
    agent's UID.  An unsound record or an unsafe directory is ignored and
    ``why(reason)`` hears about it; a missing directory means no session.
    Records are bounded: more than :data:`MAX_RECORDS` is an error.
    """
    def note(reason, error=None):
        if why is not None:
            why(reason, error)

    uid = os.geteuid()
    project = str(project)
    try:
        fd = _private_chain(project_records(home, user, project), create=False)
    except FileNotFoundError:
        return []
    except (PermissionError, ValueError) as error:
        note("unsafe_record_directory", error)
        return []
    sessions = []
    deadline = time.monotonic() + RESOLVE_BUDGET
    try:
        names = [name for name in os.listdir(fd) if not name.startswith(".")]
        if len(names) > MAX_RECORDS:
            raise OSError("too many Claude session records")
        for name in sorted(names):
            match = _RECORD.fullmatch(name)
            record = _load_record(fd, name) if match else None
            if record is None:
                note("unsound_record")
                continue
            if record.get("retired") is True:
                note("record_retired")  # its SessionEnd ran: ending, or between /clear and the next start
                continue
            problem = validate(record, int(match.group(1)), project, uid)
            if problem:
                note("record_" + problem)
                continue
            if time.monotonic() > deadline:
                raise OSError("Claude session liveness checks exceeded their budget")
            if process_start(record["pid"]) != record["proc_start"] or not _owner_answers(record, uid):
                note("record_not_live")  # ended: a dead or reused PID, or a socket nobody (or another) answers
                continue
            sessions.append({key: record.get(key) for key in (
                "pid", "proc_start", "session_id", "transcript_path", "config_dir", "socket", "cwd", "version")})
    finally:
        os.close(fd)
    return sessions


def project_harnesses(project, user, uid, proc_root="/proc"):
    """Harness commands visibly running as the agent in *project*.

    Launch wrappers (``attention.scan_local_launches``) and, for exec-style
    launches, the agent's processes whose working directory is the project
    and whose executable is a harness command.  Only names are returned:
    this says what runs there, never which session to message.
    """
    real = os.path.realpath(project)
    found = set()
    for cwd, agent, _ in attention.scan_local_launches(agent_user=user, agent_uid=uid, proc_root=proc_root):
        if os.path.realpath(cwd) == real:
            found.add(agent)
    try:
        pids = [pid for pid in os.listdir(proc_root) if pid.isdigit()]
    except OSError:
        return found
    for pid in pids:
        base = os.path.join(proc_root, pid)
        try:
            if os.stat(base).st_uid != uid or os.readlink(os.path.join(base, "cwd")) != real:
                continue
            with open(os.path.join(base, "cmdline"), "rb") as handle:
                argv0 = handle.read(4096).split(b"\0", 1)[0]
        except OSError:
            continue
        name = os.path.basename(argv0.decode("utf-8", "replace"))
        name = name[:-len(".exe")] if name.endswith(".exe") else name
        if name in attention.AGENT_COMMANDS:
            found.add(name)
        elif claude_version(int(pid)) is not None:
            found.add(HARNESS)  # run by its versioned path: .../claude/versions/X.Y.Z
    return found


# ----------------------------------------------------------------- the hook

def _hook_record(event, directory, project):
    pid = int(os.environ.get("CLAUDE_PID", ""))
    if pid <= 1:
        raise ValueError("CLAUDE_PID")
    name = "%d.json" % pid
    sid = event.get("session_id")
    if not isinstance(sid, str) or not _SESSION.fullmatch(sid):
        raise ValueError("session_id")
    kind = event.get("hook_event_name")
    fd = _private_chain(directory, create=kind == "SessionStart")
    try:
        if kind == "SessionEnd":
            current = _load_record(fd, name)
            if current is not None and current.get("session_id") == sid:
                # Retired, not removed: after /clear the process goes on and
                # its next SessionStart rewrites the record; after an exit it
                # is pruned once its PID is gone.  Either way the broker can
                # tell an ending session from one that never had the hooks.
                atomic_json("/proc/self/fd/%d/%s" % (fd, name), dict(current, retired=True))
            return
        if kind != "SessionStart":
            return
        # The socket is exported to hooks; the token beside it is never read.
        sock = os.environ.get("CLAUDE_CODE_MESSAGING_SOCKET")
        transcript, cwd = event.get("transcript_path"), event.get("cwd")
        start = process_start(pid)
        if not sock or start is None or not isinstance(transcript, str) or not isinstance(cwd, str):
            # Messaging is off for this session (or it is not ours): no record.
            try:
                os.unlink(name, dir_fd=fd)
            except FileNotFoundError:
                pass
            return
        record = {"harness": HARNESS, "project": project, "cwd": cwd, "session_id": sid,
                  "transcript_path": transcript, "config_dir": os.path.dirname(os.path.dirname(
                      os.path.dirname(transcript))),
                  "socket": sock, "pid": pid, "proc_start": start, "version": claude_version(pid),
                  "source": event.get("source") if isinstance(event.get("source"), str) else None,
                  "recorded_at": time.time()}
        atomic_json("/proc/self/fd/%d/%s" % (fd, name), record)
        _prune(fd, name)
    finally:
        os.close(fd)


def _prune(fd, keep):
    """Remove the records of sessions whose process is gone: retired at their end, or crashed."""
    for name in os.listdir(fd)[:4 * MAX_RECORDS]:
        match = _RECORD.fullmatch(name)
        if not match or name == keep:
            continue
        record = _load_record(fd, name)
        start = record.get("proc_start") if record else None
        if record is None or process_start(int(match.group(1))) != start:
            try:
                os.unlink(name, dir_fd=fd)
            except OSError:
                pass


def hook_main(argv):
    """``hook DIR PROJECT`` with the hook's JSON on stdin.  Never fails the session."""
    try:
        directory, project = argv
        if not os.path.isabs(directory) or not os.path.isabs(project):
            raise ValueError("absolute paths expected")
        raw = sys.stdin.buffer.read(HOOK_INPUT_LIMIT + 1)
        if len(raw) > HOOK_INPUT_LIMIT:
            raise ValueError("oversized hook input")
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise ValueError("hook input")
        _hook_record(event, directory, project)
    except Exception as error:  # noqa: BLE001 -- a hook must never fail the session
        try:
            print("sucoder claude session hook: %s" % type(error).__name__, file=sys.stderr)
        except (OSError, ValueError):
            pass
    return 0


# ----------------------------------------------------------------- delivery

class _StatusSocket:
    """A reply address for one send's status receipts, beside the session's own socket.

    Claude Code (2.1.334) sends ``peer_message_status`` only to a ``uds:``
    address in the receiving session's own socket directory (or one of its
    default ``cc-socks`` directories), and only to the process it verified
    as the sender.  That directory is the agent's own 0700 directory, which
    the record check required, so no other account can reach or replace
    this socket.  The short random name ``s-<8 hex>.sock`` is never a
    session's ``<pid>.sock`` or ``<pid>-<8 hex>.sock``, and leaves room in a
    long socket directory; the socket is removed when the send ends.
    Without one, ``why`` hears the reason and held or refused cannot be
    told from accepted.
    """

    def __init__(self, session_socket, why=None):
        self.path = None
        self.server = None
        directory = os.path.dirname(session_socket)
        for _ in range(STATUS_BIND_ATTEMPTS):
            path = os.path.join(directory, "s-%s.sock" % secrets.token_hex(4))
            if len(os.fsencode(path)) > SOCKET_PATH_MAX:
                if why is not None:
                    why("status_socket_path_too_long")
                return
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                server.bind(path)
            except OSError as error:
                server.close()
                if error.errno == errno.EADDRINUSE:
                    continue  # never another's socket: try another name
                if why is not None:
                    why("status_socket_bind", error)
                return
            try:
                os.chmod(path, 0o600)
                server.listen(4)
            except OSError as error:
                server.close()
                _unlink(path)
                if why is not None:
                    why("status_socket_bind", error)
                return
            self.path, self.server = path, server
            return
        if why is not None:
            why("status_socket_bind")

    def wait(self, session, deadline):
        """The first status receipt the session sends before *deadline*, or None."""
        while self.server is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self.server.settimeout(remaining)
            try:
                conn, _ = self.server.accept()
            except OSError:
                return None
            with conn:
                status = self._read(conn, session, deadline)
            if status is not None:
                return status
        return None

    @staticmethod
    def _read(conn, session, deadline):
        try:
            pid, uid, _ = peer_credentials(conn)
            if pid != session["pid"] or uid != os.geteuid():
                return None
            data = b""
            while len(data) <= STATUS_LIMIT:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                conn.settimeout(remaining)
                block = conn.recv(8192)
                if not block:
                    break
                data += block
        except OSError:
            return None
        for line in data[:STATUS_LIMIT].split(b"\n"):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if (isinstance(value, dict) and value.get("type") == "control"
                    and value.get("action") == "peer_message_status" and isinstance(value.get("from"), str)
                    and value["from"].startswith("uds:") and unquote(value["from"][4:]) == session["socket"]):
                status = value.get("status")
                if status == "expired" and value.get("status_detail") == "refused":
                    status = "refused"
                if status in _STATUS:
                    return _STATUS[status]
        return None

    def close(self):
        if self.server is not None:
            self.server.close()
            _unlink(self.path)
            self.server = None


def _unlink(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def inbox_line(session, line, reply_to=None):
    """The one JSON line written to the inbox: no auth line, no token, the record's session ID."""
    message = {"type": "user", "session_id": session["session_id"], "message": {"role": "user", "content": line}}
    if reply_to:
        message["from"] = "uds:" + reply_to
    return json.dumps(message, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n"


def deliver(session, line, status_wait=STATUS_WAIT, why=None):
    """Write *line* once to the session's inbox; ``(state, reason)``.

    ``accepted``: written and closed in order, and no status receipt said
    otherwise within *status_wait*.  ``held`` or ``refused`` (with a reason):
    the session's receipt said so.  :class:`NotSent` when nothing was written;
    :class:`Uncertain` for any failure after the first byte.  Never retried.
    ``why(reason, error=None)`` hears why no status socket could be bound.
    """
    status = _StatusSocket(session["socket"], why)
    try:
        data = inbox_line(session, line, status.path)
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(CONNECT_TIMEOUT)
            try:
                conn.connect(session["socket"])
                pid, uid, _ = peer_credentials(conn)
            except OSError as error:
                raise NotSent("the session's inbox is gone") from error
            if pid != session["pid"] or uid != os.geteuid() or process_start(pid) != session["proc_start"]:
                raise NotSent("the inbox is not the recorded session's")
            try:
                conn.sendall(data)
                conn.shutdown(socket.SHUT_WR)
                conn.settimeout(CLOSE_TIMEOUT)
                extra = conn.recv(1)
            except OSError as error:
                raise Uncertain("the session did not close the connection in order") from error
            if extra:
                raise Uncertain("the session answered on the inbox connection")
        finally:
            conn.close()
        answer = status.wait(session, time.monotonic() + status_wait)
        return answer or ("accepted", None)
    finally:
        status.close()


# ----------------------------------------------------------------- replies

def _binding(entry, project):
    binding = entry["local_claude"]
    if not isinstance(binding, dict):
        raise ValueError("Invalid saved Claude session binding")
    cwd = binding.get("cwd")
    if _transcript_problem(binding) or os.path.realpath(cwd) != os.path.realpath(project):
        raise ValueError("Invalid saved Claude session binding")
    pid, start = binding.get("sender_pid"), binding.get("sender_start")
    if type(pid) is not int or pid <= 0 or not isinstance(start, str) or not _START.fullmatch(start):
        raise ValueError("Invalid saved Claude sender identity")
    return binding


def broker_answer(entry, project, why=None):
    """One tagged reply line from the receipt's Claude transcript.

    The transcript is read only under ``<config>/projects``, Claude's own
    owner-only directory (``~/.claude`` itself is group-writable on some
    hosts), with the issue 166 descriptor rules and the issue 165 read
    budget (``local_messages._open_broker_rollout`` and
    ``_broker_rollout_window``).  There is one transcript and no replica,
    so an unsafe one makes the lookup unavailable.  Only the broker's own
    delivery counts: the peer entry Claude Code verified as the broker's
    process, holding exactly the receipt's frame (``expected_peer``).  When
    the transcript is larger than the budget, the window of its newest bytes
    answers only if it holds that delivery entry itself, and the reply is
    searched only after it; otherwise the lookup is unavailable.
    """
    from . import local_messages
    from .messaging import sanitize_reply

    def unavailable(reason, error=None):
        if why is not None:
            why(reason, error)
        return {"state": "unavailable"}

    binding = _binding(entry, project)
    root = Path(binding["config_dir"]) / "projects"
    try:
        with local_messages._open_broker_rollout(root, Path(binding["transcript_path"])) as (stream, size):
            _, data, clipped = local_messages._broker_rollout_window(
                stream, size, local_messages.BROKER_ROLLOUT_BYTES)
    except FileNotFoundError:
        # The session has written no transcript yet: nothing was taken in.
        return {"state": "no_reply"}
    except local_messages.UnsafeRollout as error:
        return unavailable("unsafe_copy:claude", error)
    except (OSError, ValueError, reply_probe.Unreadable) as error:
        return unavailable("rollout_read:claude", error)
    result = reply_probe.read_transcript(data, "claude", entry["id"], entry["header"], entry["sent_epoch"],
                                         expected_frame=entry["frame"],
                                         expected_peer={"pid": binding["sender_pid"], "start": binding["sender_start"]})
    state = result["status"]
    if clipped and state not in ("replied", "seen"):
        # The window does not hold the broker's delivery entry: nothing in it
        # can be placed after that delivery.
        return unavailable("clipped_window:claude")
    if state == "replied":
        text = sanitize_reply(result["reply"], max_lines=1)
        return {"state": "replied", "reply": text} if text else {"state": "no_reply"}
    if state in ("seen", "queued", "absent"):
        return {"state": "no_reply"}
    if state == "unrecognized" and result.get("why") == "no entry stamped after the send":
        return {"state": "no_reply"}  # nothing since the send: held, refused or not yet taken in
    # A shape the pinned reader does not know, after or around the delivery.
    return unavailable("transcript_shape:%s" % ("frame" if result.get("why") else "after_delivery"))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["hook"]:
        return hook_main(argv[1:])
    print("usage: python -I -m sucoder.claude_sessions hook DIR PROJECT", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
