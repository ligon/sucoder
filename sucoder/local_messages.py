"""Route named local messages through a SuCoder-owned Codex app server."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import datetime
import errno
import json
import logging
import os
from pathlib import Path
import pwd
import re
import socket
import stat
import sys
import time

import typer

from . import child_python, replies, reply_probe
from .codex_remote_client import RPC, RemoteError, load_receipt, process_start
from .codex_state import RUN_ID, project_state_root, scope_id
from .executor import CommandExecutor, CommandError
from .messaging import frame, frame_header, new_message_id, sanitize_reply

_THREAD = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_TMP = Path("/tmp")  # codex_state_runner's --temporary-local-root
BROKER_ROLLOUT_BYTES = 8 * 1024 * 1024
BROKER_ROLLOUT_FILES = 8
BROKER_ROLLOUT_METADATA_BYTES = 64 * 1024


@contextmanager
def _server(run, timeout=5):
    receipt = load_receipt(str(run))
    if process_start(receipt["pid"]) != receipt["start"]:
        yield None
        return
    rpc = RPC(receipt["socket"], timeout=timeout)
    try:
        status = rpc.call("remoteControl/status/read")
        if status.get("installationId") != receipt["installation_id"]:
            raise RemoteError("Codex installation identity changed during local discovery")
        yield rpc
    finally:
        rpc.close()


def _threads(rpc):
    cursor = None
    while True:
        page = rpc.call("thread/loaded/list", {"cursor": cursor, "limit": 100})
        yield from page["data"]
        cursor = page.get("nextCursor")
        if not cursor:
            return


def _owned_roots(uid):
    project_root = project_state_root(Path(pwd.getpwuid(uid).pw_dir))
    for root in (*_TMP.glob("sucoder-codex-state-*"), project_root):
        try:
            st = root.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(st.st_mode) and st.st_uid == uid and not st.st_mode & 0o077:
            yield root


def _candidates(scopes, thread_id, run_id):
    candidates = []
    patterns = ["state/codex/" + scope + "/*/remote.json" for scope in scopes or ["*"]]
    for root in _owned_roots(os.getuid()):
        for receipt in (p for pattern in patterns for p in root.glob(pattern)):
            if run_id and receipt.parent.name != run_id:
                continue
            with _server(receipt.parent) as rpc:
                if rpc is None:
                    continue
                for tid in _threads(rpc):
                    if not _THREAD.fullmatch(tid) or (thread_id and thread_id != tid):
                        continue
                    thread = rpc.call("thread/read", {"threadId": tid, "includeTurns": False})["thread"]
                    if not thread_id:
                        if isinstance(thread["source"], dict) and "subAgent" in thread["source"]:
                            continue
                        if Path(thread["cwd"]).resolve() != Path(scopes[receipt.parents[1].name]).resolve():
                            continue
                    owner = json.loads((receipt.parent / "owner.json").read_text())
                    candidates.append({"run": str(receipt.parent), "thread": tid, "cwd": thread["cwd"],
                                       "durable": owner["durable_root"]})
    return candidates


def _deliver(candidate, line):
    tid = candidate["thread"]
    with _server(Path(candidate["run"])) as rpc:
        if rpc is None or tid not in _threads(rpc):
            raise RemoteError("selected conversation is no longer loaded")
        thread = rpc.call("thread/read", {"threadId": tid, "includeTurns": False})["thread"]
        if thread["cwd"] != candidate["cwd"]:
            raise RemoteError("selected conversation changed directory; retry discovery")
        params = {"threadId": tid, "input": [{"type": "text", "text": line, "text_elements": []}]}
        state = thread["status"]["type"]
        if state == "idle":
            rpc.call("turn/start", params)
        elif state == "active":
            turns = rpc.call("thread/turns/list", {"threadId": tid, "limit": 1, "itemsView": "notLoaded"})
            if not turns["data"] or turns["data"][0]["status"] != "inProgress":
                raise RemoteError("recipient changed turns; retry delivery")
            rpc.call("turn/steer", dict(params, expectedTurnId=turns["data"][0]["id"]))
        else:
            raise RemoteError("recipient cannot accept a message in state " + state)


def _rollout_paths(recipient, tid):
    run = Path(recipient["run"])
    home = run / "home"
    for path in home.joinpath("sessions").glob("*/*/*/*-" + tid + ".jsonl"):
        yield run, path
    for path in home.joinpath("archived_sessions").glob("*-" + tid + ".jsonl"):
        yield run, path
    # A run's durable replica survives retirement of its temporary directory.
    durable = Path(recipient["durable"])
    replica = durable / "codex" / run.parent.name / "runs" / run.name / "rollouts" / (tid + ".jsonl")
    if replica.is_file():
        yield durable, replica


def _answer(entry):
    recipient = entry["local_codex"]
    tid = recipient["thread"]
    if not _THREAD.fullmatch(tid):
        raise ValueError("Invalid saved local thread id")
    stamp, msg_id = entry["sent_epoch"], entry["id"]
    mailbox = reply_probe.read_mailbox([str(Path.home() / ".sucoder/mail"),
                                       str(Path(recipient["cwd"]) / ".sucoder/mail")], msg_id, stamp)
    if mailbox is not None:
        return {"status": "replied", "reply": mailbox}
    answers = []
    for _, path in _rollout_paths(recipient, tid):
        try:
            answer = reply_probe.read_transcript(reply_probe.read_file(path), "codex", msg_id,
                                                 entry["header"], stamp)
        except FileNotFoundError:  # archived between enumeration and open
            continue
        if answer["status"] == "replied":
            return answer
        answers.append(answer)
    for status in ("seen", "queued"):
        for answer in answers:
            if answer["status"] == status:
                return answer
    return reply_probe.strongest(answers) if answers else {"status": "unreadable"}


class UnsafeRollout(reply_probe.Unreadable):
    """A rollout copy another account could have written: never read, skipped."""


@contextmanager
def _open_broker_rollout(root, path):
    """Pin components and keep the owned rollout open through the bounded read.

    Every component is opened without following links, and every one from
    the trusted root down must belong to the agent. Below an agent-owned
    directory that grants no group or other access at all (mode & 0o077 == 0,
    which with POSIX ACLs also means a zero mask), no other account can reach
    anything, so from there down group and other write bits are not refused:
    Codex creates its date directories and rollouts with the launch's umask.
    Above such a directory they are. A file accepted only because of that seal
    must have one link: making another needs a path to it, which the seal
    denies, but a link made before sealing would be an unsealed second path.

    The seal speaks only for the present: it trusts what was written before
    it. The run, home and sessions directories must never have been
    loosened; the runner creates them owner-only, and a tree loosened once
    and tightened again by a later launch would be read as if it never was.
    """
    if root.anchor != "/" or root == Path("/") or ".." in path.parts or not path.is_relative_to(root):
        raise ValueError("Invalid saved rollout path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    sealed = False
    directory = os.open("/", flags)
    try:
        for depth, component in enumerate(path.parts[1:-1], start=1):
            try:
                child = os.open(component, flags, dir_fd=directory)
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise UnsafeRollout("Linked rollout directory")
                raise
            os.close(directory)
            directory = child
            if depth >= len(root.parts) - 1:
                info = os.fstat(directory)
                if info.st_uid != os.getuid() or (not sealed and info.st_mode & 0o022):
                    raise UnsafeRollout("Unsafe rollout directory")
                sealed = sealed or not info.st_mode & 0o077
        try:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise UnsafeRollout("Linked rollout")
            raise
    finally:
        os.close(directory)
    with os.fdopen(fd, "rb", buffering=0) as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or (info.st_mode & 0o022 and (not sealed or info.st_nlink != 1))):
            raise UnsafeRollout("Unsafe rollout file")
        yield stream, info.st_size


def _broker_rollout_window(stream, size, limit):
    """Read only the captured extent, counting both metadata and tail against the limit."""
    if size <= limit:
        data = stream.read(size)
        if len(data) != size:
            raise reply_probe.Unreadable("Rollout shortened during lookup")
        return data, data, False

    head_size = min(BROKER_ROLLOUT_METADATA_BYTES, limit)
    tail_size = limit - head_size
    if tail_size <= 0:
        raise reply_probe.Unreadable("No rollout tail fits the read budget")
    head = stream.read(head_size)
    stream.seek(size - tail_size)
    tail = stream.read(tail_size)
    if len(head) != head_size or len(tail) != tail_size:
        raise reply_probe.Unreadable("Rollout shortened during lookup")
    # Never interpret a fragment of the JSON line crossing the seek boundary.
    return head, tail.partition(b"\n")[2], True


def broker_answer(entry, why=None):
    """One tagged reply from the recorded thread, never mailbox or pane data.

    ``why(reason, error=None)``, when given, hears a fixed-vocabulary reason
    for each unavailable answer, and ``skip:<copy>`` for a skipped unsafe
    replica, for the operator's log; the answer itself stays as opaque as
    before.

    An unsafe copy under the run's own root, live or archived, fails the
    lookup: the runner's replicator copies those bytes into the durable
    replica by path, so a line another account could plant there would reach
    the caller through a safe-looking replica. Only an unsafe replica, outside
    the run root, is skipped while the run's own copies answer, and it takes
    no share of the read budget.
    """
    def unavailable(reason, error=None):
        if why is not None:
            why(reason, error)
        return {"state": "unavailable"}

    recipient = entry["local_codex"]
    tid, run = recipient["thread"], Path(recipient["run"])
    if not _THREAD.fullmatch(tid) or not RUN_ID.fullmatch(run.name):
        raise ValueError("Invalid saved run/thread identity")
    remaining = BROKER_ROLLOUT_BYTES
    answers = set()
    checked = False
    statuses = []
    with ExitStack() as stack:
        rollouts = []
        for count, (root, path) in enumerate(_rollout_paths(recipient, tid), start=1):
            kind = "replica" if root != run else "archived" if "archived_sessions" in path.parts else "sessions"
            if count > BROKER_ROLLOUT_FILES:
                return unavailable("too_many_copies")
            try:
                stream, size = stack.enter_context(_open_broker_rollout(root, path))
            except FileNotFoundError:  # the live rollout can move to the archive
                continue
            except UnsafeRollout as error:
                if kind != "replica":
                    # Its bytes may also be in the replica: no copy can be trusted.
                    return unavailable("unsafe_copy:" + kind, error)
                if why is not None:
                    why("skip:" + kind, error)
                continue
            except (OSError, ValueError, reply_probe.Unreadable) as error:
                return unavailable("rollout_read:" + kind, error)
            rollouts.append((size, kind, stream))

        # Whole files still fit whenever they fit jointly. Large replicas
        # divide what's left rather than letting the first use all the budget.
        rollouts.sort(key=lambda item: item[0])
        for index, (size, kind, stream) in enumerate(rollouts):
            allowance = min(size, remaining // (len(rollouts) - index))
            try:
                head, data, clipped = _broker_rollout_window(stream, size, allowance)
            except (OSError, reply_probe.Unreadable) as error:
                return unavailable("rollout_read:" + kind, error)
            remaining -= allowance
            newline = head.find(b"\n")
            if newline <= 0:
                return unavailable("empty_first_line:" + kind)
            meta = json.loads(head[:newline])
            payload = meta.get("payload") if isinstance(meta, dict) else None
            if not isinstance(payload, dict) or meta.get("type") != "session_meta" or payload.get("id") != tid:
                return unavailable("session_meta:" + kind)
            if clipped:
                # If we cannot see where the send window begins, the suffix
                # cannot disambiguate this delivery from a later repetition.
                boundary = data.find(b"\n")
                if boundary <= 0:
                    return unavailable("clipped_window:" + kind)
                stamp = reply_probe.entry_time(json.loads(data[:boundary]))
                if stamp is None or stamp >= entry["sent_epoch"] - reply_probe.DEFAULT_SKEW:
                    return unavailable("clipped_window:" + kind)
            result = reply_probe.read_transcript(data, "codex", entry["id"], entry["header"],
                                                 entry["sent_epoch"], expected_frame=entry["frame"])
            state = result["status"]
            statuses.append(kind + "=" + str(state))
            if clipped and state not in ("replied", "seen"):
                return unavailable("clipped_window:" + kind)
            if state == "replied":
                text = sanitize_reply(result["reply"], max_lines=1)
                if text:
                    answers.add(text)
            checked |= state in ("replied", "seen", "queued", "absent")
    if len(answers) > 1:
        return unavailable("conflicting_replies")
    if answers:
        return {"state": "replied", "reply": answers.pop()}
    if checked:
        return {"state": "no_reply"}
    return unavailable("no_copy_checked(%s)" % (",".join(statuses) or "none"))


def _work(req):
    if pwd.getpwuid(os.geteuid()).pw_name != req["agent"]:
        raise ValueError("Local Codex lookup must run as the configured agent")
    if req["action"] == "peek":
        return _answer(req["entry"])
    matches = _candidates(req["scopes"], req["thread"], req["run_id"])
    if len(matches) == 1 and not req["dry_run"]:
        _deliver(matches[0], req["line"])
    return matches


def _as_agent(config, sudo, request):
    request = dict(request, agent=config.agent_user)
    if pwd.getpwuid(os.geteuid()).pw_name == config.agent_user:
        return _work(request)
    if not sudo:
        raise ValueError("Local Codex messaging needs the configured agent account")
    executor = CommandExecutor(config.human_user, config.agent_user, config.agent_group,
                               logging.getLogger("sucoder.message"))
    argv = child_python.module_argv("sucoder.local_messages")
    argv.insert(1, "-I")
    result = executor.run_agent(argv, input=json.dumps(request), timeout=30, check=False)
    if result.returncode:
        raise RemoteError(result.stderr.strip() or "local helper failed")
    return json.loads(result.stdout)


def _request(config, sudo, request):
    try:
        return _as_agent(config, sudo, request)
    except (OSError, ValueError, KeyError, RemoteError, CommandError, reply_probe.Unreadable) as exc:
        typer.echo("Local Codex messaging unavailable: " + replies.clean_field(str(exc)), err=True)
        raise typer.Exit(3) from exc


def _poll(config, sudo, entry, wait):
    deadline = time.monotonic() + wait
    while True:
        result = _request(config, sudo, {"action": "peek", "entry": entry})
        status = result["status"]
        if status == "replied":
            typer.echo("REPLY " + entry["id"] + ": " + sanitize_reply(result["reply"]))
            return
        if result.get("turn_ended") or time.monotonic() >= deadline:
            typer.echo(status + " " + entry["id"])
            raise typer.Exit(replies.STATUS_EXIT.get(status) or 3)
        time.sleep(min(1, max(0, deadline - time.monotonic())))


def peek_local(config, sudo, msg_id, mirror):
    if not replies.valid_message_id(msg_id):
        return False
    entries = [e for e in replies.lookup_sent(msg_id) if e.get("local_codex") and
               (not mirror or mirror in (e["recipient"]["mirror"], _address(e["local_codex"]),
                                         "local:" + e["local_codex"]["thread"]))]
    if not entries:
        return False
    if len(entries) != 1:
        raise typer.BadParameter("Ambiguous local message id")
    _poll(config, sudo, entries[0], 0)
    return True


def _address(candidate):
    return "local:" + candidate["thread"] + "@" + Path(candidate["run"]).name


def send_local(config, sudo, recipient, text, sender, wait, dry_run):
    explicit = recipient.startswith("local:")
    caller = pwd.getpwuid(os.geteuid()).pw_name
    if explicit and caller != config.agent_user and not (sudo and caller == config.human_user):
        from .local_message_broker import send_delegated
        return send_delegated(recipient[6:], text, wait, dry_run)
    name = recipient[6:] if explicit else recipient
    name, sep, run_id = name.partition("@") if explicit else (name, "", "")
    tid = name if explicit and _THREAD.fullmatch(name) else None
    if sep and not (tid and re.fullmatch("[0-9a-f]{32}", run_id)):
        raise typer.BadParameter("Expected local:THREAD-UUID@RUN-ID")
    if not _NAME.fullmatch(name):
        if explicit:
            raise typer.BadParameter("Expected local:NAME or local:THREAD-UUID")
        return False
    # An operator on a cluster-only installation should not need a local
    # account switch to establish that no managed Codex runs exist here.
    try:
        agent = pwd.getpwnam(config.agent_user)
    except KeyError:
        if explicit:
            raise typer.BadParameter("The configured local agent account does not exist")
        return False
    if not explicit and not any(_owned_roots(agent.pw_uid)):
        return False
    scopes = {}
    if not tid:
        settings = config.mirrors.get(name)
        mirror = config.mirror_root / (settings.mirror_dirname if settings else name)
        paths = [mirror]
        if name.endswith("_agent"):
            paths.append(Path(agent.pw_dir) / "projects" / name)
        scopes = {scope_id("local", config.agent_user, str(p)): str(p) for p in paths}
    msg_id = new_message_id()
    when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M %Z").strip()
    who = sender or (pwd.getpwuid(os.getuid()).pw_name + "@" + socket.gethostname())
    origin = os.environ.get("CODEX_THREAD_ID", "")
    if _THREAD.fullmatch(origin):
        origin_run = Path(os.environ.get("SUCODER_CODEX_STATE_RUN", "")).name
        route = origin + ("@" + origin_run if re.fullmatch("[0-9a-f]{32}", origin_run) else "")
        who += " (reply to local:" + route + ")"
    line = frame(text, who, when, msg_id)
    stamp = time.time()
    matches = _request(config, sudo, {"action": "send", "scopes": scopes, "thread": tid, "run_id": run_id,
                                     "dry_run": dry_run, "line": line})
    if not matches:
        if explicit:
            typer.echo("No loaded local Codex conversation for " + name, err=True)
            raise typer.Exit(1)
        return False
    if len(matches) != 1:
        typer.echo("Multiple local conversations; select an exact address:", err=True)
        for candidate in matches:
            typer.echo("  " + replies.clean_field(_address(candidate)), err=True)
        raise typer.Exit(1)
    candidate = matches[0]
    address = replies.clean_field(_address(candidate))
    if dry_run:
        typer.echo("would send to " + address + " in " + replies.clean_field(candidate["cwd"]))
        typer.echo("  line: " + sanitize_reply(line))
        return True
    entry = {"id": msg_id, "sent_epoch": stamp, "sent_at": replies.utc_iso(stamp),
             "frame": line, "header": frame_header(who, when, msg_id),
             "recipient": {"mirror": recipient}, "account": pwd.getpwuid(os.getuid()).pw_name,
             "local_codex": candidate}
    typer.echo("sent " + msg_id + " to " + address)
    try:
        replies.append_sent(entry)
    except OSError as exc:
        typer.echo("Could not save the delivery receipt: " + replies.clean_field(str(exc)), err=True)
    if wait > 0:
        _poll(config, sudo, entry, wait)
    return True


if __name__ == "__main__":
    try:
        print(json.dumps(_work(json.load(sys.stdin))))
    except (OSError, ValueError, KeyError, RemoteError, reply_probe.Unreadable) as error:
        sys.exit(replies.clean_field(str(error)))
