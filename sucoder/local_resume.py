"""Resume a receipted local Codex project conversation for a delegated caller.

Issue 166. Two halves share this module, and neither sends a message, starts a
turn or opens a fresh conversation.

The broker half (:func:`resume`) runs inside the per-connection
``sucoder-local-message@`` service after the caller's receipt passed the reply
route's ownership checks. It resolves the receipt's own project, run and
conversation. A conversation already loaded is reported live. An idle owned
server of that run gets the conversation loaded over its socket. With no live
server it checks the launch preconditions and hands the start to the
operator's fixed ``sucoder-resume@`` user unit of the agent account, because
the broker service is confined to AF_UNIX, limited to 25 seconds and killed
with its control group.

Both paths load only a run the launcher owns and would reuse in place (the
runner's own ``reusable_run`` and ``check_reusable`` rules), and never a
conversation whose stores hold pending work, which loading would run
(``pending_work``, the rule ``gate_unattended`` applies to renewals).

The unit half (``python -I -m sucoder.local_resume run INSTANCE``) relaunches
the project through ``project_cli.resume_relaunch``: the ordinary launch,
forced headless, unattended and to reuse exactly the recorded run. It waits
for the owned server, loads the conversation and lives as long as the launch,
forwarding SIGTERM and waiting for the runner's orderly shutdown.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import pwd
import re
import shutil
import signal
import stat
import subprocess
import sys
import time

from . import child_python, codex_remote_client, codex_state_runner as runner
from . import local_message_broker as broker, local_messages, replies
from .codex_remote_client import RemoteError
from .codex_state import RUN_ID

UNIT_PREFIX = "sucoder-resume@"
LINGER = Path("/var/lib/systemd/linger")
USER_RUNTIME = Path("/run/user")
LIST_TIMEOUT = 5
LOAD_TIMEOUT = 15
LOGIN_TIMEOUT = 8
SYSTEMCTL_TIMEOUT = 5
OWNER_BYTES = 1024 * 1024
READY_TIMEOUT = 180
# A stop may take the runner's own --checkpoint-timeout (the bound on its final
# capture once Codex exits) plus STOP_MARGIN, once the helper forwards it. It
# forwards after at most SAFE_STOP_WAIT for the runner's SIGTERM forwarder
# during startup, or after a load in progress ends: two listings and
# thread/resume, 2 * LIST_TIMEOUT + UNIT_LOAD_TIMEOUT = 70 s. The worst case,
# and the unit's minimum TimeoutStopSec, is that 70 s plus the checkpoint
# timeout plus STOP_MARGIN: 160 s for a project launch's 30 s timeout.
STOP_MARGIN = 60
SAFE_STOP_WAIT = 30
UNIT_LOAD_TIMEOUT = 60
DEFAULT_CHECKPOINT_TIMEOUT = 30  # CodexStateConfig.checkpoint_timeout_seconds, a project launch's value
_INSTANCE = re.compile(r"([A-Za-z0-9][A-Za-z0-9_.-]*_agent)\.([0-9a-f]{16})")
_RUNNING = ("active", "activating", "reloading")
# Refusals the broker logs for the operator, with their reason; the caller's answer is unchanged.
_REFUSALS = ("not_logged_in", "pending_work", "uncertain", "missing", "busy", "no_user_manager", "failed", "stopped")
_BUSY = ("active", "activating", "reloading", "deactivating")


class Refusal(Exception):
    """A resume outcome with a machine-readable state and reason."""

    def __init__(self, state, reason=None):
        super().__init__(state)
        self.state, self.reason = state, reason

    def __str__(self):
        return "%s (%s)" % (self.state, self.reason)


# ----------------------------------------------------------------- shared


def instance_name(project, thread):
    """The fixed unit instance for one conversation, without its UUID.

    A digest keeps the conversation UUID out of unit names, the journal and
    anything returned to the caller, while the same conversation always maps
    to the same unit so a replay cannot start a second one.
    """
    if not broker._project_name(project) or not local_messages._THREAD.fullmatch(thread):
        raise ValueError("invalid project or conversation")
    return project + "." + hashlib.sha256(thread.encode("ascii")).hexdigest()[:16]


def unit_name(instance):
    return UNIT_PREFIX + instance + ".service"


def _private_dir(path, create=True):
    if create:
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Resume records require private service state")
    return path


def _store(kind, create=True):
    """``RECEIPTS/resume/{receipts,units}``: never where the reply route reads."""
    _private_dir(broker.RECEIPTS, create=False)
    return _private_dir(_private_dir(broker.RECEIPTS / "resume", create) / kind, create)


def _listed(run):
    with local_messages._server(Path(run), timeout=LIST_TIMEOUT) as rpc:
        if rpc is None:
            raise RemoteError("the owned project server has stopped")
        return list(local_messages._threads(rpc))


def load_server(run, thread, cwd, timeout=LOAD_TIMEOUT):
    """Load the conversation into the run's idle owned server; "live" or "busy".

    The connection that resumes may close: the server keeps the thread loaded,
    and ``thread/resume`` of a thread without pending work submits no turn
    (handoffs/evidence/issue-166). ``thread/resume`` gets a connection and
    deadline of its own; a fresh listing then verifies the load.
    """
    loaded = _listed(run)
    if thread in loaded:
        return "live"
    if loaded:
        return "busy"
    with local_messages._server(Path(run), timeout=timeout) as rpc:
        if rpc is None:
            raise RemoteError("the owned project server has stopped")
        rpc.call("thread/resume", {"threadId": thread, "cwd": cwd})
    if thread not in _listed(run):
        raise RemoteError("the conversation was not listed as loaded after resume")
    return "live"


def _live_servers(scope):
    """``[(run, loaded thread IDs)]`` for every live owned server of the scope."""
    servers = []
    for root in local_messages._owned_roots(os.getuid()):
        for receipt in sorted(root.glob("state/codex/" + scope + "/*/remote.json")):
            with local_messages._server(receipt.parent) as rpc:
                if rpc is not None:
                    servers.append((receipt.parent, list(local_messages._threads(rpc))))
    return servers


def _target(entry, scope):
    """The receipt's recorded conversation binding, validated; never caller input."""
    codex = entry["local_codex"]
    thread, run, cwd = codex["thread"], Path(codex["run"]), codex["cwd"]
    if (not isinstance(thread, str) or not local_messages._THREAD.fullmatch(thread)
            or not run.is_absolute() or not RUN_ID.fullmatch(run.name) or ".." in run.parts
            or not isinstance(cwd, str) or not os.path.isabs(cwd)):
        raise ValueError("invalid recorded conversation binding")
    if run.parent.name != scope:
        raise Refusal("uncertain", "scope")
    return thread, run, cwd


def _latest_run(scope_dir):
    with open(scope_dir / "latest-run", "rb") as handle:
        return handle.read(64).decode("ascii", "replace").strip()


def _owned_run(run, scope, live):
    """The launcher's own private-home run, which its runner would reuse in place.

    With no live server this is exactly ``reusable_run`` (``db/`` and
    ``owner.json`` present, both recorded processes dead) and
    ``check_reusable`` (the same home and durable run), so a relaunch that
    passes never allocates a new run. A live server's own run is checked the
    same way except that its recorded processes are alive.
    """
    try:
        latest = _latest_run(run.parent)
    except OSError:
        latest = None
    if latest != run.name:
        raise Refusal("uncertain", "run")
    try:
        if live:
            owner = broker._load_private(run, "owner.json", OWNER_BYTES)
        else:
            run_id, owner = runner.reusable_run(str(run.parent))
            if run_id != run.name:
                raise Refusal("uncertain", "run")
        if not isinstance(owner, dict) or owner.get("private_home") is not True:
            raise Refusal("uncertain", "owner")
        home = run / "home"
        if any(path.is_symlink() or not path.is_dir() for path in (home, home / "sessions", run / "db")):
            raise Refusal("uncertain", "owner")
        base = owner.get("durable_root")
        if not isinstance(base, str) or not os.path.isabs(base):
            raise Refusal("uncertain", "owner")
        durable_run = os.path.join(base, "codex", scope, "runs", run.name)
        meta = runner.load_run_meta(str(run), durable_run, run.name, scope)
        real = os.path.realpath(home)
        runner.check_reusable(meta, owner, run.name, real, real, base, durable_run)
    except (runner.Refused, OSError, TypeError, ValueError):
        raise Refusal("uncertain", "owner")


def _rollout_present(run, thread):
    """A regular, owned rollout of the thread under the run's own home; not opened."""
    for path in (run / "home" / "sessions").glob("*/*/*/*-" + thread + ".jsonl"):
        info = os.lstat(path)
        if stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid():
            return True
    return False


def check_pending(run):
    """Refuse while the run's stores hold work that loading would run."""
    pending = runner.pending_work(str(run / "db"))
    if pending.get("unreadable"):
        raise Refusal("pending_work", "unreadable")
    if pending["active_goals"]:
        raise Refusal("pending_work", "active_goal")
    if pending["queued"]:
        raise Refusal("pending_work", "queued")


def check_run(run, thread, project, scope, live):
    """Every precondition but login and systemd, cheapest first."""
    _owned_run(run, scope, live)
    try:
        if not _rollout_present(run, thread):
            raise Refusal("missing", "rollout")
    except OSError:
        raise Refusal("missing", "rollout")
    root = Path(project)
    if root.is_symlink() or not (root / "project.yaml").is_file() or not (root / ".git").exists():
        raise Refusal("missing", "project")
    check_pending(run)


def check_login(run):
    """Last: ``codex login status`` writes Codex's own scratch under the home's tmp/."""
    binary = broker.CODEX or shutil.which("codex")
    if not binary:
        raise Refusal("unavailable", "login_check")
    env = {"PATH": os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
           "HOME": pwd.getpwuid(os.getuid()).pw_dir, "CODEX_HOME": str(run / "home")}
    try:
        signed_in = codex_remote_client.login_status(binary, env=env, timeout=LOGIN_TIMEOUT,
                                                     stdin=subprocess.DEVNULL)
    except (RemoteError, OSError, subprocess.SubprocessError):
        raise Refusal("unavailable", "login_check")
    if not signed_in:
        raise Refusal("not_logged_in", "login")


def _user_runtime():
    return USER_RUNTIME / str(os.getuid())


def user_manager_reachable():
    """The agent's user manager answers on systemd/private or the user bus."""
    for name in ("systemd/private", "bus"):
        try:
            info = os.lstat(_user_runtime() / name)
        except OSError:
            continue
        if stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid():
            return True
    return False


def check_user_manager():
    # Without linger the user manager, and the resumed server with it, ends
    # with the agent's last login session.
    account = pwd.getpwuid(os.getuid()).pw_name
    if not user_manager_reachable() or not (LINGER / account).exists():
        raise Refusal("no_user_manager", "linger")


def systemctl(*args):
    """The agent's own user manager, with an explicit runtime directory.

    ``systemctl --user`` reaches the manager on ``$XDG_RUNTIME_DIR/systemd/private``
    and falls back to the user bus, which needs dbus-user-session.
    """
    runtime = _user_runtime()
    env = {"PATH": "/usr/bin:/bin", "LANG": "C", "XDG_RUNTIME_DIR": str(runtime)}
    if (runtime / "bus").exists():
        env["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=" + str(runtime / "bus")
    return subprocess.run(["systemctl", "--user", *args], env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=SYSTEMCTL_TIMEOUT)


def unit_state(unit):
    """``{LoadState, ActiveState, Result}`` of the unit, or None when it cannot be determined."""
    try:
        result = systemctl("show", "--property=LoadState,ActiveState,Result", "--", unit)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode:
        return None
    values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if not values.get("LoadState") or not values.get("ActiveState"):
        return None
    return values


def other_unit_busy(project, own):
    """Another conversation's resume unit of the same project is starting, running or stopping."""
    try:
        result = systemctl("list-units", "--all", "--plain", "--no-legend", "--no-pager",
                           "--state=" + ",".join(_BUSY), "--", UNIT_PREFIX + "*")
    except (OSError, subprocess.SubprocessError):
        raise Refusal("unavailable", "unit_state")
    if result.returncode:
        raise Refusal("unavailable", "unit_state")
    for line in result.stdout.splitlines():
        name = line.split()[0] if line.split() else ""
        if not name.startswith(UNIT_PREFIX) or not name.endswith(".service") or name == own:
            continue
        match = _INSTANCE.fullmatch(name[len(UNIT_PREFIX):-len(".service")])
        if match and match.group(1) == project:
            return True
    return False


def _public(receipt):
    return {"requested_at": receipt["requested_at"], "unit": receipt["unit"]} if receipt else None


def _attempt_record(receipt):
    """``{"count", "last"}``, or None: bounded however often a receipt retries."""
    record = (receipt or {}).get("attempts")
    if (isinstance(record, dict) and type(record.get("count")) is int and record["count"] > 0
            and isinstance(record.get("last"), dict) and isinstance(record["last"].get("at"), str)):
        return record
    return None


def _current_attempt(receipt):
    """How many unit starts this receipt has asked for or joined, and when the last one was."""
    record = _attempt_record(receipt)
    return {"count": record["count"], "started_at": record["last"]["at"]} if record else None


def _resume_receipt(msg_id):
    """This receipt's resume record: None when there is none.

    Anything else that is not a sound record raises, so an oversized, corrupt
    or unreadable record is never taken for a receipt that started nothing.
    """
    try:
        directory = _store("receipts", create=False)
    except FileNotFoundError:
        return None
    receipt = broker._load_private(directory, msg_id + ".json", strict=True)
    if receipt is None:
        return None
    if (receipt.get("id") != msg_id or not isinstance(receipt.get("requested_at"), str)
            or not isinstance(receipt.get("unit"), str)
            or ("attempts" in receipt and _attempt_record(receipt) is None)):
        raise ValueError("unsound resume record")
    return receipt


def _first_receipt(existing, msg_id, project, instance):
    """The resume receipt of the first real request; replays return it unchanged."""
    if existing is not None:
        return existing
    stamp = time.time()
    receipt = {"id": msg_id, "project": project, "instance": instance, "unit": unit_name(instance),
               "requested_epoch": stamp, "requested_at": replies.utc_iso(stamp)}
    broker._save_private(_store("receipts"), msg_id + ".json", receipt)
    return receipt


def _record_attempt(receipt, retry, joined=False, invocation=None):
    """Record a unit start before asking for it, or one this receipt joined.

    A replay never repeats a recorded start. The original fields stay as they
    were; the record keeps a count and the last attempt only.
    """
    record = _attempt_record(receipt)
    last = {"at": replies.utc_iso(time.time()), "retry": bool(retry), "joined": bool(joined),
            "invocation": invocation}
    receipt = dict(receipt, attempts={"count": (record["count"] if record else 0) + 1, "last": last})
    broker._save_private(_store("receipts"), receipt["id"] + ".json", receipt)
    return receipt


def _invocation(unit):
    """The unit's current InvocationID, when systemd has assigned one."""
    try:
        shown = systemctl("show", "--property=InvocationID", "--value", "--", unit)
    except (OSError, subprocess.SubprocessError):
        return None
    invocation = shown.stdout.strip() if shown.returncode == 0 else ""
    return invocation if re.fullmatch(r"[0-9a-f]{32}", invocation) else None


def _note_invocation(receipt, unit):
    """Best effort: the started unit's InvocationID on the attempt just recorded."""
    invocation = _invocation(unit)
    record = _attempt_record(receipt)
    if invocation and record:
        try:
            receipt = dict(receipt, attempts=dict(record, last=dict(record["last"], invocation=invocation)))
            broker._save_private(_store("receipts"), receipt["id"] + ".json", receipt)
        except OSError:
            pass
    return receipt


def _save_target(instance, project, thread, run, cwd, msg_id):
    """What the unit loads, keyed by its instance; private to the agent account."""
    broker._save_private(_store("units"), instance + ".json", {
        "instance": instance, "project": project, "thread": thread, "run": str(run), "cwd": cwd,
        "id": msg_id, "written_at": replies.utc_iso(time.time()),
    })


# ----------------------------------------------------------------- broker half


def resume(entry, project, dry_run, retry=False):
    """The broker response for the caller's own receipt of an allowlisted project.

    Responses carry the receipt ID, the project, the first resume receipt's
    public fields, the receipt's current unit start attempt, and a reason for
    refusals. Never the conversation UUID. Once a resume receipt is written or
    ``thread/resume`` sent, a failure is ``launch_unknown``.

    A unit start is recorded before it is requested. After that, only a
    request with ``retry`` starts the unit again: a replay of a lost or
    uncertain answer looks like any other request, and an inactive unit does
    not prove that a start never happened.
    """
    msg_id = entry["id"]
    try:
        existing = _resume_receipt(msg_id)
    except (OSError, ValueError, RecursionError) as error:
        # Never taken for "no recorded start": that could start the unit twice.
        broker._unavailable("resume", "store", error, project)
        return {"state": "unavailable", "id": msg_id, "project": project, "receipt": None, "reason": "store"}

    def answer(state, reason=None, receipt=None, error=None):
        if state in ("unavailable", "launch_unknown"):
            broker._unavailable("resume" if state == "unavailable" else "resume launch_unknown",
                                reason or "unknown", error, project)
        elif state in _REFUSALS:
            broker._log_outcome("resume", "refused", "%s:%s" % (state, reason or "-"), error, project)
        current = receipt or existing
        response = {"state": state, "id": msg_id, "project": project, "receipt": _public(current)}
        if reason:
            response["reason"] = reason
        attempt = _current_attempt(current)
        if attempt:
            response["attempt"] = attempt
        return response

    try:
        scope, path = broker._project_scope(project)
        thread, run, cwd = _target(entry, scope)
        instance = instance_name(project, thread)
    except Refusal as refusal:
        return answer(refusal.state, refusal.reason)
    except (KeyError, TypeError, ValueError) as error:
        return answer("unavailable", "receipt", error=error)
    if existing is not None and (existing.get("project") != project or existing.get("instance") != instance):
        # A resume receipt left from another binding of a reused ID. answer()
        # reads `existing` through its closure: clearing it keeps that stale
        # receipt and its attempts out of the refusal.
        existing = None
        return answer("uncertain", "receipt")
    unit = unit_name(instance)

    try:
        if local_messages._candidates({scope: path}, thread, None):
            return answer("live")
        servers = _live_servers(scope)
    except (OSError, ValueError, KeyError, TypeError, RemoteError) as error:
        return answer("unavailable", "discovery", error=error)
    if servers:
        if any(thread in loaded for _, loaded in servers):
            # Loaded between the two looks, by the unit's helper for example.
            return answer("live")
        if len(servers) != 1 or servers[0][1]:
            return answer("busy")
        if os.path.realpath(servers[0][0]) != os.path.realpath(run):
            return answer("uncertain", "run")
        try:
            check_run(run, thread, path, scope, live=True)
            if user_manager_reachable() and other_unit_busy(project, unit):
                return answer("busy")
            check_login(run)
        except Refusal as refusal:
            return answer(refusal.state, refusal.reason)
        if dry_run:
            return answer("would_load")
        try:
            receipt = _first_receipt(existing, msg_id, project, instance)
        except OSError as error:
            return answer("unavailable", "store", error=error)
        try:
            return answer(load_server(run, thread, cwd), receipt=receipt)
        except Exception as error:
            # Whatever failed, the server may have applied the load; a replay reports it.
            return answer("launch_unknown", "load", receipt, error)

    try:
        check_user_manager()
    except Refusal as refusal:
        return answer(refusal.state, refusal.reason)
    state = unit_state(unit)
    if state is None:
        return answer("unavailable", "unit_state")
    if state["LoadState"] != "loaded":
        return answer("unavailable", "unit_template")
    active = state["ActiveState"]
    if active in _RUNNING:
        # The unit owns the launch; a replay or a retry never starts a second.
        if dry_run:
            return answer("starting")
        try:
            receipt = _first_receipt(existing, msg_id, project, instance)
            if _attempt_record(receipt) is None:
                # Joining a start another receipt asked for: record it, so a
                # plain request for this receipt never starts the unit either.
                receipt = _record_attempt(receipt, retry, joined=True, invocation=_invocation(unit))
            return answer("starting", receipt=receipt)
        except OSError as error:
            return answer("unavailable", "store", error=error)
    if active not in ("inactive", "failed"):
        return answer("unavailable", "unit_state")
    if _attempt_record(existing) and not retry:
        # This receipt already asked for a start that is not running now.
        return answer("failed" if active == "failed" else "stopped", "retry")
    if active == "failed" and state.get("Result") == "start-limit-hit" and not retry:
        # systemd's start limit stopped a crash loop.
        return answer("failed", "start_limit")
    try:
        check_run(run, thread, path, scope, live=False)
        if other_unit_busy(project, unit):
            return answer("busy")
        check_login(run)
    except Refusal as refusal:
        return answer(refusal.state, refusal.reason)
    if dry_run:
        return answer("would_start")
    try:
        receipt = _record_attempt(_first_receipt(existing, msg_id, project, instance), retry)
    except OSError as error:
        return answer("unavailable", "store", error=error)
    failure = None
    try:
        _save_target(instance, project, thread, run, cwd, msg_id)
        if retry and active == "failed":
            # An explicit retry clears the failure, and with it the start limit.
            systemctl("reset-failed", "--", unit)
        started = systemctl("start", "--no-block", "--", unit)
        if started.returncode:
            failure = RuntimeError("systemctl start exited %d: %s" % (started.returncode, started.stderr.strip()[:200]))
    except Exception as error:
        # Whatever failed after the attempt was recorded, the unit may have started.
        failure = error
    if failure is None:
        try:
            receipt = _note_invocation(receipt, unit)
        except Exception:
            pass  # best effort; the start itself succeeded
        return answer("starting", receipt=receipt)
    return answer("launch_unknown", "unit_start", receipt, failure)


# ----------------------------------------------------------------- unit half


def _log(text):
    print("sucoder-resume: " + text, file=sys.stderr, flush=True)


def _launch_argv(config, project, run_id):
    """The headless relaunch of exactly this run with the operator's fixed config."""
    argv = child_python.argv("import sys; from sucoder.project_cli import resume_relaunch; "
                             "sys.exit(resume_relaunch(sys.argv[1:]))", str(config), project, run_id)
    argv.insert(1, "-I")
    return argv


def _load_unit_target(instance):
    match = _INSTANCE.fullmatch(instance)
    if not match or not broker._project_name(match.group(1)):
        raise ValueError("invalid resume instance")
    target = broker._load_private(_store("units", create=False), instance + ".json")
    if not target or target.get("instance") != instance or target.get("project") != match.group(1):
        raise ValueError("no resume target for this instance")
    thread, run, cwd = target.get("thread"), Path(str(target.get("run"))), target.get("cwd")
    if not isinstance(thread, str) or instance_name(match.group(1), thread) != instance:
        raise ValueError("the resume target names another conversation")
    scope, project = broker._project_scope(match.group(1))
    _target({"local_codex": {"thread": thread, "run": str(run), "cwd": cwd}}, scope)
    return match.group(1), project, scope, thread, run, cwd


def _signal_group(pgid, signum):
    try:
        os.killpg(pgid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def _wait_group(pgid, seconds):
    """Wait until no process of the launch's group is left; False on timeout."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


def _runner(run, pgid):
    """``(pid, owner)`` of this launch's own runner from the run's owner.json, or ``(None, None)``."""
    try:
        owner = broker._load_private(run, "owner.json", OWNER_BYTES)
        pid = owner.get("runner_pid") if owner else None
        if type(pid) is int and pid > 0 and os.getpgid(pid) == pgid:
            return pid, owner
    except OSError:
        pass
    return None, None


def _stop_budget(run, pgid):
    """Seconds the launch may take to stop: its runner's checkpoint timeout plus a margin."""
    timeout = DEFAULT_CHECKPOINT_TIMEOUT
    pid, _owner = _runner(run, pgid) if run is not None else (None, None)
    if pid:
        try:
            argv = Path("/proc/%d/cmdline" % pid).read_bytes().split(b"\0")
            value = float(argv[argv.index(b"--checkpoint-timeout") + 1])
            if 0 < value <= 3600:
                timeout = value
        except (OSError, ValueError, IndexError):
            pass
    return timeout + STOP_MARGIN


def _forward_stop(child, run):
    """SIGTERM to the launch once its runner can forward it to Codex.

    The runner writes owner.json, starts Codex, records child_pid and only
    then installs its SIGTERM forwarder. Killed in between, it leaves a run
    whose owner.json no later launch reuses. A stop during startup therefore
    waits, at most SAFE_STOP_WAIT, for that record (or for the launch to end).
    """
    deadline = time.monotonic() + SAFE_STOP_WAIT
    while run is not None and child.poll() is None and time.monotonic() < deadline:
        pid, owner = _runner(run, child.pid)
        if pid and type(owner.get("child_pid")) is int:
            time.sleep(1)  # the forwarder is installed just after the record
            break
        time.sleep(0.2)
    _signal_group(child.pid, signal.SIGTERM)


def _finish(child, stopping, run=None, ready=False):
    """Outlive the launch's orderly shutdown: the child, then its whole group.

    In subprocess launch mode the launcher's Python process can exit at once
    on SIGTERM while the runner it started still drains and seals; leaving
    first would let systemd kill the runner mid-checkpoint. A requested stop
    succeeds only when the launch stopped in order within its budget; any
    other end, including an unrequested SIGTERM, is the launch's own status.
    """
    deadline = None  # set when the stop is forwarded; until then the launch runs freely
    killed = False
    while True:
        if stopping and deadline is None:
            if ready:
                _signal_group(child.pid, signal.SIGTERM)
            else:
                _forward_stop(child, run)
            deadline = time.monotonic() + _stop_budget(run, child.pid)
        try:
            code = child.wait(timeout=1)
            break
        except subprocess.TimeoutExpired:
            if deadline is not None and time.monotonic() >= deadline:
                _log("the launch did not stop within its budget; killing it")
                _signal_group(child.pid, signal.SIGKILL)
                killed = True
                code = child.wait()
                break
    remaining = deadline - time.monotonic() if deadline is not None else _stop_budget(run, child.pid)
    if not _wait_group(child.pid, max(1.0, remaining)):
        _log("the launch's processes outlived the stop budget; killing them")
        _signal_group(child.pid, signal.SIGKILL)
        killed = True
        _wait_group(child.pid, 5)
    if stopping:
        # The runner exits 0 after an orderly stop; the launcher's own Python
        # process, in subprocess launch mode, ends by the forwarded SIGTERM.
        return 1 if killed or code not in (0, 128 + signal.SIGTERM, -signal.SIGTERM) else 0
    return 128 - code if code < 0 else code


def _stop(child, run, ready=False):
    _finish(child, [signal.SIGTERM], run, ready)


def run_unit(instance, config_path, ready_timeout=READY_TIMEOUT):
    """Launch the project, load the receipt's conversation, and last as long as the launch."""
    if os.getuid() == 0:
        _log("refusing to run as root")
        return 2
    try:
        name, project, scope, thread, run, cwd = _load_unit_target(instance)
    except (OSError, ValueError, KeyError, TypeError, Refusal) as exc:
        _log("cannot resume %s: %s" % (instance, exc))
        return 2
    try:
        servers = _live_servers(scope)
        if servers:
            # Never launch beside a live server. Its own idle run can still
            # take the conversation, as the broker would load it.
            if len(servers) != 1 or os.path.realpath(servers[0][0]) != os.path.realpath(run):
                _log("another server of this project is live; not launching")
                return 1
            check_run(run, thread, project, scope, live=True)
            state = load_server(run, thread, cwd)
            _log("the project server was already live; conversation " + state)
            return 0 if state == "live" else 1
        check_run(run, thread, project, scope, live=False)
        check_login(run)
    except Refusal as refusal:
        _log("cannot resume %s: %s" % (instance, refusal))
        return 2
    except (OSError, ValueError, KeyError, TypeError, RemoteError) as exc:
        _log("cannot inspect the project's servers: %s" % exc)
        return 1
    stopping = []

    def record(signum, _frame):
        # Forwarded from the main loop, once the runner can take it.
        stopping.append(signum)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, record)
    child = subprocess.Popen(_launch_argv(config_path, name, run.name), cwd=project, stdin=subprocess.DEVNULL,
                             start_new_session=True)
    _log("launched %s for %s (pid %d)" % (name, instance, child.pid))
    deadline = time.monotonic() + ready_timeout
    ready = False
    while not stopping:
        if child.poll() is not None:
            _log("the project launch exited with %d before its server was ready" % child.returncode)
            _wait_group(child.pid, _stop_budget(run, child.pid))
            return (128 - child.returncode if child.returncode < 0 else child.returncode) or 1
        try:
            latest = _latest_run(run.parent)
            if latest != run.name and RUN_ID.fullmatch(latest):
                # Never use another run in place of the receipt's conversation.
                _log("the launch selected another run; stopping it")
                _stop(child, run)
                return 1
            if codex_remote_client.request(str(run), "status", timeout=2)["local_ready"]:
                ready = True
                break
        except (OSError, ValueError, KeyError, RemoteError):
            pass
        if time.monotonic() >= deadline:
            _log("the project server was not ready within %d seconds; stopping it" % ready_timeout)
            _stop(child, run)
            return 1
        time.sleep(0.5)
    if not stopping:
        try:
            check_pending(run)
            state = load_server(run, thread, cwd, timeout=UNIT_LOAD_TIMEOUT)
        except Refusal as refusal:
            _log("not loading the conversation: %s; stopping the launch" % refusal)
            _stop(child, run, ready)
            return 1
        except (OSError, ValueError, KeyError, TypeError, RemoteError) as exc:
            if not stopping:
                _log("loading the conversation failed (%s); stopping the launch" % exc)
                _stop(child, run, ready)
                return 1
            state = "stopped"
        if state == "live":
            _log("conversation for %s loaded" % instance)
        elif state == "busy":
            _log("another conversation was loaded first; leaving the server to it")
    code = _finish(child, stopping, run, ready)
    _log("the project launch ended; exit %d" % code)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one sucoder-resume@ user unit instance.")
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", required=True, help="the operator's fixed launch configuration for the agent")
    run.add_argument("--codex", help="absolute Codex binary for the login check (default: codex on PATH)")
    run.add_argument("instance")
    args = parser.parse_args(argv)
    if args.codex is not None:
        if not os.path.isabs(args.codex):
            parser.error("--codex must be an absolute path")
        broker.CODEX = args.codex
    return run_unit(args.instance, args.config)


if __name__ == "__main__":
    sys.exit(main())
