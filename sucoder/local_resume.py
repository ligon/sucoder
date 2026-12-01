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

The unit half (``python -I -m sucoder.local_resume run INSTANCE``) launches the
project through the normal headless ``sucoder project NAME`` path in server
mode, waits for its owned server, loads the conversation and stays alive while
the server runs, forwarding SIGTERM.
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

from . import child_python, codex_remote_client, local_message_broker as broker, local_messages, replies
from .codex_remote_client import RemoteError
from .codex_state import RUN_ID

UNIT_PREFIX = "sucoder-resume@"
LINGER = Path("/var/lib/systemd/linger")
USER_RUNTIME = Path("/run/user")
LOAD_TIMEOUT = 15
LOGIN_TIMEOUT = 8
SYSTEMCTL_TIMEOUT = 5
OWNER_BYTES = 1024 * 1024
READY_TIMEOUT = 180
STOP_TIMEOUT = 120
_INSTANCE = re.compile(r"([A-Za-z0-9][A-Za-z0-9_.-]*_agent)\.([0-9a-f]{16})")
_RUNNING = ("active", "activating", "reloading")


class Refusal(Exception):
    """A resume outcome with a machine-readable state and reason."""

    def __init__(self, state, reason=None):
        super().__init__(state)
        self.state, self.reason = state, reason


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


def load_server(run, thread, cwd, timeout=LOAD_TIMEOUT):
    """Load the conversation into the run's idle owned server; "live" or "busy".

    The connection that resumes may close: the server keeps the thread loaded,
    and ``thread/resume`` submits no turn (handoffs/evidence/issue-166).
    """
    with local_messages._server(Path(run), timeout=timeout) as rpc:
        if rpc is None:
            raise RemoteError("the owned project server has stopped")
        loaded = list(local_messages._threads(rpc))
        if thread in loaded:
            return "live"
        if loaded:
            return "busy"
        rpc.call("thread/resume", {"threadId": thread, "cwd": cwd})
        if thread not in local_messages._threads(rpc):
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


def launch_mode(command):
    """The supervisor mode an owner.json command records, or None when unknown.

    ``codex_remote.build_remote_command`` puts ``sucoder-codex-remote MODE``
    after ``bash -c SCRIPT``; ``codex_state_runner.elide`` keeps those short
    words. An nvm-wrapped launch hides them inside one elided script.
    """
    if (isinstance(command, list) and len(command) > 4 and command[:2] == ["bash", "-c"]
            and command[3] == "sucoder-codex-remote" and command[4] in ("server", "terminal")):
        return command[4]
    return None


def _rollout_present(run, thread):
    """A regular, owned rollout of the thread under the run's own home; not opened."""
    for path in (run / "home" / "sessions").glob("*/*/*/*-" + thread + ".jsonl"):
        info = os.lstat(path)
        if stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid():
            return True
    return False


def _latest_run(scope_dir):
    with open(scope_dir / "latest-run", "rb") as handle:
        return handle.read(64).decode("ascii", "replace").strip()


def check_placement(run, thread, project):
    """The launch preconditions, in order, before anything is placed."""
    try:
        latest = _latest_run(run.parent)
    except OSError:
        latest = None
    if latest != run.name:
        raise Refusal("uncertain", "run")
    try:
        if not _rollout_present(run, thread):
            raise Refusal("missing", "rollout")
    except OSError:
        raise Refusal("missing", "rollout")
    root = Path(project)
    if root.is_symlink() or not (root / "project.yaml").is_file() or not (root / ".git").exists():
        raise Refusal("missing", "project")
    try:
        owner = broker._load_private(run, "owner.json", OWNER_BYTES)
    except OSError:
        owner = None
    if not owner or owner.get("private_home") is not True or launch_mode(owner.get("command")) != "server":
        raise Refusal("not_server", "launch_mode")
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
    account = pwd.getpwuid(os.getuid()).pw_name
    bus = USER_RUNTIME / str(os.getuid()) / "bus"
    try:
        info = os.lstat(bus)
        manager = stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid()
    except OSError:
        manager = False
    # Without linger the user manager, and the resumed server with it, ends
    # with the agent's last login session.
    if not manager or not (LINGER / account).exists():
        raise Refusal("no_user_manager", "linger")


def systemctl(*args):
    """The agent's own user manager, with an explicit runtime directory."""
    runtime = USER_RUNTIME / str(os.getuid())
    env = {"PATH": "/usr/bin:/bin", "LANG": "C", "XDG_RUNTIME_DIR": str(runtime),
           "DBUS_SESSION_BUS_ADDRESS": "unix:path=" + str(runtime / "bus")}
    return subprocess.run(["systemctl", "--user", *args], env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=SYSTEMCTL_TIMEOUT)


def unit_state(unit):
    """``(LoadState, ActiveState)`` of the unit, or None when it cannot be determined."""
    try:
        result = systemctl("show", "--property=LoadState,ActiveState", "--", unit)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode:
        return None
    values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if not values.get("LoadState") or not values.get("ActiveState"):
        return None
    return values["LoadState"], values["ActiveState"]


def _public(receipt):
    return {"requested_at": receipt["requested_at"], "unit": receipt["unit"]} if receipt else None


def _resume_receipt(msg_id):
    try:
        directory = _store("receipts", create=False)
    except FileNotFoundError:
        return None
    receipt = broker._load_private(directory, msg_id + ".json")
    if (receipt is None or receipt.get("id") != msg_id or not isinstance(receipt.get("requested_at"), str)
            or not isinstance(receipt.get("unit"), str)):
        return None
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


def _save_target(instance, project, thread, run, cwd, msg_id):
    """What the unit loads, keyed by its instance; private to the agent account."""
    broker._save_private(_store("units"), instance + ".json", {
        "instance": instance, "project": project, "thread": thread, "run": str(run), "cwd": cwd,
        "id": msg_id, "written_at": replies.utc_iso(time.time()),
    })


# ----------------------------------------------------------------- broker half


def resume(entry, project, dry_run):
    """The broker response for the caller's own receipt of an allowlisted project.

    Responses carry the receipt ID, the project, the first resume receipt's
    public fields and a reason for refusals. Never the conversation UUID.
    """
    msg_id = entry["id"]
    try:
        existing = _resume_receipt(msg_id)
    except OSError:
        return {"state": "unavailable", "id": msg_id, "project": project, "reason": "store"}

    def answer(state, reason=None, receipt=None):
        response = {"state": state, "id": msg_id, "project": project, "receipt": _public(receipt or existing)}
        if reason:
            response["reason"] = reason
        return response

    try:
        scope, path = broker._project_scope(project)
        thread, run, cwd = _target(entry, scope)
        instance = instance_name(project, thread)
    except Refusal as refusal:
        return answer(refusal.state, refusal.reason)
    except (KeyError, TypeError, ValueError):
        return answer("unavailable", "receipt")

    try:
        if local_messages._candidates({scope: path}, thread, None):
            return answer("live")
        servers = _live_servers(scope)
    except (OSError, ValueError, KeyError, TypeError, RemoteError):
        return answer("unavailable", "discovery")
    if servers:
        if len(servers) != 1 or servers[0][1]:
            return answer("busy")
        if os.path.realpath(servers[0][0]) != os.path.realpath(run):
            return answer("uncertain", "run")
        if dry_run:
            return answer("would_load")
        try:
            receipt = _first_receipt(existing, msg_id, project, instance)
        except OSError:
            return answer("unavailable", "store")
        try:
            return answer(load_server(run, thread, cwd), receipt=receipt)
        except (OSError, ValueError, KeyError, TypeError, RemoteError):
            return answer("unavailable", "load", receipt)

    try:
        check_placement(run, thread, path)
    except Refusal as refusal:
        return answer(refusal.state, refusal.reason)
    unit = unit_name(instance)
    state = unit_state(unit)
    if state is None:
        return answer("unavailable", "unit_state")
    loaded, active = state
    if loaded != "loaded":
        return answer("unavailable", "unit_template")
    if active == "failed":
        return answer("failed")
    if active not in _RUNNING and active != "inactive":
        return answer("unavailable", "unit_state")
    if dry_run:
        return answer("starting" if active in _RUNNING else "would_start")
    try:
        receipt = _first_receipt(existing, msg_id, project, instance)
        if active in _RUNNING:
            # A replay: the unit owns the launch; never start a second one.
            return answer("starting", receipt=receipt)
        _save_target(instance, project, thread, run, cwd, msg_id)
    except OSError:
        return answer("unavailable", "store")
    try:
        started = systemctl("start", "--no-block", "--", unit).returncode == 0
    except (OSError, subprocess.SubprocessError):
        started = False
    return answer("starting" if started else "launch_unknown", receipt=receipt)


# ----------------------------------------------------------------- unit half


def _log(text):
    print("sucoder-resume: " + text, file=sys.stderr, flush=True)


def _launch_argv(config, project):
    """The ordinary headless project launch, with the operator's fixed config."""
    argv = child_python.argv("from sucoder.cli import app; app()", "--config", str(config),
                             "project", project[:-len("_agent")], "--private-home")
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


def _signal_child(child, signum):
    try:
        os.killpg(child.pid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def _stop(child):
    _signal_child(child, signal.SIGTERM)
    try:
        return child.wait(STOP_TIMEOUT)
    except subprocess.TimeoutExpired:
        _signal_child(child, signal.SIGKILL)
        return child.wait()


def _exit_code(code):
    return 128 - code if code < 0 else code


def run_unit(instance, config_path, ready_timeout=READY_TIMEOUT):
    """Launch the project, load the receipt's conversation, and last as long as the launch."""
    if os.getuid() == 0:
        _log("refusing to run as root")
        return 2
    from .config import ConfigError, load_config
    try:
        name, project, scope, thread, run, cwd = _load_unit_target(instance)
        config = load_config(Path(config_path))
    except (OSError, ValueError, KeyError, TypeError, Refusal, ConfigError) as exc:
        _log("cannot resume %s: %s" % (instance, exc))
        return 2
    launcher = config.agent_launcher
    if config.agent_user != pwd.getpwuid(os.getuid()).pw_name or launcher is None \
            or launcher.codex_remote_control != "server":
        _log("the resume config must name this agent and set agent_launcher.codex_remote_control: server")
        return 2
    try:
        check_placement(run, thread, project)
    except Refusal as refusal:
        if refusal.state != "no_user_manager":
            _log("cannot resume %s: %s (%s)" % (instance, refusal.state, refusal.reason))
            return 2
    try:
        servers = _live_servers(scope)
        if servers:
            # Never launch beside a live server. Its own idle run can still
            # take the conversation, as the broker would load it.
            if len(servers) != 1 or os.path.realpath(servers[0][0]) != os.path.realpath(run):
                _log("another server of this project is live; not launching")
                return 1
            state = load_server(run, thread, cwd)
            _log("the project server was already live; conversation " + state)
            return 0 if state == "live" else 1
    except (OSError, ValueError, KeyError, TypeError, RemoteError) as exc:
        _log("cannot inspect the project's servers: %s" % exc)
        return 1
    stopping = []
    child = None

    def forward(signum, _frame):
        stopping.append(signum)
        if child is not None:
            _signal_child(child, signal.SIGTERM)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, forward)
    child = subprocess.Popen(_launch_argv(config_path, name), cwd=project, stdin=subprocess.DEVNULL,
                             start_new_session=True)
    if stopping:
        _signal_child(child, signal.SIGTERM)
    _log("launched %s for %s (pid %d)" % (name, instance, child.pid))
    deadline = time.monotonic() + ready_timeout
    while not stopping:
        if child.poll() is not None:
            _log("the project launch exited with %d before its server was ready" % child.returncode)
            return _exit_code(child.returncode) or 1
        try:
            latest = _latest_run(run.parent)
            if latest != run.name and RUN_ID.fullmatch(latest):
                # Never use another run in place of the receipt's conversation.
                _log("the launch selected another run; stopping it")
                _stop(child)
                return 1
            if codex_remote_client.request(str(run), "status", timeout=2)["local_ready"]:
                break
        except (OSError, ValueError, KeyError, RemoteError):
            pass
        if time.monotonic() >= deadline:
            _log("the project server was not ready within %d seconds; stopping it" % ready_timeout)
            _stop(child)
            return 1
        time.sleep(0.5)
    if not stopping:
        try:
            state = load_server(run, thread, cwd, timeout=60)
        except (OSError, ValueError, KeyError, TypeError, RemoteError) as exc:
            if not stopping:
                _log("loading the conversation failed (%s); stopping the launch" % exc)
                _stop(child)
                return 1
            state = "stopped"
        if state == "live":
            _log("conversation for %s loaded" % instance)
        elif state == "busy":
            _log("another conversation was loaded first; leaving the server to it")
    code = child.wait()
    _log("the project launch exited with %d" % code)
    return _exit_code(code)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one sucoder-resume@ user unit instance.")
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", required=True, help="the operator's fixed server-mode launch config")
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
