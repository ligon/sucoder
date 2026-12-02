"""Account boundary and local harness launch for versioned agent projects."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pwd
import shlex
import stat
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence

from . import child_python, claude_sessions
from .agent_mode import codex_remote_command, config_override
from . import codex_remote_client
from .codex_state import RUN_ID, project_state_root, scope_id
from .config import (AgentLauncher, AgentType, BranchPrefixes, Config, ConfigError,
                     MirrorSettings, detect_agent_command, load_config)
from .executor import CommandError, CommandExecutor, CommandResult
from .mirror import MirrorContext, MirrorError, MirrorManager, _detect_agent_type
from .project_bindings import apply_project
from .project_workspace import open_project
from .startup_checks import StartupError, run_startup_checks


if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


CODEX_SANDBOX_MODES = ("read-only", "workspace-write", "danger-full-access")
_CODEX_POLICY_KEYS = {"sandbox_mode", "default_permissions", "permission_profile", "permissions"}
_CODEX_SYSTEM_CONFIG = Path("/etc/codex/config.toml")


@contextmanager
def _project_git_environment() -> Iterator[None]:
    """Keep a caller's inherited Git directory, index and overrides out of the session."""
    inherited = {key: value for key, value in os.environ.items() if key.startswith("GIT_")}
    try:
        for key in inherited:
            del os.environ[key]
        yield
    finally:
        os.environ.update(inherited)


class _ProjectExecutor(CommandExecutor):
    """The project launcher already switched accounts before entering the workspace."""

    def run_human(self, args: Sequence[str], **kwargs: Any) -> CommandResult:
        if pwd.getpwuid(os.geteuid()).pw_name != self.human_user:
            raise MirrorError(
                f"This project launch runs as {self.agent_user}; the requested operation "
                f"needs the {self.human_user} account. Use the agent account's native "
                "harness login or stage the intended authentication before launching."
            )
        return super().run_human(args, **kwargs)


def _project_root(agent_user: str) -> Path:
    return Path(pwd.getpwnam(agent_user).pw_dir) / "projects"


def _name_from_directory(projects: Path, cwd: Path) -> str:
    try:
        relative = cwd.relative_to(projects)
    except ValueError:
        relative = Path()
    if not relative.parts or not relative.parts[0].endswith("_agent"):
        raise ValueError("Supply a project name or run from inside a project under " + str(projects))
    return relative.parts[0][:-len("_agent")]


def _config_digest(config: Config) -> str:
    """Compare the fully resolved configuration without putting its values in argv."""
    encoded = json.dumps(asdict(config), default=str, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _attach_project(manager, launcher, binary, scope, cwd, env, *, sandbox=None):
    """Return a client exit code if this host already owns a live server."""
    try:
        run_id = (scope / "latest-run").read_text().strip()
        if not RUN_ID.fullmatch(run_id):
            raise MirrorError("Invalid latest project run")
        run = scope / run_id
        status = codex_remote_client.request(str(run), "status")
    except FileNotFoundError:
        return None
    except codex_remote_client.RemoteError as exc:
        raise MirrorError(str(exc)) from exc
    if not status["local_ready"]:
        return None
    if sandbox is not None:
        raise MirrorError(
            "The project server is already running; --sandbox applies only to a new server. "
            "Omit --sandbox to attach, or stop the existing launch normally and retry."
        )
    print(f"Project server already running in {cwd} (relay {status['status']}).", flush=True)
    if not sys.stdin.isatty():
        return 0
    if input("Attach to this server? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        return 0
    helper = Path(codex_remote_client.__file__).resolve()
    client = manager._wrap_with_nvm([sys.executable, str(helper), "project-client", binary,
                                     "-c", config_override("sqlite_home", str(run / "db"))], launcher)
    client_env = {**os.environ, **(launcher.env or {}), **env,
                  "CODEX_HOME": str(run / "home"), "SUCODER_CODEX_STATE_RUN": str(run)}
    return subprocess.call(client, cwd=cwd, env=client_env)


def _codex_policy_arg(args: Sequence[str], *, include_context: bool) -> bool:
    """Recognize permission selectors without reinterpreting the launch command."""
    options = {"--sandbox", "--permission-profile", "--full-auto", "--yolo",
               "--dangerously-bypass-approvals-and-sandbox"}
    short_options: tuple[str, ...] = ("-s", "-P")
    keys = _CODEX_POLICY_KEYS
    if include_context:
        options |= {"--profile", "--cd"}
        short_options += ("-p", "-C")
        keys = keys | {"profile"}
    tokens = iter(args)
    for token in tokens:
        if token == "--":
            break
        name, equals, value = token.partition("=")
        if name in options or token.startswith(short_options):
            return True
        if name == "--config" or name == "-c":
            if not equals:
                value = next(tokens, "")
        elif token.startswith("-c"):
            value = token[2:]
        else:
            continue
        key = value.split("=", 1)[0].split(".", 1)[0].strip().strip("'\"")
        if key in keys:
            return True
    return False


def _codex_native_policy(root: Path, scope: Optional[Path], launcher: AgentLauncher) -> bool:
    """Leave a configured or unreadable Codex permission layer to Codex."""
    home = (launcher.env or {}).get("CODEX_HOME", os.environ.get("CODEX_HOME"))
    account_home = root / home if home else Path.home() / ".codex"
    project_dirs = (root, *root.parents)
    paths = [_CODEX_SYSTEM_CONFIG, account_home / "config.toml"]
    paths.extend(parent / ".codex" / "config.toml" for parent in project_dirs)
    if scope is not None:
        try:
            run_id = (scope / "latest-run").read_text().strip()
        except FileNotFoundError:
            pass
        except (OSError, UnicodeError):
            return True
        else:
            if not RUN_ID.fullmatch(run_id):
                return True
            # A private project keeps its seeded settings across restarts.
            paths.append(scope / run_id / "home" / "config.toml")
    for path in paths:
        try:
            with path.open("rb") as handle:
                settings = tomllib.load(handle)
        except FileNotFoundError:
            continue
        except (OSError, UnicodeError, tomllib.TOMLDecodeError):
            return True
        if settings.keys() & (_CODEX_POLICY_KEYS | {"profile"}):
            return True
        projects = settings.get("projects")
        if isinstance(projects, dict):
            for directory in project_dirs:
                entry = projects.get(str(directory))
                if isinstance(entry, dict) and entry.get("trust_level") == "untrusted":
                    return True
    return False


def _project_codex_policy(selected: Sequence[str], launcher: AgentLauncher, root: Path,
                          scope: Optional[Path], sandbox: Optional[str]) -> tuple[AgentLauncher, List[str]]:
    launch_args = [*selected[1:], *(part for flag in launcher.default_flags for part in shlex.split(flag))]
    if _codex_policy_arg(launch_args, include_context=False):
        if sandbox is not None:
            raise MirrorError("--sandbox cannot be combined with a sandbox or permission flag in agent_launcher.")
        # Do not emit a second selector from the legacy needs_yolo setting.
        return replace(launcher, needs_yolo=False), list(selected)
    if sandbox is None:
        # An unset needs_yolo must not pick the general launcher's unrestricted
        # default. Preserve an explicit opt-in or a native permission choice.
        launcher = replace(launcher, needs_yolo=bool(launcher.needs_yolo))
        if (launcher.needs_yolo or _codex_policy_arg(launch_args, include_context=True)
                or _codex_native_policy(root, scope, launcher)):
            return launcher, list(selected)
        sandbox = "workspace-write"
    return replace(launcher, needs_yolo=False), [
        selected[0], "-c", config_override("sandbox_mode", sandbox), *selected[1:],
    ]


def _local_project(config: Config, name: str, apply_only: bool, command: Optional[List[str]],
                   model: Optional[str], default_config: bool, private_home: Optional[bool] = None,
                   *, sandbox: Optional[str] = None, resume_run: Optional[str] = None) -> int:
    """All project filesystem reads and writes take place on this side of sudo.

    ``resume_run`` is the headless relaunch of issue 166's resume unit: it
    reuses exactly that run of an existing project, in server mode with no
    client, unattended, with the runner as this process (see resume_relaunch).
    """
    if os.geteuid() != pwd.getpwnam(config.agent_user).pw_uid:
        raise ValueError(f"Project work must run as {config.agent_user}")
    launcher = config.agent_launcher or AgentLauncher()
    if resume_run is not None:
        if apply_only or not RUN_ID.fullmatch(resume_run):
            raise ValueError("A resume relaunch takes a run ID and launches")
        existing = _project_root(config.agent_user) / (name + "_agent")
        if existing.is_symlink() or not (existing / "project.yaml").is_file():
            raise MirrorError(f"No project to resume at {existing}")
        private_home = True
    if default_config and command is None and not apply_only:
        command = detect_agent_command()
    selected = command or launcher.command
    agent_type = _detect_agent_type(selected)
    if sandbox is not None and (apply_only or agent_type != AgentType.CODEX):
        raise MirrorError("--sandbox is only for a Codex project launch (use --harness codex without --apply).")
    if sandbox is not None and sandbox not in CODEX_SANDBOX_MODES:
        raise ValueError(f"Invalid Codex sandbox mode: {sandbox}")
    projects = _project_root(config.agent_user)
    root = open_project(projects, name)
    mirrors = {key: config.mirror_root / settings.mirror_dirname for key, settings in config.mirrors.items()}
    members = apply_project(root, config.mirror_root, mirrors)
    if apply_only:
        print(f"Applied {root} ({len(members)} members).")
        return 0

    auth = launcher.auth.get(agent_type.name.lower())
    if private_home is None:
        private_home = (agent_type == AgentType.CODEX and launcher.codex_remote_control != "off"
                        and not (auth and auth.mode == "apikey"))
    env = {}
    scope = None
    if private_home:
        if agent_type != AgentType.CODEX:
            raise MirrorError("--private-home requires a Codex project launch (use --harness codex).")
        if auth and auth.mode == "apikey":
            raise MirrorError("--private-home remote control uses the project's own Codex login.")
        state_root = project_state_root(projects.parent)
        for directory in (state_root.parent, state_root):
            directory.mkdir(mode=0o700, exist_ok=True)
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise MirrorError(f"Expected an owner-only directory at {directory}")
        env["SUCODER_LOCAL_ROOT"] = str(state_root)
        scope = state_root / "state/codex" / scope_id("local", config.agent_user, str(root))
        launcher = replace(launcher, codex_remote_control="server" if launcher.codex_remote_control == "server" else "terminal")
        if resume_run is not None:
            # Headless whatever the configuration says: no terminal client,
            # and exec so the runner itself receives the unit's SIGTERM.
            launcher = replace(launcher, codex_remote_control="server", launch_mode="exec")
    if (auth and auth.mode == "apikey" and
            pwd.getpwuid(os.geteuid()).pw_name != config.human_user):
        raise MirrorError("This project launch cannot switch to a human pass-backed API key. "
                          "Use a launcher configuration with the agent's own harness login.")
    flags = launcher.flags
    writable_dirs = list(dict.fromkeys([*launcher.writable_dirs, *members]))
    if agent_type == AgentType.CODEX:
        launcher, selected = _project_codex_policy(selected, launcher, root, scope, sandbox)
        command = selected
    if agent_type == AgentType.CODEX and writable_dirs:
        # Direct terminals accept --add-dir. The remote command builder
        # routes a writable-roots config override to the owned server.
        if launcher.codex_remote_control in ("terminal", "server") or codex_remote_command(selected):
            paths = json.dumps([str(path) for path in writable_dirs], ensure_ascii=False).replace("\x7f", "\\u007f")
            command = [selected[0], "-c", "sandbox_workspace_write.writable_roots=" + paths, *selected[1:]]
            flags = replace(flags, writable_dir="")
        elif flags.writable_dir is None:
            flags = replace(flags, writable_dir="--add-dir {path}")
    launcher = replace(launcher, flags=flags, workdir=root, writable_dirs=writable_dirs)
    settings = MirrorSettings(
        name=root.name, canonical_repo=root, mirror_name=root.name,
        branch_prefixes=BranchPrefixes(human=config.human_user, agent=config.agent_user),
        agent_launcher=launcher, skills=[*config.skills, root / "skills"],
        mcp_servers=config.mcp_servers, sync_policy="external",
    )
    project_config = replace(config, mirror_root=projects, mirrors={root.name: settings})
    logger = logging.getLogger("sucoder.project")
    executor = _ProjectExecutor(config.human_user, config.agent_user, config.agent_group, logger,
                                use_sudo_for_agent=False)
    manager = MirrorManager(project_config, executor, logger)
    with _project_git_environment():
        if scope is not None:
            attached = _attach_project(manager, launcher, selected[0], scope, root, env, sandbox=sandbox)
            if attached is not None:
                return attached
        # A Claude session of the project writes a private record the local
        # message broker can trust (issue 167); every other harness: None.
        records = None
        if agent_type == AgentType.CLAUDE:
            records = (str(claude_sessions.project_records(projects.parent, config.agent_user, str(root))), str(root))
        return manager.launch_agent(MirrorContext(project_config, settings), sync=False,
                                    command_override=command, model_override=model,
                                    env_override=env, project_private_home=private_home,
                                    codex_state_unattended=resume_run is not None,
                                    codex_state_require_run=resume_run,
                                    claude_session_records=records)


def resume_relaunch(argv: Sequence[str]) -> int:
    """``CONFIG NAME_agent RUN``: the resume unit's relaunch of one recorded run.

    The operator's fixed configuration supplies the harness and its settings;
    the launch is forced to a private home in server mode with no client, is
    unattended, so pending work refuses as for a renewal, and reuses exactly
    RUN in place, never a fresh history.
    """
    config_path, project, run_id = argv
    if not project.endswith("_agent") or not RUN_ID.fullmatch(run_id):
        print("Project error: expected CONFIG NAME_agent RUN", file=sys.stderr)
        return 2
    try:
        config = load_config(Path(config_path))
        if pwd.getpwuid(os.geteuid()).pw_name != config.agent_user:
            raise ValueError(f"The resume relaunch must run as {config.agent_user}")
        run_startup_checks(config, Path(config_path), use_sudo=False)
        return _local_project(config, project[:-len("_agent")], False, None, None, False, True, resume_run=run_id)
    except (OSError, ValueError, ConfigError, MirrorError, CommandError, StartupError) as error:
        print(f"Project error: {error}", file=sys.stderr)
        return 1


def run_project(config: Config, config_path: Optional[Path], name: Optional[str], apply_only: bool,
                command: Optional[List[str]], model: Optional[str], use_sudo: bool, private_home: Optional[bool] = None,
                *, sandbox: Optional[str] = None) -> int:
    """Transfer to the agent before inspecting its manifest, Git repositories or hooks."""
    if name is None:
        name = _name_from_directory(_project_root(config.agent_user), Path.cwd())
    if os.geteuid() == pwd.getpwnam(config.agent_user).pw_uid:
        return _local_project(config, name, apply_only, command, model, config_path is None, private_home, sandbox=sandbox)
    if not use_sudo:
        raise ValueError(f"Project work requires the {config.agent_user} account; enable --agent-sudo")

    # The config path has passed the normal CLI startup checks for agent read
    # access. Keep stdin attached to the user's terminal for the eventual TUI.
    request = json.dumps({
        "agent": config.agent_user, "human": config.human_user, "home": str(Path.home()),
        "config": str(config_path.absolute()) if config_path else None,
        "cwd": str(Path.cwd()), "digest": _config_digest(config) if config_path else None,
        "name": name, "apply": apply_only, "command": command, "model": model, "private_home": private_home,
        "sandbox": sandbox,
    })
    argv = child_python.module_argv("sucoder.project_cli", request)
    argv.insert(1, "-I")
    executor = CommandExecutor(config.human_user, config.agent_user, config.agent_group,
                               logging.getLogger("sucoder.project"))
    return executor.run_agent(argv, check=False, capture_output=False, umask=0o077).returncode


def _agent_main() -> int:
    request = json.loads(sys.argv[1])
    account = pwd.getpwuid(os.geteuid())
    if account.pw_name != request["agent"]:
        raise ValueError(f"Expected the project worker to run as {request['agent']}")
    config_path = request["config"]
    os.environ["HOME"] = account.pw_dir
    if config_path:
        # Tildes and relative paths use the operator's launch context. sudo
        # can change cwd or the agent may lack access to the human directory.
        try:
            os.chdir(request["cwd"])
        except PermissionError:
            pass
        os.environ["HOME"] = request["home"]
        try:
            config = load_config(Path(config_path))
        finally:
            os.environ["HOME"] = account.pw_dir
        if _config_digest(config) != request["digest"]:
            raise ValueError("The configuration changed or resolved differently as the agent. "
                             "Check access to relative paths and retry.")
    else:
        config = Config(human_user=request["human"], agent_user=account.pw_name,
                        agent_group=account.pw_name, mirror_root=Path("/var/tmp/coder-mirrors"))
    return _local_project(config, request["name"], request["apply"],
                          request["command"], request["model"], config_path is None, request.get("private_home"),
                          sandbox=request.get("sandbox"))


if __name__ == "__main__":
    try:
        sys.exit(_agent_main())
    except (OSError, ValueError, ConfigError, MirrorError, CommandError) as error:
        print(f"Project error: {error}", file=sys.stderr)
        sys.exit(1)
