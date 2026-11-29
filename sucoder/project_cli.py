"""Account boundary and local harness launch for versioned agent projects."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pwd
import stat
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence

from . import child_python
from .agent_mode import codex_remote_command, config_override
from . import codex_remote_client
from .codex_state import RUN_ID, project_state_root, scope_id
from .config import (AgentLauncher, AgentType, BranchPrefixes, Config, ConfigError,
                     MirrorSettings, detect_agent_command, load_config)
from .executor import CommandError, CommandExecutor, CommandResult
from .mirror import MirrorContext, MirrorError, MirrorManager, _detect_agent_type
from .project_bindings import apply_project
from .project_workspace import open_project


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


def _attach_project(manager, launcher, binary, scope, cwd, env):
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


def _local_project(config: Config, name: str, apply_only: bool, command: Optional[List[str]],
                   model: Optional[str], default_config: bool, private_home: Optional[bool] = None) -> int:
    """All project filesystem reads and writes take place on this side of sudo."""
    if os.geteuid() != pwd.getpwnam(config.agent_user).pw_uid:
        raise ValueError(f"Project work must run as {config.agent_user}")
    projects = _project_root(config.agent_user)
    root = open_project(projects, name)
    mirrors = {key: config.mirror_root / settings.mirror_dirname for key, settings in config.mirrors.items()}
    members = apply_project(root, config.mirror_root, mirrors)
    if apply_only:
        print(f"Applied {root} ({len(members)} members).")
        return 0

    launcher = config.agent_launcher or AgentLauncher()
    if default_config and command is None:
        command = detect_agent_command()
    selected = command or launcher.command
    agent_type = _detect_agent_type(selected)
    auth = launcher.auth.get(agent_type.name.lower())
    if private_home is None:
        private_home = (agent_type == AgentType.CODEX and launcher.codex_remote_control != "off"
                        and not (auth and auth.mode == "apikey"))
    env = {}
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
        launcher = replace(launcher, codex_remote_control="server" if launcher.codex_remote_control == "server" else "terminal",
                           needs_yolo=bool(launcher.needs_yolo))
    if (auth and auth.mode == "apikey" and
            pwd.getpwuid(os.geteuid()).pw_name != config.human_user):
        raise MirrorError("This project launch cannot switch to a human pass-backed API key. "
                          "Use a launcher configuration with the agent's own harness login.")
    flags = launcher.flags
    writable_dirs = list(dict.fromkeys([*launcher.writable_dirs, *members]))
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
        if private_home:
            scope = state_root / "state/codex" / scope_id("local", config.agent_user, str(root))
            attached = _attach_project(manager, launcher, selected[0], scope, root, env)
            if attached is not None:
                return attached
        return manager.launch_agent(MirrorContext(project_config, settings), sync=False,
                                    command_override=command, model_override=model,
                                    env_override=env, project_private_home=private_home)


def run_project(config: Config, config_path: Optional[Path], name: Optional[str], apply_only: bool,
                command: Optional[List[str]], model: Optional[str], use_sudo: bool, private_home: Optional[bool] = None) -> int:
    """Transfer to the agent before inspecting its manifest, Git repositories or hooks."""
    if name is None:
        name = _name_from_directory(_project_root(config.agent_user), Path.cwd())
    if os.geteuid() == pwd.getpwnam(config.agent_user).pw_uid:
        return _local_project(config, name, apply_only, command, model, config_path is None, private_home)
    if not use_sudo:
        raise ValueError(f"Project work requires the {config.agent_user} account; enable --agent-sudo")

    # The config path has passed the normal CLI startup checks for agent read
    # access. Keep stdin attached to the user's terminal for the eventual TUI.
    request = json.dumps({
        "agent": config.agent_user, "human": config.human_user, "home": str(Path.home()),
        "config": str(config_path.absolute()) if config_path else None,
        "cwd": str(Path.cwd()), "digest": _config_digest(config) if config_path else None,
        "name": name, "apply": apply_only, "command": command, "model": model, "private_home": private_home,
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
                          request["command"], request["model"], config_path is None, request.get("private_home"))


if __name__ == "__main__":
    try:
        sys.exit(_agent_main())
    except (OSError, ValueError, ConfigError, MirrorError, CommandError) as error:
        print(f"Project error: {error}", file=sys.stderr)
        sys.exit(1)
