"""The local project command keeps the account boundary and real launch cwd."""

import json
import os
from pathlib import Path
import pwd
import shlex
import subprocess

import pytest
import yaml
from typer.testing import CliRunner

from sucoder import cli, project_cli
from sucoder.config import AgentLauncher, Config
from tests.cli_output import plain_output


@pytest.fixture
def project_env(tmp_path, monkeypatch):
    account = pwd.getpwuid(os.getuid()).pw_name
    projects = tmp_path / "projects"
    mirrors = tmp_path / "project's mirror area"
    (mirrors / "tools").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(mirrors / "tools")], check=True)
    (mirrors / "tools" / "input").write_text("dirty and accessible")
    invocation = tmp_path / "launch.json"
    harness = tmp_path / "test-harness"
    harness.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "p = pathlib.Path('Library/input')\n"
        "p.with_name('output').write_text('agent edit')\n"
        "data = [os.geteuid(), os.getcwd(), p.read_text(), sys.argv[1:], os.environ.get('GIT_DIR')]\n"
        f"pathlib.Path({str(invocation)!r}).write_text(json.dumps(data))\n"
    )
    harness.chmod(0o755)
    cfg = tmp_path / "launcher.yml"
    cfg.write_text(yaml.safe_dump({
        "human_user": account, "agent_user": account, "agent_group": account,
        "mirror_root": str(mirrors),
        "agent_launcher": {"command": [str(harness)], "accepts_inline_prompt": False,
                           "flags": {"writable_dir": "--dir {path}", "model": "--model {model}"}},
    }))
    monkeypatch.setattr(project_cli, "_project_root", lambda user: projects)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    # Local launcher normally snapshots global Claude skills after a session.
    monkeypatch.setattr(project_cli.MirrorManager, "_auto_commit_agent_skills", lambda *a: None)
    return projects, mirrors, invocation, cfg


def test_create_apply_and_launch(project_env, monkeypatch):
    projects, mirrors, invocation, cfg = project_env
    runner = CliRunner()
    prefix = ["--config", str(cfg), "project"]
    result = runner.invoke(cli.app, [*prefix, "Example", "--apply"])
    assert result.exit_code == 0, (result.output, result.exception)
    root = projects / "Example_agent"
    (root / "project.yaml").write_text("version: 1\nrepos:\n  Library: {mirror: tools}\n")
    monkeypatch.chdir(root / "handoffs")
    result = runner.invoke(cli.app, [*prefix, "--apply"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert not invocation.exists()
    monkeypatch.setenv("GIT_DIR", str(mirrors / "tools" / ".git"))
    result = runner.invoke(cli.app, [*prefix, "Example", "--model", "m1"])
    assert result.exit_code == 0, (result.output, result.exception)
    uid, cwd, content, args, git_dir = json.loads(invocation.read_text())
    assert uid == os.getuid()
    assert cwd == str(root)
    assert content == "dirty and accessible"
    assert git_dir is None
    assert (mirrors / "tools" / "output").read_text() == "agent edit"
    assert args[args.index("--dir") + 1] == str(mirrors / "tools")
    assert args[args.index("--model") + 1] == "m1"


@pytest.mark.parametrize("selector", ["--agent", "--harness", "-H"])
def test_project_harness_selectors_use_the_same_resolver(project_env, monkeypatch, selector):
    _, _, _, cfg = project_env
    calls = []
    monkeypatch.setattr(project_cli, "run_project", lambda *args, **kwargs: calls.append((args, kwargs)) or 0)
    result = CliRunner().invoke(cli.app, ["--config", str(cfg), "project", selector, "codex", "Example"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert calls[0][0][4] == ["codex"]


@pytest.mark.parametrize(("flags", "message"), [
    (["--harness", "codex", "--agent", "claude"], "either --harness or the legacy --agent"),
    (["--apply", "--agent", "codex"], "require a launch"),
    (["--apply", "--sandbox", "read-only"], "require a launch"),
    (["--sandbox", "dangerous-full-access"], "Choose read-only"),
    (["--agent", "claude", "--sandbox", "read-only"], "only for a Codex project launch"),
])
def test_project_refuses_invalid_launch_options_before_initialization(project_env, flags, message):
    projects, _, _, cfg = project_env
    result = CliRunner().invoke(cli.app, ["--config", str(cfg), "project", "Example", *flags])
    assert result.exit_code != 0
    assert message in plain_output(result)
    assert not (projects / "Example_agent").exists()


def _project_codex_argv(project_env, tmp_path, monkeypatch, remote_control, requested, **policy):
    _, _, _, cfg = project_env
    raw = yaml.safe_load(cfg.read_text())
    raw["agent_launcher"] = {
        "command": ["codex"], "codex_remote_control": remote_control,
        "launch_mode": "exec", "accepts_inline_prompt": False,
        **policy,
    }
    cfg.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setattr(project_cli, "_CODEX_SYSTEM_CONFIG", tmp_path / "system.toml")
    monkeypatch.setattr(project_cli, "project_state_root", lambda _: tmp_path / "project-state")
    monkeypatch.setattr(project_cli.MirrorManager, "_stage_codex_state_runner", lambda *_: "runner.py")
    monkeypatch.setattr(project_cli.MirrorManager, "_stage_codex_remote_helper", lambda *_: "helper.py")
    launches = []
    monkeypatch.setattr(project_cli.MirrorManager, "_exec_agent", lambda self, argv, cwd, env: launches.append(argv))
    result = CliRunner().invoke(cli.app, ["--config", str(cfg), "project", "Example", *requested])
    assert result.exit_code == 0, (result.output, result.exception)
    (argv,) = launches
    return argv


@pytest.mark.parametrize("remote_control", ["off", "terminal", "server"])
@pytest.mark.parametrize(("requested", "expected"), [
    ([], "workspace-write"),
    (["-s", "danger-full-access"], "danger-full-access"),
    (["--sandbox", "read-only"], "read-only"),
])
def test_project_codex_sandbox_in_final_argv(project_env, tmp_path, monkeypatch, remote_control, requested, expected):
    # An explicit CLI choice also overrides the legacy launcher opt-in.
    argv = _project_codex_argv(project_env, tmp_path, monkeypatch, remote_control, requested,
                               needs_yolo=True if requested else None)
    if remote_control != "off":
        size = argv.index("sucoder-codex-remote") + 2
        argv = argv[size + 1:size + 1 + int(argv[size])]
    assert [item for item in argv if item.startswith("sandbox_mode=")] == [f'sandbox_mode="{expected}"']
    assert not any(item.startswith("approval_policy=") for item in argv)
    assert "--dangerously-bypass-approvals-and-sandbox" not in argv


@pytest.mark.parametrize(("mode", "args"), [
    ("terminal", ["--agent", "codex"]), ("server", ["-H", "codex"]), ("off", []),
    ("terminal", ["--sandbox", "read-only"]), ("off", ["--sandbox", "workspace-write"]),
])
def test_configured_project_codex_permissions(project_env, tmp_path, monkeypatch, mode, args):
    argv = _project_codex_argv(project_env, tmp_path, monkeypatch, mode, args,
                               needs_yolo=False, codex_full_access=True)
    client = argv
    if mode != "off":
        size = argv.index("sucoder-codex-remote") + 2
        end = size + 1 + int(argv[size])
        client, argv = argv[end:], argv[size + 1:end]
    if "--sandbox" in args:
        for command in (argv, client):
            assert f'sandbox_mode="{args[-1]}"' in command
            assert not any("danger-full-access" in arg or "never" in arg for arg in command)
    else:
        assert client[client.index("--sandbox") + 1] == "danger-full-access"
        assert client[client.index("--ask-for-approval") + 1] == "never"
        if mode != "off":
            assert argv.count('sandbox_mode="danger-full-access"') == 1
            assert argv.count('approval_policy="never"') == 1


@pytest.mark.parametrize("native", ['approval_policy="on-request"', '[sandbox_workspace_write]\nnetwork_access=false'])
def test_full_access_defers_to_saved_approval_and_network_choices(tmp_path, monkeypatch, native):
    home = tmp_path / "account"
    home.mkdir()
    (home / "config.toml").write_text(native)
    monkeypatch.setattr(project_cli, "_CODEX_SYSTEM_CONFIG", tmp_path / "system.toml")
    launcher = AgentLauncher(codex_full_access=True, env={"CODEX_HOME": str(home)})
    updated, args = project_cli._project_codex_policy(["codex"], launcher, tmp_path, None, None)
    assert args == ["codex"] and updated.needs_yolo is False and not updated.codex_full_access


@pytest.mark.parametrize(("where", "config"), [
    ("account", 'sandbox_mode = "read-only"\n'),
    ("private", 'default_permissions = ":read-only"\n'),
    ("project", '"sandbox_mode" = "read-only"\n'),
    ("system", 'sandbox_mode = "read-only"\n'),
    ("account", 'sandbox_mode = "malformed\n'),
    ("private", '[projects."{root}"]\ntrust_level = "untrusted"\n'),
])
def test_project_fallback_leaves_native_policies_alone(tmp_path, monkeypatch, where, config):
    root, home, scope = (tmp_path / name for name in ("Project_agent", "account", "scope"))
    config = config.format(root=root)
    run = "a" * 32
    scope.mkdir()
    (scope / "latest-run").write_text(run)
    paths = {
        "account": home / "config.toml",
        "private": scope / run / "home" / "config.toml",
        "project": root / ".codex" / "config.toml",
        "system": tmp_path / "system.toml",
    }
    monkeypatch.setattr(project_cli, "_CODEX_SYSTEM_CONFIG", paths["system"])
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('model = "unrelated"\n')
    launcher = AgentLauncher(env={"CODEX_HOME": str(home)})
    _, args = project_cli._project_codex_policy(["codex"], launcher, root, scope, None)
    assert args == ["codex", "-c", 'sandbox_mode="workspace-write"']
    paths[where].write_text(config)
    updated, args = project_cli._project_codex_policy(["codex"], launcher, root, scope, None)
    assert args == ["codex"]
    assert updated.needs_yolo is False
    launcher.codex_full_access = True
    updated, args = project_cli._project_codex_policy(["codex"], launcher, root, scope, None)
    assert args == ["codex"] and updated.needs_yolo is False and not updated.codex_full_access
    assert paths[where].read_text() == config


@pytest.mark.parametrize(("options", "default_flags", "explicit_conflict"), [
    (["--sandbox=read-only"], [], True),
    (["-sread-only"], [], True),
    (["--config=sandbox_mode='read-only'"], [], True),
    ([], ['-c "default_permissions=\':read-only\'"'], True),
    ([], ["--full-auto"], True),
    (["--permission-profile", ":read-only"], [], True),
    (["--profile", "custom"], [], False),
])
def test_project_does_not_lose_configured_codex_flags(tmp_path, options, default_flags, explicit_conflict):
    launcher = AgentLauncher(default_flags=default_flags, needs_yolo=explicit_conflict)
    command = ["codex", *options]
    updated, args = project_cli._project_codex_policy(command, launcher, tmp_path, None, None)
    assert args == command
    assert updated.default_flags == default_flags
    assert updated.needs_yolo is False
    launcher.codex_full_access = True
    updated, args = project_cli._project_codex_policy(command, launcher, tmp_path, None, None)
    assert args == command and updated.needs_yolo is False and not updated.codex_full_access
    if explicit_conflict:
        with pytest.raises(project_cli.MirrorError, match="cannot be combined"):
            project_cli._project_codex_policy(command, launcher, tmp_path, None, "workspace-write")


def test_live_project_server_requires_restart_for_explicit_sandbox(project_env, tmp_path, monkeypatch):
    projects, _, _, cfg = project_env
    raw = yaml.safe_load(cfg.read_text())
    raw["agent_launcher"] = {"command": ["codex"]}
    cfg.write_text(yaml.safe_dump(raw))
    root = project_cli.open_project(projects, "Example")
    state = tmp_path / "project-state"
    state.mkdir(mode=0o700)
    monkeypatch.setattr(project_cli, "project_state_root", lambda _: state)
    scope = state / "state/codex" / project_cli.scope_id("local", raw["agent_user"], str(root))
    scope.mkdir(parents=True)
    (scope / "latest-run").write_text("a" * 32)
    monkeypatch.setattr(project_cli.codex_remote_client, "request",
                        lambda *_: {"local_ready": True, "status": "connected"})
    monkeypatch.setattr(project_cli.MirrorManager, "launch_agent",
                        lambda *a, **kw: pytest.fail("attempted to restart the live server"))
    runner = CliRunner()
    prefix = ["--config", str(cfg), "project", "Example"]
    result = runner.invoke(cli.app, [*prefix, "--sandbox", "workspace-write"])
    assert result.exit_code == 1
    assert "--sandbox applies only to a new server" in result.output
    result = runner.invoke(cli.app, prefix)
    assert result.exit_code == 0
    assert "Project server already running" in result.output


@pytest.mark.parametrize("remote_control", ["off", "terminal", "server"])
def test_codex_receives_real_member_paths(project_env, monkeypatch, remote_control):
    projects, mirrors, _, cfg = project_env
    config = yaml.safe_load(cfg.read_text())
    config["agent_launcher"] = {
        "command": ["codex"], "codex_remote_control": remote_control,
        "launch_mode": "exec", "needs_yolo": False, "accepts_inline_prompt": False,
    }
    cfg.write_text(yaml.safe_dump(config))
    root = project_cli.open_project(projects, "Example")
    (root / "project.yaml").write_text("version: 1\nrepos:\n  Library: {mirror: tools}\n")
    launches = []
    # Capture the final argv immediately before exec; the real supervisor waits
    # for an authenticated client and the real harness requires a terminal.
    monkeypatch.setattr(project_cli.MirrorManager, "_exec_agent",
                        lambda self, command, cwd, env: launches.append((command, cwd)))
    result = CliRunner().invoke(cli.app, ["--config", str(cfg), "project", "Example"])
    assert result.exit_code == 0, (result.output, result.exception)
    argv, cwd = launches[0]
    assert cwd == root
    if remote_control == "off":
        assert argv[argv.index("--add-dir") + 1] == str(mirrors / "tools")
    else:
        assert "app-server" in argv
        size = argv.index("sucoder-codex-remote") + 2
        end = size + 1 + int(argv[size])
        server, client = argv[size + 1:end], argv[end:]
        key = "sandbox_workspace_write.writable_roots="
        assert [json.loads(arg[len(key):]) for arg in server if arg.startswith(key)] == [[str(mirrors / "tools")]]
        assert all(not arg.startswith(key) for arg in client)


def test_cross_account_enters_worker_before_project_io(tmp_path, monkeypatch):
    account = pwd.getpwuid(os.getuid()).pw_name
    config = Config(human_user="human", agent_user=account, mirror_root=tmp_path)
    monkeypatch.setattr(os, "geteuid", lambda: 999999)
    def check_run(self, argv, **kwargs):
        assert self.agent_user == account and self.use_sudo_for_agent
        assert "sucoder.project_cli" in " ".join(argv)
        assert kwargs["capture_output"] is False
        request = json.loads(argv[-1])
        assert request["name"] == "Foo"
        assert request["sandbox"] == "read-only"
        assert kwargs["umask"] == 0o077
        return type("Result", (), {"returncode": 37})()
    monkeypatch.setattr(project_cli.CommandExecutor, "run_agent", check_run)
    monkeypatch.setattr(project_cli, "_local_project", lambda *_: pytest.fail("parent entered project"))
    assert project_cli.run_project(config, None, "Foo", False, ["codex"], None, True, sandbox="read-only") == 37
    with pytest.raises(ValueError, match="agent-sudo"):
        project_cli.run_project(config, None, "Foo", True, None, None, False)


def test_project_server_gets_attention_hooks_from_operator_config(project_env, monkeypatch, tmp_path):
    projects, _, _, cfg = project_env
    account = pwd.getpwuid(os.geteuid())
    raw = yaml.safe_load(cfg.read_text())
    raw.update(attention={"hooks": True}, agent_launcher={
        "command": ["codex"], "codex_remote_control": "server", "launch_mode": "exec",
        "needs_yolo": False, "codex_full_access": True, "accepts_inline_prompt": False,
    })
    cfg.write_text(yaml.safe_dump(raw))
    config = project_cli.load_config(cfg)
    request = {"agent": account.pw_name, "human": "human", "home": str(Path.home()), "config": str(cfg),
               "cwd": str(tmp_path), "digest": project_cli._config_digest(config),
               "name": "Example", "apply": False, "model": None, "command": None}
    monkeypatch.setenv("HOME", str(Path.home()))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setattr(project_cli, "_CODEX_SYSTEM_CONFIG", tmp_path / "system.toml")
    monkeypatch.setattr(project_cli.sys, "argv", ["sucoder.project_cli", json.dumps(request)])
    monkeypatch.setattr(project_cli, "project_state_root", lambda _home: tmp_path / "project-state")
    monkeypatch.setattr(project_cli.MirrorManager, "_stage_codex_state_runner", lambda *_: "runner.py")
    monkeypatch.setattr(project_cli.MirrorManager, "_stage_codex_remote_helper", lambda *_: "helper.py")
    launches = []
    monkeypatch.setattr(project_cli.MirrorManager, "_exec_agent",
                        lambda self, command, cwd, env: launches.append((command, cwd)))
    # The worker normally runs in its own process. Restore cwd after this in-process call.
    monkeypatch.chdir(tmp_path.parent)
    assert project_cli._agent_main() == 0
    ((argv, cwd),) = launches
    assert cwd == projects / "Example_agent"
    assert "SUCODER_ATTENTION_KEY=Example_agent--local" in argv
    size = argv.index("sucoder-codex-remote") + 2
    server = argv[size + 1:size + 1 + int(argv[size])]
    assert any(arg.startswith("hooks.Stop=") for arg in server)
    assert 'sandbox_mode="danger-full-access"' in server and 'approval_policy="never"' in server


def test_worker_preserves_operator_config_paths_and_restores_agent_home(project_env, monkeypatch, tmp_path):
    _, _, _, cfg = project_env
    account = pwd.getpwuid(os.geteuid())
    monkeypatch.chdir(tmp_path)
    human_home = tmp_path / "human"
    monkeypatch.setenv("HOME", str(human_home))
    raw = yaml.safe_load(cfg.read_text())
    raw.update(mirror_root="~/checkouts", log_dir="relative-log")
    cfg.write_text(yaml.safe_dump(raw))
    config = project_cli.load_config(cfg)
    request = {"agent": account.pw_name, "human": "human", "home": str(human_home),
               "config": str(cfg), "cwd": str(tmp_path), "digest": project_cli._config_digest(config),
               "name": "Test", "apply": False, "model": None, "command": ["codex"], "sandbox": "read-only"}
    monkeypatch.setattr(project_cli.sys, "argv", ["sucoder.project_cli", json.dumps(request)])
    monkeypatch.chdir(tmp_path.parent)
    def check_config(reloaded, *unused, sandbox):
        assert reloaded.log_dir == tmp_path / "relative-log"
        assert reloaded.mirror_root == human_home / "checkouts"
        assert Path.home() == Path(account.pw_dir)
        assert sandbox == "read-only"
        return 42
    monkeypatch.setattr(project_cli, "_local_project", check_config)
    assert project_cli._agent_main() == 42
    raw.update(log_dir="a-change-during-sudo")
    cfg.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="configuration changed"):
        project_cli._agent_main()


def test_cross_account_pass_auth_fails_before_auth_mutation(project_env, monkeypatch):
    _, _, _, cfg = project_env
    raw = yaml.safe_load(cfg.read_text())
    raw.update(human_user="another-account", agent_launcher={
        "command": ["codex"], "auth": {"codex": {"mode": "apikey"}},
    })
    cfg.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(project_cli.MirrorManager, "launch_agent",
                        lambda *a, **kw: pytest.fail("attempted auth switch"))
    result = CliRunner().invoke(cli.app, ["--config", str(cfg), "project", "Example"])
    assert result.exit_code == 1
    assert "pass-backed API key" in result.output


def test_configless_apply_outside_git(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_default_config_path", lambda: tmp_path / "absent")
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    monkeypatch.setattr(project_cli, "run_project",
                        lambda cfg, *args, **kwargs: 0 if cfg.mirror_root == Path("/var/tmp/coder-mirrors") else 1)
    result = CliRunner().invoke(cli.app, ["project", "Example", "--apply"])
    assert result.exit_code == 0, (result.output, result.exception)


@pytest.mark.parametrize(("run_pwd", "full_access"), [
    (False, False), (True, False), (False, True),
], ids=["transcript", "sandboxed-pwd", "full-access"])
def test_private_project_remote_restart(project_env, run_pwd, full_access):
    """Check a fresh project server and a successor with an offline model."""
    import shutil
    import pty
    import signal
    import sys
    import time
    from sucoder.codex_remote_client import RPC, load_receipt, process_start
    from tests.codex_app_server import FakeModel

    if not shutil.which("codex"):
        pytest.skip("requires Codex")
    if run_pwd and (not shutil.which("bwrap") or subprocess.run(
            ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--unshare-user", "--", "/bin/true"],
            timeout=10).returncode):
        pytest.skip("requires a shell with one usable Bubblewrap layer")

    projects, mirrors, _, cfg = project_env
    home = projects.parent
    project = project_cli.open_project(projects, "Example")
    (project / "project.yaml").write_text("version: 1\nrepos:\n  Library: {mirror: tools}\n")
    raw = yaml.safe_load(cfg.read_text())
    # Script only the native browser approval and the attached TUI. Both app
    # servers, the remote protocol, and each turn still use the installed Codex.
    binary = home / "bin/codex"
    binary.parent.mkdir()
    binary.write_text(f"""#!{sys.executable}
import json, os, pathlib, sys
args = sys.argv[1:]
home = pathlib.Path(os.environ['CODEX_HOME'])
if args[:1] == ['login']:
    with (home / 'login-calls').open('a') as log:
        print(args[1], file=log)
    if args[1] == 'status' and not (home / 'approved').exists():
        print('Not logged in', file=sys.stderr)
        sys.exit(1)
    if args[1] == '--device-auth':
        (home / 'approved').touch()
    sys.exit(0)
if '--remote' in args:
    (home / 'attached.json').write_text(json.dumps(args))
    sys.exit(0)
os.execv({shutil.which('codex')!r}, ['codex', *args])
""")
    binary.chmod(0o755)
    raw["agent_launcher"] = {"command": [str(binary)], "codex_remote_control": "server", "launch_mode": "exec",
                             "needs_yolo": False, "accepts_inline_prompt": False}
    if full_access:
        raw["agent_launcher"]["codex_full_access"] = True
    raw["log_dir"] = str(home / "logs")
    cfg.write_text(yaml.safe_dump(raw))
    account = home / ".codex"
    account.mkdir()
    (account / "auth.json").write_text("fixture credential that must stay in the account home")
    (account / "installation_id").write_text("account-installation")
    # Relocate the passwd home lookups in this child as well as HOME so no
    # helper, project or test conversation lands in the real agent account.
    bootstrap = """
from pathlib import Path
from sucoder import cli, project_cli
project_cli._project_root = lambda user: Path.home() / "projects"
project_cli.MirrorManager._agent_home_directory = lambda self: Path.home()
project_cli._CODEX_SYSTEM_CONFIG = Path.home() / "no-system-config.toml"
cli.run_startup_checks = lambda *args, **kwargs: None
cli.app()
"""
    argv = [sys.executable, "-c", bootstrap, "--config", str(cfg), "project", "Example"]
    source_root = Path(__file__).resolve().parents[1]
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "CODEX_HOME": str(account), "NO_PROXY": "127.0.0.1"}
    state = project_cli.project_state_root(home)
    probe = mirrors / "tools" / "sandbox-probe"
    command = "/bin/pwd && printf %s writable > " + shlex.quote(str(probe))
    with FakeModel(reply_text="recorded", exec_on="PROJECT_PWD" if run_pwd else None, exec_cmd=command) as model:
        (account / "config.toml").write_text(
            ("" if full_access else 'approval_policy="never"\n') +
            'model="test"\nmodel_provider="offline"\n'
            '[features]\nplugins=false\napps=false\nenable_request_compression=false\n'
            f'[model_providers.offline]\nname="offline"\nbase_url="http://127.0.0.1:{model.port}"\nwire_api="responses"\n')
        prior_identity = None
        for attempt in ("first", "second"):
            if attempt == "second":
                raw["agent_launcher"]["codex_remote_control"] = "terminal"
                cfg.write_text(yaml.safe_dump(raw))
            with (home / (attempt + ".log")).open("w+") as log:
                master, slave = pty.openpty()
                proc = subprocess.Popen(argv, cwd=source_root, env=env, stdin=slave,
                                        stdout=log, stderr=log, start_new_session=True)
                os.close(slave)
                try:
                    deadline = time.monotonic() + 25
                    while time.monotonic() < deadline and proc.poll() is None:
                        receipts = list(state.glob("state/codex/*/*/remote.json"))
                        if receipts:
                            run = receipts[0].parent
                            receipt = load_receipt(str(run))
                            if process_start(receipt["pid"]) == receipt["start"]:
                                break
                        time.sleep(.1)
                    else:
                        log.seek(0)
                        pytest.fail("server did not register: " + log.read())
                    assert receipt["installation_id"] != prior_identity
                    prior_identity = receipt["installation_id"]
                    private = run / "home"
                    assert (private / "installation_id").read_text() == prior_identity
                    assert not (private / "auth.json").exists()
                    rpc = RPC(receipt["socket"], timeout=25)
                    try:
                        assert rpc.call("remoteControl/status/read")["installationId"] == prior_identity
                        if attempt == "first":
                            session = rpc.call("thread/start", {"cwd": str(project)})
                            tid = session["thread"]["id"]
                            original_run = run
                        else:
                            assert run == original_run
                            session = rpc.call("thread/resume", {"threadId": tid})
                            assert session["thread"]["id"] == tid and len(session["thread"]["turns"]) == 1
                        if full_access:
                            assert session["sandbox"]["type"] == "dangerFullAccess"
                            assert session["approvalPolicy"] == "never"
                        else:
                            assert session["sandbox"]["type"] == "workspaceWrite"
                            assert str(mirrors / "tools") in session["sandbox"]["writableRoots"]
                        before = model.count()
                        started = rpc.call("turn/start", {"threadId": tid, "input": [
                            {"type": "text", "text": "PROJECT_PWD " + attempt}]})
                        while True:
                            note = rpc.receive()
                            if note.get("method") == "turn/completed":
                                turn = note["params"]["turn"]
                                assert turn["id"] == started["turn"]["id"] and turn["status"] == "completed"
                                break
                        requests = model.requests_since(before)
                        if attempt == "second":
                            assert "PROJECT_PWD first" in model.user_texts(requests[0])
                        if run_pwd:
                            assert len(requests) == 2
                            outputs = [item["output"].splitlines() for item in requests[-1]["input"]
                                       if item.get("type") == "function_call_output" and item.get("call_id") == f"call_{before + 1}"]
                            assert len(outputs) == 1 and "Process exited with code 0" in outputs[0] and str(project) in outputs[0], outputs
                            assert probe.read_text() == "writable"
                    finally:
                        rpc.close()
                    assert (private / "login-calls").read_text().splitlines() == (
                        ["status", "--device-auth"] if attempt == "first" else ["status", "--device-auth", "status"])
                    # Confirm attachment, then accept the last thread. This
                    # client exits immediately; the original server stays up.
                    attach_master, attach_slave = pty.openpty()
                    try:
                        os.write(attach_master, b"y\n\n")
                        attached = subprocess.run(argv, cwd=source_root, env=env, stdin=attach_slave,
                                                  capture_output=True, timeout=15)
                        assert attached.returncode == 0, attached.stderr
                    finally:
                        os.close(attach_master)
                        os.close(attach_slave)
                    assert json.loads((private / "attached.json").read_text()) == [
                        "-c", f'sqlite_home="{run / "db"}"', "--remote", "unix://" + receipt["socket"], "resume", tid]
                    assert proc.poll() is None
                    if attempt == "first":
                        proc.terminate()
                    else:
                        # This is the new server's own terminal, independently
                        # of the extra client above. Select the native picker.
                        os.write(master, b"p\n")
                    assert proc.wait(timeout=35) == 0
                    if attempt == "second":
                        assert json.loads((private / "attached.json").read_text())[-3:] == [
                            "--remote", "unix://" + receipt["socket"], "resume"]
                    status = json.loads((run / "status.json").read_text())
                    assert status["last_generation"]["class"] == "sealed"
                    # An account-side settings edit must not replace the project's settings on reuse.
                    (account / "config.toml").write_text('model_provider="absent"\n')
                finally:
                    os.close(master)
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=5)
        assert (account / "installation_id").read_text() == "account-installation"
