"""Antigravity on Slurm, with private synthetic profiles and no provider access."""
import json
import os
from pathlib import Path
import sys

import pytest

from sucoder import dispatch, dispatch_pool as pool, dispatch_worker as worker
from tests.test_dispatch import scheduler, source
from tests.test_dispatch_cli import _help_words, _no_interactive, cli, runner
from tests.test_dispatch_pool import attached, request
from tests.test_dispatch_project import profile_file, stage_worker
from tests.test_dispatch_worker import fake_run, git, save, staged


def test_agy_dry_run_uses_native_executable_without_staging(source, monkeypatch):
    _no_interactive(monkeypatch)
    calls = scheduler(monkeypatch)
    executable = source["executable"]
    (executable.parent / "agy").symlink_to(executable)
    monkeypatch.setenv("PATH", str(executable.parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("HOME", str(executable.parent))
    for command in [("submit",), ("pool", "submit")]:
        help_text = _help_words(*command)
        assert "agy" in help_text and "auto-approve" in help_text
    result = runner.invoke(cli.app, ["dispatch", "submit", str(source["repo"]), "--agent", "agy",
        "--ref", "HEAD", "--account", "a", "--partition", "p", "--task-file", str(source["task_file"]),
        "--dry-run"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["state"] == "dry_run" and not calls
    assert not Path(report["directory"]).exists()


def test_agy_staging_selects_only_the_native_profile(source, monkeypatch, tmp_path):
    scheduler(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    profile = tmp_path / ".gemini/antigravity-cli"
    profile.mkdir(parents=True)
    (tmp_path / ".claude.json").write_text("unrelated")
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "never-forward")
    source.update(agent="agy", model="gemini-3.1-pro-high")
    report = dispatch.submit(**source)
    directory = Path(report["directory"])
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["agent"] == "agy" and manifest["requested_model"] == source["model"]
    assert manifest["source_agent_home"] == str(profile)
    assert manifest["source_claude_user_config"] is None
    assert json.loads((directory / "environment.json").read_text()) == {}
    assert worker.load_manifest(str(directory / "manifest.json")) == manifest
    assert "never-forward" not in json.dumps(report)


def test_agy_pool_stages_explicit_profile(attached, source, monkeypatch, tmp_path):
    profile = tmp_path / "profile"
    profile.mkdir()

    def launch(directory, manifest, argv, report, timeout):
        assert argv[0] == "srun"
        assert manifest["agent"] == "agy" and manifest["source_agent_home"] == str(profile)
        return report

    monkeypatch.setattr(pool, "launch_step", launch)
    pool.submit(attached, **dict(request(source), agent="agy"), source_agent_home=profile)


def test_unknown_adapters_still_refused(source, staged):
    with pytest.raises(ValueError, match="headless agent"):
        dispatch.submit(**dict(source, agent="gemini"), dry_run=True)
    staged.manifest["agent"] = "gemini"
    save(staged)
    with pytest.raises(worker.Refused, match="unsupported headless agent"):
        worker.load_manifest(str(staged.path))


@pytest.fixture
def agy(staged, tmp_path):
    profile = tmp_path / "profile"
    profile.mkdir()
    token = profile / "antigravity-oauth-token"
    token.write_text("synthetic-private-login")
    token.chmod(0o600)
    (profile / "settings.json").write_text('{"modelProvider":"gemini"}')
    (profile / "old.db").write_text("unrelated")
    staged.manifest.update(agent="agy", source_agent_home=str(profile), model="gemini-3.1-pro-high")
    executable = Path(staged.manifest["executable"])
    executable.write_text("#!" + sys.executable + "\n" + r'''
import json, os, sys, time
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    print("1.5.17")
    sys.exit(0)
args = sys.argv[1:]
for flag in ("--input-format", "--output-format"):
    assert args[args.index(flag)+1] == "stream-json"
assert args[args.index("--model")+1] == "gemini-3.1-pro-high"
assert "--disable-slash-commands" in args
assert "--dangerously-skip-permissions" in args
assert not set(args) & {"--print", "-p", "--continue", "--prompt-interactive"}
assert json.loads(args[args.index("--settings")+1])["trustedWorkspaces"] == [os.getcwd()]
assert not set(os.environ) & {"CODEX_HOME", "CLAUDE_CONFIG_DIR", "GEMINI_API_KEY", "GOOGLE_GEMINI_BASE_URL", "TMUX"}
assert Path.home().is_relative_to(Path(os.environ["SUCODER_LOCAL_ROOT"]))
profile = Path.home() / ".gemini/antigravity-cli"
token = profile / "antigravity-oauth-token"
assert token.read_text() == "synthetic-private-login" and not token.stat().st_mode & 0o077
assert not (profile / "old.db").exists() and not (profile / "settings.json").exists()
token.write_text("changed-only-here")
line, = sys.stdin.readlines()
event = json.loads(line)
assert event["event"] == "user"
text = event["message"]["content"]
assert "Initial commit:" in text and "do the task" in text and "do the task" not in repr(args)
assert "SUCODER_DISPATCH_TASK_RESULT" in text
assert Path("MESSAGES_TO_AGENT.txt").exists()
if "PROJECT_READY" in os.environ:
    assert "PROJECT RUNTIME:" in text
with (profile / "conversation_summaries.db").open("w") as f:
    f.write("not a transferable database")
    f.flush()
    time.sleep(.35)
print(json.dumps({"event": "init", "conversation_id": "fixture"}))
print(json.dumps({"event": "step_update", "step_update": {"state": "DONE"}}))
print(json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "Answer\n"}}))
''')
    save(staged)
    return staged


def test_agy_no_model_uses_native_default(agy):
    agy.manifest["model"] = None
    command = worker.command_for(agy.manifest, {}, "/local/job234/work")
    assert "--model" not in command
    assert "--dangerously-skip-permissions" in command
    assert "synthetic-private-login" not in repr(command)


def test_agy_refuses_staged_provider_credentials(agy):
    (agy.control / "environment.json").write_text('{"OPENAI_API_KEY":"wrong-account"}')
    with pytest.raises(worker.Refused, match="unsupported environment key"):
        worker.environment_for(agy.manifest, {}, str(agy.disk))


def test_agy_worker_one_private_turn(agy, tmp_path):
    stage_worker(agy, profile_file(tmp_path))
    code = fake_run(agy, {"SLURM_JOB_ID": "234", "TMUX": "discard", "GEMINI_API_KEY": "discard",
                          "GOOGLE_GEMINI_BASE_URL": "discard"})
    result = json.loads((agy.control / "result.json").read_text())
    assert code == 0, (result, (agy.control / "stderr.log").read_text())
    assert result["state"] == "succeeded" and result["agent"] == "agy"
    assert result["versions"]["native"]["version"] == "1.5.17"
    assert result["placement"]["state"] in ("verified_observations", "verified_state_files")
    assert result["preservation"]["state"] == "text_preserved"
    assert result["publication"]["state"] == "complete"
    assert result["task"]["status"] == "not_reported"
    assert (agy.control / "final.txt").read_text() == "Answer\n"
    assert (agy.control / "stdout.log").read_text().count('"event":') == 3
    assert not list(agy.control.rglob("*.db")) and not list(agy.control.rglob("antigravity-oauth-token"))
    assert (tmp_path / "profile/antigravity-oauth-token").read_text() == "synthetic-private-login"
    assert git(agy.source, "status", "--porcelain") == ""


@pytest.mark.parametrize("unsafe", ["symlink", "public"])
def test_agy_rejects_unsafe_login_seed(agy, tmp_path, unsafe):
    profile = tmp_path / "profile"
    if unsafe == "symlink":
        source_dir = tmp_path / "linked"
        source_dir.mkdir()
        (source_dir / "antigravity-oauth-token").symlink_to(profile / "antigravity-oauth-token")
        agy.manifest["source_agent_home"] = str(source_dir)
    else:
        (profile / "antigravity-oauth-token").chmod(0o644)
    with pytest.raises(worker.Refused):
        worker.seed_home(agy.manifest, {"HOME": str(tmp_path / "home")})


def test_agy_rejects_project_provider_override(agy, tmp_path):
    stage_worker(agy, profile_file(tmp_path, environment={"GEMINI_API_KEY": "unexpected-key"}))
    assert fake_run(agy, {"SLURM_JOB_ID": "234"}) == worker.EXIT_REFUSED
    result = json.loads((agy.control / "result.json").read_text())
    assert "unexpected-key" not in json.dumps(result)
    assert result["exit_code"] is None


def test_project_path_cannot_shadow_agy(agy, tmp_path):
    script = r'''set -eu
mkdir "$SUCODER_LOCAL_ROOT/tools"
touch "$SUCODER_LOCAL_ROOT/tools/agy"
printf '{"schema_version":1,"state":"ready","path_prepend":["%s/tools"]}' \
    "$SUCODER_LOCAL_ROOT" >"$SUCODER_PROJECT_RESULT"
'''
    stage_worker(agy, profile_file(tmp_path, script=script))
    assert fake_run(agy, {"SLURM_JOB_ID": "234"}) == worker.EXIT_REFUSED
    result = json.loads((agy.control / "result.json").read_text())
    assert "cannot shadow" in result["reason"]
    assert not (agy.control / "native-version.log").exists()


@pytest.mark.parametrize("data", [
    b"",
    b'{"event":"step_update"}\n',
    b'{"event":"result","result":{"status":"SUCCESS","response":"","denied_actions":[{"action":"command"}]}}\n',
    b'{"event":"result","result":{"status":"SUCCESS","response":null}}\n',
    b'{"event":"result","result":{"status":"SUCCESS","response":"answer","error":"failure"}}\n',
    b'{"event":"result","result":{"status":"SUCCESS","response":"answer"}}\n{"event":"step_update"}\n',
    b'{"event":"result","result":{"status":"SUCCESS","response":"\\ud800"}}\n',
    b'{"event":"result","result":',
    b'\xff',
])
def test_agy_requires_a_complete_terminal_response(tmp_path, data):
    log = tmp_path / "stdout.log"
    log.write_bytes(data)
    log.chmod(0o600)
    final = tmp_path / "final.txt"
    record = {"exit_code": 0, "logs": {"stdout": str(log)}, "final_path": str(final)}
    assert worker.preserve_agy(record, lambda: None)["state"] == "incomplete"
    assert not final.exists()


@pytest.mark.parametrize("status,exit_code", [("ERROR", 0), ("ERROR", 17), ("SUCCESS", 0)])
def test_agy_rejects_failed_or_duplicate_result(agy, status, exit_code):
    executable = Path(agy.manifest["executable"])
    event = json.dumps({"event": "result", "result": {"status": status, "response": "wrong"}})
    executable.write_text(executable.read_text().split("print(json.dumps")[0] +
                          "print(%r)\nsys.exit(%d)\n" % (event + ("\n" + event if status == "SUCCESS" else ""), exit_code))
    code = fake_run(agy, {"SLURM_JOB_ID": "234"})
    result = json.loads((agy.control / "result.json").read_text())
    assert result["state"] == "failed" and result["exit_code"] == exit_code
    assert code == (exit_code or worker.EXIT_PRESERVATION)
    assert not (agy.control / "final.txt").exists()
