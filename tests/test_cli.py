from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

pytest.importorskip("typer")

import typer
from typer.testing import CliRunner

from sucoder import cli
from sucoder.config import BranchPrefixes, Config, MirrorSettings
from tests.cli_output import plain_output as _plain_output

try:
    from click.shell_completion import CompletionItem as ClickCompletionItem
except (ImportError, AttributeError):  # pragma: no cover - defensive
    ClickCompletionItem = None  # type: ignore[assignment]


def _write_config(tmp_path: Path, *, skills_entry: Path) -> Path:
    human = os.environ.get("USER", "coder")
    agent = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical_repo = tmp_path / "canonical"
    canonical_repo.mkdir(exist_ok=True)

    config_content = f"""
human_user: {human}
agent_user: {agent}
agent_group: {agent}
mirror_root: {mirror_root}
mirrors:
  sample:
    canonical_repo: {canonical_repo}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {agent}
    skills:
      - {skills_entry}
"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_content, encoding="utf-8")
    return config_path


def test_mirrors_list_outputs_configured_entries(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    config_path = _write_config(tmp_path, skills_entry=skills_dir)

    result = runner.invoke(cli.app, ["--config", str(config_path), "mirrors-list"])

    assert result.exit_code == 0
    stdout = result.stdout
    assert "Mirror" in stdout
    assert "sample" in stdout
    assert str(tmp_path / "canonical") in stdout
    assert str(tmp_path / "mirrors" / "sample") in stdout


def test_nested_list_mirrors_preserves_flat_command(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    flat = runner.invoke(cli.app, ["--config", str(config_path), "mirrors-list"])
    nested = runner.invoke(cli.app, ["--config", str(config_path), "list", "mirrors"])

    assert flat.exit_code == nested.exit_code == 0
    assert nested.stdout == flat.stdout


def test_list_harnesses_shows_builtins_and_configured_default(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    with config_path.open("a", encoding="utf-8") as handle:
        handle.write(
            "    agent_launcher:\n"
            "      command: [aider]\n"
            "      model: openrouter/deepseek/deepseek-chat\n"
        )
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    result = runner.invoke(
        cli.app, ["--config", str(config_path), "list", "harnesses"],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    for harness in ("agy", "aider", "claude", "codex", "gemini", "goose", "kimi", "opencode"):
        assert harness in result.stdout
    for capability in (
        "Shell", "Files", "Skills", "MCP", "Subagents", "Providers", "Approval",
    ):
        assert capability in result.stdout
    aider_row = next(line for line in result.stdout.splitlines() if line.startswith("aider"))
    assert "suggest" in aider_row
    assert "explicit" in aider_row
    opencode_row = next(
        line for line in result.stdout.splitlines() if line.startswith("opencode")
    )
    assert "multi" in opencode_row
    assert "auto" in opencode_row
    kimi_row = next(line for line in result.stdout.splitlines() if line.startswith("kimi"))
    assert "yes" in kimi_row
    assert "auto" in kimi_row
    assert "sample" in result.stdout
    assert "openrouter/deepseek/deepseek-chat" in result.stdout


def test_list_models_shows_configured_defaults(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    with config_path.open("a", encoding="utf-8") as handle:
        handle.write(
            "    agent_launcher:\n"
            "      command: [aider]\n"
            "      model: anthropic/claude-sonnet-4\n"
        )
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    result = runner.invoke(
        cli.app, ["--config", str(config_path), "list", "models"],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert "sample" in result.stdout
    assert "aider" in result.stdout
    assert "anthropic/claude-sonnet-4" in result.stdout


def test_list_models_queries_sole_configured_provider(tmp_path, monkeypatch):
    from sucoder.executor import CommandResult

    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    with config_path.open("a", encoding="utf-8") as handle:
        handle.write(
            "credentials:\n"
            "  openrouter:\n"
            "    pass: openrouter.ai/apikey\n"
        )
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    human_calls = []

    class StubExecutor:
        def run_human(self, args, **kwargs):
            human_calls.append((list(args), kwargs))
            return CommandResult(list(args), list(args), "test-secret\nmetadata\n", "", 0)

    class StubResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps({
                "data": [
                    {"id": "moonshotai/kimi-k3", "name": "Kimi K3"},
                    {"id": "openai/gpt-5", "name": "GPT-5"},
                ]
            }).encode()

    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return StubResponse()

    monkeypatch.setattr(cli, "_build_executor", lambda *args, **kwargs: StubExecutor())
    monkeypatch.setattr(cli.urllib.request, "urlopen", fake_urlopen)

    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "list", "models", "kimi"],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert human_calls == [
        (
            ["pass", "show", "openrouter.ai/apikey"],
            {"check": False, "capture_output": True},
        )
    ]
    assert requests[0][0].full_url.endswith("/models?q=kimi")
    assert requests[0][0].get_header("Authorization") == "Bearer test-secret"
    assert requests[0][1] == 30
    assert result.stdout.strip() == "openrouter/moonshotai/kimi-k3"
    assert "test-secret" not in result.stdout


def test_list_models_rejects_harness_and_provider_together(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path), "list", "models",
            "--harness", "aider", "--provider", "openrouter",
        ],
    )

    assert result.exit_code == 2
    assert "either --harness or --provider" in result.output


def test_list_models_delegates_available_catalog_to_aider(tmp_path, monkeypatch):
    from sucoder.executor import CommandResult

    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    calls = []

    class StubExecutor:
        def run_agent(self, args, **kwargs):
            calls.append((list(args), kwargs))
            return CommandResult(list(args), list(args), "gpt-5\ngpt-5-mini\n", "", 0)

    monkeypatch.setattr(cli, "_build_executor", lambda *args, **kwargs: StubExecutor())

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path), "list", "models",
            "--harness", "aider", "gpt",
        ],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert calls == [(["aider", "--list-models", "gpt"], {"check": False, "capture_output": True})]
    assert "gpt-5-mini" in result.stdout


def test_list_models_filters_opencode_catalog(tmp_path, monkeypatch):
    from sucoder.executor import CommandResult

    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    calls = []

    class StubExecutor:
        def run_agent(self, args, **kwargs):
            calls.append((list(args), kwargs))
            return CommandResult(
                list(args), list(args),
                "openrouter/moonshotai/kimi-k3\nopenai/gpt-5\n", "", 0,
            )

    monkeypatch.setattr(cli, "_build_executor", lambda *args, **kwargs: StubExecutor())

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path), "list", "models",
            "--harness", "opencode", "kimi",
        ],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert calls == [(["opencode", "models"], {"check": False, "capture_output": True})]
    assert "openrouter/moonshotai/kimi-k3" in result.stdout
    assert "openai/gpt-5" not in result.stdout


def test_list_models_filters_kimi_configured_aliases(tmp_path, monkeypatch):
    from sucoder.executor import CommandResult

    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    calls = []

    class StubExecutor:
        def run_agent(self, args, **kwargs):
            calls.append((list(args), kwargs))
            return CommandResult(
                list(args), list(args),
                '{"providers": {}, "models": {'
                '"kimi-code/k3": {"provider": "kimi-code"},'
                '"anthropic/claude-opus": {"provider": "anthropic"}'
                '}}\n',
                "", 0,
            )

    monkeypatch.setattr(cli, "_build_executor", lambda *args, **kwargs: StubExecutor())

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path), "list", "models",
            "--harness", "kimi", "kimi",
        ],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert calls == [
        (["kimi", "provider", "list", "--json"], {"check": False, "capture_output": True})
    ]
    assert "kimi-code/k3" in result.stdout
    assert "anthropic/claude-opus" not in result.stdout


def test_list_providers_shows_pass_reference_without_resolving_it(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    with config_path.open("a", encoding="utf-8") as handle:
        handle.write(
            "credentials:\n"
            "  openrouter:\n"
            "    pass: openrouter.ai/apikey\n"
        )
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    result = runner.invoke(
        cli.app, ["--config", str(config_path), "list", "providers"],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert "openrouter" in result.stdout
    assert "https://openrouter.ai/api/v1" in result.stdout
    assert "pass:openrouter.ai/apikey" in result.stdout


def test_goose_harness_shorthand_starts_interactive_run() -> None:
    assert cli._resolve_harness_command(
        harness="goose", agent=None, agent_command=None,
    ) == ["goose", "run", "--interactive"]


@pytest.mark.parametrize("subcommand, method", [("agents-run", "launch_agent"), ("collaborate", "bootstrap")])
def test_launch_commands_forward_harness_and_model(
    tmp_path, monkeypatch, subcommand, method,
):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    calls = []

    class StubManager:
        def context_for(self, name):
            return SimpleNamespace(name=name)

        def launch_agent(self, ctx, **kwargs):
            calls.append(("launch_agent", ctx.name, kwargs))

        def bootstrap(self, ctx, **kwargs):
            calls.append(("bootstrap", ctx.name, kwargs))

    monkeypatch.setattr(cli, "_build_manager_for_mirror", lambda *args, **kwargs: StubManager())

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path), subcommand, "sample", "--no-sync",
            "--harness", "aider", "--model", "openrouter/deepseek/deepseek-chat",
        ],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert calls[0][0] == method
    assert calls[0][2]["command_override"] == ["aider"]
    assert calls[0][2]["model_override"] == "openrouter/deepseek/deepseek-chat"


@pytest.mark.parametrize("subcommand, method", [("agents-run", "launch_agent"), ("collaborate", "bootstrap")])
def test_launch_commands_forward_auth(
    tmp_path, monkeypatch, subcommand, method,
):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    calls = []

    class StubManager:
        def context_for(self, name):
            return SimpleNamespace(name=name)

        def launch_agent(self, ctx, **kwargs):
            calls.append(("launch_agent", ctx.name, kwargs))

        def bootstrap(self, ctx, **kwargs):
            calls.append(("bootstrap", ctx.name, kwargs))

    monkeypatch.setattr(cli, "_build_manager_for_mirror", lambda *args, **kwargs: StubManager())

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path), subcommand, "sample", "--no-sync",
            "--harness", "claude", "--auth", "apikey",
        ],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert calls[0][0] == method
    assert calls[0][2]["auth_override"] == "apikey"


@pytest.mark.parametrize("subcommand", ["agents-run", "collaborate"])
def test_launch_commands_forward_deprecated_codex_auth(
    tmp_path, monkeypatch, subcommand,
):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    calls = []

    class StubManager:
        def context_for(self, name):
            return SimpleNamespace(name=name)

        def launch_agent(self, ctx, **kwargs):
            calls.append(("launch_agent", ctx.name, kwargs))

        def bootstrap(self, ctx, **kwargs):
            calls.append(("bootstrap", ctx.name, kwargs))

    monkeypatch.setattr(cli, "_build_manager_for_mirror", lambda *args, **kwargs: StubManager())

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path), subcommand, "sample", "--no-sync",
            "--harness", "codex", "--codex-auth", "apikey",
        ],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    # Deprecated --codex-auth maps onto the generic auth_override.
    assert calls[0][2]["auth_override"] == "apikey"


def test_auth_rejects_unknown_mode(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path), "agents-run", "sample", "--no-sync",
            "--harness", "codex", "--auth", "oauth",
        ],
    )

    assert result.exit_code != 0
    assert "--auth must be 'subscription' or 'apikey'" in _plain_output(result)


def test_harness_and_legacy_agent_are_mutually_exclusive(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path), "agents-run", "sample",
            "--harness", "aider", "--agent", "codex",
        ],
    )

    assert result.exit_code != 0
    assert "either --harness or the legacy --agent" in _plain_output(result)


def _stub_auth_module(monkeypatch):
    import sucoder.auth as auth_mod
    from sucoder.auth import AuthStatus

    calls = {"status": [], "to_apikey": [], "to_subscription": []}
    monkeypatch.setattr(
        auth_mod, "status",
        lambda config, executor, h: (calls["status"].append(h), AuthStatus(h, "subscription", "x"))[1],
    )
    monkeypatch.setattr(
        auth_mod, "to_apikey",
        lambda config, executor, h, logger: calls["to_apikey"].append(h),
    )
    monkeypatch.setattr(
        auth_mod, "to_subscription",
        lambda config, executor, h, logger: calls["to_subscription"].append(h),
    )
    return calls


def test_auth_status_reports_both_harnesses(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    calls = _stub_auth_module(monkeypatch)

    result = runner.invoke(cli.app, ["--config", str(config_path), "auth", "status"])

    assert result.exit_code == 0, (result.output, result.exception)
    assert sorted(calls["status"]) == ["claude", "codex"]


def test_auth_apikey_uses_harness_flag(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    calls = _stub_auth_module(monkeypatch)

    result = runner.invoke(
        cli.app, ["--config", str(config_path), "auth", "apikey", "--harness", "codex"],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert calls["to_apikey"] == ["codex"]


def test_auth_subscription_uses_harness_flag(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    calls = _stub_auth_module(monkeypatch)

    result = runner.invoke(
        cli.app, ["--config", str(config_path), "auth", "subscription", "--harness", "claude"],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    assert calls["to_subscription"] == ["claude"]


def test_auth_rejects_bad_harness(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    _stub_auth_module(monkeypatch)

    result = runner.invoke(
        cli.app, ["--config", str(config_path), "auth", "apikey", "--harness", "gemini"],
    )

    assert result.exit_code != 0
    assert "--harness must be 'codex' or 'claude'" in _plain_output(result)


def test_skills_list_reports_accessible_paths(tmp_path, monkeypatch):
    runner = CliRunner()

    home_dir = tmp_path / "home"
    skills_dir = home_dir / ".sucoder" / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "orgmode").mkdir()
    (skills_dir / "SKILL.md").write_text("name: sample\n", encoding="utf-8")
    catalog = home_dir / ".sucoder" / "SKILLS.md"
    catalog.write_text("# Catalog\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    config_path = _write_config(tmp_path, skills_entry=skills_dir)

    result = runner.invoke(cli.app, ["--config", str(config_path), "skills-list"])

    assert result.exit_code == 0
    stdout = result.stdout
    assert str(skills_dir) in stdout
    assert "[OK]" in stdout
    assert "sample" in stdout or "SKILL.md" in stdout


def test_skills_list_reports_missing_path(tmp_path, monkeypatch):
    runner = CliRunner()

    home_dir = tmp_path / "home"
    skills_dir = home_dir / ".sucoder" / "skills"
    skills_dir.mkdir(parents=True)
    catalog = home_dir / ".sucoder" / "SKILLS.md"
    catalog.write_text("# Catalog\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    missing_path = tmp_path / "missing-skills"
    config_path = _write_config(tmp_path, skills_entry=missing_path)

    result = runner.invoke(cli.app, ["--config", str(config_path), "skills-list"])

    assert result.exit_code == 1
    assert "[MISSING]" in result.stdout
    assert str(missing_path) in result.stdout


def test_mirror_completion_uses_click_completion_items(tmp_path, monkeypatch):
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    ctx = SimpleNamespace(obj={}, params={"config": config_path})

    completions = cli._mirror_completion(ctx, None, "sam")

    assert completions, "Expected at least one completion candidate."
    first = completions[0]
    if ClickCompletionItem is not None:
        assert isinstance(first, ClickCompletionItem)
        assert first.value == "sample"
    else:
        assert first == "sample"


# ---------------------------------------------------------------------------
# Zero-config callback flow
# ---------------------------------------------------------------------------


def _fake_default_config(tmp_path: Path) -> Config:
    """Build a minimal Config like build_default_config would produce."""
    user = os.environ.get("USER", "testuser")
    mirror = MirrorSettings(
        name="myrepo",
        canonical_repo=tmp_path,
        mirror_name="myrepo",
        branch_prefixes=BranchPrefixes(human=user, agent="coder"),
    )
    return Config(
        human_user=user,
        agent_user="coder",
        agent_group="coder",
        mirror_root=Path("/var/tmp/coder-mirrors"),
        mirrors={"myrepo": mirror},
    )


def test_zero_config_mirrors_list(tmp_path, monkeypatch):
    """mirrors-list works without a config file when build_default_config succeeds."""
    runner = CliRunner()
    # Ensure default config path does not exist.
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    cfg = _fake_default_config(tmp_path)
    monkeypatch.setattr(cli, "build_default_config", lambda: cfg)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    result = runner.invoke(cli.app, ["mirrors-list"])
    assert result.exit_code == 0
    assert "myrepo" in result.stdout


def test_zero_config_startup_warning(tmp_path, monkeypatch):
    """In zero-config mode, startup check failures become warnings instead of errors."""
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    cfg = _fake_default_config(tmp_path)
    monkeypatch.setattr(cli, "build_default_config", lambda: cfg)

    from sucoder.startup_checks import StartupError
    monkeypatch.setattr(
        cli, "run_startup_checks",
        lambda *a, **kw: (_ for _ in ()).throw(StartupError("agent user not found")),
    )

    result = runner.invoke(cli.app, ["mirrors-list"])
    # Should NOT exit with code 2 — warning only.
    assert result.exit_code == 0
    assert "Warning" in result.output or "agent user not found" in result.output


# ---------------------------------------------------------------------------
# _resolve_mirror_name
# ---------------------------------------------------------------------------


def test_resolve_mirror_name_single(tmp_path, monkeypatch):
    """When config has exactly one mirror, omitting the name succeeds."""
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    cfg = _fake_default_config(tmp_path)
    monkeypatch.setattr(cli, "build_default_config", lambda: cfg)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    # mirrors-list doesn't take a mirror arg, so test via status which
    # does require a mirror.  It will fail at the MirrorManager level, but
    # the important thing is it gets past _resolve_mirror_name.
    result = runner.invoke(cli.app, ["status"])
    # Should not fail due to "specify one of" (mirror resolution worked).
    assert "specify one of" not in _plain_output(result)


def test_resolve_mirror_name_explicit(tmp_path, monkeypatch):
    """Explicit mirror name is passed through."""
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    cfg = _fake_default_config(tmp_path)
    monkeypatch.setattr(cli, "build_default_config", lambda: cfg)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    result = runner.invoke(cli.app, ["status", "myrepo"])
    assert "specify one of" not in _plain_output(result)


# ---------------------------------------------------------------------------
# _resolve_mirror_name – git-based auto-detection (multi-mirror configs)
# ---------------------------------------------------------------------------


def _multi_mirror_config(tmp_path: Path) -> Config:
    """Build a Config with two mirrors so the single-mirror shortcut is skipped."""
    user = os.environ.get("USER", "testuser")
    repo_a = tmp_path / "RepoA"
    repo_a.mkdir(exist_ok=True)
    repo_b = tmp_path / "RepoB"
    repo_b.mkdir(exist_ok=True)

    def _mirror(name: str, repo: Path) -> MirrorSettings:
        return MirrorSettings(
            name=name,
            canonical_repo=repo,
            mirror_name=name,
            branch_prefixes=BranchPrefixes(human=user, agent="coder"),
        )

    return Config(
        human_user=user,
        agent_user="coder",
        agent_group="coder",
        mirror_root=Path("/var/tmp/coder-mirrors"),
        mirrors={
            "repo-a": _mirror("repo-a", repo_a),
            "repo-b": _mirror("repo-b", repo_b),
        },
    )


def test_resolve_mirror_name_matches_configured_canonical(tmp_path, monkeypatch):
    """When cwd's git root matches a configured mirror's canonical_repo, use it."""
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    cfg = _multi_mirror_config(tmp_path)
    monkeypatch.setattr(cli, "build_default_config", lambda: cfg)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    # Simulate git returning the canonical_repo path of repo-b.
    target_repo = cfg.mirrors["repo-b"].canonical_repo
    monkeypatch.setattr(
        cli, "_detect_git_toplevel", lambda: target_repo,
    )

    # Use status command; it will fail at MirrorManager level but should
    # get past _resolve_mirror_name without "specify one of".
    result = runner.invoke(cli.app, ["status"])
    assert "specify one of" not in _plain_output(result)


def test_resolve_mirror_name_creates_ephemeral_for_unconfigured_repo(tmp_path, monkeypatch):
    """When cwd is a git repo not in config, an ephemeral mirror is created."""
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    cfg = _multi_mirror_config(tmp_path)
    monkeypatch.setattr(cli, "build_default_config", lambda: cfg)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    # Simulate git returning a repo that is NOT in the config.
    unconfigured_repo = tmp_path / "VESDemand"
    unconfigured_repo.mkdir()
    monkeypatch.setattr(
        cli, "_detect_git_toplevel", lambda: unconfigured_repo,
    )

    result = runner.invoke(cli.app, ["status"])
    # Should not hit the "Multiple mirrors" error.
    assert "specify one of" not in _plain_output(result)
    # The ephemeral mirror should have been injected.
    assert "VESDemand" in cfg.mirrors


def test_resolve_mirror_name_not_in_git_repo(tmp_path, monkeypatch):
    """When not in a git repo and multiple mirrors exist, show the error."""
    from sucoder.config import ConfigError as CfgError

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    cfg = _multi_mirror_config(tmp_path)
    monkeypatch.setattr(cli, "build_default_config", lambda: cfg)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    def _raise_not_git():
        raise CfgError("Not inside a git repository.")

    monkeypatch.setattr(cli, "_detect_git_toplevel", _raise_not_git)

    result = runner.invoke(cli.app, ["status"])
    assert "specify one of" in _plain_output(result).lower()


def test_resolve_mirror_name_explicit_unconfigured_matches_cwd(tmp_path, monkeypatch):
    """Regression: an explicit mirror name that isn't configured but names
    the git repo we're standing in must get an ephemeral entry — the same
    one a no-arg `collaborate` auto-creates.

    Field symptom: a no-arg `collaborate` from ~/Projects/Emu-GMM created
    the mirror and ran, but `attach Emu-GMM` (explicit) then reported
    'Mirror is not configured for remote execution' because the explicit
    path returned the name blindly and skipped ephemeral creation.
    """
    from types import SimpleNamespace

    cfg = _multi_mirror_config(tmp_path)
    repo = tmp_path / "Emu-GMM"
    repo.mkdir()
    monkeypatch.setattr(cli, "_detect_git_toplevel", lambda: repo)

    ctx = SimpleNamespace(obj={"config": cfg})
    resolved = cli._resolve_mirror_name(ctx, "Emu-GMM")

    assert resolved == "Emu-GMM"
    # The ephemeral mirror must now exist so attach/release can use it.
    assert "Emu-GMM" in cfg.mirrors
    assert cfg.mirrors["Emu-GMM"].canonical_repo == repo


def test_resolve_mirror_name_explicit_unconfigured_name_mismatch(tmp_path, monkeypatch):
    """An explicit name that does NOT match the cwd repo is returned as-is
    (no fabricated ephemeral) so downstream reports 'not configured'."""
    from types import SimpleNamespace

    cfg = _multi_mirror_config(tmp_path)
    repo = tmp_path / "SomethingElse"
    repo.mkdir()
    monkeypatch.setattr(cli, "_detect_git_toplevel", lambda: repo)

    ctx = SimpleNamespace(obj={"config": cfg})
    resolved = cli._resolve_mirror_name(ctx, "Emu-GMM")

    assert resolved == "Emu-GMM"
    # No ephemeral fabricated for a name that doesn't match the cwd repo.
    assert "Emu-GMM" not in cfg.mirrors
    assert "SomethingElse" not in cfg.mirrors


def test_attach_refuses_login_node_when_compute_unknown(tmp_path, monkeypatch):
    """Regression: `attach` on a SLURM target with a recorded job but an
    UNKNOWN compute node (and no --via-srun) must refuse, not silently
    drop the user onto the login node.

    This is the gap the earlier `slurm_job_id: null` test didn't cover:
    a job IS recorded, but `compute_node` is null and the caller didn't
    ask to join via srun.  Pre-fix this fell through the `else` branch to
    a bare login-node tmux.
    """
    from sucoder import session as session_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _slurm_config(tmp_path)

    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    # Job recorded, but compute node unknown.
    (sessions_dir / "sample--fake-slurm.yaml").write_text(
        "login_node: ln001\nslurm_job_id: 7654321\ncompute_node: null\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)

    def _no_real_ssh(*a, **kw):
        raise AssertionError("attach must bail out before exec/SSH")
    monkeypatch.setattr(os, "execvp", _no_real_ssh)

    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "attach", "sample"],
    )
    assert result.exit_code != 0
    combined = (result.stdout + (result.output or "")).lower()
    assert "compute node is unknown" in combined, combined
    assert "via-srun" in combined, combined


# ------------------------------------------------------------------
# Detach / scancel-lifecycle regressions
# ------------------------------------------------------------------


def test_slurm_timer_script_omits_scancel(monkeypatch):
    """Regression: the backstop timer must NOT auto-scancel.

    Previously the on-compute-node monitor script ran
    ``scancel $JOB`` both on tmux-startup-timeout and on tmux-session-
    gone.  Either auto-cancel turned a transient agent failure into a
    catastrophic teardown (allocation released, no reattach possible).
    User now owns the SLURM lifecycle via ``sucoder release``.

    This is a source-inspection guard: it scans the body of
    ``_start_slurm_timer`` for any bare ``scancel <something>`` line
    that would execute as a shell command at runtime.  ``scancel``
    *can* appear in user-facing warning strings (e.g. "Run
    `scancel {q_job}` to free the allocation") — those are fine
    because they're inside an ``echo``/string, not a shell statement.
    """
    # The script body now comes from ``slurm_timer.build_timer_script``;
    # inspecting ``_start_slurm_timer``'s own source would check nothing.
    # Capture what it actually ships to the node instead.
    from sucoder import slurm_timer

    rendered = []
    real_build = slurm_timer.build_timer_script

    def capture(**kw):
        script = real_build(**kw)
        rendered.append(script)
        return script

    monkeypatch.setattr(cli, "build_timer_script", capture)
    # ``_start_slurm_timer`` imports subprocess locally as ``_sp``; patch
    # the module so its ssh write/start calls are swallowed.
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, "", ""))
    session = SimpleNamespace(slurm_job_id=7, mirror_name="sample", compute_node="n0")
    control = SimpleNamespace(ssh_options=lambda **kw: [])
    cli._start_slurm_timer(session, control, control, mock.Mock())

    assert rendered, "the timer script was not rendered"
    for raw in rendered[0].splitlines():
        stripped = raw.strip()
        # Strings may *mention* scancel ("Run `scancel N` to free ..."),
        # but no line may execute it.  Stripping quoted strings and
        # comments leaves only shell code; ``startswith`` missed every
        # realistic reintroduction (``then scancel``, ``$(scancel ...)``).
        code = re.sub(r"'[^']*'|\"[^\"]*\"", "", stripped).split("#", 1)[0]
        assert "scancel" not in code, (
            "the deadline timer still emits a `scancel` shell command: "
            f"{stripped!r}.  The user owns the SLURM lifecycle; use "
            "`sucoder release` for explicit cancel."
        )
    assert "JOB=7\n" in rendered[0]


def test_salloc_timer_is_per_mirror_and_staged_atomically(monkeypatch):
    """Preserve main's atomic staging and readiness handshake (ledger 4)."""
    calls = []

    def record(argv, *a, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", record)
    session = SimpleNamespace(slurm_job_id=7, mirror_name="K Agg", compute_node="n0")
    control = SimpleNamespace(ssh_options=lambda **kw: [])
    cli._start_slurm_timer(session, control, control, mock.Mock())

    write, start = calls[0][-1], calls[1][-1]
    # The script name hashes its contents, including mirror/allocation identity.
    script = re.search(r"slurm-timer-[0-9a-f]{24}\.sh", write).group()
    assert script in start
    for cmd in (write, start):
        assert '"$HOME/.cache/sucoder/slurm-timer.sh"' not in cmd
    # Staged to a temp file, chmod'd, then renamed over the destination.
    assert 'mktemp' in write
    assert 'cat > "$tmp"' in write
    assert 'chmod 700 "$tmp"' in write
    assert 'mv "$tmp"' in write
    assert write.index('cat > "$tmp"') < write.index('mv "$tmp"')
    assert '--ensure' in start
    assert 'pkill' not in start and 'nohup' not in start


def _slurm_config(tmp_path: Path, *, with_session_jobid: bool = False) -> Path:
    """Write a config with a SLURM-backed target and (optionally) a
    saved RemoteSession for the sample mirror."""
    human = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical_repo = tmp_path / "canonical"
    canonical_repo.mkdir(exist_ok=True)

    config_content = f"""
human_user: {human}
agent_user: {human}
agent_group: {human}
mirror_root: {mirror_root}
mirrors:
  sample:
    canonical_repo: {canonical_repo}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {human}
targets:
  fake-slurm:
    gateway: gw.example.org
    transfer_host: dtn.example.org
    slurm:
      partition: test
      account: test_acct
"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_content, encoding="utf-8")
    return config_path


def test_release_command_rejects_non_slurm_target(tmp_path, monkeypatch):
    """`sucoder release` should fail clearly when the target has no
    SLURM config (nothing to release)."""
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    human = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical_repo = tmp_path / "canonical"
    canonical_repo.mkdir(exist_ok=True)

    # No remote / no slurm — pure local mirror.
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
human_user: {human}
agent_user: {human}
agent_group: {human}
mirror_root: {mirror_root}
mirrors:
  sample:
    canonical_repo: {canonical_repo}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {human}
""",
        encoding="utf-8",
    )

    result = runner.invoke(cli.app, ["--config", str(config_path), "release", "sample"])
    assert result.exit_code != 0
    combined = (result.stdout + (result.output or "") + (str(result.stderr_bytes or b""))).lower()
    assert "not configured for remote" in combined or "no slurm" in combined


def test_release_command_no_recorded_job(tmp_path, monkeypatch):
    """`sucoder release` should exit cleanly (code 0) saying nothing
    to release when no SLURM job is recorded in the session."""
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _slurm_config(tmp_path)

    # No session file written, so session.slurm_job_id is None.
    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "release", "sample"],
    )
    assert result.exit_code == 0
    combined = result.stdout + (result.output or "")
    assert "nothing to release" in combined.lower()


def test_release_scancels_via_gateway(tmp_path, monkeypatch):
    """`release` cancels the job over the GATEWAY control (round-robin ->
    a healthy login node), never dialing the mirror's pinned login node --
    so a single wedged login node can't block a release."""
    from sucoder import session as session_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _slurm_config(tmp_path)

    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    # login_node pinned to a node we must NOT dial for the scancel.
    (sessions_dir / "sample--fake-slurm.yaml").write_text(
        "login_node: ln002\nslurm_job_id: 7654321\ncompute_node: n0032\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)

    # The gateway ControlMaster "connects" without real ssh.
    monkeypatch.setattr(cli, "_connect_with_retry", lambda *a, **kw: None)

    # Capture where scancel is routed.
    captured: dict = {}
    def _fake_capture(control, host, command, **kw):
        captured["host"] = host
        captured["command"] = command
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(cli, "_run_remote_capture", _fake_capture)

    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "release", "sample", "-f"],
    )
    assert result.exit_code == 0, (result.stdout, result.exception)
    # Routed to the gateway, NOT the pinned login node.
    assert captured["host"] == "gw.example.org", captured
    assert "ln002" not in captured["host"]
    assert "scancel 7654321" in captured["command"], captured
    assert "Released SLURM job 7654321" in result.stdout

    # SLURM fields cleared; login_node retained for future attaches.
    reloaded = session_mod.RemoteSession.load("sample", target_name="fake-slurm")
    assert reloaded.slurm_job_id is None
    assert reloaded.login_node == "ln002"


def test_release_reports_gateway_scancel_failure(tmp_path, monkeypatch):
    """A non-zero scancel (SSH/auth/timeout, not 'no such job') is surfaced,
    exits non-zero, and does NOT clear the session (job may still be alive)."""
    from sucoder import session as session_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _slurm_config(tmp_path)

    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "sample--fake-slurm.yaml").write_text(
        "login_node: ln002\nslurm_job_id: 7654321\ncompute_node: n0032\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)
    monkeypatch.setattr(cli, "_connect_with_retry", lambda *a, **kw: None)
    monkeypatch.setattr(
        cli, "_run_remote_capture",
        lambda *a, **kw: SimpleNamespace(
            returncode=255, stdout="",
            stderr="kex_exchange_identification: Connection closed",
        ),
    )

    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "release", "sample", "-f"],
    )
    assert result.exit_code != 0
    combined = (
        result.stdout + (result.output or "") + str(result.stderr_bytes or b"")
    )
    assert "scancel returned 255" in combined
    # Session NOT cleared on failure.
    reloaded = session_mod.RemoteSession.load("sample", target_name="fake-slurm")
    assert reloaded.slurm_job_id == 7654321


def test_reconcile_login_node_adopts_warm_tunnel(tmp_path, monkeypatch):
    """A SLURM mirror session stuck on a stale login node adopts the warm
    tunnel session's node -- and persists it for the next command."""
    from sucoder import session as session_mod

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)

    # Warm tunnel session pinned to ln003; mirror session stuck on ln002.
    (sessions_dir / "tunnel-fake-slurm.yaml").write_text(
        "login_node: ln003\n", encoding="utf-8",
    )
    session = session_mod.RemoteSession(
        mirror_name="sample", target_name="fake-slurm", login_node="ln002",
    )
    remote = SimpleNamespace(slurm=SimpleNamespace())  # SLURM-backed
    logger = SimpleNamespace(info=lambda *a, **k: None)

    changed = cli._reconcile_login_node(remote, session, "fake-slurm", logger)
    assert changed is True
    assert session.login_node == "ln003"
    reloaded = session_mod.RemoteSession.load("sample", target_name="fake-slurm")
    assert reloaded.login_node == "ln003"


def test_reconcile_login_node_noop_for_non_slurm(tmp_path, monkeypatch):
    """Non-SLURM sessions keep their pin -- the agent tmux lives ON the
    login node, so it is not a swappable routing hop."""
    from sucoder import session as session_mod

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)
    (sessions_dir / "tunnel-fake-slurm.yaml").write_text(
        "login_node: ln003\n", encoding="utf-8",
    )
    session = session_mod.RemoteSession(
        mirror_name="sample", target_name="fake-slurm", login_node="ln002",
    )
    remote = SimpleNamespace(slurm=None)
    logger = SimpleNamespace(info=lambda *a, **k: None)

    changed = cli._reconcile_login_node(remote, session, "fake-slurm", logger)
    assert changed is False
    assert session.login_node == "ln002"


def test_reconcile_login_node_noop_without_tunnel_pin(tmp_path, monkeypatch):
    """No warm tunnel node recorded -> nothing to adopt, pin unchanged."""
    from sucoder import session as session_mod

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)
    session = session_mod.RemoteSession(
        mirror_name="sample", target_name="fake-slurm", login_node="ln002",
    )
    remote = SimpleNamespace(slurm=SimpleNamespace())
    logger = SimpleNamespace(info=lambda *a, **k: None)

    changed = cli._reconcile_login_node(remote, session, "fake-slurm", logger)
    assert changed is False
    assert session.login_node == "ln002"


def test_login_node_via_gateway(monkeypatch):
    """Probe returns the gateway mux's backend node, or '' on failure."""
    gw = SimpleNamespace(ssh_options=lambda **kw: [])
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="ln005.brc\n", stderr=""),
    )
    assert cli._login_node_via_gateway(gw, "gw.example.org") == "ln005.brc"
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=255, stdout="", stderr="boom"),
    )
    assert cli._login_node_via_gateway(gw, "gw.example.org") == ""


def _cert_config(tmp_path: Path, cert_path: Path) -> Path:
    """A SLURM config whose target carries a ``cert_file``."""
    human = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical = tmp_path / "canonical"
    canonical.mkdir(exist_ok=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
human_user: {human}
agent_user: {human}
agent_group: {human}
mirror_root: {mirror_root}
mirrors:
  sample:
    canonical_repo: {canonical}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {human}
targets:
  fake-slurm:
    gateway: gw.example.org
    transfer_host: dtn.example.org
    cert_file: {cert_path}
    slurm:
      partition: test
      account: test_acct
""",
        encoding="utf-8",
    )
    return config_path


def test_cert_command_mints(tmp_path, monkeypatch):
    """`sucoder -T <t> cert` POSTs to the CA (mocked) and writes the cert."""
    from sucoder import cert as cert_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("BRC_USER", "ligon")
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    cert_path = fake_home / ".ssh" / "ssh_certs" / "brc_cert"
    config_path = _cert_config(tmp_path, cert_path)

    # Fake the CA call (write_cert still runs for real); avoid ssh-keygen and
    # the interactive prompts.
    monkeypatch.setattr(
        cert_mod, "request_cert",
        lambda *a, **k: {
            "key_id": "kid123", "private_key": "PRIV", "public_key": "PUB",
            "signed_public_key": "SIGNED", "expires_at": "2026",
        },
    )
    monkeypatch.setattr(cli, "_cert_status", lambda cf: ("✓", "cert valid to 2026"))
    answers = iter(["1234", "567890"])
    monkeypatch.setattr(cli.typer, "prompt", lambda *a, **k: next(answers))

    result = runner.invoke(
        cli.app, ["--config", str(config_path), "-T", "fake-slurm", "cert"],
    )
    assert result.exit_code == 0, (result.stdout, result.exception)
    assert "Minted for ligon" in result.stdout
    assert "kid123" in result.stdout
    assert list(tmp_path.rglob("brc_cert-cert.pub")), "signed cert not written"


def test_cert_command_requires_cert_file(tmp_path, monkeypatch):
    """No `cert_file` on the target -> clear error, exit 2, no prompt."""
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _slurm_config(tmp_path)  # fake-slurm, no cert_file
    result = runner.invoke(
        cli.app, ["--config", str(config_path), "-T", "fake-slurm", "cert"],
    )
    assert result.exit_code == 2
    combined = (
        result.stdout + (result.output or "") + str(result.stderr_bytes or b"")
    )
    assert "cert_file" in combined


def _fake_control(**kw):
    kw.setdefault("jump_host", None)
    kw.setdefault("cert_file", "/x/brc_cert")
    kw.setdefault("is_active", lambda: False)
    return SimpleNamespace(**kw)


def _tty(is_tty):
    return SimpleNamespace(
        stdin=SimpleNamespace(isatty=lambda: is_tty),
        stdout=SimpleNamespace(isatty=lambda: is_tty),
    )


def test_noninteractive_connect_skips_cert_prompts_even_with_a_tty(monkeypatch):
    """A relay can inherit a terminal without having anyone to authenticate."""
    from sucoder import cert as cert_mod, tunnel

    monkeypatch.setattr(tunnel, "_NONINTERACTIVE", True)
    monkeypatch.setattr(cli, "sys", _tty(True))
    monkeypatch.setattr(cli, "_cert_status", lambda cf: ("⚠", "cert EXPIRED (x)"))
    monkeypatch.setattr(cli.typer, "confirm", lambda *a, **k: pytest.fail("relay asked for confirmation"))
    monkeypatch.setattr(cli.typer, "prompt", lambda *a, **k: pytest.fail("relay asked for credentials"))
    monkeypatch.setattr(cert_mod, "mint", lambda *a, **k: pytest.fail("relay tried to mint a certificate"))
    connected = []
    monkeypatch.setattr(cli, "_ensure_ssh_visible", lambda control, *a: connected.append(control))

    control = _fake_control()
    cli._connect_with_retry(control, "gateway", logger=SimpleNamespace(info=lambda *a, **k: None))

    assert connected == [control]


def test_maybe_offer_cert_mint_mints_when_stale(monkeypatch):
    """Gateway hop + cold mux + TTY + stale cert + confirm -> mint fires."""
    from sucoder import cert as cert_mod

    monkeypatch.setenv("BRC_USER", "ligon")
    monkeypatch.setattr(cli, "sys", _tty(True))
    monkeypatch.setattr(cli, "_cert_status", lambda cf: ("⚠", "cert EXPIRED (x)"))
    monkeypatch.setattr(cli.typer, "confirm", lambda *a, **k: True)
    answers = iter(["1234", "567890"])
    monkeypatch.setattr(cli.typer, "prompt", lambda *a, **k: next(answers))
    monkeypatch.setattr(cli.typer, "echo", lambda *a, **k: None)

    minted = {}
    def fake_mint(cert_file, ca_url, username, pin, otp, lifetime):
        minted.update(
            cert_file=cert_file, username=username, pin=pin, otp=otp, lifetime=lifetime,
        )
        return {"key_id": "k"}
    monkeypatch.setattr(cert_mod, "mint", fake_mint)

    cli._maybe_offer_cert_mint(_fake_control(), logger=SimpleNamespace(info=lambda *a, **k: None))
    assert minted == {
        "cert_file": "/x/brc_cert", "username": "ligon",
        "pin": "1234", "otp": "567890", "lifetime": cert_mod.DEFAULT_LIFETIME,
    }


@pytest.mark.parametrize("control_kw, tty, status, confirm", [
    ({"jump_host": "gw.example.org"}, True, ("⚠", "x"), True),   # not the gateway hop
    ({"cert_file": None}, True, ("⚠", "x"), True),               # no cert configured
    ({}, False, ("⚠", "x"), True),                               # not a TTY
    ({}, True, ("✓", "valid"), True),                            # cert still valid
    ({}, True, ("⚠", "x"), False),                               # user declines
    ({"is_active": lambda: True}, True, ("⚠", "x"), True),       # warm mux
])
def test_maybe_offer_cert_mint_skips(monkeypatch, control_kw, tty, status, confirm):
    from sucoder import cert as cert_mod

    monkeypatch.setattr(cli, "sys", _tty(tty))
    monkeypatch.setattr(cli, "_cert_status", lambda cf: status)
    monkeypatch.setattr(cli.typer, "confirm", lambda *a, **k: confirm)
    monkeypatch.setattr(cli.typer, "prompt", lambda *a, **k: "x")
    monkeypatch.setattr(cli.typer, "echo", lambda *a, **k: None)

    called = {"mint": False}
    monkeypatch.setattr(
        cert_mod, "mint",
        lambda *a, **k: called.__setitem__("mint", True) or {"key_id": "k"},
    )
    cli._maybe_offer_cert_mint(_fake_control(**control_kw), logger=SimpleNamespace(info=lambda *a, **k: None))
    assert called["mint"] is False


def test_resolve_cert_username_precedence(monkeypatch):
    """username -> $BRC_USER -> config.human_user -> getpass.getuser()."""
    cfg = SimpleNamespace(human_user="hu")

    # An explicit control user wins over everything else.
    monkeypatch.setenv("BRC_USER", "envu")
    assert cli._resolve_cert_username("ctlu", cfg) == "ctlu"

    # $BRC_USER wins over the configured human_user.
    assert cli._resolve_cert_username(None, cfg) == "envu"

    # With no control user and no env, fall back to the configured human_user.
    monkeypatch.delenv("BRC_USER", raising=False)
    assert cli._resolve_cert_username(None, cfg) == "hu"

    # No config threaded at all -> local OS user, never a crash.
    monkeypatch.setattr(cli.getpass, "getuser", lambda: "localu", raising=False)
    assert cli._resolve_cert_username(None, None) == "localu"


def test_maybe_offer_cert_mint_defaults_to_human_user(monkeypatch):
    """No control user and no $BRC_USER -> mint with config.human_user.

    Regression guard: the fallback used to call ``typer.get_current_context``
    (which does not exist -- it is a ``click`` function) and crashed with
    ``AttributeError`` before the cert could be minted.
    """
    from sucoder import cert as cert_mod

    monkeypatch.delenv("BRC_USER", raising=False)
    monkeypatch.setattr(cli, "sys", _tty(True))
    monkeypatch.setattr(cli, "_cert_status", lambda cf: ("⚠", "cert EXPIRED (x)"))
    monkeypatch.setattr(cli.typer, "confirm", lambda *a, **k: True)
    answers = iter(["1234", "567890"])
    monkeypatch.setattr(cli.typer, "prompt", lambda *a, **k: next(answers))
    monkeypatch.setattr(cli.typer, "echo", lambda *a, **k: None)

    minted = {}
    def fake_mint(cert_file, ca_url, username, pin, otp, lifetime):
        minted.update(username=username)
        return {"key_id": "k"}
    monkeypatch.setattr(cert_mod, "mint", fake_mint)

    cli._maybe_offer_cert_mint(
        _fake_control(),
        logger=SimpleNamespace(info=lambda *a, **k: None),
        config=SimpleNamespace(human_user="ligon"),
    )
    assert minted == {"username": "ligon"}


def test_attach_refuses_silent_login_node_fallback(tmp_path, monkeypatch):
    """Regression: `sucoder attach` on a SLURM target without a
    recorded SLURM job must NOT silently drop the user onto the login
    node — that masks the underlying problem (allocation died, or the
    session was never set up properly).  It must exit with a clear
    'run sucoder collaborate' message.
    """
    from sucoder import session as session_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _slurm_config(tmp_path)

    # Write a session that records a login_node but NO slurm_job_id —
    # the regression target.  Pre-fix, attach would fall through to
    # `ssh -t -J gw ln_node 'tmux attach || tmux new-session'`,
    # leaving the user in a fresh shell on the login node.
    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "sample--fake-slurm.yaml").write_text(
        "login_node: ln001\nslurm_job_id: null\ncompute_node: null\n",
        encoding="utf-8",
    )

    # Belt-and-suspenders: also patch _session_dir in case HOME isn't
    # honored by some path normalization.
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)

    # Make sure ensure_ssh_visible / SshControl don't try to actually
    # SSH anywhere.  We expect attach to bail out BEFORE the SSH
    # exec, so this is just a safety net.
    def _no_real_ssh(*a, **kw):
        raise AssertionError("attach should not reach exec/SSH path")
    monkeypatch.setattr(os, "execvp", _no_real_ssh)

    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "attach", "sample"],
    )
    assert result.exit_code != 0
    combined = result.stdout + (result.output or "")
    # Should reference SLURM and suggest collaborate.
    assert "slurm" in combined.lower(), combined
    assert "collaborate" in combined.lower(), combined


def test_attach_via_srun_uses_overlap_step(tmp_path, monkeypatch):
    """`sucoder attach --via-srun` should stop at the login node and
    join the allocation with `srun --jobid=<JOB> --overlap --pty`
    rather than SSHing directly to the compute node.  This is the
    recovery path for orphaned sessions and for clusters that block
    direct login -> compute SSH.
    """
    from sucoder import session as session_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _slurm_config(tmp_path)

    # Healthy session: login node, jobid, compute node all recorded.
    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "sample--fake-slurm.yaml").write_text(
        "login_node: ln001\nslurm_job_id: 1234567\ncompute_node: n0148\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)

    # Pretend squeue says the job is still RUNNING.
    def _fake_squeue(cmd, **kw):
        return SimpleNamespace(stdout="RUNNING\n", stderr="", returncode=0)
    monkeypatch.setattr(subprocess, "run", _fake_squeue)

    # Capture the execvp args instead of actually exec'ing ssh.
    captured: dict = {}
    def _fake_execvp(prog, argv):
        captured["prog"] = prog
        captured["argv"] = list(argv)
        raise SystemExit(0)  # halt the command cleanly
    monkeypatch.setattr(os, "execvp", _fake_execvp)

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path),
            "-T", "fake-slurm",
            "attach", "sample", "--via-srun",
        ],
    )
    # SystemExit(0) from our fake_execvp bubbles up as exit_code 0.
    assert result.exit_code == 0, (result.stdout, result.exception)

    argv = captured["argv"]
    # Single hop via gateway to the login node — NOT a two-hop jump to
    # the compute node.
    assert "-J" not in argv
    proxy = next(arg for arg in argv if arg.startswith("ProxyCommand="))
    assert "-W %h:%p gw.example.org" in proxy, argv
    # Target host is the login node, not the compute node.
    assert "ln001" in argv, argv
    assert not any("n0148" in part for part in argv), argv
    # The remote command must include `srun --jobid=1234567 --overlap --pty`
    # in front of tmux attach.
    remote_cmd = argv[-1]
    assert "srun --jobid=1234567 --overlap --pty" in remote_cmd, remote_cmd
    assert "tmux attach-session -t sucoder-sample" in remote_cmd, remote_cmd


def _confined_config(tmp_path: Path) -> Path:
    """Write a config with a ``confined`` SLURM target named fake-confined."""
    human = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical_repo = tmp_path / "canonical"
    canonical_repo.mkdir(exist_ok=True)
    config_content = f"""
human_user: {human}
agent_user: {human}
agent_group: {human}
mirror_root: {mirror_root}
mirrors:
  sample:
    canonical_repo: {canonical_repo}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {human}
targets:
  fake-confined:
    gateway: gw.example.org
    transfer_host: dtn.example.org
    mirror_root: ~/mirrors
    slurm:
      partition: savio4_htc
      account: co_carleton
      qos: carleton_htc4_normal
      cpus_per_task: 4
      mem: 16G
      confined: true
"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_content, encoding="utf-8")
    return config_path


def test_attach_confined_uses_srun_overlap_dedicated_socket(tmp_path, monkeypatch):
    """`attach` on a confined target must join via `srun --overlap` on the
    dedicated `-L` socket (so it lands INSIDE the job cgroup) and must NOT
    carry the `|| tmux new-session` fallback (which would spawn an
    unconfined orphan).  via-srun is auto-selected -- the user need not pass
    it."""
    from sucoder import session as session_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _confined_config(tmp_path)

    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "sample--fake-confined.yaml").write_text(
        "login_node: ln001\nslurm_job_id: 1234567\ncompute_node: n0148\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)

    def _fake_squeue(cmd, **kw):
        return SimpleNamespace(stdout="RUNNING\n", stderr="", returncode=0)
    monkeypatch.setattr(subprocess, "run", _fake_squeue)

    captured: dict = {}
    def _fake_execvp(prog, argv):
        captured["argv"] = list(argv)
        raise SystemExit(0)
    monkeypatch.setattr(os, "execvp", _fake_execvp)

    # NOTE: no --via-srun; confined must force it.
    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-confined", "attach", "sample"],
    )
    assert result.exit_code == 0, (result.stdout, result.exception)

    argv = captured["argv"]
    # Single hop via gateway to the login node (srun routes by jobid).
    assert "-J" not in argv
    proxy = next(arg for arg in argv if arg.startswith("ProxyCommand="))
    assert "-W %h:%p gw.example.org" in proxy, argv
    assert "ln001" in argv and not any("n0148" in p for p in argv), argv
    remote_cmd = argv[-1]
    assert "srun --jobid=1234567 --overlap --pty" in remote_cmd, remote_cmd
    # Dedicated socket + sanitized session name; attach-session only.
    assert "tmux -L sucoder-sample attach-session -t sucoder-sample" in remote_cmd, remote_cmd
    # NO new-session fallback for confined.
    assert "new-session" not in remote_cmd, remote_cmd


@pytest.mark.parametrize("via_srun", [False, True])
@pytest.mark.parametrize("outcome", [
    "ssh_failure", "scheduler_failure", "partial_failure", "timeout",
    "gone", "invalid_job", "invalid_over_failed_ssh", "RUNNING", "PENDING", "SUSPENDED",
])
def test_attach_scheduler_probe_preserves_record_and_routes_by_host(
    tmp_path, monkeypatch, via_srun, outcome,
):
    from sucoder import session as session_mod
    from sucoder.tunnel import SshControl

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "_BUSY_RETRY_DELAY", 0)
    config_path = _confined_config(tmp_path)
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)
    session = session_mod.RemoteSession(
        mirror_name="sample", target_name="fake-confined", login_node="ln001",
        slurm_job_id=1234567, compute_node="n0148",
        managed_owner={"run": "preserve-owner"}, replacement={"attempt": "preserve-attempt"},
    )
    session.save()
    # Attach may prefer a warm route, but failure must not rewrite the pin
    # or any managed-state fields in the original record.
    session_mod.RemoteSession(
        mirror_name="tunnel-fake-confined", login_node="ln002",
    ).save()
    record = sessions_dir / "sample--fake-confined.yaml"
    before = record.read_bytes()
    connections = []
    monkeypatch.setattr(cli, "_connect_with_retry", lambda control, *a, **kw: connections.append(control))
    calls = []
    error = "mux_client_request_session: session request failed: Session open refused by peer"

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        assert "squeue --job 1234567" in cmd[-1]
        assert "2>/dev/null" not in cmd[-1]
        assert kwargs["timeout"] == 20
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(cmd, 20, output=b"RUNNING\n", stderr=b"Connection closed by remote host")
        if outcome in ("ssh_failure", "partial_failure"):
            return subprocess.CompletedProcess(cmd, 255, "RUNNING\n" if outcome == "partial_failure" else "", error)
        if outcome == "scheduler_failure":
            return subprocess.CompletedProcess(cmd, 1, "", "slurm_load_jobs error: controller unavailable")
        if outcome in ("invalid_job", "invalid_over_failed_ssh"):
            rc = 255 if outcome == "invalid_over_failed_ssh" else 1
            return subprocess.CompletedProcess(cmd, rc, "", "slurm_load_jobs error: Invalid job id specified")
        return subprocess.CompletedProcess(cmd, 0, "" if outcome == "gone" else outcome + "\n", error)

    monkeypatch.setattr(subprocess, "run", fake_run)
    executed = []
    monkeypatch.setattr(os, "execvp", lambda prog, argv: executed.append(argv))
    args = ["--config", str(config_path), "-T", "fake-confined", "attach", "sample"]
    result = CliRunner().invoke(cli.app, args + (["--via-srun"] if via_srun else []))
    assert record.read_bytes() == before
    gw, ln = connections
    assert gw.gateway == "gw.example.org"
    assert ln.gateway == "ln002" and ln.jump_control is gw
    assert isinstance(ln, SshControl)
    for cmd in calls + executed:
        assert cmd[-2] == "ln002"
        assert f"ControlPath={ln.socket_path}" in cmd
        assert f"ControlPath={gw.socket_path}" not in cmd
        proxy = next(arg for arg in cmd if arg.startswith("ProxyCommand="))
        assert f"ControlPath={gw.socket_path}" in proxy
        assert "-W %h:%p gw.example.org" in proxy
        assert "-J" not in cmd
    if outcome in ("RUNNING", "PENDING"):
        assert result.exit_code == 0, result.output
        assert len(calls) == 1  # Successful fallback can still emit a mux refusal.
        assert len(executed) == 1
        assert executed[0][-1] == (
            "srun --jobid=1234567 --overlap --pty "
            "tmux -L sucoder-sample attach-session -t sucoder-sample"
        )
    else:
        assert result.exit_code == 1, result.output
        assert not executed
        if outcome in ("gone", "invalid_job"):
            assert "allocation has ended" in result.output
        elif outcome == "SUSPENDED":
            assert "not ready to attach" in result.output
            assert "allocation has ended" not in result.output
        else:
            assert "unknown/unreachable" in result.output
            assert "allocation has ended" not in result.output
            assert "sucoder -T fake-confined tunnel status" in result.output
            assert "sucoder -T fake-confined tunnel up" in result.output
            if outcome == "timeout":
                assert "timed out after 20s" in result.output
                assert "Connection closed by remote host" in result.output
            elif outcome in ("ssh_failure", "partial_failure"):
                assert error in result.output


def test_attach_unconfined_refuses_instead_of_creating_a_session(tmp_path, monkeypatch):
    """The unconfined attach uses the default socket (no `-L`) and, when the
    session is not visible, fails with a hint instead of silently starting
    a fresh `tmux new-session` (issue 59: a live server outside the job
    step's /tmp read as gone, and the fallback would mask it)."""
    from sucoder import session as session_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _slurm_config(tmp_path)
    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "sample--fake-slurm.yaml").write_text(
        "login_node: ln001\nslurm_job_id: 1234567\ncompute_node: n0148\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)

    def _fake_squeue(cmd, **kw):
        return SimpleNamespace(stdout="RUNNING\n", stderr="", returncode=0)
    monkeypatch.setattr(subprocess, "run", _fake_squeue)

    captured: dict = {}
    def _fake_execvp(prog, argv):
        captured["argv"] = list(argv)
        raise SystemExit(0)
    monkeypatch.setattr(os, "execvp", _fake_execvp)

    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "attach", "sample", "--via-srun"],
    )
    assert result.exit_code == 0, (result.stdout, result.exception)
    remote_cmd = captured["argv"][-1]
    assert remote_cmd.startswith(
        "srun --jobid=1234567 --overlap --pty tmux attach-session -t sucoder-sample || {"
    ), remote_cmd
    assert remote_cmd.endswith("exit 1; }"), remote_cmd
    assert "-L sucoder-sample" not in remote_cmd, remote_cmd
    # The only new-session is inside the quoted hint, never executed: the
    # srun prefix is kept there so the printed command lands in the job.
    assert remote_cmd.count("new-session") == 1, remote_cmd
    assert "retry without --via-srun" in remote_cmd, remote_cmd
    assert "srun --jobid=1234567 --overlap --pty tmux new-session -s sucoder-sample" in remote_cmd


def test_attach_direct_route_refusal_runs_and_starts_nothing(tmp_path, monkeypatch):
    """The direct-ssh attach's remote command is valid shell that, when the
    session is absent, prints the hint naming --via-srun and exits 1 --
    and never asks tmux for a new session."""
    from sucoder import session as session_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    config_path = _slurm_config(tmp_path)
    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "sample--fake-slurm.yaml").write_text(
        "login_node: ln001\nslurm_job_id: 1234567\ncompute_node: n0148\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)
    real_run = subprocess.run
    monkeypatch.setattr(
        subprocess, "run",
        lambda cmd, **kw: SimpleNamespace(stdout="RUNNING\n", stderr="", returncode=0),
    )

    captured: dict = {}
    def _fake_execvp(prog, argv):
        captured["argv"] = list(argv)
        raise SystemExit(0)
    monkeypatch.setattr(os, "execvp", _fake_execvp)

    result = runner.invoke(
        cli.app, ["--config", str(config_path), "-T", "fake-slurm", "attach", "sample"],
    )
    assert result.exit_code == 0, (result.stdout, result.exception)
    remote_cmd = captured["argv"][-1]
    assert captured["argv"][-2] == "n0148"
    assert "retry with --via-srun" in remote_cmd, remote_cmd

    # Run it against a tmux that logs its arguments and finds no session.
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "tmux.log"
    fake = bindir / "tmux"
    fake.write_text(f'#!/bin/sh\necho "$@" >> {log}\nexit 1\n')
    fake.chmod(0o755)
    proc = real_run(
        ["bash", "-c", remote_cmd], capture_output=True, text=True,
        env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"},
    )
    assert proc.returncode == 1
    assert "no tmux session sucoder-sample visible" in proc.stderr
    assert log.read_text().splitlines() == ["attach-session -t sucoder-sample"]


def test_attach_via_srun_rejects_non_slurm_target(tmp_path, monkeypatch):
    """`--via-srun` only makes sense for SLURM targets — refuse it on
    a plain remote target so the user doesn't think it did something
    silent."""
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    human = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical_repo = tmp_path / "canonical"
    canonical_repo.mkdir(exist_ok=True)

    # Remote target WITHOUT a slurm: stanza.
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
human_user: {human}
agent_user: {human}
agent_group: {human}
mirror_root: {mirror_root}
mirrors:
  sample:
    canonical_repo: {canonical_repo}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {human}
targets:
  plain-remote:
    gateway: gw.example.org
    transfer_host: dtn.example.org
""",
        encoding="utf-8",
    )

    # Need a session file so we get past the "no session" check and
    # reach the --via-srun validation.
    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "sample--plain-remote.yaml").write_text(
        "login_node: ln001\nslurm_job_id: null\ncompute_node: null\n",
        encoding="utf-8",
    )
    from sucoder import session as session_mod
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)

    def _no_real_ssh(*a, **kw):
        raise AssertionError("attach should not reach exec/SSH path")
    monkeypatch.setattr(os, "execvp", _no_real_ssh)

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path),
            "-T", "plain-remote",
            "attach", "sample", "--via-srun",
        ],
    )
    assert result.exit_code != 0
    combined = result.stdout + (result.output or "")
    assert "slurm" in combined.lower(), combined


def test_collaborate_applies_target_overlay(tmp_path, monkeypatch):
    """``sucoder -T <target> collaborate <mirror>`` must overlay the
    target's RemoteConfig onto the mirror settings so the bootstrap
    flow takes the remote branch.

    Regression test: typer >=0.21 stopped pushing its Context onto
    Click's global stack, so ``click.get_current_context()`` raises
    ``RuntimeError`` inside subcommand bodies.  The previous CLI code
    relied on that call to fish ``-T`` out of ``ctx.obj`` -- which
    silently dropped the overlay and routed every ``-T <target>
    collaborate`` invocation through the local executor.  The user-
    visible symptom was ``sucoder -T savio-node collaborate``
    reporting ``Mirror already exists at /home/coder/mirrors/<name>``
    (the LOCAL mirror) instead of clone/sync against the remote.

    The fix threads the typer ``ctx`` through the helper chain as
    ``cli_ctx=``.  This test pins the contract: bootstrap must
    receive ``ctx.is_remote=True`` and ``ctx.settings.remote`` set
    to the resolved target.
    """
    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    human = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical_repo = tmp_path / "canonical"
    canonical_repo.mkdir(exist_ok=True)
    # Init the canonical so prepare_canonical doesn't choke -- though
    # we short-circuit before it actually runs.
    subprocess.run(
        ["git", "init", "-b", "main", str(canonical_repo)],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(canonical_repo), "config", "user.email", "t@t"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(canonical_repo), "config", "user.name", "t"],
        check=True,
    )
    (canonical_repo / "README.md").write_text("hi\n")
    subprocess.run(
        ["git", "-C", str(canonical_repo), "add", "README.md"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(canonical_repo), "commit", "-m", "init"],
        check=True, capture_output=True,
    )

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
human_user: {human}
agent_user: {human}
agent_group: {human}
mirror_root: {mirror_root}
mirrors:
  sample:
    canonical_repo: {canonical_repo}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {human}
targets:
  plain-remote:
    gateway: gw.example.org
    transfer_host: dtn.example.org
""",
        encoding="utf-8",
    )

    # Intercept _build_manager_for_mirror after the target overlay has
    # been applied but BEFORE _build_executor establishes an SSH
    # ControlMaster (which would try to reach the fake gateway).  The
    # overlay writes the resolved RemoteConfig back to
    # ``config.mirrors[mirror_name].remote``; that's what we inspect.
    captured: dict = {}
    original_bmfm = cli._build_manager_for_mirror

    def spy_bmfm(config, logger, dry_run, mirror_name, *, cli_ctx=None):
        # Re-run the overlay logic just like the helper would do, then
        # raise before constructing a RemoteExecutor (which would dial
        # the fake gateway).
        settings = config.mirrors.get(mirror_name)
        target = cli._get_active_target(cli_ctx)
        if target is not None and settings is not None:
            from dataclasses import replace
            settings = replace(settings, remote=target)
            config.mirrors[mirror_name] = settings  # type: ignore[index]
        captured["is_remote"] = bool(settings and settings.remote)
        captured["remote_gateway"] = (
            settings.remote.gateway if settings and settings.remote else None
        )
        captured["cli_ctx_obj_target"] = (
            (cli_ctx.obj or {}).get("target") if cli_ctx else None
        )
        raise SystemExit(99)

    monkeypatch.setattr(cli, "_build_manager_for_mirror", spy_bmfm)

    result = runner.invoke(
        cli.app,
        [
            "--config", str(config_path),
            "-T", "plain-remote",
            "collaborate", "sample",
        ],
    )

    # SystemExit(99) bubbles up through the typer command wrapper.
    assert result.exit_code == 99, (result.stdout, result.exception)
    assert captured.get("cli_ctx_obj_target") is not None, (
        "Subcommand failed to forward its typer.Context to "
        f"_build_manager_for_mirror as cli_ctx=; got: {captured}"
    )
    assert captured.get("is_remote") is True, (
        "Expected `-T plain-remote collaborate` to overlay the target's "
        f"RemoteConfig onto mirror settings; got: {captured}"
    )
    assert captured.get("remote_gateway") == "gw.example.org", (
        f"Expected target overlay to apply correctly; got: {captured}"
    )


def test_ensure_slurm_node_persists_job_id_before_node_query(tmp_path, monkeypatch):
    """Regression: a granted SLURM allocation must be recorded BEFORE the
    squeue node-query.

    salloc bills from the moment the job is granted.  The historical code
    only persisted ``slurm_job_id`` *after* resolving the node via squeue,
    so a node-query failure (the original mux-refusal bug) left a
    granted-but-unrecorded 24h allocation that ``release``/``scancel``
    could not find -- a silent compute-budget leak.  This pins that the
    job id is on disk even when the node-query then fails.
    """
    import logging

    import typer

    from sucoder import session as session_mod
    from sucoder.config import RemoteConfig, SlurmConfig

    sessions = tmp_path / "sessions"
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions)

    remote = RemoteConfig(
        gateway="gw",
        transfer_host="dtn",
        slurm=SlurmConfig(partition="savio3", account="acct", time="24:00:00"),
    )
    sess = session_mod.RemoteSession(
        mirror_name="Emu-GMM", target_name="savio-node", login_node="ln003.brc",
    )

    class _FakeControl:
        def ssh_options(self, **kw):
            return []

    granted = "salloc: Granted job allocation 34688352\n"

    def fake_run(cmd, *a, **kw):
        joined = " ".join(cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
        if "salloc" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=granted)
        if "squeue --job" in joined:
            # Simulate the node-query failing (e.g. wedged mux).
            raise subprocess.CalledProcessError(
                1, cmd, stderr="Session open refused by peer",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(typer.Exit):
        cli._ensure_slurm_node(
            remote, sess, _FakeControl(), _FakeControl(), logging.getLogger("t"),
        )

    # Despite the node-query failure, the job id must be recoverable.
    reloaded = session_mod.RemoteSession.load("Emu-GMM", target_name="savio-node")
    assert reloaded.slurm_job_id == 34688352
    assert reloaded.compute_node is None


def _slurm_recovery_fixture(tmp_path, monkeypatch, *, squeue_lines):
    """Build a session stuck in the persist-before-query state.

    ``slurm_job_id`` set, ``compute_node`` None -- exactly what
    ``test_ensure_slurm_node_persists_job_id_before_node_query`` pins as
    the on-disk outcome of an interrupted allocation.  *squeue_lines* is a
    list of ``CompletedProcess``-shaped responses for successive ``squeue
    --job`` calls.  Returns ``(remote, session, run_calls)``.
    """
    from sucoder import session as session_mod
    from sucoder.config import RemoteConfig, SlurmConfig

    sessions = tmp_path / "sessions"
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions)

    remote = RemoteConfig(
        gateway="gw",
        transfer_host="dtn",
        slurm=SlurmConfig(partition="savio3", account="acct", time="24:00:00"),
    )
    sess = session_mod.RemoteSession(
        mirror_name="LSMS_Library", target_name="savio-node",
        login_node="ln003.brc", slurm_job_id=35141648,
    )
    sess.save()
    assert sess.compute_node is None

    run_calls: list = []
    pending = list(squeue_lines)

    def fake_run(cmd, *a, **kw):
        joined = " ".join(cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
        run_calls.append(joined)
        if "squeue --job" in joined:
            result = pending.pop(0) if len(pending) > 1 else pending[0]
            if isinstance(result, Exception):
                raise result
            return result
        if "salloc" in joined:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="",
                stderr="salloc: Granted job allocation 99999999\n",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    # Neither the SSH connect nor the on-node deadline timer is under test.
    monkeypatch.setattr(cli, "_connect_with_retry", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "_start_slurm_timer", lambda *a, **kw: None)
    return remote, sess, run_calls


def _ok(stdout):
    return subprocess.CompletedProcess([], 0, stdout=stdout, stderr="")


class _StubControl:
    def ssh_options(self, **kw):
        return []


def test_ensure_slurm_node_recovers_node_for_recorded_job(tmp_path, monkeypatch):
    """Regression: a job recorded WITHOUT a node must resolve, not crash.

    ``salloc`` bills on grant, so the job id is persisted before the node
    is queried; an interrupt in that window leaves ``slurm_job_id`` set and
    ``compute_node`` None.  That state used to satisfy none of the three
    gates in ``_ensure_slurm_node`` -- reuse needs a node, adopt and salloc
    need no job id -- so it fell through to ``SshControl(gateway=None)`` and
    died with ``TypeError: expected str, bytes or os.PathLike object, not
    NoneType`` from inside Popen.  Sticky: nothing cleared it, so every
    later run of that mirror crashed identically.
    """
    import logging

    remote, sess, run_calls = _slurm_recovery_fixture(
        tmp_path, monkeypatch,
        squeue_lines=[_ok("RUNNING n0123.savio3\n"), _ok("RUNNING\n")],
    )

    node, _control = cli._ensure_slurm_node(
        remote, sess, _StubControl(), _StubControl(), logging.getLogger("t"),
    )

    assert node == "n0123.savio3"
    assert not any("salloc" in c for c in run_calls), (
        "The recorded job is alive -- reallocating would LEAK it (a 24h job "
        f"`release` can no longer find).  Calls: {run_calls}"
    )

    from sucoder import session as session_mod
    reloaded = session_mod.RemoteSession.load(
        "LSMS_Library", target_name="savio-node",
    )
    assert reloaded.slurm_job_id == 35141648
    assert reloaded.compute_node == "n0123.savio3"


def test_ensure_slurm_node_reallocates_when_recorded_job_is_gone(
    tmp_path, monkeypatch,
):
    """A recorded job that has LEFT the queue is cleared, then reallocated.

    Empty output from a successful ``squeue --job`` is the one signal we
    accept as "gone" -- so the stale id is dropped and a fresh node
    allocated, rather than wedging the mirror forever.
    """
    import logging

    remote, sess, run_calls = _slurm_recovery_fixture(
        tmp_path, monkeypatch,
        squeue_lines=[
            _ok(""),                      # recovery probe: job is gone
            _ok("n0456.savio3\n"),        # post-salloc node query
        ],
    )

    node, _control = cli._ensure_slurm_node(
        remote, sess, _StubControl(), _StubControl(), logging.getLogger("t"),
    )

    assert node == "n0456.savio3"
    assert any("salloc" in c for c in run_calls)

    from sucoder import session as session_mod
    reloaded = session_mod.RemoteSession.load(
        "LSMS_Library", target_name="savio-node",
    )
    assert reloaded.slurm_job_id == 99999999
    assert reloaded.compute_node == "n0456.savio3"


def test_ensure_slurm_node_refuses_to_reallocate_over_a_pending_job(
    tmp_path, monkeypatch,
):
    """PENDING (state word, empty %N) must never be read as "gone".

    A pending job is LIVE.  Clearing its id to allocate a replacement would
    leak it.  Bail instead, leaving the id on disk for retry/`release`.
    """
    import logging

    import typer

    monkeypatch.setattr(cli.time, "sleep", lambda *_a: None)
    remote, sess, run_calls = _slurm_recovery_fixture(
        tmp_path, monkeypatch,
        squeue_lines=[_ok("PENDING\n")] * 5,
    )

    with pytest.raises(typer.Exit):
        cli._ensure_slurm_node(
            remote, sess, _StubControl(), _StubControl(), logging.getLogger("t"),
        )

    assert not any("salloc" in c for c in run_calls), (
        f"Reallocated over a live PENDING job -- that leaks it.  {run_calls}"
    )
    from sucoder import session as session_mod
    reloaded = session_mod.RemoteSession.load(
        "LSMS_Library", target_name="savio-node",
    )
    assert reloaded.slurm_job_id == 35141648, "The live job id must stay recoverable."


def test_ensure_slurm_node_keeps_job_when_node_query_errors(tmp_path, monkeypatch):
    """An ssh/squeue *failure* is not evidence the job is dead."""
    import logging

    import typer

    monkeypatch.setattr(cli.time, "sleep", lambda *_a: None)
    remote, sess, run_calls = _slurm_recovery_fixture(
        tmp_path, monkeypatch,
        squeue_lines=[
            subprocess.CompletedProcess(
                [], 255, stdout="", stderr="Session open refused by peer",
            ),
        ],
    )

    with pytest.raises(typer.Exit):
        cli._ensure_slurm_node(
            remote, sess, _StubControl(), _StubControl(), logging.getLogger("t"),
        )

    assert not any("salloc" in c for c in run_calls)
    from sucoder import session as session_mod
    reloaded = session_mod.RemoteSession.load(
        "LSMS_Library", target_name="savio-node",
    )
    assert reloaded.slurm_job_id == 35141648


@pytest.mark.parametrize("recorded_node", [None, "n0123.savio3"])
@pytest.mark.parametrize("failure", ["ssh", "timeout"])
def test_ensure_slurm_node_probe_failure_preserves_allocation(
    tmp_path, monkeypatch, capsys, recorded_node, failure,
):
    import logging

    response = (
        subprocess.TimeoutExpired("ssh", 20, stderr=b"connection stalled")
        if failure == "timeout" else
        subprocess.CompletedProcess([], 255, stdout="", stderr="Connection closed by remote host")
    )
    remote, sess, calls = _slurm_recovery_fixture(tmp_path, monkeypatch, squeue_lines=[response])
    sess.compute_node = recorded_node
    sess.save()
    record = tmp_path / "sessions" / "LSMS_Library--savio-node.yaml"
    before = record.read_bytes()
    with pytest.raises(typer.Exit) as caught:
        cli._ensure_slurm_node(remote, sess, _StubControl(), _StubControl(), logging.getLogger("t"))
    assert caught.value.exit_code == 1
    assert record.read_bytes() == before
    assert sess.slurm_job_id == 35141648 and sess.compute_node == recorded_node
    assert not any("salloc" in call or "scancel" in call for call in calls)
    output = capsys.readouterr().err
    assert "unknown/unreachable" in output
    assert "sucoder -T savio-node tunnel status" in output
    assert "sucoder -T savio-node tunnel up" in output


class _FakeSshControl:
    """Stand-in for ``SshControl`` in ``_build_executor`` tests.

    Accepts the full constructor kwarg surface (gateway, persistence
    knobs, jump host/control, extra_options, debug) and provides the few
    attributes/methods ``_build_executor`` reaches for: ``ensure``,
    ``ssh_options``, ``gateway``, and ``socket_path``.
    """

    def __init__(self, *, gateway=None, **kwargs):
        self.gateway = gateway
        self._kwargs = kwargs

    def ensure(self, logger):
        return None

    def ssh_options(self, **kwargs):
        return []

    @property
    def socket_path(self):
        return f"/tmp/sucoder-sock-{self.gateway}"


def _install_build_executor_fakes(monkeypatch, tmp_path, *, login_node="ln001.brc"):
    """Stub the SSH/session/executor layer for a ``_build_executor`` test.

    Pre-seeds a session with ``login_node`` set (so the login-node pin
    subprocess is skipped), fakes ``SshControl`` and ``_ensure_ssh_visible``,
    captures the ``RemoteExecutor`` kwargs, and spies on
    ``_ensure_slurm_node``.  Returns ``(captured, slurm_calls)`` where
    ``captured["kwargs"]`` is the RemoteExecutor kwarg dict.
    """
    from sucoder import session as session_mod
    import sucoder.tunnel as tunnel_mod
    import sucoder.executor as executor_mod

    sessions = tmp_path / "sessions"
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions)

    monkeypatch.setattr(tunnel_mod, "SshControl", _FakeSshControl)
    monkeypatch.setattr(cli, "_ensure_ssh_visible", lambda *a, **k: None)

    slurm_calls: list = []

    def spy_ensure_slurm_node(remote, session, ln_control, gw_control, logger, **kw):
        slurm_calls.append(True)
        captured["slurm_kwargs"] = dict(kw)
        # A non-confined allocation resolves a compute node and its control.
        session.slurm_job_id = 999
        session.compute_node = "n0001.savio4"
        session.save()
        return "n0001.savio4", _FakeSshControl(gateway="n0001.savio4")

    monkeypatch.setattr(cli, "_ensure_slurm_node", spy_ensure_slurm_node)

    captured: dict = {}

    class _FakeRemoteExecutor:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

    monkeypatch.setattr(executor_mod, "RemoteExecutor", _FakeRemoteExecutor)

    # Seed the session so the login node is already pinned.
    sess = session_mod.RemoteSession(
        mirror_name="sample", target_name=None, login_node=login_node,
    )
    sess.save()

    return captured, slurm_calls


def _confined_mirror_settings(tmp_path, *, confined: bool):
    from sucoder.config import RemoteConfig, SlurmConfig

    return MirrorSettings(
        name="sample",
        canonical_repo=tmp_path / "canonical",
        mirror_name="sample",
        branch_prefixes=BranchPrefixes(human="ligon", agent="coder"),
        remote=RemoteConfig(
            gateway="brc.berkeley.edu",
            transfer_host="dtn.brc.berkeley.edu",
            slurm=SlurmConfig(
                partition="savio4_htc", account="co_carleton", confined=confined,
            ),
        ),
    )


def test_build_executor_confined_skips_salloc(tmp_path, monkeypatch):
    """A ``confined`` target fuses allocate+launch into a later ``sbatch``.

    ``_build_executor`` must therefore NOT call ``_ensure_slurm_node``
    (salloc) and must return a *login-node* executor: ``is_compute_node``
    False, ``login_node`` pointing at the login node (not a compute node).
    """
    import logging

    captured, slurm_calls = _install_build_executor_fakes(monkeypatch, tmp_path)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=True)

    cli._build_executor(
        config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
    )

    assert slurm_calls == [], "confined launch must not salloc a compute node"
    kwargs = captured["kwargs"]
    assert kwargs["is_compute_node"] is False
    assert kwargs["login_node"] == "ln001.brc"
    # No compute-node ProxyCommand fallback for a login-node executor.
    assert "proxy_node" not in kwargs
    # Confined runs on NFS, never a compute-node-local mirror root.
    assert kwargs["remote_mirror_root"] == str(settings.remote.mirror_root)


def test_build_executor_confined_local_disk_is_tiering(tmp_path, monkeypatch):
    """``slurm.local_disk`` on a confined target keeps the *mirror root* on
    the shared FS (it is the durable repo and the staging area) and hands
    the local-disk root to the executor for ``_launch_confined``."""
    import logging

    captured, slurm_calls = _install_build_executor_fakes(monkeypatch, tmp_path)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=True)
    settings.remote.slurm.local_disk = "/local"

    cli._build_executor(
        config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
    )

    assert slurm_calls == []
    kwargs = captured["kwargs"]
    assert kwargs["remote_mirror_root"] == str(settings.remote.mirror_root)
    assert kwargs["local_disk_root"] == "/local"
    # Scaffolding goes through the login node: the shared mirror is reachable.
    assert kwargs.get("scaffolding_node") == "ln001.brc"


@pytest.mark.parametrize("confined", [True, False])
def test_build_executor_never_connects_to_the_dtn(tmp_path, monkeypatch, confined):
    """A launch does not touch ``transfer_host``: the DTN is for bulk data,
    and its view of the shared filesystem can wedge on its own."""
    import logging
    import sucoder.tunnel as tunnel_mod

    captured, _ = _install_build_executor_fakes(monkeypatch, tmp_path)
    hosts = []

    class _Recording(_FakeSshControl):
        def __init__(self, *, gateway=None, **kwargs):
            hosts.append(gateway)
            super().__init__(gateway=gateway, **kwargs)

    monkeypatch.setattr(tunnel_mod, "SshControl", _Recording)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=confined)

    cli._build_executor(
        config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
    )

    assert settings.remote.transfer_host not in hosts
    assert captured["kwargs"]["scaffolding_node"] == "ln001.brc"


def test_build_executor_confined_local_disk_flag_without_config(tmp_path, monkeypatch):
    """``sucoder --local-disk -T <confined>`` turns tiering on with the
    default root even when the target config says nothing about it."""
    import logging

    captured, _ = _install_build_executor_fakes(monkeypatch, tmp_path)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=True)
    assert settings.remote.slurm.local_disk is None

    cli._build_executor(
        config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
        local_disk_override=True,
    )
    kwargs = captured["kwargs"]
    assert kwargs["local_disk_root"] == "/local"
    assert kwargs["remote_mirror_root"] == str(settings.remote.mirror_root)


@pytest.mark.parametrize("cfg_root,override_root,expected", [
    (None, "/scratch/x", "/scratch/x"),       # root alone implies --local-disk
    ("/local", "/scratch/x", "/scratch/x"),   # CLI root beats config root
])
def test_build_executor_confined_local_disk_root_override(tmp_path, monkeypatch, cfg_root, override_root, expected):
    import logging

    captured, _ = _install_build_executor_fakes(monkeypatch, tmp_path)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=True)
    settings.remote.slurm.local_disk = cfg_root

    cli._build_executor(
        config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
        local_disk_root_override=override_root,
    )
    kwargs = captured["kwargs"]
    assert kwargs["local_disk_root"] == expected
    assert kwargs["remote_mirror_root"] == str(settings.remote.mirror_root)


def test_local_disk_root_flag_rejects_no_local_disk(tmp_path, monkeypatch):
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)

    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "--no-local-disk", "--local-disk-root", "/x",
         "list", "models"],
    )
    assert result.exit_code != 0
    assert "implies --local-disk" in _plain_output(result)


def test_local_disk_root_flag_reaches_build_executor(tmp_path, monkeypatch):
    """The value is normalised (trailing slash stripped) and handed to
    ``_build_executor`` as ``local_disk_root_override``; the bool flag
    stays None so config keeps its say on everything but the root."""
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    seen = {}

    def fake_build_executor(*args, **kwargs):
        seen.update(kwargs)
        raise typer.Exit(code=0)      # captured what we need; skip the command body

    monkeypatch.setattr(cli, "_build_executor", fake_build_executor)
    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "--local-disk-root", "/scratch/l/", "list", "models", "--harness", "aider"],
    )
    assert seen, f"_build_executor was never reached: {_plain_output(result)}"
    obj = seen["cli_ctx"].obj
    assert obj["local_disk_root"] == "/scratch/l"
    assert obj["local_disk"] is None
    assert cli._get_local_disk_root_override(seen["cli_ctx"]) == "/scratch/l"


def test_time_flag_reaches_build_executor(tmp_path, monkeypatch):
    """--time rides ctx.obj like its siblings, stripped, and the accessor
    reads it back for ``_build_executor``."""
    runner = CliRunner()
    config_path = _slurm_config(tmp_path)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    seen = {}

    def fake_build_executor(*args, **kwargs):
        seen.update(kwargs)
        raise typer.Exit(code=0)      # captured what we need; skip the command body

    monkeypatch.setattr(cli, "_build_executor", fake_build_executor)
    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "--time", " 5-00:00:00 ",
         "list", "models", "--harness", "aider"],
    )
    assert seen, f"_build_executor was never reached: {_plain_output(result)}"
    assert seen["cli_ctx"].obj["time_limit"] == "5-00:00:00"
    assert cli._get_time_limit_override(seen["cli_ctx"]) == "5-00:00:00"


def test_time_flag_rejects_what_sbatch_would(tmp_path, monkeypatch):
    """SLURM's own grammar, checked here rather than ten seconds later on
    the login node: minutes, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS."""
    runner = CliRunner()
    config_path = _slurm_config(tmp_path)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli, "_build_executor",
        lambda *a, **k: (_ for _ in ()).throw(typer.Exit(code=0)),
    )
    for bad in ["", "soon", "1:2:3:4", "5-", "5d"]:
        result = runner.invoke(
            cli.app,
            ["--config", str(config_path), "-T", "fake-slurm", "--time", bad,
             "list", "models"],
        )
        assert result.exit_code != 0, bad
        assert "SLURM time limit" in _plain_output(result), bad
    for good in ["120", "90:00", "36:00:00", "5-00", "5-00:00", "12-00:00:00"]:
        result = runner.invoke(
            cli.app,
            ["--config", str(config_path), "-T", "fake-slurm", "--time", good,
             "list", "models"],
        )
        assert result.exit_code == 0, (good, _plain_output(result))


def test_time_flag_needs_a_slurm_target(tmp_path, monkeypatch):
    """A wall-time request with no scheduler to send it to is a mistake
    worth stopping on, not a flag to ignore."""
    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    config_path = _write_config(tmp_path, skills_entry=skills_dir)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *args, **kwargs: None)
    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "--time", "5-00:00:00", "list", "models"],
    )
    assert result.exit_code != 0
    assert "needs a SLURM target" in _plain_output(result)


def test_build_executor_applies_time_override_before_any_request(
    tmp_path, monkeypatch, caplog,
):
    """The override lands on the target's SlurmConfig -- the object both
    request builders read -- before the salloc step runs, and says so
    once, naming what it replaced."""
    import logging
    from types import SimpleNamespace

    _install_build_executor_fakes(monkeypatch, tmp_path)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=False)
    assert settings.remote.slurm.time == "02:00:00"      # the dataclass default
    at_salloc = {}

    def spy_ensure_slurm_node(remote, session, ln_control, gw_control, logger, **kw):
        at_salloc["time"] = remote.slurm.time
        session.slurm_job_id = 999
        session.compute_node = "n0001.savio4"
        session.save()
        return "n0001.savio4", _FakeSshControl(gateway="n0001.savio4")

    monkeypatch.setattr(cli, "_ensure_slurm_node", spy_ensure_slurm_node)
    logger = logging.getLogger("t")
    with caplog.at_level(logging.INFO, logger="t"):
        cli._build_executor(
            config, logger, dry_run=False, mirror_settings=settings,
            cli_ctx=SimpleNamespace(obj={"time_limit": "5-00:00:00"}),
        )

    assert at_salloc["time"] == "5-00:00:00"
    assert settings.remote.slurm.time == "5-00:00:00"
    said = [r.getMessage() for r in caplog.records if "overrides slurm.time" in r.getMessage()]
    assert said == [
        "--time 5-00:00:00 overrides slurm.time (02:00:00) for any job this "
        "run submits."
    ]


def test_build_executor_without_time_flag_keeps_the_config_request(
    tmp_path, monkeypatch, caplog,
):
    import logging
    from types import SimpleNamespace

    _install_build_executor_fakes(monkeypatch, tmp_path)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=True)
    logger = logging.getLogger("t")
    with caplog.at_level(logging.INFO, logger="t"):
        cli._build_executor(
            config, logger, dry_run=False, mirror_settings=settings,
            cli_ctx=SimpleNamespace(obj={}),
        )
    assert settings.remote.slurm.time == "02:00:00"
    assert not [r for r in caplog.records if "overrides slurm.time" in r.getMessage()]


def test_build_executor_unconfined_local_disk_is_tiering(tmp_path, monkeypatch):
    """An unconfined (salloc) target with slurm.local_disk keeps the mirror
    root shared, hands the root to the executor, tells the allocation step
    (so the timer snapshots the clone), and still routes scaffolding via
    the login node."""
    import logging

    captured, slurm_calls = _install_build_executor_fakes(monkeypatch, tmp_path)
    settings = _confined_mirror_settings(tmp_path, confined=False)
    settings.remote.slurm.local_disk = "/local"
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")

    cli._build_executor(
        config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
    )
    assert slurm_calls and slurm_calls[-1] is True
    kwargs = captured["kwargs"]
    assert kwargs["remote_mirror_root"] == str(settings.remote.mirror_root)
    assert kwargs["local_disk_root"] == "/local"
    assert kwargs.get("scaffolding_node") == "ln001.brc", "shared mirror: scaffolding on the login node"
    assert captured.get("slurm_kwargs", {}).get("local_disk_root") == "/local"


def test_build_executor_warns_once_about_retired_local_mirror_root(tmp_path, monkeypatch, caplog):
    """A session saved by the retired all-on-/local layout names its node
    in a warning: commits there were never published to the shared mirror."""
    import logging
    from sucoder.session import RemoteSession

    captured, _ = _install_build_executor_fakes(monkeypatch, tmp_path)
    settings = _confined_mirror_settings(tmp_path, confined=False)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    sess = RemoteSession.load(settings.name, target_name=None)
    sess.remote_mirror_root = "/local/mirrors"
    sess.compute_node = "n0099.savio3"
    sess.save()

    with caplog.at_level(logging.WARNING):
        cli._build_executor(
            config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
        )
    assert captured["kwargs"]["remote_mirror_root"] == str(settings.remote.mirror_root)
    msgs = [r.getMessage() for r in caplog.records if "retired" in r.getMessage()]
    assert len(msgs) == 1 and "/local/mirrors" in msgs[0] and "n0099.savio3" in msgs[0]
    assert RemoteSession.load(settings.name, target_name=None).remote_mirror_root == str(settings.remote.mirror_root)


@pytest.mark.parametrize("local_disk_root", [None, "", "/local"])
def test_start_slurm_timer_snapshots_the_local_clone_and_retires_the_old_timer(monkeypatch, local_disk_root):
    from sucoder import slurm_timer
    rendered, ssh_cmds, builder_args = [], [], []
    real_build = slurm_timer.build_timer_script

    def capture(**kw):
        builder_args.append(kw)
        script = real_build(**kw)
        rendered.append(script)
        return script

    monkeypatch.setattr(cli, "build_timer_script", capture)

    def fake_run(argv, *a, **k):
        ssh_cmds.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    session = SimpleNamespace(slurm_job_id=7, mirror_name="sample", compute_node="n0")
    control = SimpleNamespace(ssh_options=lambda **kw: [])
    cli._start_slurm_timer(session, control, control, mock.Mock(), local_disk_root=local_disk_root)

    assert builder_args[0]["local_disk_root"] == local_disk_root
    assert builder_args[0]["codex_state_all_scopes"] == bool(local_disk_root)
    if local_disk_root:
        assert "SNAPSHOT_DIR=/local/job7/mirrors/sample\n" in rendered[0]
        assert "CODEX_STATE_ROOT=/local/job7/state/codex\n" in rendered[0]
        assert "request_codex_checkpoint() {" in rendered[0]
    else:
        assert "SNAPSHOT_DIR=''\n" in rendered[0]
        assert "request_codex_checkpoint" not in rendered[0]
    write_cmd, start_cmd = ssh_cmds[-2][-1], ssh_cmds[-1][-1]
    assert "mktemp" in write_cmd and "mv" in write_cmd
    assert "slurm-timer-" in start_cmd and "--ensure" in start_cmd
    assert "pkill" not in start_cmd


def test_build_executor_confined_no_local_disk_override_wins(tmp_path, monkeypatch):
    import logging

    captured, _ = _install_build_executor_fakes(monkeypatch, tmp_path)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=True)
    settings.remote.slurm.local_disk = "/local"

    cli._build_executor(
        config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
        local_disk_override=False,
    )
    assert "local_disk_root" not in captured["kwargs"]


def test_build_executor_unconfined_slurm_allocates(tmp_path, monkeypatch):
    """Control: an unconfined SLURM target still allocates a compute node
    and returns a compute-node executor (the salloc path is unchanged)."""
    import logging

    captured, slurm_calls = _install_build_executor_fakes(monkeypatch, tmp_path)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=False)

    cli._build_executor(
        config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
    )

    assert slurm_calls == [True], "unconfined SLURM target must salloc"
    kwargs = captured["kwargs"]
    assert kwargs["is_compute_node"] is True
    assert kwargs["login_node"] == "n0001.savio4"
    assert kwargs["proxy_node"] == "ln001.brc"


# ----------------------------------------------------------------------
# `sucoder nodes` — read-only SLURM node-availability query
# ----------------------------------------------------------------------


def _write_nodes_config(tmp_path: Path) -> Path:
    """Config with a SLURM target (`savio-node`) and a plain target."""
    human = os.environ.get("USER", "coder")
    agent = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical_repo = tmp_path / "canonical"
    canonical_repo.mkdir(exist_ok=True)
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir(exist_ok=True)

    config_content = f"""
human_user: {human}
agent_user: {agent}
agent_group: {agent}
mirror_root: {mirror_root}
targets:
  savio-node:
    gateway: hpc.example.edu
    transfer_host: dtn.example.edu
    slurm:
      partition: savio3
      account: fc_test
  plain:
    gateway: gw.example.edu
    transfer_host: dtn.example.edu
mirrors:
  sample:
    canonical_repo: {canonical_repo}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {agent}
    skills:
      - {skills_dir}
"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_content, encoding="utf-8")
    return config_path


_SINFO_AVAIL = (
    "NODELIST       STATE      CPUS(A/I/O/T)  CPU_LOAD\n"
    "n0000.savio3   idle             0/32/0/32      0.01\n"
    "n0001.savio3   mix             16/16/0/32      8.20\n"
)
_SINFO_DRAIN = (
    "REASON               USER      TIMESTAMP           NODELIST\n"
    "Lustre client hung   root      2026-06-15T09:12:00 n0123.savio3\n"
)


_SINFO_DRAIN_NONE = "REASON               USER      TIMESTAMP           NODELIST\n"


def _install_nodes_fakes(
    monkeypatch,
    *,
    avail_rc: int = 0,
    avail_stderr: str = "",
    drain_rc: int = 0,
    drain_stdout: str = _SINFO_DRAIN,
    drain_stderr: str = "",
):
    """Stub startup checks, SSH setup, and the remote sinfo runner.

    Returns a list that records each ``(host, command)`` actually sent
    to :func:`cli._run_remote_capture`.
    """
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_ensure_ssh_visible", lambda *a, **k: None)

    calls: list = []

    def fake_run(control, host, command, *, debug=False, timeout=30):
        calls.append((host, command))
        if " -R" in command:  # drain query
            return SimpleNamespace(
                returncode=drain_rc, stdout=drain_stdout, stderr=drain_stderr
            )
        return SimpleNamespace(
            returncode=avail_rc,
            stdout="" if avail_rc else _SINFO_AVAIL,
            stderr=avail_stderr,
        )

    monkeypatch.setattr(cli, "_run_remote_capture", fake_run)
    return calls


def test_nodes_defaults_partition_from_target(tmp_path, monkeypatch):
    runner = CliRunner()
    calls = _install_nodes_fakes(monkeypatch)
    cfg = _write_nodes_config(tmp_path)

    result = runner.invoke(
        cli.app, ["--config", str(cfg), "-T", "savio-node", "nodes"]
    )

    assert result.exit_code == 0, result.output
    # Partition defaulted from the target's slurm.partition, and the
    # exact columnar format is what produces the documented output.
    avail_cmd = calls[0][1]
    assert "-p savio3 " in avail_cmd and "-N" in avail_cmd
    assert '-o "%N %6t %.15C %.6O"' in avail_cmd
    assert any(" -R" in cmd for _, cmd in calls)
    assert "n0000.savio3" in result.output
    assert "n0123.savio3" in result.output  # drain section


def test_nodes_positional_overrides_partition(tmp_path, monkeypatch):
    runner = CliRunner()
    calls = _install_nodes_fakes(monkeypatch)
    cfg = _write_nodes_config(tmp_path)

    result = runner.invoke(
        cli.app,
        ["--config", str(cfg), "-T", "savio-node", "nodes", "savio3_gpu"],
    )

    assert result.exit_code == 0, result.output
    # Positional overrides the default; the target's `savio3` is unused.
    assert all("-p savio3_gpu" in cmd for _, cmd in calls)
    assert all("-p savio3 " not in cmd for _, cmd in calls)


def test_nodes_requires_target(tmp_path, monkeypatch):
    runner = CliRunner()
    _install_nodes_fakes(monkeypatch)
    cfg = _write_nodes_config(tmp_path)

    result = runner.invoke(cli.app, ["--config", str(cfg), "nodes"])

    assert result.exit_code == 2  # usage error, not a runtime failure
    assert "remote target" in result.output.lower()


def test_nodes_requires_partition_without_slurm(tmp_path, monkeypatch):
    runner = CliRunner()
    _install_nodes_fakes(monkeypatch)
    cfg = _write_nodes_config(tmp_path)

    result = runner.invoke(
        cli.app, ["--config", str(cfg), "-T", "plain", "nodes"]
    )

    assert result.exit_code == 2  # usage error, not a runtime failure
    assert "partition" in result.output.lower()


def test_nodes_surfaces_sinfo_failure(tmp_path, monkeypatch):
    runner = CliRunner()
    _install_nodes_fakes(
        monkeypatch, avail_rc=1, avail_stderr="Invalid partition name specified"
    )
    cfg = _write_nodes_config(tmp_path)

    result = runner.invoke(
        cli.app, ["--config", str(cfg), "-T", "savio-node", "nodes", "bogus"]
    )

    assert result.exit_code == 1
    assert "Invalid partition name specified" in result.output


def test_partition_re_accepts_and_rejects():
    accept = ["savio3", "savio4_htc", "savio3_gpu", "savio2_bigmem",
              "savio3,savio4_htc", "a", "P1.2"]
    reject = ["", "-N", "--help", "a b", "a;b", "a|b", "a&b", "$(x)",
              "`x`", "a'b", 'a"b', "savio3\n", "\nsavio3", ",savio3", ".savio3"]
    for p in accept:
        assert cli._PARTITION_RE.match(p), f"should accept {p!r}"
    for p in reject:
        assert not cli._PARTITION_RE.match(p), f"should reject {p!r}"


def test_nodes_reports_none_when_no_drained_nodes(tmp_path, monkeypatch):
    """`sinfo -R` header-only output must read as 'none', not a bare header."""
    runner = CliRunner()
    _install_nodes_fakes(monkeypatch, drain_stdout=_SINFO_DRAIN_NONE)
    cfg = _write_nodes_config(tmp_path)

    result = runner.invoke(
        cli.app, ["--config", str(cfg), "-T", "savio-node", "nodes"]
    )

    assert result.exit_code == 0, result.output
    assert "(none reported)" in result.output
    assert "n0123.savio3" not in result.output


def test_nodes_handles_drain_query_failure(tmp_path, monkeypatch):
    """A failed drain query must not masquerade as a healthy partition."""
    runner = CliRunner()
    _install_nodes_fakes(
        monkeypatch, drain_rc=1, drain_stdout="", drain_stderr="sinfo: error"
    )
    cfg = _write_nodes_config(tmp_path)

    result = runner.invoke(
        cli.app, ["--config", str(cfg), "-T", "savio-node", "nodes"]
    )

    # Availability succeeded, so the command still exits 0...
    assert result.exit_code == 0, result.output
    # ...but the drain failure is surfaced, not swallowed as "(none reported)".
    assert "could not query drain reasons" in result.output
    assert "(none reported)" not in result.output


def test_nodes_rejects_partition_with_metacharacters(tmp_path, monkeypatch):
    """A partition carrying shell metacharacters is rejected before any ssh."""
    runner = CliRunner()
    calls = _install_nodes_fakes(monkeypatch)
    cfg = _write_nodes_config(tmp_path)

    result = runner.invoke(
        cli.app, ["--config", str(cfg), "-T", "savio-node", "nodes", "a;rm -rf ~"]
    )

    assert result.exit_code == 2
    assert "invalid partition" in result.output.lower()
    assert calls == []  # never reached the remote


def test_nodes_rejects_option_like_partition(tmp_path, monkeypatch):
    """A `-`-prefixed value can't slip through as an sinfo flag."""
    runner = CliRunner()
    calls = _install_nodes_fakes(monkeypatch)
    cfg = _write_nodes_config(tmp_path)

    # `--` stops Typer option parsing so the value reaches the command.
    result = runner.invoke(
        cli.app, ["--config", str(cfg), "-T", "savio-node", "nodes", "--", "-N"]
    )

    assert result.exit_code == 2
    assert "invalid partition" in result.output.lower()
    assert calls == []


def test_nodes_stdout_carries_data_stderr_carries_caveat(tmp_path, monkeypatch):
    """Piping hygiene: sinfo rows go to stdout, the Lustre caveat to stderr."""
    import inspect
    from click.testing import CliRunner as ClickRunner
    from typer.main import get_command

    _install_nodes_fakes(monkeypatch)
    cfg = _write_nodes_config(tmp_path)

    # click <8.2 needs mix_stderr=False to split streams; >=8.2 splits
    # unconditionally and dropped the kwarg.
    if "mix_stderr" in inspect.signature(ClickRunner.__init__).parameters:
        runner = ClickRunner(mix_stderr=False)
    else:  # pragma: no cover - depends on installed click
        runner = ClickRunner()
    result = runner.invoke(
        get_command(cli.app),
        ["--config", str(cfg), "-T", "savio-node", "nodes"],
    )

    assert result.exit_code == 0, result.stderr
    assert "n0000.savio3" in result.stdout          # data on stdout
    assert "Lustre health" in result.stderr         # caveat on stderr
    assert "Lustre health" not in result.stdout     # ...and not polluting stdout


def test_run_remote_capture_builds_batchmode_command(monkeypatch):
    """The query reuses the mux (ControlMaster=auto) under BatchMode=yes."""

    class _Ctl:
        def ssh_options(self, **kwargs):
            return ["-o", "ControlMaster=auto", "-o", "ControlPath=/tmp/x.sock"]

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    out = cli._run_remote_capture(_Ctl(), "host.example", "sinfo -p p -R")

    cmd = captured["cmd"]
    assert cmd[0] == "ssh"
    assert "BatchMode=yes" in cmd
    assert "ControlMaster=auto" in cmd
    assert cmd[-2:] == ["host.example", "sinfo -p p -R"]
    assert captured["kwargs"].get("capture_output") is True
    assert captured["kwargs"].get("check") is False
    assert captured["kwargs"].get("timeout")  # bounded, never unbounded
    assert out.stdout == "ok"


def test_run_remote_capture_timeout_returns_124(monkeypatch):
    """A wedged tunnel is bounded and surfaced as a synthetic failure."""

    class _Ctl:
        def ssh_options(self, **kwargs):
            return ["-o", "ControlMaster=auto"]

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 1))

    monkeypatch.setattr(subprocess, "run", fake_run)

    out = cli._run_remote_capture(_Ctl(), "host", "sinfo -p p -R", timeout=2)

    assert out.returncode == 124
    assert "timed out" in out.stderr


def test_collaborate_command_error_prints_clean_message(tmp_path, monkeypatch):
    """A CommandError escaping bootstrap exits 1 with a clean message.

    Field failure: a remote `git push` died with `remote unpack failed`
    and the raw CommandError surfaced as a full Python traceback.  The
    collaborate command must render it as an error message (including
    the tail of the failing command's stderr) instead.
    """
    from sucoder.executor import CommandError, CommandResult

    runner = CliRunner()
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)

    human = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical_repo = tmp_path / "canonical"
    canonical_repo.mkdir(exist_ok=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
human_user: {human}
agent_user: {human}
agent_group: {human}
mirror_root: {mirror_root}
mirrors:
  sample:
    canonical_repo: {canonical_repo}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {human}
""",
        encoding="utf-8",
    )

    class StubManager:
        def context_for(self, name):
            return SimpleNamespace(name=name)

        def bootstrap(self, *args, **kwargs):
            raise CommandError(
                "Command failed with exit code 1: git push ln000:… --all --force",
                CommandResult(
                    ["git", "push"], ["git", "push"], "",
                    "remote: fatal: write error: Input/output error\n"
                    "error: remote unpack failed: index-pack abnormal exit\n",
                    1,
                ),
            )

    monkeypatch.setattr(
        cli, "_build_manager_for_mirror", lambda *a, **kw: StubManager(),
    )

    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "collaborate", "sample"],
    )

    assert result.exit_code == 1, (result.output, result.exception)
    # The handler converted the CommandError into a clean exit — the
    # exception reaching the runner is SystemExit, not CommandError.
    assert not isinstance(result.exception, CommandError), result.exception
    combined = result.stdout + (result.output or "")
    assert "Command failed with exit code 1" in combined
    assert "Input/output error" in combined


def test_push_and_sync_are_the_same_operation(tmp_path, monkeypatch):
    """`push` is the documented name; `sync` stays as a compatible alias.

    Guards against the two commands drifting apart: they must accept the
    same options and reach MirrorManager.sync with identical arguments.
    """
    import typer.main

    runner = CliRunner()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    config_path = _write_config(tmp_path, skills_entry=skills_dir)

    command = typer.main.get_command(cli.app)
    push_opts = {o for p in command.commands["push"].params for o in p.opts}
    sync_opts = {o for p in command.commands["sync"].params for o in p.opts}
    assert push_opts == sync_opts, (push_opts ^ sync_opts)

    calls: list = []

    class StubManager:
        def context_for(self, name):
            return SimpleNamespace(name=name)

        def sync(self, ctx, *, allow_unverified_mirror=False):
            calls.append((ctx.name, allow_unverified_mirror))

    monkeypatch.setattr(
        cli, "_build_manager_for_mirror", lambda *a, **kw: StubManager(),
    )

    for name in ("push", "sync"):
        result = runner.invoke(
            cli.app,
            ["--config", str(config_path), name, "sample",
             "--allow-unverified-mirror"],
        )
        assert result.exit_code == 0, (name, result.output, result.exception)

    assert calls == [("sample", True), ("sample", True)]


def test_push_reports_local_mirror_branches_were_not_moved(tmp_path, caplog):
    """The local path must not imply the mirror now matches canonical."""
    import logging

    from tests.test_mirror import build_manager

    manager = build_manager(tmp_path)
    ctx = manager.context_for("sample")
    manager.ensure_clone(ctx)

    with caplog.at_level(logging.INFO):
        manager.sync(ctx)

    assert any(
        "own branches were not moved" in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


def test_salloc_job_carries_the_same_name_a_confined_launch_uses(tmp_path, monkeypatch):
    """An unnamed allocation is invisible to everything that looks jobs up
    by mirror.  `sucoder sessions` filters on the `sucoder-` prefix, so an
    salloc job did not appear in it at all, and the name-keyed reuse probe
    that closed issue 19 for confined launches has nothing to match on.
    The name is sanitized identically to `confined_tmux_target`'s, or the
    two paths disagree about what a mirror is called.
    """
    import logging

    import typer

    from sucoder import session as session_mod
    from sucoder.config import RemoteConfig, SlurmConfig

    sessions = tmp_path / "sessions"
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions)

    remote = RemoteConfig(
        gateway="gw", transfer_host="dtn",
        slurm=SlurmConfig(partition="savio3", account="acct", time="24:00:00"),
    )
    sess = session_mod.RemoteSession(
        mirror_name="K Aggregators", target_name="savio-node", login_node="ln003.brc",
    )

    class _FakeControl:
        def ssh_options(self, **kw):
            return []

    seen = []

    def fake_run(cmd, *a, **kw):
        joined = " ".join(cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
        if "salloc" in joined:
            seen.append(joined)
            return subprocess.CompletedProcess(
                cmd, 0, stdout="",
                stderr="salloc: Granted job allocation 34688352\n",
            )
        if "squeue --job" in joined:
            raise subprocess.CalledProcessError(1, cmd, stderr="stop here")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(typer.Exit):
        cli._ensure_slurm_node(
            remote, sess, _FakeControl(), _FakeControl(), logging.getLogger("t"),
        )

    assert seen, "salloc was never invoked"
    # The space collapses, exactly as confined_tmux_target would render it.
    assert "--job-name=sucoder-K_Aggregators" in seen[0], seen[0]


# -- the destructive prompt's default ------------------------------------------
#
# Every other `release` test passes `-f`, so the confirmation path had no
# coverage at all: the prompt read `[y/N]` while `typer.confirm` was called
# with `default=True`, and bare Enter cancelled the allocation.  A regression
# flipping that back would otherwise pass the whole suite in silence, because
# the tests that do stub `typer.confirm` return a fixed bool and never see the
# default.

def test_prompt_yes_no_defaults_to_yes_for_the_opt_in_callers(monkeypatch):
    """MirrorManager's prompt_handler (poetry install, MCP discovery) reaches
    this with no `default`, and those are opt-in conveniences."""
    seen: dict = {}
    monkeypatch.setattr(
        cli.typer, "confirm",
        lambda msg, **kw: seen.update(kw) or True,
    )
    cli._prompt_yes_no("enable the thing?")
    assert seen["default"] is True


def test_prompt_yes_no_can_default_to_no(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(
        cli.typer, "confirm",
        lambda msg, **kw: seen.update(kw) or False,
    )
    cli._prompt_yes_no("cancel the job?", default=False)
    assert seen["default"] is False


def test_release_declines_on_a_bare_enter(tmp_path, monkeypatch):
    """Enter must NOT cancel the allocation, and nothing may be dialed."""
    from sucoder import session as session_mod

    runner = CliRunner()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    config_path = _slurm_config(tmp_path)

    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "sample--fake-slurm.yaml").write_text(
        "login_node: ln002\nslurm_job_id: 7654321\ncompute_node: n0032\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)
    monkeypatch.setattr(cli, "_connect_with_retry", lambda *a, **kw: None)

    def _must_not_run(*a, **kw):
        raise AssertionError("release dialed the cluster after declining")
    monkeypatch.setattr(cli, "_run_remote_capture", _must_not_run)

    # Bare Enter on the confirmation.
    result = runner.invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "release", "sample"],
        input="\n",
    )
    assert result.exit_code == 0, (result.stdout, result.exception)
    assert "Aborted." in result.stdout
    # The prompt must not advertise a default it does not have.
    assert "[y/N]  [Y/n]" not in result.stdout
    # And the allocation is still recorded.
    reloaded = session_mod.RemoteSession.load("sample", target_name="fake-slurm")
    assert reloaded.slurm_job_id == 7654321


# -- the pane probe's per-group mirror_root ------------------------------------
#
# `_probe_session_panes` had no tests.  It read `mirror_root` off the
# cluster's FIRST target and applied it to every group in that cluster, so
# two targets sharing a gateway but not a mirror root sent one target's WIP
# lookup at the other's path.

def _probe_fixture(monkeypatch, roots):
    """Drive _probe_session_panes over two targets on one gateway.

    *roots* maps target name -> mirror_root.  Returns the remote script the
    probe would have run.
    """
    import logging as _logging

    from sucoder import tunnel as tunnel_mod
    from sucoder.sessions_report import (
        JobRow, Report, SessionEntry, TargetGroup,
    )

    def _job(job_id):
        return JobRow(job_id=job_id, name="sucoder-M", partition="p", account="a",
                      qos="q", state="RUNNING", time_left="1:00", node="n1")

    names = sorted(roots)
    report = Report(groups=[
        TargetGroup(name=n, signature="sig", entries=[
            SessionEntry(job=_job(1000 + i), mirror=f"mir{i}", target=n),
        ])
        for i, n in enumerate(names)
    ])

    class _Slurm:
        confined = True

    class _Remote:
        def __init__(self, root):
            self.slurm = _Slurm()
            self.mirror_root = root
            self.gateway = "gw.example.org"
        def ssh_control_kwargs(self):
            return {}

    class _Config:
        targets = {n: _Remote(roots[n]) for n in names}

    class _Control:
        def __init__(self, **kw):
            pass
        def is_active(self):
            return True

    monkeypatch.setattr(tunnel_mod, "SshControl", _Control)
    sent: dict = {}

    def _fake_capture(control, host, command, **kw):
        sent["command"] = command
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_run_remote_capture", _fake_capture)
    cli._probe_session_panes(
        report, _Config(), {"gw.example.org": names}, _logging.getLogger("t"), False,
    )
    return sent.get("command", "")


def test_probe_uses_each_targets_own_mirror_root(monkeypatch):
    """Two targets, one gateway, different roots: each WIP lookup must use
    its own, not whichever target sorted first."""
    command = _probe_fixture(
        monkeypatch, {"alpha": "~/mirrors", "beta": "/scratch/mirrors"},
    )
    assert '"$HOME"/mirrors/mir0' in command, command
    assert "/scratch/mirrors/mir1" in command, command
    # The bug: beta's entry rendered under alpha's root.
    assert "/scratch/mirrors/mir0" not in command
    assert '"$HOME"/mirrors/mir1' not in command


# -- ephemeral mirrors must not collide on the sanitized token (issue #16) -----
#
# `_reject_token_collisions` runs at config load, but `_create_ephemeral_mirror`
# injects into config.mirrors afterwards, from a *directory* name -- which is
# far less constrained than a configured one. The collision is silent: the tmux
# session and socket, the staged scripts and the warn file are all keyed on the
# sanitized token.

def _ephemeral_config(mirror_names):
    from sucoder.config import BranchPrefixes, Config, MirrorSettings

    mirrors = {
        n: MirrorSettings(
            name=n,
            canonical_repo=pathlib.Path(f"/nowhere/{n}"),
            mirror_name=n,
            branch_prefixes=BranchPrefixes(human="h", agent="a"),
        )
        for n in mirror_names
    }
    cfg = Config.__new__(Config)
    cfg.mirrors = mirrors
    cfg.human_user = "h"
    cfg.agent_user = "a"
    cfg.agent_launcher = None
    cfg.skills = []
    return cfg


def test_ephemeral_mirror_refuses_a_token_collision(tmp_path):
    """`~/work/K Agg` sanitizes to `K_Agg` and would silently share a tmux
    session, socket, staged scripts and warn file with a configured `K_Agg`."""
    config = _ephemeral_config(["K_Agg"])
    toplevel = tmp_path / "K Agg"
    toplevel.mkdir()
    from sucoder.config import ConfigError

    with pytest.raises(ConfigError) as exc:
        cli._create_ephemeral_mirror(config, toplevel)
    assert "K_Agg" in str(exc.value)
    # And nothing was injected on the way out.
    assert "K Agg" not in config.mirrors


def test_ephemeral_mirror_with_no_collision_is_injected(tmp_path):
    config = _ephemeral_config(["Something-Else"])
    toplevel = tmp_path / "K Agg"
    toplevel.mkdir()
    name = cli._create_ephemeral_mirror(config, toplevel)
    assert name == "K Agg"
    assert config.mirrors["K Agg"].canonical_repo == toplevel


def test_ephemeral_mirror_does_not_collide_with_itself(tmp_path):
    """Both callers guarantee the name is not already configured; if that
    ever changed, a self-collision would block every command in the repo."""
    config = _ephemeral_config([])
    toplevel = tmp_path / "PlainName"
    toplevel.mkdir()
    assert cli._create_ephemeral_mirror(config, toplevel) == "PlainName"


# -- an unusable SSH config must not sink the whole listing --------------------
#
# `ssh_control_kwargs()` resolves a direct target through `ssh -G` and raises
# ConfigError when that config cannot be evaluated (a ControlPath ending in a
# bare `%`, say).  It was called while *building* each SshControl, outside the
# try that guards the connect, so one such target aborted `sessions` with a
# traceback -- discarding the clusters that had already answered.

def _raising_remote(gateway="gw.example.org"):
    from sucoder.config import ConfigError

    class _Remote:
        slurm = None
        mirror_root = "~/mirrors"

        def __init__(self):
            self.gateway = gateway
            self.host = gateway

        def ssh_control_kwargs(self):
            raise ConfigError("Cannot resolve direct SSH configuration for x.")

    return _Remote()


def test_pane_probe_survives_unresolvable_ssh_config(monkeypatch):
    import logging as _logging

    from sucoder.sessions_report import JobRow, Report, SessionEntry, TargetGroup

    job = JobRow(job_id=7, name="sucoder-M", partition="p", account="a", qos="q",
                 state="RUNNING", time_left="1:00", node="n1")
    report = Report(groups=[
        TargetGroup(name="alpha", signature="sig",
                    entries=[SessionEntry(job=job, mirror="mir", target="alpha")]),
    ])

    class _Config:
        targets = {"alpha": _raising_remote()}

    def _no_capture(*args, **kwargs):  # pragma: no cover -- must not be reached
        raise AssertionError("probed a target whose SSH config cannot be read")

    monkeypatch.setattr(cli, "_run_remote_capture", _no_capture)
    cli._probe_session_panes(
        report, _Config(), {"gw.example.org": ["alpha"]},
        _logging.getLogger("t"), False,
    )
    assert any("pane probe skipped" in e and "Cannot resolve" in e
               for e in report.errors), report.errors
    # An unanswered probe is not evidence: no entry is marked agent-exited.
    assert report.groups[0].entries[0].pane is None


def test_login_probe_survives_unresolvable_ssh_config(monkeypatch):
    import logging as _logging

    from sucoder.sessions_report import Report

    report = Report(groups=[])

    class _Config:
        targets = {"droplet": _raising_remote(gateway="direct.example.org")}

    def _no_capture(*args, **kwargs):  # pragma: no cover -- must not be reached
        raise AssertionError("probed a host whose SSH config cannot be read")

    monkeypatch.setattr(cli, "_run_remote_capture", _no_capture)
    cli._probe_login_sessions(
        report, _Config(), ["droplet"], _logging.getLogger("t"), False,
    )
    assert any("Cannot resolve" in e for e in report.errors), report.errors
    assert report.login_probed


# -- the warm path must not pay for a liveness probe (perf regression guard) ---
#
# is_active()'s end-to-end probe opens a real ssh session, and on a BRC login
# node a session *open* is ~10s before the command is even exec'd.  Probing
# first and then running the command paid that toll twice per host.  The work
# is BatchMode, so it is its own probe: connect only when the transport fails.

def _capture_harness(monkeypatch, results):
    """Drive _capture_over_tunnel over a scripted sequence of ssh results.

    Returns (captured_commands, connect_calls).
    """
    calls, connects = [], []
    pending = list(results)

    def _fake_capture(control, host, command, **kw):
        calls.append(command)
        return pending.pop(0)

    def _fake_connect(control, label, logger, **kw):
        connects.append(label)

    monkeypatch.setattr(cli, "_run_remote_capture", _fake_capture)
    monkeypatch.setattr(cli, "_connect_with_retry", _fake_connect)
    return calls, connects


def _done(rc, stderr=""):
    return SimpleNamespace(returncode=rc, stdout="out", stderr=stderr)


def test_warm_tunnel_runs_command_without_connecting(monkeypatch):
    import logging as _logging

    calls, connects = _capture_harness(monkeypatch, [_done(0)])
    result = cli._capture_over_tunnel(
        object(), "ln001.brc", "tmux ls", logger=_logging.getLogger("t"),
    )
    assert result.returncode == 0
    assert calls == ["tmux ls"]      # ran once
    assert connects == []            # and never opened a probe session


def test_remote_command_failure_does_not_trigger_reconnect(monkeypatch):
    """A non-zero exit from the *command* proves the tunnel works; re-authing
    on it would turn every `tmux ls` on a host with no server into a re-auth."""
    import logging as _logging

    calls, connects = _capture_harness(monkeypatch, [_done(1, "no server running")])
    result = cli._capture_over_tunnel(
        object(), "ln001.brc", "tmux ls", logger=_logging.getLogger("t"),
    )
    assert result.returncode == 1
    assert connects == []
    assert len(calls) == 1


@pytest.mark.parametrize("rc,stderr", [
    (255, "ssh: connect to host ln001.brc port 22: Connection refused"),
    (124, "timed out after 60s (wedged tunnel?)"),
    (1, "mux_client_request_session: session open refused by peer"),
])
def test_transport_failure_connects_and_retries_once(monkeypatch, rc, stderr):
    import logging as _logging

    calls, connects = _capture_harness(
        monkeypatch, [_done(rc, stderr), _done(0)],
    )
    result = cli._capture_over_tunnel(
        object(), "ln001.brc", "tmux ls", logger=_logging.getLogger("t"),
    )
    assert result.returncode == 0
    assert connects == ["ln001.brc"]   # authenticated once
    assert len(calls) == 2             # and retried exactly once


# -- login-node probes run concurrently ---------------------------------------
#
# Hosts are independent and the cost is almost all remote session setup, so
# probing them one after another made the wall time the sum rather than the
# max.  Phase 1 fans out on the warm path only; anything needing credentials
# is done serially in phase 2, so two OTP prompts can never interleave.

def _login_probe_fixture(monkeypatch, hosts, capture):
    """Drive _probe_login_sessions over *hosts*, one schedulerless target each."""
    import logging as _logging

    from sucoder import tunnel as tunnel_mod
    from sucoder.session import RemoteSession
    from sucoder.sessions_report import Report

    class _Remote:
        slurm = None
        mirror_root = "~/mirrors"

        def __init__(self, host):
            self.gateway = host
            self.host = host

        def ssh_control_kwargs(self):
            return {}

    class _Config:
        targets = {h: _Remote(h) for h in hosts}

    class _Control:
        def __init__(self, **kw):
            self.gateway = kw.get("gateway")

    monkeypatch.setattr(tunnel_mod, "SshControl", _Control)
    monkeypatch.setattr(
        RemoteSession, "login_nodes_for_target", staticmethod(lambda name: {}),
    )
    monkeypatch.setattr(cli, "_run_remote_capture", capture)

    report = Report(groups=[])
    cli._probe_login_sessions(
        report, _Config(), list(hosts), _logging.getLogger("t"), False,
    )
    return report


def test_login_probes_run_in_parallel(monkeypatch):
    """Deterministic concurrency check: every host must reach the barrier
    before any is released.  A serial sweep deadlocks it and raises."""
    import threading

    hosts = ["ln001.brc", "ln002.brc", "ln003.brc"]
    barrier = threading.Barrier(len(hosts), timeout=10)

    def _capture(control, host, command, **kw):
        barrier.wait()          # BrokenBarrierError if the sweep is serial
        return SimpleNamespace(
            returncode=0, stdout=f"sucoder-{host}\tclaude\n", stderr="",
        )

    report = _login_probe_fixture(monkeypatch, hosts, _capture)
    assert sorted(s.host for s in report.logins) == hosts
    assert [s.pane for s in report.logins] == ["claude"] * 3
    assert report.errors == []


def test_warm_login_probes_never_authenticate(monkeypatch):
    """The whole point: a reachable host costs one round trip, not a probe
    session plus a command session plus a pane session."""
    calls = []

    def _capture(control, host, command, **kw):
        calls.append(host)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def _no_connect(*args, **kwargs):  # pragma: no cover -- must not be reached
        raise AssertionError("warm host was made to authenticate")

    monkeypatch.setattr(cli, "_connect_with_retry", _no_connect)
    report = _login_probe_fixture(monkeypatch, ["ln001.brc", "ln002.brc"], _capture)
    assert sorted(calls) == ["ln001.brc", "ln002.brc"]   # one each, no more
    assert report.errors == []


def test_cold_login_probe_authenticates_serially_then_retries(monkeypatch):
    """A transport failure in the parallel sweep must be retried *after* the
    pool closes, so the credential prompt is not competing with other threads."""
    import logging as _logging
    import threading

    attempts = []
    connects = []

    def _capture(control, host, command, **kw):
        attempts.append(host)
        if attempts.count(host) == 1:
            return SimpleNamespace(
                returncode=255, stdout="", stderr="ssh: connect: Connection refused",
            )
        return SimpleNamespace(returncode=0, stdout="sucoder-x\tclaude\n", stderr="")

    def _fake_connect(control, label, logger, **kw):
        connects.append((label, threading.current_thread().name))

    monkeypatch.setattr(cli, "_connect_with_retry", _fake_connect)
    report = _login_probe_fixture(monkeypatch, ["ln001.brc"], _capture)

    assert connects and connects[0][0] == "ln001.brc"
    # The retry happens on the main thread, i.e. after the pool has closed.
    assert connects[0][1] == threading.main_thread().name
    assert attempts == ["ln001.brc", "ln001.brc"]        # warm, then retry
    assert [s.name for s in report.logins] == ["sucoder-x"]


def test_remote_capture_routes_its_fallback_through_the_jump_host(monkeypatch):
    """A jump-only login node does not resolve locally, so the fresh
    connection ssh opens when the mux refuses a session must go via the
    gateway -- otherwise a wedged mux becomes "Could not resolve hostname"
    and costs a full re-auth."""
    from sucoder.tunnel import SshControl

    gw = SshControl(gateway="hpc.brc.berkeley.edu")
    ln = SshControl(gateway="ln003.brc", jump_host="hpc.brc.berkeley.edu",
                    jump_control=gw)

    seen = {}

    def _fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", _fake_run)
    cli._run_remote_capture(ln, "ln003.brc", "tmux ls")

    joined = " ".join(seen["cmd"])
    assert "ProxyCommand=" in joined
    assert "hpc.brc.berkeley.edu" in joined
    assert str(gw.socket_path) in joined


# -- the login sweep overlaps the scheduler queries ---------------------------
#
# A login-node session has no allocation, so nothing in that sweep reads
# squeue; it was sequenced after the cluster queries only by accident of where
# the call sat.  Started first and collected last, its remote session setup
# (the dominant cost) runs *during* the scheduler queries instead of after.

def test_start_login_probes_does_not_wait_for_the_answers(monkeypatch):
    """The enabling property: starting the sweep must return immediately,
    leaving the queries in flight for the caller to get on with its work."""
    import threading

    release = threading.Event()
    started = threading.Event()

    def _capture(control, host, command, **kw):
        started.set()
        assert release.wait(timeout=10), "probe was never released"
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_run_remote_capture", _capture)

    class _Control:
        pass

    plan = cli._LoginProbes(
        probes=[("t", "ln001.brc", _Control())], errors=[], pool=None, futures=[],
    )
    live = cli._start_login_probes(plan, False)
    # Returned while the query is still running -- that is the whole point.
    assert started.wait(timeout=10)
    assert not live.futures[0].done()
    release.set()
    assert live.futures[0].result().returncode == 0
    live.pool.shutdown(wait=True)


def test_sessions_queries_login_nodes_while_squeue_is_still_running(monkeypatch):
    """Deterministic overlap check on the command itself.

    The fake squeue refuses to return until a login probe has started.  If
    `sessions` went back to sweeping the login nodes *after* the cluster
    queries, nothing would ever set that event and this deadlocks out.
    """
    import logging as _logging
    import threading

    from sucoder.session import RemoteSession

    login_started = threading.Event()

    class _Slurm:
        confined = True

    class _Remote:
        mirror_root = "~/mirrors"
        partition = account = qos = None

        def __init__(self, host, slurm):
            self.gateway = host
            self.host = host
            self.slurm = slurm

        def ssh_control_kwargs(self):
            return {}

    # One scheduler-backed target (queried with squeue) and one schedulerless
    # (swept for login-node tmux sessions).  Both are needed, or there is no
    # squeue to overlap with and the test proves nothing.
    config = SimpleNamespace(
        targets={
            "savio": _Remote("hpc.brc", _Slurm()),
            "droplet": _Remote("direct.example", None),
        },
        mirrors={},
        log_dir=None,
    )

    # Recorded and asserted on AFTER the command returns: the cluster loop
    # catches every exception into its error list, so a bare assert in here
    # would be swallowed and the test would pass regardless.
    events = []

    def _fake_squeue(control, host, command, **kw):
        events.append("squeue:start")
        login_started.wait(timeout=5)     # give the sweep room to reach the wire
        events.append("squeue:end")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def _fake_login_capture(control, host, command, **kw):
        events.append("login")
        login_started.set()
        return SimpleNamespace(returncode=0, stdout="sucoder-x\tclaude\n", stderr="")

    monkeypatch.setattr(cli, "_capture_over_tunnel", _fake_squeue)
    monkeypatch.setattr(cli, "_run_remote_capture", _fake_login_capture)
    monkeypatch.setattr(cli, "setup_logger", lambda *a, **k: _logging.getLogger("t"))
    monkeypatch.setattr(
        RemoteSession, "login_nodes_for_target", staticmethod(lambda name: {}),
    )
    monkeypatch.setattr(RemoteSession, "recorded_jobs", staticmethod(lambda: {}))
    monkeypatch.setattr(
        RemoteSession, "holders_of_job", staticmethod(lambda job_id: []),
    )

    ctx = SimpleNamespace(obj={"config": config}, params={})
    cli.sessions(ctx, fast=False, login_nodes=True, verbose=False)

    assert "login" in events and "squeue:end" in events
    # The login node was asked while squeue was still outstanding.  Sweeping
    # afterwards puts "login" last and fails here.
    assert events.index("login") < events.index("squeue:end"), events


# -- a cold start must not crawl through the login nodes ----------------------
#
# The warm sweep only helps when masters already exist.  A freshly minted
# certificate leaves none, so every host fails phase 1 fast and lands in the
# reconnect path -- which connected them one at a time.  The gateway is the
# only hop that can prompt (and the only one that can earn "Too many
# authentication failures" if raced), so it goes first, alone; the nodes
# behind it are publickey hops through its live mux and go together.

def test_cold_login_connects_gateway_once_then_nodes_in_parallel(monkeypatch):
    import threading

    order = []
    order_lock = threading.Lock()
    hosts = ["ln001.brc", "ln002.brc", "ln003.brc"]
    barrier = threading.Barrier(len(hosts), timeout=10)

    class _Gateway:
        gateway = "hpc.brc"
        jump_control = None

    gw = _Gateway()

    class _Node:
        def __init__(self, host):
            self.gateway = host
            self.jump_control = gw

    pending = [(i, "savio", h, _Node(h)) for i, h in enumerate(hosts)]

    def _fake_connect(control, label, logger, **kw):
        with order_lock:
            order.append(label)
        if control is not gw:
            # Every node must be connecting at once; serial trips the barrier.
            barrier.wait()

    monkeypatch.setattr(cli, "_connect_with_retry", _fake_connect)
    monkeypatch.setattr(
        cli, "_run_remote_capture",
        lambda control, host, command, **kw: SimpleNamespace(
            returncode=0, stdout="", stderr="",
        ),
    )

    cli._open_login_gateways(pending, None, None)
    out = cli._reconnect_login_probes(pending, None, None, False)

    assert order[0] == "hpc.brc"            # gateway before anything else
    assert order.count("hpc.brc") == 1      # and authenticated once, not per node
    assert sorted(order[1:]) == hosts
    assert not any(isinstance(v, Exception) for v in out.values()), out


def test_unreachable_login_host_does_not_sink_the_others(monkeypatch):
    """One host's raise is carried, not thrown: the rest still answer."""
    class _Node:
        jump_control = None

        def __init__(self, host):
            self.gateway = host

    pending = [(0, "t", "good.example", _Node("good.example")),
               (1, "t", "bad.example", _Node("bad.example"))]

    def _fake_connect(control, label, logger, **kw):
        if label == "bad.example":
            raise RuntimeError("host is down")

    monkeypatch.setattr(cli, "_connect_with_retry", _fake_connect)
    monkeypatch.setattr(
        cli, "_run_remote_capture",
        lambda control, host, command, **kw: SimpleNamespace(
            returncode=0, stdout="", stderr="",
        ),
    )
    out = cli._reconnect_login_probes(pending, None, None, False)
    assert out[0].returncode == 0
    assert isinstance(out[1], Exception)


def test_no_login_nodes_flag_skips_the_sweep_without_claiming_absence(monkeypatch):
    """Skipping must leave `login_probed` False, so the report says "not
    inspected" rather than "no sessions" -- a claim the sweep never made."""
    import logging as _logging

    from sucoder.session import RemoteSession

    touched = []

    class _Remote:
        mirror_root = "~/mirrors"
        partition = account = qos = None
        slurm = None

        def __init__(self, host):
            self.gateway = host
            self.host = host

        def ssh_control_kwargs(self):
            return {}

    config = SimpleNamespace(
        targets={"droplet": _Remote("direct.example")}, mirrors={}, log_dir=None,
    )
    monkeypatch.setattr(
        cli, "_run_remote_capture",
        lambda *a, **kw: touched.append(a) or SimpleNamespace(
            returncode=0, stdout="", stderr="",
        ),
    )
    monkeypatch.setattr(cli, "setup_logger", lambda *a, **k: _logging.getLogger("t"))
    monkeypatch.setattr(
        RemoteSession, "login_nodes_for_target", staticmethod(lambda name: {}),
    )
    monkeypatch.setattr(RemoteSession, "recorded_jobs", staticmethod(lambda: {}))
    monkeypatch.setattr(
        RemoteSession, "holders_of_job", staticmethod(lambda job_id: []),
    )

    ctx = SimpleNamespace(obj={"config": config}, params={})
    cli.sessions(ctx, fast=False, login_nodes=False, verbose=False)
    assert touched == []          # nothing was asked of any login node


# ---------------------------------------------------------------------------
# One session channel at a time (BRC sshd sets MaxSessions 1)
# ---------------------------------------------------------------------------


def test_a_refused_session_is_retried_not_reconnected(monkeypatch):
    """``Session open refused by peer`` means the master's one session slot
    is taken --- by another thread, another sucoder, an attached agent.  It
    used to fall through to `_capture_over_tunnel`'s reconnect: minutes of
    backoff, possibly an OTP, to recover from a busy signal that clears in
    under a second."""
    results = [
        SimpleNamespace(
            returncode=255, stdout="",
            stderr="mux_client_request_session: session request failed: "
                   "Session open refused by peer",
        ),
        SimpleNamespace(returncode=0, stdout="ok", stderr=""),
    ]
    attempts = []

    def _fake_run(cmd, **kwargs):
        attempts.append(list(cmd))
        return results.pop(0)

    monkeypatch.setattr(cli.subprocess, "run", _fake_run)

    class _Ctl:
        socket_path = "/run/user/x/gw.sock"

        def ssh_options(self, **kw):
            return []

    out = cli._run_remote_capture(
        _Ctl(), "hpc.brc", "squeue --me", sleep=lambda *_: None,
    )
    assert out.returncode == 0 and out.stdout == "ok"
    assert len(attempts) == 2, "a busy master must simply be asked again"


def test_a_busy_master_eventually_gives_up_and_reports(monkeypatch):
    """The retry is bounded: a slot held for minutes is the caller's problem
    to report, not a loop's to sit in."""
    busy = SimpleNamespace(
        returncode=255, stdout="", stderr="Session open refused by peer",
    )
    attempts = []
    monkeypatch.setattr(
        cli.subprocess, "run",
        lambda cmd, **kw: (attempts.append(1), busy)[1],
    )

    class _Ctl:
        socket_path = "/run/user/x/gw.sock"

        def ssh_options(self, **kw):
            return []

    out = cli._run_remote_capture(
        _Ctl(), "hpc.brc", "squeue --me", sleep=lambda *_: None,
    )
    assert out.returncode == 255
    assert len(attempts) == cli._BUSY_RETRY_ATTEMPTS


def test_two_commands_on_one_socket_do_not_overlap(monkeypatch):
    """The fan-out must never send a host two session requests at once: the
    second is refused, not queued."""
    import threading
    import time as _time

    live = []
    overlapped = []

    def _fake_run(cmd, **kwargs):
        live.append(1)
        if len(live) > 1:
            overlapped.append(True)
        _time.sleep(0.05)
        live.pop()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", _fake_run)

    class _Ctl:
        socket_path = "/run/user/x/shared.sock"

        def ssh_options(self, **kw):
            return []

    control = _Ctl()
    threads = [
        threading.Thread(
            target=cli._run_remote_capture, args=(control, "hpc.brc", "true"),
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not overlapped, "two session requests were in flight on one master"


# ---------------------------------------------------------------------------
# `sessions`: ask a host once, and ask the cheaper host
# ---------------------------------------------------------------------------


class _SessionsHarness:
    """Config for a cluster whose gateway is also swept for tmux sessions."""

    class _Slurm:
        confined = True
        partition = account = qos = None

    class _Remote:
        mirror_root = "~/mirrors"
        host = None

        def __init__(self, gateway, slurm):
            self.gateway = gateway
            self.slurm = slurm

        def ssh_control_kwargs(self):
            return {}

    def __init__(self):
        self.config = SimpleNamespace(
            targets={
                "savio": self._Remote("hpc.brc", self._Slurm()),
                "savio-login": self._Remote("hpc.brc", None),
            },
            mirrors={},
            log_dir=None,
        )


def _install_sessions_fakes(monkeypatch, *, pinned=None):
    import logging as _logging

    from sucoder.session import RemoteSession

    monkeypatch.setattr(cli, "setup_logger", lambda *a, **k: _logging.getLogger("t"))
    # Nothing in these tests may reach the wire, including on the paths a
    # regression would take.
    monkeypatch.setattr(cli, "_connect_with_retry", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "_ssh_resolution", lambda *a: "user one\n")
    monkeypatch.setattr(
        RemoteSession, "login_nodes_for_target",
        staticmethod(lambda name: dict(pinned or {})),
    )
    monkeypatch.setattr(RemoteSession, "recorded_jobs", staticmethod(lambda: {}))
    monkeypatch.setattr(
        RemoteSession, "holders_of_job", staticmethod(lambda job_id: []),
    )


@pytest.mark.parametrize("difference", ["remote_user", "ssh_user", "resolved_route", "unresolved"])
def test_text_sessions_does_not_claim_coverage_for_unverified_group(monkeypatch, capsys, difference):
    from sucoder.session import RemoteSession

    harness = _SessionsHarness()
    target = harness._Remote("hpc.brc", harness._Slurm())
    harness.config.targets["savio-other"] = target
    harness.config.targets["unrelated"] = harness._Remote("independent.example", harness._Slurm())
    _install_sessions_fakes(monkeypatch)
    monkeypatch.setattr(RemoteSession, "recorded_jobs", staticmethod(lambda: {"M--savio-other": 999}))
    if difference == "remote_user":
        target.remote_user = "separate-account"
    elif difference == "ssh_user":
        target.ssh_options = {"uSeR": "separate-account"}
    resolution = {"resolved_route": "user another\n", "unresolved": None}.get(difference, "user one\n")
    monkeypatch.setattr(cli, "_ssh_resolution", lambda route, *a: resolution if route is target else "user one\n")
    asked = []

    def capture(control, host, command, **kw):
        asked.append(host)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_capture_over_tunnel", capture)
    monkeypatch.setattr(cli, "_run_remote_capture", capture)
    ctx = SimpleNamespace(obj={"config": harness.config}, params={})
    with pytest.raises(typer.Exit) as exc:
        cli.sessions(ctx, fast=False, login_nodes=True, verbose=False)
    captured = capsys.readouterr()
    assert exc.value.exit_code == cli.EXIT_UNAVAILABLE
    assert asked == ["independent.example"]
    assert "grouping is unverified" in captured.out
    assert "savio-other" in captured.out and "savio-login" in captured.out
    assert "sessions there are unknown, not absent" in captured.err
    assert "999" not in captured.out
    assert "No SuCoder jobs found on inspected schedulers" in captured.out
    assert "no login-node sessions" not in captured.out


@pytest.mark.parametrize("target_name", ["savio-other", "savio-login"])
def test_message_refuses_unverified_shared_gateway_even_when_forced(monkeypatch, capsys, target_name):
    harness = _SessionsHarness()
    target = harness._Remote("hpc.brc", harness._Slurm())
    target.remote_user = "separate-account"
    harness.config.targets["savio-other"] = target
    _install_sessions_fakes(monkeypatch)
    monkeypatch.setattr(cli, "_ssh_resolution", lambda *a: "user one\n")
    asked = []

    def capture(control, host, command, **kw):
        asked.append((host, command))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_capture_over_tunnel", capture)
    monkeypatch.setattr(cli, "_run_remote_capture", capture)
    ctx = SimpleNamespace(obj={"config": harness.config, "target_name": target_name}, params={})
    with pytest.raises(typer.Exit) as exc:
        cli.message(ctx, recipient="M", text="status", everyone=False, sender="test", wait=0,
                    force=True, dry_run=False, verbose=False)
    assert exc.value.exit_code == cli.EXIT_UNAVAILABLE
    assert "grouping is unverified" in capsys.readouterr().err
    assert not asked


def test_sessions_asks_a_shared_host_one_question(monkeypatch, capsys):
    """The gateway is both the cluster's scheduler host and a login host
    worth sweeping.  Asked separately, the two requests collide on a
    ``MaxSessions 1`` master and one is refused --- which then costs a
    serial reconnect and a re-query.  Fused, it is one round trip."""
    from sucoder.sessions_report import FUSED_SECTION_MARKER

    harness = _SessionsHarness()
    harness.config.targets["savio-alias"] = harness._Remote("hpc.brc", harness._Slurm())
    _install_sessions_fakes(monkeypatch)

    asked = []

    def _fake_cluster(control, host, command, **kw):
        asked.append((host, command))
        return SimpleNamespace(
            returncode=0,
            stdout=f"{FUSED_SECTION_MARKER}\nsucoder-mirror\tclaude\n",
            stderr="",
        )

    swept = []

    def _fake_sweep(control, host, command, **kw):
        swept.append(host)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_capture_over_tunnel", _fake_cluster)
    monkeypatch.setattr(cli, "_run_remote_capture", _fake_sweep)

    ctx = SimpleNamespace(obj={"config": harness.config}, params={})
    cli.sessions(ctx, fast=False, login_nodes=True, verbose=False)

    assert len(asked) == 1, f"the shared host was asked twice: {asked!r}"
    host, command = asked[0]
    assert host == "hpc.brc"
    assert "squeue" in command and "tmux list-sessions" in command
    assert swept == [], f"swept a host the cluster query already covered: {swept!r}"
    # And the fused half was actually read back into the report.
    assert "sucoder-mirror" in capsys.readouterr().out


def test_sessions_reasks_a_host_whose_fused_answer_never_arrived(monkeypatch):
    """No marker means the remote shell (or the transport) died before the
    sweep ran.  Unanswered is not the same as "no sessions there", so the
    host goes back on the ordinary ask-again path."""
    harness = _SessionsHarness()
    _install_sessions_fakes(monkeypatch)

    monkeypatch.setattr(
        cli, "_capture_over_tunnel",
        lambda control, host, command, **kw: SimpleNamespace(
            returncode=0, stdout="", stderr="",     # squeue answered; no marker
        ),
    )
    reasked = []

    def _fake_capture(control, host, command, **kw):
        reasked.append(host)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_run_remote_capture", _fake_capture)

    ctx = SimpleNamespace(obj={"config": harness.config}, params={})
    cli.sessions(ctx, fast=False, login_nodes=True, verbose=False)
    assert "hpc.brc" in reasked, "an unanswered sweep was recorded as an absence"


def test_sessions_queries_a_pinned_login_node_not_the_gateway(monkeypatch):
    """Both answer squeue identically --- one Slurm, one $HOME --- but a
    session open costs ~8s on this gateway against ~4.5s on a login node,
    and the gateway is the hop every jumped connection already contends
    for."""
    harness = _SessionsHarness()
    _install_sessions_fakes(monkeypatch, pinned={"SuCoder": "ln002.brc"})

    asked = []
    monkeypatch.setattr(
        cli, "_capture_over_tunnel",
        lambda control, host, command, **kw: (
            asked.append(host),
            SimpleNamespace(returncode=0, stdout="", stderr=""),
        )[1],
    )
    monkeypatch.setattr(
        cli, "_run_remote_capture",
        lambda control, host, command, **kw: SimpleNamespace(
            returncode=0, stdout="", stderr="",
        ),
    )

    ctx = SimpleNamespace(obj={"config": harness.config}, params={})
    cli.sessions(ctx, fast=True, login_nodes=True, verbose=False)
    assert asked and asked[0] == "ln002.brc", asked


def test_a_retired_login_node_falls_back_to_the_gateway(monkeypatch):
    """A pinned node can be retired.  The gateway always resolves, so the
    cluster is not lost over it --- and the fallback is asked plainly,
    because a fused answer would belong to the wrong host."""
    harness = _SessionsHarness()
    _install_sessions_fakes(monkeypatch, pinned={"SuCoder": "ln002.brc"})

    asked = []

    def _fake_cluster(control, host, command, **kw):
        asked.append((host, command))
        if host == "ln002.brc":
            return SimpleNamespace(
                returncode=255, stdout="",
                stderr="ssh: Could not resolve hostname ln002.brc",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_capture_over_tunnel", _fake_cluster)
    monkeypatch.setattr(
        cli, "_run_remote_capture",
        lambda control, host, command, **kw: SimpleNamespace(
            returncode=0, stdout="", stderr="",
        ),
    )

    ctx = SimpleNamespace(obj={"config": harness.config}, params={})
    cli.sessions(ctx, fast=True, login_nodes=True, verbose=False)
    assert [host for host, _ in asked] == ["ln002.brc", "hpc.brc"], asked
    assert "tmux list-sessions" not in asked[1][1], (
        "the gateway fallback must not carry the pinned node's sweep"
    )


def test_the_pane_probe_reuses_the_scheduler_query_s_connection(monkeypatch):
    """It used to open its own session to the gateway, which on a
    ``MaxSessions 1`` master is both a second ~8s round trip and a candidate
    for a refusal."""
    import logging as _logging

    from sucoder.sessions_report import JobRow, Report, SessionEntry, TargetGroup

    job = JobRow(job_id=1, name="sucoder-m", partition="p", account="a",
                 qos="q", state="RUNNING", time_left="1:00", node="n1")
    report = Report(groups=[
        TargetGroup(name="savio", signature="sig", entries=[
            SessionEntry(job=job, mirror="SuCoder", target="savio"),
        ]),
    ])

    class _Slurm:
        confined = True

    class _Remote:
        slurm = _Slurm()
        mirror_root = "~/mirrors"
        gateway = "hpc.brc"

        def ssh_control_kwargs(self):
            return {}

    config = SimpleNamespace(targets={"savio": _Remote()})
    sentinel = object()
    asked = []

    def _fake_capture(control, host, command, **kw):
        asked.append((host, control))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_capture_over_tunnel", _fake_capture)
    cli._probe_session_panes(
        report, config, {"hpc.brc": ["savio"]}, _logging.getLogger("t"), False,
        hosts={"hpc.brc": ("ln002.brc", sentinel)},
    )
    assert asked == [("ln002.brc", sentinel)], asked


# -- the busy-retry must not re-run a command that succeeded -------------------
#
# `with_fallback=True` makes ssh answer a mux refusal by dialling the host
# directly: the refusal lands on stderr and the command still runs. Keying the
# retry on stderr alone re-ran successful queries -- one `squeue` became three
# against a contended master, and contention is the normal case because an
# attached agent holds the single session slot.

_BUSY_STDERR = (
    "mux_client_request_session: session request failed: "
    "Session open refused by peer\r\n"
)


def _capture_with(monkeypatch, results):
    """Drive _run_remote_capture over a scripted list of subprocess results."""
    class _Ctl:
        socket_path = "/tmp/busy-test.sock"
        def ssh_options(self, **kwargs):
            return []

    calls = {"n": 0}

    def fake_run(cmd, **kwargs):
        i = min(calls["n"], len(results) - 1)
        calls["n"] += 1
        rc, out, err = results[i]
        return SimpleNamespace(returncode=rc, stdout=out, stderr=err)

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = cli._run_remote_capture(
        _Ctl(), "ln001.brc", "squeue --me", sleep=lambda _s: None,
    )
    return out, calls["n"]


def test_busy_stderr_on_a_SUCCESSFUL_command_is_not_retried(monkeypatch):
    """The regression: exit 0 means the command ran, whatever ssh said."""
    out, n = _capture_with(monkeypatch, [(0, "JOBID|...", _BUSY_STDERR)])
    assert out.returncode == 0
    assert n == 1, f"successful command re-run {n} times"


def test_busy_stderr_on_a_FAILED_command_is_still_retried(monkeypatch):
    """The behaviour the retry exists for must survive: a refusal that kept
    the command from running is worth asking again."""
    out, n = _capture_with(monkeypatch, [
        (255, "", _BUSY_STDERR),
        (255, "", _BUSY_STDERR),
        (0, "JOBID|...", ""),
    ])
    assert out.returncode == 0
    assert n == 3


def test_a_real_failure_without_a_busy_marker_is_not_retried(monkeypatch):
    out, n = _capture_with(monkeypatch, [(1, "", "squeue: error: bad option")])
    assert out.returncode == 1
    assert n == 1


# -- --login-node (issue: no way to steer off an unhealthy login node) --------
#
# The pin is written once from a round-robin `ssh <gateway> hostname` and
# reused forever, and _reconcile_login_node deliberately refuses to swap it
# for a non-SLURM target. So a login node whose Lustre client goes bad while
# the node stays up could only be escaped by hand-editing the session record.

def _app_reaches_subcommands(tmp_path, monkeypatch):
    """Let `cli.app` get as far as a subcommand on a machine with no agent CLI.

    The root callback loads configuration before it looks at anything else,
    and with no config file that means ``build_default_config()``, which
    auto-detects an agent CLI and raises ``ConfigError`` when none is on
    PATH.  The callback turns that into ``Exit(2)``, so the subcommand body
    never runs.  Without this, these tests pass only where a known agent
    happens to be installed: CI has none, which is what made `main` red from
    the merge that added them.

    Same neutralisation the zero-config tests above use.
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    cfg = _fake_default_config(tmp_path)
    monkeypatch.setattr(cli, "build_default_config", lambda: cfg)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)


def test_login_node_override_is_carried_on_the_context(tmp_path, monkeypatch):
    _app_reaches_subcommands(tmp_path, monkeypatch)
    runner = CliRunner()
    seen = {}

    @cli.app.command("probe-login-node")
    def _probe(ctx: typer.Context):
        seen["value"] = cli._get_login_node_override(ctx)

    result = runner.invoke(cli.app, ["--login-node", "ln002.brc", "probe-login-node"])
    # Assert the invocation succeeded before reading what it recorded: a
    # callback that exits early leaves `seen` empty, and a bare KeyError
    # names neither the flag nor the reason.
    assert result.exit_code == 0, result.output
    assert seen["value"] == "ln002.brc"


def test_login_node_override_is_stripped(tmp_path, monkeypatch):
    _app_reaches_subcommands(tmp_path, monkeypatch)
    runner = CliRunner()
    seen = {}

    @cli.app.command("probe-login-node-ws")
    def _probe(ctx: typer.Context):
        seen["value"] = cli._get_login_node_override(ctx)

    result = runner.invoke(
        cli.app, ["--login-node", "  ln003.brc  ", "probe-login-node-ws"],
    )
    assert result.exit_code == 0, result.output
    assert seen["value"] == "ln003.brc"


def test_blank_login_node_is_rejected(tmp_path, monkeypatch):
    """An empty value must not silently mean 'no override'."""
    _app_reaches_subcommands(tmp_path, monkeypatch)

    # Assert on the raised error, not on rendered output.  Typer prints a
    # BadParameter through Rich, which wraps to the terminal width and can
    # split `--login-node` across lines, so a substring check on the output
    # passes at one width and fails at another -- which is exactly what CI
    # hit once the earlier failure was cleared.  standalone_mode=False hands
    # back the exception itself instead of a formatted panel.
    #
    # `typer.BadParameter`, not `click.BadParameter`: typer vendors its own
    # click (typer._click), so the installed click package's classes do not
    # match what it raises.
    command = typer.main.get_command(cli.app)
    with pytest.raises(typer.BadParameter) as excinfo:
        command.main(["--login-node", "   ", "list"], standalone_mode=False)
    # The rejection must name the flag the user typed, wherever typer
    # chooses to carry it.
    named = f"{getattr(excinfo.value, 'param_hint', '')} {excinfo.value}"
    assert "login-node" in named


def test_absent_login_node_override_is_none(tmp_path, monkeypatch):
    _app_reaches_subcommands(tmp_path, monkeypatch)
    runner = CliRunner()
    seen = {}

    @cli.app.command("probe-login-node-absent")
    def _probe(ctx: typer.Context):
        seen["value"] = cli._get_login_node_override(ctx)

    result = runner.invoke(cli.app, ["probe-login-node-absent"])
    assert result.exit_code == 0, result.output
    assert seen["value"] is None


# -- release retires the job's WIP snapshot (issue 14) -------------------------
#
# The snapshot exists for a job that died with uncommitted work; a job
# released on purpose is not that job.  Only this job's ref, only after a
# successful scancel, never on the sibling-detach path.

def _release_fixture(tmp_path, monkeypatch, *, session_yaml=None):
    from sucoder import session as session_mod

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    config_path = _slurm_config(tmp_path)
    sessions_dir = fake_home / ".sucoder" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "sample--fake-slurm.yaml").write_text(
        session_yaml
        or "login_node: ln002\nslurm_job_id: 7654321\ncompute_node: n0032\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions_dir)
    monkeypatch.setattr(cli, "_connect_with_retry", lambda *a, **kw: None)
    return config_path


def test_release_retires_the_jobs_wip_snapshot(tmp_path, monkeypatch):
    config_path = _release_fixture(tmp_path, monkeypatch)
    captured: dict = {}

    def _fake_capture(control, host, command, **kw):
        captured["command"] = command
        return SimpleNamespace(
            returncode=0,
            stdout="SUCODER-WIP-RETIRED\tabc1234 WIP snapshot 2026-09-22T01:00:00-07:00 job 7654321\n",
            stderr="",
        )
    monkeypatch.setattr(cli, "_run_remote_capture", _fake_capture)

    result = CliRunner().invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "release", "sample", "-f"],
    )
    assert result.exit_code == 0, (result.stdout, result.exception)
    cmd = captured["command"]
    # One round trip: scancel first, the delete gated on its success.
    assert cmd.startswith("scancel 7654321; rc=$?; if [ \"$rc\" -eq 0 ]"), cmd
    # This job's ref, under the target's mirror root, and nothing wider.
    assert 'update-ref -d refs/sucoder/wip-job/sample/7654321' in cmd, cmd
    assert '"$HOME"/mirrors/sample' in cmd, cmd
    assert "wip-job/sample/*" not in cmd and "for-each-ref" not in cmd
    # The human is told what went, by hash, so a mistake is recoverable.
    assert "Retired WIP snapshot refs/sucoder/wip-job/sample/7654321 (abc1234" in result.stdout
    assert "Released SLURM job 7654321" in result.stdout


def test_release_keep_wip_leaves_the_snapshot(tmp_path, monkeypatch):
    config_path = _release_fixture(tmp_path, monkeypatch)
    captured: dict = {}

    def _fake_capture(control, host, command, **kw):
        captured["command"] = command
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(cli, "_run_remote_capture", _fake_capture)

    result = CliRunner().invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "release", "sample",
         "-f", "--keep-wip"],
    )
    assert result.exit_code == 0, (result.stdout, result.exception)
    assert captured["command"] == "scancel 7654321"
    assert "Retired WIP snapshot" not in result.stdout


def test_release_prompt_says_the_snapshot_goes(tmp_path, monkeypatch):
    config_path = _release_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli, "_run_remote_capture",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    result = CliRunner().invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "release", "sample"],
        input="\n",
    )
    assert result.exit_code == 0
    assert "WIP snapshot" in result.stdout and "--keep-wip" in result.stdout
    assert "Aborted." in result.stdout


def test_release_sibling_detach_never_touches_the_snapshot(tmp_path, monkeypatch):
    """With a co-resident mirror on the job, release detaches; the job -- and
    every snapshot it is still writing -- survives, and nothing is dialed."""
    from sucoder.session import RemoteSession

    # No compute_node: the detach branch then has no tmux to kill and must
    # not reach for the gateway either.
    config_path = _release_fixture(
        tmp_path, monkeypatch,
        session_yaml="login_node: ln002\nslurm_job_id: 7654321\n",
    )
    monkeypatch.setattr(
        RemoteSession, "holders_of_job",
        staticmethod(lambda job_id, **kw: ["other--fake-slurm"]),
    )

    def _must_not_run(*a, **kw):
        raise AssertionError("release dialed the cluster on the detach path")
    monkeypatch.setattr(cli, "_run_remote_capture", _must_not_run)

    result = CliRunner().invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "release", "sample", "-f"],
    )
    assert result.exit_code == 0, (result.stdout, result.exception)
    assert "Detached mirror sample from SLURM job 7654321" in result.stdout
    assert "Retired" not in result.stdout


def test_release_remote_command_against_a_real_repo(tmp_path, monkeypatch):
    """The rendered shell, run for real: a stub scancel on PATH, a mirror
    with this job's ref and a neighbour's.  Only this job's goes, only when
    scancel succeeds, and the exit status is scancel's either way."""
    import subprocess

    from sucoder.local_tier import wip_job_ref

    mirror = tmp_path / "mirrors" / "K Agg"
    mirror.mkdir(parents=True)
    run = lambda *argv: subprocess.run(  # noqa: E731
        argv, cwd=mirror, check=True, capture_output=True, text=True,
    )
    run("git", "init", "-q")
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit",
        "-q", "--allow-empty", "-m", "base")
    head = run("git", "rev-parse", "HEAD").stdout.strip()
    tree = run("git", "rev-parse", "HEAD^{tree}").stdout.strip()
    mine = run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit-tree",
               tree, "-p", head, "-m", "WIP snapshot 2026-09-22T01:00:00 job 7").stdout.strip()
    ours = wip_job_ref("K Agg", 7)
    theirs = wip_job_ref("K Agg", 8)
    run("git", "update-ref", ours, mine)
    run("git", "update-ref", theirs, mine)

    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "scancel").write_text(
        "#!/bin/sh\necho \"$1\" >> \"$SCANCEL_LOG\"; exit \"${SCANCEL_RC:-0}\"\n"
    )
    (stub / "scancel").chmod(0o755)
    env = dict(os.environ, PATH=f"{stub}:{os.environ['PATH']}",
               SCANCEL_LOG=str(tmp_path / "scancel.log"))

    cmd = cli._release_remote_command(
        7, mirror_path=cli._remote_home_word(str(mirror)), wip_ref=ours,
    )

    # scancel fails: the ref is untouched, and the status is scancel's.
    failed = subprocess.run(["bash", "-c", cmd], env=dict(env, SCANCEL_RC="3"),
                            capture_output=True, text=True)
    assert failed.returncode == 3
    assert "SUCODER-WIP-RETIRED" not in failed.stdout
    assert run("git", "rev-parse", ours).stdout.strip() == mine

    # scancel succeeds: this job's ref goes, the neighbour's stays.
    ok = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout.startswith(f"SUCODER-WIP-RETIRED\t{mine[:7]} WIP snapshot"), ok.stdout
    assert subprocess.run(["git", "rev-parse", "-q", "--verify", ours],
                          cwd=mirror, capture_output=True).returncode != 0
    assert run("git", "rev-parse", theirs).stdout.strip() == mine
    assert (tmp_path / "scancel.log").read_text().split() == ["7", "7"]

    # No ref at all: still a clean cancel, nothing reported.
    again = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, text=True)
    assert again.returncode == 0 and again.stdout == ""


# -- sucoder snapshots (issue 14's launch-independent sweep) -----------------------
#
# Read-only unless --retire; one listing per cluster; the retire round trip
# carries only the doomed refs, each guarded by the hash the listing saw.

_SNAP_NOW = 1_790_067_930
_SNAP_DAY = 86400


class _SnapshotsHarness:
    class _Slurm:
        confined = True
        partition = account = qos = None

        def __init__(self, time):
            self.time = time

    class _Remote:
        host = None
        python = "python3"   # RemoteConfig's default

        def __init__(self, gateway, slurm, mirror_root="~/mirrors"):
            self.gateway = gateway
            self.slurm = slurm
            self.mirror_root = mirror_root

        def ssh_control_kwargs(self):
            return {}

    def __init__(self, *, times=("24:00:00", "12-00:00:00"), roots=None):
        roots = roots or {}
        self.config = SimpleNamespace(
            agent_user="sucoder-remote-only-test-account",
            targets={
                f"t{i}": self._Remote("hpc.brc", self._Slurm(t), roots.get(f"t{i}", "~/mirrors"))
                for i, t in enumerate(times)
            },
            mirrors={},
            log_dir=None,
        )


def _snapshots_listing(*rows, sacct_rows=(), now=_SNAP_NOW):
    out = [f"NOW\t{now}\t-0700"]
    out += [f"REF\t/home/u/mirrors/{m}\t{ref}\t{sha}\t{when}\t{subj}" for m, ref, sha, when, subj in rows]
    out += ["SACCT-AVAILABLE\t1", "SACCT-RC\t0"]
    out += [f"SACCT\t{r}" for r in sacct_rows]
    return "\n".join(out) + "\n"


def _run_snapshots(monkeypatch, harness, listing, *, retire=False, window=7.0, rc=0, retire_stdout="RETIRED\t/home/u/mirrors/M\trefs/sucoder/wip-job/M/7\n"):
    _install_sessions_fakes(monkeypatch)
    asked = []

    def _fake(control, host, command, **kw):
        asked.append((host, command))
        if len(asked) == 1:
            return SimpleNamespace(returncode=rc, stdout=listing, stderr="" if rc == 0 else "boom")
        return SimpleNamespace(returncode=0, stdout=retire_stdout, stderr="")
    monkeypatch.setattr(cli, "_capture_over_tunnel", _fake)
    ctx = SimpleNamespace(obj={"config": harness.config}, params={})
    cli.snapshots(ctx, retire=retire, recovery_window=window, verbose=False)
    return asked


def test_snapshots_lists_and_deletes_nothing_without_retire(monkeypatch, capsys):
    listing = _snapshots_listing(
        ("M", "refs/sucoder/wip-job/M/7", "a" * 40, _SNAP_NOW - 30 * _SNAP_DAY, "WIP snapshot x job 7"),
        ("M", "refs/sucoder/wip-job/M/8", "b" * 40, _SNAP_NOW - 30 * _SNAP_DAY, "WIP snapshot x job 8"),
        sacct_rows=(f"7|TIMEOUT|{_SNAP_NOW - 20 * _SNAP_DAY}|p|a|q", "8|RUNNING|Unknown|p|a|q"),
    )
    asked = _run_snapshots(monkeypatch, _SnapshotsHarness(), listing)
    out = capsys.readouterr().out
    assert len(asked) == 1, asked                       # no second, deleting, round trip
    host, command = asked[0]
    assert host == "hpc.brc" and command.startswith("bash -c ") and '"$HOME"/mirrors' in command
    assert "retire: job ended 20d ago, past the 7d window" in out
    assert "kept: job still going" in out
    assert "2 snapshot(s); 1 past retention.  --retire deletes them." in out


def test_snapshots_retire_sends_only_the_doomed_refs_guarded_by_hash(monkeypatch, capsys):
    listing = _snapshots_listing(
        ("M", "refs/sucoder/wip-job/M/7", "a" * 40, _SNAP_NOW - 30 * _SNAP_DAY, "WIP snapshot x job 7"),
        ("M", "refs/sucoder/wip-job/M/8", "b" * 40, _SNAP_NOW - 30 * _SNAP_DAY, "WIP snapshot x job 8"),
        sacct_rows=(f"7|TIMEOUT|{_SNAP_NOW - 20 * _SNAP_DAY}|p|a|q", "8|RUNNING|Unknown|p|a|q"),
    )
    asked = _run_snapshots(monkeypatch, _SnapshotsHarness(), listing, retire=True)
    out = capsys.readouterr().out
    assert len(asked) == 2, asked
    _, script = asked[1]
    assert f"update-ref -d refs/sucoder/wip-job/M/7 {'a' * 40}" in script
    assert "wip-job/M/8" not in script
    assert "retired refs/sucoder/wip-job/M/7 on M" in out
    assert "2 snapshot(s); retiring 1." in out


def test_snapshots_retire_with_nothing_doomed_makes_no_second_trip(monkeypatch, capsys):
    listing = _snapshots_listing(
        ("M", "refs/sucoder/wip-job/M/8", "b" * 40, _SNAP_NOW - 30 * _SNAP_DAY, "WIP snapshot x job 8"),
        sacct_rows=("8|RUNNING|Unknown|p|a|q",),
    )
    asked = _run_snapshots(monkeypatch, _SnapshotsHarness(), listing, retire=True)
    assert len(asked) == 1
    assert "nothing past retention" in capsys.readouterr().out


def test_snapshots_fallback_is_the_longest_allocation_plus_the_window(monkeypatch, capsys):
    # No accounting record for job 9: ref age against 12d + 7d = 19d.
    listing = _snapshots_listing(
        ("M", "refs/sucoder/wip-job/M/9", "c" * 40, _SNAP_NOW - 18 * _SNAP_DAY, "WIP snapshot x job 9"),
        ("M", "refs/sucoder/wip-job/M/10", "d" * 40, _SNAP_NOW - 20 * _SNAP_DAY, "WIP snapshot x job 10"),
    )
    _run_snapshots(monkeypatch, _SnapshotsHarness(times=("24:00:00", "12-00:00:00")), listing)
    out = capsys.readouterr().out
    assert "kept: no accounting record; snapshot 18d old, within the 19d fallback" in out
    assert "retire: no accounting record; snapshot 20d old, past the 19d fallback" in out


def test_snapshots_declines_the_fallback_when_a_target_has_no_finite_time(monkeypatch, capsys):
    listing = _snapshots_listing(
        ("M", "refs/sucoder/wip-job/M/9", "c" * 40, _SNAP_NOW - 400 * _SNAP_DAY, "WIP snapshot x job 9"),
    )
    asked = _run_snapshots(
        monkeypatch, _SnapshotsHarness(times=("24:00:00", "UNLIMITED")), listing, retire=True,
    )
    out = capsys.readouterr().out
    assert len(asked) == 1                              # nothing to delete, so no trip
    assert "kept: no accounting record; target t1 has no finite slurm.time" in out
    assert "(target t1 has no finite slurm.time, so ref age has no safe bound)" in out


def test_snapshots_scans_every_mirror_root_the_cluster_uses(monkeypatch):
    harness = _SnapshotsHarness(roots={"t0": "~/mirrors", "t1": "/scratch/mirrors"})
    asked = _run_snapshots(monkeypatch, harness, _snapshots_listing())
    _, command = asked[0]
    assert command.endswith(' "$HOME"/mirrors /scratch/mirrors') or command.endswith(' /scratch/mirrors "$HOME"/mirrors'), command


def test_snapshots_a_failed_listing_is_an_error_not_a_deletion(monkeypatch, capsys):
    asked = _run_snapshots(monkeypatch, _SnapshotsHarness(), "", retire=True, rc=1)
    out = capsys.readouterr().out
    assert len(asked) == 1
    assert "! hpc.brc: listing failed (exit 1): boom" in out


def test_snapshots_a_moved_ref_is_reported_as_left_in_place(monkeypatch, capsys):
    listing = _snapshots_listing(
        ("M", "refs/sucoder/wip-job/M/7", "a" * 40, _SNAP_NOW - 30 * _SNAP_DAY, "WIP snapshot x job 7"),
        sacct_rows=(f"7|TIMEOUT|{_SNAP_NOW - 20 * _SNAP_DAY}|p|a|q",),
    )
    _run_snapshots(
        monkeypatch, _SnapshotsHarness(), listing, retire=True,
        retire_stdout="FAILED\t/home/u/mirrors/M\trefs/sucoder/wip-job/M/7\n",
    )
    out = capsys.readouterr().out
    assert "could not retire refs/sucoder/wip-job/M/7 on M" in out
    assert "left in place" in out


# -- sucoder message (issue 26) ----------------------------------------------------
#
# Recipients come from the same collection `sessions` prints; the send is one
# script per host; nothing is typed into a shell; --dry-run makes no trip.

def _message_report(*, pane="claude", token="M"):
    from sucoder.sessions_report import JobRow, LoginSession, Report, SessionEntry, TargetGroup
    entry = SessionEntry(
        job=JobRow(41, f"sucoder-{token}", "p", "a", "q", "RUNNING", "1:00", "n0035"),
        mirror=token, target="t0", session_keys=(f"{token}--t0",), pane=pane,
        panes=(("%0", pane),) if pane else (),
    )
    login = LoginSession("ln003.brc", "sucoder-L", "t0", pane="claude", panes=(("%3", "claude"),))
    return Report(groups=[TargetGroup("t0", "p / a / q", [entry])], logins=[login])


def _run_message(monkeypatch, report, *, recipient, text=None, everyone=False,
                 dry_run=False, force=False, target=None, send_stdout=None,
                 wait=0, pane_outputs=None):
    import logging as _logging
    harness = _SnapshotsHarness(times=("12-00:00:00",))
    monkeypatch.setattr(cli, "setup_logger", lambda *a, **k: _logging.getLogger("t"))
    monkeypatch.setattr(cli, "_connect_with_retry", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "_message_sleep", lambda s: None)
    control = object()
    monkeypatch.setattr(
        cli, "_collect_sessions",
        lambda config, **kw: (report, {"hpc.brc": ("ln001.brc", control)}),
    )
    trips = []
    panes = iter(pane_outputs or [])

    def _fake(ctl, host, command, **kw):
        trips.append((host, command))
        if "capture-pane" in command:
            return SimpleNamespace(returncode=0, stdout=next(panes, ""), stderr="")
        out = send_stdout if send_stdout is not None else "SENT\tsucoder-M\nSENT\tsucoder-L\n"
        return SimpleNamespace(returncode=0, stdout=out, stderr="")
    monkeypatch.setattr(cli, "_capture_over_tunnel", _fake)
    monkeypatch.setattr(cli, "_run_remote_capture", _fake)
    monkeypatch.setattr(cli, "_control_for_host", lambda remote, host, debug, **kw: control)
    ctx = SimpleNamespace(obj={"config": harness.config, "target_name": target}, params={})
    code = 0
    try:
        cli.message(ctx, recipient=recipient, text=text, everyone=everyone, sender="me@lyn",
                    wait=wait, force=force, dry_run=dry_run, verbose=False)
    except typer.Exit as exc:
        code = exc.exit_code
    return code, trips


def test_message_types_a_framed_line_into_the_mirrors_job(monkeypatch, capsys):
    code, trips = _run_message(monkeypatch, _message_report(), recipient="M", text="ln001 is wedged")
    out = capsys.readouterr().out
    assert code == 0, out
    assert len(trips) == 1
    host, script = trips[0]
    assert host == "ln001.brc"
    assert "srun --jobid=41 --overlap" in script
    # Nested inside bash -c, so the quoting is doubled; check the content.
    assert "tmux -L sucoder-M send-keys -t %0 -l " in script        # the probed pane, not the session
    assert " from me@lyn via sucoder, " in script and "] ln001 is wedged" in script
    assert "sucoder-L" not in script                      # the login session was not asked for
    assert "sent to M (job 41 on n0035, t0)" in out


def test_message_all_reaches_jobs_and_login_sessions_one_trip_per_host(monkeypatch, capsys):
    code, trips = _run_message(monkeypatch, _message_report(), recipient="stop", everyone=True)
    out = capsys.readouterr().out
    assert code == 0, out
    assert sorted(h for h, _ in trips) == ["ln001.brc", "ln003.brc"]
    assert "sent to M (job 41 on n0035, t0)" in out
    assert "sent to L (login session on ln003.brc, t0)" in out


def test_message_dry_run_shows_the_line_and_makes_no_trip(monkeypatch, capsys):
    code, trips = _run_message(monkeypatch, _message_report(), recipient="M", text="x", dry_run=True)
    out = capsys.readouterr().out
    assert code == 0 and trips == []
    assert "would send to M (job 41 on n0035, t0)" in out
    assert "line: [message " in out and " from me@lyn via sucoder, " in out


def test_message_never_types_into_a_shell(monkeypatch, capsys):
    code, trips = _run_message(monkeypatch, _message_report(pane="bash"), recipient="M", text="x", force=True)
    out = capsys.readouterr().out
    assert code == 1 and trips == []
    assert "skipped M (job 41 on n0035, t0): agent exited" in out
    assert "no live session found for mirror M." in out


def test_message_reports_a_failed_delivery_and_exits_nonzero(monkeypatch, capsys):
    code, trips = _run_message(
        monkeypatch, _message_report(), recipient="M", text="x", send_stdout="FAILED\tsucoder-M\n",
    )
    err = capsys.readouterr().err
    assert code == 1 and len(trips) == 1
    assert "not delivered to M (job 41 on n0035, t0)" in err


def _run_message_transport(monkeypatch, tmp_path, failure, *, broadcast=False):
    """Exercise both real SSH retry layers, but never run a subprocess."""
    from sucoder import replies
    from sucoder.messaging import Recipient
    from sucoder.sessions_report import Report

    recipients = [Recipient("M (job 41)", "ln001.brc", "sucoder-M", job_id=41,
                            pane="claude", pane_id="%0")]
    if broadcast:
        recipients.extend([
            Recipient("N (job 42)", "ln001.brc", "sucoder-N", job_id=42, pane="claude", pane_id="%1"),
            Recipient("L (login session)", "ln003.brc", "sucoder-L", pane="claude", pane_id="%3"),
        ])
    control = SimpleNamespace(ssh_options=lambda **kw: [], socket_path=tmp_path / "ssh-control")
    config = SimpleNamespace(targets={"t0": object()}, log_dir=tmp_path)
    ctx = SimpleNamespace(obj={"config": config, "target_name": "t0"}, params={})
    trips, reconnects, sent = [], [], []

    def run(argv, **kw):
        assert argv[0] == "ssh" and "send-keys" in argv[-1]
        host = argv[-2]
        trips.append(host)
        if trips == ["ln001.brc"]:
            if isinstance(failure, Exception):
                raise failure
            return failure
        stdout = "SENT\tsucoder-M\nSENT\tsucoder-N\n" if host == "ln001.brc" else "SENT\tsucoder-L\n"
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(cli, "_plan_session_recipients", lambda *a, **kw: (recipients, [], Report(), {}))
    monkeypatch.setattr(cli, "_control_for_recipient", lambda *a: control)
    monkeypatch.setattr(cli, "_connect_with_retry", lambda control, host, *a, **kw: reconnects.append(host))
    monkeypatch.setattr(cli, "_reply_identity", lambda *a: None)
    monkeypatch.setattr(replies, "append_sent", sent.append)
    monkeypatch.setattr(subprocess, "run", run)
    code = 0
    try:
        cli.message(ctx, recipient="status?" if broadcast else "M", text=None if broadcast else "status?",
                    everyone=broadcast, sender="test", wait=0, force=False, dry_run=False, verbose=False)
    except typer.Exit as exc:
        code = exc.exit_code
    return code, trips, reconnects, sent


@pytest.mark.parametrize("failure", [
    SimpleNamespace(returncode=255, stdout="SENT\tsucoder-M\n", stderr="Connection reset"),
    subprocess.TimeoutExpired("ssh", 90, output=b"SENT\tsucoder-M\n", stderr=_BUSY_STDERR.encode()),
    SimpleNamespace(returncode=1, stdout="", stderr="Connection reset by peer"),
    OSError("could not determine whether SSH started"),
], ids=["ssh-255", "timeout-after-mux-fallback", "transient-stderr", "exception"])
def test_message_does_not_retry_uncertain_transport(monkeypatch, tmp_path, capsys, failure):
    code, trips, reconnects, sent = _run_message_transport(monkeypatch, tmp_path, failure)
    out = capsys.readouterr()
    assert trips == ["ln001.brc"] and reconnects == []
    assert code == 5 and sent == []
    assert "delivery unknown to M (job 41)" in out.err
    assert "Check the pane before sending again" in out.err
    assert "  sent to " not in out.out and "not delivered to" not in out.err


def test_message_marks_the_interrupted_host_batch_unknown_but_continues(monkeypatch, tmp_path, capsys):
    failure = SimpleNamespace(returncode=255, stdout="SENT\tsucoder-M\n", stderr="Connection reset")
    code, trips, reconnects, sent = _run_message_transport(monkeypatch, tmp_path, failure, broadcast=True)
    out = capsys.readouterr()
    assert trips == ["ln001.brc", "ln003.brc"] and reconnects == []
    assert code == 5
    assert [entry["recipient"]["session"] for entry in sent] == ["sucoder-L"]
    assert "delivery unknown to M (job 41)" in out.err
    assert "delivery unknown to N (job 42)" in out.err
    assert "sent to L (login session)" in out.out


def test_message_all_with_two_positionals_is_a_usage_error(monkeypatch, capsys):
    code, trips = _run_message(monkeypatch, _message_report(), recipient="M", text="x", everyone=True)
    assert code == 2 and trips == []


def test_message_narrows_to_the_active_target(monkeypatch, capsys):
    code, trips = _run_message(monkeypatch, _message_report(), recipient="M", text="x", target="t9")
    out = capsys.readouterr().out
    assert code == 1 and trips == []
    assert "no live session found for mirror M on target t9." in out


def test_message_wait_pulls_the_reply_from_the_pane(monkeypatch, capsys):
    import re
    from sucoder import messaging
    monkeypatch.setattr(messaging, "new_message_id", lambda: "ab12")
    reply_pane = " ✨ [message ab12 from me@lyn via sucoder, t] hello\n ● REPLY ab12: all quiet\n   here.\n ╭──╮\n"
    code, trips = _run_message(
        monkeypatch, _message_report(), recipient="M", text="hello", wait=30,
        pane_outputs=["nothing yet\n", reply_pane],
    )
    out = capsys.readouterr().out
    assert code == 0, out
    captures = [c for _, c in trips if "capture-pane" in c]
    assert len(captures) == 2                         # polled twice, stopped on the reply
    assert "srun --jobid=41 --overlap" in captures[0]
    assert "M (job 41 on n0035, t0) replied: all quiet here." in out
    assert "waiting up to 30s for a `REPLY ab12:` line" in out


def test_message_wait_times_out_and_points_at_peek(monkeypatch, capsys):
    from sucoder import messaging
    monkeypatch.setattr(messaging, "new_message_id", lambda: "ab12")
    times = iter([0.0, 0.0, 100.0, 100.0, 100.0])
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(times))
    code, trips = _run_message(
        monkeypatch, _message_report(), recipient="M", text="hello", wait=30,
        pane_outputs=["nothing\n", "still nothing\n"],
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "no reply from M (job 41 on n0035, t0) within 30s; `sucoder peek M` reads its pane later" in out


def test_message_without_wait_never_reads_a_pane(monkeypatch):
    code, trips = _run_message(monkeypatch, _message_report(), recipient="M", text="hello")
    assert code == 0 and not any("capture-pane" in c for _, c in trips)


def _run_peek(monkeypatch, report, *, mirror, lines=40, pane="rows\n", target=None,
              active="%0 bash"):
    import logging as _logging
    harness = _SnapshotsHarness(times=("12-00:00:00",))
    monkeypatch.setattr(cli, "setup_logger", lambda *a, **k: _logging.getLogger("t"))
    control = object()
    monkeypatch.setattr(cli, "_collect_sessions",
                        lambda config, **kw: (report, {"hpc.brc": ("ln001.brc", control)}))
    trips = []

    def _fake(ctl, host, command, **kw):
        trips.append((host, command))
        # A read with no agent pane bound names the active pane it took first.
        named = f"{active}\n" if "display-message" in command else ""
        return SimpleNamespace(returncode=0, stdout=named + pane, stderr="")
    monkeypatch.setattr(cli, "_capture_over_tunnel", _fake)
    monkeypatch.setattr(cli, "_control_for_host", lambda remote, host, debug, **kw: control)
    ctx = SimpleNamespace(obj={"config": harness.config, "target_name": target}, params={})
    code = 0
    try:
        cli.peek(ctx, mirror=mirror, lines=lines, verbose=False)
    except typer.Exit as exc:
        code = exc.exit_code
    return code, trips


def test_peek_shows_the_tail_of_the_pane_through_the_allocation(monkeypatch, capsys):
    code, trips = _run_peek(monkeypatch, _message_report(), mirror="M", lines=2,
                            pane="a\n\nb\nc\n")
    out = capsys.readouterr().out
    assert code == 0, out
    assert len(trips) == 1 and "srun --jobid=41 --overlap" in trips[0][1]
    assert "capture-pane -p -S -200 -t %0" in trips[0][1]          # the agent's pane
    assert "--- M (job 41 on n0035, t0) (claude)" in out
    assert out.rstrip().endswith("b\nc")


def test_peek_reads_a_shell_pane_that_message_would_refuse(monkeypatch, capsys):
    code, trips = _run_peek(monkeypatch, _message_report(pane="bash"), mirror="M")
    assert code == 0 and len(trips) == 1
    assert "(bash)" in capsys.readouterr().out


# --- tmux placement: collaborate / agents-run / attach --------------------

def _local_mirror_config(tmp_path: Path) -> Path:
    """A config with one local mirror, ``sample``, and no targets."""
    human = os.environ.get("USER", "coder")
    mirror_root = tmp_path / "mirrors"
    mirror_root.mkdir(exist_ok=True)
    canonical_repo = tmp_path / "canonical"
    canonical_repo.mkdir(exist_ok=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
human_user: {human}
agent_user: {human}
agent_group: {human}
mirror_root: {mirror_root}
mirrors:
  sample:
    canonical_repo: {canonical_repo}
    mirror_name: sample
    branch_prefixes:
      human: {human}
      agent: {human}
targets:
  plain-remote:
    gateway: gw.example.org
    transfer_host: dtn.example.org
""",
        encoding="utf-8",
    )
    return config_path


def _tmux_scene(monkeypatch, *, inside, session_exists=False, terminal=True,
                tmux=True, argv=("sucoder", "collaborate", "sample")):
    """Pin every tmux-facing probe so no server is consulted.

    Returns the list ``os.execvp`` calls land in; an exec raises
    ``SystemExit(0)`` so the runner reports it as a clean exit, and the
    manager factory raises if the command gets past the preamble when it
    should not have.
    """
    from sucoder import tmux_env

    state = (
        tmux_env.TmuxContext(
            inside=True, socket="/tmp/tmux-1000/default", session="main", prefix="C-b",
        )
        if inside else tmux_env.TmuxContext(inside=False)
    )
    monkeypatch.setattr(tmux_env, "detect", lambda *a, **kw: state)
    monkeypatch.setattr(tmux_env, "interactive_terminal", lambda *a, **kw: terminal)
    monkeypatch.setattr(tmux_env, "tmux_available", lambda: tmux)
    monkeypatch.setattr(tmux_env, "session_exists", lambda *a, **kw: session_exists)
    monkeypatch.setattr(sys, "argv", list(argv))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **kw: None)
    execs: list = []

    def fake_execvp(file, args):
        execs.append((file, list(args)))
        raise SystemExit(0)

    monkeypatch.setattr(cli.os, "execvp", fake_execvp)
    return execs


class _RecordingManager:
    """Stands in for MirrorManager: records bootstrap/launch, does nothing."""

    def __init__(self, calls):
        self.calls = calls

    def context_for(self, name):
        return SimpleNamespace(name=name)

    def bootstrap(self, *args, **kwargs):
        self.calls.append(("bootstrap", kwargs))

    def launch_agent(self, *args, **kwargs):
        self.calls.append(("launch_agent", kwargs))
        return 0


def _install_manager(monkeypatch):
    calls: list = []
    monkeypatch.setattr(
        cli, "_build_manager_for_mirror", lambda *a, **kw: _RecordingManager(calls),
    )
    return calls


def _output(result) -> str:
    return result.stdout + (result.output or "") + str(result.stderr_bytes or b"")


def test_collaborate_outside_tmux_reexecs_into_a_local_session(tmp_path, monkeypatch):
    """A local launch from a plain terminal moves itself into tmux first.

    The exec happens BEFORE the manager is built: the inner sucoder does
    the real work, and it will see ``$TMUX`` and launch in place.
    """
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=False)
    monkeypatch.setattr(
        cli, "_build_manager_for_mirror",
        lambda *a, **kw: pytest.fail("bootstrap must not run in the outer process"),
    )
    result = CliRunner().invoke(
        cli.app, ["--config", str(config_path), "collaborate", "sample"],
    )
    assert result.exit_code == 0, _output(result)
    assert execs == [(
        "tmux",
        ["tmux", "new-session", "-s", "sucoder-sample", "-c", os.getcwd(), "-n", "sample",
         "sucoder collaborate sample"],
    )]
    assert "Starting the agent in local tmux session sucoder-sample" in _output(result)


def test_collaborate_inside_tmux_launches_in_place(tmp_path, monkeypatch):
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=True)
    calls = _install_manager(monkeypatch)
    result = CliRunner().invoke(
        cli.app, ["--config", str(config_path), "collaborate", "sample"],
    )
    assert result.exit_code == 0, _output(result)
    assert execs == []
    assert [name for name, _ in calls] == ["bootstrap"]
    assert "note:" not in _output(result)


def test_collaborate_no_tmux_keeps_the_terminal_without_comment(tmp_path, monkeypatch):
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=False)
    calls = _install_manager(monkeypatch)
    result = CliRunner().invoke(
        cli.app, ["--config", str(config_path), "collaborate", "--no-tmux", "sample"],
    )
    assert result.exit_code == 0, _output(result)
    assert execs == []
    assert [name for name, _ in calls] == ["bootstrap"]
    assert "note:" not in _output(result)


def test_collaborate_without_a_terminal_warns_and_launches_in_place(tmp_path, monkeypatch):
    """No tty (or TERM=dumb): tmux would refuse, so say so and carry on."""
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=False, terminal=False)
    calls = _install_manager(monkeypatch)
    result = CliRunner().invoke(
        cli.app, ["--config", str(config_path), "collaborate", "sample"],
    )
    assert result.exit_code == 0, _output(result)
    assert execs == []
    assert [name for name, _ in calls] == ["bootstrap"]
    assert "bound to this terminal" in _output(result)
    assert "tmux new -s sucoder-sample" in _output(result)


def test_collaborate_dry_run_describes_the_reexec_and_stays(tmp_path, monkeypatch):
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=False)
    calls = _install_manager(monkeypatch)
    result = CliRunner().invoke(
        cli.app, ["--config", str(config_path), "collaborate", "--dry-run", "sample"],
    )
    assert result.exit_code == 0, _output(result)
    assert execs == []
    assert "[dry-run] would re-run inside a local tmux session" in _output(result)
    assert [name for name, _ in calls] == ["bootstrap"]


def test_collaborate_attaches_to_an_existing_local_session(tmp_path, monkeypatch):
    """A second `collaborate` for a running local session attaches, not duplicates."""
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=False, session_exists=True)
    monkeypatch.setattr(
        cli, "_build_manager_for_mirror",
        lambda *a, **kw: pytest.fail("a second agent must not be launched"),
    )
    result = CliRunner().invoke(
        cli.app, ["--config", str(config_path), "collaborate", "sample"],
    )
    assert result.exit_code == 0, _output(result)
    assert execs == [("tmux", ["tmux", "attach-session", "-t", "=sucoder-sample"])]
    assert "already exists; attaching to it" in _output(result)


def test_agents_run_takes_the_same_tmux_preamble(tmp_path, monkeypatch):
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(
        monkeypatch, inside=False, argv=("sucoder", "agents-run", "sample", "--no-sync"),
    )
    monkeypatch.setattr(
        cli, "_build_manager_for_mirror",
        lambda *a, **kw: pytest.fail("launch must not run in the outer process"),
    )
    result = CliRunner().invoke(
        cli.app, ["--config", str(config_path), "agents-run", "sample", "--no-sync"],
    )
    assert result.exit_code == 0, _output(result)
    assert execs[0][1][-1] == "sucoder agents-run sample --no-sync"


def test_collaborate_remote_inside_tmux_warns_before_the_ssh(tmp_path, monkeypatch):
    """`-T target collaborate` from inside tmux: name the nesting up front.

    The warning must come from the preamble, before the manager (and so
    before any ControlMaster or allocation) exists; the launch continues.
    """
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=True)
    calls = _install_manager(monkeypatch)
    result = CliRunner().invoke(
        cli.app,
        ["--config", str(config_path), "-T", "plain-remote", "collaborate", "sample"],
    )
    assert result.exit_code == 0, _output(result)
    assert execs == []
    assert [name for name, _ in calls] == ["bootstrap"]
    text = _output(result)
    assert 'inside tmux session "main"' in text
    assert "`C-b C-b d` detaches the remote session" in text


def test_collaborate_remote_outside_tmux_says_nothing(tmp_path, monkeypatch):
    config_path = _local_mirror_config(tmp_path)
    _tmux_scene(monkeypatch, inside=False)
    _install_manager(monkeypatch)
    result = CliRunner().invoke(
        cli.app,
        ["--config", str(config_path), "-T", "plain-remote", "collaborate", "sample"],
    )
    assert result.exit_code == 0, _output(result)
    assert "note:" not in _output(result)


def test_attach_local_mirror_attaches_from_outside_tmux(tmp_path, monkeypatch):
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=False, session_exists=True)
    result = CliRunner().invoke(cli.app, ["--config", str(config_path), "attach", "sample"])
    assert result.exit_code == 0, _output(result)
    assert execs == [("tmux", ["tmux", "attach-session", "-t", "=sucoder-sample"])]


def test_attach_local_mirror_switches_client_from_inside_the_same_server(tmp_path, monkeypatch):
    """Inside tmux on the default server, attach would be refused as nested; switch instead."""
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=True, session_exists=True)
    ran: list = []

    def fake_run(argv, **kwargs):
        ran.append(list(argv))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    result = CliRunner().invoke(cli.app, ["--config", str(config_path), "attach", "sample"])
    assert result.exit_code == 0, _output(result)
    assert execs == []
    assert ran == [["tmux", "switch-client", "-t", "=sucoder-sample"]]


def test_attach_local_mirror_without_a_session_explains(tmp_path, monkeypatch):
    config_path = _local_mirror_config(tmp_path)
    execs = _tmux_scene(monkeypatch, inside=False, session_exists=False)
    result = CliRunner().invoke(cli.app, ["--config", str(config_path), "attach", "sample"])
    assert result.exit_code == 1, _output(result)
    assert execs == []
    assert "No local tmux session sucoder-sample" in _output(result)


def test_attach_local_mirror_refuses_cluster_flags(tmp_path, monkeypatch):
    config_path = _local_mirror_config(tmp_path)
    _tmux_scene(monkeypatch, inside=False, session_exists=True)
    result = CliRunner().invoke(
        cli.app, ["--config", str(config_path), "attach", "sample", "--node", "n0001"],
    )
    assert result.exit_code == 1, _output(result)
    assert "this mirror is local" in _output(result)


@pytest.mark.parametrize("command", [
    ["message"], ["peek"], ["pull"], ["status"],
    ["tunnel", "up"], ["list", "mirrors"], ["relay", "message"],
])
def test_subcommand_help_needs_no_config_or_startup(monkeypatch, command):
    # Outside a repository with no config file, every --help used to fail
    # with "Not inside a git repository" before Click reached the help.
    from sucoder import tunnel

    def refuse(*args, **kwargs):
        raise AssertionError("--help loaded configuration or ran startup checks")
    for name in ("load_config", "build_default_config", "run_startup_checks"):
        monkeypatch.setattr(cli, name, refuse)
    # relay_main sets this module global; restore it for later tests.
    monkeypatch.setattr(tunnel, "_NONINTERACTIVE", tunnel._NONINTERACTIVE)
    result = CliRunner().invoke(cli.app, [*command, "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage:" in _plain_output(result)


@pytest.mark.parametrize("arguments", [
    ["message", "sample", "hello"],
    ["message", "sample", "--", "--help"],  # an operand after --, not the option
])
def test_commands_without_the_help_option_still_load_config(monkeypatch, tmp_path, arguments):
    calls = []

    def probe(*args, **kwargs):
        calls.append(args)
        raise cli.ConfigError("probe")
    monkeypatch.setattr(cli, "_default_config_path", lambda: tmp_path / "absent.yaml")
    monkeypatch.setattr(cli, "build_default_config", probe)
    result = CliRunner().invoke(cli.app, arguments)
    assert calls, result.output
    assert result.exit_code == 2
    assert "probe" in result.output


# --- collaborate --node on a confined target ------------------------------


def _node_pin_run(tmp_path, monkeypatch, *, confined, node="n0035.savio4"):
    """Invoke ``-T fake-slurm collaborate sample --node NODE`` and stop at
    the manager build.  Returns ``(result, seen_obj, session)``: the
    ctx.obj the manager was built with (None if never reached) and the
    session record afterwards."""
    from sucoder import session as session_mod

    config_path = _slurm_config(tmp_path)
    if confined:
        text = config_path.read_text().replace(
            "      account: test_acct\n", "      account: test_acct\n      confined: true\n",
        )
        config_path.write_text(text)
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(session_mod, "_session_dir", lambda: sessions)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    # A live job on another node, recorded the way a confined launch does.
    sess = session_mod.RemoteSession(
        mirror_name="sample", target_name="fake-slurm",
        slurm_job_id=4242, compute_node="n0001.savio4",
    )
    sess.save()
    seen = {}

    def fake_manager(config, logger, dry_run, mirror, cli_ctx=None):
        seen["obj"] = dict(cli_ctx.obj or {})
        raise typer.Exit(code=0)      # captured what we need; skip the launch

    monkeypatch.setattr(cli, "_build_manager_for_mirror", fake_manager)
    result = CliRunner().invoke(
        cli.app,
        ["--config", str(config_path), "-T", "fake-slurm", "collaborate", "sample",
         "--no-sync", "--no-tmux", "--node", node],
    )
    after = session_mod.RemoteSession.load("sample", target_name="fake-slurm")
    return result, seen.get("obj"), after


def test_collaborate_node_on_confined_target_pins_the_executor_not_the_session(
    tmp_path, monkeypatch,
):
    """A confined launch submits its own sbatch and never read the
    session's compute_node, so --node was dropped without a word.  The
    node now rides ctx.obj to the executor, and the record keeps the live
    job's id so the reuse probe still sees it."""
    result, obj, after = _node_pin_run(tmp_path, monkeypatch, confined=True)
    assert obj is not None, _plain_output(result)
    assert obj["confined_node"] == "n0035.savio4"
    assert after.slurm_job_id == 4242, "the live job must stay recorded"
    assert after.compute_node == "n0001.savio4"


def test_collaborate_node_on_unconfined_target_still_pins_the_session(
    tmp_path, monkeypatch,
):
    """The unconfined (salloc/adopt) path keeps its record-based pin."""
    result, obj, after = _node_pin_run(tmp_path, monkeypatch, confined=False)
    assert obj is not None, _plain_output(result)
    assert "confined_node" not in obj
    assert after.slurm_job_id is None
    assert after.compute_node == "n0035.savio4"


@pytest.mark.parametrize("confined", [True, False])
def test_collaborate_node_rejects_a_name_that_is_not_a_hostname(
    tmp_path, monkeypatch, confined,
):
    """The node is one word of a remote command string; shell syntax is
    refused before anything is built or saved."""
    result, obj, after = _node_pin_run(
        tmp_path, monkeypatch, confined=confined, node="n0035;true",
    )
    assert result.exit_code == 2, _plain_output(result)
    assert "not a node name" in _plain_output(result)
    assert obj is None
    assert after.slurm_job_id == 4242 and after.compute_node == "n0001.savio4"


@pytest.mark.parametrize("confined", [True, False])
def test_build_executor_carries_the_node_pin_only_when_confined(
    tmp_path, monkeypatch, confined,
):
    import logging
    import click

    captured, _ = _install_build_executor_fakes(monkeypatch, tmp_path)
    config = Config(human_user="coder", mirror_root=tmp_path / "mirrors")
    settings = _confined_mirror_settings(tmp_path, confined=confined)
    cli_ctx = click.Context(click.Command("collaborate"), obj={"confined_node": "n0035.savio4"})

    cli._build_executor(
        config, logging.getLogger("t"), dry_run=False, mirror_settings=settings,
        cli_ctx=cli_ctx,
    )

    if confined:
        assert captured["kwargs"]["confined_nodelist"] == "n0035.savio4"
    else:
        assert "confined_nodelist" not in captured["kwargs"]
