"""Status records for ``sucoder attention`` (docs/attention.org)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sucoder import attention as att
from sucoder import cli
from sucoder.config import AgentLauncher, AttentionConfig, ConfigError, _parse_attention

from tests.test_reply_launch import _claude_launch


@pytest.fixture(autouse=True)
def _no_real_processes(monkeypatch):
    """The CLI scans /proc for live sessions; keep this host's out of tests."""
    monkeypatch.setattr(att, "scan_local_launches", lambda **kw: [])
    monkeypatch.setattr(att, "scan_local_project_servers", lambda **kw: [])


def _hook(key, payload, directory, *, event=None):
    """Run the hook exactly as Claude would: ``sh -c`` with the payload on stdin."""
    return subprocess.run(
        ["sh", "-c", att.hook_shell_command(key, event=event)],
        input=payload, text=True, capture_output=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(directory), att.DIR_ENV: str(directory)},
        timeout=10,
    )


def _payload(event, **extra):
    return json.dumps({"hook_event_name": event, "session_id": "s-1", "cwd": "/w",
                       "transcript_path": "/home/coder/.claude/projects/-w/s-1.jsonl", **extra})


# -- the hook ---------------------------------------------------------------

@pytest.mark.parametrize("event, state", [
    ("SessionStart", "idle"), ("UserPromptSubmit", "working"), ("Stop", "idle"),
    ("Notification", "waiting"), ("SessionEnd", "ended"),
])
def test_the_hook_writes_a_record_that_parses_to_the_event_state(tmp_path, event, state):
    result = _hook("Proj--savio", _payload(event, message="Claude needs your permission to use Bash"), tmp_path)
    assert result.returncode == 0
    record = tmp_path / "Proj--savio.rec"
    status = att.parse_record("Proj--savio", record.read_text())
    assert (status.state, status.event, status.mirror, status.target) == (state, event, "Proj", "savio")
    assert status.session_id == "s-1" and status.cwd == "/w" and status.host
    assert status.transcript_path == "/home/coder/.claude/projects/-w/s-1.jsonl"
    assert abs(status.at - time.time()) < 30
    assert [p.name for p in tmp_path.iterdir()] == ["Proj--savio.rec"]  # no temp file left


def test_each_event_replaces_the_record(tmp_path):
    _hook("P--local", _payload("Notification", message="waiting"), tmp_path)
    _hook("P--local", _payload("UserPromptSubmit"), tmp_path)
    assert att.parse_record("P--local", (tmp_path / "P--local.rec").read_text()).state == "working"


@pytest.mark.parametrize("directory_mode, record_mode", [(0o700, 0o600), (0o770, 0o640), (0o2750, 0o640)])
def test_hook_under_private_umask_respects_directory_sharing(tmp_path, directory_mode, record_mode):
    records = tmp_path / "records"
    records.mkdir()
    records.chmod(directory_mode)
    cmd = "umask 077; " + att.hook_shell_command("P--local")
    result = subprocess.run(["sh", "-c", cmd], input=_payload("Stop"), text=True, capture_output=True,
                            env={"PATH": "/usr/bin:/bin", att.DIR_ENV: str(records)}, timeout=10)
    assert result.returncode == 0, result.stderr
    assert records.stat().st_mode & 0o7777 == directory_mode
    assert (records / "P--local.rec").stat().st_mode & 0o777 == record_mode


def test_post_tool_use_records_the_event_name_and_not_the_tool_output(tmp_path):
    secret = "tool output that must not be copied"
    result = _hook("P--local", _payload("PostToolUse", tool_response=secret), tmp_path, event="PostToolUse")
    text = (tmp_path / "P--local.rec").read_text()
    assert result.returncode == 0 and secret not in text
    assert att.parse_record("P--local", text).state == "working"


def test_the_hook_never_fails_the_agent(tmp_path):
    blocked = tmp_path / "file-not-dir"
    blocked.write_text("")
    result = subprocess.run(
        ["sh", "-c", att.hook_shell_command("P--local")], input=_payload("Stop"), text=True,
        capture_output=True, env={"PATH": "/usr/bin:/bin", att.DIR_ENV: str(blocked / "sub")},
    )
    assert result.returncode == 0 and result.stdout == ""


@pytest.mark.parametrize("key", ["a b", "x;rm", "../up", "$(id)", ""])
def test_unsafe_keys_are_refused(key):
    with pytest.raises(ValueError):
        att.hook_shell_command(key)


def test_keys_are_sanitized_and_pair_mirror_with_target():
    assert att.attention_key("SuCoder", "savio") == "SuCoder--savio"
    assert att.attention_key("SuCoder", None) == "SuCoder--local"
    assert att.attention_key("my repo;x", "t/1") == "my_repo_x--t_1"
    assert att.attention_key(".hidden", None) == "_.hidden--local"
    assert att.split_key("K-Aggregators--carleton-htc") == ("K-Aggregators", "carleton-htc")


def test_settings_install_one_hook_per_event():
    settings = json.loads(att.claude_settings_json("P--t"))
    assert set(settings["hooks"]) == set(att.CLAUDE_EVENTS)
    for event, groups in settings["hooks"].items():
        (hook,) = groups[0]["hooks"]
        assert hook["type"] == "command" and "P--t.rec" in hook["command"]


# -- parsing and rendering -------------------------------------------------

@pytest.mark.parametrize("text", [
    "", "garbage", "sucoder-attention-v1\t1\n", "sucoder-attention-v1\tx\th\n{not json",
    "sucoder-attention-v1\t1\th\n[1, 2]", "other-v9\t1\th\n" + _payload("Stop"),
])
def test_a_malformed_record_reads_as_unknown(text):
    assert att.parse_record("M--t", text).state == "unknown"


def test_the_remote_listing_script_round_trips_through_the_parser(tmp_path):
    _hook("A--savio", _payload("Notification", message="perm"), tmp_path)
    _hook("B--savio", _payload("Stop"), tmp_path)
    (tmp_path / ".A--savio.123").write_text("temp file, not a record")
    out = subprocess.run(["sh", "-c", att.LIST_RECORDS_SH], capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", att.DIR_ENV: str(tmp_path)}).stdout
    statuses = {s.key: s for s in att.parse_listing(out, source="savio")}
    assert set(statuses) == {"A--savio", "B--savio"}
    assert statuses["A--savio"].state == "waiting" and statuses["A--savio"].message == "perm"
    assert statuses["B--savio"].source == "savio"


def test_an_empty_directory_lists_nothing(tmp_path):
    out = subprocess.run(["sh", "-c", att.LIST_RECORDS_SH], capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", att.DIR_ENV: str(tmp_path / "absent")})
    assert out.returncode == 0 and att.parse_listing(out.stdout, source="x") == []


def _status(key, state, at, message=None):
    mirror, target = att.split_key(key)
    return att.Status(key=key, mirror=mirror, target=target, state=state, at=at, host="n1.savio", message=message)


def test_waiting_sorts_first_and_longest_waiting_leads():
    now = 1000.0
    rows = [_status("W1--t", "waiting", 990), _status("R--t", "working", 100),
            _status("W2--t", "waiting", 500), _status("I--t", "idle", 900), _status("E--t", "ended", 1)]
    assert [s.key for s in att.sort_statuses(rows, now)] == ["W2--t", "W1--t", "I--t", "R--t", "E--t"]
    line = att.render_tmux(rows, now)
    assert line == "WAIT W2(8m) W1(10s) | run 1 | idle 1"
    table = att.render_table(rows, now)
    assert table.splitlines()[1].startswith("waiting  8m")
    assert "[permission]" not in table  # no kind recorded, none shown


def test_the_newest_record_wins_for_a_key_seen_twice():
    merged = att.merge_statuses([_status("A--t", "working", 10), _status("A--t", "waiting", 20)])
    assert [(s.key, s.state) for s in merged] == [("A--t", "waiting")]


def test_ended_cutoff_uses_event_time_and_only_hides_shown_ended_rows():
    now = 1_000_000
    cutoff = now - 48 * 3600
    rows = [_status("Old--t", "ended", cutoff - 1), _status("Exact--t", "ended", cutoff),
            _status("Recent--t", "ended", cutoff + 1), _status("Undated--t", "ended", None),
            _status("Live--t", "working", 1), _status("Hidden--t", "ended", 1)]
    rows[-1].shown = False
    line = att.render_tmux(rows, now)
    table = att.render_table(rows, now)
    assert "Old" not in table and "Hidden" not in table and "1 ended session hidden" in table
    assert all(name in table for name in ("Exact", "Recent", "Undated", "Live", "--all"))
    full = att.render_table(rows, now, ended_ttl_hours=0)
    assert "Old" in full and "Hidden" not in full and "--all" not in full
    assert att.render_tmux(rows, now) == line == "run 1"
    assert not att.waiting_requests(rows)
    assert att.render_table(rows[:1], now) == "1 ended session hidden (use --all to show)"


def _waiting(key, at, kind="permission"):
    status = _status(key, "waiting", at)
    status.kind = kind
    return status


def test_a_request_notifies_once_and_a_new_event_notifies_again():
    notified = att.waiting_requests([_waiting("B--t", 5), _status("D--t", "idle", 4)])
    assert notified == {("B--t", 5)}
    now = [_waiting("A--t", 9), _waiting("B--t", 5), _waiting("C--t", 3), _status("D--t", "idle", 4)]
    assert [s.key for s in att.due_notifications(now, notified, 10)] == ["A--t", "C--t"]
    assert att.due_notifications(now, notified, 10) == []
    assert [s.key for s in att.due_notifications([_waiting("B--t", 6)], notified, 10)] == ["B--t"]


def test_notifications_filter_by_kind_and_wait_until_due():
    notified = set()
    rows = [_waiting("P--t", 100, "permission"), _waiting("I--t", 100, "idle"), _waiting("Q--t", 100, None)]
    assert [s.key for s in att.due_notifications(rows, notified, 200, kinds=["permission", "other"],
                                                  after_seconds=300)] == []
    assert notified == set()  # not yet due is not notified
    due = att.due_notifications(rows, notified, 400, kinds=["permission", "other"], after_seconds=300)
    assert [s.key for s in due] == ["P--t", "Q--t"]


@pytest.mark.parametrize("ntype, message, state, kind", [
    ("permission_prompt", "Claude needs your permission to use Bash", "waiting", "permission"),
    ("idle_prompt", "Claude is waiting for your input", "waiting", "idle"),
    ("elicitation_dialog", "Pick one", "waiting", "question"),
    ("auth_success", "Logged in", "unknown", None),
    (None, "Claude needs your permission to use Edit", "waiting", "permission"),
    (None, "Claude is waiting for your input", "waiting", "idle"),
    (None, "Something new", "waiting", "other"),
])
def test_notification_kinds(tmp_path, ntype, message, state, kind):
    extra = {"message": message, **({"notification_type": ntype} if ntype else {})}
    _hook("K--t", _payload("Notification", **extra), tmp_path)
    status = att.parse_record("K--t", (tmp_path / "K--t.rec").read_text())
    assert (status.state, status.kind) == (state, kind)


def test_only_blocking_notification_types_fire_the_hook():
    settings = json.loads(att.claude_settings_json("P--t"))
    matcher = settings["hooks"]["Notification"][0]["matcher"]
    assert set(matcher.split("|")) == set(att.WAITING_TYPES)
    assert "auth_success" not in matcher
    assert all("matcher" not in groups[0] for event, groups in settings["hooks"].items() if event != "Notification")


def test_the_cache_round_trips():
    rows = [_waiting("A--t", 9)]
    payload = json.loads(json.dumps(att.cache_payload(rows, errors=["x"], now=10)))
    assert att.statuses_from_cache(payload) == rows


# -- configuration ---------------------------------------------------------

def test_attention_config_defaults_off_and_notifies_every_kind_at_once():
    parsed = _parse_attention(None)
    assert parsed == AttentionConfig(hooks=False, notify_command=[])
    assert parsed.notify_kinds == list(att.NOTIFY_KINDS) and parsed.notify_after_minutes == 0


def test_attention_config_parses_the_push_filter():
    parsed = _parse_attention({"notify_kinds": ["permission", "question"], "notify_after_minutes": 2.5})
    assert parsed.notify_kinds == ["permission", "question"] and parsed.notify_after_minutes == 2.5
    assert _parse_attention({"notify_kinds": "permission"}).notify_kinds == ["permission"]


def test_ended_cutoff_config_uses_whole_hours_and_zero_disables_it():
    assert _parse_attention(None).ended_ttl_hours == _parse_attention({}).ended_ttl_hours == 48
    for hours in (0, 12, 72):
        assert _parse_attention({"ended_ttl_hours": hours}).ended_ttl_hours == hours
    for bad in (-1, True, 0.5, "12", None):
        with pytest.raises(ConfigError, match="ended_ttl_hours"):
            _parse_attention({"ended_ttl_hours": bad})


def test_attention_config_parses_and_splits_a_command_string():
    parsed = _parse_attention({"hooks": True, "notify_command": "curl -s -d hi https://ntfy.sh/x"})
    assert parsed == AttentionConfig(hooks=True, notify_command=["curl", "-s", "-d", "hi", "https://ntfy.sh/x"])


@pytest.mark.parametrize("raw", [
    [], {"hooks": "yes"}, {"hook": True}, {"notify_command": [1]}, {"notify_command": ["", "x"]},
    {"notify_kinds": []}, {"notify_kinds": ["urgent"]}, {"notify_after_minutes": -1},
    {"notify_after_minutes": "5"}, {"notify_after_minutes": True},
])
def test_attention_config_rejects_malformed_input(raw):
    with pytest.raises(ConfigError):
        _parse_attention(raw)


# -- launch ------------------------------------------------------------------

def _hooked_launch(tmp_path, monkeypatch, command, *, hooks=True, target="savio"):
    import sucoder.mirror as mirror_module

    original = mirror_module.MirrorManager.launch_agent

    def launch(self, *args, **kwargs):
        self.config.attention = AttentionConfig(hooks=hooks)
        self.target_name = target
        return original(self, *args, **kwargs)

    monkeypatch.setattr(mirror_module.MirrorManager, "launch_agent", launch)
    return _claude_launch(tmp_path, monkeypatch, command)


def test_a_claude_launch_gets_hook_settings_keyed_by_mirror_and_target(tmp_path, monkeypatch):
    _, argv = _hooked_launch(tmp_path, monkeypatch, ["claude"])
    assert argv.count("--settings") == 1
    settings = json.loads(argv[argv.index("--settings") + 1])
    assert set(settings["hooks"]) == set(att.CLAUDE_EVENTS)
    assert argv[0] == "claude"  # no environment prefix: the key is in the command
    assert "sample--savio.rec" in settings["hooks"]["Stop"][0]["hooks"][0]["command"]


def test_a_remote_launch_without_a_target_name_is_not_labelled_local(tmp_path, monkeypatch):
    _, argv = _hooked_launch(tmp_path, monkeypatch, ["claude"], target=None)
    assert "sample--remote.rec" in argv[argv.index("--settings") + 1]


def test_hooks_are_off_unless_configured(tmp_path, monkeypatch):
    _, argv = _hooked_launch(tmp_path, monkeypatch, ["claude"], hooks=False)
    assert "--settings" not in argv


@pytest.mark.parametrize("command", [["gemini"], ["claude", "--settings", "mine.json"], ["claude", "--settings=x"]])
def test_other_harnesses_and_operator_settings_are_left_alone(tmp_path, monkeypatch, command):
    _, argv = _hooked_launch(tmp_path, monkeypatch, command)
    assert sum(1 for a in argv if a.startswith("--settings")) == (0 if command == ["gemini"] else 1)
    if command[0] == "claude":
        assert command[-1] in argv


# -- the command -------------------------------------------------------------

def _cli_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        f"human_user: coder\nagent_user: coder\nmirror_root: {tmp_path}\n"
        "attention:\n  hooks: true\n"
    )
    return path


def test_the_command_lists_local_records_and_writes_the_cache(tmp_path, monkeypatch):
    records = tmp_path / "records"
    records.mkdir()
    _hook("Proj--local", _payload("Notification", message="Claude is waiting for your input"), records)
    monkeypatch.setenv(att.DIR_ENV, str(records))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    cache = tmp_path / "cache.json"
    result = CliRunner().invoke(cli.app, ["--config", str(_cli_config(tmp_path)), "attention",
                                          "--local-only", "--cache", str(cache)])
    assert result.exit_code == 0, result.output
    assert "waiting" in result.output and "Proj" in result.output and "waiting for your input" in result.output
    assert json.loads(cache.read_text())["sessions"][0]["key"] == "Proj--local"

    line = CliRunner().invoke(cli.app, ["attention", "--tmux", "--cache", str(cache)])
    assert line.exit_code == 0 and line.output.startswith("WAIT Proj(")


def test_the_tmux_line_marks_a_stale_or_missing_cache(tmp_path):
    cache = tmp_path / "cache.json"
    assert CliRunner().invoke(cli.app, ["attention", "--tmux", "--cache", str(cache)]).output.strip() == "attn: no data"
    cache.write_text(json.dumps(att.cache_payload([], errors=["savio: not inspected"], now=time.time() - 3600)))
    out = CliRunner().invoke(cli.app, ["attention", "--tmux", "--cache", str(cache)]).output.strip()
    assert out.startswith("attn STALE") and out.endswith("!1")


def test_notify_describes_the_session_in_the_environment(tmp_path):
    import logging

    out = tmp_path / "env.txt"
    command = ["sh", "-c", f'printf "%s|%s|%s|%s" "$SUCODER_ATTENTION_MIRROR" '
                           f'"$SUCODER_ATTENTION_TARGET" "$SUCODER_ATTENTION_KIND" "$SUCODER_ATTENTION_MESSAGE" > {out}']
    status = _waiting("Proj--savio", 100)
    status.message = "perm"
    cli._attention_notify(command, status, 160, logging.getLogger("t"))
    assert out.read_text() == "Proj|savio|permission|perm"


def test_cached_lists_without_collecting(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_collect_attention", lambda *a, **k: pytest.fail("must not collect"))
    cache = tmp_path / "cache.json"
    args = ["--config", str(_cli_config(tmp_path)), "attention", "--cached", "--cache", str(cache)]
    missing = CliRunner().invoke(cli.app, args)
    assert missing.exit_code == cli.EXIT_UNAVAILABLE and "--watch" in missing.output
    cache.write_text(json.dumps(att.cache_payload([_waiting("Proj--savio", time.time() - 90)], errors=[])))
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0 and "(cached" in result.output and "[permission]" in result.output


@pytest.mark.parametrize("agents", [[], ["codex"], ["codex", "claude"]])
def test_cached_needs_no_agent_config_or_repository(tmp_path, agents):
    home, commands = tmp_path / "reader", tmp_path / "bin"
    home.mkdir()
    commands.mkdir()
    for agent in agents:
        stub = commands / agent
        stub.write_text("#!/bin/sh\nexit 99\n")
        stub.chmod(0o700)
    cache = tmp_path / "shared.json"
    payload = att.cache_payload([_waiting("Proj--savio", 10)], errors=[], now=100)
    cache.write_text(json.dumps(payload))
    before = cache.stat()
    result = subprocess.run(
        [sys.executable, "-B", "-c", "from sucoder.cli import app; app()", "attention",
         "--cached", "--cache", str(cache), "--json"],
        cwd=home, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
        env={"HOME": str(home), "USER": "reader", "PATH": str(commands),
             "PYTHONPATH": str(Path(cli.__file__).resolve().parents[1])},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == payload
    assert not (home / ".sucoder").exists()
    assert cache.stat().st_ino == before.st_ino and cache.stat().st_mtime_ns == before.st_mtime_ns


def test_local_cache_choices_do_not_start_up_or_choose_a_write_target(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    default = tmp_path / ".sucoder" / "attention.json"
    default.parent.mkdir()
    shared = tmp_path / "shared.json"
    for path, name in [(default, "Mine"), (shared, "Other")]:
        path.write_text(json.dumps(att.cache_payload([_waiting(name + "--local", 1)], errors=[], now=2)))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: pytest.fail("startup"))
    monkeypatch.setattr(cli, "_collect_attention", lambda *a, **k: pytest.fail("collected"))
    args = ["-c", str(_cli_config(tmp_path)), "attention"]
    runner = CliRunner()
    monkeypatch.delenv("SUCODER_ATTENTION_CACHE", raising=False)
    assert "Mine" in runner.invoke(cli.app, [*args, "--cached"]).output
    monkeypatch.setenv("SUCODER_ATTENTION_CACHE", str(shared))
    for mode in ("--cached", "--tmux"):
        result = runner.invoke(cli.app, [*args, mode])
        assert result.exit_code == 0 and "Other" in result.output
        chosen = runner.invoke(cli.app, [*args, mode, "--cache", str(default)])
        assert chosen.exit_code == 0 and "Mine" in chosen.output
    missing = runner.invoke(cli.app, ["-c", str(tmp_path / "missing"), "attention", "--cached"])
    assert missing.exit_code == 2 and "Configuration" in missing.output
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_collect_attention", lambda *a, **k: ([], []))
    assert runner.invoke(cli.app, [*args, "--local-only"]).exit_code == 0
    assert json.loads(default.read_text())["sessions"] == []
    assert json.loads(shared.read_text())["sessions"][0]["mirror"] == "Other"


@pytest.mark.parametrize("mode, expected", [
    (0o700, 0o600), (0o710, 0o600), (0o755, 0o600),
    (0o750, 0o640), (0o770, 0o640), (0o2750, 0o640),
])
def test_cache_replacements_follow_directory_sharing(tmp_path, mode, expected):
    directory = tmp_path / "cache"
    directory.mkdir()
    directory.chmod(mode)
    cache = directory / "attention.json"
    for mask in (0o077, 0o007, 0o022):
        previous = os.umask(mask)
        try:
            cli._write_attention_cache(cache, {"pass": mask})
        finally:
            os.umask(previous)
        assert json.loads(cache.read_text()) == {"pass": mask}
        assert cache.stat().st_mode & 0o777 == expected
        assert cache.stat().st_gid == directory.stat().st_gid
        assert directory.stat().st_mode & 0o7777 == mode
        assert list(directory.iterdir()) == [cache]


def test_cache_keeps_the_previous_pass_if_replacement_fails(tmp_path, monkeypatch):
    cache = tmp_path / "attention.json"
    cache.write_text("previous")

    def fail(source, destination):
        assert cache.read_text() == "previous"
        assert json.loads(Path(source).read_text()) == {"pass": 2}
        raise OSError("cannot publish")

    monkeypatch.setattr(os, "replace", fail)
    cli._write_attention_cache(cache, {"pass": 2})
    assert cache.read_text() == "previous" and list(tmp_path.iterdir()) == [cache]


def test_unreadable_shared_cache_reports_the_permission_problem(tmp_path, monkeypatch):
    cache = tmp_path / "private.json"
    read = Path.read_text

    def restricted(path, *args, **kwargs):
        if path == cache:
            raise PermissionError(13, "Permission denied")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", restricted)
    monkeypatch.setenv("HOME", str(tmp_path))
    result = CliRunner().invoke(cli.app, ["attention", "--cached", "--cache", str(cache)])
    assert result.exit_code == cli.EXIT_UNAVAILABLE
    assert "Permission denied" in result.output and str(cache) in result.output


def test_a_flag_as_a_filename_cannot_bypass_collection_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_collect_attention", lambda *a, **k: pytest.fail("collected"))
    args = ["-c", str(_cli_config(tmp_path)), "attention", "--cache", "--cached"]
    assert CliRunner().invoke(cli.app, args).exit_code == 2


def test_choosing_two_modes_is_refused(tmp_path):
    result = CliRunner().invoke(cli.app, ["attention", "--tmux", "--cached"])
    assert result.exit_code == 2


@pytest.mark.parametrize("mode", [[], ["--cached"], ["--watch", "30"]], ids=["fresh", "cache", "watch"])
def test_ended_history_is_a_display_choice(tmp_path, monkeypatch, mode):
    now = 1_000_000
    rows = [_status("Old--t", "ended", now - 3601), _status("Exact--t", "ended", now - 3600),
            _status("Recent--t", "ended", now - 3599), _status("Current--t", "idle", 1)]
    cache = tmp_path / "attention.json"
    captured = att.cache_payload(rows, errors=[], now=now - 60, inventory={"capture_id": "keep"})
    captured["sessions"][0]["future_field"] = "kept"
    original = json.dumps(captured)
    cache.write_text(original)
    config = _cli_config(tmp_path)
    with config.open("a") as out:
        out.write("  ended_ttl_hours: 1\n")
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_collect_attention", lambda *a, **k: (rows, []))
    monkeypatch.setattr(time, "time", lambda: now)

    def stop(interval):
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", stop)
    args = ["-c", str(config), "attention", "--local-only", "--cache", str(cache), *mode]

    def listing(*flags):
        result = CliRunner().invoke(cli.app, [*args, *flags])
        assert result.exit_code == 0, (result.output, result.exception)
        return result.output

    visible = listing()
    assert "Old" not in visible and "1 ended session hidden" in visible
    assert all(name in visible for name in ("Exact", "Recent", "Current"))
    assert "Old" in listing("--all")
    payload = json.loads(listing("--json"))
    assert json.loads(listing("--json", "--all")) == payload
    assert [row["mirror"] for row in payload["sessions"]] == ["Old", "Exact", "Recent", "Current"]
    assert [row.get("stale", False) for row in payload["sessions"]] == [True, False, False, False]
    if "--cached" in mode:
        assert cache.read_text() == original
        assert payload["sessions"][0]["future_field"] == "kept"
        assert payload["inventory"] == captured["inventory"] and payload["collected_at"] == now - 60
    else:
        assert json.loads(cache.read_text()) == att.cache_payload(rows, errors=[], now=now)


# -- through the session relay ---------------------------------------------

_RELAY = "session_relay:\n  user: somebody-else\n  command: /opt/sucoder/bin/sucoder\n"


def _relay_config(tmp_path):
    path = tmp_path / "relay.yaml"
    path.write_text(f"human_user: coder\nagent_user: coder\nmirror_root: {tmp_path}\n" + _RELAY)
    return path


def _sudo(monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


@pytest.mark.parametrize("flags, relayed", [
    ([], []), (["--json", "--cached"], ["--json", "--cached"]), (["-v"], ["--verbose"]),
])
def test_the_agent_account_reads_through_the_relay(tmp_path, monkeypatch, flags, relayed):
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    calls = _sudo(monkeypatch)
    result = CliRunner().invoke(cli.app, ["--config", str(_relay_config(tmp_path)), "attention", *flags])
    assert result.exit_code == 0, result.output
    argv = ["/opt/sucoder/bin/sucoder", "relay", "attention", *relayed]
    assert calls == [["sudo", "-n", "-u", "somebody-else", "-l", *argv], ["sudo", "-n", "-u", "somebody-else", *argv]]


def test_cached_respects_the_relay_and_its_own_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: pytest.fail("startup"))
    shared = tmp_path / "shared.json"
    shared.write_text(json.dumps(att.cache_payload([_waiting("Reader--local", 1)], errors=[])))
    monkeypatch.setenv("SUCODER_ATTENTION_CACHE", str(shared))
    args = ["--config", str(_relay_config(tmp_path)), "attention", "--cached"]
    runner = CliRunner()
    calls = _sudo(monkeypatch)
    assert runner.invoke(cli.app, [*args, "--cache", str(shared)]).exit_code == 2
    assert "Reader" in runner.invoke(cli.app, [*args, "--local-only"]).output
    assert not calls
    assert runner.invoke(cli.app, args).exit_code == 0
    assert calls[-1][-3:] == ["relay", "attention", "--cached"] and str(shared) not in calls[-1]

    # Even a preserved environment variable cannot choose the relay's file.
    from sucoder import tunnel
    monkeypatch.setattr(tunnel, "_NONINTERACTIVE", False)
    monkeypatch.setenv("HOME", cli.pwd.getpwuid(os.geteuid()).pw_dir)
    monkeypatch.setattr(cli, "_default_config_path", lambda: tmp_path / "config.yaml")
    _cli_config(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    own = tmp_path / ".sucoder" / "attention.json"
    own.parent.mkdir()
    own.write_text(json.dumps(att.cache_payload([_waiting("Owner--local", 1)], errors=[])))
    result = runner.invoke(cli.app, ["relay", "attention", "--cached"])
    assert result.exit_code == 0 and "Owner" in result.output and "Reader" not in result.output


@pytest.mark.parametrize("flags", [["--watch", "30"], ["--cache", "/tmp/x.json"]])
def test_watch_and_a_chosen_cache_are_not_relayed(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    calls = _sudo(monkeypatch)
    result = CliRunner().invoke(cli.app, ["--config", str(_relay_config(tmp_path)), "attention", *flags])
    assert result.exit_code == 2 and calls == []


def test_local_only_reads_this_accounts_records_without_the_relay(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    monkeypatch.setenv(att.DIR_ENV, str(tmp_path / "none"))
    calls = _sudo(monkeypatch)
    result = CliRunner().invoke(cli.app, ["--config", str(_relay_config(tmp_path)), "attention",
                                          "--local-only", "--cache", str(tmp_path / "c.json")])
    assert result.exit_code == 0 and calls == [] and "No attention records" in result.output


def test_all_ended_rows_through_the_relay(tmp_path, monkeypatch):
    from sucoder import tunnel
    monkeypatch.setattr(tunnel, "_NONINTERACTIVE", False)
    calls = _sudo(monkeypatch)
    args = ["--config", str(_relay_config(tmp_path)), "attention", "--cached", "--all"]
    assert CliRunner().invoke(cli.app, args).exit_code == 0
    assert calls[-1][-4:] == ["relay", "attention", "--cached", "--all"]

    monkeypatch.setenv("HOME", cli.pwd.getpwuid(os.geteuid()).pw_dir)
    config = _cli_config(tmp_path)
    monkeypatch.setattr(cli, "_default_config_path", lambda: config)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cache = tmp_path / ".sucoder" / "attention.json"
    cache.parent.mkdir()
    cache.write_text(json.dumps(att.cache_payload([_status("Old--t", "ended", 1)], errors=[])))
    relayed = ["relay", "attention", "--cached"]
    assert "Old" not in CliRunner().invoke(cli.app, relayed).output
    assert "Old" in CliRunner().invoke(cli.app, [*relayed, "--all"]).output


def test_the_relay_side_runs_one_collection_and_never_watches(tmp_path, monkeypatch):
    from sucoder import tunnel
    monkeypatch.setattr(tunnel, "_NONINTERACTIVE", False)  # the relay sets it; restored after
    path = tmp_path / "config.yaml"
    path.write_text(f"human_user: coder\nagent_user: coder\nmirror_root: {tmp_path}\n")
    monkeypatch.setattr(cli, "_default_config_path", lambda: path)
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    seen = {}
    monkeypatch.setattr(cli, "_collect_attention",
                        lambda config, **kw: (seen.update(kw) or ([_waiting("A--t", time.time())], [])))
    result = CliRunner().invoke(cli.app, ["relay", "attention", "--json"])
    assert result.exit_code == 0, result.output
    assert seen["warm_only"] is False and seen["local_only"] is False
    assert json.loads(result.output)["sessions"][0]["key"] == "A--t"
    assert (tmp_path / ".sucoder" / "attention.json").exists()


# -- examples/coordinator/attention-notify -----------------------------------

NOTIFIER = Path(__file__).resolve().parent.parent / "examples" / "coordinator" / "attention-notify"


def _run_notifier(tmp_path, **env):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "tmux.log"
    fake = bin_dir / "tmux"
    fake.write_text(f'#!/bin/sh\nfor a in "$@"; do printf "%s\\037" "$a"; done >> {log}\nprintf "\\n" >> {log}\n')
    fake.chmod(0o755)
    base = {"PATH": f"{bin_dir}:/usr/bin:/bin", "SUCODER_ATTENTION_KEY": "LSMS--savio",
            "SUCODER_ATTENTION_MIRROR": "LSMS", "SUCODER_ATTENTION_KIND": "permission",
            "SUCODER_ATTENTION_AGE": "3m"}
    result = subprocess.run(["sh", str(NOTIFIER)], env={**base, **env}, capture_output=True, text=True)
    calls = [line.split("\x1f")[:-1] for line in log.read_text().splitlines()] if log.exists() else []
    return result, calls


def test_the_notifier_types_one_clean_line_into_the_coordinator(tmp_path):
    result, calls = _run_notifier(tmp_path, COORDINATOR_PANE="coordinator",
                                  SUCODER_ATTENTION_MESSAGE="needs\nyour\x1b[31m permission")
    assert result.returncode == 0
    assert calls == [
        ["send-keys", "-t", "coordinator", "-l",
         "[attention] LSMS--savio is waiting (permission, 3m): needs your [31m permission"],
        ["send-keys", "-t", "coordinator", "Enter"],
    ]


def test_the_notifier_never_reports_the_coordinator_to_itself(tmp_path):
    result, calls = _run_notifier(tmp_path, COORDINATOR_PANE="coordinator",
                                  SUCODER_ATTENTION_MIRROR="Coordinator", SUCODER_ATTENTION_MESSAGE="m")
    assert result.returncode == 0 and calls == []


def test_the_notifier_does_nothing_unconfigured_and_survives_a_failed_post(tmp_path):
    result, calls = _run_notifier(tmp_path, SUCODER_ATTENTION_MESSAGE="m")
    assert result.returncode == 0 and calls == []
    result, _ = _run_notifier(tmp_path, NTFY_URL="http://127.0.0.1:9/x", SUCODER_ATTENTION_MESSAGE="m")
    assert result.returncode == 0


# -- untracked: live sessions without records --------------------------------

import logging
import os
import pwd
import shlex
from types import SimpleNamespace

from sucoder.executor import CommandExecutor

_SCAN = att.__dict__["scan_local_launches"]  # the real one, before the fixture patches it
_SCAN_PROJECTS = att.scan_local_project_servers


def _launch_argv(cwd, command, *, user="coder"):
    executor = CommandExecutor(human_user="ligon", agent_user=user, agent_group=user,
                               logger=logging.getLogger("t"))
    return executor._wrap_agent_command(command, env=None, umask=0o007, cwd=cwd)


SID = "b3206283-b721-4288-8d4e-591943dffdac"


def test_a_local_launch_is_recognised_from_the_launchers_own_argv():
    argv = _launch_argv("/home/coder/mirrors/SuCoder",
                        ["claude", "--system-prompt", "it's a\nprompt; cd /x || exit 1", "--session-id", SID])
    assert att.parse_launch_argv(argv, agent_user="coder") == ("/home/coder/mirrors/SuCoder", "claude", SID)
    # the bash it runs, as seen when sudo is not kept as a parent
    assert att.parse_launch_argv(argv[3:], agent_user="coder")[:2] == ("/home/coder/mirrors/SuCoder", "claude")


def test_a_quoted_mirror_path_and_a_full_agent_path_are_understood():
    argv = _launch_argv("/m/My Mirror's", ["/usr/local/bin/codex", "--yolo"])
    assert att.parse_launch_argv(argv, agent_user="coder") == ("/m/My Mirror's", "codex", None)


@pytest.mark.parametrize("argv", [
    _launch_argv("/m/P", ["git", "fetch"]),                      # not an agent
    _launch_argv("/m/P", ["claude"], user="someone"),            # another account
    _launch_argv(None, ["claude"]),                              # no mirror directory
    ["claude", "--session-id", SID],                             # the agent itself
    ["bash", "-c", "echo hi"],
])
def test_other_processes_are_not_launches(argv):
    assert att.parse_launch_argv(argv, agent_user="coder") is None


def _fake_proc(root, procs):
    for pid, argv in procs.items():
        d = root / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    (root / "self").mkdir()


def test_the_process_scan_finds_one_session_per_mirror(tmp_path):
    sudo = _launch_argv("/m/A", ["claude", "--session-id", SID])
    _fake_proc(tmp_path, {10: sudo, 11: sudo[3:], 12: _launch_argv("/m/B", ["codex"]),
                          13: _launch_argv("/m/C", ["git", "status"]), 14: ["sleep", "9"]})
    found = _SCAN(agent_user="coder", agent_uid=os.getuid(), proc_root=str(tmp_path))
    assert sorted(found) == [("/m/A", "claude", SID), ("/m/B", "codex", None)]


def test_a_bare_bash_owned_by_another_account_is_ignored(tmp_path):
    _fake_proc(tmp_path, {11: _launch_argv("/m/A", ["claude"])[3:]})
    assert _SCAN(agent_user="coder", agent_uid=os.getuid() + 1, proc_root=str(tmp_path)) == []
    assert _SCAN(agent_user="coder", agent_uid=None, proc_root=str(tmp_path / "missing")) == []


def _project_tree(tmp_path, *, valid_scope=True, state="S", parent_start=10):
    from sucoder.codex_state import PLACEHOLDER, runner_command, scope_id

    home = tmp_path / "coder"
    project = home / "projects" / "PriceRisk_agent"
    script = home / ".cache/sucoder/codex-state-runner-PriceRisk_agent-0123456789abcdef.py"
    scope = scope_id("local", "coder", str(project)) if valid_scope else "0" * 64
    wrapper = runner_command(str(script), scope, ["codex"], durable_root=str(project.parent / ".sucoder-state"),
                             checkpoint_minutes=5, checkpoint_timeout_seconds=30,
                             app_server=["codex", "-c", f'sqlite_home="{PLACEHOLDER}"', "app-server"],
                             remote_helper="helper.py", publish_run=True)
    server = ["/usr/local/bin/codex", "app-server", "--remote-control", "--listen", "unix:///tmp/server.sock"]
    proc = tmp_path / "proc"
    _fake_proc(proc, {12: wrapper, 13: ["bash", "-c", "supervise"], 14: server, 15: server, 16: ["codex"]})
    hz = os.sysconf("SC_CLK_TCK")
    # Kernel comm can contain parentheses. Fields 4 and 22 are PPID and starttime.
    for pid, process_state, parent, start in ((12, "S", 1, parent_start), (13, "S", 12, 20),
                                               (14, state, 13, 30), (15, "S", 1, 15), (16, "S", 12, 20)):
        fields = [process_state, str(parent), *(["0"] * 17), str(start * hz)]
        (proc / str(pid) / "stat").write_text(f"{pid} (process) name) " + " ".join(fields))
    (proc / "stat").write_text("cpu  1 2 3\nbtime 1000\n")
    args = dict(agent_user="coder", agent_uid=os.getuid(), agent_home=str(home), host="vantage", proc_root=str(proc))
    return project, args


def test_a_managed_local_project_server_is_discovered_without_private_files(tmp_path):
    project, args = _project_tree(tmp_path)
    (server,) = _SCAN_PROJECTS(**args)
    assert (server.mirror, server.cwd, server.host, server.started_at) == (project.name, str(project), "vantage", 1030)
    assert not project.exists()  # no reads of receipts, sockets or the project itself
    assert _SCAN_PROJECTS(**{**args, "agent_uid": os.getuid() + 1}) == []


@pytest.mark.parametrize("failure", [{"valid_scope": False}, {"state": "Z"}, {"parent_start": 25}])
def test_a_runner_alone_wrong_scope_or_reused_parent_does_not_prove_a_live_project(tmp_path, failure):
    _, args = _project_tree(tmp_path, **failure)
    assert _SCAN_PROJECTS(**args) == []


def test_local_launches_map_to_configured_mirrors_with_a_transcript():
    live = att.local_live_sessions(
        [("/home/coder/mirrors/Sub/Dir", "claude", SID), ("/elsewhere/X", "codex", None)],
        mirror_paths={"/home/coder/mirrors/Sub/Dir": "Configured"},
        mirror_root="/home/coder/mirrors", agent_home="/home/coder", host="vantage",
    )
    assert [(s.mirror, s.targets, s.host) for s in live] == [("Configured", (None,), "vantage"), ("X", (None,), "vantage")]
    assert live[0].transcript_path == f"/home/coder/.claude/projects/-home-coder-mirrors-Sub-Dir/{SID}.jsonl"
    assert live[1].transcript_path is None


def _run_sh(script, path_dir, env_extra=None):
    env = {"PATH": f"{path_dir}:/usr/bin:/bin", **(env_extra or {})}
    return subprocess.run(["sh", "-c", script], capture_output=True, text=True, env=env, check=True).stdout


def _fake_bin(directory, name, body):
    directory.mkdir(exist_ok=True)
    tool = directory / name
    tool.write_text("#!/bin/sh\n" + body)
    tool.chmod(0o755)


ROWS = ("40725571|sucoder-CerealDemand|savio4_htc|co_carleton|carleton_htc4_normal|RUNNING|11-10:40:36|n0225\n"
        "40725572|sucoder-Pending|savio4_htc|co_carleton|carleton_htc4_normal|PENDING|1-00:00:00|\n")


def test_records_and_running_jobs_come_back_in_one_round_trip(tmp_path):
    records = tmp_path / "records"
    _hook("Proj--carleton-htc", _payload("Stop"), records)
    _fake_bin(tmp_path / "bin", "squeue", f"printf '{ROWS}'\n")
    out = _run_sh(att.records_and_live_sh("squeue --me"), tmp_path / "bin", {att.DIR_ENV: str(records)})
    rec, live, rc = att.split_records_and_live(out)
    assert [s.key for s in att.parse_listing(rec, source="c")] == ["Proj--carleton-htc"]
    assert rc == 0 and "sucoder-CerealDemand" in live


def test_a_failed_squeue_is_reported_and_an_unfinished_script_is_unanswered(tmp_path):
    _fake_bin(tmp_path / "bin", "squeue", "echo boom >&2; exit 3\n")
    out = _run_sh(att.records_and_live_sh("squeue"), tmp_path / "bin", {att.DIR_ENV: str(tmp_path / "none")})
    assert att.split_records_and_live(out)[1:] == ("\n", 3)
    assert att.split_records_and_live("\x1eA--b.rec\nx")[1:] == (None, None)


def _targets():
    def slurm(partition, account, qos):
        return SimpleNamespace(slurm=SimpleNamespace(partition=partition, account=account, qos=qos))
    return {
        "carleton-htc": slurm("savio4_htc", "co_carleton", "carleton_htc4_normal"),
        "fca": slurm("savio3", "fc_x", None),
    }


def test_running_jobs_become_live_sessions_under_their_target():
    live, bad = att.live_from_squeue(ROWS + "garbage\n", label="hpc", targets=_targets(),
                                     candidates=["carleton-htc", "fca"], mirror_tokens={"CerealDemand": "CerealDemand"})
    assert bad == ["garbage"]
    assert [(s.mirror, s.targets, s.host) for s in live] == [("CerealDemand", ("carleton-htc",), "n0225")]
    assert "job 40725571" in live[0].detail


def test_tmux_sessions_on_a_schedulerless_host_become_live_sessions():
    live = att.live_from_tmux("sucoder-Proj\nother\n", target="savio", host="ln002", mirror_tokens={"Proj": "Proj"})
    assert [(s.mirror, s.targets, s.host) for s in live] == [("Proj", ("savio",), "ln002")]


def _live(mirror, targets, label="local"):
    return att.LiveSession(mirror=mirror, targets=targets, label=label, detail="no status hooks")


def test_a_live_session_without_a_record_is_untracked():
    now = time.time()
    statuses = [_status("Hooked--local", "working", now), _status("Old--savio", "ended", now)]
    out = att.mark_untracked(statuses, [
        _live("Hooked", (None,)),                       # has a record: unchanged
        _live("Bare", (None,)), _live("Bare", (None,)),  # no record: one untracked row
        _live("Old", ("savio",), "hpc"),                # only an ended record: replaced
        _live("Lost", ("a", "b"), "hpc"),               # no single target: filed under the cluster
    ])
    states = {s.key: s.state for s in out}
    assert states == {"Hooked--local": "working", "Bare--local": "untracked",
                      "Old--savio": "untracked", "Lost--hpc": "untracked"}
    assert next(s for s in out if s.key == "Old--savio").source == "hpc"


def test_a_record_under_any_candidate_target_tracks_the_session():
    out = att.mark_untracked([_status("P--b", "idle", time.time())], [_live("P", ("a", "b"), "hpc")])
    assert [s.key for s in out] == ["P--b"]


def test_a_live_project_replaces_an_old_status_but_keeps_current_hooks():
    live = att.LiveSession(mirror="Proj_agent", targets=(None,), label="local", started_at=30)
    key = "Proj_agent--local"
    for state in ("waiting", "working", "ended"):
        assert att.mark_untracked([_status(key, state, 29.0)], [live])[0].state == "untracked"
    current = _status(key, "working", 30.0)
    assert att.mark_untracked([current], [live]) == [current]


def test_untracked_sessions_show_in_the_table_and_the_status_line_and_never_notify():
    now = time.time()
    statuses = att.mark_untracked([_waiting("W--local", now - 5)], [_live("Bare", (None,))])
    table = att.render_table(statuses, now).splitlines()
    assert table[1].startswith("waiting") and table[2].startswith("untracked") and "no status hooks" in table[2]
    assert att.render_tmux(statuses, now).endswith("untracked 1")
    assert [s.key for s in att.due_notifications(statuses, set(), now)] == ["W--local"]


def test_the_command_lists_a_running_session_with_no_record(tmp_path, monkeypatch):
    monkeypatch.setenv(att.DIR_ENV, str(tmp_path / "none"))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    monkeypatch.setattr(att, "scan_local_launches", lambda **kw: [(str(tmp_path / "Proj"), "claude", SID)])
    result = CliRunner().invoke(cli.app, ["--config", str(_cli_config(tmp_path)), "attention",
                                          "--local-only", "--cache", str(tmp_path / "c.json")])
    assert result.exit_code == 0, result.output
    assert "untracked" in result.output and "Proj" in result.output


# -- startup checks from the agent account ------------------------------------

@pytest.mark.parametrize("agent_is_me, use_sudo", [(True, False), (False, True)])
def test_the_startup_check_does_not_sudo_to_the_account_already_running(tmp_path, monkeypatch, agent_is_me, use_sudo):
    me = pwd.getpwuid(os.getuid()).pw_name
    agent = me if agent_is_me else "someone-else"
    path = tmp_path / "config.yaml"
    path.write_text(f"human_user: ligon\nagent_user: {agent}\nmirror_root: {tmp_path}\n")
    seen = {}
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: seen.update(k))
    monkeypatch.setenv(att.DIR_ENV, str(tmp_path / "none"))
    CliRunner().invoke(cli.app, ["--config", str(path), "attention", "--local-only",
                                 "--cache", str(tmp_path / "c.json")])
    assert seen == {"use_sudo": use_sudo}


def _cluster_config(tmp_path):
    targets = _targets()
    for t in targets.values():
        t.gateway, t.host = "hpc.example", ""
    mirror = SimpleNamespace(mirror_dirname="CerealDemand", agent_launcher=None)
    return SimpleNamespace(agent_user="coder", mirror_root=tmp_path, agent_launcher=None,
                           mirrors={"CerealDemand": mirror}, targets=targets)


@pytest.mark.parametrize("squeue_body, expect_state, expect_error", [
    (f"printf '{ROWS}'\n", "untracked", None),
    ("exit 1\n", None, "running sessions not inspected (squeue exit 1)"),
])
def test_a_cluster_job_without_a_record_is_collected_as_untracked(tmp_path, monkeypatch, squeue_body,
                                                                   expect_state, expect_error):
    monkeypatch.setenv(att.DIR_ENV, str(tmp_path / "none"))
    _fake_bin(tmp_path / "bin", "squeue", squeue_body)
    # Issue 172: one round trip needs identical ssh -G resolution, and one
    # source needs the remote to report its Slurm cluster.
    _fake_bin(tmp_path / "bin", "scontrol", "echo 'ClusterName             = hpc'\n")
    monkeypatch.setattr(cli, "_ssh_resolution", lambda remote, host, debug: "host hpc.example\n")
    hosts = []

    def run_there(control, host, script, **kw):
        hosts.append(host)
        return subprocess.CompletedProcess([], 0, stdout=_run_sh(script, tmp_path / "bin"), stderr="")
    monkeypatch.setattr(cli, "_cluster_query_host", lambda names: None)  # no pinned login node
    monkeypatch.setattr(cli, "_control_for_host", lambda remote, host, debug: None)
    monkeypatch.setattr(cli, "_run_remote_capture", run_there)
    statuses, errors = cli._collect_attention(_cluster_config(tmp_path), local_only=False, warm_only=True,
                                              logger=logging.getLogger("t"), debug_ssh=False)
    assert len(hosts) == 1  # both targets share one scheduler: one round trip
    assert [(s.key, s.state) for s in statuses] == ([("CerealDemand--carleton-htc", expect_state)] if expect_state else [])
    assert errors == ([f"hpc.example: {expect_error}"] if expect_error else [])


# -- Codex ----------------------------------------------------------------------


def _codex_hooks():
    """``{event: (matcher, command, timeout)}`` from the -c overrides, parsed as Codex parses TOML."""
    tomllib = pytest.importorskip("tomllib")  # 3.11+; the package supports 3.9
    args = att.codex_overrides()
    assert args[::2] == ["-c"] * len(att.CODEX_EVENTS)
    out = {}
    for value in args[1::2]:
        path, _, toml_value = value.partition("=")
        (group,) = tomllib.loads(f"v={toml_value}")["v"]
        (hook,) = group["hooks"]
        assert path.startswith("hooks.") and hook["type"] == "command"
        out[path[len("hooks."):]] = (group.get("matcher"), hook["command"], hook["timeout"])
    return out


def _codex_hook(event, payload, directory, key="Proj--savio"):
    """Run a Codex hook as Codex would: the command from the override, key in the environment."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(directory), att.DIR_ENV: str(directory)}
    if key is not None:
        env[att.KEY_ENV] = key
    return subprocess.run(["sh", "-c", _codex_hooks()[event][1]], input=payload, text=True,
                          capture_output=True, env=env, timeout=10)


def test_codex_overrides_are_toml_and_cover_every_codex_event():
    hooks = _codex_hooks()
    assert list(hooks) == list(att.CODEX_EVENTS)
    assert hooks["SessionStart"][0] == "^(startup|resume|clear|fork)$"   # not after a compaction
    assert hooks["PreToolUse"][0] == "^request_user_input"              # only the question tool
    assert hooks["SessionEnd"][2] == hooks["Interrupt"][2] == 3          # Codex's cap for these


def test_codex_overrides_are_the_same_for_every_launch():
    """Codex trusts a -c hook by its hash: anything per-launch would ask for review again."""
    assert att.codex_overrides() == att.codex_overrides()
    assert not any("--" in value and ".rec" in value and "$k" not in value for value in att.codex_overrides())


@pytest.mark.parametrize("event, payload, state, kind", [
    ("SessionStart", _payload("SessionStart", source="startup", model="gpt"), "idle", None),
    ("UserPromptSubmit", _payload("UserPromptSubmit", prompt="hi"), "working", None),
    ("PermissionRequest", _payload("PermissionRequest", tool_name="Bash",
                                   tool_input={"command": "rm -rf build", "description": None}), "waiting", "permission"),
    ("PreToolUse", _payload("PreToolUse", tool_name="request_user_input", tool_input={"q": "x" * 10}), "waiting", "question"),
    ("PostToolUse", _payload("PostToolUse", tool_response="secret output"), "working", None),
    ("Stop", _payload("Stop", last_assistant_message="done"), "idle", None),
    ("Interrupt", _payload("Interrupt"), "idle", None),
    ("SessionEnd", _payload("SessionEnd", reason="other"), "ended", None),
])
def test_a_codex_hook_writes_a_record_keyed_from_the_environment(tmp_path, event, payload, state, kind):
    result = _codex_hook(event, payload, tmp_path)
    # Silent on stdout: a PermissionRequest or PreToolUse hook's stdout can
    # decide the request, and these hooks only observe.
    assert result.returncode == 0 and result.stdout == ""
    text = (tmp_path / "Proj--savio.rec").read_text()
    assert text.split("\n", 1)[0].split("\t")[3] == "codex"
    assert "secret output" not in text
    status = att.parse_record("Proj--savio", text)
    assert (status.state, status.kind, status.harness) == (state, kind, "codex")
    if event == "PermissionRequest":
        assert status.message == "Codex needs your approval for Bash: rm -rf build"


@pytest.mark.parametrize("key", [None, "", "../evil", ".hidden", "a b", "x;rm -rf ~"])
def test_a_codex_hook_with_no_usable_key_writes_nothing_and_succeeds(tmp_path, key):
    result = _codex_hook("Stop", _payload("Stop"), tmp_path, key=key)
    assert result.returncode == 0 and not list(tmp_path.glob("*.rec")) and not (tmp_path.parent / "evil.rec").exists()


def test_a_truncated_permission_request_still_reads_as_waiting(tmp_path):
    huge = _payload("PermissionRequest", tool_name="apply_patch", tool_input={"patch": "x" * 200000})
    _codex_hook("PermissionRequest", huge, tmp_path)
    text = (tmp_path / "Proj--savio.rec").read_text()
    assert len(text) < 70000
    status = att.parse_record("Proj--savio", text)
    assert (status.state, status.kind, status.session_id) == ("waiting", "permission", "s-1")
    assert status.message == "Codex needs your approval for apply_patch"


def test_a_record_without_a_harness_field_is_claudes():
    status = att.parse_record("P--l", "sucoder-attention-v1\t1\th\n" + _payload("Stop"))
    assert status.harness == "claude"


def _codex_status(key, event, at, harness="codex"):
    state = att.EVENT_STATES[event]
    return att.Status(key=key, mirror=key.split("--")[0], target="t", state=state, event=event, at=at, harness=harness)


def test_a_codex_turn_idle_for_a_minute_is_waiting_like_claudes_idle_prompt():
    now = 10_000.0
    statuses = [_codex_status("Old--t", "Stop", now - 90), _codex_status("New--t", "Stop", now - 30),
                _codex_status("Esc--t", "Interrupt", now - 61), _codex_status("Start--t", "SessionStart", now - 900),
                _codex_status("Claude--t", "Stop", now - 900, harness="claude")]
    out = {s.key: s for s in att.synthesize_idle_waits(statuses, now)}
    assert (out["Old--t"].state, out["Old--t"].kind, out["Old--t"].at) == ("waiting", "idle", now - 30)
    assert out["Esc--t"].state == "waiting"
    assert {out[k].state for k in ("New--t", "Start--t", "Claude--t")} == {"idle"}
    assert statuses[0].state == "idle"  # the input is not modified


def test_a_synthesized_idle_wait_notifies_once_and_obeys_the_filters():
    notified = set()
    record = [_codex_status("P--t", "Stop", 1000.0)]
    first = att.due_notifications(att.synthesize_idle_waits(record, 1061.0), notified, 1061.0)
    again = att.due_notifications(att.synthesize_idle_waits(record, 1091.0), notified, 1091.0)
    assert [s.key for s in first] == ["P--t"] and again == []
    late = att.due_notifications(att.synthesize_idle_waits(record, 1100.0), set(), 1100.0, after_seconds=120)
    assert late == []  # waiting 40 s, not yet the 2 minutes asked for
    muted = att.due_notifications(att.synthesize_idle_waits(record, 1100.0), set(), 1100.0, kinds=["permission"])
    assert muted == []


def test_the_listing_shows_an_idle_codex_session_as_waiting(tmp_path, monkeypatch):
    records = tmp_path / "records"
    records.mkdir()
    _codex_hook("Stop", _payload("Stop"), records, key="Proj--local")
    path = records / "Proj--local.rec"
    header, body = path.read_text().split("\n", 1)
    fields = header.split("\t")
    fields[1] = str(int(time.time()) - 120)
    path.write_text("\t".join(fields) + "\n" + body)
    monkeypatch.setenv(att.DIR_ENV, str(records))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    result = CliRunner().invoke(cli.app, ["--config", str(_cli_config(tmp_path)), "attention",
                                          "--local-only", "--cache", str(tmp_path / "c.json")])
    assert result.exit_code == 0, result.output
    assert "[idle] Codex is waiting for your input" in result.output


def test_project_stop_is_checked_for_staleness_before_synthesizing_idle(tmp_path, monkeypatch):
    records = tmp_path / "records"
    records.mkdir()
    key = "Proj_agent--local"
    _codex_hook("Stop", _payload("Stop"), records, key=key)
    path = records / f"{key}.rec"
    header, body = path.read_text().split("\n", 1)
    fields = header.split("\t")
    start = int(time.time()) - 100
    fields[1] = str(start - 5)
    path.write_text("\t".join(fields) + "\n" + body)
    monkeypatch.setenv(att.DIR_ENV, str(records))
    monkeypatch.setattr(cli, "run_startup_checks", lambda *a, **k: None)
    server = att.LiveSession(mirror="Proj_agent", targets=(None,), label="local", started_at=start)
    monkeypatch.setattr(att, "scan_local_project_servers", lambda **kw: [server])
    result = CliRunner().invoke(cli.app, ["--config", str(_cli_config(tmp_path)), "attention",
                                          "--local-only", "--json", "--cache", str(tmp_path / "c.json")])
    assert result.exit_code == 0, result.output
    (row,) = json.loads(result.output)["sessions"]
    assert row["key"] == key and row["state"] == "untracked"


# -- Codex launches -------------------------------------------------------------------

def test_a_codex_launch_gets_the_overrides_and_its_key_in_the_environment(tmp_path, monkeypatch):
    _, argv = _hooked_launch(tmp_path, monkeypatch, ["codex"])
    assert argv[:3] == ["env", "SUCODER_ATTENTION_KEY=sample--savio", "codex"]
    overrides = att.codex_overrides()
    start = argv.index(overrides[1]) - 1
    assert argv[start:start + len(overrides)] == overrides


@pytest.mark.parametrize("flags", [["-c", "hooks.Stop=[]"], ["--config", "hooks={}"], ["--config=hooks.Stop=[]"]])
def test_a_codex_launch_that_sets_its_own_hooks_is_left_alone(tmp_path, monkeypatch, flags):
    _, argv = _hooked_launch(tmp_path, monkeypatch, ["codex", *flags])
    assert argv[0] == "codex" and not any(a.startswith("hooks.SessionStart") for a in argv)


def test_a_codex_launch_without_attention_hooks_is_unchanged(tmp_path, monkeypatch):
    _, argv = _hooked_launch(tmp_path, monkeypatch, ["codex"], hooks=False)
    assert argv[0] == "codex" and not any(a.startswith("hooks.") for a in argv)


def test_remote_control_passes_the_overrides_to_the_app_server():
    from sucoder.codex_remote import build_remote_command

    overrides = att.codex_overrides()
    server = build_remote_command(["codex", *overrides], "terminal")
    assert all(value in server for value in overrides[1::2])


def test_an_env_prefixed_local_codex_launch_is_still_recognised():
    argv = _launch_argv("/m/P", ["env", "SUCODER_ATTENTION_KEY=P--local", "codex", "-c", "x=1"])
    assert att.parse_launch_argv(argv, agent_user="coder") == ("/m/P", "codex", None)
