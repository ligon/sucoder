"""``sucoder message`` on Savio: the route that answered, and the pane that
was checked (Coordinator's report of 2026-12-02).

Two boundaries failed together.  The scheduler listing fell back from the
pinned login node ``ln002.brc`` to the gateway, but the pane probe and the
delivery went back to ``ln002.brc``.  And on a named socket holding
``claude`` in ``%0`` and ``top`` in ``%1``, the probe could find the agent
across windows while ``send-keys -t <session>`` typed into whichever window
was active.  These tests drive the real collection, plan and send through a
fake wire (no ssh), and a disposable tmux server on a private socket (no
real session).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest
import typer

from sucoder import cli
from sucoder import messaging
from sucoder.messaging import (
    Recipient, agent_pane, capture_pane_command, parse_send_output, send_keys_command,
    stale_sends, unsubmitted_sends,
)
from sucoder.sessions_report import SESSION_PANE_PROBE_SH, parse_pane_status
from tests.test_cli import _install_sessions_fakes

GATEWAY = "hpc.brc.berkeley.edu"
PINNED = "ln002.brc"
JOB = 42473000
TOKEN = "LSMS_Library"
SESSION = f"sucoder-{TOKEN}"
LABEL = f"{TOKEN} (job {JOB} on n0074.savio4, carleton-htc)"
SQUEUE = (f"{JOB}|{SESSION}|savio4_htc|co_carleton|carleton_htc4_normal|"
          "RUNNING|1-00:00:00|n0074.savio4\n")
TIMEOUT = SimpleNamespace(returncode=255, stdout="",
                          stderr=f"ssh: connect to host {PINNED} port 22: Connection timed out")

# Savio 2026-12-02: `claude` in 0.0 (%0), `top` in the active 1.0 (%1), and
# the session-level lookup reporting `top`.
SAVIO_PANES = "top\tterminal\t%0 claude\t%1 top\t"


class _Slurm:
    confined = True
    partition = "savio4_htc"
    account = "co_carleton"
    qos = "carleton_htc4_normal"
    time = "3-00:00:00"


class _Remote:
    gateway = GATEWAY
    host = None
    mirror_root = "~/mirrors"
    python = "python3"
    slurm = _Slurm()

    def ssh_control_kwargs(self):
        return {}


class _Control:
    """A control that knows which host it reaches, so a command sent to one
    host over another host's connection is caught."""

    def __init__(self, host):
        self.host = host


def _kind(command):
    if "send-keys" in command:
        return "send"
    if "capture-pane" in command:
        return "capture"
    if "squeue" in command:
        return "squeue"
    if "list-panes" in command:
        return "probe"
    return "other"


def _wire(monkeypatch, *, pinned_answers=True, gateway_answers=True,
          probe="codex\tterminal\t%0 codex\t", send="SENT\t" + SESSION + "\n"):
    """The real `_collect_sessions`, probe, plan and send over a fake wire.

    Returns the list every remote command lands in, as
    ``SimpleNamespace(host, kind, control, command)``.  The pinned
    ``ln002.brc`` times out when not *pinned_answers*, as on Savio; the
    gateway answers unless not *gateway_answers*.
    """
    _install_sessions_fakes(monkeypatch, pinned={TOKEN: PINNED})
    monkeypatch.setattr(cli, "_reply_identity", lambda config, r: None)
    monkeypatch.setattr(cli, "_control_for_host",
                        lambda remote, host, debug, gw_control=None: _Control(host))
    trips = []

    def capture(control, host, command, **kw):
        assert control.host == host, f"{host} was asked over {control.host}'s connection"
        kind = _kind(command)
        trips.append(SimpleNamespace(host=host, kind=kind, control=control, command=command))
        answers = pinned_answers if host == PINNED else gateway_answers
        if not answers:
            return TIMEOUT
        stdout = {"squeue": SQUEUE, "probe": f"{JOB}\t{probe}\n", "send": send,
                  "capture": "agent screen\n"}.get(kind, "")
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(cli, "_capture_over_tunnel", capture)
    monkeypatch.setattr(cli, "_run_remote_capture", capture)
    return trips


def _route(trips):
    return [(t.host, t.kind) for t in trips]


def _config():
    return SimpleNamespace(targets={"carleton-htc": _Remote()}, mirrors={}, log_dir=None,
                           agent_user="sucoder-remote-only-test-account")


def _message(*, dry_run=False, force=False, text="status?"):
    ctx = SimpleNamespace(obj={"config": _config(), "target_name": "carleton-htc"}, params={})
    try:
        cli.message(ctx, recipient=TOKEN, text=text, everyone=False, sender="me@lyn",
                    wait=0, force=force, dry_run=dry_run, verbose=False)
    except typer.Exit as exc:
        return exc.exit_code
    return 0


def _plan(force=False):
    import logging
    return cli._plan_session_recipients(
        _config(), mirror=TOKEN, target="carleton-htc", everyone=False, force=force,
        logger=logging.getLogger("t"), debug_ssh=False,
    )


# -- 1. the route that answered is the route used ------------------------------

def test_the_gateway_that_answered_carries_the_probe_and_the_send(monkeypatch, capsys):
    trips = _wire(monkeypatch, pinned_answers=False)
    code = _message()
    out = capsys.readouterr().out
    assert code == 0, out
    assert _route(trips) == [
        (PINNED, "squeue"),                   # the pinned node, which timed out
        (GATEWAY, "squeue"), (GATEWAY, "probe"), (GATEWAY, "send"),
    ]
    # One connection carried everything after the fallback: the one that
    # answered the scheduler, not a second one and not the pinned node's.
    assert len({id(t.control) for t in trips[1:]}) == 1
    assert f"sent to {LABEL}" in out


def test_the_plan_records_the_gateway_as_the_recipient_route(monkeypatch):
    trips = _wire(monkeypatch, pinned_answers=False)
    chosen, skipped, _report, hosts = _plan()
    assert skipped == []
    [r] = chosen
    assert r.host == GATEWAY and r.pane_id == "%0"
    assert hosts[GATEWAY][0] == GATEWAY and hosts[GATEWAY][1].host == GATEWAY
    assert _route(trips) == [(PINNED, "squeue"), (GATEWAY, "squeue"), (GATEWAY, "probe")]


def test_a_peek_reads_over_the_gateway_that_answered(monkeypatch, capsys):
    trips = _wire(monkeypatch, pinned_answers=False, probe=SAVIO_PANES)
    ctx = SimpleNamespace(obj={"config": _config(), "target_name": "carleton-htc"}, params={})
    cli.peek(ctx, mirror=TOKEN, lines=5, reply=None, verbose=False)
    assert _route(trips) == [
        (PINNED, "squeue"), (GATEWAY, "squeue"), (GATEWAY, "probe"), (GATEWAY, "capture"),
    ]
    assert len({id(t.control) for t in trips[1:]}) == 1
    assert "capture-pane -p -S -200 -t %0" in trips[-1].command     # the agent's pane, not top's
    assert "agent screen" in capsys.readouterr().out


def test_a_pinned_node_that_answers_keeps_the_route(monkeypatch):
    """The fallback is for a node that did not answer, not a new default."""
    trips = _wire(monkeypatch)
    [r], _, _, hosts = _plan()
    assert r.host == PINNED and hosts[GATEWAY][0] == PINNED
    assert {t.host for t in trips} == {PINNED}


def test_no_route_is_recorded_when_neither_host_answers(monkeypatch, capsys):
    """An unverified route is never selected: nothing probed, nothing sent,
    and the cluster is reported as not inspected."""
    trips = _wire(monkeypatch, pinned_answers=False, gateway_answers=False)
    chosen, _, _, hosts = _plan()
    assert chosen == [] and GATEWAY not in hosts
    assert _route(trips) == [(PINNED, "squeue"), (GATEWAY, "squeue")]
    trips.clear()
    assert _message() == cli.EXIT_UNAVAILABLE
    assert {t.kind for t in trips} == {"squeue"}
    assert "Nothing was sent" in capsys.readouterr().err


# -- 2. the pane that was checked is the pane typed into -----------------------

@pytest.mark.parametrize("probe, agent, other", [
    (SAVIO_PANES, "%0", "%1"),
    ("top\tterminal\t%0 top\t%1 claude\t", "%1", "%0"),   # by identity, not position
])
def test_the_dry_run_names_the_agent_pane_and_no_other(monkeypatch, capsys, probe, agent, other):
    trips = _wire(monkeypatch, probe=probe)
    assert _message(dry_run=True) == 0
    out = capsys.readouterr().out
    assert f"would send to {LABEL}, pane {agent} (claude)" in out
    assert other not in out and "(top)" not in out
    assert "send" not in {t.kind for t in trips}


def test_the_text_and_the_enter_both_address_the_checked_pane(monkeypatch, capsys):
    trips = _wire(monkeypatch, probe=SAVIO_PANES)
    assert _message() == 0, capsys.readouterr()
    [send] = [t for t in trips if t.kind == "send"]
    assert send.host == PINNED
    # Nested inside srun's bash -c, so match the content, not the quoting.
    assert send.command.count("send-keys -t %0 ") == 2
    assert "send-keys -t %0 Enter" in send.command
    assert "send-keys -t sucoder-" not in send.command and "-t %1" not in send.command


@pytest.mark.parametrize("probe, why", [
    ("claude\tterminal\t%0 claude\t%1 claude\t", "several agent panes: %0 (claude), %1 (claude)"),
    ("python3\tterminal\t%0 python3\t%1 top\t",
     "no pane of its session runs a recognized agent: %0 (python3), %1 (top)"),
    # The Savio layout after Claude ended: its pane back at the shell, and
    # `top` the only program left (PR 170 review).
    ("top\tterminal\t%0 bash\t%1 top\t",
     "no pane of its session runs a recognized agent: %0 (bash), %1 (top)"),
    ("claude\tterminal\t", "no pane of its session was identified"),
])
@pytest.mark.parametrize("force", [False, True])
def test_an_ambiguous_or_unidentified_pane_is_refused_forced_or_not(monkeypatch, capsys, probe, why, force):
    trips = _wire(monkeypatch, probe=probe)
    assert _message(force=force) == 1
    out = capsys.readouterr().out
    assert why in out and "forced or not" in out
    assert "send" not in {t.kind for t in trips}


def test_an_unprobed_pane_is_not_forced(monkeypatch, capsys):
    """`--force` used to send to a pane the probe never saw; it no longer
    stands in for a verified destination."""
    trips = _wire(monkeypatch, probe="\tunknown\t")
    assert _message(force=True) == 1
    out = capsys.readouterr().out
    assert "pane not probed" in out and "--force does not stand in" in out
    assert "send" not in {t.kind for t in trips}


# -- the rule, pure ---------------------------------------------------------------

@pytest.mark.parametrize("panes", [
    [("%0", "bash"), ("%1", "top")],                   # the agent exited; top is left
    [("%0", "top")],                                   # top typed at the shell an agent left
    [("%0", "bash"), ("%1", "htop")],
    [("%0", "bash"), ("%1", "vim")],
    [("%0", "less")],
    [("%0", "python3")],                               # a runner with no agent below it
    [("%0", "bash")],
])
def test_only_a_recognized_agent_pane_is_bound(panes):
    """Not "the one pane that is not a shell": that is the pane a human
    left `top` or `vim` in, whether it is the session's sole pane or not."""
    bound, why = agent_pane(panes)
    assert bound is None and "runs a recognized agent" in why


@pytest.mark.parametrize("panes, bound", [
    ([("%0", "claude"), ("%1", "top")], ("%0", "claude")),
    ([("%0", "top"), ("%1", "codex")], ("%1", "codex")),
    ([("%0", "codex")], ("%0", "codex")),               # a managed Codex, named below its runner
])
def test_the_one_recognized_agent_pane_is_bound(panes, bound):
    assert agent_pane(panes) == (bound, "")


def test_a_stale_pane_at_delivery_is_reported_and_not_typed_into(monkeypatch, capsys):
    _wire(monkeypatch, probe=SAVIO_PANES, send=f"STALE\t{SESSION}\n")
    assert _message() == 1
    err = capsys.readouterr().err
    assert f"not delivered to {LABEL}" in err
    assert "pane %0 (claude) failed its check" in err and "nothing was typed" in err


def test_text_typed_but_not_submitted_says_so_and_is_not_retried(monkeypatch, capsys):
    trips = _wire(monkeypatch, probe=SAVIO_PANES, send=f"UNSUBMITTED\t{SESSION}\n")
    assert _message() == 1
    err = capsys.readouterr().err
    assert f"not submitted to {LABEL}" in err and "typed into pane %0 (claude)" in err
    assert "clear that pane's input line before sending again" in err
    assert [t.kind for t in trips].count("send") == 1


def test_a_peek_without_one_agent_pane_names_the_pane_it_read(monkeypatch, capsys):
    """Two agent panes: no pane is bound, so the session's active pane is
    read -- and labelled with that pane's command, not the session's."""
    trips = _wire(monkeypatch, probe="claude\tterminal\t%0 claude\t%1 top\t%2 claude\t")
    real = cli._capture_over_tunnel

    def capture(control, host, command, **kw):
        result = real(control, host, command, **kw)
        if "capture-pane" in command and "display-message" in command:
            result.stdout = "%1 top\nload average\n"
        return result

    monkeypatch.setattr(cli, "_capture_over_tunnel", capture)
    ctx = SimpleNamespace(obj={"config": _config(), "target_name": "carleton-htc"}, params={})
    cli.peek(ctx, mirror=TOKEN, lines=5, reply=None, verbose=False)
    out = capsys.readouterr().out
    assert f"--- {LABEL}, active pane %1 (top)" in out and "(claude)" not in out
    assert out.rstrip().endswith("load average")
    assert [t.kind for t in trips][-1] == "capture"


# -- the same, against a disposable tmux server ----------------------------------
#
# A private socket in this test's own temporary directory; nothing else
# shares it.  Each window runs a fake program named for its role, which
# appends what it reads to its own file.  As on Savio, `savio_panes` holds a
# fake `claude` in window 0 and a fake `top` in window 1.

_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")

# The fakes.  Not `exec cat`: the pane shell's child must stay named for its
# role.  `python3` stands for the managed-Codex runner, with `codex` below it.
_ROLES = ("claude", "top", "codex", "htop", "vim", "less")


@pytest.fixture
def tmux_scene(tmp_path):
    from tempfile import TemporaryDirectory
    # A Unix socket path must stay short, so not under pytest's tmp_path.
    sockets = TemporaryDirectory(prefix="sucoder-pane-", dir="/tmp")
    env = {k: v for k, v in os.environ.items() if k != "TMUX"}
    env["TMUX_TMPDIR"] = sockets.name
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in _ROLES:
        program = bindir / name
        program.write_text(f"#!/bin/sh\ncat >> {tmp_path / name}.out\n")
        program.chmod(0o755)
        (tmp_path / f"{name}.out").write_text("")
    runner = bindir / "python3"
    runner.write_text(f"#!/bin/sh\n{bindir / 'codex'}\n")
    runner.chmod(0o755)
    sock = "sucoder-LSMS_Library"

    def tmux(*args, check=True):
        return subprocess.run(["tmux", "-L", sock, *args], capture_output=True, text=True,
                              env=env, check=check)

    def run(script):
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)

    def received(name):
        return (tmp_path / f"{name}.out").read_text()

    def program(name):
        # The window command's shape (`bash -lc '<agent>; exec bash -l'`):
        # the pane's process is a shell and the agent is its child.  A
        # "shell" window is that shell after its agent exited.
        if name == "shell":
            return "bash --norc --noprofile"
        return f"bash -c '{bindir / name}; exec bash'"

    def start(*windows):
        tmux("new-session", "-d", "-s", SESSION, "-x", "80", "-y", "24", program(windows[0]))
        for name in windows[1:]:
            tmux("new-window", "-t", SESSION, program(name))
        want = ["codex" if w == "python3" else "bash" if w == "shell" else w for w in windows]
        _settle(lambda: [c for _, c in _table(scene)] == want)
        return _table(scene)

    scene = SimpleNamespace(tmux=tmux, run=run, received=received, program=program,
                            start=start, sock=sock, env=env, tmp_path=tmp_path)
    try:
        yield scene
    finally:
        tmux("kill-server", check=False)
        sockets.cleanup()


@pytest.fixture
def savio_panes(tmux_scene):
    tmux_scene.start("claude", "top")
    return tmux_scene


def _settle(ready, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not ready():
        if time.monotonic() > deadline:
            raise AssertionError("the tmux scene did not settle")
        time.sleep(0.05)


def _table(scene, session=SESSION):
    out = scene.run(f"bash -c {_q(SESSION_PANE_PROBE_SH)} _ {session} {scene.sock}").stdout
    return parse_pane_status(out).panes


def _q(text):
    import shlex
    return shlex.quote(text)


def _recipient(scene, pane_id, pane="claude"):
    return Recipient(label="LSMS", host="local", session=SESSION, socket=scene.sock,
                     pane_id=pane_id, pane=pane)


def _deliver(scene, recipient, line):
    out = scene.run(send_keys_command(recipient, line)).stdout
    time.sleep(0.5)
    return out


@_tmux
def test_the_probe_names_both_panes_by_id(savio_panes):
    assert [c for _, c in _table(savio_panes)] == ["claude", "top"]
    assert all(pane_id.startswith("%") for pane_id, _ in _table(savio_panes))


@_tmux
def test_the_active_window_cannot_redirect_the_delivery(savio_panes):
    """Planned while window 0 was active; window 1 (`top`) is active when
    the keys go.  They still land in the agent's pane, and only there."""
    [(agent, _), _] = _table(savio_panes)
    savio_panes.tmux("select-window", "-t", f"={SESSION}:1")
    out = _deliver(savio_panes, _recipient(savio_panes, agent), "hello agent")
    assert parse_send_output(out) == ([SESSION], [])
    assert savio_panes.received("claude") == "hello agent\n"
    assert savio_panes.received("top") == ""


@_tmux
def test_a_pane_that_is_gone_is_not_typed_into(savio_panes):
    [(agent, _), _] = _table(savio_panes)
    savio_panes.tmux("kill-pane", "-t", agent)
    out = _deliver(savio_panes, _recipient(savio_panes, agent), "hello agent")
    assert stale_sends(out) == [SESSION] and parse_send_output(out) == ([], [SESSION])
    assert savio_panes.received("top") == "" and savio_panes.received("claude") == ""


@_tmux
def test_a_pane_now_running_something_else_is_not_typed_into(savio_panes):
    """Same pane id, different program: respawned with `top`."""
    [(agent, _), _] = _table(savio_panes)
    savio_panes.tmux("respawn-pane", "-k", "-t", agent, savio_panes.program("top"))
    _settle(lambda: [c for _, c in _table(savio_panes)] == ["top", "top"])
    out = _deliver(savio_panes, _recipient(savio_panes, agent), "hello agent")
    assert stale_sends(out) == [SESSION]
    assert savio_panes.received("top") == "" and savio_panes.received("claude") == ""


@_tmux
def test_a_pane_that_gained_a_rival_agent_is_not_typed_into(savio_panes):
    [(agent, _), _] = _table(savio_panes)
    savio_panes.tmux("new-window", "-t", SESSION, savio_panes.program("codex"))
    _settle(lambda: len(_table(savio_panes)) == 3 and all(c for _, c in _table(savio_panes)))
    out = _deliver(savio_panes, _recipient(savio_panes, agent), "hello agent")
    assert stale_sends(out) == [SESSION]
    assert savio_panes.received("claude") == "" and savio_panes.received("codex") == ""


@_tmux
def test_a_pane_of_another_session_is_not_typed_into(savio_panes):
    """A pane id is server-wide: one that names a pane outside the
    recipient's session fails the check."""
    savio_panes.tmux("new-session", "-d", "-s", "sucoder-Other", savio_panes.program("claude"))
    _settle(lambda: [c for _, c in _table(savio_panes, "sucoder-Other")] == ["claude"])
    [(other, _)] = _table(savio_panes, "sucoder-Other")
    stranger = Recipient(label="x", host="local", session=SESSION, socket=savio_panes.sock,
                         pane_id=other, pane="claude")
    out = _deliver(savio_panes, stranger, "hello stranger")
    assert stale_sends(out) == [SESSION]
    assert savio_panes.received("claude") == ""


def test_a_recipient_without_a_verified_pane_cannot_be_sent_to():
    with pytest.raises(ValueError, match="no verified pane"):
        send_keys_command(Recipient("x", "h", SESSION, socket="s"), "hello")
    with pytest.raises(ValueError, match="no verified pane"):
        send_keys_command(Recipient("x", "h", SESSION, socket="s", pane_id="%0"), "hello")
    with pytest.raises(ValueError, match="not a recognized agent"):
        send_keys_command(Recipient("x", "h", SESSION, socket="s", pane_id="%1", pane="top"), "hello")


def _plan_from(scene, force=False):
    """`plan_recipients` over what the real probe reports for the scene."""
    from sucoder.messaging import plan_recipients
    from sucoder.sessions_report import JobRow, Report, SessionEntry, TargetGroup
    status = parse_pane_status(scene.run(
        f"bash -c {_q(SESSION_PANE_PROBE_SH)} _ {SESSION} {scene.sock}").stdout)
    entry = SessionEntry(
        job=JobRow(JOB, SESSION, "p", "a", "q", "RUNNING", "1:00", "n0074.savio4"),
        mirror=TOKEN, target="carleton-htc", pane=status.command,
        agent_mode=status.agent_mode, panes=status.panes,
    )
    return plan_recipients(
        Report(groups=[TargetGroup("carleton-htc", "p / a / q", [entry])]), mirror=TOKEN,
        cluster_hosts={GATEWAY: (GATEWAY, None)}, target_cluster={"carleton-htc": GATEWAY},
        confined_targets={"carleton-htc"}, force=force,
    )


@_tmux
@pytest.mark.parametrize("force", [False, True])
def test_top_beside_an_exited_agent_is_never_typed_into(tmux_scene, force):
    """The review's reproduction: `%0` back at its shell, `top` in `%1`.
    The session-level probe says `top`, so `agent_exited` does not fire;
    the plan still binds nothing, and a recipient aimed at `%1` by hand is
    refused, whether it names `top` or claims an agent."""
    [(shell, _), (other, _)] = tmux_scene.start("shell", "top")
    chosen, skipped = _plan_from(tmux_scene, force=force)
    assert chosen == [] and f"{shell} (bash), {other} (top)" in skipped[0]
    with pytest.raises(ValueError, match="not a recognized agent"):
        send_keys_command(_recipient(tmux_scene, other, pane="top"), "hello agent")
    out = _deliver(tmux_scene, _recipient(tmux_scene, other, pane="claude"), "hello agent")
    assert stale_sends(out) == [SESSION]
    assert tmux_scene.received("top") == ""


@_tmux
@pytest.mark.parametrize("program", ["top", "htop", "vim", "less"])
def test_a_lone_program_beside_a_shell_is_not_bound(tmux_scene, program):
    tmux_scene.start("shell", program)
    chosen, skipped = _plan_from(tmux_scene)
    assert chosen == [] and "runs a recognized agent" in skipped[0]


@_tmux
def test_top_alone_in_a_single_pane_session_is_not_bound(tmux_scene):
    """Decided: a sole pane gets no allowance.  Its shell outlives the agent
    (`exec bash -l`), so a sole `top` is what a human ran there after it."""
    tmux_scene.start("top")
    chosen, skipped = _plan_from(tmux_scene)
    assert chosen == []
    assert "runs a recognized agent" in skipped[0] and "(top)" in skipped[0]


@_tmux
def test_a_managed_codex_is_found_below_its_runner(tmux_scene):
    """The shell's child is the runner (`python3`); the table names the
    `codex` below it, so the pane is bound beside a `top`."""
    [(agent, command), (other, _)] = tmux_scene.start("python3", "top")
    assert command == "codex"
    [r], _ = _plan_from(tmux_scene)
    assert (r.pane_id, r.pane, r.socket) == (agent, "codex", tmux_scene.sock)
    tmux_scene.tmux("select-window", "-t", f"={SESSION}:1")
    from dataclasses import replace
    out = _deliver(tmux_scene, replace(r, job_id=None), "hello codex")    # here, not via srun
    assert parse_send_output(out) == ([SESSION], [])
    assert tmux_scene.received("codex") == "hello codex\n" and tmux_scene.received("top") == ""


@_tmux
def test_a_rival_between_the_text_and_the_enter_leaves_it_unsubmitted(tmux_scene, monkeypatch):
    """The pane passes its check, the text is typed, then a second agent
    appears before the Enter: reported UNSUBMITTED, and no Enter sent."""
    [(agent, _), _] = tmux_scene.start("claude", "top")
    monkeypatch.setattr(messaging, "_SUBMIT_DELAY", "3")
    sender = subprocess.Popen(["bash", "-c", send_keys_command(_recipient(tmux_scene, agent), "hello agent")],
                              stdout=subprocess.PIPE, text=True, env=tmux_scene.env)
    try:
        _settle(lambda: "hello agent" in tmux_scene.tmux("capture-pane", "-p", "-t", agent).stdout)
        tmux_scene.tmux("new-window", "-t", SESSION, tmux_scene.program("codex"))
        _settle(lambda: [c for _, c in _table(tmux_scene)] == ["claude", "top", "codex"])
        out, _ = sender.communicate(timeout=20)
    finally:
        sender.kill()
    assert unsubmitted_sends(out) == [SESSION] and parse_send_output(out) == ([], [SESSION])
    time.sleep(0.5)
    assert tmux_scene.received("claude") == ""          # typed, never submitted
    assert "hello agent" in tmux_scene.tmux("capture-pane", "-p", "-t", agent).stdout


@_tmux
def test_an_unbound_read_names_the_pane_it_captured(tmux_scene):
    """Two agents, `top` active: the read takes the active pane and says so."""
    tmux_scene.start("claude", "claude", "top")
    unbound = Recipient(label="LSMS", host="local", session=SESSION, socket=tmux_scene.sock)
    out = tmux_scene.run(capture_pane_command(unbound, lines=5, name_pane=True)).stdout
    named = out.splitlines()[0]
    assert named.startswith("%") and named.endswith(" top")
