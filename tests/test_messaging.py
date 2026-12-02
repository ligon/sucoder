"""``sucoder message``: the pure half.

The rules under test are the ones issue 26 set out: every message says who
it is from; nothing is ever typed into a pane that is a shell, because Enter
there runs the text as a command; an unprobed pane is refused unless
forced; recipients are the sessions the listing shows, jobs and login
sessions alike, and a job is reached through its allocation.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from sucoder.messaging import (
    Recipient, begins_with_frame, capture_pane_command, extract_reply, frame, frame_header, new_message_id,
    pane_tail, parse_send_output, plan_recipients, send_keys_command,
)
from sucoder.sessions_report import (
    JobRow, LoginSession, Report, SessionEntry, TargetGroup, job_tmux_command,
)


def _panes(pane, pane_id="%0"):
    """The pane table a probe that saw *pane* reports: one pane, by id."""
    return ((pane_id, pane),) if pane else ()


def _job(job_id, token, node="n1", pane="claude"):
    return SessionEntry(
        job=JobRow(job_id, f"sucoder-{token}", "p", "a", "q", "RUNNING", "1:00", node),
        mirror=token, target="carleton-htc", session_keys=(f"{token}--carleton-htc",),
        pane=pane, panes=_panes(pane),
    )


def _report(*entries, logins=(), unmatched=()):
    return Report(
        groups=[TargetGroup("carleton-htc", "p / a / q", list(entries))],
        logins=list(logins), unmatched=list(unmatched),
    )


PLAN = dict(
    cluster_hosts={"hpc.brc": ("ln001.brc", object())},
    target_cluster={"carleton-htc": "hpc.brc", "savio-node": "hpc.brc"},
    confined_targets={"carleton-htc"},
)


# -- framing ---------------------------------------------------------------------

def test_frame_names_the_sender_and_flattens_to_one_line():
    line = frame("ln001 Lustre is wedged,\n  stop repairing", "ligon@lyn", "2026-09-22 03:00")
    assert line == "[message from ligon@lyn via sucoder, 2026-09-22 03:00] ln001 Lustre is wedged, stop repairing"
    assert "\n" not in line


@pytest.mark.parametrize("prefix, msg_id, delivered", [
    ("", "0123abcd", True), ("", "", True), ("  \t\n", "0123abcd", True),
    (' \n<pasted_content size="500">\n ', "", True),
    ("Here is the original:\n", "0123abcd", False),
    ("<pasted_content><pasted_content>", "", False),
])
def test_begins_with_a_delivered_frame(prefix, msg_id, delivered):
    header = frame_header("Sue at workstation", "2026-11-28 10:00", msg_id)
    assert begins_with_frame(prefix + header + " Keep the timeout.") is delivered


@pytest.mark.parametrize("ending", ["]", ", ]", ", now", ", now\nlater]"])
def test_incomplete_frame_is_not_a_delivery(ending):
    assert not begins_with_frame("[message from Sue via sucoder" + ending)


# -- the command that types it --------------------------------------------------

# The text and the Enter address the pane the plan bound (``-t %0``), not
# the session, whose active window decides where keys land (Savio,
# 2026-12-02; tests/test_message_route_and_pane.py).

def test_a_job_is_reached_through_its_allocation_on_its_own_socket():
    r = Recipient("x", "ln001.brc", "sucoder-M", socket="sucoder-M", job_id=42,
                  pane_id="%0", pane="claude")
    cmd = send_keys_command(r, "hello")
    assert "srun --jobid=42 --overlap --quiet --chdir=/tmp" in cmd
    assert "TMPDIR=/tmp" in cmd
    assert "tmux -L sucoder-M send-keys -t %0 -l hello" in cmd
    assert "send-keys -t %0 Enter" in cmd
    assert "printf 'SENT\\t%s\\n' sucoder-M" in cmd


def test_a_login_session_is_reached_on_the_default_server_without_srun():
    r = Recipient("x", "ln001.brc", "sucoder-M", pane_id="%0", pane="claude")
    cmd = send_keys_command(r, "hello")
    assert "srun" not in cmd and "tmux -L" not in cmd
    assert "tmux send-keys -t %0 -l hello" in cmd


def test_the_text_is_sent_literally_not_as_key_names():
    import shlex
    r = Recipient("x", "h", "s", pane_id="%0", pane="claude")
    cmd = send_keys_command(r, "press C-c; then $HOME 'quoted'")
    script = shlex.split(cmd)[2]          # bash -c <script>
    # -l keeps tmux from reading C-c as a key; the shell quoting keeps the
    # rest from being expanded on the way there.
    assert "send-keys -t %0 -l 'press C-c; then $HOME '\"'\"'quoted'\"'\"''" in script


def _fake_agent(directory):
    """A program named for a recognized agent that runs `cat`: a delivery
    goes only to a pane running a recognized agent (or one below it)."""
    program = directory / "claude"
    program.write_text("#!/bin/sh\ncat\n")       # not `exec cat`: keep the name
    program.chmod(0o755)
    return str(program)


@pytest.mark.skipif(subprocess.run(["which", "tmux"], capture_output=True).returncode != 0,
                    reason="tmux not installed")
def test_the_command_types_into_a_real_tmux_session(tmp_path):
    """Run it for real: a detached tmux on a private socket, running `cat`
    under a fake agent, receives the line and echoes it back into the pane."""
    sock = f"sucoder-test-{tmp_path.name}"
    subprocess.run(["tmux", "-L", sock, "new-session", "-d", "-s", "sucoder-M", _fake_agent(tmp_path)],
                   check=True)
    try:
        r = Recipient("x", "local", "sucoder-M", socket=sock, pane_id="%0", pane="claude")
        out = subprocess.run(["bash", "-c", send_keys_command(r, "ping from the test")],
                             capture_output=True, text=True)
        assert parse_send_output(out.stdout) == (["sucoder-M"], [])
        subprocess.run(["sleep", "0.5"])
        pane = subprocess.run(["tmux", "-L", sock, "capture-pane", "-p", "-t", "sucoder-M"],
                              capture_output=True, text=True).stdout
        # Typed once, echoed once by cat.
        assert pane.count("ping from the test") == 2, pane
    finally:
        subprocess.run(["tmux", "-L", sock, "kill-server"], capture_output=True)


def test_parse_send_output_splits_sent_from_failed():
    assert parse_send_output("SENT\ta\nFAILED\tb\nnoise\n") == (["a"], ["b"])


# -- who gets it -------------------------------------------------------------------

def test_one_mirror_selects_its_job_and_frames_it_as_confined():
    chosen, skipped = plan_recipients(_report(_job(1, "M"), _job(2, "N")), mirror="M", **PLAN)
    assert skipped == []
    [r] = chosen
    assert r.job_id == 1 and r.session == "sucoder-M" and r.socket == "sucoder-M"
    assert r.host == "ln001.brc" and r.label == "M (job 1 on n1, carleton-htc)"


def test_an_unconfined_target_uses_the_default_tmux_server():
    report = Report(groups=[TargetGroup("savio-node", "p", [
        SessionEntry(job=JobRow(3, "sucoder-M", "p", "a", "q", "RUNNING", "1:00", "n2"),
                     mirror="M", target="savio-node", pane="claude", panes=_panes("claude")),
    ])])
    [r], _ = plan_recipients(report, mirror="M", **PLAN)
    assert r.socket == "" and r.job_id == 3 and r.node == "n2"


def test_a_mirror_no_config_names_is_selected_by_its_token():
    entry = _job(1, "K_Agg")
    entry.mirror = None                       # the listing could not map the token
    [r], _ = plan_recipients(_report(entry), mirror="K Agg", **PLAN)
    assert r.session == "sucoder-K_Agg"


def test_a_shell_pane_is_never_typed_into_even_when_forced():
    chosen, skipped = plan_recipients(_report(_job(1, "M", pane="bash")), mirror="M", force=True, **PLAN)
    assert chosen == []
    assert skipped == ["M (job 1 on n1, carleton-htc): agent exited; its pane is a shell, "
                       "and a message typed there would run as a command"]


def test_an_unprobed_pane_is_refused_forced_or_not():
    """``--force`` once admitted a pane the probe never saw.  Nothing
    verifies such a pane, so it is no destination, forced or not."""
    chosen, skipped = plan_recipients(_report(_job(1, "M", pane=None)), mirror="M", **PLAN)
    assert chosen == [] and "pane not probed" in skipped[0]
    chosen, skipped = plan_recipients(_report(_job(1, "M", pane=None)), mirror="M", force=True, **PLAN)
    assert chosen == [] and "--force does not stand in for that" in skipped[0]


def test_everyone_takes_every_live_session_jobs_and_logins_alike():
    logins = [LoginSession("ln003.brc", "sucoder-L", "savio-login", pane="claude", panes=_panes("claude")),
              LoginSession("ln003.brc", "sucoder-Z", "savio-login", pane="bash", panes=_panes("bash"))]
    chosen, skipped = plan_recipients(
        _report(_job(1, "M"), _job(2, "N", pane="bash"), logins=logins), everyone=True, **PLAN,
    )
    assert [r.session for r in chosen] == ["sucoder-M", "sucoder-L"]
    assert len(skipped) == 2 and all("agent exited" in s for s in skipped)
    login = chosen[1]
    assert login.job_id is None and login.host == "ln003.brc" and login.socket == ""


def test_a_target_narrows_the_selection():
    chosen, _ = plan_recipients(_report(_job(1, "M")), mirror="M", target="savio-node", **PLAN)
    assert chosen == []
    chosen, _ = plan_recipients(_report(_job(1, "M")), mirror="M", target="carleton-htc", **PLAN)
    assert len(chosen) == 1


def test_a_job_on_a_cluster_that_did_not_answer_is_named_not_dropped():
    chosen, skipped = plan_recipients(
        _report(_job(1, "M")), mirror="M",
        cluster_hosts={}, target_cluster=PLAN["target_cluster"], confined_targets=set(),
    )
    assert chosen == [] and "cluster did not answer" in skipped[0]


def test_a_job_matching_no_target_is_named_not_guessed_at():
    stray = SessionEntry(job=JobRow(9, "sucoder-M", "p", "a", "q", "RUNNING", "1:00", "n9"), pane="claude")
    chosen, skipped = plan_recipients(_report(unmatched=[stray]), mirror="M", **PLAN)
    assert chosen == [] and "matches no configured target" in skipped[0]


def test_nothing_selected_without_a_mirror_or_everyone():
    chosen, skipped = plan_recipients(_report(_job(1, "M")), **PLAN)
    assert chosen == [] and skipped == []


def test_a_session_seen_via_the_gateway_and_its_own_node_is_one_recipient():
    """The gateway is a round-robin alias for the login nodes, so one tmux
    session can be reported under both names.  Two sends would be two
    deliveries."""
    logins = [LoginSession("hpc.brc", "sucoder-L", "savio", pane="claude", panes=_panes("claude")),
              LoginSession("ln003.brc", "sucoder-L", "savio", pane="claude", panes=_panes("claude"))]
    chosen, skipped = plan_recipients(
        _report(logins=logins), mirror="L", gateway_hosts={"hpc.brc"}, **PLAN,
    )
    assert [r.host for r in chosen] == ["ln003.brc"] and skipped == []
    # With no named node reporting it, the gateway's copy is the only one.
    chosen, _ = plan_recipients(
        _report(logins=logins[:1]), mirror="L", gateway_hosts={"hpc.brc"}, **PLAN,
    )
    assert [r.host for r in chosen] == ["hpc.brc"]


# -- the reply, pulled from the pane ----------------------------------------------

def test_frame_carries_an_id_a_reply_can_name():
    line = frame("hi", "me@lyn", "2026-09-22 11:11", "ab12")
    assert line == "[message ab12 from me@lyn via sucoder, 2026-09-22 11:11] hi"
    assert len(new_message_id()) == 8 and new_message_id() != new_message_id()
    assert all(c in "0123456789abcdef" for c in new_message_id())


def test_capture_goes_through_the_allocation_like_the_send():
    r = Recipient("x", "ln001.brc", "sucoder-M", socket="sucoder-M", job_id=42)
    cmd = capture_pane_command(r, lines=150)
    assert "srun --jobid=42 --overlap" in cmd
    assert "tmux -L sucoder-M capture-pane -p -S -150 -t sucoder-M" in cmd
    assert "srun" not in capture_pane_command(Recipient("x", "h", "sucoder-L"))


PANE = """\
 ✨ [message ab12 from ligon@lyn via sucoder, 2026-09-22 11:11] Hi there, please
    confirm.
 ● Working on it.
 ● REPLY ab12: got it, all good here; the framing arrived intact and I am
   carrying on with the tests.
 ╭────────╮
 │ > Well │
 ╰────────╯
"""


def test_extract_reply_joins_the_reflowed_rows_and_stops_at_the_prompt_box():
    assert extract_reply(PANE, "ab12") == (
        "got it, all good here; the framing arrived intact and I am carrying on with the tests."
    )


def test_extract_reply_ignores_the_message_itself_and_other_ids():
    # The framed line mentions the id too; it is not a reply.
    assert extract_reply(PANE.replace("REPLY ab12", "REPLY zz99"), "ab12") is None
    assert extract_reply("", "ab12") is None


# What CerealDemand printed on 2026-10-22 (issue 52): a prompt that echoes
# the framed message, and an answer without the id.
BARE = """\
❯ [message 43dd from ligon's Claude Code session@lyn (via coder) via sucoder, 2026-10-22 20:01] Relay test (sucoder
  issue 52): please answer with a single REPLY line saying ok, then carry on.
● REPLY: ok
✻ Waiting for 1 background agent to finish
"""


def test_a_reply_without_the_id_counts_after_this_message():
    assert extract_reply(BARE, "43dd") == "ok"


def test_a_bare_reply_is_not_taken_for_another_message():
    # Before the message, or after a later one, a bare REPLY answers something else.
    assert extract_reply(" ● REPLY: earlier\n" + BARE.replace("● REPLY: ok\n", ""), "43dd") is None
    later = BARE.replace("● REPLY: ok\n", "") + (
        "❯ [message 9f00 from ligon@lyn via sucoder, 2026-10-22 20:05] next\n● REPLY: ok to that\n")
    assert extract_reply(later, "43dd") is None
    assert extract_reply(later, "9f00") == "ok to that"
    assert extract_reply(BARE, "zz99") is None


def test_a_tagged_reply_wins_over_a_bare_one():
    pane = BARE + "● REPLY 43dd: ok, tagged this time\n"
    assert extract_reply(pane, "43dd") == "ok, tagged this time"


def test_extract_reply_takes_the_last_reply_when_the_agent_corrects_itself():
    pane = PANE + "\n ● REPLY ab12: correction, one test failed.\n\n"
    assert extract_reply(pane, "ab12") == "correction, one test failed."


def test_pane_tail_drops_blank_rows_and_keeps_the_last_n():
    assert pane_tail("a\n\nb\n c \n\n", 2) == "b\n c"


def test_a_peek_may_read_a_shell_pane():
    chosen, skipped = plan_recipients(
        _report(_job(1, "M", pane="bash")), mirror="M", for_reading=True, **PLAN,
    )
    assert len(chosen) == 1 and skipped == []


# -- a host-side tmux server the job step cannot see (issue 59) ------------------

def test_a_confined_session_keeps_the_step_only_route():
    cmd = job_tmux_command("tmux -L s ls", job_id=7, session="sucoder-M",
                           socket="s", node="n1")
    assert cmd == "TMPDIR=/tmp srun --jobid=7 --overlap --quiet --chdir=/tmp bash -c 'tmux -L s ls'"


def test_a_job_with_no_node_keeps_the_step_only_route():
    for node in (None, "", "(None)"):
        cmd = job_tmux_command("tmux ls", job_id=7, session="sucoder-M", node=node)
        assert "ssh" not in cmd


def test_an_unconfined_session_falls_back_to_the_node():
    cmd = job_tmux_command("tmux ls", job_id=7, session="sucoder-M", node="n0071.savio3")
    assert "tmux has-session -t sucoder-M 2>/dev/null || exit 75" in cmd
    assert "ssh -n -o BatchMode=yes -o LogLevel=ERROR n0071.savio3 'tmux ls'" in cmd


@pytest.fixture
def two_tmps(tmp_path):
    """A job step and its node's host side, as two tmux socket directories.

    Fake ``srun`` and ``ssh`` run their command with ``TMUX_TMPDIR`` set to
    the step's or the host's directory, and log that they were called --
    the same split a private job /tmp makes on savio3.
    """
    # Unix sockets must fit even when pytest's temporary root is very long.
    from tempfile import TemporaryDirectory
    socket_root = TemporaryDirectory(prefix="sucoder-tmux-", dir="/tmp")
    step, host = Path(socket_root.name) / "step", Path(socket_root.name) / "host"
    bindir = tmp_path / "bin"
    for d in (step, host, bindir):
        d.mkdir()
    calls = tmp_path / "calls"
    (bindir / "srun").write_text(
        "#!/bin/bash\n"
        f"echo srun >> {calls}\n"
        'while [ "$1" != bash ]; do shift; done\n'
        f'TMUX_TMPDIR={step} exec "$@"\n'
    )
    (bindir / "ssh").write_text(
        "#!/bin/bash\n"
        f"echo ssh >> {calls}\n"
        f'TMUX_TMPDIR={host} exec bash -c "${{@: -1}}"\n'
    )
    for f in ("srun", "ssh"):
        (bindir / f).chmod(0o755)
    import os
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    env.pop("TMUX", None)
    servers = []

    def start(where):
        d = step if where == "step" else host
        subprocess.run(["tmux", "new-session", "-d", "-s", "sucoder-M", _fake_agent(bindir)],
                       check=True, env={**env, "TMUX_TMPDIR": str(d)})
        servers.append(d)

    def run(cmd):
        out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env)
        routes = calls.read_text().split() if calls.exists() else []
        calls.unlink(missing_ok=True)
        return out, routes

    yield start, run
    for d in servers:
        subprocess.run(["tmux", "kill-server"], capture_output=True,
                       env={**env, "TMUX_TMPDIR": str(d)})
    socket_root.cleanup()


def test_a_host_side_session_is_reached_through_the_node(two_tmps):
    start, run = two_tmps
    start("host")
    r = Recipient("x", "ln001", "sucoder-M", job_id=7, node="n1", pane_id="%0", pane="claude")
    out, routes = run(send_keys_command(r, "hello host"))
    assert parse_send_output(out.stdout) == (["sucoder-M"], [])
    assert routes == ["srun", "ssh"]
    subprocess.run(["sleep", "0.5"])
    out, routes = run(capture_pane_command(r))
    assert out.stdout.count("hello host") == 2, out.stdout
    assert routes == ["srun", "ssh"]


def test_a_step_side_session_never_leaves_the_step(two_tmps):
    start, run = two_tmps
    start("step")
    r = Recipient("x", "ln001", "sucoder-M", job_id=7, node="n1", pane_id="%0", pane="claude")
    out, routes = run(send_keys_command(r, "hello step"))
    assert parse_send_output(out.stdout) == (["sucoder-M"], [])
    assert routes == ["srun"]


def test_a_session_visible_nowhere_fails_once(two_tmps):
    start, run = two_tmps
    r = Recipient("x", "ln001", "sucoder-M", job_id=7, node="n1", pane_id="%0", pane="claude")
    out, routes = run(send_keys_command(r, "hello"))
    assert parse_send_output(out.stdout) == ([], ["sucoder-M"])
    assert routes == ["srun", "ssh"]
