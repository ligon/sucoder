"""``sucoder message``: put a line in front of a running agent.

Issue 26.  Two agents worked one mirror on 2026-09-21 -- one in a confined
job, one on a laptop -- with no way to reach each other, and the diagnosis
that turned out wrong was overturned only because a human copied a
contradicting observation from one terminal into the other.  A file drop
is a dead drop: nothing tells the peer to read it.  For a terminal agent
*stdin is the API*, and tmux owns it, so a message is ``tmux send-keys``
into the session's pane -- through ``srun --overlap`` for a job, since the
tmux server lives inside the allocation's cgroup, exactly as the pane probe
already reaches it (or by direct ssh to the node when an unconfined
session's server is not visible from the step; see
``sessions_report.job_tmux_command``).

Four rules shape what is pure here:

- *Say who it is from.*  Injected text carries the same authority as the
  human typing, so every message is framed with its sender and the time.
  The system prompt's bulletin convention tells agents to treat such text
  as a peer's report, to be checked, not as an instruction from the human.
- *Never type into a shell.*  A confined window ends in ``exec bash -l``,
  so after the agent exits the pane is a login shell, and ``send-keys``
  followed by Enter there *runs the message as a command*.  A recipient
  whose pane is a shell is refused, always; one whose pane could not be
  probed is refused too, because unknown is not evidence of an agent
  either.
- *Type into the pane that was checked.*  A session name resolves to
  whichever window is active when the keys arrive, which need not be the
  pane the probe saw the agent in (Savio, 2026-12-02: ``claude`` in ``%0``,
  ``top`` in the active ``%1``).  The plan binds the one pane running a
  recognized agent; the send re-checks that pane on the same server and
  session and addresses both the text and the Enter to it, and refuses
  rather than guess when it is missing, changed or one of several.
  ``--force`` never stands in for it.
- *One line.*  A newline sent literally is an Enter to the pty and would
  submit a half-typed message, so the text is flattened onto one line.

Everything here is pure: the caller does the SSH and passes text in.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .attention import AGENT_COMMANDS
from .sessions_report import (
    PANE_TABLE_SH, LoginSession, Report, SessionEntry, job_tmux_command,
)
from .agent_mode import CODEX_REMOTE_CONTROL, TERMINAL
from .reply_probe import delivery_text

# Between the text and the Enter that submits it.  A burst of typed
# characters followed by an immediate Enter can reach a TUI's input loop
# before it has drained the burst, and the Enter is then lost or lands
# early; a short pause costs nothing.
_SUBMIT_DELAY = "0.3"

# Exit statuses of a send whose pane failed its check (``_pane_still_bound``):
# before anything was typed, and after the text but before the Enter, when
# the line is left unsubmitted in the pane.  75 is ``job_tmux_command``'s.
_STALE_PANE_RC = 76
_UNSUBMITTED_RC = 77


def new_message_id() -> str:
    """Eight hex characters.  Agents copy the id into the reply, so its
    length costs nothing, and the transcript reader matches deliveries by
    it: four characters (16 bits) were too few for content matching
    (docs/reply-from-transcript.org)."""
    import secrets
    return secrets.token_hex(4)


def frame_header(sender: str, when: str, msg_id: str = "") -> str:
    """``[message <id> from <sender> via sucoder, <when>]``: the part of the
    frame a delivery must begin with, whole, for the transcript reader to
    count it (an embedded copy after other text does not)."""
    tag = f"message {msg_id} from" if msg_id else "message from"
    return f"[{tag} {sender} via sucoder, {when}]"


_FRAME_HEADER = re.compile(r"\[message (?:[^\s\[\]]+ )?from [^\s\[\]][^\[\]\r\n]*?"
                           r" via sucoder, [^\s\[\]][^\[\]\r\n]*\]")


def begins_with_frame(text: str) -> bool:
    """Recognize either frame_header form at the start of a delivered message."""
    if not isinstance(text, str):
        return False
    text = delivery_text(text)
    if not text.startswith("[message "):
        return False
    end = text.find("]")
    return end >= 0 and _FRAME_HEADER.fullmatch(text, 0, end + 1) is not None


def frame(text: str, sender: str, when: str, msg_id: str = "") -> str:
    """The line that is typed: an id, who, when, and the text on one line.

    The id is what a reply names (``REPLY <id>: ...``), so the sender can
    find that reply in the pane among everything else the agent prints.
    """
    flat = " ".join(text.split())
    return f"{frame_header(sender, when, msg_id)} {flat}"


# Reply text is a model's output, possibly echoing tool output, and the
# transcript (unlike ``capture-pane -p``) carries escape sequences intact:
# an OSC 52 payload would write the reader's clipboard, a bidi override
# would make the text read as something else.  Whatever prints it --
# ``--wait``, ``peek --reply``, and the relay before anything reaches the
# calling account -- passes it through here first.
REPLY_MAX_BYTES = 2048
REPLY_MAX_LINES = 20
_TRUNCATED = " [truncated]"


def sanitize_reply(text: str, max_bytes: int = REPLY_MAX_BYTES, max_lines: int = REPLY_MAX_LINES) -> str:
    """*text* with C0/C1 controls (except newline and tab) and Unicode
    format (``Cf``, which holds the bidi overrides and isolates) and
    bidi-control characters removed, capped at *max_bytes* of UTF-8 and
    *max_lines* lines."""
    import unicodedata

    kept = []
    for ch in text.replace("\r\n", "\n"):
        if ch in "\n\t":
            kept.append(ch)
            continue
        code = ord(ch)
        if code < 0x20 or 0x7F <= code <= 0x9F:
            continue
        category = unicodedata.category(ch)
        if category in ("Cf", "Cs") or unicodedata.bidirectional(ch) in _BIDI_CONTROLS:
            continue
        kept.append(ch)
    clean = "".join(kept).strip("\n")
    lines = clean.split("\n")
    truncated = len(lines) > max_lines
    clean = "\n".join(lines[:max_lines])
    if truncated or len(clean.encode("utf-8")) > max_bytes:
        room = max_bytes - len(_TRUNCATED.encode("utf-8"))
        clean = clean.encode("utf-8")[:room].decode("utf-8", "ignore").rstrip() + _TRUNCATED
    return clean


_BIDI_CONTROLS = frozenset({"LRE", "RLE", "LRO", "RLO", "PDF", "LRI", "RLI", "FSI", "PDI"})


REPLY_PREFIX = "REPLY"

# What the remote agent is asked to do, in the default system prompt: answer
# on its own screen with a line that names the message.  The sender then
# reads the pane back through the same route it typed into.  There is no
# path from a cluster to a laptop behind NAT, so a reply cannot be pushed;
# it can only be pulled, and this line is what the pull looks for.


def capture_pane_command(recipient: Recipient, lines: int = 200, name_pane: bool = False) -> str:
    """The shell that prints the last *lines* rows of the recipient's pane,
    scrollback included, through the same route ``send_keys_command`` types
    into.

    The pane the message went to, when the plan bound one.  Reading is
    harmless, so an unbound recipient (a peek of a session with no single
    agent pane) still reads the session's active pane; with *name_pane*,
    the pane read is resolved first and named on a first line, as a pane
    table row (``%N command``), so the reader can say which pane it shows.
    """
    sock = f"-L {shlex.quote(recipient.socket)} " if recipient.socket else ""
    if recipient.pane_id or not name_pane:
        where = shlex.quote(recipient.pane_id or recipient.session)
        tmux = f"tmux {sock}capture-pane -p -S -{int(lines)} -t {where}"
    else:
        sess = shlex.quote(recipient.session)
        table = f"bash -c {shlex.quote(PANE_TABLE_SH)} _ {sess} {shlex.quote(recipient.socket)}"
        script = (
            f"p=$(tmux {sock}display-message -p -t {sess} '#{{pane_id}}') || exit 1; "
            f"row=$({table} | grep -m 1 \"^$p \"); "
            f"printf '%s\\n' \"${{row:-$p}}\"; "
            f"tmux {sock}capture-pane -p -S -{int(lines)} -t \"$p\""
        )
        tmux = f"bash -c {shlex.quote(script)}"
    if recipient.job_id is not None:
        tmux = _in_job(recipient, tmux)
    return tmux


def pane_tail(text: str, lines: int) -> str:
    """The last *lines* non-blank rows of a captured pane."""
    rows = [r.rstrip() for r in text.splitlines() if r.strip()]
    return "\n".join(rows[-lines:]) if lines > 0 else ""


def extract_reply(pane_text: str, msg_id: str) -> Optional[str]:
    """The reply naming *msg_id*, as the agent typed it, or ``None``.

    A TUI reflows long lines into several rows, indented, so the reply is
    taken from the row holding ``REPLY <id>`` down to the next blank row or
    the next row that starts a box border (the input prompt).  The last
    such reply wins, since an agent may correct itself.

    Agents answering quickly often drop the id (``REPLY: ok``; issue 52), so
    without a tagged reply a bare ``REPLY:`` row counts when it follows this
    message's own framed row and precedes the next framed message: it can
    only be answering this one.
    """
    needle = f"{REPLY_PREFIX} {msg_id}"
    rows = pane_text.splitlines()
    start = None
    for i, row in enumerate(rows):
        if needle in row and not _is_framed(row):
            start = i
    if start is not None:
        first = rows[start]
        return _reply_from(rows, start, first[first.index(needle) + len(needle):])
    framed = [i for i, row in enumerate(rows) if f"[message {msg_id} " in row]
    if not framed:
        return None
    later = [i for i, row in enumerate(rows) if i > framed[-1] and _is_framed(row)]
    end = later[0] if later else len(rows)
    for i in range(end - 1, framed[-1], -1):
        match = _BARE_REPLY.match(rows[i].strip())
        if match:
            return _reply_from(rows, i, rows[i].strip()[match.end():])
    return None


_BARE_REPLY = re.compile(rf"^\W*{REPLY_PREFIX}\s*:")


# A row starting with one of these ends a reply: a box border (the input
# prompt), or the marker a TUI puts before its next item (tool call, status
# line, prompt) -- a reflowed continuation row is indented text instead.
_REPLY_ENDS = ("╭", "│", "╰", "┌", "└", "> ", "●", "⏺", "⎿", "❯", "✻", "✶", "✳", "✢", "✨", "·")


def _is_framed(row: str) -> bool:
    """A row holding a framed message (``[message <id> from ...``)."""
    return "[message " in row and " via sucoder, " in row


def _reply_from(rows: List[str], start: int, first: str) -> Optional[str]:
    first = first.lstrip(":").strip()
    collected = [first] if first else []
    for row in rows[start + 1:]:
        if not row.strip() or row.lstrip().startswith(_REPLY_ENDS):
            break
        collected.append(row.strip())
    return " ".join(collected).strip() or None


@dataclass(frozen=True)
class Recipient:
    """One session a message can be typed into."""

    label: str                     # what the human sees: mirror + where
    host: str                      # where the send runs: cluster host or login host
    session: str                   # tmux session name
    socket: str = ""               # dedicated tmux socket, or "" for the default server
    job_id: Optional[int] = None   # reached through srun --overlap when set
    node: Optional[str] = None     # the job's compute node, for a host-side tmux
    target: Optional[str] = None
    pane: Optional[str] = None     # what the probe saw running there
    agent_mode: str = TERMINAL
    mirror: Optional[str] = None   # configured mirror name, when the report knows it
    session_keys: Tuple[str, ...] = ()   # <mirror>--<target> records naming the job
    pane_id: Optional[str] = None  # the one pane (``%N``) verified to type into


def agent_pane(panes: Sequence[Tuple[str, str]]) -> Tuple[Optional[Tuple[str, str]], str]:
    """The one pane of a session a message may be typed into, as ``(pane
    id, command)``, or ``None`` and why not.

    A pane qualifies only by running a recognized agent
    (``attention.AGENT_COMMANDS``), its own process or one below it, as the
    pane table reports (``PANE_TABLE_SH``), and exactly one pane may.  Not
    "the one pane that is not a shell": when the agent exits its pane falls
    back to a shell, and a ``top``, ``vim`` or ``less`` elsewhere in the
    session -- or typed at that shell, in a single-pane session -- would be
    the only program left (PR 170 review).  Nothing is chosen by position
    or by which window is active.
    """
    if not panes:
        return None, ("no pane of its session was identified, so nothing is verified "
                      "to type into")
    agents = [(pane_id, command) for pane_id, command in panes if command in AGENT_COMMANDS]
    if len(agents) > 1:
        shown = ", ".join(f"{pane_id} ({command})" for pane_id, command in agents)
        return None, f"several agent panes: {shown}; which one to type into is ambiguous"
    if not agents:
        shown = ", ".join(f"{pane_id} ({command or '?'})" for pane_id, command in panes)
        return None, f"no pane of its session runs a recognized agent: {shown}"
    return agents[0], ""


def _pane_still_bound(recipient: Recipient) -> str:
    """Shell that succeeds only while *recipient*'s pane is still the one
    the plan bound, by the plan's own rule (:func:`agent_pane`): present in
    the same session on the same server, running the same recognized agent,
    and the only pane running any.  Run in the same remote shell as the
    send, so a pane that exited, changed or gained a rival since the plan
    is not typed into.  ``send_keys_command`` has already refused a bound
    command that is not a recognized agent.
    """
    table = (f"bash -c {shlex.quote(PANE_TABLE_SH)} _ "
             f"{shlex.quote(recipient.session)} {shlex.quote(recipient.socket)}")
    row = shlex.quote(f"{recipient.pane_id} {recipient.pane}")
    rivals = " ".join(f"-e {shlex.quote(c)}" for c in sorted(AGENT_COMMANDS))
    return (
        f"rows=$({table}); "
        f"printf '%s\\n' \"$rows\" | grep -qxF -e {row} && "
        f"[ \"$(printf '%s\\n' \"$rows\" | cut -d' ' -f2- | grep -cxF {rivals})\" = 1 ]"
    )


def send_keys_command(recipient: Recipient, line: str) -> str:
    """The shell that types *line* into *recipient*'s pane and submits it.

    ``send-keys -l`` sends the text literally, so nothing in it is read as
    a key name.  Both the text and the Enter address the pane id the plan
    bound (``-t %N``), never the session name, whose active window decides
    where keys land; the pane is re-checked before each (``_pane_still_bound``).
    For a job the whole thing runs under ``srun --overlap`` in
    the allocation, with the node-local ``TMPDIR`` and cwd neutralised the
    way the pane probe does, falling back to the node itself for a
    host-side tmux server (``job_tmux_command``).  Prints ``SENT``,
    ``STALE`` (the pane failed its check; nothing typed), ``UNSUBMITTED``
    (it failed the check before the Enter, so the text sits unsubmitted in
    the pane) or ``FAILED`` with the session name so a batch of sends
    reports per recipient.  Nothing here retries.

    A recipient with no bound agent pane is refused here, whatever planned it.
    """
    if recipient.agent_mode == CODEX_REMOTE_CONTROL:
        raise ValueError("Remote-control services cannot receive terminal messages.")
    if not recipient.pane_id or not recipient.pane:
        raise ValueError("no verified pane to type into; a session name is not a destination, "
                         "because its active window decides where the keys land")
    if recipient.pane not in AGENT_COMMANDS:
        raise ValueError(f"pane {recipient.pane_id} runs {recipient.pane}, not a recognized "
                         "agent; nothing is typed into it")
    sock = f"-L {shlex.quote(recipient.socket)} " if recipient.socket else ""
    sess = shlex.quote(recipient.session)
    pane = shlex.quote(recipient.pane_id)
    # bash, explicitly: the node fallback runs it through ssh, under
    # whatever login shell the account has.
    script = (
        f"bound() {{ {_pane_still_bound(recipient)}; }}; "
        f"bound || exit {_STALE_PANE_RC}; "
        f"tmux {sock}send-keys -t {pane} -l {shlex.quote(line)} || exit 1; "
        f"sleep {_SUBMIT_DELAY}; "
        f"bound || exit {_UNSUBMITTED_RC}; "
        f"tmux {sock}send-keys -t {pane} Enter"
    )
    tmux = f"bash -c {shlex.quote(script)}"
    if recipient.job_id is not None:
        tmux = _in_job(recipient, tmux)
    return (
        f"{tmux} 2>/dev/null; rc=$?; "
        f"if [ \"$rc\" = 0 ]; then printf 'SENT\\t%s\\n' {sess}; "
        f"elif [ \"$rc\" = {_STALE_PANE_RC} ]; then printf 'STALE\\t%s\\n' {sess}; "
        f"elif [ \"$rc\" = {_UNSUBMITTED_RC} ]; then printf 'UNSUBMITTED\\t%s\\n' {sess}; "
        f"else printf 'FAILED\\t%s\\n' {sess}; fi"
    )


def _in_job(recipient: Recipient, tmux: str) -> str:
    """*tmux* routed to the recipient's job, by the step or by its node."""
    assert recipient.job_id is not None
    return job_tmux_command(
        tmux, job_id=recipient.job_id, session=recipient.session,
        socket=recipient.socket, node=recipient.node,
    )


def parse_send_output(text: str) -> Tuple[List[str], List[str]]:
    """``(sent, failed)`` session names from a batch of sends; a ``STALE``
    or ``UNSUBMITTED`` one (see :func:`stale_sends`) is a failure."""
    sent, failed = [], []
    for raw in text.splitlines():
        kind, _, name = raw.partition("\t")
        if kind == "SENT":
            sent.append(name.strip())
        elif kind in ("FAILED", "STALE", "UNSUBMITTED"):
            failed.append(name.strip())
    return sent, failed


def _sends_marked(text: str, kind: str) -> List[str]:
    return [name.strip() for mark, _, name in (raw.partition("\t") for raw in text.splitlines())
            if mark == kind]


def stale_sends(text: str) -> List[str]:
    """Session names whose bound pane failed its check, so nothing was typed."""
    return _sends_marked(text, "STALE")


def unsubmitted_sends(text: str) -> List[str]:
    """Session names whose text was typed but whose pane failed its check
    before the Enter: the line sits in the agent's input, unsubmitted, and
    sending again would join two frames into one submission."""
    return _sends_marked(text, "UNSUBMITTED")


def _session_names(mirror_or_token: str) -> Tuple[str, str]:
    from .mirror import confined_tmux_target
    return confined_tmux_target(mirror_or_token)


def plan_recipients(
    report: Report, *,
    cluster_hosts: dict,           # {cluster: (host, control)} as `sessions` resolved them
    target_cluster: dict,          # {target name: cluster}
    confined_targets: set,         # target names whose jobs use a dedicated tmux socket
    mirror: Optional[str] = None,
    target: Optional[str] = None,
    everyone: bool = False,
    force: bool = False,
    gateway_hosts: Optional[set] = None,   # hosts that are round-robin aliases
    for_reading: bool = False,             # a peek: a shell pane is fine to read
) -> Tuple[List[Recipient], List[str]]:
    """Who gets the message, and who was passed over and why.

    *mirror* selects by configured mirror name (or by the sanitized token a
    job or session carries, for one no config names); *target* narrows to
    one target; *everyone* takes every live session the report found.

    A recipient carries the one pane (``pane_id``) :func:`agent_pane` found
    in the probe's pane table; a session where none is found is passed over,
    and *force* -- which admits a pane whose interaction mode was not
    probed -- does not change that.  A read (*for_reading*) takes the bound
    pane when there is one, and otherwise the session, with no command
    claimed for it (``capture_pane_command`` names the pane it reads).
    """
    from .config import sanitize_session_token

    wanted_token = sanitize_session_token(mirror) if mirror else None
    gateway_hosts = gateway_hosts or set()
    chosen: List[Recipient] = []
    skipped: List[str] = []

    def consider(label: str, pane: Optional[str], exited: bool, mode: str,
                 panes: Sequence[Tuple[str, str]], make) -> None:
        bound, unbound = agent_pane(panes)
        if for_reading:
            chosen.append(make(bound))
            return
        if mode == CODEX_REMOTE_CONTROL:
            skipped.append(f"{label}: remote-control service; send instructions through "
                           "the connected Codex client, not the tmux pane")
            return
        if mode == "unknown" and not force:
            skipped.append(f"{label}: interaction mode not probed; --force sends anyway")
            return
        if exited:
            skipped.append(f"{label}: agent exited; its pane is a shell, and a message "
                           "typed there would run as a command")
            return
        if pane is None:
            skipped.append(f"{label}: pane not probed, so it may be a shell and no pane is "
                           "verified to type into; --force does not stand in for that")
            return
        if bound is None:
            skipped.append(f"{label}: {unbound}; nothing is sent to a pane that is not "
                           "verified, forced or not")
            return
        chosen.append(make(bound))

    def entry_selected(entry: SessionEntry, group_target: Optional[str]) -> bool:
        if not everyone:
            if wanted_token is None:
                return False
            if entry.mirror != mirror and entry.job.token != wanted_token:
                return False
        return target is None or group_target == target

    for group in report.groups:
        for entry in group.entries:
            if not entry_selected(entry, group.name):
                continue
            cluster = target_cluster.get(group.name)
            if cluster is None or cluster not in cluster_hosts:
                skipped.append(f"{entry.mirror or entry.job.token} (job {entry.job.job_id}): "
                               "its cluster did not answer, so it cannot be reached")
                continue
            host = cluster_hosts[cluster][0]
            name = entry.mirror or entry.job.token
            session, socket = _session_names(name)
            confined = group.name in confined_targets
            label = f"{name} (job {entry.job.job_id} on {entry.job.node or '?'}, {group.name})"
            consider(
                label, entry.pane, entry.agent_exited, entry.agent_mode, entry.panes,
                lambda bound: Recipient(
                    label=label, host=host, session=session,
                    socket=socket if confined else "", job_id=entry.job.job_id,
                    node=entry.job.node or None,
                    target=group.name, pane=bound[1] if bound else None,
                    agent_mode=entry.agent_mode,
                    mirror=entry.mirror, session_keys=tuple(entry.session_keys),
                    pane_id=bound[0] if bound else None,
                ),
            )
    for entry in report.unmatched:
        if entry_selected(entry, None) and (everyone or target is None):
            skipped.append(f"{entry.job.token} (job {entry.job.job_id}): matches no configured "
                           "target, so whether its tmux uses a dedicated socket is unknown")
    # A gateway is a round-robin alias for the login nodes, so the sweep
    # can find ONE tmux session under two host names: the gateway's and
    # the node's own (measured 2026-09-22: hpc.brc.berkeley.edu resolved to
    # ln003, which was also pinned).  Typing into both delivers twice.  When
    # a session with the same name and target is reported on a named login
    # node, the gateway's copy is the same session and is dropped.
    named_hosts = {
        (sess.name, sess.target) for sess in report.logins
        if sess.host not in gateway_hosts
    }
    for sess in report.logins:
        if not everyone:
            if wanted_token is None or sess.token != wanted_token:
                continue
        if target is not None and sess.target != target:
            continue
        if sess.host in gateway_hosts and (sess.name, sess.target) in named_hosts:
            continue
        label = f"{sess.token} (login session on {sess.host}, {sess.target})"
        consider(
            label, sess.pane, sess.agent_exited, sess.agent_mode, sess.panes,
            lambda bound: Recipient(
                label=label, host=sess.host, session=sess.name, socket="",
                job_id=None, target=sess.target, pane=bound[1] if bound else None,
                agent_mode=sess.agent_mode, pane_id=bound[0] if bound else None,
            ),
        )
    return chosen, skipped
