"""``sucoder sessions``: every SuCoder job on a cluster, in one listing.

Enumerated from ``squeue``, deliberately, not from the session files.

``~/.sucoder/sessions/<mirror>--<target>.yaml`` holds exactly one
``slurm_job_id``, so a file-first listing inherits that one-slot limit and
shows precisely the jobs that are *not* the problem.  The interesting ones
are those the files have lost: a record overwritten by a later launch,
corrupted (``RemoteSession.load`` swallows parse errors and returns a blank
session), or written under a different ``-T`` spelling.  Those jobs are
unreachable by every other SuCoder command -- ``attach``, ``release`` and
``renew`` all resolve through the same file -- and can only be ``scancel``ed
by hand.  Slurm knows about them, because every confined launch submits with
``--job-name=sucoder-<token>`` (``mirror._build_sbatch_command``).

Two consequences shape the module:

- *One query per cluster, not per target.*  Several targets routinely share
  one gateway, one ``$HOME`` and one scheduler, differing only in
  partition/account/qos, so they are grouped by :func:`cluster_key` and one
  ``squeue --me`` answers for all of them.  The partition/account/qos triple
  then maps each job back to the target that launched it.
- *A job outliving its agent is the normal case, not an error.*  The window
  command ends in ``exec bash -l`` (``mirror._build_remote_agent_cmd_str``)
  so the tmux window survives a clean ``/exit``; the batch body's keeper
  polls ``has-session``, so the allocation then runs to its full ``--time``.
  Nothing else reports that, which is why :class:`JobRow` carries what the
  pane is actually running rather than merely whether a session exists.

Everything here is pure: the caller does the SSH and passes text in.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from .agent_mode import CODEX_REMOTE_CONTROL, MODE_PROBE_SH, TERMINAL
from .attention import AGENT_COMMANDS

JOB_NAME_PREFIX = "sucoder-"

# What the caller asks squeue for.  Pipe-delimited because a job name is
# user-controlled and node lists contain commas; '|' is rejected by Slurm in
# a job name, and our names are sanitized anyway.
SQUEUE_FORMAT = "%i|%j|%P|%a|%q|%T|%L|%N"


# Resolve what a tmux session is really running, for one job.
#
# NOT ``#{pane_current_command}`` on its own.  The window command is
# ``bash -lc '<agent>; exec bash -l'``, and tmux reports the pane's shell:
# measured on a live session, a running ``claude`` showed as ``bash``.  A
# probe built on that would flag every working agent as exited -- and the
# whole point of the flag is to tell you a slice is safe to release, so a
# false positive there costs somebody their session.
#
# The shell's *child* is the real signal: ``bash -l`` idle has none, ``bash``
# running the agent has one.  Report the first non-shell child across the
# session's panes, else the pane's own command (so a genuinely bare shell
# reads as ``bash``), else nothing at all -- an unanswered probe must stay
# unknown rather than become evidence.
#
# *All* of a pane shell's children are considered, not just the first.
# Taking ``ps ... | head -n 1`` meant that a shell-named child listed ahead
# of the agent (a backgrounded helper, anything the agent spawns beside
# itself) made a live session read as a bare shell -- the same
# false-positive that ``#{pane_current_command}`` produced, and just as
# costly, since the flag is what tells somebody a slice is safe to release.
#
# Takes ``<session> [socket]``; an empty socket means the default tmux
# server (unconfined launches do not use a dedicated one).
#
# The per-pane half -- pane pid ``$p`` and tmux's ``$cmd`` in, the resolved
# command out in ``$r`` -- is shared with ``PANE_TABLE_SH`` below, so the
# pane a delivery verifies resolves exactly as the probe resolved it.
_PANE_RESOLVE_SH = (
    'kids=$(ps -o comm= --ppid "$p" 2>/dev/null); '
    'c=$(printf "%s\n" "$kids" | '
    'grep -vxE "bash|sh|zsh|dash|ksh|fish|-bash" | head -n 1); '
    '[ -z "$c" ] && c=$(printf "%s\n" "$kids" | head -n 1); '
    'r="${c:-$cmd}"; '
)

PANE_PROBE_SH = (
    'sess="$1"; sock="$2"; '
    'if [ -n "$sock" ]; then set -- -L "$sock"; else set --; fi; '
    'tmux "$@" list-panes -s -t "$sess" '
    '-F "#{pane_pid} #{pane_current_command}" 2>/dev/null | '
    '{ first=""; pick=""; '
    'while read -r p cmd; do '
    + _PANE_RESOLVE_SH +
    '[ -z "$first" ] && first="$r"; '
    'case "$r" in bash|sh|zsh|dash|ksh|fish|-bash) ;; '
    '*) [ -z "$pick" ] && pick="$r" ;; esac; '
    'done; echo "${pick:-$first}"; }'
)


# The recognized agent (``attention.AGENT_COMMANDS``) running in one pane,
# by ``comm``: the pane's own process or any process below it, nearest
# first; nothing when there is none.  Reads ``ps -e -o pid= -o ppid= -o
# comm=`` on stdin, with ``root`` the pane pid and ``agents`` the names.
#
# This is what makes a pane an agent's, positively.  Excluding shells is
# not enough: once the agent exits its pane falls back to ``exec bash -l``,
# and whatever else the session holds -- ``top``, ``vim``, ``less`` --
# would be the only program left (PR 170 review).  Nor is the shell's
# child: a managed Codex is its runner (``python3``) there, with ``codex``
# below it (``codex_state.runner_command``).
_PANE_AGENT_AWK = (
    'BEGIN { n = split(agents, A, " "); for (i = 1; i <= n; i++) want[A[i]] = 1 } '
    '{ c = $3; for (i = 4; i <= NF; i++) c = c " " $i; name[$1] = c; kids[$2] = kids[$2] " " $1 } '
    'END { q = root; seen[root] = 1; '
    'while (q != "") { m = split(q, L, " "); q = ""; '
    'for (i = 1; i <= m; i++) if ((L[i] in name) && (name[L[i]] in want)) { print name[L[i]]; exit } '
    'for (i = 1; i <= m; i++) { k = split(kids[L[i]], K, " "); '
    'for (j = 1; j <= k; j++) if (!(K[j] in seen)) { seen[K[j]] = 1; q = q " " K[j] } } } }'
)


# Every pane of one session, one row each: ``<pane id> <command>``.  The
# command is the recognized agent running in the pane (``_PANE_AGENT_AWK``)
# when there is one, else the command resolved as ``PANE_PROBE_SH``
# resolves it, so a row names an agent only when one was found.
#
# The probe above answers "is anybody home" for the whole session, across
# its windows, but a delivery has to name ONE pane.  Typing at the session
# name lands in whichever window is active when the keys arrive: observed on
# Savio 2026-12-02, a named socket held ``claude`` in ``0.0`` (``%0``) and
# ``top`` in ``1.0`` (``%1``), and a session-level lookup saw ``top``.  A
# pane id (``%N``) is unique on its server and never re-targets, so it is
# what the plan records and what both halves of a send address.  The session
# is matched exactly (``=``) so a vanished ``sucoder-M`` cannot resolve to a
# ``sucoder-M2`` by prefix.  Takes ``<session> [socket]``, like the probe;
# prints nothing when tmux does not answer.
PANE_TABLE_SH = (
    'sess="$1"; sock="$2"; '
    'if [ -n "$sock" ]; then set -- -L "$sock"; else set --; fi; '
    'procs=$(ps -e -o pid= -o ppid= -o comm= 2>/dev/null); '
    'tmux "$@" list-panes -s -t "=$sess" '
    '-F "#{pane_id} #{pane_pid} #{pane_current_command}" 2>/dev/null | '
    'while read -r id p cmd; do '
    + _PANE_RESOLVE_SH +
    'a=$(printf "%s\\n" "$procs" | awk -v root="$p" -v agents='
    + shlex.quote(" ".join(sorted(AGENT_COMMANDS))) + ' '
    + shlex.quote(_PANE_AGENT_AWK) + '); '
    'printf "%s %s\\n" "$id" "${a:-$r}"; '
    'done'
)


# Enumerate SuCoder tmux sessions on one host.  This is the login-node
# analogue of ``squeue --me --name=sucoder-<token>``: the tmux server is
# the registry, and the ``sucoder-`` prefix is the same filter the job
# names carry, so a session whose local record was lost is still found.
# Unconfined launches use the DEFAULT tmux socket, so no ``-L`` here.
LOGIN_SESSION_SH = (
    'tmux list-sessions -F "#{session_name}" 2>/dev/null || true'
)


# The same enumeration, but each name followed by a TAB and the command its
# pane runs -- the two queries fused into ONE remote shell.
#
# Splitting them cost a full extra ssh *session open* per host, and on a BRC
# login node a session open is ~10s of remote setup before the command is
# even exec'd (measured 2026-09-19), so listing two sessions paid ~20s to
# answer what one round trip answers.  The loop runs remote-side; the
# ``sucoder-`` filter deliberately stays local, in `parse_login_sessions`,
# so the prefix rule lives in exactly one place.
#
# The pane table (``PANE_TABLE_SH``) follows the mode, one tab-separated
# field per pane, so a reader that wants only the command and the mode is
# unaffected (``parse_pane_status``).
SESSION_PANE_PROBE_SH = (
    'pane=$(bash -c ' + shlex.quote(PANE_PROBE_SH) + ' _ "$1" "$2"); '
    'mode=$(bash -c ' + shlex.quote(MODE_PROBE_SH) + ' _ "$1" "$2") || mode=unknown; '
    'panes=$(bash -c ' + shlex.quote(PANE_TABLE_SH) + ' _ "$1" "$2" | tr "\\n" "\\t"); '
    'printf "%s\\t%s\\t%s\\n" "$pane" "$mode" "$panes"'
)

LOGIN_SESSION_PANES_SH = (
    'tmux list-sessions -F "#{session_name}" 2>/dev/null | '
    'while read -r s; do '
    'printf "%s\t" "$s"; '
    'bash -c ' + shlex.quote(SESSION_PANE_PROBE_SH) + ' _ "$s" "" 2>/dev/null; '
    'echo; '
    'done || true'
)


# Exit status the job-step half of :func:`job_tmux_command` reserves for
# "this session's tmux server is not visible from inside the step".
_NOT_IN_STEP_RC = 75


def job_tmux_command(
    inner: str, *, job_id: int, session: str, socket: str = "",
    node: Optional[str] = None,
) -> str:
    """Run the shell *inner* against a job's tmux server, wherever it lives.

    The route is ``srun --jobid --overlap`` into the allocation.  But a step
    can have a private, job-scoped ``/tmp`` (Slurm's ``job_container``),
    while an unconfined session's tmux server was started over plain ssh to
    the node and listens in the node's *host* ``/tmp`` -- invisible to every
    step.  Measured 2026-10-22 on savio3 (issue 59): ``srun --overlap tmux
    ls`` said "error connecting to /tmp/tmux-<uid>/default" for two live
    sessions that ``ssh <node> tmux ls`` listed at once, so ``peek`` called
    them gone and ``sessions`` could not read their panes.

    So for a default-socket session on a known node, the step first checks
    that the session is visible there, and if it is not, *inner* runs by
    direct ssh to the node instead.  A confined session (dedicated
    *socket*) lives inside the allocation by construction and keeps the
    step-only route, as does a job with no node yet.  TMPDIR and the cwd are
    this job's node-local paths and do not exist on another node, so the
    step neutralises both.
    """
    srun = f"TMPDIR=/tmp srun --jobid={int(job_id)} --overlap --quiet --chdir=/tmp"
    if socket or not node or node.startswith("("):
        return f"{srun} bash -c {shlex.quote(inner)}"
    guarded = (
        f"tmux has-session -t {shlex.quote(session)} 2>/dev/null "
        f"|| exit {_NOT_IN_STEP_RC}; {inner}"
    )
    direct = (
        f"ssh -n -o BatchMode=yes -o LogLevel=ERROR {shlex.quote(node)} "
        f"{shlex.quote(inner)}"
    )
    return (
        f"{{ {srun} bash -c {shlex.quote(guarded)}; rc=$?; "
        f'if [ "$rc" = {_NOT_IN_STEP_RC} ]; then {direct}; else (exit "$rc"); fi; }}'
    )


# Two scripts, one session.
#
# A gateway is both "the cluster's scheduler host" and "a login host worth
# sweeping for tmux sessions", so the listing asked it two questions -- and
# on a ``MaxSessions 1`` master the second request is refused outright,
# which then costs a serial reconnect and a re-query.  Ask once instead:
# the answers are separated by a marker no shell output of ours contains.
#
# The FIRST script's exit status is what survives, because that is the
# scheduler query whose failure the caller must report; the sweep is
# advisory and ends in ``|| true`` anyway.
FUSED_SECTION_MARKER = "===sucoder-section==="


def fuse_scripts(first: str, second: str) -> str:
    """Return one remote script running *first* then *second*, in that order."""
    return (
        f"{first}\n"
        "__sucoder_rc=$?\n"
        f"printf '%s\\n' {shlex.quote(FUSED_SECTION_MARKER)}\n"
        f"{second}\n"
        "exit $__sucoder_rc\n"
    )


def split_fused(text: str) -> Tuple[str, Optional[str]]:
    """Split fused output into its two halves.

    The second half is ``None`` when the marker never printed -- the remote
    shell died before reaching it, or the transport did.  ``None`` means
    *unanswered*, and the caller must ask that host again rather than
    record an absence the query never established.
    """
    head, sep, tail = text.partition(FUSED_SECTION_MARKER)
    if not sep:
        return text, None
    return head, tail.lstrip("\n")


@dataclass(frozen=True)
class LoginSession:
    """A SuCoder tmux session found on a login (or direct-SSH) host.

    There is no scheduler behind these, and therefore no walltime: a
    confined job's allocation ends at its ``--time`` and takes the tmux
    server with it, but a login-node session outlives everything until
    the node reboots.  The window command ends in ``exec bash -l`` just
    as the confined one does, so the same clean ``/exit`` leaves the same
    orphan -- with nothing to ever reap it.  That is why these are worth
    listing even though they hold no allocation.
    """

    host: str
    name: str                      # sucoder-<token>
    target: str
    pane: Optional[str] = None     # command running in the pane
    agent_mode: str = TERMINAL     # service metadata is independent of liveness
    panes: Tuple[Tuple[str, str], ...] = ()   # (pane id, command) per pane, as probed

    @property
    def token(self) -> str:
        return self.name[len(JOB_NAME_PREFIX):]

    @property
    def agent_exited(self) -> bool:
        """Same rule as a job entry: unknown is not evidence."""
        return self.pane is not None and self.pane in _SHELLS


def parse_tmux_sessions(text: str) -> List[str]:
    """SuCoder session names from ``tmux list-sessions -F '#{session_name}'``.

    Everything not carrying the ``sucoder-`` prefix is somebody else's
    tmux and is dropped, exactly as ``parse_squeue`` drops jobs whose name
    lacks it.
    """
    names: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        # `list-sessions` prints "name: N windows (...)" without -F, and a
        # stray banner line can reach us through a login shell; take only
        # bare names carrying the prefix.
        if line.startswith(JOB_NAME_PREFIX) and " " not in line:
            names.append(line.rstrip(":"))
    return names


class PaneStatus(NamedTuple):
    command: Optional[str]
    agent_mode: str
    panes: Tuple[Tuple[str, str], ...] = ()   # (pane id, command), PANE_TABLE_SH


_PANE_ID = re.compile(r"%[0-9]+")


def parse_pane_status(text: str) -> PaneStatus:
    """Accept legacy command-only probes, the extended command/mode pair,
    and the pane table that follows it (``<pane id> <command>`` per field).

    A field that does not start with a pane id is not a pane: it is dropped
    rather than guessed at, so a garbled table identifies nothing."""
    command, sep, rest = text.partition("\t")
    mode, _, table = rest.partition("\t")
    mode = mode.strip() if sep else TERMINAL
    if mode not in {TERMINAL, CODEX_REMOTE_CONTROL}:
        mode = "unknown"
    panes = []
    for cell in table.split("\t"):
        pane_id, _, pane_command = cell.strip().partition(" ")
        if _PANE_ID.fullmatch(pane_id):
            panes.append((pane_id, pane_command.strip()))
    return PaneStatus(command.strip() or None, mode, tuple(panes))


def parse_login_session_status(text: str) -> Tuple[List[str], Dict[str, PaneStatus]]:
    """Parse live tmux metadata, including services with no launcher record."""
    rows = [line.partition("\t") for line in text.splitlines()]
    names = parse_tmux_sessions("\n".join(name for name, _, _ in rows))
    wanted = set(names)
    statuses = {}
    for name, _, value in rows:
        key = name.strip().rstrip(":")
        if key in wanted:
            statuses[key] = parse_pane_status(value)
    return names, statuses


def parse_login_sessions(text: str) -> Tuple[List[str], Dict[str, str]]:
    """Split ``LOGIN_SESSION_PANES_SH`` output into (names, panes).

    Each line is ``<session name>\t<pane command>``; the pane half is empty
    when the probe found nothing, which stays absent from the mapping so an
    unanswered probe reads as unknown rather than as a dead agent -- the
    same rule the job-entry probe follows.

    Filtering is delegated to :func:`parse_tmux_sessions` so the
    ``sucoder-`` prefix rule is not restated here.
    """
    names, statuses = parse_login_session_status(text)
    panes = {key: status.command for key, status in statuses.items() if status.command}
    return names, panes


@dataclass(frozen=True)
class JobRow:
    """One Slurm job that SuCoder launched."""

    job_id: int
    name: str                      # sucoder-<token>
    partition: str
    account: str
    qos: str
    state: str
    time_left: str
    node: str

    @property
    def token(self) -> str:
        """The sanitized mirror token embedded in the job name."""
        return self.name[len(JOB_NAME_PREFIX):]


@dataclass
class SessionEntry:
    """A job as reported, joined to whatever local state knows about it."""

    job: JobRow
    mirror: Optional[str] = None       # configured mirror name, if known
    target: Optional[str] = None       # configured target name, if known
    session_keys: Sequence[str] = ()   # <mirror>--<target> records naming it
    pane: Optional[str] = None         # command running in the tmux pane
    wip: Optional[str] = None          # age of the last WIP snapshot
    agent_mode: str = TERMINAL
    panes: Tuple[Tuple[str, str], ...] = ()   # (pane id, command) per pane, as probed

    @property
    def orphaned(self) -> bool:
        """No session record names this job, so no command can reach it."""
        return not self.session_keys

    @property
    def agent_exited(self) -> bool:
        """The job is alive but its pane is a shell: nobody is home.

        Unknown (``pane is None``) is deliberately not this: a failed probe
        must not be reported as a dead agent.
        """
        return self.pane is not None and self.pane in _SHELLS


_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "fish", "-bash", "login"})


@dataclass
class StaleRecord:
    """A session file pointing at a job the scheduler no longer has.

    *mirror* and *target* are the halves of ``key``, and *clearable* says
    whether ``release`` can actually reach this record: it resolves the
    mirror through ``config.mirrors`` and the target through ``-T``, so a
    record naming a mirror that is no longer configured cannot be cleared
    by any invocation.  Saying so beats printing advice that exits 1.
    """

    key: str
    job_id: int
    mirror: str = ""
    target: str = ""
    clearable: bool = False

    @property
    def release_command(self) -> str:
        """The exact invocation that clears this record, if one exists."""
        if not self.clearable:
            return ""
        if self.target:
            return f"sucoder -T {self.target} release {self.mirror}"
        return f"sucoder release {self.mirror}"


@dataclass
class TargetGroup:
    name: str
    signature: str                 # "partition / account / qos", for the header
    entries: List[SessionEntry] = field(default_factory=list)


@dataclass
class Report:
    groups: List[TargetGroup] = field(default_factory=list)
    schedulerless: List[str] = field(default_factory=list)
    stale: List[StaleRecord] = field(default_factory=list)
    unmatched: List[SessionEntry] = field(default_factory=list)
    logins: List[LoginSession] = field(default_factory=list)
    login_probed: bool = False
    errors: List[str] = field(default_factory=list)
    # Clusters whose scheduler could not be asked (connection, auth or
    # squeue failure): their sessions are unknown, never absent (issue 52).
    uninspected: List[str] = field(default_factory=list)
    # Login targets not swept because their shared gateway route was unverified.
    unverified_login_targets: Dict[str, str] = field(default_factory=dict)


def cluster_key(remote) -> Optional[str]:
    """What distinguishes one cluster from another, for grouping.

    The gateway: targets sharing it share a ``$HOME`` and a scheduler, so
    one ``squeue --me`` covers them all.  A direct-SSH target has no
    gateway and no scheduler, and returns ``None``.
    """
    if getattr(remote, "slurm", None) is None:
        return None
    return getattr(remote, "gateway", None) or getattr(remote, "host", None)


def group_targets_by_cluster(targets: Mapping[str, object]) -> Tuple[Dict[str, List[str]], List[str]]:
    """Split configured targets into ``{cluster: [target, ...]}`` and the rest.

    The second element is the targets with no scheduler to query; they are
    listed so their absence from the report is explicit rather than silent.
    """
    clusters: Dict[str, List[str]] = {}
    schedulerless: List[str] = []
    for name in sorted(targets):
        key = cluster_key(targets[name])
        if key is None:
            schedulerless.append(name)
        else:
            clusters.setdefault(key, []).append(name)
    return clusters, schedulerless


def login_hosts_for(target_name: str, remote, recorded_nodes: Mapping[str, str]) -> List[str]:
    """Hosts to ask for tmux sessions belonging to *target_name*.

    A gateway round-robins across several login nodes, and at this site the
    node you land on depends on the account class -- condo and FCA accounts
    reach different ones -- so reconnecting to the gateway can never see
    every node, and a hardcoded list would rot.  Take the nodes the session
    records actually pin (``RemoteSession.login_nodes_for_target``) and add
    the gateway itself, which resolves to whichever node this account gets.
    A direct-SSH target has no gateway and is simply its own host.

    De-duplicated, order stable, so a listing costs one connection per
    distinct host rather than one per record.
    """
    hosts: List[str] = []
    for node in recorded_nodes.values():
        if node and node not in hosts:
            hosts.append(node)
    own = getattr(remote, "gateway", None) or getattr(remote, "host", None)
    if own and own not in hosts:
        hosts.append(own)
    return hosts


def target_signature(remote) -> str:
    """``partition / account / qos``, omitting the parts a target leaves unset."""
    slurm = getattr(remote, "slurm", None)
    if slurm is None:
        return "no scheduler"
    parts = [getattr(slurm, attr, None) for attr in ("partition", "account", "qos")]
    shown = [p for p in parts if p]
    return " / ".join(shown) if shown else "(scheduler defaults)"


def parse_squeue(text: str) -> Tuple[List[JobRow], List[str]]:
    """Parse ``squeue --noheader -o SQUEUE_FORMAT`` output.

    Returns SuCoder's jobs and the lines that could not be parsed.  A
    malformed line is reported rather than dropped: this listing exists to
    find things the local state has lost, so silently discarding a row
    would defeat it.
    """
    jobs: List[JobRow] = []
    bad: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split("|")
        if len(fields) != 8:
            bad.append(line)
            continue
        job_id, name, partition, account, qos, state, time_left, node = (
            f.strip() for f in fields
        )
        if not name.startswith(JOB_NAME_PREFIX):
            continue          # someone else's job in the same account
        # ``isdigit`` rather than a bare ``int()``: Python accepts
        # underscores as digit separators, so ``int("39025067_3")`` is
        # 390250673 -- a Slurm array element would silently become a
        # plausible-looking job id that belongs to nobody.
        if not job_id.isdigit():
            bad.append(line)
            continue
        numeric = int(job_id)
        jobs.append(JobRow(
            job_id=numeric, name=name, partition=partition, account=account,
            qos=qos, state=state, time_left=time_left, node=node,
        ))
    return jobs, bad


def match_target(job: JobRow, targets: Mapping[str, object], candidates: Sequence[str]) -> Optional[str]:
    """Which configured target launched *job*, by partition/account/qos.

    Slurm records no target name, so the submission parameters are the
    signature.  The most specific match wins: a target that pins
    partition, account and qos beats one that pins only a partition, and a
    target that pins *nothing* (every field left to the cluster default)
    matches nothing at all rather than claiming every job on the cluster.

    Returns ``None`` when nothing matches, and when two targets are equally
    specific -- guessing between them would file a job under a heading that
    is simply wrong, and a job shown with no target is more useful than a
    job shown under the wrong one.
    """
    best: List[Tuple[int, str]] = []
    for name in candidates:
        slurm = getattr(targets[name], "slurm", None)
        if slurm is None:
            continue
        score = 0
        for attr, value in (
            ("partition", job.partition), ("account", job.account), ("qos", job.qos),
        ):
            configured = getattr(slurm, attr, None)
            if not configured:
                continue
            if configured != value:
                break
            score += 1
        else:
            if score:
                best.append((score, name))
    if not best:
        return None
    top = max(score for score, _ in best)
    winners = [name for score, name in best if score == top]
    return winners[0] if len(winners) == 1 else None


def token_to_mirror(token: str, mirror_tokens: Mapping[str, str]) -> Optional[str]:
    """Reverse ``sanitize_session_token`` via the configured mirrors.

    *mirror_tokens* maps mirror name -> token.  Sanitizing is lossy, so this
    is a lookup rather than an inversion; an ephemeral mirror (named from a
    git root directory and never in the config) simply will not be found,
    and the caller shows the token itself.
    """
    for mirror, tok in mirror_tokens.items():
        if tok == token:
            return mirror
    return None


def build_report(
    *,
    jobs_by_cluster: Mapping[str, Sequence[JobRow]],
    clusters: Mapping[str, Sequence[str]],
    targets: Mapping[str, object],
    mirror_tokens: Mapping[str, str],
    holders: Mapping[int, Sequence[str]],
    recorded: Mapping[str, int],
    schedulerless: Sequence[str] = (),
    errors: Sequence[str] = (),
    uninspected: Sequence[str] = (),
    unverified_login_targets: Optional[Mapping[str, str]] = None,
) -> Report:
    """Join scheduler truth to local state.

    *holders* maps job id -> the ``<mirror>--<target>`` session keys naming
    it (``RemoteSession.holders_of_job``); an empty list is what makes a job
    an orphan.  *recorded* is the reverse -- every session key and the job it
    claims -- which yields the stale records: files pointing at jobs the
    scheduler no longer has.  Both directions matter, and neither alone is
    enough.
    """
    report = Report(schedulerless=list(schedulerless), errors=list(errors), uninspected=list(uninspected),
                    unverified_login_targets=dict(unverified_login_targets or {}))
    live: set = set()
    by_target: Dict[str, List[SessionEntry]] = {}

    for cluster, names in clusters.items():
        for job in jobs_by_cluster.get(cluster, ()):
            live.add(job.job_id)
            target = match_target(job, targets, names)
            entry = SessionEntry(
                job=job,
                mirror=token_to_mirror(job.token, mirror_tokens),
                target=target,
                session_keys=list(holders.get(job.job_id, ())),
            )
            if target is None:
                report.unmatched.append(entry)
            else:
                by_target.setdefault(target, []).append(entry)

    for name in sorted(by_target):
        report.groups.append(TargetGroup(
            name=name,
            signature=target_signature(targets[name]),
            entries=sorted(by_target[name], key=lambda e: e.job.job_id),
        ))

    # A record on a cluster whose scheduler was not asked is unverified,
    # not stale: calling it "gone" (and suggesting ``release``) is the
    # issue 52 mistake of reading "could not look" as "absent".
    unseen_targets = {name for cluster in uninspected for name in clusters.get(cluster, ())}
    unseen_targets.update(report.unverified_login_targets)
    for key, job_id in sorted(recorded.items()):
        if job_id not in live:
            # ``<mirror>--<target>``, or a bare ``<mirror>`` from an older
            # launch that wrote no target suffix.  ``rsplit`` so a mirror
            # whose own name contains ``--`` still splits at the target.
            mirror, sep, target = key.rpartition("--")
            if not sep:
                mirror, target = key, ""
            if target in unseen_targets or (uninspected and target not in targets):
                continue
            report.stale.append(StaleRecord(
                key=key, job_id=job_id, mirror=mirror, target=target,
                # ``release`` looks the mirror up in ``config.mirrors``;
                # *mirror_tokens* is keyed by exactly that mapping.
                clearable=mirror in mirror_tokens,
            ))

    return report


def _entry_row(entry: SessionEntry) -> Tuple[str, ...]:
    job = entry.job
    flags = []
    if entry.orphaned:
        flags.append("no session record")
    if entry.agent_exited:
        flags.append("service exited" if entry.agent_mode == CODEX_REMOTE_CONTROL else "agent exited")
    return (
        entry.mirror or job.token,
        str(job.job_id),
        job.state,
        job.time_left or "-",
        job.node or "-",
        pane_description(entry.pane, entry.agent_mode),
        entry.wip or "-",
        ("! " + ", ".join(flags)) if flags else "",
    )


def pane_description(pane: Optional[str], agent_mode: str) -> str:
    """Show service identity without claiming that it or any chat is alive."""
    if agent_mode == CODEX_REMOTE_CONTROL:
        return f"{pane or '-'} (remote-control service)"
    if agent_mode == "unknown":
        return f"{pane or '-'} (mode unknown)"
    return pane or "-"


def render_report(report: Report, *, probed: bool = True) -> str:
    """One block per target, then the things that fit under no target."""
    rows: List[Tuple[str, ...]] = []
    for group in report.groups:
        rows.extend(_entry_row(e) for e in group.entries)
    rows.extend(_entry_row(e) for e in report.unmatched)
    widths = [0] * 7
    for row in rows:
        for i in range(7):
            widths[i] = max(widths[i], len(row[i]))

    def line(row: Tuple[str, ...]) -> str:
        cells = [row[i].ljust(widths[i]) for i in range(7)]
        return ("  " + "  ".join(cells) + ("  " + row[7] if row[7] else "")).rstrip()

    out: List[str] = []
    for group in report.groups:
        out.append(f"{group.name}   {group.signature}")
        for entry in group.entries:
            out.append(line(_entry_row(entry)))
        out.append("")

    if report.unmatched:
        out.append("jobs matching no configured target")
        for entry in report.unmatched:
            out.append(line(_entry_row(entry)))
        out.append("")

    for name in report.schedulerless:
        sessions = [s for s in report.logins if s.target == name]
        if sessions:
            out.append(f"{name}   no scheduler (login-node sessions)")
            width = max(len(s.name) for s in sessions)
            for sess in sessions:
                exited = "service exited" if sess.agent_mode == CODEX_REMOTE_CONTROL else "agent exited"
                flag = f"  ! {exited}" if sess.agent_exited else ""
                out.append(
                    f"  {sess.name.ljust(width)}  {sess.host}  "
                    f"{pane_description(sess.pane, sess.agent_mode)}{flag}"
                )
        elif report.login_probed and name not in report.unverified_login_targets:
            out.append(f"{name}   no scheduler; no login-node sessions")
        else:
            out.append(f"{name}   no scheduler (login-node sessions not inspected)")
    if report.schedulerless:
        out.append("")
        if any(s.agent_exited for s in report.logins):
            out.append(
                "  A login-node session has no walltime: nothing reaps it when the\n"
                "  agent exits, unlike a job, whose allocation ends at its --time."
            )
            out.append("")

    if not report.groups and not report.unmatched:
        out.append("No SuCoder jobs found on inspected schedulers." if report.uninspected else "No SuCoder jobs found.")
        out.append("")

    if report.stale:
        out.append("stale session records (the job is gone; the record is not):")
        width = max(len(r.key) for r in report.stale)
        for record in report.stale:
            hint = record.release_command or "mirror not configured; edit the record by hand"
            out.append(f"  {record.key.ljust(width)}  -> {record.job_id}   {hint}")
        out.append("")
        if any(not r.clearable for r in report.stale):
            out.append(
                "  (`release` resolves the mirror through config.mirrors and the "
                "target through -T,\n   so a record whose mirror is no longer "
                "configured cannot be cleared by it.)"
            )
            out.append("")

    if not probed:
        out.append(
            "(--fast: the pane column is not probed, so 'agent exited' is not reported)"
        )
        out.append("")

    for message in report.errors:
        out.append(f"! {message}")

    return "\n".join(out).rstrip("\n") + "\n"
