"""One capture of the clusters, behind both sessions views (issue 172).

``sessions --json`` (:func:`sucoder.observations.list_sessions`) and the
attention collector's cluster half (``cli._collect_attention``: the
listing, the watcher's cache and ``--json``) take their scheduler facts
from :func:`take`.  Per query it makes one round trip whose script runs
``squeue`` and then, behind unit-separator markers, reports the remote
account, the Slurm cluster name and controller hosts and the clock, and for
attention the hook records.  Each caller passes its own runner, so the
observation service keeps its bounded BatchMode transport and attention
keeps its warm mux (watcher) or interactive tunnel (listing).

Identity (docs/agent-interface-contract.org, "Identity and record
reconciliation"; ledger session-inventory, section 5):

- Targets whose ``ssh -G`` resolution is identical share one query.  That
  shares a round trip, never a source.
- A query whose remote reports its user and Slurm cluster (name, and
  ``SlurmctldHost`` list when present) belongs to the scheduler source they
  name, so aliases shown to be equivalent merge, and the same job number
  under two clusters stays two allocations.
- Without that report ``sessions --json`` lists exactly what it did before
  the inventory (I-v1).  The inventory groups unverified answers by gateway,
  as attention always did, so live sessions keep their rows; it never claims
  complete coverage for aliases it cannot tell apart.  Stale hooks become
  history whatever the identity, judged on the answers captured for the
  record's gateway (:func:`attention_rows`).

Everything after the runner is pure.
"""
from __future__ import annotations

import json
import re
import shlex
import sys
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .attention import LIST_RECORDS_SH, Status, attention_key, parse_listing, split_key, synthesize_idle_waits
from .mirror import _sanitize_session_token
from .observations import account_for, endpoint_for, source_id
from .sessions_report import SQUEUE_FORMAT, JobRow, cluster_key, match_target, parse_squeue

# The capture's own format: the shared one plus elapsed time.  SQUEUE_FORMAT
# and parse_squeue stay as text ``sessions`` uses them (ledger section 4).
CAPTURE_SQUEUE_FORMAT = SQUEUE_FORMAT + "|%M"
# Seconds scontrol may take: a slow controller costs the identity, never the
# round trip (an exit 124 would also send a listing to re-authenticate).
IDENTITY_TIMEOUT = 5
# Seconds a record may predate a job's computed start and still count as
# that job's, for liveness and idle promotion only: the start is the login
# node's clock minus elapsed, the record the compute node's.  Inferred
# binding stays strict ("at or after that job's start", charter).
SKEW_TOLERANCE = 10

_RC_MARKER = "\x1fsucoder-squeue-rc "
_IDENTITY_MARKER = "\x1fsucoder-identity\t"
_RECORDS_MARKER = "\x1fsucoder-records\n"
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9._:()\[\]-]{1,128}$")   # one SlurmctldHost value, e.g. ctl1(10.0.0.1)
_STATE_RE = re.compile(r"^[A-Z_]{1,32}$")
_NODE_RE = re.compile(r"^[A-Za-z0-9._,\[\]-]{0,256}$")
_ELAPSED_RE = re.compile(r"^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)$")

# Row kinds, binding grades and classifications, named as Coordinator's
# checker names them (coordinator_inventory_check.py).
SLURM, LOCAL, LOGIN_NODE, UNMATCHED_HOOK, HISTORY = "slurm", "local", "login_node", "unmatched_hook", "history"
VERIFIED, INFERRED, UNMATCHED = "verified", "inferred", "unmatched"
# How a scheduler source is known: its remote reported it, one configured
# account or alias stands for it, or several aliases share it unproven.
IDENTITY_VERIFIED, IDENTITY_UNVERIFIED, IDENTITY_AMBIGUOUS = "verified", "unverified", "ambiguous"
# Observation coverage states -> the inventory's three.  A scheduler that did
# not answer is unknown, never empty.
COVERAGE = {"complete": "complete", "partial": "partial", "unavailable": "unknown",
            "timeout": "unknown", "skipped": "unknown"}
_ANSWERED = ("complete", "partial")


def capture_script(records: bool = False, identity_timeout: Optional[int] = None) -> str:
    """``squeue`` first, then the remote identity and, with *records*, the
    hook records, in one round trip.

    It always exits 0 and carries squeue's own status behind a marker, so
    the records still arrive when squeue fails.  ``scontrol`` is bounded by
    ``timeout`` where it exists, *identity_timeout* seconds (default
    :data:`IDENTITY_TIMEOUT`), so a hung controller costs only the identity;
    0 skips it (identity unavailable), for a budget too small to wait.  The
    controllers are the ``SlurmctldHost`` list, or ``ControlMachine`` before
    Slurm 18.08.  The clock is read right after squeue, which keeps a job
    start computed from it no earlier than the true one, so the start check
    errs toward leaving a record unmatched (up to the clock skew between
    login and compute nodes).  It is read before ``scontrol``, so a slow
    controller does not shift every computed start later.
    """
    seconds = IDENTITY_TIMEOUT if identity_timeout is None else int(identity_timeout)
    probe = ("if command -v timeout >/dev/null 2>&1; then "
             f"c=$(timeout {seconds} scontrol show config 2>/dev/null); "
             "else c=$(scontrol show config 2>/dev/null); fi; ") if seconds > 0 else "c=; "
    script = (
        "squeue --me --noheader -o " + shlex.quote(CAPTURE_SQUEUE_FORMAT) + "; "
        "printf '\\n\\037sucoder-squeue-rc %s\\n' \"$?\"; "
        "t=$(date +%s); "
        + probe +
        "h=$(printf '%s\\n' \"$c\" | sed -n 's/^SlurmctldHost[^=]*= *//p' | tr '\\n' ' '); "
        "[ -n \"$h\" ] || h=$(printf '%s\\n' \"$c\" | sed -n 's/^ControlMachine *= *//p' | tr '\\n' ' '); "
        "printf '\\037sucoder-identity\\t%s\\t%s\\t%s\\t%s\\n' \"$(id -un 2>/dev/null)\" "
        "\"$(printf '%s\\n' \"$c\" | sed -n 's/^ClusterName *= *//p')\" \"$h\" \"$t\"; "
    )
    if records:
        script += "printf '\\037sucoder-records\\n'; ( " + LIST_RECORDS_SH + " ); "
    return script + "exit 0"


@dataclass
class Reply:
    """One query's answer.  ``None`` parts never answered (unknown, not empty)."""

    squeue: Optional[str]
    rc: Optional[int]
    user: Optional[str] = None
    cluster: Optional[str] = None
    controllers: Tuple[str, ...] = ()
    clock: Optional[int] = None
    records: Optional[str] = None

    @property
    def identity(self) -> Optional[Tuple[str, str, Tuple[str, ...]]]:
        return (self.user, self.cluster, self.controllers) if self.user and self.cluster else None


def split_reply(text: str, *, legacy: bool = False) -> Reply:
    """Split :func:`capture_script` output.

    With *legacy*, text without markers is squeue's output alone (a transport
    whose exit status already vouched for it, as the v1 fixtures answer):
    identity unavailable.  Otherwise it means squeue never answered.  A
    missing or garbled identity line is likewise identity unavailable.
    """
    head, sep, rest = text.partition(_RC_MARKER)
    if not sep:
        return Reply(text, 0) if legacy else Reply(None, None)
    rc_text, _, rest = rest.partition("\n")
    reply = Reply(head, int(rc_text) if rc_text.strip().isdigit() else None)
    identity, sep, records = rest.partition(_RECORDS_MARKER)
    if sep:
        reply.records = records
    if identity.startswith(_IDENTITY_MARKER):
        fields = identity[len(_IDENTITY_MARKER):].split("\n", 1)[0].split("\t")
        if len(fields) == 4:
            user, cluster, hosts, clock = (f.strip() for f in fields)
            controllers = tuple(hosts.split())
            if (_NAME_RE.match(user) and _NAME_RE.match(cluster) and len(controllers) <= 16
                    and all(_HOST_RE.match(h) for h in controllers)):
                reply.user, reply.cluster, reply.controllers = user, cluster, controllers
            if clock.isascii() and clock.isdigit():
                reply.clock = int(clock)
    return reply


def parse_elapsed(text: str) -> Optional[int]:
    """Seconds from squeue's ``%M``: ``[D-]H:MM:SS`` or ``M:SS``; else None."""
    match = _ELAPSED_RE.match(text.strip())
    if not match:
        return None  # INVALID, UNLIMITED, NOT_SET
    days, hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    if seconds > 59 or (days and match.group(2) is None) or ((hours or days) and minutes > 59):
        return None
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def parse_capture_squeue(text: str) -> Tuple[List[Tuple[JobRow, Optional[int]]], List[str]]:
    """``[(job, elapsed seconds)]`` and bad lines.  The ninth field is split
    off before parse_squeue, so eight-field rows still parse (elapsed None).
    A state or node that is not a plain Slurm token is a bad line, so no
    unparsed scheduler text reaches the inventory (contract, "Response rules")."""
    rows: List[Tuple[JobRow, Optional[int]]] = []
    bad: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split("|")
        elapsed = parse_elapsed(fields[8]) if len(fields) == 9 else None
        jobs, broken = parse_squeue("|".join(fields[:8]) if len(fields) == 9 else line)
        bad.extend(line for _ in broken)
        for job in jobs:
            if _STATE_RE.match(job.state) and _NODE_RE.match(job.node):
                rows.append((job, elapsed))
            else:
                bad.append(line)
    return rows, bad


class QueryFailed(Exception):
    """A query the runner could not complete: *state* is ``timeout`` or
    ``unavailable``, *code* an observation error code, *detail* for people."""

    def __init__(self, state: str, code: str, detail: str):
        super().__init__(detail)
        self.state, self.code, self.detail = state, code, detail


@dataclass(eq=False)
class Query:
    """One round trip, shared by *targets*."""

    label: str
    remote: Any
    targets: List[str]
    legacy: Dict[str, str]            # target -> its source id when identity is unavailable
    reply: Optional[Reply] = None
    failure: Optional[QueryFailed] = None
    rows: List[Tuple[JobRow, Optional[int]]] = field(default_factory=list)
    bad: List[str] = field(default_factory=list)

    @property
    def state(self) -> str:
        if self.failure is not None:
            return self.failure.state
        if self.reply is None or self.reply.squeue is None or self.reply.rc != 0:
            return "unavailable"
        return "partial" if self.bad else "complete"

    @property
    def reason(self) -> Optional[str]:
        if self.failure is not None:
            return self.failure.code
        return None if self.state == "complete" else "PROBE_FAILED"


@dataclass(eq=False)
class Source:
    """A scheduler source: verified by its remote's report, or, when that is
    unavailable, the unverified answers from one gateway, which attention
    shows as it always did (one row per job, matched among the gateway's
    targets).  *members* are the pre-inventory sources an unverified one
    covers, ``(source id, targets)``, as ``sessions --json`` lists them.
    *uncertain*: its jobs may be another source's too, so it never claims
    complete coverage."""

    source_id: str
    targets: List[str]
    account: Optional[str]            # discovery account: the observed user when verified
    queries: List[Query]
    cluster: Optional[str] = None
    members: List[Tuple[str, List[str]]] = field(default_factory=list)
    uncertain: bool = False
    label: str = ""                   # where a job no single target claims is filed

    @property
    def verified(self) -> bool:
        return self.cluster is not None

    @property
    def identity(self) -> str:
        if self.verified:
            return IDENTITY_VERIFIED
        return IDENTITY_AMBIGUOUS if len(self.members) > 1 else IDENTITY_UNVERIFIED

    @property
    def ambiguous(self) -> bool:
        return self.identity == IDENTITY_AMBIGUOUS

    @property
    def answering(self) -> Query:
        return next((q for q in self.queries if q.state in _ANSWERED), self.queries[0])

    @property
    def answered_state(self) -> str:
        """The worst answer of its queries: one failed query of a merged
        source leaves it partial, so absence is never claimed from the rest."""
        states = [q.state for q in self.queries]
        if all(s == "complete" for s in states):
            return "complete"
        if any(s in _ANSWERED for s in states):
            return "partial"
        return "timeout" if "timeout" in states else "unavailable"

    @property
    def state(self) -> str:
        state = self.answered_state
        return "partial" if state == "complete" and self.uncertain else state

    @property
    def reason(self) -> Optional[str]:
        failing = next((q for q in self.queries if q.state != "complete"), None)
        if failing is not None:
            return failing.reason or "PROBE_FAILED"
        return "IDENTITY_AMBIGUOUS" if self.uncertain else None


@dataclass(eq=False)
class Allocation:
    source: Source
    job: JobRow
    elapsed: Optional[int]
    start: Optional[int]              # remote clock minus elapsed, the hook's epoch; None when pending
    winner: Optional[str]
    targets: List[str]
    mirrors: List[str]
    query: Query
    pane: str = "not_probed"          # observations.pane_class, when a caller probed
    label: str = ""                   # filing label when no single target claims it

    @property
    def job_id(self) -> str:
        return str(self.job.job_id)


@dataclass(eq=False)
class Capture:
    capture_id: str
    collected_at: float
    authority: str
    queries: List[Query]
    sources: List[Source]
    allocations: List[Allocation]
    records: List[Tuple[Query, Status]]
    targets: Mapping[str, Any] = field(default_factory=dict)
    unresolved: set = field(default_factory=set)   # id() of records whose key names no single target


def new_capture_id() -> str:
    return str(uuid.uuid4())


def plan(targets: Mapping[str, Any], authority: str,
         resolve: Optional[Callable[[str, Any], Optional[str]]] = None,
         selected: Optional[Iterable[str]] = None) -> List[Query]:
    """Query groups for the scheduler targets, in configuration order.

    Targets sharing a source id share a query, as before; so do targets on
    one gateway whose ``resolve`` (``ssh -G``, computed locally) answers
    identically.  A resolution that fails or raises keeps its target out of
    that merge.  ``ssh -G`` prints the alias as ``host``, so only targets
    naming the same gateway can resolve alike: other pairs are not asked.
    With *selected*, only groups holding a selected target are returned.
    """
    names = [n for n in targets if getattr(targets[n], "slurm", None) is not None]
    legacy = {n: source_id(authority, endpoint_for(targets[n], n), account_for(targets[n]), n, "scheduler")
              for n in names}
    parent = {n: n for n in names}

    def find(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def union(a: str, b: str) -> None:
        parent[find(b)] = find(a)

    wanted = None if selected is None else set(selected)
    first: Dict[str, str] = {}
    gateways: Dict[Any, List[str]] = {}
    for n in names:
        union(first.setdefault(legacy[n], n), n)
        gateways.setdefault(cluster_key(targets[n]), []).append(n)
    for members in gateways.values():
        if (resolve is None or len({legacy[n] for n in members}) < 2
                or (wanted is not None and not wanted.intersection(members))):
            continue
        seen: Dict[str, str] = {}
        for n in members:
            try:
                resolution = resolve(n, targets[n])
            except Exception:  # noqa: BLE001 -- unresolved stays apart
                resolution = None
            if resolution:
                union(seen.setdefault(resolution, n), n)
    groups: Dict[str, List[str]] = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    labels = [cluster_key(targets[g[0]]) or g[0] for g in groups.values()]
    queries = []
    for members, label in zip(groups.values(), labels):
        if wanted is not None and not wanted.intersection(members):
            continue
        if labels.count(label) > 1:
            label = f"{label} ({members[0]})"
        queries.append(Query(label, targets[members[0]], members, {n: legacy[n] for n in members}))
    return queries


def take(queries: Sequence[Query], run: Callable[[Query], str], *, targets: Mapping[str, Any],
         mirrors: Iterable[str], authority: str, legacy_text: bool = False,
         now: Optional[float] = None, capture_id: Optional[str] = None) -> Capture:
    """Run each query through *run* (stdout, or :class:`QueryFailed`) and
    resolve sources, allocations and hook records from the answers."""
    for query in queries:
        try:
            text = run(query)
        except QueryFailed as exc:
            query.failure = exc
            continue
        query.reply = split_reply(text, legacy=legacy_text)
        if query.state != "unavailable":
            query.rows, query.bad = parse_capture_squeue(query.reply.squeue or "")
    sources: List[Source] = []
    verified: Dict[Tuple[str, str, Tuple[str, ...]], Source] = {}
    gateways: Dict[Any, Source] = {}
    scheduled = [n for n in targets if getattr(targets[n], "slurm", None) is not None]
    for query in queries:
        identity = query.reply.identity if query.reply else None
        if identity:
            source = verified.get(identity)
            if source is None:
                user, cluster, controllers = identity
                # A dict endpoint cannot equal a configured [gateway, alias]
                # one.  Controllers keep two clusters of one name apart.
                endpoint: Dict[str, Any] = {"slurm_cluster": cluster}
                if controllers:
                    endpoint["slurmctld_hosts"] = list(controllers)
                sid = source_id(authority, endpoint, user, None, "scheduler")
                source = verified[identity] = Source(sid, [], user, [], cluster,
                                                     label=str(cluster_key(query.remote) or query.targets[0]))
                sources.append(source)
            source.queries.append(query)
            source.targets.extend(t for t in query.targets if t not in source.targets)
            continue
        # Unverified answers are grouped by gateway, as attention always
        # grouped them, so live sessions keep their rows and keys.
        gateway = cluster_key(query.remote) or query.targets[0]
        source = gateways.get(gateway)
        if source is None:
            source = gateways[gateway] = Source("", [], None, [], label=str(gateway))
            sources.append(source)
        source.queries.append(query)
        source.targets.extend(query.targets)
        source.members.extend((sid, [t for t in query.targets if query.legacy[t] == sid])
                              for sid in dict.fromkeys(query.legacy.values()))
    for source in gateways.values():
        accounts = {account_for(targets[t]) for t in source.targets}
        source.account = accounts.pop() if len(accounts) == 1 else None
        if len(source.members) == 1:
            source.source_id = source.members[0][0]
        else:
            source.source_id = source_id(authority, {"aliases": sorted(m for m, _ in source.members)},
                                         None, None, "scheduler")
        # Several pre-inventory sources, or an unknown account with other
        # scheduler targets configured: its jobs may be theirs too (R2).
        source.uncertain = (len(source.members) > 1 or
                            (source.account is None and any(t not in source.targets for t in scheduled)))
    # Targets no verified source holds may still belong to one: a job they
    # fit is not uniquely a verified source's target's (contract :103-104).
    held = {t for source in verified.values() for t in source.targets}
    elsewhere = [t for t in scheduled if t not in held]
    tokens = {name: _sanitize_session_token(name) for name in mirrors}
    allocations: List[Allocation] = []
    for source in sources:
        seen = set()
        if source.verified:
            candidates = list(source.targets)
        else:  # the gateway's scheduler targets, as attention matched them
            candidates = [t for t in scheduled if (cluster_key(targets[t]) or t) == source.label]
        for query in source.queries:
            clock = query.reply.clock if query.reply else None
            for job, elapsed in query.rows:
                if job.job_id in seen:
                    continue
                seen.add(job.job_id)
                winner = match_target(job, targets, candidates)
                choices = [winner] if winner else list(candidates)
                if source.verified:
                    fits = [t for t in elsewhere if fits_target(job, targets[t], pinned=True)]
                    if fits:
                        winner, choices = None, list(candidates) + fits
                allocations.append(Allocation(
                    source=source, job=job, elapsed=elapsed,
                    start=(clock - elapsed if clock is not None and elapsed is not None
                           and job.state != "PENDING" else None),
                    winner=winner, targets=choices,
                    mirrors=[m for m, t in tokens.items() if t == job.token], query=query, label=source.label,
                ))
    records: List[Tuple[Query, Status]] = []
    unresolved = set()
    for query in queries:
        if not (query.reply and query.reply.records is not None):
            continue
        for status in parse_listing(query.reply.records, source=query.label):
            resolved = resolve_key(status.key, mirrors, targets)
            if resolved is None:
                unresolved.add(id(status))
            else:
                status.mirror, status.target = resolved
            records.append((query, status))
    return Capture(capture_id or new_capture_id(), time.time() if now is None else now, authority,
                   list(queries), sources, allocations, records, targets, unresolved)


def fits_target(job: JobRow, remote: Any, *, pinned: bool = False) -> bool:
    """Every field the target pins (partition, account, qos) equals the job's.

    Unlike match_target this asks whether the job *could* be the target's,
    not which target claims it most specifically.  With *pinned*, a target
    that pins nothing fits nothing, as match_target treats it.
    """
    slurm = getattr(remote, "slurm", None)
    if slurm is None:
        return False
    pins = [(getattr(slurm, a, None), getattr(job, a)) for a in ("partition", "account", "qos")]
    pins = [(configured, value) for configured, value in pins if configured]
    return all(configured == value for configured, value in pins) and (bool(pins) or not pinned)


def _target_token(target: str) -> str:
    return attention_key("x", target)[3:]


def resolve_key(key: str, mirrors: Iterable[str], targets: Iterable[str]) -> Optional[Tuple[str, str]]:
    """``(mirror part, target name)`` of a record key, resolved against the
    configured names as read_records resolves session files, so a target
    named with ``--`` parses.  ``None`` when the key fits several; an
    unconfigured target falls back to the last ``--``, as before."""
    targets = list(targets)
    pairs = {t for m in mirrors for t in targets if attention_key(m, t) == key}
    if not pairs:
        pairs = {t for t in targets if key.endswith("--" + _target_token(t))
                 and len(key) > len(_target_token(t)) + 2}
    if len(pairs) > 1:
        return None
    if pairs:
        (target,) = pairs
        return key[: -(len(_target_token(target)) + 2)], target
    return split_key(key)


def query_errors(capture: Capture, *, records: bool = True) -> List[str]:
    """The attention listing's error lines, one or more per failed query."""
    errors = []
    for q in capture.queries:
        if q.failure is not None:
            errors.append(f"{q.label}: {q.failure.detail}")
            continue
        if q.reply.squeue is None:
            errors.append(f"{q.label}: running sessions not inspected (squeue did not answer)")
        elif q.reply.rc != 0:
            errors.append(f"{q.label}: running sessions not inspected (squeue exit {q.reply.rc})")
        errors.extend(f"{q.label}: could not parse squeue row: {line}" for line in q.bad)
        if records and q.reply.records is None:
            errors.append(f"{q.label}: records not read (the listing did not answer)")
    return errors


def _owner(capture: Capture, query: Query, status: Status) -> Optional[Source]:
    # Records come from the query's $HOME; a source of that query owns a
    # record of one of its own targets, and only such a record can be history.
    if id(status) in capture.unresolved:
        return None
    return next((s for s in capture.sources if query in s.queries and status.target in s.targets), None)


def split_records(capture: Capture) -> Tuple[List[Tuple[Query, Status]], List[Status]]:
    """``(cluster records, other records)`` from the capture's listings.

    A cluster record's target is one of the planned scheduler targets (or its
    key fits several targets): one per key, the newest, and of equal copies
    (one ``$HOME`` read twice) one a source owns.  Any other record (a
    login-node target sharing that ``$HOME``) is left to the caller's login
    path, as before the inventory.
    """
    scheduled = {t for q in capture.queries for t in q.targets}
    best: Dict[str, Tuple[Tuple[float, bool], Query, Status]] = {}
    others: List[Status] = []
    for query, status in capture.records:
        if id(status) not in capture.unresolved and status.target not in scheduled:
            others.append(status)
            continue
        rank = (status.at or 0.0, _owner(capture, query, status) is not None)
        if status.key not in best or rank > best[status.key][0]:
            best[status.key] = (rank, query, status)
    return [(q, s) for _, q, s in best.values()], others


@dataclass
class Listing:
    """One ``sessions --json`` scheduler source and its rows."""

    source: Source
    source_id: str
    targets: List[str]
    account: Optional[str]
    state: str
    reason: Optional[str]
    rows: List[Tuple[Allocation, Optional[str], List[str]]]   # (allocation, winner, candidate targets)
    remote: Any = None                # the connection its pane probes use


def sessions_listings(capture: Capture) -> List[Listing]:
    """The scheduler sources ``sessions --json`` lists, version 1.0.

    A verified source is one listing.  While the identity is unverified the
    listing is exactly what it was before the inventory (I-v1): each
    pre-inventory source with its own query's rows, matched among its own
    targets, so a shared query only saves a round trip.
    """
    listings: List[Listing] = []
    for source in capture.sources:
        allocations = {a.job.job_id: a for a in capture.allocations if a.source is source}
        if source.verified:
            listings.append(Listing(source, source.source_id, list(source.targets), source.account,
                                    source.answered_state, source.reason,
                                    [(a, a.winner, list(a.targets)) for a in allocations.values()],
                                    source.answering.remote))
            continue
        for query in source.queries:
            for sid in dict.fromkeys(query.legacy.values()):
                names = [t for t in query.targets if query.legacy[t] == sid]
                rows = []
                for job, _ in query.rows:
                    winner = match_target(job, capture.targets, names)
                    rows.append((allocations[job.job_id], winner, [winner] if winner else list(names)))
                listings.append(Listing(source, sid, names, account_for(capture.targets[names[0]]),
                                        query.state, query.reason, rows, query.remote))
    order = {name: i for i, name in enumerate(capture.targets)}
    return sorted(listings, key=lambda listing: min(order[t] for t in listing.targets))


def classify(binding: Optional[str], pane: str = "not_probed") -> Tuple[str, str]:
    """``(classification, pane_probe)`` of one running allocation.

    Tracked means a hook record is bound to it.  Otherwise only a completed
    probe decides: an agent found is untracked, a bare shell is agent_absent.
    A probe not run, failed or unrecognised (a service marker may be stale)
    proves neither, so it is probe_unknown (contract, "Pane classification").
    """
    probe = {"recognized_agent_command": "verified_present", "shell_command": "verified_absent",
             "not_probed": "not_probed"}.get(pane, "unknown")
    if binding in (VERIFIED, INFERRED):
        return "tracked", probe
    if probe == "verified_present":
        return "untracked", probe
    if probe == "verified_absent":
        return "agent_absent", probe
    return "probe_unknown", probe


def _job_number(text: Optional[str]) -> Optional[int]:
    # Numeric, so a hand-written leading zero still names the job.
    return int(text) if text and text.isascii() and text.isdigit() else None


def _mirror(allocation: Allocation) -> str:
    return allocation.mirrors[0] if allocation.mirrors else allocation.job.token


def _same_mirror(allocation: Allocation, status: Status) -> bool:
    # The record key's mirror part, as the hook's key was derived at launch.
    return any(split_key(attention_key(m, "x"))[0] == status.mirror
               for m in allocation.mirrors or [allocation.job.token])


def _keys(allocation: Allocation) -> set:
    return {attention_key(_mirror(allocation), t) for t in allocation.targets}


def _display_keys(allocation: Allocation) -> set:
    # Base's candidate keys (mark_untracked): its targets, or its label.
    return _keys(allocation) or {attention_key(_mirror(allocation), allocation.label)}


def _newest(statuses: Iterable[Status]) -> List[Status]:
    return sorted(statuses, key=lambda s: -(s.at or 0.0))


_HOSTLIST_RE = re.compile(r"^([^\[\],]*)\[([0-9,-]+)\]([^\[\],]*)$")


def _on_host(nodes: str, host: Optional[str]) -> bool:
    """Whether squeue's ``%N`` (a node, or a host list like ``n0[201-202].savio3``)
    includes *host*.  A list it cannot read cannot rule the host out."""
    if not nodes or not host:
        return False
    if nodes == host or host in nodes.split(","):
        return True
    if "[" not in nodes:
        return False
    match = _HOSTLIST_RE.match(nodes)
    if not match:
        return True
    prefix, ranges, suffix = match.groups()
    middle = host[len(prefix): len(host) - len(suffix)] if host.startswith(prefix) and host.endswith(suffix) else ""
    for part in ranges.split(","):
        low, _, high = part.partition("-")
        if middle.isdigit() and len(middle) == len(low) and int(low) <= int(middle) <= int(high or low):
            return True
    return False


def _live_for(capture: Capture, allocations: Iterable[Allocation], status: Status) -> List[Allocation]:
    """Jobs that could have written the record: non-pending, of its mirror,
    fitting its target (every field the target pins equals the job's) or
    running on its host, and started no later than the record, within
    :data:`SKEW_TOLERANCE` (or start unknown).  A job filed under a sibling,
    or launched under pins since edited, still counts; a pending or later
    job never does."""
    remote = capture.targets.get(status.target)
    return [a for a in allocations if a.job.state != "PENDING" and _same_mirror(a, status)
            and (remote is None or fits_target(a.job, remote) or _on_host(a.job.node, status.host))
            and (a.start is None or status.at is None or status.at >= a.start - SKEW_TOLERANCE)]


def _hook_row(status: Status, source: Optional[Source], kind: str) -> Status:
    number = _job_number(status.slurm_job_id)
    row = replace(status, row_kind=kind, scheduler=source.source_id if source else None,
                  job_id=str(number) if number is not None else None, classification=None,
                  hook_binding=UNMATCHED, pane_probe=None,
                  scheduler_identity=source.identity if source else None)
    if kind == HISTORY:
        # No job that could be its runs, under complete coverage: ended.
        row.state = "ended"
        row.message = (f"job {number} is no longer running" if number is not None
                       else "no running job for this session")
    # Otherwise unresolved: it keeps its recorded state, so a prompt still
    # waits and notifies (charter "Stale hooks", amended 2026-12-04).
    return row


def _filing_key(allocation: Allocation) -> str:
    if allocation.winner:
        target = allocation.winner
    elif len(allocation.targets) == 1:
        target = allocation.targets[0]
    else:  # no single target claims it: file it under its label, as before
        target = allocation.label
    return attention_key(_mirror(allocation), target)


def _allocation_row(allocation: Allocation, bound: Optional[Tuple[Status, str]]) -> Status:
    job = allocation.job
    mirror = _mirror(allocation)
    key = _filing_key(allocation)
    classification, probe = classify(bound[1] if bound else None, allocation.pane)
    fields = dict(row_kind=SLURM, scheduler=allocation.source.source_id, job_id=allocation.job_id,
                  classification=classification, hook_binding=bound[1] if bound else UNMATCHED,
                  pane_probe=probe, source=allocation.label,
                  scheduler_identity=allocation.source.identity)
    untracked = Status(key=key, mirror=mirror, target=split_key(key)[1], state="untracked",
                       host=job.node or None, message=f"no status hooks; job {job.job_id}, {job.time_left} left",
                       **fields)
    if not bound:
        return untracked
    if bound[0].state != "ended":
        return replace(bound[0], **fields)
    if not allocation.source.verified:
        return untracked      # as before: the ended record gives way to the job's own row
    # Classification tracked (a record is bound), display untracked: the
    # agent ended in a job that still runs (docs/attention.org).
    row = replace(bound[0], **fields)
    row.state = "untracked"
    row.message = f"agent session ended; job {job.job_id}, {job.time_left} left"
    return row


def _promoted(row: Status, now: float) -> Status:
    """``synthesize_idle_waits`` for one unmatched row (it skips them)."""
    kind = row.row_kind
    row = synthesize_idle_waits([replace(row, row_kind=None)], now)[0]
    row.row_kind = kind
    return row


def attention_rows(capture: Capture, records: Iterable[Tuple[Query, Status]],
                   now: Optional[float] = None) -> List[Status]:
    """The attention view's cluster rows: every RUNNING allocation once, and
    each hook record bound to one of them, unmatched, or history.

    - verified :: the record's job ID is a running allocation's of the same
      mirror, in the record's own source or, for a record whose own target's
      query failed, in the verified source of the query that read it.  In an
      unverified source the record's key must also be one of the job's.
    - inferred :: no job ID, exactly one running job of the record's
      mirror--target on the record's host (``hostname`` == ``%N``, checked
      on BRC 2026-12-04), and the record no older than that job's start.
    - unmatched :: otherwise, keeping its recorded state.

    An unbound record is history when the answers it is judged on are
    complete and no job that could have written it runs (:func:`_live_for`);
    a Codex idle record is promoted only for such a job and only on complete
    answers; otherwise it is unresolved and keeps its state.  A verified
    source judges on its own answers.  While the identity is unverified the
    record is judged on every answer captured for the gateway it was read
    from, and on live jobs in any captured answer, so a stale record is not
    actionable whatever the identity (charter "Stale hooks"); live and
    unresolved records display as before the inventory.

    ``shown`` follows the pre-inventory display (``mark_untracked``): a job
    is left out when a live record sits under its candidate keys, an ended
    record gives way to its job, one untracked row stands per key, and one
    per job on each gateway.  The rows stay for the inventory.
    """
    now = time.time() if now is None else now
    by_source: Dict[str, List[Allocation]] = {}
    for allocation in capture.allocations:
        by_source.setdefault(allocation.source.source_id, []).append(allocation)
    owned: Dict[str, List[Status]] = {}
    foreign: List[Tuple[Query, Status]] = []
    read_by: Dict[int, Query] = {}
    records = list(records)
    for query, status in records:
        read_by[id(status)] = query
        source = _owner(capture, query, status)
        if source is None:
            foreign.append((query, status))
        else:
            owned.setdefault(source.source_id, []).append(status)
    bound: Dict[int, Tuple[Status, str]] = {}
    grade: Dict[int, str] = {}

    def verify(status: Status, allocations: Iterable[Allocation], keyed: bool) -> None:
        number = _job_number(status.slurm_job_id)
        for a in allocations:
            if (a.job.job_id == number and a.job.state == "RUNNING" and id(a) not in bound
                    and _same_mirror(a, status) and (not keyed or status.key in _display_keys(a))):
                bound[id(a)], grade[id(status)] = (status, VERIFIED), VERIFIED
                return

    for source in capture.sources:
        for status in _newest(owned.get(source.source_id, [])):
            if status.slurm_job_id:
                verify(status, by_source.get(source.source_id, []), keyed=not source.verified)
    for query, status in sorted(foreign, key=lambda pair: -(pair[1].at or 0.0)):
        if status.slurm_job_id and id(status) not in capture.unresolved:
            for source in capture.sources:
                if source.verified and query in source.queries:
                    verify(status, by_source.get(source.source_id, []), keyed=False)
    hooks: List[Tuple[Status, Status]] = []          # (row, its record)
    allocation_rows: List[Tuple[Status, Allocation]] = []
    for source in capture.sources:
        allocations = by_source.get(source.source_id, [])
        running = [a for a in allocations if a.job.state == "RUNNING"]
        newest = _newest(owned.get(source.source_id, []))
        for status in newest:
            if status.slurm_job_id or id(status) in grade:
                continue
            here = [a for a in running if status.key in _keys(a) and a.job.node and a.job.node == status.host]
            if (len(here) == 1 and id(here[0]) not in bound and here[0].start is not None
                    and status.at is not None and status.at >= here[0].start):
                bound[id(here[0])], grade[id(status)] = (status, INFERRED), INFERRED
        for status in newest:
            if id(status) in grade:
                continue
            # "Complete" is the scheduler's answers, never the identity.  An
            # unverified record is judged on every answer from its $HOME's
            # gateway and on any captured job (operator, 2026-12-04).
            if source.verified:
                answered, pool = source.answered_state == "complete", allocations
            else:
                gateway = cluster_key(read_by[id(status)].remote)
                answered = all(q.state == "complete" for q in capture.queries if cluster_key(q.remote) == gateway)
                pool = capture.allocations
            number = _job_number(status.slurm_job_id)
            live = _live_for(capture, pool, status)
            named = number is not None and any(a.job.job_id == number and a.job.state != "PENDING" for a in pool)
            gone = answered and not live and not named
            row = _hook_row(status, source, HISTORY if gone else UNMATCHED_HOOK)
            hooks.append((_promoted(row, now) if answered and live else row, status))
        allocation_rows.extend((_allocation_row(a, bound.get(id(a))), a) for a in running)
    for _, status in foreign:
        if id(status) not in grade:
            # Its own target's source did not answer here: unresolved.
            hooks.append((_hook_row(status, None, UNMATCHED_HOOK), status))
    _display(records, hooks, allocation_rows, bound)
    return [row for row, _ in hooks] + [row for row, _ in allocation_rows]


def _display(records: List[Tuple[Query, Status]], hooks: List[Tuple[Status, Status]],
             allocation_rows: List[Tuple[Status, Allocation]], bound: Dict[int, Tuple[Status, str]]) -> None:
    """Set ``shown`` as attention displayed before the inventory
    (``mark_untracked``), over the raw recorded states.  A history record
    tracks no job: it is not that job's."""
    by_key: Dict[str, List[Status]] = {}
    for _, status in records:
        by_key.setdefault(status.key, []).append(status)
    history = {id(status) for row, status in hooks if row.row_kind == HISTORY}
    rows_of = {id(status): row for row, status in hooks}
    # One allocation stands for a job on each gateway: one filed under a
    # target before one filed under the gateway's name.
    stands: Dict[Tuple[Any, int], Allocation] = {}
    for _, a in allocation_rows:
        where = (cluster_key(a.query.remote), a.job.job_id)
        if where not in stands or (stands[where].winner is None and a.winner):
            stands[where] = a
    added: set = set()
    for row, a in allocation_rows:
        keys = _display_keys(a)
        tied = bound.get(id(a))
        if tied is not None and (tied[0].state != "ended" or tied[0].key not in keys):
            continue                             # its row is its record's, which was always shown
        if stands[(cluster_key(a.query.remote), a.job.job_id)] is not a:
            row.shown = False                    # the job's row on this gateway is another's
            continue
        if any(st.state != "ended" and id(st) not in history for k in keys for st in by_key.get(k, [])):
            row.shown = False                    # a record under its keys stands for it
            continue
        for k in keys:
            for st in by_key.get(k, []):
                if id(st) in rows_of:
                    rows_of[id(st)].shown = False    # an ended record gives way to the job
        key = _filing_key(a)
        if key in added:
            row.shown = False                    # one untracked row per key
        added.add(key)


def inventory_payload(capture: Capture) -> Dict[str, Any]:
    """The capture's sessions view, as ``attention --json`` and its cache
    carry it: fixed codes and parsed fields only, never raw stderr or rows."""
    return {
        "capture_id": capture.capture_id,
        "collected_at": capture.collected_at,
        "sources": [dict(source_id=s.source_id, kind="scheduler", targets=list(s.targets),
                         configuration_authority=capture.authority, discovery_account=s.account,
                         verified=s.verified, identity=s.identity, cluster=s.cluster)
                    for s in capture.sources],
        "coverage": [dict(source_id=s.source_id, scope="scheduler", state=s.state,
                          count=(sum(a.source is s for a in capture.allocations)
                                 if s.state in _ANSWERED else None),
                          reason=s.reason) for s in capture.sources],
        "scheduler_coverage": {s.source_id: COVERAGE[s.state] for s in capture.sources},
        "allocations": [dict(scheduler=a.source.source_id, job_id=a.job_id, state=a.job.state,
                             node=a.job.node or None, targets=list(a.targets),
                             mirror_candidates=list(a.mirrors), start_epoch=a.start)
                        for a in capture.allocations],
    }


def checker_pair(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Both views of one ``attention --json`` payload in the shape
    Coordinator's ``coordinator_inventory_check.py`` reads.

    A row's ``row_kind`` is the checker's ``kind`` (attention rows already use
    ``kind`` for the kind of request), and ``actionable_allocation`` is stated
    for every row: true only for a slurm row.
    Command form: ``python -m sucoder.inventory ATTENTION.json``.
    """
    inventory = payload.get("inventory")
    if not isinstance(inventory, dict):
        raise ValueError("no inventory: the payload predates the session inventory")
    shared = dict(capture_id=inventory["capture_id"], scheduler_coverage=dict(inventory["scheduler_coverage"]))
    rows = []
    for row in payload.get("sessions", []):
        kind = row.get("row_kind")
        rows.append(dict(kind=kind, actionable_allocation=kind == SLURM, scheduler=row.get("scheduler"),
                         scheduler_identity=row.get("scheduler_identity"), job_id=row.get("job_id"),
                         classification=row.get("classification"), hook_binding=row.get("hook_binding"),
                         pane_probe=row.get("pane_probe"), key=row.get("key"), state=row.get("state"),
                         host=row.get("host"), shown=row.get("shown", True)))
    return {"sessions": dict(shared, jobs=[dict(a) for a in inventory["allocations"]]),
            "attention": dict(shared, rows=rows)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m sucoder.inventory ATTENTION.json", file=sys.stderr)
        return 2
    with open(args[0], encoding="utf-8") as handle:
        print(json.dumps(checker_pair(json.load(handle)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
