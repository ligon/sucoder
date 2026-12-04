"""One capture of the clusters, behind both sessions views (issue 172).

``sessions --json`` (:func:`sucoder.observations.list_sessions`) and the
attention collector's cluster half (``cli._collect_attention``: the
listing, the watcher's cache and ``--json``) take their scheduler facts
from :func:`take`.  Per query it makes one round trip whose script runs
``squeue`` and then, behind unit-separator markers, reports the remote
account, the Slurm cluster name and the clock, and for attention the hook
records.  Each caller passes its own runner, so the observation service
keeps its bounded BatchMode transport and attention keeps its warm mux
(watcher) or interactive tunnel (listing).

Identity (docs/agent-interface-contract.org, "Identity and record
reconciliation"; ledger session-inventory, section 5):

- Targets whose ``ssh -G`` resolution is identical share one query.  That
  shares a round trip, never a source.
- A query whose remote reports ``(user, cluster)`` belongs to the scheduler
  source that pair names, so aliases shown to be equivalent merge, and the
  same job number under two cluster names stays two allocations.
- Without that report the rule that predates the inventory stands: a
  configured account deduplicates, an unknown account keeps the alias apart
  and its jobs are ambiguous.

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

from .attention import LIST_RECORDS_SH, Status, attention_key, parse_listing
from .mirror import _sanitize_session_token
from .observations import account_for, endpoint_for, source_id
from .sessions_report import SQUEUE_FORMAT, JobRow, cluster_key, match_target, parse_squeue

# The capture's own format: the shared one plus elapsed time.  SQUEUE_FORMAT
# and parse_squeue stay as text ``sessions`` uses them (ledger section 4).
CAPTURE_SQUEUE_FORMAT = SQUEUE_FORMAT + "|%M"

_RC_MARKER = "\x1fsucoder-squeue-rc "
_IDENTITY_MARKER = "\x1fsucoder-identity\t"
_RECORDS_MARKER = "\x1fsucoder-records\n"
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_ELAPSED_RE = re.compile(r"^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)$")

# Row kinds, binding grades and classifications, named as Coordinator's
# checker names them (coordinator_inventory_check.py).
SLURM, LOCAL, LOGIN_NODE, UNMATCHED_HOOK, HISTORY = "slurm", "local", "login_node", "unmatched_hook", "history"
VERIFIED, INFERRED, UNMATCHED = "verified", "inferred", "unmatched"
# Observation coverage states -> the inventory's three.  A scheduler that did
# not answer is unknown, never empty.
COVERAGE = {"complete": "complete", "partial": "partial", "unavailable": "unknown",
            "timeout": "unknown", "skipped": "unknown"}


def capture_script(records: bool = False) -> str:
    """``squeue`` first, then the remote identity and, with *records*, the
    hook records, in one round trip.

    It always exits 0 and carries squeue's own status behind a marker, so
    the records still arrive when squeue fails.  The clock is read after
    squeue, which keeps a job start computed from it no earlier than the
    true one, so the start check errs toward leaving a record unmatched
    (up to the clock skew between login and compute nodes).
    """
    script = (
        "squeue --me --noheader -o " + shlex.quote(CAPTURE_SQUEUE_FORMAT) + "; "
        "printf '\\n\\037sucoder-squeue-rc %s\\n' \"$?\"; "
        "printf '\\037sucoder-identity\\t%s\\t%s\\t%s\\n' \"$(id -un 2>/dev/null)\" "
        "\"$(scontrol show config 2>/dev/null | sed -n 's/^ClusterName *= *//p')\" \"$(date +%s)\"; "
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
    clock: Optional[int] = None
    records: Optional[str] = None

    @property
    def identity(self) -> Optional[Tuple[str, str]]:
        return (self.user, self.cluster) if self.user and self.cluster else None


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
        if len(fields) == 3:
            user, cluster, clock = (f.strip() for f in fields)
            if _NAME_RE.match(user) and _NAME_RE.match(cluster):
                reply.user, reply.cluster = user, cluster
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
    off before parse_squeue, so eight-field rows still parse (elapsed None)."""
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
        rows.extend((job, elapsed) for job in jobs)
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
        return None if self.state in ("complete", "partial") else "PROBE_FAILED"


_RANK = ("complete", "partial", "timeout", "unavailable")


def _rank(query: "Query") -> int:
    return _RANK.index(query.state) if query.state in _RANK else len(_RANK)


@dataclass(eq=False)
class Source:
    """A scheduler source: verified by its remote's ``(user, cluster)``, or
    one configured account or alias when that is unavailable."""

    source_id: str
    targets: List[str]
    account: Optional[str]            # discovery account: the observed user when verified
    queries: List[Query]
    cluster: Optional[str] = None

    @property
    def verified(self) -> bool:
        return self.cluster is not None

    @property
    def ambiguous(self) -> bool:
        # Contract :89: an unknown account prevents deduplication, so its
        # jobs cannot be told apart from an alias's copy.
        return not self.verified and self.account is None

    @property
    def best(self) -> Query:
        # Same user on the same Slurm: one complete answer covers the source.
        return min(self.queries, key=_rank)

    @property
    def state(self) -> str:
        return self.best.state

    @property
    def reason(self) -> Optional[str]:
        return self.best.reason


@dataclass(eq=False)
class Allocation:
    source: Source
    job: JobRow
    elapsed: Optional[int]
    start: Optional[int]              # remote clock minus elapsed, the hook's epoch
    winner: Optional[str]
    targets: List[str]
    mirrors: List[str]
    query: Query
    pane: str = "not_probed"          # observations.pane_class, when a caller probed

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
    verified: Dict[Tuple[str, str], Source] = {}
    for query in queries:
        identity = query.reply.identity if query.reply else None
        if identity:
            user, cluster = identity
            source = verified.get(identity)
            if source is None:
                # A dict endpoint cannot equal a configured [gateway, alias] one.
                sid = source_id(authority, {"slurm_cluster": cluster}, user, None, "scheduler")
                source = verified[identity] = Source(sid, [], user, [], cluster)
                sources.append(source)
            source.queries.append(query)
            source.targets.extend(t for t in query.targets if t not in source.targets)
            continue
        for sid in dict.fromkeys(query.legacy.values()):
            names = [t for t in query.targets if query.legacy[t] == sid]
            sources.append(Source(sid, names, account_for(targets[names[0]]), [query]))
    tokens = {name: _sanitize_session_token(name) for name in mirrors}
    allocations: List[Allocation] = []
    for source in sources:
        seen = set()
        for query in sorted(source.queries, key=_rank):
            for job, elapsed in query.rows:
                if job.job_id in seen:
                    continue
                seen.add(job.job_id)
                winner = match_target(job, targets, source.targets)
                clock = query.reply.clock if query.reply else None
                allocations.append(Allocation(
                    source=source, job=job, elapsed=elapsed,
                    start=clock - elapsed if clock is not None and elapsed is not None else None,
                    winner=winner, targets=[winner] if winner else list(source.targets),
                    mirrors=[m for m, t in tokens.items() if t == job.token], query=query,
                ))
    records = [(query, status) for query in queries if query.reply and query.reply.records is not None
               for status in parse_listing(query.reply.records, source=query.label)]
    return Capture(capture_id or new_capture_id(), time.time() if now is None else now, authority,
                   list(queries), sources, allocations, records)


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
    # record of one of its targets.
    return next((s for s in capture.sources if query in s.queries and status.target in s.targets), None)


def cluster_records(capture: Capture) -> List[Tuple[Query, Status]]:
    """One record per key across the listings: the newest, and of equal
    copies (one ``$HOME`` read twice) one that a source owns."""
    best: Dict[str, Tuple[Tuple[float, bool], Query, Status]] = {}
    for query, status in capture.records:
        rank = (status.at or 0.0, _owner(capture, query, status) is not None)
        if status.key not in best or rank > best[status.key][0]:
            best[status.key] = (rank, query, status)
    return [(q, s) for _, q, s in best.values()]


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


def _keys(allocation: Allocation) -> set:
    mirror = allocation.mirrors[0] if allocation.mirrors else allocation.job.token
    return {attention_key(mirror, t) for t in allocation.targets}


def _hook_row(status: Status, source: Optional[Source], kind: str) -> Status:
    row = replace(status, row_kind=kind, scheduler=source.source_id if source else None,
                  job_id=status.slurm_job_id, classification=None, hook_binding=UNMATCHED,
                  pane_probe=None)
    if kind == HISTORY:
        # Its job is gone under complete coverage: show it ended, never waiting.
        row.state = "ended"
        row.message = (f"job {status.slurm_job_id} is no longer running" if status.slurm_job_id
                       else "no running job for this session")
    return row


def _allocation_row(allocation: Allocation, bound: Optional[Tuple[Status, str]]) -> Status:
    job = allocation.job
    mirror = allocation.mirrors[0] if allocation.mirrors else job.token
    if allocation.winner:
        target = allocation.winner
    elif len(allocation.targets) == 1:
        target = allocation.targets[0]
    else:  # no single target claims it: file it under its query, as before
        target = allocation.query.label
    classification, probe = classify(bound[1] if bound else None, allocation.pane)
    fields = dict(row_kind=SLURM, scheduler=allocation.source.source_id, job_id=allocation.job_id,
                  classification=classification, hook_binding=bound[1] if bound else UNMATCHED,
                  pane_probe=probe, source=allocation.query.label)
    if bound:
        row = replace(bound[0], **fields)
        if row.state == "ended":
            # The agent ended in a job that still runs: alive, state unknown,
            # as docs/attention.org "Untracked sessions" has it.
            row.state = "untracked"
            row.message = f"agent session ended; job {job.job_id}, {job.time_left} left"
        return row
    return Status(key=attention_key(mirror, target), mirror=mirror, target=target, state="untracked",
                  host=job.node or None, message=f"no status hooks; job {job.job_id}, {job.time_left} left",
                  **fields)


def attention_rows(capture: Capture, records: Iterable[Tuple[Query, Status]]) -> List[Status]:
    """The attention view's cluster rows: every RUNNING allocation once, and
    each hook record bound to one of them, unmatched, or history.

    Binding is within the record's own scheduler source:

    - verified :: the record's job ID is a running allocation's.
    - inferred :: no job ID, exactly one running job of the record's
      mirror--target on the record's host (``hostname`` == ``%N``, checked
      on BRC 2026-12-04), and the record no older than that job's start.
    - unmatched :: otherwise.  Under complete coverage a record whose job is
      gone, or with no running job of its mirror--target, is history; under
      incomplete coverage it stays unmatched, since its job may live.
    """
    by_source: Dict[str, List[Allocation]] = {}
    for allocation in capture.allocations:
        by_source.setdefault(allocation.source.source_id, []).append(allocation)
    owned: Dict[str, List[Status]] = {}
    rows: List[Status] = []
    for query, status in records:
        source = _owner(capture, query, status)
        if source is None:
            rows.append(_hook_row(status, None, UNMATCHED_HOOK))
        else:
            owned.setdefault(source.source_id, []).append(status)
    for source in capture.sources:
        allocations = by_source.get(source.source_id, [])
        running = [a for a in allocations if a.job.state == "RUNNING"]
        by_id = {a.job_id: a for a in allocations}
        bound: Dict[int, Tuple[Status, str]] = {}
        grade: Dict[int, str] = {}
        newest = sorted(owned.get(source.source_id, []), key=lambda s: -(s.at or 0.0))
        for status in newest:
            allocation = by_id.get(status.slurm_job_id) if status.slurm_job_id else None
            if allocation is not None and allocation.job.state == "RUNNING" and id(allocation) not in bound:
                bound[id(allocation)], grade[id(status)] = (status, VERIFIED), VERIFIED
        for status in newest:
            if status.slurm_job_id or id(status) in grade:
                continue
            here = [a for a in running if status.key in _keys(a) and a.job.node and a.job.node == status.host]
            if (len(here) == 1 and id(here[0]) not in bound and here[0].start is not None
                    and status.at is not None and status.at >= here[0].start):
                bound[id(here[0])], grade[id(status)] = (status, INFERRED), INFERRED
        complete = source.state == "complete"
        for status in newest:
            if id(status) in grade:
                continue
            if not complete:
                kind = UNMATCHED_HOOK
            elif status.slurm_job_id:
                kind = HISTORY if status.slurm_job_id not in by_id else UNMATCHED_HOOK
            else:
                kind = UNMATCHED_HOOK if any(status.key in _keys(a) for a in running) else HISTORY
            rows.append(_hook_row(status, source, kind))
        rows.extend(_allocation_row(a, bound.get(id(a))) for a in running)
    return rows


def inventory_payload(capture: Capture) -> Dict[str, Any]:
    """The capture's sessions view, as ``attention --json`` and its cache carry it."""
    return {
        "capture_id": capture.capture_id,
        "collected_at": capture.collected_at,
        "sources": [dict(source_id=s.source_id, kind="scheduler", targets=list(s.targets),
                         configuration_authority=capture.authority, discovery_account=s.account,
                         verified=s.verified, cluster=s.cluster) for s in capture.sources],
        "coverage": [dict(source_id=s.source_id, scope="scheduler", state=s.state,
                          count=(sum(a.source is s for a in capture.allocations)
                                 if s.state in ("complete", "partial") else None),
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

    The only translation is a name: a row's ``row_kind`` is the checker's
    ``kind`` (attention rows already use ``kind`` for the kind of request).
    Command form: ``python -m sucoder.inventory ATTENTION.json``.
    """
    inventory = payload.get("inventory")
    if not isinstance(inventory, dict):
        raise ValueError("no inventory: the payload predates the session inventory")
    shared = dict(capture_id=inventory["capture_id"], scheduler_coverage=dict(inventory["scheduler_coverage"]))
    rows = []
    for row in payload.get("sessions", []):
        rows.append(dict(kind=row.get("row_kind"), scheduler=row.get("scheduler"), job_id=row.get("job_id"),
                         classification=row.get("classification"), hook_binding=row.get("hook_binding"),
                         pane_probe=row.get("pane_probe"), key=row.get("key"), state=row.get("state"),
                         host=row.get("host")))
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
