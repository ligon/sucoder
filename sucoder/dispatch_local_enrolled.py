"""Local host admission and multi-enrollment durable receipts.

The supplied validated enrollments are operator configuration, never RPC
input. Launcher adapters remain opt-in and separate from this transport.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import socketserver
from datetime import datetime, timezone
from pathlib import Path

from .dispatch_local import MAX_FRAME, dispatch_id, read_frame, write_frame
from .dispatch_local_fixture import kernel_peer_uid
from .dispatch_local_recovery import RecoveryStore, wire
from .dispatch_protocol import SCHEMA_VERSION


REQUEST_FIELDS = {"request_id", "project", "task", "profile", "policy_sha256", "enrollment_sha256"}


def digest(value):
    return hashlib.sha256(wire(value).encode("ascii")).hexdigest()


def bound_id(enrollment):
    return digest({key: enrollment[key] for key in ("namespace", "task", "attempt")})[:32]


def future_timestamp(raw):
    point = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if point.tzinfo is None:
        raise ValueError("Expected a timezone-qualified enrollment expiry")
    return point.astimezone(timezone.utc)


class EnrolledStore(RecoveryStore):
    def _occupies_enrolled_slot(self, db, enrollment, previous_id, *, now) -> bool:
        """Count an unresolved receipt in the requested namespace.

        Only a trusted host verifying a protected close-out for this exact
        successor may return False. It must recheck the approval before
        claiming the worker in the same transaction. Keep the old receipt.
        """
        return True

    def reserve_enrolled(self, enrollment, worker, peer_uid, body, *, now):
        """Atomically admit one exact operator attempt within its namespace budget."""
        if set(body) != REQUEST_FIELDS:
            raise ValueError("Invalid enrolled request fields")
        key = dispatch_id(body["request_id"])
        req = {name: body[name] for name in ("request_id", "project", "task")}
        request_sha = digest(req)
        if body["enrollment_sha256"] != digest(enrollment) or body["policy_sha256"] != enrollment["policy_sha256"]:
            raise PermissionError("Stale or mismatched operator policy")
        if (peer_uid != enrollment["caller_uid"] or key != bound_id(enrollment)
                or (body["project"], body["task"], body["profile"]) !=
                (enrollment["project"], enrollment["request_text"], enrollment["profile"])):
            raise PermissionError("Request is not enrolled for this caller")
        if (worker.caller_uid, worker.worker_uid, worker.name, worker.project, worker.task, worker.policy_sha256) != (
                peer_uid, enrollment["worker_uid"], enrollment["profile"], enrollment["project"],
                enrollment["request_text"], enrollment["policy_sha256"]):
            raise PermissionError("Host launcher policy does not match the enrollment")
        is_fixture = enrollment["harness"] == "offline"
        if worker.fixture is not is_fixture or (not is_fixture and enrollment["evidence_mode"] != "live"):
            raise PermissionError("Native work cannot be authorized by synthetic evidence")
        receipt = {"schema_version": SCHEMA_VERSION, "backend": "local", "fixture": is_fixture,
                   "dispatch_id": key, "caller_uid": peer_uid, "worker_uid": worker.worker_uid,
                   "request_digest": request_sha, "project": worker.project, "profile": worker.name,
                   "policy_sha256": worker.policy_sha256, "enrollment_sha256": digest(enrollment),
                   "namespace": enrollment["namespace"], "project_revision": worker.project_revision,
                   "member_revisions": worker.validate()}
        with self.transaction() as db:
            previous = db.execute("SELECT * FROM dispatch WHERE dispatch_id=?", (key,)).fetchone()
            if previous is not None:
                saved = json.loads(previous["receipt"])
                if (previous["caller_uid"] != peer_uid or previous["digest"] != request_sha
                        or saved.get("enrollment_sha256") != receipt["enrollment_sha256"]):
                    raise PermissionError("Existing request binding differs; inspect the original receipt")
                return saved
            if (enrollment["enabled"] is not True or not worker.enabled
                    or now >= future_timestamp(enrollment["valid_until"])):
                raise PermissionError("Enrollment not enabled or expired")
            active = sum(
                self._occupies_enrolled_slot(db, enrollment, row["dispatch_id"], now=now) is not False
                for row in db.execute("SELECT dispatch_id, receipt FROM dispatch WHERE result IS NULL")
                if json.loads(row["receipt"]).get("namespace") == enrollment["namespace"]
            )
            if active >= enrollment["max_concurrent"]:
                raise PermissionError("Operator concurrency allowance is occupied")
            db.execute("INSERT INTO dispatch(dispatch_id,caller_uid,digest,receipt) VALUES (?,?,?,?)",
                       (key, peer_uid, request_sha, wire(receipt)))
        return receipt

    def claim_enrolled(self, enrollment, worker, receipt, *, clock, refresh=None):
        """Recheck current operator authorization inside the claim transaction."""
        with self.transaction() as db:
            row = db.execute("SELECT * FROM dispatch WHERE dispatch_id=?",
                             (receipt["dispatch_id"],)).fetchone()
            if row is None or row["receipt"] != wire(receipt):
                raise PermissionError("No matching durable reservation")
            if row["worker_id"] is not None or row["result"] is not None:
                return None
            current = refresh() if refresh is not None else enrollment
            if (digest(current) != receipt["enrollment_sha256"] or current["enabled"] is not True
                    or not worker.enabled or clock() >= future_timestamp(current["valid_until"])):
                raise PermissionError("Operator enrollment changed or expired before claim")
            worker_id = "local-" + secrets.token_hex(16)
            db.execute("UPDATE dispatch SET worker_id=? WHERE dispatch_id=?",
                       (worker_id, receipt["dispatch_id"]))
        return worker_id

    def submit_enrolled(self, enrollment, worker, peer_uid, body, launch, *, clock=None, refresh=None):
        clock = clock or (lambda: datetime.now(timezone.utc))
        receipt = self.reserve_enrolled(enrollment, worker, peer_uid, body, now=clock())
        new_id = self.claim_enrolled(enrollment, worker, receipt, clock=clock, refresh=refresh)
        if new_id is not None:
            launch(receipt, new_id)
        return receipt


class EnrolledHandler(socketserver.BaseRequestHandler):
    def handle(self):
        connection, host = self.request, self.server
        connection.settimeout(2)
        try:
            uid = kernel_peer_uid(connection)
            if uid not in host.callers:
                write_frame(connection, {"state": "denied", "reason": "Caller UID not enrolled"})
                return
            write_frame(connection, {"state": "ready"})
            body = read_frame(connection, MAX_FRAME, 2)
            operation = body.pop("operation", None)
            if operation == "submit-enrolled" and set(body) == REQUEST_FIELDS:
                if type(body["request_id"]) is not str or body["request_id"] not in host.enrollments:
                    raise PermissionError("No matching operator enrollment")
                enrollment, worker, launch = host.enrollments[body["request_id"]]
                response = host.store.submit_enrolled(enrollment, worker, uid, body, launch,
                                                       refresh=host.refresh.get(body["request_id"]))
            elif operation in ("status", "result") and set(body) == {"dispatch_id"}:
                response = host.store.observe(uid, dispatch_id(body["dispatch_id"]))
            else:
                raise ValueError("Unsupported enrolled RPC operation")
            write_frame(connection, response)
        except (PermissionError, ValueError) as exc:
            try:
                write_frame(connection, {"state": "error", "reason": str(exc)[:4096]})
            except OSError:
                pass
        except OSError:
            try:
                write_frame(connection, {"state": "error", "reason": "Local transport or launcher I/O error"})
            except OSError:
                pass


class EnrolledService(socketserver.UnixStreamServer):
    def __init__(self, endpoint: Path, store, enrollments, *, refresh=None):
        self.store = store
        self.refresh = dict(refresh or {})
        entries = tuple(enrollments)
        self.enrollments = {bound_id(enrollment): (enrollment, worker, launch)
                            for enrollment, worker, launch in entries}
        if len(self.enrollments) != len(entries):
            raise ValueError("Duplicate operator enrollment attempt")
        self.callers = {enrollment["caller_uid"] for enrollment, _, _ in entries}
        super().__init__(str(endpoint), EnrolledHandler)
        try:
            endpoint.chmod(0o660)
        except OSError:
            self.server_close()
            raise
