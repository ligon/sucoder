"""Offline recovery core for an operator-owned, local (not shared/NFS) state store.

A committed launch claim spends the one allowed start. Losing the launcher
after this point never grants a second start, even when no process can be found.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .dispatch_protocol import SCHEMA_VERSION

PIN = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
KEY = re.compile(r"[0-9a-f]{32}")


def wire(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True)
class OfflineProfile:
    name: str
    caller_uid: int
    worker_uid: int
    project: str
    task: str
    project_revision: str
    member_revisions: tuple
    policy_sha256: str
    enabled: bool = False
    fixture: bool = True

    def validate(self):
        pins = dict(self.member_revisions)
        if (type(self.caller_uid) is not int or self.caller_uid <= 0
                or type(self.worker_uid) is not int or self.worker_uid <= 0
                or self.caller_uid == self.worker_uid
                or not PIN.fullmatch(self.project_revision)
                or len(pins) != len(self.member_revisions)
                or any(not PIN.fullmatch(pin) for pin in pins.values())
                or not re.fullmatch(r"[0-9a-f]{64}", self.policy_sha256)):
            raise ValueError("Invalid operator profile")
        return pins


def linux_process_identity(pid):
    """Return host-process identity, not evidence that a subprocess ran or succeeded."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("Invalid host PID")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    state, ticks = fields[0], int(fields[19])
    if state in ("Z", "X", "x"):
        return None
    return {"pid": pid, "boot_id": boot, "start_ticks": ticks}


class RecoveryStore:
    """Authority records are private to the supervisor UID, never worker output."""

    def __init__(self, directory, *, require_existing=False):
        self.require_existing = require_existing
        self.directory = Path(directory)
        info = self.directory.lstat()
        if (not self.directory.is_dir() or self.directory.is_symlink()
                or info.st_uid != os.geteuid() or info.st_mode & 0o077):
            raise PermissionError("Recovery store must be a private directory owned by the supervisor")
        self.database = self.directory / "local-dispatch.sqlite3"
        # SQLite needs a local filesystem with fsync and locking. Do not use /run for durable use.
        if not require_existing:
            try:
                fd = os.open(self.database, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
        info = self.database.lstat()
        if self.database.is_symlink() or not self.database.is_file() or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError("Recovery database is not a private regular file")
        with self.transaction() as db:
            if require_existing:
                db.execute("SELECT dispatch_id, caller_uid, digest, receipt, worker_id, placement, result "
                           "FROM dispatch LIMIT 0")
            else:
                db.execute("""CREATE TABLE IF NOT EXISTS dispatch (
                    dispatch_id TEXT PRIMARY KEY, caller_uid INTEGER NOT NULL, digest TEXT NOT NULL,
                    receipt TEXT NOT NULL, worker_id TEXT UNIQUE, placement TEXT, result TEXT
                )""")
        dfd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)

    @contextmanager
    def transaction(self):
        db = (sqlite3.connect(self.database.absolute().as_uri() + "?mode=rw", uri=True, timeout=5,
                              isolation_level=None) if self.require_existing else
              sqlite3.connect(self.database, timeout=5, isolation_level=None))
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def accept(self, profile, peer_uid, request):
        pins = profile.validate()
        if peer_uid != profile.caller_uid:
            raise PermissionError("Local dispatch requires the operator-authorized caller UID")
        if not isinstance(request, dict) or set(request) != {"request_id", "project", "task"}:
            raise ValueError("Unexpected local request fields")
        key = request["request_id"]
        if not isinstance(key, str) or not KEY.fullmatch(key):
            raise ValueError("Invalid local request ID")
        digest = hashlib.sha256(wire(request).encode("ascii")).hexdigest()
        receipt = {"schema_version": SCHEMA_VERSION, "backend": "local", "fixture": profile.fixture,
                   "dispatch_id": key, "caller_uid": peer_uid, "worker_uid": profile.worker_uid,
                   "request_digest": digest, "project": request["project"], "profile": profile.name,
                   "policy_sha256": profile.policy_sha256, "project_revision": profile.project_revision,
                   "member_revisions": pins}
        with self.transaction() as db:
            row = db.execute("SELECT * FROM dispatch WHERE dispatch_id=?", (key,)).fetchone()
            if row is not None:
                if row["caller_uid"] != peer_uid or row["digest"] != digest:
                    raise ValueError("Request ID already bound to different inputs")
                return json.loads(row["receipt"])
            if not profile.enabled or (request["project"], request["task"]) != (profile.project, profile.task):
                raise PermissionError("This offline profile does not permit the request")
            # The prototype profile admits a single distinct run, not a recurring workload.
            if db.execute("SELECT 1 FROM dispatch LIMIT 1").fetchone() is not None:
                raise PermissionError("The offline store already contains its single authorized run")
            db.execute("INSERT INTO dispatch(dispatch_id,caller_uid,digest,receipt) VALUES (?,?,?,?)",
                       (key, peer_uid, digest, wire(receipt)))
            return receipt

    def claim(self, receipt, approved_policy_sha256):
        """Only the caller receiving a newly committed claim may invoke the launcher."""
        if receipt["policy_sha256"] != approved_policy_sha256:
            raise PermissionError("The saved request requires its original operator policy")
        worker_id = "local-" + secrets.token_hex(16)
        with self.transaction() as db:
            changed = db.execute(
                "UPDATE dispatch SET worker_id=? WHERE dispatch_id=? AND receipt=? "
                "AND worker_id IS NULL AND result IS NULL",
                (worker_id, receipt["dispatch_id"], wire(receipt)),
            ).rowcount
        return worker_id if changed == 1 else None

    def register(self, key, worker_id, placement):
        """The host helper writes its identity before touching the offline worker."""
        if (not isinstance(placement, dict) or set(placement) != {"pid", "boot_id", "start_ticks"}
                or type(placement["pid"]) is not int or placement["pid"] < 1
                or not isinstance(placement["boot_id"], str)
                or not re.fullmatch(r"[0-9a-f-]{36}", placement["boot_id"])
                or type(placement["start_ticks"]) is not int or placement["start_ticks"] < 0):
            raise ValueError("Invalid host worker helper placement")
        with self.transaction() as db:
            changed = db.execute(
                "UPDATE dispatch SET placement=? WHERE dispatch_id=? AND worker_id=? "
                "AND placement IS NULL AND result IS NULL",
                (wire(placement), key, worker_id),
            ).rowcount
        return changed == 1

    def publish(self, key, worker_id, placement, report):
        # This function receives explicit output already collected by the trusted host helper.
        if (not isinstance(report, dict) or report.get("state") not in ("succeeded", "failed")
                or (report["state"] == "succeeded"
                    and (type(report.get("exit_code")) is not int or report["exit_code"] != 0
                         or not isinstance(report.get("task"), dict)
                         or report["task"].get("status") != "completed"))):
            raise ValueError("Invalid explicit worker outcome")
        with self.transaction() as db:
            row = db.execute("SELECT * FROM dispatch WHERE dispatch_id=?", (key,)).fetchone()
            if row is None or row["worker_id"] != worker_id or row["placement"] != wire(placement):
                raise ValueError("Worker evidence does not match the durable launch claim")
            result = dict(report, schema_version=SCHEMA_VERSION, backend="local", fixture=json.loads(row["receipt"])["fixture"],
                          dispatch_id=key, request_digest=row["digest"], worker_id=worker_id)
            if row["result"] is not None:
                if row["result"] != wire(result):
                    raise ValueError("Conflicting terminal publication")
                return result
            db.execute("UPDATE dispatch SET result=? WHERE dispatch_id=?", (wire(result), key))
            return result

    def observe(self, peer_uid, key, identify=linux_process_identity):
        with self.transaction() as db:
            row = db.execute("SELECT * FROM dispatch WHERE dispatch_id=? AND caller_uid=?",
                             (key, peer_uid)).fetchone()
        if row is None:
            raise ValueError("Unknown local dispatch ID")
        result = json.loads(row["result"]) if row["result"] is not None else None
        placement = json.loads(row["placement"]) if row["placement"] is not None else None
        if result is not None:
            state = result["state"]
        elif row["worker_id"] is None:
            state = "accepted_not_claimed"
        else:
            state = "launch_unknown"
            if placement is not None:
                try:
                    if identify(placement["pid"]) == placement:
                        state = "host_helper_observed"
                except (OSError, ValueError):
                    pass
        return {"schema_version": SCHEMA_VERSION, "backend": "local", "dispatch_id": key,
                "source": "local_recovery_store", "state": state, "worker_id": row["worker_id"],
                "result_state": "present" if result is not None else "missing", "result": result,
                "submission": json.loads(row["receipt"])}


def claim_and_launch(store, profile, peer_uid, request, launch):
    """Offline adapter seam. A restart may claim only an unclaimed reservation."""
    receipt = store.accept(profile, peer_uid, request)
    current_policy = (profile.name, profile.worker_uid, profile.project, profile.project_revision,
                      profile.validate(), profile.policy_sha256, profile.fixture)
    accepted_policy = tuple(receipt[k] for k in ("profile", "worker_uid", "project",
                                                 "project_revision", "member_revisions", "policy_sha256", "fixture"))
    if (profile.enabled and (request["project"], request["task"]) == (profile.project, profile.task)
            and current_policy == accepted_policy):
        worker_id = store.claim(receipt, profile.policy_sha256)
        if worker_id is not None:
            launch(receipt, worker_id)
    return receipt
