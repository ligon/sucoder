"""Admission, immutable project setup and results for disposable local dispatch."""

import hashlib
import json
import os
import re
import socket
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Tuple

from .dispatch_artifacts import read_task_outcome
from .dispatch_protocol import SCHEMA_VERSION, atomic_json
from .project_bindings import _checkout, _git, _read_manifest, apply_project


def kernel_peer_uid(connection: socket.socket) -> int:
    if connection.family != socket.AF_UNIX or connection.type != socket.SOCK_STREAM:
        raise ValueError("Expected a connected Unix stream socket")
    credentials = struct.Struct("3i")
    return credentials.unpack(connection.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, credentials.size))[1]


@dataclass(frozen=True)
class FixtureProject:
    source: Path
    mirrors: Mapping[str, Path]
    timeout: float
    allowed_tasks: Optional[Tuple[str, ...]] = None


def stage_fixture(spec: FixtureProject, run: Path):
    source = _checkout(spec.source)
    revision = _git(source, "rev-parse", "HEAD")
    project = run / "project"
    _git(run, "init", "--quiet", "--template=", project)
    _git(project, "fetch", "--quiet", "--no-tags", "--no-recurse-submodules",
         str(source), revision, protocol="file")
    _git(project, "checkout", "--quiet", "--detach", revision)
    manifest = project / "project.yaml"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Expected a regular project.yaml")
    members = _read_manifest(manifest.read_bytes())
    # Fixture supports local mirror bindings only. No network, credentials or URL clones.
    for binding in members.values():
        if "mirror" not in binding or binding["mirror"] not in spec.mirrors:
            raise ValueError("Fixture requires an operator-configured local mirror")
        if "commit" not in binding:
            binding["commit"] = _git(_checkout(spec.mirrors[binding["mirror"]]),
                                     "rev-parse", "HEAD")
    original = manifest.read_bytes()
    try:
        # JSON is valid YAML. The temporary manifest applies only to the private copy.
        manifest.write_text(json.dumps({"version": 1, "repos": members}))
        apply_project(project, run / "members", spec.mirrors)
    finally:
        manifest.write_bytes(original)
    return project, revision, {name: binding["commit"].lower() for name, binding in members.items()}


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class FixtureSupervisor:
    """The worker and optional scheduler are supplied by the trusted trial runner."""

    def __init__(self, root: Path, coordinator_uid: int, projects: Mapping[str, FixtureProject],
                 launch: Callable, *, peer_uid=kernel_peer_uid, schedule=None, max_runs=8):
        self.root = root
        self.coordinator_uid = coordinator_uid
        self.projects = dict(projects)
        self.launch = launch
        self.peer_uid = peer_uid
        self.schedule = schedule
        self.max_runs = max_runs

    def submit(self, connection, request):
        if self.peer_uid(connection) != self.coordinator_uid:
            raise PermissionError("Local dispatch requires the Coordinator UID")
        if not isinstance(request, dict) or set(request) != {"request_id", "project", "task"}:
            raise ValueError("Expected only request_id, project and task")
        key, name, task = (request[field] for field in ("request_id", "project", "task"))
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("Expected a 32-character request ID")
        if not isinstance(name, str) or name not in self.projects:
            raise ValueError("Project is not allowlisted")
        if not isinstance(task, str) or not task.strip() or len(task.encode("utf-8")) > 8192:
            raise ValueError("Expected a nonempty task of at most 8192 UTF-8 bytes")
        spec = self.projects[name]
        if spec.allowed_tasks is not None and task not in spec.allowed_tasks:
            raise ValueError("Unknown offline fixture task")
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        run = self.root / key
        if not run.exists() and sum(1 for _ in self.root.iterdir()) >= self.max_runs:
            raise ValueError("The disposable trial has reached its run limit")
        try:
            run.mkdir(mode=0o700)
        except FileExistsError:
            try:
                receipt = json.loads((run / "receipt.json").read_text())
            except FileNotFoundError as exc:
                raise ValueError("Request already reserved without a receipt. Do not retry automatically") from exc
            if receipt["request_digest"] != digest:
                raise ValueError("Request ID already bound to different inputs")
            return receipt

        sync_directory(self.root)
        project, revision, members = stage_fixture(spec, run)
        receipt = {"schema_version": SCHEMA_VERSION, "backend": "local", "fixture": True,
                   "dispatch_id": key, "project": name, "project_revision": revision,
                   "member_revisions": members, "request_digest": digest}
        atomic_json(run / "receipt.json", receipt)
        sync_directory(run)
        if self.schedule:
            self.schedule(self.finish, project, task, run, spec.timeout, receipt)
        else:
            self.finish(project, task, run, spec.timeout, receipt)
        return receipt

    def finish(self, project, task, run, timeout, receipt):
        result = {"schema_version": SCHEMA_VERSION, "backend": "local", "fixture": True,
                  "dispatch_id": receipt["dispatch_id"], "request_digest": receipt["request_digest"],
                  "state": "failed"}
        try:
            code = self.launch(project, task, run, timeout)
            result["exit_code"] = code
            result["task"] = read_task_outcome(run)
            if code == 0 and result["task"]["status"] == "completed":
                result["state"] = "succeeded"
        except subprocess.TimeoutExpired:
            result["reason"] = "timeout"
        except (OSError, ValueError, subprocess.SubprocessError):
            result["reason"] = "fixture_adapter_error"
        atomic_json(run / "result.json", result)
        sync_directory(run)
