"""Local-only authenticated transport for the disposable dispatch trial."""
from __future__ import annotations

import json
import math
import re
import socket
import socketserver
import time
from pathlib import Path

from .dispatch_local_fixture import kernel_peer_uid
from .dispatch_protocol import SCHEMA_VERSION, TERMINAL_STATES

MAX_FRAME = 65536
MAX_RESPONSE = 512 * 1024
MAX_LOG = 65536


def dispatch_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("Expected a 32-character dispatch ID")
    return value


def read_frame(connection, limit, timeout):
    deadline = time.monotonic() + timeout
    data = bytearray()
    while len(data) <= limit:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Local dispatch frame timed out")
        connection.settimeout(remaining)
        chunk = connection.recv(min(8192, limit + 1 - len(data)))
        if not chunk:
            break
        data.extend(chunk)
        if b"\n" in chunk:
            if not data.endswith(b"\n") or data.count(b"\n") != 1 or len(data) > limit:
                raise ValueError("Expected one bounded JSON line")
            try:
                value = json.loads(data)
            except RecursionError as exc:
                raise ValueError("JSON frame nesting is too deep") from exc
            if isinstance(value, dict):
                return value
            break
    raise ValueError("Expected one bounded JSON object")


def write_frame(connection, value):
    connection.sendall(json.dumps(value, sort_keys=True).encode("ascii") + b"\n")


def local_rpc(endpoint, operation, *, timeout=10.0, server_uid=0, **fields):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive finite local request timeout")
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(endpoint))
        if kernel_peer_uid(connection) != server_uid:
            raise PermissionError("Local endpoint does not belong to the trusted supervisor UID")
        # Read the kernel-UID admission decision first, before sending task data.
        greeting = read_frame(connection, MAX_FRAME, deadline - time.monotonic())
        if greeting.get("state") != "ready":
            raise PermissionError(greeting.get("reason", "Local dispatch admission refused"))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Local dispatch request timed out")
        connection.settimeout(remaining)
        write_frame(connection, {"operation": operation, **fields})
        response = read_frame(connection, MAX_RESPONSE, deadline - time.monotonic())
    if response.get("state") == "error":
        raise ValueError(response.get("reason", "Local dispatch request refused"))
    return response


def local_wait(endpoint, key, *, timeout, poll_seconds):
    if (not math.isfinite(timeout) or timeout < 0
            or not math.isfinite(poll_seconds) or poll_seconds <= 0):
        raise ValueError("Expected finite wait and poll intervals")
    key = dispatch_id(key)
    deadline = time.monotonic() + timeout
    report = {"backend": "local", "dispatch_id": key, "state": "unknown",
              "result": None, "result_state": "missing"}
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            report = local_rpc(endpoint, "status", dispatch_id=key, timeout=min(10, remaining))
        except TimeoutError:
            return dict(report, wait_timed_out=True)
        if report["result_state"] == "present" and report["state"] in TERMINAL_STATES:
            return dict(report, wait_timed_out=False)
        time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))
    return dict(report, wait_timed_out=True)


def read_record(run, name):
    try:
        with (run / name).open("rb") as record:
            raw = record.read(MAX_FRAME + 1)
    except FileNotFoundError:
        return None
    if len(raw) > MAX_FRAME:
        raise ValueError("Local dispatch record too large")
    value = json.loads(raw)
    if (not isinstance(value, dict) or value.get("backend") != "local"
            or value.get("schema_version") != SCHEMA_VERSION or type(value.get("fixture")) is not bool
            or value.get("dispatch_id") != run.name):
        raise ValueError("Invalid local dispatch record")
    return value


def observe(supervisor, request):
    operation = request.get("operation")
    fields = set(request) - {"operation"}
    if operation in ("status", "result") and fields == {"dispatch_id"}:
        pass
    elif operation == "logs" and fields == {"dispatch_id", "stream", "tail"}:
        pass
    else:
        raise ValueError("Unknown local operation or unexpected fields")
    key = dispatch_id(request["dispatch_id"])
    run = supervisor.root / key
    receipt = read_record(run, "receipt.json")
    if receipt is None:
        raise ValueError("Unknown local dispatch ID")
    if operation == "logs":
        stream, tail = request["stream"], request["tail"]
        if stream not in ("stdout", "stderr") or type(tail) is not int or not 1 <= tail <= 10000:
            raise ValueError("Local logs require stdout or stderr and 1 to 10000 lines")
        with (run / (stream + ".log")).open("rb") as log:
            log.seek(max(0, log.seek(0, 2) - MAX_LOG))
            text = log.read(MAX_LOG).decode("utf-8", errors="replace")
        return {"backend": "local", "dispatch_id": key, "text": "\n".join(text.splitlines()[-tail:])}
    result = read_record(run, "result.json")
    if result is not None and (result.get("request_digest") != receipt["request_digest"]
                               or result["fixture"] != receipt["fixture"]
                               or result.get("state") not in TERMINAL_STATES):
        raise ValueError("Local dispatch result does not match its receipt")
    report = {"schema_version": SCHEMA_VERSION, "backend": "local", "dispatch_id": key,
              "result_state": "present" if result is not None else "missing", "result": result}
    if operation == "status":
        report.update(state=result["state"] if result else "accepted",
                      submission=receipt, source="local_supervisor")
    return report


class LocalRequestHandler(socketserver.BaseRequestHandler):
    def handle(self):
        connection = self.request
        supervisor = self.server.supervisor
        connection.settimeout(2)
        try:
            if supervisor.peer_uid(connection) != supervisor.coordinator_uid:
                write_frame(connection, {"state": "denied", "reason": "Local dispatch requires the Coordinator UID"})
                return
            write_frame(connection, {"state": "ready"})
            request = read_frame(connection, MAX_FRAME, 2)
            operation = request.get("operation")
            if operation == "submit":
                response = supervisor.submit(connection, {k: v for k, v in request.items() if k != "operation"})
            else:
                response = observe(supervisor, request)
            write_frame(connection, response)
        except (ValueError, OSError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "Local dispatch I/O error"
            try:
                write_frame(connection, {"state": "error", "reason": reason[:4096]})
            except OSError:
                pass


class LocalService(socketserver.UnixStreamServer):
    """One private supervisor, one bounded request at a time, separate worker thread."""

    def __init__(self, endpoint: Path, supervisor, *, socket_mode=0o660):
        self.supervisor = supervisor
        super().__init__(str(endpoint), LocalRequestHandler)
        # The socket must be reachable by both accounts. SO_PEERCRED controls admission.
        try:
            endpoint.chmod(socket_mode)
        except OSError:
            self.server_close()
            raise
