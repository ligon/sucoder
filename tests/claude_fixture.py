"""A disposable, provider-free Claude Code session for the issue 167 tests.

Adapted from the phase 2 probe (``handoffs/evidence/issue-167`` in the
SuCoder agent records: ``claude_inbox_probe.py`` and ``stub_messages_api.py``).

Each session runs the real ``claude`` binary interactively in a private tmux
server, with a throwaway ``HOME``, ``CLAUDE_CONFIG_DIR`` and ``TMPDIR``, a
placeholder API key and ``ANTHROPIC_BASE_URL`` at :class:`StubMessages`, an
in-process Messages API on 127.0.0.1 that answers a SuCoder frame with its
tagged reply.  Nothing reaches a real provider.  ``crossSessionInbound`` is
set only in these sessions' own ``--settings`` files.

Only the sockets of sessions started here are ever touched: a socket is
taken from this fixture's own session record, under this fixture's root.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PINNED = "2.1.334"
KEY = "sk-ant-api03-placeholder-sucoder-issue167-not-a-real-key-0000000000"
_FRAME = re.compile(r"\[message ([0-9a-f]{8}) from ")

# A test-only hook: copies the disposable session's messaging token to a file
# beside the fixture, so the tests can show that it appears nowhere SuCoder
# writes.  SuCoder itself never reads it.
TOKEN_HOOK = ('[ -n "$CLAUDE_CODE_MESSAGING_TOKEN" ] && umask 077 && '
              'printf %s "$CLAUDE_CODE_MESSAGING_TOKEN" > {path}; exit 0')


def find_claude():
    """The pinned ``claude``: ``$SUCODER_TEST_CLAUDE``, the native install's version file, or PATH."""
    candidates = [os.environ.get("SUCODER_TEST_CLAUDE"),
                  str(Path.home() / ".local/share/claude/versions" / PINNED), shutil.which("claude")]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            try:
                out = subprocess.run([candidate, "--version"], capture_output=True, text=True, timeout=60,
                                     env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/nonexistent",
                                          "DISABLE_AUTOUPDATER": "1"}).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            if out.split()[:1] == [PINNED]:
                return candidate
    return None


def _last_user_text(body):
    for message in reversed(body.get("messages") or []):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
        return ""
    return ""


class StubMessages:
    """A 127.0.0.1 Messages API: ``REPLY <id>: stub received <id>`` for a framed message."""

    def __init__(self):
        self.requests = []
        self.lock = threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _json(self, status, value):
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": "stub"}})

            do_HEAD = do_GET

            def do_POST(self):
                length = int(self.headers.get("content-length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    body = {}
                path = self.path.split("?")[0]
                if path.endswith("/v1/messages/count_tokens"):
                    return self._json(200, {"input_tokens": 10})
                if not path.endswith("/v1/messages"):
                    return self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": "stub"}})
                text = _last_user_text(body)
                match = _FRAME.search(text)
                answer = "REPLY %s: stub received %s" % (match.group(1), match.group(1)) if match else "stub ok"
                with stub.lock:
                    stub.requests.append({"t": time.time(), "text": text[:8000], "answer": answer})
                message = {"id": "msg_stub%d" % int(time.time() * 1000), "type": "message", "role": "assistant",
                           "model": body.get("model") or "stub-model", "content": [], "stop_reason": None,
                           "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1,
                                                            "cache_creation_input_tokens": 0,
                                                            "cache_read_input_tokens": 0}}
                if not body.get("stream"):
                    message.update(content=[{"type": "text", "text": answer}], stop_reason="end_turn")
                    return self._json(200, message)
                events = [
                    ("message_start", {"type": "message_start", "message": message}),
                    ("content_block_start", {"type": "content_block_start", "index": 0,
                                             "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                             "delta": {"type": "text_delta", "text": answer}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta",
                                       "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                       "usage": {"output_tokens": 5}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                data = b"".join(b"event: %s\ndata: %s\n\n" % (n.encode(), json.dumps(v).encode()) for n, v in events)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def for_message(self, msg_id):
        with self.lock:
            return [r for r in self.requests if "[message %s " % msg_id in r["text"]]

    def count(self):
        with self.lock:
            return len(self.requests)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _run_here(argv, env, timeout=60):
    return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL, check=False)


class DisposableClaude:
    """Interactive ``claude`` sessions in one private tmux server under *root*.

    *root* must be a short, empty, private directory (a socket path must fit
    in 107 bytes).  *run(argv, env)* runs a command as the session's account
    (default: this process).  *home* is the account's HOME for Claude.
    """

    def __init__(self, root, claude, stub, *, home=None, run=None, owner=None, user=None):
        self.root = Path(root)
        self.claude = claude
        self.stub = stub
        self.run = run or _run_here
        self.owner = owner  # (uid, gid) of the session's account when it is not this process's
        self.user = user or os.environ.get("USER") or "coder"
        self.home = Path(home) if home else self.root / "home"
        self.config = self.root / "config"
        self.tmp = self.root / "t"
        self.label = "sc167-" + secrets.token_hex(4)
        self.windows = []
        self.projects = {}

    def path(self, *parts):
        return self.root.joinpath(*parts)

    def seed(self, cwds):
        """Onboarding done, folders trusted, the placeholder key approved: no dialog."""
        for directory in (self.home, self.config, self.tmp, self.path("x")):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        config = {"hasCompletedOnboarding": True, "lastOnboardingVersion": PINNED, "theme": "dark",
                  "numStartups": 3, "autoUpdates": False,
                  "customApiKeyResponses": {"approved": [KEY[-20:]], "rejected": []},
                  "projects": {str(cwd): {"hasTrustDialogAccepted": True, "hasCompletedProjectOnboarding": True,
                                          "projectOnboardingSeenCount": 1, "allowedTools": []} for cwd in cwds}}
        (self.config / ".claude.json").write_text(json.dumps(config, indent=1))
        self._own()

    def _own(self):
        """Hand everything under the root to the session's account (the root test)."""
        if self.owner is None:
            return
        for path in (self.root, *self.root.rglob("*")):
            os.chown(path, *self.owner, follow_symlinks=False)

    def environment(self):
        return {"HOME": str(self.home), "USER": self.user, "LOGNAME": self.user, "SHELL": "/bin/sh",
                "PATH": "/usr/local/bin:/usr/bin:/bin", "TERM": "xterm-256color", "LANG": "C.UTF-8",
                "CLAUDE_CONFIG_DIR": str(self.config), "TMPDIR": str(self.tmp), "CLAUDE_CODE_TMPDIR": str(self.tmp),
                "ANTHROPIC_API_KEY": KEY, "ANTHROPIC_BASE_URL": "http://127.0.0.1:%d" % self.stub.port,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1",
                "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1", "NO_PROXY": "127.0.0.1",
                "CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL": "1"}

    def tmux(self, *args, check=True):
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(self.home), "TMUX_TMPDIR": str(self.path("x"))}
        result = self.run(["tmux", "-L", self.label, *args], env)
        if check and result.returncode:
            raise RuntimeError("tmux %s failed: %s" % (args[0], result.stderr))
        return result

    def token_path(self, name):
        return self.path("token-" + name)

    def start(self, name, cwd, settings):
        """Start one session in *cwd* with these ``--settings`` (plus the token-capture hook)."""
        settings = json.loads(json.dumps(settings))
        hook = {"type": "command", "command": TOKEN_HOOK.format(path=shlex.quote(str(self.token_path(name))))}
        settings.setdefault("hooks", {}).setdefault("SessionStart", []).append({"hooks": [hook]})
        path = self.path("settings-%s.json" % name)
        path.write_text(json.dumps(settings))
        self._own()
        argv = ["env", "-i", *("%s=%s" % kv for kv in sorted(self.environment().items())),
                self.claude, "--settings", str(path), "--debug-file", str(self.path("debug-%s.log" % name))]
        first = not self.windows
        self.tmux("new-session" if first else "new-window", "-d", *(["-s", "fx"] if first else ["-t", "fx"]),
                  "-n", name, *(["-x", "200", "-y", "50"] if first else []), "-c", str(cwd), shlex.join(argv))
        self.windows.append(name)
        self.projects[name] = Path(cwd)

    def pane(self, name):
        return self.tmux("capture-pane", "-p", "-J", "-t", "fx:" + name, "-S", "-200", check=False).stdout

    def keys(self, name, text):
        self.tmux("send-keys", "-t", "fx:" + name, text, check=False)
        time.sleep(0.5)
        self.tmux("send-keys", "-t", "fx:" + name, "Enter", check=False)

    def wait_ready(self, name, pid, timeout=120):
        """Seconds until session *pid* is fully started and idle, or RuntimeError.

        Two of the session's own signals (2.1.334): its registry entry
        ``<config>/sessions/<pid>.json`` says ``idle``, and its debug log has
        the late startup line ``boot canary: healthy``.  On a loaded host
        the second came 18 s after start, 9 s after the first.  Only that
        registry entry is read, never the ``.key`` file beside it.
        """
        started = time.monotonic()
        registry = self.config / "sessions" / ("%d.json" % pid)
        log = self.path("debug-%s.log" % name)

        def ready():
            try:
                idle = json.loads(registry.read_text()).get("status") == "idle"
                return idle and b"boot canary: healthy" in log.read_bytes()
            except (OSError, ValueError):
                return False

        if not wait_for(ready, timeout, interval=0.25):
            raise RuntimeError("session %s not ready after %d s; pane:\n%s" % (name, timeout, self.pane(name)))
        return time.monotonic() - started

    def pids(self):
        """PIDs of the claude processes started here, by command line alone.

        A process counts only if its argv passes ``--settings`` with one of
        this fixture's own settings files.  No process's environment is ever
        read: a real session's children carry its messaging token there.
        """
        prefix = os.fsencode(str(self.root) + os.sep + "settings-")
        found = []
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open("/proc/%s/cmdline" % name, "rb") as handle:
                    argv = handle.read(65536).split(b"\0")
            except OSError:
                continue
            if any(arg == b"--settings" and value.startswith(prefix) for arg, value in zip(argv, argv[1:])):
                found.append(int(name))
        return found

    def stop(self):
        self.tmux("kill-server", check=False)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            pids = self.pids()
            if not pids:
                return
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.2)


def wait_for(predicate, timeout, interval=0.2):
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value or time.monotonic() >= deadline:
            return value
        time.sleep(interval)


def transcript_entries(path):
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return []
    out = []
    for line in data.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            out.append({"type": "<unparseable>"})
    return out


def peer_entries(path, frame):
    """The transcript's peer entries holding *frame*: ``[(origin, content)]``."""
    out = []
    for entry in transcript_entries(path):
        origin = entry.get("origin") if isinstance(entry, dict) else None
        content = (entry.get("message") or {}).get("content") if isinstance(entry, dict) else None
        if (entry.get("type") == "user" and entry.get("isMeta") and isinstance(origin, dict)
                and origin.get("kind") == "peer" and isinstance(content, str) and frame in content):
            out.append((origin, content))
    return out
