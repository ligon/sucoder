"""Materialize the local checkout of a versioned SuCoder project manifest."""

from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Mapping
from urllib.parse import urlsplit

import yaml

from .project_workspace import publish_directory


# Names are also single, literal root-relative Git exclude patterns.
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_COMMIT = re.compile(r"(?:[a-fA-F0-9]{40}|[a-fA-F0-9]{64})\Z")
_RESERVED = {"project.yaml", "AGENTS.md", "CLAUDE.md", "README.org", "skills", "ledgers",
             "transcripts", "handoffs", "wiki", "scratch"}
_BEGIN = b"# BEGIN sucoder project member links\n"
_END = b"# END sucoder project member links\n"


class _ManifestLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("Duplicate key in project.yaml")
        return mapping


def _url_protocol(url: str) -> str:
    if any(ord(char) < 33 or ord(char) == 127 for char in url) or url.startswith("-"):
        raise ValueError("Invalid project clone URL")
    parsed = urlsplit(url)
    if parsed.scheme in ("https", "ssh") and parsed.hostname and parsed.path:
        if parsed.password or parsed.query or parsed.fragment or (
                parsed.scheme == "https" and parsed.username):
            raise ValueError("Use a clone URL without embedded credentials or parameters")
        return parsed.scheme
    if parsed.scheme == "file" and parsed.netloc in ("", "localhost") and parsed.path.startswith("/"):
        return "file"
    if re.fullmatch(r"[\w.-]+@[\w.-]+:[\w./-]+", url):
        return "ssh"
    raise ValueError("Use an HTTPS, SSH, or absolute file:// project clone URL")


def parse_manifest(data: bytes):
    """Validate project policy and member declarations without resolving any repositories."""
    try:
        document = yaml.load(data, Loader=_ManifestLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid project.yaml: " + str(exc)) from exc
    if (not isinstance(document, dict) or set(document) - {"messaging"} != {"version", "repos"}
            or type(document["version"]) is not int or document["version"] != 1
            or not isinstance(document["repos"], dict)):
        raise ValueError("project.yaml requires version: 1 and a repos mapping")
    if type(document.get("messaging", True)) is not bool:
        raise ValueError("messaging in project.yaml must be a boolean")
    members = document["repos"]
    for name, spec in members.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in _RESERVED:
            raise ValueError(f"Invalid or reserved project member name: {name!r}")
        if (not isinstance(spec, dict) or set(spec) - {"commit"} not in ({"url"}, {"mirror"})
                or not all(isinstance(value, str) and value for value in spec.values())):
            raise ValueError(f"{name} requires one mirror or URL, with an optional commit")
        if "mirror" in spec and not _NAME.fullmatch(spec["mirror"]):
            raise ValueError(f"Invalid mirror name in {name}")
        if "url" in spec:
            _url_protocol(spec["url"])
        if "commit" in spec and not _COMMIT.fullmatch(spec["commit"]):
            raise ValueError(f"{name} requires a full Git commit ID")
    return document


def _read_manifest(data: bytes):
    return parse_manifest(data)["repos"]


def _git(repo, *args, protocol=""):
    # Like dispatch._git, isolate the project from an enclosing Git command.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_ALLOW_PROTOCOL=protocol, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0",
               GIT_TERMINAL_PROMPT="0", GIT_LITERAL_PATHSPECS="1")
    command = ["git", "--no-replace-objects", "-c", "core.hooksPath=/dev/null",
               "-c", "core.fsmonitor=false", "-C", str(repo), *map(str, args)]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, text=True, check=False)
    if result.returncode:
        raise ValueError("Project Git operation failed: " + result.stderr.strip())
    return result.stdout.rstrip("\n")


def _checkout(path: Path) -> Path:
    path = path.resolve(strict=True)
    if Path(_git(path, "rev-parse", "--show-toplevel")).resolve() != path:
        raise ValueError(f"Expected a Git checkout at {path}")
    return path


def _resolve(name, spec, state, mirror_root, mirrors):
    commit = spec.get("commit", "").lower()
    if "mirror" in spec:
        mirror = spec["mirror"]
        source = str(_checkout(Path(mirrors.get(mirror, mirror_root / mirror))))
        if not commit:
            return Path(source)
        protocol = "file"
    else:
        source = spec["url"]
        protocol = _url_protocol(source)

    # A clone rather than a linked worktree keeps the source repository's refs,
    # index and checkout untouched. Keep editable sources at normal paths for
    # multiple projects and for harnesses which exclude Git administration data.
    if commit:
        pins = mirror_root / ".sucoder-project-pins"
        pins.mkdir(mode=0o700, parents=True, exist_ok=True)
        key = hashlib.sha256("\0".join((str(state), name, source, commit)).encode()).hexdigest()
        target = pins / key
    else:
        target = Path(mirrors.get(name, mirror_root / name))
        target.parent.mkdir(parents=True, exist_ok=True)
    if not os.path.lexists(target):
        with tempfile.TemporaryDirectory(prefix=".sucoder-clone-", dir=target.parent) as staging:
            working = Path(staging) / "checkout"
            if commit:
                object_format = "sha256" if len(commit) == 64 else "sha1"
                _git(staging, "init", "--quiet", "--template=", "--object-format=" + object_format,
                     working)
                _git(working, "remote", "add", "origin", source)
                _git(working, "fetch", "--quiet", "--no-tags", "--no-recurse-submodules",
                     "origin", commit, protocol=protocol)
                _git(working, "checkout", "--quiet", "--detach", commit)
            else:
                _git(staging, "clone", "--quiet", "--template=", "--no-hardlinks", "--",
                     source, working, protocol=protocol)
            # If another creator won the race, inspect its checkout below.
            publish_directory(working, target)
    resolved = _checkout(target)
    if "origin" not in _git(resolved, "remote").splitlines() or (
            _git(resolved, "config", "--local", "--get", "remote.origin.url") != source):
        raise ValueError(f"Existing checkout at {target} has a different origin; "
                         "select it explicitly with mirror or use another member name")
    if commit and (_git(resolved, "rev-parse", "HEAD") != commit or
                   _git(resolved, "status", "--porcelain", "--untracked-files=all",
                        "--ignore-submodules=none")):
        raise ValueError(f"Pinned checkout for {name} has moved or has local edits: {target}")
    return resolved


def _same_link(path: Path, owner: Path) -> bool:
    return (path.is_symlink() and owner.is_symlink() and
            os.path.samestat(path.lstat(), owner.lstat()))


def _excludes(root: Path, names):
    # The project is a standalone clone. Preserve user exclusions around our block.
    path = root / _git(root, "rev-parse", "--git-path", "info/exclude")
    if path.is_symlink() or path.parent.is_symlink() or (
            path.exists() and not path.is_file()):
        raise ValueError(f"Refusing to change a non-regular project exclude file: {path}")
    before = path.read_bytes() if path.exists() else b""
    if _BEGIN in before or _END in before:
        start, marker, rest = before.partition(_BEGIN)
        _, end, tail = rest.partition(_END)
        if not marker or not end or _BEGIN in rest or _END in start + tail:
            raise ValueError(f"Malformed SuCoder project exclude block in {path}")
    else:
        start, tail = before, b""
        if start and not start.endswith(b"\n"):
            start += b"\n"
    block = _BEGIN + b"".join(b"/" + n.encode() + b"\n" for n in sorted(names)) + _END
    after = start + block + tail
    if before != after:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(after)
            os.fchmod(out.fileno(), 0o660)
        os.replace(out.name, path)


def _prune_generations(state, active):
    # Each generation contains only our symlinks. Never descend through links
    # or remove foreign content, checkout directories, or member data.
    for generation in state.glob("bindings-*"):
        if generation.name == active or generation.is_symlink() or not generation.is_dir():
            continue
        entries = list(generation.iterdir())
        if all(link.is_symlink() for link in entries):
            for link in entries:
                link.unlink()
            generation.rmdir()


def _apply(root, mirror_root, mirrors, state):
    manifest = root / "project.yaml"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Expected a regular project.yaml in the project root")
    raw = manifest.read_bytes()
    members = _read_manifest(raw)
    owners = state / "links"
    owners.mkdir(mode=0o770, exist_ok=True)
    current = state / "current"
    previous = {p.name: Path(os.readlink(p)) for p in current.iterdir()} if current.exists() else {}
    old_names = {p.name for p in owners.iterdir()}
    for name in set(members) | old_names:
        public = root / name
        if name in members and os.path.lexists(public) and not _same_link(public, owners / name):
            raise ValueError(f"Member path is occupied by an unmanaged entry: {public}")
        if (name in members or _same_link(public, owners / name)) and _git(root, "ls-files", "--", name):
            raise ValueError(f"Member path is tracked by the project: {public}")
    targets = {name: _resolve(name, spec, state, mirror_root, mirrors)
               for name, spec in members.items()}
    # Recheck after a potentially lengthy clone, inside the apply lock.
    if manifest.read_bytes() != raw:
        raise ValueError("project.yaml changed during apply; retry with its new contents")
    # During a membership change the old public entries remain visible until
    # the pointer switch. Keep both sets out of Git through that transition.
    _excludes(root, set(targets) | old_names)
    for name in targets:
        public, owner = root / name, owners / name
        if not owner.is_symlink():
            owner.symlink_to(os.path.relpath(current / name, root))
        if not _same_link(public, owner):
            # Hard-link the symlink inode without following it. This claims a
            # free name atomically and later distinguishes an identical-looking
            # user replacement from the link we installed.
            os.link(owner, public, follow_symlinks=False)
    if targets != previous or not current.is_symlink():
        # Replacing this one pointer publishes the resolved set. Preparation
        # failures therefore cannot invalidate working member links.
        generation = Path(tempfile.mkdtemp(prefix="bindings-", dir=state))
        for name, target in targets.items():
            (generation / name).symlink_to(target)
        generation.chmod(0o2770)
        pending = generation / ".activate"
        pending.symlink_to(generation.name)
        os.replace(pending, current)
    for owner in owners.iterdir():
        if owner.name not in targets:
            public = root / owner.name
            if _same_link(public, owner):
                public.unlink()
            owner.unlink()
    if old_names - targets.keys():
        _excludes(root, targets)
    _prune_generations(state, os.readlink(current))
    return list(targets.values())


def apply_project(root: Path, mirror_root: Path, mirrors: Mapping[str, Path]) -> list[Path]:
    """Reconcile local member links under root and return their resolved targets."""
    root = _checkout(root)
    git_dir = Path(_git(root, "rev-parse", "--absolute-git-dir"))
    if git_dir != root / ".git" or git_dir.is_symlink():
        raise ValueError("Use a standalone agent project checkout: linked project worktrees "
                         "share Git exclusions and cannot isolate member links")
    state = git_dir / "sucoder-project"
    state.mkdir(mode=0o770, exist_ok=True)
    fd = os.open(state, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another project apply is active; retry after it completes") from exc
        return _apply(root, mirror_root, mirrors, state)
    finally:
        os.close(fd)
