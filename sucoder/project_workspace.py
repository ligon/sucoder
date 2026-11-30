"""Create a local agent project from the packaged template."""

import ctypes
import errno
import fcntl
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import tempfile


_TEMPLATE = Path(__file__).parent / "templates" / "project"


def share_project_directory(directory: int) -> None:
    """Set group inheritance on an open project directory (Linux POSIX ACLs)."""
    if stat.S_IMODE(os.fstat(directory).st_mode) != 0o2770:
        os.fchmod(directory, 0o2770)
    # The default ACL supplies group write even for an editor with umask 022.
    # Linux posix_acl_xattr_header/version and entries USER_OBJ, GROUP_OBJ, OTHER.
    # Keep any default ACL already installed by the operator.
    attr = "system.posix_acl_default"
    if attr not in os.listxattr(directory):
        acl = struct.pack("<I", 2) + b"".join(
            struct.pack("<HHI", tag, access, 0xffffffff)
            for tag, access in ((1, 7), (4, 7), (32, 0))
        )
        os.setxattr(directory, attr, acl)


def publish_directory(staging: Path, target: Path) -> bool:
    """Publish a finished directory on Linux without replacing even an empty one."""
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        rename = libc.renameat2
    except AttributeError as exc:
        raise OSError(errno.ENOSYS, "Atomic project creation requires renameat2") from exc
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    # Use AT_FDCWD for both paths, with the RENAME_NOREPLACE flag.
    if rename(-100, os.fsencode(staging), -100, os.fsencode(target), 1) == 0:
        return True
    error = ctypes.get_errno()
    if error == errno.EEXIST:
        return False
    raise OSError(error, os.strerror(error), str(target))


def open_project(projects_root: Path, name: str) -> Path:
    """Create an initialized repository or return an existing project unchanged.

    Called as the agent. Serialize initializers and publish the entire template
    in one rename so a failed first commit never leaves a half-created project.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("Project name must be one component of letters, digits, dots, dashes or underscores")
    projects_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = projects_root / (name + "_agent")
    directory = os.open(projects_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        share_project_directory(directory)
        if os.path.lexists(root):
            manifest = root / "project.yaml"
            if (root.is_symlink() or not (root / ".git").exists()
                    or manifest.is_symlink() or not manifest.is_file()):
                raise ValueError(f"Existing path is not a SuCoder project: {root}")
            return root

        with tempfile.TemporaryDirectory(dir=projects_root, prefix=".project-") as tmp:
            staging = Path(tmp)
            # mkdtemp deliberately starts at 0700. Its default ACL and group
            # are inherited from projects_root; open it to the group at publish.
            for source in _TEMPLATE.rglob("*"):
                dest = staging / source.relative_to(_TEMPLATE)
                if source.is_dir():
                    dest.mkdir()
                else:
                    dest.write_text(source.read_text(encoding="utf-8").replace("@PROJECT@", name),
                                    encoding="utf-8")
            (staging / "CLAUDE.md").symlink_to("AGENTS.md")
            # Commands may be invoked from another repository or a Git hook.
            # Keep its Git directory, work tree and index out of the new repo.
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            commands = [
                ["init", "--quiet", "--shared=0660", "--template=", "-b", "main"],
                ["add", "--force", "--", "."],
                ["-c", "user.name=SuCoder", "-c", "user.email=sucoder@localhost",
                 "commit", "--quiet", "--no-gpg-sign", "-m", f"Initialize {name} agent project"],
            ]
            for args in commands:
                proc = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args],
                                      cwd=staging, env=env, text=True, capture_output=True)
                if proc.returncode:
                    raise ValueError(f"Could not initialize {name}: {proc.stderr.strip()}")
            staging.chmod(0o2770)
            if not publish_directory(staging, root):
                raise ValueError(f"Project path appeared during initialization: {root}")
        return root
    finally:
        os.close(directory)
