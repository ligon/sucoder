"""Shared fixtures.

Keeps process-global caches from leaking between tests: they are keyed by
socket path, and a test that reuses a path would otherwise inherit another
test's verdict.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest


def pytest_configure(config):
    """Run the suite under umask 022, as CI does.

    Fixtures create directories and files with default modes (``Path.mkdir()``,
    ``write_text``), and the code under test rightly refuses group-writable
    state: the runner refuses a durable root that is ``0770``, ``ssh -G``
    refuses a group-writable config, and the timer tests assert the ``0755``
    they asked for.  An account whose umask is 0007 (the shared-mirror
    convention, ``CommandExecutor.default_umask``) failed 48 such tests here
    (2026-11-12) without any code defect.  Tests about umask set it themselves.
    """
    os.umask(0o022)


def restore_owner_access(root: Path) -> None:
    """Give the owner rwx on every directory under ``root`` (and ``root``).

    Tests strip owner-write from directories to mimic a non-owner agent
    (``build_manager``'s read-only ``canonical``).  Left that way, pytest's
    ``rm_rf`` cannot empty them when it retires an old base temp: it raises
    ``PermissionError`` partway, swallows it, and leaves the rest of the tree
    as ``garbage-*`` to fail again on every later run (issue 163; 13 GB on
    vantage, 2026-11-30).  Only rmdir/unlink need fixing, so files keep their
    modes.  Symlinks are never followed: a link to a directory outside
    ``root`` must not have its target's mode changed.
    """
    def grant(path: str) -> None:
        try:
            mode = os.lstat(path).st_mode
            if stat.S_ISDIR(mode) and mode & stat.S_IRWXU != stat.S_IRWXU:
                os.chmod(path, mode | stat.S_IRWXU)
        except OSError:
            pass

    grant(str(root))
    # Top-down, so each child is granted before os.walk lists it.
    for directory, subdirectories, _files in os.walk(root):
        for name in subdirectories:
            grant(os.path.join(directory, name))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item):
    """Undo any test's permission stripping under its ``tmp_path``.

    A hook wrapper, not an autouse fixture: the code after ``yield`` runs once
    every fixture is finalized, so ``monkeypatch`` has already put back any
    ``os.stat``/``os.lstat`` a test replaced.  (Autouse fixtures are set up in
    name order, so a fixture here could be torn down while another autouse
    fixture's ``monkeypatch`` is still active.)
    """
    path = getattr(item, "funcargs", {}).get("tmp_path")
    yield
    if path is not None:
        restore_owner_access(path)


@pytest.fixture(autouse=True)
def _clear_tunnel_caches():
    from sucoder import tunnel

    tunnel._VERIFIED.clear()
    yield
    tunnel._VERIFIED.clear()


@pytest.fixture(autouse=True)
def _private_sent_log(tmp_path, monkeypatch):
    """``message`` appends every delivery to ``~/.sucoder/sent.jsonl``; no
    test may write the real one.  A test of the default path restores
    ``replies.default_sent_log_path`` under its own temporary HOME."""
    from sucoder import replies

    monkeypatch.setattr(replies, "sent_log_path", lambda: tmp_path / "sent-log" / "sent.jsonl")


@pytest.fixture
def foreign_sucoder(tmp_path, monkeypatch):
    """Put another, unimportable ``sucoder`` first on child Pythons' path.

    It stands in for the copy a child finds on its own -- an older installed
    one, or a checkout in its working directory -- even where CI installs the
    package under test.  A child that imports it fails, so a test passing
    with this fixture shows the child imported this process's package
    (sucoder/child_python.py).
    """
    directory = tmp_path / "foreign-sucoder"
    (directory / "sucoder").mkdir(parents=True)
    (directory / "sucoder" / "__init__.py").write_text('raise ImportError("foreign sucoder imported")\n')
    inherited = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(directory) + (os.pathsep + inherited if inherited else ""))
    return directory


#: Set by the privileged CI job, where the root-only tests must run (issue 166).
REQUIRE_PRIVILEGED = "SUCODER_REQUIRE_PRIVILEGED_TESTS"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Report a skipped test as failed when the privileged job requires it to run.

    The root-only tests skip themselves elsewhere, by ``skipif`` at setup or
    ``pytest.skip`` in the body. In that job a skip would turn the check into
    a silent pass, so either form fails instead.
    """
    outcome = yield
    report = outcome.get_result()
    if os.environ.get(REQUIRE_PRIVILEGED) and report.skipped and not hasattr(report, "wasxfail"):
        report.outcome = "failed"
        report.longrepr = "skipped where %s requires it to run: %s" % (REQUIRE_PRIVILEGED, report.longrepr)
