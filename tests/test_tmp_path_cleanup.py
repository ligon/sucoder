"""Tests that strip directory permissions must not leak pytest garbage (issue 163)."""

from __future__ import annotations

import os
import stat

import pytest
from _pytest.pathlib import rm_rf

from tests.conftest import restore_owner_access

pytestmark = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")


def _mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


def test_rm_rf_cannot_remove_a_read_only_canonical_without_the_restore(tmp_path):
    """The failure the fixture exists for, as pytest's own cleanup meets it.

    ``canonical`` holds only a directory. When ``rm_rf`` cannot unlink a
    file, pytest's error handler makes every parent writable and retries,
    so a file in ``canonical`` rescues the whole tree whenever the scan
    reaches it before ``.git``. That order depends on the filesystem; with
    no file in ``canonical`` the failure does not.
    """
    canonical = tmp_path / "doomed" / "canonical"
    (canonical / ".git" / "objects").mkdir(parents=True)
    canonical.chmod(0o555)

    with pytest.raises(PermissionError):
        rm_rf(tmp_path / "doomed")
    assert canonical.exists()


def test_restore_owner_access_lets_rm_rf_remove_the_whole_tree(tmp_path):
    tree = tmp_path / "tree"
    canonical = tree / "canonical"
    (canonical / ".git" / "objects").mkdir(parents=True)
    (canonical / ".git" / "objects" / "ab").write_text("o")
    (canonical / ".git" / "objects" / "ab").chmod(0o444)
    (canonical / "README.md").write_text("hi\n")
    locked = tree / "outer" / "locked"
    locked.mkdir(parents=True)
    (locked / "inside").write_text("x")
    locked.chmod(0o000)          # unlistable, inside a directory that is
    (tree / "outer").chmod(0o555)  # itself unwritable
    canonical.chmod(0o555)

    restore_owner_access(tree)

    assert _mode(canonical) & stat.S_IRWXU == stat.S_IRWXU
    assert _mode(locked) & stat.S_IRWXU == stat.S_IRWXU
    assert _mode(canonical / ".git" / "objects" / "ab") == 0o444, "file modes are left alone"
    rm_rf(tree)
    assert not tree.exists()


def test_restore_owner_access_does_not_follow_symlinks_out_of_the_tree(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.chmod(0o555)
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "link").symlink_to(outside, target_is_directory=True)

    try:
        restore_owner_access(tree)
        assert _mode(outside) == 0o555
    finally:
        outside.chmod(0o755)


def test_restore_owner_access_restores_the_root_itself(tmp_path):
    root = tmp_path / "root"
    (root / "child").mkdir(parents=True)
    root.chmod(0o500)

    restore_owner_access(root)

    assert _mode(root) & stat.S_IRWXU == stat.S_IRWXU


def test_the_teardown_hook_sees_tmp_path_for_a_test_that_did_not_ask_for_it(request):
    """The hook finds the path in ``item.funcargs``; the autouse
    ``_private_sent_log`` puts ``tmp_path`` there for every test."""
    assert "tmp_path" in request.node.funcargs
