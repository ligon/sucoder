"""Descriptor placement inspection never stats a shared descriptor target."""
import errno
import os
from types import SimpleNamespace

import pytest

from sucoder import codex_state_runner as runner, dispatch_worker as worker


def _proc(tmp_path):
    process = tmp_path / "123"
    (process / "fd").mkdir(parents=True)
    (process / "fdinfo").mkdir()
    (process / "mountinfo").write_text(
        "10 1 0:1 / /shared rw - nfs4 server:/shared rw\n"
        "20 1 8:1 / /local/job123 rw - ext4 /dev/sda rw\n")
    return process


def test_mount_evidence_does_not_follow_inaccessible_database(tmp_path, monkeypatch):
    process = _proc(tmp_path)
    (process / "fd" / "7").symlink_to("/shared/stalled/state.sqlite-wal")
    (process / "fdinfo" / "7").write_text("pos:\t0\nflags:\t0100002\nmnt_id:\t10\n")
    original_stat = runner.os.stat
    def refuse_stat(*args, **kwargs):
        if str(args[0]).startswith(str(process / "fd")):
            raise AssertionError("descriptor target stat would block on shared I/O")
        return original_stat(*args, **kwargs)
    monkeypatch.setattr(runner.os, "stat", refuse_stat)
    records = runner.inspect_file_mounts([123], str(tmp_path))
    assert records == [{"pid": 123, "fd": "7", "path": "/shared/stalled/state.sqlite-wal",
                        "mount_id": "10", "flags": 0o100002,
                        "filesystem": "nfs4", "mountpoint": "/shared"}]


def test_disappearing_descriptor_and_process_are_races(tmp_path):
    process = _proc(tmp_path)
    (process / "fd" / "7").symlink_to("/local/job123/state.sqlite")
    assert runner.inspect_file_mounts([123, 999], str(tmp_path)) == []


def test_unknown_mount_is_explicit_not_assumed_local(tmp_path):
    process = _proc(tmp_path)
    (process / "fd" / "7").symlink_to("/mystery/state.sqlite")
    (process / "fdinfo" / "7").write_text("flags:\t02\nmnt_id:\t99\n")
    assert runner.inspect_file_mounts([123], str(tmp_path))[0]["filesystem"] is None


def test_unreadable_owned_metadata_remains_failure(tmp_path, monkeypatch):
    _proc(tmp_path)
    original = runner.os.listdir
    def deny(path):
        if str(path).endswith("123/fd"):
            raise PermissionError(errno.EACCES, "denied")
        return original(path)
    monkeypatch.setattr(runner.os, "listdir", deny)
    with pytest.raises(PermissionError):
        runner.inspect_file_mounts([123], str(tmp_path))


@pytest.mark.parametrize("flags", [os.O_RDONLY, os.O_RDONLY | os.O_DIRECTORY])
def test_database_named_directories_are_neither_misplaced_nor_database_evidence(tmp_path, monkeypatch, flags):
    root = tmp_path / "job"
    root.mkdir()
    outside, inside = tmp_path / "KEGG.db", root / "empty.sqlite3-wal"
    outside.mkdir()
    inside.mkdir()
    file = outside / "cache.db"
    file.touch()
    child = SimpleNamespace(pid=os.getpid())
    fds = [os.open(path, flags) for path in (outside, inside)]
    try:
        with file.open("rb") as stream:
            owned = fds + [stream.fileno()]
            records = [row for row in runner.inspect_file_mounts([child.pid]) if int(row["fd"]) in owned]
            assert len(records) == 3
            for row in records:
                row["filesystem"] = "ext4" if row["path"] == str(inside) else "lustre"
            mounts = SimpleNamespace(descendants=lambda pid: [], inspect_file_mounts=lambda *a, **k: records)

            def no_stat(*args, **kwargs):
                raise AssertionError("must not stat a descriptor target")

            with monkeypatch.context() as guard:
                guard.setattr(os, "stat", no_stat)
                result = worker.inspect_placement(child, mounts, str(root), str(root))
            assert result["misplaced"] == [str(file)]
            assert result["databases"] == result["observed"] == []
    finally:
        for fd in fds:
            os.close(fd)


def test_fd_reused_for_an_unrelated_directory_cannot_hide_a_database(tmp_path):
    file = tmp_path / "outside.db"
    file.touch()
    child = SimpleNamespace(pid=os.getpid())
    with file.open("rb") as stream:
        row, = [r for r in runner.inspect_file_mounts([child.pid]) if int(r["fd"]) == stream.fileno()]
        fd = os.open(tmp_path, os.O_RDONLY)
        try:
            os.dup2(fd, stream.fileno())
            mounts = SimpleNamespace(descendants=lambda pid: [], inspect_file_mounts=lambda *a, **k: [row])
            result = worker.inspect_placement(child, mounts, str(tmp_path / "job"), str(tmp_path / "home"))
            assert result["misplaced"] == [str(file)]
        finally:
            os.close(fd)
