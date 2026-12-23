"""Project member links in real standalone Git checkouts."""

import fcntl
import os
from pathlib import Path
import subprocess

import pytest
import yaml

from sucoder import project_bindings as bindings


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def repo(path):
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "user.name", "Test")
    git(path, "config", "user.email", "test@example.invalid")
    (path / "file").write_text("tracked\n")
    git(path, "add", "file")
    git(path, "commit", "-qm", "initial")
    return path


def manifest(root, **members):
    (root / "project.yaml").write_text(yaml.safe_dump({"version": 1, "repos": members}))


@pytest.fixture
def layout(tmp_path):
    root = repo(tmp_path / "Workspace")
    mirrors = tmp_path / "mirrors"
    mirrors.mkdir()
    source = repo(mirrors / "Source")
    return root, mirrors, source


def test_working_links_preserve_dirty_tree_and_git_visibility(layout):
    root, mirrors, source = layout
    manifest(root, A={"mirror": "Source"}, B={"mirror": "Alias"})
    (source / "file").write_text("dirty")
    git(source, "add", "file")
    (source / "scratch").write_text("wip")
    git(root, "add", "project.yaml")
    git(root, "commit", "-qm", "compose")
    before = git(source, "status", "--porcelain")
    exclude = root / ".git/info/exclude"
    exclude.write_text("# unrelated\n/secret\n")
    for _ in range(2):
        assert bindings.apply_project(root, mirrors, {"Alias": source}) == [source, source]
        assert (root / "A").resolve() == (root / "B").resolve() == source
        assert git(source, "status", "--porcelain") == before
        assert git(root, "status", "--porcelain") == ""
    manifest(root)
    bindings.apply_project(root, mirrors, {})
    assert not os.path.lexists(root / "A")
    assert (source / "scratch").read_text() == "wip"
    assert "/secret\n" in exclude.read_text()
    assert "/A\n" not in exclude.read_text()


@pytest.mark.parametrize("source_type", ["mirror", "url"])
def test_pin_uses_detached_private_clone_and_rejects_later_edits(layout, source_type):
    root, mirrors, source = layout
    pinned = git(source, "rev-parse", "HEAD")
    (source / "file").write_text("later")
    git(source, "commit", "-qam", "advance")
    source_head = git(source, "rev-parse", "HEAD")
    description = {"mirror": "Source"} if source_type == "mirror" else {"url": source.as_uri()}
    manifest(root, Member=dict(description, commit=pinned))
    target, = bindings.apply_project(root, mirrors, {})
    assert target != source
    assert git(target, "rev-parse", "HEAD") == pinned
    assert git(target, "branch", "--show-current") == ""
    (target / "file").write_text("local edit")
    with pytest.raises(ValueError, match="local edits"):
        bindings.apply_project(root, mirrors, {})
    assert (root / "Member" / "file").read_text() == "local edit"
    assert git(source, "rev-parse", "HEAD") == source_head


def test_url_reuse_and_cached_offline_reapply(layout):
    root, mirrors, source = layout
    git(mirrors, "clone", "-q", source.as_uri(), "Tool")
    (mirrors / "Tool" / "file").write_text("unfinished")
    manifest(root, Tool={"url": source.as_uri()}, Second={"url": source.as_uri()})
    cached, reused = bindings.apply_project(root, mirrors, {})
    assert reused == mirrors / "Tool"
    assert cached not in (source, reused)
    (cached / "scratch").write_text("survives")
    source.rename(mirrors / "Moved")
    assert bindings.apply_project(root, mirrors, {}) == [cached, reused]
    assert (cached / "scratch").exists()


def test_failed_apply_preserves_each_old_binding_and_allows_retry(layout):
    root, mirrors, source = layout
    other = repo(mirrors / "Other")
    manifest(root, A={"mirror": "Source"}, B={"mirror": "Source"})
    bindings.apply_project(root, mirrors, {})
    manifest(root, A={"mirror": "Other"}, C={"mirror": "Missing"})
    with pytest.raises((OSError, ValueError)):
        bindings.apply_project(root, mirrors, {})
    assert (root / "A").resolve() == (root / "B").resolve() == source
    assert not os.path.lexists(root / "C")
    manifest(root, A={"mirror": "Other"}, C={"mirror": "Other", "commit": "0" * 40})
    with pytest.raises(ValueError):
        bindings.apply_project(root, mirrors, {})
    assert (root / "A").resolve() == source
    manifest(root, A={"mirror": "Other"})
    bindings.apply_project(root, mirrors, {})
    assert (root / "A").resolve() == other
    assert not os.path.lexists(root / "B")


@pytest.mark.parametrize("kind", ["file", "dir", "broken", "replaced", "tracked_missing"])
def test_preserve_occupied_names(layout, kind):
    root, mirrors, source = layout
    path = root / "Tool"
    manifest(root, Tool={"mirror": "Source"})
    if kind == "file":
        path.write_text("user")
    elif kind == "dir":
        path.mkdir()
    elif kind == "broken":
        path.symlink_to("absent")
    elif kind == "tracked_missing":
        path.write_text("tracked")
        git(root, "add", "Tool")
        path.unlink()
    else:
        bindings.apply_project(root, mirrors, {})
        target = os.readlink(path)
        path.unlink()
        path.symlink_to(target)
    with pytest.raises(ValueError, match="unmanaged|tracked"):
        bindings.apply_project(root, mirrors, {})
    if kind == "tracked_missing":
        assert not os.path.lexists(path)
    else:
        assert os.path.lexists(path)
        if kind == "replaced":
            manifest(root)
            bindings.apply_project(root, mirrors, {})
            assert path.is_symlink()


@pytest.mark.parametrize("enabled", ["true", "false"])
def test_messaging_policy_does_not_change_project_members(layout, enabled):
    root, mirrors, source = layout
    manifest(root, Tool={"mirror": "Source"})
    path = root / "project.yaml"
    path.write_text(path.read_text() + f"messaging: {enabled}\n")
    bindings.apply_project(root, mirrors, {})
    assert (root / "Tool").resolve() == source
    assert not (root / "messaging").exists()


@pytest.mark.parametrize("contents", [
    "version: 1\nrepos: {}\nmessaging: 'false'",
    "version: 1\nrepos: {}\nmessaging: 1",
    "version: 1\nrepos: {}\nmessaging: null",
    "version: 1\nrepos: {}\nmessaging: false\nmessaging: true",
    "version: 1\nrepos: {}\nmessages: false",
    "version: true\nrepos: {}",
    "version: 1\nrepos: []",
    "version: 1\nrepos: {A: {mirror: X}, A: {mirror: Y}}",
    "version: 1\nrepos: {A: {url: 'ext::command'}}",
    "version: 1\nrepos: {A: {mirror: X, url: 'file:///tmp/X'}}",
    "version: 1\nrepos: {A: {mirror: ../X}}",
    "version: 1\nrepos: {A: {mirror: X, commit: main}}",
    "version: 1\nrepos: {skills: {mirror: X}}",
    "version: 1\nrepos: {A: {mirror: X}, A/B: {mirror: Y}}",
    "version: 1\nrepos: {.git: {mirror: X}}",
])
def test_invalid_manifests_fail_before_git_resolution(layout, contents):
    root, mirrors, source = layout
    (root / "project.yaml").write_text(contents)
    with pytest.raises(ValueError):
        bindings.apply_project(root, mirrors, {})


def test_busy_or_stale_apply_preserves_bindings(layout, monkeypatch):
    root, mirrors, source = layout
    manifest(root, Tool={"mirror": "Source"})
    bindings.apply_project(root, mirrors, {})
    fd = os.open(root / ".git/sucoder-project", os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="active"):
            bindings.apply_project(root, mirrors, {})
    finally:
        os.close(fd)
    original = bindings._resolve
    def concurrent_edit(*args):
        target = original(*args)
        manifest(root, Latest={"mirror": "Source"})
        return target
    manifest(root, Stale={"mirror": "Source"})
    monkeypatch.setattr(bindings, "_resolve", concurrent_edit)
    with pytest.raises(ValueError, match="changed"):
        bindings.apply_project(root, mirrors, {})
    assert (root / "Tool").resolve() == source
    assert not os.path.lexists(root / "Stale")


def test_sha256_pin(layout, tmp_path):
    root, mirrors, _ = layout
    source = tmp_path / "SHA256"
    git(tmp_path, "init", "--object-format=sha256", str(source))
    git(source, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "--allow-empty", "-qm", "sha256")
    pin = git(source, "rev-parse", "HEAD")
    manifest(root, LongId={"url": source.as_uri(), "commit": pin})
    bound, = bindings.apply_project(root, mirrors, {})
    assert len(pin) == 64 and git(bound, "rev-parse", "HEAD") == pin


def test_changed_url_origin_requires_explicit_reconciliation(layout):
    root, mirrors, source = layout
    manifest(root, Tool={"url": source.as_uri()})
    checkout, = bindings.apply_project(root, mirrors, {})
    assert checkout == mirrors / "Tool"
    git(checkout, "remote", "set-url", "origin", "file:///changed")
    with pytest.raises(ValueError, match="different origin"):
        bindings.apply_project(root, mirrors, {})
    assert (root / "Tool").resolve() == checkout


def test_removing_a_force_added_link_preserves_it(layout):
    root, mirrors, source = layout
    manifest(root, A={"mirror": "Source"})
    bindings.apply_project(root, mirrors, {})
    git(root, "add", "-f", "--", "A")
    manifest(root)
    with pytest.raises(ValueError, match="tracked"):
        bindings.apply_project(root, mirrors, {})
    assert (root / "A").resolve() == source


def test_concurrent_url_materialization_preserves_empty_user_directory(layout, monkeypatch):
    root, mirrors, source = layout
    manifest(root, Tool={"url": source.as_uri()})
    publish = bindings.publish_directory

    def occupied_after_clone(staged, target):
        target.mkdir()
        publish(staged, target)

    monkeypatch.setattr(bindings, "publish_directory", occupied_after_clone)
    with pytest.raises(ValueError):
        bindings.apply_project(root, mirrors, {})
    assert list((mirrors / "Tool").iterdir()) == []
    assert not os.path.lexists(root / "Tool")


def test_new_url_checkout_shared_across_projects(layout, tmp_path):
    first, mirrors, source = layout
    second = repo(tmp_path / "second")
    for root in (first, second):
        manifest(root, Tool={"url": source.as_uri()})
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda r: bindings.apply_project(r, mirrors, {}), [first, second]))
    assert results == [[mirrors / "Tool"]] * 2
    assert (first / "Tool").resolve() == (second / "Tool").resolve()


def test_member_worktree_supported_and_project_worktree_refused(layout, tmp_path):
    root, mirrors, source = layout
    member = mirrors / "Linked"
    git(source, "worktree", "add", "-q", "-b", "feature", str(member))
    (member / "file").write_text("local development")
    manifest(root, Member={"mirror": "Linked"})
    assert bindings.apply_project(root, mirrors, {}) == [member]
    assert (root / "Member/file").read_text() == "local development"
    linked = tmp_path / "other-project-tree"
    git(root, "worktree", "add", "-q", "-b", "side", str(linked))
    manifest(linked, Member={"mirror": "Linked"})
    with pytest.raises(ValueError, match="standalone agent project"):
        bindings.apply_project(linked, mirrors, {})
    assert not os.path.lexists(linked / "Member")


def test_interrupted_generation_is_recoverable(layout, monkeypatch):
    root, mirrors, source = layout
    manifest(root, A={"mirror": "Source"})
    bindings.apply_project(root, mirrors, {})
    publish = os.replace
    def interrupt_pending(src, dst, *args, **kwargs):
        if Path(dst).name == "current":
            raise OSError("interrupted generation")
        return publish(src, dst, *args, **kwargs)
    manifest(root, B={"mirror": "Source"})
    with monkeypatch.context() as m:
        m.setattr(bindings.os, "replace", interrupt_pending)
        with pytest.raises(OSError, match="interrupted generation"):
            bindings.apply_project(root, mirrors, {})
    assert (root / "A").resolve() == source
    assert "/A\n" in (root / ".git/info/exclude").read_text()
    bindings.apply_project(root, mirrors, {})
    assert (root / "B").resolve() == source
    assert not os.path.lexists(root / "A")
    assert len(list((root / ".git/sucoder-project").glob("bindings-*"))) == 1


def test_existing_exclude_symlink_is_preserved(layout, tmp_path):
    root, mirrors, source = layout
    exclude = root / ".git/info/exclude"
    shared_excludes = tmp_path / "custom-excludes"
    exclude.rename(shared_excludes)
    exclude.symlink_to(shared_excludes)
    before = shared_excludes.read_bytes()
    manifest(root, A={"mirror": "Source"})
    with pytest.raises(ValueError, match="non-regular project exclude"):
        bindings.apply_project(root, mirrors, {})
    assert exclude.is_symlink()
    assert shared_excludes.read_bytes() == before
    assert not os.path.lexists(root / "A")
