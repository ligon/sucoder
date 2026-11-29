"""First-use and reopen contract for the local project template."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess

import pytest

from sucoder.project_workspace import open_project


def test_private_tracked_template_and_concurrent_first_launch(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    projects = home / "projects"
    # Running this command from another Git context must not overwrite its index.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "foreign-dir"))
    with ThreadPoolExecutor(max_workers=4) as workers:
        roots = list(workers.map(lambda _: open_project(projects, "PriceRisk"), range(8)))
    root = projects / "PriceRisk_agent"
    assert roots == [root] * 8
    assert (projects.stat().st_mode & 0o7777) == 0o2770
    assert (root.stat().st_mode & 0o7777) == 0o2770
    assert (root / "project.yaml").stat().st_mode & 0o777 == 0o660
    assert not (tmp_path / "foreign-dir").exists()
    env = dict(os.environ)
    del env["GIT_DIR"]
    command = ["git", "-C", str(root)]
    tracked = subprocess.check_output(command + ["ls-tree", "-r", "--name-only", "HEAD"],
                                      text=True, env=env).splitlines()
    assert set(tracked) == {
        "AGENTS.md", "CLAUDE.md", "README.org", "project.yaml",
        *(f"{directory}/README.org" for directory in
          ("skills", "handoffs", "wiki", "transcripts", "ledgers")),
    }
    assert "PriceRisk" in (root / "README.org").read_text()
    assert "prior-art-ledger" in (root / "AGENTS.md").read_text()
    assert (root / "CLAUDE.md").readlink() == Path("AGENTS.md")
    (root / "README.org").write_text("owner edits\n")
    assert open_project(projects, "PriceRisk") == root
    assert (root / "README.org").read_text() == "owner edits\n"
    assert list(projects.iterdir()) == [root]


def test_editor_and_binding_permissions_under_restrictive_umask(tmp_path):
    from sucoder.project_bindings import apply_project

    old_mask = os.umask(0o077)
    try:
        root = open_project(tmp_path / "projects", "Shared")
        (root / "handoffs" / "note").touch()
        mirror = tmp_path / "source"
        subprocess.run(["git", "init", "-q", str(mirror)], check=True)
        (root / "project.yaml").write_text("version: 1\nrepos:\n  source: {mirror: source}\n")
        apply_project(root, tmp_path, {})
    finally:
        os.umask(old_mask)
    assert (root / "handoffs" / "note").stat().st_mode & 0o777 == 0o660
    state = root / ".git/sucoder-project"
    for directory in (root / "handoffs", state, state / "links", state / "current"):
        assert directory.stat().st_mode & 0o7777 == 0o2770
    assert (root / ".git/info/exclude").stat().st_mode & 0o777 == 0o660
    assert subprocess.check_output(["git", "-C", str(root), "config", "core.sharedRepository"],
                                   text=True).strip() == "0660"


def test_refuses_existing_paths(tmp_path):
    target = tmp_path / "PriceRisk_agent"
    target.mkdir()
    (target / "notes").write_text("keep")
    with pytest.raises(ValueError, match="Existing path"):
        open_project(tmp_path, "PriceRisk")
    assert list(target.iterdir()) == [target / "notes"]
    (tmp_path / "Other_agent").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="Existing path"):
        open_project(tmp_path, "Other")


@pytest.mark.parametrize("name", ["../outside", "/tmp/project", ".git", "-", ""])
def test_invalid_project_name_creates_nothing(tmp_path, name):
    with pytest.raises(ValueError, match="name"):
        open_project(tmp_path, name)
    assert list(tmp_path.iterdir()) == []


def test_initialization_preserves_a_concurrently_created_directory(tmp_path, monkeypatch):
    from sucoder import project_workspace

    publish = project_workspace.publish_directory

    def claim_name(staging, destination):
        destination.mkdir()
        return publish(staging, destination)

    monkeypatch.setattr(project_workspace, "publish_directory", claim_name)
    with pytest.raises(ValueError, match="appeared during initialization"):
        open_project(tmp_path, "Race")
    assert list((tmp_path / "Race_agent").iterdir()) == []
    assert list(tmp_path.iterdir()) == [tmp_path / "Race_agent"]
