"""The organizer owns a memory ref once its first receipt lands."""
from pathlib import Path

import pytest

from sucoder import (dream, dream_concise, dream_explore, dream_memory, dream_native, dream_organizer,
                     dream_prompt_native, dream_roles, dream_run, dream_wiki)
from tests.test_dream import git, workspace  # noqa: F401
from tests.test_dream_explore import ExploringTransport, options
from tests.test_dream_local import local  # noqa: F401
from tests.test_dream_memory import MEMORY, memory_plan, seed, source
from tests.test_dream_roles import Transport
from tests.test_dream_wiki import EditorTransport, planned

RECEIPTS = ".sucoder/wiki/receipts/"
MARKER = b'{"contract":"wiki-organizer-future","review":{"verdict":"reject"}}'
REFUSAL = "1 organizer receipt; use sucoder dream organize"


def receipt_path(number):
    return RECEIPTS + f"{number:064x}.json"


def add_receipts(workspace, files=None):
    repo = workspace[0]
    base = seed(workspace)
    checkout = repo.parent / "organizer-writer"
    git(repo, "worktree", "add", "--detach", "-q", str(checkout), base)
    for name, data in (files or {receipt_path(1): MARKER}).items():
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    git(checkout, "add", ".")
    git(checkout, "commit", "-qm", "Record organizer work")
    commit = git(checkout, "rev-parse", "HEAD")
    git(repo, "update-ref", MEMORY, commit, base)
    git(repo, "worktree", "remove", str(checkout))
    return commit


def forbidden(*args, **kwargs):
    pytest.fail("Refused or completed dream entered native work or publication")


@pytest.mark.parametrize("mode", [None, "project"])
def test_organizer_memory_refuses_exploration_before_inventory_or_native_startup(workspace, monkeypatch, mode):
    repo, _, config, _ = workspace
    commit = add_receipts(workspace)
    monkeypatch.setattr(dream_prompt_native, "load_profile", forbidden)
    monkeypatch.setattr(dream_explore, "_inventory", forbidden)
    native = ExploringTransport()
    overrides = options(prompt_layout="stable")
    if mode:
        overrides["mode"] = mode
    with pytest.raises(dream.DreamError, match=REFUSAL) as refused:
        dream_explore.start(config, cwd=repo, overrides=overrides, transport=native)
    assert refused.value.exit_code == 3 and not native.calls
    assert not (config.log_dir / "dream-jobs").exists()
    assert git(repo, "rev-parse", MEMORY) == commit


def test_first_run_checks_the_wiki_it_would_seed(workspace):
    repo, _, config, _ = workspace
    path = repo / receipt_path(1)
    path.parent.mkdir(parents=True)
    path.write_bytes(MARKER)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "Track a companion with an organizer receipt")
    native = ExploringTransport()
    with pytest.raises(dream.DreamError, match=REFUSAL):
        dream_explore.start(config, cwd=repo, overrides=options(), transport=native)
    assert not native.calls and not git(repo, "for-each-ref", MEMORY)


def test_prepared_explorer_checks_again_before_discovery(workspace):
    repo, _, config, _ = workspace
    job = dream_explore.prepare(config, cwd=repo, overrides=options())
    add_receipts(workspace)
    native = ExploringTransport()
    with pytest.raises(dream.DreamError, match=REFUSAL):
        dream_explore.run(config, job["job_path"], transport=native)
    assert not native.calls


def test_organizer_memory_in_the_durable_mirror_refuses_local_launch(workspace, local):
    clone, config = local
    commit = add_receipts(workspace)
    native = ExploringTransport()
    with pytest.raises(dream.DreamError, match=REFUSAL):
        dream_explore.start(config, cwd=clone, overrides=options(), transport=native)
    assert not native.calls
    assert git(workspace[0], "rev-parse", MEMORY) == commit
    assert not git(clone, "for-each-ref", MEMORY)


def run_plan(workspace, plan, mode, transport=None, **kwargs):
    args = workspace[2], "sample", Path(plan["plan_path"])
    if mode == "fixture":
        return dream_run.run_fixture(*args, mode)
    return dream_wiki.run(*args, "codex", "explicit-model", mode=mode, transport=transport, **kwargs)


@pytest.mark.parametrize("mode", ["wiki", "notes", "fixture"])
def test_explicit_plan_refuses_organizer_base_before_native_work(workspace, monkeypatch, mode):
    add_receipts(workspace)
    plan = memory_plan(workspace)
    native = EditorTransport()
    monkeypatch.setattr(dream_prompt_native, "load_profile", forbidden)
    monkeypatch.setattr(dream_run, "publish", forbidden)
    with pytest.raises(dream.DreamError, match=REFUSAL) as refused:
        run_plan(workspace, plan, mode, native, **(dict(prompt_layout="stable") if mode == "wiki" else {}))
    assert refused.value.exit_code == 3 and not native.calls
    assert git(workspace[0], "rev-parse", MEMORY) == plan["base_commit"]


def test_frozen_organizer_base_is_checked_even_if_the_ref_moves(workspace):
    first = seed(workspace)
    add_receipts(workspace)
    plan = memory_plan(workspace)
    git(workspace[0], "update-ref", MEMORY, first, plan["base_commit"])
    native = EditorTransport()
    with pytest.raises(dream.DreamError, match=REFUSAL):
        run_plan(workspace, plan, "wiki", native)
    assert not native.calls and git(workspace[0], "rev-parse", MEMORY) == first


@pytest.mark.parametrize("mode", ["wiki", "notes", "fixture"])
def test_organizer_receipt_landing_during_a_run_refuses_publication(workspace, monkeypatch, mode):
    plan = memory_plan(workspace)
    owner, method = {"wiki": (dream_concise.Editor, "prepare"), "notes": (dream_roles.Coordinator, "prepare"),
                     "fixture": (dream_run, "_fixture")}[mode]
    original = getattr(owner, method)
    commits = []

    def organize_after_preparation(*args):
        prepared = original(*args)
        commits.append(add_receipts(workspace))
        return prepared

    monkeypatch.setattr(owner, method, organize_after_preparation)
    monkeypatch.setattr(dream_run, "publish", forbidden)
    with pytest.raises(dream.DreamError, match=REFUSAL) as refused:
        run_plan(workspace, plan, mode, Transport() if mode == "notes" else EditorTransport())
    assert refused.value.exit_code == 3
    assert commits == [git(workspace[0], "rev-parse", MEMORY)]


@pytest.mark.parametrize("mode", ["wiki", "notes", "fixture"])
def test_published_explicit_job_replays_after_organizer_takes_over(workspace, monkeypatch, mode):
    plan = memory_plan(workspace)
    result = run_plan(workspace, plan, mode, Transport() if mode == "notes" else EditorTransport())
    tip = add_receipts(workspace)
    monkeypatch.setattr(dream_native, "Transport", forbidden)
    monkeypatch.setattr(dream_run, "publish", forbidden)
    path = Path(plan["plan_path"])
    checked = dream_run.status(workspace[2], "sample", path, result["run_id"])
    assert checked["state"] == "published" and checked["candidate_commit"] == result["candidate_commit"]
    assert run_plan(workspace, plan, mode) == result
    # A crash after the successful ref transaction can leave the final local record missing.
    record = path.parent / ("run.json" if mode == "fixture" else "native-" + result["run_id"] + "-run.json")
    record.unlink()
    assert run_plan(workspace, plan, mode) == result
    assert record.is_file() and git(workspace[0], "rev-parse", MEMORY) == tip


def test_published_exploratory_job_replays_on_organizer_memory(workspace, monkeypatch):
    repo, _, config, _ = workspace
    planned(workspace)
    result = dream_explore.start(config, cwd=repo, overrides=options(), transport=ExploringTransport())
    add_receipts(workspace)
    monkeypatch.setattr(dream_native, "Transport", forbidden)
    job = result["job_id"]
    assert dream_explore.status(config, job)["state"] == "published"
    assert dream_explore.run(config, job) == result


def test_organizer_receipt_scan_is_bounded_and_skips_unreadable_files(workspace, monkeypatch):
    files = {receipt_path(0): b"{", receipt_path(1): b"[]", receipt_path(2): MARKER, receipt_path(3): MARKER + b" ",
             receipt_path(4): b'{"contract":7}', receipt_path(5): b'{"contract":"source-grounded-wiki-v9"}',
             receipt_path(6): b"unavailable", receipt_path(7): b'{"contract":"wiki-organizer-v1"}',
             RECEIPTS + "other.json": MARKER, ".sucoder/wiki/page.org": MARKER}
    commit = add_receipts(workspace, files)
    reader = source(workspace)
    unavailable = reader.entry(commit, receipt_path(6))
    original = reader.blob
    reads = []

    def read(oid, limit):
        reads.append(oid)
        assert limit == len(MARKER)
        if oid == unavailable:
            raise dream.DreamError("Missing blob", 3)
        return original(oid, limit)

    monkeypatch.setattr(reader, "blob", read)
    monkeypatch.setattr(dream_organizer, "history", forbidden)
    monkeypatch.setattr(dream_organizer, "MAX_RECEIPTS", 8)
    monkeypatch.setattr(dream_organizer, "MAX_RECEIPT_BYTES", len(MARKER))
    assert dream_memory.organizer_receipts(reader, commit) == [receipt_path(2), receipt_path(7)]
    assert len(reads) == 8
    reads.clear()
    monkeypatch.setattr(dream_organizer, "MAX_RECEIPTS", 7)
    with pytest.raises(dream.DreamError, match="limit of 7 receipts") as refused:
        dream_memory.organizer_receipts(reader, commit)
    assert refused.value.exit_code == 3 and not reads
