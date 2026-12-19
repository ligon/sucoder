"""Exercise the reviewed local receipt library without a provider or root."""
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import tempfile
from threading import Thread

import pytest

from sucoder.dispatch_local import local_rpc
from sucoder.dispatch_local_enrolled import EnrolledService, EnrolledStore, bound_id, digest
from sucoder.dispatch_local_recovery import OfflineProfile, linux_process_identity


@pytest.fixture
def enrolled(tmp_path):
    owner = os.geteuid()
    if not owner:
        pytest.skip("Use an unprivileged caller for this socket fixture")
    root = tmp_path / "ledger"
    root.mkdir(mode=0o700)
    now = datetime.now(timezone.utc)
    policy = "1" * 64
    profile = {"namespace": "library-rehearsal", "task": "exact", "attempt": 1,
               "project": "fixture", "request_text": "Return the approved fixture result",
               "profile": "fixture-profile", "worker_uid": owner + 1, "caller_uid": owner,
               "policy_sha256": policy, "enabled": True, "harness": "agy", "evidence_mode": "live",
               "max_concurrent": 1, "valid_until": (now + timedelta(minutes=5)).isoformat()}
    worker = OfflineProfile(profile["profile"], owner, profile["worker_uid"], profile["project"],
                            profile["request_text"], "a" * 40, (), policy, enabled=True, fixture=False)
    body = {"request_id": bound_id(profile), "project": profile["project"], "task": profile["request_text"],
            "profile": worker.name, "policy_sha256": policy, "enrollment_sha256": digest(profile)}
    return root, owner, now, profile, worker, body


def test_enrolled_local_receipt_replays_after_acknowledgement_is_lost(enrolled):
    root, owner, now, profile, worker, body = enrolled
    store = EnrolledStore(root)
    started = []

    def lost_reply(receipt, worker_id):
        started.append((receipt, worker_id))
        raise OSError("Synthetic lost acknowledgement after the claim")

    with tempfile.TemporaryDirectory(prefix="sc-enrolled-wire-") as scratch:
        address = Path(scratch) / "dispatch.sock"
        with EnrolledService(address, store, [(profile, worker, lost_reply)]) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
            thread.start()
            try:
                with pytest.raises(PermissionError, match="trusted supervisor UID"):
                    local_rpc(address, "submit-enrolled", server_uid=owner + 2, **body)
                assert not started
                with pytest.raises(ValueError, match="launcher I/O"):
                    local_rpc(address, "submit-enrolled", server_uid=owner, **body)
                assert len(started) == 1
                retained = local_rpc(address, "submit-enrolled", server_uid=owner, **body)
                assert retained == started[0][0] and len(started) == 1
                with pytest.raises(ValueError):
                    local_rpc(address, "submit-enrolled", server_uid=owner, **dict(body, task="different task"))
            finally:
                server.shutdown()
                thread.join(timeout=2)
    reopened = EnrolledStore(root, require_existing=True)
    observed = reopened.observe(owner, body["request_id"])
    assert (observed["state"], observed["worker_id"]) == ("launch_unknown", started[0][1])
    assert reopened.claim_enrolled(profile, worker, retained, clock=lambda: now) is None


def test_worker_result_requires_the_original_placement_and_caller(enrolled):
    root, owner, now, profile, worker, body = enrolled
    store = EnrolledStore(root)
    receipt = store.reserve_enrolled(profile, worker, owner, body, now=now)
    worker_id = store.claim_enrolled(profile, worker, receipt, clock=lambda: now)
    place = linux_process_identity(os.getpid())
    assert worker_id is not None and store.register(body["request_id"], worker_id, place)
    report = {"state": "succeeded", "exit_code": 0, "task": {"status": "completed", "report": "fixture"}}
    with pytest.raises(ValueError, match="durable launch claim"):
        store.publish(body["request_id"], worker_id, dict(place, start_ticks=place["start_ticks"] + 1), report)
    assert store.observe(owner, body["request_id"])["result_state"] == "missing"
    result = store.publish(body["request_id"], worker_id, place, report)
    assert store.observe(owner, body["request_id"])["result"] == result
    with pytest.raises(ValueError, match="Unknown local dispatch"):
        store.observe(owner + 2, body["request_id"])


def _attempt_body(body, enrollment):
    return dict(body, request_id=bound_id(enrollment), enrollment_sha256=digest(enrollment))


def test_only_the_approved_replacement_can_use_the_slot(enrolled):
    root, owner, stamp, profile, worker, body = enrolled
    successor = dict(profile, attempt=2)
    approval = (body["request_id"], digest(successor))
    checks, launches = [], []

    class ReviewingStore(EnrolledStore):
        def _occupies_enrolled_slot(self, db, enrollment, previous_id, *, now):
            assert db.in_transaction and now == stamp
            row = db.execute("SELECT worker_id FROM dispatch WHERE dispatch_id=?", (previous_id,)).fetchone()
            assert row["worker_id"] == launches[0][1]
            pair = (previous_id, digest(enrollment))
            checks.append(pair)
            return pair != approval

    def submit(store, enrollment):
        return store.submit_enrolled(enrollment, worker, owner, _attempt_body(body, enrollment),
                                     lambda receipt, key: launches.append((receipt, key)), clock=lambda: stamp)

    ordinary = EnrolledStore(root)
    first = submit(ordinary, profile)
    with pytest.raises(PermissionError, match="concurrency"):
        submit(ordinary, successor)
    store = ReviewingStore(root, require_existing=True)
    changed = dict(successor, valid_until=(stamp + timedelta(minutes=4)).isoformat())
    with pytest.raises(PermissionError, match="concurrency"):
        submit(store, changed)
    second = submit(store, successor)
    assert checks == [(approval[0], digest(changed)), approval]

    reopened = ReviewingStore(root, require_existing=True)
    assert submit(reopened, profile) == first
    assert submit(reopened, successor) == second
    assert len(checks) == 2
    assert [r for r, _ in launches] == [first, second]
    for receipt, worker_id in launches:
        saved = reopened.observe(owner, receipt["dispatch_id"])
        assert (saved["worker_id"], saved["result_state"]) == (worker_id, "missing")


def test_only_matching_unresolved_slots_are_reviewed(enrolled, monkeypatch):
    root, owner, now, profile, worker, body = enrolled
    store = EnrolledStore(root)

    def reserve(**changes):
        candidate = dict(profile, **changes)
        return store.reserve_enrolled(candidate, worker, owner, _attempt_body(body, candidate), now=now)

    complete = reserve()
    key = complete["dispatch_id"]
    worker_id = store.claim_enrolled(profile, worker, complete, clock=lambda: now)
    place = linux_process_identity(os.getpid())
    assert store.register(key, worker_id, place)
    store.publish(key, worker_id, place, {"state": "succeeded", "exit_code": 0, "task": {"status": "completed"}})
    reserve(namespace="another")
    prior = reserve(attempt=2, max_concurrent=2)
    other = reserve(attempt=3, max_concurrent=2)
    seen = []

    def review(db, enrollment, previous_id, *, now):
        seen.append(previous_id)
        return previous_id != prior["dispatch_id"]

    monkeypatch.setattr(store, "_occupies_enrolled_slot", review)
    # One exemption still leaves one outstanding reservation against a limit of one.
    with pytest.raises(PermissionError, match="concurrency"):
        reserve(attempt=4)
    assert sorted(seen) == sorted([prior["dispatch_id"], other["dispatch_id"]])


@pytest.mark.parametrize("answer", [None, 0, ""])
def test_only_literal_false_can_exempt_a_receipt(enrolled, monkeypatch, answer):
    root, owner, now, profile, worker, body = enrolled
    store = EnrolledStore(root)
    store.reserve_enrolled(profile, worker, owner, body, now=now)
    successor = dict(profile, attempt=2)
    monkeypatch.setattr(store, "_occupies_enrolled_slot", lambda *args, **kwargs: answer)
    with pytest.raises(PermissionError, match="concurrency"):
        store.reserve_enrolled(successor, worker, owner, _attempt_body(body, successor), now=now)


def test_slot_review_error_aborts_the_reservation(enrolled):
    root, owner, now, profile, worker, body = enrolled

    class UnavailableStore(EnrolledStore):
        def _occupies_enrolled_slot(self, db, enrollment, previous_id, *, now):
            raise ValueError("Review unavailable")

    store = UnavailableStore(root)
    first = store.reserve_enrolled(profile, worker, owner, body, now=now)
    successor = dict(profile, attempt=2)
    request = _attempt_body(body, successor)
    with pytest.raises(ValueError, match="request fields"):
        store.reserve_enrolled(successor, worker, owner, dict(request, previous_id=first["dispatch_id"]), now=now)
    with pytest.raises(ValueError, match="Review unavailable"):
        store.reserve_enrolled(successor, worker, owner, request, now=now)
    with store.transaction() as db:
        assert [row[0] for row in db.execute("SELECT dispatch_id FROM dispatch")] == [first["dispatch_id"]]
