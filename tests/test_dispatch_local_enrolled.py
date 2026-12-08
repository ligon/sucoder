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
