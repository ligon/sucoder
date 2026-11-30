"""Drive the operator kit and caller check on a disposable systemd VM only."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def check(stage, config, log):
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted":
        raise SystemExit("Requires a disposable GitHub-hosted VM.")
    with log.open("w") as output:
        pilot = subprocess.Popen(["bash", str(stage / "operator-pilot.sh"), str(stage), "--reply"],
                                 stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            command = None
            while time.monotonic() < deadline and pilot.poll() is None:
                for line in log.read_text().splitlines():
                    if line.startswith("/opt/sucoder-issue160-pilot.") and line.endswith(' "$coordinator_config"'):
                        command = shlex.split(line)
                        break
                if command:
                    break
                time.sleep(0.15)
            if not command or len(command) != 7 or command[1:3] != ["-I", "-B"] \
                    or command[4] != "check" or command[6] != "$coordinator_config":
                raise RuntimeError("Pilot did not print its checked Coordinator command")
            command[6] = str(config)
            result = subprocess.run(["sudo", "-n", "-u", "coordinator", *command],
                                    capture_output=True, text=True, timeout=90)
            print(result.stdout)
            if result.returncode:
                subprocess.run(
                    ["sudo", "-n", "-u", "coder", command[0], "-I", "-B", "-c", """
import json, os, sys
from pathlib import Path
from sucoder import local_message_broker as broker, local_messages, reply_probe

details = json.loads(Path(sys.argv[1]).read_text())
for item in details["checks"][:2]:
    msg = item["id"]
    entry = broker._load_reply_receipt(msg)
    print("direct broker", item["case"], broker._reply(1003, {details["project"]},
        {"operation": "reply", "id": msg}))
    recipient = entry["local_codex"]
    for root, path in local_messages._rollout_paths(recipient, recipient["thread"]):
        data = local_messages._read_broker_rollout(root, path, 1024 * 1024)
        print("direct rollout", item["case"], len(data),
            reply_probe.read_transcript(data, "codex", msg, entry["header"],
                entry["sent_epoch"], expected_frame=entry["frame"]))
""", command[5]],
                    check=False, timeout=20)
                subprocess.run(["sudo", "-n", "journalctl", "--no-pager", "-n", "150", "-u",
                                "sucoder-local-message.socket", "-u", "sucoder-local-message@*.service"],
                               check=False, timeout=20)
                raise RuntimeError("Coordinator check failed: " + result.stderr)
            evidence = json.loads(result.stdout)
            if evidence["state"] != "verified" or evidence["caller_uid"] != 1003 \
                    or len(evidence["checks"]) != 6 or not all(c["matches"] for c in evidence["checks"]):
                raise RuntimeError("Coordinator evidence does not match the six fixtures")
            pilot.communicate(b"\n", timeout=35)
            if pilot.returncode:
                raise RuntimeError("Operator cleanup failed")
        finally:
            if pilot.poll() is None:
                pilot.terminate()
                pilot.wait(timeout=30)
            print(log.read_text())
    for name in ("/run/sucoder-local-message.sock", "/var/lib/sucoder-local-message",
                 "/run/systemd/system/sucoder-local-message.socket",
                 "/run/systemd/system/sucoder-local-message@.service"):
        if Path(name).exists():
            raise RuntimeError("Temporary operator path remained: " + name)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
