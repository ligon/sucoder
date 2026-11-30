#!/usr/bin/env bash
# For the fresh disposable GitHub Actions VM only.
set -euo pipefail
test "${GITHUB_ACTIONS:-}" = true
test "${RUNNER_ENVIRONMENT:-}" = github-hosted
test "$(cat /proc/1/comm)" = systemd
test ! -e /run/sucoder-local-message.sock
test ! -e /var/lib/sucoder-local-message
for account in coder coordinator; do
  ! getent passwd "$account" >/dev/null
  sudo -n useradd --create-home --user-group "$account"
done

pilot=/opt/sucoder-issue160
sudo -n install -d -m 0755 "$pilot/source"
sudo -n install -d -m 0700 -o coder -g coder /home/coder/projects
git archive HEAD sucoder tests .github/issue-160-offline.py | sudo -n tar -xf - -C "$pilot/source"
poetry build -f wheel
sudo -n "$(command -v python)" -m venv "$pilot/venv"
sudo -n "$pilot/venv/bin/python" -m pip install dist/*.whl
npm install --no-audit --no-fund --prefix "$RUNNER_TEMP/issue160-codex" @openai/codex@0.172.0
sudo -n cp -a "$RUNNER_TEMP/issue160-codex/node_modules" "$pilot/"

cfg="$pilot/coordinator.yml"
sudo -n install -m 0644 /dev/null "$cfg"
printf '%s\n' 'human_user: root' 'agent_user: coder' 'agent_group: coder' \
  'mirror_root: /home/coder/projects' | sudo -n tee "$cfg" >/dev/null
fixture_log="$RUNNER_TEMP/issue160-live.jsonl"
fixture_job=
cleanup() {
  status=$?
  if [[ "$status" != 0 ]]; then
    sudo -n journalctl -b -u 'sucoder-local-message*' --no-pager -n 30 || true
  fi
  sudo -n systemctl stop sucoder-local-message.socket >/dev/null 2>&1 || true
  if [[ -n "$fixture_job" ]] && sudo -n kill -0 "$fixture_job" 2>/dev/null; then
    sudo -n kill -TERM "$fixture_job" 2>/dev/null || true
  fi
  if [[ -f "$fixture_log" ]]; then
    cat "$fixture_log"
  fi
}
trap cleanup EXIT

fixture_path="$pilot/node_modules/.bin:$(dirname "$(command -v node)"):/usr/sbin:/usr/bin:/bin"
sudo -n env PATH="$fixture_path" unshare --net /bin/bash -euc '
  ip link set lo up
  exec runuser -u coder -- "$1/venv/bin/python" "$1/source/.github/issue-160-offline.py" "$1/source" --timeout 75
' fixture "$pilot" > "$fixture_log" 2>&1 &
fixture_job=$!
for _ in $(seq 1 100); do
  grep -q '"state": "ready"' "$fixture_log" && break
  sudo -n kill -0 "$fixture_job"
  sleep 0.1
done
project=$(jq -er 'select(.state == "ready") | .project' "$fixture_log")
message=$(jq -er 'select(.state == "ready") | .message' "$fixture_log")
uid=$(id -u coordinator)
sudo -n install -m 0644 examples/local-message-broker/sucoder-local-message.socket /run/systemd/system/
sudo -n install -m 0644 /dev/null /run/systemd/system/sucoder-local-message@.service
sed -e "s|/opt/sucoder/venv/bin/python|$pilot/venv/bin/python|" \
  -e "s/--caller-uid 1003 --project SuCoder_agent/--caller-uid $uid --project $project/" \
  examples/local-message-broker/sucoder-local-message@.service |
  sudo -n tee /run/systemd/system/sucoder-local-message@.service >/dev/null
sudo -n systemctl daemon-reload
sudo -n systemctl start sucoder-local-message.socket
stat -c 'fixture listener owner=%u group=%g mode=%a' /run/sucoder-local-message.sock

client="$pilot/venv/bin/sucoder"
localcall() {
  sudo -n -u coordinator "$client" --config "$cfg" --no-agent-sudo message "$@"
}
set +e
wrong_uid=$(sudo -n runuser -u www-data -G coordinator -- "$client" --config "$cfg" --no-agent-sudo \
    message "local:$project" "$message" 2>&1)
wrong_uid_rc=$?
sleep 0.25
wrong_project=$(localcall local:Unlisted160_agent "$message" 2>&1)
wrong_project_rc=$?
set -e
printf 'wrong UID exit=%s %s\nwrong project exit=%s %s\n' \
  "$wrong_uid_rc" "$wrong_uid" "$wrong_project_rc" "$wrong_project"
test "$wrong_uid_rc" = 3
grep -F 'caller UID is not allowed' <<< "$wrong_uid"
test "$wrong_project_rc" = 3
grep -F 'project is not allowlisted' <<< "$wrong_project"
sleep 0.25
dry=$(localcall "local:$project" "$message" --dry-run)
test "$dry" = "would send to local:$project"
printf '%s\n' "$dry"
sleep 0.25
sent=$(localcall "local:$project" "$message" --from 'unverified display name')
printf '%s\n' "$sent"
message_id=$(sed -n "s/^sent \([0-9a-f]\{8\}\) to local:$project$/\1/p" <<< "$sent")
test -n "$message_id"
wait "$fixture_job"
fixture_job=
jq -e --arg id "$message_id" --argjson uid "$uid" \
  'select(.state == "verified" and .message_id == $id and .caller_uid == $uid and .loopback_requests == 1)' \
  "$fixture_log" >/dev/null
