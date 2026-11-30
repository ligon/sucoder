#!/usr/bin/env bash
# Issue 160. Run as the operator, never as root. Verification modes are unprivileged.
set -euo pipefail
umask 022

kit=$(cd -- "${1:?pass the extracted kit directory}" && pwd -P)
mode=${2:-run}
case "$mode" in
  run|--verify) pin=a419ad784dcd751eaa6a1ae6f55aa67ef1a3e1a1; variant=send ;;
  --reply|--verify-reply) pin=f13b66e20838701e418e66d114508337c1f28ecc; variant=reply ;;
  *) printf 'Unknown pilot mode.\n' >&2; exit 2 ;;
esac
py=/usr/bin/python3
socket=sucoder-local-message.socket
service=sucoder-local-message@.service

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ "$(<"$kit/REVISION")" == "$pin" ]] || fail "Unexpected candidate revision."
[[ "$(<"$kit/PLATFORM")" == "$("$py" -c 'import platform, sys; print(platform.machine(), *sys.version_info[:2], sep="-")')" ]] || fail "Candidate Python or architecture mismatch."
[[ "$(id -u)" != 0 ]] || fail "Use a non-root login."

install_candidate() {
  local dest=$1
  install -d -m 0755 "$dest/support"
  if [[ "$variant" == reply ]]; then
    install -m 0644 "$kit/reply-fixture.py" "$dest/support/"
  else
    install -d -m 0755 "$dest/support/tests"
    install -m 0644 "$kit/offline_fixture.py" "$kit/coordinator-submit.py" "$dest/support/"
    install -m 0644 "$kit/tests/__init__.py" "$kit/tests/codex_app_server.py" "$dest/support/tests/"
  fi
  "$py" -m venv "$dest/venv"
  "$dest/venv/bin/python" -I -m pip --disable-pip-version-check install --no-index \
    --find-links "$kit/wheels" --require-hashes -r "$kit/requirements.lock"
  local wheel
  local -a wheels=("$kit"/wheels/sucoder-*.whl)
  [[ "${#wheels[@]}" == 1 && -f "${wheels[0]}" ]] || fail "Expected one candidate wheel."
  wheel=${wheels[0]}
  "$dest/venv/bin/python" -I -m pip --disable-pip-version-check install --no-index --no-deps "$wheel"
  "$dest/venv/bin/python" -I -m pip --disable-pip-version-check check
  "$dest/venv/bin/sucoder" --version
}

write_units() {
  local directory=$1 dest=$2 project=$3 uid=$4
  [[ "$project" =~ ^Issue160-[a-zA-Z0-9_-]+_agent$ && "$uid" =~ ^[0-9]+$ ]] || fail "Invalid fixture identity."
  install -m 0644 "$kit/examples/local-message-broker/$socket" "$directory/$socket"
  sed -e "s|/opt/sucoder/venv/bin/python|$dest/venv/bin/python|" \
    -e "s/--caller-uid 1003 --project SuCoder_agent/--caller-uid $uid --project $project/" \
    "$kit/examples/local-message-broker/$service" > "$directory/$service"
}

if [[ "$mode" == --verify || "$mode" == --verify-reply ]]; then
  trial=$(mktemp -d /tmp/issue160-check.XXXXXX)
  trap 'rm -rf -- "$trial"' EXIT
  install_candidate "$trial"
  write_units "$trial" "$trial" Issue160-check_agent 1003
  systemd-analyze verify "$trial/$socket" "$trial/$service"
  if [[ "$variant" == reply ]]; then
    "$trial/venv/bin/python" -I -B "$trial/support/reply-fixture.py" self-check
  else
    /usr/bin/bwrap --unshare-user --unshare-net --bind / / --dev /dev --proc /proc --die-with-parent -- \
      "$trial/venv/bin/python" -I -B "$trial/support/offline_fixture.py" "$trial/support" --self-check --timeout 20
  fi
  exit 0
fi
[[ "$(id -un)" != coder && "$(id -un)" != coordinator ]] || fail "Use the operator login for the real pilot."
[[ "$(id -u coder)" == 1002 && "$(id -u coordinator)" == 1003 ]] || fail "Unexpected vantage fixture accounts."

lock=/run/sucoder-issue160-pilot.lock
socket_path=/run/sucoder-local-message.sock
state=/var/lib/sucoder-local-message
system_units=/run/systemd/system
pilot= fixture_pid= fixture_birth= state_birth= state_created=
lock_created= socket_installed= service_installed= socket_started=
evidence=$(mktemp -d "$HOME/issue160-evidence.XXXXXX")
log="$evidence/fixture.jsonl"
printf 'Pilot evidence is in %s\n' "$evidence"

process_birth() { awk '{sub(/^.*\) /, ""); print $20}' "/proc/$1/stat" 2>/dev/null; }
cleanup() {
  local rc=$? err=0 instances receipt_evidence
  trap - EXIT INT TERM
  set +e
  if [[ -n "$socket_started" ]]; then
    sudo systemctl stop "$socket" || err=1
    instances=$(systemctl list-units --all --plain --no-legend 'sucoder-local-message@*.service' | awk '{print $1}')
    if [[ -n "$instances" ]]; then
      mapfile -t unit_names <<< "$instances"
      sudo systemctl stop "${unit_names[@]}" || err=1
    fi
    [[ ! -e "$socket_path" && ! -L "$socket_path" ]] || err=1
  fi
  if [[ -n "$fixture_pid" && -n "$fixture_birth" && "$(process_birth "$fixture_pid")" == "$fixture_birth" ]]; then
    sudo kill -TERM "$fixture_pid" 2>/dev/null || true
    wait "$fixture_pid" 2>/dev/null || true
  fi
  if [[ "$err" == 0 ]]; then
    [[ -z "$socket_installed" ]] || sudo rm -f -- "$system_units/$socket" || err=1
    [[ -z "$service_installed" ]] || sudo rm -f -- "$system_units/$service" || err=1
    if [[ -n "$socket_installed$service_installed" ]]; then
      sudo systemctl daemon-reload || err=1
    fi
    if [[ -n "$state_created" ]]; then
      if [[ -n "$state_birth" && "$(sudo stat -Lc '%d:%i' "$state")" == "$state_birth" ]]; then
        receipt_evidence=$(sudo mktemp -d /var/lib/sucoder-issue160-evidence.XXXXXX)
        if [[ -n "$receipt_evidence" ]] && sudo mv -T -- "$state" "$receipt_evidence/receipts"; then
          printf 'Private receipt archive is at %s/receipts\n' "$receipt_evidence"
        else
          err=1
        fi
      else
        err=1
      fi
    fi
    if [[ "$pilot" =~ ^/opt/sucoder-issue160-pilot\.[a-zA-Z0-9]+$ ]]; then
      sudo rm -rf --one-file-system -- "$pilot" || err=1
    fi
  fi
  if [[ "$err" == 0 && -n "$lock_created" ]]; then
    sudo rmdir -- "$lock" || err=1
  fi
  [[ ! -f "$log" ]] || cat "$log"
  if [[ "$err" != 0 ]]; then
    printf 'Cleanup incomplete. Check the temporary units, %s and %s before another run.\n' "$lock" "$state" >&2
    [[ "$rc" != 0 ]] || rc=1
  fi
  exit "$rc"
}
create_state() {
  sudo mkdir -m 0700 -- "$state"
  state_created=1
  state_birth=$(sudo stat -Lc '%d:%i' "$state")
  sudo chown coder:coder "$state"
}
start_listener() {
  write_units "$evidence" "$pilot" "$1" 1003
  systemd-analyze verify "$evidence/$socket" "$evidence/$service"
  sudo install -m 0644 "$evidence/$service" "$system_units/$service"
  service_installed=1
  sudo install -m 0644 "$evidence/$socket" "$system_units/$socket"
  socket_installed=1
  sudo systemctl daemon-reload
  socket_started=1
  sudo systemctl start "$socket"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

sudo -v
sudo mkdir -- "$lock"
lock_created=1
[[ "$(systemctl show "$socket" --property=LoadState --value)" == not-found ]] || fail "Existing socket unit; not taking it over."
[[ -z "$(systemctl list-unit-files --no-legend "$socket" "$service")" ]] || fail "Existing broker units; not taking them over."
for path in "$socket_path" "$state" "$system_units/$socket" "$system_units/$service"; do
  [[ ! -e "$path" && ! -L "$path" ]] || fail "Existing broker path $path; not taking it over."
done

pilot=$(sudo mktemp -d /opt/sucoder-issue160-pilot.XXXXXX)
sudo chown "$(id -u):$(id -g)" "$pilot"
install_candidate "$pilot"
chmod 0755 "$pilot"

if [[ "$variant" == reply ]]; then
  project="Issue160-reply-$("$py" -c 'import secrets; print(secrets.token_hex(4))')_agent"
  create_state
  rollouts=$(sudo mktemp -d "$pilot/.reply-rollouts.XXXXXX")
  sudo chown coder:coder "$rollouts"
  manifest="$pilot/support/reply-ready.json"
  reply_fixture="$pilot/support/reply-fixture.py"
  sudo -n -u coder /usr/bin/env -i HOME=/home/coder PATH=/usr/local/bin:/usr/bin:/bin \
    "$pilot/venv/bin/python" -I -B "$reply_fixture" seed "$state" "$rollouts" "$project" 1003 > "$manifest"
  cp -- "$manifest" "$evidence/reply-ready.json"
  start_listener "$project"
  printf '\nSet coordinator_config in the actual managed Coordinator session and run this command there.\n'
  printf '%q -I -B %q check %q "$coordinator_config"\n\n' "$pilot/venv/bin/python" "$reply_fixture" "$manifest"
  printf 'No Codex was started and no send is needed. The listener is for this synthetic project only.\n'
  read -r -t 600 -p 'Press Enter after Coordinator reports the result to clean up, or Ctrl-C to abort. '
  exit 0
fi

(
  cd -- "$pilot"
  exec sudo -n -u coder /usr/bin/env -i HOME=/home/coder PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 \
    /usr/bin/bwrap --unshare-user --unshare-net --bind / / --dev /dev --proc /proc \
    --die-with-parent -- "$pilot/venv/bin/python" -I -B "$pilot/support/offline_fixture.py" "$pilot/support" --timeout 600
) > "$log" 2>&1 &
fixture_pid=$!
fixture_birth=$(process_birth "$fixture_pid")
for _ in $(seq 1 150); do
  grep -q '"state": "ready"' "$log" && break
  sudo -n kill -0 "$fixture_pid" || fail "Fixture exited before readiness."
  sleep 0.1
done
submit_helper="$pilot/support/coordinator-submit.py"
snapshot="$pilot/support/ready.json"
project=$("$pilot/venv/bin/python" -I -B "$submit_helper" prepare "$log" "$snapshot")
create_state
start_listener "$project"

printf '\nGive these commands to the actual managed Coordinator session. Set coordinator_config there.\n'
printf 'First verify this dry-run. Then send the approved fixture text once, only if dry-run passes.\n\n'
printf 'Approve the fixture message shown in this readiness record:\n'
cat "$snapshot"
printf '\n%q -I -B %q submit %q "$coordinator_config"\n' \
  "$pilot/venv/bin/python" "$submit_helper" "$snapshot"
printf '%q -I -B %q submit %q "$coordinator_config" --send\n\n' \
  "$pilot/venv/bin/python" "$submit_helper" "$snapshot"
printf 'Waiting for the fixture, up to 10 minutes. Ctrl-C stops this temporary route.\n'
wait "$fixture_pid"
fixture_pid=
grep -q '"state": "verified"' "$log"
