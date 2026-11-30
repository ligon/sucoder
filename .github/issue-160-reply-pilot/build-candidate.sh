#!/usr/bin/env bash
# Build the issue 160 operator kit from a clean checkout, never the live mirror.
set -euo pipefail
umask 022
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source=$(cd -- "${1:?pass an isolated source checkout}" && pwd -P)
output=$(realpath -m -- "${2:?pass a new output directory}")
variant=${3:-send}
case "$variant" in
  send)
    pin=a419ad784dcd751eaa6a1ae6f55aa67ef1a3e1a1
    files=(offline_fixture.py coordinator-submit.py)
    export_paths=(tests/__init__.py tests/codex_app_server.py examples/local-message-broker)
    archive_test_paths=(tests)
    artifact_name=issue-160-a419ad7-r2.tar.gz ;;
  reply)
    pin=f13b66e20838701e418e66d114508337c1f28ecc
    files=(reply-fixture.py)
    export_paths=(examples/local-message-broker)
    archive_test_paths=()
    artifact_name=issue-160-reply-f13b66e.tar.gz ;;
  *) exit 2 ;;
esac
py=/usr/bin/python3
poetry=${POETRY:-poetry}

[[ "$source" != /home/coder/mirrors/SuCoder && "$source" != /home/ligon/Projects/SuCoder ]]
[[ "$(git -C "$source" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$source" status --porcelain)" ]]
mkdir -- "$output"
kit=$(mktemp -d /tmp/issue160-build.XXXXXX)
trap 'rm -rf -- "$kit"' EXIT
mkdir "$kit/wheels"

git -C "$source" archive "$pin" "${export_paths[@]}" |
  tar -xf - -C "$kit"
for file in operator-pilot.sh "${files[@]}"; do
  install -m 0644 "$here/$file" "$kit/"
done
printf '%s\n' "$pin" > "$kit/REVISION"
"$py" -c 'import platform,sys; print(platform.machine(), *sys.version_info[:2], sep="-")' > "$kit/PLATFORM"
"$py" - "$source/poetry.lock" > "$kit/requirements.lock" <<'PY'
import sys
import tomllib
with open(sys.argv[1], "rb") as lock:
    packages = tomllib.load(lock)["package"]
for package in packages:
    if "main" not in package["groups"] or package["optional"]:
        continue
    marker = package.get("markers", "")
    if isinstance(marker, dict):
        marker = marker.get("main", "")
    # The operator target is Linux and does not install optional extras.
    if package["name"] == "colorama":
        continue
    requirement = f'{package["name"]}=={package["version"]}'
    if marker:
        requirement += "; " + marker
    hashes = sorted(item["hash"] for item in package["files"] if item["file"].endswith(".whl"))
    if not hashes:
        raise ValueError("No locked wheels for " + requirement)
    print(requirement, *("--hash=" + value for value in hashes))
PY

"$poetry" --directory "$source" build --format wheel --output "$kit/wheels"
"$py" -m venv "$kit/download-env"
"$kit/download-env/bin/python" -I -m pip --disable-pip-version-check download \
  --only-binary=:all: --no-deps --require-hashes --dest "$kit/wheels" -r "$kit/requirements.lock"
artifact="$output/$artifact_name"
tar -czf "$artifact" -C "$kit" REVISION PLATFORM requirements.lock wheels examples \
  "${archive_test_paths[@]}" operator-pilot.sh "${files[@]}"
chmod 0640 "$artifact"
sha256sum "$artifact"
git -C "$source" diff --exit-code "$pin"
