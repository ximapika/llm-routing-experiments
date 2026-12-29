#!/usr/bin/env bash
# Server only. Install into a fresh workspace or reuse the GPU wheels from the H20 calibration.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
[[ "$here" == "$root/src/true-machine" ]] || exit 2
cd "$root"
export HOME="$root/HOME" TMPDIR="$root/cache" PYTHONDONTWRITEBYTECODE=1
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$root/cache/xdg"
export PIP_CACHE_DIR="$root/cache/pip" PYTHONNOUSERSITE=1
mkdir -p "$HOME" cache jobs env
py=${PYTHON:-python3.11}
"$py" -B -c 'import sys; assert sys.version_info[:2] == (3,11)'
if [[ ! -e env/gpu ]]; then
    if [[ -n ${H20_VENV:-} ]]; then
        test -f "$H20_VENV/lib/python3.11/site-packages/vllm/__init__.py"
        "$py" -B -m venv --without-pip env/gpu
        (cd "$H20_VENV"; tar --exclude=__pycache__ -cf - lib include share bin) |
            tar --skip-old-files -xf - -C env/gpu
    else
        "$py" -B -m venv env/gpu
        env/gpu/bin/python -B -m pip install -r "$here/gpu-requirements.lock"
    fi
fi
# Use Python by its absolute path. Never source old activation scripts.
env/gpu/bin/python -B - "$here/gpu-requirements.lock" <<'PY'
from importlib.metadata import version
from pathlib import Path
from sys import argv
for line in Path(argv[1]).read_text().splitlines():
    package, expected = line.split("==")
    got = version(package)
    if got != expected:
        raise SystemExit(f"{package} version mismatch: {got}, expected {expected}")
print("GPU package versions match the H20 lock")
PY
