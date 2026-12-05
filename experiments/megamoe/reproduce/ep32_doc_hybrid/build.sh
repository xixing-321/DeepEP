#!/usr/bin/env bash
set -euo pipefail
: "${EP32_SOURCE:?frozen source checkout}"
: "${EP32_BUILD:?new private absolute build directory}"
: "${EP32_FRAMEWORK_PYTHON:?existing Python3.12/Torch2.10 environment}"
: "${EP32_CANN_ENV:?CANN9.2.0 set_env.sh}"
: "${SHMEM_ROOT:?pinned existing SDK}"
: "${CATLASS_ROOT:?pinned existing CATLASS}"
tools="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ "$EP32_SOURCE" = /* && "$EP32_BUILD" = /* && "$EP32_FRAMEWORK_PYTHON" = /* ]]
[[ "$(git -C "$EP32_SOURCE" rev-parse HEAD)" == 0e43d83936c1eb87cc5f3594281e37ff4d828bda ]]
test -z "$(git -C "$EP32_SOURCE" status --porcelain --untracked-files=no)"
mkdir -- "$EP32_BUILD" # exclusive; never overwrite a previous build
trap 'rc=$?; printf "%s\n" "$rc" > "$EP32_BUILD/exitcode"; exit "$rc"' EXIT
source "$EP32_CANN_ENV"
source "$tools/recipe.sh"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PIP_TARGET PIP_PREFIX PIP_USER
export PYTHONDONTWRITEBYTECODE=1 PIP_CONFIG_FILE=/dev/null
export XDG_CACHE_HOME="$EP32_BUILD/cache" PIP_CACHE_DIR="$EP32_BUILD/cache/pip"
export TORCH_EXTENSIONS_DIR="$EP32_BUILD/cache/torch-extensions" TMPDIR="$EP32_BUILD/tmp"
mkdir -p -- "$TMPDIR" "$PIP_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
"$EP32_FRAMEWORK_PYTHON" -m venv --system-site-packages "$EP32_BUILD/venv"
export PYTHON="$EP32_BUILD/venv/bin/python"
export CONDA_PREFIX="$(dirname "$(dirname "$EP32_FRAMEWORK_PYTHON")")"
export LD_LIBRARY_PATH="$SHMEM_ROOT/lib:$(dirname "$(dirname "$EP32_FRAMEWORK_PYTHON")")/lib:${LD_LIBRARY_PATH:-}"
"$PYTHON" "$EP32_SOURCE/scripts/record_shmem_sdk.py" --sdk "$SHMEM_ROOT" --check > "$EP32_BUILD/sdk-before.log" 2>&1
bash "$EP32_SOURCE/experiments/megamoe/scripts/build.sh" > "$EP32_BUILD/build.log" 2>&1
"$PYTHON" "$EP32_SOURCE/scripts/record_shmem_sdk.py" --sdk "$SHMEM_ROOT" --check > "$EP32_BUILD/sdk-after.log" 2>&1
cd -- "$EP32_BUILD"
"$PYTHON" -I "$tools/repro.py" identity --source "$EP32_SOURCE" --output "$EP32_BUILD/installed-identity.json"
find "$EP32_SOURCE/dist" -name '*.whl' -type f -print > "$EP32_BUILD/wheel-paths.txt"
printf 'Build verified: %s\n' "$EP32_BUILD/installed-identity.json"
