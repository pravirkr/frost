#!/usr/bin/env bash
# Configure is done; run ci-tidy build in parallel with prebuild lint, then clang-tidy.
set -uo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"

FAILURES_FILE=$(mktemp "${TMPDIR:-/tmp}/frost-ci-static-failures.XXXXXX")
trap 'rm -f "$FAILURES_FILE"' EXIT
export FAILURES_FILE
export CI_AGGREGATE=1
export LLVM_VERSION="${LLVM_VERSION:-23}"
export BUILD_DIR="${BUILD_DIR:-build-ci-tidy}"

export JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
cmake --build --preset ci-tidy --parallel "$JOBS" &
build_pid=$!

PHASE=prebuild scripts/ci_static_analysis.sh

if ! wait "$build_pid"; then
    printf 'cmake build (ci-tidy)\n' >>"$FAILURES_FILE"
fi

PHASE=postbuild scripts/ci_static_analysis.sh
exit $?
