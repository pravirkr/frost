#!/usr/bin/env bash
# Architecture, pre-commit lint/format hooks, and clang-tidy.
#
# PHASE:
#   prebuild  — architecture + pre-commit (no compile DB)
#   postbuild — clang-tidy (needs BUILD_DIR)
#   all       — default; run everything sequentially
#
# CI_AGGREGATE=1: prebuild/postbuild record failures and only exit non-zero on
# postbuild or all after printing the combined summary (for parallel lint job).
#
# Usage:
#   LLVM_VERSION=23 JOBS=4 BUILD_DIR=build-ci-tidy scripts/ci_static_analysis.sh

set -uo pipefail

LLVM_VERSION=${LLVM_VERSION:-23}
BUILD_DIR=${BUILD_DIR:-build-ci-tidy}
PHASE=${PHASE:-all}
CI_AGGREGATE=${CI_AGGREGATE:-0}
FAILURES_FILE=${FAILURES_FILE:-}
JOBS=${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}

pick_tool() {
    if command -v "$1-${LLVM_VERSION}" >/dev/null 2>&1; then
        printf '%s\n' "$1-${LLVM_VERSION}"
    else
        printf '%s\n' "$1"
    fi
}

CLANG_TIDY=$(pick_tool clang-tidy)
RUN_CLANG_TIDY=$(pick_tool run-clang-tidy)

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"

failures=()

record_failure() {
    local name=$1
    failures+=("$name")
    if [[ -n $FAILURES_FILE ]]; then
        printf '%s\n' "$name" >>"$FAILURES_FILE"
    fi
}

run_step() {
    local name=$1
    shift
    printf '\n======== %s ========\n' "$name"
    if "$@"; then
        printf 'OK: %s\n' "$name"
    else
        printf 'FAILED: %s\n' "$name"
        record_failure "$name"
    fi
}

run_prebuild() {
    run_step "architecture (docs/architecture.md)" scripts/check_architecture.sh
    run_step "pre-commit" env SKIP=check-architecture pre-commit run --all-files
}

run_postbuild() {
    run_step "clang-tidy" \
        "$RUN_CLANG_TIDY" -quiet -p "$BUILD_DIR" \
        -clang-tidy-binary "$CLANG_TIDY" \
        -warnings-as-errors='*' -j "$JOBS" \
        "$repo_root/(lib|tests|applications)/"
}

print_summary() {
    local -a all_failures=()
    if [[ -n $FAILURES_FILE && -f $FAILURES_FILE ]]; then
        while IFS= read -r line; do
            [[ -n "$line" ]] && all_failures+=("$line")
        done <"$FAILURES_FILE"
    elif ((${#failures[@]} > 0)); then
        all_failures=("${failures[@]}")
    fi

    printf '\n======== summary ========\n'
    if ((${#all_failures[@]} == 0)); then
        echo "All static analysis checks passed."
        return 0
    fi

    echo "The following checks failed:"
    local seen=""
    local name
    for name in "${all_failures[@]}"; do
        if [[ "$seen" != *"|$name|"* ]]; then
            echo "  - $name"
            seen+="|$name|"
        fi
    done
    return 1
}

if [[ -n $FAILURES_FILE && $PHASE == prebuild && $CI_AGGREGATE == 1 ]]; then
    : >"$FAILURES_FILE"
fi

case "$PHASE" in
    prebuild)
        run_prebuild
        if [[ $CI_AGGREGATE == 1 ]]; then
            exit 0
        fi
        print_summary
        ;;
    postbuild)
        run_postbuild
        print_summary
        ;;
    all)
        run_prebuild
        run_postbuild
        print_summary
        ;;
    *)
        echo "Unknown PHASE=$PHASE (expected prebuild, postbuild, or all)" >&2
        exit 2
        ;;
esac
