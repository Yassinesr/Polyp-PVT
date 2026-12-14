#!/usr/bin/env bash
# Isolated tests. Only dirname is available to launchers, all workload
# commands are traps. No data, checkpoints or GPU tools are needed.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp"/{repo/_tools,bin}
cp _tools/eloc_preview.sh "$tmp/repo/_tools/"
ln -s "$(command -v dirname)" "$tmp/bin/dirname"
for cmd in python python3 bash tee mkdir git sha256sum nvidia-smi; do
    printf '%s\n' '#!/bin/bash' 'echo "$0" >> "$TRAP_LOG"; exit 87' > "$tmp/bin/$cmd"
    chmod +x "$tmp/bin/$cmd"
done
run_case() {
    local expected=$1 setting=$2 status=0
    shift 2
    rm -f "$tmp/trap"
    (
        unset DRY_RUN
        if [[ $setting != unset ]]; then export DRY_RUN="$setting"; fi
        export PATH="$tmp/bin" TRAP_LOG="$tmp/trap"
        "$BASH" "$tmp/repo/$script" "$@"
    ) > "$tmp/log" 2>&1 || status=$?
    case "$expected" in
        preview) [[ $status == 0 && ! -e $tmp/trap ]] && grep -q 'preview only' "$tmp/log" && grep -q 'output=' "$tmp/log" ;;
        reject) [[ $status != 0 && ! -e $tmp/trap ]] ;;
        real) [[ $status != 0 && -s $tmp/trap ]] ;;
    esac || { echo "FAIL $script $expected ($setting) $*"; cat "$tmp/log"; exit 1; }
    [[ ! -e "$tmp/repo/runs" ]]
}
check() {
    local script=$1
    shift
    bash -n "$script"
    cp "$script" "$tmp/repo/"
    run_case preview 1 "$@"
    run_case preview unset --dry-run "$@"
    run_case preview 0 "$@" --dry-run
    run_case reject yes "$@"
    run_case reject '' "$@"
    run_case reject unset "$@" --dry_run
    run_case reject unset "$@" DRY_RUN=1
    run_case real unset "$@"
    run_case real 0 "$@"
    echo "PASS $script $*"
}
check run_eloc.sh A6 0
check run_eloc.sh baseline 1 'path with spaces'
check run_erf_base.sh 0 dataset/ERF_s1 runs/erf_s1/base
check run_erf_train.sh hard 0
check run_erf_train.sh persistent 1
check run_erf_audit.sh
check run_binary_attention.sh global 0
check run_binary_attention.sh spatial 1
check run_binary_attention_suite.sh
check run_rfb3_intervention_suite.sh
check run_external_generalization_suite.sh
script=run_eloc.sh
run_case reject 1 invalid 0
run_case reject 1 A6
rm "$tmp/repo/_tools/eloc_preview.sh"
run_case reject 1 A6 0
echo 'All launcher isolation tests passed'
