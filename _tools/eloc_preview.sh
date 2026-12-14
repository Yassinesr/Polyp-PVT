# Sourced by ELOC launchers before argument parsing or any workload.
# Unset or explicit 0 retains normal execution. Unknown settings fail closed.
case ${DRY_RUN-0} in
    0|1) eloc_preview_mode=${DRY_RUN-0} ;;
    *) printf 'Invalid DRY_RUN=%q (expected 0 or 1)\n' "$DRY_RUN" >&2; exit 2 ;;
esac
eloc_args=()
for arg in "$@"; do
    case "$arg" in
        --dry-run) eloc_preview_mode=1 ;;
        -*|DRY_RUN=*) printf 'Unexpected argument %q. Use --dry-run or prefix DRY_RUN=1.\n' "$arg" >&2; exit 2 ;;
        *) eloc_args+=("$arg") ;;
    esac
done
set -- "${eloc_args[@]}"
unset eloc_args arg

eloc_preview() {
    local limit=$1
    shift
    if (( eloc_argc > limit )); then
        printf 'Too many arguments for %s\n' "$0" >&2
        exit 2
    fi
    if [[ $eloc_preview_mode == 1 ]]; then
        printf 'DRY_RUN=1 %s (preview only)\n' "${0##*/}"
        printf '  %s=%q\n' "$@"
        exit 0
    fi
}
eloc_argc=$#
