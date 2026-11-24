#!/usr/bin/env bash
# Training-heavy static profiling parameters shared across local and Slurm runs.
#
# Usage:
#   source scripts/static_case.sh               # populates LSM_STATIC_ARGS
#   ./scripts/static_case.sh                    # prints the flags
#   ./scripts/static_case.sh <binary> [extra]   # runs <binary> with the preset

LSM_STATIC_ARGS=(
    --option put
    --spot 28
    --strike 40
    --rate 0.06
    --dividend 0
    --volatility 0.3
    --maturity 2
    --training-paths 2000000
    --pricing-paths 50000
    --steps 250
    --seed 42
    --iterations 2
    --warmup 0
)

if ! (return 0 2>/dev/null); then
    if [[ $# -eq 0 ]]; then
        printf '%s\n' "${LSM_STATIC_ARGS[*]}"
    else
        exec "$1" "${LSM_STATIC_ARGS[@]}" "${@:2}"
    fi
fi
