#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/static_case.sh

mkdir -p results profiles
bazel build --config=profile //implementations/serial:serial

/usr/bin/time -v -o results/serial_static.time.txt \
    perf record -F 99 -e cycles -g --call-graph fp -o profiles/serial_static.data \
    -- ./bazel-bin/implementations/serial/serial "${LSM_STATIC_ARGS[@]}" "$@" \
    > results/serial_static.json

perf report -f --stdio -n --percent-limit 0.5 -i profiles/serial_static.data \
    > profiles/serial_static_report.txt

cat results/serial_static.json
grep -E 'Elapsed \(wall clock\)|User time|System time|Maximum resident set size|Swaps' results/serial_static.time.txt
