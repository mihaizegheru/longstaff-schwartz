#!/bin/bash
#SBATCH --job-name=lsm-serial-perf
#SBATCH --partition=haswell
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=results/slurm-%x-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results profiles

JOB_ID="${SLURM_JOB_ID:-local}"
JSON_OUT="results/serial_perf_${JOB_ID}.json"
PERF_DATA="profiles/serial_slurm_${JOB_ID}.data"
PERF_REPORT="profiles/serial_slurm_${JOB_ID}_report.txt"

lscpu | grep -E 'Model name|CPU\(s\):' || true

apptainer exec --bind "$PWD:$PWD" --pwd "$PWD" results/lsm-perf.sif bash -lc "
    set -euo pipefail
    source scripts/static_case.sh
    perf record -F 99 -e cpu-clock -g --call-graph fp -o '$PERF_DATA' \
        -- ./results/serial-static \"\${LSM_STATIC_ARGS[@]}\" > '$JSON_OUT'
    perf report -f --stdio -n --percent-limit 0.5 -i '$PERF_DATA' > '$PERF_REPORT'
"

cat "$JSON_OUT"
head -n 45 "$PERF_REPORT"
