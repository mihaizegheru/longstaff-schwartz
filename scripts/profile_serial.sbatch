#!/bin/bash
#SBATCH --job-name=lsm-profile
#SBATCH --partition=haswell
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=profile_%j.out

set -euo pipefail

# Submit from the repository root. Load your cluster's Apptainer/Bazel modules
# before sbatch if they are not already available. The Python runner lives on
# the host; build and profiling tools run inside the image.
cd "${SLURM_SUBMIT_DIR:?Submit this job using sbatch from the repository root}"

SIF=${SIF:-/export/home/acs/prof/stefan_dan.ciocirlan/TMP/DO_NOT_DELETE_IMGS/app-perf-valgrind-profiling.sif}

export LC_ALL=C

python3 scripts/profile_apptainer.py --image "$SIF" "$@"
