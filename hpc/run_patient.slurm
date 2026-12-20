#!/bin/bash
# One patient per array task. Submit with hpc/3_submit.sh (it fills in the array size).
# ---- UHEM settings: one patient per node, on whichever of these partitions frees up first ----
#   defq / cpu2dq: 128-core nodes      core40q: 40-core nodes      (2-day limit = cpu2dq's maximum)
#   All three are OverSubscribe=EXCLUSIVE: a job always gets (and is charged for) the whole node, so it uses
#   every core of it. --cpus-per-task/--mem below are only the minimum a node must have.
#SBATCH --partition=defq,cpu2dq,core40q
#SBATCH --account=aap001
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
# ------------------------------------------------------------------------------------------------------
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=rt_patient
#SBATCH --output=hpc/logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
P=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" hpc/patients.txt)
[ -n "$P" ] || { echo "no patient for task $SLURM_ARRAY_TASK_ID"; exit 1; }
NC=${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-32}}
export CCC_JOBS=$NC                                   # OpenTPS CCC engine processes = all cores of the node it got (128 or 40)
export OMP_NUM_THREADS=$NC OPENBLAS_NUM_THREADS=$NC MKL_NUM_THREADS=$NC
export MPLBACKEND=Agg HF_HUB_OFFLINE=1                 # no display, no internet needed (data pre-downloaded)
echo "$(date) $P on $(hostname), $CCC_JOBS cores"
# Every step whose output exists is skipped, and the CCC step skips finished beams: resubmitting resumes.
# Each task gets its own status file, so parallel tasks never overwrite one another.
STATUS_FILE="results/ct_grid/$P/uhem_status.json" SKIP_SUMMARY=1 .venv/bin/python scripts/full_patients_mac.py --patients "$P"
echo "$(date) $P finished"
