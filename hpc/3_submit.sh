#!/bin/bash
# Run on the UHEM login node after 1_setup.sh and 2_download.py:  bash hpc/3_submit.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p hpc/logs
N=$(grep -c . hpc/patients.txt)
grep -q CHANGE_ME hpc/run_patient.slurm && { echo "Edit partition/account in hpc/run_patient.slurm first"; exit 1; }
MAXRUN=${MAXRUN:-5}                  # at most this many patients run at once (MAXRUN=8 bash hpc/3_submit.sh to change)
OUT=$(sbatch --array=0-$((N - 1))%$MAXRUN hpc/run_patient.slurm 2>&1) || true
echo "$OUT"
echo "$OUT" | grep -q "Submitted batch job" || { echo "SUBMISSION FAILED: nothing was submitted (see the message above)"; exit 1; }
echo "Submitted $N patients, at most $MAXRUN at a time: $(tr '\n' ' ' < hpc/patients.txt)"
echo "Watch:   squeue -u $USER      Logs: hpc/logs/      Per-patient progress: results/ct_grid/<P>/full_patients_log.txt"
