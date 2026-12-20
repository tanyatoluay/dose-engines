#!/bin/bash
# Re-pick the patient list (skipping patients whose planner beams are incomplete) and download any new patients,
# as a SLURM job (downloads are not allowed to load the login node).
#   cd /ari/users/ttoluay_coskun/rt_agent && sbatch hpc/download_job.slurm
#SBATCH --partition=defq,cpu2dq,core40q
#SBATCH --account=aap001
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --job-name=rt_download
#SBATCH --output=hpc/logs/download_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
cp hpc/patients.txt "hpc/patients_before_$(date +%Y%m%d_%H%M).txt"
.venv/bin/python hpc/2_download.py --n 15 ${DL_ARGS:-}
echo "$(date) download finished"; cat hpc/patients.txt
