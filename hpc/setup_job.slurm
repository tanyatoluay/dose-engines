#!/bin/bash
# Setup + patient download as a SLURM job (UHEM stops heavy programs on the login node).
#   cd /ari/users/ttoluay_coskun/rt_agent && sbatch hpc/setup_job.slurm
# Output: hpc/logs/setup_<jobid>.out
#SBATCH --partition=defq
#SBATCH --account=aap001
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --job-name=rt_setup
#SBATCH --output=hpc/logs/setup_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "$(date) setup on $(hostname)"
echo "== internet from this compute node"
ok=1
for u in https://huggingface.co https://pypi.org https://github.com; do
  c=$(curl -s -o /dev/null -m 15 -w "%{http_code}" $u || echo FAIL); echo "$u $c"; [ "$c" = "200" ] || ok=0
done
if [ $ok = 0 ]; then
  echo "NO INTERNET on the compute nodes: setup cannot download packages here. Send this log to Claude."; exit 2
fi
export MAKEFLAGS=-j$SLURM_CPUS_PER_TASK
bash hpc/1_setup.sh
.venv/bin/python hpc/2_download.py --n 15
echo "$(date) setup and download finished"
