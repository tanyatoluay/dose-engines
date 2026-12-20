#!/bin/bash
# Run on the Mac when UHEM patients are done:  bash hpc/pull_from_uhem.sh <user>@<host> <project-dir-on-uhem> Lung_Patient_5 Lung_Patient_6 ...
# Brings back each patient's results and Excel files (not the large intermediate data/), then rebuilds the all-patients workbook.
set -euo pipefail
SRC_HOST=${1:?}; SRC_DIR=${2:?}; shift 2
cd "$(dirname "$0")/.."
STAMP=$(date +%Y%m%d_%H%M)
for P in "$@"; do
  # keep the Mac's own results for this patient (if any) instead of overwriting them
  for d in "results/ct_grid/$P" "update meeting/full patients/$P"; do
    [ -d "$d" ] && mkdir -p "mac_results_backup_$STAMP/$(dirname "$d")" && mv "$d" "mac_results_backup_$STAMP/$d"
  done
  rsync -av "$SRC_HOST:$SRC_DIR/results/ct_grid/$P/" "results/ct_grid/$P/"
  rsync -av "$SRC_HOST:$SRC_DIR/update\ meeting/full\ patients/$P/" "update meeting/full patients/$P/"
done
.venv/bin/python "update meeting/full patients/summary_all_patients.py" --dir "update meeting/full patients"
