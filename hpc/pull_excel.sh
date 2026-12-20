#!/bin/bash
# Run on the Mac:  bash hpc/pull_excel.sh            (all finished UHEM patients)
#             or:  bash hpc/pull_excel.sh Lung_Patient_5 Lung_Patient_6
# Copies only each patient's Excel workbook, figures and summary JSON from UHEM ("update meeting/full patients/<P>/",
# a few MB each), not the large dose data, then rebuilds the all-patients workbook on the Mac.
# Asks for the UHEM password twice (list + copy). A patient's existing Mac folder is first moved to mac_results_backup_<date>/, so nothing is overwritten.
set -euo pipefail
HOST=ttoluay_coskun@altay.uhem.itu.edu.tr
DIR=/ari/users/ttoluay_coskun/rt_agent
cd "$(dirname "$0")/.."
FP="update meeting/full patients"
if [ $# -eq 0 ]; then   # every patient whose workbook exists on UHEM
  set -- $(ssh "$HOST" "cd '$DIR/$FP' && ls -d Lung_Patient_*/ 2>/dev/null | tr -d / | while read p; do ls \"\$p\"/Dec15_*_all_engines_summary.json >/dev/null 2>&1 && echo \$p; done")
fi
[ $# -gt 0 ] || { echo "no finished patients on UHEM yet"; exit 0; }
echo "copying: $*"
STAMP=$(date +%Y%m%d_%H%M)
RULES=()
for P in "$@"; do
  if [ -d "$FP/$P" ]; then mkdir -p "mac_results_backup_$STAMP/$FP"; mv "$FP/$P" "mac_results_backup_$STAMP/$FP/$P"; fi
  RULES+=(--include "/$P/" --include "/$P/**")
done
# one rsync for all patients (one password prompt), only the chosen patients' folders
RFP=${FP// /\\ }                        # spaces escaped for the remote side ("update\ meeting/full\ patients")
rsync -av "${RULES[@]}" --exclude '*' "$HOST:$DIR/$RFP/" "$FP/"
.venv/bin/python "$FP/summary_all_patients.py" --dir "$FP"
echo "done: workbooks in '$FP/<patient>/', summary in '$FP/Full_patients_PortPy_vs_all_engines.xlsx'"
[ -d "mac_results_backup_$STAMP" ] && echo "the Mac's earlier versions are in mac_results_backup_$STAMP/" || true
