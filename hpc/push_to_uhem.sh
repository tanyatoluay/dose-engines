#!/bin/bash
# Run on the Mac:  bash hpc/push_to_uhem.sh <user>@<uhem-login-host> <project-dir-on-uhem>
# e.g.            bash hpc/push_to_uhem.sh tanya@sariyer.uhem.itu.edu.tr /okyanus/users/tanya/rt_agent
# Copies the code only (no environments, no patient data, no results except the tuned OpenTPS model).
# Filter rules start with / so they apply only at the project's top level (a bare 'data/' also skipped OpenTPS's own opentps/core/data).
set -euo pipefail
DEST_HOST=${1:?usage: push_to_uhem.sh user@host /path/on/uhem}
DEST_DIR=${2:?usage: push_to_uhem.sh user@host /path/on/uhem}
cd "$(dirname "$0")/.."
ssh "$DEST_HOST" "mkdir -p '$DEST_DIR'"
rsync -av --prune-empty-dirs \
  --exclude '/.venv/' --exclude '/external/otps-venv/' --exclude '.git/' --exclude '__pycache__/' --exclude '.DS_Store' \
  --exclude '/external/opentps/testData/' --exclude '/external/ccc_build/CCC_DoseEngine' \
  --exclude '/external/ccc_tuned/CCC_DoseEngine' --exclude '/external/ccc_tuned/CCC_DoseEngine.prev' \
  --include '/results/' --include '/results/ct_grid/' --include '/results/ct_grid/Lung_Patient_51/' \
  --include '/results/ct_grid/Lung_Patient_51/opentps_tuning/' \
  --include '/results/ct_grid/Lung_Patient_51/opentps_tuning/model_tuned.json' --exclude '/results/**' \
  --include '/update meeting/' --include '/update meeting/full patients/' \
  --include '/update meeting/full patients/*.py' --include '/update meeting/full patients/README.md' \
  --exclude '/update meeting/**' \
  --exclude '/data/' --exclude '/_to_delete/' --exclude '/mac_results_backup_*/' \
  ./ "$DEST_HOST:$DEST_DIR/"
echo "Code copied to $DEST_HOST:$DEST_DIR"
