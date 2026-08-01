#!/usr/bin/env bash
# Obtain KARE, which supplies the MIMIC data pipeline this project's MIMIC adapter reads.
#
# Only needed to run NEW predictions on MIMIC. Reproducing the reported numbers from the
# saved model outputs needs neither KARE nor MIMIC.
#
# KARE states no licence, so its code is not redistributed here. The exemplar-selection
# procedure is reimplemented independently in src/datasets/mimic_kare.py:select_exemplars.
set -euo pipefail
DEST="${1:-third_party/kare_upstream}"
KARE_REPO="${KARE_REPO:-https://github.com/pat-jj/KARE.git}"
KARE_COMMIT="${KARE_COMMIT:-}"   # pin a commit for reproducibility

if [ -d "$DEST/.git" ]; then
  echo "already present: $DEST"
else
  git clone "$KARE_REPO" "$DEST"
fi
if [ -n "$KARE_COMMIT" ]; then
  git -C "$DEST" checkout "$KARE_COMMIT"
else
  echo "WARNING: KARE_COMMIT unset; using upstream HEAD (not reproducible)." >&2
fi

cat <<'MSG'
Next:
  1. Follow KARE's instructions to build the EHR splits from MIMIC-III/IV (PhysioNet
     credentialed access required).
  2. Set kare_data_dir and manifest_dir in config/paths.yaml to the resulting tree.
MSG
