#!/bin/sh
# Is the fused architecture still exactly the one of mobilenetv3_minimalistic_cfu_fused_boosted?
#   scripts/check_fused_intact.sh                    compares with the SHA-256 sums recorded from the original project
#   scripts/check_fused_intact.sh ../mobilenetv3_minimalistic_cfu_fused_boosted    also compares with that folder directly
# Covers cfu.v (the hardware), the driver, the fused/remap code, the fusion plan, the TFLM kernel hooks and the model.
cd "$(dirname "$0")/.." || exit 1
fail=0
sha256sum -c scripts/fused_files.sha256 || fail=1
if [ -n "$1" ]; then
  echo "--- byte comparison with $1"
  for f in $(awk '{print $2}' scripts/fused_files.sha256); do
    cmp "$f" "$1/$f" && echo "$f: identical" || fail=1
  done
fi
[ $fail -eq 0 ] && echo "RESULT: FUSED ARCHITECTURE INTACT" || { echo "RESULT: SOMETHING CHANGED (see above)"; exit 1; }
