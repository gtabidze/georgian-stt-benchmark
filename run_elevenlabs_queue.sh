#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"

for m in elevenlabs_scribe_v3 elevenlabs_scribe_v2; do
  echo "=========================================="
  echo "[ELEVEN] Starting $m at $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "=========================================="
  if ${PYTHON:-python} run.py --model "$m"; then
    echo "[ELEVEN] Finished $m at $(date '+%Y-%m-%d %H:%M:%S %Z')"
    ${PYTHON:-python} score.py
  else
    echo "[ELEVEN] FAILED $m at $(date '+%Y-%m-%d %H:%M:%S %Z')"
  fi
done
echo "[ELEVEN] DONE at $(date '+%Y-%m-%d %H:%M:%S %Z')"
cat cache/elevenlabs_billed_seconds.json 2>/dev/null || true
