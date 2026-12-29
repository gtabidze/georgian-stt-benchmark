#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"

# Note: cached outputs in cache/*.jsonl are reused (resume). Delete a cache/<model>.jsonl file
# yourself if you want to rerun that model from scratch.

# Document whisper_large_v3 as deferred on CPU-only (measured pilot RTF=1.776 -> ~5.45h ETA > 3h budget)
cat > cache/whisper_large_v3.meta.json <<'EOF'
{
  "id": "whisper_large_v3",
  "display_name": "OpenAI Whisper large-v3 (faster-whisper int8)",
  "family": "whisper",
  "kind": "open",
  "repo_or_endpoint": "openai/whisper-large-v3 (faster-whisper: large-v3)",
  "version": "large-v3 (CTranslate2 int8)",
  "params": "1.55B",
  "license": "Apache-2.0",
  "commercial_ok": true,
  "notes": "Not run on full set on CPU-only: 3-utterance pilot measured RTF=1.776 (~5.45h ETA for 3.07h audio, exceeding 3h wall-clock budget). Adapter is implemented and ready for GPU.",
  "docs_url": "https://huggingface.co/openai/whisper-large-v3",
  "required_env_vars": [],
  "status": "skipped_cpu_budget",
  "reason": "Measured pilot RTF=1.776 (~5.45h ETA on 8-vCPU CPU-only box, >3h budget)"
}
EOF

MODELS=(
  nvidia_fastconformer_ka
  lukab_fastconformer_ka
  omniasr_ctc_300m
  xlsr_georgian_m3hrdadfi
  mms_1b_all
  lukab_omniasr_ctc_1b
  whisper_large_v3_turbo
)

for m in "${MODELS[@]}"; do
  echo "=========================================="
  echo "[QUEUE] Starting $m at $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "=========================================="
  if ${PYTHON:-python} run.py --model "$m"; then
    echo "[QUEUE] Finished $m at $(date '+%Y-%m-%d %H:%M:%S %Z')"
    ${PYTHON:-python} score.py
  else
    echo "[QUEUE] FAILED $m at $(date '+%Y-%m-%d %H:%M:%S %Z')"
  fi
done

echo "[QUEUE] ALL MODELS DONE at $(date '+%Y-%m-%d %H:%M:%S %Z')"
${PYTHON:-python} score.py
