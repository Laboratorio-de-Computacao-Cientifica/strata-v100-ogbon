#!/usr/bin/env bash
# Download the model files pinned by the Strata catalog (terminal/strata_control).
# Uses the exact HF URLs the catalog resolves; resumes with curl -C -.
set -u
MODELS="${MODELS:-/home/cimatec/william.vianna/strata-deepseek-v100/models}"
LOG="${LOG:-/home/cimatec/william.vianna/strata-deepseek-v100/logs/download.log}"
mkdir -p "$MODELS" "$(dirname "$LOG")"

DS="https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/resolve/main"
QW="https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main"

# DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_S (96.71 GiB, 5 shards)
DS_FILES=(
  "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
  "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00002-of-00005.gguf"
  "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00003-of-00005.gguf"
  "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00004-of-00005.gguf"
  "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00005-of-00005.gguf"
)
# DeepSeek-V4.1-Flash-1214 Engram IQ4_NL (103 GiB, required) + DSpark-3 drafter (7.92 GiB)
DS_EXTRA=(
  "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
  "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
  "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
)
# Qwen4-35B-A3B Compact (.strata v3) + PLE Q4 table + MTP + Vision
QW_FILES=(
  "Qwen4-35B-A3B-Compact-v3.strata:Qwen4-35B-A3B-Compact.strata"
  "Qwen4-35B-A3B-PLE-Q4.gguf:Qwen4-35B-A3B-PLE-Q4.gguf"
  "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata:Qwen4-35B-A3B-MTP.strata"
  "Qwen4-35B-A3B-Vision.strata:Qwen4-35B-A3B-Vision.strata"
)

fetch() {  # fetch <url> <dest>
  local url="$1" dest="$2"
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    curl -sS -L -C - --retry 5 --retry-delay 5 --connect-timeout 20 \
         -o "$dest" "$url" >>"$LOG" 2>&1 && return 0
    echo "retry $attempt: $dest" >>"$LOG"
    sleep 5
  done
  echo "FAILED: $dest" >>"$LOG"
  return 1
}

pids=()
for f in "${DS_FILES[@]}" "${DS_EXTRA[@]}"; do
  fetch "$DS/$f" "$MODELS/$f" & pids+=($!)
done
for spec in "${QW_FILES[@]}"; do
  remote="${spec%%:*}"; local_name="${spec##*:}"
  fetch "$QW/$remote" "$MODELS/$local_name" & pids+=($!)
done
wait "${pids[@]}"
echo "ALL DONE $(date -Is)" >>"$LOG"
