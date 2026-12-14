#!/bin/bash
set -eu
cd "$(dirname "$0")"
docker info >/dev/null || { echo "Start Docker Desktop first."; exit 1; }
for root in "${MODEL_ROOT:-$PWD/models}" "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive" "$HOME"/"Google Drive"/"My Drive"; do
  a="$root/Spark_TTS_2000_v3/final_adapter"
  if [ -s "$a/adapter_config.json" ] && [ -s "$a/adapter_model.safetensors" ] && [ -s "$root/Spark_TTS_2000_v1/prepared_pairs.jsonl" ]; then
    export MODEL_ROOT="$root"
    echo "Using $root. Open http://localhost:8080 after application startup completes."
    exec docker compose up --build
  fi
done
echo "Missing V3 adapter or voice cache. See README.md for the three required files."
exit 1
