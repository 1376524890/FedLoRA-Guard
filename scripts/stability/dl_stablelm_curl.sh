#!/usr/bin/env bash
set -euo pipefail
D=/home/marktom/models/stablelm-2-1.6b-chat
mkdir -p "$D"
for f in model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  for i in 1 2 3 4 5 6 7 8; do
    curl -sL -C - --retry 5 --retry-delay 2 --max-time 1200 -o "$D/$f" "https://huggingface.co/stabilityai/stablelm-2-1_6b-chat/resolve/main/$f" && break || sleep 3
  done
done
echo DOWNLOAD_DONE
