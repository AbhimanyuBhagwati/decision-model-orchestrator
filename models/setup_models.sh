#!/bin/sh
# Fetch the models this project compares. Safe to run again: finished downloads are skipped, partial ones resume.
# Progress is appended to logs/models.log.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs models/arch-router
LOG=logs/models.log
say() { echo "$(date '+%H:%M:%S') $*" | tee -a "$LOG"; }

# 1. Arch-Router. `ollama pull hf.co/katanemo/Arch-Router-1.5B.gguf` failed here with
#    "http: no Location header in response" (Ollama 0.40.3), so the file is downloaded directly.
GGUF=models/arch-router/Arch-Router-1.5B-Q4_K_M.gguf
SIZE=986047936
if ! ollama list | grep -q '^arch-router:1.5b-q4'; then
  have=$(stat -f%z "$GGUF" 2>/dev/null || echo 0)
  if [ "$have" -lt "$SIZE" ]; then
    say "downloading Arch-Router ($have of $SIZE bytes present)"
    curl -L -s -S -C - --retry 5 -o "$GGUF" \
      "https://huggingface.co/katanemo/Arch-Router-1.5B.gguf/resolve/main/Arch-Router-1.5B-Q4_K_M.gguf" 2>>"$LOG"
  fi
  [ -f models/arch-router/LICENSE ] || curl -L -s -S -o models/arch-router/LICENSE \
      "https://huggingface.co/katanemo/Arch-Router-1.5B/resolve/main/LICENSE" 2>>"$LOG"
  (cd models/arch-router && ollama create arch-router:1.5b-q4 -f Modelfile >>"../../$LOG" 2>&1) \
    && say "arch-router:1.5b-q4 ready" || say "FAILED to create arch-router:1.5b-q4"
else
  say "arch-router:1.5b-q4 already installed"
fi

# 2. Two small general-purpose models from the Ollama library, as comparison decision models.
for m in "$@"; do
  if ollama list | grep -q "^$m"; then say "$m already installed"; continue; fi
  say "pulling $m"
  ollama pull "$m" >/dev/null 2>>"$LOG" && say "$m ready" || say "FAILED to pull $m"
done
say "setup finished"
