#!/bin/sh
# Run every measurement, one after another, then rebuild the report. Finished cases are skipped,
# so this can be re-run after an interruption. Follow it with:
#     tail -f logs/eval.log          or          python3 eval/run_eval.py status
cd "$(dirname "$0")/.."
mkdir -p logs
{
  echo "=== $(date '+%H:%M:%S') routing"
  python3 eval/run_eval.py routing --routers keyword embedding qwen3:4b-instruct arch arch-native llama3.2:3b gemma3:4b
  for worker in "$@"; do
    echo "=== $(date '+%H:%M:%S') answers with worker $worker"
    python3 eval/run_eval.py answers --worker "$worker"
  done
  echo "=== $(date '+%H:%M:%S') report"
  python3 eval/report.py
  echo "=== $(date '+%H:%M:%S') finished"
} >> logs/eval.log 2>&1
