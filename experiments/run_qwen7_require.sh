#!/bin/bash
# A3: require Qwen 7B (base and LoRA) to call verificar_kernel before the final answer. Waits for the A7 run
# (same server). Same 60 tasks.
cd "$(dirname "$0")/.."
while pgrep -f "experiments/run_qwen7_640.sh" >/dev/null; do sleep 60; done
export HARNESS_BASE_URL=http://localhost:18002/v1 HARNESS_KEY_VAR= HARNESS_MAX_TOKENS=2048
N=${N:-20}
for split in teste_tamanho teste_estrutura teste_estilo; do
  for m in qwen7 qwen7_lora; do
    HARNESS_MODEL=$m .venv/bin/python run.py --split $split --sample $N --full --require-verify --label full_require
  done
done
