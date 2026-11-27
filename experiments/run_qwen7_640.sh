#!/bin/bash
# A7: Qwen2.5-Coder 7B + LoRA on all 640 tasks, single attempt (same configuration as the 60-task "base" row).
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=http://localhost:18002/v1 HARNESS_KEY_VAR= HARNESS_MAX_TOKENS=2048 HARNESS_MODEL=qwen7_lora
for split in teste_tamanho teste_estrutura teste_estilo; do
  .venv/bin/python run.py --split $split --limit 1000 --no-tools --label base640
done
