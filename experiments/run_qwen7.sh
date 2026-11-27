#!/bin/bash
# Qwen2.5-Coder 7B (dense), base and with the previous paper's LoRA, served on the cluster workbench (vLLM 0.33,
# hermes tool-call parser) through the tunnel on port 18002. Same 60 tasks as the ablation.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=http://localhost:18002/v1 HARNESS_KEY_VAR= HARNESS_MAX_TOKENS=2048
N=${N:-20}
for split in teste_tamanho teste_estrutura teste_estilo; do
  export HARNESS_MODEL=qwen7
  .venv/bin/python run.py --split $split --sample $N --no-tools --label base
  .venv/bin/python run.py --split $split --sample $N --no-tools --reference --label ref
  .venv/bin/python run.py --split $split --sample $N --full --label full
  export HARNESS_MODEL=qwen7_lora
  .venv/bin/python run.py --split $split --sample $N --no-tools --label base
  .venv/bin/python run.py --split $split --sample $N --full --label full
  .venv/bin/python run.py --split $split --sample $N --full --autocheck --label full_autocheck
done
