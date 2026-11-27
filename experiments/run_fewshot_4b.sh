#!/bin/bash
# Nemotron 3 Nano 4B base with the 4 examples of the previous paper's 4-shot prompt (same ids) instead of the
# API reference: single attempt and full harness. Same 60 tasks. Cluster vLLM through the tunnel on port 18000.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=http://localhost:18000/v1 HARNESS_KEY_VAR= HARNESS_MODEL=nemotron
export HARNESS_MAX_TOKENS=1024 HARNESS_TOOLS_IN_PROMPT=1
export HARNESS_EXTRA_JSON='{"chat_template_kwargs": {"enable_thinking": false}}'
N=${N:-20}
for split in teste_tamanho teste_estrutura teste_estilo; do
  .venv/bin/python run.py --split $split --sample $N --no-tools --examples 4 --label fewshot
  .venv/bin/python run.py --split $split --sample $N --verify fidelity --stopping --clean --examples 4 --label fewshot_full
done
