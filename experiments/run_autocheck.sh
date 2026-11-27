#!/bin/bash
# Automatic final-answer check on Nemotron 4B (base and LoRA), cluster vLLM through the tunnel on port 18000.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=http://localhost:18000/v1 HARNESS_KEY_VAR= HARNESS_MAX_TOKENS=1024 HARNESS_TOOLS_IN_PROMPT=1
export HARNESS_EXTRA_JSON='{"chat_template_kwargs": {"enable_thinking": false}}'
N=${N:-20}
for model in nemotron qiskit2cudaq; do
  export HARNESS_MODEL=$model
  for split in teste_tamanho teste_estrutura teste_estilo; do
    if [ "$model" = nemotron ]; then
      .venv/bin/python run.py --split $split --sample $N --no-tools --reference --autocheck --label ref_autocheck
    else
      .venv/bin/python run.py --split $split --sample $N --no-tools --autocheck --label base_autocheck
    fi
    .venv/bin/python run.py --split $split --sample $N --full --autocheck --label full_autocheck
  done
done
