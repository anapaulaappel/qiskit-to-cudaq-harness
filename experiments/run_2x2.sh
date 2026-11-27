#!/bin/bash
# 2x2: Nemotron 3 Nano 4B on the cluster's vLLM (local tunnel on port 18000), base or LoRA.
# Usage: ADAPTER=nemotron experiments/run_2x2.sh      (base model)
#        ADAPTER=qiskit2cudaq experiments/run_2x2.sh  (the previous paper's LoRA, loaded in vLLM)
# The cluster's vLLM has no native tool calls: tools are described in the prompt (HARNESS_TOOLS_IN_PROMPT).
# 8192-token context: output limited to 1024 and reasoning off, as in the previous paper.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=http://localhost:18000/v1 HARNESS_KEY_VAR= HARNESS_MODEL=${ADAPTER:-nemotron}
export HARNESS_MAX_TOKENS=1024 HARNESS_TOOLS_IN_PROMPT=1
export HARNESS_EXTRA_JSON='{"chat_template_kwargs": {"enable_thinking": false}}'
N=${N:-20}
for split in teste_tamanho teste_estrutura teste_estilo; do
  .venv/bin/python run.py --split $split --sample $N --no-tools --label base
  .venv/bin/python run.py --split $split --sample $N --no-tools --reference --label ref
  .venv/bin/python run.py --split $split --sample $N --full --label full
done
