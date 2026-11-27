#!/bin/bash
# Prompt-language experiment on the small dense model: Nemotron 3 Nano 4B on the cluster vLLM (tunnel on port 18000),
# same settings as run_2x2.sh, with every model-facing text in English. Single attempts: the base model with the API
# reference and the LoRA adapter (fine-tuned on the Portuguese prompts) without it. Same 60 tasks.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=http://localhost:18000/v1 HARNESS_KEY_VAR= HARNESS_MAX_TOKENS=1024 HARNESS_TOOLS_IN_PROMPT=1
export HARNESS_EXTRA_JSON='{"chat_template_kwargs": {"enable_thinking": false}}' HARNESS_PROMPT_LANG=en
for split in teste_tamanho teste_estrutura teste_estilo; do
  HARNESS_MODEL=nemotron .venv/bin/python -u run.py --split $split --sample 20 --no-tools --reference --label ref_en
  HARNESS_MODEL=qiskit2cudaq .venv/bin/python -u run.py --split $split --sample 20 --no-tools --label base_en
done
