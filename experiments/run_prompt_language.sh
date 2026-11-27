#!/bin/bash
# Prompt-language experiment: full harness on the same 60 tasks with every model-facing text in English
# (HARNESS_PROMPT_LANG=en), then a Portuguese control run with the same code, model and tasks.
# Nemotron Cascade 2 30B-A3B on the MaaS endpoint, one request at a time.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY
export HARNESS_MODEL=${MAAS_MODEL_PREFIX}nemotron-cascade-2-30b
for lang in en pt; do
  for split in teste_tamanho teste_estrutura teste_estilo; do
    HARNESS_PROMPT_LANG=$lang .venv/bin/python run.py --split $split --sample 20 --full --label full_$lang
  done
done
