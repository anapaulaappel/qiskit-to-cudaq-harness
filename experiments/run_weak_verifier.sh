#!/bin/bash
# W4: full harness with a weak verifier in the loop (only compiles/runs, never compares states); exact final
# score. Nemotron Cascade 2 30B-A3B, same 60 tasks.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY
export HARNESS_MODEL=${MAAS_MODEL_PREFIX}nemotron-cascade-2-30b
for split in teste_tamanho teste_estrutura teste_estilo; do
  .venv/bin/python run.py --split $split --sample 20 --full --verify compile --label full_compile
done
