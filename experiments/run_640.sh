#!/bin/bash
# Full harness on all 640 translation tasks (same set as the qiskit-to-cudaq paper), GLM-5.3 Flash and
# Nemotron Cascade 2 30B on the MaaS endpoint. One request at a time.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY
for model in glm-53-flash nemotron-cascade-2-30b; do
  export HARNESS_MODEL=${MAAS_MODEL_PREFIX}$model
  for split in teste_tamanho teste_estrutura teste_estilo; do
    .venv/bin/python run.py --split $split --limit 1000 --full --label full640
  done
done
