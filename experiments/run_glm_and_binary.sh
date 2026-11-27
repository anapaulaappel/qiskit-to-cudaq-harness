#!/bin/bash
# Second MaaS model (GLM-5.3 Flash), main ablation configurations; and Nemotron Cascade 2 30B with binary
# verification feedback (to compare with the fidelity run).
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY
N=${N:-20}
export HARNESS_MODEL=${MAAS_MODEL_PREFIX}glm-53-flash
for split in teste_tamanho teste_estrutura teste_estilo; do
  .venv/bin/python run.py --split $split --sample $N --no-tools --label base
  .venv/bin/python run.py --split $split --sample $N --no-tools --reference --label ref
  .venv/bin/python run.py --split $split --sample $N --reference --label ref_exec
  .venv/bin/python run.py --split $split --sample $N --full --label full
  .venv/bin/python run.py --split $split --sample $N --full --no-verify --label full_noverify
done
export HARNESS_MODEL=${MAAS_MODEL_PREFIX}nemotron-cascade-2-30b
for split in teste_tamanho teste_estrutura teste_estilo; do
  .venv/bin/python run.py --split $split --sample $N --full --verify binary --label full_binary
done
