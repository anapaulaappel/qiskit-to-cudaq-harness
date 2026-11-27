#!/bin/bash
# Leave-one-out ablation with the API reference on: 20 tasks drawn per split (60 in total), 7 configurations.
# One request at a time (concurrent requests break the reproducibility of greedy decoding).
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY
export HARNESS_MODEL=${HARNESS_MODEL:-${MAAS_MODEL_PREFIX}nemotron-cascade-2-30b}
N=${N:-20}
for split in teste_tamanho teste_estrutura teste_estilo; do
  .venv/bin/python run.py --split $split --sample $N --no-tools --label base
  .venv/bin/python run.py --split $split --sample $N --no-tools --reference --label ref
  .venv/bin/python run.py --split $split --sample $N --reference --label ref_exec
  .venv/bin/python run.py --split $split --sample $N --full --label full
  .venv/bin/python run.py --split $split --sample $N --full --no-verify --label full_noverify
  .venv/bin/python run.py --split $split --sample $N --full --no-stopping --label full_nostop
  .venv/bin/python run.py --split $split --sample $N --full --no-clean --label full_noclean
done
