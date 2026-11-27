#!/bin/bash
# Pilot ablation of stages 2-4: 2 tasks per split, 5 cumulative configurations, Qwen3 27B on the MaaS endpoint
# (that model was later withdrawn from the endpoint).
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY
export HARNESS_MODEL=${HARNESS_MODEL:-${MAAS_MODEL_PREFIX}qwen38-27b}
for split in teste_tamanho teste_estrutura teste_estilo; do
  .venv/bin/python run.py --split $split --limit 2 --no-tools --label base
  .venv/bin/python run.py --split $split --limit 2 --label exec
  .venv/bin/python run.py --split $split --limit 2 --stopping --clean --label stop_clean
  .venv/bin/python run.py --split $split --limit 2 --stopping --clean --verify fidelity --label verify
  .venv/bin/python run.py --split $split --limit 2 --full --label full
done
