#!/bin/bash
# Runs requested in the draft review: Nemotron Cascade 2 30B, the same 60 ablation tasks (20 per split, fixed
# seed), 8192 output tokens. Waits for the 640 run to finish, so there are never two concurrent requests.
cd "$(dirname "$0")/.."
while pgrep -f "experiments/run_640.sh" >/dev/null; do sleep 60; done
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY
export HARNESS_MODEL=${MAAS_MODEL_PREFIX}nemotron-cascade-2-30b
N=${N:-20}
for split in teste_tamanho teste_estrutura teste_estilo; do
  # repeat of the full harness
  .venv/bin/python run.py --split $split --sample $N --full --label full_repeat
  # full harness without the API reference (tools + verification + stopping + cleaning)
  .venv/bin/python run.py --split $split --sample $N --verify fidelity --stopping --clean --label full_noref
  # full harness + automatic final-answer check
  .venv/bin/python run.py --split $split --sample $N --full --autocheck --label full_autocheck
done
