#!/bin/bash
# Shortcut check on QED-C: full harness with an executor that has no Qiskit (CUDA-Q only).
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY HARNESS_EXECUTOR_NO_QISKIT=1
for model in glm-53-flash nemotron-cascade-2-30b; do
  HARNESS_MODEL=${MAAS_MODEL_PREFIX}$model .venv/bin/python run.py --split teste_qedc --limit 100 --full --label full_noqiskit
done
