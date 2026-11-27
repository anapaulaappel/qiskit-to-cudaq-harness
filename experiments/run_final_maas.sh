#!/bin/bash
# Chained on the MaaS endpoint, one request at a time: (1) real cascade on the 60 tasks, after the weak-verifier
# run; (2) real cascade on all 640, after the Qwen 7B LoRA run on 640; (3) Llama 4 Scout (17B active) on the 60.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY
while pgrep -f "experiments/run_weak_verifier.sh" >/dev/null; do sleep 60; done
export HARNESS_MODEL=${MAAS_MODEL_PREFIX}nemotron-cascade-2-30b
.venv/bin/python experiments/real_cascade.py --first qwen7_lora-base
while pgrep -f "experiments/run_qwen7_640.sh" >/dev/null; do sleep 60; done
.venv/bin/python experiments/real_cascade.py --first qwen7_lora-base640 --suffix 640
export HARNESS_MODEL=${MAAS_MODEL_PREFIX}llama-4-scout-17b-16e-w4a16
for split in teste_tamanho teste_estrutura teste_estilo; do
  .venv/bin/python run.py --split $split --sample 20 --no-tools --reference --label ref
  .venv/bin/python run.py --split $split --sample 20 --full --label full
done
