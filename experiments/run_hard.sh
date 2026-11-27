#!/bin/bash
# Hard tasks of the previous paper (48 parametric functions; 27 real QED-C kernels), all tasks, on the two
# larger MaaS models. In the previous paper every model scored 0% on QED-C.
cd "$(dirname "$0")/.."
export HARNESS_BASE_URL=${MAAS_BASE_URL:?set MAAS_BASE_URL (see README)} HARNESS_KEY_VAR=MAAS_API_KEY
for model in glm-53-flash nemotron-cascade-2-30b; do
  export HARNESS_MODEL=${MAAS_MODEL_PREFIX}$model
  for split in teste_converter_hard teste_qedc; do
    .venv/bin/python run.py --split $split --limit 100 --no-tools --label base
    .venv/bin/python run.py --split $split --limit 100 --no-tools --reference --label ref
    .venv/bin/python run.py --split $split --limit 100 --full --label full
  done
done
