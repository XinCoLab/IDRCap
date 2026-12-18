#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

data=${DATA_DIR:-data}
features=${FEATURES_DIR:-features}
refs="$data/captions_valKarpathy.json"
if [[ ! -f $refs ]]; then refs="$data/dataset_coco.json"; fi
exec "${CAP_PYTHON:-.venv-cap/bin/python}" run.py train "$features/train" "${CHECKPOINT_DIR:-checkpoints}" \
  --validation "$features/val" "$refs" --smallcap "${SMALLCAP_DIR:-../smallcap}" \
  --base "${BASE_MODEL:-Yova/SmallCap7M}" --gpt "${GPT_MODEL:-gpt2}" "$@"
