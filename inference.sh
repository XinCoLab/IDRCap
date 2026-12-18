#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

usage() { echo "Usage: bash inference.sh [WEIGHTS|--baseline] [--no-score]"; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
cap=${CAP_PYTHON:-.venv-cap/bin/python}
data=${DATA_DIR:-data}
output=${PREDICTIONS_DIR:-predictions}
refs="$data/captions_testKarpathy.json"
if [[ ! -f $refs ]]; then refs="$data/dataset_coco.json"; fi

weights="${CHECKPOINT_DIR:-checkpoints}/best.safetensors"
case ${1:-} in
  --baseline) mode=(--baseline); output="$output/smallcap.json"; shift ;;
  *)
    if (( $# )) && [[ $1 != --no-score ]]; then weights=$1; shift; fi
    mode=(--weights "$weights"); output="$output/idrcap.json" ;;
esac
if (( $# > 1 )) || [[ -n ${1:-} && $1 != --no-score ]]; then usage >&2; exit 2; fi
if [[ ${1:-} != --no-score && ! -s $refs ]]; then
  echo "Missing test annotations. Supply COCO references or use --no-score." >&2
  exit 1
fi
"$cap" run.py caption "${FEATURES_DIR:-features}/test" "$output" "${mode[@]}" \
  --smallcap "${SMALLCAP_DIR:-../smallcap}" --base "${BASE_MODEL:-Yova/SmallCap7M}" --gpt "${GPT_MODEL:-gpt2}"
echo "Captions saved to $output"
if [[ ${1:-} != --no-score ]]; then
  "$cap" score.py "$refs" "$output" --split test
fi
