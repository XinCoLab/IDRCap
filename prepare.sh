#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

usage() { echo "Usage: bash prepare.sh [all|train|val|test] [--from-jsonl|--fixed]"; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
splits=(train val test)
case ${1:-all} in
  all) ;;
  train|val|test) splits=("$1") ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 2 )); then usage >&2; exit 2; fi
options=()
case ${2:-} in
  --fixed) options=(--fixed "${REFERENCE_IDS:-../coco_references.npz}") ;;
  --from-jsonl|"") ;;
  *) usage >&2; exit 2 ;;
esac

data=${DATA_DIR:-data}
store=${DATASTORE_DIR:-datastore}
for split in "${splits[@]}"; do
  manifest="$data/$split.jsonl"
  output="${FEATURES_DIR:-features}/$split"
  if [[ ${2:-} != --from-jsonl ]]; then
    mkdir -p "$output"
    touch "$output/.incomplete"
    "${CAP_PYTHON:-.venv-cap/bin/python}" retrieve.py "$data/dataset_coco.json" "$data" "$store" "$split" "$manifest" "${options[@]}"
  fi
  [[ -s $manifest ]] || { echo "Missing or empty manifest: $manifest" >&2; exit 1; }
  "${BLIP_PYTHON:-.venv-blip/bin/python}" prepare.py "$manifest" "$output" \
    --blip "${BLIP_MODEL:-Salesforce/blip-itm-base-coco}" \
    --clip "${CLIP_MODEL:-openai/clip-vit-base-patch32}" --gpt "${GPT_MODEL:-gpt2}"
done
