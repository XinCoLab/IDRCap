# IDRCap

**Image-conditioned Dynamic Routing for Image Captioning**

IDRCap keeps the full retrieved prompt and the original SmallCap value projections.
It uses the image and the current decoder query to bias self-attention at reference
positions. Only the reference projection and layer-specific query projections are trained.

## Quick start

After [setup](#setup) and [data preparation](#data-and-retrieval), run these commands
from the repository root. Each stage can also run independently.

```bash
bash prepare.sh      # Retrieve, rerank and encode train, validation and test images
bash train.sh        # Train, score every epoch on validation and save the best router
bash inference.sh    # Generate test captions with the best router and report CIDEr
```

With a trained router, you can skip training and prepare just the test split.

```bash
bash prepare.sh test
bash inference.sh checkpoints/idrcap.safetensors
```

Supply the checkpoint file yourself. This repository contains no trained weights.
The default training output is `checkpoints/best.safetensors`. IDRCap predictions
are written to `predictions/idrcap.json`. Use `bash inference.sh --baseline`
for SmallCap with the same ranked prompt, or append `--no-score` for unlabeled images.

## Setup

Run the commands below from this directory in Bash. Use Python 3.9 and a Java runtime for the
PTB tokenizer. The original SmallCap decoder and BLIP use different Transformers versions.
The two environments exchange one NumPy file per image.

```bash
git clone https://github.com/RitaRamo/smallcap.git ../smallcap
git -C ../smallcap checkout 19cc4f4e5972c70fde16c8857b14c96e5492cb30

python3.9 -m venv .venv-cap
python3.9 -m venv .venv-blip
cap=.venv-cap/bin/python
blip=.venv-blip/bin/python
for env in "$cap" "$blip"; do
  "$env" -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
  "$env" -m pip install numpy==1.23.5 Pillow==9.2.0 tqdm==4.64.0 safetensors==0.4.3 huggingface-hub==0.20.3
done
"$cap" -m pip install transformers==4.21.1 faiss-cpu==1.7.4 pycocoevalcap==1.2
"$cap" -m pip install git+https://github.com/openai/CLIP.git
"$blip" -m pip install transformers==4.37.2
```

The scripts use the environments above by default. Set `CAP_PYTHON` and `BLIP_PYTHON`
to the Python executables if using existing environments. The training configuration
uses BF16 on CUDA. Use the PyTorch CPU wheels for small CPU checks.
The portable retrieval command uses a CPU FAISS index by default. On a GPU FAISS installation
it transfers the index to the GPU. The paper's online timings used GPU retrieval and included
feature extraction. Running caption generation on cached features measures only part of that pipeline.

## Data and retrieval

Use the [SmallCap COCO datastore](https://github.com/RitaRamo/smallcap#readme) with its matching
`coco_index` and `coco_index_captions.json` files in `datastore/`. Supply Karpathy's
`dataset_coco.json` and the COCO images under `data/`, with each image at
`data/<filepath>/<filename>` as specified in the JSON.

`bash prepare.sh` writes the retrieval lists to `data/{train,val,test}.jsonl` and
features to `features/{train,val,test}/`. To regenerate a single split, pass its name,
for example `bash prepare.sh val`. The default mode replaces the selected retrieval lists.

### Matching the paper's COCO reference inputs

Use `bash prepare.sh all --fixed` with `coco_references.npz` from the supplementary
material. It reads four ordered caption indices per image from that file and looks
up the corresponding text in `datastore/coco_index_captions.json`. The script checks
the caption list order and the split IDs. Set `REFERENCE_IDS` if the archive is not
one directory above this repository. For a trained router, use `bash prepare.sh test --fixed`.

This option reproduces the reference choices for caption quality evaluation. It skips
retrieval and reranking but still computes image-conditioned features. Online latency
measurements instead retrieve one image at a time. Batched and single-image retrieval
can give different candidates near the cutoff. Keep separate output directories when
comparing the two modes. Neither cached captioning command measures online latency.

Retrieval uses CLIP RN50x64 and the top 100 candidates. Training includes the train and restval
splits. The search drops matches to the current image's normalized reference captions before
taking the top 100. BLIP ranks the candidates by the difference between its match and
nonmatch logits. Each training caption is a separate target sharing the image and prompt.

To keep existing retrieval lists, run `bash prepare.sh all --from-jsonl` or
`bash prepare.sh test --from-jsonl`. Use one JSON object per image with
a unique numeric ID and an image path relative to the JSONL file. Provide either `candidates`
for BLIP reranking or four ordered `references` to keep a fixed prompt. Include `captions`
only for training. For example, a single inference record can look like this.

```json
{"image_id": 1, "image": "street.jpg", "references": ["a person holding an umbrella", "a wet sidewalk", "people walking outside", "a street lined with trees"]}
```

Use a separate output directory for each split or perturbation condition. If preparation is
interrupted, rerun the command on the same manifest. Incomplete directories are rejected.

## Training and evaluation

The main run uses seed 20260927, batch size 128, AdamW at 5e-5, and seven epochs.
The learning rate follows a ten-epoch cosine schedule with 5% warmup. Each checkpoint
contains only router parameters. `train.sh` evaluates the checkpoints produced by the
current run on the complete validation split. It selects the highest unrounded CIDEr,
keeping the earliest epoch on an exact tie. See `checkpoints/selection.json` for the scores.
Use a separate checkpoint directory for each independent run. If training or validation
is interrupted, the default inference command refuses to use a previous best checkpoint.
Rerun training or pass an explicit completed epoch file to `inference.sh`.

```bash
CHECKPOINT_DIR=checkpoints/alternate bash train.sh --seed 20260928
bash inference.sh checkpoints/alternate/best.safetensors
```

The scripts read human references from `data/dataset_coco.json`. If present,
`data/captions_valKarpathy.json` and `data/captions_testKarpathy.json` take precedence
for their respective splits. Use COCO-format files with all images and annotations.
The scorer checks for missing, extra or duplicate image IDs and reports CIDEr multiplied by 100.
Both captioning modes use the same ranked prompt, beam width 3 and at most 25 new tokens.
For custom runs, use `run.py train --help`, `run.py caption --help` or `score.py --help`
with the SmallCap Python environment.

## Dependencies and model files

The code uses [SmallCap](https://github.com/RitaRamo/smallcap),
[SmallCap7M](https://huggingface.co/Yova/SmallCap7M),
[CLIP](https://github.com/openai/CLIP),
[CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32),
[BLIP ITM](https://huggingface.co/Salesforce/blip-itm-base-coco)
and the [GPT-2 tokenizer](https://huggingface.co/gpt2). Set `SMALLCAP_DIR`, `BASE_MODEL`,
`BLIP_MODEL`, `CLIP_MODEL` and `GPT_MODEL` to use local source and model directories.
Override the data and output paths with `DATA_DIR`, `DATASTORE_DIR`, `FEATURES_DIR`,
`CHECKPOINT_DIR` and `PREDICTIONS_DIR`. Relative paths resolve from this repository.
The model implementation is in [alignment.py](alignment.py) and [routing.py](routing.py).

## License

The original IDRCap code is available under the [MIT License](LICENSE).
Third-party code, datasets, and model weights retain their respective terms.
