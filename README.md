# IDRCap

**Image-conditioned Dynamic Routing for Image Captioning**

IDRCap keeps the full retrieved prompt and the original SmallCap value projections.
It uses the image and the current decoder query to bias self-attention at reference
positions. Only the reference projection and layer-specific query projections are trained.

- [alignment.py](alignment.py) maps BLIP wordpieces to GPT-2 tokens by character overlap.
- [routing.py](routing.py) adds a bounded bias to self-attention before the softmax.
- [retrieve.py](retrieve.py), [prepare.py](prepare.py), [run.py](run.py) and [score.py](score.py)
  cover COCO retrieval, feature preparation, training, captioning and CIDEr scoring.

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

The training configuration uses BF16 on CUDA. Use the PyTorch CPU wheels for small CPU checks.
The portable retrieval command uses a CPU FAISS index by default. On a GPU FAISS installation
it transfers the index to the GPU. The paper's online timings used GPU retrieval and included
feature extraction. Running caption generation on cached features measures only part of that pipeline.

## Data and retrieval

Use the [SmallCap COCO datastore](https://github.com/RitaRamo/smallcap#readme) with its matching
`coco_index` and `coco_index_captions.json` files in `datastore/`. Supply Karpathy's
`dataset_coco.json` and the COCO images under `data/`, with each image at
`data/<filepath>/<filename>` as specified in the JSON.

```bash
for split in train val test; do
  "$cap" retrieve.py data/dataset_coco.json data datastore "$split" "data/$split.jsonl"
  "$blip" prepare.py "data/$split.jsonl" "features/$split"
done
```

Retrieval uses CLIP RN50x64 and the top 100 candidates. Training includes the train and restval
splits. The search drops matches to the current image's normalized reference captions before
taking the top 100. BLIP ranks the candidates by the difference between its match and
nonmatch logits. Each training caption is a separate target sharing the image and prompt.

If you already have retrieval results, skip `retrieve.py`. Use one JSON object per image with
a unique numeric ID and an image path relative to the JSONL file. Provide either `candidates`
for BLIP reranking or four ordered `references` to keep a fixed prompt. Include `captions`
only for training. For example, a single inference record can look like this.

```json
{"image_id": 1, "image": "street.jpg", "references": ["a person holding an umbrella", "a wet sidewalk", "people walking outside", "a street lined with trees"]}
```

Use a separate output directory for each split or perturbation condition. If preparation is
interrupted, rerun the command on the same manifest. Incomplete directories are rejected.

## Training and evaluation

```bash
"$cap" run.py train features/train checkpoints
for weights in checkpoints/epoch-*.safetensors; do
  name=$(basename "$weights" .safetensors)
  "$cap" run.py caption features/val "predictions/val-$name.json" --weights "$weights"
done
"$cap" score.py data/captions_valKarpathy.json predictions/val-*.json
```

The main run uses seed 20260927, batch size 128, AdamW at 5e-5, and seven epochs.
The learning rate follows a ten-epoch cosine schedule with 5% warmup. Each checkpoint
contains only router parameters. Select the checkpoint with the highest CIDEr on the
complete validation split. The original main run selected epoch 7. Use the selected
checkpoint from your run for testing.

```bash
"$cap" run.py caption features/test predictions/idrcap.json --weights checkpoints/epoch-7.safetensors
"$cap" run.py caption features/test predictions/smallcap.json --baseline
"$cap" score.py data/captions_testKarpathy.json predictions/smallcap.json predictions/idrcap.json
```

Use COCO-format captions JSON files with all images and annotations for each evaluation split.
The scorer checks for missing, extra or duplicate image IDs and reports CIDEr multiplied by 100.
Both captioning modes use the same ranked prompt, beam width 3 and at most 25 new tokens.

## Dependencies and model files

The code uses [SmallCap](https://github.com/RitaRamo/smallcap),
[SmallCap7M](https://huggingface.co/Yova/SmallCap7M),
[CLIP](https://github.com/openai/CLIP),
[CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32),
[BLIP ITM](https://huggingface.co/Salesforce/blip-itm-base-coco)
and the [GPT-2 tokenizer](https://huggingface.co/gpt2).
For local model directories, use `--base` and `--gpt` in `run.py` and `--blip`, `--clip`
and `--gpt` in `prepare.py`. Use the same tokenizer in both environments.
Dataset files, model weights and the retrieval index are distributed separately by their
respective providers. This repository contains the implementation and no trained checkpoints.
