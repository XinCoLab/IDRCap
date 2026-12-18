"""Retrieve COCO candidates for a Karpathy split using SmallCap's datastore."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

import faiss
from PIL import Image
from tqdm import tqdm


def normalize(text):
    return re.sub("[^a-z0-9]", "", text.lower())


def retrieve(query, index, memory, normalized, counts, exclude):
    # Fetch enough extra neighbors to remove every copy of an image's own captions.
    k = min(len(memory), 100 + sum(counts[t] for t in exclude))
    faiss.normalize_L2(query)
    _, neighbors = index.search(query, k)
    candidates = [memory[i] for i in neighbors[0] if i >= 0 and normalized[i] not in exclude]
    if len(candidates) < 100:
        raise ValueError("Fewer than 100 usable retrieval candidates")
    return candidates[:100]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="Karpathy dataset_coco.json")
    parser.add_argument("images", type=Path, help="Parent of the image directories in filepath")
    parser.add_argument("datastore", type=Path, help="Directory with coco_index and coco_index_captions.json")
    parser.add_argument("split", choices=["train", "val", "test"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import clip
    import torch
    training = args.split == "train"
    splits = {"train", "restval"} if training else {args.split}
    rows = json.loads(args.annotations.read_text(encoding="utf8"))["images"]
    rows = sorted((r for r in rows if r["split"] in splits), key=lambda r: r["cocoid"])
    if not rows:
        parser.error("No images for this split")
    memory = json.loads((args.datastore / "coco_index_captions.json").read_text(encoding="utf8"))
    index = faiss.read_index(str(args.datastore / "coco_index"))
    if index.ntotal != len(memory):
        raise ValueError("The index and caption list have different sizes")
    normalized = [normalize(t) for t in memory]
    counts = Counter(normalized)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and faiss.get_num_gpus():
        resources = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(resources, 0, index)
    model, transform = clip.load("RN50x64", device=device, jit=False)
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".jsonl.tmp")
    with torch.inference_mode(), tmp.open("w", encoding="utf8") as output:
        for row in tqdm(rows, desc="Retrieving", unit="image"):
            path = args.images / row.get("filepath", "") / row["filename"]
            with Image.open(path) as image:
                pixels = transform(image.convert("RGB"))[None].to(device)
            query = model.encode_image(pixels).float().cpu().numpy()
            item = {"image_id": row["cocoid"], "image": os.path.relpath(path, args.output.parent)}
            exclude = set()
            if training:
                item["captions"] = [" ".join(s["tokens"]) for s in row["sentences"]]
                exclude = {normalize(c) for c in item["captions"]}
                exclude.update(normalize(s.get("raw", "")) for s in row["sentences"])
            item["candidates"] = retrieve(query, index, memory, normalized, counts, exclude)
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
