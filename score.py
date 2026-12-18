"""Score a complete COCO-format split, using the same references for every run."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from tqdm import tqdm


def predictions(path, image_ids):
    items = json.loads(path.read_text(encoding="utf8"))
    rows = {r["image_id"]: [r] for r in items}
    if len(items) != len(rows) or rows.keys() != image_ids:
        raise ValueError(f"{path}: expected exactly one prediction per reference image")
    return rows


def references(annotations, split=None):
    data = json.loads(annotations.read_text(encoding="utf8"))
    refs = defaultdict(list)
    if "annotations" in data:
        ids = {image["id"] for image in data["images"]}
        for row in data["annotations"]:
            refs[row["image_id"]].append(row)
    else:
        if not split:
            raise ValueError("Specify --split val or --split test for dataset_coco.json")
        images = [image for image in data["images"] if image["split"] == split]
        ids = {image["cocoid"] for image in images}
        for image in images:
            for sentence in image["sentences"]:
                refs[image["cocoid"]].append({"caption": sentence["raw"]})
    if not refs or refs.keys() != ids:
        raise ValueError("Reference captions and image list do not cover the same split")
    # The PTB tokenizer can resolve abbreviations using the next line.
    return PTBTokenizer().tokenize(dict(sorted(refs.items())))


def cider(refs, path):
    rows = predictions(path, refs.keys())
    texts = PTBTokenizer().tokenize(dict(sorted(rows.items())))
    score, _ = Cider().compute_score(refs, texts)
    if not math.isfinite(score):
        raise ValueError(f"Invalid CIDEr for {path}")
    return float(score * 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="COCO captions JSON for this split")
    parser.add_argument("--split", choices=["val", "test"], help="Split for Karpathy dataset_coco.json")
    parser.add_argument("predictions", type=Path, nargs="+")
    args = parser.parse_args()
    refs = references(args.annotations, args.split)
    scores = [(path, cider(refs, path)) for path in tqdm(args.predictions, desc="Scoring", unit="file")]
    print("CIDEr   Predictions")
    for path, score in scores:
        print(f"{score:6.2f}  {path}")


if __name__ == "__main__":
    main()
