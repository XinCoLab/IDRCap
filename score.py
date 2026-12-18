"""Score a complete COCO-format split, using the same references for every run."""
import argparse
from collections import defaultdict
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="COCO captions JSON for this split")
    parser.add_argument("predictions", type=Path, nargs="+")
    args = parser.parse_args()
    data = json.loads(args.annotations.read_text(encoding="utf8"))
    refs = defaultdict(list)
    for row in data["annotations"]:
        refs[row["image_id"]].append(row)
    if not refs or refs.keys() != {image["id"] for image in data["images"]}:
        parser.error("Reference captions and image list do not cover the same split")
    tokenizer = PTBTokenizer()
    # The PTB tokenizer can resolve abbreviations using the next line.
    refs = tokenizer.tokenize(dict(sorted(refs.items())))
    scores = []
    for path in tqdm(args.predictions, desc="Scoring", unit="file"):
        texts = tokenizer.tokenize(dict(sorted(predictions(path, refs.keys()).items())))
        score, _ = Cider().compute_score(refs, texts)
        scores.append((path, score * 100))
    print("CIDEr   Predictions")
    for path, score in scores:
        print(f"{score:6.2f}  {path}")


if __name__ == "__main__":
    main()
