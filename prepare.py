"""Encode an image and its retrieved captions for IDRCap."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoTokenizer, BlipForImageTextRetrieval, BlipProcessor,
    CLIPImageProcessor, CLIPVisionModel,
)

from alignment import normalize_with_positions, token_alignment

TEMPLATE = "Similar images show\n\n||\n\nThis image shows "


@torch.inference_mode()
def encode_references(row, image, model, processor, gpt):
    """Accept ranked references, or use the BLIP matching head to rank candidates."""
    if ("references" in row) == ("candidates" in row):
        raise ValueError("Provide either references or candidates for each image")
    for key in ("references", "candidates", "captions"):
        texts = row.get(key, [])
        if not isinstance(texts, list) or not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError(f"Expected a list of nonempty strings for {key}")
    references = row.get("references")
    device = model.device
    pixels = processor.image_processor(images=image, return_tensors="pt").pixel_values

    def encode_text(captions):
        normalized = [normalize_with_positions(text)[0] for text in captions]
        tokens = processor.tokenizer(
            normalized, truncation=True, padding="max_length", max_length=35,
            return_offsets_mapping=True, return_tensors="pt",
        )
        context = vision.expand(len(captions), -1, -1)
        hidden = model.text_encoder(
            input_ids=tokens.input_ids.to(device),
            attention_mask=tokens.attention_mask.to(device),
            encoder_hidden_states=context,
            encoder_attention_mask=torch.ones(context.shape[:2], dtype=torch.long, device=device),
            return_dict=True,
        ).last_hidden_state
        return hidden, tokens.offset_mapping.numpy()

    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        vision = model.vision_model(pixel_values=pixels.to(device)).last_hidden_state
        if references is None:
            candidates = row["candidates"]
            if len(candidates) < 4:
                raise ValueError("At least four candidates are required")
            states, _ = encode_text(candidates)
            logits = model.itm_head(states[:, 0]).float().cpu().numpy()
            order = np.argsort(logits[:, 0] - logits[:, 1], kind="stable")
            references = [candidates[i] for i in order[:4]]
        if not references or len(references) != 4:
            raise ValueError("Expected four ranked references")
        hidden, offsets = encode_text(references)
        prompt = TEMPLATE.replace("||", "\n\n".join(references) + ".")
        tokens = gpt(prompt, add_special_tokens=False, return_offsets_mapping=True)
        weights, mask = token_alignment(
            references, tokens.offset_mapping, offsets, TEMPLATE, len(tokens.input_ids)
        )
        if not mask.any():
            raise ValueError("No aligned reference tokens")
        aligned = torch.as_tensor(weights, device=device, dtype=hidden.dtype) @ hidden.flatten(0, 1)
    return tokens.input_ids, aligned.half().cpu().numpy(), mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blip", default="Salesforce/blip-itm-base-coco")
    parser.add_argument("--clip", default="openai/clip-vit-base-patch32")
    parser.add_argument("--gpt", default="gpt2")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Only a complete split can be used for training or inference.
    pending = args.output / ".incomplete"
    pending.touch()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpt = AutoTokenizer.from_pretrained(args.gpt, use_fast=True)
    processor = BlipProcessor.from_pretrained(args.blip)
    processor.tokenizer = AutoTokenizer.from_pretrained(args.blip, use_fast=True)
    blip = BlipForImageTextRetrieval.from_pretrained(args.blip).to(device).eval()
    images = CLIPImageProcessor.from_pretrained(args.clip)
    clip = CLIPVisionModel.from_pretrained(args.clip).to(device).eval()
    with args.manifest.open(encoding="utf8") as source:
        total = sum(bool(line.strip()) for line in source)
        source.seek(0)
        seen = set()
        for line in tqdm((s for s in source if s.strip()), total=total, desc="Encoding", unit="image"):
            row = json.loads(line)
            image_id = int(row["image_id"])
            if image_id in seen:
                raise ValueError(f"Duplicate image ID {image_id}")
            seen.add(image_id)
            with Image.open(args.manifest.parent / row["image"]) as raw:
                image = raw.convert("RGB")
            prefix, features, mask = encode_references(row, image, blip, processor, gpt)
            with torch.inference_mode():
                pixels = images(images=image, return_tensors="pt").pixel_values.to(device)
                visual = clip(pixel_values=pixels).last_hidden_state[0].cpu().numpy()
            output = args.output / f"{image_id}.npz"
            temp = output.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez(stream, prefix=prefix, visual=visual, reference_features=features,
                         reference_mask=mask, captions=np.asarray(row.get("captions", []), dtype=str))
            temp.replace(output)
    if not seen or {f.name for f in args.output.glob("*.npz")} != {f"{i}.npz" for i in seen}:
        raise ValueError("Empty manifest or stale image files. Use a separate folder per split.")
    pending.unlink()


if __name__ == "__main__":
    main()
