"""Train the IDRCap projections or generate COCO-format caption predictions."""
import argparse
import json
import math
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

from routing import ReferenceRouter


def image_files(folder):
    if (folder / ".incomplete").exists():
        raise ValueError(f"Interrupted preparation in {folder}. Run prepare.py again.")
    paths = sorted(folder.glob("*.npz"), key=lambda path: int(path.stem))
    if not paths:
        raise ValueError(f"No image features in {folder}. Run prepare.py first.")
    return paths


def load_model(args):
    sys.path.insert(0, str(args.smallcap.resolve()))
    from src.gpt2 import ThisGPT2Config, ThisGPT2LMHeadModel
    from src.vision_encoder_decoder import SmallCap, SmallCapConfig

    AutoConfig.register("this_gpt2", ThisGPT2Config)
    AutoModelForCausalLM.register(ThisGPT2Config, ThisGPT2LMHeadModel)
    AutoConfig.register("smallcap", SmallCapConfig)
    AutoModel.register(SmallCapConfig, SmallCap)
    tokenizer = AutoTokenizer.from_pretrained(args.gpt)
    tokenizer.pad_token, tokenizer.eos_token = "!", "."
    model = AutoModel.from_pretrained(args.base).requires_grad_(False).eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return model, tokenizer


def read_image(path):
    with np.load(path) as data:
        return (torch.from_numpy(data["visual"]).float(),
                torch.from_numpy(data["reference_features"]).float(),
                torch.from_numpy(data["reference_mask"]).bool(),
                data["prefix"].tolist())


def training_batch(pairs, tokenizer, device):
    visual, features, masks, ids, labels, lengths = [], [], [], [], [], []
    for path, target in pairs:
        image, context, mask, prefix = read_image(path)
        visual.append(image)
        features.append(context)
        masks.append(mask)
        lengths.append(len(prefix))
        ids.append(torch.tensor(prefix + target))
        # SmallCap uses unshifted CE. The last prompt position predicts the first word.
        labels.append(torch.tensor([-100] * (len(prefix) - 1) + target + [tokenizer.eos_token_id]))
    attention = pad_sequence([torch.ones_like(x) for x in ids], batch_first=True)
    batch = (torch.stack(visual), pad_sequence(features, batch_first=True),
             pad_sequence(masks, batch_first=True), torch.tensor(lengths),
             pad_sequence(ids, batch_first=True, padding_value=tokenizer.pad_token_id),
             attention, pad_sequence(labels, batch_first=True, padding_value=-100))
    return (x.to(device) for x in batch)


def train(args, paths, model, tokenizer, router):
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = []
    for path in tqdm(paths, desc="Indexing", unit="image"):
        with np.load(path) as data:
            captions = data["captions"].tolist()
        if not captions or not all(c.strip() for c in captions):
            raise ValueError(f"Missing training caption in {path}")
        for caption in captions:
            target = tokenizer.encode(caption, add_special_tokens=False)[:25]
            pairs.append((path, target))
    model.train()
    model.encoder.eval()
    optimizer = torch.optim.AdamW(router.parameters(), lr=5e-5, weight_decay=0.01)
    steps = math.ceil(len(pairs) / args.batch_size)
    horizon = 10 * steps
    rng = np.random.default_rng(args.seed)
    step = 0
    with tqdm(total=steps * args.epochs, desc="Training", unit="update") as progress:
        for epoch in range(1, args.epochs + 1):
            order = rng.permutation(len(pairs))
            for start in range(0, len(order), args.batch_size):
                step += 1
                indices = order[start:start + args.batch_size]
                batch = training_batch([pairs[i] for i in indices], tokenizer, model.device)
                visual, features, mask, lengths, ids, attention, labels = batch
                warmup = min(step / max(1, round(0.05 * horizon)), 1)
                scale = warmup * (0.1 + 0.45 * (1 + math.cos(math.pi * step / horizon)))
                optimizer.param_groups[0]["lr"] = 5e-5 * scale
                torch.manual_seed(args.seed + step)
                optimizer.zero_grad(set_to_none=True)
                amp = (torch.autocast("cuda", dtype=torch.bfloat16)
                       if model.device.type == "cuda" else nullcontext())
                with amp:
                    router.set_context(features, mask, lengths, attention.sum(1))
                    loss = model(encoder_outputs=BaseModelOutput(last_hidden_state=visual),
                                 decoder_input_ids=ids, decoder_attention_mask=attention,
                                 labels=labels, use_cache=False).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                progress.set_postfix(epoch=epoch, loss=f"{loss.item():.4f}", refresh=False)
                progress.update()
            output = args.output / f"epoch-{epoch}.safetensors"
            temp = output.with_suffix(".tmp")
            save_file(router.state_dict(), str(temp))
            temp.replace(output)


@torch.inference_mode()
def generate(path, model, tokenizer, router):
    visual, features, mask, prefix = read_image(path)
    device = model.device
    if router is not None:
        router.set_context(features[None].to(device), mask[None].to(device),
                           torch.tensor([len(prefix)], device=device))
    tokens = model.generate(
        encoder_outputs=BaseModelOutput(last_hidden_state=visual[None].to(device)),
        decoder_input_ids=torch.tensor([prefix], device=device),
        eos_token_id=tokenizer.eos_token_id, max_new_tokens=25, num_beams=3,
        length_penalty=0.0, early_stopping=True, no_repeat_ngram_size=0,
    )
    return tokens[0, len(prefix):].tolist()


def caption(paths, output, model, tokenizer, router, weights):
    if router is not None:
        router.load_state_dict(load_file(str(weights)))
        router.eval()
    results = []
    for path in tqdm(paths, desc="Captioning", unit="image"):
        tokens = generate(path, model, tokenizer, router)
        text = tokenizer.decode(tokens).replace(tokenizer.pad_token, "").strip()
        text = text.removeprefix(tokenizer.bos_token).removesuffix(tokenizer.eos_token).strip()
        results.append({"image_id": int(path.stem), "caption": text})
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    temp.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temp.replace(output)


def select_best(directory, epochs, paths, refs, model, tokenizer, router):
    from score import cider

    model.eval()
    scores = {}
    for epoch in range(1, epochs + 1):
        weights = directory / f"epoch-{epoch}.safetensors"
        output = directory / f"val-{epoch}.json"
        print(f"Validating {weights.name}", flush=True)
        caption(paths, output, model, tokenizer, router, weights)
        scores[weights.name] = cider(refs, output)
    # Compare full precision, retaining the first epoch on an exact tie.
    best = max(scores, key=scores.get)
    temp = directory / "best.tmp"
    shutil.copyfile(directory / best, temp)
    temp.replace(directory / "best.safetensors")
    report = {"best": best, "validation_cider": scores}
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    temp.replace(directory / "selection.json")
    print("CIDEr   Validation checkpoint")
    for name, value in scores.items():
        print(f"{value:6.2f}  {name}" + ("  <- best" if name == best else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    inference = commands.add_parser("caption")
    for sub in (training, inference):
        sub.add_argument("features", type=Path)
        sub.add_argument("output", type=Path)
        sub.add_argument("--smallcap", type=Path, default=Path("../smallcap"))
        sub.add_argument("--base", default="Yova/SmallCap7M")
        sub.add_argument("--gpt", default="gpt2")
    training.add_argument("--seed", type=int, default=20260927)
    training.add_argument("--epochs", type=int, choices=range(1, 11), default=7)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--validation", nargs=2, type=Path, metavar=("FEATURES", "ANNOTATIONS"),
                          help="Evaluate each epoch on this split and save best.safetensors")
    mode = inference.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights", type=Path)
    mode.add_argument("--baseline", action="store_true", help="SmallCap on the same ranked references")
    args = parser.parse_args()
    if args.command == "train":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        torch.manual_seed(args.seed)
    paths = image_files(args.features)
    if args.command == "train" and args.validation:
        from score import references

        folder, annotations = args.validation
        validation = image_files(folder)
        refs = references(annotations, "val")
        if {int(path.stem) for path in validation} != refs.keys() or len(validation) != len(refs):
            parser.error("Validation features and annotations must cover the same image IDs")
        if any(int(path.stem) in refs for path in paths):
            parser.error("Training and validation image IDs overlap")
    if args.command == "caption" and args.weights:
        if args.weights.name == "best.safetensors" and (args.weights.parent / ".selecting").exists():
            parser.error("Training or validation is incomplete. Specify a completed checkpoint explicitly.")
        if not args.weights.is_file():
            parser.error(f"Missing router weights: {args.weights}")
    model, tokenizer = load_model(args)
    router = None
    if args.command == "train" or args.weights:
        dim = read_image(paths[0])[1].shape[-1]
        router = ReferenceRouter(model.decoder.config.n_embd, dim, len(model.decoder.transformer.h))
        router.to(model.device)
        router.install(model)
    if args.command == "train":
        if args.validation:
            args.output.mkdir(parents=True, exist_ok=True)
            pending = args.output / ".selecting"
            pending.touch()
        train(args, paths, model, tokenizer, router)
        if args.validation:
            select_best(args.output, args.epochs, validation, refs, model, tokenizer, router)
            pending.unlink()
    else:
        caption(paths, args.output, model, tokenizer, router, args.weights)


if __name__ == "__main__":
    main()
