"""Prepare data, train the frozen-backbone adapter, and score forecasts."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from .data import collate_groups, fit_history, make_records, read_windows
from .io import load_config, make_output, save_json, sha256
from .metrics import score_windows
from .model import load_model, predict_batch_z, predict_windows, quantile_index, read_adapter
from .point_loss import group_balanced_loss
from .sampling import GroupSampler
from .scope import build_optimizer, frozen_state_fingerprint

DEFAULT_CONFIG = Path("configs/taihu_3station.json")


def paper_windows(args, config, split):
    key = "validation" if split in {"D", "C"} else split
    path = args.data / config["data"]["files"][key]
    if sha256(path) != config["data"]["file_sha256"][key]:
        raise ValueError(f"{path.name} differs from the archive declared in {args.config.name}.")
    ids = config["data"]["validation_windows"].get(split)
    return read_windows(path, ids)


def seed_runtime(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def to_cpu(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def train(args, config):
    device = torch.device(args.device)
    settings = config["train"]
    if args.seed not in settings["seeds"]:
        raise ValueError(f"Choose a paper seed from {settings['seeds']}.")
    seed_runtime(args.seed, device)
    train_data = paper_windows(args, config, "train")
    dev = paper_windows(args, config, "D")
    features, normalizer = fit_history(train_data)
    records = make_records(train_data, normalizer, features)
    dev_records = make_records(dev, normalizer)
    model, adapter = load_model(config, device, backbone_path=args.backbone)
    frozen = frozen_state_fingerprint(model, adapter)
    output = make_output(args.out)
    optimizer = build_optimizer(model, adapter, learning_rate=settings["learning_rate"],
                                weight_decay=settings["weight_decay"])
    q50 = quantile_index(model)
    groups, micro = settings["effective_groups"], settings["micro_groups"]
    if groups <= 0 or micro <= 0 or groups % micro != 0:
        raise ValueError("The effective group count must be divisible by the microbatch group count.")
    sampler = GroupSampler(len(records), args.seed)
    best = None
    for step in (0, settings["updates"]):
        if step:
            seed_runtime(args.seed, device)
            for update in range(1, step + 1):
                adapter.train()
                optimizer.zero_grad(set_to_none=True)
                indexes = sampler.next(groups)
                for first in range(0, groups, micro):
                    batch = collate_groups(records, indexes[first:first + micro], device)
                    z = predict_batch_z(model, adapter, batch, q50)
                    loss, detail = group_balanced_loss(
                        z, batch["target_z"], batch["target_mask"], batch["row_to_group"],
                        batch["num_groups"], "mae", return_details=True,
                    )
                    if loss is None or detail["valid_groups"] != batch["num_groups"] or not torch.isfinite(loss):
                        raise ValueError(f"Missing or nonfinite training loss at update {update}.")
                    (loss * (micro / groups)).backward()
                torch.nn.utils.clip_grad_norm_(
                    adapter.parameters(), settings["clip_norm"], error_if_nonfinite=True
                )
                optimizer.step()
                if update % 50 == 0:
                    print(f"Completed {update}/{step} updates.", flush=True)
        pred = predict_windows(model, adapter, dev_records, dev["y"].shape)
        summary = score_windows(pred, dev, config)
        score = summary["macro"]["nMAE"]
        save_json(output / f"development_step_{step}.json", summary)
        if best is None or score < best - 1e-6:
            best = score
            torch.save({"adapter": to_cpu(adapter.state_dict()), "seed": args.seed, "best_step": step,
                        "D_nMAE": score, "backbone_revision": config["backbone_revision"]}, output / "best.pt")
        print(f"D nMAE at step {step}: {score:.8f}", flush=True)
    if frozen_state_fingerprint(model, adapter) != frozen:
        raise RuntimeError("Frozen backbone changed during training.")


def evaluate(args, config):
    device = torch.device(args.device)
    seed_runtime(config["train"]["seeds"][0], device)
    training = paper_windows(args, config, "train")
    features, normalizer = fit_history(training)
    del features
    targets = paper_windows(args, config, args.split)
    records = make_records(targets, normalizer)
    model, adapter = load_model(config, device, backbone_path=args.backbone)
    read_adapter(model, adapter, args.checkpoint)
    prediction = predict_windows(model, adapter, records, targets["y"].shape)
    score = score_windows(prediction, targets, config, paper_cells=args.split == "test")
    output = make_output(args.out)
    np.savez_compressed(output / "predictions.npz", prediction_z=prediction, target_z=targets["y"],
                        mask=targets["ym"], station=targets["station"], start=targets["start"])
    save_json(output / "scores.json", score)
    print(json.dumps(score["macro"], allow_nan=False), flush=True)


def smoke(args, config):
    device = torch.device(args.device)
    seed_runtime(config["train"]["seeds"][0], device)
    model, adapter = load_model(config, device, backbone_path=args.backbone)
    q50 = quantile_index(model)
    t = torch.linspace(0, 10, 256, device=device)
    context = torch.stack((20 + torch.sin(t), 7 + .4 * torch.cos(t)))
    groups = torch.zeros(2, dtype=torch.long, device=device)
    batch = {
        "context": context, "group_ids": groups,
        "q": context.new_tensor([[1, 1, 1, 0, 0, 1 / 256]]).expand(2, -1),
        "t": context.new_zeros(2, 12), "means": context.mean(dim=1),
        "scales": context.std(dim=1),
    }
    with torch.inference_mode():
        adapted = predict_batch_z(model, adapter, batch, q50)
        handle = adapter.register_forward_hook(lambda _module, _args, result: torch.zeros_like(result))
        try:
            baseline = predict_batch_z(model, adapter, batch, q50)
        finally:
            handle.remove()
    torch.testing.assert_close(adapted, baseline, atol=0.0, rtol=0.0)
    if adapted.shape != (2, 64) or not torch.isfinite(adapted).all():
        raise RuntimeError("Synthetic forward returned an invalid point forecast.")
    print("Chronos-2 forward passed. The zero-initialized adapter matches the frozen forecast.")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    verbs = root.add_subparsers(dest="command", required=True)
    prep = verbs.add_parser("prepare", help="Build windows from the clean four-hour Taihu CSV.")
    prep.add_argument("--input", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    for name in ("smoke", "train", "evaluate"):
        sub = verbs.add_parser(name)
        sub.add_argument("--backbone", type=Path, help="Use this local copy of the pinned Chronos-2 snapshot.")
        sub.add_argument("--device", default="cuda" if name == "train" else "cpu")
        if name in ("train", "evaluate"):
            sub.add_argument("--data", type=Path, required=True)
            sub.add_argument("--out", type=Path, required=True)
        if name == "train":
            sub.add_argument("--seed", type=int, default=20261015)
        if name == "evaluate":
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--split", choices=("D", "C", "test"), default="test")
    return root


def main():
    args = parser().parse_args()
    config = load_config(args.config)
    if args.command == "prepare":
        from .prepare import prepare
        prepare(args, config)
        return
    {"smoke": smoke, "train": train, "evaluate": evaluate}[args.command](args, config)


if __name__ == "__main__":
    main()

