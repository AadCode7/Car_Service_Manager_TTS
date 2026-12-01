#!/usr/bin/env python3
"""Diagnose CTC feasibility and early optimisation on the random-init Conformer.

This is a read-only diagnostic: it does not train, save checkpoints, or modify
existing artifacts. Run it on the same train/validation manifests used by the
from-scratch experiment.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .data import ASRDataset, collate_asr
from .metrics import greedy_decode
from .model import ConformerCTC, model_parameter_count
from .tokenizer import ASRTokenizer

ROOT = Path(__file__).resolve().parents[2]


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for section in ("data", "audio", "model", "training"):
        if section not in config:
            raise ValueError(f"Missing config section: {section}")
    return config


def repeated_adjacent(tokens: torch.Tensor) -> int:
    if tokens.numel() < 2:
        return 0
    return int((tokens[1:] == tokens[:-1]).sum().item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/asr/conformer_diagnostic_config.yaml"))
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=64)
    args = parser.parse_args()

    if args.batches < 1 or args.batch_size < 1 or args.max_samples < 1:
        raise ValueError("batches, batch-size and max-samples must be positive")

    config = load_config(resolve(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer_path = resolve(config["data"]["tokenizer_model"])
    tokenizer = ASRTokenizer(tokenizer_path)
    dataset = ASRDataset(
        resolve(config["data"]["train_manifest"]),
        tokenizer,
        config["audio"],
        max_samples=args.max_samples,
        speed_perturb=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_asr,
    )

    model_config = dict(config["model"])
    model_config.pop("backend", None)
    model_config.update({
        "n_mels": int(config["audio"]["n_mels"]),
        "vocab_size": tokenizer.vocab_size,
    })
    model = ConformerCTC(**model_config).to(device)
    model.eval()
    print(f"Parameters: {model_parameter_count(model):,}")
    print(f"Tokenizer vocabulary: {tokenizer.vocab_size}")
    print(f"Diagnostic examples loaded: {len(dataset)}")

    criterion = nn.CTCLoss(
        blank=tokenizer.blank_id,
        reduction="none",
        zero_infinity=False,
    )
    observed = 0
    impossible = 0
    all_ratios: list[float] = []
    blank_argmax_frames = 0
    total_frames = 0
    blank_probability_sum = 0.0
    max_probability_sum = 0.0
    loss_values: list[float] = []
    grad_norm_values: list[float] = []

    for batch_index, batch in enumerate(loader):
        if batch_index >= args.batches:
            break
        features = batch["features"].to(device)
        feature_lengths = batch["feature_lengths"].to(device)
        targets = batch["targets"].to(device)
        target_lengths = batch["target_lengths"]

        with torch.inference_mode():
            logits, output_lengths = model(features, feature_lengths)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            per_item_loss = criterion(
                log_probs.transpose(0, 1),
                targets,
                output_lengths.cpu(),
                target_lengths.cpu(),
            )
            probabilities = log_probs.exp()
            predictions = logits.argmax(dim=-1)

        cursor = 0
        for index, target_length in enumerate(target_lengths.tolist()):
            target = targets[cursor:cursor + target_length]
            cursor += target_length
            out_len = int(output_lengths[index].item())
            minimum_frames = int(target_length) + repeated_adjacent(target)
            ratio = out_len / max(int(target_length), 1)
            all_ratios.append(ratio)
            observed += 1
            if minimum_frames > out_len:
                impossible += 1
            print(
                f"sample={batch['ids'][index]} input_frames={int(feature_lengths[index])} "
                f"output_frames={out_len} target_tokens={target_length} "
                f"repeat_pairs={repeated_adjacent(target)} "
                f"minimum_ctc_frames={minimum_frames} "
                f"feasible={minimum_frames <= out_len} "
                f"loss={float(per_item_loss[index]):.4f}"
            )

        valid_mask = torch.arange(
            logits.shape[1], device=device
        )[None, :] < output_lengths[:, None]
        valid_logits = logits[valid_mask]
        valid_probs = probabilities[valid_mask]
        valid_predictions = predictions[valid_mask]
        blank_argmax_frames += int((valid_predictions == tokenizer.blank_id).sum().item())
        total_frames += int(valid_predictions.numel())
        blank_probability_sum += float(valid_probs[:, tokenizer.blank_id].sum().item())
        max_probability_sum += float(valid_probs.max(dim=-1).values.sum().item())
        loss_values.extend(float(value) for value in per_item_loss.detach().cpu().tolist())

    if observed == 0:
        raise RuntimeError("No batches were inspected. Check the manifest and limits.")

    # One deterministic backward pass on a fresh batch measures whether the
    # loss reaches all major Conformer components.
    batch = next(iter(loader))
    model.train()
    model.zero_grad(set_to_none=True)
    features = batch["features"].to(device)
    feature_lengths = batch["feature_lengths"].to(device)
    targets = batch["targets"].to(device)
    target_lengths = batch["target_lengths"]
    logits, output_lengths = model(features, feature_lengths)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    backward_loss = nn.CTCLoss(
        blank=tokenizer.blank_id, zero_infinity=True, reduction="mean"
    )(
        log_probs.transpose(0, 1),
        targets,
        output_lengths.cpu(),
        target_lengths.cpu(),
    )
    backward_loss.backward()

    groups = {
        "subsampling": model.subsampling,
        "conformer_blocks": model.blocks,
        "classifier": model.classifier,
    }
    for name, module in groups.items():
        squared = [
            parameter.grad.detach().float().norm(2).item() ** 2
            for parameter in module.parameters()
            if parameter.grad is not None
        ]
        norm = math.sqrt(sum(squared)) if squared else 0.0
        grad_norm_values.append(norm)
        print(f"gradient_norm[{name}]={norm:.6e}")

    mean_ratio = sum(all_ratios) / len(all_ratios)
    print("\n=== CTC diagnostic summary ===")
    print(f"examples_inspected={observed}")
    print(f"ctc_impossible_examples={impossible}")
    print(f"mean_output_to_target_ratio={mean_ratio:.3f}")
    print(f"mean_ctc_loss={sum(loss_values) / len(loss_values):.4f}")
    print(f"blank_argmax_frame_fraction={blank_argmax_frames / max(total_frames, 1):.4f}")
    print(f"mean_blank_posterior={blank_probability_sum / max(total_frames, 1):.4f}")
    print(f"mean_max_class_posterior={max_probability_sum / max(total_frames, 1):.4f}")
    print(f"backward_ctc_loss={float(backward_loss.detach()):.4f}")
    print("greedy_examples:")
    for reference, hypothesis in zip(batch["texts"], greedy_decode(logits.detach(), output_lengths, tokenizer)):
        print(f"  REF: {reference}")
        print(f"  HYP: {hypothesis}")

    if impossible:
        print("WARNING: Some inspected samples are CTC-infeasible after subsampling.")
    if not all(math.isfinite(value) for value in loss_values):
        print("WARNING: Non-finite per-example CTC loss detected.")
    if not any(value > 0 for value in grad_norm_values):
        print("WARNING: No gradient reached the major model groups.")
    print("Diagnostic completed. No files or checkpoints were written.")


if __name__ == "__main__":
    main()
