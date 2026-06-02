"""
Evaluation script.
Loads a saved checkpoint and reports metrics on the test set,
including per-condition breakdown and noise robustness sweep.

Usage:
  python evaluate.py --config ../configs/cwru.yaml \
                     --checkpoint ../results/checkpoints/lmtfnet_full_L4_cross_condition_D_best.pt \
                     --model lmtfnet --model_variant full \
                     --exp cross_condition_D

  # Noise sweep
  python evaluate.py --config ../configs/cwru.yaml \
                     --checkpoint <path> --model lmtfnet \
                     --exp cross_condition_D --noise_sweep
"""

import os
import sys
import argparse
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train import build_model, build_dataloaders, evaluate
from models.losses import CombinedLoss
from utils import (
    set_seed, load_config, get_device, load_checkpoint,
    compute_metrics, measure_flops_and_time, save_results,
)


def evaluate_noise_sweep(model, cfg, exp_name, criterion, device,
                          snr_list=None):
    """Run evaluation at multiple SNR levels. Returns dict snr -> metrics."""
    if snr_list is None:
        exp_cfg = cfg["experiments"].get(exp_name, {})
        snr_list = exp_cfg.get("noise_snr_list", [10, 5, 0, -5])

    num_classes = cfg["data"]["num_classes"]
    results = {}
    for snr in snr_list:
        _, _, test_loader, _ = build_dataloaders(cfg, exp_name, noise_snr=snr)
        metrics, _, _ = evaluate(model, test_loader, criterion, device, num_classes)
        results[str(snr)] = {
            "accuracy": metrics["accuracy"],
            "f1": metrics["f1"],
        }
        print(f"  SNR={snr:4} dB | acc={metrics['accuracy']:.4f} | f1={metrics['f1']:.4f}")
    return results


def evaluate_per_condition(model, cfg, exp_name, criterion, device):
    """Evaluate accuracy and F1 per test condition (CWRU only)."""
    from datasets.cwru_dataset import (
        build_cross_condition_datasets, CWRUDataset
    )
    import torch
    from torch.utils.data import DataLoader

    exp_cfg = cfg["experiments"][exp_name]
    test_conditions = exp_cfg.get("test_conditions", [])
    num_classes = cfg["data"]["num_classes"]
    results = {}

    for cnd in test_conditions:
        # Build a single-condition test set
        cfg_copy = {k: v for k, v in cfg.items()}
        cfg_copy["experiments"] = {
            exp_name: {**exp_cfg, "test_conditions": [cnd]}
        }
        try:
            _, _, test_ds = build_cross_condition_datasets(
                cfg_copy, exp_name, noise_snr=None
            )
        except Exception:
            continue

        if len(test_ds) == 0:
            continue

        loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)
        metrics, _, _ = evaluate(model, loader, criterion, device, num_classes)
        results[f"cond_{cnd}hp"] = {
            "accuracy": metrics["accuracy"],
            "f1": metrics["f1"],
        }
        print(f"  Condition {cnd} hp | acc={metrics['accuracy']:.4f} | f1={metrics['f1']:.4f}")

    return results


def main(args):
    cfg = load_config(args.config)
    set_seed(cfg["training"]["seed"])
    device = get_device()

    num_classes = cfg["data"]["num_classes"]
    model = build_model(cfg, args.model, args.model_variant, num_classes).to(device)

    train_cfg = cfg["training"]
    criterion = CombinedLoss(
        num_classes=num_classes,
        feat_dim=model.feat_dim,
        lambda_center=train_cfg["lambda_center"],
        lambda_mmd=0.0,
        center_lr=train_cfg["center_lr"],
    ).to(device)

    epoch, ckpt_metrics = load_checkpoint(model, args.checkpoint, device=device)
    print(f"Loaded checkpoint from epoch {epoch}")

    results = {"checkpoint": args.checkpoint, "epoch": epoch}

    # Standard test evaluation
    _, _, test_loader, _ = build_dataloaders(cfg, args.exp, noise_snr=None)
    metrics, test_feats, test_labels = evaluate(
        model, test_loader, criterion, device, num_classes
    )
    results["test_metrics"] = metrics
    print(f"\nTest: acc={metrics['accuracy']:.4f} | f1={metrics['f1']:.4f}")

    # Noise sweep
    if args.noise_sweep:
        print("\nNoise robustness sweep:")
        snr_results = evaluate_noise_sweep(model, cfg, args.exp, criterion, device)
        results["noise_sweep"] = snr_results

    # Per-condition breakdown (only for cross-condition experiments)
    exp_cfg = cfg["experiments"][args.exp]
    if exp_cfg.get("use_cross_split", False):
        print("\nPer-condition breakdown:")
        cond_results = evaluate_per_condition(model, cfg, args.exp, criterion, device)
        results["per_condition"] = cond_results

    # Model complexity
    complexity = measure_flops_and_time(
        model, (1, 1, cfg["model"]["input_length"]), device
    )
    results["complexity"] = complexity
    print(f"\nComplexity: params={complexity['params']:,} | "
          f"FLOPs={complexity['flops']:,} | "
          f"inference={complexity['inference_ms']:.2f} ms")

    # Save
    run_name = (f"{args.model}_{args.model_variant}_eval_{args.exp}")
    out_path = os.path.join(cfg["output"]["table_dir"], f"{run_name}.json")
    save_results(results, out_path)

    # Save features
    feat_path = os.path.join(cfg["output"]["results_dir"],
                              "features", f"{run_name}_feats.npz")
    os.makedirs(os.path.dirname(feat_path), exist_ok=True)
    np.savez(feat_path, features=test_feats, labels=test_labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model", type=str, default="lmtfnet")
    parser.add_argument("--model_variant", type=str, default="full")
    parser.add_argument("--exp", type=str, default="cross_condition_D")
    parser.add_argument("--noise_sweep", action="store_true")
    args = parser.parse_args()
    main(args)
