"""
Training script for LMTFNet and baselines.

Usage examples:
  # Proposed model, cross-condition Exp 2D
  python train.py --config ../configs/cwru.yaml --model lmtfnet \
                  --exp cross_condition_D --loss_variant L4

  # Baseline WDCNN, same condition
  python train.py --config ../configs/cwru.yaml --model wdcnn \
                  --exp same_condition

  # Ablation A3 (no freq branch)
  python train.py --config ../configs/cwru.yaml --model lmtfnet \
                  --model_variant A3 --exp cross_condition_D --loss_variant L1

  # MFPT same-condition
  python train.py --config ../configs/mfpt.yaml --model lmtfnet \
                  --exp same_condition

Arguments:
  --model:         cnn1d | wdcnn | mscnn | dsconv | lmtfnet
  --model_variant: full (default) | A1 | A2 | A3 | A4  (LMTFNet ablation)
  --loss_variant:  L1 (CE only) | L2 (CE+Center) | L3 (CE+MMD) | L4 (CE+Center+MMD)
  --exp:           experiment key in config (e.g., cross_condition_D)
  --noise_snr:     if set, add AWGN to test set at this SNR (dB)
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.dirname(__file__))
from datasets.cwru_dataset import (
    build_same_condition_datasets,
    build_cross_condition_datasets,
    ConditionBalancedSampler,
)
from datasets.mfpt_dataset import build_mfpt_datasets, build_mfpt_cross_condition_datasets
from datasets.paderborn_dataset import build_paderborn_datasets, build_paderborn_cross_condition_datasets
from models.baseline_cnn import build_baseline
from models.proposed_model import build_lmtfnet
from models.losses import CombinedLoss
from utils import (
    set_seed, load_config, get_device, compute_metrics,
    count_parameters, measure_flops_and_time,
    save_checkpoint, load_checkpoint, setup_logger, save_results, AverageMeter,
)


# ---------------------------------------------------------------------------
# Build model
# ---------------------------------------------------------------------------

def build_model(cfg: dict, model_name: str, model_variant: str,
                num_classes: int) -> nn.Module:
    model_cfg = cfg["model"]
    if model_name == "lmtfnet":
        return build_lmtfnet(
            variant=model_variant,
            num_classes=num_classes,
            input_length=model_cfg["input_length"],
            time_channels=model_cfg["time_channels"],
            time_kernels=tuple(model_cfg["time_kernels"]),
            freq_channels=model_cfg["freq_channels"],
            fusion_channels=model_cfg["fusion_channels"],
            dropout=model_cfg["dropout"],
        )
    else:
        return build_baseline(model_name, num_classes=num_classes)


# ---------------------------------------------------------------------------
# Build datasets & loaders
# ---------------------------------------------------------------------------

def build_dataloaders(cfg: dict, exp_name: str, noise_snr=None):
    """Returns (train_loader, val_loader, test_loader, use_mmd)."""
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    exp_cfg = cfg["experiments"][exp_name]

    dataset_name = data_cfg["dataset"]
    num_classes = data_cfg["num_classes"]
    use_mmd = exp_cfg.get("use_mmd", False)

    if dataset_name == "cwru":
        if exp_cfg.get("use_cross_split", False):
            train_ds, val_ds, test_ds = build_cross_condition_datasets(
                cfg, exp_name, noise_snr=noise_snr
            )
        else:
            train_ds, val_ds, test_ds = build_same_condition_datasets(cfg)
            if noise_snr is not None:
                test_ds.noise_snr = noise_snr
    elif dataset_name == "mfpt":
        if exp_cfg.get("use_cross_split", False):
            train_ds, val_ds, test_ds = build_mfpt_cross_condition_datasets(
                cfg, exp_name, noise_snr=noise_snr
            )
        else:
            train_ds, val_ds, test_ds = build_mfpt_datasets(cfg)
            if noise_snr is not None:
                test_ds.noise_snr = noise_snr
    elif dataset_name == "paderborn":
        if exp_cfg.get("use_cross_split", False):
            train_ds, val_ds, test_ds = build_paderborn_cross_condition_datasets(
                cfg, exp_name, noise_snr=noise_snr
            )
        else:
            train_ds, val_ds, test_ds = build_paderborn_datasets(cfg)
            if noise_snr is not None:
                test_ds.noise_snr = noise_snr
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    batch_size = train_cfg["batch_size"]

    # Use condition-balanced sampler for MMD experiments
    num_workers = int(train_cfg.get("num_workers", 0))

    if use_mmd and train_cfg.get("balanced_sampling", False):
        sampler = ConditionBalancedSampler(
            train_ds, batch_size,
            min_conditions=train_cfg.get("min_conditions_per_batch", 2)
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                   sampler=sampler, num_workers=num_workers,
                                   pin_memory=True, drop_last=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                   shuffle=True, num_workers=num_workers,
                                   pin_memory=True, drop_last=True)

    val_loader = DataLoader(val_ds, batch_size=batch_size * 2,
                             shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2,
                              shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, use_mmd


# ---------------------------------------------------------------------------
# One epoch training
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device,
                     use_mmd: bool, loss_variant: str):
    """
    loss_variant: L1 (CE only) | L2 (CE+Center) | L3 (CE+MMD) | L4 (full)
    """
    model.train()
    meters = {k: AverageMeter() for k in ["total", "ce", "center", "mmd"]}
    all_preds, all_labels = [], []

    for x, labels, conditions in loader:
        x = x.to(device)
        labels = labels.to(device)
        conditions = conditions.to(device)

        logits, features = model(x)

        # Determine which loss terms to use
        _use_mmd = use_mmd and loss_variant in ("L3", "L4")
        _use_center = loss_variant in ("L2", "L4")

        if _use_center:
            loss_dict = criterion(logits, features, labels, conditions,
                                   use_mmd=_use_mmd)
        else:
            # L1 or L3: override lambda_center to 0 for this step
            ce_loss = criterion.ce(logits, labels)
            mmd_loss = torch.zeros(1, device=device).squeeze()
            if _use_mmd:
                mmd_loss = criterion.mmd(features, labels, conditions)
            total = ce_loss + criterion.lambda_mmd * mmd_loss
            loss_dict = {
                "total": total,
                "ce": ce_loss.detach(),
                "center": torch.zeros(1).squeeze(),
                "mmd": mmd_loss.detach(),
            }

        optimizer.zero_grad()
        loss_dict["total"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # Update center loss class centers after backward (must not happen before backward)
        if loss_variant in ("L2", "L4"):
            criterion.center.update_centers(features.detach(), labels.detach())

        n = x.size(0)
        for k in meters:
            val = loss_dict[k]
            meters[k].update(float(val), n)

        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    acc = (np.array(all_preds) == np.array(all_labels)).mean()
    return {k: meters[k].avg for k in meters}, float(acc)


# ---------------------------------------------------------------------------
# Validation / test
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes: int):
    model.eval()
    ce_meter = AverageMeter()
    all_preds, all_labels, all_feats = [], [], []

    for x, labels, conditions in loader:
        x = x.to(device)
        labels = labels.to(device)
        conditions = conditions.to(device)

        logits, features = model(x)
        ce_loss = criterion.ce(logits, labels)
        ce_meter.update(float(ce_loss), x.size(0))

        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        all_feats.append(features.cpu().numpy())

    metrics = compute_metrics(
        np.array(all_labels), np.array(all_preds), num_classes
    )
    metrics["loss"] = ce_meter.avg
    all_feats = np.concatenate(all_feats, 0)
    return metrics, all_feats, np.array(all_labels)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main(args):
    cfg = load_config(args.config)
    # Override severity from CLI if specified
    if args.severity is not None:
        cfg["data"]["severity"] = args.severity
    seed = args.seed if args.seed is not None else cfg["training"]["seed"]
    set_seed(seed)
    device = get_device()

    exp_name = args.exp
    num_classes = cfg["data"]["num_classes"]
    noise_snr = args.noise_snr if hasattr(args, "noise_snr") else None

    # Output paths: include severity/seed suffixes when explicitly varied.
    # This prevents CWRU severity runs from overwriting the default 0.007-inch results.
    severity_suffix = ""
    if args.severity is not None:
        severity_suffix = f"_sev{args.severity.replace('.', '')}"
    seed_suffix = f"_s{seed}" if args.seed is not None else ""
    run_name = f"{args.model}_{args.model_variant}_{args.loss_variant}_{exp_name}{severity_suffix}{seed_suffix}"
    log_path = os.path.join(cfg["output"]["log_dir"], f"{run_name}.log")
    ckpt_best = os.path.join(cfg["output"]["results_dir"], "checkpoints",
                              f"{run_name}_best.pt")
    result_path = os.path.join(cfg["output"]["table_dir"], f"{run_name}.json")

    logger = setup_logger(log_path, name=run_name)
    logger.info(f"Run: {run_name}")
    logger.info(f"Device: {device}")

    # Datasets
    train_loader, val_loader, test_loader, use_mmd = build_dataloaders(
        cfg, exp_name, noise_snr=noise_snr
    )
    logger.info(f"Train: {len(train_loader.dataset)} | "
                f"Val: {len(val_loader.dataset)} | "
                f"Test: {len(test_loader.dataset)}")

    # Model
    model = build_model(cfg, args.model, args.model_variant, num_classes).to(device)
    n_params = count_parameters(model)
    logger.info(f"Parameters: {n_params:,}")

    # Loss
    train_cfg = cfg["training"]
    criterion = CombinedLoss(
        num_classes=num_classes,
        feat_dim=model.feat_dim,
        lambda_center=train_cfg["lambda_center"],
        lambda_mmd=train_cfg["lambda_mmd"] if use_mmd else 0.0,
        center_lr=train_cfg["center_lr"],
    ).to(device)

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"], eta_min=1e-6)

    # Training loop
    best_val_f1 = 0.0
    patience_counter = 0
    history = []

    for epoch in range(1, train_cfg["epochs"] + 1):
        train_losses, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            use_mmd=use_mmd, loss_variant=args.loss_variant
        )
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device, num_classes)
        scheduler.step()

        val_f1 = val_metrics["f1"]
        row = {
            "epoch": epoch,
            "train_loss": train_losses["total"],
            "train_acc": train_acc,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_f1": val_f1,
        }
        history.append(row)

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:3d} | "
                f"train_loss={train_losses['total']:.4f} "
                f"train_acc={train_acc:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} "
                f"val_f1={val_f1:.4f}"
            )

        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            if cfg["output"]["save_best_model"]:
                save_checkpoint(model, optimizer, epoch, val_metrics, ckpt_best)
        else:
            patience_counter += 1
            if patience_counter >= train_cfg["patience"]:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # Final evaluation on test set (load best model)
    if os.path.exists(ckpt_best):
        load_epoch, _ = load_checkpoint(model, ckpt_best, device=device)
        logger.info(f"Loaded best model from epoch {load_epoch}")

    test_metrics, test_feats, test_labels = evaluate(
        model, test_loader, criterion, device, num_classes
    )
    logger.info(f"\n=== TEST RESULTS ===")
    logger.info(f"  Accuracy : {test_metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {test_metrics['precision']:.4f}")
    logger.info(f"  Recall   : {test_metrics['recall']:.4f}")
    logger.info(f"  F1       : {test_metrics['f1']:.4f}")

    # Model complexity
    complexity = measure_flops_and_time(
        model, (1, 1, cfg["model"]["input_length"]), device
    )
    logger.info(f"  Params: {complexity['params']:,}  "
                f"FLOPs: {complexity['flops']:,}  "
                f"Inference: {complexity['inference_ms']:.2f} ms")

    # Save all results
    results = {
        "run_name": run_name,
        "test_metrics": test_metrics,
        "complexity": complexity,
        "history": history,
        "best_val_f1": best_val_f1,
    }
    save_results(results, result_path)

    # Save features for t-SNE
    feat_path = os.path.join(cfg["output"]["results_dir"],
                              "features", f"{run_name}_feats.npz")
    os.makedirs(os.path.dirname(feat_path), exist_ok=True)
    np.savez(feat_path, features=test_feats, labels=test_labels)
    logger.info(f"Features saved to {feat_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str, default="lmtfnet",
                        choices=["cnn1d", "wdcnn", "mscnn", "dsconv",
                                 "eca1d", "transformer1d", "convnext1d",
                                 "lmtfnet"])
    parser.add_argument("--model_variant", type=str, default="full",
                        help="LMTFNet ablation variant: full/A1/A2/A3/A4")
    parser.add_argument("--loss_variant", type=str, default="L4",
                        choices=["L1", "L2", "L3", "L4"],
                        help="L1=CE | L2=CE+Center | L3=CE+MMD | L4=CE+Center+MMD")
    parser.add_argument("--exp", type=str, default="cross_condition_D",
                        help="Experiment name from config file")
    parser.add_argument("--noise_snr", type=float, default=None,
                        help="Add AWGN at this SNR (dB) to test set")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override config random seed (for multi-seed experiments)")
    parser.add_argument("--severity", type=str, default=None,
                        choices=["0.007", "0.014", "0.021"],
                        help="Override fault severity / diameter (CWRU only)")
    args = parser.parse_args()
    main(args)
