"""
Noise robustness evaluation.
Loads same_condition checkpoints, evaluates each model at multiple SNR levels.

Usage:
  python src/noise_eval.py --config configs/cwru.yaml
"""

import os, sys, json, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from datasets.cwru_dataset import build_same_condition_datasets, CWRUDataset
from models.baseline_cnn import build_baseline
from models.proposed_model import build_lmtfnet
from models.losses import CombinedLoss
from utils import set_seed, load_config, get_device, compute_metrics, load_checkpoint, save_results


SNR_LIST = [None, 20, 10, 5, 0, -5]   # None = clean


def get_checkpoints(ckpt_dir):
    """Return {model_key: path} for all same_condition best checkpoints."""
    import glob
    pattern = os.path.join(ckpt_dir, "*same_condition_best.pt")
    paths = glob.glob(pattern)
    return {os.path.basename(p).replace("_best.pt", ""): p for p in paths}


def build_model_from_key(key, cfg):
    parts = key.split("_")
    model_name = parts[0]
    model_variant = parts[1]
    num_classes = cfg["data"]["num_classes"]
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


@torch.no_grad()
def eval_at_snr(model, test_signals, test_labels, test_conds, snr, batch_size, device, num_classes):
    ds = CWRUDataset(test_signals, test_labels, test_conds, noise_snr=snr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    model.eval()
    all_preds, all_labels = [], []
    for x, lbl, _ in loader:
        x = x.to(device)
        logits, _ = model(x)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(lbl.numpy())
    m = compute_metrics(np.array(all_labels), np.array(all_preds), num_classes)
    return m["accuracy"], m["f1"]


def main(args):
    cfg = load_config(args.config)
    set_seed(cfg["training"]["seed"])
    device = get_device()
    num_classes = cfg["data"]["num_classes"]
    batch_size = cfg["training"]["batch_size"] * 2

    ckpt_dir = os.path.join(cfg["output"]["results_dir"], "checkpoints")
    checkpoints = get_checkpoints(ckpt_dir)

    if not checkpoints:
        print(f"No checkpoints found in {ckpt_dir}")
        print("Run training first: bash experiments/run_cwru_baseline.sh && bash experiments/run_cwru_proposed.sh")
        return

    # Build test split from same_condition (all conditions pooled)
    _, _, test_ds = build_same_condition_datasets(cfg)
    test_signals = test_ds.signals.squeeze(1).numpy()
    test_labels  = test_ds.labels.numpy()
    test_conds   = test_ds.conditions.numpy()
    print(f"Test samples: {len(test_labels)}")

    all_results = {}
    header = "{:<45}".format("Model") + "".join(
        ["{:>10}".format("clean" if s is None else f"SNR={s}") for s in SNR_LIST]
    )
    print("\n" + header)
    print("-" * len(header))

    for key, ckpt_path in sorted(checkpoints.items()):
        try:
            model = build_model_from_key(key, cfg).to(device)
            load_checkpoint(model, ckpt_path, device=device)
        except Exception as e:
            print(f"[skip] {key}: {e}")
            continue

        row = {}
        scores = []
        for snr in SNR_LIST:
            acc, f1 = eval_at_snr(model, test_signals, test_labels, test_conds,
                                   snr, batch_size, device, num_classes)
            label = "clean" if snr is None else str(snr)
            row[label] = {"accuracy": round(acc, 4), "f1": round(f1, 4)}
            scores.append(f1)

        all_results[key] = row
        score_str = "".join([f"{s:>10.4f}" for s in scores])
        print(f"{key:<45}{score_str}")

    # Save
    out = os.path.join(cfg["output"]["table_dir"], "noise_robustness.json")
    save_results(all_results, out)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/cwru.yaml")
    args = parser.parse_args()
    main(args)
