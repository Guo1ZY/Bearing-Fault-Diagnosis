"""
Visualization utilities.
Generates all paper figures from saved results and feature files.

Outputs:
  - Confusion matrix (per experiment)
  - t-SNE feature distribution
  - Training curves (loss & accuracy)
  - Noise robustness curves
  - Cross-condition accuracy bar chart
  - Model complexity comparison table (saved as CSV + LaTeX)

Usage:
  python visualization.py --results_dir ../results/ \
                           --figure_dir ../results/figures/
"""

import os
import sys
import glob
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

LABEL_NAMES = {
    4: {0: "Normal", 1: "InnerRace", 2: "Ball", 3: "OuterRace"},
    3: {0: "Normal", 1: "InnerRace", 2: "OuterRace"},
}
COLORS = ["#4878CF", "#6ACC65", "#D65F5F", "#B47CC7"]
MODEL_DISPLAY = {
    "cnn1d": "1D-CNN",
    "wdcnn": "WDCNN",
    "mscnn": "MS-CNN",
    "dsconv": "DSConv",
    "lmtfnet_A1": "LMTFNet-SC",
    "lmtfnet_A2": "LMTFNet-MS",
    "lmtfnet_A3": "LMTFNet-DS",
    "lmtfnet_full": "LMTFNet-TF",
}


# ---------------------------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm: list, class_names: list, title: str,
                            save_path: str):
    cm_arr = np.array(cm)
    cm_norm = cm_arr.astype(float) / (cm_arr.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                vmin=0, vmax=1, ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# t-SNE
# ---------------------------------------------------------------------------

def plot_tsne(features: np.ndarray, labels: np.ndarray,
               num_classes: int, title: str, save_path: str,
               perplexity: int = 30, n_iter: int = 1000):
    # Subsample if too many points
    if len(features) > 3000:
        idx = np.random.choice(len(features), 3000, replace=False)
        features = features[idx]
        labels = labels[idx]

    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=n_iter,
                random_state=42, init="pca")
    proj = tsne.fit_transform(features)

    label_names = LABEL_NAMES.get(num_classes, {i: str(i) for i in range(num_classes)})
    fig, ax = plt.subplots(figsize=(6, 5))
    for cls in range(num_classes):
        mask = labels == cls
        ax.scatter(proj[mask, 0], proj[mask, 1], s=8, alpha=0.6,
                   color=COLORS[cls % len(COLORS)], label=label_names.get(cls, cls))
    ax.legend(fontsize=9, markerscale=2)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(history: list, title: str, save_path: str):
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, train_loss, label="Train", color=COLORS[0])
    ax1.plot(epochs, val_loss, label="Val", color=COLORS[2])
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title(f"{title} — Loss"); ax1.legend()

    ax2.plot(epochs, train_acc, label="Train", color=COLORS[0])
    ax2.plot(epochs, val_acc, label="Val", color=COLORS[2])
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{title} — Accuracy"); ax2.legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# Noise robustness curves
# ---------------------------------------------------------------------------

def plot_noise_curves(noise_results_by_model: dict, metric: str = "accuracy",
                       save_path: str = "noise_curve.png"):
    """
    Args:
        noise_results_by_model: {model_name: {snr_str: {metric: value}}}
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (model_name, snr_dict) in enumerate(noise_results_by_model.items()):
        snrs = sorted([int(k) for k in snr_dict.keys()])
        vals = [snr_dict[str(s)][metric] for s in snrs]
        label = MODEL_DISPLAY.get(model_name, model_name)
        marker = ["o", "s", "^", "D", "v"][i % 5]
        ax.plot(snrs, vals, marker=marker, label=label,
                color=COLORS[i % len(COLORS)], linewidth=1.5, markersize=6)

    ax.set_xlabel("SNR (dB)", fontsize=11)
    ax.set_ylabel(metric.capitalize(), fontsize=11)
    ax.set_title("Noise Robustness Comparison", fontsize=12)
    ax.legend(fontsize=9)
    ax.invert_xaxis()  # larger SNR on left for readability
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# Cross-condition bar chart
# ---------------------------------------------------------------------------

def plot_cross_condition_bars(results_by_model: dict, metric: str = "f1",
                               save_path: str = "cross_cond_bar.png"):
    """
    Args:
        results_by_model: {model_name: {exp_name: metric_value}}
    """
    models = list(results_by_model.keys())
    exp_names = sorted({e for m in results_by_model.values() for e in m})

    x = np.arange(len(exp_names))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, model in enumerate(models):
        vals = [results_by_model[model].get(exp, 0) for exp in exp_names]
        label = MODEL_DISPLAY.get(model, model)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width,
               label=label, color=COLORS[i % len(COLORS)], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, fontsize=10)
    ax.set_ylabel(metric.upper(), fontsize=11)
    ax.set_title("Cross-Condition Performance", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# Complexity comparison table
# ---------------------------------------------------------------------------

def save_complexity_table(complexity_by_model: dict, save_path: str):
    """Save a CSV and simple LaTeX table of model complexity."""
    rows = []
    for model, c in complexity_by_model.items():
        rows.append({
            "Model": MODEL_DISPLAY.get(model, model),
            "Params (K)": f"{c['params'] / 1000:.1f}",
            "FLOPs (M)": f"{c['flops'] / 1e6:.1f}" if c["flops"] > 0 else "N/A",
            "Inference (ms)": f"{c['inference_ms']:.2f}",
        })

    import csv
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    csv_path = save_path.replace(".tex", ".csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {csv_path}")

    # LaTeX table
    with open(save_path, "w") as f:
        f.write("\\begin{table}[h]\n\\centering\n")
        f.write("\\begin{tabular}{lccc}\n\\toprule\n")
        f.write("Model & Params (K) & FLOPs (M) & Inference (ms) \\\\\n\\midrule\n")
        for row in rows:
            f.write(f"{row['Model']} & {row['Params (K)']} & "
                    f"{row['FLOPs (M)']} & {row['Inference (ms)']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\caption{Model complexity comparison.}\n\\end{table}\n")
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# Multi-model t-SNE comparison
# ---------------------------------------------------------------------------

def plot_multimodel_tsne(feat_paths: dict, num_classes: int, title: str,
                          save_path: str, perplexity: int = 30, n_iter: int = 1000):
    """
    Plot t-SNE of multiple models side-by-side for visual comparison.

    Args:
        feat_paths: {model_display_name: path_to_npz}
                    Each .npz must have 'features' and 'labels' keys.
        num_classes: number of fault classes
        title: overall figure title
        save_path: output file path
    """
    n_models = len(feat_paths)
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 5),
                              facecolor="white")
    if n_models == 1:
        axes = [axes]

    label_names = LABEL_NAMES.get(num_classes,
                                  {i: str(i) for i in range(num_classes)})

    for ax, (model_name, fpath) in zip(axes, feat_paths.items()):
        data = np.load(fpath)
        features = data["features"]
        labels = data["labels"]

        # Subsample
        if len(features) > 3000:
            idx = np.random.choice(len(features), 3000, replace=False)
            features = features[idx]
            labels = labels[idx]

        tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=n_iter,
                    random_state=42, init="pca")
        proj = tsne.fit_transform(features)

        for cls in range(num_classes):
            mask = labels == cls
            ax.scatter(proj[mask, 0], proj[mask, 1], s=6, alpha=0.55,
                       color=COLORS[cls % len(COLORS)],
                       label=label_names.get(cls, cls))
        ax.legend(fontsize=8, markerscale=2.5, loc="lower right")
        ax.set_title(model_name, fontsize=10, fontweight="bold")
        ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_tsne_combined(feat_paths: dict, num_classes: int, title: str,
                        save_path: str, perplexity: int = 30, n_iter: int = 1000):
    """
    Plot t-SNE with all model features overlaid in a single panel,
    using different marker shapes per model.

    Args:
        feat_paths: {model_display_name: path_to_npz}
    """
    markers = ["o", "s", "^", "D", "v", "P"]
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="white")

    for idx, (model_name, fpath) in enumerate(feat_paths.items()):
        data = np.load(fpath)
        features = data["features"]
        labels = data["labels"]

        if len(features) > 1500:
            rng = np.random.default_rng(42)
            sel = rng.choice(len(features), 1500, replace=False)
            features = features[sel]
            labels = labels[sel]

        tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=n_iter,
                    random_state=42, init="pca")
        proj = tsne.fit_transform(features)

        marker = markers[idx % len(markers)]
        for cls in range(num_classes):
            mask = labels == cls
            ax.scatter(proj[mask, 0], proj[mask, 1], s=8, alpha=0.4,
                       marker=marker, color=COLORS[cls % len(COLORS)],
                       label=f"{model_name}" if cls == 0 else "")

    # Deduplicate legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), fontsize=7, markerscale=2)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# Main: generate all figures from saved results
# ---------------------------------------------------------------------------

def main(args):
    results_dir = args.results_dir
    fig_dir = args.figure_dir
    table_dir = os.path.join(results_dir, "tables")

    # Load all result JSONs
    result_files = glob.glob(os.path.join(table_dir, "*.json"))
    print(f"Found {len(result_files)} result files.")

    complexity_by_model = {}
    noise_by_model = {}
    cross_cond_by_model = {}

    for rpath in result_files:
        with open(rpath) as f:
            res = json.load(f)

        run = res.get("run_name", os.path.basename(rpath).replace(".json", ""))
        parts = run.split("_")
        model_key = f"{parts[0]}_{parts[1]}" if len(parts) > 1 else parts[0]

        # Training curves
        if "history" in res and res["history"]:
            plot_training_curves(
                res["history"],
                title=run,
                save_path=os.path.join(fig_dir, f"{run}_curves.png"),
            )

        # Confusion matrix
        if "test_metrics" in res and "confusion_matrix" in res["test_metrics"]:
            nc = len(res["test_metrics"]["confusion_matrix"])
            cnames = list(LABEL_NAMES.get(nc, {}).values())
            plot_confusion_matrix(
                res["test_metrics"]["confusion_matrix"],
                class_names=cnames,
                title=f"Confusion Matrix — {run}",
                save_path=os.path.join(fig_dir, f"{run}_cm.png"),
            )

        # Noise sweep
        if "noise_sweep" in res:
            noise_by_model[model_key] = res["noise_sweep"]

        # Cross-condition F1
        if "test_metrics" in res:
            exp_key = "_".join(parts[3:]) if len(parts) > 3 else "unknown"
            if model_key not in cross_cond_by_model:
                cross_cond_by_model[model_key] = {}
            cross_cond_by_model[model_key][exp_key] = res["test_metrics"].get("f1", 0)

        # Complexity
        if "complexity" in res:
            complexity_by_model[model_key] = res["complexity"]

    # Load t-SNE feature files
    feat_files = glob.glob(os.path.join(results_dir, "features", "*.npz"))
    for fpath in feat_files:
        data = np.load(fpath)
        feats = data["features"]
        labels = data["labels"]
        run = os.path.basename(fpath).replace("_feats.npz", "")
        nc = len(np.unique(labels))
        plot_tsne(
            feats, labels, nc,
            title=f"t-SNE — {run}",
            save_path=os.path.join(fig_dir, f"{run}_tsne.png"),
        )

    # Combined noise curves
    if noise_by_model:
        plot_noise_curves(
            noise_by_model,
            metric="accuracy",
            save_path=os.path.join(fig_dir, "noise_robustness_acc.png"),
        )
        plot_noise_curves(
            noise_by_model,
            metric="f1",
            save_path=os.path.join(fig_dir, "noise_robustness_f1.png"),
        )

    # Cross-condition bar chart
    if cross_cond_by_model:
        plot_cross_condition_bars(
            cross_cond_by_model,
            metric="f1",
            save_path=os.path.join(fig_dir, "cross_condition_f1.png"),
        )

    # Complexity table
    if complexity_by_model:
        save_complexity_table(
            complexity_by_model,
            save_path=os.path.join(table_dir, "complexity.tex"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results/")
    parser.add_argument("--figure_dir", type=str, default="results/figures/")
    args = parser.parse_args()
    main(args)
