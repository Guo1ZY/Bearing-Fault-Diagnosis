#!/bin/bash
set -e
cd "$(dirname "$0")/.."
CONFIG="configs/cwru.yaml"

echo "=== Architecture Ablation on Exp C ==="
for V in A1 A2 A3; do
    echo "--- lmtfnet $V L1 cross_condition_C ---"
    python src/train.py --config $CONFIG --model lmtfnet \
        --model_variant $V --loss_variant L1 --exp cross_condition_C
done

echo "=== Loss Ablation on Exp C (center_lr=0.05) ==="
for L in L1 L2 L3 L4; do
    echo "--- lmtfnet full $L cross_condition_C ---"
    python src/train.py --config $CONFIG --model lmtfnet \
        --model_variant full --loss_variant $L --exp cross_condition_C
done

echo "=== Done ==="
