#!/bin/bash
# Train LMTFNet with CE-only loss (L1) + noise augmentation, then evaluate noise robustness.
set -e
cd "$(dirname "$0")/.."
CONFIG="configs/cwru.yaml"

echo "--- lmtfnet full L1 same_condition (noise augmented) ---"
python src/train.py --config $CONFIG --model lmtfnet \
    --model_variant full --loss_variant L1 --exp same_condition

echo "--- SNR sweep ---"
python src/noise_eval.py --config $CONFIG
