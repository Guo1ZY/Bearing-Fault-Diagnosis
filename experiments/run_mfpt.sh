#!/bin/bash
# Run all experiments on MFPT dataset.
# Includes same-condition, cross-load, and 2024 baselines.

set -e
cd "$(dirname "$0")/.."

CONFIG="configs/mfpt.yaml"

echo "=== MFPT Experiments ==="

# ---- Same-condition baselines ----
echo ""
echo "--- [Same-condition] Baselines ---"
for MODEL in cnn1d wdcnn mscnn dsconv eca1d transformer1d convnext1d; do
    echo "  $MODEL ..."
    python src/train.py --config $CONFIG --model $MODEL \
        --model_variant full --loss_variant L1 --exp same_condition
done

# ---- Same-condition LMTFNet ----
echo ""
echo "--- [Same-condition] LMTFNet ---"
python src/train.py --config $CONFIG --model lmtfnet \
    --model_variant full --loss_variant L1 --exp same_condition

# ---- Cross-load experiments ----
echo ""
echo "--- [Cross-load] All models ---"
for EXP in cross_load_A cross_load_B; do
    for MODEL in cnn1d wdcnn mscnn dsconv eca1d transformer1d convnext1d; do
        echo "  $MODEL / $EXP ..."
        python src/train.py --config $CONFIG --model $MODEL \
            --model_variant full --loss_variant L1 --exp $EXP
    done
    # LMTFNet
    python src/train.py --config $CONFIG --model lmtfnet \
        --model_variant full --loss_variant L1 --exp $EXP
    python src/train.py --config $CONFIG --model lmtfnet \
        --model_variant A1 --loss_variant L1 --exp $EXP
done

echo ""
echo "=== MFPT experiments done ==="
