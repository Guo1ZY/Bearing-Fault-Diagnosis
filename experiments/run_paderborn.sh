#!/bin/bash
# Run all experiments on Paderborn dataset.
# Includes same-condition, cross-condition (speed/torque/force/combined), and 2024 baselines.

set -e
cd "$(dirname "$0")/.."

CONFIG="configs/paderborn.yaml"

echo "=== Paderborn Experiments ==="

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
python src/train.py --config $CONFIG --model lmtfnet \
    --model_variant A1 --loss_variant L1 --exp same_condition

# ---- Cross-condition experiments ----
echo ""
echo "--- [Cross-condition] All models ---"
for EXP in cross_speed cross_load cross_force cross_combined; do
    for MODEL in mscnn eca1d transformer1d convnext1d; do
        echo "  $MODEL / $EXP ..."
        python src/train.py --config $CONFIG --model $MODEL \
            --model_variant full --loss_variant L1 --exp $EXP
    done
    # LMTFNet-SC
    python src/train.py --config $CONFIG --model lmtfnet \
        --model_variant A1 --loss_variant L1 --exp $EXP
done

echo ""
echo "=== Paderborn experiments done ==="
