#!/bin/bash
# Run 2024-era baselines on all three datasets.

set -e
cd "$(dirname "$0")/.."

echo "=== 2024-Era Baseline Experiments ==="

# ---- CWRU ----
echo ""
echo "========== CWRU =========="
CONFIG="configs/cwru.yaml"
for MODEL in eca1d transformer1d convnext1d; do
    for EXP in same_condition cross_condition_A cross_condition_B cross_condition_C cross_condition_D; do
        echo "  $MODEL / $EXP ..."
        python src/train.py --config $CONFIG --model $MODEL \
            --model_variant full --loss_variant L1 --exp $EXP
    done
done

# ---- MFPT ----
echo ""
echo "========== MFPT =========="
CONFIG="configs/mfpt.yaml"
for MODEL in eca1d transformer1d convnext1d; do
    for EXP in same_condition cross_load_A cross_load_B; do
        echo "  $MODEL / $EXP ..."
        python src/train.py --config $CONFIG --model $MODEL \
            --model_variant full --loss_variant L1 --exp $EXP
    done
done

# ---- Paderborn ----
echo ""
echo "========== Paderborn =========="
CONFIG="configs/paderborn.yaml"
for MODEL in eca1d transformer1d convnext1d; do
    for EXP in same_condition cross_speed cross_load cross_force cross_combined; do
        echo "  $MODEL / $EXP ..."
        python src/train.py --config $CONFIG --model $MODEL \
            --model_variant full --loss_variant L1 --exp $EXP
    done
done

echo ""
echo "=== 2024 baselines done ==="
