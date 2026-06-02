#!/bin/bash
# Run LMTFNet ablation study on CWRU.
# Architecture ablation (Part A) + Loss ablation (Part B).

set -e
cd "$(dirname "$0")/.."

CONFIG="configs/cwru.yaml"
EXP_ARCH="cross_condition_D"   # use Exp 2D for ablation
EXP_LOSS="cross_condition_D"

echo "=== LMTFNet Ablation Study — Part A (Architecture) ==="

# A1: single-scale std conv, no freq branch, CE only
echo "--- A1: single-scale std-conv, no freq branch ---"
python src/train.py --config $CONFIG --model lmtfnet \
                --model_variant A1 --loss_variant L1 --exp $EXP_ARCH

# A2: multi-scale std conv, no freq branch, CE only
echo "--- A2: multi-scale std-conv, no freq branch ---"
python src/train.py --config $CONFIG --model lmtfnet \
                --model_variant A2 --loss_variant L1 --exp $EXP_ARCH

# A3: multi-scale DSConv, no freq branch, CE only
echo "--- A3: multi-scale DSConv, no freq branch ---"
python src/train.py --config $CONFIG --model lmtfnet \
                --model_variant A3 --loss_variant L1 --exp $EXP_ARCH

# A4/Full: full LMTFNet, CE only (architecture complete, no extra loss)
echo "--- A4: full LMTFNet, CE only ---"
python src/train.py --config $CONFIG --model lmtfnet \
                --model_variant full --loss_variant L1 --exp $EXP_ARCH

echo ""
echo "=== LMTFNet Ablation Study — Part B (Loss Function) ==="

# L1: CE only
echo "--- L1: CE only ---"
python src/train.py --config $CONFIG --model lmtfnet \
                --model_variant full --loss_variant L1 --exp $EXP_LOSS

# L2: CE + Center Loss
echo "--- L2: CE + Center Loss ---"
python src/train.py --config $CONFIG --model lmtfnet \
                --model_variant full --loss_variant L2 --exp $EXP_LOSS

# L3: CE + MMD
echo "--- L3: CE + MMD ---"
python src/train.py --config $CONFIG --model lmtfnet \
                --model_variant full --loss_variant L3 --exp $EXP_LOSS

# L4: Full (CE + Center + MMD)
echo "--- L4: CE + Center + MMD (full) ---"
python src/train.py --config $CONFIG --model lmtfnet \
                --model_variant full --loss_variant L4 --exp $EXP_LOSS

echo ""
echo "=== Proposed model — all cross-condition runs ==="

for EXP in cross_condition_A cross_condition_B cross_condition_C cross_condition_D; do
    echo "--- LMTFNet full, L4, $EXP ---"
    python src/train.py --config $CONFIG --model lmtfnet \
                    --model_variant full --loss_variant L4 --exp $EXP
done

echo ""
echo "=== All proposed model runs done ==="
