#!/bin/bash
# Noise robustness experiment.
# Trains on clean data (same_condition), evaluates at SNR = {10, 5, 0, -5} dB.

set -e
cd "$(dirname "$0")/.."

CONFIG="configs/cwru.yaml"

echo "=== Noise Robustness Experiments ==="

# Proposed model
echo "--- LMTFNet full, L4, same_condition (noise eval) ---"
python src/train.py --config $CONFIG --model lmtfnet \
                --model_variant full --loss_variant L4 --exp same_condition

# Baselines
for MODEL in cnn1d wdcnn mscnn dsconv; do
    echo "--- $MODEL, same_condition (noise eval) ---"
    python src/train.py --config $CONFIG --model $MODEL \
                    --model_variant full --loss_variant L1 --exp same_condition
done

echo ""
echo "=== Running noise sweep evaluations ==="

# Use evaluate.py with --noise_sweep to generate per-SNR results
for CKPT_PATTERN in results/checkpoints/*same_condition_best.pt; do
    if [ ! -f "$CKPT_PATTERN" ]; then
        echo "[skip] No checkpoint found: $CKPT_PATTERN"
        continue
    fi

    BASENAME=$(basename "$CKPT_PATTERN" _best.pt)
    MODEL=$(echo $BASENAME | cut -d_ -f1)
    VARIANT=$(echo $BASENAME | cut -d_ -f2)

    echo "--- Noise sweep for $BASENAME ---"
    python src/evaluate.py --config $CONFIG \
                       --checkpoint "$CKPT_PATTERN" \
                       --model $MODEL \
                       --model_variant $VARIANT \
                       --exp noise_robustness \
                       --noise_sweep
done

echo ""
echo "=== Noise experiments done. Generate figures with: ==="
echo "    python visualization.py --results_dir ../results/"
