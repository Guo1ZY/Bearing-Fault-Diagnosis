#!/bin/bash
# Train all models with noise augmentation (SNR 0-20 dB random),
# then run SNR sweep evaluation to build the noise robustness table.
set -e
cd "$(dirname "$0")/.."
CONFIG="configs/cwru.yaml"

echo "=== Training with noise augmentation (same_condition) ==="
for MODEL in cnn1d wdcnn mscnn dsconv; do
    echo "--- $MODEL ---"
    python src/train.py --config $CONFIG --model $MODEL \
        --model_variant full --loss_variant L1 --exp same_condition
done

echo "--- lmtfnet full L4 ---"
python src/train.py --config $CONFIG --model lmtfnet \
    --model_variant full --loss_variant L4 --exp same_condition

echo ""
echo "=== SNR sweep evaluation ==="
python src/noise_eval.py --config $CONFIG

echo ""
echo "=== Done. Results in results/tables/noise_robustness.json ==="
