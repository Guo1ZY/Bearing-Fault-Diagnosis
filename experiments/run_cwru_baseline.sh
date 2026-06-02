#!/bin/bash
# Run all baseline models on CWRU cross-condition Exp 2D and same-condition.
# Results saved to results/tables/*.json

set -e
cd "$(dirname "$0")/.."

CONFIG="configs/cwru.yaml"

echo "=== Running CWRU Baselines ==="

for MODEL in cnn1d wdcnn mscnn dsconv; do
    echo ""
    echo "--- Model: $MODEL | Exp: same_condition ---"
    python src/train.py --config $CONFIG --model $MODEL \
                    --model_variant full --loss_variant L1 \
                    --exp same_condition

    echo ""
    echo "--- Model: $MODEL | Exp: cross_condition_D ---"
    python src/train.py --config $CONFIG --model $MODEL \
                    --model_variant full --loss_variant L1 \
                    --exp cross_condition_D

    echo ""
    echo "--- Model: $MODEL | Exp: cross_condition_A ---"
    python src/train.py --config $CONFIG --model $MODEL \
                    --model_variant full --loss_variant L1 \
                    --exp cross_condition_A

    echo ""
    echo "--- Model: $MODEL | Exp: cross_condition_B ---"
    python src/train.py --config $CONFIG --model $MODEL \
                    --model_variant full --loss_variant L1 \
                    --exp cross_condition_B

    echo ""
    echo "--- Model: $MODEL | Exp: cross_condition_C ---"
    python src/train.py --config $CONFIG --model $MODEL \
                    --model_variant full --loss_variant L1 \
                    --exp cross_condition_C
done

echo ""
echo "=== All baselines done ==="
