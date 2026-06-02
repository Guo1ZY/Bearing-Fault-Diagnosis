#!/bin/bash
# Run fault severity experiments on CWRU (0.007, 0.014, 0.021 inch).

set -e
cd "$(dirname "$0")/.."

CONFIG="configs/cwru_severity.yaml"

echo "=== CWRU Severity Experiments ==="

for SEV in 0.007 0.014 0.021; do
    echo ""
    echo "========== Severity: ${SEV} inch =========="

    # Baselines
    for MODEL in cnn1d mscnn eca1d; do
        echo "  $MODEL / cross_condition_D / severity=$SEV ..."
        python src/train.py --config $CONFIG --model $MODEL \
            --model_variant full --loss_variant L1 \
            --exp cross_condition_D --severity $SEV
    done

    # LMTFNet variants
    for VARIANT in A1 A3; do
        echo "  lmtfnet $VARIANT / cross_condition_D / severity=$SEV ..."
        python src/train.py --config $CONFIG --model lmtfnet \
            --model_variant $VARIANT --loss_variant L1 \
            --exp cross_condition_D --severity $SEV
    done

    # Same-condition for reference
    echo "  lmtfnet A1 / same_condition / severity=$SEV ..."
    python src/train.py --config $CONFIG --model lmtfnet \
        --model_variant A1 --loss_variant L1 \
        --exp same_condition --severity $SEV
done

echo ""
echo "=== Severity experiments done ==="
