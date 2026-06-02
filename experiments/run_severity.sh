#!/bin/bash
# Run the CWRU fault severity check reported in the paper (0.007 and 0.014 inch).

set -e
cd "$(dirname "$0")/.."

CONFIG="configs/cwru_severity.yaml"

echo "=== CWRU Severity Experiments ==="

for SEV in 0.007 0.014; do
    echo ""
    echo "========== Severity: ${SEV} inch =========="

    # Same-protocol references used in the paper severity table.
    for MODEL in cnn1d mscnn transformer1d; do
        echo "  $MODEL / cross_condition_D / severity=$SEV ..."
        python src/train.py --config $CONFIG --model $MODEL \
            --model_variant full --loss_variant L1 \
            --exp cross_condition_D --severity $SEV
    done

    echo "  lmtfnet A1 / cross_condition_D / severity=$SEV ..."
    python src/train.py --config $CONFIG --model lmtfnet \
        --model_variant A1 --loss_variant L1 \
        --exp cross_condition_D --severity $SEV
done

echo ""
echo "=== Severity experiments done ==="
