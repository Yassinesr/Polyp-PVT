#!/bin/bash
# Select best checkpoint on ValidationDataset for each seed
# Evaluates last.pth, PolypPVT.pth, PolypPVT_indomain.pth on ValidationDataset

set -e

ARMS="PVT_FLIP1 PRANETV2_FLIP1"
SEEDS="1 2 3 4 5 6"
VAL_PATH="./dataset/ValidationDataset"

echo "=================================================="
echo "Validation-Based Checkpoint Selection"
echo "=================================================="
echo "Validation dataset: $VAL_PATH"
echo ""

# Output file
OUTPUT="validation_checkpoint_selection.txt"
echo "Validation-Based Checkpoint Selection" > $OUTPUT
echo "Date: $(date)" >> $OUTPUT
echo "Validation dataset: $VAL_PATH" >> $OUTPUT
echo "" >> $OUTPUT

for ARM in $ARMS; do
    echo ""
    echo "=================================================="
    echo "$ARM"
    echo "=================================================="

    # Determine host
    if [[ "$ARM" == *"PRANET"* ]]; then
        HOST="pranetv2"
    else
        HOST="polyppvt"
    fi

    for SEED in $SEEDS; do
        ARM_NAME="${ARM}_s${SEED}"
        CKPT_DIR="./model_pth/$ARM_NAME"

        if [ ! -d "$CKPT_DIR" ]; then
            echo "  WARNING: $CKPT_DIR not found"
            continue
        fi

        echo ""
        echo "$ARM_NAME:"

        # Find available checkpoints
        CHECKPOINTS=()
        if [ -f "$CKPT_DIR/last.pth" ]; then
            CHECKPOINTS+=("last.pth")
        fi
        if [ -f "$CKPT_DIR/PolypPVT.pth" ]; then
            CHECKPOINTS+=("PolypPVT.pth")
        fi
        if [ -f "$CKPT_DIR/PolypPVT_indomain.pth" ]; then
            CHECKPOINTS+=("PolypPVT_indomain.pth")
        fi

        if [ ${#CHECKPOINTS[@]} -eq 0 ]; then
            echo "  ERROR: No checkpoints found"
            continue
        fi

        # Evaluate each checkpoint
        BEST_NAME=""
        BEST_DICE=0

        for CKPT in "${CHECKPOINTS[@]}"; do
            echo "  Evaluating $CKPT..."

            # Use eval_dice.py on validation set
            CKPT_PATH="$CKPT_DIR/$CKPT"

            # Run evaluation (suppress detailed output, capture only meanDic)
            DICE=$(python eval_dice.py \
                --pth_path "$CKPT_PATH" \
                --host "$HOST" \
                --data_path "$VAL_PATH" \
                2>/dev/null | grep -A 1 "mean" | tail -1 | awk '{print $NF}' || echo "0")

            echo "    ValidationDice: $DICE"

            # Compare (bash float comparison via bc or awk)
            if (( $(echo "$DICE > $BEST_DICE" | bc -l) )); then
                BEST_DICE=$DICE
                BEST_NAME=$CKPT
            fi
        done

        echo "  -> SELECTED: $BEST_NAME (ValidationDice: $BEST_DICE)"

        # Create symlink
        SYMLINK="$CKPT_DIR/PolypPVT_val.pth"

        if [ -L "$SYMLINK" ]; then
            rm "$SYMLINK"
        elif [ -e "$SYMLINK" ]; then
            echo "  WARNING: $SYMLINK exists and is not a symlink, skipping"
            continue
        fi

        ln -s "$BEST_NAME" "$SYMLINK"
        echo "  Created: PolypPVT_val.pth -> $BEST_NAME"

        # Record in output
        printf "%-25s %-30s %8s\n" "$ARM_NAME" "$BEST_NAME" "$BEST_DICE" >> $OUTPUT
    done
done

echo ""
echo "=================================================="
echo "Complete! Summary saved to: $OUTPUT"
echo "=================================================="
cat $OUTPUT
