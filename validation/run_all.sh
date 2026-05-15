#!/bin/bash
set -e

echo "=========================================="
echo "  TVBUST — Model Degeneracy Validation"
echo "=========================================="
echo ""

WORKSPACE=/workspace
TVBII_BIN=$WORKSPACE/build/tvbii_large
PARAM_FILE=$WORKSPACE/validation/config/param_set_10node.txt
INPUT_DIR=$WORKSPACE/input
SUBJECT_ID=synth01
RESULTS_DIR=$WORKSPACE/output

# Step 0: Setup directories
mkdir -p $INPUT_DIR $RESULTS_DIR

# Step 1: Generate synthetic data
echo "[Step 1/4] Generating synthetic SC/FC data..."
python3 $WORKSPACE/validation/generate_synthetic_data.py \
    --output-dir $INPUT_DIR \
    --subject-id $SUBJECT_ID \
    --n-nodes 10 \
    --noise-level 0.3 \
    --seed 42
echo ""

# Step 2: Grid sweep (LRE × FFI parameter space)
echo "[Step 2/4] Running grid sweep over (LRE, FFI) space..."
python3 $WORKSPACE/validation/grid_sweep.py \
    --tvbii-bin $TVBII_BIN \
    --param-file $PARAM_FILE \
    --input-dir $INPUT_DIR \
    --subject-id $SUBJECT_ID \
    --lre-min 0.0 --lre-max 2.0 --lre-steps 10 \
    --ffi-min 0.0 --ffi-max 2.0 --ffi-steps 10 \
    --bold-cc-len 40 \
    --ji-val 1.0 \
    --output $RESULTS_DIR/grid_sweep.csv \
    --timeout 120
echo ""

# Step 3: Multi-init convergence analysis
echo "[Step 3/4] Running multi-initialisation analysis..."
python3 $WORKSPACE/validation/multi_init.py \
    --tvbii-bin $TVBII_BIN \
    --param-file $PARAM_FILE \
    --input-dir $INPUT_DIR \
    --subject-id $SUBJECT_ID \
    --n-init 15 \
    --eta 0.001 \
    --bold-cc-len 40 \
    --init-spread 0.5 \
    --ji-val 1.0 \
    --output $RESULTS_DIR/multi_init.csv \
    --timeout 300
echo ""

# Step 4: SC shuffle control
echo "[Step 4/4] Running SC shuffle control..."
python3 $WORKSPACE/validation/sc_shuffle.py \
    --tvbii-bin $TVBII_BIN \
    --param-file $PARAM_FILE \
    --input-dir $INPUT_DIR \
    --subject-id $SUBJECT_ID \
    --n-shuffles 5 \
    --bold-cc-len 40 \
    --eta-online 0.001 \
    --output $RESULTS_DIR/sc_shuffle.csv \
    --timeout 120
echo ""

# Step 5: Generate analysis report and figures
echo "[Final] Generating analysis report..."
python3 $WORKSPACE/validation/analyze_results.py \
    --grid-sweep $RESULTS_DIR/grid_sweep.csv \
    --multi-init $RESULTS_DIR/multi_init.csv \
    --sc-shuffle $RESULTS_DIR/sc_shuffle.csv \
    --output-dir $RESULTS_DIR/figures
echo ""

echo "=========================================="
echo "  Validation complete!"
echo "  Results: $RESULTS_DIR/"
echo "  Figures: $RESULTS_DIR/figures/"
echo "=========================================="
