#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Flat-Hier formal experiment
# Dataset401_TotalSegmentator117
# 1000 epochs
# 6-stage U-Mamba
# 118-class categorical final head
# ============================================================


# ============================================================
# 1. nnU-Net paths
# ============================================================

export nnUNet_raw="/code/hbcnet/data/nnUNet_raw"
export nnUNet_preprocessed="/code/hbcnet/data/nnUNet_preprocessed"

# Keep formal experiment separate from smoke-test outputs.
export nnUNet_results="/code/hbcnet/data/nnUNet_results_flat_hier_formal"

mkdir -p "${nnUNet_results}"


# ============================================================
# 2. Dataset
# ============================================================

DATASET_NAME="Dataset401_TotalSegmentator117"

DATASET_DIR="${nnUNet_preprocessed}/${DATASET_NAME}"
CONFIG_DIR="${DATASET_DIR}/nnUNetPlans_3d_fullres"


# ============================================================
# 3. HBC semantic hierarchy
# ============================================================

export HBC_SEMANTIC9_CODEBOOK="/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json"

export HBC_ENCODING_MODE="semantic_9bit_total_seg"
export HBC_ENCODER_TYPE="umamba_enc"


# ============================================================
# 4. Architecture
# ============================================================

export HBC_PATCH_SIZE="128,160,160"

# Flat-Hier 118-class head requires batch=1 on current GPU.
# For strict ablation, train HBC-Full with the same batch size.
export HBC_BATCH_SIZE=1

# Hard architectural requirement
export HBC_FORCE_6_STAGES=1
export HBC_REQUIRED_ENCODER_STAGES=6


# ============================================================
# 5. Formal training length
# ============================================================

export HBC_NUM_EPOCHS=1000
export HBC_NUM_ITERATIONS_PER_EPOCH=50
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=20

export HBC_SAVE_EVERY=25


# ============================================================
# 6. Progressive training
#
# IMPORTANT:
# This must be EXACTLY the same schedule as HBC-Full.
#
# If your final HBC-Full experiment uses another schedule,
# replace this line with that exact schedule.
# ============================================================

export HBC_PROGRESSIVE_TRAINING=1

export HBC_PROGRESSIVE_SCHEDULE='root:10:1e-3;group:40:5e-4;inner:100:3e-4;joint:250:1e-4'


# ============================================================
# 7. Loss weights
# ============================================================

export HBC_LAMBDA_ROOT=1.0
export HBC_LAMBDA_GROUP=1.0
export HBC_LAMBDA_INNER=1.0


# ============================================================
# 8. Augmentation
# ============================================================

# Semantic TotalSegmentator labels are left/right sensitive.
export HBC_DISABLE_LR_MIRRORING=1


# ============================================================
# 9. Optimizer/runtime
# ============================================================

export HBC_WEIGHT_DECAY=3e-5

# Needed for 118-class Flat-Hier memory usage.
export HBC_USE_AMP=1

export HBC_GRAD_CLIP=5.0

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"


# ============================================================
# 10. Full 118-class validation
# ============================================================

# Never skip formal validation.
unset HBC_FLATHIER_SKIP_FULL_VALIDATION || true

# IMPORTANT:
# Smoke test used 2 cases.
# Formal experiment must use ALL validation cases.
unset HBC_FLATHIER_VAL_MAX_CASES || true

# 118-channel sliding-window accumulation is large.
# Keep accumulation/export off GPU.
export HBC_FLATHIER_VAL_ON_DEVICE=0

export HBC_FLATHIER_VAL_TILE_STEP=0.5


# ============================================================
# 11. Custom trainer
# ============================================================

TRAINER_NAME="nnUNetTrainerFlatHier"

TRAINER_FILE="/code/hbcnet/codes/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer/nnUNetTrainerFlatHier.py"

NNUNET_PACKAGE_ROOT="/code/hbcnet/codes/U-Mamba/umamba"

export nnUNet_extTrainer="$(dirname "${TRAINER_FILE}")"

export PYTHONPATH="${NNUNET_PACKAGE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"


# ============================================================
# 12. Preflight checks
# ============================================================

[[ -f "${TRAINER_FILE}" ]] || {
    echo "ERROR: trainer not found:"
    echo "  ${TRAINER_FILE}"
    exit 1
}

[[ -f "${HBC_SEMANTIC9_CODEBOOK}" ]] || {
    echo "ERROR: codebook not found:"
    echo "  ${HBC_SEMANTIC9_CODEBOOK}"
    exit 1
}

[[ -f "${DATASET_DIR}/dataset.json" ]] || {
    echo "ERROR: dataset.json not found"
    exit 1
}

[[ -f "${DATASET_DIR}/nnUNetPlans.json" ]] || {
    echo "ERROR: nnUNetPlans.json not found"
    exit 1
}

[[ -d "${CONFIG_DIR}" ]] || {
    echo "ERROR: preprocessed 3d_fullres directory not found"
    exit 1
}


# ============================================================
# 13. Print formal experiment configuration
# ============================================================

echo
echo "============================================================"
echo "FLAT-HIER FORMAL EXPERIMENT"
echo "============================================================"
echo "dataset:          ${DATASET_NAME}"
echo "trainer:          ${TRAINER_NAME}"
echo "epochs:           ${HBC_NUM_EPOCHS}"
echo "train iter/epoch: ${HBC_NUM_ITERATIONS_PER_EPOCH}"
echo "val iter/epoch:   ${HBC_NUM_VAL_ITERATIONS_PER_EPOCH}"
echo "patch:            ${HBC_PATCH_SIZE}"
echo "batch:            ${HBC_BATCH_SIZE}"
echo "6 stages:         ${HBC_REQUIRED_ENCODER_STAGES}"
echo "AMP:              ${HBC_USE_AMP}"
echo "schedule:         ${HBC_PROGRESSIVE_SCHEDULE}"
echo "results:"
echo "  ${nnUNet_results}"
echo
echo "Full validation:"
echo "  ALL fold-0 validation cases"
echo "  118 categorical classes"
echo "  tile step = ${HBC_FLATHIER_VAL_TILE_STEP}"
echo "============================================================"
echo


# ============================================================
# 14. Train
# ============================================================

nnUNetv2_train \
    Dataset401_TotalSegmentator117 \
    3d_fullres \
    0 \
    -tr "${TRAINER_NAME}"