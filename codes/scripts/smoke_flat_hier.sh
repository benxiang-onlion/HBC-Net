#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Flat-Hier smoke test
#
# Purpose:
#   - Dataset401_TotalSegmentator117
#   - HBC semantic-9 hierarchy
#   - Flat-Hier final 118-class categorical head
#   - FORCE exactly 6 encoder stages
#   - joint training from iteration 1
#   - short smoke test: 1 epoch, 5 train iterations, 2 val iterations
# ============================================================


# ============================================================
# 0. nnU-Net roots
#
# IMPORTANT:
# nnUNet_preprocessed must point to the ROOT containing
# Dataset401_TotalSegmentator117, NOT directly to
# nnUNetPlans_3d_fullres.
# ============================================================

export nnUNet_raw="/code/hbcnet/data/nnUNet_raw"
export nnUNet_preprocessed="/code/hbcnet/data/nnUNet_preprocessed"
export nnUNet_results="/code/hbcnet/data/nnUNet_results"

mkdir -p "${nnUNet_results}"


# ============================================================
# 1. Dataset
# ============================================================

DATASET_NAME="Dataset401_TotalSegmentator117"

DATASET_RAW_DIR="${nnUNet_raw}/${DATASET_NAME}"
DATASET_PREPROCESSED_DIR="${nnUNet_preprocessed}/${DATASET_NAME}"
CONFIG_PREPROCESSED_DIR="${DATASET_PREPROCESSED_DIR}/nnUNetPlans_3d_fullres"


# ============================================================
# 2. Semantic-9 codebook
# ============================================================

export HBC_SEMANTIC9_CODEBOOK="/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json"


# ============================================================
# 3. HBC model/training configuration
# ============================================================

export HBC_ENCODING_MODE="semantic_9bit_total_seg"
export HBC_ENCODER_TYPE="umamba_enc"

# ------------------------------------------------------------
# Manual patch/batch override
# ------------------------------------------------------------

export HBC_PATCH_SIZE="128,160,160"
export HBC_BATCH_SIZE=1


# ------------------------------------------------------------
# Smoke-test training length
# ------------------------------------------------------------

export HBC_NUM_EPOCHS=1
export HBC_NUM_ITERATIONS_PER_EPOCH=5
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=2

export HBC_SAVE_EVERY=25


# ------------------------------------------------------------
# Progressive training
#
# Start directly in joint mode so the complete hierarchy,
# including the 118-way categorical head/loss/gradient path,
# is exercised immediately.
# ------------------------------------------------------------

export HBC_PROGRESSIVE_TRAINING=1
export HBC_PROGRESSIVE_SCHEDULE='joint:1:5e-5'


# ------------------------------------------------------------
# Loss weights
# ------------------------------------------------------------

export HBC_LAMBDA_ROOT=1.0
export HBC_LAMBDA_GROUP=1.0
export HBC_LAMBDA_INNER=1.0


# ------------------------------------------------------------
# Disable LR mirroring for semantic left/right structures
# ------------------------------------------------------------

export HBC_DISABLE_LR_MIRRORING=1


# ============================================================
# 4. HARD REQUIREMENT: exactly 6 encoder stages
#
# DO NOT REMOVE.
#
# nnUNetTrainerFlatHier.py is expected to contain the runtime
# 6-stage configuration fix that converts the nnU-Net plans to:
#
#   encoder stages: 6
#   decoder stages: 5
#
# For patch 128x160x160 the expected feature-map sizes are:
#
#   128 x 160 x 160
#    64 x  80 x  80
#    32 x  40 x  40
#    16 x  20 x  20
#     8 x  10 x  10
#     4 x   5 x   5
# ============================================================

export HBC_FORCE_6_STAGES=1
export HBC_REQUIRED_ENCODER_STAGES=6


# ============================================================
# 5. Optimizer/runtime
# ============================================================

export HBC_WEIGHT_DECAY="${HBC_WEIGHT_DECAY:-3e-5}"
export HBC_USE_AMP=1
export HBC_GRAD_CLIP="${HBC_GRAD_CLIP:-5.0}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"


# ============================================================
# 6. Custom Flat-Hier trainer
# ============================================================

TRAINER_NAME="nnUNetTrainerFlatHier"

TRAINER_FILE="/code/hbcnet/codes/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer/nnUNetTrainerFlatHier.py"

NNUNET_PACKAGE_ROOT="/code/hbcnet/codes/U-Mamba/umamba"

export nnUNet_extTrainer="$(dirname "${TRAINER_FILE}")"

# Ensure that THIS U-Mamba/nnU-Net tree has priority over the old
# /code/tooth_seg_1/code/nnUNet tree.
export PYTHONPATH="${NNUNET_PACKAGE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"


# ============================================================
# 7. Sanity checks
# ============================================================

echo
echo "============================================================"
echo "HBC FlatHier smoke-test configuration"
echo "============================================================"

echo
echo "[nnU-Net roots]"
echo "nnUNet_raw:"
echo "  ${nnUNet_raw}"
echo
echo "nnUNet_preprocessed:"
echo "  ${nnUNet_preprocessed}"
echo
echo "nnUNet_results:"
echo "  ${nnUNet_results}"

echo
echo "[Dataset]"
echo "dataset name:"
echo "  ${DATASET_NAME}"
echo
echo "raw dataset:"
echo "  ${DATASET_RAW_DIR}"
echo
echo "preprocessed dataset:"
echo "  ${DATASET_PREPROCESSED_DIR}"
echo
echo "3d_fullres data:"
echo "  ${CONFIG_PREPROCESSED_DIR}"

echo
echo "[HBC]"
echo "codebook:"
echo "  ${HBC_SEMANTIC9_CODEBOOK}"
echo
echo "encoding mode:"
echo "  ${HBC_ENCODING_MODE}"
echo
echo "encoder:"
echo "  ${HBC_ENCODER_TYPE}"
echo
echo "patch size:"
echo "  ${HBC_PATCH_SIZE}"
echo
echo "batch size:"
echo "  ${HBC_BATCH_SIZE}"
echo
echo "force 6 stages:"
echo "  ${HBC_FORCE_6_STAGES}"
echo
echo "required encoder stages:"
echo "  ${HBC_REQUIRED_ENCODER_STAGES}"

echo
echo "[Trainer]"
echo "trainer name:"
echo "  ${TRAINER_NAME}"
echo
echo "trainer file:"
echo "  ${TRAINER_FILE}"
echo
echo "nnUNet_extTrainer:"
echo "  ${nnUNet_extTrainer}"
echo
echo "nnU-Net package root:"
echo "  ${NNUNET_PACKAGE_ROOT}"
echo
echo "nnUNetv2_train executable:"
echo "  $(command -v nnUNetv2_train || true)"

echo
echo "============================================================"
echo


# ============================================================
# 8. Validate required files/directories
# ============================================================

if [[ ! -f "${HBC_SEMANTIC9_CODEBOOK}" ]]; then
    echo "ERROR: semantic-9 codebook not found:"
    echo "  ${HBC_SEMANTIC9_CODEBOOK}"
    exit 1
fi


if [[ ! -f "${TRAINER_FILE}" ]]; then
    echo "ERROR: Flat-Hier trainer not found:"
    echo "  ${TRAINER_FILE}"
    exit 1
fi


if [[ ! -d "${DATASET_PREPROCESSED_DIR}" ]]; then
    echo "ERROR: preprocessed dataset directory not found:"
    echo "  ${DATASET_PREPROCESSED_DIR}"
    exit 1
fi


if [[ ! -f "${DATASET_PREPROCESSED_DIR}/dataset.json" ]]; then
    echo "ERROR: dataset.json not found:"
    echo "  ${DATASET_PREPROCESSED_DIR}/dataset.json"
    exit 1
fi


if [[ ! -f "${DATASET_PREPROCESSED_DIR}/nnUNetPlans.json" ]]; then
    echo "ERROR: nnUNetPlans.json not found:"
    echo "  ${DATASET_PREPROCESSED_DIR}/nnUNetPlans.json"
    exit 1
fi


if [[ ! -d "${CONFIG_PREPROCESSED_DIR}" ]]; then
    echo "ERROR: nnUNetPlans_3d_fullres directory not found:"
    echo "  ${CONFIG_PREPROCESSED_DIR}"
    exit 1
fi


if ! command -v nnUNetv2_train >/dev/null 2>&1; then
    echo "ERROR: nnUNetv2_train not found in PATH"
    exit 1
fi


# ============================================================
# 9. Show a few preprocessed cases
#
# This helps verify that we are loading TotalSegmentator117
# rather than the old ToothFairy dataset.
# ============================================================

echo
echo "============================================================"
echo "Checking preprocessed cases"
echo "============================================================"

CASE_COUNT="$(
    find "${CONFIG_PREPROCESSED_DIR}" \
        -maxdepth 1 \
        -type f \
        \( -name '*.npz' -o -name '*.npy' \) \
        | wc -l
)"

echo "Found ${CASE_COUNT} .npz/.npy files in:"
echo "  ${CONFIG_PREPROCESSED_DIR}"
echo

echo "Example files:"
find "${CONFIG_PREPROCESSED_DIR}" \
    -maxdepth 1 \
    -type f \
    \( -name '*.npz' -o -name '*.npy' \) \
    | sort \
    | head -n 10 || true

echo
echo "============================================================"


if [[ "${CASE_COUNT}" -eq 0 ]]; then
    echo
    echo "ERROR: no preprocessed .npz/.npy cases were found."
    echo
    echo "Expected files under:"
    echo "  ${CONFIG_PREPROCESSED_DIR}"
    echo
    exit 1
fi


# ============================================================
# 10. Final environment check
# ============================================================

echo
echo "============================================================"
echo "Final training environment"
echo "============================================================"

echo "Dataset:"
echo "  ${DATASET_NAME}"

echo
echo "Trainer:"
echo "  ${TRAINER_NAME}"

echo
echo "Training executable:"
echo "  $(command -v nnUNetv2_train)"

echo
echo "Expected dataset source:"
echo "  ${CONFIG_PREPROCESSED_DIR}"

echo
echo "Expected 6-stage feature maps for patch 128x160x160:"
echo "  stage 0: 128 x 160 x 160"
echo "  stage 1:  64 x  80 x  80"
echo "  stage 2:  32 x  40 x  40"
echo "  stage 3:  16 x  20 x  20"
echo "  stage 4:   8 x  10 x  10"
echo "  stage 5:   4 x   5 x   5"

echo
echo "Smoke-test iterations:"
echo "  epochs:           ${HBC_NUM_EPOCHS}"
echo "  train/epoch:      ${HBC_NUM_ITERATIONS_PER_EPOCH}"
echo "  validation/epoch: ${HBC_NUM_VAL_ITERATIONS_PER_EPOCH}"

echo
echo "============================================================"
echo


# ============================================================
# 11. Run training
#
# Use the FULL dataset name rather than numeric ID 401.
#
# This is intentional because this environment previously had:
#
#   Dataset401_ToothFairy3_heatmap_04
#
# associated with the same numeric dataset ID.
# ============================================================

nnUNetv2_train \
    Dataset401_TotalSegmentator117 \
    3d_fullres \
    0 \
    -tr "${TRAINER_NAME}"