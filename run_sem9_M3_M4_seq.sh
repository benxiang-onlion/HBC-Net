#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="/code/hbcnet/log/train_runs"
mkdir -p "$LOG_DIR"

export nnUNet_raw=/code/hbcnet/data/nnUNet_raw
export nnUNet_preprocessed=/code/hbcnet/data/nnUNet_preprocessed
export nnUNet_results=/code/hbcnet/data/nnUNet_results

export PYTHONPATH=/code/hbcnet/codes/U-Mamba/umamba:$PYTHONPATH

export HBC_ENCODING_MODE=semantic_9bit_total_seg
export HBC_SEMANTIC9_CODEBOOK=/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json

export HBC_ENCODER_TYPE=umamba_enc
export HBC_FORCE_6_STAGES=1
export HBC_REQUIRED_ENCODER_STAGES=6
export HBC_BASE_CHANNELS=16
export HBC_USE_AMP=1
export HBC_DISABLE_LR_MIRRORING=1

export HBC_INITIAL_LR=1e-3
export HBC_LAMBDA_ROOT=1.0
export HBC_LAMBDA_GROUP=1.0
export HBC_LAMBDA_INNER=1.0
export HBC_GRAD_CLIP=5.0

export HBC_PROGRESSIVE_TRAINING=1
export HBC_PROGRESSIVE_SCHEDULE="root:10:3e-4;group:40:2e-4;inner:50:1e-4;joint:250:5e-5"

export HBC_NUM_EPOCHS=250
export HBC_NUM_ITERATIONS_PER_EPOCH=100
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=10
export HBC_SAVE_EVERY=25

export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=128,160,160

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HBC_NET_PARA_LOG_DIR=/code/hbcnet/log/net_para

# export CUDA_VISIBLE_DEVICES=0

export HBC_BINARY_VAL_NODE_MASK=foreground
unset HBC_BINARY_VAL_MAX_CASES

run_train () {
    local trainer="$1"
    local tag="$2"
    local ts
    ts="$(date '+%Y%m%d_%H%M%S')"

    echo "[$(date)] Starting ${tag} with trainer ${trainer}"

    nnUNetv2_train 401 3d_fullres 0 -tr "${trainer}" --c \
        > "${LOG_DIR}/totalseg301_sem9_${tag}_144_fold0_progressive_${ts}.log" 2>&1

    echo "[$(date)] Finished ${tag}"
}

run_train nnUNetTrainerHBCSem9AblationM3 M3
run_train nnUNetTrainerHBCSem9AblationM4 M4

echo "[$(date)] All runs finished."
