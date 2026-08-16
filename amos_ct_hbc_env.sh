#!/usr/bin/env bash

export PROJECT_ROOT=/code/hbcnet/codes
export DATA_ROOT=/code/hbcnet/data
export AMOS_SOURCE=/code/hbcnet/data/raw_downloads/amos22_ct_nifti

export nnUNet_raw=/code/hbcnet/data/nnUNet_raw
export nnUNet_preprocessed=/code/hbcnet/data/nnUNet_preprocessed
export nnUNet_results=/code/hbcnet/data/nnUNet_results

export AMOS_DATASET_NAME=Dataset218_AMOS2022_postChallenge_task1
export AMOS_DATASET_DIR=${nnUNet_raw}/${AMOS_DATASET_NAME}

export PYTHONPATH=${PROJECT_ROOT}/U-Mamba/umamba${PYTHONPATH:+:${PYTHONPATH}}

export nnUNet_extTrainer=${PROJECT_ROOT}/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer

export HBC_ENCODING_MODE=semantic_9bit_total_seg

export HBC_SEMANTIC9_CODEBOOK=${PROJECT_ROOT}/configs/amos2022_task1_semantic9_144_gray_codebook.json

export HBC_ENCODER_TYPE=umamba_enc
export HBC_FORCE_6_STAGES=1
export HBC_REQUIRED_ENCODER_STAGES=6
export HBC_BASE_CHANNELS=16

# AMOS 包含左右肾和左右肾上腺，因此禁用左右镜像。
export HBC_DISABLE_LR_MIRRORING=1

export HBC_USE_AMP=1
export HBC_INITIAL_LR=1e-3
export HBC_WEIGHT_DECAY=3e-5
export HBC_LAMBDA_ROOT=1.0
export HBC_LAMBDA_GROUP=1.0
export HBC_LAMBDA_INNER=1.0
export HBC_GRAD_CLIP=5.0

export HBC_PROGRESSIVE_TRAINING=0

export HBC_NUM_EPOCHS=250
export HBC_NUM_ITERATIONS_PER_EPOCH=100
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=10
export HBC_SAVE_EVERY=25

export HBC_PATCH_SIZE=128,160,160
export HBC_BATCH_SIZE=2

export HBC_BINARY_VAL_NODE_MASK=foreground
unset HBC_BINARY_VAL_MAX_CASES

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HBC_NET_PARA_LOG_DIR=/code/hbcnet/log/net_para
