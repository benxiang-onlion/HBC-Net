#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="/code/hbcnet/log/train_runs"
mkdir -p "$LOG_DIR"

TS="$(date '+%Y%m%d_%H%M%S')"

nohup bash -c '
export PYTHONPATH=/code/hbcnet/codes/U-Mamba/umamba:$PYTHONPATH
export HBC_ENCODING_MODE=semantic_8bit
export HBC_SEMANTIC8_CODEBOOK=/code/hbcnet/codes/configs/toothfairy3_semantic8_codebook.json
export HBC_BASE_CHANNELS=16
export HBC_USE_AMP=1
export HBC_DISABLE_LR_MIRRORING=1
export HBC_INITIAL_LR=1e-3
export HBC_LAMBDA_ROOT=1.0
export HBC_LAMBDA_GROUP=1.0
export HBC_LAMBDA_INNER=1.0
export HBC_GRAD_CLIP=5.0
export HBC_PROGRESSIVE_TRAINING=1
export HBC_PROGRESSIVE_SCHEDULE="root:10:1e-3;group:40:5e-4;inner:100:3e-4;joint:250:1e-4"
export HBC_NUM_EPOCHS=400
export HBC_NUM_ITERATIONS_PER_EPOCH=100
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=10
export HBC_SAVE_EVERY=25
export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=128,160,160
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HBC_NET_PARA_LOG_DIR=/code/hbcnet/log/net_para
export CUDA_VISIBLE_DEVICES=0
export HBC_ENCODER_TYPE=umamba_enc
unset HBC_BINARY_VAL_MAX_CASES
export HBC_BINARY_VAL_NODE_MASK=foreground

nnUNetv2_train 301 3d_fullres 2 -tr nnUNetTrainerHBC --c
' > "${LOG_DIR}/fold1_progressive_${TS}.log" 2>&1 < /dev/null &

PID1=$!

echo "Started training jobs:"
echo "Fold 1 PID: ${PID1}"
echo "Logs:"
echo "${LOG_DIR}/fold2_progressive_${TS}.log"



# nohup bash -c '
# export HBC_ENCODING_MODE=semantic_8bit
# export HBC_SEMANTIC8_CODEBOOK=/code/hbcnet/codes/configs/toothfairy3_semantic8_codebook.json
# export HBC_BASE_CHANNELS=16
# export HBC_USE_AMP=1
# export HBC_INITIAL_LR=1e-3
# export HBC_LAMBDA_ROOT=1.0
# export HBC_LAMBDA_GROUP=1.0
# export HBC_LAMBDA_INNER=1.0
# export HBC_GRAD_CLIP=5.0
# export HBC_PROGRESSIVE_TRAINING=0
# export HBC_NUM_EPOCHS=250
# export HBC_NUM_ITERATIONS_PER_EPOCH=100
# export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=10
# export HBC_SAVE_EVERY=25
# export HBC_BATCH_SIZE=2
# export HBC_PATCH_SIZE=128,160,160
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# export HBC_NET_PARA_LOG_DIR=/code/hbcnet/log/net_para
# export CUDA_VISIBLE_DEVICES=1
# export HBC_ENCODER_TYPE=umamba_enc

# nnUNetv2_train 301 3d_fullres 2 -tr nnUNetTrainerHBC
# ' > "${LOG_DIR}/fold2_joint_${TS}.log" 2>&1 < /dev/null &

# PID2=$!

# echo "Fold 2 PID: ${PID2}"
# echo "${LOG_DIR}/fold2_joint_${TS}.log"


LOG_DIR="/code/hbcnet/log/train_runs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"

nohup bash -c '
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
export HBC_PROGRESSIVE_SCHEDULE="root:10:3e-4;group:40:2e-4;inner:50:1e-4;joint:1000:5e-5"

export HBC_NUM_EPOCHS=1000
export HBC_NUM_ITERATIONS_PER_EPOCH=100
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=10
export HBC_SAVE_EVERY=25

export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=128,160,160

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HBC_NET_PARA_LOG_DIR=/code/hbcnet/log/net_para

#export CUDA_VISIBLE_DEVICES=0

export HBC_BINARY_VAL_NODE_MASK=foreground
unset HBC_BINARY_VAL_MAX_CASES

nnUNetv2_train 401 3d_fullres 0 -tr nnUNetTrainerHBCSem9 --c
' > "${LOG_DIR}/totalseg401_sem9_144_fold0_progressive_${TS}.log" 2>&1 < /dev/null &


##
LOG_DIR="/code/hbcnet/log/train_runs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"

nohup bash -c '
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
export HBC_PROGRESSIVE_SCHEDULE="root:10:3e-4;group:40:2e-4;inner:50:1e-4;joint:300:5e-5"

export HBC_NUM_EPOCHS=300
export HBC_NUM_ITERATIONS_PER_EPOCH=100
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=10
export HBC_SAVE_EVERY=25

export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=128,160,160

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HBC_NET_PARA_LOG_DIR=/code/hbcnet/log/net_para

#export CUDA_VISIBLE_DEVICES=0

export HBC_BINARY_VAL_NODE_MASK=foreground
unset HBC_BINARY_VAL_MAX_CASES

nnUNetv2_train 301 3d_fullres all -tr nnUNetTrainerHBCSem9 --c
' > "${LOG_DIR}/totalseg301_sem9_144_fold0_progressive_${TS}.log" 2>&1 < /dev/null &


##
LOG_DIR="/code/hbcnet/log/train_runs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"

nohup bash -c '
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
export HBC_PROGRESSIVE_SCHEDULE="root:10:3e-4;group:40:2e-4;inner:50:1e-4;joint:300:5e-5"

export HBC_NUM_EPOCHS=300
export HBC_NUM_ITERATIONS_PER_EPOCH=100
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=10
export HBC_SAVE_EVERY=25

export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=128,160,160

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HBC_NET_PARA_LOG_DIR=/code/hbcnet/log/net_para

#export CUDA_VISIBLE_DEVICES=0

export HBC_BINARY_VAL_NODE_MASK=foreground
unset HBC_BINARY_VAL_MAX_CASES

nnUNetv2_train 401 3d_fullres 0 -tr nnUNetTrainerHBCSem9AblationM1 --c
' > "${LOG_DIR}/totalseg301_sem9_M1_144_fold0_progressive_${TS}.log" 2>&1 < /dev/null &

##
LOG_DIR="/code/hbcnet/log/train_runs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"

nohup bash -c '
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
export HBC_PROGRESSIVE_SCHEDULE="root:10:3e-4;group:40:2e-4;inner:50:1e-4;joint:300:5e-5"

export HBC_NUM_EPOCHS=300
export HBC_NUM_ITERATIONS_PER_EPOCH=100
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=10
export HBC_SAVE_EVERY=25

export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=128,160,160

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HBC_NET_PARA_LOG_DIR=/code/hbcnet/log/net_para

#export CUDA_VISIBLE_DEVICES=0

export HBC_BINARY_VAL_NODE_MASK=foreground
unset HBC_BINARY_VAL_MAX_CASES

nnUNetv2_train 401 3d_fullres 0 -tr nnUNetTrainerHBCSem9AblationM2 --c
' > "${LOG_DIR}/totalseg301_sem9_M2_144_fold0_progressive_${TS}.log" 2>&1 < /dev/null &


##
LOG_DIR="/code/hbcnet/log/train_runs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"

nohup bash -c '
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

#export CUDA_VISIBLE_DEVICES=0

export HBC_BINARY_VAL_NODE_MASK=foreground
unset HBC_BINARY_VAL_MAX_CASES

nnUNetv2_train 401 3d_fullres 0 -tr nnUNetTrainerHBCSem9AblationM3 --c
' > "${LOG_DIR}/totalseg301_sem9_M3_144_fold0_progressive_${TS}.log" 2>&1 < /dev/null &


##
LOG_DIR="/code/hbcnet/log/train_runs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"

nohup bash -c '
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

#export CUDA_VISIBLE_DEVICES=0

export HBC_BINARY_VAL_NODE_MASK=foreground
unset HBC_BINARY_VAL_MAX_CASES

nnUNetv2_train 401 3d_fullres 0 -tr nnUNetTrainerHBCSem9AblationM4 --c
' > "${LOG_DIR}/totalseg301_sem9_M4_144_fold0_progressive_${TS}.log" 2>&1 < /dev/null &


##
LOG_DIR="/code/hbcnet/log/train_runs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"

nohup bash -c '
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

#export CUDA_VISIBLE_DEVICES=0

export HBC_BINARY_VAL_NODE_MASK=foreground
unset HBC_BINARY_VAL_MAX_CASES

nnUNetv2_train 401 3d_fullres 0 -tr nnUNetTrainerHBCSem9AblationM5 --c
' > "${LOG_DIR}/totalseg301_sem9_M4_144_fold0_progressive_${TS}.log" 2>&1 < /dev/null &