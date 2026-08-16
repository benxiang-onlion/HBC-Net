#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# HBC-Net Sem9 ablation M5-M8 training script
# Default: sequential training, safest for single GPU.
#
# Usage:
#   bash /code/hbcnet/run_sem9_M5_M8_train.sh
#
# Multi-GPU parallel usage:
#   RUN_MODE=parallel GPU_LIST=0,1,2,3 bash /code/hbcnet/run_sem9_M5_M8_train.sh
# ============================================================

# -------------------------
# Basic paths
# -------------------------
HBC_ROOT="/code/hbcnet"
UMAMBA_ROOT="${HBC_ROOT}/codes/U-Mamba/umamba"
TRAINER_DIR="${UMAMBA_ROOT}/nnunetv2/training/nnUNetTrainer"

export nnUNet_raw="${HBC_ROOT}/data/nnUNet_raw"
export nnUNet_preprocessed="${HBC_ROOT}/data/nnUNet_preprocessed"
export nnUNet_results="${HBC_ROOT}/data/nnUNet_results"

# Avoid "PYTHONPATH: unbound variable" under set -u
export PYTHONPATH="${UMAMBA_ROOT}:${PYTHONPATH:-}"

# Let nnU-Net find external custom trainers
export nnUNet_extTrainer="${TRAINER_DIR}"

LOG_DIR="${HBC_ROOT}/log/train_runs"
mkdir -p "${LOG_DIR}"

# -------------------------
# Sanity checks
# -------------------------
if [[ ! -d "${UMAMBA_ROOT}" ]]; then
    echo "[ERROR] UMAMBA_ROOT not found: ${UMAMBA_ROOT}" >&2
    exit 1
fi

if [[ ! -d "${TRAINER_DIR}" ]]; then
    echo "[ERROR] TRAINER_DIR not found: ${TRAINER_DIR}" >&2
    exit 1
fi

if [[ ! -f "${HBC_ROOT}/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json" ]]; then
    echo "[ERROR] codebook json not found." >&2
    exit 1
fi

for f in \
    nnUNetTrainerHBCSem9AblationM5.py \
    nnUNetTrainerHBCSem9AblationM6.py \
    nnUNetTrainerHBCSem9AblationM7.py \
    nnUNetTrainerHBCSem9AblationM8.py
do
    if [[ ! -f "${TRAINER_DIR}/${f}" ]]; then
        echo "[ERROR] Missing trainer file: ${TRAINER_DIR}/${f}" >&2
        echo "Please copy ${f} into ${TRAINER_DIR}" >&2
        exit 1
    fi
done

# -------------------------
# HBC-Net common settings
# -------------------------
export HBC_ENCODING_MODE="semantic_9bit_total_seg"
export HBC_SEMANTIC9_CODEBOOK="${HBC_ROOT}/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json"

export HBC_ENCODER_TYPE="umamba_enc"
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
export HBC_PROGRESSIVE_SCHEDULE="root:10:3e-4;group:40:2e-4;inner:50:1e-4;joint:150:5e-5"

export HBC_NUM_EPOCHS=150
export HBC_NUM_ITERATIONS_PER_EPOCH=100
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=10
export HBC_SAVE_EVERY=25

export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE="128,160,160"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HBC_NET_PARA_LOG_DIR="${HBC_ROOT}/log/net_para"
mkdir -p "${HBC_NET_PARA_LOG_DIR}"

export HBC_BINARY_VAL_NODE_MASK="foreground"
unset HBC_BINARY_VAL_MAX_CASES || true

# -------------------------
# Experiment settings
# -------------------------
DATASET_ID=401
CONFIGURATION="3d_fullres"
FOLD=0
PLANS="nnUNetPlans"

TRAINERS=(
    "nnUNetTrainerHBCSem9AblationM5"
    "nnUNetTrainerHBCSem9AblationM6"
    "nnUNetTrainerHBCSem9AblationM7"
    "nnUNetTrainerHBCSem9AblationM8"
)

TAGS=(
    "M5"
    "M6"
    "M7"
    "M8"
)

# RUN_MODE=sequential is safest for one GPU.
# RUN_MODE=parallel requires GPU_LIST, for example GPU_LIST=0,1,2,3
RUN_MODE="${RUN_MODE:-sequential}"
GPU_LIST="${GPU_LIST:-0}"

# -------------------------
# Helper functions
# -------------------------
print_env_summary() {
    echo "============================================================"
    echo "HBC Sem9 training script"
    echo "RUN_MODE=${RUN_MODE}"
    echo "GPU_LIST=${GPU_LIST}"
    echo "nnUNet_raw=${nnUNet_raw}"
    echo "nnUNet_preprocessed=${nnUNet_preprocessed}"
    echo "nnUNet_results=${nnUNet_results}"
    echo "PYTHONPATH=${PYTHONPATH}"
    echo "nnUNet_extTrainer=${nnUNet_extTrainer}"
    echo "HBC_PATCH_SIZE=${HBC_PATCH_SIZE}"
    echo "HBC_BATCH_SIZE=${HBC_BATCH_SIZE}"
    echo "HBC_PROGRESSIVE_SCHEDULE=${HBC_PROGRESSIVE_SCHEDULE}"
    echo "============================================================"
}

run_one_train() {
    local trainer="$1"
    local tag="$2"
    local gpu_id="${3:-}"

    local ts
    ts="$(date '+%Y%m%d_%H%M%S')"

    local log_file="${LOG_DIR}/totalseg401_sem9_${tag}_144_fold${FOLD}_progressive_${ts}.log"

    echo "[$(date '+%F %T')] Starting ${tag} with trainer ${trainer}"
    echo "[$(date '+%F %T')] Log: ${log_file}"

    if [[ -n "${gpu_id}" ]]; then
        echo "[$(date '+%F %T')] CUDA_VISIBLE_DEVICES=${gpu_id}"
        CUDA_VISIBLE_DEVICES="${gpu_id}" nnUNetv2_train \
            "${DATASET_ID}" "${CONFIGURATION}" "${FOLD}" \
            -tr "${trainer}" \
            -p "${PLANS}" \
            --c \
            > "${log_file}" 2>&1
    else
        nnUNetv2_train \
            "${DATASET_ID}" "${CONFIGURATION}" "${FOLD}" \
            -tr "${trainer}" \
            -p "${PLANS}" \
            --c \
            > "${log_file}" 2>&1
    fi

    echo "[$(date '+%F %T')] Finished ${tag}"
}

run_sequential() {
    local i
    for i in "${!TRAINERS[@]}"; do
        run_one_train "${TRAINERS[$i]}" "${TAGS[$i]}"
    done
}

run_parallel_multigpu() {
    IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
    local num_gpus="${#GPUS[@]}"

    if [[ "${num_gpus}" -lt 1 ]]; then
        echo "[ERROR] GPU_LIST is empty. Example: GPU_LIST=0,1,2,3" >&2
        exit 1
    fi

    echo "Parallel mode with ${num_gpus} GPU(s): ${GPU_LIST}"
    echo "One job per GPU per batch. This avoids launching multiple trainings on the same GPU."

    local i=0
    local total="${#TRAINERS[@]}"

    while [[ "${i}" -lt "${total}" ]]; do
        local pids=()
        local batch_start="${i}"

        local j
        for ((j=0; j<num_gpus && i<total; j++, i++)); do
            local gpu="${GPUS[$j]}"
            run_one_train "${TRAINERS[$i]}" "${TAGS[$i]}" "${gpu}" &
            pids+=("$!")
        done

        local failed=0
        local pid
        for pid in "${pids[@]}"; do
            if ! wait "${pid}"; then
                failed=1
            fi
        done

        if [[ "${failed}" -ne 0 ]]; then
            echo "[ERROR] At least one training job failed in batch starting at index ${batch_start}." >&2
            exit 1
        fi
    done
}

# -------------------------
# Main
# -------------------------
print_env_summary

case "${RUN_MODE}" in
    sequential|seq)
        run_sequential
        ;;
    parallel|par)
        run_parallel_multigpu
        ;;
    *)
        echo "[ERROR] Unknown RUN_MODE=${RUN_MODE}. Use sequential or parallel." >&2
        exit 1
        ;;
esac

echo "[$(date '+%F %T')] All runs finished."