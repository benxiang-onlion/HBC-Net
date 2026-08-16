#!/usr/bin/env bash
set -euo pipefail

BASE="/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117"
SCRIPT="/code/hbcnet/codes/scripts/run_hbc_sem9_full_test_pipeline.py"
TRAINER_DIR="/code/hbcnet/codes/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer"

PATCH_SIZE="128,160,160"
BATCH_SIZE="2"
TILE_STEP="0.75"
CHECKPOINT="checkpoint_final.pth"

# GPU_LIST 可以外部传入，例如：
# GPU_LIST=1,2,3,4,5,6,7 bash submit_M1_M7_test89_fast_t075.sh
GPU_LIST="${GPU_LIST:-0}"
IFS=',' read -r -a GPUS <<< "$GPU_LIST"
NGPU="${#GPUS[@]}"

for m in 1 2 3 4 5 6 7; do
  trainer="nnUNetTrainerHBCSem9AblationM${m}"
  model_folder="${BASE}/${trainer}__nnUNetPlans__3d_fullres"
  trainer_file="${TRAINER_DIR}/${trainer}.py"
  output_root="${model_folder}/fold_0/test_outputs"
  run_name="M${m}_full_fold0_test89_fast_t075"
  log_file="${output_root}/${run_name}.log"

  gpu="${GPUS[$(( (m - 1) % NGPU ))]}"

  echo "============================================================"
  echo "Submitting M${m}"
  echo "  GPU: ${gpu}"
  echo "  trainer: ${trainer}"
  echo "  model_folder: ${model_folder}"
  echo "  log: ${log_file}"

  if [ ! -f "${trainer_file}" ]; then
    echo "[SKIP] trainer file not found: ${trainer_file}"
    continue
  fi

  if [ ! -f "${model_folder}/fold_0/${CHECKPOINT}" ]; then
    echo "[SKIP] checkpoint not found: ${model_folder}/fold_0/${CHECKPOINT}"
    continue
  fi

  mkdir -p "${output_root}"

  nohup env CUDA_VISIBLE_DEVICES="${gpu}" python "${SCRIPT}" \
    --run_name "${run_name}" \
    --trainer "${trainer}" \
    --nnunet_ext_trainer "${trainer_file}" \
    --model_folder "${model_folder}" \
    --folds 0 \
    --hbc_patch_size "${PATCH_SIZE}" \
    --hbc_batch_size "${BATCH_SIZE}" \
    --output_root "${output_root}" \
    --checkpoint_name "${CHECKPOINT}" \
    --disable_tta \
    --perform_everything_on_device true \
    --tile_step_size "${TILE_STEP}" \
    --num_processes_preprocessing 4 \
    --num_processes_segmentation_export 1 \
    --overwrite \
    --decoded_cc \
    --skip_eval \
    > "${log_file}" 2>&1 &

  echo "  PID: $!"
done

echo "============================================================"
echo "Submitted all available M1-M7 jobs."
