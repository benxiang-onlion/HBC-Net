#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"

IMAGES="/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/imagesTs"
BASE="/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117"
SCRIPT="/code/hbcnet/codes/scripts/run_hbc_sem9_full_test_pipeline.py"
TRAINER_DIR="/code/hbcnet/codes/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer"

PATCH_SIZE="128,160,160"
BATCH_SIZE="2"
TILE_STEP="0.75"
CHECKPOINT="checkpoint_final.pth"

ALL_CASES="$(mktemp)"
DONE_CASES="$(mktemp)"
MISSING_CASES="$(mktemp)"

find "${IMAGES}" -name '*_0000.nii.gz' -printf '%f\n' \
  | sed 's/_0000\.nii\.gz$//' \
  | sort > "${ALL_CASES}"

for m in 0 1 2 3 4 5 6 7 8; do
  if [ "${m}" = "0" ]; then
    trainer="nnUNetTrainerHBCSem9"
    run_name="M0_full_fold0_test89_fast_t075"
  else
    trainer="nnUNetTrainerHBCSem9AblationM${m}"
    run_name="M${m}_full_fold0_test89_fast_t075"
  fi

  model_folder="${BASE}/${trainer}__nnUNetPlans__3d_fullres"
  trainer_file="${TRAINER_DIR}/${trainer}.py"
  output_root="${model_folder}/fold_0/test_outputs"
  pred_npz_dir="${output_root}/${run_name}/01_prediction/binary_npz"
  log_file="${output_root}/${run_name}_resume_missing.log"

  mkdir -p "${pred_npz_dir}" "${output_root}"

  find "${pred_npz_dir}" -name '*_sem9_prob.npz' -printf '%f\n' 2>/dev/null \
    | sed 's/_sem9_prob\.npz$//' \
    | sort > "${DONE_CASES}" || true

  comm -23 "${ALL_CASES}" "${DONE_CASES}" > "${MISSING_CASES}"

  n_done="$(wc -l < "${DONE_CASES}" | tr -d ' ')"
  n_missing="$(wc -l < "${MISSING_CASES}" | tr -d ' ')"

  echo "============================================================"
  echo "M${m}: trainer=${trainer}"
  echo "  done=${n_done}, missing=${n_missing}"
  echo "  model_folder=${model_folder}"
  echo "  run_name=${run_name}"

  if [ "${n_missing}" = "0" ]; then
    echo "M${m} already complete. Skip."
    continue
  fi

  if [ ! -f "${trainer_file}" ]; then
    echo "[SKIP] trainer file not found: ${trainer_file}"
    continue
  fi

  if [ ! -f "${model_folder}/fold_0/${CHECKPOINT}" ]; then
    echo "[SKIP] checkpoint not found: ${model_folder}/fold_0/${CHECKPOINT}"
    continue
  fi

  missing_csv="$(paste -sd, "${MISSING_CASES}")"

  echo "Resume M${m} on GPU ${GPU}"
  echo "Missing cases:"
  cat "${MISSING_CASES}"
  echo "Log: ${log_file}"

  CUDA_VISIBLE_DEVICES="${GPU}" python "${SCRIPT}" \
    --run_name "${run_name}" \
    --trainer "${trainer}" \
    --nnunet_ext_trainer "${trainer_file}" \
    --model_folder "${model_folder}" \
    --folds 0 \
    --hbc_patch_size "${PATCH_SIZE}" \
    --hbc_batch_size "${BATCH_SIZE}" \
    --output_root "${output_root}" \
    --checkpoint_name "${CHECKPOINT}" \
    --case_ids "${missing_csv}" \
    --disable_tta \
    --perform_everything_on_device true \
    --tile_step_size "${TILE_STEP}" \
    --num_processes_preprocessing 4 \
    --num_processes_segmentation_export 1 \
    --overwrite \
    --decoded_cc \
    --skip_decode \
    --skip_eval \
    2>&1 | tee "${log_file}"

done

rm -f "${ALL_CASES}" "${DONE_CASES}" "${MISSING_CASES}"

echo "============================================================"
echo "Resume finished."
