#!/usr/bin/env bash
set -euo pipefail

# =========================
# User options
# =========================
# 用法示例：
# MODELS="M0 M1 M8" GPU=0 bash /code/hbcnet/run_selected_models_skip_existing_npz.sh
#
# 如果只想跑某几个 case：
# MODELS="M1" CASE_IDS="s0013 s0020" GPU=0 bash /code/hbcnet/run_selected_models_skip_existing_npz.sh

MODELS="${MODELS:-M0}"
GPU="${GPU:-0}"

# 这个必须和你已有输出目录名字一致
# 比如 M1_full_fold0_test89_fast_t075 里面，RUN_TAG 就是 full_fold0_test89_fast_t075
RUN_TAG="${RUN_TAG:-full_fold0_test89_fast_t075}"

# 如果你的 M0 目录不是 M0_full_fold0_test89_fast_t075，
# 可以单独指定，例如：
# M0_RUN_NAME=M0_full_fold0_test89
M0_RUN_NAME="${M0_RUN_NAME:-M0_${RUN_TAG}}"

PATCH_SIZE="${PATCH_SIZE:-128,160,160}"
BATCH_SIZE="${BATCH_SIZE:-2}"
TILE_STEP="${TILE_STEP:-0.75}"
CHECKPOINT="${CHECKPOINT:-checkpoint_final.pth}"

PERFORM_ON_DEVICE="${PERFORM_ON_DEVICE:-true}"
NUM_PREPROCESS="${NUM_PREPROCESS:-4}"
NUM_EXPORT="${NUM_EXPORT:-1}"

# 是否给 prediction 脚本加 --overwrite。
# 默认 0。因为我们已经只输入缺失 case，一般不需要 overwrite。
# 如果脚本因为目录存在而报错，可以 USE_OVERWRITE=1 重新跑。
USE_OVERWRITE="${USE_OVERWRITE:-0}"

# =========================
# Fixed paths
# =========================
IMAGES="/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/imagesTs"
BASE="/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117"
PREDICT_SCRIPT="/code/hbcnet/codes/scripts/hbc_sem9_predict_binary_maps_nnunet.py"
TRAINER_DIR="/code/hbcnet/codes/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer"

if [ ! -f "${PREDICT_SCRIPT}" ]; then
  echo "[ERROR] prediction script not found: ${PREDICT_SCRIPT}"
  exit 1
fi

if [ ! -d "${IMAGES}" ]; then
  echo "[ERROR] imagesTs not found: ${IMAGES}"
  exit 1
fi

# =========================
# Build case list
# =========================
ALL_CASES_FILE="$(mktemp)"

if [ -n "${CASE_IDS:-}" ]; then
  for cid in ${CASE_IDS}; do
    echo "${cid}"
  done | sort > "${ALL_CASES_FILE}"
else
  find "${IMAGES}" -name '*_0000.nii.gz' -printf '%f\n' \
    | sed 's/_0000\.nii\.gz$//' \
    | sort > "${ALL_CASES_FILE}"
fi

echo "Selected cases: $(wc -l < "${ALL_CASES_FILE}" | tr -d ' ')"
echo "Selected models: ${MODELS}"
echo "GPU: ${GPU}"
echo "RUN_TAG: ${RUN_TAG}"
echo "============================================================"

# =========================
# Run selected models
# =========================
for model in ${MODELS}; do
  case "${model}" in
    M0|m0|0)
      m="0"
      trainer="nnUNetTrainerHBCSem9"
      run_name="${M0_RUN_NAME}"
      ;;
    M1|m1|1)
      m="1"
      trainer="nnUNetTrainerHBCSem9AblationM1"
      run_name="M1_${RUN_TAG}"
      ;;
    M2|m2|2)
      m="2"
      trainer="nnUNetTrainerHBCSem9AblationM2"
      run_name="M2_${RUN_TAG}"
      ;;
    M3|m3|3)
      m="3"
      trainer="nnUNetTrainerHBCSem9AblationM3"
      run_name="M3_${RUN_TAG}"
      ;;
    M4|m4|4)
      m="4"
      trainer="nnUNetTrainerHBCSem9AblationM4"
      run_name="M4_${RUN_TAG}"
      ;;
    M5|m5|5)
      m="5"
      trainer="nnUNetTrainerHBCSem9AblationM5"
      run_name="M5_${RUN_TAG}"
      ;;
    M6|m6|6)
      m="6"
      trainer="nnUNetTrainerHBCSem9AblationM6"
      run_name="M6_${RUN_TAG}"
      ;;
    M7|m7|7)
      m="7"
      trainer="nnUNetTrainerHBCSem9AblationM7"
      run_name="M7_${RUN_TAG}"
      ;;
    M8|m8|8)
      m="8"
      trainer="nnUNetTrainerHBCSem9AblationM8"
      run_name="M8_${RUN_TAG}"
      ;;
    *)
      echo "[SKIP] unknown model: ${model}"
      continue
      ;;
  esac

  model_folder="${BASE}/${trainer}__nnUNetPlans__3d_fullres"
  trainer_file="${TRAINER_DIR}/${trainer}.py"
  output_root="${model_folder}/fold_0/test_outputs"
  pred_root="${output_root}/${run_name}/01_prediction"
  pred_npz_dir="${pred_root}/binary_npz"
  log_file="${output_root}/${run_name}_resume_skip_existing_npz.log"

  mkdir -p "${output_root}" "${pred_npz_dir}"

  echo "============================================================"
  echo "Model M${m}"
  echo "  trainer:      ${trainer}"
  echo "  model_folder: ${model_folder}"
  echo "  run_name:     ${run_name}"
  echo "  pred_npz_dir: ${pred_npz_dir}"
  echo "  log_file:     ${log_file}"

  if [ ! -f "${trainer_file}" ]; then
    echo "[SKIP] trainer file not found: ${trainer_file}"
    continue
  fi

  if [ ! -f "${model_folder}/fold_0/${CHECKPOINT}" ]; then
    echo "[SKIP] checkpoint not found: ${model_folder}/fold_0/${CHECKPOINT}"
    continue
  fi

  tmp_input="$(mktemp -d "/tmp/hbc_M${m}_missing_input_XXXXXX")"
  missing_file="$(mktemp)"
  done_count=0
  missing_count=0

  while read -r cid; do
    [ -z "${cid}" ] && continue

    out_npz="${pred_npz_dir}/${cid}_sem9_prob.npz"
    src_img="${IMAGES}/${cid}_0000.nii.gz"

    if [ -f "${out_npz}" ]; then
      done_count=$((done_count + 1))
      continue
    fi

    if [ ! -f "${src_img}" ]; then
      echo "[WARN] missing source image: ${src_img}"
      continue
    fi

    ln -s "${src_img}" "${tmp_input}/${cid}_0000.nii.gz"
    echo "${cid}" >> "${missing_file}"
    missing_count=$((missing_count + 1))
  done < "${ALL_CASES_FILE}"

  echo "  already_done_npz: ${done_count}"
  echo "  missing_to_run:   ${missing_count}"

  if [ "${missing_count}" = "0" ]; then
    echo "  Nothing to run for M${m}."
    rm -rf "${tmp_input}"
    rm -f "${missing_file}"
    continue
  fi

  echo "  Missing cases:"
  cat "${missing_file}"

  overwrite_args=()
  if [ "${USE_OVERWRITE}" = "1" ]; then
    overwrite_args=(--overwrite)
  fi

  echo "  Start prediction for missing cases..."
  echo "  Log will also be saved to: ${log_file}"

  CUDA_VISIBLE_DEVICES="${GPU}" python "${PREDICT_SCRIPT}" \
    --input_dir "${tmp_input}" \
    --output_dir "${pred_root}" \
    --dataset_id 401 \
    --trainer "${trainer}" \
    --plans_identifier nnUNetPlans \
    --configuration 3d_fullres \
    --folds 0 \
    --checkpoint_name "${CHECKPOINT}" \
    --hbc_patch_size "${PATCH_SIZE}" \
    --hbc_batch_size "${BATCH_SIZE}" \
    --device cuda \
    --tile_step_size "${TILE_STEP}" \
    --perform_everything_on_device "${PERFORM_ON_DEVICE}" \
    --threshold 0.5 \
    --num_processes_preprocessing "${NUM_PREPROCESS}" \
    --num_processes_segmentation_export "${NUM_EXPORT}" \
    --model_folder "${model_folder}" \
    --nnunet_ext_trainer "${trainer_file}" \
    --disable_tta \
    "${overwrite_args[@]}" \
    2>&1 | tee "${log_file}"

  rm -rf "${tmp_input}"
  rm -f "${missing_file}"

  final_count="$(find "${pred_npz_dir}" -name '*_sem9_prob.npz' 2>/dev/null | wc -l | tr -d ' ')"
  echo "  M${m} final npz count: ${final_count}"
done

rm -f "${ALL_CASES_FILE}"

echo "============================================================"
echo "Done."
