#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

CASE_ID=s0029
REPEATS=3
WARMUP=1
CLEAN_RUN_DIR=1

PIPELINE=/code/hbcnet/codes/scripts/run_hbc_sem9_full_test_pipeline.py

OUT_ROOT=/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/HBCNet_time_test

INPUT_DIR=/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/imagesTs
LABELS_DIR=/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/labelsTs
DATASET_JSON=/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/dataset.json
CODEBOOK_JSON=/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json

MODEL_FOLDER=/code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres
NNUNET_EXT_TRAINER=/code/hbcnet/codes/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer/nnUNetTrainerHBCSem9.py
TRAINER=nnUNetTrainerHBCSem9

mkdir -p "${OUT_ROOT}"

echo "============================================================"
echo "HBC-Net M0 inference timing"
echo "CASE_ID=${CASE_ID}"
echo "REPEATS=${REPEATS}"
echo "WARMUP=${WARMUP}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "MODEL_FOLDER=${MODEL_FOLDER}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "============================================================"

date > "${OUT_ROOT}/timing_started_at.txt"
hostname > "${OUT_ROOT}/hostname.txt" || true
nvidia-smi > "${OUT_ROOT}/nvidia_smi.txt" || true

if [ ! -f "${PIPELINE}" ]; then
    echo "ERROR: pipeline script not found: ${PIPELINE}"
    exit 1
fi

if [ ! -d "${MODEL_FOLDER}" ]; then
    echo "ERROR: model folder not found: ${MODEL_FOLDER}"
    exit 1
fi

if [ ! -f "${MODEL_FOLDER}/fold_0/checkpoint_final.pth" ]; then
    echo "ERROR: checkpoint not found: ${MODEL_FOLDER}/fold_0/checkpoint_final.pth"
    exit 1
fi

if [ ! -d "${INPUT_DIR}" ]; then
    echo "ERROR: input dir not found: ${INPUT_DIR}"
    exit 1
fi

if [ ! -f "${DATASET_JSON}" ]; then
    echo "ERROR: dataset json not found: ${DATASET_JSON}"
    exit 1
fi

if [ ! -f "${CODEBOOK_JSON}" ]; then
    echo "ERROR: codebook json not found: ${CODEBOOK_JSON}"
    exit 1
fi

COMMON_ARGS=(
    --output_root "${OUT_ROOT}"
    --input_dir "${INPUT_DIR}"
    --labels_dir "${LABELS_DIR}"
    --dataset_json "${DATASET_JSON}"
    --codebook_json "${CODEBOOK_JSON}"
    --model_folder "${MODEL_FOLDER}"
    --nnunet_ext_trainer "${NNUNET_EXT_TRAINER}"
    --trainer "${TRAINER}"
    --dataset_id 401
    --folds 0
    --checkpoint_name checkpoint_final.pth
    --hbc_patch_size "128,160,160"
    --hbc_batch_size 2
    --device cuda
    --tile_step_size 1
    --case_ids "${CASE_ID}"
    --num_processes_preprocessing 1
    --num_processes_segmentation_export 1
    --overwrite
)

DECODE_ARGS=(
    --threshold 0.5
    --invalid_strategy nearest
    --connectivity 26
    --num_workers 4
)

write_elapsed_time() {
    local t0="$1"
    local t1="$2"
    local time_file="$3"

    python -c "t0=float('${t0}'); t1=float('${t1}'); print(f'{t1 - t0:.4f}')" > "${time_file}"
}

run_prediction_only() {
    local run_name="$1"
    local time_file="$2"
    local t0
    local t1

    rm -rf "${OUT_ROOT}/${run_name}"

    echo "------------------------------------------------------------"
    echo "Prediction-only run: ${run_name}"
    echo "Time file: ${time_file}"
    echo "------------------------------------------------------------"

    t0=$(python -c 'import time; print(time.perf_counter())')

    python "${PIPELINE}" \
        --run_name "${run_name}" \
        "${COMMON_ARGS[@]}" \
        --skip_decode \
        --skip_eval

    t1=$(python -c 'import time; print(time.perf_counter())')

    write_elapsed_time "${t0}" "${t1}" "${time_file}"

    if [ "${CLEAN_RUN_DIR}" = "1" ]; then
        rm -rf "${OUT_ROOT}/${run_name}"
    fi
}

run_prediction_decode() {
    local run_name="$1"
    local time_file="$2"
    local t0
    local t1

    rm -rf "${OUT_ROOT}/${run_name}"

    echo "------------------------------------------------------------"
    echo "Prediction + decoding run: ${run_name}"
    echo "Time file: ${time_file}"
    echo "------------------------------------------------------------"

    t0=$(python -c 'import time; print(time.perf_counter())')

    python "${PIPELINE}" \
        --run_name "${run_name}" \
        "${COMMON_ARGS[@]}" \
        "${DECODE_ARGS[@]}" \
        --skip_eval

    t1=$(python -c 'import time; print(time.perf_counter())')

    write_elapsed_time "${t0}" "${t1}" "${time_file}"

    if [ "${CLEAN_RUN_DIR}" = "1" ]; then
        rm -rf "${OUT_ROOT}/${run_name}"
    fi
}

if [ "${WARMUP}" = "1" ]; then
    run_prediction_only "M0_time_${CASE_ID}_warmup_prediction" "${OUT_ROOT}/warmup_prediction_time.txt"
    run_prediction_decode "M0_time_${CASE_ID}_warmup_prediction_decode" "${OUT_ROOT}/warmup_prediction_decode_time.txt"
fi

for R in $(seq 1 "${REPEATS}"); do
    run_prediction_only \
        "M0_time_${CASE_ID}_rep${R}_prediction" \
        "${OUT_ROOT}/rep${R}_prediction_time.txt"

    run_prediction_decode \
        "M0_time_${CASE_ID}_rep${R}_prediction_decode" \
        "${OUT_ROOT}/rep${R}_prediction_decode_time.txt"
done

python - <<PY
import csv
import glob
import os
import statistics

out_root = "${OUT_ROOT}"
case_id = "${CASE_ID}"

def read_times(pattern):
    files = sorted(glob.glob(os.path.join(out_root, pattern)))
    times = []
    for f in files:
        with open(f, "r") as r:
            value = r.read().strip()
        if value:
            times.append(float(value))
    return files, times

pred_files, pred_times = read_times("rep*_prediction_time.txt")
e2e_files, e2e_times = read_times("rep*_prediction_decode_time.txt")

def summarize(times):
    if len(times) == 0:
        return 0.0, 0.0
    mean = statistics.mean(times)
    std = statistics.pstdev(times) if len(times) > 1 else 0.0
    return mean, std

pred_mean, pred_std = summarize(pred_times)
e2e_mean, e2e_std = summarize(e2e_times)

summary_csv = os.path.join(out_root, "timing_summary.csv")

with open(summary_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["case_id", "metric", "repeat", "time_seconds"])
    for idx, t in enumerate(pred_times, start=1):
        writer.writerow([case_id, "prediction_only", idx, f"{t:.4f}"])
    for idx, t in enumerate(e2e_times, start=1):
        writer.writerow([case_id, "prediction_plus_decoding", idx, f"{t:.4f}"])
    writer.writerow([])
    writer.writerow(["case_id", "metric", "mean_seconds", "std_seconds"])
    writer.writerow([case_id, "prediction_only", f"{pred_mean:.4f}", f"{pred_std:.4f}"])
    writer.writerow([case_id, "prediction_plus_decoding", f"{e2e_mean:.4f}", f"{e2e_std:.4f}"])

print("============================================================")
print("Timing summary")
print("============================================================")
print("Case:", case_id)
print("Prediction-only times:", pred_times)
print("Prediction-only mean +/- std: {:.4f} +/- {:.4f} s".format(pred_mean, pred_std))
print("Prediction + decoding times:", e2e_times)
print("Prediction + decoding mean +/- std: {:.4f} +/- {:.4f} s".format(e2e_mean, e2e_std))
print("Saved CSV:", summary_csv)
print("============================================================")
PY

date > "${OUT_ROOT}/timing_finished_at.txt"

echo "Done."
