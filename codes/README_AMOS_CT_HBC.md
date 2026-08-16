# AMOS-CT（Dataset218）HBC-Sem9 使用说明

本补丁严格沿用当前工程的 HBC-Sem9 `1 + 4 + 4` 方案：1 个 root bit、4 个普通二进制 group bits、4 个 Gray 编码 inner bits。原有 network、loss、preprocessor 和 decoder 核心逻辑直接复用；新增 AMOS 标签映射、Trainer 保护、完整测试流水线与 AMOS 分类评估，并对共享 predictor/test-utils 做病例 ID 兼容修复。

## 1. 复制补丁

将补丁目录中的内容按相同相对路径复制到原工程 `codes/` 根目录。例如：

```bash
rsync -av AMOS_CT_HBC_patch/ /code/hbcnet/codes/
```

新增或需要覆盖的文件：

```text
configs/label_tree_amos2022_task1_hbc.yaml
configs/amos2022_task1_semantic9_144_gray_codebook.json
U-Mamba/umamba/nnunetv2/training/nnUNetTrainer/nnUNetTrainerHBCSem9AMOS.py
scripts/run_hbc_sem9_amos_full_test_pipeline.py
scripts/hbc_sem9_evaluate_decoded_amos.py
scripts/hbc_sem9_test_utils.py
scripts/hbc_sem9_predict_binary_maps_nnunet.py
README_AMOS_CT_HBC.md
```


## AMOS 病例 ID 兼容修复

补丁同时更新了通用 `hbc_sem9_test_utils.py` 和预测脚本中的两处调用。原因是 AMOS 病例名形如 `amos_0001`，旧逻辑会把输入图像 `amos_0001_0000.nii.gz` 连续去掉 `_0000` 与 `_0001`，错误地变成 `amos`。新逻辑只在原始 nnU-Net 图像发现阶段移除**一次**四位模态后缀；NPZ、标签和解码结果不会再删除病例编号。该修复也兼容现有 `s0013_0000.nii.gz` 等命名。 同时，AMOS evaluator 不再把 `amos_0000.nii.gz` 误判为模态图像并过滤。

## 2. 环境变量

下列路径与现有工程的 `/code/hbcnet` 布局一致；若实际目录不同，请替换为真实绝对路径。

```bash
export nnUNet_raw=/code/hbcnet/data/nnUNet_raw
export nnUNet_preprocessed=/code/hbcnet/data/nnUNet_preprocessed
export nnUNet_results=/code/hbcnet/data/nnUNet_results

export PYTHONPATH=/code/hbcnet/codes/U-Mamba/umamba:${PYTHONPATH}
export nnUNet_extTrainer=/code/hbcnet/codes/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer

export HBC_ENCODING_MODE=semantic_9bit_total_seg
export HBC_SEMANTIC9_CODEBOOK=/code/hbcnet/codes/configs/amos2022_task1_semantic9_144_gray_codebook.json
export HBC_ENCODER_TYPE=umamba_enc
export HBC_FORCE_6_STAGES=1
export HBC_REQUIRED_ENCODER_STAGES=6
```

`nnUNetTrainerHBCSem9AMOS` 会校验 codebook 与 `dataset.json` 的标签集合必须严格为 `0..15`。若终端里残留 TotalSegmentator codebook 环境变量，训练会直接报错，避免静默使用错误映射。

## 3. 转换 AMOS2022 Task1 CT

工程已经包含转换脚本：

```bash
python /code/hbcnet/codes/U-Mamba/umamba/nnunetv2/dataset_conversion/Dataset218_Amos2022_task1.py \
  /path/to/amos22 \
  -d 218
```

转换后的精确目录名是：

```text
$nnUNet_raw/Dataset218_AMOS2022_postChallenge_task1/
├── imagesTr
├── labelsTr
├── imagesTs
└── dataset.json
```

当前转换脚本会把原始 validation CT 加入训练集，并只复制测试图像，不生成 `labelsTs`。因此：

- 仅做官方测试集推理：使用 `imagesTs`，流水线会完成预测和解码并自动跳过评估。
- 需要 Dice/IoU：请准备一个**未参与训练**的有标签留出集，并通过 `--input_dir` 与 `--labels_dir` 指定；不要用已并入训练集的标签冒充独立测试结果。

## 4. 规划与 HBC 预处理

必须在规划/预处理阶段加载 AMOS codebook，并使用现有 `HBCSemantic9Preprocessor`：

```bash
nnUNetv2_plan_and_preprocess \
  -d 218 \
  --verify_dataset_integrity \
  -preprocessor_name HBCSemantic9Preprocessor \
  -overwrite_plans_name nnUNetPlansHBCSem9AMOS \
  -c 3d_fullres
```

预处理输出的 segmentation tensor 与现有 TotalSeg HBC 一致，共 10 个通道：原始标签 1 通道 + Sem9 二值图 9 通道。

## 5. 训练

建议先沿用当前工程的 HBC 参数；显存不足时只调整 patch/batch，并保证预测时使用相同的 patch 设置。

```bash
export HBC_PATCH_SIZE=128,160,160
export HBC_BATCH_SIZE=2
export HBC_BASE_CHANNELS=16
export HBC_USE_AMP=1
export HBC_DISABLE_LR_MIRRORING=1
export HBC_NUM_EPOCHS=250
export HBC_PROGRESSIVE_TRAINING=0

nnUNetv2_train \
  218 \
  3d_fullres \
  0 \
  -tr nnUNetTrainerHBCSem9AMOS \
  -p nnUNetPlansHBCSem9AMOS
```

五折训练：

```bash
for FOLD in 0 1 2 3 4; do
  nnUNetv2_train \
    218 \
    3d_fullres \
    ${FOLD} \
    -tr nnUNetTrainerHBCSem9AMOS \
    -p nnUNetPlansHBCSem9AMOS
done
```

## 6. 一键预测、解码与评估

### 6.1 官方 `imagesTs`：无测试标签

```bash
python /code/hbcnet/codes/scripts/run_hbc_sem9_amos_full_test_pipeline.py \
  --run_name amos_ct_test_fold0 \
  --output_root /code/hbcnet/outputs/amos_ct \
  --model_folder /code/hbcnet/data/nnUNet_results/Dataset218_AMOS2022_postChallenge_task1/nnUNetTrainerHBCSem9AMOS__nnUNetPlansHBCSem9AMOS__3d_fullres \
  --folds 0 \
  --disable_tta \
  --overwrite
```

这里建议使用 `--disable_tta`，因为 AMOS 同时包含左右肾和左右肾上腺标签；除非你已验证当前 HBC 推理中的镜像标签交换逻辑完全正确，否则不要启用左右镜像 TTA。

输出结构：

```text
<output_root>/<run_name>/
├── 01_prediction/binary_npz
├── 02_decode/decoded_labels
├── 02_decode/decode_invalid_code_report.csv
└── pipeline_summary.json
```

### 6.2 有标签留出集：完整 Excel 评估

图像文件使用 nnU-Net 测试命名（如 `amos_XXXX_0000.nii.gz`），标签使用 `amos_XXXX.nii.gz`：

```bash
python /code/hbcnet/codes/scripts/run_hbc_sem9_amos_full_test_pipeline.py \
  --run_name amos_ct_heldout_fold0 \
  --output_root /code/hbcnet/outputs/amos_ct \
  --input_dir /data/amos_heldout/imagesTs \
  --labels_dir /data/amos_heldout/labelsTs \
  --dataset_json "$nnUNet_raw/Dataset218_AMOS2022_postChallenge_task1/dataset.json" \
  --model_folder /code/hbcnet/data/nnUNet_results/Dataset218_AMOS2022_postChallenge_task1/nnUNetTrainerHBCSem9AMOS__nnUNetPlansHBCSem9AMOS__3d_fullres \
  --folds 0 \
  --disable_tta \
  --overwrite
```

评估文件位于：

```text
<output_root>/<run_name>/03_eval/<run_name>_metrics.xlsx
```

Excel 保持原 TotalSeg 评估脚本的工作表与指标格式，并将 AMOS 类别汇总为：

- `Solid Organs`
- `Digestive/Biliary`
- `Vessels`
- `Pelvic Organs`
- `Overall`

## 7. 单独评估已有解码结果

```bash
python /code/hbcnet/codes/scripts/hbc_sem9_evaluate_decoded_amos.py \
  --pred_dir /path/to/02_decode/decoded_labels \
  --labels_dir /data/amos_heldout/labelsTs \
  --dataset_json "$nnUNet_raw/Dataset218_AMOS2022_postChallenge_task1/dataset.json" \
  --codebook_json "$HBC_SEMANTIC9_CODEBOOK" \
  --decode_report_csv /path/to/02_decode/decode_invalid_code_report.csv \
  --output_xlsx /path/to/amos_metrics.xlsx \
  --save_csv_dir /path/to/amos_metrics_csv
```

## 8. 小规模排错

仅测试一个或几个病例：

```bash
python /code/hbcnet/codes/scripts/run_hbc_sem9_amos_full_test_pipeline.py \
  --run_name amos_debug \
  --output_root /code/hbcnet/outputs/amos_ct \
  --model_folder /path/to/model_folder \
  --case_ids amos_0001,amos_0002 \
  --folds 0 \
  --disable_tta \
  --overwrite
```

常见检查项：

1. 训练、预处理和预测进程中的 `HBC_SEMANTIC9_CODEBOOK` 必须指向同一 AMOS JSON。
2. 模型目录名中的 Trainer 与 plans 必须分别是 `nnUNetTrainerHBCSem9AMOS` 和 `nnUNetPlansHBCSem9AMOS`。
3. `dataset.json` 标签值必须完整且仅包含 `0..15`。
4. 使用有标签留出集时，图像/标签 case ID 必须一一对应。
5. 修改 `HBC_PATCH_SIZE` 后，训练与预测必须保持一致。
