<<<<<<< HEAD
##
nnUNetv2_convert_MSD_dataset -i /code/hbcnet/data/raw/Task03_Liver -np 8

##
export HBC_LABEL_TREE=/code/hbcnet/codes/configs/label_tree_liver_tumor.yaml
export HBC_BASE_CHANNELS=16
export HBC_USE_AMP=1
export HBC_INITIAL_LR=1e-3
export HBC_LAMBDA_ROOT=1.0
export HBC_LAMBDA_ROOT_AUX=0.1
export HBC_LAMBDA_NODE=1.0
export HBC_LAMBDA_CONSISTENCY=0.05
export HBC_ENABLE_CONSISTENCY=1
export HBC_GRAD_CLIP=5.0

export HBC_NUM_EPOCHS=300
export HBC_NUM_ITERATIONS_PER_EPOCH=250
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=50
export HBC_SAVE_EVERY=25
export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=192,192,192

export CUDA_VISIBLE_DEVICES=1
nnUNetv2_train 003 3d_fullres 2 -tr nnUNetTrainerHBC 


##
export HBC_LABEL_TREE=/code/hbcnet/codes/configs/label_tree_liver_tumor.yaml
export HBC_BASE_CHANNELS=16
export HBC_USE_AMP=1
export HBC_INITIAL_LR=1e-3
export HBC_LAMBDA_ROOT=1.0
export HBC_LAMBDA_ROOT_AUX=0.1
export HBC_LAMBDA_NODE=1.0
export HBC_LAMBDA_CONSISTENCY=0.05
export HBC_ENABLE_CONSISTENCY=1
export HBC_GRAD_CLIP=5.0

export HBC_SAVE_EVERY=25
export HBC_BATCH_SIZE=2

export CUDA_VISIBLE_DEVICES=0
nnUNetv2_train 003 3d_fullres 1 -tr nnUNetTrainerHBC 


##
export HBC_LABEL_TREE=/code/hbcnet/codes/configs/label_tree_liver_tumor.yaml
export HBC_BASE_CHANNELS=16
export HBC_USE_AMP=1
export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=192,192,192
export CUDA_VISIBLE_DEVICES=1

nnUNetv2_train 003 3d_fullres 2 -tr nnUNetTrainerHBC --val

##

export HBC_LABEL_TREE=/code/hbcnet/codes/configs/label_tree_toothfairy3_hbc_reduced.yaml
export HBC_BASE_CHANNELS=16
export HBC_USE_AMP=1
export HBC_INITIAL_LR=1e-3
export HBC_LAMBDA_ROOT=1.0
export HBC_LAMBDA_ROOT_AUX=0.1
export HBC_LAMBDA_NODE=1.0
export HBC_LAMBDA_CONSISTENCY=0.05
export HBC_ENABLE_CONSISTENCY=1
export HBC_GRAD_CLIP=5.0

export HBC_NUM_EPOCHS=250
export HBC_PROGRESSIVE_TRAINING=0
export HBC_PROGRESSIVE_SCHEDULE="root:20:1e-3;node:80:5e-4;consistency:130:3e-4;joint:250:1e-4"
export HBC_NUM_ITERATIONS_PER_EPOCH=250
export HBC_NUM_VAL_ITERATIONS_PER_EPOCH=50
export HBC_SAVE_EVERY=25
export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=96,160,160

export CUDA_VISIBLE_DEVICES=0
nnUNetv2_train 301 3d_fullres 2 -tr nnUNetTrainerHBC

##
安装

解压后运行：

cd /code/hbcnet/hbc_sem8_engineering_upgrade
bash install_hbc_sem8.sh

安装脚本会自动把原文件备份为：

原文件名.bak_TIMESTAMP

然后替换对应源码。

预处理 binary maps
python /code/hbcnet/codes/scripts/add_hbc_binary_maps_to_preprocessed_npz.py \
  --preprocessed_dir /code/hbcnet/data/nnUNet_preprocessed/Dataset301_ToothFairy3_77/nnUNetPlans_3d_fullres \
  --codebook /code/hbcnet/codes/configs/toothfairy3_semantic8_codebook.json
训练
export HBC_ENCODING_MODE=semantic_8bit
export HBC_SEMANTIC8_CODEBOOK=/code/hbcnet/codes/configs/toothfairy3_semantic8_codebook.json
export HBC_BASE_CHANNELS=16
export HBC_USE_AMP=1
export HBC_INITIAL_LR=1e-3

export HBC_LAMBDA_ROOT=1.0
export HBC_LAMBDA_GROUP=1.0
export HBC_LAMBDA_INNER=1.0

export HBC_PROGRESSIVE_TRAINING=1
export HBC_PROGRESSIVE_SCHEDULE="root:10:1e-3;group:40:5e-4;inner:100:3e-4;joint:250:1e-4"

export HBC_BATCH_SIZE=2
export HBC_PATCH_SIZE=160,192,192
export CUDA_VISIBLE_DEVICES=0

nnUNetv2_train 301 3d_fullres 1 -tr nnUNetTrainerHBC

也可以直接运行包内示例脚本：

bash scripts/run_toothfairy3_sem8_example.sh

##
python /code/hbcnet/codes/scripts/04_eval_pred77_nii_dir.py \
  --pred_nii_dir /code/hbcnet/data/nnUNet_results/Dataset301_ToothFairy3_77/nnUNetTrainerHBC__nnUNetPlans__3d_fullres/fold_2/validation_binary/pred77_nii_raw \
  --validation_binary_dir /code/hbcnet/data/nnUNet_results/Dataset301_ToothFairy3_77/nnUNetTrainerHBC__nnUNetPlans__3d_fullres/fold_2/validation_binary \
  --output_dir /code/hbcnet/data/nnUNet_results/Dataset301_ToothFairy3_77/nnUNetTrainerHBC__nnUNetPlans__3d_fullres/fold_2/validation_binary/pred77_nii_raw_eval \
  --codebook /code/hbcnet/codes/configs/toothfairy3_semantic8_codebook.json \
  --max_label 77 \
  --num_workers 8 \
  --ignore_labels -1

  ##

export nnUNet_extTrainer=/code/hbcnet/codes/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer
export PYTHONPATH=/code/hbcnet/codes/U-Mamba/umamba:$PYTHONPATH

python /code/hbcnet/codes/scripts/run_hbc_sem9_full_test_pipeline.py \
  --run_name M0_full_fold0 \
  --trainer nnUNetTrainerHBCSem9 \
  --model_folder /code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres \
  --folds 0 \
  --output_root /code/hbcnet/data/nnUNet_results/Dataset401_TotalSegmentator117/nnUNetTrainerHBCSem9__nnUNetPlans__3d_fullres/fold_0/test_outputs \
  --checkpoint_name checkpoint_final.pth \
  --overwrite \
  --save_binary_nii \
  --decoded_cc

  ##

=======
# HBC-Net
Official implementation and reproducibility package for HBC-Net: Hierarchy-Conditioned Binary Output Learning for Large-Label 3D Medical Image Segmentation.
>>>>>>> origin/main
