# AMOS-CT HBC-Sem9 补丁验证报告

构建日期：2026-08-13

## 已完成验证

1. `nnUNetTrainerHBCSem9AMOS.py`、AMOS pipeline、AMOS evaluator 及两个共享兼容补丁均通过 Python 语法编译。
2. YAML 与 JSON 均可解析；label tree 共 20 个节点，父子关系、`label_to_path`、`class_from_path` 一致。
3. codebook 的标签集合严格为 `0..15`，15 个前景 `(group, inner)` 组合无重复，编码布局为 `1 + 4 + 4`，inner 使用 Gray code。
4. 使用工程现有 `HBCSemantic9CodebookTotalSeg` 对标签 `0..15` 做 `label -> 9 bits -> label` 穷举往返，全部精确还原。
5. AMOS 病例 ID 回归测试通过：
   - `amos_0001_0000.nii.gz -> amos_0001`（原始图像模式）
   - `amos_0001.nii.gz -> amos_0001`
   - `amos_0001_sem9_prob.npz -> amos_0001`
   - `s0013_0000.nii.gz -> s0013`（保持现有数据命名兼容）
6. Predictor 病例发现测试覆盖 `amos_0000` 至 `amos_0004`，病例编号保持唯一，多模态文件可正确归入同一病例。
7. 五个合成病例完成 `Sem9 NPZ -> 工程通用 decoder -> AMOS evaluator -> Excel` 端到端测试：
   - 5 个病例均生成独立解码标签；
   - 无 invalid code；
   - 解码体素与合成真值完全一致；
   - `Solid Organs`、`Digestive/Biliary`、`Vessels`、`Pelvic Organs` 和 `Overall` 的 Dice 均为 1。
8. AMOS 一键 pipeline 的两条分支均完成冒烟测试：
   - 有标签时生成 Excel 与 CSV；
   - 无 `labelsTs` 时完成预测/解码阶段并自动跳过评估，不报错退出。
9. AMOS Trainer 的 codebook 自动发现、标签集合校验、静态网络构建委托和错误 codebook 防护已用轻量基类桩验证。

## 未在当前构建环境执行

- 未运行真实 AMOS 数据的 nnU-Net 规划/预处理、GPU 训练或 checkpoint 推理，因为上传包中不含 AMOS 影像、AMOS checkpoint 或 GPU 运行上下文。
- 当前容器未安装项目 requirements 中声明的 `nibabel` 和完整 nnU-Net 依赖。NIfTI 解码/评估冒烟测试使用了 API 兼容的轻量测试替身；在实际环境中请先安装工程自带 `requirements_hbc_umamba_existing.txt` 或 `environment_hbc_umamba_existing.yml`。

这些限制不影响补丁文件的静态一致性与编码/解码逻辑验证，但真实训练结果仍需在你的 AMOS 数据和训练环境中确认。
