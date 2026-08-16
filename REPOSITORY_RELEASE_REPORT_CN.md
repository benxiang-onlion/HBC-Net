# HBC-Net GitHub 清洁发布报告

## 发布定位

本目录是与 *Neurocomputing* 技术补正稿一致的 GitHub 清洁发布候选版。它不是对旧仓库的简单整理，而是按照“论文主张—机器可读配置—实现—测试—执行工件”五层关系重新建立的代码资产。

## 已由自动检查保证的一致性

当前非严格检查验证以下核心规范：

- TotalSegmentator-v2 使用唯一的 ordinary-binary、MSB-first、`1+4+4` HBC；
- 117 个前景标签和背景均可确定性编码与解码；
- 规范 CSV 的 canonical SHA-256 为 `24e36426c215e5102652a1347abba52ed68e2ec3493647c8aa99ca6906c2a42f`；
- 512 项 pattern-to-label 表与运行时解码器逐项一致；
- 非法前景码采用同组优先的受限 Hamming 修复，平局取较小标签 ID；
- gated-affine modulation 使用 sigmoid gate、tanh affine term、affine InstanceNorm3d、残差尺度 0.1，且粗层概率不 detach；
- masked BCEWithLogits 的分母下限为 `1e-8`，soft-Dice 平滑项为 `1e-5`；
- 渐进训练为 1–10、11–40、41–50、51–1000 四阶段，并在阶段切换时重建 AdamW；
- 训练期 bit monitor 使用 `p>0.5`，最终语义解码使用 `p>=0.5`；
- 最终输出为标签 `0..117` 的语义体，而不是九张 bit map；
- 后处理在语义重建后进行，采用三维 26 邻域连通域；
- TotalSegmentator-v2 evaluator 使用 reference-present class Dice；
- 论文快照、补充材料、配置、码本、审计值和报告聚合数值通过联合检查。

## 当前验证结果

```text
37 repository-alignment checks passed
1 author-verification warning
0 failures
20 unit tests passed
Python source compilation passed
```

唯一警告是 `artifacts/postprocessing/totalseg117_component_categories.csv` 中的类别到后处理阈值组映射仍需与产生论文表格的历史 decoder 逐项核对。阈值公式和六组阈值已固化，但在没有历史运行脚本的情况下，不把推断映射伪装成已验证事实。

## 有意不伪造的内容

下列项目未出现在作者提供的可核验工件中，因此仓库使用显式占位符、模板和严格检查，而不是猜测：

- 实际 U-Mamba/nnU-Net-v2 源代码 commit 与工作区 diff；
- TotalSegmentator-v2 fold-0 split 和 generated plan；
- ordinary-binary 训练检查点、训练日志和最终预测；
- categorical U-Mamba 的精确 loss、参数量、checkpoint 与 prediction manifest；
- AMOS22 的 taxonomy/codebook、训练配置、提交编号、single/ensemble、pretraining、TTA 与预测记录；
- 项目软件许可证。

这些内容不影响核心方法代码的可测试性，但会阻止“历史实验已被独立完整复现”的强声明。

## 两级发布门禁

日常代码一致性检查：

```bash
python scripts/verify_repository.py
pytest -q
```

投稿或结果归档前的严格检查：

```bash
python scripts/verify_repository.py --strict
```

严格检查必须在真实 split、plan、checkpoint、manifest、categorical baseline 记录和 AMOS22 记录补齐后通过。大型工件可以放在 GitHub Release、Git LFS 或 Zenodo，但必须在 execution manifest 中记录不可变链接和 SHA-256。

## 推荐上传方式

1. 将旧仓库改名为 `HBC-Net-legacy` 并设为只读，保留历史证据。
2. 用本目录建立新的 `HBC-Net` 仓库，避免把旧冲突标记和错误默认配置带回主分支。
3. 由负责人选择许可证并替换 `LICENSE_SELECTION_REQUIRED.md`。
4. 推送后确认 GitHub Actions 的 CI 与 Codebook integrity 工作流全部通过。
5. 补齐真实历史工件，再让严格检查转为全绿。

完整命令见 `docs/UPLOAD_TO_GITHUB_CN.md`。
