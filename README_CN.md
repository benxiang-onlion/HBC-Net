# HBC-Net 清理版 GitHub 仓库说明

这是与 *Neurocomputing* 技术补正稿对齐的全新代码仓库候选版本。它把论文中的普通二进制码本、损失函数、层级调制、渐进训练、九位到 117 类重建、连通域后处理、评价规则和执行工件绑定全部拆成明确、可测试、可审计的文件。

## 这次重建解决了什么

- 活跃配置只使用 ordinary binary，且绑定规范 SHA-256；
- 训练期位级阈值 `p>0.5` 与最终语义解码 `p>=0.5` 分开定义；
- 最终输出明确为 `0..117` 的语义体，而非九张 bit map；
- 非法码修复、同组优先、低标签 ID 决胜均有代码和测试；
- 26 邻域连通域过滤及六类阈值均有机器可读文件；
- 渐进阶段、学习率、参数冻结、AdamW 重建、动量重置和梯度裁剪均有代码；
- 论文、补充材料、配置、码本和测试由 `scripts/verify_repository.py` 联合核验；
- 运行结果必须通过 manifest 绑定源代码、split、plan、码本、checkpoint、解码配置和预测文件。

## 首次检查

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,nifti]"
python scripts/verify_repository.py
pytest -q
```

## 投稿前严格检查

```bash
python scripts/verify_repository.py --strict
```

严格检查当前会主动失败，因为历史运行的精确 U-Mamba commit、split、plan、checkpoint、预测文件、categorical baseline 细节和 AMOS22 运行记录并未由你提供。我没有伪造这些文件。把真实工件放入仓库并替换 `AUTHOR_REQUIRED` 后，严格检查才应通过。

## 上传到 GitHub

完整步骤见 [`docs/UPLOAD_TO_GITHUB_CN.md`](docs/UPLOAD_TO_GITHUB_CN.md)。建议新建干净仓库或使用 orphan branch，不要把旧仓库中的冲突标记、无关任务命令和混乱默认配置继续带入主分支。

## 最关键的规范文件

```text
configs/totalseg117/train.yaml
configs/totalseg117/decode.yaml
configs/totalseg117/evaluator.yaml
artifacts/codebooks/hbc_codebook_totalseg117_binary.csv
artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json
artifacts/postprocessing/totalseg117_component_thresholds.yaml
artifacts/postprocessing/totalseg117_component_categories.csv
scripts/verify_repository.py
```

## 法律事项

我没有替作者选择软件许可证。公开前请阅读 `LICENSE_SELECTION_REQUIRED.md` 并由项目负责人决定 MIT、Apache-2.0、GPL 或其他许可。
