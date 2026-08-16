# 将清理版仓库上传到 GitHub

## 推荐方案：新建干净仓库

1. 在 GitHub 新建空仓库，例如 `HBC-Net`，不要自动生成 README、License 或 `.gitignore`。
2. 解压本代码包并进入根目录。
3. 执行：

```bash
git init
git branch -M main
git add .
git commit -m "Clean paper-aligned HBC-Net release"
git remote add origin https://github.com/<你的账户>/HBC-Net.git
git push -u origin main
```

4. 在 GitHub Actions 中确认 `verify` 和 `pytest` 全部通过。
5. 在正式公开结果前，用真实工件替换所有 `AUTHOR_REQUIRED`，再运行：

```bash
python scripts/verify_repository.py --strict
```

## 保留旧仓库时

建议把旧仓库改名为 `HBC-Net-legacy` 并设为只读，再把新仓库命名为 `HBC-Net`。这种方式比强制覆盖历史更安全，也便于审稿期间解释代码重整过程。

## 大文件

不要直接把 checkpoint、完整预测 NIfTI 或数据集提交到普通 Git 历史。可使用：

- GitHub Release；
- Git LFS；
- Zenodo；
- 机构存储。

无论存放在哪里，都要在 execution manifest 中写入文件 SHA-256 和不可变链接。

## 上传前必须检查

```bash
python scripts/verify_repository.py
pytest -q
python scripts/generate_sha256s.py . --output SHA256SUMS
```

此外必须手动确认：

- 没有患者信息；
- 没有 token、密码、内网地址；
- 没有旧任务的无关命令；
- 没有冲突标记；
- ordinary-binary 码本是唯一活跃码本；
- README 中没有把 AMOS22 写成已经完整复现；
- 已由负责人选择 License。
