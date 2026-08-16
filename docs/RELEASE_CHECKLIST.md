# Public release checklist

## Method consistency

- [ ] `python scripts/verify_repository.py` passes.
- [ ] `pytest -q` passes on a clean environment.
- [ ] Active configs contain only the ordinary-binary TotalSegmentator-v2 codebook.
- [ ] The canonical CSV SHA-256 matches the manuscript.
- [ ] The component-category mapping is verified and every status is changed to `VERIFIED`.

## Historical experiment binding

- [ ] Exact source commit and clean diff are archived.
- [ ] Fold-0 split and nnU-Net plan are added with checksums.
- [ ] The ordinary-binary target-generation log is archived.
- [ ] The progressive environment override appears in the training log.
- [ ] `checkpoint_final.pth` is bound to epoch 1000 and has a checksum.
- [ ] Final decoding configuration and command are archived.
- [ ] Semantic prediction files and checksums are archived.
- [ ] Unrounded per-case/per-class metrics are archived.
- [ ] Categorical baseline record is complete.
- [ ] AMOS22 record is complete or its claim remains explicitly secondary.

## Repository hygiene

- [ ] No merge-conflict markers remain.
- [ ] No unrelated liver, tooth, or other task commands remain in the main README.
- [ ] No absolute local paths, patient identifiers, credentials, or private URLs are committed.
- [ ] Large files are in a release/LFS/external archive, not ordinary Git history.
- [ ] GitHub Actions passes.
- [ ] `SHA256SUMS` is regenerated.

## Legal and publication metadata

- [ ] Project owners select and approve a license.
- [ ] `CITATION.cff` is updated with DOI/publication details after acceptance.
- [ ] Funding, company role, competing interest, and CRediT statements are verified.
- [ ] Dataset licenses and benchmark terms permit the released artifacts.

## Final command

```bash
python scripts/verify_repository.py --strict
```
