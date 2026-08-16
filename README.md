# HBC-Net

**Hierarchy-Conditioned Binary Output Learning for Large-Label 3D Medical Image Segmentation**

This repository is a clean, paper-aligned release candidate for the *Neurocomputing* manuscript. It replaces mutable defaults and mixed task instructions with one explicit method specification, one normative TotalSegmentator-v2 codebook, one deterministic semantic decoder, tested HBC-specific modules, and machine-readable execution manifests.

> **Release status**
>
> The HBC-specific method implementation and paper/config alignment checks are complete. The exact historical U-Mamba/nnU-Net source commit, split, plan, checkpoints, prediction files, categorical-reference record, and AMOS22 execution record were not present in the supplied materials and are therefore **not fabricated here**. Add those real artifacts before making a full reproducibility claim. Run `python scripts/verify_repository.py --strict` to see every unresolved item. The current state is summarized in [`RELEASE_STATUS.md`](RELEASE_STATUS.md).

## Method identity

The TotalSegmentator-v2 method instance is fixed as follows:

- 117 foreground labels plus background;
- one foreground bit, four group bits, and four leaf bits;
- unsigned ordinary binary, most-significant bit first, for both hierarchy fields;
- canonical CSV SHA-256:

```text
24e36426c215e5102652a1347abba52ed68e2ec3493647c8aa99ca6906c2a42f
```

The active configuration never selects an alternative leaf encoding. The normative artifacts are:

```text
artifacts/codebooks/hbc_codebook_totalseg117_binary.csv
artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json
artifacts/codebooks/codebook_audit_binary.json
artifacts/codebooks/totalseg117_pattern_to_label.csv
artifacts/codebooks/totalseg117_pattern_to_label.json
```

## Paper-to-code map

| Manuscript element | Repository implementation | Automated check |
|---|---|---|
| Ordinary-binary 1+4+4 codebook | `src/hbcnet/codebook.py`, `artifacts/codebooks/` | `tests/test_codebook.py` |
| Semantic labels to branch targets | `src/hbcnet/targets.py` | `tests/test_targets_and_losses.py` |
| Masked Dice + BCEWithLogits | `src/hbcnet/losses.py` | `tests/test_targets_and_losses.py` |
| Bounded gated-affine modulation | `src/hbcnet/modules.py` | `tests/test_model.py` |
| Three hierarchy-aligned decoders | `src/hbcnet/model.py` | `tests/test_model.py` |
| Progressive stage activation | `src/hbcnet/progressive.py`, `configs/totalseg117/train.yaml` | `tests/test_progressive.py` |
| Validation `p>0.5` versus final decoder `p>=0.5` | `configs/totalseg117/`, `src/hbcnet/decoding.py` | `tests/test_decoding.py` |
| Lookup and constrained Hamming repair | `src/hbcnet/codebook.py`, `src/hbcnet/decoding.py` | `tests/test_codebook.py` |
| 117-class semantic reconstruction | `scripts/decode_hbc_volume.py` | `tests/test_decoding.py` |
| Class-wise 26-connected filtering | `src/hbcnet/postprocessing.py`, `artifacts/postprocessing/` | `tests/test_postprocessing.py` |
| Reference-present class Dice | `src/hbcnet/metrics.py` | `tests/test_metrics.py` |
| Execution tuple and checksums | `src/hbcnet/manifests.py`, `scripts/make_run_manifest.py` | `tests/test_manifests.py` |
| Paper/config/artifact consistency | `scripts/verify_repository.py` | GitHub Actions |

A more detailed matrix is provided in [`docs/PAPER_CODE_ALIGNMENT.md`](docs/PAPER_CODE_ALIGNMENT.md).

## Final TotalSegmentator-v2 inference chain

```text
checkpoint_final.pth at epoch 1000
  -> nine-logit nnU-Net sliding-window prediction
  -> sigmoid probabilities
  -> per-bit p >= 0.5
  -> ordinary-code direct lookup
  -> group-prioritized constrained Hamming repair for unassigned foreground patterns
  -> lower-label-ID tie break
  -> dense semantic volume with labels 0..117
  -> class-wise 26-connected component filtering
  -> semantic Dice evaluation
```

The bit maps are intermediate outputs. The evaluated task output is the reconstructed semantic volume.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev,nifti]"
```

The package requires Python 3.10 or newer, PyTorch, NumPy, SciPy, and PyYAML. NIfTI commands additionally use NiBabel.

## Verify the clean repository

```bash
python scripts/verify_repository.py
pytest -q
```

The first command verifies the codebook digest, finite code-space audit, loss constants, progressive schedule, threshold comparators, component rules, paper snapshot, and reported aggregate values.

The strict pre-submission check is deliberately stronger:

```bash
python scripts/verify_repository.py --strict
```

It fails until real source/split/plan/checkpoint/prediction artifacts and the missing author records replace all `AUTHOR_REQUIRED` values.

## Minimal executable examples

Decode exact codewords in NumPy:

```bash
python examples/decode_numpy.py
```

Run one synthetic forward/backward step through the HBC-specific architecture:

```bash
python examples/synthetic_train_step.py
```

The tiny convolutional encoder used by the example is test-only. It is not represented as the U-Mamba encoder used for the paper results.

## Decode saved maps

For a channel-first NumPy probability array with shape `[9,D,H,W]`:

```bash
python scripts/decode_hbc_volume.py \
  probabilities.npy \
  semantic_labels.npy
```

For logits:

```bash
python scripts/decode_hbc_volume.py \
  logits.nii.gz \
  semantic_labels.nii.gz \
  --input-kind logits
```

The default command uses `configs/totalseg117/decode.yaml`, including the `>=0.5` comparator, same-group constrained repair, lower-ID tie rule, and semantic connected-component filter.

## Progressive training configuration

The manuscript-aligned override is explicit:

```bash
export HBC_PROGRESSIVE_TRAINING="1"
export HBC_PROGRESSIVE_SCHEDULE="root:10:3e-4;group:40:2e-4;inner:50:1e-4;joint:1000:5e-5"
```

The four one-indexed stages are:

| Stage | Epochs | Active hierarchy | Learning rate |
|---|---:|---|---:|
| Foreground | 1–10 | encoder + foreground branch | `3e-4` |
| Group | 11–40 | foreground + group | `2e-4` |
| Leaf | 41–50 | all branches | `1e-4` |
| Joint | 51–1000 | all branches | `5e-5` |

AdamW is rebuilt at each transition, resetting its moments. Weight decay is `3e-5`, and gradients are clipped to norm 5.0.

## Backbone integration

The paper uses nnU-Net-v2 `3d_fullres` with a six-scale U-Mamba encoder. That external implementation must be bound to a source commit and plan checksum; it must not be guessed from a package default.

The clean HBC implementation accepts an encoder returning `[E0,...,E5]`, highest resolution to bottleneck. Integration requirements and a migration checklist are in [`integrations/nnunetv2/README.md`](integrations/nnunetv2/README.md).

## Reported aggregate values

The repository includes a provenance-marked transcription in `artifacts/results/reported_aggregate_metrics.json`:

| Experiment | Result | Evidence boundary |
|---|---:|---|
| TotalSegmentator-v2 HBC-Net | 87.24% Overall Dice | one fixed complete-pipeline run |
| TotalSegmentator-v2 categorical U-Mamba | 84.23% Overall Dice | one fixed complete-pipeline reference run |
| Observed difference | +3.01 points | not a code-only effect; no seed uncertainty |
| AMOS22-CT | 92.13% mDice, 83.67% mNSD | author-reported aggregate server values; execution record incomplete |

These JSON values are not presented as newly recomputed evaluator output.

## Required execution manifest

A result should be released with a single manifest binding:

```text
source commit
split checksum
plan checksum
ordinary-binary codebook checksum
checkpoint checksum and epoch
complete training configuration
complete decoding configuration
semantic prediction checksums
evaluator identity
```

Generate it from actual files:

```bash
python scripts/make_run_manifest.py \
  --experiment-id totalseg117_hbc_semantic9_ordinary_binary \
  --split /path/to/fold0.json \
  --plan /path/to/nnUNetPlans.json \
  --checkpoint /path/to/checkpoint_final.pth \
  --checkpoint-epoch 1000 \
  --prediction /path/to/case_001.nii.gz \
  --output artifacts/results/totalseg117_execution_manifest.json
```

## Important unresolved author actions

1. Confirm the exact U-Mamba/nnU-Net source commit and clean diff.
2. Add the executed fold-0 split and generated plan with SHA-256 values.
3. Add the exact ordinary-binary-trained checkpoint and its training log.
4. Verify the label-to-component-category file against the table-generating decoder.
5. Archive semantic predictions and unrounded per-case/per-class results.
6. Complete the categorical-reference loss, architecture, parameter count, checkpoint, and prediction record.
7. Complete the AMOS22 taxonomy, codebook, run configuration, server submission ID/date, model/ensemble, pretraining, TTA, and prediction record.
8. Select a software license before declaring the repository open source.

## Repository layout

```text
artifacts/       normative codebook, post-processing definitions, result records
configs/         manuscript-aligned training/decoding/evaluation configurations
src/hbcnet/      tested HBC-specific Python package
tests/           behavioral and paper-alignment tests
scripts/         verification, decoding, evaluation, and manifest tools
integrations/    nnU-Net-v2/U-Mamba integration contract
paper/           frozen corrected manuscript and supplement source snapshot
docs/            reproducibility, migration, and release documentation
.github/         continuous integration and issue templates
```

## Citation

Use [`CITATION.cff`](CITATION.cff). Update the journal volume, DOI, and publication year after acceptance.

## License

No open-source license has been selected on behalf of the authors. See [`LICENSE_SELECTION_REQUIRED.md`](LICENSE_SELECTION_REQUIRED.md) before public release.
