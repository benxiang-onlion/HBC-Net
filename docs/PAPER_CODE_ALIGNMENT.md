# Paper–code alignment contract

This document states which repository object implements each method claim in the corrected *Neurocomputing* manuscript. It is intended to prevent a future README, default path, or inference script from silently changing the experimental identity.

## Normative TotalSegmentator-v2 instance

| Claim | Normative artifact | Runtime implementation | Test/guard |
|---|---|---|---|
| 117 foreground labels and background | codebook CSV | `HBCCodebook` | row-count and contiguous-ID checks |
| One foreground + four group + four leaf bits | CSV/JSON | `HBCCodebook`, `HBCNet3D` | width tests |
| Group and leaf use ordinary unsigned binary, MSB first | CSV/JSON | `HBCCodebook._validate_contract` | every row is reconstructed from integer coordinates |
| Reserved group pattern `1111`; leaf indices 14–15 unassigned | codebook geometry | decoder table | finite-space audit |
| Canonical CSV digest | manuscript, supplement, CSV/JSON | repository verifier | exact SHA-256 check |
| Valid codes invert exactly | CSV | direct lookup | round-trip test over labels 0–117 |
| Invalid foreground patterns use same-group candidates when available | paper equation | `decode_pattern_string` | invalid-pattern tests and audit |
| Ties use lower label ID | paper equation | `decode_pattern_string` | reserved-group/tie tests |

## Network and optimization

| Claim | Code object | Important fixed value |
|---|---|---|
| Six encoder scales `E0..E5` | `SixScaleEncoder` protocol | highest resolution to bottleneck |
| Independent foreground/group/leaf decoders | `HierarchyDecoder3D` instances | three parameter sets |
| Up block resizes, projects, adds, refines | `UpBlock3D` | trilinear, `align_corners=False` |
| Binary head = residual, 3x3x3, GELU, 1x1x1 | `BinaryHead3D` | branch widths 1/4/4 |
| Group conditioning uses `E`, `F`, `P0` | `GatedAffineModulation3D` | no detach |
| Leaf conditioning additionally uses `G`, `Pg` | `HBCNet3D.forward` | no detach |
| Sigmoid gate, tanh affine, residual scale 0.1 | `GatedAffineModulation3D` | exact activations/scale |
| Masked BCE denominator floor | `masked_bce_with_logits` | `1e-8` |
| Per-sample/per-bit spatial Dice | `masked_soft_dice_loss` | smooth `1e-5` |
| Group/leaf masks only foreground | `labels_to_hbc_targets` | `y>0` |
| Empty foreground crop gives zero group/leaf loss | losses/tests | exact zero |
| AdamW rebuilt at stage transitions | `ProgressiveOptimizerController` | moments reset |
| Weight decay and clipping | config/helpers | `3e-5`, norm `5.0` |

## Validation, checkpoint, and final semantic output

| Stage | Comparator/operation | Repository location |
|---|---|---|
| Training-time bit monitoring | `p > 0.5`, no semantic decoding | `configs/totalseg117/train.yaml` |
| Report-generating semantic decoder | `p >= 0.5` | `configs/totalseg117/decode.yaml` |
| Valid pattern | direct lookup | `HBCCodebook` |
| Invalid foreground pattern | group-prioritized constrained Hamming repair | `HBCCodebook` |
| Semantic label range | `0..117` | decoder tests |
| Semantic post-processing | class-wise 26-connectivity | `postprocessing.py` |
| Reported evaluation object | post-processed semantic NIfTI | decode/evaluator docs |
| Checkpoint convention | fixed epoch-1000 `checkpoint_final.pth` | train config/manifest template |

The checkpoint convention is a manuscript-aligned declaration, not proof about an old checkpoint. A real execution manifest must provide the file checksum and training log.

## Evaluation and evidence boundaries

- TotalSegmentator-v2 Dice is computed only for cases where a class is present in the reference, then averaged case-to-class and class-to-overall.
- Absent-reference false positives are not quantified by that summary.
- No TotalSegmentator-v2 surface metric is claimed.
- One run per in-house configuration does not establish seed-level uncertainty or statistical significance.
- The 3.01-point difference is a complete-pipeline observation. The two systems differ in representation, decoder topology, objective, branch activation, semantic decision, and HBC-specific reconstruction/post-processing.
- AMOS22 values are retained as author-reported aggregates until the execution record is completed.

## External backbone boundary

The code in `src/hbcnet` implements the paper-specific HBC layer. The exact U-Mamba/nnU-Net implementation used to produce a checkpoint is not inferred. The execution manifest must bind:

1. source commit and clean worktree;
2. nnU-Net plans and split checksums;
3. external dependency versions;
4. exact checkpoint and training log;
5. prediction and evaluator checksums.
