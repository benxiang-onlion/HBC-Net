# nnU-Net-v2 / U-Mamba integration contract

The reported model uses nnU-Net-v2 `3d_fullres` and a six-scale U-Mamba encoder. The exact historical implementation was not supplied as a clean source tree, so this repository does not imitate or silently vendor an uncertain version.

## Encoder contract

An adapter must return six tensors:

```python
[E0, E1, E2, E3, E4, E5]
```

where `E0` has the highest spatial resolution and `E5` is the bottleneck. Channel counts must match the `encoder_channels` passed to `HBCNet3D`.

## Required paper configuration

- six scales;
- append the declared local anisotropic stage when the generated plan has five stages;
- patch `128 x 160 x 160`;
- batch size 2;
- target spacing `1.5 x 1.5 x 1.5 mm`;
- deep supervision disabled;
- left-right mirroring disabled;
- 100 train and 10 validation iterations per epoch;
- 1000 epochs;
- final checkpoint convention;
- sliding-window step 0.5, Gaussian weighting, no mirroring.

## Integration steps

1. Check out the exact external source commit used by the experiment.
2. Add an adapter that exposes the six encoder features without changing their semantics.
3. Instantiate `HBCNet3D` with the exact plan channel widths.
4. Use `labels_to_hbc_targets` and `HBCMultiBranchLoss`.
5. Use `ProgressiveOptimizerController` or reproduce its state changes exactly in the trainer.
6. Ensure target generation reads the normative ordinary-binary JSON/CSV explicitly.
7. Save the source commit, plan, split, environment, checkpoint, and decoder config in an execution manifest.
8. Add an integration test that compares one fixed tensor input/output against the archived implementation.

## Do not

- infer the encoder from a package's current default;
- select a codebook by a stale filename;
- detach `P0` or `Pg` without changing the method;
- use semantic validation selection while claiming the fixed-final convention;
- omit HBC reconstruction or silently toggle semantic post-processing.
