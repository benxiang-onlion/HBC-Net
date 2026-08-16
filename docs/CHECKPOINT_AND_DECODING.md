# Checkpoint, validation, and semantic decoding

## Training-time validation

The paper-aligned training record monitors binary objectives and bit-level overlap. It does not reconstruct the validation set into 117 semantic classes. Its probability-to-bit comparison is strict:

```text
p > 0.5
```

This path must not be described as semantic Overall-Dice checkpoint selection.

## Test checkpoint convention

The corrected manuscript uses a prespecified terminal checkpoint:

```text
checkpoint_final.pth
one-indexed epoch: 1000
```

This convention is valid for a reported table only when the execution manifest binds the prediction files to that checkpoint checksum.

## Final table-generating decoder

The final decoder uses:

```text
p >= 0.5
```

After thresholding:

1. foreground bit 0 maps to background;
2. valid foreground patterns use direct lookup;
3. invalid foreground patterns first use candidates in the predicted assigned group;
4. reserved/unassigned group patterns use all foreground classes;
5. minimum Hamming distance is selected;
6. ties select the lower semantic label ID;
7. the 512-entry table reconstructs labels `0..117`;
8. semantic connected-component filtering is applied after reconstruction.

The difference between `>` and `>=` matters at exactly 0.5 and is tested in `tests/test_decoding.py`.
