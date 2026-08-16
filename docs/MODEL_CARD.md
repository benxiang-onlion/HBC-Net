# HBC-Net model card

## Intended use

Research on structured output representations for mutually exclusive large-label 3D medical image segmentation. The paper studies TotalSegmentator-v2 and reports a secondary AMOS22-CT aggregate.

## Model output

For the TotalSegmentator-v2 instance, the neural output has nine channels:

```text
foreground: 1
group:      4
leaf:       4
```

These channels are not the deployment output. They are deterministically reconstructed into a semantic volume with background and 117 foreground labels.

## Architecture boundary

The repository implements HBC-specific decoders, conditioning, targets, objectives, and decoding. The reported encoder is U-Mamba within nnU-Net-v2. Exact attribution of a checkpoint requires the external source commit and plan in the execution manifest.

## Limitations

- expert-defined, order-sensitive hierarchy;
- fixed root–group–leaf depth;
- minimum Hamming distance one and many valid-to-valid one-bit transitions;
- hard thresholding discards probability magnitude;
- one reported run per in-house configuration;
- TotalSegmentator-v2 present-class Dice omits absent-reference cases;
- no TotalSegmentator-v2 surface metric;
- aggregate-only AMOS22 record in the supplied materials;
- no claim of lower complete-network latency or peak memory.

## Clinical status

Research software only. It is not a medical device and must not be used for diagnosis, treatment planning, or autonomous clinical decisions without independent validation and regulatory review.
