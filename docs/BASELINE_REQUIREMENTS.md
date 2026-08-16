# Categorical U-Mamba reference requirements

The categorical U-Mamba reference is part of the primary complete-pipeline comparison. The shared protocol variables are encoded in `configs/categorical_umamba/baseline.template.yaml`, but the supplied materials did not establish the exact categorical loss, parameter count, immutable architecture configuration, checkpoint checksum, or prediction manifest.

Before release, archive:

- exact trainer and source commit;
- exact categorical objective, reduction, smoothing, ignore-label, empty-target, and deep-supervision behavior;
- flat decoder architecture configuration;
- parameter count for both compared models under the executed plans;
- terminal checkpoint checksum and epoch;
- semantic prediction manifest;
- evaluator source/version shared with HBC-Net.

Do not label the comparison as loss-matched or parameter-matched unless those records establish it. The defensible claim is a controlled complete-pipeline comparison sharing data, encoder family, preprocessing, training budget, checkpoint convention, and spatial inference.
