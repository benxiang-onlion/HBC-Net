# Dataset record

## TotalSegmentator-v2

The manuscript uses 1,228 CT volumes with 117 foreground structures. The declared split is 1,082 training, 57 validation, and 89 held-out test cases. Dataset files are not redistributed by this repository. Obtain them from the benchmark provider and comply with its license and terms.

Repository configuration:

```text
spacing: 1.5 x 1.5 x 1.5 mm
patch:   128 x 160 x 160
batch:   2
deep supervision: disabled
left-right mirroring: disabled
```

The exact split and plan must be added as checksummed artifacts.

## AMOS22-CT

The manuscript describes the official CT partition as 200 training, 100 validation, and 200 hidden-test volumes, with 15 foreground organs. Dataset files are not redistributed. The supplied experiment record contains aggregate server scores only; see `docs/AMOS22_STATUS.md`.

## Privacy and governance

Only de-identified public benchmark data should be used. Do not commit source images, annotations, hidden-test data, patient metadata, or access credentials to this repository.
