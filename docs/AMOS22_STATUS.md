# AMOS22-CT release status

The manuscript contains one author-reported official-server aggregate:

```text
mDice: 92.13%
mNSD: 83.67%
```

No AMOS22 execution artifact was supplied with the materials used to construct this repository. Consequently, the repository does not invent a taxonomy, codebook, patch plan, optimizer, checkpoint rule, ensemble declaration, or submission identifier.

Complete `configs/amos22_ct/author_record.template.yaml` from the actual run before presenting AMOS22 as reproducible evidence. At minimum provide:

- ordered group/leaf taxonomy;
- `Ng`, maximum group size, and output width;
- codebook CSV/JSON and checksum;
- preprocessing, spacing, patch, and batch size;
- optimizer, schedule, seed, and checkpoint rule;
- source/checkpoint checksums;
- single model versus ensemble;
- external data/pretraining and test-time augmentation declarations;
- official server submission ID and date;
- per-organ values and prediction artifacts when permitted.

Until then, retain the manuscript's bounded wording: supplementary cross-dataset aggregate evidence, not a controlled ranking or causal test.
