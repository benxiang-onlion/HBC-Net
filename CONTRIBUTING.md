# Contributing

Contributions must preserve the paper–code contract.

## Before opening a pull request

```bash
pip install -e ".[dev,nifti]"
ruff check src tests scripts examples
ruff format --check src tests scripts examples
python scripts/verify_repository.py
pytest -q
```

## Changes that require special review

The following are method-defining and must update code, config, tests, documentation, and—when appropriate—the manuscript snapshot together:

- codebook ordering or bit width;
- probability comparator or thresholds;
- invalid-code candidate set or tie break;
- connected-component state, connectivity, category map, or thresholds;
- loss masks, reductions, smoothing, or weights;
- modulation activations, normalization, scale, or detach behavior;
- progressive stage boundaries, learning rates, or trainable modules;
- checkpoint convention or evaluator definition.

Do not change a mutable default without changing the execution manifest schema and alignment tests.

## Data and privacy

Never submit patient data, benchmark images, private server URLs, credentials, access tokens, or logs containing protected information.
