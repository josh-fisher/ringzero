## Why
The sealed test of T119 (docs/research/SEALED_TEST_012.md) decided the 0.1.2 models: the 2B systemist (T111 v2,
step 400, turn outcome 73.1% to 88.5% on 722 sealed items) and the 4B systemist (T117, step 600, 85.9% to 92.7%).
The goal judge of T109 ships in both ISOs and stays off by default. `make beta` built the stock models and shipped
the judge only when its file happened to exist.

## What Changes
- `make beta` builds the 2B edition from BETA_2B (default models/systemist-2b-q8_0-v3.asmbin) and the 4B edition from
  BETA_4B (default models/systemist-4b-q4_0mlp-v4.asmbin), and refuses to start when either file or JUDGE is missing.
- `make iso` keeps its stock defaults (MODEL, QUANT, `make model`) for development builds.

## Impact
- Makefile target beta; tools/release.sh; docs/BETA.md, INFO.md, README.md.
- Specs: build-options.
