## MODIFIED Requirements

### Requirement: Beta build
`make beta` SHALL build ringzero-beta-2b-q8.iso, then ringzero-beta-4b-q4.iso, both with the goal judge JUDGE, then a fresh data disk with the apps in build/beta, and write SHA256SUMS; SOURCE_DATE_EPOCH SHALL default to the last commit time so two runs on the same tree give the same bytes.
Source: Makefile target beta

#### Scenario: Checksums
- **WHEN** `make beta` finishes
- **THEN** build/beta/SHA256SUMS lists the two ISOs and disk.img

## ADDED Requirements

### Requirement: Beta models
`make beta` SHALL take the 2B edition's agent from BETA_2B (default models/systemist-2b-q8_0-v3.asmbin) and the 4B edition's from BETA_4B (default models/systemist-4b-q4_0mlp-v4.asmbin), and SHALL refuse to start, building nothing, when BETA_2B, BETA_4B or JUDGE does not exist.
Source: Makefile target beta, BETA_2B, BETA_4B

#### Scenario: Missing model file
- **WHEN** the user runs `make beta` without models/systemist-2b-q8_0-v3.asmbin
- **THEN** it prints `beta: missing models/systemist-2b-q8_0-v3.asmbin` and stops before building
