# 09 — Testing Strategy

## Layers

| Layer                 | Where                                      | What                                                                                                                   |
| --------------------- | ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Pipeline unit tests   | `packages/data/pipelines/tests/`           | modality/file classification, catalog, registry, shards, preprocessing math                                            |
| Model unit tests      | `packages/libs/model/tests/`               | modality contracts/adapters, tokenization, masking, multimodal collation, training data, checkpoints, cohorts, metrics |
| Synthetic smoke       | workflow 04/05/06 smoke modes or local CPU | tiny generated recordings/tensors; no imaging downloads                                                                |
| Workflow validation   | local                                      | `actionlint`, shell syntax, `make run 1..6 DRY_RUN=1`                                                                  |
| Landing validation    | `packages/landing`                         | lint, typecheck, Vitest, static production build                                                                       |
| Production validation | self-hosted runners                        | real fMRIPrep/training/cohort outputs; operator-triggered                                                              |

## Required local checks

```bash
uv run --no-sync --project packages/data/pipelines pytest packages/data/pipelines/tests -q
uv run --no-sync --project packages/libs/model pytest packages/libs/model/tests -q
uv run --no-sync --project packages/data/pipelines ruff check packages/data/pipelines/src packages/data/pipelines/tests
uv run --no-sync --project packages/libs/model ruff check packages/libs/model/src packages/libs/model/tests
actionlint .github/workflows/*.yml .github/workflows/*.yaml
pnpm --filter @open.brain.fm/landing run lint
pnpm --filter @open.brain.fm/landing run typecheck
pnpm --filter @open.brain.fm/landing run test
pnpm --filter @open.brain.fm/landing run build
```

## Scientific test requirements

- Unit-test participant splitting with repeated scans and assert participant
  disjointness.
- Unit-test scan aggregation so windows are not mistaken for independent
  participants.
- Unit-test covariate normalization and missing-covariate behaviour.
- Unit-test categorical expansion deterministically.
- Use synthetic multimodal data for optimization-path smoke tests; do not claim
  scientific validity from them.
- Real cohort runs must be inspected for class balance, missing targets,
  lesion-mask coverage, scan counts, and participant counts before
  interpretation.
