# open.brain.fm — Product Specification

Product strategy · functional requirements · architecture · data model ·
validation · delivery roadmap

> This document is the product-strategy source. Start with
> [`build-neural-foundation-model.md`](build-neural-foundation-model.md) for the
> step-by-step model-building guide. The normative implementation set is
> [`00`–`12`](#normative-documents). Where this document and the numbered
> documents disagree on implementation detail, the numbered documents govern.

## Normative documents

| #   | Document                                                 | Governs                                                           |
| --- | -------------------------------------------------------- | ----------------------------------------------------------------- |
| 00  | [`00-overview.md`](00-overview.md)                       | Product vision and scope                                          |
| 01  | [`01-requirements.md`](01-requirements.md)               | Functional/non-functional requirements                            |
| 02  | [`02-features.md`](02-features.md)                       | User-visible behaviour                                            |
| 03  | [`03-user-stories.md`](03-user-stories.md)               | User goals and acceptance scenarios                               |
| 04  | [`04-architecture.md`](04-architecture.md)               | Monorepo layout, pipeline stages, orchestration                   |
| 05  | [`05-data-model.md`](05-data-model.md)                   | Catalogs, shards, tensors, checkpoints, cohort manifests, metrics |
| 06  | [`06-api-specification.md`](06-api-specification.md)     | CLIs, workflow dispatch inputs, `scripts/` wrappers               |
| 07  | [`07-ui-ux-design.md`](07-ui-ux-design.md)               | Unified landing page and operator-facing surfaces                 |
| 08  | [`08-tech-stack.md`](08-tech-stack.md)                   | Allowed technologies and dependency policy                        |
| 09  | [`09-testing-strategy.md`](09-testing-strategy.md)       | Test layers, fixtures, acceptance criteria                        |
| 10  | [`10-implementation-plan.md`](10-implementation-plan.md) | Delivered phases and operator-gated remaining work                |
| 11  | [`11-deployment.md`](11-deployment.md)                   | CI, self-hosted runners, GitHub Pages                             |
| 12  | [`12-operations.md`](12-operations.md)                   | Artifacts, object storage, secrets, security, rollback            |

## Product vision

`open.brain.fm` is one monorepo for building, validating, and distributing an
open multimodal neural foundation model from public brain recordings. It
inventories a 968-accession multimodal OpenNeuro seed registry covering fMRI,
EEG, MEG, fNIRS, iEEG, and OPM-MEG support; selects fMRI datasets needing
fMRIPrep fsLR CIFTI preprocessing; tensorizes supported modalities into windowed
`.npz` shards; trains a shared masked spatiotemporal transformer with
modality-specific adapters; and performs explicit participant-disjoint
validation/fine-tuning on stroke-relevant downstream cohorts. Classification
splits are class-stratified at participant level where cohort size permits.

The repository merges the scope of the former `stroke.ai` pipeline repository
and `stroke.model` model repository. The user-facing repository, workflows,
landing page, and release brand are `open.brain.fm`; Python import modules
remain `stroke_ai` and `stroke_model` for stability, while distributions and
CLIs use `open-brain-fm` branding.

## Target users

| Persona        | Primary need                                      | Desired outcome                                 |
| -------------- | ------------------------------------------------- | ----------------------------------------------- |
| ML engineer    | Modality-aware tensor corpus                      | reproducible shard and training workflows       |
| Researcher     | Honest stroke-cohort validation                   | participant-disjoint metrics and provenance     |
| Model consumer | Know whether a checkpoint is safe to download/use | explicit release status and artifact provenance |
| Operator       | Run corpus-scale preprocessing reliably           | bounded self-hosted runner matrices + S3 sync   |
| Visitor        | Understand pipeline and model status              | unified `packages/landing` one-page site        |

## Scope and priorities

- **P0** — multimodal seed registry, cataloguing, deterministic modality-aware
  shard plans, tensorization, fMRIPrep orchestration, modality-aware masked
  autoencoder implementation, CI.
- **P1** — corpus-scale preprocessing, object-storage synchronization,
  foundation training, participant-disjoint fine-tuning and validation
  workflows.
- **P2** — validated checkpoint release, richer uncertainty reporting, external
  stroke cohorts.
- **Out of scope** — clinical deployment, diagnostic claims, derivative
  redistribution without license review, and treating the one-participant
  `ds004498` cohort as cohort-level validation.

## User journeys

### Journey A — smoke-test the merged pipeline

```bash
make run 1 DRY_RUN=1
make run 4 PREPROCESS_MODE=smoke DRY_RUN=1
make run 5 TRAIN_MODE=smoke EPOCHS=1
make run 6 FINETUNE_MODE=smoke
```

### Journey B — corpus-scale production run

1. `01-openneuro-catalog` refreshes the catalog artifacts.
2. `02-openneuro-production` or targeted `03-fmriprep-cifti` preprocesses raw
   BIDS datasets.
3. `04-preprocess-multimodal` tensorizes supported datasets with suitable raw or
   derivative inputs.
4. Tensor shards synchronize to `DATA_BUCKET_URI` object storage.
5. `05-train-foundation` trains the broad multimodal foundation model.
6. `06-stroke-finetune` validates/fine-tunes the stroke-relevant cohorts and
   runs the `ds004498` longitudinal case study.
7. Only then should a release checkpoint be considered.

## Application surface

| Surface                   | Purpose                                                                                                                                           |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `packages/data/pipelines` | `open-brain-fm-pipeline` distribution (`stroke_ai` import): OpenNeuro client, multimodal registry, downloads, fMRIPrep/MNE preprocessing, tensors |
| `packages/libs/model`     | `open-brain-fm-model` distribution (`stroke_model` import): transformer, pretraining, fine-tuning, validation                                     |
| `packages/landing`        | training-recipe, model-status, and workflow Next.js static-export site                                                                            |
| `scripts/`                | workflow dispatch helpers                                                                                                                         |
| `assets/`                 | canonical monochrome branding SVG→PNG pipeline                                                                                                    |
| `.github/workflows/`      | CI, landing CI/deploy, numbered pipeline workflows `01`–`06`                                                                                      |

## Current implementation status

Pipeline catalog/file classification, modality-aware shard planning, resumable
downloads, multimodal tensorization, fMRIPrep orchestration, transformer
pretraining, cohort manifest construction, supervised fine-tuning,
regression/classification metrics, longitudinal case-study scoring, workflow
dispatch wrappers, and unified landing site are implemented.

Not yet complete: real corpus training, real cohort validation, uncertainty
analysis, external validation, license review, and a validated public checkpoint
release. Production runs are operator-triggered.
