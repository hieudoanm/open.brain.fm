# 01 — Requirements

## Functional requirements

### Pipeline (`packages/data/pipelines`)

- **FR-1** `open-brain-fm-pipeline catalog` — paginate the OpenNeuro GraphQL API
  across MRI, EEG, MEG, NIRS/fNIRS, and iEEG facets, fetch recursive file trees
  concurrently, classify modality-specific neural files and companions, and emit
  JSONL plus summary.
- **FR-2** `open-brain-fm-pipeline inspect-dataset` / `summarize` — inspect one
  record or aggregate a catalogue.
- **FR-3** `open-brain-fm-pipeline plan` — build deterministic, size-bounded,
  modality-aware shard plans without splitting multi-file neurophysiology
  recordings.
- **FR-4** `open-brain-fm-pipeline download` / `download-dataset` — resumable
  public-snapshot downloads.
- **FR-5** `open-brain-fm-pipeline tensorize-directory` — normalize/resample
  fsLR CIFTI into fixed fMRI windows by default and, through
  `--pattern`/`--modality`, tensorize supported local EEG/MEG/fNIRS/iEEG/OPM-MEG
  recordings through MNE readers; direct shard preprocessing must apply the same
  multimodal path.
- **FR-6** `open-brain-fm-pipeline fmriprep-command` — render auditable Docker
  commands targeting fsLR 91k.
- **FR-7** `open-brain-fm-pipeline production-preprocess` — download,
  preprocess, tensorize, and report status.
- **FR-8** `open-brain-fm-pipeline train-command` — render the local monorepo
  `torchrun` invocation.
- **FR-9** `open-brain-fm-pipeline update-registry` — refresh the multimodal
  OpenNeuro seed registry using metadata only.

### Model (`packages/libs/model`)

- **FR-10** `open-brain-fm-train` — train the modality-aware masked
  spatiotemporal transformer with synthetic, single-process, or `torchrun`
  distributed execution. Mixed corpora must be sampled as homogeneous modality
  mini-batches with synchronized distributed cardinality, and metrics must
  report per-modality losses.
- **FR-11** `open-brain-fm-cohort` — join BIDS `participants.tsv`, tensor
  sidecars, and lesion-mask summaries into experiment manifests.
- **FR-12** `open-brain-fm-finetune` — perform supervised
  regression/classification fine-tuning with participant-disjoint holdout or
  outer participant-grouped k-fold validation.
- **FR-13** `open-brain-fm-case-study` — score repeated-session `ds004498`
  tensors as a longitudinal case study without presenting it as
  participant-independent validation.
- **FR-14** outcome heads must accept covariates, including tabular clinical
  fields and lesion-mask volume/presence/count/affine-centre summaries.

### Automation and distribution

- **FR-15** workflows `01`–`06` must be manually dispatchable, use concurrency
  cancellation, and expose inputs exactly matching the root `Makefile` wrappers.
- **FR-16** smoke modes must run on hosted runners without imaging downloads;
  production modes must require self-hosted large-storage/GPU runners.
- **FR-17** the landing page must combine pipeline explanation, honest
  checkpoint status, source download links, workflow status badges, and
  dataset-scope information.

## Non-functional requirements

- **NFR-1** no imaging downloads or heavy preprocessing in local development or
  unit tests.
- **NFR-2** metadata operations must be deterministic for identical inputs.
- **NFR-3** participant identity must never cross train/validation/test
  boundaries.
- **NFR-4** artifacts must include enough provenance to identify dataset,
  participant, session, task, run, modality, config, checkpoint, validation
  split, and software version.
- **NFR-5** secrets and licenses must live only in GitHub Actions secrets.
- **NFR-6** public claims must distinguish broad pretraining, stroke-specific
  validation, and case-study evidence.
