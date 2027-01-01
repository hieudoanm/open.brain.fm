# 03 — User Stories

## ML engineer

- **US-1** As an ML engineer, I want a catalogue of usable multimodal OpenNeuro
  datasets so that I can judge corpus coverage by acquisition modality before
  committing compute. _Acceptance:_ `open-brain-fm-pipeline catalog` produces
  JSONL records and a summary without imaging downloads.
- **US-2** As an ML engineer, I want datasets lacking fsLR derivatives selected
  for fMRIPrep so that compute is not wasted. _Acceptance:_ catalog
  classification and production selection distinguish raw, derivative, and fsLR
  inputs.
- **US-3** As an ML engineer, I want modality-labeled fixed-window tensor shards
  so that distributed training does not depend on heterogeneous local
  preprocessing or hidden modality identity. _Acceptance:_ tensor `.npz` files
  contain consistent windows, modality labels, valid-channel masks, and JSON
  provenance sidecars.
- **US-4** As an ML engineer, I want a synthetic multimodal smoke training mode
  so that model and adapter bugs surface in minutes on hosted CI. _Acceptance:_
  `open-brain-fm-train --synthetic --modalities fmri,eeg,meg,fnirs,ieeg,opm-meg`
  completes without imaging data.

## Researcher

- **US-5** As a stroke researcher, I want participant-disjoint validation so
  that repeated scans from the same participant cannot leak across splits.
  _Acceptance:_ metrics output lists participant IDs per split and no
  participant appears in two evaluation partitions.
- **US-6** As a stroke researcher, I want lesion covariates represented
  explicitly so that outcome prediction does not silently ignore lesion burden.
  _Acceptance:_ manifests include lesion volume/presence/count/affine-centre
  summaries when masks are present.
- **US-7** As a researcher, I want `ds004498` treated as a longitudinal case
  study because it has one participant. _Acceptance:_ case-study output is
  labelled as not participant-independent validation.

## Operator

- **US-8** As an operator, I want numbered workflow wrappers so that I can
  dry-run and dispatch the correct pipeline stage without memorizing GitHub CLI
  syntax. _Acceptance:_ `make run 1` through `make run 6` print exact dry-run
  commands and pass only declared workflow inputs.
- **US-9** As an operator, I want old workflow runs cancelled when superseded so
  that expensive runners do not duplicate work. _Acceptance:_ each numbered
  workflow defines a concurrency group with `cancel-in-progress: true`.

## Model consumer / visitor

- **US-10** As a model consumer, I want honest checkpoint status so that I do
  not download or cite unvalidated weights. _Acceptance:_ the landing page
  states that no validated public checkpoint exists until release criteria are
  met.
