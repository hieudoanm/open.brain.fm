# 00 — Overview

Product vision and scope for `open.brain.fm`.

- **What it is:** a monorepo for multimodal public-neural-data corpus
  infrastructure, masked spatiotemporal foundation-model pretraining across
  fMRI, EEG, MEG, fNIRS, iEEG, and OPM-MEG, participant-disjoint stroke-cohort
  validation/fine-tuning, and honest model-artifact distribution.
- **Why it exists:** foundation-model pretraining needs broad, consistently
  governed neural recordings with explicit modality-specific preprocessing. fMRI
  has the most mature production preprocessing path; supported neurophysiology
  uses canonical MNE-based input contracts that still require modality-specific
  scientific validation. Stroke relevance then requires separate labeled
  cohorts, leakage controls, lesion covariates, and clinical-outcome metrics.
  Combining pipeline and model code prevents interface drift.
- **What it is not:** a clinical diagnostic product, a released pretrained
  checkpoint, or proof that broad OpenNeuro pretraining is itself stroke
  validation.
- **Surfaces:** `open-brain-fm-pipeline` CLI (`packages/data/pipelines`),
  `open-brain-fm-*` training/validation CLIs (`packages/libs/model`), six
  numbered GitHub Actions workflows, `scripts/pipeline/01–06` dispatch wrappers,
  a unified one-page Next.js landing site, and canonical branding assets.

## Data position

The multimodal seed registry contains 968 OpenNeuro accessions. It incorporates
the original 960-accession fMRI registry (about 44,002 participants) plus EEG,
MEG, iEEG, and fNIRS exemplars used to exercise non-fMRI support. OPM-MEG is a
distinct supported model/preprocessing modality when BIDS acquisition labels or
paths identify it, but public OPM-MEG pretraining volume remains limited. The
explicit stroke-relevant cohorts are `ds003999`, `ds004884`, and `ds004498`;
only the first two currently support participant-disjoint supervised validation.
`ds004498` is a repeated-session, single-participant longitudinal case study.
