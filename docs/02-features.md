# 02 — Features

User-visible behaviour of `open.brain.fm`.

## Cataloguing and preprocessing

- The checked-in multimodal seed registry contains 968 OpenNeuro accessions. It
  incorporates the original 960-dataset fMRI registry (about 44,002
  participants) plus non-fMRI exemplar datasets.
- `scripts/update-openneuro-registry.sh` refreshes the registry with a
  metadata-only scan.
- The catalog workflow inventories raw BOLD/CIFTI inputs plus EEG, MEG, iEEG,
  fNIRS, companion, and CTF-container files before imaging data move.
- Corpus-scale and targeted fMRIPrep workflows produce fsLR 91k CIFTI outputs on
  self-hosted large-storage runners; those workflows remain fMRI-specific.
- Multimodal tensorization writes fixed-length `.npz` windows, modality labels,
  valid-channel masks, and JSON provenance sidecars.

## Foundation model

- Masked autoencoding over modality-specific contiguous space-time neural
  patches.
- fMRI, EEG, MEG, fNIRS, iEEG, and OPM-MEG input/output adapters share one
  transformer trunk and learned modality embeddings.
- fsLR-oriented fMRI patching, sensor-preserving electrophysiology/fNIRS
  patching, zero-padding to patch boundaries, validity-aware reconstruction, and
  explicit model-size presets (`smoke`, `xtiny`, `tiny`, `small`, `base`,
  `large`).
- Production training consumes every `.npz` recursively below the configured
  tensor root and groups mixed batches by modality.
- Synthetic multimodal smoke training validates the optimization path on hosted
  runners.

## Stroke validation and fine-tuning

Implemented experiment configs:

| Experiment             | Dataset    | Type           | Target                         |
| ---------------------- | ---------- | -------------- | ------------------------------ |
| `ds003999-post-score`  | `ds003999` | regression     | post-treatment Vasserman score |
| `ds003999-improvement` | `ds003999` | regression     | `pre_score - post_score`       |
| `ds004884-wab-aq`      | `ds004884` | regression     | WAB aphasia quotient           |
| `ds004884-wab-type`    | `ds004884` | classification | WAB aphasia type               |

- Participant-disjoint holdout and outer participant-grouped k-fold validation
  are supported.
- Covariates include available age/sex/clinical fields plus lesion-mask volume,
  presence, count, and affine-space centre summaries.
- Regression metrics: MAE, RMSE, R². Classification metrics: accuracy, balanced
  accuracy, macro-F1, AUROC for binary problems, and confusion matrices.
- Scan-level metrics are aggregated over windows to avoid treating windows as
  independent subjects.
- `ds004498` is scored longitudinally but excluded from supervised cohort-level
  validation because it currently contains one participant.

## Unified landing page

- One home page explaining the multimodal training recipe and six numbered
  workflows.
- Model architecture and honest checkpoint-release status.
- Source/archive download links; no fake pretrained-weight download.
- Flat workflow status badges for pipeline workflows `01`–`06`.
- Monochrome branding: white/black only, with red reserved for errors.
