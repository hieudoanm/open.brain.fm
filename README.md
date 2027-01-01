# open.brain.fm

**How to train a multimodal brain foundation model from open neural data.**

This repository is an executable training recipe, not just a model card. It
shows how to move from governed public brain recordings to a trained masked
spatiotemporal transformer, then how to validate that encoder before treating it
as a foundation model.

The implementation covers six acquisition families in one shared pretraining
system:

- functional MRI (`fmri`);
- scalp electroencephalography (`eeg`);
- magnetoencephalography (`meg`);
- functional near-infrared spectroscopy (`fnirs`);
- intracranial EEG (`ieeg`); and
- optically pumped magnetometer MEG (`opm-meg`, canonical key `opm_meg`).

The complete implementation is in this repository:

- dataset registry, modality detection, preprocessing, and tensorization:
  `packages/data/pipelines`;
- modality-aware masking model, training, checkpointing, and validation:
  `packages/libs/model`;
- compact runnable multimodal training example:
  `examples/build_neural_foundation_model.py`;
- extended walkthrough:
  [`docs/build-neural-foundation-model.md`](docs/build-neural-foundation-model.md).

> Scientific boundary: training across broad neural data can produce reusable
> representations; it does not by itself establish cross-modal grounding or
> clinical utility. The fMRI production path is the most mature because it can
> use fMRIPrep/fsLR derivatives. EEG/MEG/fNIRS/iEEG/OPM-MEG tensorization is
> implemented as a canonical research preprocessing baseline, but modality- and
> device-specific artifact pipelines remain an active validation surface.
> Downstream claims require participant-disjoint validation, uncertainty
> analysis, and external replication.

## What is being trained?

`OpenBrainFoundationModel` is a masked autoencoder over modality-specific
space-time neural windows. Every modality is reduced to the same conceptual
training unit:

```text
one window: (channels, time)
```

but sampling rate, window length, patch width, and channel count are not forced
to be identical across modalities. Each modality gets its own input projection
and reconstruction head. The transformer encoder/decoder trunk is shared, and
learned modality embeddings tell the shared trunk which sensor system produced
the batch. All six modalities are enabled in `OpenBrainModelConfig` by default;
pass `--modalities` or edit the serialized config to train a subset.

| Modality  | Canonical training contract                    | Spatial patch       | Temporal patch    | Input families                             |
| --------- | ---------------------------------------------- | ------------------- | ----------------- | ------------------------------------------ |
| `fmri`    | 16 s at 1 Hz; fsLR 91k grayordinates preferred | 714 grayordinates   | 2 volumes         | CIFTI dense timeseries / normalized matrix |
| `eeg`     | 8 s at 200 Hz                                  | 1 channel           | 200 samples (1 s) | EDF, BDF, BrainVision, EEGLAB, FIF         |
| `meg`     | 8 s at 200 Hz                                  | 1 sensor            | 200 samples (1 s) | FIF, CTF `.ds` containers                  |
| `fnirs`   | 16 s at 20 Hz                                  | 1 channel           | 40 samples (2 s)  | SNIRF                                      |
| `ieeg`    | 8 s at 500 Hz                                  | 1 electrode channel | 500 samples (1 s) | EDF, BrainVision, EEGLAB, FIF              |
| `opm_meg` | 8 s at 200 Hz                                  | 1 OPM sensor        | 200 samples (1 s) | BIDS MEG recordings labelled as OPM        |

The canonical rates are model input contracts, not claims that one preprocessing
pipeline is scientifically sufficient for every device or experiment. Real
training corpora still need modality-specific artifact review.

| Training element     | Implementation                                                    |
| -------------------- | ----------------------------------------------------------------- |
| Input window         | `(batch, channels, time)` for one modality at a time              |
| Token                | one flattened spatial patch × temporal patch                      |
| Modality interface   | per-modality input projection and reconstruction head             |
| Shared component     | transformer encoder, decoder, positions, masking, objective       |
| Modality identity    | learned encoder and decoder modality embeddings                   |
| Mixed-corpus batches | sampled as homogeneous modality mini-batches before forward       |
| Self-supervised task | reconstruct normalized signal values in hidden tokens             |
| Encoder input        | visible tokens only                                               |
| Decoder input        | encoded visible tokens plus learned mask tokens in original order |
| Reusable output      | contextual tokens from `encode`; one window vector from `embed`   |
| Default mask ratio   | 0.75 for production presets; 0.5 for the CPU smoke preset         |

The learned representation is the encoder. The decoder exists to make
pretraining possible and is not the main downstream artifact.

## Train a tiny multimodal model right now

This fast path uses deterministic synthetic neural-like time series. It is a
real training run with real gradients and checkpoint serialization, but it is
not scientific brain-model evidence.

```bash
uv sync --locked --project packages/libs/model --extra dev --extra data
uv run --no-sync --project packages/libs/model python \
  examples/build_neural_foundation_model.py \
  --output-root runs/open-brain-example \
  --steps 6 \
  --batch-size 6
```

Expected artifacts:

```text
runs/open-brain-example/
├── config.json
├── last.json
├── last.pt
├── metrics.jsonl
└── model_summary.json
```

Inspect the trained checkpoint and encode one small tensor through every
modality adapter:

```bash
uv run --no-sync --project packages/libs/model python - <<'PY'
import torch
from stroke_model.checkpointing import load_checkpoint

model, payload = load_checkpoint('runs/open-brain-example/last.pt')
model.eval()
print('format:', payload['format'])
print('parameters:', model.parameter_count())
print('modalities:', model.modalities)
print('metrics:', payload['metrics'])

with torch.no_grad():
    x = torch.randn(2, 128, 16)
    for modality in model.modalities:
        embedding = model.embed(x, modality=modality)
        print(modality, tuple(embedding.shape))
PY
```

## How to train the model, step by step

### 1. Define the foundation-model target

Decide what must transfer before choosing a model size. In this repository the
target is a reusable representation of short neural windows across participants,
sessions, tasks, sensors, scanners, datasets, and acquisition families.

The pretraining objective is deliberately label-free: reconstruct masked
space-time neural signal patches. Downstream tasks are evaluation or adaptation
tasks, not the source of pretraining supervision.

Multimodality is an explicit modeling choice. It is not assumed that EEG
voltage, MEG fields, fMRI BOLD, fNIRS haemodynamics, or iEEG voltages are
numerically interchangeable. The architecture gives each modality its own
measurement interface while sharing the sequence model that learns temporal and
spatial dependencies.

### 2. Build a governed multimodal data registry

A foundation model is only as auditable as its training corpus. Record dataset
accession, snapshot, license, participants, sessions, tasks, modalities,
derivative availability, inclusion decisions, and preprocessing provenance
before training.

The multimodal OpenNeuro seed registry is
[`packages/data/pipelines/configs/catalog/openneuro_multimodal.yaml`](packages/data/pipelines/configs/catalog/openneuro_multimodal.yaml).
It combines the broad fMRI corpus with exemplar EEG, MEG, iEEG, and fNIRS
datasets used to exercise the multimodal pipeline. It is a seed corpus, not a
claim that every OpenNeuro recording has been reviewed.

Preview cataloguing without dispatching work:

```bash
make run 1 DRY_RUN=1
```

The catalog workflow writes `openneuro_multimodal_catalog.jsonl`, groups CTF
`.ds` container files into single recordings, keeps small sidecar/companion
files with their recordings, and plans modality-aware download shards.

### 3. Standardize preprocessing per modality

Do not concatenate arbitrarily processed time series and call the result a
corpus. Define one explicit input contract per modality and record what was
actually applied.

Current implementation:

- fMRI: external fMRIPrep/BIDS preprocessing is still the production direction;
  dense fsLR CIFTI is preferred. Raw BOLD is not spatially normalized by this
  repository.
- EEG/MEG/iEEG/OPM-MEG: MNE-Python readers load supported recordings, channels
  are sorted by name for deterministic token order, signals are band-pass and
  notch filtered, MNE resamples to the canonical rate, values are robustly
  scaled per channel (median/IQR with clipping), sensor positions are extracted
  from digitization or standard montages, and complete windows are written. fMRI
  inputs are detrended and z-scored instead.
- fNIRS: SNIRF is loaded through MNE and tensorized with the same windowing
  baseline. Optical-density-to-haemoglobin conversion, channel-quality pruning,
  motion correction, and short-separation handling require explicit validation
  before scientific use.

Preview bounded preprocessing dispatches:

```bash
make run 2 DATASET_IDS=ds000001 PRODUCTION_MAX_DATASETS=1 DRY_RUN=1
make run 3 DATASET_IDS=ds000001 DRY_RUN=1
```

Those fMRIPrep workflows remain fMRI-specific by design. Multimodal direct
tensorization is dispatched through workflow 04:

```bash
make run 4 PREPROCESS_MODE=smoke DRY_RUN=1
```

Corpus-scale imaging downloads and fMRIPrep belong on self-hosted large-storage
runners, not a laptop.

### 4. Tensorize windows

Convert preprocessed neural data into compressed `.npz` shards. The loader
expects:

```text
windows:         (windows, channels, time)
valid_channels:  optional (channels,) boolean coverage mask shared by shard windows
modality:        optional scalar string such as "fmri", "eeg", or "meg"
```

Historical shards without `modality` default to fMRI for backwards
compatibility. Sidecar `.json` metadata records source path, modality,
sampling/window parameters, channel count, window count, and provenance.

`NPZWindowDataset` recursively discovers shards, indexes them deterministically,
and lazily reads one shard at a time. In multimodal mode it returns
`(window, valid_channels, modality)`. `MultimodalBatchSampler` uses those labels
to construct homogeneous modality mini-batches because patch dimensions differ
across modalities; it also pads/partitions each modality so distributed ranks
perform the same number of forward/backward steps. The grouped collate function
remains as a safety boundary.

Preview tensorization:

```bash
make run 4 PREPROCESS_MODE=smoke DRY_RUN=1
```

### 5. Patchify neural activity

Transformers need tokens. `patchify` rearranges each `(channels, time)` window
into contiguous space-time patches. fMRI groups many grayordinates into a
spatial patch because 91k-dimensional dense signals would otherwise create an
unmanageably long sequence. Electrophysiology and fNIRS use one channel per
spatial patch so sensor identity is not hidden inside a mixed patch.

For the production fMRI default:

```text
91,282 grayordinates -> padded to 91,392 positions
91,392 / 714 grayordinates = 128 spatial patches
16 volumes / 2 volumes = 8 temporal patches
128 × 8 = 1,024 tokens
714 × 2 = 1,428 signal values per token
```

For canonical EEG/MEG/OPM-MEG:

```text
64 or more sorted channels / 1 channel = one spatial token per channel
1,600 samples / 200 samples = 8 temporal patches
tokens = channels × 8
patch dimension = 1 × 200 = 200
```

For canonical iEEG, the temporal patch is 500 samples; for fNIRS it is 40
samples. Inputs shorter than a patch are zero-padded, while inputs producing too
many spatial or temporal patches are rejected by explicit bounds.

Implementation:
[`packages/libs/model/src/stroke_model/patchify.py`](packages/libs/model/src/stroke_model/patchify.py)
and modality contracts in
[`packages/libs/model/src/stroke_model/modalities.py`](packages/libs/model/src/stroke_model/modalities.py).

### 6. Mask most tokens

For every window independently, the training forward pass permutes tokens and
keeps only a small visible subset for the encoder. Hidden positions are replaced
after encoding with a learned mask token and restored to the original order.

This matters twice:

1. the encoder cannot attend directly to the answer it must reconstruct;
2. encoding only visible tokens reduces compute at high mask ratios.

Targets are normalized independently within each patch before mean squared
error, so high-variance patches do not dominate training. Empty padded patches
and patches outside valid coverage can be excluded.

### 7. Train the multimodal masked autoencoder

The architecture and training loop are implemented in:

- [`packages/libs/model/src/stroke_model/model.py`](packages/libs/model/src/stroke_model/model.py)
- [`packages/libs/model/src/stroke_model/train.py`](packages/libs/model/src/stroke_model/train.py)

Each optimizer step:

1. reads one homogeneous modality mini-batch;
2. selects that modality's patch contract and input projection;
3. patchifies the windows;
4. randomly masks tokens;
5. encodes visible tokens with learned spatial and temporal positions plus
   modality embeddings;
6. restores visible latents plus mask tokens to the full sequence;
7. decodes the full sequence;
8. predicts flattened signal values through that modality's reconstruction head;
9. computes masked reconstruction loss;
10. clips gradients and steps AdamW;
11. writes aggregate and per-modality metrics plus checkpoint artifacts.

Run the production-oriented training CLI in multimodal smoke mode:

```bash
uv run --no-sync --project packages/libs/model python -m stroke_model.train \
  --synthetic \
  --epochs 1 \
  --limit-steps 6 \
  --batch-size 6 \
  --num-workers 0 \
  --no-shuffle \
  --output-root runs/open-brain-smoke \
  --model-config smoke \
  --modalities fmri,eeg,meg,fnirs,ieeg,opm-meg
```

`metrics.jsonl` contains `modality_losses` in addition to aggregate loss.

### 8. Scale with `torchrun` only after smoke passes

The trainer supports `DistributedDataParallel` when launched with `torchrun`. A
production-shaped invocation is:

```bash
uv run --no-sync --project packages/libs/model torchrun \
  --standalone \
  --nproc_per_node=8 \
  -m stroke_model.train \
  --data-root /mnt/open-brain-fm/tensors \
  --output-root /mnt/open-brain-fm/runs/foundation \
  --model-config base \
  --modalities fmri,eeg,meg,fnirs,ieeg,opm-meg \
  --precision bf16
```

Do not start here. Scale in order:

1. one synthetic batch;
2. one tiny end-to-end checkpoint;
3. one real preprocessed recording per modality;
4. one small dataset per modality;
5. several diverse datasets per modality;
6. a bounded corpus slice;
7. corpus training.

Preview workflow dispatch instead of launching training accidentally:

```bash
make run 5 TRAIN_MODE=smoke EPOCHS=1 DRY_RUN=1
```

### 9. Validate whether representations transfer

Reconstruction loss descending is necessary but insufficient. Validate the
encoder as a representation learner separately within and across modalities:

- unit-test patch round trips, masking, modality adapters, finite backward loss,
  datasets, collation, and checkpointing;
- compare reconstruction against simple per-modality baselines;
- probe frozen embeddings on held-out participants, sessions, tasks, devices,
  sites, and modalities;
- use participant-disjoint train/validation/test splits for downstream tuning;
- test whether any cross-modal alignment is real rather than dataset or task
  leakage;
- report confidence intervals, cohort composition, failure modes, sensor/channel
  coverage, and data provenance;
- externally reproduce important results before release.

Run the implemented model tests:

```bash
uv run --no-sync --project packages/libs/model pytest packages/libs/model/tests -q
```

### 10. Adapt downstream without leakage

The downstream reference track currently uses stroke cohorts because they
provide a concrete clinically relevant transfer test. The foundation encoder is
broader than any one disorder or modality.

`open-brain-fm-cohort` builds scan manifests grouped by participant.
`open-brain-fm-finetune` attaches covariate-aware outcome heads and evaluates
participant-disjoint frozen or unfrozen encoder adaptations. Repeated scans from
one participant must never cross split boundaries.

The fine-tuning mechanics accept an explicit homogeneous `--modality` because
they consume embeddings. Non-fMRI downstream cohorts still need suitable
preprocessing, participant metadata, and validation before claims are made.

Preview validation:

```bash
make run 6 FINETUNE_MODE=smoke DRY_RUN=1
```

### 11. Release only behind a gate

A checkpoint file alone is not a model release. A release candidate needs:

- reviewed training-corpus licenses;
- complete preprocessing provenance per modality;
- exact architecture, modality set, and training configuration;
- commit/workflow-run provenance;
- checksums and immutable artifacts;
- participant-disjoint validation metrics;
- baseline comparisons and uncertainty intervals;
- modality-specific quality-control and failure-mode review;
- subgroup review;
- no unsupported clinical or cross-modal claims.

No validated public multimodal foundation checkpoint exists yet. Current
checkpoints are smoke or research artifacts unless explicitly promoted through
that gate.

## Model sizes

Named presets live in
[`packages/libs/model/src/stroke_model/config.py`](packages/libs/model/src/stroke_model/config.py):

| Preset  | Use                                             |
| ------- | ----------------------------------------------- |
| `smoke` | deterministic CPU correctness checks            |
| `xtiny` | small real-data debugging                       |
| `tiny`  | pilot-scale architecture experiments            |
| `small` | bounded corpus slices                           |
| `base`  | production-oriented default                     |
| `large` | scaling experiments after validation gates pass |

The top-level patch settings remain backwards-compatible fMRI controls. EEG,
MEG, fNIRS, iEEG, and OPM-MEG use the canonical modality contracts in
`modalities.py`. Bigger is not automatically better. Artifact treatment,
harmonization, corpus composition, leakage control, and downstream evaluation
discipline can matter more than parameter count.

## Workflow status

| No. | Name                         | Purpose                                                | Status                                                                                                                                                                                                                                                                   |
| --- | ---------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 01  | OpenNeuro multimodal catalog | Inventory registered datasets and modality shard plans | [![01 catalog](https://img.shields.io/github/actions/workflow/status/hieudoanm/open.brain.fm/01-openneuro-catalog.yml?branch=master&style=flat&label=01%20catalog)](https://github.com/hieudoanm/open.brain.fm/actions/workflows/01-openneuro-catalog.yml)               |
| 02  | Production preprocessing     | Corpus-scale BIDS/fMRIPrep preprocessing for fMRI      | [![02 production](https://img.shields.io/github/actions/workflow/status/hieudoanm/open.brain.fm/02-openneuro-production.yml?branch=master&style=flat&label=02%20production)](https://github.com/hieudoanm/open.brain.fm/actions/workflows/02-openneuro-production.yml)   |
| 03  | fMRIPrep fsLR CIFTI          | Targeted complete-BIDS fMRI preprocessing              | [![03 fMRIPrep](https://img.shields.io/github/actions/workflow/status/hieudoanm/open.brain.fm/03-fmriprep-cifti.yml?branch=master&style=flat&label=03%20fMRIPrep)](https://github.com/hieudoanm/open.brain.fm/actions/workflows/03-fmriprep-cifti.yml)                   |
| 04  | Preprocess multimodal shards | Tensorize supported fMRI/neurophysiology inputs        | [![04 preprocess](https://img.shields.io/github/actions/workflow/status/hieudoanm/open.brain.fm/04-preprocess-multimodal.yml?branch=master&style=flat&label=04%20preprocess)](https://github.com/hieudoanm/open.brain.fm/actions/workflows/04-preprocess-multimodal.yml) |
| 05  | Train foundation model       | Multimodal masked-reconstruction pretraining           | [![05 train](https://img.shields.io/github/actions/workflow/status/hieudoanm/open.brain.fm/05-train-foundation.yml?branch=master&style=flat&label=05%20train)](https://github.com/hieudoanm/open.brain.fm/actions/workflows/05-train-foundation.yml)                     |
| 06  | Validate and fine-tune       | Participant-disjoint downstream validation             | [![06 validate](https://img.shields.io/github/actions/workflow/status/hieudoanm/open.brain.fm/06-stroke-finetune.yml?branch=master&style=flat&label=06%20validate)](https://github.com/hieudoanm/open.brain.fm/actions/workflows/06-stroke-finetune.yml)                 |

## Repository map

| Path                                        | Role                                                                              |
| ------------------------------------------- | --------------------------------------------------------------------------------- |
| `packages/data/pipelines`                   | OpenNeuro registry, modality detection, downloads, preprocessing, tensorization   |
| `packages/libs/model`                       | multimodal transformer, masking, training, checkpointing, validation, fine-tuning |
| `packages/landing`                          | public training-recipe and status site                                            |
| `docs/build-neural-foundation-model.md`     | detailed implementation walkthrough                                               |
| `examples/build_neural_foundation_model.py` | compact executable multimodal training recipe                                     |
| `.github/workflows`                         | CI and numbered data/training/validation workflows                                |
| `scripts/`                                  | safe workflow dispatch helpers                                                    |
