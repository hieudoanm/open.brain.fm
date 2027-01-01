# Build a multimodal neural foundation model step by step

This guide explains how the `open.brain.fm` implementation builds a neural
foundation model from open brain recordings. It is written as an executable
recipe: every conceptual step maps to code, tests, or workflows in this
repository.

The end product is not a single mysterious checkpoint. It is a reproducible
system with these parts:

1. a governed multimodal data registry;
2. deterministic modality detection, preprocessing, and tensorization;
3. modality-specific patch/token representations of neural time series;
4. a shared masked spatiotemporal transformer trunk;
5. modality-specific input and reconstruction adapters;
6. a self-supervised optimization loop;
7. checkpointing and provenance;
8. embedding, reconstruction, and downstream evaluation interfaces;
9. participant-disjoint validation and adaptation; and
10. a release gate that prevents premature scientific claims.

## Step 0 — write down the object of learning

A neural foundation model is a model trained on broad neural data so that its
representations can be reused across downstream tasks. Before implementation,
answer:

| Question                | Decision in this repository                                                   |
| ----------------------- | ----------------------------------------------------------------------------- |
| What neural signals?    | fMRI, EEG, MEG, fNIRS, iEEG, and OPM-MEG                                      |
| What unit is modeled?   | a fixed-length window `(channels, time)`                                      |
| What labels are needed? | none for pretraining; reconstruction is self-supervised                       |
| What must transfer?     | temporal and spatial dependencies across participants, datasets, and sensors  |
| What is downstream?     | probes, retrieval, reconstruction analysis, and supervised outcome prediction |
| What is forbidden?      | participant leakage, silent preprocessing drift, unsupported clinical claims  |

Do not skip this step. Architecture choices do not rescue an undefined target.

Multimodality does not mean pretending the signals are identical. EEG voltage,
MEG magnetic fields, fMRI BOLD, fNIRS optical/haemodynamic signals, iEEG
voltages, and OPM-MEG magnetic fields have different physics, noise, spatial
sampling, and temporal resolution. The implementation therefore separates two
ideas:

- **measurement interface**: modality-specific loading, canonical rate, patch
  width, input projection, and reconstruction head;
- **sequence model**: shared transformer encoder/decoder that learns temporal
  and spatial dependencies across tokens.

### Design influences from the literature

The implementation incorporates convergent decisions from the foundation-model
literature in [`docs/references/`](references/README.md) — read those papers
before changing the architecture:

| Decision                                                             | Source                                   |
| -------------------------------------------------------------------- | ---------------------------------------- |
| 4D Fourier positional encoding of sensor coordinates and time        | REVE; Universal Brain Model; LUNA        |
| Gaussian coordinate jitter + random channel subsampling augmentation | REVE; Universal Brain Model              |
| Spatially ordered multi-channel patching                             | BrainLM                                  |
| Smooth-L1 reconstruction for noisy electrophysiology                 | REVE (L1)                                |
| Frequency-domain reconstruction objective                            | Brain-OF (MTFM); LaBraM spectral targets |
| Log-amplitude regression alongside normalized reconstruction         | Universal Brain Model                    |
| Secondary cross-layer pooled reconstruction loss                     | REVE                                     |
| Symmetric complementary masking                                      | LaBraM                                   |
| AdamW β2=0.999, weight decay 0.02, no dropout, warmup-stable-decay   | Universal Brain Model                    |
| Robust median/IQR scaling, clipping, band-pass/notch standardization | BrainLM; Universal Brain Model           |
| Masked-patch R² as the pretraining-quality metric                    | BrainLM                                  |
| Channel-unification learned-query modules (experimental)             | LUNA; BrainOmni                          |

Deliberately deferred: vector-quantized discrete token targets (the largest
planned upgrade), study-balanced corpus sampling, sparse mixture-of-experts for
modality seesaw, and stimulus-stream decoding. See
[`packages/libs/model/docs/architecture.md`](../packages/libs/model/docs/architecture.md)
for the full accounting.

## Step 1 — create a data registry, not a folder of files

Foundation-model training requires knowing exactly what entered training. Create
a registry containing at least:

- dataset identifier and version/snapshot;
- license and redistribution constraints;
- participants, sessions, tasks, runs, and modalities;
- raw and derivative availability;
- preprocessing state;
- inclusion/exclusion reason; and
- file hashes or provenance links where available.

The seed registry here is
[`packages/data/pipelines/configs/catalog/openneuro_multimodal.yaml`](../packages/data/pipelines/configs/catalog/openneuro_multimodal.yaml).
It combines a broad fMRI registry with exemplar non-fMRI datasets used to
exercise EEG, MEG, iEEG, and fNIRS support. Treat it as a governed starting
point, not as proof that every public recording is suitable for scientific
pretraining.

Operator preview:

```bash
make run 1 DRY_RUN=1
```

Implementation entry point: the `open-brain-fm-pipeline` CLI in
[`packages/data/pipelines/src/stroke_ai/cli.py`](../packages/data/pipelines/src/stroke_ai/cli.py).

The cataloger does more than list files. It:

- inspects OpenNeuro summary modality facets;
- classifies file kinds and modalities from BIDS-ish paths;
- treats CTF `*_meg.ds` directories as logical containers;
- keeps `.vhdr/.vmrk`, `.set/.fdt`, JSON, TSV, and related companion files with
  their parent recording;
- groups files into subject/session/task/run recording groups; and
- plans bounded multimodal download shards while keeping each multi-file
  recording atomic; oversized recordings form their own shard rather than a
  broken partial download.

## Step 2 — define modality contracts

The canonical training contracts are centralized in
[`packages/libs/model/src/stroke_model/modalities.py`](../packages/libs/model/src/stroke_model/modalities.py):

| Modality  | Canonical window | Canonical rate | Spatial patch       | Temporal patch |
| --------- | ---------------- | -------------- | ------------------- | -------------- |
| `fmri`    | 16 s             | 1 Hz           | 714 grayordinates   | 2 volumes      |
| `eeg`     | 8 s              | 200 Hz         | 1 channel           | 200 samples    |
| `meg`     | 8 s              | 200 Hz         | 1 sensor            | 200 samples    |
| `fnirs`   | 16 s             | 20 Hz          | 1 channel           | 40 samples     |
| `ieeg`    | 8 s              | 500 Hz         | 1 electrode channel | 500 samples    |
| `opm_meg` | 8 s              | 200 Hz         | 1 OPM sensor        | 200 samples    |

These are model input contracts. They standardize tensor shape semantics; they
are not a replacement for modality-specific artifact handling.

fMRI retains configurable patch parameters in `OpenBrainModelConfig` for
backwards compatibility. Non-fMRI modalities use the canonical contracts above,
because their time patch widths follow directly from the canonical sampling
rates. All six modalities are enabled in the default model config; use
`--modalities` or an explicit JSON `modalities` list to restrict training.

## Step 3 — standardize preprocessing per modality

Neural time series are not interchangeable when they differ in spatial space,
sampling, filtering, motion treatment, artifact handling, or channel meaning.
Define explicit contracts and record what was done.

### fMRI

The production fMRI direction remains:

- BIDS inputs;
- fMRIPrep preprocessing;
- fsLR grayordinate CIFTI outputs;
- fixed-length windows;
- explicit provenance;
- self-hosted runners for storage- and compute-heavy work.

The tensorizer loads CIFTI dense timeseries or matrix-like NIfTI data, but it
does not perform fMRIPrep-quality spatial normalization itself.

### EEG, MEG, iEEG, and OPM-MEG

The implemented research baseline uses MNE-Python readers for supported
recordings:

- EDF;
- BDF;
- BrainVision `.vhdr` plus companions;
- EEGLAB `.set` plus companions;
- FIF;
- CTF `.ds` containers for MEG.

The loader:

1. reads data with MNE;
2. optionally resamples with MNE to the canonical rate;
3. sorts channels by name for deterministic token order;
4. extracts `(channels, time)`;
5. z-scores each channel over time;
6. clips extreme z values;
7. writes complete non-overlapping windows.

This is a canonical baseline, not a statement that all artifacts are removed.
Device-specific filtering, bad-channel detection, ICA/artifact correction,
maxwell filtering, line-noise treatment, and quality review need explicit
validation before scientific interpretation.

### fNIRS

SNIRF input is loaded through MNE and tensorized with the same baseline.
fNIRS-specific decisions — optical density versus haemoglobin conversion,
channel-quality rejection, motion correction, short-separation regression, and
probe geometry handling — are especially important. Do not treat the current
baseline as a validated physiological fNIRS pipeline.

Operator previews:

```bash
make run 2 DATASET_IDS=ds000001 PRODUCTION_MAX_DATASETS=1 DRY_RUN=1
make run 3 DATASET_IDS=ds000001 DRY_RUN=1
make run 4 PREPROCESS_MODE=smoke DRY_RUN=1
```

Workflows 02 and 03 are fMRI/fMRIPrep-specific. Workflow 04 is the multimodal
tensorization workflow.

Do not run corpus-scale downloads or fMRIPrep locally. The workflow layer makes
large runs explicit, bounded, inspectable, and reproducible.

## Step 4 — tensorize into training windows

After preprocessing, convert neural data into tensors. The training contract is:

```text
one window:              (channels, time)
one shard windows array: (windows, channels, time)
optional valid mask:     (channels,), shared by shard windows
optional modality:       scalar string such as "eeg" or "fmri"
```

Compressed `.npz` shards keep IO simple and allow distributed workers to stream
many small files rather than load the entire corpus into memory.

`NPZWindowDataset` in
[`packages/libs/model/src/stroke_model/data.py`](../packages/libs/model/src/stroke_model/data.py)
recursively discovers shard files, indexes the number of windows in each file,
and lazily reads one shard at a time.

Important properties:

- shard ordering is sorted and deterministic;
- the dataset exposes one window per index;
- collation zero-pads rare shape differences within one modality batch;
- `valid_channels` can exclude empty or invalid spatial coverage from the loss;
- shards without a modality default to fMRI only for backwards compatibility;
- multimodal samples return `(window, valid_channels, modality)` triples.

Because patch widths differ by modality, a mixed corpus is not passed to the
model as one rectangular tensor. `MultimodalBatchSampler` interleaves
homogeneous modality mini-batches and pads/partitions each modality so
distributed ranks perform the same number of forward/backward steps. The grouped
collate function remains a safety boundary, and the trainer performs one
optimizer step per homogeneous batch.

Preview tensorization workflow dispatch:

```bash
make run 4 PREPROCESS_MODE=smoke DRY_RUN=1
```

## Step 5 — turn space-time signals into tokens

Transformers consume tokens. A token should preserve both spatial and temporal
context. The implementation flattens a small block of channels over a small
block of time.

Input:

```text
x.shape = (batch, channels, time)
```

Output:

```text
patches.shape = (
  batch,
  spatial_patches * time_patches,
  spatial_patch_size * time_patch_size,
)
grid = (spatial_patches, time_patches)
```

Production fMRI example:

```text
91,282 grayordinates -> padded to 91,392 positions
91,392 / 714 grayordinates = 128 spatial patches
16 volumes / 2 volumes = 8 temporal patches
tokens = 128 * 8 = 1,024
patch dimension = 714 * 2 = 1,428
```

Canonical EEG/MEG/OPM-MEG example:

```text
1,600 samples / 200 samples = 8 temporal patches
tokens = channel_count * 8
patch dimension = 1 * 200 = 200
```

Canonical iEEG uses 500 samples per temporal patch; fNIRS uses 40. Short inputs
are zero-padded to complete a patch; oversized grids are rejected by explicit
`max_spatial_patches` and `max_time_patches` bounds.

Implementation:
[`packages/libs/model/src/stroke_model/patchify.py`](../packages/libs/model/src/stroke_model/patchify.py).

Test it independently:

```bash
uv run --no-sync --project packages/libs/model pytest \
  packages/libs/model/tests/test_patchify.py -q
```

## Step 6 — choose a self-supervised objective

Labels are scarce and inconsistent across public neural datasets. Masked
reconstruction avoids that bottleneck:

1. split a window into tokens;
2. randomly hide a large fraction of tokens;
3. encode only visible tokens;
4. insert learned mask tokens at hidden positions;
5. decode the complete token sequence;
6. reconstruct the hidden signal patches;
7. compute mean squared error on masked tokens after per-patch normalization.

High masking forces the model to learn structure rather than copy local input.
The default mask ratio is 0.75; the CPU smoke preset uses 0.5 so tests stay
small and interpretable.

Implementation:
[`packages/libs/model/src/stroke_model/model.py`](../packages/libs/model/src/stroke_model/model.py).

## Step 7 — implement modality adapters and the shared encoder

`OpenBrainFoundationModel` starts with:

- `input_projections`: one flattened patch projection per modality;
- `modality_embeddings`: learned encoder modality offsets;
- `spatial_position`: learned position vectors for spatial patches;
- `temporal_position`: learned position vectors for temporal patches;
- a pre-norm transformer encoder;
- final layer normalization.

Spatial and temporal positions are summed over the grid so each token knows both
where and when it came from. Modality embeddings tell the shared trunk which
measurement system produced the tokens.

During masked pretraining, `random_masking` permutes tokens per sample and keeps
only visible tokens in the encoder. This saves compute and prevents the encoder
from trivially attending to the hidden answer.

Configuration lives in `OpenBrainModelConfig`:

```python
from stroke_model import OpenBrainModelConfig

config = OpenBrainModelConfig(
    spatial_patch_size=16,
    time_patch_size=2,
    max_spatial_patches=8,
    max_time_patches=8,
    embed_dim=64,
    encoder_depth=2,
    encoder_heads=4,
    decoder_dim=32,
    decoder_depth=1,
    decoder_heads=4,
    mask_ratio=0.5,
    dropout=0.0,
    modalities=("fmri", "eeg", "meg", "fnirs", "ieeg", "opm_meg"),
)
```

The direct fMRI patch fields above are backwards-compatible fMRI controls. The
other modality patch widths come from `MODALITY_SPECS`.

Named size presets are in
[`packages/libs/model/configs`](../packages/libs/model/configs).

## Step 8 — implement the decoder

The decoder is deliberately smaller than the encoder. Its job is reconstruction,
not representation extraction.

The forward path is:

```text
visible tokens -> shared encoder -> latent tokens
latent tokens + learned mask tokens -> original token order
full sequence + decoder position/modality embeddings -> shared decoder
decoder output -> modality-specific flattened signal patch predictions
```

After pretraining, discard or freeze the decoder depending on downstream use.
The encoder is the reusable foundation component.

## Step 9 — build the training loop

The training implementation in
[`packages/libs/model/src/stroke_model/train.py`](../packages/libs/model/src/stroke_model/train.py)
performs the standard foundation-model loop:

1. seed randomness;
2. select CPU/CUDA and initialize distributed training if needed;
3. load a named or JSON architecture config;
4. override enabled modalities when `--modalities` is passed;
5. construct real or synthetic datasets;
6. create a sharded data loader;
7. sample homogeneous modality batches with synchronized distributed
   cardinality;
8. instantiate the model and AdamW;
9. apply warmup plus cosine learning-rate decay;
10. forward masked homogeneous modality batches;
11. backpropagate reconstruction loss;
12. clip gradients;
13. write aggregate and per-modality metrics; and
14. write `config.json`, `model_summary.json`, `metrics.jsonl`, `last.pt`, and
    `last.json`.

Run it on synthetic multimodal data:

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

Run the compact tutorial implementation:

```bash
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

The tutorial is a correctness exercise. Synthetic sine-plus-noise data proves
the computation is executable; it does not prove that the model learned brain
structure.

## Step 10 — checkpoint and inspect the model

Checkpointing lives in
[`packages/libs/model/src/stroke_model/checkpointing.py`](../packages/libs/model/src/stroke_model/checkpointing.py).
It stores:

- checkpoint format version;
- model config;
- model and optimizer state;
- epoch/step;
- metrics; and
- parameter summary.

Inspect a checkpoint:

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
    sample = torch.randn(2, 128, 16)
    for modality in model.modalities:
        embedding = model.embed(sample, modality=modality)
        print(modality, tuple(embedding.shape))
PY
```

`encode` returns contextual tokens. `embed` mean-pools those tokens into one
window vector for probes and retrieval. Both require the caller to specify the
correct modality because patch widths differ.

## Step 11 — scale only after correctness gates pass

`torchrun` enables distributed data parallelism:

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

Scale in order:

1. one synthetic batch;
2. one tiny end-to-end checkpoint;
3. one real preprocessed recording per modality;
4. one small dataset per modality;
5. several diverse datasets per modality;
6. a bounded corpus slice;
7. corpus training.

Do not invert this order. Large distributed runs amplify silent data and mask
bugs.

## Step 12 — validate representation learning

A descending reconstruction loss is not sufficient evidence of a foundation
model. Validate in layers:

### Correctness gates

- patchify/unpatchify round trips;
- masking index restoration;
- modality adapter shapes;
- finite backward pass;
- deterministic synthetic dataset behavior;
- modality-homogeneous batch sampling;
- shard discovery and lazy loading;
- checkpoint save/load compatibility;
- distributed smoke tests where available.

Run:

```bash
uv run --no-sync --project packages/libs/model pytest packages/libs/model/tests -q
```

### Representation gates

Use held-out participants, sessions, tasks, datasets, sites, scanners/devices,
and modalities depending on the claim. Compare frozen embeddings against simple
baselines before fine-tuning anything.

Useful questions include:

- Does the embedding predict acquisition or recording confounds rather than
  neural state?
- Does performance survive participant-disjoint splitting?
- Does it transfer across sites or devices?
- Is any apparent cross-modal alignment caused by paired data, task timing, or
  leakage?
- Are confidence intervals and cohort compositions reported?

### Scientific gates

Important claims need external replication. A foundation checkpoint should not
be promoted because loss went down or because a small internal probe performed
well.

## Step 13 — adapt downstream without leakage

The reference downstream track uses stroke outcome prediction because it is a
concrete clinically relevant transfer test. The pretrained encoder itself is not
stroke-specific or fMRI-specific.

`open-brain-fm-cohort` groups repeated scans by participant.
`open-brain-fm-finetune` supports frozen or unfrozen adaptation with
covariate-aware heads. The essential rule is:

> scans from the same participant must never appear in different train,
> validation, or test splits.

The fine-tuning mechanics accept an explicit homogeneous `--modality` after
embeddings exist, but non-fMRI downstream cohorts still need suitable
preprocessing, participant metadata, and validation before they are meaningful.

Preview validation dispatch:

```bash
make run 6 FINETUNE_MODE=smoke DRY_RUN=1
```

## Step 14 — release behind a gate

A release candidate requires more than a `.pt` file:

- reviewed corpus licenses;
- complete preprocessing provenance per modality;
- exact model and modality configuration;
- commit and workflow-run provenance;
- immutable artifacts and checksums;
- participant-disjoint validation metrics;
- baseline comparisons;
- uncertainty intervals;
- sensor/channel coverage analysis;
- modality-specific quality-control review;
- subgroup/failure-mode analysis; and
- conservative documentation of limitations.

No validated public multimodal foundation checkpoint is currently published.
Smoke checkpoints prove executable correctness only.

## Development commands

Python environments:

```bash
uv sync --locked --project packages/data/pipelines \
  --extra dev --extra data --extra neurophysiology
uv sync --locked --project packages/libs/model --extra dev --extra data
```

Tests:

```bash
uv run --no-sync --project packages/data/pipelines pytest \
  packages/data/pipelines/tests -q
uv run --no-sync --project packages/libs/model pytest \
  packages/libs/model/tests -q
```

Style:

```bash
uvx ruff@0.17.8 check packages/data/pipelines/src \
  packages/data/pipelines/tests packages/libs/model/src \
  packages/libs/model/tests examples/build_neural_foundation_model.py
uvx ruff@0.17.8 format --check packages/data/pipelines/src \
  packages/data/pipelines/tests packages/libs/model/src \
  packages/libs/model/tests examples/build_neural_foundation_model.py
```

Workflow syntax:

```bash
actionlint .github/workflows/*.yml
```

Safe workflow-dispatch validation:

```bash
make run 1 DRY_RUN=1
make run 4 PREPROCESS_MODE=smoke DRY_RUN=1
make run 5 TRAIN_MODE=smoke EPOCHS=1 DRY_RUN=1
```
