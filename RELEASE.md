# open.brain.fm releases

open.brain.fm is an executable recipe for training a multimodal brain foundation
model from open neural data: govern OpenNeuro data, standardize modality-aware
preprocessing, tensorize fixed windows, patchify space-time neural signals,
pretrain a masked spatiotemporal transformer across fMRI, EEG, MEG, fNIRS, iEEG,
and OPM-MEG, and validate participant-disjoint transfer before publishing
weights.

## Current release status

This is currently a **source release**. No validated public multimodal
foundation checkpoint exists yet, and no clinical, cross-modal, or
disorder-specific model should be inferred from the training infrastructure.

| Artifact                         | Status            | Notes                                                                              |
| -------------------------------- | ----------------- | ---------------------------------------------------------------------------------- |
| Source repository                | Available         | Includes data pipelines, model implementation, tests, workflows, and documentation |
| `open-brain-fm-pipeline` `0.0.1` | Source-only       | Build locally with `uv`; not yet published as a release artifact                   |
| `open-brain-fm-model` `0.0.1`    | Source-only       | Build locally with `uv`; not yet published as a release artifact                   |
| Landing/status site              | Available         | <https://hieudoanm.github.io/open.brain.fm/>                                       |
| Smoke training checkpoint        | Generated locally | Reproducible correctness artifact; not scientific evidence                         |
| Pretrained foundation checkpoint | Pending           | Requires corpus training, validation, provenance review, and checksums             |
| Fine-tuned downstream checkpoint | Pending           | Requires participant-disjoint cohort validation and uncertainty reporting          |

## Get the source

```bash
git clone https://github.com/hieudoanm/open.brain.fm
cd open.brain.fm
```

Or download the current branch archive:

<https://github.com/hieudoanm/open.brain.fm/archive/refs/heads/master.zip>

## Train the smoke model

The smoke run trains a real tiny masked autoencoder on deterministic synthetic
neural-like windows across all six enabled modality adapters. It verifies the
complete training path without downloading imaging data or requiring a GPU.

```bash
uv sync --locked --project packages/libs/model --extra dev --extra data
uv run --no-sync --project packages/libs/model python \
  examples/build_neural_foundation_model.py \
  --output-root runs/open-brain-example \
  --steps 6 \
  --batch-size 6
```

Expected local artifacts:

```text
runs/open-brain-example/
├── config.json
├── last.json
├── last.pt
├── metrics.jsonl
└── model_summary.json
```

These artifacts are intentionally local and gitignored. They prove that the
implementation trains and serializes correctly; they are not validated brain
foundation-model weights.

## Build the Python distributions locally

```bash
uv build packages/data/pipelines --out-dir dist
uv build packages/libs/model --out-dir dist
```

The expected package names are `open-brain-fm-pipeline` and
`open-brain-fm-model`. Python import modules remain `stroke_ai` and
`stroke_model` for compatibility.

## Validation required before a weight release

A checkpoint becomes release-eligible only after the repository's scientific
gate is complete:

- training-corpus dataset versions and licenses reviewed;
- preprocessing and tensor provenance recorded per modality;
- exact architecture, enabled modality set, seed, commit, workflow run, and
  configuration captured;
- participant-disjoint train/validation/test splits verified;
- frozen-embedding probes and downstream baselines reported;
- uncertainty intervals, subgroup behavior, sensor/channel coverage, and failure
  modes reviewed;
- immutable artifacts and checksums published;
- no unsupported clinical claim attached.

Until then, release notes must describe checkpoints as smoke, experimental, or
research artifacts only.

## Documentation

- [README](https://github.com/hieudoanm/open.brain.fm#readme)
- [Step-by-step training guide](https://github.com/hieudoanm/open.brain.fm/blob/master/docs/build-neural-foundation-model.md)
- [Landing/status site](https://hieudoanm.github.io/open.brain.fm/)
