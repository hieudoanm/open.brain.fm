# 06 — API Specification

Normative surfaces: the `open-brain-fm-pipeline` and `open-brain-fm-*` CLIs,
workflow dispatch inputs, and `scripts/` wrappers.

## `open-brain-fm-pipeline` CLI

Global flags include `--verbose`, `--endpoint` (default
`https://openneuro.org/crn/graphql`), and `--timeout`.

| Command                    | Purpose                                                                                     |
| -------------------------- | ------------------------------------------------------------------------------------------- |
| `catalog`                  | scan OpenNeuro and write JSONL catalogue + summary                                          |
| `update-registry`          | rewrite the fixed qualifying dataset registry from metadata                                 |
| `inspect-dataset`          | print one dataset inventory                                                                 |
| `summarize`                | aggregate an existing catalogue                                                             |
| `plan`                     | build deterministic size-bounded atomic-input shards                                        |
| `download`                 | download one planned shard                                                                  |
| `preprocess`               | tensorize one already-downloaded shard                                                      |
| `select-fmriprep-datasets` | select datasets needing complete-BIDS fMRIPrep                                              |
| `download-dataset`         | download one complete BIDS snapshot                                                         |
| `tensorize-directory`      | tensorize local fMRIPrep CIFTI trees or recording-specific EEG/MEG/fNIRS/iEEG/OPM-MEG trees |
| `production-preprocess`    | download → fMRIPrep → tensorize selected datasets                                           |
| `fmriprep-command`         | print an auditable fMRIPrep Docker command                                                  |
| `train-command`            | print a `torchrun -m stroke_model.train` command                                            |

## `open-brain-fm` model CLIs

| Command                    | Purpose                                                      |
| -------------------------- | ------------------------------------------------------------ |
| `open-brain-fm-train`      | self-supervised masked reconstruction training               |
| `open-brain-fm-cohort`     | build one stroke experiment manifest                         |
| `open-brain-fm-finetune`   | supervised participant-disjoint validation/fine-tuning       |
| `open-brain-fm-case-study` | repeated-session reconstruction/embedding case-study scoring |

Important fine-tuning inputs include `--manifest`, `--checkpoint`,
`--output-root`, `--epochs`, `--batch-size`, `--learning-rate`,
`--freeze-encoder`, `--fold`, `--folds`, `--model-config`, `--modality`,
`--cpu`, and synthetic smoke flags.

## Workflow dispatch inputs

The root `Makefile` must pass only these declared inputs.

### `01-openneuro-catalog.yml`

`max_datasets`, `dataset_ids`, `workers`, `shard_gb`

### `02-openneuro-production.yml`

`catalog_run_id`, `dataset_ids`, `max_datasets`, `datasets_per_job`, `image`,
`storage_root`, `nprocs`, `omp_nthreads`, `download_workers`, `cleanup_work`,
`skip_existing`

### `03-fmriprep-cifti.yml`

`dataset_ids`, `image`, `storage_root`, `participant_label`, `nprocs`,
`omp_nthreads`, `download_workers`

### `04-preprocess-multimodal.yml`

`mode`, `dataset_ids`, `catalog_run_id`, `max_files_per_dataset`, `shard_gb`,
`storage_root`. Smoke mode generates tiny local fMRI/EEG/MEG/iEEG/OPM-MEG
recordings and tensorizes them without imaging downloads; production mode uses
planned registry shards on self-hosted storage.

### `05-train-foundation.yml`

`mode`, `data_root`, `output_root`, `epochs`, `nproc_per_node`, `model_config`,
`modalities`, `limit_steps`

There are no longer external `model_repository` or `model_ref` inputs; workflow
05 uses the monorepo checkout directly.

### `06-stroke-finetune.yml`

`mode`, `experiment`, `validation_scheme`, `folds`, `storage_root`,
`tensor_root`, `bids_root`, `foundation_checkpoint`, `output_root`, `epochs`,
`batch_size`, `learning_rate`, `freeze_encoder`

Experiment choices are `all`, `ds003999-post-score`, `ds003999-improvement`,
`ds004884-wab-aq`, and `ds004884-wab-type`. Validation schemes are `holdout` and
`kfold`.

## Dispatch wrappers

`scripts/trigger-workflow.sh` resolves `hieudoanm/open.brain.fm` and the current
branch by default. Environment overrides are `OPEN_BRAIN_FM_REPO` and
`OPEN_BRAIN_FM_REF`; CLI overrides are `--repo` and `--ref`. `--dry-run` prints
the `gh workflow run` command without dispatching.

Numbered wrappers:

```bash
scripts/pipeline/01-openneuro-catalog.sh max_datasets=20 --dry-run
scripts/pipeline/02-openneuro-production.sh dataset_ids=ds000001 max_datasets=1 --dry-run
scripts/pipeline/03-fmriprep-cifti.sh dataset_ids=ds003999 --dry-run
scripts/pipeline/04-preprocess-multimodal.sh mode=smoke --dry-run
scripts/pipeline/05-train-foundation.sh mode=smoke epochs=1 --dry-run
scripts/pipeline/06-stroke-finetune.sh mode=smoke --dry-run
```

The preferred operator interface is `make run 1` through `make run 6`.
