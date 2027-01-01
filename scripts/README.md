# scripts

Helper scripts for `open.brain.fm`. Run from the repository root unless noted
otherwise.

## `ci.sh`

Trigger the `ci.yml` GitHub Actions workflow locally via `trigger-workflow.sh`.

## `openneuro-dataset-ids.sh`

List the OpenNeuro dataset IDs recorded in the catalog config.

## `pipeline/`

Directory — 6 entries: 01-openneuro-catalog.sh, 02-openneuro-production.sh,
03-fmriprep-cifti.sh, 04-preprocess-multimodal.sh, 05-train-foundation.sh,
06-stroke-finetune.sh.

## `trigger-workflow.sh`

Usage:
`trigger-workflow.sh <workflow-file> [key=value ...] [--repo owner/repo] [--ref branch] [--watch] [--dry-run]`.

## `update-openneuro-registry.sh`

Regenerate the multimodal OpenNeuro dataset registry via the pipeline package.
