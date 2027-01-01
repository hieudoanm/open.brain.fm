#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"

cd "$repo_root"
uv run --no-sync --project packages/data/pipelines open-brain-fm-pipeline update-registry \
  --output packages/data/pipelines/configs/catalog/openneuro_multimodal.yaml \
  "$@"
