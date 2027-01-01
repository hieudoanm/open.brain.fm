# open-brain-fm-pipeline

Multimodal OpenNeuro cataloguing, preprocessing, and GitHub Actions
orchestration for neural foundation-model training. The Python import package
remains `stroke_ai`; the distribution and CLI are branded `open-brain-fm`.

The pipeline inventories fMRI, EEG, MEG, fNIRS, iEEG, and OPM-MEG recordings;
keeps companion/container files with logical recordings; plans bounded
multimodal shards; and tensorizes supported inputs through modality-specific
contracts. fMRIPrep production preprocessing remains fMRI-specific, while MNE
neurophysiology loading is available through the `neurophysiology` extra.

See the [repository README](../../../README.md) for pipeline stages, workflow
dispatch, scientific boundaries, and development commands. Source lives in
`src/stroke_ai` (`openneuro/` catalogue client + `pipeline/` orchestration),
tests in `tests/`, and stage configs in `configs/`.
