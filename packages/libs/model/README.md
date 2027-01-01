# open-brain-fm-model

Masked spatiotemporal transformer foundation model for multimodal brain-signal
representation learning across fMRI, EEG, MEG, fNIRS, iEEG, and OPM-MEG. The
Python import package remains `stroke_model`; the distribution and CLIs are
branded `open-brain-fm`. Canonical model classes are `OpenBrainModelConfig` and
`OpenBrainFoundationModel`; legacy stroke-prefixed class names remain aliases
for compatibility.

The architecture uses modality-specific patch contracts, input projections, and
reconstruction heads around a shared transformer encoder/decoder trunk. All six
modalities are enabled by default and can be restricted through the serialized
config or `--modalities`. Mixed corpora are sampled as homogeneous modality
mini-batches with synchronized distributed cardinality during pretraining.

See the [repository README](../../../README.md) and
[step-by-step model guide](../../../docs/build-neural-foundation-model.md) for
training, validation, and development commands. Source lives in
`src/stroke_model`, tests in `tests/`, and named config presets in `configs/`.
