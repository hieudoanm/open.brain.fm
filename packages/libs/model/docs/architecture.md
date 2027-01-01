# Architecture notes

## Modality-specific tokenization

An input window has shape `(B, C, T)` and one homogeneous modality label. Each
modality has a canonical sampling and patch contract in
`stroke_model.modalities`: fMRI uses multi-channel spatial patches over fsLR
grayordinates, while EEG, MEG, fNIRS, iEEG, and OPM-MEG use one sensor channel
per spatial patch and modality-specific temporal patch widths. Channels and time
are zero-padded to complete edge patches. Rearrangement produces tokens of shape
`(B, P * U, S * Q)`, where `P` is the number of spatial patches, `U` temporal
patches, `S` channels per spatial patch, and `Q` timepoints per temporal patch.

Every modality has its own linear input projection and reconstruction head
because patch widths differ. The transformer encoder/decoder trunk is shared.
Learned spatial and temporal position embeddings are summed so a token at the
same position or latency receives consistent information across windows. Learned
modality embeddings let the shared trunk distinguish acquisition families while
retaining a common representation space.

## Masked reconstruction

Pretraining batches are homogeneous by modality. `MultimodalBatchSampler`
partitions mixed corpora into homogeneous mini-batches and synchronizes their
cardinality across distributed ranks; a heterogeneous Python list is never
packed into one transformer forward pass. Within each batch, a uniform random
permutation selects visible tokens. The transformer encoder processes only those
tokens. A learned mask token fills the hidden positions before the decoder, and
the modality-specific decoder head projects decoder output back to flattened
signal patches. The mean squared error is averaged over masked tokens after
per-patch normalization. Valid-channel masks exclude padded or missing coverage
from the loss.

`encode` runs the shared encoder without masking and returns contextual tokens;
`embed` mean-pools those tokens for downstream probes. All six modalities are
enabled in the default config, while checkpoints can serialize a smaller
modality subset.

## Known limitations

- Contiguous fsLR grayordinate groups are only a placeholder for anatomically
  informed parcels.
- Sensor-channel ordering is deterministic but not yet a coregistered spatial
  layout; cross-device montage alignment remains preprocessing work.
- Padding channels to a fixed patch width can create tokens containing partially
  empty channels.
- The current processor does not perform motion censoring, confound regression,
  artifact rejection, filtering, source localization, or parcellation; those
  operations belong to modality-specific preprocessing.
- fNIRS tensorization currently reads supported SNIRF channels directly; it is
  not yet a complete optical-density-to-haemoglobin physiology pipeline.
- A foundation model trained on mostly non-stroke data is a representation
  initializer, not a clinical stroke model, until adapted and validated on
  stroke cohorts.
