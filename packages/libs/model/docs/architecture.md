# Architecture notes

The design follows the convergent practice of the brain foundation-model
literature in `docs/references/` — primarily Universal Brain Model (same five+
modalities), REVE, LaBraM, BrainLM, BrainOmni, LUNA, and Brain-OF. Deviations
and deferred items are listed at the end.

## Modality-specific tokenization

An input window has shape `(B, C, T)` and one homogeneous modality label. Each
modality has a canonical sampling and patch contract in
`stroke_model.modalities`: fMRI uses multi-channel spatial patches over fsLR
grayordinates or parcellated timeseries, while EEG, MEG, fNIRS, iEEG, and
OPM-MEG use one sensor channel per spatial patch and modality-specific temporal
patch widths. Channels and time are zero-padded to complete edge patches.
Rearrangement produces tokens of shape `(B, P * U, S * Q)`, where `P` is the
number of spatial patches, `U` temporal patches, `S` channels per spatial patch,
and `Q` timepoints per temporal patch.

Every modality has its own linear input projection and reconstruction head
because patch widths differ. The transformer encoder/decoder trunk is shared.
Learned modality embeddings let the shared trunk distinguish acquisition
families while retaining a common representation space.

## Coordinate-based positional encoding

When `channel_positions` `(batch, channels, 3)` in millimetres are supplied,
tokens are encoded with 4D Fourier positional embeddings of their mean spatial
coordinate and temporal patch index (REVE; Universal Brain Model, LUNA, and
BrainOmni use the same idea). A learnable adjustment branch compensates Fourier
basis truncation. This makes token identity montage-aware: the same electrode at
the same head position receives the same positional signature regardless of
dataset channel ordering, and arbitrary or unseen montages remain valid inputs.
Without positions the model falls back to learned spatial/temporal grid
embeddings. Additional montage robustness comes from `--coord-noise-std`
Gaussian coordinate jitter during training (REVE) and spatially ordered
patching, which sorts channels by anatomy before grouping multi-channel patches
so neighbours share patches (BrainLM orders parcels cortically for the same
reason).

## Masked reconstruction and losses

Pretraining batches are homogeneous by modality. `MultimodalBatchSampler`
partitions mixed corpora into homogeneous mini-batches and synchronizes their
cardinality across distributed ranks. Within each batch, a uniform random
permutation selects visible tokens; the encoder processes only those tokens (75%
masked by default). A learned mask token fills hidden positions before the
decoder.

The objective combines literature-motivated terms:

- **Time-domain reconstruction** of per-patch normalized targets. fMRI uses MSE;
  electrophysiology and fNIRS default to smooth-L1 because heavy-tailed noise
  dominates L2 (REVE uses L1 for the same reason). `loss_type` overrides.
- **Frequency-domain reconstruction** (`frequency_loss_weight`): smooth-L1 over
  rFFT magnitudes of one-channel patches. Spectral structure is the
  neurophysiologically meaningful content and raw-waveform objectives
  underweight it (Brain-OF's MTFM weights frequency at 0.8; LaBraM argues raw
  reconstruction fails to converge for EEG).
- **Log-amplitude regression** (`logstd_loss_weight`): per-patch normalization
  discards amplitude, so the decoder predicts each patch's log standard
  deviation (Universal Brain Model does the same).
- **Secondary cross-layer reconstruction** (`secondary_loss_weight`, REVE): one
  attention-pooled global vector over all encoder layers reconstructs masked
  patches, preventing the final encoder layer from over-specializing and
  improving linear-probe transfer.

Optional **symmetric masking** (`--symmetric-masking`, LaBraM) runs two
complementary masked passes per batch from one shuffle — every token appears as
both visible context and reconstruction target. BERT-style mask-token corruption
is intentionally absent: the MAE encoder never consumes masked tokens, so there
is no mask token to corrupt in the input stream.

## Training recipe

`--max-train-channels` subsamples a random channel subset per batch step
(Universal Brain Model draws 64 random channels per window), preventing
fixed-layout overfitting. The optimizer defaults now follow the Universal Brain
Model pretraining recipe: AdamW β2=0.999, weight decay 0.02, no dropout.
`--lr-schedule wsd` selects warmup-stable-decay (stable for 90% of training,
then `1 - sqrt(t)` decay).

## Evaluation

`masked_patch_r2` reports held-out-style reconstruction R² in raw signal units
(BrainLM's canonical pretraining metric), and the training loop logs it per
modality from a deterministic window probe each epoch (`--validation-windows`).
This is a lightweight sanity signal, not a substitute for fully held-out dataset
evaluation or participant-disjoint downstream validation.

## Channel unification (experimental)

`stroke_model.unification` provides the LUNA/BrainOmni channel-unification
building blocks: orthogonally initialized learned queries compress any channel
set into a fixed latent set, with the LUNA query-specialization penalty, and a
coordinate-keyed reconstruction decoder that reads target patches out through
their 4D positional encodings rather than a fixed electrode table. These are
tested standalone but not yet wired into the pretraining forward pass; full
integration is future work.

## Deferred items (consciously not yet implemented)

- **Vector-quantized token targets** (Universal Brain Model RVQ, LaBraM neural
  tokenizer, BrainOmni BrainTokenizer). The literature consensus is that
  discrete spectral tokens outperform raw regression for electrophysiology, but
  a tokenizer is a separately trained artifact; this is the largest planned
  upgrade.
- **Study-balanced corpus sampling** (pool shares ∝ hours^¼). Requires
  per-window study metadata in shards; current sampling is modality-balanced.
- **Sparse mixture of experts** (Brain-OF) for modality-seesaw mitigation; adopt
  only if per-modality losses show the seesaw at scale.
- **Stimulus-stream decoding** (Universal Brain Model) and DINT attention.
- fNIRS optical-density → HbO/HbR conversion and TDDR motion correction belong
  to the physiology preprocessing stage; tensorization currently band-passes,
  resamples, and robust-scales supported SNIRF channels directly.

## Preprocessing contracts

Tensorization (pipeline package) now standardizes signals before windowing:
modality-specific band-pass and notch filtering (0.1–75 Hz + 50/60 Hz for
EEG/MEG/OPM-MEG, 0.1–200 Hz for iEEG, 0.01–0.5 Hz for fNIRS; skipped when
recordings are too short for stable FIR filtering), canonical resampling, robust
median/IQR scaling with per-modality clipping for neurophysiology (BrainLM/UBM),
and detrend + z-score for fMRI. Channel positions are extracted from
digitization when present, falling back to the standard 10-05 montage by
electrode name for EEG, and stored as `channel_positions` (mm) in shards.

## Known limitations

- Contiguous fsLR grayordinate groups are only a placeholder for anatomically
  informed parcels; parcellated `.ptseries.nii` input is supported and is the
  recommended fMRI path.
- Zero coordinates for channels without digitization coincide with the head
  center; montages without positions should rely on the learned grid fallback.
- Padding channels to a fixed patch width can create tokens containing partially
  empty channels.
- The processor does not perform motion censoring, confound regression, artifact
  rejection, or source localization; those remain modality-specific
  preprocessing work.
- A foundation model trained on mostly non-stroke data is a representation
  initializer, not a clinical stroke model, until adapted and validated on
  stroke cohorts.
