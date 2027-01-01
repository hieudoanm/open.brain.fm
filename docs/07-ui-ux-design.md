# 07 — UI/UX Design

Operator-facing surfaces only; there is no end-user application UI.

## Unified landing page (`packages/landing`)

Single-page Next.js static export (`output: "export"`). Production `basePath`
and `assetPrefix` are `/open.brain.fm`, producing
`https://hieudoanm.github.io/open.brain.fm/`.

Sections in order:

1. **Hero** — "How to train a brain foundation model across open neural
   modalities", acquisition-family count, seed-registry scale, default mask
   ratio, and the patch → mask → encode → decode → validate loop.
2. **Status/datasets** — flat workflow badges `01`–`06`, multimodal-registry
   examples, and a link to the complete 968-accession seed registry.
3. **Recipe** — eight numbered training steps: define, register, standardize,
   tensorize, patchify, pretrain, validate, and release.
4. **Train** — deterministic local multimodal smoke-training commands,
   checkpoint artifacts, and correctness gates before scaling.
5. **Model** — concise shared masked-autoencoder architecture, modality
   adapters, tokenization, validation caveats, and checkpoint status panel.
6. **Download** — three honest artifact cards: pending pretrained checkpoint,
   available source ZIP, and available development checkout.
7. **Features** — metadata-first corpus governance, modality-aware visible-token
   pretraining, and validation-before-release discipline.
8. **Workflows/CTA** — runner boundaries, dry-run make commands, smoke-training
   link, and source repository link.

## Visual system

- Monochrome only: white-ish backgrounds, black-ish text/marks, gray borders and
  muted text.
- Red is reserved for errors and is not a brand accent.
- Shared molecules: `Navbar`, `Hero`, `Terminal`, `Features`, `CTA`, `Footer`.
- Canonical SVG/PNG/social assets live in `assets/branding/` and are
  synchronized into `packages/landing/public/`.

## Copy rules

- Never imply that broad multimodal OpenNeuro pretraining is clinical stroke
  validation.
- Never present `ds004498` as cohort-level evidence.
- Never show a checkpoint download as available before validated release
  artifacts exist.
