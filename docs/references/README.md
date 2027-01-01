# References

Curated academic references for neural foundation models and brain-signal
representation learning.

## Layout

- `pdf/` — source papers.
- `tei/` — GROBID TEI XML generated from the PDFs.
- `md/` — Markdown renderings generated from the TEI XML.
- `.grobid/` — local corpus database, metadata, search index, and dashboard;
  ignored by git.

Treat `tei/` and `md/` as generated artifacts. Update the source PDF set and
regenerate the outputs instead of editing converted files by hand.

## Papers

| Paper                                                                                                     | Source                                                                                                                     | TEI XML                                                                                                                        | Markdown                                                                                                                      |
| --------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| BIOT- Biosignal Transformer for Cross-data Learning in the Wild                                           | [PDF](<pdf/BIOT- Biosignal Transformer for Cross-data Learning in the Wild.pdf>)                                           | [TEI](<tei/BIOT- Biosignal Transformer for Cross-data Learning in the Wild.tei.xml>)                                           | [Markdown](<md/BIOT- Biosignal Transformer for Cross-data Learning in the Wild.md>)                                           |
| Brain-OF- An Omnifunctional Foundation Model for fMRI, EEG and MEG                                        | [PDF](<pdf/Brain-OF- An Omnifunctional Foundation Model for fMRI, EEG and MEG.pdf>)                                        | [TEI](<tei/Brain-OF- An Omnifunctional Foundation Model for fMRI, EEG and MEG.tei.xml>)                                        | [Markdown](<md/Brain-OF- An Omnifunctional Foundation Model for fMRI, EEG and MEG.md>)                                        |
| BrainBERT- Self-supervised representation learning for intracranial recordings                            | [PDF](<pdf/BrainBERT- Self-supervised representation learning for intracranial recordings.pdf>)                            | [TEI](<tei/BrainBERT- Self-supervised representation learning for intracranial recordings.tei.xml>)                            | [Markdown](<md/BrainBERT- Self-supervised representation learning for intracranial recordings.md>)                            |
| BrainLM- A foundation model for brain activity recordings                                                 | [PDF](<pdf/BrainLM- A foundation model for brain activity recordings.pdf>)                                                 | [TEI](<tei/BrainLM- A foundation model for brain activity recordings.tei.xml>)                                                 | [Markdown](<md/BrainLM- A foundation model for brain activity recordings.md>)                                                 |
| BrainOmni- A Brain Foundation Model for Unified EEG and MEG Signals                                       | [PDF](<pdf/BrainOmni- A Brain Foundation Model for Unified EEG and MEG Signals.pdf>)                                       | [TEI](<tei/BrainOmni- A Brain Foundation Model for Unified EEG and MEG Signals.tei.xml>)                                       | [Markdown](<md/BrainOmni- A Brain Foundation Model for Unified EEG and MEG Signals.md>)                                       |
| Brant- Foundation Model for Intracranial Neural Signal                                                    | [PDF](<pdf/Brant- Foundation Model for Intracranial Neural Signal.pdf>)                                                    | [TEI](<tei/Brant- Foundation Model for Intracranial Neural Signal.tei.xml>)                                                    | [Markdown](<md/Brant- Foundation Model for Intracranial Neural Signal.md>)                                                    |
| CBraMod- A Criss-Cross Brain Foundation Model for EEG Decoding                                            | [PDF](<pdf/CBraMod- A Criss-Cross Brain Foundation Model for EEG Decoding.pdf>)                                            | [TEI](<tei/CBraMod- A Criss-Cross Brain Foundation Model for EEG Decoding.tei.xml>)                                            | [Markdown](<md/CBraMod- A Criss-Cross Brain Foundation Model for EEG Decoding.md>)                                            |
| LUNA- Efficient and Topology-Agnostic Foundation Model for EEG Signal Analysis                            | [PDF](<pdf/LUNA- Efficient and Topology-Agnostic Foundation Model for EEG Signal Analysis.pdf>)                            | [TEI](<tei/LUNA- Efficient and Topology-Agnostic Foundation Model for EEG Signal Analysis.tei.xml>)                            | [Markdown](<md/LUNA- Efficient and Topology-Agnostic Foundation Model for EEG Signal Analysis.md>)                            |
| Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI                    | [PDF](<pdf/Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI.pdf>)                    | [TEI](<tei/Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI.tei.xml>)                    | [Markdown](<md/Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI.md>)                    |
| REVE- A Foundation Model for EEG -- Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects | [PDF](<pdf/REVE- A Foundation Model for EEG -- Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects.pdf>) | [TEI](<tei/REVE- A Foundation Model for EEG -- Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects.tei.xml>) | [Markdown](<md/REVE- A Foundation Model for EEG -- Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects.md>) |
| Universal Brain Model- scaling a single architecture across recording devices                             | [PDF](<pdf/Universal Brain Model- scaling a single architecture across recording devices.pdf>)                             | [TEI](<tei/Universal Brain Model- scaling a single architecture across recording devices.tei.xml>)                             | [Markdown](<md/Universal Brain Model- scaling a single architecture across recording devices.md>)                             |

## Regenerate

The conversion uses `open-md` and a reachable GROBID service. From the `open.md`
repository checkout:

```bash
GROBID_DATA_DIR=/Users/hieudoan/git/github.com/hieudoanm/open.brain.fm/docs/references \
  cargo run -p open-md-cli -- grobid convert
```

With an `open-md` binary on `PATH`, the equivalent command is:

```bash
GROBID_DATA_DIR=/Users/hieudoan/git/github.com/hieudoanm/open.brain.fm/docs/references \
  open-md grobid convert
```

The pipeline is resumable: existing TEI files are not requested from GROBID
again, and existing Markdown files are not rewritten. To rebuild Markdown after
an `open-md` renderer fix, remove the generated files in `md/` and rerun the
same command; the cached TEI files will be reused.
