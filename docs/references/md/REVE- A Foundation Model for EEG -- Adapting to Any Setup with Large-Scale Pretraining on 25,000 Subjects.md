---
title:
  'REVE: A Foundation Model for EEG Adapting to Any Setup with Large-Scale
  Pretraining on 25,000 Subjects'
authors:
  'Yassine El Ouahidi, Jonathan Lys, Philipp Thölke, Nicolas Farrugia, Bastien
  Pasdeloup, Vincent Gripon, Karim Jerbi, Giulia Lioi'
year: 2025
---

# REVE: A Foundation Model for EEG Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects

**Authors:** Yassine El Ouahidi, Jonathan Lys, Philipp Thölke, Nicolas Farrugia,
Bastien Pasdeloup, Vincent Gripon, Karim Jerbi, Giulia Lioi

## Abstract

Foundation models have transformed AI by reducing reliance on task-specific data
through large-scale pretraining. While successful in language and vision, their
adoption in EEG has lagged due to the heterogeneity of public datasets, which
are collected under varying protocols, devices, and electrode configurations.
Existing EEG foundation models struggle to generalize across these variations,
often restricting pretraining to a single setup, resulting in suboptimal
performance, in particular under linear probing. We present REVE (Representation
for EEG with Versatile Embeddings), a pretrained model explicitly designed to
generalize across diverse EEG signals. REVE introduces a novel 4D positional
encoding scheme that enables it to process signals of arbitrary length and
electrode arrangement. Using a masked autoencoding objective, we pretrain REVE
on over 60,000 hours of EEG data from 92 datasets spanning 25,000 subjects,
representing the largest EEG pretraining effort to date. REVE achieves
state-of-the-art results on 10 downstream EEG tasks, including motor imagery
classification, seizure detection, sleep staging, cognitive load estimation, and
emotion recognition. With little to no fine-tuning, it demonstrates strong
generalization, and nuanced spatio-temporal modeling. We release code,
pretrained weights, and tutorials 2 to support standardized EEG research and
accelerate progress in clinical neuroscience.

## Article

### Introduction

Electroencephalography (EEG) is a non-invasive technique widely used to study
brain activity, with applications spanning brain-computer interfaces (BCIs),
clinical diagnostics, and neuroscience research. Despite its potential, the
adoption of EEG-based technologies remains limited (Lotte et al., 2018). A key
challenge is developing models that generalize effectively to new subjects. EEG
data varies widely in electrode configurations, recording conditions, and
subject-specific factors, complicating model transferability. This heterogeneity
has led to a fragmented ecosystem of datasets and task-specific models, many of
which struggle to generalize across settings.

Foundation models have transformed natural language processing (Achiam et al.,
2023;Dubey et al., 2024;Warner et al., 2024) and computer vision (Radford et
al., 2021;Caron et al., 2021;Kirillov et al., 2023) by leveraging large-scale
pretraining to enable transfer with minimal supervision. Their To enhance
learning during pretraining, we apply a joint spatio-temporal block masking
strategy that masks structured regions across both spatial and temporal
dimensions. Random masking, proposed for EEG by Chien et al. (2022), was later
improved through spatial masking (Mohammadi Foumani et al., 2024;Guetschel et
al., 2024). In this work, we extend the masking strategy to the temporal domain.
This builds on insights from image modeling, where structured masking
outperforms random masking (Xie et al., 2022), a trend also supported by our
ablation results (Table 18, Appendix). As neighboring segments of EEG, in both
spatial and temporal domain, are typically similar, naive random masking could
leave redundant information exposed, reducing the difficulty of reconstruction.
In contrast, block masking better disrupts these patterns, encouraging more
effective learning.

Our block masking strategy is governed by the following parameters: The masking
Ratio M r controls the overall proportion of masked tokens. The spatial Masking
Radius R s and Temporal Masking Radius R t respectively define the spatial
extent (around a selected channel) and the time window (around a selected token)
to be masked. Similarly, the Dropout Ratio D r sets the fraction of masked
tokens for which the entire time series of the corresponding channel is dropped,
while the dropout Radius R d determines the spatial neighborhood affected by
dropout. For tokens not dropped, temporal masking is applied within radius R t .
This process yields a binary mask B ∈ R C×p , containing N m = ⌊(1 -M r ) • C •
p⌋ masked entries (zeros) and N m = C • p -N m unmasked entries (ones).

### 4D Position Encoding Strategy

Unlike prior works that rely on learned embedding tables for spatial encoding
vectors (Jiang et al., 2024;Wang et al., 2024b), we directly generate position
encodings from the spatio-temporal coordinates of the tokens, allowing the
processing of signals of any length or EEG layout and enabling better
generalization to unseen setups. More specifically, our method uses a
transformation applicable to each position, utilizing the actual 3D coordinates
and timestep of each EEG patch, enabling the model to handle arbitrary electrode
configurations and sequence lengths without relying on learned embeddings.

### 4D Positional Encoding and Spatial Augmentation.

We start with the spatial positions of the EEG electrodes P ∈ R C×3 , where each
row of P contains the (x, y, z) coordinates of a channel, to which we add
Gaussian noise with standard deviation σ noise . This improves generalization to
diverse electrode positions and ensures robustness to variability in head size
or electrode placement. We extend P with a temporal component, resulting in P
ext ∈ R C×p×4 , where p is the number of patches obtained from segmenting EEG
signal, as defined in Section 2.1. The temporal dimension is represented as
discrete values from 1 to p, scaled by a factor s t to ensure a scale similar to
the spatial dimensions.

### 4D Fourier-Based Position Encoding.

Building on the 2D approach proposed by Défossez et al. (2023), we extend the
Fourier positional encoding method to 4D in our encoding strategy, as follows.
Each positional component (x, y, z, t) of P ext is projected into a
multi-frequency space, using n freq frequencies per dimension. The frequency
assignment follows a Cartesian product structure, i.e., all combinations of
frequencies across the four dimensions contribute to the encoding, resulting in
a flattened vector of dimension n 4 freq . A hierarchical periodicity emerges:
the period of x is n 1 freq , of y is n 2 freq , of z is n 3 freq , and of t is
n 4 freq . Then, applying sine and cosine transformations doubles the embedding
size, producing a positional vector of dimension 2 • n 4 freq . We ensure that
the embedding dimension matches the hidden size required by the 4DPE module,
with n freq ∈ {3, 4, 5} resulting in the final embedding F pe ∈ R C×p×D E . The
4D encoding adds minimal compute overhead, with sinusoidal computations and a
small linear layer. Computational cost scales linearly with the number of input
tokens (channels × temporal patches) and is negligible relative to the
transformer backbone.

### Final Adjusted Position Encoding.

To complement the fixed Fourier features, we also process P ext through a linear
layer followed by GELU (Hendrycks and Gimpel, 2016) and LayerNorm (Lei Ba et
al., 2016), producing a learnable representation F lin ∈ R C×p×D E . This
component adapts the positional encoding to the specific dataset and task, and
can compensate for any truncation in the Fourier basis. The final positional
encoding is given by P enc = LayerNorm(F pe + F lin ), combining the structured
inductive bias of Fourier features with the flexibility of learned adaptation.
This vector is added to the non-masked patch embeddings before being passed to
the transformer encoder similarly to MAE (He et al., 2022), and is consistent
with standard absolute positional encoding practices (Vaswani, 2017). The
ablation study in Table 19 confirms that this method outperforms both fixed
learnable and purely MLP-based positional encoding schemes.

### Transformer

Our model extends the standard Transformer architecture (Vaswani, 2017) with
enhancements that improve efficiency and stability. We use RMSNorm (Zhang and
Sennrich, 2019) in lieu of LayerNorm as a normalization layer for better
training stability, and choose GEGLU (Shazeer, 2020) as the activation function
in the feed-forward network (FFN) layers as it outperforms standard GELU through
more expressive gating mechanisms (Geiping and Goldstein, 2023). This choice is
further supported by the ablation results in Table 20. Our FFN layers follow a
two-layer structure with an expansion ratio of 8 3 , consistent with designs
from LLaMA (Touvron et al., 2023), Qwen (Bai et al., 2023) or Mistral (Jiang et
al., 2023). Following Dayma et al. (2021), we remove bias terms from all linear
layers except the final decoder layer. This reallocates the parameter budget to
linear transformations, improving efficiency. We use Flash Attention v2
(Dao, 2024) for memory and computational efficiency in the attention as it
reduces the softmax overhead and ensures scalability to long sequences, while
maintaining the core transformer formulation.

### Masked EEG Reconstruction Methodology

During pretraining, our model reconstructs EEG signal of masked patches using
information from the visible, unmasked patches. The overall pretraining
framework is illustrated in Figure 1.

Let P m ∈ R Nm×w , and P m ∈ R N m ×w denote the masked and visible patches,
respectively, with N m and N m as defined in Section 2.1. The associated patch
embeddings are denoted as E m for masked patches and E m for visible patches.

We adopt the MAE structure from He et al. (2022), with a larger encoder and a
lighter decoder each following the architecture described in Section 2.3. Only
the embeddings of the visible patches E m , enriched with their positional
encodings are passed through the encoder, to produce latent representations F m
. Masked patches are represented using a learned embedding, repeated N m times
and also augmented with positional encodings. Before entering the decoder,
positional encodings are re-added to both visible and masked latent patches.
Together, they form the decoder input from which the raw EEG signal of the
masked patches is reconstructed.

Unlike the original MAE, which uses a separate set of fixed positional encodings
for the decoder, we reuse the same encoding for both the encoder and decoder.
This design ensures flexibility for processing EEG signals with varying temporal
lengths and electrode configurations.

The output of the decoder transformer, is passed through a linear projection
layer that maps latent patches back into the signal space, reconstructing the
raw EEG signal of the masked patches. Reconstructed patches minimize the L 1
loss relative to the original raw EEG patches:

$$
L = 1 |P m | i∈Pm P(i) m -P (i) m 1 (1)
$$

where P(i) m represents the reconstructed signal for patch i, and P (i) m is the
original signal. We chose L 1 loss over L 2 due to the inherently noisy nature
of EEG signals. While L 2 amplifies the influence of noise, L 1 loss offers
greater robustness by reducing the impact of outliers.

In addition to the main reconstruction loss, we introduce a secondary task that
reconstructs masked patches from a compact global representation. We apply
attention pooling over the outputs of all Multi-Head Attention (MHA) layers in
the encoder: the output tokens (after FFN) from each MHA block are concatenated
and attended by a learned query token. This pooled token is then repeated,
enriched with positional encodings, and passed through a 2-layer FFN to
reconstruct the masked patches. As with the primary loss, we use L 1 loss for
reconstruction. The total loss is a weighted sum: Loss = Primary Loss + λ •
Secondary Loss This secondary loss encourages the encoder to distribute useful
information across all layers, mitigating over-specialization in the final layer
and yielding more generalizable representations.

The secondary loss mitigates a limitation of the MAE framework: the final
encoder layer can overfit to the reconstruction task, especially with a shallow
decoder (He et al., 2022). By pooling features across all transformer layers
(Alkin et al., 2024), the learned token captures a compact, global EEG
representation, encouraging more balanced use of the encoder depth. This leads
to stronger, more generalizable features for downstream tasks like linear
probing, few-shot learning, and transfer without fine-tuning.

After the pretraining phase, the decoder is discarded, and only the encoder is
used. In this case, no embeddings are masked, i.e., P m = E m = ∅. All patches
are processed as usual by retaining their associated positional encoding.

To avoid confusion regarding terminology, we clarify that the terms "encoder"
and "decoder" are used here in the context of masked auto-encoders (MAE), not in
the autoregressive Transformer sense. All Transformer blocks in REVE are
non-causal and operate within a standard encoder-style attention pattern; no
autoregressive training is involved. The "decoder" refers solely to the
lightweight reconstruction head used to recover masked EEG segments during
self-supervised pretraining.

### Experiments

### Pretraining

This section outlines the data sources and preprocessing steps used for
pretraining, followed by our strategy for scalable and effective representation
learning across diverse datasets.

### Dataset Collection & Preprocessing

To enable large-scale pretraining, we assembled a massive and diverse collection
of EEG recordings from open-source or request-accessible datasets. It comprises
19 TB of raw data, spanning 24,274 subjects, 150,833 unique sessions, and 61,415
hours of recordings drawn from 92 different sources, including OpenNeuro
(Markiewicz et al., 2021), MOABB (Aristimunha et al., 2023), and TUH (Obeid and
Picone, 2016). To our knowledge, this is the largest and most diverse EEG
dataset assembled for training a foundation model. The most extensive prior
effort, by Yuan et al. (2024a), comprised approximately 40,000 hours of
recordings, but primarily relied on intracranial EEG (iEEG) rather than
non-invasive EEG. A summary of the dataset composition and a full list of
included sources are provided in Appendix B. While the majority of the data
consists of clinical EEG recordings, we also include a substantial subset of
cognitive and BCI-related data which, although smaller in proportion, tend to be
cleaner and more diverse. We also collected electrode positional information for
each recording. When 3D coordinates were available, they were used directly;
otherwise, positions were inferred from standard labels. Channels without
identifiable names or positional data were excluded. The dataset spans a wide
range of EEG systems and formats-including BrainVision, BioSemi, EDF, GDF, and
EEGLAB, with most recordings adhering to the 10-5 system (Oostenveld and
Praamstra, 2001). In total, the dataset includes 396 unique electrode names.

Our preprocessing pipeline is designed to preserve signal diversity and
prioritize robustness when scaling. We only removed recordings shorter than 10
seconds, and those used in downstream tasks. Remaining signals were resampled to
200 Hz, band-pass filtered (0.5-99.5 Hz), and converted to float32, resulting in
a 6 TB dataset. To address amplitude variations across recordings, we applied
Z-score normalization with statistics computed across the recording sessions to
ensure robust statistics. After normalization, values exceeding 15 standard
deviations were clipped, as in Défossez et al. (2023). Unlike CBraMod (Wang et
al., 2024b), which excluded signals above 100 µV, our approach retains them,
resulting in about 60,000 hours of EEG, compared to 9,000 in CBraMod and 2,534
in LaBraM.

### Pretraining Strategy & Scaling 3.2 Training and Scaling Strategy

We present the training procedure used for pretraining the Small model and
detail how it scales to larger architectures under constrained resources. Our
training framework builds upon recent advances in state-of-the-art NLP
methodologies (Warner et al., 2024). We use the StableAdamW (Wortsman et
al., 2023) optimizer, designed for low precision frameworks and improved
stability, thanks to the Adafactor-style gradient clipping (Shazeer and Stern,
2018). Table 5 of the Appendix lists the optimizer hyperparameters. The learning
rate follows a Warmup Stable Decay (trapezoidal) schedule (Hu et al., 2024),
known for its robustness to learning rate variations (Hägele et al., 2024). We
use a linear warmup over 10% of the first epoch, followed by 80% at peak LR, and
a linear decay to 1% of the maximum. Unlike one-cycle schedules that reset every
epoch, our cyclic trapezoidal variant allows multiple cooldown phases across
epochs, particularly beneficial for EEG training where masked token sampling
introduces variability. We apply Megatron-style initialization (Shoeybi et
al., 2019) with a standard deviation of 0.02 for all transformer layers and the
mask token, ensuring stable dynamics. Other parameters use PyTorch's default
initializations.

A key factor for the success of foundation models is the simultaneous scaling of
both training datasets and model architectures (Touvron et al., 2023). We
describe our scaling methodology to maximize computational efficiency and
accommodate larger models within constrained resources. To scale model capacity,
we adjust depth, width, and number of attention heads while maintaining a fixed
FFN ratio. Table 6 of the Appendix summarizes these configurations. This scaling
strategy enables efficient capacity expansion while preserving architectural
consistency across model sizes. Recent advances in NLP provide strong
theoretical and empirical evidence for the existence of scaling laws (Kaplan et
al., 2020;Hoffmann et al., 2022), which govern the relationship between model
size, training dynamics, optimization and initialization hyperparameters. We
follow the power law η ∝ D α D , with α D = -0.90 and D the model dimension, for
the learning rate, as derived in Everett et al. (2024). The optimal LR is first
swept on the small model and then scaled accordingly. To efficiently train
models, we use data parallelism, maintaining a constant batch size by reducing
per-GPU loads for large models. A load-aware data-shuffling strategy groups
samples by electrode count, shuffles within and across buckets, and balances
batches across GPUs to avoid bottlenecks, for constant optimization steps and
maximized throughput. Although scaling laws exist for adjusting AdamW momentum
terms (Malladi et al., 2022), our use of a constant effective batch size across
models allows us to fix β 1 and β 2 . Regarding initialization, while Hägele et
al. (2024) suggests scaling σ init ∝ D -0.5 , our width increase (from 200 to
1, 216) leads us to keep σ init = 0.02 fixed across scales.

### Downstream tasks

Downstream task datasets To evaluate the performance and generalizability of our
EEG foundation model, we perform extensive assessments across 10 diverse
downstream tasks, selected to ensure comparability with existing models in the
field. These tasks span a variety of EEG-based applications, including sleep
staging, emotion and event classification, detection of stress and mental
disorder , across the following datasets: PhysioNet-MI (Goldberger et al.,
2000), BCIC-IV-2a (Tangermann et al., 2012), TUEV (Obeid and Picone, 2016), TUAB
(Obeid and Picone, 2016), HMC (Alvarez-Estevez and Rijsman, 2021), ISRUC
(Khalighi et al., 2016), FACED (Chen et al., 2023), Mumtaz (Mumtaz, 2016),
Mental Arithmetic (MAT) (Zyma et al., 2019), and BCI2020-IV-3 (Jeong et al.,
2022). A summary of these datasets is provided in Table 1, with a more detailed
description available in the Appendix. Our evaluation process maintains strict
consistency with prior works by adhering to the same train/val/test splits used
in earlier studies, ensuring that our results are directly comparable to
baseline models. Specifically, we follow the protocols from CBraMod (Wang et
al., 2024b), LaBraM (Jiang et al., 2024), and BIOT (Yang et al., 2024),
guaranteeing fair comparisons across tasks. For fairness in preprocessing, we
adopt the same pipeline as the baselines. A notable correction was made for the
ISRUC dataset, where we identified and removed a bug in the baseline code
involving the inclusion of a chin electrode instead of an EEG electrode. Our
results for REVE exclude the chin electrode, aligning with proper electrode
placement.

Finetuning Fine-tuning EEG-based models presents unique challenges due to the
small size of available datasets and the high noise levels in EEG recordings.
Unlike large-scale vision datasets, EEG datasets are often limited in size,
subject-dependent, and prone to distribution shifts across different recording
setups. Effective fine-tuning must therefore maximize generalization while
mitigating the risk of overfitting. To address this, we adopt a two-step
fine-tuning strategy, incorporating techniques specifically designed to enhance
stability and adaptability. This includes the use of parameter-efficient
fine-tuning techniques (Suzumura et al., 2024) tailored to this domain.

For downstream classification tasks, the two-step strategy, inspired by Kumar et
al. (2022), goes as follow: We first train a linear probe while keeping the
encoder frozen, aligning the classifier with the pretrained feature space. Next,
we unfreeze the encoder and fine-tune the entire network for task-specific
adaptation, preserving the robustness of the pretrained model. Importantly, this
two-step strategy is implemented as a single continuous training run, where the
backbone is initially frozen (i.e., only the head is trained) and later
unfrozen. This approach is well-suited for EEG data, where distributions can
shift significantly across datasets. We employ dropout and Mixup (Zhang et
al., 2018) as data augmentation for improved robustness. To further mitigate
catastrophic forgetting and improve efficiency, we integrate Low-Rank Adaptation
(LoRA) into the attention blocks, within the query, key, value, and output
(QKVO) projection layers. Instead of fine-tuning the entire model, LoRA
introduces trainable low-rank matrices that enable effective adaptation while
preserving the integrity of the pretrained model's knowledge (Hu et al., 2022).

Each training step includes a warmup phase (Kalra and Barkeshli, 2024) followed
by a cooldown phase. The cooldown phase employs a Reduce-on-Plateau learning
rate scheduler, which dynamically lowers the learning rate when training
convergence slows to preventing overfitting.

To further enhance robustness, we explore model souping (Wortsman et al., 2022),
which averages the weights of multiple fine-tuning runs to improve accuracy.
Given the stochasticity and noise inherent in EEG datasets, souping smooths
gradients and reduces variance across different fine-tuning trajectories. Our
experiments confirm that this approach enhances generalization and produces more
stable performance across diverse EEG tasks.

By integrating structured fine-tuning with data augmentation, LoRA and model
souping, our approach effectively addresses the small-scale and noisy nature of
EEG datasets. These techniques effectively ensure robust and generalized
adaptation to downstream tasks.

### Results and Discussion

We evaluate REVE against non-foundation and foundation model baselines on the
previously discussed datasets.

Non-Foundation Models: We compare to EEGNet (Lawhern et al., 2018), EEGConformer
(Song et al., 2022), SPaRCNet (Jing et al., 2023), ContraWR (Yang et al., 2021),
CNN-Transformer (Peh et al., 2022), FFCL (Li et al., 2022), and ST-Transformer
(Song et al., 2021).

Foundation Models: We compare to BIOT (Yang et al., 2024), LaBraM (Jiang et
al., 2024) and CBraMod (Wang et al., 2024b). We report results displayed in
existing studies.

We report the balanced accuracy for each dataset and provide additional
evaluation metrics in the appendix. Table 2 shows that REVE achieves
state-of-the-art performance on the downstream tasks in this study, with an
average gain of 2.5%, compared to CBraMod the highest performing baseline. The
results on ISRUC and HMC (Appendix C.6) show that the model effectively
generalizes beyond the 10-second segments it was pretrained on, performing well
on tasks with 30-second inputs, which highlights the strength of our positional
encoding method. The results on TUEV highlight the model's ability to generalize
to unseen electrode configurations, including bipolar setups never encountered
during training.

In addition to the detailed evaluation metrics provided in Appendix C, we report
the performance of the Large model across our downstream tasks in Table 4. We
observe that the Large model consistently produces richer embeddings, leading to
improved linear probing performance compared to the Base model. Model souping
consistently improved performance, averaging a 1.5% gain when combining at least
5 Base or Large models. For example, REVE-Base achieved 69.6% balanced accuracy
on TUEV using the 10 models from Table 2. However, souping showed limited
benefits for the small models and sometimes led to negative outcomes.

Table 3 highlights the importance of REVE's pretraining phase. Without
pretraining, CBraMod outperforms REVE by at least 8%. However, pretraining
improves REVE-Base by 11%, while CBraMod gains only 2%, a trend also observed in
the LaBraM paper. This suggests that REVE benefits more significantly from
pretraining, whereas other models derive most of their performance from
architectural design rather than pretraining learned representations. A key
advantage of REVE is its ability to produce high-quality latent spaces without
heavy fine-tuning, as evidenced by linear probing results in Table 4: REVE
consistently outperforms CBraMod across all downstream tasks and model sizes,
with REVE-Large achieving nearly 17% higher performance. These results also
highlight REVE's ability to scale effectively with model size, yielding richer
and more generalizable embeddings as capacity increases. Providing rich,
ready-to-use embeddings is crucial for enabling zero-shot analysis, faster BCI
calibration, and improved performance in low-data or sparsely annotated
settings. REVE also benefits from its spatial encoding strategy, which enables
transfer across diverse EEG configurations. In Appendix D, we further
demonstrate the contribution of our secondary loss function, a novel component
of our framework, which proves particularly effective in frozenfeature
scenarios. The secondary objective reconstructs masked tokens using a
compressed, global representation from attention pooling. This pooling acts as
an information bottleneck, forcing the model to distill key information from the
entire input sequence into a single vector. As shown by Table 17, the secondary
loss mainly improves the quality of the frozen embeddings of the model.

### Limitations and Future Work

The model has some limitations, requiring signals to be at least one second and
multiples of one second. A way to address this could be to leverage padding with
causal masking.

While the focus has been on collecting large EEG datasets for pretraining, an
important next step could be to curate this data more selectively. This includes
removing low-quality recordings, balancing distributions, and identifying
representative subsets, especially given the inherently noisy nature of EEG
signals. Our current pretraining corpus aggregates 92 publicly available EEG
datasets spanning over 25,000 subjects, which helps reduce overfitting to any
single source. However, most public EEG data originates from North America and
Europe, resulting in limited demographic diversity-a key limitation that calls
for broader, more equitable data collection efforts. To partially mitigate such
imbalances, we leverage self-supervised learning (MAE), which has been shown to
be robust to long-tailed and heterogeneous data distributions (Xu et al., 2023).
Targeted selection strategies, combined with robust SSL objectives, could help
focus on the most informative and complementary data for building stronger,
fairer, and more efficient foundation models. Thanks to its flexibility in
handling any EEG configuration, REVE could itself guide this curation process.

We also plan to extend our study to diverse tasks, including zero-/few-shot
regimes. This first iteration uses a simple MAE approach and a standard
transformer, but future improvements could leverage more advanced SSL techniques
and architectures. We release the model's code, weights and guidelines for
adapting it to mainstream EEG tasks. In parallel, our findings point toward the
presence of scaling effects in EEG foundation models. Identifying precise
scaling laws that capture how model size, data volume, and downstream
performance interact would be valuable for future work.

### Conclusion

EEG research has lacked a foundation model that transfers robustly across
devices, montages, and tasks-especially under linear probing. REVE contributes
to bridging this gap. Trained on 60,000 hours from 92 datasets and 25,000
subjects, REVE combines a 4D Fourier positional encoding that natively supports
arbitrary electrode layouts and sequence lengths with masked autoencoding
enhanced by spatio-temporal block masking and a global-token secondary loss.
Across 10 benchmarks, it sets a new state of the art (average +2.5% balanced
accuracy over prior foundation models), delivers up to 17% gains in linear
probing, and generalizes to unseen/bipolar montages and longer inputs than used
in pretraining. These properties enable faster BCI calibration, more reliable
cross-site clinical deployment, and standardized embeddings for downstream
analytics. We release code, weights, loaders for arbitrary 3D coordinates, and
training/eval recipes. We invite the community to extend REVE to broader
populations and modalities (MEG/iEEG/OPM-MEG), and to co-build a cross-montage
benchmark for fair, scalable EEG evaluation.

### Appendix A Configurations

We report the hyperparameters used to train the REVE suite of models, including
data preprocessing steps, self-supervised masking configurations, and optimizer
settings governing the training dynamics. Notations are consistent with those in
the main text.

### B Pretraining dataset

We include a summarized description of the pretraining dataset composition,
grouped by category, platform of origin and number of channels. The final
dataset spans 61,415 hours of recordings from 92 datasets encompassing 24,274
subjects. We provide and exhaustive list of the datasets in the pretraining set,
along with their respective licenses.

ds005508 (Shirazi et al., 2024a), ds005697 (Li and Zhao, 2024), ds005620 (Bajwa1
et al., 2024), ds005594 (Taylor et al., 2024), ds005586 (Baykan and Schütz,
2024). OpenNeuro is under the Creative Commons CC0 license.

Other sources: NMT (Khan et al., 2022) under the Creative Commons Attribution
License (CC BY), HMS (Ram et al., 2024) under the Attribution-NonCommercial 4.0
International (CC-BY-NC-4.0), SparrKULee (Accou et al., 2023) under the
Attribution-Non Commercial 4.0 International (CC-BY-NC-4.0), Inria Large (Dreyer
et al., 2023) the data on Zenodo being under the Creative Commons Attribution
4.0 International, THINGS2 (Gifford et al., 2022), under the CC-By Attribution
4.0 International license, TDBRAIN (Van Dijk et al., 2022), under the GPL-3.0
license, TUH (Obeid and Picone, 2016), freely available with registration
required.

### C Detailed results

This section presents detailed results on downstream tasks along with concise
descriptions of the datasets.

### C.1 Emotion Recognition

FACED (Chen et al., 2023) We evaluate on the FACED dataset, which contains
32-channel EEG recordings (originally at 250 Hz, resampled to 200 Hz) from 123
subjects across nine emotion classes.

The data is segmented into 10,332 samples of 10 seconds each. We follow the
standard split: subjects 1-80 for training, 81-100 for validation, and 101-123
for testing. Goldberger et al., 2000) is used for motor imagery classification.
It contains recordings with 64 channels at a 160 Hz sampling rate and includes 4
classes: left fist, right fist, both fists, and feet. As in CBraMod, we select
4-second samples of the signals, resulting in 9,837 samples. Following CBraMod's
protocol, subjects 1-70 are used for training, 71-89 for validation, and 90-109
for testing. We retain all subjects and use full 4-second windows to stay
consistent with CBraMod. To handle lower sampling rates in some recordings, we
load all data at 128 Hz (using a 64 Hz low-pass filter) before resampling to 200
Hz. Physionet-MI is under the Open Data Commons Attribution License v1.0.

BCIC-IV-2a (Tangermann et al., 2012) is also used for motor imagery
classification. It contains EEG recordings from 9 subjects performing 4 motor
imagery tasks: left hand, right hand, both feet, and tongue. Data were collected
over 2 sessions with 22 electrodes at 250 Hz. Each session includes 288 trials
(72 per task). We use the [2,6] second window from each trial, apply a 0.5-99.5
Hz band-pass filter, resample to 200 Hz, and apply Euclidean Alignment (He and
Wu, 2019), proven to be effective on this task (El Ouahidi et al., 2024),
resulting in 5184 4-second samples. (Khalighi et al., 2016) We use the sleep
staging task on the ISRUC dataset (Subgroup 1), which contains PSG recordings
from 100 subjects. Only EEG signals are used (6 channels, sampled at 200 Hz),
segmented into 89,240 30-second epochs, each labeled with one of five sleep
stages following AASM standards. Subjects 1-80 are used for training, 81-90 for
validation, and 91-100 for testing. As in prior work, the task is framed as a
sequence-to-sequence classification problem, using sequences of 20 consecutive
epochs to model stage transitions. ISRUC is freely accessible online.

### C.7 Event Type Classification

TUEV (Obeid and Picone, 2016) is an EEG dataset with six annotated classes:
spike and sharp wave, generalized periodic epileptiform discharges, periodic
lateralized epileptiform discharges, eye movement, artifact, and background. The
recordings use 23 channels at a 256 Hz sampling rate. For consistency with
CBraMod, BIOT, and LaBraM, we used BIOT's processing scripts which preprocess
the dataset using 16 common bipolar montage channels in the 10-20 system, apply
a 0.3-75 Hz band-pass filter, remove power line noise with a 60 Hz notch filter,
and resample to 200 Hz. The dataset is split into 112,491 5-second samples. We
follow the original training-test split and further divide the training set into
80% training and 20% validation, matching BIOT setting. To provide our model
with the electrode positions, we used the average position of each bipolar
montage. TUEV is part of the TUH dataset, which is freely available with
registration required.

### C.8 Abnormal Detection

TUAB (Obeid and Picone, 2016) is used for abnormal EEG detection, where
recordings are labeled as normal or abnormal. It shares the same 23-channel, 256
Hz format as TUEV. The dataset is split into 409,455 10-second samples for
binary classification. We follow the provided training-test split and apply an
80%-20% training-validation split, consistent with BIOT. We resampled at 200 Hz,
band-pass at 0.5-99.5 Hz, and directly used all channels and their positions.
TUAB is part of the TUH dataset, which is freely available with registration
required.

### D Ablation on the SSL Method

The final pretraining hyperparameters were selected based on a series of
ablation studies, the results of which are presented in this section.

Table 17 reports the impact of the secondary pretraining loss on eight
downstream tasks using REVE-Small, evaluated under frozen-backbone, linear
probing (LP), and full fine-tuning (FT) settings. Results obtained with both
losses are compared to those using only the primary loss. The secondary loss
consistently improves performance across nearly all datasets, enhancing results
in both LP and FT settings, while its removal leads to a substantial drop,
underscoring its importance for the model to produce strong embeddings.

The results in Table 18 show that a block masking ratio of 55% yields the best
overall performance, providing stable results across both fine-tuned and frozen
settings and eight datasets (Mumtaz, TUAB, ISRUC, HMC, BCIC2020-3, TUEV,
PhysioNetMI, and Faced). In contrast, random masking favors smaller ratios
(25%), but its unstructured nature leads to highly redundant inputs, making the
reconstruction task artificially easier. These findings align with ablation
results reported in Cbramod, Labram, and BIOT. Table 19 presents an ablation
study on two downstream tasks to assess the contribution of each component in
our SSL pipeline. All components appear to contribute positively to performance.
The "Learnable PE" line is not a true ablation, but rather a variant using
learnable positional embeddings, where a separate embedding is learned for each
electrode and time index observed during pretraining.

Although this approach performs well, it is limited to the spatial and temporal
configurations seen during training (approximately 400 unique electrode names,
over 10-second windows) and does not generalize to longer sequences or unseen
electrode layouts, unlike REVE's 4D positional encoding.

Table 20 presents an ablation study on the choice of activation and
normalization functions, an important design factor in transformer-based
foundation models. We compare GEGLU + RMSNorm, GELU + RMSNorm, and GEGLU +
LayerNorm configurations during pretraining, and report downstream performance
after fine-tuning on three datasets using the REVE-Small model.

### E Additional results

This section presents supplementary experiments that further support the main
results, focusing on few-shot performance and evaluation under reduced-electrode
configurations. Table 21 reports REVE-Base's performance under increasingly
sparse input configurations. On the Physionet MI L-R task, accuracy degrades
gracefully from 0.824 with 64 channels to 0.660 with a single channel,
demonstrating robustness to reduced spatial coverage. In contrast, the imagined
speech task is more sensitive to channel sparsity, with performance dropping
from 0.565 to 0.258 with four channels and 0.209 with one, close to random
chance. These results confirm that while REVE generalizes well under limited
input, tasks requiring broad spatial information remain more challenging.

### E.1 Sparse setups

### E.2 Few-shot experiments

We conducted few-shot (FS) experiments to simulate realistic BCI usage
scenarios. Tasks were constructed from the BCI IV-2a dataset using two motor
imagery classes (Left-Right). For each subject, multiple inductive FS runs were
performed. In each run, N labeled samples per class ("shots") were randomly
selected within a session for training, while the remaining samples from both
sessions were used for evaluation.

Classification was done using a Nearest Class Mean (NCM) classifier. Each
configuration was repeated 20 times per subject, and we report the average
balanced accuracy across subjects and runs. We evaluated two configurations of
REVE-Base:

• REVE-Base (PT): directly after self-supervised pretraining, with no further
supervised adaptation.

• REVE-Base (XFT): after cross-dataset fine-tuning on multiple labeled
Left-Right MI datasets ((Schirrmeister et al., 2017), (Cho et al., 2017),
(Goldberger et al., 2000), (Lee et al., 2019), (Yi et al., 2014)). REVE's 4D
positional encoding enables joint training across diverse electrode
configurations without requiring channel alignment or selection. Table 22 shows
that REVE-Base achieves competitive accuracy even without supervised adaptation,
demonstrating that its pretrained embeddings can be effectively leveraged for
downstream BCI tasks. After cross-dataset fine-tuning, performance improves
consistently across all shot counts, with gains reaching +10% at 20 shots. This
indicates that REVE transfers well across subjects and datasets, while
benefiting from minimal supervised adaptation. Such generalization is uncommon
among BCI embedding models, which typically require task or subject-specific
retraining.

### F Experiment details F.1 Compute resources

We include details about the compute nodes that were used for pretraining.

• Compute Type: GPU-accelerated nodes This configuration yields an estimated 260
A100 GPU hours for a single pretraining run. The formula can be directly adapted
for other model sizes or hardware configurations.

### F.2 Use of Existing Assets

We used Python (Python Software Foundation License), and some associated
libraries for the implementation:

• While the authors might fear that complete honesty about limitations might be
used by reviewers as grounds for rejection, a worse outcome might be that
reviewers discover limitations that aren't acknowledged in the paper. The
authors should use their best judgment and recognize that individual actions in
favor of transparency play an important role in developing norms that preserve
the integrity of the community. Reviewers will be specifically instructed to not
penalize honesty concerning limitations.

### Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of
assumptions and a complete (and correct) proof? Answer: [NA] Justification: The
paper does not include theoretical results, as it is focused on applications of
a foundation model for EEG and does not delve into theoretical proofs or
assumptions.

Guidelines:

• The answer NA means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and
crossreferenced.

• All assumptions should be clearly stated or referenced in the statement of any
theorems.

• The proofs can either appear in the main paper or the supplemental material,
but if they appear in the supplemental material, the authors are encouraged to
provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be
complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

### Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce
the main experimental results of the paper to the extent that it affects the
main claims and/or conclusions of the paper (regardless of whether the code and
data are provided or not)? Answer: [Yes] Justification: The paper provides a
comprehensive description of the model architecture, the training data sources,
and the routines for both pretraining and fine-tuning. The hyperparameters of
the model are reported.

Guidelines:

• The answer NA means that the paper does not include experiments.

• If the paper includes experiments, a No answer to this question will not be
perceived well by the reviewers: Making the paper reproducible is important,
regardless of whether the code and data are provided or not.

• If the contribution is a dataset and/or model, the authors should describe the
steps taken to make their results reproducible or verifiable.

• Depending on the contribution, reproducibility can be accomplished in various
ways.

For example, if the contribution is a novel architecture, describing the
architecture fully might suffice, or if the contribution is a specific model and
empirical evaluation, it may be necessary to either make it possible for others
to replicate the model with the same dataset, or provide access to the model. In
general. releasing code and data is often one good way to accomplish this, but
reproducibility can also be provided via detailed instructions for how to
replicate the results, access to a hosted model (e.g., in the case of a large
language model), releasing of a model checkpoint, or other means that are
appropriate to the research performed.

• While NeurIPS does not require releasing code, the conference does require all
submissions to provide some reasonable avenue for reproducibility, which may
depend on the nature of the contribution. For example (a) If the contribution is
primarily a new algorithm, the paper should make it clear how to reproduce that
algorithm. (b) If the contribution is primarily a new model architecture, the
paper should describe the architecture clearly and fully.

> 1 Figure 1 : Figure 1: Overview of the REVE pretraining framework. The model
> processes multi-channel EEG data through a linear Patch Embedding where
> signals are divided into overlapping temporal patches for each channel and
> embedded with a linear layer. 4D Spatio-Temporal Position Encoding combines
> spatial coordinates of electrodes with temporal patch indices, augmented with
> noise for robust generalization. A Block Masking Strategy masks contiguous
> regions across spatial and temporal dimensions to simulate realistic
> disruptions. The transformer encoder processes unmasked embeddings. Updated
> embeddings are joined with learnable placeholders for the masked tokens, from
> which raw EEG is reconstructed using the decoder. The Primary Task predicts
> raw EEG signals directly, while the Secondary Task trains a single global
> token via attention pooling to summarize the input. Both tasks minimize an L 1
> reconstruction loss.

> • GPU Model: NVIDIA A100 • CPU Model: Intel Cascade Lake SP 6248 • CPU Cores
> per Node: 40 cores • Total Memory per Node: 192 GB • Storage: Access to a
> shared full-flash parallel file system based on IBM Spectrum Scale • Job
> Scheduler: Slurm We also estimate the number of floating-point operations
> (FLOPs) required to train the REVE-Base model, following the formulation from
> Chowdhery et al. (2023): τ = D • (6N + 12LHQT ) P • η where τ denotes the
> training time (in seconds), D = 60k × 3600 × 1.1 × 68 × 17 is the total number
> of tokens seen during pretraining (corresponding to 60k hours of EEG, an
> overlap coefficient of 1.1, 68 average channels, and 17 epochs), N = 72M is
> the number of model parameters, L = 23 the number of encoder-decoder layers, H
> = 8 the number of attention heads, Q = 64 the head dimension, and T = 68 × 11
> the average number of tokens per sequence (channels × patches).The peak
> throughput is P = 312 TFLOPs at half precision, achievable on A100 GPUs, and
> the model FLOPs utilization is set to η = 0.5 (50%).

> 1 Table 1 : Overview of downstream tasks and datasets.

> 2 Table 2 : Balanced accuracy (± std) of different methods across 9 EEG
> classification task

> 3 Table 3 : Impact of pretraining (PT) and weight freezing on REVE and
> baselines for PhysioNet-MI

> 4 Table 4 : Linear probing results on downstream tasks for REVE and CBraMod
> models with (Pool) and without pooling across multiple EEG downstream tasks.
> Best results are highlighted in bold. To ensure a fair comparison, we
> reproduced CBraMod(Wang et al., 2024b) using their official code and
> pretrained checkpoint, carefully following their classification pipeline
> (notably, no pooling) and matched architectural details to avoid any bias.

> 5 Table 5 : Exhaustive list of all hyperparameter valuesWe

> 6 Table 6 : Summary of encoder configurations for different sizes

> 7 Table 7 : Detailed overview of the pretraining datasets.

> 8 Table 8 : The results of different methods on emotion recognition (FACED,
> 9-class).

> 11 Table 11 : The results of different methods on imagined speech
> classification (BCIC2020-3, 5-class).

> 12 Table 12 : The results of different methods on Motor Imagery
> classification.

> 13 Table 13 : The results of different methods on sleep staging (ISRUC,
> 5-class). * In the baseline code, a chin electrode might have been used
> instead of an EEG one; REVE results are reported without it. Estevez and
> Rijsman, 2021) . The Haaglanden Medisch Centrum (HMC) Sleep Staging Database
> is a sleep stage detection dataset, consisting of 151 full-night
> polysomnographic (PSG) recordings collected from patients referred for sleep
> studies. The data includes EEG, EOG, EMG, and ECG channels, with a sampling
> rate of 256 Hz, and annotations for five sleep stages (Wake, N1, N2, N3, REM)
> manually scored by trained sleep technicians. HMC is under the Creative
> Commons Attribution 4.0 International Public License.

> 14 Table 14 : The results of different methods on sleep staging (HMC,
> 5-class).

> 15 Table 15 : The results of different methods on event type
> classification(TUEV,.

> 16 Table 16 : The results of different methods on abnormal detection (TUAB,
> 2-class).

> 17 Table 17 : Effect of 2nd loss during pretraining and finetuning. The
> reported metric is balanced accuracy. Best results per dataset are in bold.

> 18 Table 18 : Performance comparison across different masking ratios (0.25,
> 0.55, 0.75) between block masking strategy and random masking, evaluated for
> full fine-tuning versus frozen embeddings. We display the average balanced
> accuracy on the small model over eight downstream tasks.

> 19 Table 19 : Ablation study on PhysioNetMI and Mental Arithmetic datasets.
> The reported metric is balanced accuracy, with the average computed across
> both tasks, with the Base model.Note that the learnable positional encoding
> matches the baseline, but does not allow for the extension to larger time
> windows or unseen spatial configurations.

> 20 Table 20 : Ablation study on activation functions and normalization layers
> (GEGLU vs. GELU, RMSNorm vs. LayerNorm). We report downstream balanced
> accuracy after pretraining the REVE-Small model with each
> configuration.RMSNorm combination achieves the best average performance
> (0.596), outperforming the others on BCIC-IV-2a and TUEV. GELU + RMSNorm
> performs similarly but only leads on PhysioNetMI. In contrast, GEGLU +
> LayerNorm consistently underperforms, highlighting the effectiveness of
> RMSNorm over LayerNorm and the benefits of gated activations like GEGLU in
> this context.

> 21 Table 21 : Performance of REVE-Base under sparse input configurations.
> Balanced accuracy is reported for PhysionetMI (Left-Right) and imagined speech
> tasks as the number of EEG channels is progressively reduced.

> 22 Table 22 : Few-shot performance of REVE-Base on BCI IV-2a dataset

## References

- Bernd Accou, Lies Bollens, Marlies Gillis, Wendy Verheijen, Hugo Van Hamme,
  Tom Francart. SparrKULee: A Speech-Evoked Auditory Response Repository of the
  KU Leuven, Containing EEG of 85 Participants. BioRxiv. 2023
- 2023
- Proactive Selective Attention Across Competition Contexts. 2024
- Jasmine Lindsay M Alexander, Lei Escalera, Charissa Ai, Karina Andreotti,
  Alexander Febre, Natan Mangone, Nicolas Vega-Potler, Alexis Langer, Meagan
  Alexander, Kovacs. An Open Resource for Transdiagnostic Research in Pediatric
  Mental Health and Learning Disorders. Scientific Data. 2017
- MIM-Refiner: A Contrastive Learning Boost from Intermediate Pre-Trained
  Representations. 2024
- Diego Alvarez-Estevez, Roselyne M Rijsman. Inter-Database Validation of a Deep
  Learning Approach for Automatic Sleep Scoring. PLOS One. 2021
- International Cardiac Arrest Research Consortium Database. 2023
- Carlos Valle Araya, Carolina Mendez-Orellana, Maria Rodriguez-Fernandez. Large
  Spanish EEG. 2023
- Pietro Aricò, Francesca Aloise, Serenella Schettini, D Salinari, Febo Mattia,
  Cincotti. Influence of P300 Latency Jitter on Event Related Potential-Based
  Brain-Computer Interface Performance. Journal of Neural Engineering. 2014
- Mother of All BCI Benchmarks. 2023
- 2023
- A Repeated Awakening Study Exploring the Capacity of Complexity Measures to
  Capture Dreaming During Propofol Sedation. 2024
- Commande Robuste d'un Effecteur par une Interface Cerveau Machine EEG
  Asynchrone. 2012
- Electroencephalographic Responses to the Number of Objects in Partially
  Occluded and Uncovered Scenes. 2024
- Invariant Encoding of Phonemes in Neural Responses to Continuous Speech
- Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr
  Bojanowski, Armand Joulin. Emerging Properties in Self-Supervised Vision
  Transformers. Proceedings of the IEEE/CVF International Conference on Computer
  Vision. 2021
- Luis Alberto Barradas Chacón and Selina C. Wriessnegger. 2022
- Jingjing Chen, Xiaobin Wang, Chen Huang, Xin Hu, Xinke Shen, Dan Zhang. A
  Large Finer-Grained Affective Computing EEG Dataset. Scientific Data. 2023
- Hanlin Hsiang-Yun Sherry Chien, Christopher Goh, Joseph Yitan Michael Sandino,
  Cheng, Maeeg. Masked Auto-Encoder for EEG Representation Learning. NeurIPS
  2022 Workshop on Learning from Time Series for Health. 2022
- Hohyun Cho, Minkyu Ahn, Sangtae Ahn, Moonyoung Kwon, Sung Chan, Jun. EEG
  Datasets for Motor Imagery Brain-Computer Interface. Gigascience. 2017
- Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav
  Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian
  Gehrmann. PaLM: Scaling Language Modeling with Pathways. Journal of Machine
  Learning Research. 2023
- Dataset of Electrophysiological Signals (EEG, ECG, EMG) During Music Therapy
  with Adult Burn Patients in the Intensive Care Unit
- Wenhui Cui, Woojae Jeong, Philipp Thölke, Takfarinas Medani, Karim Jerbi,
  Anand A Joshi, Richard M Leahy. Neuro-GPT: Towards a Foundation Model for EEG.
  2024 IEEE International Symposium on Biomedical Imaging (ISBI). 2024
- An EEG Dataset Recorded During Affective Music Listening. 2020
- Tri Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work
  Partitioning. International Conference on Learning Representations (ICLR).
  2024
- Boris Dayma Suraj Patil Pedro Cuenca Khalid Saifullah Tanishq Abraham Phúc Lê
  Khac Luke Melas Ritobrata Ghosh •e Dall Mini
- Alexandre Défossez, Charlotte Caucheteux, Jérémy Rapin, Ori Kabeli, Jean-Rémi
  King. Decoding Speech Perception from Non-Invasive Brain Recordings. Nature
  Machine Intelligence. 2023
- Meditation Vs Thinking Task
- EEG Meditation Study. 2024
- Go-Nogo Categorization and Detection Task. 2020
- Paolo Detti. Siena Scalp EEG Database. Physionet. 2020
- Paolo Detti, Giampaolo Vatti, Garazi Zabalo, Manrique De, Lara. EEG
  Synchronization Analysis for Seizure Prediction: A Study on Data of
  Noninvasive Recordings. Processes. 2020
- Pauline Dreyer, Aline Roc, Léa Pillette, Sébastien Rimbert, Fabien Lotte. A
  Large EEG Database with Users' Profile Information for Motor Imagery Brain.
  Computer Interface Research. Scientific Data. 2023
- The Llama 3 Herd of Models. 2024
- Yassine El Ouahidi, Vincent Gripon, Bastien Pasdeloup, Ghaith Bouallegue,
  Nicolas Farrugia, Giulia Lioi. A Strong and Simple Deep Learning Baseline for
  BCI Motor Imagery Decoding. IEEE Transactions on Neural Systems and
  Rehabilitation Engineering. 2024
- Neural Representation of Consciously Seen and Unseen Information. 2024
- Katie E Everett, Lechao Xiao, Mitchell Wortsman, Alexander A Alemi, Roman
  Novak, Peter J Liu, Izzeddin Gur, Jascha Sohl-Dickstein, Leslie Pack
  Kaelbling, Jaehoon Lee, Jeffrey Pennington. Scaling Exponents Across
  Parameterizations and Optimizers. Proceedings of the 41St International
  Conference on Machine Learning. 2024
- Josef Faller, Carmen Vidaurre, Teodoro Solis-Escalante, Christa Neuper,
  Reinhold Scherer. Autocalibration and Recurrent Adaptation: Towards a Plug and
  Play Online ERD-BCI. IEEE Transactions on Neural Systems and Rehabilitation
  Engineering. 2012
- Lukas Gehrke, Sezen Akman, Albert Chen, Pedro Lopes, Klaus Gramann. Cramming:
  Training a Language Model on a Single GPU in One Day. International Conference
  on Machine Learning. 2023
- Alessandro T Gifford, Kshitij Dwivedi, Gemma Roig, Radoslaw M Cichy. A Large
  and Rich EEG Dataset for Modeling Human Visual Object Recognition. NeuroImage.
  2022
- Ary L Goldberger, A N Luis, Leon Amaral, Jeffrey M Glass, Plamen Hausdorff,
  Roger G Ch Ivanov, Joseph E Mark, George B Mietus, Chung-Kang Moody, H Eugene
  Peng, Stanley. Physiobank, Physiotoolkit, and Physionet: Components of a New
  Research Resource for Complex Physiologic Signals. Circulation. 2000
- Human Electroencephalography Recordings from 50 Subjects for 22,248 Images
  from 1,854 Object Concepts. 2022
- EEG-attention-rsvpexp1
- EEG-attention-rsvpexp2. 2023
- Features-EEG. 2024
- 2024
- Christoph Guger, Shahab Daban, Eric Sellers, Clemens Holzner, Gunther Krausz,
  Roberta Carabalona, Furio Gramatica, Guenter Edlinger. How Many People Are
  Able To Control a P300-Based Brain-Computer Interface (BCI)?. Neuroscience
  Letters. 2009
- Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations.
  2024
- Cameron D Hassall Yan Yan Laurence T Hunt 2022 Drum Trainer
- Steer the Ship. 2022
- Cameron D Hassall, Laurence T Hunt, Clay B Holroyd. Christoffer
  Hatlestad-Hall, Trine Waage Rygvold, and Stein Andersson. SRM Resting-State
  EEG. 2022
- Marleen Haupt, Monika Graumann, Santani Teng, Carina Kaltenbach, Radoslaw M
  Cichy. Braille Letters -EEG. 2024
- He He, Dongrui Wu. Transfer Learning for Brain-Computer Interfaces: A
  Euclidean Space Data Alignment Approach. IEEE Transactions on Biomedical
  Engineering. 2019
- Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick.
  Masked Autoencoders Are Scalable Vision Learners. Proceedings of the IEEE/CVF
  Conference on Computer Vision and Pattern Recognition. 2022
- Search Superiority Recollection Familiarity. 2024
- Gaussian Error Linear Units (GELUs). 2016
- Training Compute-Optimal Large Language Models. 2022
- Ulrich Hoffmann, Jean-Marc Vesin, Touradj Ebrahimi, Karin Diserens. An
  Efficient P300-Based Brain-Computer Interface for Disabled Subjects. Journal
  of Neuroscience Methods. 2008
- J Edward, Yelong Hu, Phillip Shen, Zeyuan Wallis, Yuanzhi Allen-Zhu, Shean Li,
  Lu Wang, Weizhu Wang, Chen. LoRA: Low-Rank Adaptation of Large Language
  Models. International Conference on Learning Representations. 2022
- Shengding Hu, Yuge Tu, Xu Han, Ganqu Cui, Chaoqun He, Weilin Zhao, Xiang Long,
  Zhi Zheng, Yewei Fang, Yuxiang Huang, Xinrong Zhang, Zhen Leng Thai, Chongyi
  Wang, Yuan Yao, Chenyang Zhao, Jie Zhou, Jie Cai, Zhongwu Zhai, Ning Ding,
  Chao Jia, Guoyang Zeng, Zhiyuan Liu, Maosong Sun, Minicpm. Unveiling the
  Potential of Small Language Models with Scalable Training Strategies. First
  Conference on Language Modeling. 2024
- Ji-Hoon Jeong, Jeong-Hyun Cho, Young-Eun Lee, Seo-Hyun Lee, Gi-Hwan Shin,
  Young-Seok Kweon, José Del R Millán, Klaus-Robert Müller, Seong-Whan Lee.
  International Brain-Computer Interface Competition: A Review. Frontiers in
  Human Neuroscience. 2020
- 2023
- Weibang Jiang, Liming Zhao, Bao Liang, Lu. Large Brain Model for Learning
  Generic Representations with Tremendous EEG Data in BCI. The Twelfth
  International Conference on Learning Representations. 2024
- Jin Jing, Wendong Ge, Shenda Hong, Marta Bento Fernandes, Zhen Lin, Chaoqi
  Yang, Sungtae An, Aaron F Struck, Aline Herlopian, Ioannis Karakis.
  Development of Expert-Level Classification of Seizures and Rhythmic and
  Periodic Patterns During EEG Interpretation. Neurology. 2023
- J Michael, Joseph H Kahana, Lynn J Rudoler, Karl Lohnas, Ada Healey, Adam Aka,
  Elizabeth Broitman, Patrick Crutchley, Kylie H Crutchley, Brandon S Alm,
  Nicole E Katerman, Joel R Miller, Yuxuan Kuhn, Nicole M Li, Jonathan Long,
  Madison D Miller, Jesse K Paron, Isaac Pazdera, Christoph T Pedisich,
  Weidemann. Penn Electrophysiology of Encoding and Retrieval Study (Peers)
- Why Warmup the Learning Rate? Underlying Mechanisms and Improvements. 2024
- Using Riemannian Geometry for SSVEP-Based Brain Computer Interface. 2015
- Scaling Laws for Neural Language Models. 2020
- OTKA PLB-HYP Study1. 2024
- Sirvan Khalighi, Teresa Sousa, José Moutinho Santos, Urbano Nunes.
  Isruc-Sleep: A Comprehensive Public Dataset for Sleep Researchers. Computer
  Methods and Programs in Biomedicine. 2016
- Hassan Aqeel Khan, Rahat Ul Ain, Awais Mehmood Kamboh, Hammad Tanveer Butt,
  Saima Shafait, Wasim Alamgir, Didier Stricker, Faisal Shafait. The NMT Scalp
  EEG Dataset: An Open-Source Annotated Dataset of Healthy and Pathological EEG
  Recordings for Predictive Modeling. Frontiers in Neuroscience. 2022
- Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura
  Gustafson, Tete Xiao, Spencer Whitehead, Alexander C Berg, Wan-Yen Lo. Segment
  Anything. Proceedings of the IEEE/CVF International Conference on Computer
  Vision. 2023
- Louis Korczowski, Martine Cederhout, Anton Andreev, Grégoire Cattan, Pedro
  Luiz, Coelho Rodrigues, Violette Gautheret, Marco Congedo. Brain Invaders
  Calibration-Less P300-Based BCI With Modulation of Flash Duration Dataset
  (Bi2015A). GIPSA-lab. 2019
- Brain Invaders Calibration-Less P300-Based BCI Using Dry EEG Electrodes
  Dataset (Bi2014A). 2019
- 2014
- Ananya Kumar, Aditi Raghunathan, Robbie Matthew Jones, Tengyu Ma, Percy Liang.
  Fine-Tuning Can Distort Pretrained Features and Underperform
  Out-Of-Distribution. International Conference on Learning Representations.
  2022
- Amelia J Vernon J Lawhern, Nicholas R Solon, Waytowich, Stephen M Gordon, P
  Chou, Brent J Hung, Lance. EEGnet: A Compact Convolutional Neural Network for
  EEG-Based Brain-Computer Interfaces. Journal of Neural Engineering. 2018
- Min-Ho Lee, O-Yeon Kwon, Yong-Jeong Kim, Hong-Kyung Kim, Young-Eun Lee, John
  Williamson, Siamac Fazli, Seong-Whan Lee. EEG Dataset and OpenBMI Toolbox for
  Three BCI Paradigms: An Investigation Into BCI Illiteracy. 2019
- Robert Leeb, Felix Lee, Claudia Keinrath, Reinhold Scherer, Horst Bischof,
  Gert Pfurtscheller. Brain-Computer Communication: Motivation, Aim, and Impact
  of Exploring a Virtual Apartment. IEEE Transactions on Neural Systems and
  Rehabilitation Engineering. 2007
- Layer Normalization. ArXiv e-Prints. 2016
- Hongli Li, Man Ding, Ronghua Zhang, Chunbo Xiu. Motor Imagery EEG
  Classification Algorithm Based on CNN-LSTM Feature Fusion Network. Biomedical
  Signal Processing and Control. 2022
- Weilong Li, Jiaxin Zhao. PerceiveImagine. 2024
- Haijie Liu, Penghu Wei, Haochong Wang, Xiaodong Lv, Wei Duan, Meijie Li, Yan
  Zhao, Qingmei Wang, Xinyuan Chen, Gaige Shi. An EEG Motor Imagery Dataset for.
  Brain Computer Interface in Acute Stroke Patients. Scientific Data. 2024
- Fabien Lotte, Laurent Bougrain, Andrzej Cichocki, Maureen Clerc, Marco
  Congedo. Alain Rakotomamonjy, and Florian Yger. A Review of Classification
  Algorithms for EEG-Based Brain-Computer Interfaces: A 10 Year Update. Journal
  of Neural Engineering. 2018
- Visual Attribute-Specific Contextual Trajectory Paradigm. 2023
- FakeFaceEmo Data. 2023
- Sadhika Malladi, Kaifeng Lyu, Abhishek Panigrahi, Sanjeev Arora. On the SDEs
  and Scaling Rules for Adaptive Gradient Algorithms. Advances in Neural
  Information Processing Systems. 2022
- The OpenNeuro Resource for Sharing of Neuroscience Data. 2021
- ArEEG: Arabic Inner Speech EEG Dataset. 2024
- The Time-Course of Feature-Based Attention Effects Dissociated from Temporal
  Expectation and Target-Related Processes. 2022
- Navid Mohammadi Foumani, Geoffrey Mackellar, Soheila Ghane, Saad Irtza, Nam
  Nguyen, Mahsa Salehi. EEG2Rep: Enhancing Self-Supervised EEG Representation
  Through Informative Masked Inputs. Proceedings of the 30th ACM SIGKDD
  Conference on Knowledge Discovery and Data Mining. 2024
- MDD Patients and Healthy Controls EEG Data (New). Figshare, Dataset. 2016
- Masaki Nakanishi, Yijun Wang, Yu-Te Wang, Tzyy-Ping Jung. A Comparison Study
  of Canonical Correlation Analysis Based Methods for Detecting Steady-State
  Visual Evoked Potentials. PLOS One. 2015
- Iyad Obeid, Joseph Picone. The Temple University Hospital EEG Data Corpus.
  Frontiers in Neuroscience. 2016
- Patrick Ofner, Andreas Schwarz, Joana Pereira, Gernot R Müller-Putz. Upper
  Limb Movements Can Be Decoded From the Time-Domain of Low-Frequency EEG. PLOS
  One. 2017
- Imagined Emotion Study. 2022
- Robert Oostenveld, Peter Praamstra. The Five Percent Electrode System for
  High-Resolution EEG and ERP Measurements. Clinical Neurophysiology. 2001
- PES -Pandemic Emergency Scenario. 2023
- Wei Yan Peh, Yuanyuan Yao, Justin Dauwels. Transformer Convolutional Neural
  Networks for Automated Artifact Detection in Scalp EEG. 2022 44th Annual
  International Conference of the IEEE Engineering in Medicine & Biology Society
  (EMBC). 2022
- Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh,
  Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark.
  Learning Transferable Visual Models from Natural Language Supervision.
  International Conference on Machine Learning. 2021
- Shanker Ram, Sambhu Ganesan, Yajat Nagaraj Kiran. Harmful Brain Activity
  Classification of Spectrograms with Transfer Deep Learning. 2024 IEEE 7th
  International Conference on Multimedia Information Processing and Retrieval
  (MIPR). 2024
- EEG, ECG and Pupil Data from Young and Older Adults: Rest and Auditory Cued
  Reaction Time Tasks
- Angela Riccio, Luca Simione, Francesca Schettini, Alessia Pizzimenti, Maurizio
  Inghilleri, Marta Olivetti Belardinelli, Donatella Mattia, Febo Cincotti.
  Attention and P300-Based BCI Performance in People with Amyotrophic Lateral
  Sclerosis. Frontiers in Human Neuroscience. 2013
- UC San Diego Resting State EEG Data from Patients with Parkinson's Disease.
  2020
- Spatial Memory and Non-Invasive Closed-Loop Stimulus Timing
- Reinhold Scherer, Josef Faller, Elisabeth Vc Friedrich, Eloy Opisso, Ursula
  Costa, Andrea Kübler, Gernot R Müller-Putz. Individually Adapted Imagery
  Improves Brain-Computer Interface Performance in End-Users with Disability.
  PLOS One. 2015
- Robin Tibor Schirrmeister, Jost Tobias Springenberg, Lukas Dominique, Josef
  Fiederer, Martin Glasstetter, Katharina Eggensperger, Michael Tangermann,
  Frank Hutter, Wolfram Burgard, Tonio Ball. Deep Learning with Convolutional
  Neural Networks for EEG Decoding and Visualization. Human Brain Mapping. 2017
- Music and Speech Elicit Similar Subcortical Responses in Human Listeners. 2022
- Capacity for Movement Is a Major Organisational Principle in Object
  Representations: EEG Data from Experiment 2
- Capacity for Movement Is an Organisational Principle in Object
  Representations: EEG Data from Experiment 2
- GLU Variants Improve Transformer. 2020
- Noam Shazeer, Mitchell Stern. Adafactor: Adaptive Learning Rates with
  Sublinear Memory Cost. International Conference on Machine Learning. 2018
- Jaeyoung Shin, Benjamin Alexander Von Lühmann, Do-Won Blankertz, Jichai Kim,
  Han-Jeong Jeong, Klaus-Robert Hwang, Müller. Open Access Dataset for EEG+ Nirs
  Single-Trial Classification. IEEE Transactions on Neural Systems and
  Rehabilitation Engineering. 2016
- Healthy Brain Network (HBN) EEG -Release 4
- Yahya Seyed, Alexandre Shirazi, Maurício Franco, Nathalia B Scopel Hoffmann,
  Dung Esper, Arnaud Truong, Michael P Delorme, Scott Milham, Makeig. HBN-EEG:
  The Fair Implementation of the Healthy Brain Network (HBN)
  Electroencephalography Dataset. BioRxiv. 2024
- Healthy Brain Network (HBN) EEG -Release 5. 2025
- Megatron-LM: Training Multi-Billion Parameter Language Models Using Model
  Parallelism. 2019
- 2024
- Transformer-Based Spatial-Temporal Feature Learning for EEG Decoding. 2021
- Yonghao Song, Qingqing Zheng, Bingchuan Liu, Xiaorong Gao. EEG Conformer:
  Convolutional Transformer for EEG Decoding and Visualization. IEEE
  Transactions on Neural Systems and Rehabilitation Engineering. 2022
- Online Optimization of Stimulation Speed in an Auditory Brain-Computer
  Interface Under Time Constraints. 2021
- Graph Adapter of EEG Foundation Models for Parameter Efficient Fine Tuning.
  2024
- Klaus-Robert Michael Tangermann, Ad Müller, Niels Aertsen, Christoph
  Birbaumer, Clemens Braun, Robert Brunner, Carsten Leeb, Kai J Mehring, Miller,
  R Gernot, Müller-Putz. Review of the BCI Competition IV. Frontiers in
  Neuroscience. 2012
- Alphabetic Decision Task (Arial Light Font)
- Llama: Open and Efficient Foundation Language Models. 2023
- The Two Decades Brainclinics Research Archive for Insights in Neurophysiology
  (TDBRAIN) Database. Scientific Data. 2022
- Vaswani. Attention Is All You Need. Advances in Neural Information Processing
  Systems. 2017
- EEG-Neuroforecasting. 2022
- Illusion of Agency Over Electrically-Actuated Movements. 2023
- Guangyu Wang, Wenchao Liu, Yuhong He, Cong Xu, Lin Ma, Haifeng Li. EEGPT:
  Pretrained Transformer for Universal and Reliable Representation of EEG
  Signals. The Thirty-Eighth Annual Conference on Neural Information Processing
  Systems. 2024
- A Criss-Cross Brain Foundation Model for EEG Decoding. 2024
- A Test-Retest Resting and Cognitive State EEG Dataset. 2022
- Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory
  Efficient, and Long Context Finetuning and Inference. 2024
- Mitchell Wortsman, Gabriel Ilharco, Ya Samir, Rebecca Gadre, Raphael Roelofs,
  Ari S Gontijo-Lopes, Hongseok Morcos, Ali Namkoong, Yair Farhadi, Simon
  Carmon, Ludwig Kornblith, Schmidt. Model Soups: Averaging Weights of Multiple
  Fine-Tuned Models Improves Accuracy Without Increasing Inference Time.
  Proceedings of the 39th International Conference on Machine Learning. 2022
- Mitchell Wortsman, Tim Dettmers, Luke Zettlemoyer, Ari Morcos, Ali Farhadi,
  Ludwig Schmidt. Stable and Low-Precision Training for Large-Scale
  Vision-Language Models. Advances in Neural Information Processing Systems.
  2023
- A Resting-State EEG Dataset for Sleep Deprivation. 2024
- Zhenda Xie, Zheng Zhang, Yue Cao, Yutong Lin, Jianmin Bao, Zhuliang Yao, Qi
  Dai, Han Hu. SimMIM: A Simple Framework for Masked Image Modeling. Proceedings
  of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2022
- Zhengzhuo Xu, Ruikang Liu, Shuo Yang, Zenghao Chai, Chun Yuan. Learning
  Imbalanced Data with Vision Transformers. Proceedings of the IEEE/CVF
  Conference on Computer Vision and Pattern Recognition. 2023
- Self-Supervised EEG Representation Learning for Automatic Sleep Staging. 2021
- Chaoqi Yang, M Westover, Jimeng Sun. BIOT: Biosignal Transformer for
  Cross-Data Learning in the Wild. Advances in Neural Information Processing
  Systems. 2024
- Weibo Yi, Shuang Qiu, Kun Wang, Hongzhi Qi, Lixin Zhang, Peng Zhou, Feng He,
  Dong Ming. Evaluation of EEG Oscillatory Patterns and Cognitive Process During
  Simple and Compound Limb Motor Imagery. PLOS One. 2014
- BrainWave: A Brain Signal Foundation Model for Clinical Applications. 2024
- Brant-2: Foundation Model for Brain Signals. 2024
- Biao Zhang, Rico Sennrich. Root Mean Square Layer Normalization. Advances in
  Neural Information Processing Systems. 2019
- Hongyi Zhang, Moustapha Cisse, Yann N Dauphin, David Lopez-Paz, Mixup. Beyond
  Empirical Risk Minimization. International Conference on Learning
  Representations. 2018
- Bangyan Zhou, Xiaopei Wu, Zhao Lv, Lei Zhang, Xiaojin Guo. A Fully Automated
  Trial Selection Method for Optimization of Motor Imagery Based Brain-Computer
  Interface. PLOS One. 2016
- Sternberg Difficult. 2024
- Igor Zyma, Sergii Tukaev, Ivan Seleznov, Ken Kiyono, Anton Popov, Mariia
  Chernykh, Oleksii Shpenkov. Electroencephalograms During Mental Arithmetic
  Task Performance. Data. 2019
- Moabb (aristimunha. Nakanishi2015 (Nakanishi et al., 2015), BI2014a. 2007
- ds005505, ds005506, ds005507, ds005510, ds005511, ds005512, ds005514 (Shirazi
  et al., 2024b; Alexander et al., 2017) ds001787 (Delorme and Brandmeyer,
  2024), ds003690 (Ribeiro and. 2000
- Numpy NumPy license
- scikit-learn
- Hugging Face's Accelerate. 2000
