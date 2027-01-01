---
title: 'CBRAMOD: A CRISS-CROSS BRAIN FOUNDATION MODEL FOR EEG DECODING'
authors:
  'Jiquan Wang, Sha Zhao, Zhiling Luo, Yangxuan Zhou, Haiteng Jiang, Shijian Li,
  Tao Li, Gang Pan'
year: 2025
---

# CBRAMOD: A CRISS-CROSS BRAIN FOUNDATION MODEL FOR EEG DECODING

**Authors:** Jiquan Wang, Sha Zhao, Zhiling Luo, Yangxuan Zhou, Haiteng Jiang,
Shijian Li, Tao Li, Gang Pan

## Abstract

Electroencephalography (EEG) is a non-invasive technique to measure and record
brain electrical activity, widely used in various BCI and healthcare
applications. Early EEG decoding methods rely on supervised learning, limited by
specific tasks and datasets, hindering model performance and generalizability.
With the success of large language models, there is a growing body of studies
focusing on EEG foundation models. However, these studies still leave
challenges: Firstly, most of existing EEG foundation models employ full EEG
modeling strategy. It models the spatial and temporal dependencies between all
EEG patches together, but ignores that the spatial and temporal dependencies are
heterogeneous due to the unique structural characteristics of EEG signals.
Secondly, existing EEG foundation models have limited generalizability on a wide
range of downstream BCI tasks due to varying formats of EEG data, making it
challenging to adapt to. To address these challenges, we propose a novel
foundation model called CBraMod. Specifically, we devise a criss-cross
transformer as the backbone to thoroughly leverage the structural
characteristics of EEG signals, which can model spatial and temporal
dependencies separately through two parallel attention mechanisms. And we
utilize an asymmetric conditional positional encoding scheme which can encode
positional information of EEG patches and be easily adapted to the EEG with
diverse formats. CBraMod is pre-trained on a very large corpus of EEG through
patch-based masked EEG reconstruction. We evaluate CBraMod on up to 10
downstream BCI tasks (12 public datasets). CBraMod achieves the state-of-the-art
performance across the wide range of tasks, proving its strong capability and
generalizability. The source code is publicly available at
[https: //github.com/wjq-learning/CBraMod](https://github.com/wjq-learning/CBraMod).

## Article

### INTRODUCTION

Brain-Computer Interface (BCI) refers to a system that allows direct
communication between the brain and external devices or computers (Schalk et
al., 2004;Wu et al., 2013;Zhang et al., 2019b). Electroencephalography (EEG) is
a technique used to measure and record electrical activity in the brain, where
electrodes are placed on the scalp to detect and amplify the brain's electrical
signals. EEG plays a crucial role in BCI as it provides a non-invasive and
real-time measure of brain activity that can be used to decode and interpret
user's intentions or commands. By analyzing the patterns and features in EEG
signals, algorithms and models have been developed to decode specific brain
states, including but not limited to emotion recognition (Dadebayev et al.,
2022;Gao et al., 2024), motor imagery classification (Altaheri et al., 2021;Dai
et al., 2020), seizure detection (Ahmad et al., 2022;Yıldız et al., 2022) and
sleep staging (Phan & Mikkelsen, 2022;Wang et al., 2024b;Zhou et al., 2024a).

Early studies on EEG decoding predominantly employed traditional machine
learning methods (Lotte et al., 2007). With the rapid advancement of deep
learning (LeCun et al., 2015), various deep neural networks have been developed
to decode EEG signals (Craik et al., 2019) and perform downstream BCI tasks (Pan
et al., 2018;Sekkal et al., 2022). These deep learning-based EEG models include
Convolution Neural Network (CNN) (Lawhern et al., 2018;Ding et al., 2022), Long
Short-Term Memory (LSTM) (Wang et al., 2018;Phan et al., 2019), CNN-LSTM (Zhang
et al., 2019a;Wang et al., 2023a), Transformer (Song et al., 2021;Phan et al.,
2022), CNN-Transformer (Song et al., 2022;Peh et al., 2022), Graph Neural
Networks (GNN) (Jia et al., 2020;Ding et al., 2023) and etc. However, most of
deep learning models employ supervised learning methods tailored for specific
tasks or datasets, and lack generalization ability. There are still significant
challenges in improving the generalizability and performance due to many
factors, such as limited data amounts and substantial differences in EEG signal
formats. The EEG is usually collected for specific BCI tasks, and the amount is
relatively small, because collecting and labeling EEG is expensive and
time-consuming. Meanwhile, the EEG signal formats significantly differ across
different datasets, such as channel configurations and time lengths.

Impressed by self-supervised learning (SSL) (Liu et al., 2021c) on computer
vision (CV) and natural language processing (NLP), some studies (Kostas et al.,
2021;Chien et al., 2022;Yang et al., 2023;Foumani et al., 2024;Jiang et al.,
2024;Wang et al., 2024a) propose EEG foundation models which are pre-trained on
a vast amount of EEG data with self-supervised learning and fine-tuned on
downstream datasets for some clinical or BCI applications. Most of these methods
segment the original EEG signals into patches of EEG channels to ensure that the
neural network can deal with EEG signals with diverse channels and time length,
shown in Figure 1(a). Consistent with the approach of handling image patches
used in ViT (Dosovitskiy et al., 2020), they flatten the EEG patches and feed
them into transformers to model the dependencies among all EEG patches, called
full EEG modeling strategy shown in Figure 1(b). Meantime, they adopted absolute
positional encoding based on electrode numbering as a channel embedding to
encode positional information. However, existing methods ignore two
characteristics of EEG signals: Unique structural characteristics: EEG signals
have different structural characteristics compared to image. It contain
heterogeneous spatial and temporal dependencies, but images contain only spatial
dependencies. And the dependencies among EEG patches within the same channel or
time interval could be stronger than those among patches from different channels
and time intervals, but such a prior assumption may not be valid in image. The
full EEG modeling strategy models the dependencies among all EEG patches
together, ignoring the unique structural characteristics of EEG signals. Channel
variation: EEG channels are not solely defined by electrode position but are
also influenced by the referencing scheme used (e.g., earlobe, average, REST, or
bipolar references). Existing EEG foundation models, such as LaBraM (Jiang et
al., 2024), employ absolute positional encoding based on electrode numbering as
a channel embedding, but this method assumes a fixed relationship between EEG
channels and electrode positions. As a result, absolute positional encodings
tied directly to electrode numbering may limit the model's adaptability across
tasks and datasets that vary in spatial and reference properties.

To address these issues, we first propose a criss-cross EEG modeling strategy to
thoroughly leverage the structural characteristics of EEG signals, inspired by
some studies (Huang et al., 2019;Dong et al., 2022) which adopt similar
strategies on vision modeling. Based on this strategy, we then propose an EEG
foundation model, which can model spatial and temporal dependencies in parallel,
as shown in Figure 1(c). Meantime, we propose asymmetric conditional positional
encoding (ACPE) as a more flexible approach to positional encoding. ACPE employs
a convolutional network to dynamically learn spatial relationships among
patches, allowing the model to capture relative positional information from
various channel format. This dynamic position learning enhances the model's
adaptability, making it better suited for downstream tasks with varying spatial
configurations and reference contexts. Our detailed contributions are as
follows:

• We propose a novel EEG foundation model, called CBraMod, for EEG decoding on
various clinical and BCI application. CBraMod is pre-trained on Temple
University Hospital EEG Corpus (TUEG) for learning generic representations from
both time-domain and frequent-domain EEG signals through patch-based masked EEG
reconstruction. To the best of our knowledge, TUEG is the largest public EEG
corpus so far.

• For modeling effective spatial-temporal dependencies among EEG patches and
adapting to various downstream datasets, we firstly devise a criss-cross
transformer, based on criss-cross EEG modeling strategy, as the backbone of
CBraMod. It models spatial and temporal dependencies separately through two
parallel attention mechanisms, spatial and temporal attentions. Meanwhile, we
utilize an asymmetric conditional positional encoding (ACPE) scheme to encode
positional information. ACPE can dynamically generate positional encoding, which
can well be adapted to arbitrary EEG formats of different downstream datasets.

• We evaluate the performance of CBraMod on up to 10 downstream BCI tasks using
12 public datasets. The majority of downstream datasets are sourced from
institutions different from the pretraining dataset. The experimental results
demonstrate that CBraMod achieves state-of-the-art performance across all the
tasks, highlighting its successful generalizability. To the best of our
knowledge, this is the first study to comprehensively evaluate EEG foundation
models across such a broad range of downstream BCI tasks.

### METHOD

The pre-training framework of CBraMod is shown in Figure 2. Firstly, we segment
EEG samples into patches using a fixed time window and randomly mask some
patches with a mask token. Next, each EEG patch is fed into a patch encoding
network to obtain corresponding patch embedding. Spatial-temporal positional
embeddings are obtained through an asymmetric conditional positional encoding
(ACPE) scheme and added to the patch embeddings. Then, the patch embeddings are
fed into criss-cross transformer blocks with criss-cross attention mechanism to
learn EEG representations. Finally, a reconstruction head is utilized to
reconstruct the masked EEG patches from the learned representations. We will
provide a detailed description of CBraMod.

Patching & Masking We denote an EEG sample as S ∈ R C×T , where C is the number
of electrode channels and T is the number of timestamps. In order to ensure that
the neural network can deal with EEG signals with diverse channels and time
length, we segment the original EEG sample into patches of EEG channels through
a fixed-length time window. Specifically, we divide S with time window length t
to get a set of patches X ∈ R C×n×t , where n = ⌊ T t ⌋ is the number of patches
in each channel, or sequence length. Thus an EEG patch can be denoted as x ∈ R t
and we can get X = {x i,j |i ∈ [1, 2, ..., C], j ∈ [1, 2, ..., n]}. The total
number of patches in X is |X| = Cn. After EEG patching, we randomly generate a
mask M = {m i,j |i ∈ [1, 2, ..., C], j ∈ [1, 2, ..., n]} from a Bernoulli
distribution of r proportion, where m i,j ∈ {0, 1} denotes the mask indicator of
x i,j . Then we mask the EEG patches of X by replacing the EEG patch x i,j with
x M as follows:

$$
xi,j = x i,j , m i,j = 0 x M , m i,j = 1 (1)
$$

$$
X = {x i,j |i ∈ [1, 2, ..., C], j ∈ [1, 2, ..., n]} (2)
$$

where x M ∈ R t is the mask token and X ∈ R C×n×t is the set of all EEG patches
after masking.

Time-Frequency Patch Encoding In order to extract the local features from each
patch xi,j of X, we devise a patch encoder applied to each patch. Our patch
encoder consists of two branches, time-domain branch and frequency-domain
branch. The time-domain branch comprises multiple convolution blocks designed to
extract time-domain features within each patch. A convolution block consists of
an one-dimensional convolution layer, a group normalization layer, and a GELU
activation function. We feed each EEG patch xi,j into the time-domain branch to
obtain the time-domain embedding e t i,j ∈ R d , where d is the dimension of the
embedding. The frequency-domain branch comprises fast Fourier transform (FFT)
and a fully-connected layer to extract frequency-domain features from each
patch. Specifically, we leverage FFT to extract an energy vector for each patch
xi,j where every dimension indicates the energy of a specific frequency. Then we
feed the energy vector into a fully-connected layer to get frequency-domain
embedding e f i,j ∈ R d . Afterwards, we add each time-domain embedding and the
corresponding frequency-domain embedding as follows:

$$
e i,j = e t i,j + e f i,j (3)
$$

$$
E = {e i,j |i ∈ [1, 2, ..., C], j ∈ [1, 2, ..., n]} ( 4
$$

$$
)
$$

where e i,j ∈ R d represents the patch embedding, E ∈ R C×n×d is the set of
patch embeddings.

### Asymmetric Conditional Positional Encoding

Differing from existing EEG foundation models that primarily utilize an absolute
positional encoding (APE) scheme, we employ an asymmetric conditional positional
encoding (ACPE) scheme to encode spatial and temporal positional information of
EEG patches. This is a modification upon conditional positional encoding (CPE)
(Chu et al., 2021) that is applied to encode positional information of image
patches.

Compared to APE, ACPE can dynamically encode the temporal and spatial positional
information of each EEG patch, improving adaptation to diverse channel
configurations and time lengths. Compared to CPE, ACPE is designed in an
asymmetric fashion to encode short-range temporal positional information and
long-range spatial positional information. It is because EEG signals are
multi-channels sequential neural signals, requiring the model to encode
different-range positional information in spatial and temporal dimension.

Specifically, we devise a convolution layer as positional encoder to dynamically
generate ACPE from the spatial-temporal neighborhoods of an EEG patch, shown in
Figure 2. The convolution network is composed of a depthwise two-dimension
convolution layer with kernel (k s , k t ) and ( ks-1 2 , kt-1 2 ) zero
paddings, where k s is the kernel size of spatial (channel) dimension and k t is
the kernel size of temporal dimension. Differing from CPE, we utilize an
asymmetric convolution kernel (k s >k t ) to encode spatial-temporal positional
information. The longer side in spatial dimension is used to encode longer-range
spatial positional information, and the shorter in temporal dimension is used to
encode shorter-range temporal positional information. We feed patch embeddings E
into the positional encoder to generate the ACPE E p = {e p i,j |i ∈ [1, 2, ...,
C], j ∈ [1, 2, ..., n]}, where E p ∈ R C×n×d and e p i,j ∈ R d . Then we add
ACPE to patch embeddings: where E o ∈ R C×n×d is the set of EEG patch embeddings
with positional information.

$$
E o = E + E p = {e i,j + e p i,j |i ∈ [1, 2, ..., C], j ∈ [1, 2, ..., n]} ( 5
$$

$$
) Split Head ℎ 1 ℎ 𝐾𝐾 ℎ 1 ℎ𝐾𝐾 2 ℎ𝐾𝐾 2 +1 ℎ 𝐾𝐾 ℎ 1 ℎ 𝐾𝐾 Concat Add Feed Forward Add Criss-Cross Attention Layer Norm Layer Norm (
$$

### Criss-Cross Transformer

We propose criss-cross transformer to capture the heterogeneous spatial and
temporal dependencies among EEG patches, whose architecture is shown in
Figure 3.

Criss-Cross Transformer Block. As shown in Figure 3(a), a criss-cross
transformer block consists of layer normalization layer, criss-cross attention,
addition component, and feed forward layer. In order to ensure the stability and
efficiency of the transformer training process, we utilize the pre-norm
strategy. We incorporate layer normalization to the queries and keys prior to
the attention mechanism to prevent the occurrence of excessively large values in
attention logits. This approach helps to maintain more consistent gradients
across layers, resulting in better convergence during the training process
(Xiong et al., 2020;Dehghani et al., 2023). Here, we feed EEG patch embeddings E
o into layer normalization to get normalized patch embedding Ẽ ∈ R C×n×d . Then
we feed Ẽ into the criss-cross attention to capture spatial-temporal
dependencies among EEG patches.

### Criss-Cross Attention Mechanism.

The criss-cross attention is shown in Figure 3 (b). It consists of parallel
spatial attention (S-Attention) and temporal attention (T-Attention). The
S-Attention is used to capture spatial dependencies among EEG patches within the
same time interval and the T-Attention is used to capture temporal dependencies
among EEG patches within the same channel.

Based on the multi-head self-attention mechanism, the input embeddings Ẽ ∈ R
C×n×d will undergo an initial linear projection to K heads, and each head will
subsequently apply either S-Attention or T-Attention. For S-Attention, we can
partition Ẽ into n spatial stripes as Ẽ = [ Ẽ1 , Ẽ2 , ... Ẽn ], where Ẽ1 , ...,
Ẽn ∈ R C×d . We suppose the projected queries, keys and values of the k-th head
all have dimension d k , then the process of S-Attention for the k-th head is as
follows:

$$
F j k = Attention( Ẽj W Q k , Ẽj W K k , Ẽj W V k ) (6) S-Attention k ( Ẽ) = [F 1 k , F 2 k , ..., F n k ] (7)
$$

where j ∈ [1, 2, ..., n] represents the j-th spatial stripes, W Q k , W K k , W
V k ∈ R d×d k is the linear projection matrices of queries, keys and values for
the k-th head respectively, and d k = d/K. The process of T-Attention closely
resembles that of S-Attention. Then we concatenate the outputs of S-Attention
and T-Attention as follows:

$$
Criss-Cross-Attention( Ẽ) = Concat(head 1 , head 2 , ..., head K ) ( 8
$$

$$
)
$$

$$
head k = S-Attention k ( Ẽ), k ∈ [1, 2, ..., K/2] T-Attention k ( Ẽ), k ∈ [K/2 + 1, K/2 + 2, ..., K] (9)
$$

where head k represents the output of the k-th head.

There are M criss-cross transformer blocks in CBraMod. The output of criss-cross
transformer is denoted as E r = {e r i,j |i ∈ [1, 2, ..., C], j ∈ [1, 2, ...,
n]}, where e r i,j ∈ R d is an EEG patch representation, and E r ∈ R C×n×d is
the set of EEG patch representations.

### Masked EEG Reconstruction

In order to learn powerful generic representations from unlabeled EEG data, we
need to utilize the task of self-supervised representation learning to pre-train
CBraMod. Masked autoencoder (MAE) has been proved to be a simple and effective
self-supervised pretraining approach in the fields of natural language
understanding, computer vision, and time series forecasting (Devlin et al.,
2018;He et al., 2022;Nie et al., 2022). We utilize patch-based masked EEG
reconstruction to learn generic representation from EEG. Specifically, a
reconstruction head, composed of a fully-connected layer, is used to project
learned EEG representations E r into predicted EEG patches X = {x i,j |i ∈ [1,
2, ..., C], j ∈ [1, 2, ..., n]}, where xi,j ∈ R t is the predicted EEG patch
corresponding to one original EEG patch x i,j , and X ∈ R C×n×t is the set of
predicted EEG patches corresponding to the set of original EEG patches X.

Consistent with most of existing MAE studies (He et al., 2022;Xie et al., 2022),
we only reconstruct the masked EEG patches. Given the mentioned mask M = {m i,j
|i ∈ [1, 2, ..., C], j ∈ [1, 2, ..., n]}, we get the set of the masked predicted
EEG patches XM and the set of the masked original EEG patches X M as follows:

$$
XM = {x i,j |m i,j = 1, i ∈ [1, 2, ..., C], j ∈ [1, 2, ..., n]} ( 10
$$

$$
)
$$

$$
X M = {x i,j |m i,j = 1, i ∈ [1, 2, ..., C], j ∈ [1, 2, ..., n]} ( 11
$$

$$
)
$$

where m i,j ∈ {0, 1} denotes the mask indicator of x i,j .

Finally, we use the mean square error (MSE) as reconstruction loss function:

$$
L = ∥ XM -X M ∥ 2 (12)
$$

3 EXPERIMENTS

### PRE-TRAINING

Pre-training Dataset CBraMod is pre-trained on a very large public dataset,
Temple University Hospital EEG corpus (TUEG) (Obeid & Picone, 2016). The TUEG
dataset consists of a diverse archive of 69,652 clinical EEG recordings from
14,987 subjects across 26,846 sessions, with a total duration of 27,062 hours.
The archive has over 40 different channel configurations and varying duration of
recordings. Most of the recordings are sampled at 256 Hz. Unfortunately, the
TUEG dataset suffers from significant data contamination, including a
substantial amount of unmarked noise, artifacts, and faulty channels. Manual
removal of these interference factors presents considerable challenges. Thus we
utilize a range of automated techniques to preprocess the data.

Preprocessing Firstly, the recordings with a total duration of no more than 5
minutes are removed, then the first one minute and last one minute of each
recording are also discarded, so that we can remove low-quality data as much as
possible. Next, we select 19 common EEG channels (Fp1, Fp2, F7, F3, Fz, F4, F8,
T3, C3, Cz, C4, T4, T5, P3, Pz, P4, T6, O1, O2) that meet a subset of the 10-20
international electrode placement system standards to obtain clean and uniformly
formatted pre-training data. Then a band-pass filtered (0.3 Hz-75 Hz) is applied
to remove the low-frequency and high-frequency noise. A notch filter (60 Hz) is
used to remove the power line noise. All EEG signals are resampled to 200Hz and
segmented to 30-second non-overlapping EEG samples. However, the aforementioned
preprocessing still cannot completely solve the quality issues of EEG data.
Therefore, we adopt a simple and automated EEG bad sample removal scheme to
obtain clean pre-training EEG data. Specifically, we regard EEG samples as bad
samples in which any data point has an absolute amplitude exceeding 100 µV, and
remove them from the dataset. Finally, we normalize EEG by setting the unit to
100 µV to guarantee the value mainly between -1 to 1, consistent with LaBraM
(Jiang et al., 2024). To sum up, there are 1,109,545 EEG samples retained for
pre-training and longer than 9000 hours in total, significantly exceeding the
amount of EEG samples used for pretraining LaBraM (2,534.78hours) (Jiang et al.,
2024).

Pre-training Settings We implemented CBraMod based on the Python 3.11.7 and
PyTorch 2.1.2 + CUDA 12.1. We set the time duration of each EEG patch as 1
second (200 data points), and one 30-second EEG sample is segmented to 19 × 30 =
570 EEG patches. For the model configurations, the patch encoder consists of
3-layer 1D convolution with group normalization and GELU activation. The
positional encoder is an one-layer 2D depthwise CNN. The backbone of CBraMod is
a 12-layer criss-cross transformer with 200 hidden dimensions, 800 inner
dimensions (feed-forward), and 8-head criss-cross attention (4 heads for
S-Attention and 4 heads for V-Attention). 50% of mask ratio is used to randomly
mask the patches. The batch size was set to 128 and the number of epochs was set
to 40. The model is trained using the AdamW optimizer with default settings, the
learning rate is set to 5e-4 and the weight decay is set to 5e-2.
CosineAnnealingLR was used to dynamically adjust the learning rate during the
pre-training. CBraMod was pre-trained on one machine with Intel Xeon Gold 6226R
CPU and four NVIDIA RTX A5000 GPU for about 5 days. More details can be found in
Appendix B.

### EXPERIMENT SETUP OF DOWNSTREAM BCI TASKS

Downstream BCI Tasks and Datasets To comprehensively evaluate the performance of
our method, we select up to 10 downstream BCI tasks. All the downstream BCI
tasks with the corresponding datasets are presented in Table 1 and Appendix D.1.
For all the downstream datasets, we resampled the EEG signals into 200 Hz and
set the time duration of each EEG patch as 1 second (200 data points),
consistent with the pre-training data. More details of each dataset and its
preprocessing are introduced in Section 3.3 and Appendix E. Baselines We compare
CBraMod with both non-foundation-model and foundation-model baseline on all the
downstream BCI tasks, for comprehensive evaluation. We adopt the following
methods as non-foundation-model baselines: EEGNet (Lawhern et al., 2018),
EEGConformer (Song et al., 2022), SPaRCNet (Jing et al., 2023), ContraWR (Yang
et al., 2021), CNN-Transformer (Peh et al., 2022), FFCL (Li et al., 2022), and
ST-Transformer (Song et al., 2021). We re-implemented above baselines based on
the public code provided by BIOT (Yang et al., 2023) unless their experimental
results have already been reported in existing studies. Besides, we use BIOT
(Yang et al., 2023) and LaBraM (Jiang et al., 2024) as the foundation-model
baselines. We fine-tune BIOT and LaBraM based on their public code and
pre-trained weights, unless their experimental results have already been
reported in the original papers. Notably, LaBraM has three different
configurations, LaBraM-Base, LaBraM-Large and LaBraM-Huge, but only the
pre-trained weights of LaBraM-Base are opened publicly. We only fine-tune the
LaBraM-Base in our experiments.

Metrics We adopt Balanced Accuracy, AUC-PR and AUROC as evaluation metrics for
binary classification, where AUROC is set as the monitor score. For multi-class
classification, we use Balanced Accuracy, Cohen's Kappa and Weighted F1 for
evaluation, where Cohen's Kappa is set as the monitor score. Pearson's
Correlation, R2 Score and RMSE are used as evaluation metrics for regression,
where R2 score is utilized as the monitor score. We obtain all the results with
five different random seeds and report the mean and standard deviation values.
Appendix D shows more.

### RESULTS

For proving the capability and generalizability of CBraMod, we evaluate CBraMod
and baselines on up to 10 downstream BCI tasks using 12 publicly available
datasets, listed in Table 1. In all the experiments, we ensure strict
consistency in the splits of training, validation, and test sets for every
method. In this section, we show the experimental results on downstream BCI
tasks of emotion recognition and motor imagery classification on 4 datasets.
More results are shown in Appendix E.

### Performance Comparison with Baselines

We compare CBraMod with the baselines as follows: Attention Mechanism Comparison
In order to prove the effectiveness of criss-cross attention mechanism, we
compare it with other attention mechanism such as full attention (Vaswani et
al., 2017;Dosovitskiy et al., 2020), axial attention (Ho et al., 2019) and the
criss-cross attention module in CCNet (Huang et al., 2019). Full attention
mechanism equally models the spatial-temporal dependencies among all EEG patches
in one transformer block. Axial attention mechanism models the dependencies
along specific axial dimensions of EEG patches in one transformer block. It can
sequentially model spatial or temporal dependencies among EEG patches in
different blocks. In our experiment, the axial attention only models the spatial
dependencies in transformer block 1-6 and models the temporal dependencies in
transformer block 7-12. The criss-cross attention mechanism in CCNet is based on
the affinity operation, using a single attention map to achieve criss-cross
modeling. We pre-trained and fine-tuned the models based on the three attention
mechanisms with the same settings as CBraMod. The performance comparison on
emotion recognition and motor imagery classification is shown in Figure 4. Full
attention achieves the worst performance across all datasets. It indicates that
full attention equally models the dependencies among all EEG patches, ignoring
the unique structural characteristics of EEG signals. Meanwhile, there are more
than 570 EEG patches in one EEG sample (19 channels, 30 seconds) in the
pre-training dataset, which exceeds the appropriate modeling range for full
attention. Axial attention outperforms full attention because it prioritizes
directly modeling specific axial dimensions of EEG patches, which can
effectively capture the spatialtemporal dependencies among EEG patches. But it
performs worse than criss-cross attention in CBraMod. It indicates that the
criss-cross attention can model spatial and temporal dependencies among EEG
patches in parallel, which are more effective than sequential modeling of axial
attention for EEG modeling. The attention in CCNet performs slightly better than
full attention but significantly worse that our attention mechanism, indicating
that the single-map criss-cross attention designed for image in CCNet may be not
suitable for EEG modeling. EEG signals contain heterogeneous spatial and
temporal dependencies. Our method employs dual parallel spatial and temporal
attentions to capture spatial and temporal dependencies, which is more suitable
for EEG modeling. APE; 3) with conditional positional encoding (w/ CPE): replace
ACPE with CPE. The results are shown in Figure 5. CBraMod without PE performs
the worst, indicating that positional encoding is important in EEG modeling. APE
performs better than w/o PE but worse than CPE and ACPE, indicating that APE is
not so effective as CPE in adapting to different EEG formats. CPE, usually used
for image patches, performs slightly worse compared to ACPE in CBraMod,
indicating that the asymmetric designs are slightly better than symmetric
designs in EEG modeling. It may be because that EEG patches exhibit different
dependencies in spatial (channel) and temporal dimension, which are different
from the dependencies between image patches. CBraMod is pre-trained on TUEG, a
very large corpus of EEG. CBraMod achieves the state-ofthe-art performance
across up to 10 downstream BCI tasks (12 public datasets), proving its strong
capability and generalizability. We hope that the proposed modeling approach and
positional encoding scheme can provide meaningful insights for building EEG
foundation models, thereby advancing the development of real-world BCI systems.

A RELATED WORK EEG Decoding. EEG is a non-invasive technique to measure brain
activity. Early studies on EEG decoding predominantly employed traditional
machine learning methods (Bashashati et al., 2007;McFarland et al., 2006;Lotte
et al., 2007;Qi et al., 2019), which usually depend on handcrafted features that
require lots of prior knowledge and could have weak generalizability. With the
development of deep learning (LeCun et al., 2015) techniques, an increasing
number of researchers are shifting their focus to studying EEG decoding methods
based on deep learning (Parvaneh et al., 2019;Craik et al., 2019;Al-Saegh et
al., 2021;Sekkal et al., 2022;Yang et al., 2022). For example, some studies
utilize convolutional neural network (CNN) to extract temporal and spatial
features from EEG for different BCI tasks like motor imagery classification,
emotion recognition and seizure detection (Schirrmeister et al., 2017;Sakhavi et
al., 2018;Lawhern et al., 2018;Abdelhameed & Bayoumi, 2021;Ding et al., 2022).
Long Short-Term Memory (LSTM) is also used for EEG feature extraction and
classification on BCI tasks such as motor imagery classification and sleep
staging (Wang et al., 2018;Phan et al., 2019). Some researchers propose CNN-LSTM
to learn EEG features for motor imagery classification, emotion recognition and
sleep staging (Supratak et al., 2017;Zhang et al., 2019a;Dar et al., 2020;Li et
al., 2022;Wang et al., 2023a), where CNN is usually used to extract local
features and LSTM is utilized to capture global dependencies. Transformer
architecture is also utilized to learn spatial-temporal feature for BCI tasks
including emotion recognition, sleep staging and person identification (Song et
al., 2021;Liu et al., 2021a;Du et al., 2022;Phan et al., 2022). To combine the
strengths of CNN and transformer, some works devise a CNN-Transformer network
for EEG classification (Song et al., 2022;Peh et al., 2022;Wang et al.,
2023b;Zhou et al., 2024b;Wang et al., 2024c). In addition, some studies use
graph neural networks learn spatial-temporal features from multi-channel EEG for
various BCI tasks (Jia et al., 2020;2021;Ding et al., 2023). These methods
perform well on specific tasks or datasets, but collecting labeled EEG data is
costly and labor-intensive. Meantime, the variations in EEG signal formats
across different datasets pose challenges for enhancing model performance and
generalizability.

### Brain Foundation Model.

A foundation model (Bommasani et al., 2021) is a deep learning model trained on
extensive data, typically using self-supervision at a large scale, and can be
adapted, such as through fine-tuning, for various downstream tasks. Foundation
models, such as BERT (Devlin et al., 2018), MAE (He et al., 2022), CLIP (Radford
et al., 2021), GPT-4 (Achiam et al., 2023), SAM (Kirillov et al., 2023) and SORA
(Brooks et al., 2024), have achieved remarkable success in computer vision,
natural language, and multimodal, but there is still a vast unexplored potential
for foundation models in brain signals. Some studies propose time series
pre-trained models (Eldele et al., 2021;Zhang et al., 2022;Woo et al., 2024;Chen
et al., 2024;Deng et al., 2024) based on contrastive learning or others for many
scenarios (e.g., weather, traffic flow, exchange rates), one of which is brain
signals. Some studies learn unsupervised representations from EEG by utilizing
self-supervised learning pretext tasks to uncover the structure of clinical EEG
signals (Banville et al., 2021). BENDER (Kostas et al., 2021) is proposed to
address the problem of limited labeled data on EEG by using a contrastive
self-supervised learning task to learn generic EEG representations. MAEEG (Chien
et al., 2022) is masked auto-encoder for learning EEG representations by
reconstruction-based self-supervised learning. BrainBERT (Wang et al., 2022) is
a pre-training model for intracranial recordings, which learns a complex
non-linear transformation of neural data by construction of the masked
stereo-electroencephalographic (SEEG) spectrogram. Brant (Zhang et al., 2023) is
a foundation model for intracranial neural signals which attends long-term
dependency and captures spatial correlation across channels. Brant-2 (Yuan et
al., 2024) represents an improved version of Brant, tailored for the integration
of scalp EEG and intracranial EEG. Brant-X (Zhang et al., 2024) extends this
framework to achieve alignment between different physiological signals and EEG.
BIOT (Yang et al., 2023) is a generic biosignal learning model which enables
joint pre-training and knowledge transfer across different biosignal datasets in
the wild. EEG2Rep (Foumani et al., 2024) is a self-prediction approach for
self-supervised representation learning from EEG, which predicting masked inputs
in the latent representation space. LaBraM (Jiang et al., 2024) is a large brain
model, which learns EEG generic representations by predicting the corresponding
neural tokens of masked EEG patches. EEGPT (Wang et al., 2024a) is a pretrained
transformer model designed for universal EEG feature extraction, based on a
mask-based dual self-supervised learning method for efficient feature
extraction. However, most of existing EEG foundational model the spatial and
temporal dependencies between all EEG patches together, ignoring the unique
structural characteristics of EEG signals. Meanwhile, existing EEG foundation
models have limited generalizability, performing well only on a limited range of
downstream tasks.

### B MORE DETAILS FOR EXPERIMENTAL SETTINGS ON PRE-TRAINING

Here, we introduce more details for experimental settings on CBraMod
pre-training.

For preprocessing of pre-training dataset, as CBraMod adopts criss-cross EEG
modeling which can address EEG signals with long time duration well, we segment
all EEG recordings to 30-second EEG samples, which is longer than the time
duration of pre-training samples on existing studies such as BIOT (Yang et
al., 2023) (10 seconds) and LaBraM (Jiang et al., 2024) (4 or 8 seconds). We
choose this time duration for two main reasons: 1) longer segments may help the
model learn more long-term dependencies, potentially improving performance on
downstream tasks, as noted in BENDER (Kostas et al., 2021); 2) 30 seconds
generally covers the length of EEG sample segments for all the downstream tasks
in this work. More hyperparameters are listed in Table 5.

### D MORE DETAILS FOR EXPERIMENTAL SETTINGS ON DOWNSTREAM BCI TASKS

We provide more details for experiment settings on downstream BCI tasks.

### D.1 MORE DETAILS FOR DOWNSTREAM TASK

I. Emotion Recognition refers to detecting and interpreting emotional states or
patterns based on EEG. We choose FACED (Chen et al., 2023) and SEED-V (Liu et
al., 2021b) as downstream datasets for this task.

II. Motor Imagery Classification is a process that involves decoding or
classifying motor imagery tasks based on brain activity patterns captured
through EEG. We use PhysioNet-MI (Schalk et al., 2004) and SHU-MI (Ma et
al., 2022) to evaluate the performance of CBraMod on this task.

III. Sleep Staging, also known as sleep stage classification, categorizes
different stages of sleep based on physiological signals (e.g. EEG) recorded
during sleep. ISRUC (Khalighi et al., 2016) is a commonly used benchmark for
sleep staging.

IV. Seizure Detection refers to the process of identifying and recognizing
epileptic seizures based on physiological signals, such as EEG. Here, CHB-MIT
(Shoeb, 2009) is choosed for this task.

V. Imagined Speech Classification involves the identification and interpretation
of imagined speech or covert speech intentions based on brain activity patterns
such as EEG. BCIC2020-3 (Jeong et al., 2022) is a dataset for this task on 2020
international brain-computer interface competition.

VI. Mental Disorder Diagnosis refers to the process of identifying and
categorizing mental health states based on EEG. Mumtaz2016 (Mumtaz, 2016) is an
EEG dataset collected from patients with major depressive disorder and normal
controls.

VII. Vigilance Estimation refers to the assessment and measurement of an
individual's level of vigilance or sustained attention from EEG. SEED-VIG (Min
et al., 2017) is dataset used to assess the level of vigilance.

VIII. Mental Stress Detection involves using EEG to identify an individual's
level of stress. Menta-lArithmetic (Zyma et al., 2019) is a dataset containing
EEG recordings of subjects before and during the performance of mental
arithmetic tasks.

IX. EEG Events Classification involves the categorization and identification of
specific events or patterns in EEG. We choose TUEV (Obeid & Picone, 2016) for
evaluation, which was consistent with BIOT (Yang et al., 2023) and LaBraM (Jiang
et al., 2024).

X. Abnormal Detection refers to the process of identifying and detecting
abnormal patterns or events in EEG. Similarly, TUAB (Obeid & Picone, 2016) is
used for evaluation, consistent with BIOT (Yang et al., 2023) and LaBraM (Jiang
et al., 2024).

### D.2 BASELINES

Here, we introduce the details of the baselines for performance evaluation.

EEGNet (Lawhern et al., 2018) is a compact convolutional neural network based on
depthwise and separable convolutions.

EEGConformer (Song et al., 2022) is EEG model using CNN to learn low-level local
features and self-attention to extract the global correlation within the local
temporal features.

SPaRCNet (Jing et al., 2023) is a deep neural network based on 1D CNN with dense
residual connections.

ContraWR (Yang et al., 2021) is a CNN based model, which first transforms the
biosignals into multi-channel spectrogram and then uses 2D-CNN based ResNet (He
et al., 2016) to extract features from spectrogram.

CNN-Transformer (Peh et al., 2022) is model utilizing CNN to extract local
features and using transformer to capture global dependencies.

FFCL (Li et al., 2022) is neural network combining CNN and LSTM in parallel,
where the CNN extracts spatial features and the LSTM extracts temporal features.

ST-Transformer Song et al. ( 2021) is a transformer based network which relies
on the attention mechanism to learn the spatial and temporal features of EEG
signals.

BIOT (Yang et al., 2023) is an EEG foundation model which learns EEG generic
representations based on linear transformer and supervised-unsupervised-combined
pre-training. It is worth noting that the pre-trained BIOT can only accept EEG
signals with a maximum of 18 channels as input. Therefore, for EEG signals with
more than 18 channels, we will use multiple BIOT models to process different
sets of channels.

LaBraM (Jiang et al., 2024) is a large brain model, which learns EEG generic
representations by predicting the corresponding neural tokens of masked EEG
patches based on full-attention transformer.

### D.3 METRICS

In this section, we introduce the details of the metrics used in the paper.
Consistent with LaBraM (Jiang et al., 2024), we adopt the following metrics:

Balanced Accuracy is a performance metric that considers the accuracy of each
class in imbalanced datasets, which is defined as the average of recall obtained
on each class. We use it for both binary classification and multi-class
classification.

AUC-PR is a performance metric calculating the area under the precision recall
(PR) curve for binary classification task.

AUROC is a widely used statistic calculating the area under the receiver
operating characteristic (ROC) curve. We use it for binary classification.

Coken's Kappa is a statistical measure used to assess the agreement between two
raters or classifiers in categorical classification tasks, which is usually used
for imbalanced multi-class classification task.

Weighted F1 is a weighted average of individual F1-scores from each class, with
each score weighted by the number of samples in the corresponding class, which
provides a reliable measure in multi-class classification tasks.

Pearson's correlation is a statistical measure that quantifies the linear
relationship between two continuous variables, which can be used to quantify the
performance of a regression model.

R2 score, also known as the coefficient of determination, is a statistical
measure commonly used to evaluate the goodness of fit of a regression model.

RMSE (Root Mean Square Error) is a commonly used performance metric in
regression tasks to measure the average magnitude of the errors made by a
regression model, which calculates the square root of the average of the squared
differences between the predicted values and the true values.

D.4 FINE-TUNING We load the pre-trained weights of CBraMod and replace the
reconstruction head with a task-specific head which is composed of multi-layer
perceptrons. Here the learned EEG representations are flattened and fed into the
task-specific head for downstream tasks. Then we fine-tune CBraMod in downstream
datasets. We employ binary cross-entropy (BCE) loss for binary classification,
crossentropy loss for multi-class classification, and mean-square-error loss
function for regression. More hyperparameters for CBraMod fine-tuning on
downstream datasets are shown in Table 6.

### E MORE RESULTS ON OTHER DOWNSTEAM BCI TASKS

In this section, we report more results of CBraMod and baselines on other
downstream BCI tasks.

E.1 SLEEP STAGING (Iber et al., 2007). In our experiment, we set subject 1 to 80
as training set, subject 81 to 90 as validation set and subject 91 to 100 as
test set. Notably, according to AASM standard (Iber et al., 2007), experts
usually identify the current stage based on the transition patterns, combining
the sleep stages of other samples in a sleep sequence together. The transition
patterns of sleep stages between epochs play a critical role in automatic sleep
staging. Existing works on sleep staging (Phan & Mikkelsen, 2022) usually regard
sleep staging as a sequence-to-sequence classification task and set 20 as the
sequence length, where one sleep sequence has 20 30-second samples. Therefore,
in experiment on sleep staging, we set each compared model as sample encoder,
and use a one-layer transformer as sequence encoder. Specifically, we included
two widely recognized baseline in the field of sleep staging, DeepSleepNet
(Supratak et al., 2017) and USleep (Perslev et al., 2021), to compare the
performance of our method with that of classic algorithms in the field. As shown
in

Table 7, CBraMod outperforms all baselines. Specifically, CBraMod obtain
significantly better performance compared to existing best method LaBraM (0.7442
v.s. 0.7231 in Cohen's Kappa). E.2 SEIZURE DETECTION CHB-MIT (Goldberger et al.,
2000;Shoeb, 2009) is a database, collected at the Children's Hospital Boston,
consisting of EEG recordings from 23 pediatric subjects with intractable
seizures. Subjects were monitored for up to several days following withdrawal of
anti-seizure medication in order to characterize their seizures and assess their
candidacy for surgical intervention. All EEG signals are collected based on the
international 10-20 system of EEG electrode positions and are sampled at 256 Hz,
with binary classes (seizure or not). In our experiment, we preprocess the EEG
signals of CHB-MIT based on the strategy consistent with BIOT (Yang et al.,
2023). We use the common 16 bipolar montage channels for CHB-MIT dataset. All
EEG signals are resampled to 200 Hz and divided 326,993 10-second samples. We
use subject 1 to 19 for training, subject 20, 21 for validation, and subject
22,23 for test. The results of seizure detection are shown in Table 8. CBraMod
achieves the state-of-the-art performance.

E.3 IMAGINED SPEECH CLASSIFICATION BCIC2020-3 (Jeong et al., 2022) is a dataset
for imagined speech classification on 2020 international brain-computer
interface competition. During the data collection experiment, 15 subjects were
seated in a comfortable chair in front of a 24-inch LCD monitor screen. The
subjects were instructed to imagine the silent pronunciation of the given word
as if they were performing real speech, without moving any articulators nor
making the sound. EEG signals of five-class imagined speech words/phrases
("hello", "help me", "stop", "thank you" and "yes") were recorded at 64 channels
and 256 Hz sampling rate. Training, validation and test set are provided by the
dataset. Specifically, 60 trials per class are released for training purpose, 10
trials per class are released for validation purpose and 10 trials per class are
released for test purpose. The sum of trials is 80 × 5 × 15 = 6000. One trial is
a 3-second EEG signal, which is regard as one sample. Thus we get 6,000
64-channel 3-second EEG samples, which are resampled to 200 Hz. The experimental
results of imagined speech classification are shown in Table 9. CBraMod achieves
a great performance increases compared to the best baseline LaBraM (0.4216 v.s.
0.3800 in Cohen's Kappa).

E.4 MENTAL DISORDER DIAGNOSIS MentalArithmetic (Goldberger et al., 2000;Zyma et
al., 2019) is a dataset containing EEG recordings of 36 subjects before and
during the performance of mental arithmetic tasks. EEG recordings before mental
arithmetic tasks are classified into the label of "without mental stress" and
ones during mental arithmetic tasks are classified into the label of "with
mental stress". All EEG signals are recorded from 20 electrodes placed according
to the international 10-20 system at 500 Hz sampling rate. Band-pass filtering
(0.5Hz-45Hz) are used to remove low and high frequency noise. In our experiment,
we resample EEG signals to 200 Hz and segment them into 1,707 5-second samples.
Subject 1 to 28 are set to training set, subject 29 to 32 are set to validation
set and subject 33 to 36 are set to test set. As shown in 4) eye movement
(EYEM), ( 5) artifact (ARTF) and ( 6) background (BCKG), which is usually used
by existing studies (Yang et al., 2023;Jiang et al., 2024). The EEG signals are
recorded at 23 channels and 250 Hz sampling rate. For fair comparison with
reported results by BIOT (Yang et al., 2023) and LaBraM (Jiang et al., 2024), we
adopt a similar preprocessing strategy as theirs. Specifically, we use the
common 16 bipolar montage channels in the international 10-20 system for TUEV. A
band-pass filtered (0.3 Hz-75 Hz) was applied to remove the low-frequency and
high-frequency noise. A notch filter (60 Hz) was used to remove the power line
noise. All EEG signals are resampled to 200 Hz and divided into 112,491 5-second
samples. The original dataset provide the training and test splits. We further
divide the training subjects into training and validation set by 80%:20%,
consistent with BIOT. Given that the TUEV dataset is a subset of the pretraining
dataset TUEG, we introduced an additional experimental setup, CBraMod (excluding
TUEV), to eliminate potential effects of data leakage. We use TUAB (Obeid &
Picone, 2016) for evaluation on abnormal detection consistent with BIOT (Yang et
al., 2023) and LaBraM (Jiang et al., 2024). TUAB is an EEG corpus that have been
annotated as normal or abnormal. Similar to TUEV, the EEG signals of TUAB are
recorded at 23 channels and 250 Hz sampling rate. For fair comparison, we also
adopt a similar preprocess-ing strategy as BIOT and LaBraM. The common 16
bipolar montage channels in the international 10-20 system are used for TUAB. We
utilize a band-pass filtered (0.3 Hz-75 Hz) to remove the low-frequency and
high-frequency noise, and use a notch filter (60 Hz) to remove the power line
noise. Then all EEG signals are resampled to 200 Hz and divided into 409,455
10-second samples, which are used for binary classification to predict
normal/abnormal. The original dataset provide the training and test splits. Be
same as BIOT, we further divide the training subjects into training and
validation set by 80%:20%. Considering that the TUAB dataset is a subset of the
pretraining dataset TUEG, we implemented an additional experimental setup,
CBraMod (excluding TUAB), to mitigate potential data leakage effects. In this
setup, TUAB was excluded from the pre-training process, a new instance of
CBraMod was re-pretrained, and its performance was subsequently evaluated on
TUAB. As shown in To further validate the performance of CBraMod on the motor
imagery tasks, we conducted additional experiments on the BCIC-IV-2a (Brunner et
al., 2008) datasetfoot_2 . The BCI Competition IV Dataset 2a, provided by Graz
University of Technology, comprises EEG recordings from 9 subjects performing 4
motor imagery tasks: imagining movements of the left hand, right hand, both
feet, and tongue. Data were collected over two sessions on separate days using
22 Ag/AgCl electrodes at a sampling rate of 250 Hz. Each session consisted of
288 EEG trials, with 72 trials per task. We used [2, 6] seconds of each trial. A
band-pass filtered (0.3 Hz-40 Hz) was applied to remove the low-frequency and
high-frequency noise. We resample the EEG signals to 200 Hz and obtain 5,088
4-second samples. We use a strict subject-indenpendent train/validation/test
strategy as other MI datasets in our paper. Subject 1-5, 6-7, 8-9 are used for
training, validation, and test, respectively. The results are shown in Table 15.
CBraMod continues to outperform existing methods on this dataset, further
reinforcing the generalizability of our method.

All the results across such wide range of downstream BCI tasks indicate that
CBraMod can learn generic EEG representations, which contributes to its strong
capability and generalizability.

### F SCALING DATA SIZE AND MODEL SIZE

Given the positioning of this work as a foundational model, we conduct
experiments to explore whether scaling laws hold at both the data scale and
model size levels. Specifically, in the data scale experiments, we examine how
the performance of CBraMod varies with different pretraining data sizes, ranging
from 1 hour to 9000 hours. For the model size experiments, we design multiple
variants of CBraMod with varying model sizes (0.1M to 4M parameters) and
evaluate their performance on downstream tasks. The results of these experiments
are presented in Table 7. As shown in Table 7(a), the performance of CBraMod
improves as the scale of pretraining data increases, although the rate of
improvement slows beyond 1000 hours. Similarly, Table 7(b) demonstrates that
larger model sizes lead to better performance in downstream tasks. Nevertheless,
the 9000-hour pretraining data and 4M model size explored in this study do not
represent the upper bounds of scaling laws. In the domain of large language
models, both data scale and model size have already surpassed the billion-level
threshold. While computational constraints have limited our exploration to this
range, prior studies (Jiang et al., 2024) on scaling laws suggest that larger
model sizes could further improve performance in EEG downstream tasks.

### G ARCHITECTURE COMPARISON ON OUR PRE-TRAINING DATASETS

0.45 0.50 0.55 0.60 Balanced Accuracy FACED, 9-class 0.4 0.5 Cohen's Kappa
FACED, 9-class 0.50 0.55 0.60 Weighted F1 FACED, 9-class 0.35 0.40 0.45 Balanced
Accuracy SEED-V, 5-class 0.15 0.20 0.25 0.30 Cohen's Kappa SEED-V, 5-class 0.35
0.40 0.45 Weighted F1 SEED-V, 5-class 0.55 0.60 0.65 0.70 Balanced Accuracy
PhysioNet-MI, 4-class 0.45 0.50 0.55 Cohen's Kappa PhysioNet-MI, 4-class 0.55
0.60 0.65 0.70 Weighted F1 PhysioNet-MI, 4-class 0.55 0.60 0.65 0.70 Balanced
Accuracy SHU-MI, 2-class 0.65 0.70 0.75 AUC-PR SHU-MI, 2-class 0.6 0.7 AUROC
SHU-MI, 2-class CBraMod BIOT(original) BIOT(ours) LaBraM(original) LaBraM(ours)
In this paper, we use different model architecture and pre-training dataset
compared to BIOT (Yang et al., 2023) and LaBraM (Jiang et al., 2024). To further
evaluate whether the model architecture or the pre-training dataset contributes
more to performance improvement, we conduct a comparison experiment.
Specifically, we pre-trained the architecture of BIOT and LaBraM on our
pre-training dataset with the same settings as CBraMod, and compared the
performance with BIOT (original), LaBraM (original) and CBraMod on downstream
datasets. The experimental results are shown in Figure 8. BIOT (ours) and BIOT
(original) exhibit very similar performance. LaBraM (ours) generally achieves
slightly better performance than LaBraM (original), particularly on the FACED
dataset. But CBraMod performs significantly better than LaBraM (ours) on all
datasets. All results empirically prove that the model architecture contributes
more to the performance improvement compared to the larger size of pretraining
dataset. We conduct an experiment to further evaluate the impact of segment
length. Specifically, we pretrained CBraMod in 4s or 8s segment length on our
pre-training dataset and compared the results with BIOT, LaBraM and CBraMod
(30s). On most datasets, CBraMod (4s or 8s) performs slightly worse than CBraMod
(30s), but significantly better than BIOT and LaBraM. It indicates that the
segment length has an impact on performance improvement, but the effect is
relatively minor.

### H COMPARISON ON SEGMENT LENGTH

### I ABLATION STUDY ON TIME-DOMAIN AND FREQUENCY-DOMAIN SIGNALS

### J ABLATION STUDY ON FINE-TUNING

In this section, we conduct an ablation study on fine-tuning to explore the
impact of fine-tuning. The experiment is designed as follows: 1) CBraMod:
adjusting all parameters of CBraMod during training on downstream datasets; 2)
CBraMod (fixed): fixing the pre-trained parameters of CBraMod and only adjusting
the parameters of the classifier during training on downstream datasets. 3) BIOT
(fixed): fixing the pre-trained parameters of BIOT and only adjusting the
parameters of the classifier during training on downstream datasets. 4) LaBraM
(fixed): fixing the pre-trained parameters of LaBraM and only adjusting the
parameters of the classifier during training on downstream datasets. The results
are shown in Table 18. Obviously, fixing the pre-trained parameters during
training on downstream datasets will lead to a very large performance decline.
It indicates that CBraMod cannot currently serve as a fixed-parameter feature
extractor like CLIP (Radford et al., 2021) and SAM (Kirillov et al., 2023), and
fine-tuning is still necessary. Notably, CBraMod (fixed) outperforms BIOT
(fixed) and LaBraM (fixed), indicating that CBraMod has better generalizability
on unseen datasets compared existing methods on the fixing setting. In practical
applications, obtaining labeled data for brain-computer interface (BCI) systems
or clinical studies often demands substantial time and financial resources. This
limitation highlights the critical need for developing and investigating EEG
foundational models, which can reduce reliance on extensive labeled datasets. To
illustrate the practical utility of our approach, we compare CBraMod with
existing foundational models across multiple datasets with limited labeled data
availability. Specifically, we fine-tune CBraMod, BIOT, and LaBraM using 30% of
labeled data.

### K LOW-RESOURCE COMPARISON WITH EXISTING METHODS

The results are presented in Table 19. The results clearly demonstrate that
CBraMod consistently outperforms existing foundational models in low-resource
settings across these datasets. This observation underscores CBraMod's superior
capability to effectively capture and leverage generic EEG representations, even
when the availability of labeled data is limited. Importantly, when we compare
the low-resource results with the results of full-data fine-tuning, we observe
that the performance of CBraMod in low-resource scenarios is only marginally
lower than the full-data performance when trained on SEED-V and SHU-MI. This
finding further highlights the practical utility of CBraMod, showcasing its
ability to sustain strong performance even with limited labeled data. This
empirically demonstrates that our model can effectively mitigate the challenges
posed by limited downstream task training data to some extent, offering
significant advantages for real-world applications where labeled data is often
scarce. Our criss-cross transformer models spatial and temporal dependencies
separately through two parallel attention mechanisms: spatial and temporal
attention. It splits the 8 heads of the intermediate layer embeddings into two
equal parts (spatial heads : temporal heads = 4:4), which are then processed by
the spatial and temporal attention mechanisms, respectively, ensuring the model
assigns equal emphasis to spatial and temporal dependencies. In this section, we
adjust the split ratio of heads and observe how the decoding performance on
downstream tasks varies when the model prioritizes spatial dependencies or
temporal dependencies. The experimental results are shown in Table 20.

### L COMPARISON ON SPLIT RATIO OF CRISS-CROSS ATTENTION

Evidently, the model's performance shows a noticeable decline when it
prioritizes either spatial (6:2) or temporal (2:6) dependencies over treating
them equally. This indicates that spatial and temporal dependencies are equally
important in EEG representation learning, providing empirical evidence for the
validity of our criss-cross attention mechanism.

M MASK RATIO ANALYSIS

0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 Mask Ratio 0.48 0.49 0.50 0.51 Cohen's Kappa
(a) FACED 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 Mask Ratio 0.22 0.23 0.24 0.25
0.26 0.27 Cohen's Kappa (b) SEED-V 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 Mask
Ratio 0.49 0.50 0.51 0.52 0.53 0.54 Cohen's Kappa (c) PhysioNet-MI 0.1 0.2 0.3
0.4 0.5 0.6 0.7 0.8 0.9 Mask Ratio 0.68 0.69 0.70 0.71 AUROC (d) SHU-MI In this
section, we conduct comparison experiment on mask ratio to explore its impact on
performance of CBraMod on downstream datasets. The results are as shown in
Figure 9. CBraMod usually achieves a better performance when the range of mask
ratio is 0.3 to 0.7. On FACED, CBraMod performs the best when mask ratio is set
to 0.5, shown in Figure 9(a). As shown in Figure 9(b), CBraMod achieves the best
performance on SEED-V as mask ratio is 0.6 and 0.5 mask ratio follows 0.6. In
Figure 9(c) we can see that 0.2 mask ratio is the best on PhysioNet-MI, and 0.5
mask ratio perform the second best. Finally, on SHU-MI, 0.4 is the best mask
ratio and performance of 0.5 mask ratio is close to 0.4 mask ratio, shown in
Figure 9(d). In summary, 0.5 mask ratio is a very appropriate choice to achieve
good performance on multiple downstream datasets. In this section, we compare
the performance of full-zero mask token and learnable mask token of explore the
effectiveness of mask token type. The experiment is designed as follows: 1)
Full-zero token: utilizing a full-zero vector with the same dimension as patch
embeddings to mask the EEG patches; 2) Learnable token: using a vector whose
parameters are learnable to mask the EEG patches.

### N MASK TOKEN COMPARISON

The results of mask token comparison are presented in Table 21. There is no
significant performance difference between full-zero and learnable mask token,
indicating that their capabilities are similar. In this section, taking the
CHB-MIT dataset as an example, we compare the parameter counts and FLOPs of
CBraMod with existing methods and CBraMod with other attention mechanism. The
numbers of parameters in baselines are provided by LaBraM (Jiang et al., 2024),
and others are calculated by Thopfoot_3 . The results are shown in Table 22. The
parameters and FLOPs of foundation models are more than the non-foundation-model
baselines because the foundation model usually need to be large for learning
generic representations. LaBraM-Large and LaBraM-Huge achieve a good performance
on some downstream datasets, but their parameters and FLOPs are significantly
more than CBraMod. CBraMod has fewer FLOPs compared to the foundation models
with similar parameter counts, BIOT and LaBraM-Base. Moreover, the CBraMod based
on criss-cross attention has the fewest FLOPs compared to other attention
mechanism. It indicates that CBraMod achieves lower computational complexity by
our criss-cross EEG modeling. In this section, we provide a topography
visualization on motor imagery classification. The setup of visualization
analysis are as follows: Raw EEG topography: We computed the energy intensity of
the raw EEG signals for each channel and visualized the results using a
topographic map. Class Activation Topography of CBraMod: We utilized Grad-CAM
(Gradient-weighted Class Activation Mapping) (Selvaraju et al., 2017) to compute
the contribution of each channel in the learned representations of CBraMod to
the classification outcomes, visualizing the results as a Class Activation
Topography. The visualization results are shown in Figure 10. Electrodes related
to left and right fist movements exhibit symmetric patterns, while bilateral
electrodes are linked to both fists and both feet movements, with distinct
channels corresponding to each of the four classes. Compared to the raw EEG
signals, the representations learned by CBraMod exhibit more pronounced
differences in the importance assigned to various channels for different
classes. P.2 REPRESENTATION VISUALIZATIONS ON DOWNSTREAM DATASETS In this
section, we provide a representation visualization analysis on downstream
datasets using UMAP (McInnes et al., 2018) dimensionality reduction. The
experimental setup is as follows: 1) Raw EEG sample of a downstream dataset: we
directly visualize the raw EEG sample from a downstream dataset. 2) CBraMod (w/o
fine-tuning) on a downstream dataset: we visualize the representations of the
pre-trained CBraMod without fine-tuning on the test set of a downstream
dataset. 3) CBraMod (w/ fine-tuning) on a downstream dataset: we fine-tune the
pre-trained CBraMod on the training set of a downstream dataset and visualize
its representations on the test set. The visualization results are as shown in
Figure 11. It is evident that the representation distributions in Figure 11(b)
and (e) exhibit better clustering effects compared to the distribution of the
raw EEG samples. It indicates that pre-training enables CBraMod to learn generic
EEG representations, allowing it to capture label-related features of downstream
datasets to some extent, even without fine-tuning. Additionally, the
representation distributions in Figure 11(c) and (f) also exhibit better
clustering effects compared to the representations distribution without
fine-tuning. It reflects the role of fine-tuning on the downstream data.

### O PARAMETERS AND FLOPS COMPARISON

2 1 0 1 2 3 Umap Component 1 1 2 3 4 5 6 Umap Component 2 FACED Anger Disgust
Fear Sadness Neutral Amusement Inspiration Joy Tenderness (a) Raw EEG sample of
FACED 6 7 8 9 10 11 12 13 Umap Component 1 2 3 4 5 6 7 8 Umap Component 2 FACED
Anger Disgust Fear Sadness Neutral Amusement Inspiration Joy Tenderness (b)
CBraMod (w/o fine-tuning) on FACED 2 1 0 1 2 3 4 5 Umap Component 1 0 1 2 3 4 5
6 7 Umap Component 2 FACED Anger Disgust Fear Sadness Neutral Amusement
Inspiration Joy Tenderness (c) CBraMod (w/ fine-tuning) on FACED 1 0 1 2 3 Umap
Component 1 3 4 5 6 7 8 Umap Component 2 PhysioNet-MI left fist right fist both
fists both feet (d) Raw EEG sample of PhysioNet-MI 2 0 2 4 6 8 10 12 Umap
Component 1 0 2 4 6 8 Umap Component 2 PhysioNet-MI left fist right fist both
fists both feet (e) CBraMod (w/o fine-tuning) on PhysioNet-MI 0 2 4 6 8 10 12
Umap Component 1 6 7 8 9 10 11 12 13 Umap Component 2 PhysioNet-MI left fist
right fist both fists both feet (f) CBraMod (w/ fine-tuning) on PhysioNet-MI
Figure 11: Representation visualizations on downstream datasets. 0 5 10 15 20 25
Time Segments T3 F8 F7 FP2 FP1 F4 F3 C3 FZ CZ PZ C4 P4 P3 O2 O1 T6 T5 T4
Channels Layer 1 0 5 10 15 20 25 Time Segments T3 F8 F7 FP2 FP1 F4 F3 C3 FZ CZ
PZ C4 P4 P3 O2 O1 T6 T5 T4 Channels Layer 2 0 5 10 15 20 25 Time Segments T3 F8
F7 FP2 FP1 F4 F3 C3 FZ CZ PZ C4 P4 P3 O2 O1 T6 T5 T4 Channels Layer 3 0 5 10 15
20 25 Time Segments T3 F8 F7 FP2 FP1 F4 F3 C3 FZ CZ PZ C4 P4 P3 O2 O1 T6 T5 T4
Channels Layer 4 0 5 10 15 20 25 Time Segments T3 F8 F7 FP2 FP1 F4 F3 C3 FZ CZ
PZ C4 P4 P3 O2 O1 T6 T5 T4 Channels Layer 5 0 5 10 15 20 25 Time Segments T3 F8
F7 FP2 FP1 F4 F3 C3 FZ CZ PZ C4 P4 P3 O2 O1 T6 T5 T4 Channels Layer 6 0 5 10 15
20 25 Time Segments T3 F8 F7 FP2 FP1 F4 F3 C3 FZ CZ PZ C4 P4 P3 O2 O1 T6 T5 T4
Channels Layer 7 0 5 10 15 20 25 Time Segments T3 F8 F7 FP2 FP1 F4 F3 C3 FZ CZ
PZ C4 P4 P3 O2 O1 T6 T5 T4 Channels Layer 8 0 5 10 15 20 25 Time Segments T3 F8
F7 FP2 FP1 F4 F3 C3 FZ CZ PZ C4 P4 P3 O2 O1 T6 T5 T4 Channels Layer 9 0 5 10 15
20 25 Time Segments T3 F8 F7 FP2 FP1 F4 F3 C3 FZ CZ PZ C4 P4 P3 O2 O1 T6 T5 T4
Channels Layer 10 0 5 10 15 20 25 Time Segments T3 F8 F7 FP2 FP1 F4 F3 C3 FZ CZ
PZ C4 P4 P3 O2 O1 T6 T5 T4 Channels Layer 11 0 5 10 15 20 25 Time Segments T3 F8
F7 FP2 FP1 F4 F3 C3 FZ CZ PZ C4 P4 P3 O2 O1 T6 T5 T4 Channels Layer 12 0.2 0.4
0.6 0.8 1.0 Colorbar

### P.3 VISUALIZATION OF PATCH RELATIONSHIPS FROM EACH CRISS-CROSS TRANSFORMER LAYER

In this section, we provide a visualization analysis for criss-cross EEG
modeling. Specifically, we feed EEG samples (19 channels × 30 seconds) of TUEG
into the pre-trained CBraMod to obtain the output of each criss-cross
transformer layer, E m ∈ R C×n×d , where m ∈ [1, 2, ..., 12] is the layer
number, C = 19 is the number of channels, n = 30 is the number of time segments
and d = 200 is the dimension of patch embedding. Thus, E m consists of 19 × 30
EEG patches. Without loss of generality, we select the 16-th patch of the Cz
channel as the central patch, then calculate the correlation coefficient between
the embedding of this patch and the embeddings of all other patches. The results
are visualized in the form of a heatmap, as shown in the Figure 12. In the
Figure 12, the channels are arranged in a sequence corresponding to the anterior
brain, Cz, and posterior brain regions. It is evident that the correlation
coefficients between the other patches and the central patch exhibit a
criss-cross shape. It indicates that the proposed method has successfully
learned the criss-cross spatial-temporal dependencies pattern between patches in
the EEG signal. Furthermore, in the deeper transformer layers, we observe that
the associations between all patches and the central patch are stronger. This
suggests that the criss-cross transformer is also capable of learning
non-criss-cross dependencies through its multi-layered structure. All of these
visualizations provide interpretability for the criss-cross EEG modeling
approach we propose.

### Q A LEAVE-ONE-SUBJECT-OUT COMPARISON WITH EEG-SIMPLECONV ON BCIC-IV-2A

Table 23: The results of the LOSO comparison with EEG-SimpleConv (BCIC-IV-2a,
4-class).

Methods Balanced Accuracy AUC-PR AUROC EEG-SimpleConv (w/o Key Ingredients)
0.5650 ± 0.0989 0.4201 ± 0.1319 0.5484 ± 0.1047 CBraMod (w/o Key Ingredients)
0.5968 ± 0.0816 0.4558 ± 0.1088 0.5889 ± 0.0875 EEG-SimpleConv (w/ Key
Ingredients) 0.7221 ± 0.0768 0.5765 ± 0.1069 0.6977 ± 0.0918 CBraMod (w/ Key
Ingredients) 0.7405 ± 0.0635 0.5997 ± 0.0833 0.7195 ± 0.0682

Specifically, we included the performance comparison with the strong baseline,
EEG-SimpleConv (El Ouahidi et al., 2024), under the leave-one-subject-out (LOSO)
protocol on BCIC-IV-2a. In EEG-SimpleConv paper, the reported performance of
72.1 ± 7.3 accuracy under the leave-one-subject-out (LOSO) protocol relies
heavily on several advanced preprocessing and training techniques referred to as
"Key Ingredients," including Euclidean Alignment (EA), session statistics,
Mixup, and subject-wise regularization. When these techniques are not employed,
EEG-SimpleConv achieves significantly lower performance: 56.4 ± 9.0 accuracy,
reported in the original paper.

To provide a more rigorous and fair evaluation, we conducted experiments under
the same LOSO protocol used by EEG-SimpleConv, both with and without
incorporating the "Key Ingredients." The results are summarized as shown in
Table 23. These results demonstrate that: 1) Our reproduction of EEG-SimpleConv
matches the original paper's findings. 2) CBraMod consistently outperforms
EEG-SimpleConv under both settings, achieving higher balanced accuracy, Cohen's
Kappa, and weighted F1 scores while also demonstrating lower inter-subject
variance, highlighting its robustness and effectiveness. In this section, we
compared the performance curves of our method with existing supervised learning
models during downstream task training (using EEGConformer on the FACED dataset
as an example). Specifically, we fine-tuned the pretrained CBraMod on the FACED
training set, testing its performance on the validation set at the end of each
epoch. We then plotted the performance variation curve and compared it with the
performance curve of EEGConformer. The results are shown in Figure 13.

### R COMPARISON ON CONVERGENCE SPEED WITH SUPERVISED MODEL

Obviously, CBraMod can achieve a decent result within the first epoch and
converge within 10 epochs. However, EEGConformer achieves a Cohen's Kappa result
close to 0 in the first epoch, and it only reaches convergence after
approximately 30 epochs. These results demonstrate that our pretrained model
achieves faster convergence on downstream tasks, further proving that our method
is capable of learning generic EEG representations that can effectively adapt to
downstream tasks.

### S DISCUSSION

### S.1 IMPLICATION

### Novel Insights for EEG Foundation Model Construction

The proposed criss-cross EEG modeling strategy and asymmetric conditional
positional encoding (ACPE) scheme offer profound insights into the construction
of EEG foundation models. Traditional EEG modeling approaches often overlook the
unique structural characteristics of EEG signals, which exhibit heterogeneous
spatial and temporal dependencies. By devising a criss-cross transformer that
models these dependencies in parallel, our approach captures the intricate
relationships within EEG data more effectively. This strategy not only enhances
the model's ability to generalize across diverse EEG formats but also provides a
more nuanced understanding of the underlying brain dynamics. The ACPE scheme
further augments this capability by dynamically encoding positional information,
making the model adaptable to varying channel configurations and reference
contexts. This flexibility is crucial for EEG foundation models, as it allows
them to be applied across a wide range of clinical and BCI applications. The
success of our approach underscores the importance of tailored modeling
strategies for EEG data, setting a new baseline for future research in this
domain.

### Real-World BCI System Development

The exploration of EEG foundation models, as exemplified by our work, holds
significant promise for the development of practical BCI systems, particularly
in the context of universal BCI systems. By leveraging large-scale pre-training
on large EEG corpora, our model can learn generic representations that are
robust and adaptable to various downstream tasks. This capability is essential
for building BCI systems that can be deployed across different user populations
and clinical settings, thereby enhancing their accessibility and utility.
Moreover, the strong generalization ability of our model reduces the dependency
on task-specific labeled data, which is often scarce and expensive to obtain.
This is particularly beneficial in real-world applications where data collection
can be challenging and resource-intensive. The ability to fine-tune the model on
limited data while maintaining high performance is a critical step towards the
realization of universal BCI systems that can be widely adopted in clinical
practice.

In summary, the novel modeling strategies and the demonstrated generalizability
of our EEG foundation model provide valuable insights and practical benefits for
the development of advanced BCI systems. These advancements not only push the
boundaries of current EEG decoding techniques but also pave the way for more
inclusive and effective brain-computer interfaces in the future.

### S.2 LIMITATION

Our work still has some limitations. Firstly, TUEG corpus is a very large
dataset with a high amount of dirty data. We employed a rather crude approach to
filter out clean data for pre-training, which helped address the issue of having
a high amount of dirty data. However, it also resulted in a significant
reduction in the amount of available pre-training data. Secondly, our method has
achieved success on multiple downstream datasets and has lower computational
complexity compared to other EEG Foundation models, but it still has a higher
parameter count and computational complexity compared to non-foundation models.
The high parameter count and computational complexity result in a higher usage
threshold for EEG foundation models and makes it difficult to deploy them on
devices with lower computational power. Next, due to limited computational
resources, we have not yet analyzed the potential scaling laws for EEG
pre-training in a larger scale (e.g. billion level). Finally, large models have
achieved tremendous success in fields such as vision and language. However,
there is still a lack of sufficient exploration on how to utilize these
pre-trained large models in other fields for understanding EEG signals and
various other brain signals.

> 1 Figure 1 : Figure 1: EEG patches and different EEG modeling strategies.

> 2 Figure 2 : Figure 2: CBraMod pre-training overview.

> 3 Figure 3 : Figure 3: Criss-Cross Transformer Block.

> 4 Figure 4 : Figure 4: The results of attention mechanism comparison.

> 5 Figure 5 : Figure 5: The results of positional encoding comparison.
> Positional Encoding Comparison We conduct the positional encoding comparison
> to evaluate the effectiveness of asymmetric conditional positional encoding
> (ACPE). Specifically, we compare ACPE with following settings: 1) without
> positional encoding (w/o PE): do not use positional encoding to encode
> postional information; 2) with absolute positional encoding (w/ APE): replace
> ACPE with

> 6 CFigure 6 : Figure 6: The pre-training loss curve of CBraMod.

> Performance comparison as the model size increases.

> 7 Figure 7 : Figure 7: Scaling Data Size and Model Size.

> 8 Figure 8 : Figure 8: Performance comparison with architectures of existing
> EEG foundation models on our pre-training datasets.

> 9 Figure 9 : Figure9: Performance comparison on mask ratio.

> 10 Figure 10 : Figure 10: Topography visualization on motor imagery
> classification (PhysioNet-MI).

> 12 Figure 12 : Figure 12: Visualization of patch relationships from each
> criss-cross transformer layer.

> 13 Figure 13 : Figure 13: Performance curves comparison for downstream task
> fine-tuning in FACED.

> 1 Table 1 : Overview of downstream BCI tasks and datasets.

> 2 Table 2 : The results of different methods on emotion recognition.

> 3 Table 3 : The results of different methods on motor imagery
> classification.It covers four motor imagery classes including left fist, right
> fist, both fists and both feet. The EEG signals are divided into 9,837
> 4-second samples and resampled to 200 Hz. Subject 1-70, 71-89, 90-109 are used
> for training, validation and test, respectively. SHU-MI is an EEG motor
> imagery dataset with two categories (left hand and right hand). It consists of
> 32-channel EEG signals with 250 Hz sampling rate, collected from 25 subjects.
> The EEG signals are segmented into 11,988 samples and resampled to 200 Hz. We
> use subject 1 to 15 for training, subject 16 to 20 for validation, and 21 to
> 25 for test. The results are shown in Table3. CBraMod achieves the best
> performance on All the above results indicate that CBraMod can learn powerful
> EEG representations which are helpful to the downstream BCI tasks of emotion
> recognition and motor imagery classification.

> 4 Table 4 : The results of ablation study on pre-training.

> 5 Table 5 : Hyperparameters for CBraMod pre-training.

> 6 Table 6 : Hyperparameters for CBraMod fine-tuning.

> 7 Table 7 : The results of different methods on sleep staging (ISRUC,
> 5-class). Hz sampling rate. All EEG signals are segmented into 89,240
> 30-second samples, which are classified into five different sleep stages
> (Wake, N1, N2, N3, REM) by sleep experts according to the American Academy of
> Sleep Medicine (AASM) sleep standard

> 8 Table 8 : The results of different methods on seizure detection (CHB-MIT,
> 2-class).

> 9 Table 9 : The results of different methods on imagined speech classification
> (BCIC2020-3, 5-class).

> 10 Table 10 : The results of different methods on mental disorder diagnosis
> (Mumtaz2016, 2-class).

> 11 Table 11 : The results of different methods on vigilance estimation
> (SEED-VIG, regression).In our experiment, we use subject 1 to 15 for training,
> subject 16 to 19 for validation and subject 20 to 23 for test. The experiment
> results of vigilance estimation are presented in Table 11. Obviously, CBraMod
> obtains a great performance increases compared to the best baseline BIOT
> (0.5996 v.s. 0.6459 in Pearson's correlation, 0.3365 v.s. 0.2543 in R2 score
> and 0.2587 v.s. 0.2742 in RMSE).

> 12 Table 12 : The results of different methods on mental stress detection
> (MentalArithmetic, 2-class).

> 12 Table 12 , CBraMod achieves the state-of-the-art performance.

> 13 Table 13 : The results of different methods on event type
> classification(TUEV,.

> 14 Table 14 : The results of different methods on abnormal detection (TUAB,
> 2-class).

> 14 Table 14 , CBraMod achieves the state-of-the-art performance, obtaining
> slightly better results compared to LaBraM-Huge. CBraMod (excluding TUAB)
> exhibits slight fluctuations compared to CBraMod but remains competitive,
> demonstrating its capability to learn generic EEG representations that enhance
> performance on datasets not encountered during pre-training.

> 15 Table 15 : The results of different methods on motor imagery classification
> (BCIC-IV-2a, 4-class).

> 16 Table 16 : Performance comparison on segment length of pre-training data.
> Bold indicates the best. Underline indicates the second best.

> 17 Table 17 : The results of ablation study on time-domain and
> frequency-domain signals.CBraMod combines both time-domain and
> frequency-domain signals to learn generic representation.Here, we conduct an
> ablation study to verify the effectiveness of time-domain and frequencydomain
> signals. The results are shown in Table 17. It is obvious that combining
> time-domain and frequency-domain signals achieves a better performance
> compared to only using time-domain features or frequency-domain signals,
> indicating that both time-domain and frequency-domain signals are important
> for learning EEG representations. Notably, only using time-domain signals
> performs significantly better compared to frequency-domain signals, and
> slightly worse compared to combining time-domain and frequency-domain signals.
> The reason could be that time-domain signals contain frequency-domain
> information, which can be implicitly captured by neural networks. However,
> frequency-domain signals lack time-domain information due to the FFT process,
> leading to a decrease in performance.

> 18 Table 18 : The results of ablation study on fine-tuning. Bold indicates the
> best. Underline indicates the second best.

> 19 Table 19 : Performance comparison on low-resource settings with 30% of
> fine-tuning data. Bold indicates the best. Underline indicates the second
> best.

> 20 Table 20 : Performance comparison on split ratio of criss-cross attention.

> 21 Table 21 : The results of mask token comparison.

> 22 Table 22 : Parameters and FLOPs comparison on CHB-MIT (16 channels, 10
> seconds).

## References

- Ahmed Abdelhameed, Magdy Bayoumi. A deep learning approach for automatic
  seizure detection in children with epilepsy. Frontiers in Computational
  Neuroscience. 2021
- Shyamal Anadkat, et al. Gpt-4 technical report. 2023
- Ijaz Ahmad, Xin Wang, Mingxing Zhu, Cheng Wang, Yao Pi, Javed Ali Khan, Siyab
  Khan, Oluwarotimi Williams Samuel, Shixiong Chen, Guanglin Li. Eeg-based
  epileptic seizure detection via machine/deep learning approaches: A systematic
  review. Computational Intelligence and Neuroscience. 2022
- Ali Al-Saegh, Shefa A Dawwd, Jassim M Abdul-Jabbar. Deep learning for motor
  imagery eeg-based classification: A review. Biomedical Signal Processing and
  Control. 2021
- Deep learning techniques for classification of electroencephalogram (eeg)
  motor imagery (mi) signals: A review. 2021
- Hubert Banville, Omar Chehab, Aapo Hyvärinen, Denis-Alexander Engemann,
  Alexandre Gramfort. Uncovering the structure of clinical eeg signals with
  self-supervised learning. Journal of Neural Engineering. 2021
- Ali Bashashati, Mehrdad Fatourechi, Rabab K Ward, Gary E Birch. A survey of
  signal processing algorithms in brain-computer interfaces based on electrical
  brain signals. Journal of Neural engineering. 2007
- On the opportunities and risks of foundation models. 2021
- Video generation models as world simulators. 2024
- Bci competition 2008-graz data set a. Institute for knowledge discovery
  (laboratory of brain-computer interfaces. 2008
- A large finergrained affective computing eeg dataset. Scientific Data. 2023
- Visionts: Visual masked autoencoders are free-lunch zero-shot time series
  forecasters. 2024
- Masked auto-encoder for eeg representation learning. 2022
- Conditional positional encodings for vision transformers. 2021
- Alexander Craik, Yongtian He, Jose L Contreras- Vidal. Deep learning for
  electroencephalogram (eeg) classification tasks: a review. Journal of neural
  engineering. 2019
- Didar Dadebayev, Wei Wei Goh, Ee Xion, Tan. Eeg-based emotion recognition:
  Review of commercial eeg devices and machine learning techniques. Journal of
  King Saud University-Computer and Information Sciences. 2022
- Guanghai Dai, Jun Zhou, Jiahui Huang, Ning Wang. Hs-cnn: a cnn with hybrid
  convolution scale for eeg motor imagery classification. Journal of neural
  engineering. 2020
- Muhammad Najam Dar, Muhammad Usman Akram, Sajid Gul Khawaja, Amit N Pujari.
  Cnn and lstm-based emotion charting using physiological signals. Sensors. 2020
- Mostafa Dehghani, Josip Djolonga, Basil Mustafa, Piotr Padlewski, Jonathan
  Heek, Justin Gilmer, Andreas Steiner, Mathilde Caron, Robert Geirhos, Ibrahim
  Alabdulmohsin. Scaling vision transformers to 22 billion parameters.
  Proceedings of the 40th International Conference on Machine Learning. 2023
- Lpsgm: A unified flexible large psg model for sleep staging and mental
  disorder diagnosis. medRxiv
- Pre-training of deep bidirectional transformers for language understanding.
  2018
- Yi Ding, Neethu Robinson, Su Zhang, Qiuhao Zeng, Cuntai Guan. Tsception:
  Capturing temporal dynamics and spatial asymmetry from eeg for emotion
  recognition. IEEE Transactions on Affective Computing. 2022
- Yi Ding, Neethu Robinson, Chengxuan Tong, Qiuhao Zeng, Cuntai Guan. Lggnet:
  Learning from local-global-graph representations for brain-computer interface.
  IEEE Transactions on Neural Networks and Learning Systems. 2023
- Xiaoyi Dong, Jianmin Bao, Dongdong Chen, Weiming Zhang, Nenghai Yu, Lu Yuan,
  Dong Chen, Baining Guo. Cswin transformer: A general vision transformer
  backbone with cross-shaped windows. Proceedings of the IEEE/CVF conference on
  computer vision and pattern recognition. 2022
- An image is worth 16x16 words: Transformers for image recognition at scale.
  2020
- Yang Du, Yongling Xu, Xiaoan Wang, Li Liu, Pengcheng Ma. Eeg temporal-spatial
  transformer for person identification. Scientific Reports. 2022
- Yassine El Ouahidi, Vincent Gripon, Bastien Pasdeloup, Ghaith Bouallegue,
  Nicolas Farrugia, Giulia Lioi. A strong and simple deep learning baseline for
  bci motor imagery decoding. IEEE transactions on neural systems and
  rehabilitation engineering. 2024
- Time-series representation learning via temporal and contextual contrasting.
  2021
- Eeg2rep: Enhancing self-supervised eeg representation through informative
  masked inputs. 2024
- Pengxuan Gao, Tianyu Liu, Jia-Wen Liu, Bao-Liang Lu, Wei-Long Zheng.
  Multimodal multiview spectral-spatial-temporal masked autoencoder for
  self-supervised emotion recognition. ICASSP 2024-2024 IEEE International
  Conference on Acoustics, Speech and Signal Processing. 2024
- Ary L Goldberger, A N Luis, Leon Amaral, Jeffrey M Glass, Plamen Hausdorff,
  Roger G Ch Ivanov, Joseph E Mark, George B Mietus, Chung-Kang Moody, H Eugene
  Peng, Stanley. Physiobank, physiotoolkit, and physionet: components of a new
  research resource for complex physiologic signals. 2000
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. Deep residual learning for
  image recognition. Proceedings of the IEEE conference on computer vision and
  pattern recognition. 2016
- Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick.
  Masked autoencoders are scalable vision learners. Proceedings of the IEEE/CVF
  conference on computer vision and pattern recognition. 2022
- Axial attention in multidimensional transformers. 2019
- Zilong Huang, Xinggang Wang, Lichao Huang, Chang Huang, Yunchao Wei, Wenyu
  Liu. Ccnet: Criss-cross attention for semantic segmentation. Proceedings of
  the IEEE/CVF international conference on computer vision. 2019
- The American Academy of Sleep Medicine (AASM) Manual for the Scoring of Sleep
  and Associated Events: Rules, Terminology and Technical Specifications. 2007
- Ji-Hoon Jeong, Jeong-Hyun Cho, Young-Eun Lee, Seo-Hyun Lee, Gi-Hwan Shin,
  Young-Seok Kweon, José Del R Millán, Klaus-Robert Müller, Seong-Whan Lee. 2020
  international brain-computer interface competition: A review. Frontiers in
  Human Neuroscience. 2022
- Graphsleepnet: Adaptive spatial-temporal graph convolutional networks for
  sleep stage classification
- IJCAI. 2020
- Ziyu Jia, Youfang Lin, Jing Wang, Xiaojun Ning, Yuanlai He, Ronghao Zhou,
  Yuhan Zhou, H Lehman, Li-Wei. Multi-view spatial-temporal graph convolutional
  networks with domain generalization for sleep stage classification. IEEE
  Transactions on Neural Systems and Rehabilitation Engineering. 1977
- Weibang Jiang, Liming Zhao, Bao Liang, Lu. Large brain model for learning
  generic representations with tremendous EEG data in BCI. The Twelfth
  International Conference on Learning Representations. 2024
- Development of expert-level classification of seizures and rhythmic and
  periodic patterns during eeg interpretation. 2023
- Sirvan Khalighi, Teresa Sousa, José Moutinho Santos, Urbano Nunes.
  Isruc-sleep: A comprehensive public dataset for sleep researchers. Computer
  methods and programs in biomedicine. 2016
- Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura
  Gustafson, Tete Xiao, Spencer Whitehead, Alexander C Berg, Wan-Yen Lo. Segment
  anything. Proceedings of the IEEE/CVF International Conference on Computer
  Vision. 2023
- Demetres Kostas, Stephane Aroca-Ouellette, Frank Rudzicz. Bendr: using
  transformers and a contrastive self-supervised learning task to learn from
  massive amounts of eeg data. Frontiers in Human Neuroscience. 2021
- Amelia J Vernon J Lawhern, Nicholas R Solon, Waytowich, Stephen M Gordon, P
  Chou, Brent J Hung, Lance. Eegnet: a compact convolutional neural network for
  eeg-based brain-computer interfaces. Journal of neural engineering. 2018
- Yann Lecun, Yoshua Bengio, Geoffrey Hinton. Deep learning. nature. 2015
- Hongli Li, Man Ding, Ronghua Zhang, Chunbo Xiu. Motor imagery eeg
  classification algorithm based on cnn-lstm feature fusion network. Biomedical
  signal processing and control. 2022
- Transformers for eeg emotion recognition. 2021
- Wei Liu, Jie-Lin Qiu, Wei-Long Zheng, Bao-Liang Lu. Comparing recognition
  performance and robustness of multimodal deep learning models for multimodal
  emotion recognition. IEEE Transactions on Cognitive and Developmental Systems.
  2021
- Xiao Liu, Fanjin Zhang, Zhenyu Hou, Li Mian, Zhaoyu Wang, Jing Zhang, Jie
  Tang. Selfsupervised learning: Generative or contrastive. IEEE transactions on
  knowledge and data engineering. 2021
- Fabien Lotte, Marco Congedo, Anatole Lécuyer, Fabrice Lamarche, Bruno Arnaldi.
  A review of classification algorithms for eeg-based brain-computer interfaces.
  Journal of neural engineering. 2007
- Jun Ma, Banghua Yang, Wenzheng Qiu, Yunzhe Li, Shouwei Gao, Xinxing Xia. A
  large eeg dataset for studying cross-session variability in motor imagery
  brain-computer interface. Scientific Data. 2022
- J Dennis, Charles W Mcfarland, K-R Anderson, Alois Muller, Dean J Schlogl,
  Krusienski. Bci meeting 2005-workshop on bci signal processing: feature
  extraction and translation. IEEE transactions on neural systems and
  rehabilitation engineering. 2006
- Umap: Uniform manifold approximation and projection for dimension reduction.
  2018
- Jianliang Min, Ping Wang, Jianfeng Hu. Driver fatigue detection through
  multiple entropy fusion analysis in an eeg-based system. PLoS one. 2017
- MDD Patients and Healthy Controls EEG Data (New). 2016
- Phanwadee Sinthong, and Jayant Kalagnanam. A time series is worth 64 words:
  Long-term forecasting with transformers. 2022
- Iyad Obeid, Joseph Picone. The temple university hospital eeg data corpus.
  Frontiers in neuroscience. 2016
- Gang Pan, Jia-Jun Li, Yu Qi, Hang Yu, Jun-Ming Zhu, Xiao-Xiang Zheng, Yue-Ming
  Wang, Shao-Min Zhang. Rapid decoding of hand gestures in electrocorticography
  using recurrent neural networks. Frontiers in neuroscience. 2018
- Saman Parvaneh, Jonathan Rubin, Saeed Babaeizadeh, Minnan Xu-Wilson. Cardiac
  arrhythmia detection using deep learning: A review. Journal of
  electrocardiology. 2019
- Wei Yan Peh, Yuanyuan Yao, Justin Dauwels. Transformer convolutional neural
  networks for automated artifact detection in scalp eeg. 2022 44th Annual
  International Conference of the IEEE Engineering in Medicine & Biology Society
  (EMBC). 2022
- Mathias Perslev, Sune Darkner, Lykke Kempfner, Miki Nikolic, Poul Jørgen
  Jennum, Christian Igel. U-sleep: resilient high-frequency sleep staging. NPJ
  digital medicine. 2021
- Huy Phan, Kaare Mikkelsen. Automatic sleep staging of eeg signals: recent
  development, challenges, and future directions. Physiological Measurement.
  2022
- Huy Phan, Fernando Andreotti, Navin Cooray, Maarten De Oliver Y Chén, Vos.
  Seqsleepnet: end-to-end hierarchical recurrent neural network for
  sequence-to-sequence automatic sleep staging. IEEE Transactions on Neural
  Systems and Rehabilitation Engineering. 2019
- Huy Phan, Kaare Mikkelsen, Philipp Oliver Y Chén, Alfred Koch, Maarten De
  Mertins, Vos. Sleeptransformer: Automatic sleep staging with interpretability
  and uncertainty quantification. IEEE Transactions on Biomedical Engineering.
  2022
- Yu Qi, Bin Liu. Dynamic ensemble modeling approach to nonstationary neural
  decoding in brain-computer interfaces. Proceedings of the 33rd International
  Conference on Neural Information Processing Systems. 2019
- Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh,
  Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark.
  Learning transferable visual models from natural language supervision.
  Proceedings of the 38th International Conference on Machine Learning. 2021
- Siavash Sakhavi, Cuntai Guan, Shuicheng Yan. Learning temporal information for
  brain-computer interface using convolutional neural networks. IEEE
  transactions on neural networks and learning systems. 2018
- Gerwin Schalk, Dennis J Mcfarland, Thilo Hinterberger, Niels Birbaumer,
  Jonathan R Wolpaw. Bci2000: a general-purpose brain-computer interface (bci)
  system. IEEE Transactions on biomedical engineering. 2004
- Robin Tibor Schirrmeister, Jost Tobias Springenberg, Lukas Dominique, Josef
  Fiederer, Martin Glasstetter, Katharina Eggensperger, Michael Tangermann,
  Frank Hutter, Wolfram Burgard, Tonio Ball. Deep learning with convolutional
  neural networks for eeg decoding and visualization. Human brain mapping. 2017
- Rym Nihel Sekkal, Fethi Bereksi-Reguig, Daniel Ruiz-Fernandez, Nabil Dib,
  Samira Sekkal. Automatic sleep stage classification: From classical machine
  learning methods to deep learning. Biomedical Signal Processing and Control.
  2022
- Michael Ramprasaath R Selvaraju, Abhishek Cogswell, Ramakrishna Das, Devi
  Vedantam, Dhruv Parikh, Batra. Grad-cam: Visual explanations from deep
  networks via gradient-based localization. Proceedings of the IEEE
  international conference on computer vision. 2017
- Application of machine learning to epileptic seizure onset detection and
  treatment. 2009
- Transformer-based spatial-temporal feature learning for eeg decoding. 2021
- Yonghao Song, Qingqing Zheng, Bingchuan Liu, Xiaorong Gao. Eeg conformer:
  Convolutional transformer for eeg decoding and visualization. IEEE
  Transactions on Neural Systems and Rehabilitation Engineering. 2022
- Akara Supratak, Hao Dong, Chao Wu, Yike Guo. Deepsleepnet: A model for
  automatic sleep stage scoring based on raw single-channel eeg. IEEE
  Transactions on Neural Systems and Rehabilitation Engineering. 1998
- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan
  N Gomez, Łukasz Kaiser, Illia Polosukhin. Attention is all you need. Advances
  in neural information processing systems. 2017
- Christopher Wang, Vighnesh Subramaniam, Uri Adam, Gabriel Yaari, Boris
  Kreiman, Ignacio Katz, Andrei Cases, Barbu. Brainbert: Self-supervised
  representation learning for intracranial recordings. The Eleventh
  International Conference on Learning Representations. 2022
- Guangyu Wang, Wenchao Liu, Yuhong He, Cong Xu, Lin Ma, Haifeng Li. EEGPT:
  Pretrained transformer for universal and reliable representation of EEG
  signals. The Thirty-eighth Annual Conference on Neural Information Processing
  Systems, 2024a
- Jialing Wang, Shiwei Cheng, Jieming Tian, Yuefan Gao. A 2d cnn-lstm hybrid
  algorithm using time series segments of eeg data for motor imagery
  classification. Biomedical Signal Processing and Control. 2023
- Jiquan Wang, Sha Zhao, Yangxuan Zhou, Haiteng Jiang, Zhenghe Yu, Tao Li,
  Shijian Li, Gang Pan. Narcolepsy diagnosis with sleep stage features using psg
  recordings. IEEE Transactions on Neural Systems and Rehabilitation
  Engineering. 2023
- Jiquan Wang, Sha Zhao, Haiteng Jiang, Shijian Li, Tao Li, Gang Pan.
  Generalizable sleep staging via multi-level domain alignment. Proceedings of
  the AAAI Conference on Artificial Intelligence. 2024
- Jiquan Wang, Sha Zhao, Haiteng Jiang, Yangxuan Zhou, Zhenghe Yu, Tao Li,
  Shijian Li, Gang Pan. Caresleepnet: A hybrid deep learning network for
  automatic sleep staging. IEEE Journal of Biomedical and Health Informatics.
  2024
- Ping Wang, Aimin Jiang, Xiaofeng Liu, Jing Shang, Li Zhang. Lstm-based eeg
  classification in motor imagery tasks. IEEE transactions on neural systems and
  rehabilitation engineering. 2018
- Unified training of universal time series forecasting transformers. 2024
- Zhaohui Wu. Gang Pan, and Nenggan Zheng. Cyborg intelligence. IEEE Intelligent
  Systems. 2013
- Zhenda Xie, Zheng Zhang, Yue Cao, Yutong Lin, Jianmin Bao, Zhuliang Yao, Qi
  Dai, Han Hu. Simmim: A simple framework for masked image modeling. Proceedings
  of the IEEE/CVF conference on computer vision and pattern recognition. 2022
- Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing,
  Huishuai Zhang, Yanyan Lan, Liwei Wang, Tie-Yan Liu. On layer normalization in
  the transformer architecture. Proceedings of the 37th International Conference
  on Machine Learning. 2020
- Self-supervised eeg representation learning for automatic sleep staging. 2021
- Pyhealth: A deep learning toolkit for healthcare predictive modeling. 2022
- Chaoqi Yang, M Westover, Jimeng Sun. Biot: Biosignal transformer for
  cross-data learning in the wild. Advances in Neural Information Processing
  Systems. 2023
- İlkay Yıldız, Rachael Garner, Matthew Lai, Dominique Duncan. Unsupervised
  seizure identification on eeg. Computer methods and programs in biomedicine.
  2022
- Foundation model for brain signals. 2024
- Daoze Zhang, Zhizhang Yuan, Yang Yang, Junru Chen, Jingjing Wang, Yafeng Li,
  Brant. Foundation model for intracranial neural signal. Advances in Neural
  Information Processing Systems. 2023
- Daoze Zhang, Zhizhang Yuan, Junru Chen, Kerui Chen, Yang Yang. Brant-x: A
  unified physiological signal alignment framework. Proceedings of the 30th ACM
  SIGKDD Conference on Knowledge Discovery and Data Mining. 2024
- Ruilong Zhang, Qun Zong, Liqian Dou, Xinyi Zhao. A novel hybrid deep learning
  scheme for four-class motor imagery classification. Journal of neural
  engineering. 2019
- Shaomin Zhang, Sheng Yuan, Lipeng Huang, Xiaoxiang Zheng, Zhaohui Wu. Human
  mind control of rat cyborg's continuous locomotion with wireless
  brain-to-brain interface. Scientific reports. 2019
- Xiang Zhang, Ziyuan Zhao, Theodoros Tsiligkaridis, Marinka Zitnik.
  Self-supervised contrastive pre-training for time series via time-frequency
  consistency. Advances in Neural Information Processing Systems. 2022
- Personalized sleep staging leveraging source-free unsupervised domain
  adaptation. 2024
- Yangxuan Zhou, Sha Zhao, Jiquan Wang, Haiteng Jiang, Zhenghe Yu, Shijian Li,
  Tao Li, Gang Pan. Simplifying multimodal with single eog modality for
  automatic sleep staging. IEEE Transactions on Neural Systems and
  Rehabilitation Engineering. 2024
- Igor Zyma, Sergii Tukaev, Ivan Seleznov, Ken Kiyono, Anton Popov, Mariia
  Chernykh, Oleksii Shpenkov. Electroencephalograms during mental arithmetic
  task performance. Data. 2019
