import type { Metadata } from 'next';
import type { FC } from 'react';
import type { IconType } from 'react-icons';
import {
  PiArrowRight,
  PiBrain,
  PiCheckCircle,
  PiCube,
  PiDatabase,
  PiDownloadSimple,
  PiFileZip,
  PiGraph,
  PiPackage,
  PiRocketLaunch,
  PiScan,
  PiShieldCheck,
  PiTimer,
  PiWarning,
} from 'react-icons/pi';
import CTA from '@/components/molecules/CTA';
import Features from '@/components/molecules/Features';
import Hero from '@/components/molecules/Hero';
import OperationsSection from '@/components/molecules/OperationsSection';
import SectionHead from '@/components/molecules/SectionHead';
import Terminal from '@/components/molecules/Terminal';

export const metadata: Metadata = {
  title: 'How to train a brain foundation model',
  description:
    'Follow an executable recipe for training a multimodal brain foundation model: govern OpenNeuro data, tensorize modality-aware windows, patchify neural signals, pretrain a shared masked transformer across fMRI, EEG, MEG, fNIRS, iEEG, and OPM-MEG, and validate participant-disjoint transfer.',
  alternates: { canonical: '/' },
};

const REPOSITORY = 'https://github.com/hieudoanm/open.brain.fm';
const RELEASES = `${REPOSITORY}/releases`;
const SOURCE_ZIP = `${REPOSITORY}/archive/refs/heads/master.zip`;

const TRAINING_STEPS = [
  {
    step: '01',
    title: 'Define',
    body: 'Choose the representation target, downstream claims, forbidden leakage, and evidence required before release.',
    icon: PiBrain,
  },
  {
    step: '02',
    title: 'Register',
    body: 'Inventory dataset versions, licenses, participants, acquisition modalities, derivatives, and preprocessing provenance before data moves.',
    icon: PiGraph,
  },
  {
    step: '03',
    title: 'Standardize',
    body: 'Use explicit per-modality contracts: fMRIPrep/fsLR for production fMRI and canonical MNE-based rates for supported neurophysiology.',
    icon: PiScan,
  },
  {
    step: '04',
    title: 'Tensorize',
    body: 'Write deterministic compressed shards containing channel-by-time windows, valid-channel coverage masks, and modality metadata.',
    icon: PiDatabase,
  },
  {
    step: '05',
    title: 'Patchify',
    body: 'Turn modality-specific spatial and temporal blocks into tokens while preserving where, when, and how they were measured.',
    icon: PiCube,
  },
  {
    step: '06',
    title: 'Pretrain',
    body: 'Hide most tokens, encode visible tokens through a shared trunk, and reconstruct them through modality-specific output heads.',
    icon: PiRocketLaunch,
  },
  {
    step: '07',
    title: 'Validate',
    body: 'Probe and fine-tune frozen or trainable encoders with participant-disjoint splits, baselines, uncertainty, and failure review.',
    icon: PiShieldCheck,
  },
  {
    step: '08',
    title: 'Release',
    body: 'Publish weights only after corpus licenses, provenance, validation, checksums, and scientific claims pass an explicit gate.',
    icon: PiCheckCircle,
  },
];

const TrainingLoopCard: FC = () => (
  <div className="card border-base-300 bg-base-100 border p-5 shadow-sm">
    <div className="mb-4 flex items-center justify-between gap-4">
      <div>
        <p className="text-base-content/50 m-0 text-xs font-semibold tracking-wide uppercase">
          Training loop
        </p>
        <h2 className="text-base-content m-0 mt-1 text-xl font-bold">
          Patch → mask → encode → decode → validate.
        </h2>
      </div>
      <div className="bg-primary/10 text-primary flex h-11 w-11 shrink-0 items-center justify-center rounded-xl">
        <PiBrain className="h-6 w-6" aria-hidden="true" />
      </div>
    </div>
    <ol className="m-0 flex list-none flex-col gap-3 p-0">
      {TRAINING_STEPS.map((stage, index) => (
        <li key={stage.step} className="flex items-center gap-3">
          <span className="bg-primary text-primary-content flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-xs font-bold tabular-nums">
            {index + 1}
          </span>
          <span className="text-base-content min-w-0 flex-1 truncate text-sm font-semibold">
            {stage.title}
          </span>
          {index < TRAINING_STEPS.length - 1 && (
            <PiArrowRight
              className="text-base-content/30 h-4 w-4 shrink-0"
              aria-hidden="true"
            />
          )}
        </li>
      ))}
    </ol>
  </div>
);

const RecipeSection: FC = () => (
  <section id="recipe" className="bg-base-200 py-20">
    <div className="mx-auto w-full max-w-6xl px-5">
      <SectionHead
        title="The brain foundation-model training recipe"
        description="Every step is implemented in the repository: start from multimodal data governance, train a masked spatiotemporal transformer with modality adapters, then validate transfer before releasing weights."
      />
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        {TRAINING_STEPS.map((stage) => (
          <article
            key={stage.step}
            className="card border-base-300 bg-base-100 border p-6">
            <div className="mb-5 flex items-start justify-between gap-4">
              <div className="bg-primary/10 text-primary flex h-11 w-11 items-center justify-center rounded-xl">
                <stage.icon className="h-6 w-6" aria-hidden="true" />
              </div>
              <span className="text-base-content/30 text-3xl font-bold tabular-nums">
                {stage.step}
              </span>
            </div>
            <h3 className="text-base-content m-0 text-xl font-bold">
              {stage.title}
            </h3>
            <p className="text-base-content/60 mt-3 mb-0 text-sm leading-6">
              {stage.body}
            </p>
          </article>
        ))}
      </div>
    </div>
  </section>
);

const TrainSection: FC = () => (
  <section id="train" className="py-20">
    <div className="mx-auto grid w-full max-w-6xl items-center gap-10 px-5 lg:grid-cols-[0.95fr_1.05fr]">
      <div>
        <h2 className="text-base-content m-0 text-3xl leading-tight font-bold tracking-normal text-balance">
          Train the complete path locally before scaling it
        </h2>
        <p className="text-base-content/60 mt-4 text-lg">
          The smoke recipe creates synthetic neural-like windows, groups them by
          modality, performs real masked-reconstruction optimization through six
          modality adapters, writes checkpoint provenance, and verifies
          embedding interfaces. It is small enough for CPU and honest enough to
          catch broken training plumbing.
        </p>
        <ul className="m-0 mt-6 flex list-none flex-col gap-3 p-0">
          {[
            'real gradients through shared transformer and six modality adapters',
            'AdamW, gradient clipping, per-modality metrics, and checkpoint serialization',
            'embedding interfaces for fMRI, EEG, MEG, fNIRS, iEEG, and OPM-MEG',
            'a correctness gate before any large imaging download or GPU run',
          ].map((item) => (
            <li key={item} className="flex items-start gap-3">
              <PiCheckCircle
                className="text-primary mt-0.5 h-5 w-5 shrink-0"
                aria-hidden="true"
              />
              <span className="text-base-content/70 text-sm">{item}</span>
            </li>
          ))}
        </ul>
      </div>
      <Terminal
        lines={[
          '$ uv sync --locked --project packages/libs/model --extra dev --extra data',
          '$ uv run --no-sync --project packages/libs/model python examples/build_neural_foundation_model.py --steps 6 --batch-size 6',
          'checkpoint runs/open-brain-example/last.pt',
          '6 modalities · mean loss 1.33 · checkpoint saved',
        ]}
      />
    </div>
  </section>
);

const CheckpointPanel: FC = () => (
  <div className="card border-base-300 bg-base-100 border p-6 shadow-sm">
    <div className="flex items-start justify-between gap-5">
      <div>
        <p className="text-base-content/50 m-0 text-xs font-semibold tracking-wide uppercase">
          Checkpoint status
        </p>
        <h2 className="text-base-content m-0 mt-2 text-2xl font-bold">
          First validated release pending
        </h2>
      </div>
      <div className="bg-base-200 text-base-content flex h-11 w-11 shrink-0 items-center justify-center rounded-xl">
        <PiWarning className="h-6 w-6" aria-hidden="true" />
      </div>
    </div>
    <p className="text-base-content/60 mt-4 mb-0 text-sm leading-6">
      The multimodal training architecture, smoke example, distributed trainer,
      and validation workflow are public. Pretrained weights will be attached to
      GitHub Releases only after corpus training and participant-disjoint
      validation complete.
    </p>
    <div className="border-base-300 mt-5 grid gap-3 border-t pt-5 sm:grid-cols-2">
      <div>
        <p className="text-base-content/50 m-0 text-xs">Modality adapters</p>
        <p className="text-base-content m-0 mt-1 font-bold tabular-nums">
          6 signal families
        </p>
      </div>
      <div>
        <p className="text-base-content/50 m-0 text-xs">Objective</p>
        <p className="text-base-content m-0 mt-1 font-bold">
          Masked reconstruction
        </p>
      </div>
    </div>
  </div>
);

interface DownloadCardProps {
  title: string;
  status: string;
  body: string;
  action: string;
  href: string;
  icon: IconType;
  available: boolean;
}

const DownloadCard: FC<DownloadCardProps> = ({
  title,
  status,
  body,
  action,
  href,
  icon: Icon,
  available,
}) => (
  <article className="card border-base-300 bg-base-100 flex border p-6">
    <div className="flex items-start justify-between gap-4">
      <div className="bg-primary/10 text-primary flex h-11 w-11 items-center justify-center rounded-xl">
        <Icon className="h-6 w-6" aria-hidden="true" />
      </div>
      <span
        className={`badge badge-lg ${
          available ? 'badge-neutral text-neutral-content' : 'badge-outline'
        }`}>
        {status}
      </span>
    </div>
    <h3 className="text-base-content m-0 mt-5 text-xl font-bold">{title}</h3>
    <p className="text-base-content/60 mt-3 mb-0 flex-1 text-sm leading-6">
      {body}
    </p>
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="btn btn-primary mt-6 w-full">
      <PiDownloadSimple className="h-4 w-4" aria-hidden="true" />
      {action}
    </a>
  </article>
);

const DownloadSection: FC = () => (
  <section id="download" className="py-20">
    <div className="mx-auto w-full max-w-6xl px-5">
      <SectionHead
        title="Know exactly what is—and is not—released"
        description="The training recipe and source are open today; validated pretrained weights remain gated until the scientific evidence exists."
      />
      <div className="grid gap-5 lg:grid-cols-3">
        <DownloadCard
          title="Pretrained checkpoint"
          status="pending"
          body="The first foundation checkpoint will be published after corpus training, holdout checks, downstream-cohort validation, and artifact review. No validated public weights exist yet."
          action="Open releases"
          href={RELEASES}
          icon={PiCube}
          available={false}
        />
        <DownloadCard
          title="Source archive"
          status="available"
          body="Download the current master branch as a ZIP, including data pipelines, the model implementation, training entry points, tests, and the step-by-step guide."
          action="Download ZIP"
          href={SOURCE_ZIP}
          icon={PiFileZip}
          available
        />
        <DownloadCard
          title="Development checkout"
          status="available"
          body="Clone the monorepo and use uv for reproducible pipeline and model environments. Lockfiles pin runtime and development dependencies."
          action="Open repository"
          href={REPOSITORY}
          icon={PiPackage}
          available
        />
      </div>
    </div>
  </section>
);

const ModelSection: FC = () => (
  <section id="model" className="bg-base-200 py-20">
    <div className="mx-auto grid w-full max-w-6xl items-center gap-10 px-5 lg:grid-cols-[1fr_1fr]">
      <div>
        <h2 className="text-base-content m-0 text-3xl leading-tight font-bold tracking-normal text-balance">
          A shared masked autoencoder over modality-specific neural patches
        </h2>
        <p className="text-base-content/60 mt-4 text-lg">
          Every recording becomes channel-by-time windows, but each modality
          keeps its own sampling and patch contract. Modality-specific
          projections feed a shared transformer; learned modality embeddings
          identify the sensor system, and modality-specific heads reconstruct
          hidden patches. After pretraining, the shared encoder is the reusable
          foundation component.
        </p>
        <ul className="m-0 mt-6 flex list-none flex-col gap-3 p-0">
          {[
            'fMRI targets fsLR grayordinates; EEG/MEG/iEEG/OPM-MEG use sensor channels',
            'fNIRS uses optical or haemoglobin channels with its own canonical 20 Hz input contract',
            'learned spatial and temporal positions plus modality embeddings preserve token identity',
            'mixed corpora are sampled as synchronized homogeneous modality batches',
          ].map((item) => (
            <li key={item} className="flex items-start gap-3">
              <PiCheckCircle
                className="text-primary mt-0.5 h-5 w-5 shrink-0"
                aria-hidden="true"
              />
              <span className="text-base-content/70 text-sm">{item}</span>
            </li>
          ))}
        </ul>
      </div>
      <CheckpointPanel />
    </div>
  </section>
);

const WorkflowsSection: FC = () => (
  <section id="workflows" className="py-20">
    <div className="mx-auto grid w-full max-w-6xl items-center gap-10 px-5 lg:grid-cols-[0.95fr_1.05fr]">
      <div>
        <h2 className="text-base-content m-0 text-3xl leading-tight font-bold tracking-normal text-balance">
          Scale training deliberately on explicit runners
        </h2>
        <p className="text-base-content/60 mt-4 text-lg">
          Hosted jobs cover metadata and smoke checks. Large imaging downloads,
          fMRIPrep, production neurophysiology tensorization, GPU pretraining,
          and downstream validation stay behind self-hosted runner labels and
          operator-triggered workflows.
        </p>
        <div className="mt-8 overflow-x-auto">
          <table className="table-sm table">
            <thead>
              <tr>
                <th>Training stage</th>
                <th>Runner boundary</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="font-semibold">Dataset registry</td>
                <td>ubuntu-latest metadata job</td>
              </tr>
              <tr>
                <td className="font-semibold">fMRIPrep production</td>
                <td>self-hosted large-storage runner</td>
              </tr>
              <tr>
                <td className="font-semibold">Foundation pretraining</td>
                <td>self-hosted GPU runner</td>
              </tr>
              <tr>
                <td className="font-semibold">Downstream validation</td>
                <td>self-hosted GPU runner</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <Terminal
        lines={[
          '$ make run 1 DRY_RUN=1',
          '$ make run 4 PREPROCESS_MODE=smoke DRY_RUN=1',
          '$ make run 5 TRAIN_MODE=smoke EPOCHS=1 DRY_RUN=1',
          '$ make run 6 FINETUNE_MODE=smoke DRY_RUN=1',
        ]}
      />
    </div>
  </section>
);

const Home: FC = () => (
  <main>
    <Hero
      title="How to train a brain foundation model across open neural modalities."
      description="open.brain.fm is an executable training recipe: inventory public OpenNeuro data, standardize modality-aware preprocessing, patchify space-time windows, train a shared masked transformer across six acquisition families, and validate participant-disjoint transfer before release."
      primary={{ label: 'Start with the recipe', href: '#recipe' }}
      secondary={{ label: 'Run smoke training', href: '#train' }}
      stats={[
        { value: '6', label: 'acquisition families' },
        { value: '968', label: 'seed neural datasets' },
        { value: '75%', label: 'default mask ratio' },
      ]}>
      <TrainingLoopCard />
    </Hero>
    <OperationsSection />
    <RecipeSection />
    <TrainSection />
    <ModelSection />
    <DownloadSection />
    <Features
      title="Training discipline is part of the model"
      description="The repository treats corpus governance, visible-token efficiency, leakage control, and release evidence as core model infrastructure rather than optional paperwork."
      features={[
        {
          title: 'Metadata before data',
          body: 'Dataset versions, file inventories, sizes, acquisition modalities, licenses, and preprocessing states are inspected before imaging data moves at scale.',
          icon: PiDatabase,
        },
        {
          title: 'Visible-token pretraining',
          body: 'The shared encoder processes only unmasked tokens, while modality-specific heads reconstruct hidden signal patches in original spatial-temporal order.',
          icon: PiBrain,
        },
        {
          title: 'Validation before release',
          body: 'Participant-disjoint probes, fine-tuning baselines, uncertainty, and artifact provenance gate any future foundation checkpoint publication.',
          icon: PiTimer,
        },
      ]}
    />
    <WorkflowsSection />
    <CTA
      title="Train the smoke model, then scale only when the evidence says so"
      description="Run the deterministic multimodal local recipe, inspect the checkpoint artifacts, validate the representation path, and use dry-run workflow commands before committing storage or GPU capacity."
      primary={{ label: 'Run smoke training', href: '#train' }}
      secondary={{
        label: 'Open source repository',
        href: REPOSITORY,
        external: true,
      }}
    />
  </main>
);

export default Home;
