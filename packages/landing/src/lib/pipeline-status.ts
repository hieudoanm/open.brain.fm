const ACTIONS_BASE =
  'https://github.com/hieudoanm/open.brain.fm/actions/workflows';
const SHIELDS_BASE =
  'https://img.shields.io/github/actions/workflow/status/hieudoanm/open.brain.fm';

export interface DatasetUse {
  id: string;
  title: string;
  href: string;
  role: string;
}

export interface WorkflowBadge {
  label: string;
  name: string;
  description: string;
  workflow: string;
  href: string;
  badgeUrl: string;
}

export const OPENNEURO_REGISTRY = {
  datasetCount: 968,
  participantCount: 44002,
  href: 'https://github.com/hieudoanm/open.brain.fm/blob/master/packages/data/pipelines/configs/catalog/openneuro_multimodal.yaml',
};

export const OPENNEURO_DATASETS: DatasetUse[] = [
  {
    id: 'ds000001',
    title: 'ds001',
    href: 'https://openneuro.org/datasets/ds000001',
    role: 'fMRI registry example and common smoke-test dataset.',
  },
  {
    id: 'ds000002',
    title: 'Classification learning',
    href: 'https://openneuro.org/datasets/ds000002',
    role: 'Registry example.',
  },
  {
    id: 'ds000031',
    title: 'MyConnectome',
    href: 'https://openneuro.org/datasets/ds000031',
    role: 'Registry example.',
  },
  {
    id: 'ds000105',
    title: 'Visual object recognition',
    href: 'https://openneuro.org/datasets/ds000105',
    role: 'Registry example.',
  },
  {
    id: 'ds000246',
    title: 'MEG-BIDS Brainstorm data sample',
    href: 'https://openneuro.org/datasets/ds000246',
    role: 'CTF MEG container and tensorization example.',
  },
  {
    id: 'ds003029',
    title: 'iEEG Fragility Epileptogenic Zone',
    href: 'https://openneuro.org/datasets/ds003029',
    role: 'iEEG seed-corpus example.',
  },
  {
    id: 'ds004514',
    title: 'Simultaneous EEG and fNIRS imagined concepts',
    href: 'https://openneuro.org/datasets/ds004514',
    role: 'fNIRS/EEG seed-corpus example.',
  },
];

const badge = (
  label: string,
  name: string,
  description: string,
  workflow: string
): WorkflowBadge => ({
  label,
  name,
  description,
  workflow,
  href: `${ACTIONS_BASE}/${workflow}`,
  badgeUrl: `${SHIELDS_BASE}/${workflow}?branch=master&style=flat&label=${encodeURIComponent(label)}`,
});

export const WORKFLOW_BADGES: WorkflowBadge[] = [
  badge(
    '01 catalog',
    'OpenNeuro multimodal catalog',
    'Inventory the multimodal seed registry and build modality-aware shard-plan artifacts.',
    '01-openneuro-catalog.yml'
  ),
  badge(
    '02 production',
    'OpenNeuro production preprocessing',
    'Run corpus-scale fMRI/fMRIPrep preprocessing for registered or explicitly selected datasets.',
    '02-openneuro-production.yml'
  ),
  badge(
    '03 fMRIPrep',
    'fMRIPrep fsLR CIFTI',
    'Run targeted complete-BIDS fMRIPrep for registered or explicitly listed datasets.',
    '03-fmriprep-cifti.yml'
  ),
  badge(
    '04 preprocess',
    'Preprocess multimodal shards',
    'Tensorize supported fMRI and neurophysiology inputs into fixed-length modality-labeled shards.',
    '04-preprocess-multimodal.yml'
  ),
  badge(
    '05 train',
    'Train neural foundation model',
    'Run smoke or production multimodal masked foundation-model training.',
    '05-train-foundation.yml'
  ),
  badge(
    '06 validate',
    'Validate and fine-tune downstream cohorts',
    'Build cohort manifests, run participant-disjoint fine-tuning, and score the longitudinal case study.',
    '06-stroke-finetune.yml'
  ),
];
