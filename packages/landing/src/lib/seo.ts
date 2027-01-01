export const SITE_NAME = 'open.brain.fm';
export const SITE_TITLE = 'open.brain.fm — Train a brain foundation model';
export const SITE_URL = 'https://hieudoanm.github.io/open.brain.fm/';
export const BASE_PATH =
  process.env.NODE_ENV === 'production' ? '/open.brain.fm' : '';
export const GITHUB_URL = 'https://github.com/hieudoanm/open.brain.fm';

export const SITE_DESCRIPTION =
  'open.brain.fm is an executable recipe for training a multimodal brain foundation model from open neural data: govern OpenNeuro data, standardize modality-aware preprocessing, patchify space-time windows, pretrain a shared masked transformer across fMRI, EEG, MEG, fNIRS, iEEG, and OPM-MEG, and validate participant-disjoint transfer before release.';

export const OG_IMAGE = {
  url: `${SITE_URL}og.png`,
  width: 1200,
  height: 630,
  alt: 'open.brain.fm — train a multimodal brain foundation model social card',
};

export const JSON_LD = {
  '@context': 'https://schema.org',
  '@graph': [
    {
      '@type': 'WebSite',
      '@id': `${SITE_URL}#website`,
      name: SITE_NAME,
      url: SITE_URL,
      description: SITE_DESCRIPTION,
      inLanguage: 'en',
    },
    {
      '@type': 'SoftwareApplication',
      '@id': `${SITE_URL}#software`,
      name: SITE_NAME,
      applicationCategory: 'ScientificApplication',
      operatingSystem: 'Any',
      url: SITE_URL,
      description: SITE_DESCRIPTION,
      codeRepository: GITHUB_URL,
      isAccessibleForFree: true,
      offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
    },
  ],
};
