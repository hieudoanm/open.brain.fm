import type { NextConfig } from 'next';

const NODE_ENV = process.env.NODE_ENV ?? 'development';

const nextConfig: NextConfig = {
  turbopack: {
    rules: {
      '*.css': {
        loaders: ['@tailwindcss/turbopack'],
      },
    },
  },

  output: 'export',
  trailingSlash: true,
  basePath: NODE_ENV === 'production' ? '/open.brain.fm' : '',
  assetPrefix: NODE_ENV === 'production' ? '/open.brain.fm' : '',
  images: { unoptimized: true },
};

export default nextConfig;
