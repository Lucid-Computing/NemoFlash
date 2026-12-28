import { defineConfig } from 'astro/config';

const siteUrl = process.env.SITE_URL || 'https://lucid-computing.github.io';
const rawBase = process.env.BASE_PATH ?? '/NemoFlash/';
const base = rawBase === '/' ? '/' : `/${rawBase.replace(/^\/+|\/+$/g, '')}/`;

export default defineConfig({
  site: siteUrl,
  base,
  trailingSlash: 'always',
  output: 'static',
  build: {
    format: 'directory',
  },
  vite: {
    server: {
      fs: {
        // Allow Astro dev server to read parent repo docs/ and rfcs/
        allow: ['..'],
      },
    },
  },
});
