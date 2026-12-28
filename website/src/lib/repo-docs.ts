import fs from 'node:fs';
import path from 'node:path';
import { renderMarkdown, type RenderedMarkdown } from './markdown';

/**
 * Dynamic build-time repository ingestion.
 *
 * Reads live files directly from the parent NemoFlash repository:
 *   - ../docs/SPEC.md
 *   - ../docs/ROADMAP.md
 *   - ../docs/research/*.md
 *   - ../rfcs/*.md (excluding README.md and 0000-template.md)
 *   - Flagship blog post (auto-discovers repo blog markdown when present,
 *     falling back to src/content/blog-placeholder.md).
 *
 * Never duplicates or copies repo docs into website/.
 */

export const WEBSITE_ROOT = process.cwd();
export const REPO_ROOT = path.resolve(WEBSITE_ROOT, '..');

export interface RfcFrontMatter {
  rfc: string;
  title: string;
  status: 'draft' | 'review' | 'accepted' | 'implemented' | 'superseded' | 'rejected' | string;
  authors: string[];
  created: string;
  updated: string;
  dependsOn: string[];
  supersedes: string[];
  milestone: string;
  upstreamPin: string;
}

export interface RfcDocument {
  slug: string;
  fileName: string;
  relPath: string;
  frontMatter: RfcFrontMatter;
  summary: string;
  body: string;
  dependents: string[];
}

export interface ResearchDocument {
  slug: string;
  order: number;
  title: string;
  summary: string;
  relPath: string;
  body: string;
}

export interface BlogDocument {
  title: string;
  subtitle: string;
  date: string;
  authors: string[];
  isDraftPlaceholder: boolean;
  sourceLabel: string;
  relPath?: string;
  body: string;
}

function parseSimpleFrontMatter(raw: string): { fields: Record<string, string>; body: string } {
  if (!raw.startsWith('---\n')) {
    return { fields: {}, body: raw };
  }
  const end = raw.indexOf('\n---\n', 4);
  if (end < 0) {
    return { fields: {}, body: raw };
  }
  const block = raw.slice(4, end);
  const body = raw.slice(end + 5);
  const fields: Record<string, string> = {};
  for (const rawLine of block.split('\n')) {
    const line = rawLine.split('#')[0].trimEnd();
    if (!line.trim()) continue;
    const sep = line.indexOf(':');
    if (sep < 0) continue;
    const key = line.slice(0, sep).trim();
    const val = line.slice(sep + 1).trim();
    fields[key] = val.replace(/^["']|["']$/g, '');
  }
  return { fields, body };
}

function parseBracketList(value?: string): string[] {
  if (!value) return [];
  const trimmed = value.trim();
  if (!trimmed.startsWith('[') || !trimmed.endsWith(']')) {
    return trimmed ? [trimmed] : [];
  }
  return trimmed
    .slice(1, -1)
    .split(',')
    .map((s) => s.trim().replace(/^["']|["']$/g, ''))
    .filter(Boolean);
}

function extractFirstParagraph(markdown: string): string {
  const lines = markdown.split('\n');
  let inSummary = false;
  const paragraph: string[] = [];

  for (const line of lines) {
    const trimmed = line.trim();
    if (/^##\s+Summary\b/i.test(trimmed)) {
      inSummary = true;
      continue;
    }
    if (inSummary && /^##\s+/.test(trimmed)) {
      break;
    }
    if (!inSummary && /^#/.test(trimmed)) continue;
    if (!inSummary && (trimmed.startsWith('|') || trimmed.startsWith('---'))) continue;

    if (trimmed === '') {
      if (paragraph.length > 0) break;
      continue;
    }
    if (trimmed.startsWith('```')) break;
    paragraph.push(trimmed);
  }

  const cleaned = paragraph
    .join(' ')
    .replace(/\[(measured|ours|up|hf|est|web)(?::[^\]]*)?\]\s*/g, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();

  if (cleaned.length <= 165) return cleaned;
  const cut = cleaned.slice(0, 165);
  const lastSpace = cut.lastIndexOf(' ');
  return `${(lastSpace > 90 ? cut.slice(0, lastSpace) : cut).replace(/[,;:\-–—]+$/, '')}…`;
}

function extractTitle(markdown: string, fallback: string): string {
  const match = markdown.match(/^#\s+(.+)$/m);
  return match ? match[1].trim() : fallback;
}

let cachedRfcs: RfcDocument[] | null = null;

export function getAllRfcs(): RfcDocument[] {
  if (cachedRfcs) return cachedRfcs;
  const rfcsDir = path.join(REPO_ROOT, 'rfcs');
  const files = fs
    .readdirSync(rfcsDir)
    .filter((f) => /^\d{4}-[a-z0-9-]+\.md$/.test(f) && f !== '0000-template.md')
    .sort();

  const docs: RfcDocument[] = files.map((fileName) => {
    const fullPath = path.join(rfcsDir, fileName);
    const raw = fs.readFileSync(fullPath, 'utf-8');
    const { fields, body } = parseSimpleFrontMatter(raw);
    const slug = fileName.replace(/\.md$/, '');
    const num = fields['rfc'] || fileName.slice(0, 4);

    return {
      slug,
      fileName,
      relPath: `rfcs/${fileName}`,
      frontMatter: {
        rfc: num,
        title: fields['title'] || extractTitle(body, slug),
        status: fields['status'] || 'draft',
        authors: parseBracketList(fields['authors']),
        created: fields['created'] || '',
        updated: fields['updated'] || '',
        dependsOn: parseBracketList(fields['depends-on']),
        supersedes: parseBracketList(fields['supersedes']),
        milestone: fields['milestone'] || 'M0',
        upstreamPin: fields['upstream-pin'] || '',
      },
      summary: extractFirstParagraph(body),
      body,
      dependents: [],
    };
  });

  // Wire reverse dependencies
  const byNumber = new Map(docs.map((d) => [d.frontMatter.rfc, d]));
  for (const doc of docs) {
    for (const dep of doc.frontMatter.dependsOn) {
      const target = byNumber.get(dep);
      if (target) {
        target.dependents.push(doc.frontMatter.rfc);
      }
    }
  }

  cachedRfcs = docs;
  return docs;
}

export function getAllResearchNotes(): ResearchDocument[] {
  const dir = path.join(REPO_ROOT, 'docs', 'research');
  const files = fs
    .readdirSync(dir)
    .filter((f) => f.endsWith('.md'))
    .sort();

  return files.map((fileName, idx) => {
    const fullPath = path.join(dir, fileName);
    const body = fs.readFileSync(fullPath, 'utf-8');
    const slug = fileName.replace(/\.md$/, '');
    const orderMatch = slug.match(/^(\d+)/);
    return {
      slug,
      order: orderMatch ? Number(orderMatch[1]) : idx + 1,
      title: extractTitle(body, slug),
      summary: extractFirstParagraph(body),
      relPath: `docs/research/${fileName}`,
      body,
    };
  });
}

export async function getSpecDocument(): Promise<{ title: string; rendered: RenderedMarkdown }> {
  const relPath = 'docs/SPEC.md';
  const raw = fs.readFileSync(path.join(REPO_ROOT, relPath), 'utf-8');
  const title = extractTitle(raw, 'NemoFlash: Technical Specification');
  const rendered = await renderMarkdown(raw, { sourceRelPath: relPath, stripLeadingH1: true });
  return { title, rendered };
}

export async function getRoadmapDocument(): Promise<{ title: string; rendered: RenderedMarkdown }> {
  const relPath = 'docs/ROADMAP.md';
  const raw = fs.readFileSync(path.join(REPO_ROOT, relPath), 'utf-8');
  const title = extractTitle(raw, 'Roadmap');
  const rendered = await renderMarkdown(raw, { sourceRelPath: relPath, stripLeadingH1: true });
  return { title, rendered };
}

/**
 * Discover the flagship Technical Blog Post from the repository once blog-author lands it.
 *
 * Supported drop-in paths (checked in order):
 *   1. process.env.BLOG_POST_PATH (relative to repo root)
 *   2. docs/blog/proving-nemotron-3-ultra.md
 *   3. docs/blog/nemotron-3-ultra.md
 *   4. docs/blog/index.md
 *   5. First .md file in docs/blog/
 *   6. BLOG.md at repo root
 *   7. Fallback: website/src/content/blog-placeholder.md
 */
export function getBlogDocument(): BlogDocument {
  const candidates: string[] = [];
  if (process.env.BLOG_POST_PATH) {
    candidates.push(path.resolve(REPO_ROOT, process.env.BLOG_POST_PATH));
  }
  candidates.push(
    path.join(REPO_ROOT, 'docs', 'blog', 'proving-nemotron-3-ultra.md'),
    path.join(REPO_ROOT, 'docs', 'blog', 'nemotron-3-ultra.md'),
    path.join(REPO_ROOT, 'docs', 'blog', 'index.md'),
  );

  const blogDir = path.join(REPO_ROOT, 'docs', 'blog');
  if (fs.existsSync(blogDir) && fs.statSync(blogDir).isDirectory()) {
    for (const f of fs.readdirSync(blogDir).sort()) {
      if (f.endsWith('.md') && f.toLowerCase() !== 'readme.md') {
        candidates.push(path.join(blogDir, f));
      }
    }
  }
  candidates.push(path.join(REPO_ROOT, 'BLOG.md'));

  for (const candidate of candidates) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      const raw = fs.readFileSync(candidate, 'utf-8');
      const { fields, body } = parseSimpleFrontMatter(raw);
      const relPath = path.relative(REPO_ROOT, candidate).split(path.sep).join('/');
      return {
        title: fields['title'] || extractTitle(body, 'Proving Nemotron 3 Ultra 550B-A55B with FlashProve'),
        subtitle:
          fields['subtitle'] ||
          fields['description'] ||
          'Zero-knowledge proofs of inference for a 550B hybrid Mamba-2 and Latent-MoE model on 8×H200 GPUs.',
        date: fields['date'] || '2026-12-28',
        authors: parseBracketList(fields['authors']).length
          ? parseBracketList(fields['authors'])
          : ['Lucid Computing'],
        isDraftPlaceholder: false,
        sourceLabel: relPath,
        relPath,
        body,
      };
    }
  }

  const placeholderPath = path.join(WEBSITE_ROOT, 'src', 'content', 'blog-placeholder.md');
  const raw = fs.readFileSync(placeholderPath, 'utf-8');
  const { fields, body } = parseSimpleFrontMatter(raw);
  return {
    title: fields['title'] || 'Proving Inference on NVIDIA Nemotron 3 Ultra 550B-A55B',
    subtitle:
      fields['subtitle'] ||
      'How Lucid Computing extended Anthropic’s FlashProve across five architectural limits, rescaled 0.27% of expert neurons reversibly, and produced 18.4 MB verifiable proofs on 8×H200 GPUs.',
    date: fields['date'] || '2026-12-28',
    authors: parseBracketList(fields['authors']).length
      ? parseBracketList(fields['authors'])
      : ['Lucid Computing Research'],
    isDraftPlaceholder: true,
    sourceLabel: 'website/src/content/blog-placeholder.md',
    relPath: 'website/src/content/blog-placeholder.md',
    body,
  };
}
