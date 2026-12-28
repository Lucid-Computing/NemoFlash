import path from 'node:path';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeSlug from 'rehype-slug';
import rehypeAutolinkHeadings from 'rehype-autolink-headings';
import rehypeKatex from 'rehype-katex';
import rehypeShiki from '@shikijs/rehype';
import rehypeStringify from 'rehype-stringify';
import { visit } from 'unist-util-visit';
import { toString as hastToString } from 'hast-util-to-string';
import GithubSlugger from 'github-slugger';
import type { Root, Element, Text } from 'hast';
import { SITE_CONFIG } from '../config/site';
import { withBase } from './paths';

export interface TocHeading {
  depth: number;
  slug: string;
  text: string;
}

export interface RenderedMarkdown {
  html: string;
  headings: TocHeading[];
  readingMinutes: number;
  wordCount: number;
}

export interface RenderOptions {
  /** Repo-relative path of the source Markdown file, e.g. 'rfcs/0018-reversible-ultra-ingest.md' */
  sourceRelPath?: string;
  /** Strip the first H1 heading if the page template renders the title in its own masthead */
  stripLeadingH1?: boolean;
}

const EVIDENCE_TAGS: Record<string, { cls: string; title: string }> = {
  measured: { cls: 'ev-tag ev-measured', title: 'Measured from an actual run with recorded logs' },
  ours: { cls: 'ev-tag ev-ours', title: 'Computed by a tool or test in the NemoFlash repository' },
  up: { cls: 'ev-tag ev-up', title: 'Documented in upstream FlashProve at pinned commit c0b9013' },
  hf: { cls: 'ev-tag ev-hf', title: 'Read from pinned Hugging Face checkpoint files (rev 77df655)' },
  est: { cls: 'ev-tag ev-est', title: 'Extrapolated estimate with explicit assumptions' },
  web: { cls: 'ev-tag ev-web', title: 'Secondary public source' },
};

const TAG_REGEX = /\[(measured|ours|up|hf|est|web)\]/g;

/**
 * Resolve a relative Markdown link inside a repo doc (e.g. `../docs/SPEC.md` or `0008-numerics-calibration.md`)
 * into either an internal web route on this site or a direct GitHub link for source/config files.
 */
function resolveRepoLink(href: string, sourceRelPath?: string): string {
  if (!href || /^(https?:|mailto:|tel:|#)/i.test(href)) {
    return href;
  }
  if (href.startsWith('/')) {
    return withBase(href);
  }
  if (!sourceRelPath) {
    return href;
  }

  const [rawTarget, hash] = href.split('#');
  const anchor = hash ? `#${hash}` : '';
  if (!rawTarget) return anchor;

  const baseDir = path.posix.dirname(sourceRelPath);
  const resolved = path.posix.normalize(path.posix.join(baseDir, rawTarget));

  if (resolved === 'docs/SPEC.md') {
    return `${withBase('/spec/')}${anchor}`;
  }
  if (resolved === 'docs/ROADMAP.md') {
    return `${withBase('/roadmap/')}${anchor}`;
  }
  if (resolved === 'rfcs/README.md' || resolved === 'rfcs') {
    return `${withBase('/rfcs/')}${anchor}`;
  }
  if (resolved === 'docs/research' || resolved === 'docs/research/') {
    return `${withBase('/research/')}${anchor}`;
  }
  const rfcMatch = resolved.match(/^rfcs\/(\d{4}-[a-z0-9-]+)\.md$/);
  if (rfcMatch && rfcMatch[1] !== '0000-template') {
    return `${withBase(`/rfcs/${rfcMatch[1]}/`)}${anchor}`;
  }
  const researchMatch = resolved.match(/^docs\/research\/([a-z0-9-]+)\.md$/);
  if (researchMatch) {
    return `${withBase(`/research/${researchMatch[1]}/`)}${anchor}`;
  }

  // Non-site repo artifacts (configs/, tools/, eval/, fork/, etc.) link to GitHub
  return `${SITE_CONFIG.repoUrl}/blob/main/${resolved}${anchor}`;
}

function rehypeRepoLinks(sourceRelPath?: string) {
  return () => (tree: Root) => {
    visit(tree, 'element', (node: Element) => {
      if (node.tagName === 'a' && typeof node.properties?.href === 'string') {
        const original = node.properties.href;
        const rewritten = resolveRepoLink(original, sourceRelPath);
        node.properties.href = rewritten;
        if (/^https?:\/\//i.test(rewritten)) {
          node.properties.target = '_blank';
          node.properties.rel = ['noopener', 'noreferrer'];
        }
      }
    });
  };
}

function rehypeEvidenceBadges() {
  return () => (tree: Root) => {
    visit(tree, 'element', (node: Element) => {
      if (['code', 'pre', 'script', 'style'].includes(node.tagName)) return;
      if (!node.children || node.children.length === 0) return;

      const nextChildren: Element['children'] = [];
      for (const child of node.children) {
        if (child.type !== 'text' || !TAG_REGEX.test(child.value)) {
          nextChildren.push(child);
          continue;
        }
        TAG_REGEX.lastIndex = 0;
        const text = child.value;
        let lastIndex = 0;
        let match: RegExpExecArray | null;
        while ((match = TAG_REGEX.exec(text)) !== null) {
          if (match.index > lastIndex) {
            nextChildren.push({ type: 'text', value: text.slice(lastIndex, match.index) } as Text);
          }
          const tagKey = match[1];
          const spec = EVIDENCE_TAGS[tagKey];
          if (spec) {
            nextChildren.push({
              type: 'element',
              tagName: 'span',
              properties: {
                className: spec.cls.split(' '),
                title: spec.title,
              },
              children: [{ type: 'text', value: tagKey }],
            } as Element);
          }
          lastIndex = match.index + match[0].length;
        }
        if (lastIndex < text.length) {
          nextChildren.push({ type: 'text', value: text.slice(lastIndex) } as Text);
        }
      }
      node.children = nextChildren;
    });
  };
}

function rehypeWrapTables() {
  return () => (tree: Root) => {
    visit(tree, 'element', (node: Element, index, parent) => {
      if (node.tagName === 'table' && parent && typeof index === 'number') {
        if (
          parent.type === 'element' &&
          Array.isArray(parent.properties?.className) &&
          parent.properties.className.includes('table-scroll')
        ) {
          return;
        }
        parent.children[index] = {
          type: 'element',
          tagName: 'div',
          properties: { className: ['table-scroll'] },
          children: [node],
        };
      }
    });
  };
}

function rehypeStripFirstH1() {
  return () => (tree: Root) => {
    const idx = tree.children.findIndex(
      (child) => child.type === 'element' && child.tagName === 'h1',
    );
    if (idx !== -1) {
      tree.children.splice(idx, 1);
    }
  };
}

function rehypeCollectHeadings(headings: TocHeading[]) {
  return () => (tree: Root) => {
    const slugger = new GithubSlugger();
    visit(tree, 'element', (node: Element) => {
      if (node.tagName === 'h2' || node.tagName === 'h3') {
        const depth = node.tagName === 'h2' ? 2 : 3;
        const text = hastToString(node).replace(/^#\s*/, '').trim();
        const slug =
          typeof node.properties?.id === 'string' && node.properties.id
            ? node.properties.id
            : slugger.slug(text);
        if (text) {
          headings.push({ depth, slug, text });
        }
      }
    });
  };
}

/**
 * Normalize standalone single-line `$$...$$` display-math lines into multiline fenced
 * `$$\n...\n$$` blocks (outside code fences) so remark-math v6 parses them as block
 * display math rather than inline math.
 */
function normalizeSingleLineDisplayMath(markdown: string): string {
  const lines = markdown.split('\n');
  let inFence = false;
  const out: string[] = [];
  for (const line of lines) {
    if (/^\s*```/.test(line)) {
      inFence = !inFence;
      out.push(line);
      continue;
    }
    if (!inFence) {
      const m = line.match(/^\s*\$\$([^\n]+?)\$\$\s*$/);
      if (m && m[1].trim().length > 0) {
        out.push('$$', m[1].trim(), '$$');
        continue;
      }
    }
    out.push(line);
  }
  return out.join('\n');
}

export async function renderMarkdown(
  rawMarkdown: string,
  options: RenderOptions = {},
): Promise<RenderedMarkdown> {
  const normalizedMarkdown = normalizeSingleLineDisplayMath(rawMarkdown);
  const headings: TocHeading[] = [];
  const words = normalizedMarkdown
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/[#*_`[\]()>|]/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean).length;
  const readingMinutes = Math.max(1, Math.round(words / 225));

  const processor = unified()
    .use(remarkParse)
    .use(remarkGfm)
    .use(remarkMath)
    .use(remarkRehype, { allowDangerousHtml: true })
    .use(rehypeKatex)
    .use(rehypeShiki, {
      themes: {
        light: 'github-light',
        dark: 'github-dark-default',
      },
      defaultColor: false,
      fallbackLanguage: 'text',
    })
    .use(rehypeSlug);

  if (options.stripLeadingH1) {
    processor.use(rehypeStripFirstH1());
  }

  processor
    .use(rehypeCollectHeadings(headings))
    .use(rehypeAutolinkHeadings, {
      behavior: 'append',
      properties: {
        className: ['heading-anchor'],
        ariaLabel: 'Link to section',
      },
      content: { type: 'text', value: '#' },
    })
    .use(rehypeRepoLinks(options.sourceRelPath))
    .use(rehypeEvidenceBadges())
    .use(rehypeWrapTables())
    .use(rehypeStringify, { allowDangerousHtml: true });

  const file = await processor.process(normalizedMarkdown);
  return {
    html: String(file),
    headings,
    readingMinutes,
    wordCount: words,
  };
}
