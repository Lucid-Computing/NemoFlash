/**
 * Base-path aware URL helpers so the site works identically on:
 *   - https://lucid-computing.github.io/NemoFlash/  (BASE_PATH=/NemoFlash/)
 *   - https://custom-domain.example/                 (BASE_PATH=/)
 */

export function getBasePath(): string {
  const raw = import.meta.env.BASE_URL || '/';
  return raw.endsWith('/') ? raw : `${raw}/`;
}

export function withBase(path: string): string {
  if (!path) return getBasePath();
  if (/^(https?:|mailto:|tel:|#)/i.test(path)) {
    return path;
  }
  const base = getBasePath();
  const cleaned = path.replace(/^\/+/, '');
  return `${base}${cleaned}`;
}

export function isActivePath(currentPathname: string, targetPath: string): boolean {
  const norm = (p: string) => {
    const base = getBasePath();
    let out = p;
    if (base !== '/' && out.startsWith(base)) {
      out = '/' + out.slice(base.length);
    }
    return out.replace(/\/+$/, '') || '/';
  };
  const current = norm(currentPathname);
  const target = norm(targetPath);
  if (target === '/') return current === '/';
  return current === target || current.startsWith(`${target}/`);
}
