// Generates THIRD_PARTY_NOTICES.txt from package-lock.json and installed node_modules licenses.
// Run: node scripts/generate-notices.ts
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const lock = JSON.parse(readFileSync(join(ROOT, 'package-lock.json'), 'utf8'));
const packages: Record<string, any> = lock.packages ?? {};

const LICENSE_FILES = /^license(?:\.(?:md|txt))?$/i;

function readLicenseText(pkgPath: string): string | null {
  const full = join(ROOT, pkgPath);
  if (!existsSync(full)) return null;
  try {
    const match = readdirSync(full).find(f => LICENSE_FILES.test(f));
    if (!match) return null;
    const raw = readFileSync(join(full, match), 'utf8').trim();
    return raw ? raw.replace(/\r\n/g, '\n') : null;
  } catch {
    return null;
  }
}

const runtimeEntries = Object.entries(packages)
  .filter(([path, info]) => path.startsWith('node_modules/') && !info.dev)
  .map(([path, info]) => {
    const name = info.name ?? path.replace(/^.*node_modules\//, '');
    const version = info.version ?? 'unknown';
    const license = typeof info.license === 'string'
      ? info.license
      : Array.isArray(info.licenses)
        ? info.licenses.map((l: any) => l.type ?? l).join(', ')
        : 'UNKNOWN';
    return { path, name, version, license };
  });

// Deduplicate by name@version, keeping shortest path (canonical copy).
const byKey = new Map<string, { path: string; name: string; version: string; license: string }>();
for (const entry of runtimeEntries) {
  const key = `${entry.name}@${entry.version}`;
  const prev = byKey.get(key);
  if (!prev || entry.path.length < prev.path.length) byKey.set(key, entry);
}

const sorted = [...byKey.values()].sort((a, b) => a.name.localeCompare(b.name) || a.version.localeCompare(b.version));

const lines: string[] = [
  'THIRD-PARTY SOFTWARE NOTICES AND INFORMATION',
  '============================================',
  '',
  'µSwarm incorporates the following third-party open-source runtime packages (excluding',
  'development-only build/test tools). The desktop application also bundles the Electron',
  'runtime (MIT License, Copyright (c) Electron contributors / GitHub Inc., with Chromium',
  'and Node.js notices included inside the Electron distribution).',
  '',
  `Generated from package-lock.json (${sorted.length} runtime packages).`,
  '',
  'SUMMARY',
  '-------',
  ...sorted.map(p => `- ${p.name} (${p.version}) — ${p.license}`),
  '',
  'FULL NOTICES',
  '------------',
];

for (const pkg of sorted) {
  lines.push('');
  lines.push(`========================================================================`);
  lines.push(`${pkg.name} ${pkg.version} (${pkg.license})`);
  lines.push(`========================================================================`);
  const text = readLicenseText(pkg.path);
  if (text) lines.push(text);
  else lines.push(`License: ${pkg.license} (no LICENSE file shipped in package archive).`);
}

lines.push('');
const outPath = join(ROOT, 'THIRD_PARTY_NOTICES.txt');
writeFileSync(outPath, lines.join('\n'), 'utf8');
process.stdout.write(`Wrote ${outPath} (${sorted.length} runtime packages)\n`);
