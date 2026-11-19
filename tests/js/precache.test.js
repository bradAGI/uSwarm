import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';

const read = name => readFileSync(new URL(`../../${name}`, import.meta.url), 'utf8');

test('the service worker precaches every script and wasm file the app loads', () => {
  const page = read('index.html');
  const precache = read('sw.js').match(/const PRECACHE = \[(.*?)\];/s)[1];

  const needed = [
    // Modules and workers the page reaches only through other modules count too.
    ...readdirSync(new URL('../../lib', import.meta.url)).map(name => `lib/${name}`),
    ...[...page.matchAll(/^import .* from '\.\/(.+?)';$/gm)].map(m => m[1]),
    ...[...page.matchAll(/'\.\/(vendor\/.+?\.wasm)'/g)].map(m => m[1]),
    page.match(/const WLLAMA_URL = '\.\/(.+?)';/)[1],
    page.match(/const WEBTORRENT_URL = '(.+?)';/)[1],
  ];
  assert.ok(needed.length >= 9, `expected to find the app's imports, found ${needed.length}`);
  for (const asset of needed) assert.ok(precache.includes(`'${asset}'`), `${asset} is not precached`);
});
