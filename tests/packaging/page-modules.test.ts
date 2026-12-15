// The page loads every module it imports: starting from the scripts index.html names, each
// relative import (in the page's URL space, where `/shared/...` is src/shared/) is a STATIC_FILES
// entry, served from the file the import means, and no page or shared file the page could reach
// is left out.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import type { AddressInfo } from 'node:net';
import { join, posix } from 'node:path';

import { createHttpServer } from '../../src/server/http/http-server.ts';
import { ROOT } from '../support/helpers.ts';

const read = (file: string) => readFileSync(join(ROOT, file), 'utf8');
// The `.ts` lines of STATIC_FILES in static-files.ts: url -> file.
const SERVED = new Map([...read('src/server/http/static-files.ts').matchAll(/^\s*'(\/[^']+\.ts)': \['([^']+)', '[^']+'\],$/gm)]
  .map(([, url, file]) => [url, file]));
// A URL's file, as tsconfig's rootDirs (src/page, then src) resolve it.
const fileOf = (url: string) => [`src/page${url}`, `src${url}`].find(file => existsSync(join(ROOT, file)));
const IMPORT = /(?:\bfrom|\bimport)\s*\(?\s*['"](\.{1,2}\/[^'"]+|\/[^'"]+)['"]/g;

function reachable(): Map<string, string> {
  const entries = [...read('src/page/index.html').matchAll(/<script[^>]*\ssrc="(\/[^"]+\.ts)"/g)].map(match => match[1]);
  assert.ok(entries.includes('/app.ts'), 'index.html loads /app.ts');
  const found = new Map<string, string>();
  const queue = entries.map(url => ({ url, from: 'index.html' }));
  while (queue.length) {
    const { url, from } = queue.shift();
    if (found.has(url)) continue;
    found.set(url, from);
    const file = fileOf(url);
    assert.ok(file, `${from} imports ${url}, which is no file under src/page or src`);
    const source = read(file).replace(/\/\*[\s\S]*?\*\/|^\s*\/\/.*$/gm, '');
    for (const [, spec] of source.matchAll(IMPORT)) {
      queue.push({ url: spec.startsWith('/') ? spec : posix.normalize(posix.join(posix.dirname(url), spec)), from: url });
    }
  }
  return found;
}

test('every module the page imports is in STATIC_FILES, served from the file the import means', () => {
  const missing = [];
  for (const [url, from] of reachable()) {
    if (!SERVED.has(url)) missing.push(`${url} (imported by ${from})`);
    else assert.equal(SERVED.get(url), fileOf(url), url);
  }
  assert.deepEqual(missing, []);
});

test('every .ts file STATIC_FILES lists exists and is one the page imports', () => {
  const found = reachable();
  for (const [url, file] of SERVED) {
    assert.ok(existsSync(join(ROOT, file)), `${url}: ${file}`);
    assert.ok(found.has(url), `${url} is served but nothing the page loads imports it`);
  }
});

test('the node serves each module the page imports', async () => {
  const server = createHttpServer({ on() {}, off() {}, state: () => ({}) });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const { port } = server.address() as AddressInfo;
    for (const url of reachable().keys()) {
      const res = await fetch(`http://127.0.0.1:${port}${url}`);
      assert.equal(res.status, 200, url);
      assert.equal(res.headers.get('content-type'), 'text/javascript; charset=utf-8', url);
      await res.arrayBuffer();
    }
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});
