import { test } from 'node:test';
import assert from 'node:assert/strict';

import { joinDht } from '../../../src/server/network/dht.ts';
import { absent } from '../../support/requirements.ts';

// A port below 1024 is refused to anyone but root on a POSIX system, as Windows refuses the ports it
// keeps for itself; a node whose identity derives such a port still joins, on another one.
const asRoot = process.getuid?.() === 0;
test('a DHT port this user may not bind is given up for any free one', { skip: asRoot ? 'root may bind any port' : await absent('posix') }, async () => {
  const dht = await joinDht({ bootstrap: [], port: 1, places: () => [], onAddress: () => {} });
  assert.equal(typeof dht.stop, 'function');
  await dht.stop();
});
