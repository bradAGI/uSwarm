import { test } from 'node:test';
import assert from 'node:assert/strict';

import { isLoopbackAddress } from '../../../src/server/system/is-loopback-address.ts';

test('isLoopbackAddress takes every spelling of this machine', () => {
  const loopback = [
    '127.0.0.1', '127.8.9.10', '127.255.255.255', 'localhost', 'LOCALHOST',
    '::1', '[::1]', '0:0:0:0:0:0:0:1', '0000:0000:0000:0000:0000:0000:0000:0001',
    '::ffff:127.0.0.1', '[::ffff:127.0.0.1]', '::FFFF:127.1.2.3', '0:0:0:0:0:ffff:127.0.0.1',
    '::ffff:7f00:1', '[::ffff:7f00:1]', '::ffff:7fff:ffff',
  ];
  for (const address of loopback) assert.equal(isLoopbackAddress(address), true, address);
});

test('isLoopbackAddress refuses everything else', () => {
  const others = [
    '0.0.0.0', '::', '[::]', '::0', '192.168.1.5', '172.17.0.1', '10.0.0.1',
    '::ffff:10.0.0.1', '::ffff:a00:1', '::ffff:0.0.0.0',
    '127.0.0.1.evil', '127.evil', '127.0.0.256', '127.0.0', '1270.0.0.1', 'evil127.0.0.1',
    'localhost.evil', 'mylocalhost', '[localhost', '::2', '::1:1', 'fe80::1',
    '', undefined, null,
  ];
  for (const address of others) assert.equal(isLoopbackAddress(address), false, String(address));
});

test('isLoopbackAddress reads the hostname a URL gives', () => {
  for (const url of ['http://localhost:8000/', 'http://127.0.0.1/', 'http://[::1]:9/', 'http://[::ffff:127.0.0.1]/']) {
    assert.equal(isLoopbackAddress(new URL(url).hostname), true, url);
  }
  for (const url of ['http://0.0.0.0/', 'http://[::ffff:10.0.0.1]/', 'http://127.0.0.1.nip.io/']) {
    assert.equal(isLoopbackAddress(new URL(url).hostname), false, url);
  }
});
