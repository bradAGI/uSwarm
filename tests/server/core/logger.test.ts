// The node's log: levels, text and JSON lines, fields, and one logger per node in one process.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setImmediate as tick } from 'node:timers/promises';

import { LogRing, createLogger, log, recordingLogger, runWithLogger } from '../../../src/server/core/logger.ts';

const capture = (options = {}) => {
  const lines: string[] = [];
  return { lines, logger: createLogger({ write: line => lines.push(line), ...options }) };
};

test('a logger writes the lines at its level and above, and nothing below', () => {
  const { lines, logger } = capture({ level: 'warn' });
  logger.debug('[x] debug');
  logger.info('[x] info');
  logger.warn('[x] warn');
  logger.error('[x] error');
  assert.deepEqual(lines, ['warn [x] warn\n', 'error [x] error\n']);
});

test('a text line reads as console would write it, with its fields after', () => {
  const { lines, logger } = capture();
  logger.child({ request_id: 'r-1' }).info('[http] answered', 3, 'times');
  assert.deepEqual(lines, ['info [http] answered 3 times request_id=r-1\n']);
});

test('a JSON line carries the time, the level, the scope, the message, the fields and the error apart', () => {
  const { lines, logger } = capture({ format: 'json', level: 'debug' });
  const failure = Object.assign(new Error('refused'), { code: 'ECONNREFUSED' });
  logger.child({ request_id: 'r-2' }).error('[p2p] dial failed:', failure);
  const line = JSON.parse(lines[0]);
  assert.equal(lines[0].endsWith('\n') && lines[0].indexOf('\n'), lines[0].length - 1, 'one line');
  assert.match(line.time, /^\d{4}-\d\d-\d\dT/);
  assert.equal(line.level, 'error');
  assert.equal(line.scope, 'p2p');
  assert.equal(line.msg, 'dial failed: refused');
  assert.equal(line.request_id, 'r-2');
  assert.equal(line.err.message, 'refused');
  assert.equal(line.err.code, 'ECONNREFUSED');
  assert.match(line.err.stack, /refused/);
});

test('levels and formats outside the lists are refused', () => {
  assert.throws(() => createLogger({ level: 'loud' as any }), TypeError);
  assert.throws(() => createLogger({ format: 'xml' as any }), TypeError);
});

test('log writes through the logger of the node whose work it is part of, timers included', async () => {
  const a = capture();
  const b = capture();
  await Promise.all([
    runWithLogger(a.logger, async () => {
      await tick();
      log.warn('[a] one');
    }),
    runWithLogger(b.logger, async () => {
      setTimeout(() => log.warn('[b] two'), 1);
      await new Promise(resolve => setTimeout(resolve, 5));
    }),
  ]);
  assert.deepEqual(a.lines, ['warn [a] one\n']);
  assert.deepEqual(b.lines, ['warn [b] two\n']);
});

test('a recording logger keeps the lines it writes, with their fields, at its own level, and the ring keeps the newest', () => {
  const written = [];
  const ring = new LogRing(3);
  const logger = recordingLogger(createLogger({ level: 'info', write: line => written.push(line) }), ring);
  logger.debug('[p2p] not kept');
  logger.info('[p2p] hello', 7);
  logger.child({ request_id: 'r1' }).warn('slow');
  logger.error(new Error('boom'));
  logger.info('fourth');
  assert.equal(written.length, 4, 'every line still reaches the logger it wraps');
  assert.deepEqual(ring.recent().map(line => [line.level, line.text]), [['warn', 'slow request_id=r1'], ['error', ring.recent()[1].text], ['info', 'fourth']]);
  assert.match(ring.recent()[1].text, /^Error: boom/);
  assert.deepEqual(ring.recent({ level: 'warn' }).map(line => line.level), ['warn', 'error']);
  assert.deepEqual(ring.recent({ limit: 1 }).map(line => line.text), ['fourth']);
  assert.ok(ring.recent().every(line => Number.isSafeInteger(line.time)));
});
