// The pipeline's frames as a peer sends them: a 10-byte header (op, flags, the length of the JSON
// metadata, the length of the raw payload) and then both. The lengths come from the peer, so a
// reader must refuse one past its limit before it reads or allocates that much, and must refuse
// metadata that is not JSON rather than act on half of it.
import assert from 'node:assert/strict';
import test from 'node:test';

import { MAX_META_BYTES, OP_FORWARD, OP_OK, encodeFrame, readIrohFrame, writeIrohFrame } from '../../../src/server/pipeline/pipeline-wire.ts';
import { memoryStream } from '../../support/memory-stream.ts';

// MAX_PAYLOAD_BYTES in pipeline-wire.ts, which keeps it to itself.
const MAX_PAYLOAD_BYTES = 64 * 1024 * 1024;

// A header that claims `metaLength` and `payloadLength`, followed by `body`.
const header = (op: number, metaLength: number, payloadLength: number, body = Buffer.alloc(0)) => {
  const head = Buffer.alloc(10);
  head.writeUInt8(op, 0);
  head.writeUInt32BE(metaLength, 2);
  head.writeUInt32BE(payloadLength, 6);
  return Buffer.concat([head, body]);
};

test('a frame is read back as it was written: op, flags, metadata and payload', async () => {
  const payload = Buffer.from([1, 2, 3, 250]);
  const sent = memoryStream();
  await writeIrohFrame(sent.send, OP_FORWARD, { delta: 'héllo', n: 2 }, payload, 7);
  const frame = await readIrohFrame(memoryStream(sent.written()).recv);
  assert.deepEqual({ ...frame, payload: [...frame.payload] }, { op: OP_FORWARD, flags: 7, meta: { delta: 'héllo', n: 2 }, payload: [1, 2, 3, 250] });
  // A frame of no metadata and no payload is ten bytes, and reads as empty.
  const empty = encodeFrame(OP_OK);
  assert.equal(empty.length, 10);
  assert.deepEqual(await readIrohFrame(memoryStream(empty).recv), { op: OP_OK, flags: 0, meta: {}, payload: Buffer.alloc(0) });
});

test('metadata or a payload claimed past its limit is refused from the header alone', async () => {
  // Only the header is sent: a reader that trusted the length would wait for, or allocate, the rest.
  const tooMuchMeta = memoryStream(header(OP_FORWARD, MAX_META_BYTES + 1, 0));
  await assert.rejects(readIrohFrame(tooMuchMeta.recv), /metadata too large/);
  const tooMuchPayload = memoryStream(header(OP_FORWARD, 0, MAX_PAYLOAD_BYTES + 1));
  await assert.rejects(readIrohFrame(tooMuchPayload.recv), /payload too large/);
  const both = memoryStream(header(OP_FORWARD, 0xffffffff, 0xffffffff));
  await assert.rejects(readIrohFrame(both.recv), /too large/);
  // At the limit itself the frame is read.
  const meta = Buffer.from(JSON.stringify({ text: 'x'.repeat(MAX_META_BYTES - 11) }));
  assert.equal(meta.length, MAX_META_BYTES);
  assert.equal((await readIrohFrame(memoryStream(header(OP_FORWARD, meta.length, 0, meta)).recv)).meta.text.length, MAX_META_BYTES - 11);
});

test('metadata that is not JSON is refused, and so is a frame cut short', async () => {
  for (const text of ['{"messages": [', 'not json', '\u0000\u0001']) {
    const body = Buffer.from(text);
    await assert.rejects(readIrohFrame(memoryStream(header(OP_FORWARD, body.length, 0, body)).recv), /Malformed pipeline frame metadata JSON/);
  }
  // The header promises ten bytes of metadata and only four arrive.
  await assert.rejects(readIrohFrame(memoryStream(header(OP_FORWARD, 10, 0, Buffer.from('{"a"'))).recv), /ended early/);
  await assert.rejects(readIrohFrame(memoryStream(Buffer.from([OP_FORWARD, 0, 0])).recv), /ended early/);
});

test('a writer refuses to send metadata or a payload a reader would refuse', () => {
  assert.throws(() => encodeFrame(OP_FORWARD, { text: 'x'.repeat(MAX_META_BYTES) }), /metadata exceeds/);
  assert.throws(() => encodeFrame(OP_FORWARD, {}, Buffer.alloc(MAX_PAYLOAD_BYTES + 1)), /payload exceeds/);
});
