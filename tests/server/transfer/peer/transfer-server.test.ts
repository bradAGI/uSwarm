// The seeder's side of a model transfer, sent what a hostile peer would send. A connected peer
// is authenticated but not trusted: it may ask for a model that is not shared, a file outside the
// shared folder, a piece past the end, an operation that does not exist, or more uploads than the
// seeder allows at once. Each must be refused with nothing read from disk beyond what is shared.
// The model files are real files on disk; only the QUIC stream is an in-memory pair, carrying the
// bytes as iroh's stream would (tests/server/transfer/model-transfers.test.ts runs it over iroh).
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';

import { TransferServer } from '../../../../src/server/transfer/peer/transfer-server.ts';
import { MAX_TRANSFER_REQUEST_BYTES, STATUS_ERROR, STATUS_OK } from '../../../../src/server/transfer/peer/transfer-protocol.ts';
import { scratchDir } from '../../../support/helpers.ts';
import { memoryStream } from '../../../support/memory-stream.ts';

const sha256 = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');

// One QUIC stream as the seeder sees it, and the seeder's one reply on it: its status and body.
function stream(request: Buffer | null, options = {}) {
  const side = memoryStream(request, options);
  return Object.assign(side, {
    reply() {
      const all = side.written();
      assert.ok(all.length >= 5, 'the seeder replied');
      const length = all.readUInt32BE(1);
      assert.equal(all.length, 5 + length, 'the reply is exactly one frame');
      return { status: all.readUInt8(0), body: all.subarray(5) };
    },
  });
}

// A request as a peer frames it: a 4-byte length, then JSON.
const framed = (body: unknown) => {
  const json = Buffer.from(typeof body === 'string' ? body : JSON.stringify(body));
  const header = Buffer.alloc(4);
  header.writeUInt32BE(json.length);
  return Buffer.concat([header, json]);
};

async function ask(server: TransferServer, resolve, request: Buffer) {
  const s = stream(request);
  await server.serveStream(s, resolve);
  return s.reply();
}

const refusal = async (server: TransferServer, resolve, request: Buffer, text: string) => {
  const { status, body } = await ask(server, resolve, request);
  assert.equal(status, STATUS_ERROR, `refused: ${text}`);
  assert.equal(body.toString('utf8'), text);
};

// A shared single file, a shared snapshot folder with a script beside its weights, and a secret
// file next to the folder that is not shared at all.
async function sharedModels() {
  const root = await scratchDir();
  const fileBytes = Buffer.from('GGUF'.padEnd(5000, 'x'));
  const filePath = join(root, 'model.gguf');
  await writeFile(filePath, fileBytes);
  const dirPath = join(root, 'snapshot');
  await mkdir(dirPath);
  await writeFile(join(dirPath, 'config.json'), JSON.stringify({ model_type: 'qwen2' }));
  await writeFile(join(dirPath, 'model.safetensors'), Buffer.alloc(3000, 7));
  await writeFile(join(dirPath, 'evil.py'), 'import os\n');
  await writeFile(join(root, 'secret.txt'), 'the owner\'s secret');
  const sources = {
    file: { kind: 'file', filePath, sha256: sha256(fileBytes) },
    dir: { kind: 'dir', dirPath, revision: 'r1' },
  };
  return { fileBytes, resolve: (modelId: string) => sources[modelId] ?? null };
}

test('a request that is empty, too long, not JSON or names no model is refused before anything is read', async () => {
  const server = new TransferServer();
  const { resolve } = await sharedModels();
  const zeroLength = Buffer.alloc(4);
  await refusal(server, resolve, zeroLength, 'Invalid transfer request');
  const tooLong = Buffer.alloc(4);
  tooLong.writeUInt32BE(MAX_TRANSFER_REQUEST_BYTES + 1);
  await refusal(server, resolve, tooLong, 'Invalid transfer request');
  await refusal(server, resolve, framed('{"model_id": '), 'Malformed transfer request');
  await refusal(server, resolve, framed('null'), 'Missing model_id');
  await refusal(server, resolve, framed({ op: 'manifest' }), 'Missing model_id');
  await refusal(server, resolve, framed({ op: 'manifest', model_id: 42 }), 'Missing model_id');
});

test('a model that is not shared here is refused, whatever the peer names', async () => {
  const server = new TransferServer();
  const { resolve } = await sharedModels();
  for (const modelId of ['unshared', '', '../file', 'secret.txt']) {
    await refusal(server, resolve, framed({ op: 'manifest', model_id: modelId }), 'Model file is not shared here');
  }
});

test('a shared file gives its manifest and exactly its pieces, and no piece outside them', async () => {
  const server = new TransferServer();
  const { resolve, fileBytes } = await sharedModels();
  const manifest = JSON.parse((await ask(server, resolve, framed({ op: 'manifest', model_id: 'file' }))).body.toString('utf8'));
  assert.equal(manifest.kind, 'file');
  assert.equal(manifest.sha256, sha256(fileBytes));
  assert.equal(manifest.size, fileBytes.length);
  // The pieces put together are the file, and each matches the digest the manifest gives it.
  const pieces = [];
  for (let index = 0; index < manifest.pieces.length; index++) {
    const { status, body } = await ask(server, resolve, framed({ op: 'piece', model_id: 'file', index }));
    assert.equal(status, STATUS_OK);
    assert.equal(sha256(body), manifest.pieces[index]);
    pieces.push(body);
  }
  assert.ok(Buffer.concat(pieces).equals(fileBytes));

  for (const index of [-1, manifest.pieces.length, 0.5, '0', null, Number.MAX_SAFE_INTEGER]) {
    await refusal(server, resolve, framed({ op: 'piece', model_id: 'file', index }), 'Piece index out of range');
  }
  for (const op of ['delete', 'list', undefined, '__proto__']) {
    await refusal(server, resolve, framed({ op, model_id: 'file' }), 'Unknown transfer operation');
  }
});

test('a shared folder lists only its safe files, and a peer cannot read a script in it or a file beside it', async () => {
  const server = new TransferServer();
  const { resolve } = await sharedModels();
  const manifest = JSON.parse((await ask(server, resolve, framed({ op: 'manifest', model_id: 'dir' }))).body.toString('utf8'));
  assert.deepEqual(manifest.files.map(file => file.name).sort(), ['config.json', 'model.safetensors']);

  for (const file of ['../secret.txt', '..\\secret.txt', '/etc/passwd', 'C:\\Windows\\win.ini', 'sub/model.safetensors', '.', '..', '']) {
    await refusal(server, resolve, framed({ op: 'piece', model_id: 'dir', file, index: 0 }), 'Invalid snapshot file name');
  }
  // A script is not a file the bundle may hold, even though it lies in the shared folder.
  await refusal(server, resolve, framed({ op: 'piece', model_id: 'dir', file: 'evil.py', index: 0 }), 'Invalid snapshot file name');
  // A safe name that the manifest does not list, and a piece past a listed file's end.
  await refusal(server, resolve, framed({ op: 'piece', model_id: 'dir', file: 'tokenizer.json', index: 0 }), 'Snapshot piece out of range');
  const weights = manifest.files.find(file => file.name === 'model.safetensors');
  await refusal(server, resolve, framed({ op: 'piece', model_id: 'dir', file: 'model.safetensors', index: weights.pieces.length }), 'Snapshot piece out of range');
  await refusal(server, resolve, framed({ op: 'piece', model_id: 'dir', file: 42, index: 0 }), 'Invalid snapshot file name');

  const { status, body } = await ask(server, resolve, framed({ op: 'piece', model_id: 'dir', file: 'model.safetensors', index: 0 }));
  assert.equal(status, STATUS_OK);
  assert.ok(body.equals(Buffer.alloc(3000, 7)));
});

test('a file changed since it was fingerprinted is not served as the model', async () => {
  const server = new TransferServer();
  const { resolve } = await sharedModels();
  const source = resolve('file');
  await writeFile(source.filePath, Buffer.from('GGUF'.padEnd(5000, 'y')));
  await refusal(server, resolve, framed({ op: 'manifest', model_id: 'file' }), 'Transfer failed');
  await refusal(server, resolve, framed({ op: 'piece', model_id: 'file', index: 0 }), 'Transfer failed');
});

test('past eight uploads at once a ninth is refused, and one is taken again as soon as one ends', async () => {
  const server = new TransferServer();
  const { resolve } = await sharedModels();
  // Eight peers open a stream each and say nothing yet.
  const silent = Array.from({ length: 8 }, () => stream(framed({ op: 'manifest', model_id: 'file' }), { hold: true }));
  const serving = silent.map(s => server.serveStream(s, resolve));
  await new Promise(resolve => setImmediate(resolve));
  await refusal(server, resolve, framed({ op: 'manifest', model_id: 'file' }), 'Too many model file transfers in progress');

  // One of them sends its request and is answered; the slot it held is free again.
  silent[0].release();
  await serving[0];
  assert.equal(silent[0].reply().status, STATUS_OK);
  assert.equal((await ask(server, resolve, framed({ op: 'manifest', model_id: 'file' }))).status, STATUS_OK);

  for (const s of silent.slice(1)) s.release();
  await Promise.all(serving);
  for (const s of silent) assert.ok(s.stopped, 'every stream is stopped once answered');
});

test('stopping every upload resets the streams in flight', async () => {
  const server = new TransferServer();
  const { resolve } = await sharedModels();
  const resets = [];
  const s = stream(framed({ op: 'manifest', model_id: 'file' }), { hold: true });
  s.send.reset = async () => { resets.push('send'); };
  s.recv.stop = async () => { resets.push('recv'); };
  const serving = server.serveStream(s, resolve);
  await new Promise(resolve => setImmediate(resolve));
  server.abortAll();
  assert.deepEqual(resets.sort(), ['recv', 'send']);
  s.release();
  await serving;
});
