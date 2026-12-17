// The checks a downloaded model passes before it is moved into the models folder. The manifest it
// is held to comes from the peer that seeded it, so a hostile seeder controls the names, sizes and
// digests it lists and the bytes it sends: what the checks refuse is what such a seeder cannot slip
// past them. Real files on disk throughout.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readdir, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';

import { dirMatchesManifest, fileMatchesSha, validateSafetensorsHeader, verifyBundleFiles } from '../../../../src/server/transfer/peer/download-verification.ts';
import { scratchDir } from '../../../support/helpers.ts';

const sha256 = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');

// A safetensors file whose header (a little-endian u64 length, then JSON) says `header`, of `declared` length.
function safetensors(header: string, declared = Buffer.byteLength(header), tail = Buffer.alloc(8)) {
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(declared));
  return Buffer.concat([length, Buffer.from(header), tail]);
}

async function written(dir: string, name: string, bytes: Buffer) {
  await writeFile(join(dir, name), bytes);
  return { name, size: bytes.length, sha256: sha256(bytes) };
}

test('a safetensors header is read only when its length is sane and it is one JSON object', async () => {
  const dir = await scratchDir();
  const check = async (bytes: Buffer) => {
    const path = join(dir, 'model.safetensors');
    await writeFile(path, bytes);
    return validateSafetensorsHeader(path, bytes.length);
  };
  await check(safetensors('{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}'));
  await assert.rejects(check(Buffer.alloc(4)), /too short/);
  // A length that runs past the file, past 16 MB, or of one byte or less, is refused before anything is read.
  await assert.rejects(check(safetensors('{}', 1_000_000)), /Invalid safetensors header length/);
  await assert.rejects(check(safetensors('{}', 17 * 1024 * 1024, Buffer.alloc(17 * 1024 * 1024))), /Invalid safetensors header length/);
  await assert.rejects(check(safetensors('{', 1)), /Invalid safetensors header length/);
  const huge = Buffer.alloc(16);
  huge.writeBigUInt64LE(2n ** 63n);
  await assert.rejects(check(huge), /Invalid safetensors header length/);
  // A header that is not a JSON object.
  await assert.rejects(check(safetensors('[1,2,3]')), /not a JSON object/);
  await assert.rejects(check(safetensors('null')), /not a JSON object/);
  await assert.rejects(check(safetensors('{"cut":')), SyntaxError);
});

test('a bundle whose file differs from its manifest in bytes or size is deleted, and its resume record with it', async () => {
  const base = await scratchDir();
  const partDir = join(base, 'part');
  await mkdir(partDir);
  const metaPath = join(base, 'resume.json');
  await writeFile(metaPath, '{}');
  const config = await written(partDir, 'config.json', Buffer.from('{"model_type":"qwen2"}'));
  const weights = await written(partDir, 'model.safetensors', safetensors('{}'));
  // The manifest lists other bytes for the weights than those that arrived.
  await assert.rejects(verifyBundleFiles([config, { ...weights, sha256: sha256(Buffer.from('other')) }], partDir, metaPath, null), /model\.safetensors failed SHA-256 verification/);
  await assert.rejects(stat(partDir), { code: 'ENOENT' });
  await assert.rejects(stat(metaPath), { code: 'ENOENT' });

  // A size that differs is refused the same way, before the file is hashed.
  await mkdir(partDir);
  const again = await written(partDir, 'config.json', Buffer.from('{"model_type":"qwen2"}'));
  await assert.rejects(verifyBundleFiles([{ ...again, size: again.size + 1 }], partDir, metaPath, null), /failed SHA-256 verification/);
  await assert.rejects(stat(partDir), { code: 'ENOENT' });
});

test('files whose digests match are still refused when they are not what their names say', async () => {
  const check = async (name: string, bytes: Buffer) => {
    const partDir = await scratchDir();
    return verifyBundleFiles([await written(partDir, name, bytes)], partDir, join(partDir, 'none.json'), null);
  };
  await check('config.json', Buffer.from('{"model_type":"qwen2"}'));
  await check('params.json', Buffer.from('{"dim":3072,"n_layers":72}'));
  await assert.rejects(check('config.json', Buffer.from('[1]')), /config\.json is not a valid JSON object/);
  await assert.rejects(check('params.json', Buffer.from('[1]')), /params\.json is not a valid JSON object/);
  await assert.rejects(check('adapter_config.json', Buffer.from('"text"')), /adapter_config\.json is not a valid JSON object/);
  await assert.rejects(check('model.safetensors', safetensors('[]')), /not a JSON object/);
  await assert.rejects(check('model-00001-of-00002.gguf', Buffer.from('ZZZZ rest')), /does not start with GGUF magic/);
  await check('model.gguf', Buffer.from('GGUF and the rest'));
});

test('a manifest naming a file outside the folder is refused, whatever it lists for it', async () => {
  const base = await scratchDir();
  const partDir = join(base, 'part');
  await mkdir(partDir);
  const secret = await written(base, 'secret.txt', Buffer.from('the owner\'s'));
  // A backslash parts a path only on Windows; elsewhere it is a character of a file's name.
  for (const name of process.platform === 'win32' ? ['../secret.txt', '..\\secret.txt'] : ['../secret.txt']) {
    await assert.rejects(verifyBundleFiles([{ ...secret, name }], partDir, join(base, 'resume.json'), null), /escapes the models folder/);
    assert.equal(await dirMatchesManifest(partDir, { files: [{ ...secret, name }] }, null).catch(e => e.message), 'Destination path escapes the models folder');
  }
  assert.deepEqual((await readdir(base)).sort(), ['part', 'secret.txt'], 'nothing outside the folder was touched');
});

test('a folder already holds a model only when every file of its manifest is there with its size and digest', async () => {
  const dir = await scratchDir();
  const config = await written(dir, 'config.json', Buffer.from('{}'));
  const weights = await written(dir, 'model.safetensors', safetensors('{}'));
  assert.equal(await dirMatchesManifest(dir, { files: [config, weights] }, null), true);
  assert.equal(await dirMatchesManifest(dir, { files: [config, { ...weights, sha256: sha256(Buffer.from('x')) }] }, null), false);
  assert.equal(await dirMatchesManifest(dir, { files: [config, { ...weights, size: weights.size - 1 }] }, null), false);
  assert.equal(await dirMatchesManifest(dir, { files: [config, { name: 'missing.json', size: 2, sha256: config.sha256 }] }, null), false);
  assert.equal(await dirMatchesManifest(join(dir, 'config.json'), { files: [] }, null), false, 'a file is not a folder');
  assert.equal(await dirMatchesManifest(join(dir, 'absent'), { files: [] }, null), false);
  assert.equal(await fileMatchesSha(join(dir, 'config.json'), config.sha256), true);
  assert.equal(await fileMatchesSha(join(dir, 'config.json'), weights.sha256), false);
  assert.equal(await fileMatchesSha(join(dir, 'absent'), config.sha256), false);
  assert.equal(await fileMatchesSha(dir, config.sha256), false, 'a folder is not a file');
});
