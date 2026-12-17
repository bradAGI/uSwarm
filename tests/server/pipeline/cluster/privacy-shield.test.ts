// Decoy padding: a prompt sent to helpers is padded with random tokens to the next multiple of the
// bucket, so a helper sees only which bucket a prompt's length falls in. The real tokens must come
// first and unchanged, sampling must happen at the last real token, and a decoy must never be an
// end-of-sequence token, which could end the reply at the first step. Checked over many random
// prompts, since the decoys are random.
import assert from 'node:assert/strict';
import { randomInt } from 'node:crypto';
import test from 'node:test';

import { bucketPromptWithDecoys } from '../../../../src/server/pipeline/cluster/privacy-shield.ts';

const prompt = (length: number) => Array.from({ length }, () => randomInt(100, 50_000));

test('a prompt is padded to the next multiple of the bucket, real tokens first and sampled at the last of them', () => {
  for (let run = 0; run < 500; run++) {
    const bucket = randomInt(2, 65);
    const ids = prompt(randomInt(1, 300));
    const { tokens, padCount, samplePos } = bucketPromptWithDecoys(ids, bucket);
    assert.equal(tokens.length % bucket, 0, `length ${tokens.length} is a multiple of ${bucket}`);
    assert.ok(tokens.length >= ids.length && tokens.length - ids.length < bucket, 'padded to the next multiple, not past it');
    assert.equal(padCount, tokens.length - ids.length);
    assert.deepEqual(tokens.slice(0, ids.length), ids);
    assert.equal(samplePos, ids.length - 1);
    // Without a vocabulary to draw from, every decoy is one of the prompt's own tokens.
    for (const decoy of tokens.slice(ids.length)) assert.ok(ids.includes(decoy));
  }
});

test('two prompts in the same bucket look the same length to a helper', () => {
  const short = bucketPromptWithDecoys(prompt(33), 32).tokens.length;
  const long = bucketPromptWithDecoys(prompt(64), 32).tokens.length;
  assert.deepEqual([short, long], [64, 64]);
});

test('with a vocabulary, decoys are drawn from it and are never an end-of-sequence token', () => {
  const eosIds = new Set([2, 3, 7, 11]);
  for (let run = 0; run < 300; run++) {
    const ids = prompt(randomInt(1, 40));
    const vocabSize = randomInt(17, 20);
    const { tokens } = bucketPromptWithDecoys(ids, 64, { eosIds, vocabSize });
    for (const decoy of tokens.slice(ids.length)) {
      // A decoy that could not avoid the end tokens in its tries falls back to a prompt token.
      if (ids.includes(decoy)) continue;
      assert.ok(decoy >= 1 && decoy < vocabSize, `decoy ${decoy} is in a vocabulary of ${vocabSize}`);
      assert.ok(!eosIds.has(decoy), `decoy ${decoy} is not an end token`);
    }
  }
  // A vocabulary larger than 32,000 is drawn from only below that.
  const { tokens } = bucketPromptWithDecoys([5], 2048, { vocabSize: 150_000 });
  for (const decoy of tokens.slice(1)) assert.ok(decoy < 32_000);
});

test('nothing is padded where there is nothing to hide or no bucket', () => {
  assert.deepEqual(bucketPromptWithDecoys([1, 2, 3, 4], 4), { tokens: [1, 2, 3, 4], padCount: 0, samplePos: 3 });
  assert.deepEqual(bucketPromptWithDecoys([1, 2, 3], 0), { tokens: [1, 2, 3], padCount: 0, samplePos: 2 });
  assert.deepEqual(bucketPromptWithDecoys([1, 2, 3], 1), { tokens: [1, 2, 3], padCount: 0, samplePos: 2 });
  assert.deepEqual(bucketPromptWithDecoys([], 32), { tokens: [], padCount: 0, samplePos: 0 });
  assert.deepEqual(bucketPromptWithDecoys(null, 32), { tokens: [], padCount: 0, samplePos: 0 });
});
