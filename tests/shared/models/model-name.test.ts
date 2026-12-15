import { test } from 'node:test';
import assert from 'node:assert/strict';

import { modelName, titleOf } from '../../../src/shared/models/model-name.ts';

const NOTHING_KNOWN = { name: 'flashnext', converted_from: null, source_stated: false, repository: null, fingerprint: null, declared_name: null };
const SHA = { kind: 'sha256', value: 'a'.repeat(64) };

test('a repository name is its title with the publisher in front of it, or no publisher', () => {
  assert.deepEqual(titleOf('Qwen/Qwen3-0.6B'), { title: 'Qwen3-0.6B', publisher: 'Qwen' });
  assert.deepEqual(titleOf('mlx-community/sub/model'), { title: 'model', publisher: 'mlx-community/sub' });
  assert.deepEqual(titleOf('llama3.2:1b'), { title: 'llama3.2:1b', publisher: null });
});

test('a model is named by the repository its own file or card says it was converted from, served as its engine\'s id', () => {
  assert.deepEqual(modelName({ ...NOTHING_KNOWN, converted_from: 'Qwen/Qwen3.8-Flash-Next', declared_name: 'Flash-Next test', fingerprint: SHA }), {
    title: 'Qwen3.8-Flash-Next', publisher: 'Qwen', full: 'Qwen/Qwen3.8-Flash-Next', stated: false, served_as: 'flashnext',
  });
});

test('a model served straight from a repository is named by it, as its engine writes it, else as its fingerprint holds it', () => {
  const served = { ...NOTHING_KNOWN, name: 'mlx-community/Qwen3-0.6B-4bit', fingerprint: { kind: 'hf-revision', value: `mlx-community/qwen3-0.6b-4bit@${'b'.repeat(40)}` } };
  assert.deepEqual(modelName({ ...served, repository: 'mlx-community/Qwen3-0.6B-4bit' }), {
    title: 'Qwen3-0.6B-4bit', publisher: 'mlx-community', full: 'mlx-community/Qwen3-0.6B-4bit', stated: false, served_as: null,
  });
  assert.deepEqual(modelName(served), { title: 'qwen3-0.6b-4bit', publisher: 'mlx-community', full: 'mlx-community/qwen3-0.6b-4bit', stated: false, served_as: 'mlx-community/Qwen3-0.6B-4bit' });
});

test('what a model\'s own file says it was converted from comes before the repository it is served from', () => {
  const both = { ...NOTHING_KNOWN, converted_from: 'Qwen/Qwen3-0.6B', repository: 'mlx-community/Qwen3-0.6B-4bit', fingerprint: { kind: 'hf-revision', value: `mlx-community/qwen3-0.6b-4bit@${'b'.repeat(40)}` } };
  assert.equal(modelName(both).full, 'Qwen/Qwen3-0.6B');
});

test('a source only the owner stated names the model when nothing was read, and is marked as stated', () => {
  const stated = { ...NOTHING_KNOWN, converted_from: 'Qwen/Qwen3.8-Flash-Next', source_stated: true, declared_name: 'Flash-Next test' };
  assert.deepEqual(modelName(stated), { title: 'Qwen3.8-Flash-Next', publisher: 'Qwen', full: 'Qwen/Qwen3.8-Flash-Next', stated: true, served_as: 'flashnext' });
  // What the weights say of themselves still comes first.
  const read = { ...stated, repository: 'mlx-community/Qwen3-0.6B-4bit', fingerprint: { kind: 'hf-revision', value: `mlx-community/qwen3-0.6b-4bit@${'b'.repeat(40)}` } };
  assert.deepEqual([modelName(read).full, modelName(read).stated], ['mlx-community/Qwen3-0.6B-4bit', false]);
});

test('a model that names no repository goes by the name it declares, whole', () => {
  assert.deepEqual(modelName({ ...NOTHING_KNOWN, declared_name: 'Qwen3 0.6B / chat', fingerprint: SHA }), {
    title: 'Qwen3 0.6B / chat', publisher: null, full: 'Qwen3 0.6B / chat', stated: false, served_as: 'flashnext',
  });
});

test('a model of which nothing is known goes by its engine\'s id, whole, with nothing to add', () => {
  for (const name of ['flashnext', 'hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M']) {
    assert.deepEqual(modelName({ ...NOTHING_KNOWN, name }), { title: name, publisher: null, full: name, stated: false, served_as: null });
  }
});

// Every combination of what can be known of a model, each under several engine ids.
function* everyModel() {
  const sources = [null, 'Qwen/Qwen3.8-Flash-Next'];
  const repositories: [string | null, any][] = [[null, null], ['org/Served-Model', { kind: 'hf-revision', value: `org/served-model@${'c'.repeat(40)}` }], [null, { kind: 'hf-revision', value: `org/served-model@${'c'.repeat(40)}` }], [null, SHA]];
  for (const converted_from of sources) {
    for (const source_stated of converted_from ? [false, true] : [false]) {
      for (const [repository, fingerprint] of repositories) {
        for (const declared_name of [null, 'Declared Name']) yield { converted_from, source_stated, repository, fingerprint, declared_name };
      }
    }
  }
}
const ENGINE_IDS = ['flashnext', 'Qwen/Qwen3.8-Flash-Next', 'org/Served-Model', 'Declared Name', 'a/b/c'];

test('the name shown never comes from the engine\'s id while anything else names the model, and the id is offered wherever it differs', () => {
  for (const known of everyModel()) {
    const names = ENGINE_IDS.map(name => modelName({ ...known, name }));
    const fromFacts = known.converted_from || known.repository || known.fingerprint?.kind === 'hf-revision' || known.declared_name;
    for (const [i, shown] of names.entries()) {
      const name = ENGINE_IDS[i];
      if (fromFacts) assert.deepEqual([shown.title, shown.publisher, shown.full], [names[0].title, names[0].publisher, names[0].full], JSON.stringify(known));
      else assert.deepEqual([shown.title, shown.publisher, shown.full], [name, null, name]);
      assert.equal(shown.served_as, shown.full === name ? null : name);
      assert.equal(shown.full, shown.publisher ? `${shown.publisher}/${shown.title}` : shown.title);
      assert.equal(shown.stated, Boolean(known.source_stated && !known.repository && known.fingerprint?.kind !== 'hf-revision'));
    }
  }
});
