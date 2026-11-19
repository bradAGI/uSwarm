// The license table: what it says about real model names, and that it stays well formed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { LICENSES, MODELS } from '../../server/license-data.js';
import { InvalidLicenseOverrides, PERMISSIONS, UNKNOWN_LICENSE, licenseOf, loadLicenseOverrides } from '../../server/licenses.js';
import { scratchDir } from './helpers.js';

// name as an engine reports it: [family, paid_serving, sharing]
const KNOWN = {
  'qwen2.5:0.5b': ['qwen2.5', 'allowed', 'allowed'],
  'Qwen/Qwen2.5-1.5B-Instruct': ['qwen2.5', 'allowed', 'allowed'],
  'mlx-community/Qwen2.5-0.5B-Instruct-4bit': ['qwen2.5', 'allowed', 'allowed'],
  'bartowski/Qwen2.5-7B-Instruct-GGUF': ['qwen2.5', 'allowed', 'allowed'],
  'hf.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M': ['qwen2.5', 'allowed', 'allowed'],
  '/models/qwen2.5-14b-instruct-q4_k_m.gguf': ['qwen2.5', 'allowed', 'allowed'],
  'C:\\models\\Qwen2.5-7B-Instruct-Q4_K_M.gguf': ['qwen2.5', 'allowed', 'allowed'],
  'qwen2.5:3b': ['qwen2.5', 'forbidden', 'unknown'],
  'Qwen/Qwen2.5-3B-Instruct': ['qwen2.5', 'forbidden', 'unknown'],
  'qwen2.5-coder:3b': ['qwen2.5', 'forbidden', 'unknown'],
  'Qwen/Qwen2.5-72B-Instruct': ['qwen2.5', 'allowed', 'allowed'],
  'qwen2.5:latest': ['qwen2.5', 'unknown', 'unknown'],
  'Qwen/Qwen2.5-VL-72B-Instruct': ['qwen2.5', 'unknown', 'unknown'],
  'Qwen/Qwen2-72B-Instruct': ['qwen2', 'allowed', 'allowed'],
  'qwen3:8b': ['qwen3', 'allowed', 'allowed'],
  'mlx-community/Qwen3-4B-Instruct-2507-4bit': ['qwen3', 'allowed', 'allowed'],
  'qwen3-coder:30b': ['qwen3', 'allowed', 'allowed'],
  'mlx-community/Qwen3.5-4B-4bit': ['qwen3.5', 'allowed', 'allowed'],
  'Qwen/Qwen3.8-27B': ['qwen3.8', 'allowed', 'allowed'],
  'Qwen/Qwen3.8-Flash-Next': ['qwen3.8', 'forbidden', 'unknown'],
  'Qwen/Qwen3.8-2.4T-A95B': ['qwen3.8', 'unknown', 'unknown'],
  'qwq:32b': ['qwq', 'allowed', 'allowed'],
  'llama3.2:3b': ['llama3.2', 'allowed', 'allowed'],
  'meta-llama/Llama-3.2-3B-Instruct': ['llama3.2', 'allowed', 'allowed'],
  'llama3.2-vision:11b': ['llama3.2-vision', 'unknown', 'unknown'],
  'meta-llama/Llama-3.2-11B-Vision-Instruct': ['llama3.2-vision', 'unknown', 'unknown'],
  'meta-llama/Llama-3.3-70B-Instruct': ['llama3.3', 'allowed', 'allowed'],
  'llama3.3:70b': ['llama3.3', 'allowed', 'allowed'],
  'bartowski/Meta-Llama-3.1-8B-Instruct-GGUF': ['llama3.1', 'allowed', 'allowed'],
  'meta-llama/Meta-Llama-3-8B-Instruct': ['llama3', 'allowed', 'allowed'],
  'llama3:8b': ['llama3', 'allowed', 'allowed'],
  'llama2:13b': ['llama2', 'allowed', 'allowed'],
  'codellama:7b': ['codellama', 'allowed', 'allowed'],
  'meta-llama/Llama-4-Scout-17B-16E-Instruct': ['llama4', 'unknown', 'unknown'],
  'google/gemma-3-4b-it': ['gemma3', 'allowed', 'allowed'],
  'gemma3:4b': ['gemma3', 'allowed', 'allowed'],
  'gemma3n:e4b': ['gemma3', 'allowed', 'allowed'],
  'gemma2:2b': ['gemma2', 'allowed', 'allowed'],
  'google/gemma-2-9b-it': ['gemma2', 'allowed', 'allowed'],
  'google/gemma-2b-it': ['gemma', 'allowed', 'allowed'],
  'gemma:7b': ['gemma', 'allowed', 'allowed'],
  'google/gemma-4-12B': ['gemma4', 'allowed', 'allowed'],
  'mistralai/Mistral-7B-Instruct-v0.3': ['mistral-7b', 'allowed', 'allowed'],
  'mistral:latest': ['mistral-7b', 'allowed', 'allowed'],
  'TheBloke/Mistral-7B-Instruct-v0.2-GGUF': ['mistral-7b', 'allowed', 'allowed'],
  'mistral-nemo:12b': ['mistral-nemo', 'allowed', 'allowed'],
  'mistral-large:123b': ['mistral-large', 'forbidden', 'unknown'],
  'mistralai/Mistral-Large-Instruct-2411': ['mistral-large', 'forbidden', 'unknown'],
  'mistralai/Mistral-Large-3-675B-Instruct-2512': ['mistral-large-3', 'allowed', 'allowed'],
  'mistralai/Mistral-Large-4-1T-A52B': ['mistral-large-4', 'forbidden', 'unknown'],
  'mistral-small:22b': ['mistral-small', 'forbidden', 'unknown'],
  'mistral-small:24b': ['mistral-small', 'allowed', 'allowed'],
  'mistral-small3.2:24b': ['mistral-small', 'allowed', 'allowed'],
  'mistralai/Mistral-Small-3.2-24B-Instruct-2506': ['mistral-small', 'allowed', 'allowed'],
  'mistral-small:latest': ['mistral-small', 'unknown', 'unknown'],
  'codestral:22b': ['codestral', 'forbidden', 'forbidden'],
  'mistralai/Codestral-22B-v0.1': ['codestral', 'forbidden', 'forbidden'],
  'mistralai/Ministral-8B-Instruct-2410': ['ministral', 'forbidden', 'unknown'],
  'mistralai/Ministral-3-8B-Instruct-2512': ['ministral-3', 'allowed', 'allowed'],
  'mistralai/Devstral-2-123B-Instruct-2512': ['devstral-2', 'allowed', 'allowed'],
  'deepseek-r1:8b': ['deepseek-r1', 'allowed', 'allowed'],
  'deepseek-ai/DeepSeek-R1-Distill-Llama-70B': ['deepseek-r1', 'allowed', 'allowed'],
  'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B': ['deepseek-r1', 'allowed', 'allowed'],
  'deepseek-ai/DeepSeek-V3-0324': ['deepseek-v3', 'allowed', 'allowed'],
  'deepseek-coder:6.7b': ['deepseek-coder', 'allowed', 'allowed'],
  'microsoft/phi-4': ['phi', 'allowed', 'allowed'],
  'phi4-mini:3.8b': ['phi', 'allowed', 'allowed'],
  'microsoft/Phi-3.5-mini-instruct': ['phi', 'allowed', 'allowed'],
  'phi3:mini': ['phi', 'allowed', 'allowed'],
  'ibm-granite/granite-4.0-h-small': ['granite', 'allowed', 'allowed'],
  'granite3.3:8b': ['granite', 'allowed', 'allowed'],
  'ibm-granite/granite-guardian-3.3-8b': ['granite-guardian', 'allowed', 'allowed'],
  'smollm2:1.7b': ['smollm', 'allowed', 'allowed'],
  'mlx-community/SmolLM-135M-Instruct-4bit': ['smollm', 'allowed', 'allowed'],
  'gpt-oss:20b': ['gpt-oss', 'allowed', 'allowed'],
  'tinyllama:1.1b': ['tinyllama', 'allowed', 'allowed'],
  'command-r:35b': ['command-r', 'forbidden', 'allowed'],
  'CohereLabs/c4ai-command-r-plus-08-2024': ['command-r', 'forbidden', 'allowed'],
  'LiquidAI/LFM2-1.2B': ['lfm', 'allowed', 'allowed'],
  'stablelm2:1.6b': ['stablelm', 'unknown', 'allowed'],
  'codegemma:7b': ['codegemma', 'allowed', 'allowed'],
  'shieldgemma:2b': ['shieldgemma', 'allowed', 'allowed'],
  'mixtral:8x7b': ['mixtral', 'allowed', 'allowed'],
  'mistralai/Mistral-Medium-3.5-128B': ['mistral-medium-3.5', 'allowed', 'allowed'],
  'mistralai/Mamba-Codestral-7B-v0.1': ['codestral-mamba', 'allowed', 'allowed'],
  'mathstral:7b': ['mathstral', 'allowed', 'allowed'],
  'mistralai/Pixtral-12B-2409': ['pixtral-12b', 'allowed', 'allowed'],
  'mistralai/Pixtral-Large-Instruct-2411': ['pixtral-large', 'forbidden', 'unknown'],
  'devstral:24b': ['devstral-small', 'allowed', 'allowed'],
  'mistralai/Magistral-Small-2509': ['magistral-small', 'allowed', 'allowed'],
  'qwen2:7b': ['qwen2', 'allowed', 'allowed'],
  'qwen2:latest': ['qwen2', 'unknown', 'unknown'],
  'mlx-community/Qwen3.6-27B-4bit': ['qwen3.6', 'allowed', 'allowed'],
  'deepseek-v3:671b': ['deepseek-v3', 'allowed', 'allowed'],
  'deepseek-ai/DeepSeek-V4.1-Flash': ['deepseek-v4', 'allowed', 'allowed'],
  'deepseek-llm:7b': ['deepseek-llm', 'allowed', 'allowed'],
  'granite-code:8b': ['granite-code', 'allowed', 'allowed'],
  'zephyr:7b': ['zephyr', 'allowed', 'allowed'],
  'yi:9b': ['yi', 'allowed', 'allowed'],
  'command-a:111b': ['command-a', 'forbidden', 'allowed'],
  'aya:8b': ['aya', 'forbidden', 'allowed'],
  'upstage/SOLAR-10.7B-Instruct-v1.0': ['solar', 'forbidden', 'allowed'],
  'moonshotai/Kimi-K2.6': ['kimi-k2', 'allowed', 'allowed'],
  'moonshotai/Kimi-K3': ['kimi-k3', 'allowed', 'allowed'],
  'zai-org/GLM-5.2': ['glm', 'allowed', 'allowed'],
  'MiniMaxAI/MiniMax-M2.7': ['minimax-m2.7', 'forbidden', 'unknown'],
};

// Names that mention a known family without being that model, and names nobody has read a license for.
const UNKNOWN = [
  'my-model',
  '',
  '/models/stories260K.gguf',
  'bartowski/SomeNewModel-GGUF',
  'dolphin-llama3:8b',
  'cognitivecomputations/dolphin-2.9-llama3-8b',
  'llava-llama3:8b',
  'nous-hermes2:10.7b',
  'someone/My-Qwen2.5-7B-Merge',
  'not-phi-4',
  'medgemma:4b',
  'llama-guard3:1b',
  'vicuna-llama-3.3',
  'llama5:8b',
  'llama3.4:8b',
  'gemma5:4b',
  'qwen4:8b',
  'qwen3.9:8b',
  'Qwen/Qwen3-VL-8B-Instruct',
  'phi5:mini',
  'phind-codellama:34b',
  'mistral-large-5',
  'mistralai/Ministral-3B-Instruct-2410',
  'codestral-2',
  'granite5:8b',
  'deepseek-r2:8b',
];

test('real model names resolve to their family and what its license allows', () => {
  for (const [name, [family, paid_serving, sharing]] of Object.entries(KNOWN)) {
    const record = licenseOf(name);
    assert.deepEqual([record.family, record.paid_serving, record.sharing], [family, paid_serving, sharing], name);
  }
});

test('a name that is not confidently one of the listed models is unknown on both counts', () => {
  for (const name of UNKNOWN) assert.deepEqual(licenseOf(name), UNKNOWN_LICENSE, name);
  assert.deepEqual([UNKNOWN_LICENSE.paid_serving, UNKNOWN_LICENSE.sharing], ['unknown', 'unknown']);
});

test('a model that shares a name with a family is its own family', () => {
  assert.equal(licenseOf('tinyllama').family, 'tinyllama');
  assert.equal(licenseOf('codellama:13b').license, LICENSES.llama2.name);
  assert.equal(licenseOf('codegemma:7b').family, 'codegemma');
  assert.equal(licenseOf('deepseek-r1-distill-llama-8b').license, 'MIT');
  assert.equal(licenseOf('stablelm-zephyr:3b').family, 'stablelm');
  assert.equal(licenseOf('mistralai/Mamba-Codestral-7B-v0.1').paid_serving, 'allowed');
  assert.equal(licenseOf('codestral:latest').paid_serving, 'forbidden');
});

test('every entry in the table is well formed, dated, cites what was read, and is reachable', () => {
  const today = new Date().toISOString().slice(0, 10);
  for (const [id, license] of Object.entries(LICENSES)) {
    assert.ok(PERMISSIONS.includes(license.paid_serving) && PERMISSIONS.includes(license.sharing), id);
    assert.ok(typeof license.name === 'string' && license.name, id);
    assert.ok(license.conditions.every(condition => typeof condition === 'string' && condition), id);
    assert.equal(new URL(license.text_url).protocol, 'https:', id);
    assert.ok(MODELS.some(model => model.license === id), `${id} is not used`);
  }
  for (const model of MODELS) {
    const label = String(model.match);
    assert.ok(model.match.source.startsWith('^') && !model.match.flags, label);
    if (model.license === null) continue;
    assert.ok(Object.hasOwn(LICENSES, model.license), label);
    assert.equal(new URL(model.source_url).protocol, 'https:', label);
    assert.match(model.verified_on, /^\d{4}-\d{2}-\d{2}$/, label);
    assert.ok(!Number.isNaN(Date.parse(model.verified_on)) && model.verified_on <= today, label);
  }

  // An entry no real name reaches is either shadowed by an earlier one or untested.
  const reached = new Set(Object.keys(KNOWN).map(name => licenseOf(name).source_url ?? licenseOf(name).family));
  for (const model of MODELS) assert.ok(reached.has(model.source_url ?? model.family), `no tested name reaches ${model.match}`);
});

test('every record handed out has the same fields, with values from the fixed sets and a source behind each verdict', () => {
  for (const name of [...Object.keys(KNOWN), ...UNKNOWN]) {
    const record = licenseOf(name);
    assert.deepEqual(Object.keys(record), Object.keys(UNKNOWN_LICENSE), name);
    assert.ok(PERMISSIONS.includes(record.paid_serving) && PERMISSIONS.includes(record.sharing), name);
    assert.ok(Array.isArray(record.conditions), name);
    if (record.paid_serving !== 'unknown' || record.sharing !== 'unknown') {
      assert.equal(new URL(record.source_url).protocol, 'https:', name);
      assert.ok(record.verified_on, name);
    }
  }
});

test('the owner\'s override replaces what the table says, for exactly the named model', async () => {
  const path = join(await scratchDir(), 'licenses.json');
  assert.deepEqual(await loadLicenseOverrides(path), {});

  await writeFile(path, JSON.stringify({
    'mistral-large:123b': { license: 'Mistral commercial license', paid_serving: 'allowed', sharing: 'allowed', conditions: [], source_url: null },
    'my-model': { paid_serving: 'allowed', sharing: 'allowed' },
    'qwen2.5:0.5b': { sharing: 'forbidden' },
  }));
  const overrides = await loadLicenseOverrides(path);

  assert.deepEqual(licenseOf('mistral-large:123b', overrides), {
    family: 'mistral-large', license: 'Mistral commercial license', paid_serving: 'allowed', sharing: 'allowed', conditions: [], source_url: null, verified_on: null,
  });
  assert.deepEqual(licenseOf('my-model', overrides), { ...UNKNOWN_LICENSE, paid_serving: 'allowed', sharing: 'allowed' });
  // What an override leaves out is unknown: it replaces the table's record, it does not amend it.
  assert.deepEqual(licenseOf('qwen2.5:0.5b', overrides), { ...UNKNOWN_LICENSE, family: 'qwen2.5', sharing: 'forbidden' });
  assert.deepEqual(licenseOf('mistral-large:latest', overrides), licenseOf('mistral-large:latest'));
});

test('an overrides file with anything but known fields and values is rejected whole', async () => {
  const path = join(await scratchDir(), 'licenses.json');
  for (const bad of [
    [],
    { m: 'allowed' },
    { m: { paid_serving: 'yes' } },
    { m: { sharing: true } },
    { m: { paid: 'allowed' } },
    { m: { conditions: 'none' } },
    { m: { conditions: [1] } },
    { m: { license: 7 } },
    { m: { source_url: 'somewhere' } },
    { m: { family: 'llama3' } },
  ]) {
    await writeFile(path, JSON.stringify(bad));
    await assert.rejects(loadLicenseOverrides(path), InvalidLicenseOverrides, JSON.stringify(bad));
  }
  await writeFile(path, '{');
  await assert.rejects(loadLicenseOverrides(path), InvalidLicenseOverrides);
});
