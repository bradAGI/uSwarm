// Whether a model reasons, as its engine states it: llama-server's chat template and Ollama's capabilities.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { ollamaThinks, templateThinks } from '../../../src/server/models/thinking-signs.ts';
import { ENGINES } from '../../support/helpers.ts';
import { absent } from '../../support/requirements.ts';

// Excerpts of real chat templates: Qwen3's (Qwen/Qwen3-0.6B tokenizer_config.json), gpt-oss's
// (openai/gpt-oss-20b chat_template.jinja), DeepSeek-R1's distills and SmolLM2's, which does not reason.
const QWEN3 = "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}";
const GPT_OSS = '{%- if reasoning_effort is defined %}{{- "Reasoning: " + reasoning_effort + "\\n\\n" }}{%- endif %}';
const R1 = "{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}";
const SMOLLM2 = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}";
const NO_CAPS = { supports_reasoning_effort: false, supports_preserve_reasoning: false };

test('a llama-server template that reasons says so, one that does not says no, and none says nothing', () => {
  for (const template of [QWEN3, GPT_OSS, R1]) assert.equal(templateThinks({ chat_template: template, chat_template_caps: NO_CAPS }), true, template);
  assert.equal(templateThinks({ chat_template: SMOLLM2, chat_template_caps: NO_CAPS }), false);
  // What llama.cpp found the template does with reasoning is enough on its own.
  assert.equal(templateThinks({ chat_template: SMOLLM2, chat_template_caps: { ...NO_CAPS, supports_reasoning_effort: true } }), true);
  assert.equal(templateThinks({ chat_template: SMOLLM2, chat_template_caps: { ...NO_CAPS, supports_preserve_reasoning: true } }), true);
  for (const props of [null, {}, { chat_template: '' }, { chat_template: 7 }]) assert.equal(templateThinks(props), null);
});

test('the fixture served by a real llama-server does not reason', { skip: await absent('llama-server') }, async t => {
  const engine = await ENGINES['llama-server'](t);
  const props = await (await fetch(engine.url.replace(/\/v1$/, '/props'))).json();
  assert.equal(templateThinks(props), false);
});

test('Ollama says a model reasons by listing `thinking` among its capabilities', () => {
  assert.equal(ollamaThinks({ capabilities: ['completion', 'tools', 'thinking'] }), true);
  assert.equal(ollamaThinks({ capabilities: ['completion'] }), false);
  for (const shown of [null, {}, { capabilities: 'thinking' }]) assert.equal(ollamaThinks(shown), null);
});
