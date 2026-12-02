// A model's quantization, one shape wherever it was read, stated or claimed (lib/quantization.js),
// and the levels OpenRouter's `provider.quantizations` names, which a request routes by.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  GGUF_FILE_TYPES, MAX_QUANT_LABEL_LENGTH, QUANTIZATION_LEVELS, QUANT_SCHEMES, STATED_QUANTIZATIONS, UNKNOWN_LEVEL,
  ggufQuantization, meetsQuantizations, normalizeQuantization, quantizationLevel, statedQuantization,
} from '../../lib/quantization.js';

// LLAMA_FTYPE_* in llama.cpp's include/llama.h, and GGML_TYPE_* (GGMLQuantizationType in gguf-py/gguf/constants.py).
const FTYPE = { ALL_F32: 0, MOSTLY_F16: 1, MOSTLY_Q8_0: 7, MOSTLY_Q4_K_M: 15, MOSTLY_IQ4_XS: 30, MOSTLY_BF16: 32, MOSTLY_MXFP4_MOE: 38 };
const GGML = { F32: 0, Q8_0: 8, Q4_K: 12, Q6_K: 14, BF16: 30, MXFP4: 39 };

// Every quantization the node can say a copy has, whichever way it came to know it.
const everyKnown = () => [...Object.keys(GGUF_FILE_TYPES).map(type => ggufQuantization(Number(type), null)), ...STATED_QUANTIZATIONS.map(statedQuantization)];

test('a GGUF file is the quantization its header states, else what llama.cpp guesses from its commonest tensor type', () => {
  const label = (fileType, commonType) => ggufQuantization(fileType, commonType)?.label ?? null;
  assert.deepEqual(ggufQuantization(FTYPE.MOSTLY_Q4_K_M, GGML.F32), { label: 'Q4_K_M', bits: 4, scheme: 'int' });
  assert.deepEqual(
    [FTYPE.MOSTLY_Q8_0, FTYPE.MOSTLY_IQ4_XS, FTYPE.MOSTLY_BF16, FTYPE.ALL_F32, FTYPE.MOSTLY_F16, FTYPE.MOSTLY_MXFP4_MOE].map(type => label(type, null)),
    ['Q8_0', 'IQ4_XS', 'BF16', 'F32', 'F16', 'MXFP4_MOE']);
  // A file that states none is what llama.cpp's loader takes it for, from the type most of its tensors have.
  assert.deepEqual([GGML.Q8_0, GGML.Q4_K, GGML.Q6_K, GGML.BF16, GGML.F32].map(type => label(undefined, type)), ['Q8_0', 'Q4_K_M', 'Q6_K', 'BF16', 'F32']);
  // A type that guess does not name, a file type nobody has defined, and a file with no tensors say nothing.
  assert.deepEqual([label(undefined, GGML.MXFP4), label(undefined, null), label(4, null), label(1024, null), label('15', null), label(undefined, '8')], [null, null, null, null, null, null]);
  // What a header states is taken over the guess.
  assert.equal(label(FTYPE.MOSTLY_Q4_K_M, GGML.Q8_0), 'Q4_K_M');
});

test('each quantization is in at most one of OpenRouter\'s levels, and a level asked for takes exactly the copies in it or in a level it includes', () => {
  // OpenRouter's fp4 includes mxfp4 and nvfp4, and fp8 includes mxfp8.
  const includes = { fp4: ['fp4', 'mxfp4', 'nvfp4'], fp8: ['fp8', 'mxfp8'] };
  const copies = [...everyKnown(), null];
  for (const quantization of copies) {
    const level = quantizationLevel(quantization);
    assert.ok(level === null || QUANTIZATION_LEVELS.includes(level), JSON.stringify(quantization));
    // Not knowing a copy's quantization is a level of its own; knowing one that no level names is none.
    assert.equal(level === UNKNOWN_LEVEL, quantization === null, JSON.stringify(quantization));
    for (const asked of QUANTIZATION_LEVELS) {
      const expected = level !== null && (includes[asked] ?? [asked]).includes(level);
      assert.equal(meetsQuantizations(quantization, [asked]), expected, `${JSON.stringify(quantization)} asked as ${asked}`);
    }
    // No list is no rule; an empty one takes nothing.
    assert.equal(meetsQuantizations(quantization, null), true);
    assert.equal(meetsQuantizations(quantization, []), false);
  }
  const levelOf = label => quantizationLevel(statedQuantization(label));
  assert.deepEqual(['Q4_K_M', 'Q4_0', 'Q8_0', 'F16', 'BF16', 'F32', 'MXFP4_MOE', 'NVFP4', 'F8_E4M3', 'FP6', 'MXFP8'].map(levelOf),
    ['int4', 'int4', 'int8', 'fp16', 'bf16', 'fp32', 'mxfp4', 'nvfp4', 'fp8', 'fp6', 'mxfp8']);
  // Integers at widths OpenRouter has no level for, and codebook types that are no integer grid at all.
  assert.deepEqual(['Q5_K_M', 'Q6_K', 'Q3_K_S', 'IQ4_XS', 'IQ2_XXS', 'TQ1_0'].map(levelOf), [null, null, null, null, null, null]);
});

test('whatever the node can say of a quantization crosses the wire unchanged, and anything malformed is no claim at all', () => {
  const known = everyKnown();
  assert.ok(known.every(Boolean));
  for (const quantization of known) {
    assert.deepEqual(normalizeQuantization(quantization), quantization, JSON.stringify(quantization));
    assert.ok(quantization.label.length <= MAX_QUANT_LABEL_LENGTH && Number.isInteger(quantization.bits) && (quantization.scheme === null || QUANT_SCHEMES.includes(quantization.scheme)));
  }
  // A method a config names without a width is still a claim, in no level.
  for (const quantization of [{ label: 'hqq', bits: null, scheme: null }, { label: 'FP', bits: null, scheme: 'fp' }]) {
    assert.deepEqual(normalizeQuantization(quantization), quantization);
    assert.equal(quantizationLevel(quantization), null);
  }
  assert.equal(new Set(STATED_QUANTIZATIONS).size, STATED_QUANTIZATIONS.length);
  assert.deepEqual(normalizeQuantization({ label: '4-bit (g64)', bits: 4, scheme: 'int', extra: 1 }), { label: '4-bit (g64)', bits: 4, scheme: 'int' });
  for (const bad of [
    null, 'Q4_K_M', [], { label: '', bits: 4, scheme: 'int' }, { label: 'x'.repeat(MAX_QUANT_LABEL_LENGTH + 1), bits: 4, scheme: 'int' }, { label: '<b>', bits: 4, scheme: 'int' },
    { label: 'Q4', bits: 0, scheme: 'int' }, { label: 'Q4', bits: 4.5, scheme: 'int' }, { label: 'Q4', bits: 33, scheme: 'int' }, { label: 'Q4', bits: '4', scheme: 'int' },
    { label: 'Q4', bits: 4, scheme: 'uint' }, { label: 'Q4', bits: 4, scheme: ['int'] }, { label: ['Q4'], bits: 4, scheme: 'int' }, { label: 'Q4', bits: 4 },
  ]) assert.equal(normalizeQuantization(bad), null, JSON.stringify(bad));
  assert.deepEqual([statedQuantization('Q4_K_M'), statedQuantization('q4_k_m'), statedQuantization('constructor'), statedQuantization(['Q4_K_M'])], [ggufQuantization(FTYPE.MOSTLY_Q4_K_M), null, null, null]);
});
