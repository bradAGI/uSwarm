// A model's quantization, one shape wherever it was read, stated or claimed (src/shared/models/quantization.ts),
// and the levels OpenRouter's `provider.quantizations` names, which a request routes by.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  GGUF_FILE_TYPES, MAX_QUANT_LABEL_LENGTH, QUANTIZATION_LEVELS, QUANT_SCHEMES, STATED_QUANTIZATIONS, UNKNOWN_LEVEL,
  ggufQuantization, meetsQuantizations, normalizeQuantization, quantizationLevel, quantizationNamedIn, quantizationOfParts, statedQuantization,
} from '../../../src/shared/models/quantization.ts';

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
  for (const quantization of known) {
    assert.deepEqual(normalizeQuantization(quantization), quantization, JSON.stringify(quantization));
    assert.ok(quantization.label.length <= MAX_QUANT_LABEL_LENGTH && Number.isInteger(quantization.bits) && (quantization.scheme === null || QUANT_SCHEMES.includes(quantization.scheme)), JSON.stringify(quantization));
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
  assert.deepEqual([statedQuantization('Q4_K_M'), statedQuantization('q4_k_m'), statedQuantization('constructor'), statedQuantization(['Q4_K_M'])], [(ggufQuantization as (fileType: number, commonType?: number) => unknown)(FTYPE.MOSTLY_Q4_K_M), null, null, null]);
});

test('weights stored one way are that quantization, and weights stored several ways say they are mixed instead of claiming one width', () => {
  const part = (scheme, bits, parameters) => ({ scheme, bits, parameters });
  assert.deepEqual(quantizationOfParts([part('int', 8, 1000)]), { label: 'INT8', bits: 8, scheme: 'int' });
  assert.deepEqual(['fp', 'bf', 'mxfp', 'nvfp'].map((scheme, i) => quantizationOfParts([part(scheme, [8, 16, 4, 4][i], 10)]).label), ['FP8', 'BF16', 'MXFP4', 'NVFP4']);
  // Codes into a table, or a scheme nothing here reads, have a width and no level.
  assert.deepEqual(quantizationOfParts([part(null, 4, 10)]), { label: '4-bit', bits: 4, scheme: null });
  // A sliver kept wider, such as the norms every quantized model keeps in bf16, does not make a model mixed.
  assert.deepEqual(quantizationOfParts([part('int', 4, 990), part('bf', 16, 10)]), { label: 'INT4', bits: 4, scheme: 'int' });
  // A real share of the weights at another width does: Qwen3.8-Flash-Next's radiance container, 4-bit codebook experts and an 8-bit trunk.
  const flashnext = quantizationOfParts([part(null, 4, 120e9), part('fp', 8, 52e9), part('int', 8, 1.7e9), part('bf', 16, 1.2e9)]);
  assert.deepEqual(flashnext, { label: 'Mixed 4+8-bit', bits: null, scheme: null });
  assert.equal(quantizationLevel(flashnext), null);
  // Several kinds of one width keep the width, and still no level.
  assert.deepEqual(quantizationOfParts([part('int', 4, 50), part(null, 4, 50)]), { label: 'Mixed 4-bit', bits: 4, scheme: null });
  // A real share of weights of a width nothing here knows leaves the whole unknown; so does nothing at all.
  assert.deepEqual([quantizationOfParts([part('int', 4, 50), part(null, null, 50)]), quantizationOfParts([]), quantizationOfParts([part('int', 4, 0)])], [null, null, null]);
});

test('whatever mix of parts weights are stored in, what is said of them is a quantization that crosses the wire as it is', () => {
  const schemes = [...QUANT_SCHEMES, null];
  const widths = [1, 2, 3, 4, 5, 6, 8, 16, 32, null];
  let seed = 7;
  const random = () => (seed = (seed * 1_103_515_245 + 12_345) % 2 ** 31) / 2 ** 31;
  const pick = list => list[Math.floor(random() * list.length)];
  for (let run = 0; run < 2000; run++) {
    const parts = Array.from({ length: 1 + Math.floor(random() * 6) }, () => ({ scheme: pick(schemes), bits: pick(widths), parameters: Math.floor(random() * 1e12) }));
    const said = quantizationOfParts(parts);
    if (said === null) continue;
    assert.deepEqual(normalizeQuantization(said), said, JSON.stringify(parts));
    // Weights stored several ways are in no level, whatever their widths.
    if (said.label.startsWith('Mixed')) assert.equal(quantizationLevel(said), null, JSON.stringify(parts));
  }
});

test('a GGUF file name is read for the quantization it states, as a guess', () => {
  const named = name => quantizationNamedIn(name)?.label ?? null;
  assert.equal(named('Qwen3-8B-Q4_K_M.gguf'), 'Q4_K_M');
  assert.equal(named('model.q8_0.gguf'), 'Q8_0');
  assert.equal(named('x-IQ4_XS.gguf'), 'IQ4_XS');
  assert.equal(named('y-f16.gguf'), 'F16');
  assert.equal(named('a-BF16.gguf'), 'BF16');
  assert.equal(named('gpt-oss-MXFP4_MOE.gguf'), 'MXFP4_MOE');
  assert.equal(named('m-Q4_K_M-00001-of-00003.gguf'), 'Q4_K_M');
  // Names no quantizer gives, or none at all, are not guessed at.
  assert.equal(named('UD-Q4_K_XL.gguf'), null);
  assert.equal(named('plain.gguf'), null);
  assert.equal(named('Q4_0_4_4.gguf'), null);
  assert.equal(named(null), null);
});
