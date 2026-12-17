// How a model's weights are quantized, in one shape wherever it was read from the weights
// (src/server/models/model-facts.ts), stated by the model's owner or claimed in a peer's catalog:
//   { label, bits, scheme }
//   label   what people know it by: llama-quantize's name for a GGUF file type ("Q4_K_M"), or the
//           method and width a config states ("4-bit (g64)", "AWQ 4-bit", "FP8")
//   bits    the width most of its weights are stored at, a whole number, or null where a config
//           names a method and no width
//   scheme  the kind of number they are stored as, one of QUANT_SCHEMES, or null where they are
//           codes into a table (llama.cpp's IQ and TQ types, bitsandbytes' NF4) or unknown
// A copy whose quantization nothing states is null, never a guess from its name.
//
// A request names what it takes by OpenRouter's quantization levels (`provider.quantizations`,
// https://openrouter.ai/docs/guides/routing/provider-selection#quantization), which are a
// scheme and a width each: a copy is in the level its scheme and bits spell, or in none.

// Integers on an even grid with a scale per block, IEEE floats, bfloat16, and the microscaling
// and NVIDIA 4-bit floats with a shared scale per block.
export const QUANT_SCHEMES = Object.freeze(['int', 'fp', 'bf', 'mxfp', 'nvfp']);
export const MAX_QUANT_LABEL_LENGTH = 32;
const MAX_QUANT_BITS = 32;
// Letters, digits and the punctuation the labels above use, so a label is plain text anywhere.
const LABEL = /^[\w.()+ -]+$/;

// OpenRouter's levels, and the one for a copy whose quantization is not known.
export const UNKNOWN_LEVEL = 'unknown';
export const QUANTIZATION_LEVELS = Object.freeze(['int4', 'int8', 'fp4', 'mxfp4', 'nvfp4', 'fp6', 'fp8', 'mxfp8', 'fp16', 'bf16', 'fp32', UNKNOWN_LEVEL]);
// OpenRouter's fp4 includes mxfp4 and nvfp4, and its fp8 includes mxfp8.
const INCLUDED_LEVELS = { fp4: ['mxfp4', 'nvfp4'], fp8: ['mxfp8'] };

const quantization = (label, bits, scheme) => Object.freeze({ label, bits, scheme });

// llama.cpp's file types (LLAMA_FTYPE_* in include/llama.h) by the number `general.file_type`
// holds, each under the name llama-quantize takes for it (QUANT_OPTIONS in
// tools/quantize/quantize.cpp). The legacy and k-quant types are integers on a scaled grid;
// the IQ types index a codebook, the TQ types are ternary, and Q1_0 and Q2_0 are left without
// a scheme since nothing here has checked their layout.
export const GGUF_FILE_TYPES = Object.freeze({
  0: quantization('F32', 32, 'fp'),
  1: quantization('F16', 16, 'fp'),
  2: quantization('Q4_0', 4, 'int'),
  3: quantization('Q4_1', 4, 'int'),
  7: quantization('Q8_0', 8, 'int'),
  8: quantization('Q5_0', 5, 'int'),
  9: quantization('Q5_1', 5, 'int'),
  10: quantization('Q2_K', 2, 'int'),
  11: quantization('Q3_K_S', 3, 'int'),
  12: quantization('Q3_K_M', 3, 'int'),
  13: quantization('Q3_K_L', 3, 'int'),
  14: quantization('Q4_K_S', 4, 'int'),
  15: quantization('Q4_K_M', 4, 'int'),
  16: quantization('Q5_K_S', 5, 'int'),
  17: quantization('Q5_K_M', 5, 'int'),
  18: quantization('Q6_K', 6, 'int'),
  19: quantization('IQ2_XXS', 2, null),
  20: quantization('IQ2_XS', 2, null),
  21: quantization('Q2_K_S', 2, 'int'),
  22: quantization('IQ3_XS', 3, null),
  23: quantization('IQ3_XXS', 3, null),
  24: quantization('IQ1_S', 1, null),
  25: quantization('IQ4_NL', 4, null),
  26: quantization('IQ3_S', 3, null),
  27: quantization('IQ3_M', 3, null),
  28: quantization('IQ2_S', 2, null),
  29: quantization('IQ2_M', 2, null),
  30: quantization('IQ4_XS', 4, null),
  31: quantization('IQ1_M', 1, null),
  32: quantization('BF16', 16, 'bf'),
  36: quantization('TQ1_0', 1, null),
  37: quantization('TQ2_0', 2, null),
  38: quantization('MXFP4_MOE', 4, 'mxfp'),
  39: quantization('NVFP4', 4, 'nvfp'),
  40: quantization('Q1_0', 1, null),
  41: quantization('Q2_0', 2, null),
  42: quantization('F8_E4M3', 8, 'fp'),
});

// The file type llama.cpp's loader takes a file that states none for, by the tensor type most of
// its tensors have (GGML_TYPE_* in ggml/include/ggml.h, the switch in llama_model_loader's
// constructor in src/llama-model-loader.cpp). A type that switch does not name gives nothing here.
const GUESSED_FILE_TYPES = {
  0: 0, 1: 1, 30: 32, 2: 2, 3: 3, 6: 8, 7: 9, 8: 7, 10: 10, 11: 12, 12: 15, 13: 17, 14: 18, 34: 36, 35: 37,
  16: 19, 17: 20, 22: 28, 18: 23, 19: 24, 29: 31, 20: 25, 23: 30, 21: 26, 40: 39, 41: 40, 42: 41, 43: 42,
};

const fileTypeOf = number => (Number.isInteger(number) && Object.hasOwn(GGUF_FILE_TYPES, number) ? GGUF_FILE_TYPES[number] : null);

// The quantization of a GGUF file: its `general.file_type`, or else the guess from `commonType`,
// the tensor type most of its tensors have (src/server/models/gguf-header.ts). Null when neither names one.
export function ggufQuantization(fileType, commonType?) {
  const guessed = Number.isInteger(commonType) && Object.hasOwn(GUESSED_FILE_TYPES, commonType) ? GUESSED_FILE_TYPES[commonType] : null;
  return fileTypeOf(fileType) ?? fileTypeOf(guessed);
}

const GGUF_NAMES = new Map(Object.values(GGUF_FILE_TYPES).map(fileType => [fileType.label, fileType]));

// The GGUF file type a file's name states, as quantizers name their files (`Qwen3-8B-Q4_K_M.gguf`,
// `model.q8_0.gguf`), or null when it names none or several. Only a guess: nothing is read from the
// weights, so the page marks it as one, and it is never a model's `quantization` fact.
const BY_LENGTH = [...Object.values(GGUF_FILE_TYPES)].sort((a, b) => b.label.length - a.label.length);
export function quantizationNamedIn(fileName) {
  if (typeof fileName !== 'string') return null;
  const words = fileName.toUpperCase().replace(/\.GGUF$/, '').replace(/-\d{5}-OF-\d{5}$/, '');
  const named = BY_LENGTH.filter(type => new RegExp(`(?:^|[^A-Z0-9])${type.label}(?:$|[^A-Z0-9_])`).test(words));
  // A longer name holds a shorter one (MXFP4_MOE holds no other, Q4_K_M holds none): keep those not inside another.
  const own = named.filter(type => !named.some(other => other !== type && other.label.includes(type.label)));
  return own.length === 1 ? own[0] : null;
}

// The GGUF file type llama-quantize calls `name`, as Ollama reports a model's, or null for any other text.
export const ggufQuantizationNamed = name => (typeof name === 'string' && GGUF_NAMES.has(name) ? GGUF_NAMES.get(name) : null);

// What an owner may state of weights nothing here can read: a GGUF file type by its name, or a
// level by itself for weights in another format. A fixed list, so the level of a statement is
// known as surely as that of a file's own header, and a peer reads it as it was meant.
const STATED_LEVELS = [quantization('INT4', 4, 'int'), quantization('INT8', 8, 'int'), quantization('FP4', 4, 'fp'), quantization('MXFP4', 4, 'mxfp'), quantization('FP6', 6, 'fp'), quantization('FP8', 8, 'fp'), quantization('MXFP8', 8, 'mxfp')];
const STATABLE = new Map([...Object.values(GGUF_FILE_TYPES), ...STATED_LEVELS].map(stated => [stated.label, stated]));
export const STATED_QUANTIZATIONS = Object.freeze([...STATABLE.keys()]);

// The quantization a stated label stands for, or null for one that is not on the list.
export const statedQuantization = label => (typeof label === 'string' && STATABLE.has(label) ? STATABLE.get(label) : null);

// A part of the weights holding less than this share of them, such as the norms and embeddings
// every quantized model keeps wider, does not make the weights mixed.
const MIXED_SHARE = 0.05;
const SCHEME_LABELS = { int: 'INT', fp: 'FP', bf: 'BF', mxfp: 'MXFP', nvfp: 'NVFP' };

// One way a container stores some of its weights (`stored_as` of readRad).
export interface StoredPart {
  scheme: string | null;
  bits: number | null;
  parameters: number;
}

// The quantization of weights stored in several ways, `parts` as [{ scheme, bits, parameters }]:
// the way that holds all but a sliver of them, labeled as OpenRouter names its level ("INT8", "FP8")
// or by its width alone where it has no scheme; else "Mixed" and the widths of the parts that hold a
// real share, with no scheme and no level, since no one width describes them. Null for no weights,
// or where a real share is stored at a width nothing here knows.
export function quantizationOfParts(parts: StoredPart[]) {
  const total = parts.reduce((sum, part) => sum + part.parameters, 0);
  const held = parts.filter(part => part.parameters > 0 && part.parameters >= total * MIXED_SHARE);
  if (!held.length || held.some(part => part.bits === null)) return null;
  const kinds = new Set(held.map(part => `${part.scheme} ${part.bits}`));
  if (kinds.size === 1) {
    const [{ scheme, bits }] = held;
    return quantization(scheme ? `${SCHEME_LABELS[scheme]}${bits}` : `${bits}-bit`, bits, scheme);
  }
  const widths = [...new Set(held.map(part => part.bits))].sort((a, b) => a - b);
  return quantization(`Mixed ${widths.join('+')}-bit`, widths.length === 1 ? widths[0] : null, null);
}

// The quantization `value` describes, or null unless it is one in every part: a claim from a
// peer is shown and routed by, so a malformed one is no claim at all.
export function normalizeQuantization(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return null;
  const { label, bits, scheme } = value;
  const valid = typeof label === 'string' && label.length <= MAX_QUANT_LABEL_LENGTH && LABEL.test(label)
    && (bits === null || (Number.isInteger(bits) && bits > 0 && bits <= MAX_QUANT_BITS))
    && (scheme === null || (typeof scheme === 'string' && QUANT_SCHEMES.includes(scheme)));
  return valid ? quantization(label, bits, scheme) : null;
}

// The level a copy's quantization is in: UNKNOWN_LEVEL when nothing states it, and null when it
// is known and no level names it (an integer of five bits, a codebook type).
export function quantizationLevel(known) {
  if (known === null) return UNKNOWN_LEVEL;
  const level = `${known.scheme}${known.bits}`;
  return known.scheme !== null && known.bits !== null && QUANTIZATION_LEVELS.includes(level) ? level : null;
}

// Whether a copy of quantization `known` is one a request that takes the levels `wanted` (null
// for any) may be answered by.
export function meetsQuantizations(known, wanted) {
  if (wanted === null) return true;
  const level = quantizationLevel(known);
  return level !== null && wanted.some(asked => asked === level || (INCLUDED_LEVELS[asked] ?? []).includes(level));
}
