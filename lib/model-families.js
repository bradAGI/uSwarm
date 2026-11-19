// The model families lib/model-identity.js can tell apart, and the spellings each
// one goes by. This is the only place to edit when a model family appears.
//
// Adding a family
// ---------------
// 1. Read the publisher's Hugging Face listing and, when there is one, the Ollama
//    library's tag list. Never write an entry from memory: a family whose naming
//    nobody has read stays unrecognized, which costs a duplicate row and nothing else.
// 2. Add one entry per family and version:
//      family   the line, shared by every version of it ('qwen', 'qwen-coder').
//               A coder, vision or embedding line is its own family, because it has
//               its own base and instruct models at the same sizes.
//      version  the version every spelling in `names` states, or null when the
//               family has none. A dated build found in a name (2407, v0.3, 128k)
//               is added to it by the parser.
//      label    how the family and version are shown to people.
//      names    every spelling of the start of the name, as lowercase tokens joined
//               by '-', with a family word and the number after it apart
//               ('llama-3.2' covers Llama-3.2, llama3.2 and Llama_3.2). A spelling
//               may end in ' +token' terms: tokens that must also appear somewhere
//               after the start ('llama-3.2 +vision').
//      sizes    every size the publisher released, as the publisher writes it
//               ('0.5b', '135m', '8x7b', 'e2b'). A name with any other size is a
//               merge or a fine-tune and stays unrecognized.
//      size_names    sizes that go by a word ('mini').
//      default_size  the size of a name that states none ('phi-4').
//      type     for a family that has one type only.
//      untyped  what a name without a type word is: `hf` for repository ids, file
//               names and aliases, `ollama` for Ollama library tags. Leave a side
//               out when it is ambiguous or unverified; such names stay unrecognized.
//      ollama_releases  for a family with dated builds: the build that the Ollama
//               tag of each size has always meant, null for the first, undated
//               one. A size left out has moved between builds, so its tag without
//               a build stays unrecognized.
//      modified  true for a line of fine-tunes: recognized, never grouped.
// 3. Add real names to tests/js/model-identity.test.js: two spellings that must
//    share a group and one near miss that must not.
//
// Sources, all read on 2026-11-19
// -------------------------------
// Hugging Face: https://huggingface.co/api/models?author=<publisher>&sort=downloads
// for every publisher and converter in KNOWN_UPLOADERS.
// Ollama: https://ollama.com/library/<name>/tags. What a short tag means was taken
// from the digest it shares with a fully named tag on that page, not from its name:
//   - a bare size is the instruct or chat model wherever `untyped.ollama` says so
//     (llama3.2:3b is 3b-instruct-q4_K_M), but qwen3-vl:8b is 8b-thinking;
//   - short tags move: mistral:7b is v0.3 while mistral:7b-instruct-q4_K_M is v0.1,
//     phi3:mini is the 128k build, gemma:2b is 1.0 while gemma:2b-instruct is 1.1,
//     qwen3:4b is thinking-2507, deepseek-r1:8b is 0528-qwen3 and 671b is 0528,
//     command-r:35b is 08-2024, mistral-large:123b is 2411;
//   - the default file is at least 4-bit everywhere: Q4_K_M or Q4_0 for most,
//     Q8_0 for llama3.2:1b and gemma3:270m, fp16 for smollm2:135m.
// LM Studio: https://lmstudio.ai/models/<name>. Its keys drop the type word:
// google/gemma-3-12b and google/gemma-4-12b are the instruct models, while the
// Hugging Face repository google/gemma-4-12B is the base model. That is why no
// Gemma entry says what an untyped repository id is.

const BASE_UNLESS_SAID = { hf: 'base', ollama: 'instruct' };
const CHAT_UNLESS_SAID = { hf: 'instruct', ollama: 'instruct' };
const OLLAMA_CHAT = { ollama: 'instruct' };

export const FAMILIES = [
  // Meta
  { family: 'llama', version: '2', label: 'Llama 2', names: ['llama-2'], sizes: ['7b', '13b', '70b'], untyped: BASE_UNLESS_SAID },
  { family: 'llama', version: '3', label: 'Llama 3', names: ['llama-3', 'meta-llama-3'], sizes: ['8b', '70b'], untyped: BASE_UNLESS_SAID },
  { family: 'llama', version: '3.1', label: 'Llama 3.1', names: ['llama-3.1', 'meta-llama-3.1'], sizes: ['8b', '70b', '405b'], untyped: BASE_UNLESS_SAID },
  { family: 'llama', version: '3.2', label: 'Llama 3.2', names: ['llama-3.2'], sizes: ['1b', '3b'], untyped: BASE_UNLESS_SAID },
  { family: 'llama-vision', version: '3.2', label: 'Llama 3.2 Vision', names: ['llama-3.2 +vision'], sizes: ['11b', '90b'], untyped: BASE_UNLESS_SAID },
  { family: 'llama', version: '3.3', label: 'Llama 3.3', names: ['llama-3.3'], sizes: ['70b'], untyped: OLLAMA_CHAT },
  { family: 'llama', version: '4', label: 'Llama 4', names: ['llama-4'], sizes: ['16x17b', '128x17b'], size_names: { scout: '16x17b', maverick: '128x17b' }, untyped: BASE_UNLESS_SAID },
  { family: 'codellama', version: null, label: 'CodeLlama', names: ['codellama'], sizes: ['7b', '13b', '34b', '70b'], untyped: BASE_UNLESS_SAID },

  // Alibaba
  { family: 'qwen', version: '2', label: 'Qwen2', names: ['qwen-2'], sizes: ['0.5b', '1.5b', '7b', '72b'], untyped: BASE_UNLESS_SAID },
  { family: 'qwen-vl', version: '2', label: 'Qwen2 VL', names: ['qwen-2-vl'], sizes: ['2b', '7b'] },
  { family: 'qwen', version: '2.5', label: 'Qwen2.5', names: ['qwen-2.5'], sizes: ['0.5b', '1.5b', '3b', '7b', '14b', '32b', '72b'], untyped: BASE_UNLESS_SAID },
  { family: 'qwen-coder', version: '2.5', label: 'Qwen2.5 Coder', names: ['qwen-2.5-coder'], sizes: ['0.5b', '1.5b', '3b', '7b', '14b', '32b'], untyped: BASE_UNLESS_SAID },
  { family: 'qwen-vl', version: '2.5', label: 'Qwen2.5 VL', names: ['qwen-2.5-vl', 'qwen-2.5vl'], sizes: ['3b', '7b', '32b', '72b'], untyped: OLLAMA_CHAT },
  { family: 'qwq', version: null, label: 'QwQ', names: ['qwq'], sizes: ['32b'], default_size: '32b', type: 'reasoning' },
  {
    family: 'qwen', version: '3', label: 'Qwen3', names: ['qwen-3'],
    sizes: ['0.6b', '1.7b', '4b', '8b', '14b', '30b', '32b', '235b'], untyped: CHAT_UNLESS_SAID,
    ollama_releases: { '0.6b': null, '1.7b': null, '8b': null, '14b': null, '32b': null },
  },
  { family: 'qwen-coder', version: '3', label: 'Qwen3 Coder', names: ['qwen-3-coder'], sizes: ['30b', '480b'], untyped: OLLAMA_CHAT },
  { family: 'qwen-vl', version: '3', label: 'Qwen3 VL', names: ['qwen-3-vl'], sizes: ['2b', '4b', '8b', '30b', '32b', '235b'] },
  { family: 'qwen-embedding', version: '3', label: 'Qwen3', names: ['qwen-3-embedding'], sizes: ['0.6b', '4b', '8b'], type: 'embedding' },
  { family: 'qwen', version: '3.5', label: 'Qwen3.5', names: ['qwen-3.5'], sizes: ['0.8b', '2b', '4b', '9b', '27b', '35b', '122b', '397b'], untyped: CHAT_UNLESS_SAID },
  { family: 'qwen', version: '3.6', label: 'Qwen3.6', names: ['qwen-3.6'], sizes: ['27b', '35b'], untyped: CHAT_UNLESS_SAID },
  { family: 'qwen', version: '3.8', label: 'Qwen3.8', names: ['qwen-3.8'], sizes: ['27b'], untyped: CHAT_UNLESS_SAID },

  // Google
  { family: 'gemma', version: null, label: 'Gemma', names: ['gemma'], sizes: ['2b', '7b'], ollama_releases: {} },
  { family: 'gemma', version: '1.1', label: 'Gemma 1.1', names: ['gemma-1.1', 'gemma +v1.1'], sizes: ['2b', '7b'], untyped: OLLAMA_CHAT },
  { family: 'gemma', version: '2', label: 'Gemma 2', names: ['gemma-2'], sizes: ['2b', '9b', '27b'], untyped: OLLAMA_CHAT },
  { family: 'gemma', version: '3', label: 'Gemma 3', names: ['gemma-3'], sizes: ['270m', '1b', '4b', '12b', '27b'], untyped: OLLAMA_CHAT },
  { family: 'gemma', version: '3n', label: 'Gemma 3n', names: ['gemma-3n'], sizes: ['e2b', 'e4b'], untyped: OLLAMA_CHAT },
  { family: 'gemma', version: '4', label: 'Gemma 4', names: ['gemma-4'], sizes: ['e2b', 'e4b', '12b', '26b', '31b'], untyped: OLLAMA_CHAT },
  { family: 'codegemma', version: null, label: 'CodeGemma', names: ['codegemma'], sizes: ['2b', '7b'], untyped: { hf: 'base' }, ollama_releases: {} },
  { family: 'codegemma', version: '1.1', label: 'CodeGemma 1.1', names: ['codegemma-1.1', 'codegemma +v1.1'], sizes: ['2b', '7b'], untyped: { hf: 'base' } },
  { family: 'embeddinggemma', version: null, label: 'EmbeddingGemma', names: ['embeddinggemma'], sizes: ['300m'], default_size: '300m', type: 'embedding' },

  // Mistral AI
  { family: 'mistral', version: null, label: 'Mistral', names: ['mistral'], sizes: ['7b'], default_size: '7b', untyped: BASE_UNLESS_SAID, ollama_releases: {} },
  { family: 'mixtral', version: null, label: 'Mixtral', names: ['mixtral'], sizes: ['8x7b', '8x22b'], untyped: BASE_UNLESS_SAID, ollama_releases: { '8x7b': '0.1', '8x22b': '0.1' } },
  { family: 'mistral-nemo', version: null, label: 'Mistral Nemo', names: ['mistral-nemo'], sizes: ['12b'], default_size: '12b', untyped: OLLAMA_CHAT, ollama_releases: { '12b': '2407' } },
  { family: 'mistral-small', version: null, label: 'Mistral Small', names: ['mistral-small'], sizes: ['22b', '24b'], untyped: OLLAMA_CHAT, ollama_releases: { '22b': '2409', '24b': '2501' } },
  // Mistral-Small-Instruct-2409 leaves out its size; the build pins it.
  { family: 'mistral-small', version: '2409', label: 'Mistral Small 2409', names: ['mistral-small +2409'], sizes: ['22b'], default_size: '22b' },
  { family: 'mistral-small', version: '3.1', label: 'Mistral Small 3.1', names: ['mistral-small-3.1'], sizes: ['24b'], default_size: '24b', untyped: OLLAMA_CHAT, ollama_releases: { '24b': '2503' } },
  { family: 'mistral-small', version: '3.2', label: 'Mistral Small 3.2', names: ['mistral-small-3.2'], sizes: ['24b'], default_size: '24b', untyped: OLLAMA_CHAT, ollama_releases: { '24b': '2506' } },
  { family: 'mistral-large', version: null, label: 'Mistral Large', names: ['mistral-large'], sizes: ['123b'], default_size: '123b', untyped: OLLAMA_CHAT, ollama_releases: {} },
  { family: 'ministral', version: null, label: 'Ministral', names: ['ministral'], sizes: ['8b'] },
  { family: 'ministral', version: '3', label: 'Ministral 3', names: ['ministral-3'], sizes: ['3b', '8b', '14b'], untyped: OLLAMA_CHAT, ollama_releases: { '3b': '2512', '8b': '2512', '14b': '2512' } },
  { family: 'codestral', version: null, label: 'Codestral', names: ['codestral'], sizes: ['22b'], default_size: '22b', untyped: CHAT_UNLESS_SAID, ollama_releases: { '22b': '0.1' } },
  { family: 'devstral', version: null, label: 'Devstral', names: ['devstral'], sizes: ['24b'], size_names: { small: '24b' }, default_size: '24b', untyped: CHAT_UNLESS_SAID, ollama_releases: { '24b': '2505' } },
  { family: 'devstral', version: '2', label: 'Devstral 2', names: ['devstral-2', 'devstral-small-2'], sizes: ['24b', '123b'], untyped: OLLAMA_CHAT, ollama_releases: { '24b': '2512' } },
  { family: 'magistral', version: null, label: 'Magistral', names: ['magistral'], sizes: ['24b'], size_names: { small: '24b' }, default_size: '24b', type: 'reasoning', ollama_releases: { '24b': '2506' } },

  // DeepSeek. The R1 distills are Qwen and Llama models trained on R1's output:
  // each is its own family, and none of them is R1, Qwen or Llama.
  { family: 'deepseek-r1', version: null, label: 'DeepSeek R1', names: ['deepseek-r1'], sizes: ['671b'], default_size: '671b', type: 'reasoning', ollama_releases: {} },
  { family: 'deepseek-r1-distill-qwen', version: null, label: 'DeepSeek R1 Distill Qwen', names: ['deepseek-r1 +distill +qwen'], sizes: ['1.5b', '7b', '14b', '32b'], type: 'reasoning' },
  { family: 'deepseek-r1-distill-llama', version: null, label: 'DeepSeek R1 Distill Llama', names: ['deepseek-r1 +distill +llama'], sizes: ['8b', '70b'], type: 'reasoning' },
  { family: 'deepseek-r1-distill-qwen', version: '0528-qwen3', label: 'DeepSeek R1 0528 Distill Qwen3', names: ['deepseek-r1 +0528 +qwen +3'], sizes: ['8b'], type: 'reasoning' },
  { family: 'deepseek-v3', version: null, label: 'DeepSeek V3', names: ['deepseek-v3'], sizes: ['671b'], default_size: '671b', untyped: CHAT_UNLESS_SAID, ollama_releases: { '671b': null } },
  { family: 'deepseek-coder', version: null, label: 'DeepSeek Coder', names: ['deepseek-coder'], sizes: ['1.3b', '6.7b', '33b'], untyped: OLLAMA_CHAT },
  { family: 'deepseek-coder', version: '2', label: 'DeepSeek Coder V2', names: ['deepseek-coder-v2'], sizes: ['16b', '236b'], size_names: { lite: '16b' }, default_size: '236b', untyped: OLLAMA_CHAT },

  // Microsoft
  { family: 'phi', version: '2', label: 'Phi-2', names: ['phi-2', 'phi +v2', 'phi'], sizes: ['2.7b'], default_size: '2.7b', untyped: CHAT_UNLESS_SAID },
  { family: 'phi', version: '3', label: 'Phi-3', names: ['phi-3'], sizes: ['3.8b', '7b', '14b'], size_names: { mini: '3.8b', small: '7b', medium: '14b' }, untyped: OLLAMA_CHAT, ollama_releases: {} },
  { family: 'phi', version: '3.5', label: 'Phi-3.5', names: ['phi-3.5'], sizes: ['3.8b'], size_names: { mini: '3.8b' }, untyped: OLLAMA_CHAT },
  { family: 'phi', version: '4', label: 'Phi-4', names: ['phi-4'], sizes: ['3.8b', '14b'], size_names: { mini: '3.8b' }, default_size: '14b', untyped: CHAT_UNLESS_SAID },

  // IBM
  { family: 'granite', version: '3.0', label: 'Granite 3.0', names: ['granite-3.0', 'granite-3-dense', 'granite-3-moe'], sizes: ['1b', '2b', '3b', '8b'], untyped: OLLAMA_CHAT },
  { family: 'granite', version: '3.1', label: 'Granite 3.1', names: ['granite-3.1', 'granite-3.1-dense', 'granite-3.1-moe'], sizes: ['1b', '2b', '3b', '8b'], untyped: OLLAMA_CHAT },
  { family: 'granite', version: '3.2', label: 'Granite 3.2', names: ['granite-3.2'], sizes: ['2b', '8b'], untyped: OLLAMA_CHAT },
  { family: 'granite', version: '3.3', label: 'Granite 3.3', names: ['granite-3.3'], sizes: ['2b', '8b'], untyped: OLLAMA_CHAT },
  { family: 'granite', version: '4.0', label: 'Granite 4.0', names: ['granite-4.0', 'granite-4'], sizes: ['350m', '1b', '3b'], size_names: { micro: '3b' }, untyped: CHAT_UNLESS_SAID },
  // The hybrid (Mamba) models share sizes with the plain ones and are other weights.
  { family: 'granite-h', version: '4.0', label: 'Granite 4.0 H', names: ['granite-4.0 +h', 'granite-4 +h'], sizes: ['350m', '1b', '3b', '7b', '32b'], size_names: { micro: '3b', tiny: '7b', small: '32b' }, untyped: CHAT_UNLESS_SAID },
  { family: 'granite', version: '4.1', label: 'Granite 4.1', names: ['granite-4.1'], sizes: ['3b', '8b', '30b'], untyped: CHAT_UNLESS_SAID },
  { family: 'granite', version: '4.2', label: 'Granite 4.2', names: ['granite-4.2'], sizes: ['3b', '8b', '30b'], untyped: CHAT_UNLESS_SAID },
  { family: 'granite-code', version: null, label: 'Granite Code', names: ['granite +code'], sizes: ['3b', '8b', '20b', '34b'], untyped: OLLAMA_CHAT, ollama_releases: {} },

  // Hugging Face
  { family: 'smollm', version: null, label: 'SmolLM', names: ['smollm'], sizes: ['135m', '360m', '1.7b'], untyped: BASE_UNLESS_SAID, ollama_releases: {} },
  { family: 'smollm', version: '2', label: 'SmolLM2', names: ['smollm-2'], sizes: ['135m', '360m', '1.7b'], untyped: BASE_UNLESS_SAID },
  { family: 'smollm', version: '3', label: 'SmolLM3', names: ['smollm-3'], sizes: ['3b'], untyped: { hf: 'instruct' } },

  // OpenAI
  { family: 'gpt-oss', version: null, label: 'GPT-OSS', names: ['gpt-oss'], sizes: ['20b', '120b'], untyped: CHAT_UNLESS_SAID },

  // Cohere
  { family: 'command-r', version: null, label: 'Command R', names: ['command-r', 'c4ai-command-r'], sizes: ['35b'], default_size: '35b', untyped: CHAT_UNLESS_SAID, ollama_releases: {} },
  { family: 'command-r-plus', version: null, label: 'Command R+', names: ['command-r-plus', 'c4ai-command-r-plus'], sizes: ['104b'], default_size: '104b', untyped: CHAT_UNLESS_SAID, ollama_releases: {} },
  { family: 'command-r7b', version: null, label: 'Command R7B', names: ['command-r7b', 'c4ai-command-r7b'], sizes: ['7b'], default_size: '7b', untyped: CHAT_UNLESS_SAID, ollama_releases: { '7b': '12.2024' } },
  { family: 'command-a', version: null, label: 'Command A', names: ['command-a', 'c4ai-command-a'], sizes: ['111b'], default_size: '111b', untyped: CHAT_UNLESS_SAID, ollama_releases: { '111b': '03.2025' } },
  { family: 'aya', version: '23', label: 'Aya 23', names: ['aya-23', 'aya +23', 'aya'], sizes: ['8b', '35b'], untyped: CHAT_UNLESS_SAID },
  { family: 'aya-expanse', version: null, label: 'Aya Expanse', names: ['aya-expanse'], sizes: ['8b', '32b'], untyped: CHAT_UNLESS_SAID },

  // Others
  { family: 'tinyllama', version: null, label: 'TinyLlama', names: ['tinyllama'], sizes: ['1.1b'], default_size: '1.1b', untyped: OLLAMA_CHAT, ollama_releases: {} },
  { family: 'stablelm', version: '2', label: 'StableLM 2', names: ['stablelm-2'], sizes: ['1.6b', '12b'], untyped: BASE_UNLESS_SAID },
  { family: 'yi', version: null, label: 'Yi', names: ['yi'], sizes: ['6b', '9b', '34b'], untyped: { hf: 'base' }, ollama_releases: {} },
  { family: 'yi', version: '1.5', label: 'Yi 1.5', names: ['yi-1.5', 'yi +v1.5'], sizes: ['6b', '9b', '34b'], untyped: { hf: 'base' } },
  { family: 'yi-coder', version: null, label: 'Yi Coder', names: ['yi-coder'], sizes: ['1.5b', '9b'], untyped: BASE_UNLESS_SAID },
  { family: 'internlm', version: '2', label: 'InternLM2', names: ['internlm-2'], sizes: ['1.8b', '7b', '20b'], untyped: { hf: 'base' }, ollama_releases: {} },
  { family: 'internlm', version: '2.5', label: 'InternLM2.5', names: ['internlm-2.5', 'internlm-2 +v2.5'], sizes: ['1.8b', '7b', '20b'], untyped: { hf: 'base' } },
  { family: 'internlm', version: '3', label: 'InternLM3', names: ['internlm-3'], sizes: ['8b'] },
  { family: 'falcon', version: null, label: 'Falcon', names: ['falcon'], sizes: ['7b', '40b', '180b'], untyped: BASE_UNLESS_SAID },
  { family: 'falcon', version: '3', label: 'Falcon3', names: ['falcon-3'], sizes: ['1b', '3b', '7b', '10b'], untyped: OLLAMA_CHAT },

  // Lines of fine-tunes of other publishers' models.
  { family: 'hermes', names: ['hermes', 'nous-hermes', 'deephermes', 'openhermes'], modified: true },
  { family: 'dolphin', names: ['dolphin'], modified: true },
];

// Ollama library tags that leave out what the model is. Each stands for the fully
// named tag with the same digest. deepseek-r1:8b is left out on purpose: it has
// been the Llama distill and is now 0528-qwen3.
export const OLLAMA_SHORT_TAGS = {
  'deepseek-r1:1.5b': 'deepseek-r1:1.5b-qwen-distill',
  'deepseek-r1:7b': 'deepseek-r1:7b-qwen-distill',
  'deepseek-r1:14b': 'deepseek-r1:14b-qwen-distill',
  'deepseek-r1:32b': 'deepseek-r1:32b-qwen-distill',
  'deepseek-r1:70b': 'deepseek-r1:70b-llama-distill',
};

// Uploaders whose repositories hold a publisher's own weights under the publisher's
// name for them: the publishers, in the spellings Hugging Face and LM Studio use,
// and the converters whose listings were read. Under any other uploader the same
// name may be something else, so it counts as modified.
export const KNOWN_UPLOADERS = [
  'meta-llama', 'qwen', 'google', 'mistralai', 'deepseek-ai', 'microsoft', 'ibm-granite', 'ibm',
  'huggingfacetb', 'openai', 'coherelabs', 'tinyllama', 'stabilityai', '01-ai', 'internlm', 'tiiuae',
  'nousresearch', 'cognitivecomputations', 'dphn',
  'mlx-community', 'bartowski', 'unsloth', 'lmstudio-community', 'thebloke', 'ggml-org', 'quantfactory', 'maziyarpanahi',
];
