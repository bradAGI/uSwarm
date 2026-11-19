// Small chat models that run in a browser tab, offered as one-click downloads.
// Sizes are the files' sizes on Hugging Face; licenses are the ids the app's
// license table uses.
const hf = (repo, file) => `https://huggingface.co/${repo}/resolve/main/${file}`;

export const SUGGESTED_MODELS = [
  {
    name: 'SmolLM2 360M',
    note: 'Smallest and fastest. Good for trying things out.',
    url: hf('HuggingFaceTB/SmolLM2-360M-Instruct-GGUF', 'smollm2-360m-instruct-q8_0.gguf'),
    size_bytes: 386404992,
    license: 'apache-2.0',
  },
  {
    name: 'Qwen2.5 0.5B',
    note: 'Small, multilingual, quick on most laptops.',
    url: hf('Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q4_k_m.gguf'),
    size_bytes: 491400032,
    license: 'apache-2.0',
  },
  {
    name: 'Llama 3.2 1B',
    note: 'A solid general assistant for its size.',
    url: hf('bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q4_K_M.gguf'),
    size_bytes: 807694464,
    license: 'llama3.2',
  },
  {
    name: 'Gemma 3 1B',
    note: 'Careful, well-structured answers.',
    url: hf('ggml-org/gemma-3-1b-it-GGUF', 'gemma-3-1b-it-Q4_K_M.gguf'),
    size_bytes: 806058240,
    license: 'gemma',
  },
  {
    name: 'SmolLM2 1.7B',
    note: 'Noticeably smarter, still fits in a tab.',
    url: hf('HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF', 'smollm2-1.7b-instruct-q4_k_m.gguf'),
    size_bytes: 1055609536,
    license: 'apache-2.0',
  },
  {
    name: 'Qwen2.5 1.5B',
    note: 'The most capable here. Wants a recent machine.',
    url: hf('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf'),
    size_bytes: 1117320736,
    license: 'apache-2.0',
  },
];
