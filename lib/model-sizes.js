// Parameter counts of well-known models whose usual names do not state one, so that a
// price can still be worked out from the name alone (lib/pricing.js). A name that states
// its size never reaches this table.
//
// `family` is a pattern for the model's own name: lowercase, without the publisher or
// directory in front, and without the quantization, `.gguf`, `:latest` and words such as
// `instruct` that say nothing about its size. It must match that whole name, so a variant
// (`phi4-multimodal`, `gemma3n`) is a different model and stays unknown until it has its
// own entry.
//
// To add a model: read its parameter count at the publisher's page, add an entry with
// that page as `source`, and add a name that reaches it to KNOWN_SIZES in
// tests/js/lib.test.js. More specific families go first.
//
// Every count was read at `source` on 2026-11-19. On ollama.com the untagged name is the
// tag given in the source; on huggingface.co the count is `safetensors.total` from the API.

const OLLAMA = 'https://ollama.com/library';
const HF = 'https://huggingface.co/api/models';

export const KNOWN_MODELS = [
  { family: 'phi-?4-mini', parameters: 3_836_021_760, source: `${HF}/microsoft/Phi-4-mini-instruct` },
  { family: 'phi-?4', parameters: 14_659_507_200, source: `${HF}/microsoft/phi-4` },
  { family: 'phi-?3', parameters: 3.82e9, source: `${OLLAMA}/phi3:mini` },
  { family: 'mistral-large(?:-24(?:07|11))?', parameters: 122_610_069_504, source: `${HF}/mistralai/Mistral-Large-Instruct-2411` },
  { family: 'mistral-small', parameters: 23.6e9, source: `${OLLAMA}/mistral-small:24b` },
  { family: 'mistral-nemo(?:-2407)?', parameters: 12_247_782_400, source: `${HF}/mistralai/Mistral-Nemo-Instruct-2407` },
  { family: 'mistral', parameters: 7.25e9, source: `${OLLAMA}/mistral:7b` },
  { family: 'mixtral', parameters: 46.7e9, source: `${OLLAMA}/mixtral:8x7b` },
  { family: 'codestral', parameters: 22.2e9, source: `${OLLAMA}/codestral:22b` },
  { family: 'devstral', parameters: 23.6e9, source: `${OLLAMA}/devstral:24b` },
  { family: 'gemma-?3', parameters: 3.88e9, source: `${OLLAMA}/gemma3:4b` },
  { family: 'gemma-?2', parameters: 9.24e9, source: `${OLLAMA}/gemma2:9b` },
  { family: 'llama-?3\\.3', parameters: 70.6e9, source: `${OLLAMA}/llama3.3:70b` },
  { family: 'llama-?3\\.2', parameters: 3.21e9, source: `${OLLAMA}/llama3.2:3b` },
  { family: 'llama-?3\\.1', parameters: 8.03e9, source: `${OLLAMA}/llama3.1:8b` },
  { family: 'llama-?3', parameters: 8.03e9, source: `${OLLAMA}/llama3:8b` },
  { family: 'llama-?2', parameters: 6.74e9, source: `${OLLAMA}/llama2:7b` },
  { family: 'codellama', parameters: 6.74e9, source: `${OLLAMA}/codellama:7b` },
  { family: 'tinyllama', parameters: 1.1e9, source: `${OLLAMA}/tinyllama:v1` },
  { family: 'llava', parameters: 7.24e9, source: `${OLLAMA}/llava:7b` },
  { family: 'deepseek-r1', parameters: 8.19e9, source: `${OLLAMA}/deepseek-r1:8b` },
  { family: 'gpt-oss', parameters: 20.9e9, source: `${OLLAMA}/gpt-oss:20b` },
  { family: 'qwen-?3', parameters: 8.19e9, source: `${OLLAMA}/qwen3:8b` },
  { family: 'qwen-?2\\.5-coder', parameters: 7.62e9, source: `${OLLAMA}/qwen2.5-coder:7b` },
  { family: 'qwen-?2\\.5', parameters: 7.62e9, source: `${OLLAMA}/qwen2.5:7b` },
  { family: 'qwq', parameters: 32_763_876_352, source: `${HF}/Qwen/QwQ-32B` },
];
