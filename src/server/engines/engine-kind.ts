// Which software an engine is, as far as it says, and the sampling fields that software honors.
// An OpenAI-compatible server takes any field and ignores what it does not implement, so the
// page offers a sampling field only for an engine known to read it.
import { SAMPLING_PARAMETERS } from '../../shared/protocol/inference-request.ts';

// An engine on this machine answers at once; this bounds the wait on one that accepts and then says nothing.
const KIND_CHECK_TIMEOUT_MS = 5000;

// The kinds of engine the node can tell apart.
const ENGINE_KINDS = ['llama-server', 'vllm', 'ollama', 'lm-studio', 'mlx', 'radiance', 'gpu-pool'] as const;
export type EngineKind = typeof ENGINE_KINDS[number];

// What each kind names itself as in `owned_by` of its /v1/models entries.
const OWNERS: Record<string, EngineKind> = {
  llamacpp: 'llama-server',
  vllm: 'vllm',
  radiance: 'radiance',
  'uswarm-pipeline': 'gpu-pool',
  'uswarm-pipeline-coop': 'gpu-pool',
};

// The sampling fields (SAMPLING_PARAMETERS) each kind reads from a chat or completion request,
// each read in that software's own source or documentation. A kind not listed, and an engine
// whose kind is not known, honors none of them as far as this node can tell.
const SAMPLING: Record<EngineKind, readonly string[]> = {
  // llama.cpp tools/server/server-schema.cpp (build b13304): top_p, temperature,
  // frequency_penalty, presence_penalty, seed and stop are each read from the request.
  'llama-server': SAMPLING_PARAMETERS,
  // vLLM vllm/entrypoints/openai/chat_completion/protocol.py: ChatCompletionRequest declares all six.
  vllm: SAMPLING_PARAMETERS,
  // Ollama openai/openai.go: FromChatRequest and FromCompleteRequest copy all six into the model's options.
  ollama: SAMPLING_PARAMETERS,
  // LM Studio's "Supported payload parameters" (lmstudio.ai/docs/developer/openai-compat/chat-completions)
  // list all six.
  'lm-studio': SAMPLING_PARAMETERS,
  // mlx-lm mlx_lm/server.py: the request handler reads all six from the body.
  mlx: SAMPLING_PARAMETERS,
  // radiance core/server/oai.cpp: all six are read and range-checked.
  radiance: SAMPLING_PARAMETERS,
  // The GPU Pool's own server (src/server/pipeline/cluster/openai-bridge.ts and coop-access.ts)
  // samples by temperature, top_p and seed and drops the rest.
  'gpu-pool': ['temperature', 'top_p', 'seed'],
};

// The sampling fields an engine of `kind` honors; none for an unknown kind.
export const samplingOf = (kind: EngineKind | null): string[] => (kind ? [...SAMPLING[kind]] : []);

async function ask(url: string, apiKey: string | null | undefined) {
  try {
    const response = await fetch(url, { headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {}, signal: AbortSignal.timeout(KIND_CHECK_TIMEOUT_MS), redirect: 'error' });
    if (!response.ok) {
      await response.body?.cancel();
      return null;
    }
    return await response.json();
  } catch (e) {
    if (e instanceof TypeError || e instanceof SyntaxError || e.name === 'TimeoutError') return null;
    throw e;
  }
}

// Which kind the engine at `url` (its OpenAI base URL, with `apiKey` its own key) is, from what
// it says of itself; null when it says nothing that tells.
//  - llama-server, vLLM, radiance and the GPU Pool name themselves in `owned_by` (OWNERS).
//  - Ollama lists its models at /api/tags, and LM Studio at /api/v1/models.
//  - mlx_lm.server lists its models with no `owned_by` at all.
export async function engineKindOf(url: string, apiKey?: string | null): Promise<EngineKind | null> {
  const api = url.replace(/\/+$/, '');
  const root = api.replace(/\/v1$/, '');
  const listed = await ask(`${api}/models`, apiKey);
  const entries = Array.isArray(listed?.data) ? listed.data.filter(entry => typeof entry?.id === 'string') : [];
  const owned = [...new Set<EngineKind | null>(entries.map(entry => OWNERS[entry.owned_by] ?? null))];
  if (owned.length === 1 && owned[0]) return owned[0];
  if (Array.isArray((await ask(`${root}/api/tags`, apiKey))?.models)) return 'ollama';
  if (Array.isArray((await ask(`${root}/api/v1/models`, apiKey))?.models)) return 'lm-studio';
  if (entries.length && entries.every(entry => !('owned_by' in entry))) return 'mlx';
  return null;
}
