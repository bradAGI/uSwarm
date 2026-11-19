// Finds inference servers already running on this machine, so the owner picks
// from a list instead of typing addresses.

export const OLLAMA_URL = 'http://localhost:11434/v1';

// Where each engine listens when started with its defaults.
export const KNOWN_ENGINES = [
  { name: 'Ollama', url: OLLAMA_URL },
  { name: 'LM Studio', url: 'http://localhost:1234/v1' },
  { name: 'llama-server', url: 'http://localhost:9931/v1' },
  // MLX's and LocalAI's default, and llama-server's in builds that do not use 9931.
  { name: 'MLX, LocalAI or llama-server', url: 'http://localhost:8080/v1' },
  { name: 'vLLM', url: 'http://localhost:8000/v1' },
  { name: 'Jan', url: 'http://localhost:1337/v1' },
  { name: 'KoboldCpp', url: 'http://localhost:5001/v1' },
  { name: 'text-generation-webui or TabbyAPI', url: 'http://localhost:5000/v1' },
  { name: 'GPT4All', url: 'http://localhost:4891/v1' },
];

// A port with nothing behind it refuses at once; this bounds the wait on one that accepts and then says nothing.
const PROBE_TIMEOUT_MS = 2000;

// The models an engine at `url` lists, or null when nothing usable answers there.
async function probe(url, apiKey) {
  let listing;
  try {
    const response = await fetch(`${url}/models`, {
      headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {},
      signal: AbortSignal.timeout(PROBE_TIMEOUT_MS),
    });
    if (!response.ok) return null;
    listing = await response.json();
  } catch (e) {
    // Nothing listening, no answer in time, or an answer that is not JSON: not an engine.
    if (e instanceof TypeError || e instanceof SyntaxError || e.name === 'TimeoutError') return null;
    throw e;
  }
  if (!Array.isArray(listing?.data)) return null;
  // Another Sidecar node answers the same API; using it as an engine would relay requests in a loop.
  if (listing.data.some(model => model?.sidecar)) return null;
  return listing.data.map(model => model?.id).filter(id => typeof id === 'string');
}

// Resolves to the candidates that answered, each with the model names it serves.
export async function detectEngines({ candidates = KNOWN_ENGINES, apiKey } = {}) {
  const found = await Promise.all(candidates.map(async candidate => {
    const models = await probe(candidate.url, apiKey);
    return models && { ...candidate, models };
  }));
  return found.filter(Boolean);
}
