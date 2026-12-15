// What a newcomer without an inference server is offered: where the engines install
// themselves, where to get one, and a few small models to begin with. This is the only
// place to edit when an installer moves its files or a better small model appears.
//
// In `locations`, a leading `~` is the home directory and `%NAME%` an environment variable.

const REGISTRY = 'https://registry.ollama.ai/v2/library';

// The engine a first model is fetched through: it downloads models over its own API.
// Read on 2026-11-19: https://docs.ollama.com/linux, /macos, /windows, /faq and /api/pull,
// https://ollama.com/install.sh and https://formulae.brew.sh/formula/ollama.
export const OLLAMA = {
  name: 'Ollama',
  binary: 'ollama',
  locations: {
    darwin: ['/usr/local/bin', '/opt/homebrew/bin', '/Applications/Ollama.app/Contents/Resources', '~/Applications/Ollama.app/Contents/Resources'],
    linux: ['/usr/local/bin', '/usr/bin', '/bin'],
    win32: ['%LOCALAPPDATA%/Programs/Ollama'],
  },
  download_url: {
    darwin: 'https://ollama.com/download/mac',
    linux: 'https://ollama.com/download/linux',
    win32: 'https://ollama.com/download/windows',
  },
  // Shown for the owner to run in a terminal; the node never runs an installer itself.
  // `needs` is the program without which the command means nothing.
  install_command: {
    darwin: {
      needs: { binary: 'brew', locations: { darwin: ['/opt/homebrew/bin', '/usr/local/bin'] } },
      command: 'brew install ollama',
    },
    linux: {
      needs: { binary: 'curl', locations: { linux: ['/usr/bin', '/bin'] } },
      command: 'curl -fsSL https://ollama.com/install.sh | sh',
    },
  },
};

// Engines that are recognized when installed. They fetch models their own way, so the
// owner is told how to start them and adds the address like any other engine.
// Read on 2026-11-19: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
// and https://lmstudio.ai/docs/cli/serve/server-start.
export const OTHER_ENGINES = [
  {
    name: 'llama-server',
    binary: 'llama-server',
    locations: { darwin: ['/opt/homebrew/bin', '/usr/local/bin'], linux: ['/usr/local/bin', '/usr/bin'] },
    start_command: 'llama-server -hf <user>/<repository>',
  },
  {
    name: 'mlx_lm.server',
    binary: 'mlx_lm.server',
    locations: { darwin: ['/opt/homebrew/bin', '/usr/local/bin', '~/.local/bin'] },
    start_command: 'mlx_lm.server --model <path-or-repo>',
  },
  {
    name: 'vLLM',
    binary: 'vllm',
    locations: { linux: ['/usr/local/bin', '/usr/bin', '~/.local/bin'], darwin: ['/opt/homebrew/bin', '/usr/local/bin', '~/.local/bin'] },
    start_command: 'vllm serve <path-or-repo>',
  },
  {
    name: 'LM Studio',
    binary: 'lms',
    locations: { darwin: ['~/.lmstudio/bin'], linux: ['~/.lmstudio/bin'], win32: ['~/.lmstudio/bin'] },
    start_command: 'lms server start',
  },
];

// Licenses under which a model may be served to anyone, paid or not, with nothing asked
// but keeping the notices. A starter model under any other license is not offered.
export const PERMISSIVE_LICENSES = ['Apache-2.0', 'MIT'];

// What is offered for download, not what a model is taken to be: once a model is on the
// device, its size, license and identity are read from the model itself.
// `name` is the model's tag in Ollama's library. `size_bytes` is the sum of the layers and
// the configuration in the tag's manifest at `source_url`, read on `verified_on`, and
// `license` the id of the license in the tag's license layer, read on the same day.
export const STARTER_MODELS = [
  {
    name: 'smollm2:135m',
    license: 'apache-2.0',
    publisher: 'Hugging Face',
    size_bytes: 270898672,
    source_url: `${REGISTRY}/smollm2/manifests/135m`,
    verified_on: '2026-11-19',
  },
  {
    name: 'qwen3:0.6b',
    license: 'apache-2.0',
    publisher: 'Alibaba',
    size_bytes: 522653767,
    source_url: `${REGISTRY}/qwen3/manifests/0.6b`,
    verified_on: '2026-11-19',
  },
  {
    name: 'qwen3:1.7b',
    license: 'apache-2.0',
    publisher: 'Alibaba',
    size_bytes: 1359293444,
    source_url: `${REGISTRY}/qwen3/manifests/1.7b`,
    verified_on: '2026-11-19',
  },
  {
    name: 'granite3.3:2b',
    license: 'apache-2.0',
    publisher: 'IBM',
    size_bytes: 1545321637,
    source_url: `${REGISTRY}/granite3.3/manifests/2b`,
    verified_on: '2026-11-19',
  },
  {
    name: 'phi4-mini:3.8b',
    license: 'mit',
    publisher: 'Microsoft',
    size_bytes: 2491876774,
    source_url: `${REGISTRY}/phi4-mini/manifests/3.8b`,
    verified_on: '2026-11-19',
  },
];
