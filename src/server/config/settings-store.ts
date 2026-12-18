// The owner's settings: their defaults, the checks every value must pass, and `settings.json` in
// the data directory, which `SettingsStore` reads, carries old settings forward from and writes.
import { readFile, rename, writeFile } from 'node:fs/promises';
import { isIP } from 'node:net';

import { sealMap, unsealMapPreserving } from './secret-box.ts';
import { isAbsolute } from 'node:path';

import { DEFAULT_NEWCOMER_CREDIT, DEFAULT_NEWCOMER_CREDIT_BUDGET, DEFAULT_RECEIPT_CREDIT_CAP } from '../../shared/economy/credits.ts';
import { UNITS_PER_CREDIT } from '../../shared/economy/money.ts';
import { MAX_NICKNAME_LENGTH } from '../../shared/protocol/protocol.ts';
import { MAX_NAME_LENGTH } from '../../shared/protocol/inference-request.ts';
import { STATED_QUANTIZATIONS, statedQuantization } from '../../shared/models/quantization.ts';
import { DEFAULT_DHT_BOOTSTRAP } from '../network/dht.ts';
import { MAX_FOLDERS_PER_ENGINE, MAX_PATH_LENGTH, isEngineFolders } from '../engines/engine-paths.ts';
import { isRepoId } from '../models/hf-snapshot.ts';
import { DEFAULT_NOSTR_RELAYS } from '../network/discovery.ts';
import { DEFAULT_IROH_RELAYS } from '../network/swarm.ts';
import { UswarmError } from '../core/uswarm-error.ts';
import { log } from '../core/logger.ts';

const MAX_URLS = 16;
const MAX_PORT = 65535;
export const MAX_SHARED_MODELS = 256;
// The setting that listed the models kept from peers, when every other model was shared.
const LEGACY_PRIVATE_MODELS = 'private_models';
// Kept in the same file but no setting: the names of the models the engines have listed, so
// that a model is new only the first time (`SettingsStore.noteListed`). The oldest go first past the limit.
const LISTED_MODELS = 'listed_models';
const MAX_LISTED_MODELS = 4 * MAX_SHARED_MODELS;
const OWNER_ONLY = 0o600;
// The most any one amount of credit in the settings may be, in base units.
const MAX_AMOUNT = 1e12;
// The most a peer may ask per million tokens, read or written, whatever the model, in base units of credit:
// a bound on a lone provider that claims a huge model.
const DEFAULT_PRICE_CAP_PER_MILLION = 20_000_000;
const MAX_OWN_MACHINES = 64;
// Enough for every peer an owner could mean to turn away by hand, and a bound on the file.
const MAX_BLOCKED_PEERS = 1024;
const PEER_ID = /^[0-9a-f]{32}$/;
// Addresses that mean every interface at once, which a cluster helper never listens on.
// Canonicalized via WHATWG URL parsing so non-canonical IPv6 zeros (::0, 0:0:..., ::ffff:0.0.0.0) are caught too.
function isEveryInterface(ip) {
  if (ip === '0.0.0.0') return true;
  if (isIP(ip) !== 6) return false;
  try {
    const canonical = new URL(`http://[${ip}]/`).hostname;
    return canonical === '[::]' || canonical === '[::ffff:0:0]';
  } catch {
    return true;
  }
}
// Where the keyed API may listen: a host this machine answers on, written out, and a port. An
// address of every interface is taken only as the owner writes it; there is no default and no
// bare port that would mean it. Parsed by `listenAddressOf`.
const LISTEN_ADDRESS = /^(localhost|[0-9.]+|\[[0-9a-fA-F:.]+\]):([0-9]{1,5})$/;

// `{ host, port }` of an address as `api_listen` holds it, or null when it is none.
export function listenAddressOf(value) {
  const [, host, port] = (typeof value === 'string' && value.match(LISTEN_ADDRESS)) || [];
  const bare = host?.replace(/^\[|\]$/g, '');
  const valid = host !== undefined && (host === 'localhost' || isIP(bare) === (host.startsWith('[') ? 6 : 4)) && Number(port) >= 1 && Number(port) <= MAX_PORT;
  return valid ? { host: bare, port: Number(port) } : null;
}

// Probes cost credits, so no setting may spend them faster than this.
const MAX_SPOT_CHECKS_PER_MINUTE = 60;
const MAX_ENGINE_KEY_LENGTH = 4096;
// What an Authorization header can carry after "Bearer ": visible ASCII, no spaces.
const ENGINE_KEY = /^[\x21-\x7e]*$/;
// The longest context the built-in engine may be asked for, and the most layers it may be told to offload.
export const MAX_MANAGED_CTX_SIZE = 4 * 1024 * 1024;
export const MAX_MANAGED_GPU_LAYERS = 999;

export const DEFAULT_SETTINGS = {
  nickname: '',
  // Base URLs of OpenAI-compatible inference servers, e.g. http://localhost:11434/v1
  engines: [],
  // Bearer keys of the engines that need one, by engine URL. Each is sent to its own engine only,
  // is never shown back, and goes when its engine is taken off the list.
  engine_keys: {},
  // Where the folders an engine names its model files by are on this machine, by engine URL, for an
  // engine in a container: { "<engine url>": { "/models": "/data/models/rad" } }. The node reads a
  // model's file (its size, quantization, license card and fingerprint) only inside such a folder,
  // or where an engine on this machine names it. A folder goes when its engine is taken off the list.
  engine_paths: {},
  // Nostr relays where nodes post their addresses to find each other.
  nostr_relays: DEFAULT_NOSTR_RELAYS,
  // Entry points to the BitTorrent DHT, the other place where nodes find each other, each as host:port.
  dht_bootstrap: DEFAULT_DHT_BOOTSTRAP,
  // iroh relays that help two nodes connect and carry their traffic while they cannot connect directly.
  iroh_relays: DEFAULT_IROH_RELAYS,
  // Every amount of credit below is a whole number of base units (src/shared/economy/money.ts). A setting that
  // once counted credits of another size has a new name, so a file that holds the old one is
  // not misread (`SettingsStore.open` drops it).
  // How far a peer's balance with us may go below zero when nothing stands behind it: the credit a newcomer gets.
  newcomer_credit: DEFAULT_NEWCOMER_CREDIT,
  // Most extra credit a peer gets for work it did for others, known to us only from receipts.
  receipt_credit_cap: DEFAULT_RECEIPT_CREDIT_CAP,
  // Most all peers together may owe us with nothing behind it; past it, newcomers get no credit.
  newcomer_credit_budget: DEFAULT_NEWCOMER_CREDIT_BUDGET,
  // BitTorrent-style idle seeding: serve public peers freely while idle (0 active requests),
  // enforcing swarm ratio and credit limits under load.
  idle_seeding: true,
  // Most tokens one peer request may generate.
  max_tokens: 2048,
  // Names of models, as the engines report them, that are offered to peers. A model is private until its owner lists it here.
  shared_models: [],
  // Names or repositories of local models whose P2P file seeding the owner turned off individually.
  unseeded_models: [],
  // Names of shared models offered on the public network although their license does not clearly
  // allow that: the owner's own decision, taken model by model. A model whose license neither
  // allows nor forbids sharing otherwise reaches only the owner's groups. Nothing sets it for them.
  public_override: [],
  // Share a model the engines list for the first time, without being asked, when its license
  // is known to allow sharing. Off: every model is private until its owner shares it.
  share_new_models: false,
  // The owner's base price of a model, by the name its engine reports, as { input, output } in
  // base units of credit per million tokens read and written. Either part may be left out, and is then
  // the one its size suggests (src/shared/economy/pricing.ts). Demand moves it like any other.
  model_base_prices: {},
  // The owner's statement of a model's size, in bytes of weights, by the name its engine
  // reports, for a model whose size this node cannot read (one behind an engine on another
  // machine). It is used only while the size is unknown (src/server/models/model-facts.ts): a size read
  // from the weights or reported by the engine always wins.
  model_sizes: {},
  // The owner's statement of the Hugging Face repository a model's weights were converted from,
  // by the name its engine reports, for a model whose own files say nothing of it. It is used only
  // while nothing read gives one (src/server/models/model-facts.ts), puts the model in that repository's
  // listing, and is sent to peers as the owner's claim, which nothing checks.
  model_sources: {},
  // The owner's statement of how a model's weights are quantized, by the name its engine reports,
  // for a model whose files this node cannot read: one of STATED_QUANTIZATIONS (src/shared/models/quantization.ts).
  // It is used only while nothing read gives one (src/server/models/model-facts.ts), and is sent to peers as
  // the owner's claim, which nothing checks; a request's `provider.quantizations` routes by it.
  model_quantizations: {},
  // For a model from Hugging Face whose card is not on this device, ask huggingface.co once what
  // license the repository declares. Only the repository's name and revision are sent.
  license_lookup: true,
  // Name of a safety model one of the engines serves, asked about every peer request before it is answered. Empty for none.
  moderation_model: '',
  // Serve peers' requests that carry images. The built-in content check reads text only, so
  // this stays off unless the safety model above looks at images too. The owner's own
  // requests are never checked, and carry images whatever this says.
  peer_images: false,
  // Most peer requests served at once, across all peers.
  max_concurrent: 4,
  // Demand moves each model's price between these two multiples of its base price.
  price_floor: 1,
  price_ceiling: 4,
  // A peer asking more than this multiple of what the other peers serving the same model typically
  // ask is never asked; where it is the only one, the multiple is of the price the model's size
  // suggests. It holds for reading and for writing, each by itself.
  max_price: 4,
  // A peer asking more than this per million tokens, for reading or for writing, is never asked, whatever the model.
  price_cap_per_million: DEFAULT_PRICE_CAP_PER_MILLION,
  // Whether this node is in the public network as well as in its private groups (src/server/network/groups.ts).
  // Off, it announces itself only to its groups and refuses every peer that is not a member.
  public_network: true,
  // Peer ids this node never admits, serves, asks, or tells others of, whatever its groups say.
  blocked_peers: [],
  // Whether paired machines in `own_machines` may view and control this node remotely over iroh QUIC.
  allow_own_control: true,
  // Relay-only privacy mode: strips direct IP addresses from announcements and dials, disables
  // Mainline DHT IP announcements, and hides your nickname from peers.
  privacy_relay_only: false,
  // Check now and then that a peer answers like the model it claims (src/server/economy/spot-checks.ts):
  // about one probe in this many requests to the network for a model, 0 for none, and never
  // more than `spot_checks_per_minute`. A probe is billed like any request.
  spot_check_every: 50,
  spot_checks_per_minute: 2,
  // Whether peers may download verified weights of models you share over iroh QUIC (opt-in).
  share_model_files: false,
  // Whether verified models stored in `models_dir` are seeded over iroh QUIC even when no engine has them loaded (opt-in).
  seed_models_dir: false,
  // Folder where P2P-downloaded model files are saved; empty uses `<data-dir>/models`.
  models_dir: '',
  // A Hugging Face access token, for downloading from and listing the files of gated repositories.
  // It is sent to huggingface.co only (never to a download's CDN redirect, and never by the license
  // lookup), is never shown back (the state carries `has_hf_token`), and is kept sealed where the
  // desktop app can seal it. Empty for none.
  hf_token: '',
  // The context window, in tokens, the built-in llama-server is started with (`-c`); 0 leaves it to
  // llama-server, which takes the model's own.
  managed_ctx_size: 0,
  // How many layers the built-in llama-server puts on the GPU (`-ngl`); -1 leaves it to llama-server.
  managed_gpu_layers: -1,
  // The rest take effect only in the desktop app, which can register itself with the system,
  // tell how long the owner has been away, and update itself.
  start_at_login: false,
  // Peers are served only once keyboard and mouse have been untouched for `idle_minutes`.
  share_when_idle: false,
  idle_minutes: 10,
  // Peers are served only while the machine is not running on its battery.
  share_on_ac_only: false,
  // Look for a new version at every launch.
  // Off by default until release builds are cryptographically signed.
  auto_update: false,
  // Show desktop notifications for a peer's first connection this session, a finished download,
  // serving stopped by the content check and a group joined, a few at a time (src/desktop/system/).
  desktop_notifications: false,
  // The address, as host:port, of a second listener that serves the inference API alone, to
  // whoever holds one of the owner's API keys (src/server/http/api-keys.ts). Empty: none. It does not
  // encrypt: anything beyond this machine reaches it through TLS in front of it.
  api_listen: '',
  // Running one large model across the owner's own machines (src/server/cluster/cluster.ts).
  // Peer ids of the owner's other machines, paired by code. Only these may use this machine as
  // a cluster helper, or be used as one.
  own_machines: [],
  // Lend this machine's memory to a model one of the owner's other machines runs, through
  // llama.cpp's rpc-server. It has no authentication of its own, so this needs an interface
  // chosen by the owner and the owner's word that the network on it is trusted.
  cluster_helper: false,
  // The address of the interface a helper's tunnel listens on. Never every interface at once.
  cluster_interface: '',
  cluster_network_trusted: false,
  // As the main machine: the helpers to spread a model across, and the GGUF file of that model.
  cluster_helpers: [],
  cluster_model: '',
  // Multi-peer pipeline-parallel inference cluster (Apple MLX + NVIDIA CUDA + AMD ROCm) over iroh QUIC.
  // Lend this GPU only to the owner's own HMAC-paired devices (`own_machines`); friends and public peers cannot use it.
  pipeline_own_helper: false,
  // Lend this GPU to the owner's paired devices AND friends in shared private groups.
  pipeline_helper: false,
  // Opt-in: let any peer on the Public Swarm pool layers on this GPU (Shielded Privacy enforced; 1 public session max).
  pipeline_public_helper: false,
  // When true, non-owner peers (friends & Public Swarm) can only use models whose shards are already cached on disk (no surprise remote downloads).
  pipeline_helper_cached_only: false,
  // Optional allowlist of Hugging Face repo IDs (e.g. `Qwen/Qwen4-35B-A3B-FP8`) non-owner peers may run on this GPU; empty allows any model.
  pipeline_helper_models: [],
  // When starting a GPU Pool, automatically include available Public Swarm GPU helpers alongside paired machines.
  pipeline_use_public_swarm: false,
  // Which swarm a GPU Pool joins automatically (1 model = 1 swarm): 'auto' | 'public' | 'private' | <private group id>.
  pipeline_swarm: 'auto',
  // Hard GPU / unified-memory cap in GB for GPU Pool workers (0 = Auto: 75% of Apple Silicon unified memory, or full GPU VRAM).
  pipeline_max_vram_gb: 0,
  pipeline_gpu_devices: '',
  // Per-GPU individual overrides keyed by GPU index ("0", "1", ...): { use?, lend?, max_vram_gb? }.
  pipeline_gpu_configs: {},
  // LRU disk cap in GB for auto-downloaded GPU Pool layer shards (default 50 GB; 0 = unlimited).
  pipeline_max_shard_cache_gb: 50,
  // Offload cold MoE experts into host system RAM with a GPU VRAM-LRU cache so huge 185B-350B MoEs
  // run on 24-64 GB GPUs without OOMing (zero overhead when a model fits entirely in VRAM).
  pipeline_ram_offload: true,
  pipeline_backend: 'auto',
  pipeline_python: '',
  pipeline_model_dir: '',
  pipeline_draft_dir: '',
  pipeline_helpers: [],
  pipeline_wire_dtype: 'auto',
  // Weight quantization for GPU Pool splits: 0 = Auto (native FP8/BF16, auto-INT4 when VRAM is tight), 4 = INT4, 8 = INT8.
  pipeline_quantize_bits: 0,
  // Head-and-Tail split mode: keeps opening layers + embed_tokens and closing layers + lm_head
  // locally so helpers receive intermediate activations rather than raw prompt/reply text directly.
  // Helpers can still reconstruct text from activations, so use trusted helpers for sensitive chats.
  pipeline_shielded: true,
  // All-Cloud Mode: runs 100% of layers on remote GPUs with 0 local layers (helpers receive full prompts and replies).
  pipeline_all_cloud: false,
  // Symmetric Co-op Access: peers contributing layers to a cluster automatically get access to chat
  // with the pooled model through their own µSwarm Chat & local OpenAI endpoint.
  pipeline_symmetric_access: true,
};

function isUrl(value, protocols) {
  if (typeof value !== 'string' || !URL.canParse(value)) return false;
  return protocols.includes(new URL(value).protocol);
}

const urlList = protocols => value =>
  Array.isArray(value) && value.length <= MAX_URLS && value.every(url => isUrl(url, protocols));

// A host name or IPv4 address, then a port: the DHT speaks IPv4 only.
function isHostAndPort(value) {
  const [host, port, ...rest] = typeof value === 'string' ? value.split(':') : [];
  if (rest.length !== 0 || !host || !/^[a-z0-9.-]+$/i.test(host) || !/^[0-9]+$/.test(port ?? '')) return false;
  if (/^[0-9.]+$/.test(host) && isIP(host) !== 4) return false;
  return Number(port) >= 1 && Number(port) <= MAX_PORT;
}

const peerIdList = most => v => Array.isArray(v) && v.length <= most
  && v.every(id => typeof id === 'string' && PEER_ID.test(id)) && new Set(v).size === v.length;
const isPeerIdList = peerIdList(MAX_OWN_MACHINES);
const isNameList = most => v => Array.isArray(v) && v.length <= most && v.every(name => typeof name === 'string');
const isModelList = isNameList(MAX_SHARED_MODELS);
const isMap = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const isEngineKeys = v => isMap(v) && Object.keys(v).length <= MAX_URLS
  && Object.entries(v).every(([url, key]) => isUrl(url, ['http:', 'https:']) && typeof key === 'string' && key.length <= MAX_ENGINE_KEY_LENGTH && ENGINE_KEY.test(key));
const isEnginePaths = v => isMap(v) && Object.keys(v).length <= MAX_URLS && Object.entries(v).every(([url, folders]) => isUrl(url, ['http:', 'https:']) && isEngineFolders(folders));
const isWholeAmount = v => Number.isSafeInteger(v) && v > 0;
// A repository id a catalog can carry as it is written.
const isSource = v => isRepoId(v) && v.length <= MAX_NAME_LENGTH;
// A map from model names, as many as may be shared, to values that each pass `isValue`.
const isPerModel = isValue => v => isMap(v) && Object.keys(v).length <= MAX_SHARED_MODELS
  && Object.entries(v).every(([name, value]) => name.length <= MAX_NAME_LENGTH && isValue(value));
const PRICE_PARTS = ['input', 'output'];
// A price of the owner's: one or both parts, each a positive whole number of base units of credit per million tokens, and nothing else.
const isOwnerPrice = v => isMap(v) && Object.keys(v).length > 0
  && Object.entries(v).every(([part, credits]: [string, any]) => PRICE_PARTS.includes(part) && isWholeAmount(credits) && credits <= MAX_AMOUNT);
const positiveInteger = [v => Number.isInteger(v) && v > 0, 'Must be a positive integer'];
const positiveNumber = [v => Number.isFinite(v) && v > 0, 'Must be a positive number'];
const boolean = [v => typeof v === 'boolean', 'Must be true or false'];
// How an amount of credit is named to whoever sends one: settings count in base units, whatever a person reads.
const WHOLE_CREDIT = `whole number of base units of credit (${UNITS_PER_CREDIT.toLocaleString('en-US')} to a credit)`;
const credits = [v => Number.isSafeInteger(v) && v >= 0, `Must be a ${WHOLE_CREDIT}, zero or more`];

const RULES = {
  nickname: [v => typeof v === 'string' && v.length <= MAX_NICKNAME_LENGTH, `Must be ${MAX_NICKNAME_LENGTH} characters or less`],
  engines: [urlList(['http:', 'https:']), 'Each engine must be an http or https URL'],
  engine_keys: [isEngineKeys, `Must map at most ${MAX_URLS} engine URLs each to a key of up to ${MAX_ENGINE_KEY_LENGTH} visible characters without spaces, or to "" to remove it`],
  engine_paths: [isEnginePaths, `Must map at most ${MAX_URLS} engine URLs each to at most ${MAX_FOLDERS_PER_ENGINE} folders the engine names, each to the same folder on this machine, both full paths written without . or .. or a trailing slash`],
  nostr_relays: [urlList(['ws:', 'wss:']), 'Each Nostr relay must be a ws or wss URL'],
  dht_bootstrap: [v => Array.isArray(v) && v.length <= MAX_URLS && v.every(isHostAndPort), 'Each DHT bootstrap node must be host:port'],
  iroh_relays: [urlList(['http:', 'https:']), 'Each iroh relay must be an http or https URL'],
  newcomer_credit: [v => Number.isSafeInteger(v) && v > 0, `Must be a ${WHOLE_CREDIT}, 1 or more`],
  receipt_credit_cap: credits,
  newcomer_credit_budget: credits,
  idle_seeding: boolean,
  max_tokens: positiveInteger,
  moderation_model: [v => typeof v === 'string' && v.length <= MAX_NAME_LENGTH, `Must be a model name of ${MAX_NAME_LENGTH} characters or less`],
  peer_images: boolean,
  max_concurrent: positiveInteger,
  price_floor: positiveNumber,
  price_ceiling: positiveNumber,
  max_price: positiveNumber,
  price_cap_per_million: [v => Number.isSafeInteger(v) && v > 0, `Must be a ${WHOLE_CREDIT} per million tokens, 1 or more`],
  public_network: boolean,
  blocked_peers: [peerIdList(MAX_BLOCKED_PEERS), `Must be a list of at most ${MAX_BLOCKED_PEERS} different peer ids, each 32 lowercase hexadecimal characters`],
  allow_own_control: boolean,
  privacy_relay_only: boolean,
  spot_check_every: [v => Number.isSafeInteger(v) && v >= 0, 'Must be a whole number of requests, or 0 for no spot checks'],
  spot_checks_per_minute: [v => Number.isInteger(v) && v >= 0 && v <= MAX_SPOT_CHECKS_PER_MINUTE, `Must be a whole number from 0 to ${MAX_SPOT_CHECKS_PER_MINUTE}`],
  shared_models: [isModelList, `Must be a list of at most ${MAX_SHARED_MODELS} model names`],
  unseeded_models: [isModelList, `Must be a list of at most ${MAX_SHARED_MODELS} model names`],
  share_new_models: boolean,
  public_override: [isModelList, `Must be a list of at most ${MAX_SHARED_MODELS} model names`],
  model_sizes: [isPerModel(isWholeAmount), `Must map at most ${MAX_SHARED_MODELS} model names each to a size in whole bytes, 1 or more`],
  model_sources: [isPerModel(isSource), `Must map at most ${MAX_SHARED_MODELS} model names each to a Hugging Face repository id, such as Qwen/Qwen3-0.6B`],
  model_quantizations: [isPerModel(label => statedQuantization(label) !== null), `Must map at most ${MAX_SHARED_MODELS} model names each to one of ${STATED_QUANTIZATIONS.join(', ')}`],
  model_base_prices: [isPerModel(isOwnerPrice), `Must map at most ${MAX_SHARED_MODELS} model names each to { input, output }: each a ${WHOLE_CREDIT} per million tokens, 1 or more, either of which may be left out`],
  license_lookup: boolean,
  start_at_login: boolean,
  share_when_idle: boolean,
  // Zero is allowed: the owner is then always away long enough.
  idle_minutes: [v => Number.isInteger(v) && v >= 0, 'Must be a whole number of minutes, zero or more'],
  share_on_ac_only: boolean,
  auto_update: boolean,
  desktop_notifications: boolean,
  api_listen: [v => v === '' || listenAddressOf(v) !== null, 'Must be host:port, the host an address of this machine (127.0.0.1, [::1], 0.0.0.0 for every interface...) or localhost, and the port 1 to 65535; or empty for none'],
  own_machines: [isPeerIdList, `Must be a list of at most ${MAX_OWN_MACHINES} peer ids`],
  cluster_helper: boolean,
  cluster_interface: [v => v === '' || (isIP(v) !== 0 && !isEveryInterface(v)), 'Must be the address of one network interface, or empty for none'],
  cluster_network_trusted: boolean,
  cluster_helpers: [isPeerIdList, `Must be a list of at most ${MAX_OWN_MACHINES} peer ids`],
  share_model_files: boolean,
  seed_models_dir: boolean,
  models_dir: [v => v === '' || (typeof v === 'string' && v.length <= MAX_PATH_LENGTH && !v.includes('\0') && isAbsolute(v)), 'Must be an absolute folder path, or empty for the default models folder'],
  hf_token: [v => typeof v === 'string' && v.length <= MAX_ENGINE_KEY_LENGTH && ENGINE_KEY.test(v), `Must be a token of up to ${MAX_ENGINE_KEY_LENGTH} visible characters without spaces, or "" to remove it`],
  managed_ctx_size: [v => Number.isInteger(v) && v >= 0 && v <= MAX_MANAGED_CTX_SIZE, `Must be a whole number of tokens up to ${MAX_MANAGED_CTX_SIZE}, or 0 for the model's own`],
  managed_gpu_layers: [v => Number.isInteger(v) && v >= -1 && v <= MAX_MANAGED_GPU_LAYERS, `Must be a whole number of layers from 0 to ${MAX_MANAGED_GPU_LAYERS}, or -1 to leave it to llama-server`],
  cluster_model: [v => v === '' || (typeof v === 'string' && v.length <= MAX_PATH_LENGTH && isAbsolute(v)), 'Must be the full path of a GGUF file, or empty for none'],
  pipeline_own_helper: boolean,
  pipeline_helper: boolean,
  pipeline_public_helper: boolean,
  pipeline_helper_cached_only: boolean,
  pipeline_helper_models: [
    v => Array.isArray(v) && v.length <= 64 && v.every(m => typeof m === 'string' && m.trim().length > 0 && m.length <= MAX_NAME_LENGTH && !m.includes('\0') && !m.includes('..')),
    'Must be a list of at most 64 model names or Hugging Face repo ids',
  ],
  pipeline_use_public_swarm: boolean,
  pipeline_swarm: [v => typeof v === 'string' && (/^(auto|public|private)$/.test(v) || /^[0-9a-f]{16,64}$/.test(v)), 'Must be auto, public, private, or a group id'],
  pipeline_max_vram_gb: [v => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 4096, 'Must be 0 (Auto) or a memory cap in GB up to 4096'],
  pipeline_gpu_devices: [v => typeof v === 'string' && v.length <= 64 && (v === '' || /^\d+(,\d+)*$/.test(v)), 'Must be empty (all GPUs) or comma-separated GPU indices like 0 or 0,1'],
  pipeline_gpu_configs: [v => {
    if (!v || typeof v !== 'object' || Array.isArray(v)) return false;
    const entries = Object.entries(v);
    if (entries.length > 32) return false;
    for (const [idx, cfg] of entries) {
      if (!/^\d+$/.test(idx)) return false;
      if (!cfg || typeof cfg !== 'object' || Array.isArray(cfg)) return false;
      const c = cfg as Record<string, unknown>;
      for (const k of Object.keys(c)) {
        if (k !== 'use' && k !== 'lend' && k !== 'max_vram_gb') return false;
      }
      if (c.use !== undefined && typeof c.use !== 'boolean') return false;
      if (c.lend !== undefined && !['off', 'own', 'private', 'public'].includes(String(c.lend))) return false;
      if (c.max_vram_gb !== undefined && (typeof c.max_vram_gb !== 'number' || !Number.isFinite(c.max_vram_gb) || c.max_vram_gb < 0 || c.max_vram_gb > 4096)) return false;
    }
    return true;
  }, 'Must be a map of GPU index to { use?, lend?, max_vram_gb? }'],
  pipeline_max_shard_cache_gb: [v => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 10000, 'Must be 0 (unlimited) or a shard cache cap in GB up to 10000'],
  pipeline_ram_offload: boolean,
  pipeline_backend: [v => ['auto', 'mlx', 'torch'].includes(v), 'Must be one of auto, mlx, or torch'],
  pipeline_python: [v => v === '' || (typeof v === 'string' && v.length <= MAX_PATH_LENGTH && !v.includes('\0')), 'Must be a Python executable path, or empty for default python3'],
  pipeline_model_dir: [
    v => v === '' || (typeof v === 'string' && v.length <= MAX_PATH_LENGTH && !v.includes('\0') && (isAbsolute(v) || /^[\w.-]+\/[\w.-]+$/.test(v))),
    'Must be an absolute model snapshot folder path, a Hugging Face repo id (org/model), or empty for none',
  ],
  pipeline_draft_dir: [
    v => v === '' || (typeof v === 'string' && v.length <= MAX_PATH_LENGTH && !v.includes('\0') && (isAbsolute(v) || /^[\w.-]+\/[\w.-]+$/.test(v))),
    'Must be an absolute draft model folder path, a Hugging Face repo id (org/model), or empty for Auto',
  ],
  pipeline_helpers: [isPeerIdList, `Must be a list of at most ${MAX_OWN_MACHINES} peer ids`],
  pipeline_wire_dtype: [v => ['auto', 'bf16', 'int8', 'int4', 'mxfp8'].includes(v), 'Must be one of auto, bf16, int8, int4, or mxfp8'],
  pipeline_quantize_bits: [v => v === 0 || v === 4 || v === 8, 'Must be 0 (Auto), 4 (INT4), or 8 (INT8)'],
  pipeline_shielded: boolean,
  pipeline_all_cloud: boolean,
  pipeline_symmetric_access: boolean,
};

// What must hold between settings that are each acceptable, as [setting to blame, whether it holds, reason].
const TOGETHER: [string, (s: any) => boolean, string][] = [
  ['engine_keys', s => Object.keys(s.engine_keys).every(url => s.engines.includes(url)), 'Each key must belong to one of the engines'],
  ['engine_paths', s => Object.keys(s.engine_paths).every(url => s.engines.includes(url)), 'Each engine\'s folders must belong to one of the engines'],
  ['price_ceiling', s => s.price_ceiling >= s.price_floor, 'Must be at least price_floor'],
  // A budget smaller than one newcomer's credit would cut that credit short without saying so.
  ['newcomer_credit_budget', s => s.newcomer_credit_budget >= s.newcomer_credit, 'Must be at least the credit one newcomer gets (newcomer_credit)'],
  ['cluster_interface', s => !s.cluster_helper || s.cluster_interface !== '', 'Choose the network interface other machines reach this one on before helping them'],
  ['cluster_network_trusted', s => !s.cluster_helper || s.cluster_network_trusted, 'Confirm that the network is one you trust before helping other machines'],
  ['cluster_helpers', s => s.cluster_helpers.every(id => s.own_machines.includes(id)), 'Every helper must be one of your own machines'],
  ['pipeline_helpers', s => s.pipeline_helpers.every(id => s.own_machines.includes(id)), 'Every pipeline helper must be one of your own machines'],
  ['privacy_relay_only', s => !s.privacy_relay_only || s.iroh_relays.length > 0, 'Relay-only privacy mode requires at least one iroh relay'],
];

// A settings change refused as a whole: `errors` maps each setting at fault to what is wrong with
// it. The HTTP layer answers it with 400 and `errors`.
export class InvalidSettingsError extends UswarmError {
  static status = 400;
  static code = 'invalid_settings' as const;

  declare errors: Record<string, string>;
  constructor(errors) {
    super(`Invalid settings: ${Object.entries(errors).map(([key, reason]) => `${key}: ${reason}`).join('; ')}`, { details: { errors } });
    this.errors = errors;
  }
}

// The engine keys after a change. The page never sees the keys held, so a change names only
// those it sets, and "" for those it removes. An engine taken off the list takes its key along;
// a key the change sets for an engine not on the list is kept here, to be refused as a whole.
function engineKeys(current, changed, engines) {
  return Object.fromEntries(Object.entries({ ...current, ...changed })
    .filter(([url, key]) => key !== '' && (engines.includes(url) || Object.hasOwn(changed, url))));
}

// Returns `current` with `patch` applied. Throws InvalidSettingsError unless every key in `patch` is
// a known setting with an acceptable value and the result still makes sense as a whole.
function applySettings(current, patch) {
  const errors = {};
  for (const [key, value] of Object.entries(patch)) {
    if (!Object.hasOwn(RULES, key)) errors[key] = 'Unknown setting';
    else if (!RULES[key][0](value)) errors[key] = RULES[key][1];
  }
  const next = { ...current, ...structuredClone(patch) };
  if (!Object.keys(errors).length) {
    next.engine_keys = engineKeys(current.engine_keys, patch.engine_keys ?? {}, next.engines);
    // An engine taken off the list takes its folders along; folders a change names for an engine not on it are refused below.
    next.engine_paths = Object.fromEntries(Object.entries(next.engine_paths).filter(([url]) => next.engines.includes(url) || Object.hasOwn(patch.engine_paths ?? {}, url)));
    for (const [key, holds, reason] of TOGETHER) if (!holds(next)) errors[key] = reason;
  }
  if (Object.keys(errors).length) throw new InvalidSettingsError(errors);
  return next;
}

// Settings persisted as JSON. A change is validated as a whole and saved before it takes effect.
export class SettingsStore {
  #path;
  #values;
  #legacyPrivate;
  #listed;
  #secretBox;
  #lockedEngineKeys: Record<string, string>;
  #lockedHfToken: string | null;
  #turn = Promise.resolve();

  constructor(path, values, legacyPrivate, listed, secretBox = null, lockedEngineKeys: Record<string, string> = {}, lockedHfToken: string | null = null) {
    this.#path = path;
    this.#values = values;
    this.#legacyPrivate = legacyPrivate;
    this.#listed = listed;
    this.#secretBox = secretBox;
    this.#lockedEngineKeys = { ...lockedEngineKeys };
    this.#lockedHfToken = lockedHfToken;
  }

  #serialized(work) {
    const running = this.#turn.catch(() => {}).then(work);
    this.#turn = running.catch(() => {});
    return running;
  }

  static async open(path, { secretBox = null } = {}) {
    let stored: Record<string, any> = {};
    try {
      stored = JSON.parse(await readFile(path, 'utf8'));
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
    }
    const { [LEGACY_PRIVATE_MODELS]: legacyPrivate, [LISTED_MODELS]: listed = [], ...current } = stored;
    let lockedEngineKeys: Record<string, string> = {};
    let lockedHfToken: string | null = null;
    if (current.engine_keys && typeof current.engine_keys === 'object' && !Array.isArray(current.engine_keys)) {
      const opened = unsealMapPreserving(current.engine_keys, secretBox);
      current.engine_keys = opened.plain;
      lockedEngineKeys = opened.locked;
    }
    if (typeof current.hf_token === 'string') {
      const opened = unsealMapPreserving({ hf_token: current.hf_token }, secretBox);
      current.hf_token = opened.plain.hf_token ?? '';
      lockedHfToken = opened.locked.hf_token ?? null;
    }
    if (legacyPrivate !== undefined && !isModelList(legacyPrivate)) throw new InvalidSettingsError({ [LEGACY_PRIVATE_MODELS]: RULES.shared_models[1] });
    if (!isNameList(MAX_LISTED_MODELS)(listed)) throw new InvalidSettingsError({ [LISTED_MODELS]: `Must be a list of at most ${MAX_LISTED_MODELS} model names` });
    // A file written by another version may hold settings this one does not have. Those are
    // left out, so an upgrade never stops a node; a known setting with a bad value still does.
    const isKnown = key => Object.hasOwn(RULES, key);
    const unknown = Object.keys(current).filter(key => !isKnown(key));
    if (unknown.length) log.warn(`[settings] ignored stored settings this version does not have: ${unknown.join(', ')}`);
    const values = applySettings(DEFAULT_SETTINGS, Object.fromEntries(Object.entries(current).filter(([key]) => isKnown(key))));
    return new SettingsStore(path, values, legacyPrivate ?? null, listed, secretBox, lockedEngineKeys, lockedHfToken);
  }

  get(key) {
    return this.#values[key];
  }

  all() {
    return structuredClone(this.#values);
  }

  // The settings as `patch` would leave them, without saving anything. Throws InvalidSettingsError like `update`.
  preview(patch) {
    return applySettings(this.#values, patch);
  }

  update(patch) {
    return this.#serialized(async () => {
      const next = applySettings(this.#values, patch);
      const nextLockedKeys = { ...this.#lockedEngineKeys };
      for (const url of Object.keys(nextLockedKeys)) {
        if (next.engine_keys[url] || (Object.hasOwn(patch, 'engines') && !next.engines.includes(url))) {
          delete nextLockedKeys[url];
        }
      }
      const nextLockedHf = Object.hasOwn(patch, 'hf_token') ? null : this.#lockedHfToken;
      await this.#save(next, this.#listed, this.#legacyPrivate, nextLockedKeys, nextLockedHf);
    });
  }

  // A file from before sharing was chosen model by model lists the models kept private,
  // and every other model was shared. That choice is carried over once: of `names`, the
  // models the engines list now, those not kept private are shared, and the file is
  // written in the new form. A model that appears later starts private like any other.
  carryOverSharing(names) {
    return this.#serialized(async () => {
      if (!this.#legacyPrivate) return;
      const kept = this.#legacyPrivate;
      const shared = [...new Set([...this.#values.shared_models, ...names.filter(name => !kept.includes(name))])].slice(0, MAX_SHARED_MODELS);
      await this.#save(applySettings(this.#values, { shared_models: shared }), this.#listed, null);
      log.warn(`[settings] sharing is now chosen model by model: ${shared.length} of the ${names.length} models the engines list stay shared, the rest are private`);
    });
  }

  // Notes the models the engines list now, as { name, allowed }, where `allowed` says whether
  // the model's license is known to allow sharing it. Of those never listed before, the allowed
  // ones are shared when `share_new_models` is on. Every name is remembered either way, so a
  // model is new once: turning the setting on later, or a model its owner took back, shares
  // nothing that was listed before. Resolves to the names it shared.
  noteListed(models: { name: string; allowed: boolean }[]) {
    return this.#serialized(async () => {
      const fresh = [...new Map(models.filter(({ name }) => !this.#listed.includes(name)).map(model => [model.name, model])).values()];
      if (!fresh.length) return [];
      const wanted = this.#values.share_new_models ? fresh.filter(model => model.allowed && !this.#values.shared_models.includes(model.name)).map(model => model.name) : [];
      const sharedModels = [...this.#values.shared_models, ...wanted].slice(0, MAX_SHARED_MODELS);
      const shared = wanted.filter(name => sharedModels.includes(name));
      const nextListed = [...this.#listed, ...fresh.map(model => model.name)].slice(-MAX_LISTED_MODELS);
      await this.#save(applySettings(this.#values, { shared_models: sharedModels }), nextListed, this.#legacyPrivate);
      if (shared.length) log.warn(`[settings] shared new models, as their licenses allow: ${shared.join(', ')}`);
      return shared;
    });
  }

  async #save(next, nextListed, nextLegacyPrivate, nextLockedKeys = this.#lockedEngineKeys, nextLockedHf = this.#lockedHfToken) {
    // Until the old list has been carried over it stays in the file, so a node that stops first loses nothing.
    // Preserved sealed secrets that could not be decrypted here stay untouched on disk.
    const sealedKeys = sealMap(next.engine_keys, this.#secretBox) as Record<string, string>;
    const mergedKeys = { ...nextLockedKeys, ...sealedKeys };
    const sealedHf = next.hf_token
      ? (sealMap({ hf_token: next.hf_token }, this.#secretBox) as Record<string, string>).hf_token
      : (nextLockedHf ?? '');
    const stored = {
      ...next,
      engine_keys: mergedKeys,
      hf_token: sealedHf,
      ...(nextListed.length && { [LISTED_MODELS]: nextListed }),
      ...(nextLegacyPrivate && { [LEGACY_PRIVATE_MODELS]: nextLegacyPrivate }),
    };
    // Through a rename, so a crash never leaves half a file. Readable by its owner only: an RPC URL can carry a key.
    await writeFile(`${this.#path}.tmp`, JSON.stringify(stored, null, 2), { mode: OWNER_ONLY, flush: true });
    await rename(`${this.#path}.tmp`, this.#path);
    this.#values = next;
    this.#listed = nextListed;
    this.#legacyPrivate = nextLegacyPrivate;
    this.#lockedEngineKeys = nextLockedKeys;
    this.#lockedHfToken = nextLockedHf;
  }
}
