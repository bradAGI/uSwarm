// NodeState, the object `GET /api/state` answers and `/api/events` pushes: what
// `StateAssembler.state()` (src/server/facade/services/state-assembler.ts) builds, typed once for the
// node, the page and the API client (src/shared/protocol/api-client.ts). Its top-level keys are the
// `State` schema's properties in docs/openapi.yaml (tests/packaging/node-state.test.ts holds the two
// together). Each part names the fields the node writes; the index signatures leave room for the
// rest, since most parts carry more than any one reader uses. Amounts of credit are base units.

// A price, base units of credit per million tokens read (`input`) and written (`output`).
export interface StatePrice {
  input: number;
  output: number;
}

// How a model is identified: the kind of fingerprint (`sha256`, `sha256-parts`, `hf-revision`) and its value.
export interface StateFingerprint {
  kind: string;
  value: string;
}

// What a model showed it can do; null until it was asked.
export interface StateCapabilities {
  chat: boolean;
  completions: boolean;
  embeddings: boolean;
  tools: boolean;
  images: boolean;
  // Whether its first words, when asked, were reasoning written apart from its answer.
  thinking: boolean;
}

// A model an engine on this device serves, as the page shows it.
export interface LocalModelState {
  model_id: string;
  name: string;
  fingerprint: StateFingerprint | null;
  verified: boolean;
  hashing: boolean;
  facts: Record<string, any>;
  capabilities: StateCapabilities | null;
  // Whether it reasons apart from its answer, as its engine states it (`facts.thinking`) or as it
  // showed when asked (`capabilities.thinking`); null while neither has said.
  thinking: boolean | null;
  // The sampling fields its engine honors (temperature, top_p, frequency_penalty, presence_penalty,
  // seed, stop); empty when the engine's kind is not known.
  sampling: string[];
  loaded: boolean | null;
  share_requested: boolean;
  shared: boolean;
  shared_publicly: boolean;
  public_override: boolean;
  seeding_disabled: boolean;
  local_path: string | null;
  deletable: boolean;
  price: StatePrice;
  suggested_price: StatePrice;
  typical_price: StatePrice | null;
  far_above_typical: boolean;
  peers: number;
  license: Record<string, any>;
  shareable: boolean;
  [key: string]: any;
}

// An engine the node talks to and what it answered when last asked.
export interface EngineState {
  url: string;
  error: string | null;
  has_key: boolean;
  models: LocalModelState[];
  // The helper machines a cluster engine spreads its model across; null for any other engine.
  cluster: Record<string, any> | null;
  [key: string]: any;
}

// One peer's offer of a network model: its price, standing here, how it answered and what spot checks found.
export interface OfferState {
  peer_id: string;
  nickname: string;
  price: StatePrice;
  loaded: boolean | null;
  downloadable: boolean;
  far_above_typical: boolean;
  standing: number;
  success_rate: number | null;
  tokens_per_second: number | null;
  first_token_ms: number | null;
  checks: Record<string, any> | null;
}

// One exact model peers serve: what its providers commonly claim (null where none claims it),
// and every peer's offer.
export interface NetworkModelState {
  model_id: string;
  fingerprint: StateFingerprint | null;
  verified: boolean;
  name: string | null;
  parameters: number | null;
  bits_per_weight: number | null;
  quantization: Record<string, any> | null;
  format: string | null;
  converted_from: string | null;
  source_stated: boolean | null;
  repository: string | null;
  file_bytes: number | null;
  active_bytes: number | null;
  context_length: number | null;
  declared_name: string | null;
  license: string | null;
  ollama_tag: string | null;
  license_terms: Record<string, any>;
  answered: number;
  capabilities: string[];
  // The sampling fields every provider says its engine honors.
  sampling: string[];
  downloadable: boolean;
  peers: number;
  price: StatePrice;
  typical_price: StatePrice | null;
  offers: OfferState[];
}

// A request in flight now: one this node serves for a peer, or one it asked a peer.
export interface TransferState {
  id: string;
  direction: 'serving' | 'asking';
  peer_id: string;
  nickname: string;
  model_id: string;
  started_at: number;
  tokens_per_second: number | null;
}

// Copies of one model gathered by repository (src/shared/models/listings.ts).
export interface ListingState {
  listing_id: string;
  [key: string]: any;
}

// A peer connected now, with this node's dealings with it.
export interface PeerState {
  peer_id: string;
  nickname: string;
  models: string[];
  found_by: string;
  connection: Record<string, any> | null;
  groups: string[];
  served: number;
  used: number;
  standing: number;
  credit: number;
  unsigned_receipts: number;
  credit_to_spend: number | null;
  spot_checks: Record<string, any>[];
  [key: string]: any;
}

// A member of a private group, as this node sees it.
export interface GroupMemberState {
  peer_id: string;
  nickname: string;
  connected: boolean;
  is_self: boolean;
}

// A peer met before and not connected now: when it was last met (null when only the leaderboard
// knows it), and where this node knows it from.
export interface SeenPeerState {
  peer_id: string;
  nickname: string;
  last_seen: number | null;
  remembered: boolean;
  on_leaderboard: boolean;
}

// A private group this node is in.
export interface GroupState {
  group_id: string;
  name: string;
  owner_id: string;
  owner: boolean;
  version: number;
  members: GroupMemberState[];
  shared_models: string[];
  [key: string]: any;
}

// Credit served to peers and used from them, in base units.
export interface CreditTotals {
  served: number;
  used: number;
}

// A row of the leaderboard as seen from this node.
export interface LeaderboardRow {
  peer_id: string;
  nickname: string;
  is_self: boolean;
  [key: string]: any;
}

// The Activity view's records: rows by UTC day, peer and model, and the ledger's totals.
export interface ActivityState {
  today: string;
  rows: Record<string, any>[];
  ledger: CreditTotals;
  receipted: CreditTotals;
  [key: string]: any;
}

// A model asked for that nobody served, with where it could be fetched.
export interface WantedModelState {
  model_id: string;
  name: string | null;
  fingerprint: StateFingerprint | null;
  ollama_tag: string | null;
  fetch: Record<string, any> | null;
  served_by: number;
  [key: string]: any;
}

// The content check: why the moderation model cannot be asked, and refusals by category.
export interface ModerationState {
  error: string | null;
  refusals: Record<string, number>;
}

// Whether peers are served now (`active`, `paused`, `idle_wait`, `on_battery`...) and the owner's override.
export interface SharingStateView {
  status: string;
  override: string | null;
}

// The keyed listener and every API key with its limits and use; never a key itself.
export interface ApiKeysState {
  listener: { url: string | null; error: string | null };
  keys: Record<string, any>[];
}

// What the desktop app around the node offers.
export interface ShellState {
  version: string;
  can_start_at_login: boolean;
  // Whether the app can show a model's file or folder in the system's file manager.
  can_reveal_path: boolean;
  updates: Record<string, any> | null;
}

// The space on the disk that holds the models folder, read with `statfs` now and then.
export interface ModelsDiskState {
  path: string;
  free_bytes: number;
  total_bytes: number;
}

// The settings in force, with `engine_keys` and `hf_token` left out.
export interface StateSettings {
  nickname: string;
  engines: string[];
  shared_models: string[];
  public_override: string[];
  public_network: boolean;
  models_dir: string;
  [key: string]: any;
}

// Everything the page draws, as one object.
export interface NodeState {
  peer_id: string;
  settings: StateSettings;
  // Whether a Hugging Face token is set; the token itself never leaves the node.
  has_hf_token: boolean;
  // The space on the disk that holds `models_dir`; null when downloads are off or it cannot be read.
  models_disk: ModelsDiskState | null;
  engines: EngineState[];
  network_models: NetworkModelState[];
  network_listings: ListingState[];
  local_listings: ListingState[];
  peers: PeerState[];
  groups: GroupState[];
  refused_peers: number;
  seen_peers: SeenPeerState[];
  swarm_address: string | null;
  totals: CreditTotals;
  receipts_held: number;
  unsigned_receipt_limit: number;
  route_sorts: readonly string[];
  leaderboard: LeaderboardRow[];
  activity: ActivityState;
  wanted: WantedModelState[];
  moderation: ModerationState;
  sharing: SharingStateView;
  transfers: TransferState[];
  downloads: Record<string, any>[];
  pending_link: Record<string, any> | null;
  models_dir: string | null;
  seeded_models: Record<string, any>[];
  swarm_models: Record<string, any>[];
  managed_engine: Record<string, any> | null;
  cluster: Record<string, any>;
  pipeline: Record<string, any> | null;
  api_keys: ApiKeysState;
  version: string;
  shell: ShellState | null;
}
