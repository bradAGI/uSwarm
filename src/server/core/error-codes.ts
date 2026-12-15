// Every stable error code the node has, in one list. A code names why something failed and never
// changes once given out; the message beside it is for people and may. `docs/openapi.yaml` lists
// the same codes in its `ErrorCode` schema (tests/packaging/api-docs.test.ts checks both ways).
// `exposed: false` marks a code that stays inside the node: an error with it reaches a client as
// `internal_error`, with status 500.

export const ERROR_CODES = {
  // The request itself.
  invalid_request: { title: 'Invalid request', exposed: true },
  invalid_url: { title: 'Invalid request URL', exposed: true },
  invalid_json: { title: 'Body is not a JSON object', exposed: true },
  unsupported_media_type: { title: 'Body is not JSON', exposed: true },
  payload_too_large: { title: 'Body too large', exposed: true },
  not_found: { title: 'Not found', exposed: true },
  // Who may ask.
  host_not_local: { title: 'Host is not localhost', exposed: true },
  foreign_origin: { title: 'Request from another site', exposed: true },
  control_token_required: { title: 'Control token required', exposed: true },
  invalid_api_key: { title: 'Invalid API key', exposed: true },
  model_not_allowed: { title: 'Model not allowed for this key', exposed: true },
  rate_limited: { title: 'Over the key\'s limit', exposed: true },
  too_many_keys: { title: 'Too many API keys', exposed: true },
  // What the node can do as things stand.
  invalid_settings: { title: 'Invalid settings', exposed: true },
  feature_unavailable: { title: 'Feature unavailable', exposed: true },
  too_many_streams: { title: 'Too many event streams', exposed: true },
  not_ready: { title: 'Not ready', exposed: true },
  internal_error: { title: 'Internal error', exposed: true },
  // A domain that refused what it was asked; the detail says why.
  cluster_refused: { title: 'Cluster request refused', exposed: true },
  pipeline_env_refused: { title: 'Pipeline environment request refused', exposed: true },
  transfer_refused: { title: 'Model transfer refused', exposed: true },
  managed_engine_refused: { title: 'Managed engine request refused', exposed: true },
  starter_refused: { title: 'Starter request refused', exposed: true },
  group_refused: { title: 'Group request refused', exposed: true },
  payment_refused: { title: 'Payment request refused', exposed: true },
  // A chat or other inference request.
  model_not_found: { title: 'No engine or peer serves the model', exposed: true },
  content_declined: { title: 'Content declined', exposed: true },
  insufficient_credit: { title: 'Insufficient credit', exposed: true },
  upstream_failed: { title: 'Engine or peers failed', exposed: true },
  peers_busy: { title: 'Every peer busy', exposed: true },
  // Inside the node only.
  engine_failed: { title: 'Engine failed', exposed: false },
  engine_refused: { title: 'Engine refused', exposed: false },
  peer_failed: { title: 'Peer failed', exposed: false },
  peer_unavailable: { title: 'Peer unavailable', exposed: false },
  peer_repriced: { title: 'Peer repriced', exposed: false },
  peer_declined_content: { title: 'Peer declined the content', exposed: false },
  peer_excluded: { title: 'Route leaves no peer', exposed: false },
  peer_incapable: { title: 'Peer cannot do what the request needs', exposed: false },
  peer_short_of_credit: { title: 'Peer refused for lack of credit', exposed: false },
  peer_wants_payment: { title: 'Peer asks for payment', exposed: false },
  invalid_gguf: { title: 'Not a readable GGUF file', exposed: false },
  invalid_rad: { title: 'Not a readable radiance container', exposed: false },
  invalid_license_overrides: { title: 'Invalid licenses.json', exposed: false },
  sanctioned_address: { title: 'Address on the sanctions denylist', exposed: false },
  wrong_chain: { title: 'RPC server on another chain', exposed: false },
  release_download_failed: { title: 'Release download failed', exposed: false },
  program_failed: { title: 'Program failed', exposed: false },
  tunnel_closed: { title: 'Cluster tunnel closed', exposed: false },
  cli_usage: { title: 'Command line misused', exposed: false },
  node_client_failed: { title: 'Node request failed', exposed: false },
} as const satisfies Record<string, { title: string; exposed: boolean }>;

export type ErrorCode = keyof typeof ERROR_CODES;

export const isErrorCode = (value: unknown): value is ErrorCode => typeof value === 'string' && Object.hasOwn(ERROR_CODES, value);
