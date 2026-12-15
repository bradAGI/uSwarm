// The only code that asks the node for anything over plain HTTP. Every function sends one
// request and resolves to the parsed JSON answer, or throws with the node's own message. No DOM.
// Streams (the state the node pushes, a starter download, a chat reply) are in events.js.

// One request to the node; the endpoint functions below are this with their method and path.
export async function request(method: string, path: string, body?: unknown): Promise<any> {
  const response = await fetch(path, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body && JSON.stringify(body),
  });
  let result = null;
  try {
    result = await response.json();
  } catch {
    if (!response.ok) throw new Error(`Request failed (${response.status})`);
    return null;
  }
  if (!response.ok) throw Object.assign(new Error(result?.error?.message ?? `Request failed (${response.status})`), { errors: result?.error?.errors });
  return result;
}

// --- The node, its settings and its engines ---
export const fetchState = () => request('GET', '/api/state');
export const refresh = () => request('POST', '/api/refresh', {});
export const toggleSharing = () => request('POST', '/api/sharing/toggle', {});
export const putSettings = patch => request('PUT', '/api/settings', patch);
export const fetchEngines = () => request('GET', '/api/engines');
export const installManagedEngine = () => request('POST', '/api/managed-engine/install', {});
export const pickPath = body => request('POST', '/api/dialog/pick', body);
export const checkUpdates = () => request('POST', '/api/updates/check', {});
export const installUpdate = () => request('POST', '/api/updates/install', {});
export const deleteExternalLink = id => request('DELETE', `/api/external-link?id=${encodeURIComponent(id)}`);

// --- A first model through Ollama (the pull itself streams: events.js) ---
export const fetchStarter = () => request('GET', '/api/starter');
export const startStarter = () => request('POST', '/api/starter/start', {});
export const cancelStarter = () => request('POST', '/api/starter/cancel', {});

// --- Models ---
export const deleteModel = body => request('POST', '/api/models/delete', body);
export const findModels = body => request('POST', '/api/models/find', body);
export const discoverModels = query => request('GET', `/api/models/discover?${query.toString()}`);
export const fetchHfFiles = (repo, revision) => request('GET', `/api/models/hf-files?repo=${encodeURIComponent(repo)}&revision=${encodeURIComponent(revision)}`);
export const downloadModel = body => request('POST', '/api/models/download', body);
export const pullHf = body => request('POST', '/api/models/pull-hf', body);
export const fetchLocalModels = () => request('GET', '/api/local-models');
export const btIndexDownload = body => request('POST', '/api/bt-index/download', body);
export const btIndexSync = body => request('POST', '/api/bt-index/sync', body);
export const pirateFaceDownload = body => request('POST', '/api/pirateface/download', body);
export const putGroupModels = body => request('PUT', '/api/groups/models', body);

// --- The pipeline across the owner's machines ---
export const startPipeline = body => request('POST', '/api/pipeline/start', body);
export const stopPipeline = () => request('POST', '/api/pipeline/stop', {});

// --- Payments ---
export const acceptPaymentDisclosure = body => request('POST', '/api/payments/disclosure', body);
export const fetchWallet = () => request('GET', '/api/wallet');
export const fetchBindingStatement = address => request('GET', `/api/wallet/binding-statement?address=${encodeURIComponent(address)}`);
export const withdraw = body => request('POST', '/api/wallet/withdraw', body);
export const fetchRecoveryKey = body => request('POST', '/api/wallet/recovery-key', body);
