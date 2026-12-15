// The only code that asks the node for anything over plain HTTP. Every function sends one
// request and resolves to the parsed JSON answer, or throws with the node's own message. No DOM.
// Streams (the state the node pushes, a starter download, a chat reply) are in events.ts.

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
export const startManagedEngine = body => request('POST', '/api/managed-engine/start', body);
export const stopManagedEngine = () => request('POST', '/api/managed-engine/stop', {});
export const cancelManagedEngine = () => request('POST', '/api/managed-engine/cancel', {});
export const uninstallManagedEngine = () => request('POST', '/api/managed-engine/uninstall', {});
export const pickPath = body => request('POST', '/api/dialog/pick', body);
export const checkUpdates = () => request('POST', '/api/updates/check', {});
export const installUpdate = () => request('POST', '/api/updates/install', {});
export const deleteExternalLink = id => request('DELETE', `/api/external-link?id=${encodeURIComponent(id)}`);

// --- A first model through Ollama (the pull itself streams: events.ts) ---
export const fetchStarter = () => request('GET', '/api/starter');
export const startStarter = () => request('POST', '/api/starter/start', {});
export const cancelStarter = () => request('POST', '/api/starter/cancel', {});

// --- Models ---
export const deleteModel = body => request('POST', '/api/models/delete', body);
export const findModels = body => request('POST', '/api/models/find', body);
export const discoverModels = query => request('GET', `/api/models/discover?${query.toString()}`);
export const fetchHfFiles = (repo, revision) => request('GET', `/api/models/hf-files?repo=${encodeURIComponent(repo)}&revision=${encodeURIComponent(revision)}`);
export const downloadModel = body => request('POST', '/api/models/download', body);
export const cancelModelDownload = body => request('POST', '/api/models/download/cancel', body);
export const dismissModelDownload = body => request('POST', '/api/models/download/dismiss', body);
export const pullHf = body => request('POST', '/api/models/pull-hf', body);
export const fetchLocalModels = () => request('GET', '/api/local-models');
export const btIndexDownload = body => request('POST', '/api/bt-index/download', body);
export const btIndexSync = body => request('POST', '/api/bt-index/sync', body);
export const pirateFaceDownload = body => request('POST', '/api/pirateface/download', body);

// --- Private groups (swarms) ---
export const createGroup = body => request('POST', '/api/groups', body);
export const joinGroup = body => request('POST', '/api/groups/join', body);
export const inviteToGroup = body => request('POST', '/api/groups/invite', body);
export const removeGroupMember = body => request('POST', '/api/groups/remove', body);
export const leaveGroup = body => request('POST', '/api/groups/leave', body);
export const putGroupModels = body => request('PUT', '/api/groups/models', body);

// --- API keys for the keyed listener ---
export const createApiKey = body => request('POST', '/api/keys', body);
export const revokeApiKey = body => request('POST', '/api/keys/revoke', body);

// --- Activity ---
// Where the activity of the last \`days\` days is offered as a CSV file to keep; a link, not a request.
export const activityExportUrl = days => `/api/activity/export?days=${encodeURIComponent(days)}`;

// --- The pipeline across the owner's machines ---
export const startPipeline = body => request('POST', '/api/pipeline/start', body);
export const stopPipeline = () => request('POST', '/api/pipeline/stop', {});
export const installPipelineEnv = () => request('POST', '/api/pipeline/env/install', {});
export const uninstallPipelineEnv = () => request('POST', '/api/pipeline/env/uninstall', {});

// --- A cluster of the owner's own machines ---
export const startClusterPairing = () => request('POST', '/api/cluster/pairing', {});
export const pairCluster = body => request('POST', '/api/cluster/pair', body);
export const startCluster = () => request('POST', '/api/cluster/start', {});
export const stopCluster = () => request('POST', '/api/cluster/stop', {});

// --- Payments ---
export const acceptPaymentDisclosure = body => request('POST', '/api/payments/disclosure', body);
export const fetchWallet = () => request('GET', '/api/wallet');
export const fetchBindingStatement = address => request('GET', `/api/wallet/binding-statement?address=${encodeURIComponent(address)}`);
export const withdraw = body => request('POST', '/api/wallet/withdraw', body);
export const fetchRecoveryKey = body => request('POST', '/api/wallet/recovery-key', body);
// The payments CSV, downloaded by a link rather than fetched.
export const paymentsExportUrl = '/api/payments/export';
