// The node's state, as it pushes it and as commands that answer with it bring it back.
import { catalogEntries } from '../../shared/ui/explore.ts';
import { needsAttention } from '../../shared/models/model-status.ts';
import * as client from '../../node-api/client.ts';
import { buildAllModels, buildModelRows } from '../selectors.ts';
import { update } from '../store.ts';

// A state from the node: everything worked out from it is worked out again here, once.
export function receiveNodeState(next) {
  const models = buildAllModels(next);
  update({
    node: next,
    models,
    rows: buildModelRows(next, models),
    attention: needsAttention(next.engines, next.groups),
    catalog: catalogEntries(next.network_listings, next.network_models),
  });
}

export async function toggleNodeSharing() {
  receiveNodeState(await client.toggleSharing());
}

export async function refreshNode() {
  receiveNodeState(await client.refresh());
}

export async function reloadNodeState() {
  receiveNodeState(await client.fetchState());
}

// A command the node answers with its state: `endpoint` is one of node-api/client.ts's functions.
export async function sendCommand(endpoint: (body?: unknown) => Promise<any>, body?: unknown) {
  receiveNodeState(await endpoint(body));
}

// A request whose answer is the node's state when it carries one, and is returned either way.
export async function sendRequest(endpoint: (body?: unknown) => Promise<any>, body?: unknown) {
  const result = await endpoint(body);
  if (result.peer_id) receiveNodeState(result);
  return result;
}
