// Which connected GPUs a pipeline can pool in a swarm scope ('auto', 'private', 'public' or a
// group id), preferring those that already hold the model's shards.

function peerHasWarmModel(network, peerId, targetRepo) {
  if (!targetRepo) return false;
  const want = String(targetRepo).trim().toLowerCase();
  const info = network.gpuPoolInfoOf?.(peerId)
    ?? (network.publicGpuPoolPeers?.() ?? []).find(p => p.peer_id === peerId)?.gpu_pool;
  const list = info?.cached_models;
  return Array.isArray(list) && list.some(r => String(r).toLowerCase() === want);
}

// Helper peer ids for `swarmScope`, warm ones (holding `targetRepo`) first.
export function collectAutoHelpers({ settings, network, swarmScope, targetRepo = null }) {
  const own = settings.get('own_machines');
  const isGroupScope = !['auto', 'public', 'private'].includes(swarmScope);
  const helpers = [];
  const addUnique = id => { if (id && id !== network.peerId && !helpers.includes(id)) helpers.push(id); };
  const connectedOwn = own.filter(id => Boolean(network.connectionOf?.(id)));
  if (isGroupScope) {
    for (const p of (network.gpuPoolPeersForGroup?.(swarmScope) ?? []).filter(p => !p.gpu_pool?.busy)) addUnique(p.peer_id);
    for (const id of connectedOwn) {
      if (network.sharesGroupWith?.(id, swarmScope)) addUnique(id);
    }
  } else if (swarmScope === 'private') {
    for (const id of connectedOwn) addUnique(id);
  } else if (swarmScope === 'public') {
    if (settings.get('public_network')) {
      for (const p of (network.publicGpuPoolPeers?.() ?? []).filter(p => !p.gpu_pool?.busy)) addUnique(p.peer_id);
    }
    for (const id of connectedOwn) addUnique(id);
  } else {
    // 'auto' (default): paired machines first, then Public Swarm GPUs automatically (1 model = 1 swarm).
    for (const id of connectedOwn) addUnique(id);
    if (settings.get('public_network')) {
      for (const p of (network.publicGpuPoolPeers?.() ?? []).filter(p => !p.gpu_pool?.busy)) addUnique(p.peer_id);
    }
  }
  if (targetRepo && helpers.length > 1) {
    // Prefer GPUs that ALREADY have shards for `targetRepo` warm on disk (0-second startup!).
    const warm = helpers.filter(id => peerHasWarmModel(network, id, targetRepo));
    const cold = helpers.filter(id => !warm.includes(id));
    return [...warm, ...cold];
  }
  return helpers;
}
