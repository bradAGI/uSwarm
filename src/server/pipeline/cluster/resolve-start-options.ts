// What a start request asks for, with the owner's settings filling what it leaves out: the swarm
// scope, the helpers (and hot-standby helpers) to use, and the options a replica is built with.
// Also loads the model to pool, from a folder or (by repository id) as shard-only metadata.

import { access, constants } from 'node:fs/promises';
import { isAbsolute, join } from 'node:path';

import { ClusterError } from '../../cluster/cluster-error.ts';
import { ensureModelMetadata } from '../pipeline-shards.ts';
import { cachedShardBytes, describeModelDir, resolveHelperModelDir } from './model-dir.ts';
import { privacyShieldProfile } from './privacy-shield.ts';
import { collectAutoHelpers } from './collect-auto-helpers.ts';

// Resolves the options of `opts` (camelCase or snake_case) and checks every helper may be pooled.
// `recentlyReleased` (peerId -> when this node released it) is the cluster's record of helpers it
// just let go, which this prunes and may wait on.
// Resolves to { modelDir, swarmScope, isGroupScope, helpers, standbyHelpers, hasPublicHelper, shardOrigin, startOpts }.
export async function resolveStartOptions({ opts, settings, network, recentlyReleased = new Map<string, number>() }) {
  const own = settings.get('own_machines');
  const explicitHelpers = opts.helpers ?? opts.helper_peers;
  const pinnedHelpers = settings.get('pipeline_helpers') ?? [];
  const legacyUsePublic = Boolean(opts.usePublicSwarm ?? opts.use_public_swarm ?? settings.get('pipeline_use_public_swarm'));
  const rawSwarm = String(opts.swarm ?? opts.pipeline_swarm ?? settings.get('pipeline_swarm') ?? 'auto');
  const swarmScope = rawSwarm === 'private' && legacyUsePublic ? 'auto' : rawSwarm;
  const isGroupScope = !['auto', 'public', 'private'].includes(swarmScope);

  let helpers = explicitHelpers ? [...explicitHelpers] : [...pinnedHelpers];
  const autoSelect = !explicitHelpers && helpers.length === 0;
  const addUnique = id => { if (id && id !== network.peerId && !helpers.includes(id)) helpers.push(id); };

  const modelDir = opts.modelDir ?? opts.model_dir ?? settings.get('pipeline_model_dir');
  const targetRepoHint = modelDir && /^[\w.-]+\/[\w.-]+$/.test(modelDir)
    ? modelDir
    : (() => {
        const m = /models--([^/\\]+--[^/\\]+)/.exec(String(modelDir || ''));
        return m ? m[1].replace(/--/, '/') : null;
      })();

  if (autoSelect) {
    helpers = collectAutoHelpers({ settings, network, swarmScope, targetRepo: targetRepoHint });
    // After a rapid Stop -> Start / model switch, give helpers we just released up to 1.5s to
    // broadcast their `busy: false` catalog update before treating the swarm as empty.
    const now = Date.now();
    for (const [pid, ts] of recentlyReleased.entries()) {
      if (now - ts > 4000) recentlyReleased.delete(pid);
    }
    if (helpers.length === 0 && recentlyReleased.size > 0) {
      const deadline = Date.now() + 1500;
      while (helpers.length === 0 && Date.now() < deadline) {
        await new Promise(r => setTimeout(r, 80));
        helpers = collectAutoHelpers({ settings, network, swarmScope, targetRepo: targetRepoHint });
      }
    }
  } else if (legacyUsePublic && settings.get('public_network')) {
    for (const p of (network.publicGpuPoolPeers?.() ?? []).filter(p => !p.gpu_pool?.busy)) addUnique(p.peer_id);
  }

  let standbyHelpers = [...(opts.standbyHelpers ?? opts.standby_helpers ?? [])];
  const draftDir = opts.draftDir ?? opts.draft_dir ?? settings.get('pipeline_draft_dir');
  const backend = opts.backend ?? settings.get('pipeline_backend') ?? 'auto';
  const wireDtype = opts.wireDtype ?? opts.wire_dtype ?? settings.get('pipeline_wire_dtype') ?? 'auto';
  const speculativeMode = opts.speculativeMode ?? opts.speculative_mode ?? 'auto';
  const explicitSplit = Number(opts.splitLayer ?? opts.split_layer ?? 0);
  const stagesPerReplica = Number(opts.stagesPerReplica ?? opts.stages_per_replica ?? 0);
  const quantizeBits = Number(opts.quantizeBits ?? opts.quantize_bits ?? settings.get('pipeline_quantize_bits') ?? 0);
  const directRing = opts.directRing ?? opts.direct_ring ?? true;
  const rawDirectTransport = opts.directTransport ?? opts.direct_transport ?? true;
  const privacyShield = privacyShieldProfile(opts.privacyShield ?? opts.privacy_shield ?? 'standard').mode;
  const shieldProf = privacyShieldProfile(privacyShield);
  const directTransport = Boolean(rawDirectTransport) && !settings.get('privacy_relay_only') && !shieldProf.forceRelayOnly;
  // When auto-selecting from a large swarm, keep the top 4 helpers active and hold surplus GPUs as hot-standby failover.
  if (autoSelect && !stagesPerReplica && helpers.length > 4) {
    for (const extra of helpers.slice(4)) {
      if (!standbyHelpers.includes(extra)) standbyHelpers.push(extra);
    }
    helpers = helpers.slice(0, 4);
  }
  const hasPublicHelper = helpers.some(peerId => !own.includes(peerId));
  // All-Cloud mode (0 local layers): runs 100% of layers on remote GPUs (Public Swarm, Group, or paired cloud).
  const allCloud = Boolean(opts.allCloud ?? opts.all_cloud ?? settings.get('pipeline_all_cloud'));
  // Shielded privacy stays on by default for Public/Group GPUs unless the user explicitly selected All Cloud.
  const shielded = allCloud ? false : (hasPublicHelper ? true : (opts.shielded ?? settings.get('pipeline_shielded') ?? true));
  const symmetricAccess = opts.symmetricAccess ?? opts.symmetric_access ?? settings.get('pipeline_symmetric_access') ?? true;
  const allowRelayed = opts.allowRelayed ?? opts.allow_relayed ?? true;
  const autoDownload = Boolean(opts.autoDownload ?? opts.auto_download ?? true);
  const shardOrigin = opts.shardOrigin ?? opts.shard_origin ?? null;

  if (!modelDir) throw new ClusterError(400, 'Choose the model to pool first');
  for (const peerId of [...helpers, ...standbyHelpers]) {
    const allowed = own.includes(peerId)
      || (isGroupScope && network.sharesGroupWith?.(peerId, swarmScope))
      || (settings.get('public_network') && network.isPublicGpuPoolPeer?.(peerId));
    if (!allowed) throw new ClusterError(403, `Machine ${peerId.slice(0, 8)} is neither paired nor lending in the selected swarm`);
  }

  const startOpts = {
    draftDir,
    backend,
    wireDtype,
    speculativeMode,
    explicitSplit,
    stagesPerReplica,
    quantizeBits,
    directRing,
    directTransport,
    shielded,
    allCloud,
    privacyShield,
    symmetricAccess,
    allowRelayed,
    autoDownload,
    shardOrigin,
    autoSelect,
  };
  return { modelDir, swarmScope, isGroupScope, helpers, standbyHelpers, hasPublicHelper, shardOrigin, startOpts };
}

// Describes the model at `modelDir`: a local folder, or a Hugging Face repository id whose metadata
// (config, index, tokenizer) is fetched into the models folder so only shards are pulled later.
export async function loadPoolModel({ modelDir, revision: requestedRevision, modelsDir, hfCacheDir = '', shardOrigin }: {
  modelDir: string;
  revision?: string;
  modelsDir: string | (() => string);
  hfCacheDir?: string;
  shardOrigin?: string | null;
}) {
  let modelInfo;
  const isHfRepo = !isAbsolute(modelDir) && /^[\w.-]+\/[\w.-]+$/.test(modelDir);
  if (isHfRepo) {
    const baseRoot = typeof modelsDir === 'function' ? modelsDir() : modelsDir;
    if (!baseRoot) throw new ClusterError(400, 'No models folder configured for automatic shard downloads');
    const revision = String(requestedRevision || 'main');
    // Reuse an existing warm snapshot (e.g. downloaded earlier when this machine served as a helper
    // or present in the Hugging Face cache) instead of creating a second empty `pipeline-shards/` dir.
    let existingWarm = null;
    try {
      const found = await resolveHelperModelDir({
        repo: modelDir,
        revision,
        configuredDir: '',
        modelsDir: baseRoot,
        hfCacheDir,
      });
      if (await cachedShardBytes(found.dir) > 0) existingWarm = found;
    } catch {}
    if (existingWarm) {
      modelInfo = existingWarm;
      modelInfo.repo = modelDir;
      modelInfo.revision = existingWarm.revision || revision;
      modelInfo.modelName = modelDir;
      modelInfo.shardOnly = true;
    } else {
      const targetDir = join(baseRoot, 'pipeline-shards', modelDir.replace(/\//g, '--'), revision);
      await ensureModelMetadata({
        repo: modelDir,
        revision,
        targetDir,
        ...(shardOrigin ? { origin: shardOrigin } : {}),
      });
      modelInfo = await describeModelDir(targetDir);
      modelInfo.repo = modelDir;
      modelInfo.revision = revision;
      modelInfo.modelName = modelDir;
      modelInfo.shardOnly = true;
    }
  } else {
    await access(modelDir, constants.R_OK).catch(() => {
      throw new ClusterError(400, `Cannot read model folder ${modelDir}`);
    });
    modelInfo = await describeModelDir(modelDir);
  }
  return modelInfo;
}
