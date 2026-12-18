// Loads each helper's layers (OP_OPEN). Tries direct stage-to-stage ring chaining when a replica has
// >=2 remote helpers (Head -> Helper 1 -> Helper 2 -> ...), cutting WAN hops in half, and falls back
// to star routing (the head talks to every helper) seamlessly.

import { OP_INFO, OP_OPEN } from '../pipeline-wire.ts';
import { RemoteStageClient } from './remote-stage-client.ts';

// Resolves to { mode: 'ring', firstReply }, { mode: 'ring-fallback', firstReply, restOpens } or
// { mode: 'star', remoteOpens }. Streams it opens are added to `openedRemotes`; `progress` is the
// attempt's StartProgress.
export async function openRemoteStages({ network, orderedRemotes, remoteSplits, tailSplit, modelInfo, shardMeta, progressMeta, effectiveQuantizeBits, eagle3Repo, directRing, openedRemotes, progress, pushEvent }) {
  if (orderedRemotes.length >= 2 && directRing !== false) {
    // Release Head's probe streams to downstream helpers [1..N-1] BEFORE ring-chaining so
    // src/page/unpaired helpers drop their busy probe slot and accept Helper i-1's direct stream!
    await Promise.allSettled(orderedRemotes.slice(1).map(r => r.client.close()));
    await new Promise(r => setTimeout(r, 150));
    // Fast 2.5s Ring preflight ping on Helper 0 -> Helper 1 so symmetric cloud NATs skip
    // straight to parallel Star QUIC instead of stalling Helper 1 behind Helper 0's model load.
    let ringPreflightOk = true;
    try {
      const ping = await orderedRemotes[0].client.request(OP_INFO, {
        probe_next_peer_id: orderedRemotes[1].peerId,
      }, null, { timeoutMs: 10_000 });
      if (ping.meta?.next_reachable === false) {
        ringPreflightOk = false;
        pushEvent(`Direct helper-to-helper NAT blocked — using parallel Star QUIC across ${orderedRemotes.length} GPUs`, 'info');
      } else if (typeof ping.meta?.next_rtt_ms === 'number') {
        pushEvent(`Direct GPU-to-GPU ring verified (${ping.meta.next_rtt_ms} ms RTT)`, 'ok');
      }
    } catch {
      ringPreflightOk = false;
    }
    if (!ringPreflightOk) {
      // Re-open parallel direct Star QUIC streams to downstream helpers [1..N-1] immediately!
      const reopened = await Promise.all(orderedRemotes.slice(1).map(async r => {
        const stream = await network.openStreamTo(r.peerId);
        const client = new RemoteStageClient(stream);
        await client.init();
        openedRemotes.push(client);
        return { ...r, client };
      }));
      const allStar = [orderedRemotes[0], ...reopened];
      const remoteOpens = await Promise.all(allStar.map((r, idx) =>
        r.client.request(OP_OPEN, {
          repo: modelInfo.repo,
          revision: modelInfo.revision,
          start_layer: remoteSplits[idx].start_layer,
          end_layer: remoteSplits[idx].end_layer,
          ...shardMeta,
          ...progressMeta,
          ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
          ...(!tailSplit && idx === allStar.length - 1 && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
        }).then(reply => {
          progress.setPlannedStageStatus(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === r.peerId, 'ready');
          progress.setHelperPhase(r.peerId, `Ready · Layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}`);
          return { ...r, ...remoteSplits[idx], info: reply.meta };
        }),
      ));
      return { mode: 'star', remoteOpens };
    }
    let nestedOpen = null;
    for (let idx = orderedRemotes.length - 1; idx >= 0; idx--) {
      const isFinalRemote = !tailSplit && idx === orderedRemotes.length - 1;
      const openPayload = {
        repo: modelInfo.repo,
        revision: modelInfo.revision,
        start_layer: remoteSplits[idx].start_layer,
        end_layer: remoteSplits[idx].end_layer,
        ...shardMeta,
        ...progressMeta,
        ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
        ...(isFinalRemote && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
        ...(nestedOpen ? { next_peer_id: orderedRemotes[idx + 1].peerId, next_open: nestedOpen, expected_chain_len: orderedRemotes.length - 1 - idx } : {}),
      };
      nestedOpen = openPayload;
    }
    const firstReply = await orderedRemotes[0].client.request(OP_OPEN, nestedOpen);
    if (firstReply.meta.chained && (firstReply.meta.chain_infos?.length ?? 0) === orderedRemotes.length - 1) {
      for (let idx = 0; idx < orderedRemotes.length; idx++) {
        progress.setPlannedStageStatus(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === orderedRemotes[idx].peerId, 'ready');
        progress.setHelperPhase(orderedRemotes[idx].peerId, `Ready · Layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}`);
      }
      return { mode: 'ring', firstReply };
    }
    progress.setPlannedStageStatus(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === orderedRemotes[0].peerId, 'ready');
    progress.setHelperPhase(orderedRemotes[0].peerId, `Ready · Layers ${remoteSplits[0].start_layer}–${remoteSplits[0].end_layer}`);
    // Ring fallback: allow any closed partial ring hop to unload VRAM before re-opening direct Star streams.
    await new Promise(r => setTimeout(r, 300));
    const restOpens = await Promise.all(orderedRemotes.slice(1).map(async (r, i) => {
      const stream = await network.openStreamTo(r.peerId);
      const client = new RemoteStageClient(stream);
      await client.init();
      openedRemotes.push(client);
      const reply = await client.request(OP_OPEN, {
        repo: modelInfo.repo,
        revision: modelInfo.revision,
        start_layer: remoteSplits[i + 1].start_layer,
        end_layer: remoteSplits[i + 1].end_layer,
        ...shardMeta,
        ...progressMeta,
        ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
        ...(!tailSplit && i + 1 === orderedRemotes.length - 1 && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
      });
      progress.setPlannedStageStatus(s => s.role === 'remote' && s.peer_id === r.peerId, 'ready');
      progress.setHelperPhase(r.peerId, `Ready · Layers ${remoteSplits[i + 1].start_layer}–${remoteSplits[i + 1].end_layer}`);
      return { ...r, client, ...remoteSplits[i + 1], info: reply.meta };
    }));
    return { mode: 'ring-fallback', firstReply, restOpens };
  }
  const remoteOpens = await Promise.all(orderedRemotes.map((r, idx) =>
    r.client.request(OP_OPEN, {
      repo: modelInfo.repo,
      revision: modelInfo.revision,
      start_layer: remoteSplits[idx].start_layer,
      end_layer: remoteSplits[idx].end_layer,
      ...shardMeta,
      ...progressMeta,
      ...(effectiveQuantizeBits ? { quantize_bits: effectiveQuantizeBits } : {}),
      ...(!tailSplit && idx === orderedRemotes.length - 1 && eagle3Repo ? { eagle3_repo: eagle3Repo } : {}),
    }).then(reply => {
      progress.setPlannedStageStatus(s => (s.role === 'remote' || s.role === 'remote-head') && s.peer_id === r.peerId, 'ready');
      progress.setHelperPhase(r.peerId, `Ready · Layers ${remoteSplits[idx].start_layer}–${remoteSplits[idx].end_layer}`);
      return { ...r, ...remoteSplits[idx], info: reply.meta };
    }),
  ));
  return { mode: 'star', remoteOpens };
}
