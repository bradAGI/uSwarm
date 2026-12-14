// Puts a replica's stages together once every stage has loaded its layers: the stage list (head,
// helpers, shielded tail), which of them this node sends to itself (`execStages`), and the direct
// pinned TLS 1.3 tensor lanes between workers that let the stages chain without the head.

import { OP_FORWARD } from '../pipeline-wire.js';

// `remoteOutcome` is what openRemoteStages resolved to; `headOpen` the head's OP_OPEN reply meta
// (null in all-cloud mode). Resolves to { stages, execStages, ringChained, usedDirectTransport,
// estimatedRingRttMs }.
export async function assembleStages({ network, remoteOutcome, orderedRemotes, remoteSplits, headSplit, tailStageEntry, headWorker, headOpen, useAllCloud, useShielded, directTransport, estimatedRingRttMs, pushEvent }) {
  let ringChained = false;
  let usedDirectTransport = false;
  let stages = [];
  let execStages = [];

  if (remoteOutcome.mode === 'ring') {
    const { firstReply } = remoteOutcome;
    ringChained = true;
    pushEvent(`Ring-chained ${orderedRemotes.length} helpers over direct QUIC (~${Math.round(estimatedRingRttMs)} ms cycle RTT)`, 'ok');
    const allRemoteInfos = [firstReply.meta, ...firstReply.meta.chain_infos];
    stages = [
      ...(!useAllCloud && headSplit ? [{ role: 'local', peerId: network.peerId, client: headWorker.client, ...headSplit, info: headOpen }] : []),
      ...orderedRemotes.map((r, idx) => ({
        role: useAllCloud && idx === 0 ? 'remote-head' : 'remote',
        peerId: r.peerId,
        client: idx === 0 ? r.client : null,
        start_layer: remoteSplits[idx].start_layer,
        end_layer: remoteSplits[idx].end_layer,
        info: allRemoteInfos[idx],
      })),
      ...(tailStageEntry ? [tailStageEntry] : []),
    ];
    execStages = useAllCloud ? [stages[0]] : (tailStageEntry ? [stages[0], stages[1], tailStageEntry] : [stages[0], stages[1]]);
    // Upgrade Head -> Stage 1 to zero-copy pinned TLS 1.3 if Stage 1 -> Stage 2..N-1 also connected directly!
    if (
      !useAllCloud
      && directTransport !== false
      && firstReply.meta.chain_direct
      && orderedRemotes[0].hosts?.length
      && firstReply.meta.direct_port
      && firstReply.meta.direct_cert_sha256
      && firstReply.meta.direct_auth_token
    ) {
      const dc = await headWorker.client.request(OP_FORWARD, {
        helper: 'connect_direct',
        host: orderedRemotes[0].hosts[0],
        hosts: orderedRemotes[0].hosts,
        port: firstReply.meta.direct_port,
        cert_sha256: firstReply.meta.direct_cert_sha256,
        auth_token: firstReply.meta.direct_auth_token,
        needs_ple_ids: !useShielded && stages.slice(1).some(s => Boolean(s.info?.needs_ple_ids)),
      });
      if (dc.meta.direct_connected) {
        usedDirectTransport = true;
        execStages = [stages[0]];
        estimatedRingRttMs = Math.min(estimatedRingRttMs, Number(dc.meta.direct_rtt_ms || 0.4) * orderedRemotes.length);
      }
    }
  } else if (remoteOutcome.mode === 'ring-fallback') {
    const { firstReply, restOpens } = remoteOutcome;
    stages = [
      ...(!useAllCloud && headSplit ? [{ role: 'local', peerId: network.peerId, client: headWorker.client, ...headSplit, info: headOpen }] : []),
      { role: useAllCloud ? 'remote-head' : 'remote', peerId: orderedRemotes[0].peerId, client: orderedRemotes[0].client, ...remoteSplits[0], info: firstReply.meta },
      ...restOpens.map(r => ({ role: 'remote', peerId: r.peerId, client: r.client, start_layer: r.start_layer, end_layer: r.end_layer, info: r.info })),
      ...(tailStageEntry ? [tailStageEntry] : []),
    ];
    execStages = stages;
  } else {
    const { remoteOpens } = remoteOutcome;
    stages = [
      ...(!useAllCloud && headSplit ? [{ role: 'local', peerId: network.peerId, client: headWorker.client, ...headSplit, info: headOpen }] : []),
      ...remoteOpens.map((r, idx) => ({ role: useAllCloud && idx === 0 ? 'remote-head' : 'remote', peerId: r.peerId, client: r.client, start_layer: r.start_layer, end_layer: r.end_layer, info: r.info })),
      ...(tailStageEntry ? [tailStageEntry] : []),
    ];
    execStages = stages;
    // Same-LAN / same-datacenter zero-copy pinned TLS 1.3 upgrade across remote helpers:
    // even when cloud/home NAT blocks UDP hairpinning between helpers, direct TLS 1.3 TCP
    // over their local LAN/VPC/loopback IPs streams activations GPU-to-GPU at <1 ms & 10-40 Gbps!
    if (remoteOpens.length >= 2 && directTransport !== false) {
      const connectedIdx = [];
      let allDirect = true;
      let totalDirectRtt = 0;
      for (let i = remoteOpens.length - 2; i >= 0; i--) {
        const cur = remoteOpens[i];
        const nxt = remoteOpens[i + 1];
        const candHosts = [...new Set([
          ...(Array.isArray(nxt.info?.direct_hosts) ? nxt.info.direct_hosts : []),
          ...(Array.isArray(nxt.hosts) ? nxt.hosts : []),
        ].filter(Boolean))];
        if (!candHosts.length || !nxt.info?.direct_port || !nxt.info?.direct_cert_sha256 || !nxt.info?.direct_auth_token) {
          allDirect = false;
          break;
        }
        try {
          const dc = await cur.client.request(OP_FORWARD, {
            helper: 'connect_direct',
            host: candHosts[0],
            hosts: candHosts,
            port: nxt.info.direct_port,
            cert_sha256: nxt.info.direct_cert_sha256,
            auth_token: nxt.info.direct_auth_token,
            needs_ple_ids: !useShielded && remoteOpens.slice(i + 1).some(s => Boolean(s.info?.needs_ple_ids)),
          }, null, { timeoutMs: 3000 });
          if (dc.meta?.direct_connected) {
            connectedIdx.push(i);
            totalDirectRtt += Number(dc.meta.direct_rtt_ms || 0.4);
          } else {
            allDirect = false;
            break;
          }
        } catch {
          allDirect = false;
          break;
        }
      }
      if (allDirect && connectedIdx.length === remoteOpens.length - 1) {
        ringChained = true;
        usedDirectTransport = true;
        execStages = useAllCloud ? [stages[0]] : (tailStageEntry ? [stages[0], stages[1], tailStageEntry] : [stages[0], stages[1]]);
        const firstHopRtt = Number(remoteOpens[0].rttMs || 25);
        estimatedRingRttMs = Number((firstHopRtt + totalDirectRtt).toFixed(1));
        pushEvent(`Direct GPU-to-GPU TLS 1.3 lane active (${totalDirectRtt.toFixed(1)} ms) — zero WAN activation relay`, 'ok');
      } else if (connectedIdx.length) {
        await Promise.allSettled(connectedIdx.map(i =>
          remoteOpens[i].client.request(OP_FORWARD, { helper: 'disconnect_direct' }, null, { timeoutMs: 2000 }),
        ));
      }
    }
    // 2-machine zero-copy pinned TLS 1.3 tensor lane: Head Python worker -> Helper Python worker (-> Local Tail if shielded)!
    if (
      !useAllCloud
      && orderedRemotes.length === 1
      && directTransport !== false
      && orderedRemotes[0].hosts?.length
      && remoteOpens[0].info.direct_port
      && remoteOpens[0].info.direct_cert_sha256
      && remoteOpens[0].info.direct_auth_token
    ) {
      const dc = await headWorker.client.request(OP_FORWARD, {
        helper: 'connect_direct',
        host: orderedRemotes[0].hosts[0],
        hosts: orderedRemotes[0].hosts,
        port: remoteOpens[0].info.direct_port,
        cert_sha256: remoteOpens[0].info.direct_cert_sha256,
        auth_token: remoteOpens[0].info.direct_auth_token,
        needs_ple_ids: !useShielded && Boolean(remoteOpens[0].info.needs_ple_ids),
      });
      if (dc.meta.direct_connected) {
        usedDirectTransport = true;
        execStages = [stages[0]];
        estimatedRingRttMs = Math.min(estimatedRingRttMs, Number(dc.meta.direct_rtt_ms || 0.4));
      }
    }
  }
  return { stages, execStages, ringChained, usedDirectTransport, estimatedRingRttMs };
}
