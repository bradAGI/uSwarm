// Petals-style hot replay failover: if a standby helper or surviving healthy helpers remain,
// transparently re-split and rebuild the replica(s) in-place while keeping the HTTP bridge open
// so in-flight requests replay their generated prefix and continue streaming uninterrupted!

// `run` is the cluster's active run; `currentRun()` the run active now (another once the run
// stops); `buildReplicas(opts)` builds replicas as at start; `stopNow(reason)` stops the cluster.
export async function handleHelperFailover({ run, failedPeerId, network, currentRun, buildReplicas, stopNow, emitChanged }) {
  if (!run || !run.helpers.includes(failedPeerId)) return;
  const surviving = run.helpers.filter(id => id !== failedPeerId && Boolean(network.connectionOf(id)));
  const nextStandby = (run.standbyHelpers ?? []).find(id => id !== failedPeerId && !surviving.includes(id) && Boolean(network.connectionOf(id)));
  const nextHelpers = nextStandby ? [...surviving, nextStandby] : surviving;
  if (!nextHelpers.length) {
    await stopNow(`Pipeline helper ${failedPeerId.slice(0, 8)} disconnected`);
    return;
  }

  let resolveRecovery;
  run.recoveryPromise = new Promise(r => { resolveRecovery = r; });
  try {
    const oldReplicas = run.replicas;
    const rebuilt = await buildReplicas({
      ...run.startOpts,
      helpers: nextHelpers,
      modelInfo: run.modelInfo,
    });
    run.replicas = rebuilt.replicas;
    run.helpers = rebuilt.activeHelpers;
    run.standbyHelpers = (run.standbyHelpers ?? []).filter(id => id !== nextStandby && id !== failedPeerId);
    run.failoverCount = (run.failoverCount ?? 0) + 1;
    await Promise.allSettled(oldReplicas.map(r => r.stop()));
    emitChanged();
    resolveRecovery(true);
  } catch (err) {
    resolveRecovery(false);
    await stopNow(`Pipeline failover failed after ${failedPeerId.slice(0, 8)} disconnected: ${err.message}`);
  } finally {
    if (currentRun() === run) run.recoveryPromise = null;
  }
}
