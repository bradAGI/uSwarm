// GPU Pool › Tuning: the backend, wire format, draft model and Python runtime the pool's workers
// use, the runtime's install state, and the legacy LAN RPC cluster (legacy-rpc.ts).
import { $ } from '../../components/dom.ts';
import { renderLegacyRpc } from './legacy-rpc.ts';
import { savingCluster, setFolderPill } from './pool-models.ts';
import type { PoolSnapshot } from './pool-snapshot.ts';

export function renderPoolTuning(view: PoolSnapshot) {
  const { settings, pipeline } = view;
  renderLegacyRpc();
  if (!pipeline) return;
  for (const key of ['pipeline_backend', 'pipeline_python', 'pipeline_model_dir', 'pipeline_draft_dir', 'pipeline_wire_dtype', 'pipeline_quantize_bits']) {
    if (!savingCluster.has(key) && document.activeElement !== $(`c-${key}`)) {
      $<HTMLSelectElement | HTMLInputElement>(`c-${key}`).value = String(settings[key] ?? (key === 'pipeline_quantize_bits' ? 0 : ''));
    }
  }
  const env = pipeline.env;
  if (env) {
    const envTone = env.status === 'ready' ? 'ok' : env.status === 'installing' ? 'busy' : env.status === 'error' ? 'err' : '';
    const envLabel = env.status === 'ready'
      ? `Ready · ${env.label || 'GPU runtime'}`
      : env.status === 'installing'
        ? `Installing${env.progress != null ? ` (${Math.round(env.progress * 100)}%)` : '…'}`
        : env.status === 'error'
          ? 'Install failed'
          : `Auto-installs on first use${env.label ? ` · ${env.label}` : ''}`;
    $('pipeline-env-state').dataset.tone = envTone;
    $('pipeline-env-state').textContent = envLabel;
    const installBtn = $<HTMLButtonElement>('pipeline-env-install');
    const uninstallBtn = $<HTMLButtonElement>('pipeline-env-uninstall');
    installBtn.hidden = env.status === 'ready';
    installBtn.disabled = env.status === 'installing';
    installBtn.textContent = env.status === 'installing' ? 'Installing…' : 'Install runtime now';
    uninstallBtn.hidden = env.status !== 'ready' || env.source === 'system';
    uninstallBtn.disabled = pipeline.status === 'running' || pipeline.status === 'starting';
    $('pipeline-env-note').textContent = env.status === 'installing'
      ? (env.message || 'Setting up GPU worker runtime…')
      : env.status === 'ready'
        ? (env.source === 'system' ? 'Reusing your existing Python GPU environment.' : 'Managed automatically by µSwarm.')
        : env.error || 'Installs automatically when you start a pool or lend this GPU.';
    const banner = $('pipeline-env-banner');
    banner.hidden = env.status !== 'installing' && env.status !== 'error';
    if (!banner.hidden) {
      $('pipeline-env-live-state').dataset.tone = envTone;
      $('pipeline-env-live-state').textContent = envLabel;
      $('pipeline-env-live-note').textContent = env.status === 'installing' ? (env.message || 'Setting up GPU worker…') : (env.error || 'Setup failed');
      $('pipeline-env-retry').hidden = env.status !== 'error';
    }
  }
  setFolderPill('c-pipeline_draft_display', settings.pipeline_draft_dir || '', 'Auto — uses Native MTP, EAGLE-3, or a tiny matching draft model automatically');
  setFolderPill('c-pipeline_python_display', settings.pipeline_python || '', 'Auto-managed by µSwarm');
  setFolderPill('c-cluster_model_display', settings.cluster_model || '', 'No GGUF file selected');
}
