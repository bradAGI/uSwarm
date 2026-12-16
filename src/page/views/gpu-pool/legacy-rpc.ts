// GPU Pool › Tuning: the legacy LAN llama.cpp RPC cluster, folded under its disclosure (the
// interface to listen on, the helpers, the GGUF file and the RPC engine's state).
import { esc } from '../../shared/ui/escape-html.ts';
import { fmtSize } from '../../lib/format.ts';
import { getState } from '../../store/store.ts';
import { $, part } from '../../components/dom.ts';
import { emptyState } from '../../components/empty-state.ts';
import { checkboxChoice } from '../../components/switch.ts';
import { ENGINE_STATES, machineName, MEBIBYTE, savingCluster } from './pool-models.ts';

export function renderLegacyRpc() {
  const { cluster, settings } = getState().node;
  const choices = [...cluster.interfaces];
  if (settings.cluster_interface && !choices.some(choice => choice.address === settings.cluster_interface)) choices.push({ name: 'gone', address: settings.cluster_interface, internal: false });
  part('c-cluster_interface').html = `<option value="">Choose an interface</option>${choices.map(choice =>
    `<option value="${esc(choice.address)}">${esc(choice.name)} ${esc(choice.address)}${choice.internal ? ' (this machine only)' : ''}</option>`).join('')}`;
  for (const key of ['cluster_network_trusted', 'cluster_helper']) if (!savingCluster.has(key)) $<HTMLInputElement>(`c-${key}`).checked = settings[key];
  for (const key of ['cluster_interface', 'cluster_model']) if (!savingCluster.has(key) && document.activeElement !== $(`c-${key}`)) $<HTMLSelectElement | HTMLInputElement>(`c-${key}`).value = settings[key];
  $('cluster-helping').textContent = cluster.helping
    ? `Lending to ${machineName(cluster.helping.main)}, reached at ${cluster.helping.address}`
    : settings.cluster_helper ? 'Ready for your paired machines' : 'Off';
  part('cluster-helpers').html = cluster.machines.map(machine => checkboxChoice({ tip: 'Let this machine lend its GPU to the cluster', label: machineName(machine.peer_id), checked: settings.cluster_helpers.includes(machine.peer_id), data: { clusterHelper: machine.peer_id } })).join('') || emptyState('Pair a machine first.');
  const { engine } = cluster;
  const [tone, label] = ENGINE_STATES[engine.status];
  $('cluster-engine-state').dataset.tone = tone;
  $('cluster-engine-state').textContent = label;
  $<HTMLButtonElement>('cluster-start').disabled = engine.status === 'running' || engine.status === 'starting';
  $<HTMLButtonElement>('cluster-stop').disabled = engine.status === 'stopped' || engine.status === 'failed';
  const lenders = engine.helpers.map(helper => `${machineName(helper.peer_id)} (${fmtSize(helper.memory?.total_mib * MEBIBYTE) || 'memory not known'})`).join(', ');
  $('cluster-engine-note').textContent = engine.status === 'running' ? `Serving ${engine.model} across this machine and ${lenders}. Listed in Library.`
    : engine.error ?? 'Runs a GGUF file across paired machines on a trusted LAN.';

}
