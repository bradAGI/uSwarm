// Paired-device switcher: lets the owner control any connected machine in `own_machines`
// directly from this window over an encrypted "RC01" iroh QUIC stream.
import { esc } from '../../shared/ui/escape-html.ts';
import { setApiTarget } from '../../node-api/client.ts';
import { connectNodeEvents } from '../../node-api/events.ts';
import { receiveNodeState } from '../../store/actions/node.ts';
import { getState, update } from '../../store/store.ts';
import { $, drawnParts, part } from '../../components/dom.ts';
import { fillSettings } from '../settings/settings-form.ts';
import { renderNodeState, showNodeOffline } from './node-state.ts';

let remoteEvents: EventSource | null = null;
let remoteStatus: 'connecting' | 'connected' | 'offline' = 'connected';

function labelForMachine(peerId: string): string {
  const local = getState().localNode;
  if (!peerId) {
    const nick = local?.settings?.nickname?.trim();
    return nick ? `This device (${nick})` : 'This device';
  }
  const peer = (local?.peers ?? []).find(p => p.peer_id === peerId);
  if (peer?.nickname?.trim()) return peer.nickname.trim();
  if (getState().activeTargetPeerId === peerId && getState().node?.settings?.nickname?.trim()) {
    return getState().node.settings.nickname.trim();
  }
  return `Device ${peerId.slice(0, 8)}`;
}

function gpuHintForMachine(peerId: string): string {
  const local = getState().localNode;
  const peer = (local?.peers ?? []).find(p => p.peer_id === peerId);
  if (peer?.gpu_pool?.label) return peer.gpu_pool.label;
  if (getState().activeTargetPeerId === peerId && getState().node?.pipeline?.env?.label) {
    return getState().node.pipeline.env.label;
  }
  return '';
}

export function renderDeviceSwitcher() {
  const wrap = $('device-switcher');
  const sel = $<HTMLSelectElement>('device-switcher-select');
  if (!wrap || !sel) return;
  const local = getState().localNode;
  const machines = local?.cluster?.machines ?? [];
  const active = getState().activeTargetPeerId;
  const show = machines.length > 0 || Boolean(active);
  wrap.hidden = !show;
  if (!show) return;

  const options = [
    `<option value="">${esc(labelForMachine(''))}</option>`,
    ...machines.map(m => {
      const name = labelForMachine(m.peer_id);
      const offline = !m.connected;
      const disabled = offline && m.peer_id !== active ? ' disabled' : '';
      return `<option value="${esc(m.peer_id)}"${disabled}>${esc(name)}${offline ? ' (offline)' : ''}</option>`;
    }),
  ];
  part('device-switcher-select').html = options.join('');
  sel.value = active;
  wrap.dataset.remote = active ? 'true' : 'false';
}

export function renderRemoteBanner() {
  const banner = $('remote-banner');
  if (!banner) return;
  const active = getState().activeTargetPeerId;
  document.body.classList.toggle('controlling-remote', Boolean(active));
  banner.hidden = !active;
  if (!active) return;

  const name = labelForMachine(active);
  const gpu = gpuHintForMachine(active);
  const titleEl = $('remote-banner-title');
  const descEl = $('remote-banner-desc');
  if (titleEl) titleEl.textContent = `Controlling ${name}`;
  if (descEl) {
    const statusText = remoteStatus === 'connecting'
      ? 'Connecting over encrypted peer link…'
      : remoteStatus === 'offline'
        ? 'Connection interrupted — retrying…'
        : 'Live over encrypted peer link';
    descEl.textContent = gpu ? `${gpu} · ${statusText}` : statusText;
  }
  banner.dataset.state = remoteStatus;
}

// Switches the entire page to control `peerId` (or '' to return to this local device).
export function switchActiveNode(peerId: string) {
  const next = String(peerId || '').trim();
  if (remoteEvents) {
    remoteEvents.close();
    remoteEvents = null;
  }
  setApiTarget(next);
  update({
    activeTargetPeerId: next,
    selectedKey: '',
    selectedPoolRepo: '',
    detectedEngines: [],
    modelsNotice: '',
    modelsError: '',
  });
  drawnParts.clear();

  if (!next) {
    remoteStatus = 'connected';
    renderDeviceSwitcher();
    renderRemoteBanner();
    const local = getState().localNode;
    if (local) {
      receiveNodeState(local);
      fillSettings();
      renderNodeState(false);
    }
    return;
  }

  remoteStatus = 'connecting';
  renderDeviceSwitcher();
  renderRemoteBanner();
  let gotFirstRemote = false;
  remoteEvents = connectNodeEvents({
    peerId: next,
    onState: remoteState => {
      if (getState().activeTargetPeerId !== next) return;
      remoteStatus = 'connected';
      receiveNodeState(remoteState);
      if (!gotFirstRemote) {
        gotFirstRemote = true;
        fillSettings();
      }
      renderDeviceSwitcher();
      renderRemoteBanner();
    },
    onError: () => {
      if (getState().activeTargetPeerId !== next) return;
      remoteStatus = 'offline';
      renderRemoteBanner();
    },
  });
}

// Opens the persistent local EventSource so the switcher always knows paired machines' live status.
export function startNodeConnection() {
  return connectNodeEvents({
    onState: localState => {
      update({ localNode: localState });
      if (!getState().activeTargetPeerId) {
        receiveNodeState(localState);
      }
      renderDeviceSwitcher();
      renderRemoteBanner();
    },
    onError: () => {
      if (!getState().activeTargetPeerId) showNodeOffline();
    },
  });
}

// Wires the toolbar device switcher and the remote-control banner.
export function mountDeviceSwitcher() {
  $('device-switcher-select')?.addEventListener('change', e => {
    switchActiveNode((e.target as HTMLSelectElement).value);
  });
  $('remote-banner-back')?.addEventListener('click', () => {
    switchActiveNode('');
  });
}
